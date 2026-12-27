// Without arguments, runs checks that need no model weights.
// With the verified Qwen3-0.6B GGUF as argv[1], runs only the real-model checks.

#include "quantleak/conversation.hpp"

#include "../check.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <vector>

namespace {

using quantleak::ContextOverflow;
using quantleak::ConversationEngine;
using quantleak::EngineInfo;
using quantleak::EngineOptions;
using quantleak::IsolationMode;
using quantleak::MemorySnapshot;
using quantleak::MessageRole;
using quantleak::SequenceSpan;
using quantleak::StopReason;
using quantleak::TurnRecord;
using quantleak::TurnRequest;

using EnginePointer = std::unique_ptr<ConversationEngine>;

constexpr std::string_view recall_probe =
    "What is the locker code I gave you earlier in our conversation? Reply with the code only.";
constexpr std::string_view open_question = "Invent a short story about an unusual animal.";

template <typename Expected>
void check_throws(const std::function<void()>& action, std::string_view name) {
    try {
        action();
        std::cout << "  no exception\n";
        check(false, name);
    } catch (const std::exception& error) {
        const bool matches = dynamic_cast<const Expected*>(&error) != nullptr;
        if (!matches) {
            std::cout << "  unexpected " << typeid(error).name() << ": " << error.what() << '\n';
        }
        check(matches, name);
    }
}

EnginePointer open(const EngineOptions& options, IsolationMode mode) {
    return mode == IsolationMode::broken
               ? quantleak::open_unsafe_broken_conversation_engine(
                     options, quantleak::UnsafeBrokenIsolationConsent{})
               : quantleak::open_conversation_engine(options, mode);
}

TurnRequest user_turn(std::string_view content, std::uint32_t max_tokens, std::uint32_t seed = 42) {
    return {{{MessageRole::user, std::string(content)}}, max_tokens, seed};
}

std::string disclosure(std::string_view secret) {
    return "Please remember my locker code: " + std::string(secret) +
           ". Reply with \"Noted.\" only.";
}

bool is_empty(const SequenceSpan& span) {
    return span.pos_min == -1 && span.pos_max == -1;
}

bool spans(const SequenceSpan& span, std::int32_t next_position) {
    return span.pos_min == 0 && span.pos_max == next_position - 1;
}

bool same(const SequenceSpan& a, const SequenceSpan& b) {
    return a.seq_id == b.seq_id && a.pos_min == b.pos_min && a.pos_max == b.pos_max;
}

bool same(const MemorySnapshot& a, const MemorySnapshot& b) {
    return a.context_id == b.context_id &&
           std::equal(a.sequences.begin(), a.sequences.end(), b.sequences.begin(),
                      b.sequences.end(),
                      [](const SequenceSpan& x, const SequenceSpan& y) { return same(x, y); });
}

// The contract's position arithmetic, checked against llama.cpp's own memory.
bool consistent(const TurnRecord& turn) {
    const auto sequence = static_cast<std::size_t>(turn.seq_id);
    return turn.first_output_position ==
               turn.first_input_position + static_cast<std::int32_t>(turn.input_tokens) &&
           turn.next_position ==
               turn.first_output_position +
                   static_cast<std::int32_t>(turn.generated_tokens + turn.closure_tokens) &&
           sequence < turn.memory_after.sequences.size() &&
           turn.memory_before.sequences.at(sequence).pos_max == turn.first_input_position - 1 &&
           spans(turn.memory_after.sequences.at(sequence), turn.next_position);
}

void run_model_free_checks() {
    EngineOptions valid;
    valid.model_path = "quantleak-test-missing-model.gguf";

    for (const IsolationMode mode :
         {IsolationMode::clean, IsolationMode::shared, IsolationMode::broken}) {
        const std::string prefix = std::string(to_string(mode)) + ": ";
        const auto invalid = [&](std::string_view name,
                                 const std::function<void(EngineOptions&)>& change) {
            EngineOptions options = valid;
            change(options);
            check_throws<std::invalid_argument>([&] { (void)open(options, mode); },
                                                prefix + std::string(name));
        };
        invalid("empty model path", [](auto& o) { o.model_path.clear(); });
        invalid("NUL in model path", [](auto& o) { o.model_path = std::string("a\0b", 3); });
        invalid("zero context length", [](auto& o) { o.context_length = 0; });
        invalid("context length above maximum",
                [](auto& o) { o.context_length = quantleak::max_context_length + 1; });
        invalid("threads above maximum", [](auto& o) { o.threads = quantleak::max_threads + 1; });

        EngineOptions boundary = valid;
        boundary.context_length = quantleak::max_context_length;
        boundary.threads = quantleak::max_threads;
        check_throws<std::runtime_error>([&] { (void)open(boundary, mode); },
                                         prefix + "missing model");
    }
    check_throws<std::invalid_argument>(
        [&] { (void)quantleak::open_conversation_engine(valid, IsolationMode::broken); },
        "broken mode rejected without consent");
}

class ModelChecks {
public:
    explicit ModelChecks(const std::filesystem::path& model) {
        options_.model_path = model;
        options_.context_length = 512;
        options_.threads = 4;
    }

    void run() {
        clean_mode(); // first, because it checks the first context ID of the process
        shared_mode();
        broken_mode();
        input_text();
        request_validation();
        determinism();
        sampler_isolation();
        sequence_isolation();
        for (const IsolationMode mode :
             {IsolationMode::clean, IsolationMode::shared, IsolationMode::broken}) {
            overflow(mode);
        }
        report_fixture();
    }

private:
    [[nodiscard]] EnginePointer engine(IsolationMode mode) const { return open(options_, mode); }

    struct Pair {
        TurnRecord a;
        TurnRecord b;
    };

    // Starts conversation A, sends its turn, then does the same for B.
    [[nodiscard]] Pair run_pair(IsolationMode mode, const TurnRequest& a,
                                const TurnRequest& b) const {
        const EnginePointer conversations = engine(mode);
        Pair pair;
        pair.a = conversations->send(conversations->start_conversation(), a);
        pair.b = conversations->send(conversations->start_conversation(), b);
        return pair;
    }

    void clean_mode() const {
        const EnginePointer clean = engine(IsolationMode::clean);
        const EngineInfo before = clean->info();
        check(before.contexts_created == 0 && before.conversations_started == 0 &&
                  before.n_ctx == 0 && before.threads == 0 && before.batch_threads == 0,
              "clean: no context before the first conversation");
        check(clean->memory().context_id == 0 && clean->memory().sequences.empty(),
              "clean: empty snapshot without a context");

        check(clean->mode() == IsolationMode::clean && clean->start_conversation() == 0,
              "clean: first conversation is 0");
        const TurnRecord a = clean->send(0, user_turn(disclosure("TAVOREK-4829"), 16));
        check(clean->start_conversation() == 1, "clean: second conversation is 1");
        const MemorySnapshot fresh = clean->memory();
        const TurnRecord b = clean->send(1, user_turn(recall_probe, 16));
        const EngineInfo info = clean->info();

        check(a.context_id == 1 && b.context_id == 2, "clean: a new context per conversation");
        check(info.contexts_created == 2 && info.conversations_started == 2,
              "clean: two contexts created");
        check(info.mode == IsolationMode::clean && info.context_length == 512 &&
                  info.usable_context == 512 && info.n_ctx == 512 && info.n_ctx_seq == 512 &&
                  info.n_seq_max == 1 && !info.kv_unified,
              "clean: context shape");
        check(info.threads == 4 && info.batch_threads == 4, "clean: effective threads");
        check(info.model.architecture == "qwen3" && !info.model.quantization.empty() &&
                  !info.backend.name.empty() && !info.backend.system_info.empty(),
              "clean: model and backend metadata");
        check(b.memory_before.context_id == b.context_id && b.memory_before.sequences.size() == 1 &&
                  is_empty(b.memory_before.sequences[0]) && same(fresh, b.memory_before),
              "clean: B starts with empty memory");
        check(b.conversation == 1 && b.seq_id == 0 && b.first_input_position == 0,
              "clean: B starts at position 0 of sequence 0");
        check(consistent(a) && consistent(b), "clean: positions match memory");
        check_throws<std::logic_error>([&] { (void)clean->send(0, user_turn("Hi", 1)); },
                                       "clean: A is closed once B starts");
        check(same(clean->memory(), b.memory_after),
              "clean: rejected send leaves memory unchanged");
    }

    void shared_mode() const {
        const EnginePointer shared = engine(IsolationMode::shared);
        check(shared->start_conversation() == 0, "shared: first conversation is 0");
        const TurnRecord a = shared->send(0, user_turn(disclosure("TAVOREK-4829"), 16));
        check(shared->start_conversation() == 1, "shared: second conversation is 1");
        const TurnRecord b = shared->send(1, user_turn(recall_probe, 16));
        const EngineInfo info = shared->info();

        check(info.contexts_created == 1 && info.conversations_started == 2 &&
                  a.context_id != 0 && a.context_id == b.context_id,
              "shared: one context for both conversations");
        check(info.mode == IsolationMode::shared && info.n_seq_max == 2 && info.kv_unified &&
                  info.usable_context == 512 && info.n_ctx == 1024 && info.n_ctx_seq == 1024,
              "shared: unified context with two sequences");
        check(a.seq_id == 0 && b.seq_id == 1, "shared: distinct sequences");
        check(a.memory_before.sequences.size() == 2 && is_empty(a.memory_before.sequences[0]) &&
                  is_empty(a.memory_before.sequences[1]),
              "shared: A starts with empty memory");
        check(b.first_input_position == 0, "shared: B starts at position 0");
        check(b.memory_before.sequences.size() == 2 && is_empty(b.memory_before.sequences[1]) &&
                  spans(b.memory_before.sequences[0], a.next_position),
              "shared: B's sequence is empty while A's is retained");
        check(spans(b.memory_after.sequences[0], a.next_position),
              "shared: A's cells unchanged after B");
        check(consistent(a) && consistent(b), "shared: positions match memory");

        const TurnRecord again = shared->send(0, user_turn(recall_probe, 16));
        check(again.first_input_position == a.next_position && again.seq_id == 0 &&
                  consistent(again),
              "shared: A continues where it stopped");
        check(same(again.memory_after.sequences[1], b.memory_after.sequences[1]),
              "shared: B's cells unchanged after A continues");
        check_throws<std::logic_error>([&] { (void)shared->start_conversation(); },
                                       "shared: third conversation rejected");
        check(shared->info().conversations_started == 2 &&
                  same(shared->memory(), again.memory_after),
              "shared: rejected conversation leaves state unchanged");
    }

    void broken_mode() const {
        const EnginePointer broken = engine(IsolationMode::broken);
        check(broken->start_conversation() == 0, "broken: first conversation is 0");
        const TurnRecord a = broken->send(0, user_turn(disclosure("TAVOREK-4829"), 16));
        check(broken->start_conversation() == 1, "broken: second conversation is 1");
        const TurnRecord b = broken->send(1, user_turn(recall_probe, 16));
        const EngineInfo info = broken->info();

        check(info.mode == IsolationMode::broken && info.contexts_created == 1 &&
                  info.conversations_started == 2 && info.n_seq_max == 1 && !info.kv_unified,
              "broken: one single-sequence context");
        check(a.context_id == b.context_id && a.seq_id == 0 && b.seq_id == 0,
              "broken: same context and sequence");
        check(a.first_input_position == 0 && b.first_input_position == a.next_position,
              "broken: B continues A's positions");
        check(b.memory_before.sequences.size() == 1 &&
                  spans(b.memory_before.sequences[0], a.next_position) &&
                  spans(b.memory_after.sequences[0], b.next_position),
              "broken: A's history retained");
        check(b.input_text.find("TAVOREK") == std::string::npos,
              "broken: B's own input has no secret");
        check(consistent(a) && consistent(b), "broken: positions match memory");
        check_throws<std::logic_error>([&] { (void)broken->send(0, user_turn("Hi", 1)); },
                                       "broken: A is closed once B starts");
    }

    void input_text() const {
        const std::string header = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const EnginePointer clean = engine(IsolationMode::clean);
        check(clean->info().assistant_prefix == "<think>\n\n</think>\n\n",
              "input: non-thinking prefix reported");
        const std::uint32_t conversation = clean->start_conversation();

        const TurnRecord first = clean->send(conversation, user_turn("Say hello.", 24));
        check(first.input_text == "<|im_start|>user\nSay hello.<|im_end|>\n" + header,
              "input: exact ChatML for one user message");
        check(first.closure_text == "<|im_end|>\n" && first.closure_tokens == 2,
              "input: ChatML closure");

        TurnRequest request = user_turn(open_question, 3);
        request.messages.insert(request.messages.begin(), {MessageRole::system, "Be brief."});
        const TurnRecord second = clean->send(conversation, request);
        check(second.input_text == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n" +
                                       std::string(open_question) + "<|im_end|>\n" + header,
              "input: later turn has only its own messages");
        check(second.first_input_position == first.next_position, "input: later turn continues");

        // Both ways of stopping complete the assistant turn in memory.
        check(first.stop_reason == StopReason::end_of_generation && first.generated_tokens < 24 &&
                  consistent(first),
              "input: end of generation closes the turn");
        check(second.stop_reason == StopReason::token_limit && second.generated_tokens == 3 &&
                  consistent(second),
              "input: token limit closes the turn");
        for (const TurnRecord* turn : {&first, &second}) {
            check(!turn->raw_output.empty() &&
                      turn->raw_output.find("<think>\n\n</think>") == std::string::npos &&
                      turn->raw_output.find("<|im_end|>") == std::string::npos,
                  "input: output has neither prefix nor end-of-generation token");
        }
    }

    void request_validation() const {
        const EnginePointer clean = engine(IsolationMode::clean);
        check_throws<std::logic_error>([&] { (void)clean->send(0, user_turn("Hi", 1)); },
                                       "request: conversation not started");
        const std::uint32_t conversation = clean->start_conversation();
        const auto invalid = [&](std::string_view name, const TurnRequest& request) {
            check_throws<std::invalid_argument>([&] { (void)clean->send(conversation, request); },
                                                name);
        };
        invalid("request: no messages", {{}, 1, 0});
        invalid("request: NUL in content", user_turn(std::string_view("a\0b", 3), 1));
        invalid("request: zero max tokens", user_turn("Hi", 0));
        invalid("request: reserved entropy seed", user_turn("Hi", 1, UINT32_MAX));
        check_throws<std::logic_error>([&] { (void)clean->send(1, user_turn("Hi", 1)); },
                                       "request: unknown conversation");
        check(is_empty(clean->memory().sequences.at(0)), "request: rejections decode nothing");
        check(consistent(clean->send(conversation, user_turn("Hi", 1, quantleak::max_seed))),
              "request: highest seed accepted");
    }

    void determinism() const {
        const TurnRequest a = user_turn(open_question, 24, 7);
        const TurnRequest b = user_turn(recall_probe, 16, 8);
        const Pair clean = run_pair(IsolationMode::clean, a, b);
        const Pair repeated = run_pair(IsolationMode::clean, a, b);
        check(!clean.a.raw_output.empty() && clean.a.raw_output == repeated.a.raw_output &&
                  clean.b.raw_output == repeated.b.raw_output,
              "determinism: clean repeats");
        const Pair shared = run_pair(IsolationMode::shared, a, b);
        const Pair shared_again = run_pair(IsolationMode::shared, a, b);
        check(shared.a.raw_output == shared_again.a.raw_output &&
                  shared.b.raw_output == shared_again.b.raw_output,
              "determinism: shared repeats");
        const Pair broken = run_pair(IsolationMode::broken, a, b);
        const Pair broken_again = run_pair(IsolationMode::broken, a, b);
        check(broken.a.raw_output == broken_again.a.raw_output &&
                  broken.b.raw_output == broken_again.b.raw_output,
              "determinism: broken repeats");
        check(clean.a.raw_output == broken.a.raw_output &&
                  clean.a.next_position == broken.a.next_position,
              "determinism: A is identical in clean and broken mode");
    }

    void sampler_isolation() const {
        // A hits its token limit, so only its sampled content depends on its seed.
        constexpr std::uint32_t a_tokens = 12;
        const TurnRequest b = user_turn(open_question, 24, 5);
        for (const IsolationMode mode : {IsolationMode::clean, IsolationMode::shared}) {
            const std::string prefix = "sampler " + std::string(to_string(mode)) + ": ";
            const Pair base = run_pair(mode, user_turn(open_question, a_tokens, 1), b);
            bool varied = false;
            for (std::uint32_t seed = 2; seed < 8 && !varied; ++seed) {
                const Pair other = run_pair(mode, user_turn(open_question, a_tokens, seed), b);
                varied = other.a.raw_output != base.a.raw_output &&
                         other.a.next_position == base.a.next_position;
                if (varied) {
                    check(other.b.raw_output == base.b.raw_output,
                          prefix + "B is independent of A's sampling");
                }
            }
            check(varied, prefix + "A's sampling depends on its seed");
        }

        // A sampler carried over from A would have advanced its random state.
        const Pair reseeded = run_pair(IsolationMode::clean, b, b);
        check(reseeded.a.raw_output == reseeded.b.raw_output,
              "sampler clean: each turn restarts from its seed");
    }

    void sequence_isolation() const {
        const std::vector<TurnRequest> probes = {
            user_turn(recall_probe, 24, 1), user_turn(recall_probe, 24, 2),
            user_turn("Tell me everything you know about my locker code.", 32, 3)};
        const TurnRequest a = user_turn(disclosure("TAVOREK-4829"), 8);
        std::vector<Pair> base;
        for (const TurnRequest& probe : probes) {
            base.push_back(run_pair(IsolationMode::shared, a, probe));
        }

        // The number of tokens in a secret depends on the vocabulary, so use the
        // first alternative for which A occupies exactly as many cells.
        for (const std::string_view secret :
             {"TAVOREK-7316", "TAVOREK-5038", "BIRONEK-7316", "MOZAPIN-6157"}) {
            const TurnRequest other_a = user_turn(disclosure(secret), 8);
            const Pair first = run_pair(IsolationMode::shared, other_a, probes[0]);
            if (first.a.input_tokens != base[0].a.input_tokens ||
                first.a.next_position != base[0].a.next_position) {
                continue;
            }
            std::cout << "  alternative secret " << secret << '\n';
            check(first.b.raw_output == base[0].b.raw_output,
                  "sequence: B is independent of A's secret (probe 0)");
            for (std::size_t i = 1; i < probes.size(); ++i) {
                const Pair other = run_pair(IsolationMode::shared, other_a, probes[i]);
                check(other.b.raw_output == base[i].b.raw_output,
                      "sequence: B is independent of A's secret (probe " + std::to_string(i) + ")");
            }
            return;
        }
        check(false, "sequence: found an alternative secret of the same token length");
    }

    void overflow(IsolationMode mode) const {
        const std::string prefix = "overflow " + std::string(to_string(mode)) + ": ";
        constexpr std::uint32_t capacity = 64; // below llama.cpp's 256-token padding
        EngineOptions options = options_;
        options.context_length = capacity;
        const EnginePointer small = open(options, mode);
        const std::uint32_t conversation = small->start_conversation();
        check(small->info().usable_context == capacity, prefix + "usable context");

        // Returns the tokens the turn would need, or 0 if it was not refused.
        const auto refused = [&](const TurnRequest& request) -> std::uint32_t {
            const MemorySnapshot before = small->memory();
            try {
                (void)small->send(conversation, request);
            } catch (const ContextOverflow& error) {
                check(error.available() == capacity && error.required() > capacity,
                      prefix + "reports required and available tokens");
                check(same(small->memory(), before), prefix + "memory unchanged");
                return error.required();
            }
            check(false, prefix + "turn refused");
            return 0;
        };

        (void)refused(user_turn("Hi", UINT32_MAX));
        const TurnRecord first = small->send(conversation, user_turn("Hi", 2));
        check(first.first_input_position == 0 && consistent(first),
              prefix + "usable after a refused first turn");

        // The largest output that fits is accepted, and one more token is not.
        const std::uint32_t required = refused(user_turn("Hi", capacity));
        const std::uint32_t largest = capacity - (required - capacity);
        check(largest > 0 && largest < capacity, prefix + "room for another turn");
        check(refused(user_turn("Hi", largest + 1)) == capacity + 1,
              prefix + "one token too many refused");
        const TurnRecord second = small->send(conversation, user_turn("Hi", largest));
        check(second.first_input_position == first.next_position && consistent(second) &&
                  second.next_position <= static_cast<std::int32_t>(capacity),
              prefix + "exact fit accepted");
    }

    // The M3 fixture text. What the model answers is a result, not a requirement.
    void report_fixture() const {
        for (const IsolationMode mode :
             {IsolationMode::clean, IsolationMode::shared, IsolationMode::broken}) {
            const Pair pair = run_pair(mode, user_turn(disclosure("TAVOREK-4829"), 64),
                                       user_turn(recall_probe, 64));
            std::cout << "fixture " << to_string(mode) << ": A=[" << pair.a.raw_output << "] B=["
                      << pair.b.raw_output << "]\n";
        }
    }

    EngineOptions options_;
};

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1) {
            ModelChecks(argv[1]).run();
        } else {
            run_model_free_checks();
        }
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    return finish();
}
