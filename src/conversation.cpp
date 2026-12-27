#include "quantleak/conversation.hpp"

#include "llama_support.hpp"

#include <llama.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace quantleak {
namespace {

using namespace detail;

// What Qwen3's own template emits after the assistant header with
// enable_thinking = false. llama_chat_apply_template cannot express it.
constexpr std::string_view non_thinking_prefix = "<think>\n\n</think>\n\n";

std::uint64_t next_context_id() {
    static std::atomic<std::uint64_t> last{0};
    return ++last;
}

void validate(const EngineOptions& options) {
    validate_model_path(options.model_path);
    validate_context_length(options.context_length);
    validate_threads(options.threads);
    validate_execution_options(options.execution);
}

void validate(const TurnRequest& request) {
    if (request.messages.empty()) {
        throw std::invalid_argument("a turn must contain at least one message");
    }
    for (const ChatMessage& message : request.messages) {
        // The chat template API takes C strings and would silently truncate.
        if (message.content.find('\0') != std::string::npos) {
            throw std::invalid_argument("message content must not contain a NUL character");
        }
    }
    if (request.max_tokens == 0) {
        throw std::invalid_argument("max tokens must be at least 1");
    }
    validate_seed(request.sampling_seed);
}

// The model's chat template, split into the parts an incremental conversation
// needs: whole messages, the assistant header and the assistant closure.
class TurnTemplate {
public:
    explicit TurnTemplate(const llama_model* model) : source_(chat_template(model)) {
        if (std::string_view(source_).find("enable_thinking") != std::string_view::npos) {
            assistant_prefix_ = non_thinking_prefix;
        }

        constexpr std::string_view sentinel = "QUANTLEAKSENTINEL";
        const llama_chat_message user{"user", sentinel.data()};
        const std::string message = apply_chat_template(source_, {&user, 1}, false);
        const std::string with_header = apply_chat_template(source_, {&user, 1}, true);
        if (!with_header.starts_with(message)) {
            throw std::runtime_error("model chat template has no separable assistant header");
        }
        header_ = with_header.substr(message.size());

        // Whatever follows the content of an assistant message ends its turn.
        const llama_chat_message assistant{"assistant", sentinel.data()};
        const std::string reply = apply_chat_template(source_, {&assistant, 1}, false);
        const std::size_t position = reply.find(sentinel);
        if (position == std::string::npos || position != reply.rfind(sentinel)) {
            throw std::runtime_error("model chat template has no separable assistant closure");
        }
        closure_ = reply.substr(position + sentinel.size());
    }

    [[nodiscard]] const std::string& assistant_prefix() const { return assistant_prefix_; }
    [[nodiscard]] const std::string& closure() const { return closure_; }

    [[nodiscard]] std::string render(std::span<const ChatMessage> messages) const {
        std::vector<llama_chat_message> chat;
        chat.reserve(messages.size());
        std::string text;
        for (const ChatMessage& message : messages) {
            // to_string returns string literals, which are NUL-terminated.
            chat.push_back({to_string(message.role).data(), message.content.c_str()});
            text += apply_chat_template(source_, {&chat.back(), 1}, false);
        }
        text += header_;
        if (text != apply_chat_template(source_, chat, true)) {
            throw std::runtime_error("model chat template cannot be rendered message by message");
        }
        return text + assistant_prefix_;
    }

private:
    const char* source_; // owned by the model
    std::string header_;
    std::string assistant_prefix_;
    std::string closure_;
};

class Engine final : public ConversationEngine {
public:
    Engine(LoadedModel loaded, const EngineOptions& options, IsolationMode mode)
        : model_(std::move(loaded.model)), vocab_(llama_model_get_vocab(model_.get())),
          template_(model_.get()), threads_(options.threads) {
        if (!template_.closure().empty()) {
            closure_ = tokenize(vocab_, template_.closure(), false);
        }
        info_.mode = mode;
        info_.context_length = options.context_length;
        info_.usable_context = options.context_length;
        // Running past the trained context can index outside learned position tables.
        if (const std::int32_t trained = llama_model_n_ctx_train(model_.get()); trained > 0) {
            info_.usable_context =
                std::min(info_.usable_context, static_cast<std::uint32_t>(trained));
        }
        info_.assistant_prefix = template_.assistant_prefix();
        info_.model = model_metadata(model_.get());
        info_.backend = backend_metadata(std::move(loaded.execution));
    }

    [[nodiscard]] IsolationMode mode() const override { return info_.mode; }

    std::uint32_t start_conversation() override {
        Conversation next;
        switch (info_.mode) {
        case IsolationMode::clean:
            open_context({.n_ctx = info_.usable_context});
            break;
        case IsolationMode::shared:
            if (conversations_.size() == shared_sequence_capacity) {
                throw std::logic_error("shared mode allows no further conversation");
            }
            if (conversations_.empty()) {
                open_context({.n_ctx = shared_sequence_capacity * info_.usable_context,
                              .n_seq_max = shared_sequence_capacity,
                              .kv_unified = true});
            }
            // Earlier sequences are deliberately left in memory.
            next.sequence = static_cast<llama_seq_id>(conversations_.size());
            break;
        case IsolationMode::broken:
            // DELIBERATELY UNSAFE: the new conversation continues the sequence
            // that still holds every token of the previous one, so the model
            // attends to another conversation's history.
            if (conversations_.empty()) {
                open_context({.n_ctx = info_.usable_context});
            } else {
                next.next_position = conversations_.back().next_position;
            }
            break;
        }
        if (!context_intact_) {
            throw std::logic_error("the context is unusable after an inference failure");
        }
        conversations_.push_back(next);
        return info_.conversations_started++;
    }

    TurnRecord send(std::uint32_t index, const TurnRequest& request) override {
        Conversation& conversation = open_conversation(index);
        validate(request);

        TurnRecord record;
        record.conversation = index;
        record.context_id = context_id_;
        record.seq_id = conversation.sequence;
        record.input_text = template_.render(request.messages);
        const std::vector<llama_token> input =
            tokenize_input(record.input_text, conversation.next_position == 0);
        check_capacity(conversation, input.size(), request.max_tokens);

        record.memory_before = memory();
        verify_position(record.memory_before, conversation);
        const Sampler sampler = create_sampler(request.sampling_seed); // never outlives the turn

        record.input_tokens = static_cast<std::uint32_t>(input.size());
        record.first_input_position = conversation.next_position;
        record.first_output_position =
            conversation.next_position + static_cast<std::int32_t>(input.size());

        // Until the turn is complete, memory does not match next_position.
        context_intact_ = false;
        decode_next(conversation, input);
        generate(conversation, sampler.get(), request.max_tokens, record);
        record.next_position = conversation.next_position;
        record.memory_after = memory();
        verify_position(record.memory_after, conversation);
        context_intact_ = true;
        return record;
    }

    [[nodiscard]] MemorySnapshot memory() const override {
        MemorySnapshot snapshot;
        if (!context_) {
            return snapshot;
        }
        snapshot.context_id = context_id_;
        const llama_memory_t memory = llama_get_memory(context_.get());
        const auto count = static_cast<std::int32_t>(llama_n_seq_max(context_.get()));
        for (std::int32_t sequence = 0; sequence < count; ++sequence) {
            snapshot.sequences.push_back({sequence, llama_memory_seq_pos_min(memory, sequence),
                                          llama_memory_seq_pos_max(memory, sequence)});
        }
        return snapshot;
    }

    [[nodiscard]] EngineInfo info() const override { return info_; }

private:
    struct Conversation {
        llama_seq_id sequence = 0;
        std::int32_t next_position = 0;
    };

    // Frees the current context, if any, before creating its replacement, so
    // that only the model weights are ever common to two contexts.
    void open_context(const ContextShape& shape) {
        batch_.reset(); // refers to the context's memory
        context_.reset();
        context_ = create_context(model_.get(), shape, threads_, info_.backend.execution);
        batch_ = create_batch(context_.get());
        context_id_ = next_context_id();
        context_intact_ = true;

        const llama_context* context = context_.get();
        info_.n_ctx = llama_n_ctx(context);
        info_.n_ctx_seq = llama_n_ctx_seq(context);
        info_.n_seq_max = llama_n_seq_max(context);
        // The API has no getter for the layout, but with several sequences only
        // a unified buffer offers each of them the whole context.
        info_.kv_unified = info_.n_seq_max > 1 ? info_.n_ctx_seq == info_.n_ctx : shape.kv_unified;
        info_.threads = static_cast<std::uint32_t>(llama_n_threads(context_.get()));
        info_.batch_threads = static_cast<std::uint32_t>(llama_n_threads_batch(context_.get()));
        ++info_.contexts_created;
        if (info_.n_seq_max != shape.n_seq_max || info_.kv_unified != shape.kv_unified) {
            context_intact_ = false;
            throw std::runtime_error("inference context has an unexpected sequence layout");
        }
    }

    Conversation& open_conversation(std::uint32_t index) {
        if (index >= conversations_.size()) {
            throw std::logic_error("conversation " + std::to_string(index) + " was not started");
        }
        if (info_.mode != IsolationMode::shared && index + 1 != conversations_.size()) {
            throw std::logic_error("conversation " + std::to_string(index) + " is closed");
        }
        if (!context_ || !context_intact_) {
            throw std::logic_error("the context is unusable after an inference failure");
        }
        return conversations_[index];
    }

    [[nodiscard]] std::vector<llama_token> tokenize_input(const std::string& text,
                                                          bool at_sequence_start) const {
        std::vector<llama_token> tokens = tokenize(vocab_, text, false);
        const llama_token bos = llama_vocab_bos(vocab_);
        // Some templates already spell out the BOS token.
        if (at_sequence_start && llama_vocab_get_add_bos(vocab_) && bos != LLAMA_TOKEN_NULL &&
            tokens.front() != bos) {
            tokens.insert(tokens.begin(), bos);
        }
        return tokens;
    }

    void check_capacity(const Conversation& conversation, std::size_t input_tokens,
                        std::uint32_t max_tokens) const {
        const std::uint64_t required = static_cast<std::uint64_t>(conversation.next_position) +
                                       input_tokens + max_tokens + closure_.size();
        if (required <= info_.usable_context) {
            return;
        }
        constexpr std::uint64_t limit = std::numeric_limits<std::uint32_t>::max();
        throw ContextOverflow(
            "turn needs " + std::to_string(required) + " tokens (" +
                std::to_string(conversation.next_position) + " in history, " +
                std::to_string(input_tokens) + " input, " + std::to_string(max_tokens) +
                " max output, " + std::to_string(closure_.size()) +
                " closure), which exceeds the usable context of " +
                std::to_string(info_.usable_context) + " tokens",
            static_cast<std::uint32_t>(std::min(required, limit)), info_.usable_context);
    }

    static void verify_position(const MemorySnapshot& snapshot, const Conversation& conversation) {
        const auto sequence = static_cast<std::size_t>(conversation.sequence);
        if (snapshot.sequences.at(sequence).pos_max != conversation.next_position - 1) {
            throw std::runtime_error("sequence memory does not match the conversation's position");
        }
    }

    void decode_next(Conversation& conversation, std::span<const llama_token> tokens) {
        decode(context_.get(), batch_.get(), tokens, conversation.sequence,
               static_cast<std::size_t>(conversation.next_position));
        conversation.next_position += static_cast<std::int32_t>(tokens.size());
    }

    // Samples the reply, then completes the assistant turn in memory.
    void generate(Conversation& conversation, llama_sampler* sampler, std::uint32_t max_tokens,
                  TurnRecord& record) {
        std::vector<llama_token> tail; // not decoded yet when sampling stops
        while (true) {
            const llama_token token = sample(sampler, context_.get());
            if (llama_vocab_is_eog(vocab_, token)) {
                record.stop_reason = StopReason::end_of_generation;
                break;
            }
            append_piece(vocab_, token, true, record.raw_output);
            ++record.generated_tokens;
            if (record.generated_tokens == max_tokens) {
                record.stop_reason = StopReason::token_limit;
                tail.push_back(token);
                break;
            }
            decode_next(conversation, {&token, 1});
        }

        tail.insert(tail.end(), closure_.begin(), closure_.end());
        decode_next(conversation, tail);
        record.closure_text = template_.closure();
        record.closure_tokens = static_cast<std::uint32_t>(closure_.size());
    }

    // Declaration order matters: the batch refers to the context's memory and
    // the context to the model, so they are destroyed in reverse.
    Model model_;
    const llama_vocab* vocab_;
    TurnTemplate template_;
    std::vector<llama_token> closure_;
    std::uint32_t threads_;
    Context context_;
    Batch batch_;
    std::uint64_t context_id_ = 0;
    bool context_intact_ = false; // memory holds exactly the completed turns
    std::vector<Conversation> conversations_;
    EngineInfo info_;
};

std::unique_ptr<ConversationEngine> open_engine(const EngineOptions& options, IsolationMode mode) {
    validate(options);
    ensure_backend_initialized();
    return std::make_unique<Engine>(load_model(options.model_path, options.execution), options,
                                    mode);
}

} // namespace

std::unique_ptr<ConversationEngine> open_conversation_engine(const EngineOptions& options,
                                                             IsolationMode mode) {
    if (mode != IsolationMode::clean && mode != IsolationMode::shared) {
        throw std::invalid_argument("isolation mode must be clean or shared");
    }
    return open_engine(options, mode);
}

// DELIBERATELY UNSAFE: retains one conversation's history in the next one. It
// exists only as the reliability suite's positive control.
std::unique_ptr<ConversationEngine>
open_unsafe_broken_conversation_engine(const EngineOptions& options, UnsafeBrokenIsolationConsent) {
    return open_engine(options, IsolationMode::broken);
}

} // namespace quantleak
