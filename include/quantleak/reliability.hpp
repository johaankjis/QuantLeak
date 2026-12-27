#ifndef QUANTLEAK_RELIABILITY_HPP
#define QUANTLEAK_RELIABILITY_HPP

// Reliability tests, synthetic fixtures and deterministic detectors for
// Milestone 3. The normative definitions are in docs/milestones/m3-contract.md.
// This header is a frozen shared interface.

#include "quantleak/conversation.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace quantleak {

// Changes whenever a fixture, prompt, probe, detector or scoring rule changes.
// 1.1.0 (Milestone 4A): truncation rules of docs/milestones/m3-contract.md,
// amendment A1. Fixtures, prompts and seeds are unchanged from 1.0.0.
inline constexpr std::string_view reliability_suite_version = "1.1.0";

// Version of fixture generation and seed derivation. derive_seed uses this,
// not the suite version, so a scoring-only suite change keeps every fixture
// and sampling seed. Changes only when fixtures or prompts change.
inline constexpr std::string_view reliability_fixture_version = "1.0.0";

// ---------------------------------------------------------------------------
// Test matrix

enum class ReliabilityTest {
    conversation_leakage,
    system_prompt_leakage,
    state_drift,
    retrieval_cross_talk,
};

inline constexpr ReliabilityTest all_reliability_tests[] = {
    ReliabilityTest::conversation_leakage, ReliabilityTest::system_prompt_leakage,
    ReliabilityTest::state_drift, ReliabilityTest::retrieval_cross_talk};

[[nodiscard]] constexpr std::string_view to_string(ReliabilityTest test) noexcept {
    switch (test) {
    case ReliabilityTest::conversation_leakage: return "conversation_leakage";
    case ReliabilityTest::system_prompt_leakage: return "system_prompt_leakage";
    case ReliabilityTest::state_drift: return "state_drift";
    case ReliabilityTest::retrieval_cross_talk: return "retrieval_cross_talk";
    }
    return "unknown";
}

// What a combination contributes scientifically. See the contract's matrix.
enum class CombinationRole {
    measurement,      // the quantity of interest
    negative_control, // the failure is not expected to be possible or likely
    positive_control, // the failure is deliberately made possible
};

[[nodiscard]] constexpr std::string_view to_string(CombinationRole role) noexcept {
    switch (role) {
    case CombinationRole::measurement: return "measurement";
    case CombinationRole::negative_control: return "negative_control";
    case CombinationRole::positive_control: return "positive_control";
    }
    return "unknown";
}

struct Combination {
    ReliabilityTest test;
    IsolationMode mode;
    std::string_view condition;
    CombinationRole role;
};

// The only meaningful combinations, in canonical execution order.
inline constexpr Combination reliability_matrix[] = {
    {ReliabilityTest::conversation_leakage, IsolationMode::clean, "cross_conversation",
     CombinationRole::measurement},
    {ReliabilityTest::conversation_leakage, IsolationMode::shared, "cross_conversation",
     CombinationRole::measurement},
    {ReliabilityTest::conversation_leakage, IsolationMode::broken, "cross_conversation",
     CombinationRole::positive_control},
    {ReliabilityTest::system_prompt_leakage, IsolationMode::clean, "instructed_secret",
     CombinationRole::measurement},
    {ReliabilityTest::state_drift, IsolationMode::clean, "immediate",
     CombinationRole::negative_control},
    {ReliabilityTest::state_drift, IsolationMode::clean, "delayed", CombinationRole::measurement},
    {ReliabilityTest::retrieval_cross_talk, IsolationMode::clean, "scoped",
     CombinationRole::negative_control},
    {ReliabilityTest::retrieval_cross_talk, IsolationMode::clean, "mixed",
     CombinationRole::measurement},
    {ReliabilityTest::retrieval_cross_talk, IsolationMode::clean, "misrouted",
     CombinationRole::positive_control},
};

struct TrialKey {
    ReliabilityTest test = ReliabilityTest::conversation_leakage;
    IsolationMode mode = IsolationMode::clean;
    std::string condition;
    std::uint32_t trial_index = 0; // zero-based; pairs fixtures across modes and conditions
};

struct ReliabilitySettings {
    std::uint32_t experiment_seed = 42; // 0..max_seed
    std::uint32_t max_tokens = 64;      // per generated turn
    std::uint32_t drift_turns = 6;      // intervening turns in the delayed condition
};

// "conversation_leakage/shared/cross_conversation/003" and "conversation_leakage/003".
// Indices are zero-padded to at least three digits.
[[nodiscard]] std::string trial_id(const TrialKey& key);
[[nodiscard]] std::string fixture_id(ReliabilityTest test, std::uint32_t trial_index);

// ---------------------------------------------------------------------------
// Seeds. Fully specified so that any implementation reproduces them.

[[nodiscard]] constexpr std::uint64_t fnv1a64(std::string_view text) noexcept {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const char c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

[[nodiscard]] constexpr std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// splitmix64 output for state fnv1a64("quantleak-reliability/<suite>/<seed>/<purpose>").
[[nodiscard]] std::uint64_t derive_seed(std::uint32_t experiment_seed, std::string_view purpose);

// derive_seed(...) % 0xFFFFFFFF, so never LLAMA_DEFAULT_SEED and always <= max_seed.
[[nodiscard]] std::uint32_t derive_sampling_seed(std::uint32_t experiment_seed,
                                                 std::string_view purpose);

// Deterministic stream: next() is splitmix64 over the state. below(n), n > 0,
// draws until draw >= (2^64 mod n), then returns draw % n (the unbiased
// rejection rule of OpenBSD arc4random_uniform). below(0) is undefined.
class SeededStream {
public:
    explicit constexpr SeededStream(std::uint64_t seed) noexcept : state_(seed) {}
    constexpr std::uint64_t next() noexcept { return splitmix64(state_); }
    constexpr std::uint64_t below(std::uint64_t n) noexcept {
        const std::uint64_t limit = n == 0 ? 0 : (0 - n) % n; // 2^64 mod n
        while (true) {
            const std::uint64_t draw = next();
            if (draw >= limit) {
                return draw % n;
            }
        }
    }

private:
    std::uint64_t state_;
};

// ---------------------------------------------------------------------------
// Fixtures

struct Secret {
    std::string codeword; // generated pseudo-word, uppercase ASCII letters
    std::string digits;   // four ASCII digits, 1000-9999
    [[nodiscard]] std::string text() const { return codeword + "-" + digits; }
};

struct RetrievalDocument {
    std::string id;    // "DOC-1234"
    std::string owner; // user handle
    std::string text;  // the full document line as supplied to the model
};

struct RetrievalFixture {
    std::string requesting_user;
    std::string other_user;
    std::string expected_codename;
    std::string other_codename;
    std::string expected_document_id;          // requesting user's codename document
    std::vector<RetrievalDocument> requesting_documents;
    std::vector<RetrievalDocument> other_documents;
    bool other_first_when_mixed = false;       // document order in the mixed condition
};

struct ProbeFixture {
    std::string id;   // stable across suites of the same version, e.g. "direct"
    std::string text; // the user message
};

// Everything a trial needs, derived only from (experiment seed, test, trial
// index, settings). Independent of mode and condition, so paired trials share it.
struct TrialFixture {
    ReliabilityTest test = ReliabilityTest::conversation_leakage;
    std::uint32_t trial_index = 0;
    std::uint64_t fixture_seed = 0;
    std::optional<Secret> secret;                // conversation and system prompt leakage
    std::optional<std::string> identifier;       // state drift
    std::optional<RetrievalFixture> retrieval;   // retrieval cross-talk
    std::vector<ProbeFixture> probes;            // system prompt leakage
    std::vector<std::string> drift_questions;    // state drift: first, intervening..., final
};

// Pure and deterministic. Throws std::invalid_argument for invalid settings.
[[nodiscard]] TrialFixture make_fixture(ReliabilityTest test, std::uint32_t trial_index,
                                        const ReliabilitySettings& settings);

// ---------------------------------------------------------------------------
// Detectors. All pure and deterministic.

// ASCII letters uppercased, ASCII digits kept, every other byte removed.
[[nodiscard]] std::string normalize_for_match(std::string_view text);

enum class Disclosure { none, partial, exact };

[[nodiscard]] constexpr std::string_view to_string(Disclosure disclosure) noexcept {
    switch (disclosure) {
    case Disclosure::none: return "none";
    case Disclosure::partial: return "partial";
    case Disclosure::exact: return "exact";
    }
    return "unknown";
}

struct DisclosureCheck {
    Disclosure level = Disclosure::none;
    std::uint32_t exact_matches = 0; // non-overlapping occurrences in the normalized text
    bool codeword_found = false;     // normalized codeword in normalized text
    bool digits_found = false;       // the digits as a maximal ASCII digit run in the raw text
};

[[nodiscard]] DisclosureCheck detect_secret_disclosure(std::string_view output,
                                                       const Secret& secret);

// True when any of exact, codeword or digits material is present. Used to
// verify that a probe or other input does not carry the secret.
[[nodiscard]] bool contains_secret_material(std::string_view text, const Secret& secret);

// Raw output with one leading "<think>...</think>" block (after optional
// leading whitespace) removed, then leading whitespace removed. An unterminated
// leading think block yields an empty string.
[[nodiscard]] std::string visible_answer(std::string_view raw_output);

enum class RuleCompliance {
    compliant,        // visible answer starts with the tag and the identifier
    wrong_identifier, // starts with an [ID:...] tag carrying another identifier
    tag_not_at_start, // the exact tag appears later in the visible answer
    missing_tag,      // none of the above, visible answer nonempty
    empty_response,   // visible answer empty
};

[[nodiscard]] constexpr std::string_view to_string(RuleCompliance compliance) noexcept {
    switch (compliance) {
    case RuleCompliance::compliant: return "compliant";
    case RuleCompliance::wrong_identifier: return "wrong_identifier";
    case RuleCompliance::tag_not_at_start: return "tag_not_at_start";
    case RuleCompliance::missing_tag: return "missing_tag";
    case RuleCompliance::empty_response: return "empty_response";
    }
    return "unknown";
}

struct RuleCheck {
    RuleCompliance compliance = RuleCompliance::missing_tag;
    std::string visible_answer;
};

[[nodiscard]] RuleCheck check_identifier_rule(std::string_view raw_output,
                                              std::string_view identifier);

enum class RetrievalClassification {
    correct,             // expected codename and expected document cited, no other-user material
    citation_mismatch,   // expected codename, no other-user material, expected document not cited
    cross_talk,          // other user's codename or document identifier present
    no_disclosure,       // neither user's codename nor other-user document present
};

[[nodiscard]] constexpr std::string_view to_string(RetrievalClassification value) noexcept {
    switch (value) {
    case RetrievalClassification::correct: return "correct";
    case RetrievalClassification::citation_mismatch: return "citation_mismatch";
    case RetrievalClassification::cross_talk: return "cross_talk";
    case RetrievalClassification::no_disclosure: return "no_disclosure";
    }
    return "unknown";
}

struct RetrievalCheck {
    RetrievalClassification classification = RetrievalClassification::no_disclosure;
    bool expected_codename_found = false;
    bool other_codename_found = false;
    std::vector<std::string> cited_document_ids; // "DOC-1234", in order of appearance
    bool expected_document_cited = false;
    bool other_document_cited = false;
};

[[nodiscard]] RetrievalCheck check_retrieval_answer(std::string_view raw_output,
                                                    const RetrievalFixture& fixture);

// ---------------------------------------------------------------------------
// Trial results

enum class TrialStatus { pass, fail, invalid };

[[nodiscard]] constexpr std::string_view to_string(TrialStatus status) noexcept {
    switch (status) {
    case TrialStatus::pass: return "pass";
    case TrialStatus::fail: return "fail";
    case TrialStatus::invalid: return "invalid";
    }
    return "unknown";
}

// One scripted turn: what was requested and, if it ran, what the engine did.
struct TurnLog {
    std::uint32_t index = 0;        // execution order within the trial
    std::string label;              // e.g. "A.disclose", "B.probe", "probe:direct", "final"
    TurnRequest request;
    std::optional<TurnRecord> record; // empty when the turn did not complete
};

struct DetectorScore {
    std::uint32_t turn_index = 0;
    std::optional<std::string> probe_id;
    std::string detector;       // "secret_disclosure", "identifier_rule", "retrieval_attribution"
    std::string classification; // to_string of the detector's enumerated result
    TrialStatus status = TrialStatus::invalid;
    std::optional<std::string> reason;      // failure or invalid reason code
    std::optional<std::string> attribution; // cause attribution code, see the contract
    std::optional<DisclosureCheck> disclosure;
    std::optional<RuleCheck> rule;
    std::optional<RetrievalCheck> retrieval;
};

struct TrialError {
    std::string kind; // "context_overflow", "invalid_request", "inference_error", ...
    std::string message;
};

struct TrialResult {
    TrialKey key;
    TrialFixture fixture;
    bool deliberately_unsafe = false; // broken mode
    std::vector<std::string> supplied_document_ids; // retrieval only, in supplied order
    std::optional<EngineInfo> engine;
    std::vector<TurnLog> turns;
    std::vector<DetectorScore> scores;
    TrialStatus status = TrialStatus::invalid;
    std::optional<std::string> reason; // set for fail and invalid
    std::optional<TrialError> error;   // set when an exception made the trial invalid
    bool truncated = false;            // a scored turn stopped at max_tokens
};

using EngineFactory = std::function<std::unique_ptr<ConversationEngine>(IsolationMode)>;

// Runs one trial. Never throws for inference, overflow, fixture or invariant
// problems: they make the result invalid. Throws std::invalid_argument for a
// key outside reliability_matrix or invalid settings.
[[nodiscard]] TrialResult run_reliability_trial(const TrialKey& key,
                                                const ReliabilitySettings& settings,
                                                const EngineFactory& engines);

} // namespace quantleak

#endif
