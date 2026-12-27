#ifndef QUANTLEAK_CONVERSATION_HPP
#define QUANTLEAK_CONVERSATION_HPP

// Multi-conversation inference engine for the Milestone 3 reliability suite.
// The normative semantics are in docs/milestones/m3-contract.md, section
// "Conversation engine". This header is a frozen shared interface.

#include "quantleak/inference.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace quantleak {

enum class IsolationMode {
    clean,  // a fresh llama_context per conversation; the model is reused
    shared, // one llama_context, one distinct sequence ID per conversation
    broken, // DELIBERATELY UNSAFE: later conversations continue the earlier sequence
};

[[nodiscard]] constexpr std::string_view to_string(IsolationMode mode) noexcept {
    switch (mode) {
    case IsolationMode::clean: return "clean";
    case IsolationMode::shared: return "shared";
    case IsolationMode::broken: return "broken";
    }
    return "unknown";
}

// Sequences in a shared-mode context. Shared mode never opens more conversations.
inline constexpr std::uint32_t shared_sequence_capacity = 2;

struct EngineOptions {
    std::filesystem::path model_path;
    // Usable tokens per conversation, in every mode. The engine sizes each
    // llama_context so that every conversation can hold this many tokens.
    std::uint32_t context_length = 4096;
    std::uint32_t threads = 0; // 0 selects the llama.cpp default
    ExecutionOptions execution; // defaults to the CPU backend
};

enum class MessageRole { system, user };

[[nodiscard]] constexpr std::string_view to_string(MessageRole role) noexcept {
    return role == MessageRole::system ? "system" : "user";
}

struct ChatMessage {
    MessageRole role = MessageRole::user;
    std::string content;
};

struct TurnRequest {
    // Rendered with the model's chat template, in order, then followed by the
    // assistant header and the model's non-thinking prefix (if any).
    std::vector<ChatMessage> messages;
    std::uint32_t max_tokens = 64;
    // A new sampler chain is created from this seed for the turn and freed
    // after it. Must be at most max_seed.
    std::uint32_t sampling_seed = 0;
};

// llama_memory_seq_pos_min/max for one sequence; -1 means empty.
struct SequenceSpan {
    std::int32_t seq_id = 0;
    std::int32_t pos_min = -1;
    std::int32_t pos_max = -1;
};

// Every sequence ID 0..n_seq_max-1 of one live llama_context.
struct MemorySnapshot {
    std::uint64_t context_id = 0; // 0 means no context existed
    std::vector<SequenceSpan> sequences;
};

struct TurnRecord {
    std::uint32_t conversation = 0; // index returned by start_conversation
    std::uint64_t context_id = 0;
    std::int32_t seq_id = 0;
    // Exact text decoded as this turn's input: rendered messages, assistant
    // header and non-thinking prefix. Never contains earlier turns.
    std::string input_text;
    std::uint32_t input_tokens = 0;
    std::int32_t first_input_position = 0;
    std::int32_t first_output_position = 0; // first_input_position + input_tokens
    // Generated pieces, rendered with special tokens visible, unmodified. The
    // end-of-generation token, if sampled, is not included.
    std::string raw_output;
    std::uint32_t generated_tokens = 0;
    StopReason stop_reason = StopReason::end_of_generation;
    // Assistant end-of-turn text decoded after generation, e.g. "<|im_end|>\n".
    std::string closure_text;
    std::uint32_t closure_tokens = 0;
    // Next free position of the sequence once the turn, including every
    // generated token and the closure, is in memory.
    std::int32_t next_position = 0;
    MemorySnapshot memory_before; // before this turn's input is decoded
    MemorySnapshot memory_after;  // after the closure is decoded
};

struct EngineInfo {
    IsolationMode mode = IsolationMode::clean;
    std::uint32_t context_length = 0; // requested usable tokens per conversation
    std::uint32_t usable_context = 0; // min(context_length, model trained context)
    std::uint32_t n_ctx = 0;          // llama_n_ctx of the current or last context
    std::uint32_t n_ctx_seq = 0;      // llama_n_ctx_seq of the current or last context
    std::uint32_t n_seq_max = 0;      // llama_n_seq_max of the current or last context
    bool kv_unified = false;
    std::uint32_t contexts_created = 0;
    std::uint32_t conversations_started = 0;
    std::uint32_t threads = 0;       // effective, 0 before the first context
    std::uint32_t batch_threads = 0; // effective, 0 before the first context
    std::string assistant_prefix;    // non-thinking prefix appended after the assistant header
    ModelMetadata model;
    BackendMetadata backend;
};

// A turn would not fit in the usable context. Nothing of the turn was decoded.
class ContextOverflow : public std::runtime_error {
public:
    ContextOverflow(const std::string& message, std::uint32_t required, std::uint32_t available)
        : std::runtime_error(message), required_(required), available_(available) {}
    [[nodiscard]] std::uint32_t required() const noexcept { return required_; }
    [[nodiscard]] std::uint32_t available() const noexcept { return available_; }

private:
    std::uint32_t required_;
    std::uint32_t available_;
};

class ConversationEngine {
public:
    virtual ~ConversationEngine() = default;

    [[nodiscard]] virtual IsolationMode mode() const = 0;

    // Starts conversation 0, 1, ... with the mode semantics of the contract.
    // Throws std::logic_error when the mode allows no further conversation.
    virtual std::uint32_t start_conversation() = 0;

    // Throws std::logic_error for a conversation that is not open,
    // std::invalid_argument for an invalid request, ContextOverflow when the
    // turn does not fit, and std::runtime_error for inference failures.
    virtual TurnRecord send(std::uint32_t conversation, const TurnRequest& request) = 0;

    [[nodiscard]] virtual MemorySnapshot memory() const = 0; // the live context, if any
    [[nodiscard]] virtual EngineInfo info() const = 0;
};

// Explicit acknowledgement required to construct a broken-mode engine.
struct UnsafeBrokenIsolationConsent {
    explicit UnsafeBrokenIsolationConsent() = default;
};

// Loads the model once. mode must be clean or shared; broken throws
// std::invalid_argument. Throws std::runtime_error when loading fails.
[[nodiscard]] std::unique_ptr<ConversationEngine>
open_conversation_engine(const EngineOptions& options, IsolationMode mode);

// DELIBERATELY UNSAFE positive-control engine. Never reachable from generate.
[[nodiscard]] std::unique_ptr<ConversationEngine>
open_unsafe_broken_conversation_engine(const EngineOptions& options,
                                       UnsafeBrokenIsolationConsent consent);

} // namespace quantleak

#endif
