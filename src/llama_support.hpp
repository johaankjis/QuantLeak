#ifndef QUANTLEAK_LLAMA_SUPPORT_HPP
#define QUANTLEAK_LLAMA_SUPPORT_HPP

// Private helpers over the pinned llama.cpp C API, shared by single generation
// (inference.cpp) and the conversation engine (conversation.cpp).

#include "quantleak/inference.hpp"

#include <llama.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace quantleak::detail {

template <auto Free>
struct Deleter {
    template <typename T>
    void operator()(T* resource) const noexcept {
        Free(resource);
    }
};

using Model = std::unique_ptr<llama_model, Deleter<llama_model_free>>;
using Context = std::unique_ptr<llama_context, Deleter<llama_free>>;
using Batch = std::unique_ptr<llama_batch_ext, Deleter<llama_batch_ext_free>>;
using Sampler = std::unique_ptr<llama_sampler, Deleter<llama_sampler_free>>;

// llama.cpp can let C++ exceptions of any type escape its C API. Translate them
// so that std::invalid_argument always refers to the caller's options.
template <typename Function>
auto guarded(const char* action, Function&& function) {
    try {
        return function();
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(action) + ": " + error.what());
    }
}

// Initializes the process-wide llama.cpp backend once. It lives until exit.
void ensure_backend_initialized();

// Each throws std::invalid_argument for a value outside the documented range.
void validate_model_path(const std::filesystem::path& path);
void validate_context_length(std::uint32_t context_length);
void validate_seed(std::uint32_t seed);
void validate_threads(std::uint32_t threads);

// Captures what llama.cpp logs on the constructing thread, and forwards every
// message to the callback that was installed before, which it restores. The
// callback is process-wide, so captures on different threads wait for each
// other. Must not be nested on one thread.
class LogCapture {
public:
    LogCapture();
    ~LogCapture();
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;

    [[nodiscard]] const std::string& text() const noexcept { return text_; }

private:
    std::lock_guard<std::mutex> lock_;
    ggml_log_callback previous_ = nullptr;
    void* previous_data_ = nullptr;
    std::string text_;
};

// llama.cpp's "offloaded X/Y layers to GPU". Y counts the output layer.
struct LayerOffload {
    std::uint32_t offloaded = 0;
    std::uint32_t offloadable = 0;
};

// These parse the log of one model load or one context creation. Anything
// absent or malformed is empty, never a guess.
[[nodiscard]] std::optional<LayerOffload> parse_layer_offload(std::string_view log);
// Layers, including the output layer, that the log assigns to the device.
[[nodiscard]] std::uint32_t count_layer_assignments(std::string_view log, std::string_view device);
// Size in MiB, as printed, of "<device> <kind> buffer size"; kind is e.g. "KV".
[[nodiscard]] std::optional<std::string>
parse_buffer_size(std::string_view log, std::string_view device, std::string_view kind);
[[nodiscard]] std::optional<bool> resolve_flash_attention(FlashAttention requested,
                                                          std::string_view log);

struct PlacementCheck {
    bool verified = false;
    std::string detail; // what llama.cpp reported and what was expected
};

// Whether the reported layer placement is the requested one. llama.cpp derives
// X in "offloaded X/Y" from the request, so for CUDA the per-layer device
// assignments in the load log (assigned_to_gpu) must also equal X.
[[nodiscard]] PlacementCheck check_placement(const ExecutionOptions& options,
                                             const std::optional<LayerOffload>& reported,
                                             std::optional<std::uint32_t> assigned_to_gpu = {});

// Throws BackendUnavailable unless main_gpu selects one of the CUDA devices.
void require_cuda_device(std::size_t device_count, std::uint32_t main_gpu);

// devices is the null-terminated offload device list; it must outlive the load.
[[nodiscard]] llama_model_params make_model_params(const ExecutionOptions& options,
                                                   ggml_backend_dev_t* devices);

struct LoadedModel {
    Model model;
    ExecutionReport execution; // context fields are set by create_context
};

// Throws BackendUnavailable or OffloadVerificationFailed when the requested
// placement is impossible or not confirmed.
[[nodiscard]] LoadedModel load_model(const std::filesystem::path& path,
                                     const ExecutionOptions& options);

// The template source embedded in the model. Never null; throws without one.
[[nodiscard]] const char* chat_template(const llama_model* model);

[[nodiscard]] std::string apply_chat_template(const char* chat_template,
                                              std::span<const llama_chat_message> messages,
                                              bool add_assistant);

// Tokenizes with special-token parsing. add_special lets the vocabulary add its
// BOS and EOS tokens. Throws when the text yields no tokens.
[[nodiscard]] std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text,
                                                bool add_special);

struct ContextShape {
    std::uint32_t n_ctx = 0;
    std::uint32_t n_seq_max = 1;
    bool kv_unified = false;
};

[[nodiscard]] llama_context_params make_context_params(const ExecutionOptions& options,
                                                       const ContextShape& shape,
                                                       std::uint32_t threads);

// Uses the options in execution.requested and records the KV cache placement
// and flash attention of the new context in execution.
[[nodiscard]] Context create_context(llama_model* model, const ContextShape& shape,
                                     std::uint32_t threads, ExecutionReport& execution);
[[nodiscard]] Batch create_batch(llama_context* context);

// top-k, top-p, temperature, then the distribution sampler seeded with seed.
[[nodiscard]] Sampler create_sampler(std::uint32_t seed);

// Decodes tokens on one sequence at consecutive positions from first_position,
// split to fit the context's batch size. Only the final token produces logits.
void decode(llama_context* context, llama_batch_ext* batch, std::span<const llama_token> tokens,
            llama_seq_id sequence, std::size_t first_position);

[[nodiscard]] llama_token sample(llama_sampler* sampler, llama_context* context);

// render_special makes special tokens such as <think> visible in the text.
void append_piece(const llama_vocab* vocab, llama_token token, bool render_special,
                  std::string& text);

[[nodiscard]] ModelMetadata model_metadata(const llama_model* model);
[[nodiscard]] BackendMetadata backend_metadata(ExecutionReport execution);

} // namespace quantleak::detail

#endif
