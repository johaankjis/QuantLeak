#ifndef QUANTLEAK_EXECUTION_HPP
#define QUANTLEAK_EXECUTION_HPP

// Execution backend selection and the record of how inference actually ran.
// Normative semantics: docs/milestones/m4a-contract.md, section "Execution
// backend". Frozen shared interface for Milestone 4A.

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace quantleak {

enum class Backend { cpu, cuda };

[[nodiscard]] constexpr std::string_view to_string(Backend backend) noexcept {
    return backend == Backend::cuda ? "cuda" : "cpu";
}

[[nodiscard]] constexpr std::optional<Backend> parse_backend(std::string_view text) noexcept {
    if (text == "cpu") {
        return Backend::cpu;
    }
    if (text == "cuda") {
        return Backend::cuda;
    }
    return std::nullopt;
}

enum class FlashAttention { automatic, enabled, disabled };

[[nodiscard]] constexpr std::string_view to_string(FlashAttention value) noexcept {
    switch (value) {
    case FlashAttention::automatic: return "auto";
    case FlashAttention::enabled: return "enabled";
    case FlashAttention::disabled: return "disabled";
    }
    return "unknown";
}

struct ExecutionOptions {
    Backend backend = Backend::cpu;
    // Layers to offload with the CUDA backend; empty means every layer. Must be
    // empty with the CPU backend.
    std::optional<std::uint32_t> gpu_layers;
    std::uint32_t main_gpu = 0; // index among CUDA devices
    FlashAttention flash_attention = FlashAttention::automatic;
};

// One ggml backend device as seen by this process.
struct DeviceSnapshot {
    std::string name;
    std::string description;
    std::string type; // "cpu", "gpu", "igpu" or "accel"
    std::optional<std::uint64_t> memory_total;
    std::optional<std::uint64_t> memory_free_before_load;
    std::optional<std::uint64_t> memory_free_after_load;
};

// How a model load and its contexts actually executed. A successful CUDA
// request always carries offload evidence; otherwise inference fails with
// OffloadVerificationFailed instead of silently running on the CPU.
struct ExecutionReport {
    ExecutionOptions requested;
    std::string backend = "cpu"; // backend that executed the offloaded layers
    bool cuda_compiled = false;  // this binary contains the CUDA backend
    std::optional<std::uint32_t> model_layers;      // llama_model_n_layer
    std::optional<std::uint32_t> offloadable_layers; // as reported by llama.cpp at load
    std::optional<std::uint32_t> offloaded_layers;   // as reported by llama.cpp at load
    std::optional<std::string> gpu_device;           // device name the layers went to
    bool kv_cache_offloaded = false;
    std::optional<bool> flash_attention_resolved;    // empty when not determinable
    std::string kv_cache_type = "f16";
    std::string offload_evidence; // how the placement above was established
    std::vector<DeviceSnapshot> devices;
};

// True when this binary was built with the backend.
[[nodiscard]] bool backend_compiled(Backend backend) noexcept;

// The requested backend is not in this build, or no usable device exists.
class BackendUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// GPU execution was requested but the requested placement could not be confirmed.
class OffloadVerificationFailed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Validates option combinations that do not depend on hardware. Throws
// std::invalid_argument, e.g. for gpu_layers with the CPU backend.
void validate_execution_options(const ExecutionOptions& options);

} // namespace quantleak

#endif
