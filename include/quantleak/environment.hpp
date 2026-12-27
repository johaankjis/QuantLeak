#ifndef QUANTLEAK_ENVIRONMENT_HPP
#define QUANTLEAK_ENVIRONMENT_HPP

// Environment fingerprint and compatibility. Normative semantics:
// docs/milestones/m4b1a-contract.md, sections 3 and 5 and amendments A1 and A2.

#include "quantleak/build_info.hpp"
#include "quantleak/execution.hpp"
#include "quantleak/gpu_telemetry.hpp"
#include "quantleak/telemetry.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace quantleak {

// Everything capture_environment reads besides its arguments. Tests inject these.
struct EnvironmentSources {
    std::filesystem::path executable = "/proc/self/exe";
    std::optional<std::string> system_info;   // llama_print_system_info
    std::optional<std::string> device_pci_id; // of the ggml CUDA device that will be used
    std::optional<int> cuda_runtime_version;  // cudaRuntimeGetVersion encoding (13000 = 13.0)
    GpuTelemetryProvider* gpu = nullptr;
    bool cuda_compiled = false;
    std::string cuda_toolkit_version = "not_applicable";
    std::string cuda_architectures = "not_applicable";
    std::string gpu_failure; // why the GPU could not be probed at all; empty if it was
};

// Lowercase, eight-digit-domain form, e.g. 00000000:00:04.0. Empty for anything else,
// including the "-vN" ids ggml gives virtual devices.
[[nodiscard]] std::optional<std::string> normalize_pci_bus_id(std::string_view id);

// Never throws for missing sources: they become null or unavailable, which is never
// compatible with anything.
[[nodiscard]] nlohmann::json capture_environment(const BuildInfo& build,
                                                 const HardwareInfo& hardware,
                                                 const OperatingSystemInfo& os,
                                                 const ExecutionOptions& execution,
                                                 const EnvironmentSources& sources);

// Real sources. ggml, CUDA and NVML are only touched in a child process.
[[nodiscard]] nlohmann::json capture_environment(const BuildInfo& build,
                                                 const HardwareInfo& hardware,
                                                 const OperatingSystemInfo& os,
                                                 const ExecutionOptions& execution);

using EnvironmentCapture =
    std::function<nlohmann::json(const BuildInfo&, const HardwareInfo&, const OperatingSystemInfo&,
                                 const ExecutionOptions&)>;

// Runs probe in a forked child and returns its result. Empty, with a reason, when the
// child fails, throws or dies.
[[nodiscard]] std::optional<nlohmann::json>
run_probe_process(const std::function<nlohmann::json()>& probe, std::string& reason);

struct EnvironmentDifference {
    std::string field;
    std::string kind;
    nlohmann::json recorded;
    nlohmann::json current;
};

struct EnvironmentComparison {
    std::vector<EnvironmentDifference> incompatible;
    std::vector<EnvironmentDifference> recorded_changes;
    [[nodiscard]] bool compatible() const noexcept { return incompatible.empty(); }
};

// Inputs are objects containing environment and resolved_execution (Amendment A1).
[[nodiscard]] EnvironmentComparison compare_environment(const nlohmann::json& recorded,
                                                        const nlohmann::json& current);

// `field: recorded X, current Y (kind)`, as scripts/experiments/compat.py prints it.
[[nodiscard]] std::string format_difference(const EnvironmentDifference& difference);

// The strict fields of an environment object. Absent fields stay absent.
[[nodiscard]] nlohmann::json strict_environment(const nlohmann::json& environment);

inline constexpr std::array resolved_execution_fields{
    "backend",    "cuda_compiled",      "offload",
    "offloaded_layers", "offloadable_layers", "gpu_device",
    "kv_cache_type",    "kv_cache_offloaded", "flash_attention_resolved",
};

} // namespace quantleak

#endif
