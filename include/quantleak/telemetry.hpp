#ifndef QUANTLEAK_TELEMETRY_HPP
#define QUANTLEAK_TELEMETRY_HPP

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace quantleak {

enum class Availability {
    available,
    unavailable, // supported here, but the reading failed or was not taken
    unsupported, // no implementation for this platform or backend
};

// One reading of the calling process, in bytes.
struct ProcessMemory {
    Availability status = Availability::unavailable;
    std::string detail; // source when available, reason otherwise
    std::optional<std::uint64_t> resident;
    std::optional<std::uint64_t> resident_anonymous;
    std::optional<std::uint64_t> resident_file; // includes resident pages of a mapped model
    std::optional<std::uint64_t> peak_resident; // since process creation
};

struct GpuMemory {
    Availability status = Availability::unavailable;
    std::string detail;
    // Sampled peak of memory attributed to this process; equal to
    // process_peak_sampled. Never a device-wide value.
    std::optional<std::uint64_t> peak_used;

    // Milestone 4A additions; see docs/milestones/m4a-contract.md.
    std::string source;   // e.g. "nvml"; empty when no source was used
    std::string sampling; // how the peaks were sampled, e.g. "polled every 50 ms"
    std::optional<std::uint32_t> samples;
    std::optional<std::uint32_t> device_index;
    std::optional<std::string> device_name;
    std::optional<std::string> driver_version;
    std::optional<std::uint64_t> device_total;       // capacity
    std::optional<std::uint64_t> device_free_before; // before model load
    std::optional<std::uint64_t> device_used_before; // device-wide, before model load
    Availability process_attribution = Availability::unavailable;
    std::optional<std::uint64_t> process_peak_sampled;     // this process only
    std::optional<std::uint64_t> device_used_peak_sampled; // all processes on the device
    std::optional<std::uint32_t> other_processes_before;   // other compute processes at baseline
    std::optional<std::uint64_t> other_processes_used_before;
};

struct HardwareInfo {
    std::string architecture;
    std::optional<std::string> cpu_model;
    std::optional<std::uint32_t> physical_cores;
    std::optional<std::uint32_t> logical_cpus;
    std::optional<std::uint32_t> usable_cpus; // limited by this process's affinity
    std::optional<std::uint64_t> total_memory;
    std::optional<std::uint64_t> available_memory; // when collected
    std::optional<double> load_average_1m;         // when collected
};

struct OperatingSystemInfo {
    std::string name;
    std::optional<std::string> distribution;
    std::optional<std::string> kernel_release;
};

// None of these throw for a missing or malformed operating system source.
[[nodiscard]] ProcessMemory read_process_memory();
[[nodiscard]] GpuMemory read_gpu_memory(std::string_view backend_name);
[[nodiscard]] HardwareInfo collect_hardware_info();
[[nodiscard]] OperatingSystemInfo collect_operating_system_info();

} // namespace quantleak

#endif
