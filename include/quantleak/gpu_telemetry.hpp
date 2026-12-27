#ifndef QUANTLEAK_GPU_TELEMETRY_HPP
#define QUANTLEAK_GPU_TELEMETRY_HPP

// GPU memory telemetry. Normative semantics: docs/milestones/m4a-contract.md,
// section "GPU telemetry". Frozen shared interface for Milestone 4A.

#include "quantleak/telemetry.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace quantleak {

struct GpuDeviceReading {
    std::string name;
    std::optional<std::string> uuid;
    std::uint64_t total = 0; // bytes, device-wide
    std::uint64_t free = 0;
    std::uint64_t used = 0;
    // M4B.1a frozen additions (docs/milestones/m4b1a-contract.md section 4).
    std::optional<std::string> pci_bus_id;
    std::optional<std::uint32_t> compute_capability_major;
    std::optional<std::uint32_t> compute_capability_minor;
};

struct GpuProcessUsage {
    std::uint32_t pid = 0;
    std::optional<std::uint64_t> used; // empty when the driver does not attribute memory
};

// A source of GPU readings. Implementations never throw; failures are empty results.
class GpuTelemetryProvider {
public:
    virtual ~GpuTelemetryProvider() = default;
    [[nodiscard]] virtual std::string source() const = 0; // e.g. "nvml"
    // False, with a reason, when the source cannot be used on this system.
    virtual bool available(std::string& reason) = 0;
    virtual std::optional<std::string> driver_version() = 0;
    virtual std::optional<GpuDeviceReading> device(std::uint32_t index) = 0;
    // Compute processes on the device. Empty optional: listing is unsupported.
    virtual std::optional<std::vector<GpuProcessUsage>> compute_processes(std::uint32_t index) = 0;
    // M4B.1a: CUDA version supported by the driver, NVML encoding (13000 = 13.0).
    // Empty when unknown. Default keeps existing providers and fakes compiling.
    virtual std::optional<int> cuda_driver_version() { return std::nullopt; }
    // M4B.1a amendment A2: number of devices the source can see. Empty when unknown or the
    // source is unavailable, so callers can prove a PCI match is unique. Default: unknown.
    virtual std::optional<std::uint32_t> visible_device_count() { return std::nullopt; }
};

// NVML, loaded at run time (libnvidia-ml.so.1), so no build or CUDA dependency.
// Never throws; on a system without NVML the provider reports unavailable.
[[nodiscard]] std::unique_ptr<GpuTelemetryProvider> make_nvml_provider();

struct GpuSamplerOptions {
    std::uint32_t device_index = 0;
    std::uint32_t pid = 0; // process whose attributed memory is tracked
    std::chrono::milliseconds interval{50};
};

// Takes a reading before the model loads, then polls on a background thread
// until stop(). The result is a sampled peak, never an exact maximum.
class GpuMemorySampler {
public:
    GpuMemorySampler(GpuTelemetryProvider& provider, GpuSamplerOptions options);
    ~GpuMemorySampler();
    GpuMemorySampler(const GpuMemorySampler&) = delete;
    GpuMemorySampler& operator=(const GpuMemorySampler&) = delete;

    void record_baseline(); // before model load
    void start();
    [[nodiscard]] GpuMemory stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// M4B.1a: how the NVML provider reaches its shared library. Tests inject one to get
// the same library-present or library-absent behaviour on every host.
struct NvmlLibraryLoader {
    std::string name; // used in unavailable reasons
    // Returns nullptr, with an optional error, when the library cannot be loaded.
    std::function<void*(std::string& error)> open;
    // Returns nullptr when the library does not export the symbol.
    std::function<void*(void* library, const char* symbol)> symbol;
    std::function<void(void* library)> close;
};

// Loads library_name with the system's dynamic linker.
[[nodiscard]] NvmlLibraryLoader dynamic_nvml_loader(std::string library_name);

// make_nvml_provider() with an explicit loader.
[[nodiscard]] std::unique_ptr<GpuTelemetryProvider> make_nvml_provider(NvmlLibraryLoader loader);

} // namespace quantleak

#endif
