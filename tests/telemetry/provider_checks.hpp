#ifndef QUANTLEAK_TESTS_PROVIDER_CHECKS_HPP
#define QUANTLEAK_TESTS_PROVIDER_CHECKS_HPP

// What every NVML provider must satisfy, given whether it can be used. Shared by the
// fake-library tests and the real provider, so a GPU host is held to the same rules.

#include "../check.hpp"
#include "quantleak/gpu_telemetry.hpp"

#include <chrono>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>

// expected_reason: required start of the reason; empty accepts any non-empty reason.
inline void check_unavailable_nvml_provider(quantleak::GpuTelemetryProvider& provider,
                                            const std::string& name,
                                            const std::string& expected_reason) {
    using namespace quantleak;
    const std::string label = name + ": ";
    std::string reason;
    check(!provider.available(reason), label + "reports available()==false");
    check(!reason.empty() && reason.starts_with(expected_reason), label + "reason: " + reason);
    check(provider.source() == "nvml", label + "source is nvml");
    check(!provider.driver_version().has_value(), label + "driver_version nullopt");
    check(!provider.cuda_driver_version().has_value(), label + "cuda_driver_version nullopt");
    check(!provider.device(0).has_value(), label + "device(0) nullopt");
    check(!provider.compute_processes(0).has_value(), label + "compute_processes nullopt");

    GpuMemorySampler sampler(provider, GpuSamplerOptions{0U, 0U, std::chrono::milliseconds{50}});
    sampler.record_baseline();
    sampler.start();
    const GpuMemory sampled = sampler.stop();
    check(sampled.status == Availability::unsupported, label + "sampler reports unsupported");
    check(sampled.detail == reason, label + "sampler detail preserves the reason");
    check(!sampled.peak_used.has_value() && !sampled.device_total.has_value(),
          label + "sampler readings are null");
}

inline void check_available_nvml_provider(quantleak::GpuTelemetryProvider& provider,
                                          const std::string& name) {
    using namespace quantleak;
    const std::string label = name + ": ";
    std::string reason = "stale";
    check(provider.available(reason), label + "reports available()==true");
    check(reason.empty(), label + "no unavailable reason");
    check(provider.source() == "nvml", label + "source is nvml");
    const auto driver = provider.driver_version();
    check(driver && !driver->empty(), label + "driver version present");
    const auto cuda = provider.cuda_driver_version();
    check(cuda && *cuda >= 1000, label + "CUDA driver version present in NVML encoding");

    const auto device = provider.device(0);
    check(device.has_value(), label + "device 0 present");
    if (device) {
        check(!device->name.empty(), label + "device 0 named");
        check(device->uuid && !device->uuid->empty(), label + "device 0 UUID present");
        check(device->total > 0, label + "device 0 total memory nonzero");
        check(device->used <= device->total && device->free <= device->total,
              label + "used and free memory within total");
        // "00000000:00:04.0"
        check(device->pci_bus_id && device->pci_bus_id->size() == 16 &&
                  device->pci_bus_id->at(8) == ':' && device->pci_bus_id->at(11) == ':' &&
                  device->pci_bus_id->at(14) == '.',
              label + "PCI bus id in NVML form");
        check(device->compute_capability_major && *device->compute_capability_major > 0 &&
                  device->compute_capability_minor,
              label + "compute capability present");
    }
    constexpr std::uint32_t no_such_device = std::numeric_limits<std::uint32_t>::max();
    check(!provider.device(no_such_device).has_value(), label + "nonexistent device is nullopt");
    check(!provider.compute_processes(no_such_device).has_value(),
          label + "processes of a nonexistent device are nullopt");

    // No process has this PID, so nothing may be attributed to it.
    constexpr std::uint32_t no_such_pid = std::numeric_limits<std::uint32_t>::max();
    GpuMemorySampler sampler(provider,
                             GpuSamplerOptions{0U, no_such_pid, std::chrono::milliseconds{5}});
    sampler.record_baseline();
    sampler.start();
    std::this_thread::sleep_for(std::chrono::milliseconds{500});
    const GpuMemory sampled = sampler.stop();
    check(sampled.status == Availability::available, label + "sampler reports available");
    check(sampled.samples && *sampled.samples > 0, label + "sampler collected samples");
    check(sampled.driver_version == driver, label + "sampler driver version matches");
    check(device && sampled.device_name == device->name && sampled.device_total == device->total,
          label + "sampler device matches");
    check(sampled.device_used_peak_sampled.has_value(), label + "device-wide peak sampled");
    // Listing may be unsupported (some vGPUs); then the count is null, never zero.
    check(sampled.other_processes_before.has_value() == provider.compute_processes(0).has_value(),
          label + "baseline process count present exactly when listing is supported");
    check(sampled.process_attribution == Availability::unavailable && !sampled.peak_used,
          label + "no memory attributed to a process that is not on the GPU");
}

#endif
