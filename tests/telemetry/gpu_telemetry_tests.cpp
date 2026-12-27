// Model-free tests of GpuMemorySampler (with mocked providers) and of the real
// runtime-loaded NVML provider on whatever host runs them, with or without a GPU.

#include "../check.hpp"
#include "provider_checks.hpp"
#include "execution_json.hpp"
#include "quantleak/gpu_telemetry.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>

namespace {

using namespace quantleak;
using namespace std::chrono_literals;

struct StepReading {
    std::optional<GpuDeviceReading> device;
    std::optional<std::vector<GpuProcessUsage>> processes;
};

class ScriptedProvider final : public GpuTelemetryProvider {
public:
    std::string source_name = "nvml";
    bool is_available = true;
    std::string unavailable_reason;
    std::optional<std::string> driver = "550.54.15";
    std::optional<GpuDeviceReading> baseline_device;
    std::optional<std::vector<GpuProcessUsage>> baseline_processes;
    std::vector<StepReading> steps;

    std::mutex mutex;
    std::condition_variable cv;
    std::size_t device_calls = 0;
    std::size_t process_calls = 0;
    bool baseline_device_served = false;
    bool baseline_processes_served = false;

    [[nodiscard]] std::string source() const override { return source_name; }

    bool available(std::string& reason) override {
        if (!is_available) {
            reason = unavailable_reason;
            return false;
        }
        reason.clear();
        return true;
    }

    std::optional<std::string> driver_version() override { return driver; }

    std::optional<GpuDeviceReading> device(std::uint32_t) override {
        std::lock_guard<std::mutex> lock(mutex);
        if (!baseline_device_served) {
            baseline_device_served = true;
            return baseline_device;
        }
        const std::size_t idx = device_calls++;
        cv.notify_all();
        if (steps.empty()) {
            return std::nullopt;
        }
        return steps[idx < steps.size() ? idx : steps.size() - 1].device;
    }

    std::optional<std::vector<GpuProcessUsage>> compute_processes(std::uint32_t) override {
        std::lock_guard<std::mutex> lock(mutex);
        if (!baseline_processes_served) {
            baseline_processes_served = true;
            return baseline_processes;
        }
        const std::size_t idx = process_calls++;
        cv.notify_all();
        if (steps.empty()) {
            return std::nullopt;
        }
        return steps[idx < steps.size() ? idx : steps.size() - 1].processes;
    }

    bool wait_for_polls(std::size_t target, std::chrono::milliseconds timeout = 2000ms) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout,
                           [&] { return device_calls >= target && process_calls >= target; });
    }
};

constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

void test_baseline_and_peak_arithmetic_with_other_processes() {
    ScriptedProvider provider;
    provider.baseline_device = GpuDeviceReading{"Tesla T4", "GPU-uuid-1", 16 * kGiB, 14 * kGiB, 2 * kGiB};
    provider.baseline_processes = std::vector<GpuProcessUsage>{
        {100U, 512 * kMiB},
        {200U, 256 * kMiB},
        {4242U, 0ULL}, // self at baseline should not be counted as "other"
    };
    provider.steps = {
        {GpuDeviceReading{"Tesla T4", "GPU-uuid-1", 16 * kGiB, 10 * kGiB, 6 * kGiB},
         std::vector<GpuProcessUsage>{{100U, 512 * kMiB}, {4242U, 4 * kGiB}}},
        {GpuDeviceReading{"Tesla T4", "GPU-uuid-1", 16 * kGiB, 6 * kGiB, 10 * kGiB},
         std::vector<GpuProcessUsage>{{100U, 512 * kMiB}, {4242U, 7 * kGiB}}},
        {GpuDeviceReading{"Tesla T4", "GPU-uuid-1", 16 * kGiB, 11 * kGiB, 5 * kGiB},
         std::vector<GpuProcessUsage>{{100U, 512 * kMiB}, {4242U, 3 * kGiB}}},
    };

    GpuSamplerOptions opts;
    opts.device_index = 0;
    opts.pid = 4242U;
    opts.interval = 5ms;

    GpuMemorySampler sampler(provider, opts);
    sampler.record_baseline();
    sampler.start();
    check(provider.wait_for_polls(3), "waited for 3 polling samples");
    const GpuMemory result = sampler.stop();

    check(result.status == Availability::available, "status available");
    check(result.source == "nvml", "source nvml");
    check(result.sampling == "polled every 5 ms", "sampling string");
    check(result.samples && *result.samples >= 3U, "sample count >= 3");
    check(result.device_index == 0U, "device index");
    check(result.device_name == "Tesla T4", "device name");
    check(result.driver_version == "550.54.15", "driver version");
    check(result.device_total == 16 * kGiB, "device total");
    check(result.device_free_before == 14 * kGiB, "device free before");
    check(result.device_used_before == 2 * kGiB, "device used before");
    check(result.other_processes_before == 2U, "two other compute processes at baseline");
    check(result.other_processes_used_before == 768 * kMiB, "sum of other processes memory");
    check(result.process_attribution == Availability::available, "process attribution available");
    check(result.process_peak_sampled == 7 * kGiB, "process sampled peak");
    check(result.peak_used == result.process_peak_sampled, "peak_used equals process_peak_sampled");
    check(result.device_used_peak_sampled == 10 * kGiB, "device-wide sampled peak");
    check(result.peak_used != result.device_used_peak_sampled,
          "device-wide peak is never reported as process peak");
    check(result.detail.find("lower bound") != std::string::npos,
          "detail states sampled peaks are lower bounds");

    // Verify JSON representation via execution_json.hpp.
    const auto json = gpu_memory_json(result);
    check(json.at("status") == "available", "json status");
    check(json.at("source") == "nvml", "json source");
    check(json.at("sampling") == "polled every 5 ms", "json sampling");
    check(json.at("device_total_bytes") == 16 * kGiB, "json device_total_bytes");
    check(json.at("device_free_before_load_bytes") == 14 * kGiB, "json device_free_before");
    check(json.at("device_used_before_load_bytes") == 2 * kGiB, "json device_used_before");
    check(json.at("process_attribution") == "available", "json process_attribution");
    check(json.at("process_peak_sampled_bytes") == 7 * kGiB, "json process_peak_sampled_bytes");
    check(json.at("device_used_peak_sampled_bytes") == 10 * kGiB,
          "json device_used_peak_sampled_bytes");
    check(json.at("other_processes_before_load") == 2U, "json other_processes_before_load");
    check(json.at("other_processes_used_before_load_bytes") == 768 * kMiB,
          "json other_processes_used_before_load_bytes");
    check(json.at("peak_is_sampled") == true, "json peak_is_sampled is true");

    const GpuMemory roundtrip = decode_gpu_memory(encode_gpu_memory(result));
    check(gpu_memory_json(roundtrip) == json && roundtrip.peak_used == result.peak_used,
          "JSON round-trip preserves all fields");
}

void test_process_attribution_unavailable() {
    // Case 1: driver returns PIDs but with used == nullopt (e.g. container/MIG/vGPU).
    {
        ScriptedProvider provider;
        provider.baseline_device = GpuDeviceReading{"A100-MIG", std::nullopt, 20 * kGiB, 19 * kGiB, 1 * kGiB};
        provider.baseline_processes = std::vector<GpuProcessUsage>{{99U, std::nullopt}};
        provider.steps = {
            {GpuDeviceReading{"A100-MIG", std::nullopt, 20 * kGiB, 12 * kGiB, 8 * kGiB},
             std::vector<GpuProcessUsage>{{99U, std::nullopt}, {777U, std::nullopt}}},
        };

        GpuMemorySampler sampler(provider, GpuSamplerOptions{0, 777U, 5ms});
        sampler.record_baseline();
        sampler.start();
        check(provider.wait_for_polls(2), "waited for unattributed polls");
        const GpuMemory result = sampler.stop();

        check(result.status == Availability::available, "device readings still available");
        check(result.process_attribution == Availability::unavailable,
              "process attribution unavailable when driver omits per-process bytes");
        check(!result.process_peak_sampled.has_value(), "process_peak_sampled is null");
        check(!result.peak_used.has_value(), "peak_used is null, never device-wide");
        check(result.device_used_peak_sampled == 8 * kGiB, "device-wide peak still reported");
        check(result.other_processes_before == 1U, "other process count still recorded");
        check(!result.other_processes_used_before.has_value(),
              "other_processes_used_before is null when unattributed, never 0");
        check(result.detail.find("attribution unavailable") != std::string::npos,
              "detail explains attribution unavailable");

        const auto json = gpu_memory_json(result);
        check(json.at("process_attribution") == "unavailable", "json attribution unavailable");
        check(json.at("process_peak_sampled_bytes").is_null(), "json process peak null");
        check(json.at("device_used_peak_sampled_bytes") == 8 * kGiB, "json device peak present");
        check(json.at("other_processes_used_before_load_bytes").is_null(),
              "json other_processes_used_before_load_bytes null");
    }

    // Case 2: compute_processes() listing itself returns nullopt (unsupported).
    {
        ScriptedProvider provider;
        provider.baseline_device = GpuDeviceReading{"T4", std::nullopt, 16 * kGiB, 15 * kGiB, 1 * kGiB};
        provider.baseline_processes = std::nullopt;
        provider.steps = {
            {GpuDeviceReading{"T4", std::nullopt, 16 * kGiB, 10 * kGiB, 6 * kGiB}, std::nullopt},
        };

        GpuMemorySampler sampler(provider, GpuSamplerOptions{0, 777U, 5ms});
        sampler.record_baseline();
        sampler.start();
        check(provider.wait_for_polls(2), "waited for unsupported process list polls");
        const GpuMemory result = sampler.stop();

        check(result.status == Availability::available, "device readings still available");
        check(result.process_attribution == Availability::unavailable,
              "process attribution unavailable when listing fails");
        check(!result.process_peak_sampled.has_value() && !result.peak_used.has_value(),
              "process peak null");
        check(!result.other_processes_before.has_value() &&
                  !result.other_processes_used_before.has_value(),
              "baseline other processes null when listing unsupported");
        check(result.device_used_peak_sampled == 6 * kGiB, "device peak still reported");
    }
}

void test_zero_other_processes_at_baseline() {
    ScriptedProvider provider;
    provider.baseline_device = GpuDeviceReading{"L4", std::nullopt, 24 * kGiB, 24 * kGiB, 0ULL};
    provider.baseline_processes = std::vector<GpuProcessUsage>{};
    provider.steps = {
        {GpuDeviceReading{"L4", std::nullopt, 24 * kGiB, 18 * kGiB, 6 * kGiB},
         std::vector<GpuProcessUsage>{{55U, 5 * kGiB}}},
    };

    GpuMemorySampler sampler(provider, GpuSamplerOptions{0, 55U, 5ms});
    sampler.record_baseline();
    sampler.start();
    check(provider.wait_for_polls(1), "waited for 1 poll");
    const GpuMemory result = sampler.stop();

    check(result.other_processes_before == 0U, "zero other processes");
    check(result.other_processes_used_before == 0ULL, "zero bytes for zero other processes");
    check(result.process_peak_sampled == 5 * kGiB, "process peak recorded");
}

void test_provider_failures_mid_run_and_all_failures() {
    // Mid-run failure: first two polls succeed, then provider fails.
    {
        ScriptedProvider provider;
        provider.baseline_device = GpuDeviceReading{"T4", std::nullopt, 16 * kGiB, 15 * kGiB, 1 * kGiB};
        provider.baseline_processes = std::vector<GpuProcessUsage>{};
        provider.steps = {
            {GpuDeviceReading{"T4", std::nullopt, 16 * kGiB, 11 * kGiB, 5 * kGiB},
             std::vector<GpuProcessUsage>{{88U, 4 * kGiB}}},
            {GpuDeviceReading{"T4", std::nullopt, 16 * kGiB, 9 * kGiB, 7 * kGiB},
             std::vector<GpuProcessUsage>{{88U, 6 * kGiB}}},
            {std::nullopt, std::nullopt},
        };

        GpuMemorySampler sampler(provider, GpuSamplerOptions{0, 88U, 5ms});
        sampler.record_baseline();
        sampler.start();
        check(provider.wait_for_polls(4), "waited through mid-run failures");
        const GpuMemory result = sampler.stop();

        check(result.status == Availability::available, "status stays available after prior samples");
        check(result.samples == 2U, "only successful device reads increment sample count");
        check(result.device_used_peak_sampled == 7 * kGiB, "device peak from valid samples preserved");
        check(result.process_peak_sampled == 6 * kGiB && result.peak_used == 6 * kGiB,
              "process peak from valid samples preserved");
        check(result.detail.find("device read failure") != std::string::npos,
              "detail notes mid-run device read failures");
    }

    // Complete failure: source is available, but every reading returns nullopt.
    {
        ScriptedProvider provider;
        provider.baseline_device = std::nullopt;
        provider.baseline_processes = std::nullopt;
        provider.steps = {{std::nullopt, std::nullopt}};

        GpuMemorySampler sampler(provider, GpuSamplerOptions{0, 88U, 5ms});
        sampler.record_baseline();
        sampler.start();
        check(provider.wait_for_polls(2), "waited for failing polls");
        const GpuMemory result = sampler.stop();

        check(result.status == Availability::unavailable,
              "status unavailable when source exists but all readings fail");
        check(result.samples == 0U, "zero successful samples");
        check(!result.device_total.has_value() && !result.device_used_peak_sampled.has_value() &&
                  !result.process_peak_sampled.has_value() && !result.peak_used.has_value(),
              "all failed readings stay null, never zero");
        check(result.process_attribution == Availability::unavailable,
              "process attribution unavailable");
        check(result.detail.find("failed") != std::string::npos, "detail reports failure");
    }
}

void test_zero_samples_and_nonzero_device_index() {
    // Baseline succeeded, stop() called without start().
    {
        ScriptedProvider provider;
        provider.baseline_device = GpuDeviceReading{"T4", std::nullopt, 16 * kGiB, 14 * kGiB, 2 * kGiB};
        provider.baseline_processes = std::vector<GpuProcessUsage>{};

        GpuMemorySampler sampler(provider, GpuSamplerOptions{1U, 123U, 50ms});
        sampler.record_baseline();
        const GpuMemory result = sampler.stop();

        check(result.status == Availability::available, "baseline device reading recorded");
        check(result.samples == 0U, "zero polling samples");
        check(result.device_total == 16 * kGiB && result.device_used_before == 2 * kGiB,
              "baseline preserved with zero polling samples");
        check(!result.device_used_peak_sampled.has_value(), "no sampled device peak");
        check(!result.process_peak_sampled.has_value() && !result.peak_used.has_value(),
              "no sampled process peak");
        check(result.process_attribution == Availability::unavailable,
              "process attribution unavailable with zero samples");
        check(result.detail.find("no polling samples") != std::string::npos,
              "detail notes zero polling samples");
        check(result.detail.find("mapping is not verified") != std::string::npos,
              "non-zero device index notes unverified CUDA-to-NVML mapping");
    }

    // start() followed immediately by stop() with a long interval -> deterministically 0 samples.
    {
        ScriptedProvider provider;
        provider.baseline_device = GpuDeviceReading{"T4", std::nullopt, 16 * kGiB, 15 * kGiB, 1 * kGiB};
        provider.baseline_processes = std::vector<GpuProcessUsage>{};

        GpuMemorySampler sampler(provider, GpuSamplerOptions{0U, 123U, 10000ms});
        sampler.record_baseline();
        sampler.start();
        const GpuMemory result = sampler.stop();
        check(result.samples == 0U, "immediate stop yields 0 samples without blocking 10s");
        check(!result.device_used_peak_sampled.has_value() && !result.peak_used.has_value(),
              "peaks remain null on 0 samples");
    }
}

void test_unavailable_provider() {
    {
        ScriptedProvider provider;
        provider.is_available = false;
        provider.unavailable_reason = "mock library missing";

        GpuMemorySampler sampler(provider, GpuSamplerOptions{0U, 123U, 50ms});
        sampler.record_baseline();
        sampler.start();
        const GpuMemory result = sampler.stop();

        check(result.status == Availability::unsupported,
              "unavailable provider reports unsupported");
        check(result.process_attribution == Availability::unsupported,
              "process attribution unsupported when no source loaded");
        check(result.source.empty(), "source empty when no source could be loaded");
        check(result.detail == "mock library missing", "unavailable reason propagated");
        check(!result.peak_used.has_value() && !result.device_total.has_value() &&
                  !result.samples.has_value(),
              "all readings null");
    }
}

// The dynamic-linker paths that need no NVML, on every host.
void test_nvml_library_absent_or_foreign() {
    const auto absent = make_nvml_provider(dynamic_nvml_loader("libquantleak-absent-nvml.so.1"));
    check_unavailable_nvml_provider(*absent, "absent library",
                                    "failed to load libquantleak-absent-nvml.so.1: ");

    // Loads, but is not NVML.
    const auto foreign = make_nvml_provider(dynamic_nvml_loader("libc.so.6"));
    check_unavailable_nvml_provider(*foreign, "foreign library",
                                    "libc.so.6 is missing required NVML entry points");
}

// Asks NVML directly, independently of the provider, whether this host has a usable GPU.
bool host_has_nvml_device() {
    void* library = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (library == nullptr) {
        return false;
    }
    const auto init = reinterpret_cast<int (*)()>(dlsym(library, "nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<int (*)()>(dlsym(library, "nvmlShutdown"));
    const auto count =
        reinterpret_cast<int (*)(unsigned int*)>(dlsym(library, "nvmlDeviceGetCount_v2"));
    bool found = false;
    if (init != nullptr && shutdown != nullptr && count != nullptr && init() == 0) {
        unsigned int devices = 0;
        found = count(&devices) == 0 && devices > 0;
        shutdown();
    }
    dlclose(library);
    return found;
}

void test_real_nvml_provider_matches_host() {
    const bool expected = host_has_nvml_device();
    std::cout << "host NVML device: " << (expected ? "present" : "absent") << '\n';
    const auto nvml = make_nvml_provider();
    check(nvml != nullptr, "make_nvml_provider returns non-null");
    std::string reason;
    check(nvml->available(reason) == expected,
          "real NVML provider availability matches NVML queried directly");
    if (expected) {
        check_available_nvml_provider(*nvml, "real NVML");
    } else {
        check_unavailable_nvml_provider(*nvml, "real NVML", "");
    }
}

} // namespace

int main() {
    test_baseline_and_peak_arithmetic_with_other_processes();
    test_process_attribution_unavailable();
    test_zero_other_processes_at_baseline();
    test_provider_failures_mid_run_and_all_failures();
    test_zero_samples_and_nonzero_device_index();
    test_unavailable_provider();
    test_nvml_library_absent_or_foreign();
    test_real_nvml_provider_matches_host();
    return finish();
}
