// Model-free tests of the frozen Milestone 4A interfaces: option validation,
// the execution and GPU memory JSON forms and their round trips.

#include "execution_json.hpp"
#include "quantleak/execution.hpp"
#include "quantleak/telemetry.hpp"

#include "../check.hpp"

#include <stdexcept>

using namespace quantleak;

namespace {

bool rejects(const ExecutionOptions& options) {
    try {
        validate_execution_options(options);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void options() {
    check(backend_compiled(Backend::cpu), "CPU backend is always compiled");
#if defined(QUANTLEAK_EXPECT_CUDA)
    check(backend_compiled(Backend::cuda), "CUDA build reports the CUDA backend");
#endif
    check(!rejects({}), "default CPU options are valid");
    check(rejects({Backend::cpu, 4u}), "GPU layers with the CPU backend are rejected");
    check(rejects({Backend::cpu, std::nullopt, 1}), "a main GPU with the CPU backend is rejected");
    check(rejects({Backend::cuda, 0u}), "zero GPU layers are rejected");
    check(!rejects({Backend::cuda, 12u}) && !rejects({Backend::cuda}), "CUDA layer counts");
    check(parse_backend("cuda") == Backend::cuda && !parse_backend("CUDA"), "backend names");
}

void execution_round_trip() {
    ExecutionReport report;
    report.requested = {Backend::cuda, 20u, 0, FlashAttention::automatic};
    report.backend = "cuda";
    report.cuda_compiled = true;
    report.model_layers = 36;
    report.offloadable_layers = 37;
    report.offloaded_layers = 20;
    report.gpu_device = "CUDA0";
    report.kv_cache_offloaded = true;
    report.flash_attention_resolved = true;
    report.offload_evidence = "llama.cpp load log: offloaded 20/37 layers to GPU";
    report.devices.push_back({"CUDA0", "Test GPU", "gpu", 16ull << 30, 15ull << 30, 10ull << 30});
    const auto json = execution_report_json(report);
    check(json.at("offload") == "partial", "partial offload is labelled");
    check(json.at("requested").at("gpu_layers") == 20, "requested layers");
    const ExecutionReport back = decode_execution_report(encode_execution_report(report));
    check(execution_report_json(back) == json, "execution report round trip");

    ExecutionReport cpu;
    const auto cpu_json = execution_report_json(cpu);
    check(cpu_json.at("offload") == "none" && cpu_json.at("requested").at("gpu_layers").is_null() &&
              cpu_json.at("offloaded_layers").is_null(),
          "CPU report has no offload and no fabricated layer counts");
    ExecutionReport all = report;
    all.requested.gpu_layers.reset();
    all.offloaded_layers = 37;
    check(execution_report_json(all).at("requested").at("gpu_layers") == "all" &&
              execution_report_json(all).at("offload") == "full",
          "all layers requested and offloaded");
    ExecutionReport unknown = report;
    unknown.offloaded_layers.reset();
    check(execution_report_json(unknown).at("offload").is_null(),
          "unknown placement is null, never assumed");
}

void gpu_memory_round_trip() {
    GpuMemory none;
    const auto none_json = gpu_memory_json(none);
    check(none_json.at("status") == "unavailable" && none_json.at("device_total_bytes").is_null() &&
              none_json.at("process_peak_sampled_bytes").is_null() &&
              none_json.at("peak_is_sampled") == true,
          "absent readings are null, not zero");

    GpuMemory memory;
    memory.status = Availability::available;
    memory.detail = "NVML";
    memory.source = "nvml";
    memory.sampling = "polled every 50 ms";
    memory.samples = 40;
    memory.device_index = 0;
    memory.device_name = "Test GPU";
    memory.driver_version = "999.1";
    memory.device_total = 16ull << 30;
    memory.device_free_before = 15ull << 30;
    memory.device_used_before = 1ull << 30;
    memory.process_attribution = Availability::available;
    memory.process_peak_sampled = 6ull << 30;
    memory.peak_used = memory.process_peak_sampled;
    memory.device_used_peak_sampled = 7ull << 30;
    memory.other_processes_before = 1;
    memory.other_processes_used_before = 512ull << 20;
    const GpuMemory back = decode_gpu_memory(encode_gpu_memory(memory));
    check(gpu_memory_json(back) == gpu_memory_json(memory) && back.peak_used == memory.peak_used,
          "GPU memory round trip");
    bool threw = false;
    try {
        (void)decode_gpu_memory(R"({"status":"maybe"})");
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "malformed GPU memory is rejected");
}

} // namespace

int main() {
    options();
    execution_round_trip();
    gpu_memory_round_trip();
    return finish();
}
