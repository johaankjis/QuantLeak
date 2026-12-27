// Without arguments, runs checks that need neither model weights nor a GPU.
// With "cpu MODEL" or "cuda MODEL", runs the real model on that backend.

#include "llama_support.hpp"
#include "quantleak/conversation.hpp"
#include "quantleak/execution.hpp"
#include "quantleak/inference.hpp"

#include "../check.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

using namespace quantleak;
using namespace quantleak::detail;

namespace {

template <typename Expected, typename Action>
std::string thrown(Action&& action) {
    try {
        action();
    } catch (const Expected& error) {
        return error.what();
    } catch (const std::exception& error) {
        std::cout << "  unexpected exception: " << error.what() << '\n';
    }
    return {};
}

// Follows the formats of the pinned llama.cpp (src/llama-model.cpp).
constexpr std::string_view cuda_load_log =
    "load_tensors: layer   0 assigned to device CPU, is_swa = 0\n"
    "load_tensors: layer   1 assigned to device CUDA0, is_swa = 0\n"
    "load_tensors: layer   2 assigned to device CUDA0, is_swa = 0\n"
    "load_tensors: offloading output layer to GPU\n"
    "load_tensors: offloading 1 repeating layers to GPU\n"
    "load_tensors: offloaded 2/3 layers to GPU\n"
    "load_tensors:   CPU_Mapped model buffer size =   604.15 MiB\n"
    "load_tensors:        CUDA0 model buffer size =  1024.50 MiB\n"
    "....\n";

void layer_log_parsing() {
    const auto parses = [](std::string_view log, std::uint32_t offloaded, std::uint32_t total) {
        const auto result = parse_layer_offload(log);
        return result && result->offloaded == offloaded && result->offloadable == total;
    };
    check(parses(cuda_load_log, 2, 3), "layer counts in a full load log");
    check(parses("offloaded 37/37 layers to GPU", 37, 37), "no prefix or newline");
    check(parses("...load_tensors: offloaded 0/29 layers to GPU\n", 0, 29), "zero layers");
    check(parses("offloaded 1/9 layers to GPU\noffloaded x/9 layers to GPU\n", 1, 9),
          "a malformed line does not replace a valid one");
    check(parses("offloaded 1/9 layers to GPU\noffloaded 2/9 layers to GPU\n", 2, 9),
          "the last report wins");
    for (const std::string_view log :
         {"", "load_tensors: offloading 28 repeating layers to GPU\n", "offloaded ", "offloaded 20",
          "offloaded 20/", "offloaded 20/37", "offloaded 20/37 layers to", "offloaded /37 layers to GPU",
          "offloaded -1/37 layers to GPU", "offloaded 20 / 37 layers to GPU",
          "offloaded 99999999999/37 layers to GPU"}) {
        check(!parse_layer_offload(log), "no layer counts in '" + std::string(log) + "'");
    }
}

void corroboration_parsing() {
    check(count_layer_assignments(cuda_load_log, "CUDA0") == 2 &&
              count_layer_assignments(cuda_load_log, "CPU") == 1 &&
              count_layer_assignments(cuda_load_log, "CUDA1") == 0,
          "layer assignments per device");
    check(count_layer_assignments("layer 3 assigned to device CUDA10, is_swa = 0", "CUDA1") == 0,
          "device names match exactly");
    check(parse_buffer_size(cuda_load_log, "CUDA0", "model") == "1024.50", "model buffer size");
    check(!parse_buffer_size(cuda_load_log, "CUDA0", "KV"), "missing KV buffer");
    check(!parse_buffer_size(cuda_load_log, "CPU", "model"), "CPU_Mapped is not CPU");
    check(parse_buffer_size("llama_kv_cache:      CUDA0 KV buffer size =    56.00 MiB\n", "CUDA0",
                            "KV") == "56.00",
          "KV buffer size");
    check(!parse_buffer_size("x:      CUDA0 KV buffer size =", "CUDA0", "KV") &&
              !parse_buffer_size("x:      CUDA0 KV buffer size =  12.0", "CUDA0", "KV"),
          "truncated buffer line");
}

void flash_attention() {
    using enum FlashAttention;
    constexpr std::string_view on = "resolve_fused_ops: Flash Attention enabled\n";
    constexpr std::string_view off =
        "resolve_fused_ops: Flash Attention not supported, set to disabled\n";
    check(resolve_flash_attention(automatic, on) == true, "auto resolved to enabled");
    check(resolve_flash_attention(automatic, off) == false, "auto resolved to disabled");
    check(!resolve_flash_attention(automatic, ""), "auto without a report is unknown");
    check(!resolve_flash_attention(automatic, "Flash Attention over K/V rows enabled\n"),
          "another fused operation is not flash attention");
    check(resolve_flash_attention(enabled, "") == true &&
              resolve_flash_attention(disabled, "") == false,
          "explicit settings");
    check(resolve_flash_attention(enabled,
                                  "flash_attn is not compatible with Grok - forcing off\n") == false,
          "forced off by llama.cpp");
}

void placement_decision() {
    struct Case {
        std::string_view name;
        ExecutionOptions options;
        std::optional<LayerOffload> reported;
        bool verified;
    };
    const ExecutionOptions cpu;
    const ExecutionOptions all{.backend = quantleak::Backend::cuda};
    const auto layers = [](std::uint32_t count) {
        return ExecutionOptions{.backend = quantleak::Backend::cuda, .gpu_layers = count};
    };
    for (const Case& c : {
             Case{"cuda all, full", all, LayerOffload{37, 37}, true},
             Case{"cuda all, partial", all, LayerOffload{36, 37}, false},
             Case{"cuda all, none", all, LayerOffload{0, 37}, false},
             Case{"cuda all, not reported", all, std::nullopt, false},
             Case{"cuda all, no offloadable layer", all, LayerOffload{0, 0}, false},
             Case{"cuda all, inconsistent", all, LayerOffload{38, 37}, false},
             Case{"cuda 20, exact", layers(20), LayerOffload{20, 37}, true},
             Case{"cuda 1, exact", layers(1), LayerOffload{1, 37}, true},
             Case{"cuda 20, fewer", layers(20), LayerOffload{19, 37}, false},
             Case{"cuda 20, more", layers(20), LayerOffload{37, 37}, false},
             Case{"cuda 20, none", layers(20), LayerOffload{0, 37}, false},
             Case{"cuda 20, not reported", layers(20), std::nullopt, false},
             Case{"cuda 99 of 37, clamped", layers(99), LayerOffload{37, 37}, true},
             Case{"cuda 99 of 37, fewer", layers(99), LayerOffload{36, 37}, false},
             Case{"cpu, not reported", cpu, std::nullopt, true},
             Case{"cpu, none", cpu, LayerOffload{0, 37}, true},
             Case{"cpu, offloaded", cpu, LayerOffload{1, 37}, false},
         }) {
        // The load log's per-layer assignments agree with the reported count.
        const std::optional<std::uint32_t> assigned =
            c.reported && c.options.backend == quantleak::Backend::cuda
                ? std::optional<std::uint32_t>(c.reported->offloaded)
                : std::nullopt;
        const PlacementCheck result = check_placement(c.options, c.reported, assigned);
        check(result.verified == c.verified && !result.detail.empty(), c.name);
    }
    check(!check_placement(all, LayerOffload{37, 37}, 0u).verified,
          "cuda: reported offload without GPU layer assignments is not verified");
    check(!check_placement(all, LayerOffload{37, 37}, 36u).verified,
          "cuda: fewer GPU layer assignments than reported is not verified");
    check(!check_placement(all, LayerOffload{37, 37}).verified,
          "cuda: missing assignment count is not verified");
    check(check_placement(layers(20), LayerOffload{20, 37}, 20u).verified,
          "cuda: matching assignments verify");
    check(check_placement(layers(20), LayerOffload{19, 37}).detail.find("19/37") !=
              std::string::npos,
          "the detail names the reported counts");
}

void parameters() {
    ggml_backend_dev_t none[] = {nullptr};
    const llama_model_params cpu_model = make_model_params({}, none);
    check(cpu_model.n_gpu_layers == 0, "cpu: no GPU layers");
    check(cpu_model.devices == none, "cpu: explicit empty device list, not every device");
    const llama_context_params cpu_context = make_context_params({}, {.n_ctx = 128}, 3);
    check(!cpu_context.offload_kqv && !cpu_context.op_offload, "cpu: nothing is offloaded");
    check(cpu_context.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO, "cpu: automatic flash attention");
    check(cpu_context.n_ctx == 128 && cpu_context.n_seq_max == 1 && cpu_context.n_threads == 3 &&
              cpu_context.n_threads_batch == 3 && !cpu_context.kv_unified,
          "context shape and threads");
    check(cpu_context.type_k == GGML_TYPE_F16 && cpu_context.type_v == GGML_TYPE_F16 &&
              ExecutionReport{}.kv_cache_type == ggml_type_name(GGML_TYPE_F16),
          "KV cache type agrees with the report");

    ExecutionOptions cuda{.backend = quantleak::Backend::cuda, .main_gpu = 1};
    const llama_model_params all = make_model_params(cuda, none);
    check(all.n_gpu_layers < 0, "cuda: all layers");
    check(all.split_mode == LLAMA_SPLIT_MODE_NONE && all.main_gpu == 1, "cuda: one main GPU");
    cuda.gpu_layers = 20;
    check(make_model_params(cuda, none).n_gpu_layers == 20, "cuda: requested layer count");
    const llama_context_params context =
        make_context_params(cuda, {.n_ctx = 256, .n_seq_max = 2, .kv_unified = true}, 0);
    check(context.offload_kqv && context.op_offload, "cuda: KV cache and operations are offloaded");
    check(context.n_seq_max == 2 && context.kv_unified &&
              context.n_threads == llama_context_default_params().n_threads,
          "cuda: shape and default threads");
    cuda.flash_attention = FlashAttention::enabled;
    check(make_context_params(cuda, {}, 0).flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED,
          "flash attention enabled");
    cuda.flash_attention = FlashAttention::disabled;
    check(make_context_params(cuda, {}, 0).flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED,
          "flash attention disabled");
}

void availability(const char* unrelated_file) {
#if defined(QUANTLEAK_EXPECT_CUDA)
    check(backend_compiled(quantleak::Backend::cuda), "CUDA build reports the CUDA backend");
#else
    check(!backend_compiled(quantleak::Backend::cuda), "CPU build reports no CUDA backend");
    GenerationOptions generation;
    generation.model_path = unrelated_file; // never parsed
    generation.prompt = "Hello";
    generation.execution.backend = quantleak::Backend::cuda;
    check(!thrown<BackendUnavailable>([&] { (void)generate(generation); }).empty(),
          "generation on an unavailable backend fails");
    EngineOptions engine;
    engine.model_path = unrelated_file;
    engine.execution.backend = quantleak::Backend::cuda;
    check(!thrown<BackendUnavailable>([&] {
               (void)open_conversation_engine(engine, IsolationMode::clean);
           }).empty(),
          "an engine on an unavailable backend fails");
#endif
    check(!thrown<BackendUnavailable>([] { require_cuda_device(0, 0); }).empty(), "no CUDA device");
    check(!thrown<BackendUnavailable>([] { require_cuda_device(1, 1); }).empty(),
          "main GPU out of range");
    require_cuda_device(2, 1);
    check(true, "main GPU in range");

    GenerationOptions invalid;
    invalid.model_path = unrelated_file;
    invalid.prompt = "Hello";
    invalid.execution.gpu_layers = 4;
    check(!thrown<std::invalid_argument>([&] { (void)generate(invalid); }).empty(),
          "generation validates execution options");
    ExecutionOptions many{.backend = quantleak::Backend::cuda, .gpu_layers = 4097};
    check(!thrown<std::invalid_argument>([&] { validate_execution_options(many); }).empty(),
          "layer count above the maximum");
}

void record_message(ggml_log_level, const char* text, void* data) {
    *static_cast<std::string*>(data) += text;
}

void log_capture() {
    ggml_log_callback original = nullptr;
    void* original_data = nullptr;
    llama_log_get(&original, &original_data);

    std::string forwarded;
    llama_log_set(record_message, &forwarded);
    const auto log = [](const char* text) { // as llama.cpp does
        ggml_log_callback callback = nullptr;
        void* data = nullptr;
        llama_log_get(&callback, &data);
        callback(GGML_LOG_LEVEL_INFO, text, data);
    };
    try {
        const LogCapture capture;
        log("one ");
        std::thread([&] { log("other "); }).join();
        log("two");
        check(capture.text() == "one two", "only the capturing thread is recorded");
        throw std::runtime_error("load failed");
    } catch (const std::runtime_error&) {
    }
    check(forwarded == "one other two", "every message is forwarded");
    ggml_log_callback restored = nullptr;
    void* restored_data = nullptr;
    llama_log_get(&restored, &restored_data);
    check(restored == record_message && restored_data == &forwarded,
          "the previous callback is restored, also after an exception");
    {
        const LogCapture capture;
        check(capture.text().empty(), "a new capture starts empty");
    }
    llama_log_set(original, original_data);
}

void check_common(const ExecutionReport& report, const ExecutionOptions& options,
                  const std::string& name) {
    std::cout << "  " << name << " evidence: " << report.offload_evidence << '\n';
    check(report.requested.backend == options.backend &&
              report.requested.gpu_layers == options.gpu_layers,
          name + ": requested options");
    check(report.backend == to_string(options.backend), name + ": backend");
    check(report.cuda_compiled == backend_compiled(quantleak::Backend::cuda),
          name + ": compiled backends");
    check(report.model_layers && *report.model_layers > 0, name + ": model layers");
    check(!report.offload_evidence.empty(), name + ": evidence");
    check(report.flash_attention_resolved.has_value(), name + ": flash attention was resolved");
}

void check_cpu(const ExecutionReport& report, const std::string& name) {
    check_common(report, {}, name);
    check(report.offloaded_layers.value_or(0) == 0 && !report.gpu_device && report.devices.empty(),
          name + ": nothing offloaded");
    check(!report.kv_cache_offloaded, name + ": KV cache in host memory");
}

void check_cuda(const ExecutionReport& report, const ExecutionOptions& options,
                const std::string& name) {
    check_common(report, options, name);
    check(report.offloaded_layers && report.offloadable_layers &&
              *report.offloaded_layers ==
                  options.gpu_layers.value_or(*report.offloadable_layers),
          name + ": requested layers offloaded");
    check(report.gpu_device && report.devices.size() == 1 &&
              report.devices.front().name == *report.gpu_device,
          name + ": device");
    check(report.kv_cache_offloaded, name + ": KV cache on the GPU");
}

MeasuredGeneration run_generation(const std::filesystem::path& model,
                                  const ExecutionOptions& execution) {
    GenerationOptions options;
    options.model_path = model;
    options.prompt = "Reply with one word.";
    options.max_tokens = 4;
    options.context_length = 256;
    options.execution = execution;
    return generate_measured(options);
}

EngineInfo run_engine(const std::filesystem::path& model, const ExecutionOptions& execution) {
    EngineOptions options;
    options.model_path = model;
    options.context_length = 256;
    options.execution = execution;
    const auto engine = open_conversation_engine(options, IsolationMode::clean);
    TurnRequest request;
    request.messages = {{MessageRole::user, "Reply with one word."}};
    request.max_tokens = 4;
    const TurnRecord turn = engine->send(engine->start_conversation(), request);
    check(turn.generated_tokens > 0, "conversation: tokens generated");
    return engine->info();
}

void run_cpu(const std::filesystem::path& model) {
    const MeasuredGeneration generation = run_generation(model, {});
    check(generation.output.generated_tokens > 0, "generation: tokens generated");
    check(generation.backend.name == "cpu", "generation: backend name agrees");
    check_cpu(generation.backend.execution, "generation");
    const EngineInfo info = run_engine(model, {});
    check(info.backend.name == "cpu", "conversation: backend name agrees");
    check_cpu(info.backend.execution, "conversation");

    // The capture must see llama.cpp's own load report on this build too.
    ensure_backend_initialized();
    const LogCapture capture;
    ggml_backend_dev_t none[] = {nullptr};
    const Model loaded(
        llama_model_load_from_file(model.string().c_str(), make_model_params({}, none)));
    check(loaded != nullptr, "model loads under a capture");
    check(loaded && count_layer_assignments(capture.text(), "CPU") ==
                        static_cast<std::uint32_t>(llama_model_n_layer(loaded.get())) + 1,
          "the load log assigns every layer to the CPU");
}

void run_cuda(const std::filesystem::path& model) {
    ExecutionOptions options{.backend = quantleak::Backend::cuda};
    const MeasuredGeneration full = run_generation(model, options);
    check(full.output.generated_tokens > 0 && full.backend.name == "cuda", "generation on CUDA");
    check_cuda(full.backend.execution, options, "all layers");
    options.gpu_layers = 8;
    check_cuda(run_generation(model, options).backend.execution, options, "partial offload");
    const EngineInfo info = run_engine(model, options);
    check(info.backend.name == "cuda", "conversation: backend name agrees");
    check_cuda(info.backend.execution, options, "conversation");
    options.main_gpu = 1000;
    check(!thrown<BackendUnavailable>([&] { (void)run_generation(model, options); }).empty(),
          "a missing CUDA device is rejected");
    check_cpu(run_generation(model, {}).backend.execution, "cpu in a CUDA build");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3) {
            const std::string_view backend = argv[1];
            backend == "cuda" ? run_cuda(argv[2]) : run_cpu(argv[2]);
        } else {
            layer_log_parsing();
            corroboration_parsing();
            flash_attention();
            placement_decision();
            parameters();
            availability(argv[0]);
            log_capture();
        }
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    return finish();
}
