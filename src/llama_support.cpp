#include "llama_support.hpp"

#include <ggml-backend.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <limits>
#include <optional>
#include <system_error>
#include <utility>

namespace quantleak::detail {
namespace {

void log_errors(ggml_log_level level, const char* text, void*) {
    // GGML_LOG_LEVEL_CONT is numerically above ERROR, so compare exactly.
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

// The backend is process-wide state. Freeing it after each call would pull it
// out from under a concurrent call, so it lives until the process exits.
class Backend {
public:
    static void ensure_initialized() { static const Backend backend; }

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

private:
    Backend() {
        llama_log_set(log_errors, nullptr);
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};

std::optional<std::string> metadata_value(const llama_model* model, const char* key) {
    const std::int32_t length = llama_model_meta_val_str(model, key, nullptr, 0);
    if (length < 0) {
        return std::nullopt;
    }
    std::string value(static_cast<std::size_t>(length) + 1, '\0'); // room for the terminator
    llama_model_meta_val_str(model, key, value.data(), value.size());
    value.pop_back();
    return value;
}

// State of the active LogCapture. The callback gets no user data, so a message
// that another thread is logging while a capture ends never sees a dangling
// pointer, and only the capturing thread's messages are recorded.
std::mutex capture_mutex;
thread_local std::string* capture_text = nullptr;
std::atomic<ggml_log_callback> forward_callback{nullptr};
std::atomic<void*> forward_data{nullptr};

void capture_log(ggml_log_level level, const char* text, void*) {
    if (capture_text != nullptr) {
        try {
            capture_text->append(text);
        } catch (const std::exception&) {
            // An incomplete log can only make verification fail.
        }
    }
    if (const ggml_log_callback forward = forward_callback.load()) {
        forward(level, text, forward_data.load());
    }
}

// Consumes a decimal number at the start of text.
std::optional<std::uint32_t> take_number(std::string_view& text) {
    std::uint32_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{}) {
        return std::nullopt;
    }
    text.remove_prefix(static_cast<std::size_t>(end - text.data()));
    return value;
}

std::vector<ggml_backend_dev_t> cuda_devices() {
    std::vector<ggml_backend_dev_t> devices;
    if (ggml_backend_reg_t registry = ggml_backend_reg_by_name("CUDA")) {
        for (std::size_t i = 0; i < ggml_backend_reg_dev_count(registry); ++i) {
            devices.push_back(ggml_backend_reg_dev_get(registry, i));
        }
    }
    return devices;
}

struct DeviceMemory {
    std::optional<std::uint64_t> total;
    std::optional<std::uint64_t> free;
};

DeviceMemory device_memory(ggml_backend_dev_t device) {
    std::size_t free = 0;
    std::size_t total = 0;
    ggml_backend_dev_memory(device, &free, &total);
    if (total == 0) { // the device has nothing to report
        return {};
    }
    return {total, free};
}

std::string cpu_evidence(const PlacementCheck& placement) {
    return "requested no GPU layers and an empty offload device list; " + placement.detail;
}

// The layer counts are what verifies the placement. The rest corroborates it.
std::string cuda_evidence(const PlacementCheck& placement, std::string_view log,
                          const DeviceSnapshot& device) {
    std::string text = placement.detail + "; corroboration: " +
                       std::to_string(count_layer_assignments(log, device.name)) +
                       " layers assigned to " + device.name + " in the load log, " + device.name +
                       " model buffer ";
    const auto buffer = parse_buffer_size(log, device.name, "model");
    text += buffer ? *buffer + " MiB" : "not reported";
    text += ", device free memory ";
    if (device.memory_free_before_load && device.memory_free_after_load) {
        text += std::to_string(*device.memory_free_before_load) + " bytes before and " +
                std::to_string(*device.memory_free_after_load) + " bytes after load";
    } else {
        text += "not reported";
    }
    return text;
}

} // namespace

void ensure_backend_initialized() {
    Backend::ensure_initialized();
}

void validate_model_path(const std::filesystem::path& model_path) {
    const auto& path = model_path.native();
    if (path.empty()) {
        throw std::invalid_argument("model path must not be empty");
    }
    if (path.find(std::filesystem::path::value_type{}) != path.npos) {
        throw std::invalid_argument("model path must not contain a NUL character");
    }
}

void validate_context_length(std::uint32_t context_length) {
    if (context_length == 0 || context_length > max_context_length) {
        throw std::invalid_argument("context length must be between 1 and " +
                                    std::to_string(max_context_length));
    }
}

void validate_seed(std::uint32_t seed) {
    if (seed > max_seed) {
        throw std::invalid_argument("seed must be at most " + std::to_string(max_seed));
    }
}

void validate_threads(std::uint32_t threads) {
    if (threads > max_threads) {
        throw std::invalid_argument("threads must be at most " + std::to_string(max_threads));
    }
}

LogCapture::LogCapture() : lock_(capture_mutex) {
    llama_log_get(&previous_, &previous_data_);
    forward_data = previous_data_;
    forward_callback = previous_;
    capture_text = &text_;
    llama_log_set(capture_log, nullptr);
}

LogCapture::~LogCapture() {
    llama_log_set(previous_, previous_data_);
    capture_text = nullptr;
}

std::optional<LayerOffload> parse_layer_offload(std::string_view log) {
    constexpr std::string_view prefix = "offloaded ";
    std::optional<LayerOffload> result;
    for (auto at = log.find(prefix); at != log.npos; at = log.find(prefix, at + 1)) {
        std::string_view rest = log.substr(at + prefix.size());
        const auto offloaded = take_number(rest);
        if (!offloaded || !rest.starts_with('/')) {
            continue;
        }
        rest.remove_prefix(1);
        const auto offloadable = take_number(rest);
        if (offloadable && rest.starts_with(" layers to GPU")) {
            result = LayerOffload{*offloaded, *offloadable};
        }
    }
    return result;
}

std::uint32_t count_layer_assignments(std::string_view log, std::string_view device) {
    const std::string needle = " assigned to device " + std::string(device) + ",";
    std::uint32_t count = 0;
    for (auto at = log.find(needle); at != log.npos; at = log.find(needle, at + 1)) {
        ++count;
    }
    return count;
}

std::optional<std::string> parse_buffer_size(std::string_view log, std::string_view device,
                                             std::string_view kind) {
    const std::string needle =
        " " + std::string(device) + " " + std::string(kind) + " buffer size =";
    const auto at = log.find(needle);
    if (at == log.npos) {
        return std::nullopt;
    }
    std::string_view rest = log.substr(at + needle.size());
    rest.remove_prefix(std::min(rest.find_first_not_of(' '), rest.size()));
    const std::string_view number = rest.substr(0, rest.find_first_not_of("0123456789."));
    if (number.empty() || !rest.substr(number.size()).starts_with(" MiB")) {
        return std::nullopt;
    }
    return std::string(number);
}

std::optional<bool> resolve_flash_attention(FlashAttention requested, std::string_view log) {
    const auto logged = [&](std::string_view text) { return log.find(text) != log.npos; };
    if (requested == FlashAttention::disabled || logged("flash_attn is not compatible with")) {
        return false;
    }
    if (requested == FlashAttention::enabled) {
        return true;
    }
    if (logged("Flash Attention not supported, set to disabled")) {
        return false;
    }
    if (logged("Flash Attention enabled")) {
        return true;
    }
    return std::nullopt;
}

PlacementCheck check_placement(const ExecutionOptions& options,
                               const std::optional<LayerOffload>& reported,
                               std::optional<std::uint32_t> assigned_to_gpu) {
    const bool cuda = options.backend == quantleak::Backend::cuda;
    if (!reported) {
        return {!cuda, "llama.cpp reported no layer offload"};
    }
    const std::uint32_t expected =
        !cuda ? 0 : std::min(options.gpu_layers.value_or(reported->offloadable),
                             reported->offloadable);
    PlacementCheck check;
    check.verified = reported->offloaded == expected && (!cuda || reported->offloaded >= 1);
    check.detail = "llama.cpp load log: offloaded " + std::to_string(reported->offloaded) + "/" +
                   std::to_string(reported->offloadable) + " layers to GPU, requested " +
                   (!cuda                ? std::string("none")
                    : options.gpu_layers ? std::to_string(*options.gpu_layers)
                                         : std::string("all"));
    if (cuda) {
        check.verified = check.verified && assigned_to_gpu == reported->offloaded;
        check.detail += "; layers assigned to the GPU in the load log: " +
                        (assigned_to_gpu ? std::to_string(*assigned_to_gpu)
                                         : std::string("not reported"));
    }
    return check;
}

void require_cuda_device(std::size_t device_count, std::uint32_t main_gpu) {
    if (device_count == 0) {
        throw BackendUnavailable(
            backend_compiled(quantleak::Backend::cuda)
                ? "the cuda backend is unavailable: no CUDA device was found"
                : "the cuda backend is unavailable: this build does not include it; configure "
                  "with -DQUANTLEAK_ENABLE_CUDA=ON");
    }
    if (main_gpu >= device_count) {
        throw BackendUnavailable("CUDA device " + std::to_string(main_gpu) +
                                 " is unavailable: found " + std::to_string(device_count) +
                                 " device(s)");
    }
}

llama_model_params make_model_params(const ExecutionOptions& options,
                                     ggml_backend_dev_t* devices) {
    llama_model_params params = llama_model_default_params();
    params.devices = devices;
    if (options.backend == quantleak::Backend::cpu) {
        params.n_gpu_layers = 0;
        return params;
    }
    // A negative count means every layer, including the output layer.
    params.n_gpu_layers = options.gpu_layers ? static_cast<std::int32_t>(*options.gpu_layers) : -1;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    params.main_gpu = static_cast<std::int32_t>(options.main_gpu); // index into devices
    return params;
}

LoadedModel load_model(const std::filesystem::path& path, const ExecutionOptions& options) {
    std::error_code error;
    const bool regular = std::filesystem::is_regular_file(path, error);
    if (error || !regular) {
        throw std::runtime_error("model is missing or is not a regular file");
    }
    if (!std::ifstream(path, std::ios::binary)) {
        throw std::runtime_error("model file is not readable");
    }

    // llama.cpp expects UTF-8 paths on every platform.
    const std::u8string utf8 = path.u8string();
    const std::string name(utf8.begin(), utf8.end());

    LoadedModel loaded;
    ExecutionReport& report = loaded.execution;
    report.requested = options;
    report.backend = to_string(options.backend);
    report.cuda_compiled = backend_compiled(quantleak::Backend::cuda);

    // A null list would make llama.cpp use every GPU. An empty one uses none.
    std::vector<ggml_backend_dev_t> devices;
    ggml_backend_dev_t gpu = nullptr;
    if (options.backend == quantleak::Backend::cuda) {
        devices = cuda_devices();
        require_cuda_device(devices.size(), options.main_gpu);
        gpu = devices[options.main_gpu];
        const DeviceMemory memory = device_memory(gpu);
        report.gpu_device = ggml_backend_dev_name(gpu);
        report.devices.push_back(
            {.name = *report.gpu_device,
             .description = ggml_backend_dev_description(gpu),
             .type = ggml_backend_dev_type(gpu) == GGML_BACKEND_DEVICE_TYPE_IGPU ? "igpu" : "gpu",
             .memory_total = memory.total,
             .memory_free_before_load = memory.free,
             .memory_free_after_load = std::nullopt});
    }
    devices.push_back(nullptr);

    std::string log;
    {
        const LogCapture capture;
        loaded.model = guarded("failed to load model", [&] {
            return Model(llama_model_load_from_file(name.c_str(),
                                                    make_model_params(options, devices.data())));
        });
        log = capture.text();
    }
    const Model& model = loaded.model;
    if (!model) {
        throw std::runtime_error("failed to load model: file is corrupt or unsupported");
    }

    const std::optional<LayerOffload> offload = parse_layer_offload(log);
    const PlacementCheck placement =
        check_placement(options, offload,
                        gpu != nullptr ? std::optional<std::uint32_t>(count_layer_assignments(
                                             log, ggml_backend_dev_name(gpu)))
                                       : std::nullopt);
    if (!placement.verified) {
        throw OffloadVerificationFailed("the requested " + report.backend +
                                        " placement was not confirmed: " + placement.detail);
    }
    report.model_layers = static_cast<std::uint32_t>(llama_model_n_layer(model.get()));
    if (offload) {
        report.offloaded_layers = offload->offloaded;
        report.offloadable_layers = offload->offloadable;
    }
    if (gpu != nullptr) {
        DeviceSnapshot& device = report.devices.front();
        device.memory_free_after_load = device_memory(gpu).free;
        report.offload_evidence = cuda_evidence(placement, log, device);
    } else {
        report.offload_evidence = cpu_evidence(placement);
    }
    if (llama_model_has_encoder(model.get()) || !llama_model_has_decoder(model.get())) {
        throw std::runtime_error("model is not a decoder-only text generation model");
    }
    // Tokenizer calls abort the process on a model without a vocabulary.
    if (llama_vocab_type(llama_model_get_vocab(model.get())) == LLAMA_VOCAB_TYPE_NONE) {
        throw std::runtime_error("model has no vocabulary");
    }
    return loaded;
}

const char* chat_template(const llama_model* model) {
    const char* source = llama_model_chat_template(model, nullptr);
    // A null template would make llama.cpp silently assume ChatML.
    if (source == nullptr) {
        throw std::runtime_error("model does not provide a chat template");
    }
    return source;
}

std::string apply_chat_template(const char* chat_template,
                                std::span<const llama_chat_message> messages, bool add_assistant) {
    const auto apply = [&](char* buffer, std::int32_t size) {
        const std::int32_t length = guarded("failed to apply the model chat template", [&] {
            return llama_chat_apply_template(chat_template, messages.data(), messages.size(),
                                             add_assistant, buffer, size);
        });
        if (length <= 0 || length == std::numeric_limits<std::int32_t>::max()) {
            throw std::runtime_error("model chat template is not supported");
        }
        return length;
    };

    const std::int32_t length = apply(nullptr, 0);
    std::string text(static_cast<std::size_t>(length), '\0');
    if (apply(text.data(), length) != length) {
        throw std::runtime_error("model chat template produced an inconsistent length");
    }
    return text;
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text,
                                  bool add_special) {
    const auto run = [&](llama_token* tokens, std::int32_t capacity) {
        return guarded("failed to tokenize the prompt", [&] {
            return llama_tokenize(vocab, text.data(), static_cast<std::int32_t>(text.size()),
                                  tokens, capacity, add_special, true);
        });
    };

    // With no capacity, the result is the negated token count.
    const std::int32_t needed = run(nullptr, 0);
    if (needed >= 0 || needed == std::numeric_limits<std::int32_t>::min()) {
        throw std::runtime_error("failed to tokenize the prompt");
    }
    std::vector<llama_token> tokens(static_cast<std::size_t>(-needed));
    if (run(tokens.data(), -needed) != -needed) {
        throw std::runtime_error("failed to tokenize the prompt");
    }
    return tokens;
}

llama_context_params make_context_params(const ExecutionOptions& options,
                                         const ContextShape& shape, std::uint32_t threads) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx = shape.n_ctx;
    params.n_seq_max = shape.n_seq_max;
    params.kv_unified = shape.kv_unified;
    // Only the last token's logits are ever sampled, but llama.cpp aborts unless
    // it can reserve one output per sequence.
    params.n_outputs_max = shape.n_seq_max;
    if (threads != 0) {
        params.n_threads = static_cast<std::int32_t>(threads);
        params.n_threads_batch = params.n_threads;
    }
    const bool cuda = options.backend == quantleak::Backend::cuda;
    params.offload_kqv = cuda;
    params.op_offload = cuda;
    switch (options.flash_attention) {
    case FlashAttention::automatic: params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO; break;
    case FlashAttention::enabled: params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; break;
    case FlashAttention::disabled: params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; break;
    }
    // ExecutionReport::kv_cache_type
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    return params;
}

Context create_context(llama_model* model, const ContextShape& shape, std::uint32_t threads,
                       ExecutionReport& execution) {
    Context context;
    std::string log;
    {
        const LogCapture capture;
        const auto params = make_context_params(execution.requested, shape, threads);
        context = guarded("failed to create the inference context",
                          [&] { return Context(llama_init_from_model(model, params)); });
        log = capture.text();
    }
    if (!context) {
        throw std::runtime_error("failed to create the inference context");
    }
    if (llama_get_memory(context.get()) == nullptr) {
        throw std::runtime_error("model does not support text generation");
    }
    if (llama_n_ctx_seq(context.get()) < shape.n_ctx / shape.n_seq_max ||
        llama_n_batch(context.get()) == 0) {
        throw std::runtime_error("inference context is smaller than requested");
    }
    // Each layer's cache lives with the layer, so with few offloaded layers the
    // GPU can hold none of it even though its offload was requested.
    execution.kv_cache_offloaded =
        execution.gpu_device && parse_buffer_size(log, *execution.gpu_device, "KV").has_value();
    execution.flash_attention_resolved =
        resolve_flash_attention(execution.requested.flash_attention, log);
    return context;
}

Batch create_batch(llama_context* context) {
    Batch batch(llama_batch_ext_init(context));
    if (!batch) {
        throw std::runtime_error("failed to create the token batch");
    }
    return batch;
}

Sampler create_sampler(std::uint32_t seed) {
    Sampler chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!chain) {
        throw std::runtime_error("failed to create the sampler");
    }
    const auto add = [&](Sampler sampler) {
        if (!sampler) {
            throw std::runtime_error("failed to create the sampler");
        }
        llama_sampler_chain_add(chain.get(), sampler.get());
        sampler.release(); // the chain owns it after successful insertion
    };
    add(Sampler(llama_sampler_init_top_k(sampling_top_k)));
    add(Sampler(llama_sampler_init_top_p(sampling_top_p, 1)));
    add(Sampler(llama_sampler_init_temp(sampling_temperature)));
    add(Sampler(llama_sampler_init_dist(seed)));
    return chain;
}

void decode(llama_context* context, llama_batch_ext* batch, std::span<const llama_token> tokens,
            llama_seq_id sequence, std::size_t first_position) {
    const std::size_t batch_size = llama_n_batch(context);
    for (std::size_t begin = 0; begin < tokens.size(); begin += batch_size) {
        const std::size_t end = std::min(tokens.size(), begin + batch_size);
        llama_batch_ext_clear(batch);
        for (std::size_t i = begin; i < end; ++i) {
            const auto position = static_cast<llama_pos>(first_position + i);
            const std::int32_t index = llama_batch_ext_add_token(batch, sequence, tokens[i]);
            if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position) ||
                !llama_batch_ext_set_output_logits(batch, index, i + 1 == tokens.size())) {
                throw std::runtime_error("failed to build the token batch");
            }
        }
        // Positive statuses are "warnings" upstream, but the batch was not decoded.
        const std::int32_t status = guarded("failed to decode tokens", [&] {
            return llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
        });
        if (status != 0) {
            throw std::runtime_error("failed to decode tokens (status " + std::to_string(status) +
                                     ")");
        }
    }
}

llama_token sample(llama_sampler* sampler, llama_context* context) {
    return guarded("failed to sample a token", [&] {
        // llama_sampler_sample aborts the process when logits are unavailable.
        if (llama_get_logits_ith(context, -1) == nullptr) {
            throw std::runtime_error("no logits available");
        }
        return llama_sampler_sample(sampler, context, -1);
    });
}

void append_piece(const llama_vocab* vocab, llama_token token, bool render_special,
                  std::string& text) {
    std::string piece(64, '\0');
    const auto render = [&] {
        return guarded("failed to convert a token to text", [&] {
            return llama_token_to_piece(vocab, token, piece.data(),
                                        static_cast<std::int32_t>(piece.size()), 0,
                                        render_special);
        });
    };
    std::int32_t length = render();
    if (length < 0 && length != std::numeric_limits<std::int32_t>::min()) {
        piece.resize(static_cast<std::size_t>(-length));
        length = render();
    }
    if (length < 0) {
        throw std::runtime_error("failed to convert a token to text");
    }
    text.append(piece, 0, static_cast<std::size_t>(length));
}

ModelMetadata model_metadata(const llama_model* model) {
    return {metadata_value(model, "general.name"), metadata_value(model, "general.architecture"),
            llama_ftype_name(llama_model_ftype(model))};
}

BackendMetadata backend_metadata(ExecutionReport execution) {
    return guarded("failed to query the backend", [&] {
        // llama.cpp rebuilds a shared buffer on every call, which would race
        // with a concurrent generation.
        static const std::string system_info = llama_print_system_info();
        std::string name = execution.backend;
        return BackendMetadata{std::move(name), llama_supports_gpu_offload(), system_info,
                               std::move(execution)};
    });
}

} // namespace quantleak::detail
