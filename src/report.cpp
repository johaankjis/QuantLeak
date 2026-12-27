#include "quantleak/report.hpp"

#include "execution_json.hpp"

#include <nlohmann/json.hpp>

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>

namespace quantleak {
namespace {

using Json = nlohmann::ordered_json;

struct Utf8Step {
    bool valid = false;
    std::size_t consume = 1;
};

// Classifies the next UTF-8 sequence per RFC 3629 and Unicode maximal-subpart
// replacement rules, rejecting overlong forms, surrogates, > U+10FFFF, and
// truncated sequences.
Utf8Step classify_utf8_at(std::string_view text, std::size_t pos) noexcept {
    const auto byte = [&](std::size_t offset) noexcept {
        return static_cast<unsigned char>(text[pos + offset]);
    };
    const auto is_cont = [](unsigned char c) noexcept { return (c & 0xC0U) == 0x80U; };
    const std::size_t remaining = text.size() - pos;
    const unsigned char b0 = byte(0);

    if (b0 <= 0x7FU) {
        return {true, 1};
    }
    if (b0 >= 0xC2U && b0 <= 0xDFU) {
        if (remaining >= 2 && is_cont(byte(1))) {
            return {true, 2};
        }
        return {false, 1};
    }
    if (b0 >= 0xE0U && b0 <= 0xEFU) {
        const unsigned char b1_min = (b0 == 0xE0U) ? 0xA0U : 0x80U;
        const unsigned char b1_max = (b0 == 0xEDU) ? 0x9FU : 0xBFU;
        if (remaining < 2 || byte(1) < b1_min || byte(1) > b1_max) {
            return {false, 1};
        }
        if (remaining < 3 || !is_cont(byte(2))) {
            return {false, 2};
        }
        return {true, 3};
    }
    if (b0 >= 0xF0U && b0 <= 0xF4U) {
        const unsigned char b1_min = (b0 == 0xF0U) ? 0x90U : 0x80U;
        const unsigned char b1_max = (b0 == 0xF4U) ? 0x8FU : 0xBFU;
        if (remaining < 2 || byte(1) < b1_min || byte(1) > b1_max) {
            return {false, 1};
        }
        if (remaining < 3 || !is_cont(byte(2))) {
            return {false, 2};
        }
        if (remaining < 4 || !is_cont(byte(3))) {
            return {false, 3};
        }
        return {true, 4};
    }
    return {false, 1};
}

std::string sanitize_utf8(std::string_view text) {
    static constexpr std::string_view replacement = "\xEF\xBF\xBD"; // U+FFFD
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        const Utf8Step step = classify_utf8_at(text, pos);
        if (step.valid) {
            out.append(text.substr(pos, step.consume));
        } else {
            out.append(replacement);
        }
        pos += step.consume;
    }
    return out;
}

std::string ensure_valid_utf8(std::string_view text) {
    return is_valid_utf8(text) ? std::string(text) : sanitize_utf8(text);
}

std::string encode_base64(std::string_view bytes) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    std::size_t i = 0;
    while (i + 3 <= bytes.size()) {
        const std::uint32_t triple =
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8U) |
            static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i + 2]));
        out.push_back(alphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 6U) & 0x3FU]);
        out.push_back(alphabet[triple & 0x3FU]);
        i += 3;
    }
    const std::size_t rem = bytes.size() - i;
    if (rem == 1) {
        const std::uint32_t triple =
            static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << 16U;
        out.push_back(alphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 12U) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const std::uint32_t triple =
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8U);
        out.push_back(alphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 6U) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

std::string hex_encode(const unsigned char* data, std::size_t size) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(size * 2);
    for (std::size_t i = 0; i < size; ++i) {
        out.push_back(digits[(data[i] >> 4U) & 0x0FU]);
        out.push_back(digits[data[i] & 0x0FU]);
    }
    return out;
}

std::string format_timestamp_utc(std::chrono::system_clock::time_point tp) {
    const auto ms_tp = std::chrono::floor<std::chrono::milliseconds>(tp);
    const auto day_tp = std::chrono::floor<std::chrono::days>(ms_tp);
    const std::chrono::year_month_day ymd(day_tp);
    const std::chrono::hh_mm_ss<std::chrono::milliseconds> tod(ms_tp - day_tp);

    char buffer[32];
    const int written =
        std::snprintf(buffer, sizeof(buffer), "%04d-%02u-%02uT%02lld:%02lld:%02lld.%03lldZ",
                      static_cast<int>(ymd.year()), static_cast<unsigned>(ymd.month()),
                      static_cast<unsigned>(ymd.day()), static_cast<long long>(tod.hours().count()),
                      static_cast<long long>(tod.minutes().count()),
                      static_cast<long long>(tod.seconds().count()),
                      static_cast<long long>(tod.subseconds().count()));
    if (written < 0 || static_cast<std::size_t>(written) >= sizeof(buffer)) {
        throw std::runtime_error("failed to format UTC timestamp");
    }
    return std::string(buffer, static_cast<std::size_t>(written));
}

// Round-trips a float through its shortest decimal representation so 0.8F
// serializes as 0.8 rather than 0.800000011920929.
double float_to_clean_double(float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("non-finite floating-point configuration value");
    }
    if (value == 0.0F) {
        return 0.0;
    }
    char buffer[32];
    const auto [ptr, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (ec != std::errc{}) {
        return static_cast<double>(value);
    }
    double parsed = 0.0;
    const auto [end, parse_ec] = std::from_chars(buffer, ptr, parsed);
    if (parse_ec != std::errc{} || end != ptr || !std::isfinite(parsed)) {
        return static_cast<double>(value);
    }
    return parsed;
}

Json finite_or_null(std::optional<double> value) {
    if (!value || !std::isfinite(*value)) {
        return nullptr;
    }
    return *value == 0.0 ? 0.0 : *value;
}

Json ns_to_ms_json(std::chrono::nanoseconds duration) {
    return finite_or_null(static_cast<double>(duration.count()) / 1'000'000.0);
}

Json optional_ns_to_ms_json(std::optional<std::chrono::nanoseconds> duration) {
    if (!duration) {
        return nullptr;
    }
    return ns_to_ms_json(*duration);
}

Json optional_string_json(const std::optional<std::string>& value) {
    if (!value) {
        return nullptr;
    }
    return ensure_valid_utf8(*value);
}

template <typename Integer>
Json optional_int_json(const std::optional<Integer>& value) {
    if (!value) {
        return nullptr;
    }
    return *value;
}

const char* availability_string(Availability status) noexcept {
    switch (status) {
    case Availability::available:
        return "available";
    case Availability::unavailable:
        return "unavailable";
    case Availability::unsupported:
        return "unsupported";
    }
    return "unavailable";
}

const char* stop_reason_string(StopReason reason) noexcept {
    switch (reason) {
    case StopReason::end_of_generation:
        return "end_of_generation";
    case StopReason::token_limit:
        return "token_limit";
    }
    return "end_of_generation";
}

const char* failure_kind_string(FailureKind kind) noexcept {
    switch (kind) {
    case FailureKind::invalid_request:
        return "invalid_request";
    case FailureKind::inference_error:
        return "inference_error";
    case FailureKind::process_terminated:
        return "process_terminated";
    case FailureKind::launch_error:
        return "launch_error";
    }
    return "inference_error";
}

Json availability_entry(Availability status, std::string_view detail) {
    Json entry = Json::object();
    entry["status"] = availability_string(status);
    entry["detail"] = ensure_valid_utf8(detail);
    return entry;
}

Json serialize_statistic(const Statistic& stat) {
    Json obj = Json::object();
    obj["count"] = stat.count;
    if (stat.count == 0) {
        obj["median"] = nullptr;
        obj["min"] = nullptr;
        obj["max"] = nullptr;
    } else {
        obj["median"] = finite_or_null(stat.median);
        obj["min"] = finite_or_null(stat.minimum);
        obj["max"] = finite_or_null(stat.maximum);
    }
    return obj;
}

Json serialize_trial(const Trial& trial) {
    Json obj = Json::object();
    obj["index"] = trial.index;

    if (const auto* success = std::get_if<TrialSuccess>(&trial.outcome)) {
        obj["status"] = "completed";

        const auto& timings = success->generation.timings;
        Json metrics = Json::object();
        metrics["model_load_ms"] = ns_to_ms_json(timings.model_load);
        metrics["tokenization_ms"] = ns_to_ms_json(timings.tokenization);
        metrics["context_setup_ms"] = ns_to_ms_json(timings.context_setup);
        metrics["prompt_evaluation_ms"] = ns_to_ms_json(timings.prompt_evaluation);
        metrics["prompt_tokens_per_second"] =
            finite_or_null(prompt_tokens_per_second(success->generation));
        metrics["time_to_first_token_ms"] = optional_ns_to_ms_json(timings.time_to_first_token);
        metrics["generation_ms"] = optional_ns_to_ms_json(timings.generation);
        metrics["generation_tokens_per_second"] =
            finite_or_null(generation_tokens_per_second(success->generation));
        metrics["total_ms"] = ns_to_ms_json(success->total);
        metrics["prompt_tokens"] = success->generation.prompt_tokens;
        metrics["generated_tokens"] = success->generation.output.generated_tokens;
        metrics["peak_rss_bytes"] = optional_int_json(success->memory.peak_resident);
        metrics["peak_vram_bytes"] = optional_int_json(success->memory.gpu.peak_used);
        obj["metrics"] = std::move(metrics);

        Json memory = Json::object();
        memory["rss_before_bytes"] = optional_int_json(success->memory.before.resident);
        memory["rss_loaded_bytes"] = optional_int_json(success->memory.loaded.resident);
        memory["rss_loaded_anonymous_bytes"] =
            optional_int_json(success->memory.loaded.resident_anonymous);
        memory["rss_loaded_file_bytes"] = optional_int_json(success->memory.loaded.resident_file);
        memory["gpu"] = gpu_memory_json(success->memory.gpu);
        obj["memory"] = std::move(memory);
        obj["execution"] = execution_result_json(success->generation.backend.execution);

        Json output = Json::object();
        const std::string& raw_text = success->generation.output.text;
        if (is_valid_utf8(raw_text)) {
            output["text"] = raw_text;
            output["text_base64"] = nullptr;
        } else {
            output["text"] = sanitize_utf8(raw_text);
            output["text_base64"] = encode_base64(raw_text);
        }
        output["stop_reason"] = stop_reason_string(success->generation.output.stop_reason);
        obj["output"] = std::move(output);

        obj["error"] = nullptr;
    } else {
        const auto& failure = std::get<TrialFailure>(trial.outcome);
        obj["status"] = "failed";
        obj["metrics"] = nullptr;
        obj["memory"] = nullptr;
        obj["execution"] = nullptr;
        obj["output"] = nullptr;

        Json error = Json::object();
        error["kind"] = failure_kind_string(failure.kind);
        error["message"] = ensure_valid_utf8(failure.message);
        error["exit_code"] = optional_int_json(failure.exit_code);
        error["signal"] = optional_int_json(failure.signal);
        obj["error"] = std::move(error);
    }

    return obj;
}

Json serialize_measurement_availability(const TrialSuccess* first_completed) {
    Json avail = Json::object();
    if (first_completed == nullptr) {
        avail["timing"] =
            availability_entry(Availability::unavailable, "no completed measured trial");
        avail["process_memory"] =
            availability_entry(Availability::unavailable, "no completed measured trial");
        avail["gpu_memory"] =
            availability_entry(Availability::unavailable, "no completed measured trial");
        return avail;
    }

    avail["timing"] = availability_entry(Availability::available, "std::chrono::steady_clock");

    const auto& mem = first_completed->memory;
    if (mem.peak_resident.has_value()) {
        std::string detail = "/proc/self/status";
        if (mem.loaded.status == Availability::available && !mem.loaded.detail.empty()) {
            detail = mem.loaded.detail;
        } else if (mem.before.status == Availability::available && !mem.before.detail.empty()) {
            detail = mem.before.detail;
        }
        avail["process_memory"] = availability_entry(Availability::available, detail);
    } else if (mem.loaded.status == Availability::unsupported) {
        avail["process_memory"] = availability_entry(
            Availability::unsupported,
            mem.loaded.detail.empty() ? "process memory telemetry is not supported on this platform"
                                      : mem.loaded.detail);
    } else if (mem.before.status == Availability::unsupported) {
        avail["process_memory"] = availability_entry(
            Availability::unsupported,
            mem.before.detail.empty() ? "process memory telemetry is not supported on this platform"
                                      : mem.before.detail);
    } else {
        std::string detail = "peak RSS was not recorded";
        if (mem.loaded.status != Availability::available && !mem.loaded.detail.empty()) {
            detail = mem.loaded.detail;
        } else if (mem.before.status != Availability::available && !mem.before.detail.empty()) {
            detail = mem.before.detail;
        }
        avail["process_memory"] = availability_entry(Availability::unavailable, detail);
    }

    const auto& gpu = mem.gpu;
    Availability gpu_status = gpu.status;
    if (gpu_status == Availability::available && !gpu.peak_used.has_value()) {
        gpu_status = Availability::unavailable;
    }
    std::string gpu_detail = gpu.detail;
    if (gpu_detail.empty()) {
        if (gpu_status == Availability::available) {
            gpu_detail = "GPU memory";
        } else if (gpu_status == Availability::unsupported) {
            gpu_detail = "GPU memory telemetry is not supported";
        } else {
            gpu_detail = "GPU memory telemetry unavailable";
        }
    }
    avail["gpu_memory"] = availability_entry(gpu_status, gpu_detail);
    return avail;
}

} // namespace

ModelArtifact inspect_model_artifact(const std::filesystem::path& path) {
    const auto& native = path.native();
    if (native.empty() || native.find(std::filesystem::path::value_type{}) != native.npos) {
        throw std::runtime_error("model path is invalid");
    }

    std::error_code ec;
    const bool regular = std::filesystem::is_regular_file(path, ec);
    if (ec || !regular) {
        throw std::runtime_error("model path is missing or is not a regular file");
    }

    const std::u8string u8name = path.filename().u8string();
    const std::string filename(u8name.begin(), u8name.end());
    if (filename.empty() || filename == "." || filename == "..") {
        throw std::runtime_error("model path has no valid filename");
    }

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to open model file for reading");
    }

    sha256_t hasher;
    sha256_init(&hasher);
    std::uint64_t total_bytes = 0;
    std::array<unsigned char, 65536> buffer{};

    while (true) {
        file.read(reinterpret_cast<char*>(buffer.data()),
                  static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = file.gcount();
        if (count > 0) {
            sha256_update(&hasher, buffer.data(), static_cast<std::size_t>(count));
            total_bytes += static_cast<std::uint64_t>(count);
        }
        if (file.eof()) {
            break;
        }
        if (!file) {
            throw std::runtime_error("failed while reading model file");
        }
    }

    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&hasher, digest);

    return ModelArtifact{filename, total_bytes, hex_encode(digest, SHA256_DIGEST_SIZE)};
}

bool is_valid_utf8(std::string_view text) noexcept {
    std::size_t pos = 0;
    while (pos < text.size()) {
        const Utf8Step step = classify_utf8_at(text, pos);
        if (!step.valid) {
            return false;
        }
        pos += step.consume;
    }
    return true;
}

std::string to_json(const BenchmarkReport& report) {
    const TrialSuccess* first_completed = nullptr;
    for (const auto& trial : report.result.trials) {
        if (const auto* success = std::get_if<TrialSuccess>(&trial.outcome)) {
            first_completed = success;
            break;
        }
    }

    Json doc = Json::object();
    doc["schema_version"] = std::string(result_schema_version);

    Json quantleak_obj = Json::object();
    quantleak_obj["version"] = ensure_valid_utf8(report.build.version);
    quantleak_obj["git_revision"] = optional_string_json(report.build.git_revision);
    if (report.build.git_dirty.has_value()) {
        quantleak_obj["git_dirty"] = *report.build.git_dirty;
    } else {
        quantleak_obj["git_dirty"] = nullptr;
    }
    quantleak_obj["compiler"] = ensure_valid_utf8(report.build.compiler);
    quantleak_obj["build_type"] = ensure_valid_utf8(report.build.build_type);
    doc["quantleak"] = std::move(quantleak_obj);

    Json llama_obj = Json::object();
    llama_obj["revision"] = ensure_valid_utf8(report.build.llama_revision);
    doc["llama_cpp"] = std::move(llama_obj);

    doc["started_at"] = format_timestamp_utc(report.started_at);
    doc["completed_at"] = format_timestamp_utc(report.completed_at);

    Json model_obj = Json::object();
    model_obj["filename"] = ensure_valid_utf8(report.model.filename);
    model_obj["size_bytes"] = report.model.size_bytes;
    model_obj["sha256"] = ensure_valid_utf8(report.model.sha256);
    if (first_completed != nullptr) {
        model_obj["name"] = optional_string_json(first_completed->generation.model.name);
        model_obj["architecture"] =
            optional_string_json(first_completed->generation.model.architecture);
        if (!first_completed->generation.model.quantization.empty()) {
            model_obj["quantization"] =
                ensure_valid_utf8(first_completed->generation.model.quantization);
        } else {
            model_obj["quantization"] = nullptr;
        }
    } else {
        model_obj["name"] = nullptr;
        model_obj["architecture"] = nullptr;
        model_obj["quantization"] = nullptr;
    }
    doc["model"] = std::move(model_obj);

    Json hardware_obj = Json::object();
    hardware_obj["architecture"] = ensure_valid_utf8(report.hardware.architecture);
    hardware_obj["cpu_model"] = optional_string_json(report.hardware.cpu_model);
    hardware_obj["physical_cores"] = optional_int_json(report.hardware.physical_cores);
    hardware_obj["logical_cpus"] = optional_int_json(report.hardware.logical_cpus);
    hardware_obj["usable_cpus"] = optional_int_json(report.hardware.usable_cpus);
    hardware_obj["total_memory_bytes"] = optional_int_json(report.hardware.total_memory);
    hardware_obj["available_memory_bytes"] = optional_int_json(report.hardware.available_memory);
    hardware_obj["load_average_1m"] = finite_or_null(report.hardware.load_average_1m);
    doc["hardware"] = std::move(hardware_obj);

    Json os_obj = Json::object();
    os_obj["name"] = ensure_valid_utf8(report.operating_system.name);
    os_obj["distribution"] = optional_string_json(report.operating_system.distribution);
    os_obj["kernel_release"] = optional_string_json(report.operating_system.kernel_release);
    doc["operating_system"] = std::move(os_obj);
    doc["environment"] =
        report.environment_json.empty() ? Json(nullptr) : Json::parse(report.environment_json);

    if (first_completed != nullptr) {
        Json backend_obj = Json::object();
        backend_obj["name"] = ensure_valid_utf8(first_completed->generation.backend.name);
        backend_obj["gpu_offload_supported"] =
            first_completed->generation.backend.gpu_offload_supported;
        backend_obj["system_info"] =
            ensure_valid_utf8(first_completed->generation.backend.system_info);
        backend_obj["execution"] = execution_result_json(first_completed->generation.backend.execution);
        doc["backend"] = std::move(backend_obj);
    } else {
        doc["backend"] = nullptr;
    }

    Json config_obj = Json::object();
    config_obj["prompt"] = ensure_valid_utf8(report.config.generation.prompt);
    config_obj["repetitions"] = report.config.repetitions;
    config_obj["warmup"] = report.config.warmup;
    config_obj["context_length"] = report.config.generation.context_length;
    config_obj["max_tokens"] = report.config.generation.max_tokens;
    config_obj["seed"] = report.config.generation.seed;
    if (report.config.generation.threads > 0) {
        config_obj["threads_requested"] = report.config.generation.threads;
    } else {
        config_obj["threads_requested"] = nullptr;
    }
    if (first_completed != nullptr && first_completed->generation.threads > 0) {
        config_obj["threads"] = first_completed->generation.threads;
    } else {
        config_obj["threads"] = nullptr;
    }
    if (first_completed != nullptr && first_completed->generation.batch_threads > 0) {
        config_obj["batch_threads"] = first_completed->generation.batch_threads;
    } else {
        config_obj["batch_threads"] = nullptr;
    }
    Json sampling_obj = Json::object();
    sampling_obj["top_k"] = sampling_top_k;
    sampling_obj["top_p"] = float_to_clean_double(sampling_top_p);
    sampling_obj["temperature"] = float_to_clean_double(sampling_temperature);
    config_obj["sampling"] = std::move(sampling_obj);
    config_obj["execution"] = execution_options_json(report.config.generation.execution);
    config_obj["trial_isolation"] = "process";
    config_obj["model_load"] = "per_trial";
    doc["configuration"] = std::move(config_obj);

    doc["measurement_availability"] = serialize_measurement_availability(first_completed);

    Json agg_obj = Json::object();
    agg_obj["completed_trials"] = report.result.aggregate.completed_trials;
    agg_obj["failed_trials"] = report.result.aggregate.failed_trials;
    Json agg_metrics = Json::object();
    agg_metrics["model_load_ms"] = serialize_statistic(report.result.aggregate.model_load_ms);
    agg_metrics["tokenization_ms"] = serialize_statistic(report.result.aggregate.tokenization_ms);
    agg_metrics["context_setup_ms"] = serialize_statistic(report.result.aggregate.context_setup_ms);
    agg_metrics["prompt_evaluation_ms"] =
        serialize_statistic(report.result.aggregate.prompt_evaluation_ms);
    agg_metrics["prompt_tokens_per_second"] =
        serialize_statistic(report.result.aggregate.prompt_tokens_per_second);
    agg_metrics["time_to_first_token_ms"] =
        serialize_statistic(report.result.aggregate.time_to_first_token_ms);
    agg_metrics["generation_ms"] = serialize_statistic(report.result.aggregate.generation_ms);
    agg_metrics["generation_tokens_per_second"] =
        serialize_statistic(report.result.aggregate.generation_tokens_per_second);
    agg_metrics["total_ms"] = serialize_statistic(report.result.aggregate.total_ms);
    agg_metrics["prompt_tokens"] = serialize_statistic(report.result.aggregate.prompt_tokens);
    agg_metrics["generated_tokens"] = serialize_statistic(report.result.aggregate.generated_tokens);
    agg_metrics["peak_rss_bytes"] = serialize_statistic(report.result.aggregate.peak_rss_bytes);
    agg_metrics["peak_vram_bytes"] = serialize_statistic(report.result.aggregate.peak_vram_bytes);
    agg_obj["metrics"] = std::move(agg_metrics);
    doc["aggregate"] = std::move(agg_obj);

    Json trials_arr = Json::array();
    for (const auto& trial : report.result.trials) {
        trials_arr.push_back(serialize_trial(trial));
    }
    doc["trials"] = std::move(trials_arr);

    Json warmup_arr = Json::array();
    for (const auto& trial : report.result.warmup_trials) {
        warmup_arr.push_back(serialize_trial(trial));
    }
    doc["warmup_trials"] = std::move(warmup_arr);

    return doc.dump(2) + '\n';
}

} // namespace quantleak
