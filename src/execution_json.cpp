#include "execution_json.hpp"

#include "quantleak/environment.hpp"
#include "quantleak/report.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace quantleak {
namespace {

using Json = nlohmann::ordered_json;

// Driver and log strings are normally ASCII; anything else is replaced so the
// document stays valid UTF-8.
std::string clean(std::string_view text) {
    if (is_valid_utf8(text)) {
        return std::string(text);
    }
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        out.push_back(byte < 0x80 ? c : '?');
    }
    return out;
}

template <typename T>
Json optional_json(const std::optional<T>& value) {
    if (!value) {
        return nullptr;
    }
    if constexpr (std::is_same_v<T, std::string>) {
        return clean(*value);
    } else {
        return *value;
    }
}

template <typename T>
std::optional<T> optional_from(const Json& object, const char* key) {
    const Json& value = object.at(key);
    if (value.is_null()) {
        return std::nullopt;
    }
    return value.get<T>();
}

std::string_view availability_string(Availability value) {
    switch (value) {
    case Availability::available: return "available";
    case Availability::unavailable: return "unavailable";
    case Availability::unsupported: return "unsupported";
    }
    return "unavailable";
}

Availability parse_availability(const std::string& text) {
    if (text == "available") {
        return Availability::available;
    }
    if (text == "unavailable") {
        return Availability::unavailable;
    }
    if (text == "unsupported") {
        return Availability::unsupported;
    }
    throw std::invalid_argument("unknown availability '" + text + "'");
}

FlashAttention parse_flash_attention(const std::string& text) {
    if (text == "auto") {
        return FlashAttention::automatic;
    }
    if (text == "enabled") {
        return FlashAttention::enabled;
    }
    if (text == "disabled") {
        return FlashAttention::disabled;
    }
    throw std::invalid_argument("unknown flash attention setting '" + text + "'");
}

} // namespace

Json execution_options_json(const ExecutionOptions& options) {
    Json object = Json::object();
    object["backend"] = std::string(to_string(options.backend));
    if (options.backend == Backend::cpu) {
        object["gpu_layers"] = nullptr;
    } else if (options.gpu_layers) {
        object["gpu_layers"] = *options.gpu_layers;
    } else {
        object["gpu_layers"] = "all";
    }
    object["main_gpu"] = options.main_gpu;
    object["flash_attention"] = std::string(to_string(options.flash_attention));
    return object;
}

ExecutionOptions execution_options_from_json(const Json& value) {
    ExecutionOptions options;
    const auto backend = parse_backend(value.at("backend").get<std::string>());
    if (!backend) {
        throw std::invalid_argument("unknown backend");
    }
    options.backend = *backend;
    const Json& layers = value.at("gpu_layers");
    if (layers.is_number_unsigned()) {
        options.gpu_layers = layers.get<std::uint32_t>();
    } else if (!layers.is_null() && layers != "all") {
        throw std::invalid_argument("gpu_layers must be a count, all or null");
    }
    options.main_gpu = value.at("main_gpu").get<std::uint32_t>();
    options.flash_attention = parse_flash_attention(value.at("flash_attention").get<std::string>());
    return options;
}

Json execution_report_json(const ExecutionReport& report) {
    Json object = Json::object();
    object["requested"] = execution_options_json(report.requested);
    object["backend"] = clean(report.backend);
    object["cuda_compiled"] = report.cuda_compiled;
    object["model_layers"] = optional_json(report.model_layers);
    object["offloadable_layers"] = optional_json(report.offloadable_layers);
    object["offloaded_layers"] = optional_json(report.offloaded_layers);
    if (report.offloaded_layers && report.offloadable_layers) {
        object["offload"] = *report.offloaded_layers == 0 ? "none"
                            : *report.offloaded_layers < *report.offloadable_layers ? "partial"
                                                                                    : "full";
    } else {
        object["offload"] = report.backend == "cpu" ? Json("none") : Json(nullptr);
    }
    object["gpu_device"] = optional_json(report.gpu_device);
    object["kv_cache_offloaded"] = report.kv_cache_offloaded;
    object["flash_attention_resolved"] = optional_json(report.flash_attention_resolved);
    object["kv_cache_type"] = clean(report.kv_cache_type);
    object["offload_evidence"] = clean(report.offload_evidence);
    Json devices = Json::array();
    for (const DeviceSnapshot& device : report.devices) {
        Json entry = Json::object();
        entry["name"] = clean(device.name);
        entry["description"] = clean(device.description);
        entry["type"] = clean(device.type);
        entry["memory_total_bytes"] = optional_json(device.memory_total);
        entry["memory_free_before_load_bytes"] = optional_json(device.memory_free_before_load);
        entry["memory_free_after_load_bytes"] = optional_json(device.memory_free_after_load);
        devices.push_back(std::move(entry));
    }
    object["devices"] = std::move(devices);
    return object;
}

Json execution_result_json(const ExecutionReport& report) {
    Json object = execution_report_json(report);
    if (report.backend == to_string(Backend::cpu)) {
        for (const char* field : {"offloadable_layers", "offloaded_layers", "gpu_device"}) {
            if (object[field].is_null()) {
                object[field] = "not_applicable";
            }
        }
    }
    return object;
}

nlohmann::json resolved_execution_json(const ExecutionReport& report) {
    const Json object = execution_result_json(report);
    nlohmann::json resolved = nlohmann::json::object();
    for (const char* field : resolved_execution_fields) {
        resolved[field] = object.at(field);
    }
    return resolved;
}

ExecutionReport execution_report_from_json(const Json& value) {
    ExecutionReport report;
    report.requested = execution_options_from_json(value.at("requested"));
    report.backend = value.at("backend").get<std::string>();
    report.cuda_compiled = value.at("cuda_compiled").get<bool>();
    report.model_layers = optional_from<std::uint32_t>(value, "model_layers");
    report.offloadable_layers = optional_from<std::uint32_t>(value, "offloadable_layers");
    report.offloaded_layers = optional_from<std::uint32_t>(value, "offloaded_layers");
    report.gpu_device = optional_from<std::string>(value, "gpu_device");
    report.kv_cache_offloaded = value.at("kv_cache_offloaded").get<bool>();
    report.flash_attention_resolved = optional_from<bool>(value, "flash_attention_resolved");
    report.kv_cache_type = value.at("kv_cache_type").get<std::string>();
    report.offload_evidence = value.at("offload_evidence").get<std::string>();
    for (const Json& entry : value.at("devices")) {
        DeviceSnapshot device;
        device.name = entry.at("name").get<std::string>();
        device.description = entry.at("description").get<std::string>();
        device.type = entry.at("type").get<std::string>();
        device.memory_total = optional_from<std::uint64_t>(entry, "memory_total_bytes");
        device.memory_free_before_load =
            optional_from<std::uint64_t>(entry, "memory_free_before_load_bytes");
        device.memory_free_after_load =
            optional_from<std::uint64_t>(entry, "memory_free_after_load_bytes");
        report.devices.push_back(std::move(device));
    }
    return report;
}

Json gpu_memory_json(const GpuMemory& memory) {
    Json object = Json::object();
    object["status"] = std::string(availability_string(memory.status));
    object["detail"] = clean(memory.detail);
    object["source"] = memory.source.empty() ? Json(nullptr) : Json(clean(memory.source));
    object["sampling"] = memory.sampling.empty() ? Json(nullptr) : Json(clean(memory.sampling));
    object["samples"] = optional_json(memory.samples);
    object["device_index"] = optional_json(memory.device_index);
    object["device_name"] = optional_json(memory.device_name);
    object["driver_version"] = optional_json(memory.driver_version);
    object["device_total_bytes"] = optional_json(memory.device_total);
    object["device_free_before_load_bytes"] = optional_json(memory.device_free_before);
    object["device_used_before_load_bytes"] = optional_json(memory.device_used_before);
    object["process_attribution"] = std::string(availability_string(memory.process_attribution));
    object["process_peak_sampled_bytes"] = optional_json(memory.process_peak_sampled);
    object["device_used_peak_sampled_bytes"] = optional_json(memory.device_used_peak_sampled);
    object["other_processes_before_load"] = optional_json(memory.other_processes_before);
    object["other_processes_used_before_load_bytes"] =
        optional_json(memory.other_processes_used_before);
    object["peak_is_sampled"] = true;
    return object;
}

GpuMemory gpu_memory_from_json(const Json& value) {
    GpuMemory memory;
    memory.status = parse_availability(value.at("status").get<std::string>());
    memory.detail = value.at("detail").get<std::string>();
    memory.source = optional_from<std::string>(value, "source").value_or("");
    memory.sampling = optional_from<std::string>(value, "sampling").value_or("");
    memory.samples = optional_from<std::uint32_t>(value, "samples");
    memory.device_index = optional_from<std::uint32_t>(value, "device_index");
    memory.device_name = optional_from<std::string>(value, "device_name");
    memory.driver_version = optional_from<std::string>(value, "driver_version");
    memory.device_total = optional_from<std::uint64_t>(value, "device_total_bytes");
    memory.device_free_before = optional_from<std::uint64_t>(value, "device_free_before_load_bytes");
    memory.device_used_before = optional_from<std::uint64_t>(value, "device_used_before_load_bytes");
    memory.process_attribution =
        parse_availability(value.at("process_attribution").get<std::string>());
    memory.process_peak_sampled = optional_from<std::uint64_t>(value, "process_peak_sampled_bytes");
    memory.peak_used = memory.process_peak_sampled;
    memory.device_used_peak_sampled =
        optional_from<std::uint64_t>(value, "device_used_peak_sampled_bytes");
    memory.other_processes_before =
        optional_from<std::uint32_t>(value, "other_processes_before_load");
    memory.other_processes_used_before =
        optional_from<std::uint64_t>(value, "other_processes_used_before_load_bytes");
    return memory;
}

std::string encode_execution_report(const ExecutionReport& report) {
    return execution_report_json(report).dump();
}

ExecutionReport decode_execution_report(const std::string& text) {
    return execution_report_from_json(Json::parse(text));
}

std::string encode_gpu_memory(const GpuMemory& memory) {
    return gpu_memory_json(memory).dump();
}

GpuMemory decode_gpu_memory(const std::string& text) {
    return gpu_memory_from_json(Json::parse(text));
}

} // namespace quantleak
