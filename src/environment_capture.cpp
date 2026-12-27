#include "quantleak/environment.hpp"

#include <ggml-backend.h>
#include <llama.h>
extern "C" {
#include "hash/sha256/sha256.h"
}
#ifdef QUANTLEAK_CUDA_BUILD
#include <cuda_runtime_api.h>
#endif

#include <array>
#include <cerrno>
#include <cstdio>
#include <exception>
#include <fstream>
#include <memory>
#include <regex>
#include <system_error>
#include <type_traits>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace quantleak {
namespace {

using Json = nlohmann::json;

constexpr std::array gpu_detail_fields{
    "detail", "cuda_device", "nvml_index", "pci_bus_id", "name", "uuid", "memory_total_bytes",
    "compute_capability", "driver_version", "cuda_driver_version", "cuda_runtime_version",
};

// Driver and /proc strings need not be UTF-8, and dump() throws for invalid bytes. Empty
// text means the source had nothing to say, so it is null like any other missing value.
Json text_json(const std::string& text) {
    if (text.empty()) {
        return nullptr;
    }
    return Json::parse(Json(text).dump(-1, ' ', false, Json::error_handler_t::replace));
}

template <typename T>
Json optional_json(const std::optional<T>& value) {
    if (!value) {
        return nullptr;
    }
    if constexpr (std::is_same_v<T, std::string>) {
        return text_json(*value);
    } else {
        return *value;
    }
}

Json executable_json(const std::filesystem::path& path) {
    const auto unavailable = [](const std::string& reason) {
        return Json{{"status", "unavailable"}, {"detail", reason}, {"sha256", nullptr},
                    {"size_bytes", nullptr}};
    };
    errno = 0;
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return unavailable("cannot open the executable: " +
                           std::generic_category().message(errno));
    }
    sha256_t hash;
    sha256_init(&hash);
    std::array<char, 65536> buffer;
    std::uint64_t size = 0;
    while (file) {
        file.read(buffer.data(), buffer.size());
        const auto count = static_cast<std::size_t>(file.gcount());
        sha256_update(&hash, reinterpret_cast<const unsigned char*>(buffer.data()), count);
        size += count;
    }
    if (!file.eof() || size == 0) {
        return unavailable("cannot read the executable");
    }
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&hash, digest);
    std::string hex;
    for (const unsigned char byte : digest) {
        char pair[3];
        std::snprintf(pair, sizeof(pair), "%02x", byte);
        hex += pair;
    }
    return {{"status", "available"}, {"detail", "SHA-256 of the running executable"},
            {"sha256", hex}, {"size_bytes", size}};
}

// NVML and the CUDA runtime both encode 13.0 as 13000.
Json cuda_version_json(const std::optional<int>& version) {
    if (!version || *version <= 0) {
        return nullptr;
    }
    return std::to_string(*version / 1000) + "." + std::to_string(*version % 1000 / 10);
}

struct NvmlMatch {
    std::uint32_t index = 0;
    std::string pci_bus_id;
    GpuDeviceReading device;
};

// The only NVML device with the ggml device's PCI address. Never a guess: an address
// that cannot be compared with every visible device is a failure.
std::optional<NvmlMatch> match_nvml_device(const EnvironmentSources& sources,
                                           std::string& reason) {
    if (!sources.gpu_failure.empty()) {
        reason = sources.gpu_failure;
        return std::nullopt;
    }
    const auto wanted =
        sources.device_pci_id ? normalize_pci_bus_id(*sources.device_pci_id) : std::nullopt;
    if (!wanted) {
        reason = sources.device_pci_id
                     ? "the ggml device reports an unusable PCI bus id: " + *sources.device_pci_id
                     : "the ggml device or its PCI bus id was not found";
        return std::nullopt;
    }
    if (sources.gpu == nullptr) {
        reason = "no NVML provider";
        return std::nullopt;
    }
    if (std::string detail; !sources.gpu->available(detail)) {
        reason = "NVML is unavailable: " + detail;
        return std::nullopt;
    }
    const auto count = sources.gpu->visible_device_count();
    if (!count) {
        reason = "the NVML device count is unknown, so a PCI match cannot be shown to be unique";
        return std::nullopt;
    }
    std::optional<NvmlMatch> match;
    for (std::uint32_t index = 0; index < *count; ++index) {
        const auto device = sources.gpu->device(index);
        const auto pci = device && device->pci_bus_id ? normalize_pci_bus_id(*device->pci_bus_id)
                                                      : std::nullopt;
        if (!pci) {
            reason = "NVML device " + std::to_string(index) + " has no readable PCI bus id";
            return std::nullopt;
        }
        if (*pci != *wanted) {
            continue;
        }
        if (match) {
            reason = "several NVML devices have PCI bus id " + *wanted;
            return std::nullopt;
        }
        match = NvmlMatch{index, *pci, *device};
    }
    if (!match) {
        reason = "no NVML device has PCI bus id " + *wanted;
    }
    return match;
}

Json gpu_json(const ExecutionOptions& execution, const EnvironmentSources& sources) {
    Json gpu;
    if (execution.backend == Backend::cpu) {
        gpu["status"] = "not_applicable";
        for (const char* field : gpu_detail_fields) {
            gpu[field] = "not_applicable";
        }
        return gpu;
    }
    for (const char* field : gpu_detail_fields) {
        gpu[field] = nullptr;
    }
    gpu["cuda_device"] = "CUDA" + std::to_string(execution.main_gpu);
    gpu["cuda_runtime_version"] = cuda_version_json(sources.cuda_runtime_version);

    std::string reason;
    const auto match = match_nvml_device(sources, reason);
    if (!match) {
        gpu["status"] = "unavailable";
        gpu["detail"] = text_json(reason);
        return gpu;
    }
    const GpuDeviceReading& device = match->device;
    gpu["status"] = "available";
    gpu["detail"] = "NVML device matched by PCI bus id";
    gpu["nvml_index"] = match->index;
    gpu["pci_bus_id"] = match->pci_bus_id;
    gpu["name"] = text_json(device.name);
    gpu["uuid"] = optional_json(device.uuid);
    if (device.total != 0) {
        gpu["memory_total_bytes"] = device.total;
    }
    if (device.compute_capability_major && device.compute_capability_minor) {
        gpu["compute_capability"] = std::to_string(*device.compute_capability_major) + "." +
                                    std::to_string(*device.compute_capability_minor);
    }
    gpu["driver_version"] = optional_json(sources.gpu->driver_version());
    gpu["cuda_driver_version"] = cuda_version_json(sources.gpu->cuda_driver_version());
    return gpu;
}

// Reads ggml, CUDA and NVML state of this process.
Json probe_real_environment(const BuildInfo& build, const HardwareInfo& hardware,
                            const OperatingSystemInfo& os, const ExecutionOptions& execution,
                            EnvironmentSources sources) {
    sources.system_info = llama_print_system_info();
    std::unique_ptr<GpuTelemetryProvider> provider;
    if (execution.backend == Backend::cuda) {
#ifdef QUANTLEAK_CUDA_BUILD
        if (int version = 0; cudaRuntimeGetVersion(&version) == cudaSuccess) {
            sources.cuda_runtime_version = version;
        }
#endif
        provider = make_nvml_provider();
        sources.gpu = provider.get();
        const std::string name = "CUDA" + std::to_string(execution.main_gpu);
        if (ggml_backend_dev_t device = ggml_backend_dev_by_name(name.c_str())) {
            ggml_backend_dev_props properties{};
            ggml_backend_dev_get_props(device, &properties);
            if (properties.device_id != nullptr) {
                sources.device_pci_id = properties.device_id;
            }
        }
    }
    return capture_environment(build, hardware, os, execution, sources);
}

} // namespace

std::optional<std::string> normalize_pci_bus_id(std::string_view id) {
    static const std::regex pattern(
        "([0-9a-fA-F]{4}|[0-9a-fA-F]{8}):([0-9a-fA-F]{2}):([01][0-9a-fA-F])\\.([0-7])");
    std::string text(id);
    if (!std::regex_match(text, pattern)) {
        return std::nullopt;
    }
    for (char& c : text) {
        if (c >= 'A' && c <= 'F') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return text.find(':') == 4 ? "0000" + text : text;
}

Json capture_environment(const BuildInfo& build, const HardwareInfo& hardware,
                         const OperatingSystemInfo& os, const ExecutionOptions& execution,
                         const EnvironmentSources& sources) {
    return {
        {"fingerprint_version", 1},
        {"executable", executable_json(sources.executable)},
        {"build",
         {{"source_revision", optional_json(build.git_revision)},
          {"source_dirty", optional_json(build.git_dirty)},
          {"llama_cpp_revision", text_json(build.llama_revision)},
          {"build_type", text_json(build.build_type)},
          {"compiler", text_json(build.compiler)},
          {"cuda_compiled", sources.cuda_compiled},
          {"cuda_toolkit_version", sources.cuda_compiled ? text_json(sources.cuda_toolkit_version)
                                                         : Json("not_applicable")},
          {"cuda_architectures_requested", sources.cuda_compiled
                                               ? text_json(sources.cuda_architectures)
                                               : Json("not_applicable")},
          {"ggml_system_info", optional_json(sources.system_info)}}},
        {"gpu", gpu_json(execution, sources)},
        {"host",
         {{"architecture", text_json(hardware.architecture)},
          {"cpu_model", optional_json(hardware.cpu_model)},
          {"logical_cpus", optional_json(hardware.logical_cpus)},
          {"usable_cpus", optional_json(hardware.usable_cpus)},
          {"total_memory_bytes", optional_json(hardware.total_memory)},
          {"os_name", text_json(os.name)},
          {"os_distribution", optional_json(os.distribution)},
          {"kernel_release", optional_json(os.kernel_release)}}},
    };
}

std::optional<Json> run_probe_process(const std::function<Json()>& probe, std::string& reason) {
    int descriptors[2];
    if (pipe(descriptors) != 0) {
        reason = "cannot create a pipe: " + std::generic_category().message(errno);
        return std::nullopt;
    }
    const pid_t child = fork();
    if (child < 0) {
        reason = "cannot fork: " + std::generic_category().message(errno);
        close(descriptors[0]);
        close(descriptors[1]);
        return std::nullopt;
    }
    if (child == 0) {
        close(descriptors[0]);
        int status = 1;
        try {
            const std::string text = probe().dump();
            std::size_t offset = 0;
            while (offset < text.size()) {
                const ssize_t written =
                    write(descriptors[1], text.data() + offset, text.size() - offset);
                if (written > 0) {
                    offset += static_cast<std::size_t>(written);
                } else if (written == 0 || errno != EINTR) {
                    break;
                }
            }
            status = offset == text.size() ? 0 : 1;
        } catch (...) {
        }
        _exit(status); // skips the parent's atexit handlers and buffered output
    }

    close(descriptors[1]);
    std::string text;
    std::array<char, 8192> buffer;
    while (true) {
        const ssize_t count = read(descriptors[0], buffer.data(), buffer.size());
        if (count > 0) {
            text.append(buffer.data(), static_cast<std::size_t>(count));
        } else if (count == 0 || errno != EINTR) {
            break;
        }
    }
    close(descriptors[0]);
    int status = 0;
    pid_t waited = 0;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);

    if (waited == child && WIFSIGNALED(status)) {
        reason = "the probe process was terminated by signal " + std::to_string(WTERMSIG(status));
        return std::nullopt;
    }
    if (waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        if (Json result = Json::parse(text, nullptr, false); !result.is_discarded()) {
            return result;
        }
    }
    reason = "the probe process ended without a result";
    return std::nullopt;
}

Json capture_environment(const BuildInfo& build, const HardwareInfo& hardware,
                         const OperatingSystemInfo& os, const ExecutionOptions& execution) {
    EnvironmentSources sources;
    sources.cuda_compiled = backend_compiled(Backend::cuda);
#ifdef QUANTLEAK_CUDA_BUILD
    sources.cuda_toolkit_version = QUANTLEAK_CUDA_TOOLKIT_VERSION;
    sources.cuda_architectures = QUANTLEAK_CUDA_ARCHITECTURES;
#endif
    // Listing ggml backends initialises CUDA, and CUDA cannot be used in a child forked
    // after that. Every trial is such a child, so the probe must not run in this process.
    std::string reason;
    if (auto probed = run_probe_process(
            [&] { return probe_real_environment(build, hardware, os, execution, sources); },
            reason)) {
        return *probed;
    }
    sources.gpu_failure = "the environment could not be probed: " + reason;
    return capture_environment(build, hardware, os, execution, sources);
}

} // namespace quantleak
