#include "../check.hpp"
#include "quantleak/environment.hpp"

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using namespace quantleak;
using Json = nlohmann::json;

struct FakeProvider : GpuTelemetryProvider {
    bool present = true;
    std::optional<std::uint32_t> count = 1;
    std::vector<GpuDeviceReading> devices;
    std::optional<std::string> driver = "580.82.07";
    std::optional<int> cuda_driver = 13000;

    std::string source() const override { return "fake"; }
    bool available(std::string& reason) override {
        if (!present) {
            reason = "no driver";
        }
        return present;
    }
    std::optional<std::string> driver_version() override { return driver; }
    std::optional<int> cuda_driver_version() override { return cuda_driver; }
    std::optional<std::uint32_t> visible_device_count() override { return count; }
    std::optional<GpuDeviceReading> device(std::uint32_t index) override {
        if (index >= devices.size()) {
            return std::nullopt;
        }
        return devices[index];
    }
    std::optional<std::vector<GpuProcessUsage>> compute_processes(std::uint32_t) override {
        return std::nullopt;
    }
};

GpuDeviceReading device(const std::string& pci, const std::string& uuid = "GPU-1") {
    GpuDeviceReading reading;
    reading.name = "Tesla T4";
    reading.uuid = uuid;
    reading.total = 16106127360ULL;
    reading.pci_bus_id = pci;
    reading.compute_capability_major = 7;
    reading.compute_capability_minor = 5;
    return reading;
}

const BuildInfo build{"0.3.0", std::string(40, '1'), false, std::string(40, '2'), "GNU 13", "Release"};
const HardwareInfo hardware{"x86_64", "Fake CPU", 4, 8, 6, 1000, 500, 0.5};
const OperatingSystemInfo os{"Linux", "Ubuntu 24.04", "6.8.0"};

void test_executable() {
    const auto capture = [](const std::filesystem::path& path) {
        EnvironmentSources sources;
        sources.executable = path;
        return capture_environment(build, hardware, os, {}, sources).at("executable");
    };
    const auto file = std::filesystem::temp_directory_path() /
                      ("quantleak-capture-" + std::to_string(::getpid()));
    std::ofstream(file, std::ios::binary) << "abc";
    const Json known = capture(file);
    std::filesystem::remove(file);
    check(known.at("status") == "available" && known.at("size_bytes") == 3 &&
              known.at("sha256") ==
                  "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "known executable SHA-256");
    for (const std::filesystem::path& path : {file, std::filesystem::temp_directory_path()}) {
        const Json failed = capture(path);
        check(failed.at("status") == "unavailable" && failed.at("sha256").is_null() &&
                  failed.at("size_bytes").is_null() &&
                  !failed.at("detail").get<std::string>().empty(),
              "a missing file or a directory is unavailable with a reason");
    }
}

void test_cpu_build_and_host() {
    EnvironmentSources sources;
    sources.system_info = "CPU : AVX2 = 1 | ";
    sources.cuda_runtime_version = 13000; // must not leak into a CPU run
    const Json environment = capture_environment(build, hardware, os, {}, sources);
    check(environment.at("fingerprint_version") == 1, "fingerprint version");
    check(environment.at("build") ==
              Json({{"source_revision", std::string(40, '1')},
                    {"source_dirty", false},
                    {"llama_cpp_revision", std::string(40, '2')},
                    {"build_type", "Release"},
                    {"compiler", "GNU 13"},
                    {"cuda_compiled", false},
                    {"cuda_toolkit_version", "not_applicable"},
                    {"cuda_architectures_requested", "not_applicable"},
                    {"ggml_system_info", "CPU : AVX2 = 1 | "}}),
          "build fields of a CPU-only build");
    bool all = environment.at("gpu").size() == 12;
    for (const auto& [key, value] : environment.at("gpu").items()) {
        all = all && value == "not_applicable";
    }
    check(all, "every gpu field of a CPU run is not_applicable");
    check(environment.at("host") == Json({{"architecture", "x86_64"},
                                          {"cpu_model", "Fake CPU"},
                                          {"logical_cpus", 8},
                                          {"usable_cpus", 6},
                                          {"total_memory_bytes", 1000},
                                          {"os_name", "Linux"},
                                          {"os_distribution", "Ubuntu 24.04"},
                                          {"kernel_release", "6.8.0"}}),
          "host fields");

    sources.cuda_compiled = true;
    sources.cuda_toolkit_version = "13.0.88";
    sources.cuda_architectures = "75,80";
    const Json cuda = capture_environment(build, hardware, os, {}, sources);
    check(cuda.at("build").at("cuda_compiled") == true &&
              cuda.at("build").at("cuda_toolkit_version") == "13.0.88" &&
              cuda.at("build").at("cuda_architectures_requested") == "75,80" &&
              cuda.at("gpu").at("status") == "not_applicable",
          "a CUDA build running on the CPU backend");

    const Json empty = capture_environment({}, {}, {}, {}, EnvironmentSources{});
    check(empty.at("build").at("source_revision").is_null() &&
              empty.at("build").at("source_dirty").is_null() &&
              empty.at("build").at("compiler").is_null() &&
              empty.at("build").at("ggml_system_info").is_null() &&
              empty.at("host").at("architecture").is_null() &&
              empty.at("host").at("cpu_model").is_null(),
          "missing sources are null");

    HardwareInfo odd = hardware;
    odd.cpu_model = "bad \xff cpu";
    check(capture_environment(build, odd, os, {}, sources).at("host").at("cpu_model") ==
              "bad \xEF\xBF\xBD cpu",
          "invalid UTF-8 from the system is replaced");
}

void test_pci_normalization() {
    const std::string canonical = "0000000a:3b:1f.0";
    for (const char* text : {"000a:3b:1f.0", "000A:3B:1F.0", "0000000A:3b:1F.0"}) {
        check(normalize_pci_bus_id(text) == canonical, std::string("normalizes ") + text);
    }
    for (const char* text : {"", "3b:1f.0", "0000:00:04", "0000:00:24.0", "0000:00:04.8",
                             "0000:00:04.0-v1", "0000:00:04.0 x", "00000:00:04.0"}) {
        check(!normalize_pci_bus_id(text), std::string("rejects '") + text + "'");
    }
}

void test_gpu() {
    FakeProvider provider;
    provider.devices = {device("00000000:00:05.0", "GPU-0"), device("00000000:00:04.0")};
    provider.count = 2;
    ExecutionOptions execution;
    execution.backend = Backend::cuda;
    EnvironmentSources sources;
    sources.gpu = &provider;
    sources.device_pci_id = "0000:00:04.0";
    sources.cuda_runtime_version = 12080;
    const auto gpu = [&] {
        return capture_environment(build, hardware, os, execution, sources).at("gpu");
    };
    Json expected = {{"status", "available"},
                     {"detail", "NVML device matched by PCI bus id"},
                     {"cuda_device", "CUDA0"},
                     {"nvml_index", 1},
                     {"pci_bus_id", "00000000:00:04.0"},
                     {"name", "Tesla T4"},
                     {"uuid", "GPU-1"},
                     {"memory_total_bytes", 16106127360ULL},
                     {"compute_capability", "7.5"},
                     {"driver_version", "580.82.07"},
                     {"cuda_driver_version", "13.0"},
                     {"cuda_runtime_version", "12.8"}};
    check(gpu() == expected, "the GPU is matched by PCI bus id, not by index");

    provider.driver.reset();
    provider.cuda_driver.reset();
    provider.devices[1].compute_capability_minor.reset();
    provider.devices[1].total = 0;
    sources.cuda_runtime_version.reset();
    for (const char* field : {"driver_version", "cuda_driver_version", "compute_capability",
                              "memory_total_bytes", "cuda_runtime_version"}) {
        expected[field] = nullptr;
    }
    check(gpu() == expected, "readings the driver does not provide are null");

    const auto unavailable = [&](const std::string& reason) {
        const Json value = gpu();
        check(value.at("status") == "unavailable" && value.at("name").is_null() &&
                  value.at("nvml_index").is_null() &&
                  value.at("detail").get<std::string>().find(reason) != std::string::npos,
              "gpu unavailable: " + reason);
    };
    provider.count.reset();
    unavailable("device count is unknown");
    provider.count = 1;
    unavailable("no NVML device has PCI bus id 00000000:00:04.0");
    provider.count = 3;
    unavailable("NVML device 2 has no readable PCI bus id");
    provider.devices.push_back(device("0000:00:04.0", "GPU-2"));
    unavailable("several NVML devices");
    provider.present = false;
    unavailable("NVML is unavailable: no driver");
    sources.gpu = nullptr;
    unavailable("no NVML provider");
    sources.device_pci_id = "0000:00:04.0-v0";
    unavailable("unusable PCI bus id");
    sources.device_pci_id.reset();
    unavailable("was not found");
    sources.gpu_failure = "probe died";
    unavailable("probe died");
}

void test_probe_process() {
    static int touched = 0;
    std::string reason;
    const std::string large(300000, 'x');
    const auto result = run_probe_process(
        [&] {
            ++touched;
            return Json{{"text", large}};
        },
        reason);
    check(result && result->at("text") == large, "the probe result crosses the pipe");
    check(touched == 0, "the probe leaves this process untouched");
    check(!run_probe_process([]() -> Json { throw std::runtime_error("boom"); }, reason) &&
              reason.find("without a result") != std::string::npos,
          "a throwing probe fails");
    check(!run_probe_process(
              []() -> Json {
                  std::signal(SIGABRT, SIG_DFL);
                  std::abort();
              },
              reason) &&
              reason.find("signal " + std::to_string(SIGABRT)) != std::string::npos,
          "a crashing probe fails with its signal");
}

void test_real_sources() {
    const Json environment = capture_environment(build, hardware, os, {});
    check(environment.at("executable").at("status") == "available" &&
              environment.at("executable").at("size_bytes") ==
                  std::filesystem::file_size("/proc/self/exe") &&
              !environment.at("build").at("ggml_system_info").is_null() &&
              environment.at("build").at("cuda_compiled") == backend_compiled(Backend::cuda),
          "real sources describe this executable");
    if (!backend_compiled(Backend::cuda)) {
        ExecutionOptions cuda;
        cuda.backend = Backend::cuda;
        const Json gpu = capture_environment(build, hardware, os, cuda).at("gpu");
        check(gpu.at("status") == "unavailable" && gpu.at("cuda_runtime_version").is_null(),
              "without a ggml CUDA device the GPU is unavailable, whatever the host has");
    }
}

} // namespace

int main() {
    test_executable();
    test_cpu_build_and_host();
    test_pci_normalization();
    test_gpu();
    test_probe_process();
    test_real_sources();
    return finish();
}
