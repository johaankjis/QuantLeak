// The NVML provider against a fake NVML library injected through NvmlLibraryLoader:
// GPU-present, degraded and failing drivers, on any host. The struct layouts here are
// written out independently of src/gpu_telemetry.cpp.

#include "../check.hpp"
#include "provider_checks.hpp"
#include "quantleak/gpu_telemetry.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>

namespace {

using namespace quantleak;

struct FakeMemory {
    unsigned long long total, free, used;
};
struct FakePciInfoV3 {
    char legacy_id[16];
    unsigned int domain, bus, device, device_id, subsystem_id;
    char id[32];
};
static_assert(sizeof(FakePciInfoV3) == 68);
struct FakeProcess {
    unsigned int pid;
    unsigned long long used;
    unsigned int gpu_instance, compute_instance;
};

constexpr int kSuccess = 0;
constexpr int kNotSupported = 3;
constexpr int kInsufficientSize = 7;
constexpr int kUnknown = 999;

// State of the fake driver; reset for each library.
struct Driver {
    int init_status = kSuccess;
    int count_status = kSuccess;
    unsigned int devices = 1;
    int identity_status = kSuccess; // PCI info, compute capability, CUDA driver version
    int cuda_version = 13000;
    int initialized = 0;
    int shutdowns = 0;
    int opened = 0;
    int closed = 0;
} driver;

int init() {
    driver.initialized += driver.init_status == kSuccess ? 1 : 0;
    return driver.init_status;
}
int shutdown() {
    ++driver.shutdowns;
    return kSuccess;
}
int device_count(unsigned int* count) {
    *count = driver.devices;
    return driver.count_status;
}
int device_handle(unsigned int index, void** handle) {
    *handle = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x1000 + index));
    return index < driver.devices ? kSuccess : 2;
}
int memory_info(void*, FakeMemory* memory) {
    *memory = {16106127360ULL, 15000000000ULL, 1106127360ULL};
    return kSuccess;
}
int device_name(void*, char* buffer, unsigned int size) {
    std::snprintf(buffer, size, "Tesla T4");
    return kSuccess;
}
int device_uuid(void*, char* buffer, unsigned int size) {
    std::snprintf(buffer, size, "GPU-11112222-3333-4444-5555-666677778888");
    return kSuccess;
}
int driver_version(char* buffer, unsigned int size) {
    std::snprintf(buffer, size, "580.82.07");
    return kSuccess;
}
int cuda_driver_version(int* version) {
    *version = driver.cuda_version;
    return driver.identity_status;
}
int pci_info_v3(void*, FakePciInfoV3* info) {
    *info = {"0000:00:04.0", 0, 0, 4, 0x1EB810DE, 0x12A210DE, "00000000:00:04.0"};
    return driver.identity_status;
}
// The older struct has reserved words after subsystem_id and no long id.
int pci_info_legacy(void*, FakePciInfoV3* info) {
    std::memcpy(info->legacy_id, "0000:00:04.0", 13);
    info->device = 4;
    return driver.identity_status;
}
int compute_capability(void*, int* major, int* minor) {
    *major = 7;
    *minor = 5;
    return driver.identity_status;
}
int processes_v3(void*, unsigned int* count, FakeProcess* processes) {
    const unsigned int capacity = *count;
    *count = 2;
    if (processes == nullptr || capacity < 2) {
        return kInsufficientSize;
    }
    processes[0] = {4242, 512ULL << 20U, 0, 0};
    processes[1] = {4243, ~0ULL, 0, 0}; // NVML_VALUE_NOT_AVAILABLE
    return kSuccess;
}
int processes_unsupported(void*, unsigned int*, FakeProcess*) { return kNotSupported; }
// Unsuffixed entry point: the 16-byte nvmlProcessInfo_v1_t layout.
struct FakeProcessV1 {
    unsigned int pid;
    unsigned long long used;
};
static_assert(sizeof(FakeProcess) == 24, "_v2/_v3 process info is 24 bytes");
static_assert(sizeof(FakeProcessV1) == 16, "v1 process info is 16 bytes");
int processes_v1(void*, unsigned int* count, FakeProcessV1* processes) {
    const unsigned int capacity = *count;
    *count = 2;
    if (processes == nullptr || capacity < 2) {
        return kInsufficientSize;
    }
    processes[0] = {5151, 256ULL << 20U};
    processes[1] = {5152, 128ULL << 20U};
    return kSuccess;
}

using Symbols = std::map<std::string, void*>;

template <typename Function>
void* symbol(Function* function) {
    return reinterpret_cast<void*>(function);
}

Symbols current_driver() {
    return {{"nvmlInit_v2", symbol(init)},
            {"nvmlShutdown", symbol(shutdown)},
            {"nvmlDeviceGetCount_v2", symbol(device_count)},
            {"nvmlDeviceGetHandleByIndex_v2", symbol(device_handle)},
            {"nvmlDeviceGetMemoryInfo", symbol(memory_info)},
            {"nvmlDeviceGetName", symbol(device_name)},
            {"nvmlDeviceGetUUID", symbol(device_uuid)},
            {"nvmlSystemGetDriverVersion", symbol(driver_version)},
            {"nvmlSystemGetCudaDriverVersion_v2", symbol(cuda_driver_version)},
            {"nvmlDeviceGetPciInfo_v3", symbol(pci_info_v3)},
            {"nvmlDeviceGetCudaComputeCapability", symbol(compute_capability)},
            {"nvmlDeviceGetComputeRunningProcesses_v3", symbol(processes_v3)}};
}

std::unique_ptr<GpuTelemetryProvider> provider_for(Symbols symbols) {
    NvmlLibraryLoader loader;
    loader.name = "fake-nvml";
    loader.open = [](std::string&) -> void* {
        ++driver.opened;
        return &driver;
    };
    loader.symbol = [symbols = std::move(symbols)](void*, const char* name) -> void* {
        const auto found = symbols.find(name);
        return found == symbols.end() ? nullptr : found->second;
    };
    loader.close = [](void*) { ++driver.closed; };
    return make_nvml_provider(std::move(loader));
}

void check_released(const std::string& name) {
    check(driver.opened == 1 && driver.closed == 1, name + ": library closed exactly once");
    check(driver.shutdowns == driver.initialized, name + ": shutdown matches successful init");
}

void test_gpu_present() {
    driver = {};
    {
        const auto provider = provider_for(current_driver());
        check_available_nvml_provider(*provider, "fake GPU");
        check(provider->cuda_driver_version() == 13000, "CUDA driver version value");
        const auto device = provider->device(0);
        check(device && device->pci_bus_id == "00000000:00:04.0", "PCI bus id value");
        check(device && device->compute_capability_major == 7U &&
                  device->compute_capability_minor == 5U,
              "compute capability value");
        check(device && device->name == "Tesla T4" && device->total == 16106127360ULL &&
                  device->free == 15000000000ULL && device->used == 1106127360ULL,
              "device name and memory values");
        const auto processes = provider->compute_processes(0);
        check(processes && processes->size() == 2 && processes->at(0).pid == 4242 &&
                  processes->at(0).used == 512ULL << 20U && processes->at(1).pid == 4243 &&
                  !processes->at(1).used,
              "process listing, with unattributed memory left empty");
    }
    check_released("fake GPU");
}

void test_older_entry_points() {
    for (const char* name : {"nvmlDeviceGetPciInfo_v2", "nvmlDeviceGetPciInfo"}) {
        driver = {};
        Symbols symbols = current_driver();
        symbols.erase("nvmlDeviceGetPciInfo_v3");
        symbols.erase("nvmlSystemGetCudaDriverVersion_v2");
        symbols[name] = symbol(pci_info_legacy);
        symbols["nvmlSystemGetCudaDriverVersion"] = symbol(cuda_driver_version);
        const auto provider = provider_for(std::move(symbols));
        check_available_nvml_provider(*provider, std::string("older driver, ") + name);
        const auto device = provider->device(0);
        check(device && device->pci_bus_id == "00000000:00:04.0",
              "short PCI bus id is widened to the current form");
    }
}

// Optional facts that the driver cannot give are empty; the rest still works.
void check_identity_missing(GpuTelemetryProvider& provider, const std::string& name) {
    std::string reason;
    check(provider.available(reason), name + ": provider still available");
    check(!provider.cuda_driver_version(), name + ": CUDA driver version empty");
    const auto device = provider.device(0);
    check(device && device->total > 0 && device->name == "Tesla T4", name + ": device still read");
    check(device && !device->pci_bus_id && !device->compute_capability_major &&
              !device->compute_capability_minor,
          name + ": PCI bus id and compute capability empty");
}

void test_missing_identity() {
    driver = {};
    Symbols symbols = current_driver();
    for (const char* name : {"nvmlSystemGetCudaDriverVersion_v2", "nvmlDeviceGetPciInfo_v3",
                             "nvmlDeviceGetCudaComputeCapability"}) {
        symbols.erase(name);
    }
    check_identity_missing(*provider_for(symbols), "symbols absent");

    driver = {};
    driver.identity_status = kNotSupported;
    check_identity_missing(*provider_for(current_driver()), "calls unsupported");

    driver = {};
    driver.cuda_version = 0;
    check(!provider_for(current_driver())->cuda_driver_version(),
          "a zero CUDA driver version is empty");
}

void test_process_listing_unsupported() {
    driver = {};
    Symbols symbols = current_driver();
    symbols["nvmlDeviceGetComputeRunningProcesses_v3"] = symbol(processes_unsupported);
    const auto provider = provider_for(std::move(symbols));
    check(!provider->compute_processes(0), "unsupported process listing is empty, not zero");
    check_available_nvml_provider(*provider, "no process listing");
}

// Drivers exposing _v2 but not _v3 use the same 24-byte layout as _v3; reading it with
// the 16-byte v1 layout would misread every entry after the first.
void test_process_listing_entry_point_layouts() {
    driver = {};
    Symbols v2_only = current_driver();
    v2_only.erase("nvmlDeviceGetComputeRunningProcesses_v3");
    v2_only["nvmlDeviceGetComputeRunningProcesses_v2"] = symbol(processes_v3);
    auto processes = provider_for(std::move(v2_only))->compute_processes(0);
    check(processes && processes->size() == 2, "_v2-only driver lists both processes");
    check(processes && processes->size() == 2 && (*processes)[0].pid == 4242 &&
              (*processes)[0].used == (512ULL << 20U) && (*processes)[1].pid == 4243 &&
              !(*processes)[1].used,
          "_v2-only driver entries are read with the 24-byte layout");

    Symbols v1_only = current_driver();
    v1_only.erase("nvmlDeviceGetComputeRunningProcesses_v3");
    v1_only["nvmlDeviceGetComputeRunningProcesses"] = symbol(processes_v1);
    processes = provider_for(std::move(v1_only))->compute_processes(0);
    check(processes && processes->size() == 2 && (*processes)[0].pid == 5151 &&
              (*processes)[0].used == (256ULL << 20U) && (*processes)[1].pid == 5152 &&
              (*processes)[1].used == (128ULL << 20U),
          "unsuffixed entry point is read with the 16-byte layout");
}

void test_visible_device_count_unknown_when_unavailable() {
    driver = {};
    Symbols symbols = current_driver();
    symbols.erase("nvmlInit_v2");
    check(!provider_for(std::move(symbols))->visible_device_count(),
          "visible device count is empty when NVML is unusable");
}

void test_multiple_devices() {
    driver = {};
    driver.devices = 2;
    const auto provider = provider_for(current_driver());
    check(provider->device(1) && !provider->device(2), "device index is bounded by the count");
    check(provider->visible_device_count() == std::optional<std::uint32_t>(2U),
          "visible device count reports both devices");
    GpuMemorySampler sampler(*provider, GpuSamplerOptions{});
    sampler.record_baseline();
    check(sampler.stop().detail.find("multiple NVML devices detected (2)") != std::string::npos,
          "sampler notes multiple devices");
}

void test_unusable_library() {
    const auto expect = [](const std::string& name, const std::string& reason, Symbols symbols) {
        {
            const auto provider = provider_for(std::move(symbols));
            check_unavailable_nvml_provider(*provider, name, reason);
        }
        check_released(name);
    };
    driver = {};
    driver.init_status = kUnknown;
    expect("init failure", "nvmlInit_v2 failed with NVML status 999", current_driver());
    driver = {};
    driver.count_status = kUnknown;
    expect("count failure", "nvmlDeviceGetCount_v2 failed with NVML status 999", current_driver());
    driver = {};
    driver.devices = 0;
    expect("no devices", "NVML initialized but reported 0 GPU devices", current_driver());
    for (const char* required : {"nvmlInit_v2", "nvmlShutdown", "nvmlDeviceGetCount_v2",
                                 "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetMemoryInfo"}) {
        driver = {};
        Symbols symbols = current_driver();
        symbols.erase(required);
        expect(std::string("without ") + required,
               "fake-nvml is missing required NVML entry points", std::move(symbols));
    }
}

void test_loader_failures() {
    NvmlLibraryLoader failing;
    failing.name = "fake-nvml";
    failing.open = [](std::string& error) -> void* {
        error = "no such file";
        return nullptr;
    };
    check_unavailable_nvml_provider(*make_nvml_provider(failing), "load failure",
                                    "failed to load fake-nvml: no such file");
    check_unavailable_nvml_provider(*make_nvml_provider(NvmlLibraryLoader{}), "empty loader",
                                    "unexpected error while initializing NVML");
}

} // namespace

int main() {
    test_gpu_present();
    test_older_entry_points();
    test_missing_identity();
    test_process_listing_unsupported();
    test_process_listing_entry_point_layouts();
    test_visible_device_count_unknown_when_unavailable();
    test_multiple_devices();
    test_unusable_library();
    test_loader_failures();
    return finish();
}
