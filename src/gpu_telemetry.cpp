// GPU memory telemetry: runtime-loaded NVML provider and polling sampler.
// Normative semantics: docs/milestones/m4a-contract.md, section 3.

#include "quantleak/gpu_telemetry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace quantleak {
namespace {

std::uint32_t current_process_id() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    const pid_t pid = ::getpid();
    return pid > 0 ? static_cast<std::uint32_t>(pid) : 0U;
#else
    return 0U;
#endif
}

// Minimal NVML ABI declarations (no nvml.h or CUDA headers required).
using nvmlReturn_t = int;
struct nvmlDevice_st;
using nvmlDevice_t = nvmlDevice_st*;

constexpr nvmlReturn_t kNvmlSuccess = 0;
constexpr nvmlReturn_t kNvmlErrorInsufficientSize = 7;
constexpr unsigned long long kNvmlValueNotAvailable = 0xFFFFFFFFFFFFFFFFULL;

struct nvmlMemory_t {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

// ABI used by the unsuffixed nvmlDeviceGetComputeRunningProcesses (16 bytes).
struct nvmlProcessInfo_v1_t {
    unsigned int pid;
    unsigned long long usedGpuMemory;
};

// ABI used by nvmlDeviceGetComputeRunningProcesses_v2 and _v3 (24 bytes; NVIDIA's
// nvidia-ml-py 13.620.70 defines c_nvmlProcessInfo_v3_t = c_nvmlProcessInfo_v2_t).
struct nvmlProcessInfo_v2_t {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};

// ABI used by nvmlDeviceGetPciInfo_v3. The older entry points write a shorter struct
// that shares the fields up to pciSubSystemId, so this one is large enough for all.
struct nvmlPciInfo_t {
    char busIdLegacy[16]; // "0000:00:04.0"
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32]; // "00000000:00:04.0"
};

template <std::size_t Size>
std::string bounded_string(const char (&buffer)[Size]) {
    return std::string(buffer, ::strnlen(buffer, Size));
}

class NvmlProvider final : public GpuTelemetryProvider {
public:
    explicit NvmlProvider(NvmlLibraryLoader loader) noexcept : loader_(std::move(loader)) {
        try {
            init();
        } catch (...) {
            available_ = false;
            unavailable_reason_ = "unexpected error while initializing NVML";
            cleanup();
        }
    }

    ~NvmlProvider() noexcept override { cleanup(); }

    NvmlProvider(const NvmlProvider&) = delete;
    NvmlProvider& operator=(const NvmlProvider&) = delete;

    [[nodiscard]] std::string source() const override { return "nvml"; }

    bool available(std::string& reason) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!available_) {
            reason = unavailable_reason_;
            return false;
        }
        reason.clear();
        return true;
    }

    [[nodiscard]] std::uint32_t device_count() const noexcept { return device_count_; }

    std::optional<std::string> driver_version() override {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!available_ || get_driver_version_ == nullptr) {
                return std::nullopt;
            }
            std::array<char, 128> buffer{};
            if (get_driver_version_(buffer.data(), static_cast<unsigned int>(buffer.size())) !=
                kNvmlSuccess) {
                return std::nullopt;
            }
            buffer.back() = '\0';
            std::string version(buffer.data());
            if (version.empty()) {
                return std::nullopt;
            }
            return version;
        } catch (...) {
            return std::nullopt;
        }
    }

    std::optional<std::uint32_t> visible_device_count() override {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!available_) {
                return std::nullopt;
            }
            return device_count_;
        } catch (...) {
            return std::nullopt;
        }
    }

    std::optional<int> cuda_driver_version() override {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            int version = 0;
            if (!available_ || get_cuda_driver_version_ == nullptr ||
                get_cuda_driver_version_(&version) != kNvmlSuccess || version <= 0) {
                return std::nullopt;
            }
            return version;
        } catch (...) {
            return std::nullopt;
        }
    }

    std::optional<GpuDeviceReading> device(std::uint32_t index) override {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!available_ || index >= device_count_ || get_handle_by_index_ == nullptr ||
                get_memory_info_ == nullptr) {
                return std::nullopt;
            }

            nvmlDevice_t handle = nullptr;
            if (get_handle_by_index_(index, &handle) != kNvmlSuccess || handle == nullptr) {
                return std::nullopt;
            }

            nvmlMemory_t mem{};
            if (get_memory_info_(handle, &mem) != kNvmlSuccess) {
                return std::nullopt;
            }

            GpuDeviceReading reading;
            reading.total = static_cast<std::uint64_t>(mem.total);
            reading.free = static_cast<std::uint64_t>(mem.free);
            reading.used = static_cast<std::uint64_t>(mem.used);

            if (get_name_ != nullptr) {
                std::array<char, 128> name_buf{};
                if (get_name_(handle, name_buf.data(), static_cast<unsigned int>(name_buf.size())) ==
                    kNvmlSuccess) {
                    name_buf.back() = '\0';
                    reading.name = name_buf.data();
                }
            }
            if (get_uuid_ != nullptr) {
                std::array<char, 128> uuid_buf{};
                if (get_uuid_(handle, uuid_buf.data(), static_cast<unsigned int>(uuid_buf.size())) ==
                    kNvmlSuccess) {
                    uuid_buf.back() = '\0';
                    std::string uuid(uuid_buf.data());
                    if (!uuid.empty()) {
                        reading.uuid = std::move(uuid);
                    }
                }
            }
            reading.pci_bus_id = pci_bus_id(handle);
            if (get_compute_capability_ != nullptr) {
                int major = 0;
                int minor = 0;
                if (get_compute_capability_(handle, &major, &minor) == kNvmlSuccess && major > 0 &&
                    minor >= 0) {
                    reading.compute_capability_major = static_cast<std::uint32_t>(major);
                    reading.compute_capability_minor = static_cast<std::uint32_t>(minor);
                }
            }
            return reading;
        } catch (...) {
            return std::nullopt;
        }
    }

    std::optional<std::vector<GpuProcessUsage>> compute_processes(std::uint32_t index) override {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!available_ || index >= device_count_ || get_handle_by_index_ == nullptr) {
                return std::nullopt;
            }

            nvmlDevice_t handle = nullptr;
            if (get_handle_by_index_(index, &handle) != kNvmlSuccess || handle == nullptr) {
                return std::nullopt;
            }

            if (get_compute_processes_v3_ != nullptr) {
                return query_processes<nvmlProcessInfo_v2_t>(handle, get_compute_processes_v3_);
            }
            if (get_compute_processes_v2_ != nullptr) {
                return query_processes<nvmlProcessInfo_v2_t>(handle, get_compute_processes_v2_);
            }
            if (get_compute_processes_v1_ != nullptr) {
                return query_processes<nvmlProcessInfo_v1_t>(handle, get_compute_processes_v1_);
            }
            return std::nullopt;
        } catch (...) {
            return std::nullopt;
        }
    }

private:
    using InitFn = nvmlReturn_t (*)();
    using ShutdownFn = nvmlReturn_t (*)();
    using DeviceGetCountFn = nvmlReturn_t (*)(unsigned int*);
    using DeviceGetHandleByIndexFn = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
    using DeviceGetMemoryInfoFn = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t*);
    using DeviceGetNameFn = nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int);
    using DeviceGetUuidFn = nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int);
    using SystemGetDriverVersionFn = nvmlReturn_t (*)(char*, unsigned int);
    using SystemGetCudaDriverVersionFn = nvmlReturn_t (*)(int*);
    using DeviceGetPciInfoFn = nvmlReturn_t (*)(nvmlDevice_t, nvmlPciInfo_t*);
    using DeviceGetComputeCapabilityFn = nvmlReturn_t (*)(nvmlDevice_t, int*, int*);
    using ComputeProcessesV3Fn = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*,
                                                  nvmlProcessInfo_v2_t*);
    using ComputeProcessesV1Fn = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*,
                                                  nvmlProcessInfo_v1_t*);

    // Always in the current NVML form with an 8-digit domain ("00000000:00:04.0").
    std::optional<std::string> pci_bus_id(nvmlDevice_t handle) const {
        nvmlPciInfo_t info{};
        if (get_pci_info_v3_ != nullptr) {
            if (get_pci_info_v3_(handle, &info) != kNvmlSuccess) {
                return std::nullopt;
            }
            std::string id = bounded_string(info.busId);
            return id.empty() ? std::nullopt : std::optional<std::string>(std::move(id));
        }
        if (get_pci_info_legacy_ == nullptr ||
            get_pci_info_legacy_(handle, &info) != kNvmlSuccess) {
            return std::nullopt;
        }
        std::string id = bounded_string(info.busIdLegacy);
        if (id.empty()) {
            return std::nullopt;
        }
        return id.find(':') == 4 ? "0000" + id : id;
    }

    template <typename Entry, typename QueryFn>
    static std::optional<std::vector<GpuProcessUsage>> query_processes(nvmlDevice_t handle,
                                                                       QueryFn fn) {
        unsigned int count = 0;
        nvmlReturn_t rc = fn(handle, &count, nullptr);
        if (rc == kNvmlSuccess && count == 0) {
            return std::vector<GpuProcessUsage>{};
        }
        if (rc != kNvmlErrorInsufficientSize && rc != kNvmlSuccess) {
            return std::nullopt;
        }

        std::vector<Entry> entries;
        for (int attempt = 0; attempt < 4; ++attempt) {
            const unsigned int capacity = std::max(count, 16U) + 8U;
            entries.assign(capacity, Entry{});
            count = capacity;
            rc = fn(handle, &count, entries.data());
            if (rc == kNvmlSuccess) {
                const std::size_t valid =
                    std::min<std::size_t>(count, entries.size());
                std::vector<GpuProcessUsage> result;
                result.reserve(valid);
                for (std::size_t i = 0; i < valid; ++i) {
                    GpuProcessUsage usage;
                    usage.pid = static_cast<std::uint32_t>(entries[i].pid);
                    if (entries[i].usedGpuMemory != kNvmlValueNotAvailable) {
                        usage.used = static_cast<std::uint64_t>(entries[i].usedGpuMemory);
                    }
                    result.push_back(usage);
                }
                return result;
            }
            if (rc != kNvmlErrorInsufficientSize) {
                return std::nullopt;
            }
        }
        return std::nullopt;
    }

    void init() {
        std::string error;
        library_ = loader_.open(error);
        if (library_ == nullptr) {
            unavailable_reason_ = "failed to load " + loader_.name;
            if (!error.empty()) {
                unavailable_reason_ += ": " + error;
            }
            return;
        }

        const auto resolve = [&](const char* symbol) { return loader_.symbol(library_, symbol); };

        init_fn_ = reinterpret_cast<InitFn>(resolve("nvmlInit_v2"));
        if (init_fn_ == nullptr) {
            init_fn_ = reinterpret_cast<InitFn>(resolve("nvmlInit"));
        }
        shutdown_fn_ = reinterpret_cast<ShutdownFn>(resolve("nvmlShutdown"));
        get_count_ = reinterpret_cast<DeviceGetCountFn>(resolve("nvmlDeviceGetCount_v2"));
        if (get_count_ == nullptr) {
            get_count_ = reinterpret_cast<DeviceGetCountFn>(resolve("nvmlDeviceGetCount"));
        }
        get_handle_by_index_ =
            reinterpret_cast<DeviceGetHandleByIndexFn>(resolve("nvmlDeviceGetHandleByIndex_v2"));
        if (get_handle_by_index_ == nullptr) {
            get_handle_by_index_ =
                reinterpret_cast<DeviceGetHandleByIndexFn>(resolve("nvmlDeviceGetHandleByIndex"));
        }
        get_memory_info_ =
            reinterpret_cast<DeviceGetMemoryInfoFn>(resolve("nvmlDeviceGetMemoryInfo"));
        get_name_ = reinterpret_cast<DeviceGetNameFn>(resolve("nvmlDeviceGetName"));
        get_uuid_ = reinterpret_cast<DeviceGetUuidFn>(resolve("nvmlDeviceGetUUID"));
        get_driver_version_ =
            reinterpret_cast<SystemGetDriverVersionFn>(resolve("nvmlSystemGetDriverVersion"));
        get_cuda_driver_version_ = reinterpret_cast<SystemGetCudaDriverVersionFn>(
            resolve("nvmlSystemGetCudaDriverVersion_v2"));
        if (get_cuda_driver_version_ == nullptr) {
            get_cuda_driver_version_ = reinterpret_cast<SystemGetCudaDriverVersionFn>(
                resolve("nvmlSystemGetCudaDriverVersion"));
        }
        get_pci_info_v3_ =
            reinterpret_cast<DeviceGetPciInfoFn>(resolve("nvmlDeviceGetPciInfo_v3"));
        get_pci_info_legacy_ =
            reinterpret_cast<DeviceGetPciInfoFn>(resolve("nvmlDeviceGetPciInfo_v2"));
        if (get_pci_info_legacy_ == nullptr) {
            get_pci_info_legacy_ =
                reinterpret_cast<DeviceGetPciInfoFn>(resolve("nvmlDeviceGetPciInfo"));
        }
        get_compute_capability_ = reinterpret_cast<DeviceGetComputeCapabilityFn>(
            resolve("nvmlDeviceGetCudaComputeCapability"));
        get_compute_processes_v3_ = reinterpret_cast<ComputeProcessesV3Fn>(
            resolve("nvmlDeviceGetComputeRunningProcesses_v3"));
        get_compute_processes_v2_ = reinterpret_cast<ComputeProcessesV3Fn>(
            resolve("nvmlDeviceGetComputeRunningProcesses_v2"));
        get_compute_processes_v1_ = reinterpret_cast<ComputeProcessesV1Fn>(
            resolve("nvmlDeviceGetComputeRunningProcesses"));

        if (init_fn_ == nullptr || shutdown_fn_ == nullptr || get_count_ == nullptr ||
            get_handle_by_index_ == nullptr || get_memory_info_ == nullptr) {
            unavailable_reason_ = loader_.name + " is missing required NVML entry points";
            cleanup();
            return;
        }

        const nvmlReturn_t init_rc = init_fn_();
        if (init_rc != kNvmlSuccess) {
            unavailable_reason_ =
                "nvmlInit_v2 failed with NVML status " + std::to_string(init_rc);
            cleanup();
            return;
        }
        initialized_ = true;

        unsigned int count = 0;
        const nvmlReturn_t count_rc = get_count_(&count);
        if (count_rc != kNvmlSuccess) {
            unavailable_reason_ =
                "nvmlDeviceGetCount_v2 failed with NVML status " + std::to_string(count_rc);
            cleanup();
            return;
        }
        device_count_ = static_cast<std::uint32_t>(count);
        if (device_count_ == 0U) {
            unavailable_reason_ = "NVML initialized but reported 0 GPU devices";
            return;
        }
        available_ = true;
    }

    void cleanup() noexcept {
        if (initialized_ && shutdown_fn_ != nullptr) {
            (void)shutdown_fn_();
            initialized_ = false;
        }
        if (library_ != nullptr) {
            try {
                loader_.close(library_);
            } catch (...) {
            }
            library_ = nullptr;
        }
    }

    mutable std::mutex mutex_;
    NvmlLibraryLoader loader_;
    void* library_ = nullptr;
    bool initialized_ = false;
    bool available_ = false;
    std::string unavailable_reason_;
    std::uint32_t device_count_ = 0;

    InitFn init_fn_ = nullptr;
    ShutdownFn shutdown_fn_ = nullptr;
    DeviceGetCountFn get_count_ = nullptr;
    DeviceGetHandleByIndexFn get_handle_by_index_ = nullptr;
    DeviceGetMemoryInfoFn get_memory_info_ = nullptr;
    DeviceGetNameFn get_name_ = nullptr;
    DeviceGetUuidFn get_uuid_ = nullptr;
    SystemGetDriverVersionFn get_driver_version_ = nullptr;
    SystemGetCudaDriverVersionFn get_cuda_driver_version_ = nullptr;
    DeviceGetPciInfoFn get_pci_info_v3_ = nullptr;
    DeviceGetPciInfoFn get_pci_info_legacy_ = nullptr;
    DeviceGetComputeCapabilityFn get_compute_capability_ = nullptr;
    ComputeProcessesV3Fn get_compute_processes_v3_ = nullptr;
    ComputeProcessesV3Fn get_compute_processes_v2_ = nullptr; // same 24-byte ABI as _v3
    ComputeProcessesV1Fn get_compute_processes_v1_ = nullptr;
};

void append_detail(std::string& detail, const std::string& note) {
    if (note.empty()) {
        return;
    }
    if (!detail.empty()) {
        detail += "; ";
    }
    detail += note;
}

} // namespace

NvmlLibraryLoader dynamic_nvml_loader(std::string library_name) {
    NvmlLibraryLoader loader;
    loader.name = std::move(library_name);
#if defined(__unix__) || defined(__APPLE__)
    loader.open = [name = loader.name](std::string& error) -> void* {
        dlerror();
        void* library = dlopen(name.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (library == nullptr) {
            const char* message = dlerror();
            error = message != nullptr ? message : "";
        }
        return library;
    };
    loader.symbol = [](void* library, const char* symbol) { return dlsym(library, symbol); };
    loader.close = [](void* library) { (void)dlclose(library); };
#else
    loader.open = [](std::string& error) -> void* {
        error = "NVML dynamic loading is not supported on this platform";
        return nullptr;
    };
    loader.symbol = [](void*, const char*) -> void* { return nullptr; };
    loader.close = [](void*) {};
#endif
    return loader;
}

std::unique_ptr<GpuTelemetryProvider> make_nvml_provider(NvmlLibraryLoader loader) {
    return std::make_unique<NvmlProvider>(std::move(loader));
}

std::unique_ptr<GpuTelemetryProvider> make_nvml_provider() {
    return make_nvml_provider(dynamic_nvml_loader("libnvidia-ml.so.1"));
}

struct GpuMemorySampler::Impl {
    GpuTelemetryProvider& provider;
    GpuSamplerOptions options;
    std::uint32_t target_pid = 0;
    std::chrono::milliseconds interval{50};

    std::mutex mutex;
    std::condition_variable cv;
    std::thread worker;
    bool running = false;
    bool stop_requested = false;

    bool availability_checked = false;
    bool provider_available = false;
    std::string unavailable_reason;
    bool multi_device_warning = false;
    std::uint32_t nvml_device_count = 0;

    bool baseline_device_ok = false;
    bool baseline_other_unattributed = false;
    std::optional<std::string> device_name;
    std::optional<std::string> driver_version;
    std::optional<std::uint64_t> device_total;
    std::optional<std::uint64_t> device_free_before;
    std::optional<std::uint64_t> device_used_before;
    std::optional<std::uint32_t> other_processes_before;
    std::optional<std::uint64_t> other_processes_used_before;

    std::uint32_t sample_count = 0;
    std::uint32_t device_read_failures = 0;
    std::uint32_t process_read_failures = 0;
    std::optional<std::uint64_t> device_used_peak_sampled;
    std::optional<std::uint64_t> process_peak_sampled;
    bool process_listing_ever_succeeded = false;
    bool saw_target_pid = false;
    bool saw_target_attributed = false;
    bool saw_target_unattributed = false;

    Impl(GpuTelemetryProvider& p, GpuSamplerOptions opts)
        : provider(p),
          options(opts),
          target_pid(opts.pid != 0 ? opts.pid : current_process_id()),
          interval(opts.interval.count() > 0 ? opts.interval : std::chrono::milliseconds{1}) {}

    bool ensure_available_locked() {
        if (availability_checked) {
            return provider_available;
        }
        availability_checked = true;
        std::string reason;
        provider_available = provider.available(reason);
        unavailable_reason = std::move(reason);
        if (provider_available) {
            if (const auto* nvml = dynamic_cast<const NvmlProvider*>(&provider)) {
                nvml_device_count = nvml->device_count();
                if (nvml_device_count > 1U) {
                    multi_device_warning = true;
                }
            }
            if (options.device_index > 0U) {
                multi_device_warning = true;
            }
        }
        return provider_available;
    }

    void take_sample() {
        const auto reading = provider.device(options.device_index);
        const auto processes = provider.compute_processes(options.device_index);

        std::lock_guard<std::mutex> lock(mutex);
        if (reading) {
            ++sample_count;
            if (!device_used_peak_sampled || reading->used > *device_used_peak_sampled) {
                device_used_peak_sampled = reading->used;
            }
            if (!device_total) {
                device_total = reading->total;
            }
            if (!device_name && !reading->name.empty()) {
                device_name = reading->name;
            }
        } else {
            ++device_read_failures;
        }

        if (processes) {
            process_listing_ever_succeeded = true;
            bool found_target = false;
            bool target_all_attributed = true;
            std::uint64_t target_used_sum = 0;
            for (const GpuProcessUsage& proc : *processes) {
                if (proc.pid == target_pid) {
                    found_target = true;
                    if (proc.used) {
                        target_used_sum += *proc.used;
                    } else {
                        target_all_attributed = false;
                    }
                }
            }
            if (found_target) {
                saw_target_pid = true;
                if (target_all_attributed) {
                    saw_target_attributed = true;
                    if (!process_peak_sampled || target_used_sum > *process_peak_sampled) {
                        process_peak_sampled = target_used_sum;
                    }
                } else {
                    saw_target_unattributed = true;
                }
            }
        } else {
            ++process_read_failures;
        }
    }

    void poll_loop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (cv.wait_for(lock, interval, [this] { return stop_requested; })) {
                    break;
                }
            }
            take_sample();
        }
    }

    void stop_worker() noexcept {
        try {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop_requested = true;
            }
            cv.notify_all();
            if (worker.joinable()) {
                worker.join();
            }
            std::lock_guard<std::mutex> lock(mutex);
            running = false;
        } catch (...) {
        }
    }
};

GpuMemorySampler::GpuMemorySampler(GpuTelemetryProvider& provider, GpuSamplerOptions options)
    : impl_(std::make_unique<Impl>(provider, options)) {}

GpuMemorySampler::~GpuMemorySampler() {
    if (impl_) {
        impl_->stop_worker();
    }
}

void GpuMemorySampler::record_baseline() {
    bool is_available = false;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        is_available = impl_->ensure_available_locked();
    }
    if (!is_available) {
        return;
    }

    const auto driver = impl_->provider.driver_version();
    const auto reading = impl_->provider.device(impl_->options.device_index);
    const auto processes = impl_->provider.compute_processes(impl_->options.device_index);

    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (driver) {
        impl_->driver_version = driver;
    }
    if (reading) {
        impl_->baseline_device_ok = true;
        impl_->device_total = reading->total;
        impl_->device_free_before = reading->free;
        impl_->device_used_before = reading->used;
        if (!reading->name.empty()) {
            impl_->device_name = reading->name;
        }
    }
    if (processes) {
        std::uint32_t other_count = 0;
        std::uint64_t other_used_sum = 0;
        bool all_other_attributed = true;
        for (const GpuProcessUsage& proc : *processes) {
            if (proc.pid == impl_->target_pid) {
                continue;
            }
            ++other_count;
            if (proc.used) {
                other_used_sum += *proc.used;
            } else {
                all_other_attributed = false;
            }
        }
        impl_->other_processes_before = other_count;
        if (other_count == 0U) {
            impl_->other_processes_used_before = 0ULL;
        } else if (all_other_attributed) {
            impl_->other_processes_used_before = other_used_sum;
        } else {
            impl_->other_processes_used_before.reset();
            impl_->baseline_other_unattributed = true;
        }
    }
}

void GpuMemorySampler::start() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->running) {
        return;
    }
    if (!impl_->ensure_available_locked()) {
        return;
    }
    impl_->stop_requested = false;
    impl_->running = true;
    impl_->worker = std::thread([impl = impl_.get()] { impl->poll_loop(); });
}

GpuMemory GpuMemorySampler::stop() {
    impl_->stop_worker();

    std::lock_guard<std::mutex> lock(impl_->mutex);
    GpuMemory memory;
    if (!impl_->ensure_available_locked()) {
        memory.status = Availability::unsupported;
        memory.process_attribution = Availability::unsupported;
        memory.detail = impl_->unavailable_reason.empty()
                            ? "GPU telemetry provider is unavailable"
                            : impl_->unavailable_reason;
        return memory;
    }

    memory.source = impl_->provider.source();
    memory.sampling = "polled every " + std::to_string(impl_->interval.count()) + " ms";
    memory.samples = impl_->sample_count;
    memory.device_index = impl_->options.device_index;
    memory.device_name = impl_->device_name;
    memory.driver_version = impl_->driver_version;
    memory.device_total = impl_->device_total;
    memory.device_free_before = impl_->device_free_before;
    memory.device_used_before = impl_->device_used_before;
    memory.other_processes_before = impl_->other_processes_before;
    memory.other_processes_used_before = impl_->other_processes_used_before;
    memory.device_used_peak_sampled = impl_->device_used_peak_sampled;

    const bool any_device_reading = impl_->baseline_device_ok || impl_->sample_count > 0U;
    memory.status = any_device_reading ? Availability::available : Availability::unavailable;

    if (impl_->saw_target_attributed && impl_->process_peak_sampled.has_value()) {
        memory.process_attribution = Availability::available;
        memory.process_peak_sampled = impl_->process_peak_sampled;
        memory.peak_used = impl_->process_peak_sampled;
    } else {
        memory.process_attribution = Availability::unavailable;
        memory.process_peak_sampled.reset();
        memory.peak_used.reset();
    }

    std::string detail = memory.source == "nvml" ? "NVML" : memory.source;
    if (detail.empty()) {
        detail = "GPU telemetry";
    }
    if (!any_device_reading) {
        append_detail(detail, "device memory readings failed");
    } else if (impl_->sample_count == 0U) {
        append_detail(detail, "no polling samples collected; sampled peaks unavailable");
    } else {
        append_detail(detail, "sampled peaks are polling lower bounds");
    }

    if (memory.process_attribution != Availability::available && impl_->sample_count > 0U) {
        if (impl_->saw_target_unattributed) {
            append_detail(detail, "per-process GPU memory attribution unavailable from driver");
        } else if (!impl_->process_listing_ever_succeeded && impl_->process_read_failures > 0U) {
            append_detail(detail, "compute process listing unavailable from provider");
        } else if (!impl_->saw_target_pid) {
            append_detail(detail, "target process was not observed in compute process list");
        }
    }

    if (impl_->device_read_failures > 0U) {
        append_detail(detail, std::to_string(impl_->device_read_failures) +
                                  " device read failure(s) during sampling");
    }
    if (impl_->process_read_failures > 0U && impl_->process_listing_ever_succeeded) {
        append_detail(detail, std::to_string(impl_->process_read_failures) +
                                  " compute process listing failure(s) during sampling");
    }
    if (impl_->baseline_other_unattributed) {
        append_detail(detail, "other compute process memory at baseline was not attributed");
    }
    if (impl_->multi_device_warning) {
        if (impl_->nvml_device_count > 1U) {
            append_detail(detail,
                          "multiple NVML devices detected (" +
                              std::to_string(impl_->nvml_device_count) +
                              "); CUDA-to-NVML device index mapping is not verified");
        } else {
            append_detail(detail,
                          "non-zero GPU device index (" +
                              std::to_string(impl_->options.device_index) +
                              "); CUDA-to-NVML device index mapping is not verified");
        }
    }
    memory.detail = std::move(detail);
    return memory;
}

} // namespace quantleak
