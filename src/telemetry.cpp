#include "quantleak/telemetry.hpp"
#include "telemetry_parsing.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>

#if defined(__linux__)
#include <cerrno>
#include <sched.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

namespace quantleak {
namespace {

std::string_view trim(std::string_view text) noexcept {
    constexpr std::string_view whitespace = " \t\r\n";
    const std::size_t begin = text.find_first_not_of(whitespace);
    if (begin == std::string_view::npos) {
        return {};
    }
    const std::size_t end = text.find_last_not_of(whitespace);
    return text.substr(begin, end - begin + 1);
}

std::optional<std::uint64_t> parse_uint64(std::string_view text) noexcept {
    if (text.empty() || text.front() == '+' || text.front() == '-') {
        return std::nullopt;
    }
    std::uint64_t value = 0;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value, 10);
    if (ec != std::errc{} || ptr != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

std::optional<std::int64_t> parse_int64(std::string_view text) noexcept {
    if (text.empty() || text.front() == '+') {
        return std::nullopt;
    }
    std::int64_t value = 0;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value, 10);
    if (ec != std::errc{} || ptr != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

std::optional<std::uint32_t> parse_uint32(std::string_view text) noexcept {
    const auto parsed = parse_uint64(text);
    if (!parsed || *parsed > std::numeric_limits<std::uint32_t>::max()) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(*parsed);
}

// Parses "<uint> kB" (1024-byte kibibytes, as Linux procfs reports) or "<uint> B".
std::optional<std::uint64_t> parse_proc_bytes(std::string_view text) noexcept {
    text = trim(text);
    const std::size_t sep = text.find_first_of(" \t");
    if (sep == std::string_view::npos) {
        return std::nullopt;
    }
    const auto number = parse_uint64(text.substr(0, sep));
    if (!number) {
        return std::nullopt;
    }
    const std::string_view unit = trim(text.substr(sep + 1));
    if (unit == "kB") {
        if (*number > std::numeric_limits<std::uint64_t>::max() / 1024ULL) {
            return std::nullopt;
        }
        return *number * 1024ULL;
    }
    if (unit == "B") {
        return *number;
    }
    return std::nullopt;
}

template <typename Callback>
void for_each_line(std::string_view text, Callback&& callback) {
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t nl = text.find('\n', start);
        std::string_view line =
            nl == std::string_view::npos ? text.substr(start) : text.substr(start, nl - start);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        callback(line);
        if (nl == std::string_view::npos) {
            break;
        }
        start = nl + 1;
    }
}

std::optional<std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    if (file.bad()) {
        return std::nullopt;
    }
    return buffer.str();
}

bool is_cpu_directory_name(std::string_view name) noexcept {
    if (name.size() <= 3 || name.substr(0, 3) != "cpu") {
        return false;
    }
    for (const char ch : name.substr(3)) {
        if (ch < '0' || ch > '9') {
            return false;
        }
    }
    return true;
}

std::optional<std::string> unquote_os_release_value(std::string_view value) {
    value = trim(value);
    if (value.empty()) {
        return std::string{};
    }
    if (value.front() == '"') {
        if (value.size() < 2 || value.back() != '"') {
            return std::nullopt;
        }
        const std::string_view inner = value.substr(1, value.size() - 2);
        std::string out;
        out.reserve(inner.size());
        for (std::size_t i = 0; i < inner.size(); ++i) {
            if (inner[i] == '\\' && i + 1 < inner.size()) {
                const char next = inner[i + 1];
                if (next == '\\' || next == '"' || next == '$' || next == '`') {
                    out.push_back(next);
                    ++i;
                    continue;
                }
            }
            out.push_back(inner[i]);
        }
        return out;
    }
    if (value.front() == '\'') {
        if (value.size() < 2 || value.back() != '\'') {
            return std::nullopt;
        }
        return std::string(value.substr(1, value.size() - 2));
    }
    return std::string(value);
}

std::string fallback_architecture() {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__arm__) || defined(_M_ARM)
    return "arm";
#elif defined(__riscv) && (__riscv_xlen == 64)
    return "riscv64";
#else
    return "unknown";
#endif
}

std::string fallback_os_name() {
#if defined(__linux__)
    return "Linux";
#elif defined(__APPLE__)
    return "Darwin";
#elif defined(_WIN32)
    return "Windows";
#else
    return "unknown";
#endif
}

#if defined(__linux__)
std::optional<std::uint32_t> read_usable_cpus() noexcept {
    cpu_set_t fixed_set;
    CPU_ZERO(&fixed_set);
    if (sched_getaffinity(0, sizeof(fixed_set), &fixed_set) == 0) {
        const int count = CPU_COUNT(&fixed_set);
        return count > 0 ? std::optional<std::uint32_t>(static_cast<std::uint32_t>(count))
                         : std::nullopt;
    }
    if (errno != EINVAL) {
        return std::nullopt;
    }
    // Grow the affinity mask dynamically on systems with more than CPU_SETSIZE CPUs.
    for (std::size_t num_cpus = 2048; num_cpus <= 65536; num_cpus *= 2) {
        cpu_set_t* set = CPU_ALLOC(num_cpus);
        if (set == nullptr) {
            return std::nullopt;
        }
        const std::size_t size = CPU_ALLOC_SIZE(num_cpus);
        CPU_ZERO_S(size, set);
        const int rc = sched_getaffinity(0, size, set);
        const int err = errno;
        const int count = rc == 0 ? CPU_COUNT_S(size, set) : 0;
        CPU_FREE(set);
        if (rc == 0) {
            return count > 0 ? std::optional<std::uint32_t>(static_cast<std::uint32_t>(count))
                             : std::nullopt;
        }
        if (err != EINVAL) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}
#endif

} // namespace

namespace telemetry_detail {

ProcessMemory parse_proc_status(std::string_view text) {
    ProcessMemory memory;
    for_each_line(text, [&](std::string_view line) {
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            return;
        }
        const std::string_view key = trim(line.substr(0, colon));
        const std::string_view value = line.substr(colon + 1);
        if (key == "VmRSS") {
            if (const auto bytes = parse_proc_bytes(value)) {
                memory.resident = *bytes;
            }
        } else if (key == "RssAnon") {
            if (const auto bytes = parse_proc_bytes(value)) {
                memory.resident_anonymous = *bytes;
            }
        } else if (key == "RssFile") {
            if (const auto bytes = parse_proc_bytes(value)) {
                memory.resident_file = *bytes;
            }
        } else if (key == "VmHWM") {
            if (const auto bytes = parse_proc_bytes(value)) {
                memory.peak_resident = *bytes;
            }
        }
    });
    if (memory.resident || memory.peak_resident) {
        memory.status = Availability::available;
        memory.detail = "/proc/self/status";
    } else {
        memory.status = Availability::unavailable;
        memory.detail = "memory fields not found in /proc/self/status";
    }
    return memory;
}

ProcCpuInfo parse_proc_cpuinfo(std::string_view text) {
    ProcCpuInfo info;
    std::uint32_t logical_count = 0;
    int best_model_priority = 99;
    std::set<std::pair<std::uint32_t, std::uint32_t>> unique_cores;
    std::map<std::uint32_t, std::uint32_t> cores_per_socket;

    bool in_stanza = false;
    bool stanza_has_processor = false;
    std::optional<std::uint32_t> physical_id;
    std::optional<std::uint32_t> core_id;
    std::optional<std::uint32_t> cpu_cores;

    const auto flush_stanza = [&] {
        if (!in_stanza) {
            return;
        }
        if (stanza_has_processor && logical_count < std::numeric_limits<std::uint32_t>::max()) {
            ++logical_count;
        }
        if (physical_id && core_id) {
            unique_cores.emplace(*physical_id, *core_id);
        }
        if (cpu_cores && *cpu_cores > 0) {
            cores_per_socket[physical_id.value_or(0)] = *cpu_cores;
        }
        in_stanza = false;
        stanza_has_processor = false;
        physical_id.reset();
        core_id.reset();
        cpu_cores.reset();
    };

    const auto consider_model = [&](int priority, std::string_view candidate) {
        candidate = trim(candidate);
        if (!candidate.empty() && priority < best_model_priority) {
            best_model_priority = priority;
            info.cpu_model = std::string(candidate);
        }
    };

    for_each_line(text, [&](std::string_view line) {
        if (trim(line).empty()) {
            flush_stanza();
            return;
        }
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            return;
        }
        const std::string_view key = trim(line.substr(0, colon));
        const std::string_view value = trim(line.substr(colon + 1));

        if (key == "processor") {
            if (stanza_has_processor) {
                flush_stanza();
            }
            if (parse_uint32(value)) {
                in_stanza = true;
                stanza_has_processor = true;
            }
            return;
        }

        if (key == "model name") {
            consider_model(1, value);
        } else if (key == "Model") {
            consider_model(2, value);
        } else if (key == "cpu model") {
            consider_model(3, value);
        } else if (key == "Hardware") {
            consider_model(4, value);
        } else if (key == "physical id") {
            in_stanza = true;
            if (const auto id = parse_uint32(value)) {
                physical_id = *id;
            }
        } else if (key == "core id") {
            in_stanza = true;
            if (const auto id = parse_uint32(value)) {
                core_id = *id;
            }
        } else if (key == "cpu cores") {
            in_stanza = true;
            if (const auto count = parse_uint32(value)) {
                cpu_cores = *count;
            }
        }
    });
    flush_stanza();

    if (logical_count > 0) {
        info.logical_cpus = logical_count;
    }
    if (!unique_cores.empty()) {
        info.physical_cores = static_cast<std::uint32_t>(unique_cores.size());
    } else if (!cores_per_socket.empty()) {
        std::uint64_t total = 0;
        for (const auto& [socket, count] : cores_per_socket) {
            (void)socket;
            total += count;
        }
        if (total > 0 && total <= std::numeric_limits<std::uint32_t>::max()) {
            info.physical_cores = static_cast<std::uint32_t>(total);
        }
    }
    return info;
}

std::optional<std::uint32_t> parse_sysfs_physical_cores(const std::filesystem::path& cpu_root) {
    std::error_code ec;
    std::filesystem::directory_iterator it(cpu_root, ec);
    if (ec) {
        return std::nullopt;
    }

    std::set<std::tuple<std::int64_t, std::int64_t, std::int64_t>> cores;
    for (const std::filesystem::directory_iterator end; it != end; it.increment(ec)) {
        if (ec) {
            break;
        }
        const std::filesystem::path entry_path = it->path();
        const std::string name = entry_path.filename().string();
        if (!is_cpu_directory_name(name)) {
            continue;
        }
        if (const auto online = read_text_file(entry_path / "online")) {
            if (trim(*online) == "0") {
                continue;
            }
        }
        const std::filesystem::path topology = entry_path / "topology";
        const auto pkg_text = read_text_file(topology / "physical_package_id");
        const auto core_text = read_text_file(topology / "core_id");
        if (!pkg_text || !core_text) {
            continue;
        }
        const auto pkg = parse_int64(trim(*pkg_text));
        const auto core = parse_int64(trim(*core_text));
        if (!pkg || !core) {
            continue;
        }
        std::int64_t die = 0;
        if (const auto die_text = read_text_file(topology / "die_id")) {
            if (const auto parsed_die = parse_int64(trim(*die_text))) {
                die = *parsed_die;
            }
        }
        cores.emplace(*pkg, die, *core);
    }

    if (cores.empty()) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(cores.size());
}

ProcMemInfo parse_proc_meminfo(std::string_view text) {
    ProcMemInfo info;
    for_each_line(text, [&](std::string_view line) {
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            return;
        }
        const std::string_view key = trim(line.substr(0, colon));
        const std::string_view value = line.substr(colon + 1);
        if (key == "MemTotal") {
            if (const auto bytes = parse_proc_bytes(value); bytes && *bytes > 0) {
                info.total_memory = *bytes;
            }
        } else if (key == "MemAvailable") {
            if (const auto bytes = parse_proc_bytes(value)) {
                info.available_memory = *bytes;
            }
        }
    });
    return info;
}

std::optional<double> parse_proc_loadavg(std::string_view text) {
    text = trim(text);
    if (text.empty()) {
        return std::nullopt;
    }
    const std::size_t sep = text.find_first_of(" \t");
    const std::string_view token = sep == std::string_view::npos ? text : text.substr(0, sep);
    if (token.empty() || token.front() == '+' || token.front() == '-') {
        return std::nullopt;
    }
    double value = 0.0;
    const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (ec != std::errc{} || ptr != token.data() + token.size()) {
        return std::nullopt;
    }
    if (!std::isfinite(value) || value < 0.0) {
        return std::nullopt;
    }
    return value;
}

std::optional<std::string> parse_os_release(std::string_view text) {
    std::optional<std::string> pretty_name;
    std::optional<std::string> name;
    std::optional<std::string> version;
    std::optional<std::string> version_id;

    for_each_line(text, [&](std::string_view line) {
        line = trim(line);
        if (line.empty() || line.front() == '#') {
            return;
        }
        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            return;
        }
        const std::string_view key = trim(line.substr(0, eq));
        const auto value = unquote_os_release_value(line.substr(eq + 1));
        if (!value) {
            return;
        }
        if (key == "PRETTY_NAME") {
            pretty_name = *value;
        } else if (key == "NAME") {
            name = *value;
        } else if (key == "VERSION") {
            version = *value;
        } else if (key == "VERSION_ID") {
            version_id = *value;
        }
    });

    if (pretty_name && !pretty_name->empty()) {
        return pretty_name;
    }
    if (name && !name->empty()) {
        if (version && !version->empty()) {
            return *name + " " + *version;
        }
        if (version_id && !version_id->empty()) {
            return *name + " " + *version_id;
        }
        return name;
    }
    return std::nullopt;
}

} // namespace telemetry_detail

ProcessMemory read_process_memory() {
#if defined(__linux__)
    const auto content = read_text_file("/proc/self/status");
    if (!content) {
        return ProcessMemory{Availability::unavailable, "failed to read /proc/self/status", {}, {},
                             {}, {}};
    }
    return telemetry_detail::parse_proc_status(*content);
#else
    return ProcessMemory{Availability::unsupported,
                         "process memory telemetry is not supported on this platform", {}, {}, {},
                         {}};
#endif
}

GpuMemory read_gpu_memory(std::string_view backend_name) {
    GpuMemory memory;
    memory.status = Availability::unsupported;
    memory.process_attribution = Availability::unsupported;
    if (backend_name == "cpu") {
        memory.detail = "CPU backend does not use GPU memory";
        return memory;
    }
    if (backend_name.empty()) {
        memory.detail = "GPU memory telemetry is not implemented yet";
        return memory;
    }
    if (backend_name == "cuda") {
        memory.detail = "single-shot GPU memory telemetry for backend \"cuda\" is not implemented; "
                        "use GpuMemorySampler";
        return memory;
    }
    memory.detail = "GPU memory telemetry for backend \"" + std::string(backend_name) +
                    "\" is not implemented yet";
    return memory;
}

HardwareInfo collect_hardware_info() {
    HardwareInfo info;
    info.architecture = fallback_architecture();
#if defined(__linux__)
    struct utsname uts {};
    if (uname(&uts) == 0 && uts.machine[0] != '\0') {
        info.architecture = uts.machine;
    }

    if (const auto cpuinfo_text = read_text_file("/proc/cpuinfo")) {
        const auto cpu = telemetry_detail::parse_proc_cpuinfo(*cpuinfo_text);
        info.cpu_model = cpu.cpu_model;
        info.physical_cores = cpu.physical_cores;
        info.logical_cpus = cpu.logical_cpus;
    }
    if (const auto sysfs_cores =
            telemetry_detail::parse_sysfs_physical_cores("/sys/devices/system/cpu")) {
        info.physical_cores = *sysfs_cores;
    }
    if (!info.logical_cpus) {
        const long online = sysconf(_SC_NPROCESSORS_ONLN);
        if (online > 0 &&
            static_cast<unsigned long>(online) <= std::numeric_limits<std::uint32_t>::max()) {
            info.logical_cpus = static_cast<std::uint32_t>(online);
        }
    }
    info.usable_cpus = read_usable_cpus();

    if (const auto meminfo_text = read_text_file("/proc/meminfo")) {
        const auto mem = telemetry_detail::parse_proc_meminfo(*meminfo_text);
        info.total_memory = mem.total_memory;
        info.available_memory = mem.available_memory;
    }
    if (const auto loadavg_text = read_text_file("/proc/loadavg")) {
        info.load_average_1m = telemetry_detail::parse_proc_loadavg(*loadavg_text);
    }
#endif
    return info;
}

OperatingSystemInfo collect_operating_system_info() {
    OperatingSystemInfo info;
    info.name = fallback_os_name();
#if defined(__linux__)
    struct utsname uts {};
    if (uname(&uts) == 0) {
        if (uts.sysname[0] != '\0') {
            info.name = uts.sysname;
        }
        if (uts.release[0] != '\0') {
            info.kernel_release = uts.release;
        }
    }
    if (const auto os_release = read_text_file("/etc/os-release")) {
        info.distribution = telemetry_detail::parse_os_release(*os_release);
    }
    if (!info.distribution) {
        if (const auto fallback_release = read_text_file("/usr/lib/os-release")) {
            info.distribution = telemetry_detail::parse_os_release(*fallback_release);
        }
    }
#endif
    return info;
}

} // namespace quantleak
