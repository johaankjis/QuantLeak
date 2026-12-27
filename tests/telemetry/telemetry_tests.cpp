#include "quantleak/telemetry.hpp"
#include "telemetry_parsing.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void write_text(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file << content;
    check(bool(file), "write test file: " + path.string());
}

void test_parse_proc_status() {
    using quantleak::Availability;
    using quantleak::telemetry_detail::parse_proc_status;

    const std::string sample =
        "Name:\tquantleak\n"
        "VmPeak:\t   10000 kB\n"
        "VmHWM:\t    4096 kB\n"
        "VmRSS:\t    2048 kB\n"
        "RssAnon:\t     512 kB\n"
        "RssFile:\t    1536 kB\n"
        "RssShmem:\t       0 kB\n";

    const auto parsed = parse_proc_status(sample);
    check(parsed.status == Availability::available, "status available");
    check(parsed.detail == "/proc/self/status", "status detail");
    check(parsed.resident == 2048ULL * 1024ULL, "VmRSS bytes");
    check(parsed.resident_anonymous == 512ULL * 1024ULL, "RssAnon bytes");
    check(parsed.resident_file == 1536ULL * 1024ULL, "RssFile bytes");
    check(parsed.peak_resident == 4096ULL * 1024ULL, "VmHWM bytes");

    const auto crlf = parse_proc_status("VmRSS: 10 kB\r\nVmHWM: 20 B\r\n");
    check(crlf.status == Availability::available, "crlf available");
    check(crlf.resident == 10240ULL, "crlf VmRSS");
    check(crlf.peak_resident == 20ULL, "bytes unit");
    check(!crlf.resident_anonymous.has_value(), "missing RssAnon");
    check(!crlf.resident_file.has_value(), "missing RssFile");

    const auto malformed = parse_proc_status(
        "VmRSS: -5 kB\n"
        "VmHWM: 123 MB\n"
        "RssAnon: 99999999999999999999999999 kB\n"
        "RssFile: 100 kB trailing\n"
        "GarbageLineWithoutColon\n");
    check(malformed.status == Availability::unavailable, "malformed unavailable");
    check(!malformed.resident.has_value(), "negative VmRSS rejected");
    check(!malformed.peak_resident.has_value(), "unknown unit rejected");
    check(!malformed.resident_anonymous.has_value(), "overflow rejected");
    check(!malformed.resident_file.has_value(), "trailing garbage rejected");

    const auto empty = parse_proc_status("");
    check(empty.status == Availability::unavailable, "empty unavailable");
    check(!empty.detail.empty(), "empty has reason");
}

void test_parse_proc_cpuinfo() {
    using quantleak::telemetry_detail::parse_proc_cpuinfo;

    // Two sockets, two physical cores per socket, two hardware threads per core.
    const std::string dual_socket =
        "processor\t: 0\n"
        "model name\t: Example Xeon CPU\n"
        "physical id\t: 0\n"
        "core id\t\t: 0\n"
        "cpu cores\t: 2\n"
        "\n"
        "processor\t: 1\n"
        "model name\t: Example Xeon CPU\n"
        "physical id\t: 0\n"
        "core id\t\t: 1\n"
        "cpu cores\t: 2\n"
        "\n"
        "processor\t: 2\n"
        "model name\t: Example Xeon CPU\n"
        "physical id\t: 0\n"
        "core id\t\t: 0\n"
        "cpu cores\t: 2\n"
        "\n"
        "processor\t: 3\n"
        "model name\t: Example Xeon CPU\n"
        "physical id\t: 1\n"
        "core id\t\t: 0\n"
        "cpu cores\t: 2\n"
        "\n"
        "processor\t: 4\n"
        "model name\t: Example Xeon CPU\n"
        "physical id\t: 1\n"
        "core id\t\t: 1\n"
        "cpu cores\t: 2\n";

    const auto info = parse_proc_cpuinfo(dual_socket);
    check(info.cpu_model == "Example Xeon CPU", "x86 model name");
    check(info.logical_cpus == 5U, "logical cpu count");
    check(info.physical_cores == 4U, "unique (physical id, core id) pairs");

    const std::string arm_sample =
        "processor\t: 0\n"
        "BogoMIPS\t: 48.00\n"
        "\n"
        "processor\t: 1\n"
        "BogoMIPS\t: 48.00\n"
        "\n"
        "Hardware\t: Example ARM Board\n"
        "Serial\t\t: 0123456789abcdef\n"
        "Model\t\t: Example ARM SoC\n";

    const auto arm = parse_proc_cpuinfo(arm_sample);
    check(arm.cpu_model == "Example ARM SoC", "Model preferred over Hardware and Serial ignored");
    check(arm.logical_cpus == 2U, "arm logical cpus");
    check(!arm.physical_cores.has_value(), "arm without topology fields");

    const std::string fallback_cores =
        "processor : 0\n"
        "cpu cores : 6\n";
    const auto fb = parse_proc_cpuinfo(fallback_cores);
    check(fb.physical_cores == 6U, "fallback to cpu cores when core id absent");

    const auto empty = parse_proc_cpuinfo("bad line\nprocessor : nope\n");
    check(!empty.cpu_model.has_value(), "malformed cpu_model");
    check(!empty.logical_cpus.has_value(), "malformed logical_cpus");
    check(!empty.physical_cores.has_value(), "malformed physical_cores");
}

void test_parse_sysfs_physical_cores() {
    using quantleak::telemetry_detail::parse_sysfs_physical_cores;

    const auto dir = std::filesystem::temp_directory_path() /
                     ("quantleak-sysfs-test-" + std::to_string(std::random_device{}()));
    try {
        // Two online SMT siblings on core 0, one on core 1, one offline on core 2,
        // and one on die 1 core 0.
        write_text(dir / "cpu0/topology/physical_package_id", "0\n");
        write_text(dir / "cpu0/topology/core_id", "0\n");
        write_text(dir / "cpu0/topology/die_id", "0\n");

        write_text(dir / "cpu1/topology/physical_package_id", "0\n");
        write_text(dir / "cpu1/topology/core_id", "0\n");
        write_text(dir / "cpu1/topology/die_id", "0\n");

        write_text(dir / "cpu2/topology/physical_package_id", "0\n");
        write_text(dir / "cpu2/topology/core_id", "1\n");
        write_text(dir / "cpu2/topology/die_id", "0\n");

        write_text(dir / "cpu3/online", "0\n");
        write_text(dir / "cpu3/topology/physical_package_id", "0\n");
        write_text(dir / "cpu3/topology/core_id", "2\n");

        write_text(dir / "cpu4/online", "1\n");
        write_text(dir / "cpu4/topology/physical_package_id", "0\n");
        write_text(dir / "cpu4/topology/core_id", "0\n");
        write_text(dir / "cpu4/topology/die_id", "1\n");

        write_text(dir / "cpufreq/policy0/scaling_driver", "ignored\n");
        write_text(dir / "cpu5/topology/physical_package_id", "bad\n");
        write_text(dir / "cpu5/topology/core_id", "9\n");

        const auto cores = parse_sysfs_physical_cores(dir);
        check(cores == 3U, "sysfs counts online unique (pkg, die, core) tuples");

        const auto missing = parse_sysfs_physical_cores(dir / "does-not-exist");
        check(!missing.has_value(), "missing sysfs dir returns nullopt");

        std::filesystem::remove_all(dir);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
        throw;
    }
}

void test_parse_proc_meminfo() {
    using quantleak::telemetry_detail::parse_proc_meminfo;

    const std::string sample =
        "MemTotal:       16257100 kB\n"
        "MemFree:         1949972 kB\n"
        "MemAvailable:   11154436 kB\n";

    const auto info = parse_proc_meminfo(sample);
    check(info.total_memory == 16257100ULL * 1024ULL, "MemTotal exact kernel bytes");
    check(info.available_memory == 11154436ULL * 1024ULL, "MemAvailable bytes");

    const auto zero_total = parse_proc_meminfo("MemTotal: 0 kB\nMemAvailable: 0 kB\n");
    check(!zero_total.total_memory.has_value(), "zero MemTotal rejected");
    check(zero_total.available_memory == 0ULL, "zero MemAvailable accepted");

    const auto malformed = parse_proc_meminfo("MemTotal: abc kB\nMemAvailable: 10 GiB\n");
    check(!malformed.total_memory.has_value(), "malformed MemTotal");
    check(!malformed.available_memory.has_value(), "malformed MemAvailable");
}

void test_parse_proc_loadavg() {
    using quantleak::telemetry_detail::parse_proc_loadavg;

    const auto parsed = parse_proc_loadavg("1.06 2.60 2.99 16/1179 1987874\n");
    check(parsed.has_value() && std::fabs(*parsed - 1.06) < 1e-12, "loadavg 1m parsed");

    const auto zero = parse_proc_loadavg("0.00 0.00 0.00 1/100 1\n");
    check(zero.has_value() && *zero == 0.0, "loadavg zero");

    check(!parse_proc_loadavg("").has_value(), "empty loadavg");
    check(!parse_proc_loadavg("-0.5 0.1 0.1").has_value(), "negative loadavg");
    check(!parse_proc_loadavg("nan 0.1 0.1").has_value(), "nan loadavg");
    check(!parse_proc_loadavg("inf 0.1 0.1").has_value(), "inf loadavg");
    check(!parse_proc_loadavg("1.2x 0.1 0.1").has_value(), "trailing junk loadavg");
}

void test_parse_os_release() {
    using quantleak::telemetry_detail::parse_os_release;

    const std::string debian =
        "# comment\n"
        "PRETTY_NAME=\"Debian GNU/Linux 12 (bookworm)\"\n"
        "NAME=\"Debian GNU/Linux\"\n"
        "VERSION_ID=\"12\"\n";
    check(parse_os_release(debian) == "Debian GNU/Linux 12 (bookworm)", "PRETTY_NAME");

    const std::string escaped =
        "PRETTY_NAME=\"Custom \\\"OS\\\" \\\\ \\$1\"\n";
    check(parse_os_release(escaped) == "Custom \"OS\" \\ $1", "double-quote unescaping");

    const std::string single_quoted =
        "NAME='Alpine Linux'\n"
        "VERSION_ID=3.20\n";
    check(parse_os_release(single_quoted) == "Alpine Linux 3.20", "NAME + VERSION_ID fallback");

    const std::string name_and_version =
        "NAME=\"Ubuntu\"\n"
        "VERSION=\"24.04 LTS (Noble Numbat)\"\n";
    check(parse_os_release(name_and_version) == "Ubuntu 24.04 LTS (Noble Numbat)",
          "NAME + VERSION fallback");

    const std::string unclosed =
        "PRETTY_NAME=\"Broken\n"
        "NAME=FallbackOS\n";
    check(parse_os_release(unclosed) == "FallbackOS", "unclosed quote ignored");

    check(!parse_os_release("").has_value(), "empty os-release");
    check(!parse_os_release("# only comments\nINVALID\n").has_value(), "malformed os-release");
}

void test_gpu_memory() {
    using quantleak::Availability;

    const auto cpu = quantleak::read_gpu_memory("cpu");
    check(cpu.status == Availability::unsupported, "cpu gpu memory unsupported");
    check(!cpu.peak_used.has_value(), "cpu gpu memory never reports a value");
    check(cpu.detail.find("CPU") != std::string::npos ||
              cpu.detail.find("cpu") != std::string::npos,
          "cpu gpu memory explains CPU backend");

    const auto cuda = quantleak::read_gpu_memory("cuda");
    check(cuda.status == Availability::unsupported, "cuda gpu memory unsupported");
    check(!cuda.peak_used.has_value(), "cuda gpu memory has no value");
    check(cuda.detail.find("not implemented") != std::string::npos,
          "non-cpu backend explains not implemented");
    check(cuda.detail.find("cuda") != std::string::npos, "non-cpu detail names backend");

    const auto empty = quantleak::read_gpu_memory("");
    check(empty.status == Availability::unsupported, "empty backend unsupported");
    check(!empty.peak_used.has_value(), "empty backend no value");
    check(!empty.detail.empty(), "empty backend has reason");
}

void test_live_readings() {
#if defined(__linux__)
    const auto before = quantleak::read_process_memory();
    check(before.status == quantleak::Availability::available, "live process memory available");
    check(before.resident.has_value() && *before.resident > 0, "live RSS > 0");
    check(before.peak_resident.has_value() && *before.peak_resident >= *before.resident,
          "live peak RSS >= current RSS");

    // Touch 32 MiB of fresh pages so resident memory visibly rises despite
    // Linux's batched per-CPU RSS accounting.
    constexpr std::size_t allocation_bytes = 32ULL * 1024ULL * 1024ULL;
    std::vector<std::uint8_t> buffer(allocation_bytes, 0);
    volatile std::uint8_t sink = 0;
    for (std::size_t offset = 0; offset < buffer.size(); offset += 4096) {
        buffer[offset] = static_cast<std::uint8_t>((offset >> 12) & 0xFFU);
        sink = buffer[offset];
    }
    (void)sink;

    const auto after = quantleak::read_process_memory();
    check(after.status == quantleak::Availability::available, "after-alloc memory available");
    check(after.resident.has_value() && *after.resident > *before.resident,
          "RSS rises after touching a large allocation");
    check(*after.resident - *before.resident >= 16ULL * 1024ULL * 1024ULL,
          "RSS rise reflects most of the touched 32 MiB allocation");
    check(after.peak_resident.has_value() && *after.peak_resident >= *after.resident,
          "peak RSS >= current RSS after allocation");
    check(*after.peak_resident >= *before.peak_resident, "peak RSS is monotonic");

    const auto hw = quantleak::collect_hardware_info();
    check(!hw.architecture.empty(), "live architecture non-empty");
    check(hw.logical_cpus.has_value() && *hw.logical_cpus >= 1U, "live logical_cpus >= 1");
    check(hw.usable_cpus.has_value() && *hw.usable_cpus >= 1U, "live usable_cpus >= 1");
    check(hw.total_memory.has_value() && *hw.total_memory > 0ULL, "live total_memory > 0");
    check(hw.available_memory.has_value() && *hw.available_memory <= *hw.total_memory,
          "live available_memory <= total_memory");
    check(hw.load_average_1m.has_value() && std::isfinite(*hw.load_average_1m) &&
              *hw.load_average_1m >= 0.0,
          "live load_average_1m finite non-negative");

    const auto os = quantleak::collect_operating_system_info();
    check(os.name == "Linux", "live OS name is Linux");
    check(os.kernel_release.has_value() && !os.kernel_release->empty(),
          "live kernel_release non-empty");
#endif
}

} // namespace

int main() {
    try {
        test_parse_proc_status();
        test_parse_proc_cpuinfo();
        test_parse_sysfs_physical_cores();
        test_parse_proc_meminfo();
        test_parse_proc_loadavg();
        test_parse_os_release();
        test_gpu_memory();
        test_live_readings();
        std::cout << "Telemetry tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Telemetry test failed: " << error.what() << '\n';
        return 1;
    }
}
