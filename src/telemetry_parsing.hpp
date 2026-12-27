#ifndef QUANTLEAK_TELEMETRY_PARSING_HPP
#define QUANTLEAK_TELEMETRY_PARSING_HPP

#include "quantleak/telemetry.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace quantleak::telemetry_detail {

struct ProcCpuInfo {
    std::optional<std::string> cpu_model;
    std::optional<std::uint32_t> physical_cores;
    std::optional<std::uint32_t> logical_cpus;
};

struct ProcMemInfo {
    std::optional<std::uint64_t> total_memory;
    std::optional<std::uint64_t> available_memory;
};

[[nodiscard]] ProcessMemory parse_proc_status(std::string_view text);
[[nodiscard]] ProcCpuInfo parse_proc_cpuinfo(std::string_view text);
[[nodiscard]] std::optional<std::uint32_t>
parse_sysfs_physical_cores(const std::filesystem::path& cpu_root);
[[nodiscard]] ProcMemInfo parse_proc_meminfo(std::string_view text);
[[nodiscard]] std::optional<double> parse_proc_loadavg(std::string_view text);
[[nodiscard]] std::optional<std::string> parse_os_release(std::string_view text);

} // namespace quantleak::telemetry_detail

#endif
