#ifndef QUANTLEAK_REPORT_HPP
#define QUANTLEAK_REPORT_HPP

#include "quantleak/benchmark.hpp"
#include "quantleak/build_info.hpp"
#include "quantleak/telemetry.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace quantleak {

inline constexpr std::string_view result_schema_version = "1.2.0";

struct ModelArtifact {
    std::string filename; // final path component only
    std::uint64_t size_bytes = 0;
    std::string sha256; // lowercase hexadecimal
};

struct BenchmarkReport {
    BuildInfo build;
    std::chrono::system_clock::time_point started_at;
    std::chrono::system_clock::time_point completed_at;
    ModelArtifact model;
    HardwareInfo hardware;
    OperatingSystemInfo operating_system;
    BenchmarkConfig config;
    BenchmarkResult result;
    std::string environment_json; // capture_environment() as JSON text; empty is written as null
};

// Reads the whole file. Throws std::runtime_error when that fails.
[[nodiscard]] ModelArtifact inspect_model_artifact(const std::filesystem::path& path);

[[nodiscard]] bool is_valid_utf8(std::string_view text) noexcept;

// Serializes to the documented schema, ending with a newline.
[[nodiscard]] std::string to_json(const BenchmarkReport& report);

// Creates missing parent directories and replaces path atomically, so a failed
// write leaves any existing file unchanged. Throws std::runtime_error on failure.
void write_file_atomically(const std::filesystem::path& path, std::string_view contents);

} // namespace quantleak

#endif
