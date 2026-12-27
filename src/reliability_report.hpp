#ifndef QUANTLEAK_RELIABILITY_REPORT_HPP
#define QUANTLEAK_RELIABILITY_REPORT_HPP

#include "reliability_runner.hpp"

#include <chrono>
#include <string>
#include <string_view>

namespace quantleak {

inline constexpr std::string_view reliability_schema_name = "quantleak-reliability-result";
inline constexpr std::string_view reliability_schema_version = "1.2.0";

// ISO 8601 UTC with milliseconds, as every timestamp in the document.
[[nodiscard]] std::string format_timestamp_utc(std::chrono::system_clock::time_point time);

// Formats a reproducible command using bare filenames only (no directory paths).
[[nodiscard]] std::string format_reproduction_command(const ReliabilityConfig& config,
                                                      std::string_view model_filename,
                                                      std::string_view output_filename);

// Serializes a reliability report to the documented v1 JSON schema, ending with a newline.
[[nodiscard]] std::string to_json(const ReliabilityReport& report);

} // namespace quantleak

#endif
