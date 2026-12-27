#ifndef QUANTLEAK_EXECUTION_JSON_HPP
#define QUANTLEAK_EXECUTION_JSON_HPP

// JSON form of the Milestone 4A execution and GPU telemetry records, used both
// in result documents and to carry the records across the trial process pipe.
// Field names are frozen by docs/milestones/m4a-contract.md.

#include "quantleak/execution.hpp"
#include "quantleak/telemetry.hpp"

#include <nlohmann/json.hpp>

#include <string>

namespace quantleak {

[[nodiscard]] nlohmann::ordered_json execution_options_json(const ExecutionOptions& options);
[[nodiscard]] nlohmann::ordered_json execution_report_json(const ExecutionReport& report);
[[nodiscard]] nlohmann::ordered_json gpu_memory_json(const GpuMemory& memory);

// execution_report_json as result documents carry it from schema 1.2.0: for the CPU
// backend, the GPU device and layer counts llama.cpp did not report are
// "not_applicable" rather than null, because null means missing metadata.
[[nodiscard]] nlohmann::ordered_json execution_result_json(const ExecutionReport& report);
// The resolved_execution fields of the above (m4b1a-contract.md, Amendment A1).
[[nodiscard]] nlohmann::json resolved_execution_json(const ExecutionReport& report);

// Inverses of the functions above. Throw nlohmann::json::exception or
// std::invalid_argument for a malformed value.
[[nodiscard]] ExecutionOptions execution_options_from_json(const nlohmann::ordered_json& value);
[[nodiscard]] ExecutionReport execution_report_from_json(const nlohmann::ordered_json& value);
[[nodiscard]] GpuMemory gpu_memory_from_json(const nlohmann::ordered_json& value);

// Compact text for the positional trial transports.
[[nodiscard]] std::string encode_execution_report(const ExecutionReport& report);
[[nodiscard]] ExecutionReport decode_execution_report(const std::string& text);
[[nodiscard]] std::string encode_gpu_memory(const GpuMemory& memory);
[[nodiscard]] GpuMemory decode_gpu_memory(const std::string& text);

} // namespace quantleak

#endif
