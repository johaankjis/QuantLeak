#ifndef QUANTLEAK_RELIABILITY_CHECKPOINT_HPP
#define QUANTLEAK_RELIABILITY_CHECKPOINT_HPP
#include "reliability_runner.hpp"
#include <nlohmann/json.hpp>
namespace quantleak {
using CheckpointJson = nlohmann::json;
[[nodiscard]] CheckpointJson checkpoint_identity(const ReliabilityReport& report);
[[nodiscard]] std::string checkpoint_sha256(std::string_view value);
[[nodiscard]] ReliabilityReport parse_checkpoint(std::string_view text, const ReliabilityReport& expected, const TrialIdFormatter& formatter);
[[nodiscard]] CheckpointJson make_checkpoint(const ReliabilityReport& report, const CheckpointJson& trials);
}
#endif
