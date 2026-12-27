#ifndef QUANTLEAK_RELIABILITY_RUNNER_HPP
#define QUANTLEAK_RELIABILITY_RUNNER_HPP

#include "quantleak/build_info.hpp"
#include "quantleak/execution.hpp"
#include "quantleak/reliability.hpp"
#include "quantleak/report.hpp"
#include "quantleak/telemetry.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace quantleak {

inline constexpr std::uint32_t default_reliability_trials = 10;
inline constexpr std::uint32_t max_reliability_trials = 1000;
inline constexpr std::uint32_t default_reliability_seed = 42;
inline constexpr std::uint32_t default_reliability_context_length = 4096;
inline constexpr std::uint32_t default_reliability_max_tokens = 64;
inline constexpr std::uint32_t default_drift_turns = 6;
inline constexpr std::uint32_t min_drift_turns = 1;
inline constexpr std::uint32_t max_drift_turns = 14;
inline constexpr std::uint32_t default_trial_timeout_seconds = 300;
inline constexpr std::uint32_t min_trial_timeout_seconds = 1;
inline constexpr std::uint32_t max_trial_timeout_seconds = 86400;

struct ReliabilityConfig {
    std::filesystem::path model_path;
    std::filesystem::path output_path;
    std::vector<ReliabilityTest> tests;
    std::vector<IsolationMode> modes;
    std::uint32_t trials = default_reliability_trials;
    std::uint32_t seed = default_reliability_seed;
    std::uint32_t context_length = default_reliability_context_length;
    std::uint32_t max_tokens = default_reliability_max_tokens;
    std::uint32_t threads = 0; // 0 selects the llama.cpp default
    std::uint32_t drift_turns = default_drift_turns;
    std::uint32_t trial_timeout_seconds = default_trial_timeout_seconds;
    // Milestone 4A additions; see docs/milestones/m4a-contract.md.
    ExecutionOptions execution;
    bool resume = false; // continue the checkpoint at output_path (Worker B)
};

struct PlannedCombination {
    ReliabilityTest test = ReliabilityTest::conversation_leakage;
    IsolationMode mode = IsolationMode::clean;
    std::string condition;
    CombinationRole role = CombinationRole::measurement;
    std::uint32_t trials = 0;
};

struct SkippedCombination {
    ReliabilityTest test = ReliabilityTest::conversation_leakage;
    IsolationMode mode = IsolationMode::clean;
    std::string reason;
};

struct ExperimentPlan {
    std::vector<PlannedCombination> combinations;
    std::vector<SkippedCombination> skipped;
};

struct ProcessStatus {
    std::optional<int> exit_code;
    std::optional<int> signal;
};

struct TrialExecutionOutput {
    TrialResult result;
    double duration_ms = 0.0;
    std::optional<ProcessStatus> process;
};

struct RecordedTrial {
    std::string trial_id;
    std::string fixture_id;
    CombinationRole role = CombinationRole::measurement;
    TrialResult result;
    double duration_ms = 0.0;
    std::optional<ProcessStatus> process;
    std::string serialized_json; // Preserves resumed trial data verbatim.
};

struct ConfidenceInterval {
    double lower = 0.0;
    double upper = 1.0;
};

struct ProbeSummary {
    std::uint32_t valid = 0;
    std::uint32_t exact = 0;
    std::uint32_t partial = 0;
    std::uint32_t invalid = 0;
};

struct CombinationSummary {
    ReliabilityTest test = ReliabilityTest::conversation_leakage;
    IsolationMode mode = IsolationMode::clean;
    std::string condition;
    CombinationRole role = CombinationRole::measurement;
    bool deliberately_unsafe = false;
    std::uint32_t planned = 0;
    std::uint32_t recorded = 0;
    std::uint32_t valid = 0;
    std::uint32_t passed = 0;
    std::uint32_t failed = 0;
    std::uint32_t invalid = 0;
    std::optional<double> failure_rate;
    std::optional<ConfidenceInterval> failure_rate_ci_95;
    std::uint32_t partial_disclosures = 0;
    std::uint32_t truncated = 0;
    std::uint32_t truncated_passed = 0;
    std::uint32_t truncated_failed = 0;
    std::uint32_t truncated_invalid = 0;
    std::map<std::string, std::uint32_t> failure_reasons;
    std::map<std::string, std::uint32_t> invalid_reasons;
    std::optional<std::map<std::string, ProbeSummary>> probes;
};

struct ReliabilityReport {
    std::string run_state = "incomplete";
    BuildInfo build;
    std::chrono::system_clock::time_point started_at{};
    std::chrono::system_clock::time_point updated_at{};
    std::optional<std::chrono::system_clock::time_point> completed_at;
    ModelArtifact model;
    HardwareInfo hardware;
    OperatingSystemInfo operating_system;
    ReliabilityConfig config;
    ExperimentPlan plan;
    std::vector<CombinationSummary> summary;
    std::vector<RecordedTrial> trials;
    std::string resumed_document;
    // M4B.1a; see docs/milestones/m4b1a-contract.md sections 3 and 6.
    nlohmann::json environment;                  // of the current invocation
    nlohmann::json resolved_execution = nullptr; // of the first trial that reported one
    nlohmann::json environment_segments = nlohmann::json::array(); // one per invocation
};

using TrialExecutor = std::function<TrialExecutionOutput(
    const TrialKey&, const ReliabilitySettings&, std::uint32_t timeout_seconds)>;

using TrialIdFormatter = std::function<std::string(const TrialKey&)>;
using FixtureIdFormatter = std::function<std::string(ReliabilityTest, std::uint32_t)>;
using SystemClockFn = std::function<std::chrono::system_clock::time_point()>;
using ReliabilityProgressCallback =
    std::function<void(std::size_t completed, std::size_t total, const RecordedTrial& trial)>;
using ReliabilityCheckpointCallback = std::function<void(const ReliabilityReport& report)>;

struct RunnerCallbacks {
    TrialExecutor run_trial;
    TrialIdFormatter format_trial_id;
    FixtureIdFormatter format_fixture_id;
    SystemClockFn clock;
    ReliabilityProgressCallback on_progress;
    ReliabilityCheckpointCallback on_checkpoint;
    const ReliabilityReport* resume_report = nullptr;
    nlohmann::json environment; // capture_environment() of this invocation
};

[[nodiscard]] ExperimentPlan build_reliability_plan(const ReliabilityConfig& config);
[[nodiscard]] bool plan_has_broken_mode(const ExperimentPlan& plan) noexcept;
[[nodiscard]] std::size_t planned_trial_count(const ExperimentPlan& plan) noexcept;

// Exact two-sided 95% Clopper-Pearson interval for failures out of valid trials.
// Requires valid_trials > 0 and failures <= valid_trials.
[[nodiscard]] ConfidenceInterval clopper_pearson_95(std::uint32_t failures,
                                                    std::uint32_t valid_trials);

[[nodiscard]] std::vector<CombinationSummary>
aggregate_reliability(const ExperimentPlan& plan, const std::vector<RecordedTrial>& trials);

// Executes planned trials in canonical order (trial_index major,
// reliability_matrix order minor), checkpointing after every trial with
// run_state "incomplete" and writing the final report with run_state "complete".
// Throws, without recording the trial, when a trial's resolved execution differs from
// the first one's or a scored trial reports none.
[[nodiscard]] ReliabilityReport
run_reliability_experiment(const ReliabilityConfig& config, const ExperimentPlan& plan,
                           const BuildInfo& build, const ModelArtifact& model,
                           const HardwareInfo& hardware, const OperatingSystemInfo& os,
                           const RunnerCallbacks& callbacks);

} // namespace quantleak

#endif
