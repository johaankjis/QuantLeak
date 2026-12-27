#ifndef QUANTLEAK_BENCHMARK_HPP
#define QUANTLEAK_BENCHMARK_HPP

#include "quantleak/inference.hpp"
#include "quantleak/telemetry.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace quantleak {

inline constexpr std::uint32_t max_repetitions = 1000;
inline constexpr std::uint32_t max_warmup = 100;

struct BenchmarkConfig {
    GenerationOptions generation;
    std::uint32_t repetitions = 5;
    std::uint32_t warmup = 1;
};

struct TrialMemory {
    ProcessMemory before; // trial process, before inference starts
    ProcessMemory loaded; // after the last token, model and context still resident
    std::optional<std::uint64_t> peak_resident; // highest peak among the trial's readings
    GpuMemory gpu;
};

struct TrialSuccess {
    MeasuredGeneration generation;
    std::chrono::nanoseconds total{};
    TrialMemory memory;
};

enum class FailureKind {
    invalid_request,    // std::invalid_argument from inference
    inference_error,    // any other exception from inference
    process_terminated, // trial process ended without a complete result
    launch_error,       // trial process could not be created
};

struct TrialFailure {
    FailureKind kind = FailureKind::inference_error;
    std::string message;
    std::optional<int> exit_code;
    std::optional<int> signal;
};

using TrialOutcome = std::variant<TrialSuccess, TrialFailure>;

struct Trial {
    std::uint32_t index = 0; // zero-based within its phase
    TrialOutcome outcome;
};

struct Statistic {
    std::uint32_t count = 0; // completed trials that define the metric
    std::optional<double> median;
    std::optional<double> minimum;
    std::optional<double> maximum;
};

struct AggregateStatistics {
    std::uint32_t completed_trials = 0;
    std::uint32_t failed_trials = 0;
    Statistic model_load_ms;
    Statistic tokenization_ms;
    Statistic context_setup_ms;
    Statistic prompt_evaluation_ms;
    Statistic prompt_tokens_per_second;
    Statistic time_to_first_token_ms;
    Statistic generation_ms;
    Statistic generation_tokens_per_second;
    Statistic total_ms;
    Statistic prompt_tokens;
    Statistic generated_tokens;
    Statistic peak_rss_bytes;
    Statistic peak_vram_bytes;
};

struct BenchmarkResult {
    std::vector<Trial> warmup_trials;
    std::vector<Trial> trials;
    AggregateStatistics aggregate; // measured trials only
};

using TrialRunner = std::function<TrialOutcome(const GenerationOptions&)>;
// warmup is true for a warmup trial. Called after each trial.
using TrialObserver = std::function<void(bool warmup, const Trial&)>;

// Derived rates. Empty whenever the contract leaves the rate undefined.
[[nodiscard]] std::optional<double> prompt_tokens_per_second(const MeasuredGeneration& generation);
[[nodiscard]] std::optional<double> generation_tokens_per_second(const MeasuredGeneration& generation);

// Ignores empty values. An even count uses the mean of the two middle values.
[[nodiscard]] Statistic summarize(const std::vector<std::optional<double>>& values);
[[nodiscard]] AggregateStatistics aggregate(const std::vector<Trial>& measured_trials);

// Throws std::invalid_argument for an invalid configuration. A failed trial is
// recorded and does not stop the remaining trials.
[[nodiscard]] BenchmarkResult run_benchmark(const BenchmarkConfig& config,
                                            const TrialRunner& runner,
                                            const TrialObserver& observer = {});

// Runs one trial in a new child process and never throws for a trial failure.
// The caller must be single-threaded and must not have used the inference API.
[[nodiscard]] TrialOutcome run_isolated_trial(const GenerationOptions& options);

} // namespace quantleak

#endif
