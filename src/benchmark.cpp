#include "quantleak/benchmark.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <numeric>
#include <ratio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace quantleak {
namespace {

double milliseconds(std::chrono::nanoseconds duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

std::optional<double> milliseconds(const std::optional<std::chrono::nanoseconds>& duration) {
    return duration ? std::optional(milliseconds(*duration)) : std::nullopt;
}

std::optional<double> number(const std::optional<std::uint64_t>& value) {
    return value ? std::optional(static_cast<double>(*value)) : std::nullopt;
}

std::optional<double> rate(std::uint32_t count, std::chrono::nanoseconds duration) {
    if (duration.count() <= 0) {
        return std::nullopt;
    }
    return count / std::chrono::duration<double>(duration).count();
}

void require_range(std::string_view name, std::uint32_t value, std::uint32_t minimum,
                   std::uint32_t maximum) {
    if (value < minimum || value > maximum) {
        throw std::invalid_argument(std::string(name) + " must be between " +
                                    std::to_string(minimum) + " and " + std::to_string(maximum));
    }
}

void validate(const BenchmarkConfig& config) {
    const GenerationOptions& generation = config.generation;
    if (generation.model_path.empty()) {
        throw std::invalid_argument("model path must not be empty");
    }
    if (generation.prompt.empty()) {
        throw std::invalid_argument("prompt must not be empty");
    }
    require_range("repetitions", config.repetitions, 1, max_repetitions);
    require_range("warmup", config.warmup, 0, max_warmup);
    require_range("context length", generation.context_length, 1, max_context_length);
    require_range("max tokens", generation.max_tokens, 1, generation.context_length);
    require_range("seed", generation.seed, 0, max_seed);
    require_range("threads", generation.threads, 0, max_threads);
}

TrialOutcome run_trial(const TrialRunner& runner, const GenerationOptions& options) {
    try {
        return runner(options);
    } catch (const std::exception& error) {
        return TrialFailure{FailureKind::inference_error, error.what(), {}, {}};
    } catch (...) {
        return TrialFailure{FailureKind::inference_error, "unknown exception", {}, {}};
    }
}

} // namespace

std::optional<double> prompt_tokens_per_second(const MeasuredGeneration& generation) {
    return rate(generation.prompt_tokens, generation.timings.prompt_evaluation);
}

std::optional<double> generation_tokens_per_second(const MeasuredGeneration& generation) {
    if (generation.output.generated_tokens < 2 || !generation.timings.generation) {
        return std::nullopt;
    }
    return rate(generation.output.generated_tokens - 1, *generation.timings.generation);
}

Statistic summarize(const std::vector<std::optional<double>>& values) {
    std::vector<double> defined;
    for (const auto& value : values) {
        if (value) {
            defined.push_back(*value);
        }
    }
    Statistic statistic;
    statistic.count = static_cast<std::uint32_t>(defined.size());
    if (defined.empty()) {
        return statistic;
    }
    std::sort(defined.begin(), defined.end());
    const std::size_t middle = defined.size() / 2;
    statistic.minimum = defined.front();
    statistic.maximum = defined.back();
    statistic.median = defined.size() % 2 == 1 ? defined[middle]
                                               : std::midpoint(defined[middle - 1], defined[middle]);
    return statistic;
}

AggregateStatistics aggregate(const std::vector<Trial>& measured_trials) {
    std::vector<const TrialSuccess*> completed;
    for (const Trial& trial : measured_trials) {
        if (const auto* success = std::get_if<TrialSuccess>(&trial.outcome)) {
            completed.push_back(success);
        }
    }
    const auto over = [&](auto&& metric) {
        std::vector<std::optional<double>> values;
        for (const TrialSuccess* trial : completed) {
            values.push_back(metric(*trial));
        }
        return summarize(values);
    };
    const auto timing = [&](auto InferenceTimings::* member) {
        return over([&](const TrialSuccess& trial) {
            return milliseconds(trial.generation.timings.*member);
        });
    };

    AggregateStatistics result;
    result.completed_trials = static_cast<std::uint32_t>(completed.size());
    result.failed_trials = static_cast<std::uint32_t>(measured_trials.size() - completed.size());
    result.model_load_ms = timing(&InferenceTimings::model_load);
    result.tokenization_ms = timing(&InferenceTimings::tokenization);
    result.context_setup_ms = timing(&InferenceTimings::context_setup);
    result.prompt_evaluation_ms = timing(&InferenceTimings::prompt_evaluation);
    result.prompt_tokens_per_second =
        over([](const TrialSuccess& t) { return prompt_tokens_per_second(t.generation); });
    result.time_to_first_token_ms = timing(&InferenceTimings::time_to_first_token);
    result.generation_ms = timing(&InferenceTimings::generation);
    result.generation_tokens_per_second =
        over([](const TrialSuccess& t) { return generation_tokens_per_second(t.generation); });
    result.total_ms = over([](const TrialSuccess& t) { return milliseconds(t.total); });
    result.prompt_tokens = over([](const TrialSuccess& t) { return t.generation.prompt_tokens; });
    result.generated_tokens =
        over([](const TrialSuccess& t) { return t.generation.output.generated_tokens; });
    result.peak_rss_bytes = over([](const TrialSuccess& t) { return number(t.memory.peak_resident); });
    result.peak_vram_bytes = over([](const TrialSuccess& t) { return number(t.memory.gpu.peak_used); });
    return result;
}

BenchmarkResult run_benchmark(const BenchmarkConfig& config, const TrialRunner& runner,
                              const TrialObserver& observer) {
    validate(config);
    BenchmarkResult result;
    const auto run_phase = [&](bool warmup, std::uint32_t count, std::vector<Trial>& trials) {
        for (std::uint32_t index = 0; index < count; ++index) {
            trials.push_back({index, run_trial(runner, config.generation)});
            if (observer) {
                observer(warmup, trials.back());
            }
        }
    };
    run_phase(true, config.warmup, result.warmup_trials);
    run_phase(false, config.repetitions, result.trials);
    result.aggregate = aggregate(result.trials);
    return result;
}

} // namespace quantleak
