#include "../check.hpp"
#include "quantleak/benchmark.hpp"

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace quantleak;
using namespace std::chrono_literals;

bool is(const Statistic& statistic, std::uint32_t count, double median, double minimum,
        double maximum) {
    return statistic.count == count && statistic.median == median && statistic.minimum == minimum &&
           statistic.maximum == maximum;
}

bool is_undefined(const Statistic& statistic) {
    return statistic.count == 0 && !statistic.median && !statistic.minimum && !statistic.maximum;
}

BenchmarkConfig make_config(std::uint32_t warmup, std::uint32_t repetitions) {
    BenchmarkConfig config;
    config.generation.model_path = "model.gguf";
    config.generation.prompt = "Hello";
    config.warmup = warmup;
    config.repetitions = repetitions;
    return config;
}

// A trial whose every metric is a distinct multiple of scale.
TrialSuccess make_trial(int scale) {
    TrialSuccess trial;
    auto& generation = trial.generation;
    generation.prompt_tokens = 10;
    generation.output.generated_tokens = 5;
    generation.timings = {1ms * scale, 2ms * scale, 3ms * scale, 4ms * scale, 11ms * scale,
                          8ms * scale};
    trial.total = 100ms * scale;
    trial.memory.peak_resident = 1000U * static_cast<unsigned>(scale);
    return trial;
}

void test_summarize() {
    check(is(summarize({3.0, 1.0, 2.0}), 3, 2.0, 1.0, 3.0), "odd count, unsorted");
    check(is(summarize({4.0, 1.0, 10.0, 2.0}), 4, 3.0, 1.0, 10.0), "even count uses the middle mean");
    check(is(summarize({7.0}), 1, 7.0, 7.0, 7.0), "single value");
    check(is(summarize({{}, 5.0, {}, 1.0, 9.0}), 3, 5.0, 1.0, 9.0), "missing values are ignored");
    check(is(summarize({0.0, 0.0}), 2, 0.0, 0.0, 0.0), "a measured zero is a value");
    check(is_undefined(summarize({})), "no values");
    check(is_undefined(summarize({{}, {}})), "only missing values");
}

void test_rates() {
    MeasuredGeneration generation;
    generation.prompt_tokens = 10;
    check(!prompt_tokens_per_second(generation), "prompt rate undefined for zero duration");
    generation.timings.prompt_evaluation = 2s;
    check(prompt_tokens_per_second(generation) == 5.0, "prompt rate");

    generation.timings.generation = 2s;
    generation.output.generated_tokens = 0;
    check(!generation_tokens_per_second(generation), "generation rate undefined for no tokens");
    generation.output.generated_tokens = 1;
    check(!generation_tokens_per_second(generation), "generation rate undefined for one token");
    generation.output.generated_tokens = 5;
    check(generation_tokens_per_second(generation) == 2.0, "generation rate counts token intervals");
    generation.timings.generation = 0ns;
    check(!generation_tokens_per_second(generation), "generation rate undefined for zero duration");
    generation.timings.generation.reset();
    check(!generation_tokens_per_second(generation), "generation rate undefined without a duration");
}

void test_aggregate() {
    std::vector<Trial> trials{{0, make_trial(3)}, {1, TrialFailure{}}, {2, make_trial(1)},
                              {3, make_trial(2)}};
    const AggregateStatistics result = aggregate(trials);
    check(result.completed_trials == 3 && result.failed_trials == 1, "trial counts");
    check(is(result.model_load_ms, 3, 2, 1, 3), "model load");
    check(is(result.tokenization_ms, 3, 4, 2, 6), "tokenization");
    check(is(result.context_setup_ms, 3, 6, 3, 9), "context setup");
    check(is(result.prompt_evaluation_ms, 3, 8, 4, 12), "prompt evaluation");
    check(is(result.time_to_first_token_ms, 3, 22, 11, 33), "time to first token");
    check(is(result.generation_ms, 3, 16, 8, 24), "generation");
    check(is(result.total_ms, 3, 200, 100, 300), "total");
    check(result.prompt_tokens_per_second.median == 10 / 0.008, "prompt rate median");
    check(result.generation_tokens_per_second.median == 4 / 0.016, "generation rate median");
    check(is(result.prompt_tokens, 3, 10, 10, 10), "prompt tokens");
    check(is(result.generated_tokens, 3, 5, 5, 5), "generated tokens");
    check(is(result.peak_rss_bytes, 3, 2000, 1000, 3000), "peak RSS");
    check(is_undefined(result.peak_vram_bytes), "VRAM stays undefined");

    TrialSuccess empty = make_trial(9);
    empty.generation.output.generated_tokens = 0;
    empty.generation.timings.time_to_first_token.reset();
    empty.generation.timings.generation.reset();
    trials.push_back({4, empty});
    const AggregateStatistics partial = aggregate(trials);
    check(partial.completed_trials == 4 && partial.model_load_ms.count == 4 &&
              partial.time_to_first_token_ms.count == 3 && partial.generation_ms.count == 3 &&
              partial.generation_tokens_per_second.count == 3,
          "undefined metrics lower only their own count");
}

void test_run() {
    // Warmup values are outliers, so including them would change every statistic.
    int calls = 0;
    std::vector<std::string> observed;
    const auto result = run_benchmark(
        make_config(2, 3),
        [&](const GenerationOptions& options) -> TrialOutcome {
            check(options.model_path == "model.gguf" && options.prompt == "Hello" &&
                      options.seed == 42 && options.max_tokens == 64,
                  "every trial receives the configured options");
            return make_trial(++calls <= 2 ? 1000 : calls);
        },
        [&](bool warmup, const Trial& trial) {
            observed.push_back((warmup ? "w" : "t") + std::to_string(trial.index));
        });
    check(calls == 5, "one runner call per trial");
    check(observed == std::vector<std::string>{"w0", "w1", "t0", "t1", "t2"}, "trial order");
    check(result.warmup_trials.size() == 2 && result.trials.size() == 3, "all trials are kept");
    check(is(result.aggregate.model_load_ms, 3, 4, 3, 5), "warmup is excluded from aggregates");

    calls = 0;
    const auto mixed = run_benchmark(
        make_config(1, 4), [&](const GenerationOptions&) -> TrialOutcome {
            switch (calls++) {
            case 0: return TrialFailure{FailureKind::launch_error, "warmup", {}, {}};
            case 1: return TrialFailure{FailureKind::process_terminated, "gone", {}, 9};
            case 2: throw std::runtime_error("thrown");
            case 3: throw 1;
            default: return make_trial(1);
            }
        });
    check(calls == 5 && mixed.aggregate.completed_trials == 1 && mixed.aggregate.failed_trials == 3,
          "failures do not stop the run, and a warmup failure is not counted");
    const auto& thrown = std::get<TrialFailure>(mixed.trials.at(1).outcome);
    check(thrown.kind == FailureKind::inference_error && thrown.message == "thrown",
          "an exception from the runner is recorded");

    const auto failed = run_benchmark(
        make_config(0, 2), [](const GenerationOptions&) -> TrialOutcome { return TrialFailure{}; });
    check(failed.warmup_trials.empty() && failed.aggregate.failed_trials == 2 &&
              is_undefined(failed.aggregate.total_ms) && is_undefined(failed.aggregate.prompt_tokens),
          "all trials failed");
}

void test_validation() {
    const auto accepts = [](const std::function<void(BenchmarkConfig&)>& change) {
        BenchmarkConfig config = make_config(0, 1);
        change(config);
        int calls = 0;
        try {
            (void)run_benchmark(config, [&](const GenerationOptions&) -> TrialOutcome {
                ++calls;
                return TrialFailure{};
            });
            return true;
        } catch (const std::invalid_argument&) {
            check(calls == 0, "invalid configuration runs no trial");
            return false;
        }
    };
    check(!accepts([](auto& c) { c.generation.model_path.clear(); }), "empty model path");
    check(!accepts([](auto& c) { c.generation.prompt.clear(); }), "empty prompt");
    check(!accepts([](auto& c) { c.repetitions = 0; }), "zero repetitions");
    check(accepts([](auto& c) { c.repetitions = max_repetitions; }), "maximum repetitions");
    check(!accepts([](auto& c) { c.repetitions = max_repetitions + 1; }), "too many repetitions");
    check(accepts([](auto& c) { c.warmup = max_warmup; }), "maximum warmup");
    check(!accepts([](auto& c) { c.warmup = max_warmup + 1; }), "too much warmup");
    check(!accepts([](auto& c) { c.generation.context_length = 0; }), "zero context");
    check(!accepts([](auto& c) { c.generation.context_length = max_context_length + 1; }),
          "context too long");
    check(!accepts([](auto& c) { c.generation.max_tokens = 0; }), "zero max tokens");
    check(!accepts([](auto& c) { c.generation.max_tokens = 2049; }), "max tokens above context");
    check(!accepts([](auto& c) { c.generation.seed = UINT32_MAX; }), "reserved seed");
    check(accepts([](auto& c) { c.generation.threads = max_threads; }), "maximum threads");
    check(!accepts([](auto& c) { c.generation.threads = max_threads + 1; }), "too many threads");
}

} // namespace

int main() {
    test_summarize();
    test_rates();
    test_aggregate();
    test_run();
    test_validation();
    return finish();
}
