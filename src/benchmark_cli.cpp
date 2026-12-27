#include "benchmark_cli.hpp"

#include "execution_cli.hpp"
#include "quantleak/environment.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <ios>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <variant>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace quantleak {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view usage =
    "Usage:\n"
    "  quantleak benchmark --model FILE --prompt TEXT --output FILE\n"
    "    [--repetitions N] [--warmup N] [--context-length N] [--max-tokens N]\n"
    "    [--seed N] [--threads N] [--backend cpu|cuda] [--gpu-layers N|all]\n"
    "  quantleak benchmark --help\n";

struct Request {
    BenchmarkConfig config;
    fs::path output;
};

struct NumericOption {
    std::string_view name;
    std::uint32_t& value;
    std::uint32_t minimum;
    std::uint32_t maximum;
    bool seen = false;
};

std::uint32_t parse_number(std::string_view option, std::string_view text) {
    std::uint32_t number = 0;
    const char* const last = text.data() + text.size();
    const auto [end, error] = std::from_chars(text.data(), last, number);
    if (error != std::errc{} || end != last) {
        throw std::invalid_argument(std::string(option) + " requires an unsigned base-ten integer");
    }
    return number;
}

bool is_writable_directory(const fs::path& path) {
    std::error_code error;
    if (!fs::is_directory(path, error)) {
        return false;
    }
#if defined(__unix__) || defined(__APPLE__)
    return access(path.c_str(), W_OK | X_OK) == 0;
#else
    return true;
#endif
}

// Finds an unusable output location before spending time on trials.
void check_output(const fs::path& output, const fs::path& model) {
    std::error_code error;
    if (!output.has_filename() || fs::is_directory(output, error)) {
        throw std::invalid_argument("--output must name a file, not a directory");
    }
    if (fs::equivalent(output, model, error)) {
        throw std::invalid_argument("--output must not name the model file");
    }
    fs::path directory = fs::absolute(output).parent_path();
    while (!fs::exists(directory, error) && directory.has_relative_path()) {
        directory = directory.parent_path();
    }
    if (!is_writable_directory(directory)) {
        throw std::invalid_argument("--output is not in a writable directory");
    }
}

Request parse(int argc, const char* const argv[]) {
    Request request;
    GenerationOptions& generation = request.config.generation;
    std::string model;
    std::string output;
    struct TextOption {
        std::string_view name;
        std::string& value;
        bool seen = false;
    };
    std::array texts{TextOption{"--model", model}, TextOption{"--prompt", generation.prompt},
                     TextOption{"--output", output}};
    std::array numbers{
        NumericOption{"--repetitions", request.config.repetitions, 1, max_repetitions},
        NumericOption{"--warmup", request.config.warmup, 0, max_warmup},
        NumericOption{"--context-length", generation.context_length, 1, max_context_length},
        NumericOption{"--seed", generation.seed, 0, max_seed},
        NumericOption{"--threads", generation.threads, 1, max_threads},
        // The upper bound depends on the context length, which can come later.
        NumericOption{"--max-tokens", generation.max_tokens, 1, UINT32_MAX},
    };

    ExecutionOptionParser execution;
    for (int i = 2; i < argc; ++i) {
        const std::string_view name(argv[i]);
        if (ExecutionOptionParser::is_execution_option(name)) {
            if (++i >= argc) {
                throw std::invalid_argument("missing value for " + std::string(name));
            }
            execution.apply(name, argv[i]);
            continue;
        }
        const auto named = [&](const auto& option) { return option.name == name; };
        const auto text = std::find_if(texts.begin(), texts.end(), named);
        const auto number = std::find_if(numbers.begin(), numbers.end(), named);
        if (text == texts.end() && number == numbers.end()) {
            throw std::invalid_argument("unknown argument '" + std::string(name) + "'");
        }
        bool& seen = text != texts.end() ? text->seen : number->seen;
        if (seen) {
            throw std::invalid_argument("repeated option '" + std::string(name) + "'");
        }
        seen = true;
        if (++i >= argc) {
            throw std::invalid_argument("missing value for " + std::string(name));
        }
        if (text != texts.end()) {
            text->value = argv[i];
            continue;
        }
        number->value = parse_number(name, argv[i]);
        if (number->value < number->minimum || number->value > number->maximum) {
            throw std::invalid_argument(std::string(name) + " must be between " +
                                        std::to_string(number->minimum) + " and " +
                                        std::to_string(number->maximum));
        }
    }

    for (const TextOption& option : texts) {
        if (option.value.empty()) {
            throw std::invalid_argument(std::string(option.name) + " requires a nonempty value");
        }
    }
    if (generation.max_tokens > generation.context_length) {
        throw std::invalid_argument("--max-tokens must be between 1 and the context length (" +
                                    std::to_string(generation.context_length) + ")");
    }
    if (!is_valid_utf8(generation.prompt)) {
        throw std::invalid_argument("--prompt must be valid UTF-8");
    }
    generation.execution = execution.finish();
    generation.model_path = model;
    request.output = output;
    check_output(request.output, generation.model_path);
    return request;
}

void report_progress(std::ostream& err, bool warmup, const Trial& trial) {
    err << (warmup ? "Warmup " : "Trial ") << trial.index + 1 << ": ";
    if (const auto* failure = std::get_if<TrialFailure>(&trial.outcome)) {
        err << "failed: " << failure->message << '\n';
    } else {
        err << "completed\n";
    }
    err.flush();
}

void print_summary(std::ostream& out, const AggregateStatistics& aggregate,
                   const fs::path& output) {
    std::ostringstream table;
    table << std::fixed << std::setprecision(2);
    const auto row = [&](std::string_view name, const Statistic& statistic, double scale = 1.0) {
        table << std::left << std::setw(30) << name << std::right;
        for (const auto& value : {statistic.median, statistic.minimum, statistic.maximum}) {
            table << std::setw(12);
            if (value) {
                table << *value * scale;
            } else {
                table << "n/a";
            }
        }
        table << '\n';
    };
    constexpr double mebibytes = 1.0 / (1024.0 * 1024.0);

    table << "Measured trials: " << aggregate.completed_trials << " completed, "
          << aggregate.failed_trials << " failed\n";
    table << std::left << std::setw(30) << "Metric" << std::right << std::setw(12) << "Median"
          << std::setw(12) << "Min" << std::setw(12) << "Max" << '\n';
    row("Model load (ms)", aggregate.model_load_ms);
    row("Prompt evaluation (ms)", aggregate.prompt_evaluation_ms);
    row("Prompt tokens/s", aggregate.prompt_tokens_per_second);
    row("Time to first token (ms)", aggregate.time_to_first_token_ms);
    row("Generation (ms)", aggregate.generation_ms);
    row("Generation tokens/s", aggregate.generation_tokens_per_second);
    row("Total trial (ms)", aggregate.total_ms);
    row("Prompt tokens", aggregate.prompt_tokens);
    row("Generated tokens", aggregate.generated_tokens);
    row("Peak RSS (MiB)", aggregate.peak_rss_bytes, mebibytes);
    row("Peak VRAM (MiB)", aggregate.peak_vram_bytes, mebibytes);
    out << table.str() << "Result: " << output.string() << '\n';
}

bool all_completed(const std::vector<Trial>& trials) {
    return std::all_of(trials.begin(), trials.end(), [](const Trial& trial) {
        return std::holds_alternative<TrialSuccess>(trial.outcome);
    });
}

} // namespace

int run_benchmark_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err,
                      const BenchmarkServices& services) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") {
        out << usage << std::flush;
        if (!out) {
            err << "Error: failed to write output\n";
            return 1;
        }
        return 0;
    }

    Request request;
    try {
        request = parse(argc, argv);
    } catch (const std::invalid_argument& error) {
        err << "Error: " << error.what() << '\n' << usage;
        return 2;
    }

    try {
        BenchmarkReport report;
        report.build = build_info();
        report.config = request.config;
        report.hardware = services.hardware();
        report.operating_system = services.operating_system();
        report.model = services.inspect_model(request.config.generation.model_path);
        const ExecutionOptions& execution = request.config.generation.execution;
        report.environment_json =
            services.environment
                ? services.environment(report.build, report.hardware, report.operating_system,
                                       execution)
                : capture_environment(report.build, report.hardware, report.operating_system,
                                      execution)
                      .dump();
        report.started_at = std::chrono::system_clock::now();
        report.result = run_benchmark(
            request.config, services.run_trial,
            [&](bool warmup, const Trial& trial) { report_progress(err, warmup, trial); });
        report.completed_at = std::chrono::system_clock::now();
        services.write_file(request.output, to_json(report));

        print_summary(out, report.result.aggregate, request.output);
        out.flush();
        if (!out) {
            err << "Error: failed to write the summary\n";
            return 1;
        }
        const bool completed =
            all_completed(report.result.warmup_trials) && all_completed(report.result.trials);
        return completed ? 0 : 1;
    } catch (const std::exception& error) {
        err << "Error: benchmark failed: " << error.what() << '\n';
        return 1;
    }
}

int run_benchmark_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err) {
    return run_benchmark_cli(argc, argv, out, err,
                             {run_isolated_trial, inspect_model_artifact, collect_hardware_info,
                              collect_operating_system_info, write_file_atomically});
}

} // namespace quantleak
