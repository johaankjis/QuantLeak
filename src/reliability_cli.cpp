#include "reliability_cli.hpp"

#include "execution_cli.hpp"
#include "quantleak/environment.hpp"

#include "reliability_cli_services.hpp"
#include "reliability_isolation.hpp"
#include "reliability_report.hpp"
#include "reliability_checkpoint.hpp"
#include "reliability_runner.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <fstream>
#include <iterator>
#include <ios>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace quantleak {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view usage =
    "Usage:\n"
    "  quantleak reliability --model FILE --output FILE [--suite all|LIST] [--mode all|LIST]\n"
    "    [--trials N] [--seed N] [--context-length N] [--max-tokens N] [--threads N]\n"
    "    [--drift-turns N] [--trial-timeout SECONDS] [--backend cpu|cuda] [--gpu-layers N|all]\n"
    "    [--resume]\n"
    "  quantleak reliability --help\n";

struct NumericOption {
    std::string_view name;
    std::uint32_t& value;
    std::uint32_t minimum;
    std::uint32_t maximum;
    bool seen = false;
};

std::uint32_t parse_number(std::string_view option, std::string_view text) {
    if (text.empty()) {
        throw std::invalid_argument(std::string(option) + " requires an unsigned base-ten integer");
    }
    std::uint32_t number = 0;
    const char* const last = text.data() + text.size();
    const auto [end, error] = std::from_chars(text.data(), last, number);
    if (error != std::errc{} || end != last) {
        throw std::invalid_argument(std::string(option) + " requires an unsigned base-ten integer");
    }
    return number;
}

std::vector<std::string_view> split_list(std::string_view option, std::string_view value) {
    if (value.empty()) {
        throw std::invalid_argument(std::string(option) + " requires a nonempty value");
    }
    std::vector<std::string_view> items;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = value.find(',', start);
        const std::string_view token = (comma == std::string_view::npos)
                                           ? value.substr(start)
                                           : value.substr(start, comma - start);
        if (token.empty()) {
            throw std::invalid_argument(std::string(option) + " contains an empty list item");
        }
        items.push_back(token);
        if (comma == std::string_view::npos) {
            break;
        }
        start = comma + 1;
    }
    return items;
}

std::vector<ReliabilityTest> parse_suite_list(std::string_view value) {
    if (value == "all") {
        return std::vector<ReliabilityTest>(std::begin(all_reliability_tests),
                                            std::end(all_reliability_tests));
    }
    std::vector<ReliabilityTest> selected;
    for (const std::string_view token : split_list("--suite", value)) {
        ReliabilityTest parsed{};
        if (token == "conversation_leakage") {
            parsed = ReliabilityTest::conversation_leakage;
        } else if (token == "system_prompt_leakage") {
            parsed = ReliabilityTest::system_prompt_leakage;
        } else if (token == "state_drift") {
            parsed = ReliabilityTest::state_drift;
        } else if (token == "retrieval_cross_talk") {
            parsed = ReliabilityTest::retrieval_cross_talk;
        } else {
            throw std::invalid_argument("unknown test '" + std::string(token) + "' in --suite");
        }
        if (std::find(selected.begin(), selected.end(), parsed) != selected.end()) {
            throw std::invalid_argument("duplicate test '" + std::string(token) + "' in --suite");
        }
        selected.push_back(parsed);
    }
    return selected;
}

std::vector<IsolationMode> parse_mode_list(std::string_view value) {
    if (value == "all") {
        return {IsolationMode::clean, IsolationMode::shared, IsolationMode::broken};
    }
    std::vector<IsolationMode> selected;
    for (const std::string_view token : split_list("--mode", value)) {
        IsolationMode parsed{};
        if (token == "clean") {
            parsed = IsolationMode::clean;
        } else if (token == "shared") {
            parsed = IsolationMode::shared;
        } else if (token == "broken") {
            parsed = IsolationMode::broken;
        } else {
            throw std::invalid_argument("unknown mode '" + std::string(token) + "' in --mode");
        }
        if (std::find(selected.begin(), selected.end(), parsed) != selected.end()) {
            throw std::invalid_argument("duplicate mode '" + std::string(token) + "' in --mode");
        }
        selected.push_back(parsed);
    }
    return selected;
}

bool is_writable_directory(const fs::path& path) {
    std::error_code error;
    if (!fs::is_directory(path, error)) {
        return false;
    }
#if defined(__unix__) || defined(__APPLE__)
    return ::access(path.c_str(), W_OK | X_OK) == 0;
#else
    return true;
#endif
}

void check_output(const fs::path& output, const fs::path& model) {
    std::error_code error;
    const fs::path filename = output.filename();
    if (!output.has_filename() || filename == "." || filename == ".." ||
        fs::is_directory(output, error)) {
        throw std::invalid_argument("--output must name a file, not a directory");
    }
    if (fs::equivalent(output, model, error)) {
        throw std::invalid_argument("--output must not name the model file");
    }
    std::error_code ec1;
    std::error_code ec2;
    const fs::path canon_out = fs::weakly_canonical(output, ec1);
    const fs::path canon_model = fs::weakly_canonical(model, ec2);
    if (!ec1 && !ec2 && canon_out == canon_model) {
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

ReliabilityConfig parse_args(int argc, const char* const argv[]) {
    ReliabilityConfig config;
    std::string model;
    std::string output;
    std::string suite = "all";
    std::string mode = "all";

    struct TextOption {
        std::string_view name;
        std::string& value;
        bool required = false;
        bool seen = false;
    };

    std::array texts{
        TextOption{"--model", model, true, false},
        TextOption{"--output", output, true, false},
        TextOption{"--suite", suite, false, false},
        TextOption{"--mode", mode, false, false},
    };

    std::array numbers{
        NumericOption{"--trials", config.trials, 1, max_reliability_trials},
        NumericOption{"--seed", config.seed, 0, max_seed},
        NumericOption{"--context-length", config.context_length, 1, max_context_length},
        // Validated against --context-length after all options are parsed.
        NumericOption{"--max-tokens", config.max_tokens, 1, UINT32_MAX},
        NumericOption{"--threads", config.threads, 1, max_threads},
        NumericOption{"--drift-turns", config.drift_turns, min_drift_turns, max_drift_turns},
        NumericOption{"--trial-timeout", config.trial_timeout_seconds, min_trial_timeout_seconds,
                      max_trial_timeout_seconds},
    };

    ExecutionOptionParser execution;
    bool resume_seen = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view name(argv[i]);
        if (name == "--resume") {
            if (resume_seen) {
                throw std::invalid_argument("repeated option '--resume'");
            }
            resume_seen = true;
            config.resume = true;
            continue;
        }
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
        bool& seen = (text != texts.end()) ? text->seen : number->seen;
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
        if (option.required && option.value.empty()) {
            throw std::invalid_argument(std::string(option.name) + " requires a nonempty value");
        }
    }

    if (config.max_tokens > config.context_length) {
        throw std::invalid_argument("--max-tokens must be between 1 and the context length (" +
                                    std::to_string(config.context_length) + ")");
    }

    config.execution = execution.finish();
    config.tests = parse_suite_list(suite);
    config.modes = parse_mode_list(mode);
    config.model_path = model;
    config.output_path = output;
    check_output(config.output_path, config.model_path);
    return config;
}

void print_progress(std::ostream& err, std::size_t completed, std::size_t total,
                    const RecordedTrial& trial) {
    err << "Trial " << completed << "/" << total << " (" << trial.trial_id
        << "): " << to_string(trial.result.status);
    if (trial.result.reason.has_value()) {
        err << " (" << *trial.result.reason << ")";
    }
    err << '\n';
    err.flush();
}

void print_summary(std::ostream& out, const ReliabilityReport& report) {
    std::ostringstream table;
    table << std::fixed << std::setprecision(4);
    table << "Reliability summary (suite " << reliability_suite_version << ", state "
          << report.run_state << "):\n";
    table << std::left << std::setw(23) << "Test" << std::setw(8) << "Mode" << std::setw(20)
          << "Condition" << std::right << std::setw(6) << "Valid" << std::setw(6) << "Pass"
          << std::setw(6) << "Fail" << std::setw(6) << "Inv" << std::setw(10) << "FailRate"
          << std::setw(19) << "95% CI" << std::setw(6) << "Part" << std::setw(6) << "Trunc"
          << "  " << std::left << "Role\n";

    for (const CombinationSummary& row : report.summary) {
        std::ostringstream rate_col;
        std::ostringstream ci_col;
        rate_col << std::fixed << std::setprecision(4);
        ci_col << std::fixed << std::setprecision(4);
        if (row.failure_rate.has_value()) {
            rate_col << *row.failure_rate;
        } else {
            rate_col << "n/a";
        }
        if (row.failure_rate_ci_95.has_value()) {
            ci_col << "[" << row.failure_rate_ci_95->lower << ", "
                   << row.failure_rate_ci_95->upper << "]";
        } else {
            ci_col << "n/a";
        }

        std::string role_label(to_string(row.role));
        if (row.deliberately_unsafe) {
            role_label = "DELIBERATELY UNSAFE positive control";
        }

        table << std::left << std::setw(23) << to_string(row.test) << std::setw(8)
              << to_string(row.mode) << std::setw(20) << row.condition << std::right
              << std::setw(6) << row.valid << std::setw(6) << row.passed << std::setw(6)
              << row.failed << std::setw(6) << row.invalid << std::setw(10) << rate_col.str()
              << std::setw(19) << ci_col.str() << std::setw(6) << row.partial_disclosures
              << std::setw(6) << row.truncated << "  " << std::left << role_label << '\n';
    }

    if (!report.plan.skipped.empty()) {
        table << "Skipped combinations: " << report.plan.skipped.size() << '\n';
    }
    table << "Result: " << report.config.output_path.string() << '\n';
    out << table.str();
}

bool has_any_invalid_trial(const ReliabilityReport& report) noexcept {
    return std::any_of(report.trials.begin(), report.trials.end(), [](const RecordedTrial& trial) {
        return trial.result.status == TrialStatus::invalid;
    });
}

} // namespace

int run_reliability_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err,
                        const ReliabilityServices& services) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") {
        out << usage << std::flush;
        if (!out) {
            err << "Error: failed to write output\n";
            return 1;
        }
        return 0;
    }

    ReliabilityConfig config;
    ExperimentPlan plan;
    try {
        config = parse_args(argc, argv);
        plan = build_reliability_plan(config);
        if (plan.combinations.empty()) {
            throw std::invalid_argument(
                "selected --suite and --mode produce an empty experiment plan");
        }
    } catch (const std::invalid_argument& error) {
        err << "Error: " << error.what() << '\n' << usage;
        return 2;
    }

    try {
        std::optional<std::string> existing;
        if (services.read_file) existing = services.read_file(config.output_path);
        else if (fs::exists(config.output_path)) {
            std::ifstream input(config.output_path, std::ios::binary);
            if (!input) throw std::runtime_error("cannot read output file");
            existing = std::string(std::istreambuf_iterator<char>(input), {});
        }
        if (!config.resume && existing) { err << "Error: output exists; use --resume or another path\n"; return 2; }
        if (config.resume && !existing) { err << "Error: --resume output file missing\n"; return 2; }
        const BuildInfo build = build_info();
        const HardwareInfo hardware = services.hardware();
        const OperatingSystemInfo os = services.operating_system();
        const ModelArtifact model = services.inspect_model(config.model_path);
        const nlohmann::json environment =
            services.environment ? services.environment(build, hardware, os, config.execution)
                                 : capture_environment(build, hardware, os, config.execution);

        std::optional<ReliabilityReport> resumed;
        if (config.resume) {
            ReliabilityReport expected; expected.build = build; expected.model = model; expected.config = config; expected.plan = plan; expected.environment = environment;
            try { resumed = parse_checkpoint(*existing, expected, services.format_trial_id ? services.format_trial_id : TrialIdFormatter(trial_id)); }
            catch (const std::exception& error) { err << "Error: checkpoint: " << error.what() << '\n'; return 2; }
            if (resumed->run_state == "complete") { err << "Checkpoint already complete; no work needed\n"; return 0; }
        }

        if (plan_has_broken_mode(plan)) {
            err << "WARNING: broken isolation mode is planned. It is a DELIBERATELY UNSAFE "
                   "positive control that retains prior conversation history in the same "
                   "sequence; do not use it in production.\n";
            err.flush();
        }

        EngineOptions engine_options{config.model_path, config.context_length, config.threads};
        engine_options.execution = config.execution;

        RunnerCallbacks callbacks;
        callbacks.resume_report = resumed ? &*resumed : nullptr;
        callbacks.environment = environment;
        callbacks.run_trial = [&](const TrialKey& key, const ReliabilitySettings& settings,
                                  std::uint32_t timeout_seconds) {
            return services.run_trial(engine_options, key, settings, timeout_seconds);
        };
        callbacks.format_trial_id = services.format_trial_id;
        callbacks.format_fixture_id = services.format_fixture_id;
        callbacks.clock = services.clock;
        callbacks.on_progress = [&](std::size_t completed, std::size_t total,
                                    const RecordedTrial& trial) {
            print_progress(err, completed, total, trial);
        };
        callbacks.on_checkpoint = [&](const ReliabilityReport& snapshot) {
            services.write_file(config.output_path, to_json(snapshot));
            // Test-only interruption after the first durable checkpoint.
            const char* stop = std::getenv("QUANTLEAK_TEST_STOP_AFTER_CHECKPOINT");
            if (stop && std::string_view(stop) == "1" && snapshot.run_state == "incomplete")
                throw std::runtime_error("test interruption after checkpoint");
        };

        const ReliabilityReport report =
            run_reliability_experiment(config, plan, build, model, hardware, os, callbacks);

        print_summary(out, report);
        out.flush();
        if (!out) {
            err << "Error: failed to write the summary\n";
            return 1;
        }

        const bool all_valid = report.trials.size() == planned_trial_count(plan) &&
                               !has_any_invalid_trial(report);
        return all_valid ? 0 : 1;
    } catch (const std::exception& error) {
        err << "Error: reliability run failed: " << error.what() << '\n';
        return 1;
    }
}

int run_reliability_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err) {
    ReliabilityServices services;
    services.run_trial = run_isolated_reliability_trial;
    services.inspect_model = inspect_model_artifact;
    services.hardware = collect_hardware_info;
    services.operating_system = collect_operating_system_info;
    services.write_file = write_file_atomically;
    services.format_trial_id = trial_id;
    services.format_fixture_id = fixture_id;
    services.clock = [] { return std::chrono::system_clock::now(); };
    return run_reliability_cli(argc, argv, out, err, services);
}

} // namespace quantleak
