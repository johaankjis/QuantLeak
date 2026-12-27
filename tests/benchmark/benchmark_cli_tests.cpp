#include "../check.hpp"
#include "benchmark_cli.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace quantleak;
using Arguments = std::vector<std::string>;

struct Fixture {
    fs::path directory;
    std::string model;
    std::string output;
    std::vector<GenerationOptions> trials;
    std::vector<std::string> written;
    int fail_at = -1;
    bool fail_write = false;

    Fixture() {
        directory = fs::temp_directory_path() /
                    ("quantleak-benchmark-cli-" + std::to_string(std::random_device{}()));
        fs::create_directory(directory);
        model = (directory / "model.gguf").string();
        output = (directory / "new" / "result.json").string();
        std::ofstream(model) << "model";
    }
    ~Fixture() {
        std::error_code ignored;
        fs::remove_all(directory, ignored);
    }

    BenchmarkServices services() {
        return {[this](const GenerationOptions& options) -> TrialOutcome {
                    trials.push_back(options);
                    if (static_cast<int>(trials.size()) - 1 == fail_at) {
                        return TrialFailure{FailureKind::inference_error, "fake failure", {}, {}};
                    }
                    TrialSuccess success;
                    success.generation.prompt_tokens = 9;
                    success.memory.peak_resident = 3U << 20;
                    return success;
                },
                [](const fs::path& path) {
                    if (!fs::exists(path)) {
                        throw std::runtime_error("cannot read model");
                    }
                    return ModelArtifact{"model.gguf", 5, std::string(64, 'a')};
                },
                [] { return HardwareInfo{}; }, [] { return OperatingSystemInfo{}; },
                [this](const fs::path& path, std::string_view contents) {
                    if (fail_write) {
                        throw std::runtime_error("disk full");
                    }
                    check(path == output, "result path");
                    written.emplace_back(contents);
                }};
    }
};

struct Outcome {
    int status;
    std::string out;
    std::string err;
};

Outcome run(Fixture& fixture, const Arguments& arguments) {
    Arguments full{"quantleak", "benchmark"};
    full.insert(full.end(), arguments.begin(), arguments.end());
    std::vector<const char*> argv;
    for (const auto& argument : full) {
        argv.push_back(argument.c_str());
    }
    std::ostringstream out;
    std::ostringstream err;
    const int status =
        run_benchmark_cli(static_cast<int>(argv.size()), argv.data(), out, err, fixture.services());
    return {status, out.str(), err.str()};
}

Arguments with(const Fixture& fixture, const Arguments& extra) {
    Arguments arguments{"--model", fixture.model, "--prompt", "hello", "--output", fixture.output};
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    return arguments;
}

void test_success() {
    Fixture defaults;
    const Outcome result = run(defaults, with(defaults, {}));
    check(result.status == 0 && defaults.trials.size() == 6 && defaults.written.size() == 1,
          "defaults run one warmup and five measured trials");
    const GenerationOptions& options = defaults.trials.at(0);
    check(options.model_path == defaults.model && options.prompt == "hello" &&
              options.max_tokens == 64 && options.seed == 42 && options.context_length == 2048 &&
              options.threads == 0,
          "default options");
    check(result.out.find("5 completed, 0 failed") != std::string::npos &&
              result.out.find("3.00") != std::string::npos &&
              result.out.find("n/a") != std::string::npos &&
              result.out.find(defaults.output) != std::string::npos,
          "summary");
    check(result.err.find("Warmup 1: completed") != std::string::npos &&
              result.err.find("Trial 5: completed") != std::string::npos,
          "progress");

    Fixture custom;
    // --max-tokens comes before the context length that permits it.
    check(run(custom, with(custom, {"--max-tokens", "4000", "--context-length", "4096", "--seed",
                                    "4294967294", "--threads", "3", "--repetitions", "2",
                                    "--warmup", "0"}))
                  .status == 0 &&
              custom.trials.size() == 2,
          "explicit options");
    const GenerationOptions& set = custom.trials.at(0);
    check(set.max_tokens == 4000 && set.context_length == 4096 && set.seed == max_seed &&
              set.threads == 3,
          "explicit option values");
    const auto json = nlohmann::json::parse(custom.written.at(0));
    check(json.at("configuration").at("threads_requested") == 3 &&
              json.at("trials").size() == 2 && json.at("warmup_trials").empty(),
          "the written report describes the run");
    check(json.at("schema_version") == "1.2.0" &&
              json.at("environment").at("gpu").at("status") == "not_applicable" &&
              json.at("environment").at("executable").at("status") == "available",
          "the written report carries the captured environment");

    Fixture cpu;
    check(run(cpu, with(cpu, {"--backend", "cpu", "--repetitions", "1", "--warmup", "0"}))
                  .status == 0 &&
              cpu.trials.at(0).execution.backend == Backend::cpu &&
              !cpu.trials.at(0).execution.gpu_layers &&
              nlohmann::json::parse(cpu.written.at(0)).at("configuration").at("execution") ==
                  nlohmann::json::parse(
                      R"({"backend":"cpu","gpu_layers":null,"main_gpu":0,"flash_attention":"auto"})"),
          "explicit CPU backend reaches the trial and the report");
    check(defaults.trials.at(0).execution.backend == Backend::cpu, "CPU is the default backend");

    Fixture literal;
    auto arguments = with(literal, {});
    arguments[3] = "--help";
    check(run(literal, arguments).status == 0 && literal.trials.at(0).prompt == "--help",
          "a prompt may look like an option");

    Fixture help;
    const Outcome usage = run(help, {"--help"});
    check(usage.status == 0 && usage.out.find("--repetitions") != std::string::npos &&
              help.trials.empty(),
          "help");
}

void test_invalid() {
    Fixture fixture;
    const auto rejects = [&](const Arguments& arguments, const std::string& expected) {
        const Outcome result = run(fixture, arguments);
        check(result.status == 2 && result.err.find(expected) != std::string::npos &&
                  result.out.empty() && fixture.trials.empty() && fixture.written.empty(),
              "rejects: " + expected);
    };
    rejects({}, "--model requires");
    rejects({"--model", fixture.model, "--output", fixture.output}, "--prompt requires");
    rejects({"--model", fixture.model, "--prompt", "x"}, "--output requires");
    rejects({"--model"}, "missing value for --model");
    rejects(with(fixture, {"extra"}), "unknown argument 'extra'");
    rejects(with(fixture, {"--help"}), "unknown argument '--help'");
    rejects(with(fixture, {"--seed", "1", "--seed", "1"}), "repeated option '--seed'");
    rejects(with(fixture, {"--prompt", "again"}), "repeated option '--prompt'");
    for (const std::string text : {"-1", "+1", "1x", "", " 1", "4294967296"}) {
        rejects(with(fixture, {"--repetitions", text}), "requires an unsigned base-ten integer");
    }
    rejects(with(fixture, {"--repetitions", "0"}), "--repetitions must be between 1 and 1000");
    rejects(with(fixture, {"--repetitions", "1001"}), "--repetitions must be between 1 and 1000");
    rejects(with(fixture, {"--warmup", "101"}), "--warmup must be between 0 and 100");
    rejects(with(fixture, {"--context-length", "0"}), "--context-length must be between 1");
    rejects(with(fixture, {"--context-length", "32769"}), "--context-length must be between 1");
    rejects(with(fixture, {"--max-tokens", "0"}), "--max-tokens must be between 1");
    rejects(with(fixture, {"--max-tokens", "2049"}), "the context length (2048)");
    rejects(with(fixture, {"--seed", "4294967295"}), "--seed must be between 0");
    rejects(with(fixture, {"--threads", "0"}), "--threads must be between 1 and 512");
    rejects(with(fixture, {"--threads", "513"}), "--threads must be between 1 and 512");
    rejects(with(fixture, {"--backend", "rocm"}), "--backend must be cpu or cuda");
    rejects(with(fixture, {"--backend", "cpu", "--backend", "cpu"}), "repeated option '--backend'");
    rejects(with(fixture, {"--gpu-layers", "4"}), "--gpu-layers requires --backend cuda");
    rejects(with(fixture, {"--backend", "cpu", "--gpu-layers", "all"}),
            "--gpu-layers requires --backend cuda");
    for (const std::string text : {"0", "-1", "x", "4097", ""}) {
        rejects(with(fixture, {"--backend", "cuda", "--gpu-layers", text}),
                "--gpu-layers must be all or between 1 and 4096");
    }
    rejects(with(fixture, {"--backend"}), "missing value for --backend");
    if (!quantleak::backend_compiled(quantleak::Backend::cuda)) {
        rejects(with(fixture, {"--backend", "cuda"}), "-DQUANTLEAK_ENABLE_CUDA=ON");
    }

    auto arguments = with(fixture, {});
    arguments[3] = "\xff";
    rejects(arguments, "--prompt must be valid UTF-8");
    arguments = with(fixture, {});
    arguments[5] = fixture.directory.string();
    rejects(arguments, "not a directory");
    arguments[5] = (fixture.directory / "new").string() + "/";
    rejects(arguments, "not a directory");
    arguments[5] = fixture.model;
    rejects(arguments, "must not name the model file");
    fs::create_symlink(fixture.model, fixture.directory / "link");
    arguments[5] = (fixture.directory / "link").string();
    rejects(arguments, "must not name the model file");
    arguments[5] = fixture.model + "/result.json";
    rejects(arguments, "not in a writable directory");
}

void test_failures() {
    Fixture measured;
    measured.fail_at = 2;
    const Outcome result = run(measured, with(measured, {}));
    check(result.status == 1 && measured.trials.size() == 6 && measured.written.size() == 1 &&
              result.err.find("Trial 2: failed: fake failure") != std::string::npos &&
              result.out.find("4 completed, 1 failed") != std::string::npos,
          "a failed trial is reported and the result is still written");

    Fixture warmup;
    warmup.fail_at = 0;
    check(run(warmup, with(warmup, {})).status == 1 && warmup.written.size() == 1,
          "a failed warmup trial changes the exit status");

    Fixture unwritable;
    unwritable.fail_write = true;
    const Outcome unwritten = run(unwritable, with(unwritable, {}));
    check(unwritten.status == 1 && unwritten.err.find("disk full") != std::string::npos,
          "write failure");

    Fixture missing;
    fs::remove(missing.model);
    check(run(missing, with(missing, {})).status == 1 && missing.trials.empty(), "missing model");
}

} // namespace

namespace quantleak {
TrialOutcome run_isolated_trial(const GenerationOptions&) { return TrialFailure{}; }
} // namespace quantleak

int main() {
    test_success();
    test_invalid();
    test_failures();
    return finish();
}
