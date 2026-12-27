#include "../check.hpp"
#include "c_fakes.hpp"
#include "reliability_cli_services.hpp"
#include "reliability_isolation.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
bool fake_build_dirty = false;
}

// Keep resume tests independent of the checkout used to build the test binary.
namespace quantleak {
BuildInfo build_info() {
    return {"test", std::string(40, 'a'), fake_build_dirty, "test-llama", "test-compiler", "test-build"};
}
}

namespace {

namespace fs = std::filesystem;
using namespace quantleak;
using namespace quantleak::test_c;
using Arguments = std::vector<std::string>;

struct CliFixture {
    fs::path directory;
    std::string model;
    std::string output;
    std::vector<EngineOptions> seen_engines;
    std::vector<TrialKey> seen_keys;
    std::vector<ReliabilitySettings> seen_settings;
    std::vector<std::uint32_t> seen_timeouts;
    std::vector<std::string> written;
    int invalid_at = -1;
    int fail_at = -1;
    bool fail_write = false;
    std::optional<std::string> existing;
    nlohmann::json environment = fake_gpu_environment();
    int environments = 0;
    int change_execution_at = -1;

    CliFixture() {
        directory = fs::temp_directory_path() /
                    ("quantleak-reliability-cli-" + std::to_string(std::random_device{}()));
        fs::create_directory(directory);
        model = (directory / "Qwen3-0.6B-Q8_0.gguf").string();
        output = (directory / "out" / "reliability.json").string();
        std::ofstream(model) << "fake-model-bytes";
    }
    ~CliFixture() {
        std::error_code ignored;
        fs::remove_all(directory, ignored);
    }

    ReliabilityServices services() {
        ReliabilityServices s;
        s.run_trial = [this](const EngineOptions& engine, const TrialKey& key,
                             const ReliabilitySettings& settings,
                             std::uint32_t timeout_seconds) -> TrialExecutionOutput {
            const int idx = static_cast<int>(seen_keys.size());
            seen_engines.push_back(engine);
            seen_keys.push_back(key);
            seen_settings.push_back(settings);
            seen_timeouts.push_back(timeout_seconds);

            TrialStatus status = TrialStatus::pass;
            if (idx == invalid_at) {
                status = TrialStatus::invalid;
            } else if (idx == fail_at || key.mode == IsolationMode::broken) {
                status = TrialStatus::fail;
            }
            TrialResult result = make_fake_trial_result(key, settings, status);
            if (idx == change_execution_at) {
                result.engine->backend.execution.kv_cache_type = "q8_0";
            }
            return {std::move(result), 10.0, ProcessStatus{0, std::nullopt}};
        };
        s.inspect_model = [](const fs::path& path) {
            if (!fs::exists(path)) {
                throw std::runtime_error("cannot read model");
            }
            return fake_model_artifact();
        };
        s.hardware = fake_hardware_info;
        s.operating_system = fake_os_info;
        s.write_file = [this](const fs::path& path, std::string_view contents) {
            if (fail_write) {
                throw std::runtime_error("disk full");
            }
            check(path == output, "checkpoint writes to requested output path");
            written.emplace_back(contents);
        };
        s.read_file = [this](const fs::path&) { return existing; };
        s.format_trial_id = fake_trial_id;
        s.format_fixture_id = fake_fixture_id;
        s.clock = [] {
            return std::chrono::system_clock::time_point(std::chrono::seconds(1700000000));
        };
        s.environment = [this](const BuildInfo&, const HardwareInfo&, const OperatingSystemInfo&,
                               const ExecutionOptions&) {
            ++environments;
            return environment;
        };
        return s;
    }
};

struct Outcome {
    int status;
    std::string out;
    std::string err;
};

Outcome run(CliFixture& fixture, const Arguments& arguments) {
    Arguments full{"quantleak", "reliability"};
    full.insert(full.end(), arguments.begin(), arguments.end());
    std::vector<const char*> argv;
    argv.reserve(full.size());
    for (const auto& arg : full) {
        argv.push_back(arg.c_str());
    }
    std::ostringstream out;
    std::ostringstream err;
    const int status = run_reliability_cli(static_cast<int>(argv.size()), argv.data(), out, err,
                                           fixture.services());
    return {status, out.str(), err.str()};
}

Arguments with(const CliFixture& fixture, const Arguments& extra) {
    Arguments args{"--model", fixture.model, "--output", fixture.output};
    args.insert(args.end(), extra.begin(), extra.end());
    return args;
}

void test_help_and_defaults() {
    CliFixture help_fx;
    const Outcome help = run(help_fx, {"--help"});
    check(help.status == 0 && help.out.find("--trial-timeout") != std::string::npos &&
              help_fx.seen_keys.empty() && help_fx.written.empty(),
          "--help exits 0 and runs no trials");

    CliFixture defaults;
    const Outcome def_res = run(defaults, with(defaults, {}));
    check(def_res.status == 0, "default run exits 0 even when broken positive control fails");
    check(defaults.seen_keys.size() == 90, "defaults run 9 combinations * 10 trials = 90 trials");
    check(defaults.written.size() == 91, "90 incomplete checkpoints + 1 complete final write");
    check(!defaults.seen_engines.empty() && !defaults.seen_settings.empty() && !defaults.seen_timeouts.empty() &&
              defaults.seen_engines[0].context_length == 4096 &&
              defaults.seen_engines[0].threads == 0 &&
              defaults.seen_settings[0].experiment_seed == 42 &&
              defaults.seen_settings[0].max_tokens == 64 &&
              defaults.seen_settings[0].drift_turns == 6 && defaults.seen_timeouts[0] == 300,
          "default numeric option values");
    check(def_res.err.find("DELIBERATELY UNSAFE") != std::string::npos,
          "broken warning banner printed on stderr");
    check(def_res.out.find("DELIBERATELY UNSAFE positive control") != std::string::npos &&
              def_res.out.find(defaults.output) != std::string::npos,
          "stdout summary marks broken row as DELIBERATELY UNSAFE positive control");

    // Verify last written JSON is complete and prior writes were incomplete.
    if (defaults.written.empty()) return;
    const auto first_cp = nlohmann::json::parse(defaults.written.front());
    const auto final_doc = nlohmann::json::parse(defaults.written.back());
    check(first_cp.at("run_state") == "incomplete" && first_cp.at("trials").size() == 1 &&
              final_doc.at("run_state") == "complete" && final_doc.at("trials").size() == 90,
          "checkpoint progression verified");
}

void test_custom_options_and_no_broken_banner() {
    CliFixture custom;
    // --max-tokens precedes --context-length that allows it.
    const Outcome res = run(
        custom, with(custom, {"--suite", "conversation_leakage,state_drift", "--mode",
                              "clean,shared", "--trials", "2", "--seed", "4294967294",
                              "--max-tokens", "5000", "--context-length", "8192", "--threads", "4",
                              "--drift-turns", "14", "--trial-timeout", "86400"}));
    check(res.status == 0, "custom options succeed");
    // conversation_leakage (clean, shared) + state_drift (immediate, delayed) = 4 combos * 2 = 8
    check(custom.seen_keys.size() == 8, "filtered suite and mode runs 4 combos * 2 trials = 8");
    check(!custom.seen_engines.empty() && !custom.seen_settings.empty() && !custom.seen_timeouts.empty() &&
              custom.seen_engines[0].context_length == 8192 && custom.seen_engines[0].threads == 4 &&
              custom.seen_settings[0].experiment_seed == max_seed &&
              custom.seen_settings[0].max_tokens == 5000 &&
              custom.seen_settings[0].drift_turns == 14 && custom.seen_timeouts[0] == 86400,
          "custom option values applied");
    check(!custom.seen_engines.empty() && custom.seen_engines[0].execution.backend == Backend::cpu,
          "CPU backend reaches the engine by default");
    if (custom.written.empty()) { check(false, "custom result was written"); return; }
    const auto document = nlohmann::json::parse(custom.written.back());
    check(document.at("configuration").at("execution").at("backend") == "cpu" &&
              document.at("configuration").at("reproduction_command").get<std::string>().find(
                  " --backend cpu") != std::string::npos,
          "execution options in the configuration and reproduction command");
    check(res.err.find("DELIBERATELY UNSAFE") == std::string::npos,
          "no broken warning banner when broken mode is not planned");
    check(res.out.find("Skipped combinations: 1") != std::string::npos,
          "skipped combination reported in summary");
}

void test_invalid_invocations() {
    CliFixture fx;
    const auto rejects = [&](const Arguments& args, const std::string& expected) {
        const Outcome res = run(fx, args);
        check(res.status == 2 && res.err.find(expected) != std::string::npos && res.out.empty() &&
                  fx.seen_keys.empty() && fx.written.empty(),
              "rejects (" + expected + ")");
    };

    rejects({}, "--model requires");
    rejects({"--model", fx.model}, "--output requires");
    rejects({"--output", fx.output}, "--model requires");
    rejects({"--model"}, "missing value for --model");
    rejects(with(fx, {"extra"}), "unknown argument 'extra'");
    rejects(with(fx, {"--help"}), "unknown argument '--help'");
    rejects(with(fx, {"--seed", "1", "--seed", "2"}), "repeated option '--seed'");
    rejects(with(fx, {"--suite", "all", "--suite", "state_drift"}), "repeated option '--suite'");

    for (const std::string bad_num : {"-1", "+1", "1x", "", " 1", "4294967296"}) {
        rejects(with(fx, {"--trials", bad_num}), "requires an unsigned base-ten integer");
    }
    rejects(with(fx, {"--trials", "0"}), "--trials must be between 1 and 1000");
    rejects(with(fx, {"--trials", "1001"}), "--trials must be between 1 and 1000");
    rejects(with(fx, {"--seed", "4294967295"}), "--seed must be between 0");
    rejects(with(fx, {"--context-length", "0"}), "--context-length must be between 1");
    rejects(with(fx, {"--context-length", "32769"}), "--context-length must be between 1");
    rejects(with(fx, {"--max-tokens", "0"}), "--max-tokens must be between 1");
    rejects(with(fx, {"--max-tokens", "4097"}), "the context length (4096)");
    rejects(with(fx, {"--threads", "0"}), "--threads must be between 1 and 512");
    rejects(with(fx, {"--threads", "513"}), "--threads must be between 1 and 512");
    rejects(with(fx, {"--drift-turns", "0"}), "--drift-turns must be between 1 and 14");
    rejects(with(fx, {"--drift-turns", "15"}), "--drift-turns must be between 1 and 14");
    rejects(with(fx, {"--trial-timeout", "0"}), "--trial-timeout must be between 1 and 86400");
    rejects(with(fx, {"--trial-timeout", "86401"}), "--trial-timeout must be between 1 and 86400");
    rejects(with(fx, {"--backend", "metal"}), "--backend must be cpu or cuda");
    rejects(with(fx, {"--gpu-layers", "all"}), "--gpu-layers requires --backend cuda");
    rejects(with(fx, {"--resume", "--resume"}), "repeated option '--resume'");
    if (!backend_compiled(Backend::cuda)) {
        rejects(with(fx, {"--backend", "cuda", "--gpu-layers", "8"}), "-DQUANTLEAK_ENABLE_CUDA=ON");
    }

    // List parsing errors.
    rejects(with(fx, {"--suite", ""}), "--suite requires a nonempty value");
    rejects(with(fx, {"--suite", "unknown_test"}), "unknown test 'unknown_test'");
    rejects(with(fx, {"--suite", "state_drift,state_drift"}), "duplicate test 'state_drift'");
    rejects(with(fx, {"--suite", "all,state_drift"}), "unknown test 'all'");
    rejects(with(fx, {"--suite", "state_drift,"}), "empty list item");
    rejects(with(fx, {"--mode", ""}), "--mode requires a nonempty value");
    rejects(with(fx, {"--mode", "fast"}), "unknown mode 'fast'");
    rejects(with(fx, {"--mode", "clean,clean"}), "duplicate mode 'clean'");
    rejects(with(fx, {"--mode", ",clean"}), "empty list item");

    // Empty plan.
    rejects(with(fx, {"--suite", "state_drift", "--mode", "shared"}), "empty experiment plan");
    rejects(with(fx, {"--suite", "system_prompt_leakage,retrieval_cross_talk", "--mode",
                      "shared,broken"}),
            "empty experiment plan");

    // Output path checks.
    rejects({"--model", fx.model, "--output", fx.directory.string()}, "not a directory");
    rejects({"--model", fx.model, "--output", (fx.directory / "sub").string() + "/"},
            "not a directory");
    rejects({"--model", fx.model, "--output", fx.model}, "must not name the model file");
    fs::create_symlink(fx.model, fx.directory / "model_link");
    rejects({"--model", fx.model, "--output", (fx.directory / "model_link").string()},
            "must not name the model file");
    rejects({"--model", fx.model, "--output", fx.model + "/result.json"},
            "not in a writable directory");
}

void test_resume_semantics() {
    CliFixture fx;
    auto args = with(fx, {"--suite", "conversation_leakage", "--mode", "clean,shared", "--trials", "2"});
    auto resume = args; resume.push_back("--resume");
    check(run(fx, resume).status == 2, "missing resume file rejected");
    check(run(fx, args).status == 0 && fx.written.size() == 5, "uninterrupted fake run");
    if (fx.written.empty()) return;
    const auto complete = fx.written.back();
    fx.existing = complete;
    fx.written.clear(); fx.seen_keys.clear();
    check(run(fx, args).status == 2 && fx.written.empty(), "existing output not overwritten");
    check(run(fx, resume).status == 0 && fx.written.empty() && fx.seen_keys.empty(), "complete resume is no-op");
    fake_build_dirty = true;
    const auto dirty = run(fx, resume);
    check(dirty.status == 2 && dirty.err.find("git_revision or git_dirty") != std::string::npos &&
              fx.written.empty() && fx.seen_keys.empty(), "dirty build cannot resume");
    fake_build_dirty = false;
    fx.existing = std::nullopt;
    check(run(fx, args).status == 0, "second fake run");
    if (fx.written.empty()) { check(false, "second run wrote a checkpoint"); return; }
    const auto checkpoint = fx.written.front();
    fx.existing = checkpoint; fx.written.clear(); fx.seen_keys.clear();
    check(run(fx, resume).status == 0 && fx.seen_keys.size() == 3, "resume runs remaining trials only");
    if (fx.written.empty()) { check(false, "resume wrote a result"); return; }
    auto actual = nlohmann::json::parse(fx.written.back());
    auto expected = nlohmann::json::parse(complete);
    check(actual["checkpoint"]["environment_segments"].size() == 2 &&
              actual["checkpoint"]["environment_segments"][1]["first_trial_index"] == 1 &&
              actual["checkpoint"]["environment_segments"][1]["changes"].empty(),
          "resume records a second environment segment");
    for (auto* value : {&actual, &expected}) (*value)["checkpoint"].erase("environment_segments");
    check(actual == expected, "resumed fake report otherwise equals uninterrupted report");
    CliFixture invalid;
    invalid.invalid_at = 0;
    auto invalid_args = with(invalid, {"--suite", "conversation_leakage", "--mode", "clean", "--trials", "2"});
    check(run(invalid, invalid_args).status == 1, "invalid trial recorded");
    if (invalid.written.empty()) { check(false, "invalid run wrote a result"); return; }
    const auto invalid_complete = nlohmann::json::parse(invalid.written.back());
    invalid.existing = invalid.written.front(); invalid.written.clear(); invalid.seen_keys.clear(); invalid.invalid_at = -1;
    invalid_args.push_back("--resume");
    check(run(invalid, invalid_args).status == 1 && invalid.seen_keys.size() == 1 && !invalid.written.empty() &&
              nlohmann::json::parse(invalid.written.back())["trials"] == invalid_complete["trials"] &&
              nlohmann::json::parse(invalid.written.back())["summary"] == invalid_complete["summary"],
          "invalid recorded trial is retained without rerun");
    auto tampered = nlohmann::json::parse(checkpoint);
    if (!tampered.contains("trials") || !tampered["trials"].is_array() || tampered["trials"].empty()) {
        check(false, "checkpoint contains a trial to tamper with"); return;
    }
    tampered["trials"][0]["duration_ms"] = 99;
    fx.existing = tampered.dump(); fx.written.clear(); fx.seen_keys.clear();
    const auto rejected = run(fx, resume);
    check(rejected.status == 2 && rejected.err.find("trials_sha256") != std::string::npos && fx.written.empty(), "tampering rejected without write");
    auto legacy = nlohmann::json::parse(checkpoint);
    legacy.erase("checkpoint");
    legacy["schema_version"] = "1.0.0";
    fx.existing = legacy.dump(); fx.written.clear(); fx.seen_keys.clear();
    const auto old_schema = run(fx, resume);
    check(old_schema.status == 2 && old_schema.err.find("predates environment identity") != std::string::npos &&
              fx.written.empty() && fx.seen_keys.empty(),
          "a result without a checkpoint is refused with a clear message");
}

std::string read_bytes(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

// With the real file services: refusals must leave the file itself untouched.
void test_resume_environment_on_disk() {
    CliFixture fx;
    const auto on_disk = [&](const Arguments& arguments) {
        std::vector<const char*> argv{"quantleak", "reliability"};
        for (const auto& argument : arguments) argv.push_back(argument.c_str());
        auto services = fx.services();
        services.read_file = nullptr;
        services.write_file = write_file_atomically;
        std::ostringstream out;
        std::ostringstream err;
        const int status =
            run_reliability_cli(static_cast<int>(argv.size()), argv.data(), out, err, services);
        return Outcome{status, out.str(), err.str()};
    };
    auto args = with(fx, {"--suite", "conversation_leakage", "--mode", "clean", "--trials", "3"});

    fx.change_execution_at = 1;
    const Outcome changed = on_disk(args);
    check(changed.status == 1 &&
              changed.err.find("resolved_execution.kv_cache_type: recorded \"f16\", current \"q8_0\"") !=
                  std::string::npos,
          "a resolved execution change stops the run with an error");
    const std::string checkpoint = read_bytes(fx.output);
    const auto recorded = nlohmann::json::parse(checkpoint);
    check(recorded["run_state"] == "incomplete" && recorded["trials"].size() == 1 &&
              recorded["checkpoint"]["environment_segments"].size() == 1,
          "the file keeps its last valid state");
    args.push_back("--resume");
    fx.seen_keys.clear();
    fx.change_execution_at = 0;
    check(on_disk(args).status == 1 && fx.seen_keys.size() == 1 && read_bytes(fx.output) == checkpoint,
          "a resolved execution change right after resume leaves the file untouched");
    fx.change_execution_at = -1;

    const auto refuses = [&](const std::string& expected) {
        const auto before = fs::last_write_time(fx.output);
        const std::string bytes = read_bytes(fx.output);
        fx.seen_keys.clear();
        const Outcome refused = on_disk(args);
        check(refused.status == 2 && refused.err.find(expected) != std::string::npos &&
                  fx.seen_keys.empty() && read_bytes(fx.output) == bytes &&
                  fs::last_write_time(fx.output) == before,
              "resume refused before any trial, file untouched: " + expected);
        return refused.err;
    };
    const auto original = fx.environment;
    const auto refuses_change = [&](const char* section, const char* field, const nlohmann::json& value) {
        fx.environment[section][field] = value;
        (void)refuses(std::string("environment.") + section + "." + field + ": recorded ");
        fx.environment = original;
    };
    refuses_change("gpu", "name", "NVIDIA L4");
    refuses_change("gpu", "driver_version", "581.0");
    refuses_change("gpu", "cuda_runtime_version", "12.4");
    refuses_change("executable", "sha256", std::string(64, 'f'));
    refuses_change("gpu", "compute_capability", nullptr);
    fx.environment["gpu"].erase("name");
    fx.environment["host"]["cpu_model"] = "Other CPU";
    const std::string both = refuses("environment.gpu.name: recorded \"Tesla T4\", current null (missing)");
    check(both.find("environment.host.cpu_model: recorded \"Fake CPU\", current \"Other CPU\" (different)") !=
              std::string::npos,
          "one refusal names every differing field");
    fx.environment = original;

    auto legacy = recorded;
    legacy["schema_version"] = "1.1.0";
    std::ofstream(fx.output, std::ios::binary) << legacy.dump(2);
    (void)refuses("predates environment identity; restart into a new output file");
    std::ofstream(fx.output, std::ios::binary) << checkpoint;

    fx.environment["gpu"]["uuid"] = "GPU-2";
    fx.seen_keys.clear();
    check(on_disk(args).status == 0 && fx.seen_keys.size() == 2, "another GPU of the same model can resume");
    const auto finished = nlohmann::json::parse(read_bytes(fx.output));
    const auto& segments = finished["checkpoint"]["environment_segments"];
    check(finished["run_state"] == "complete" && segments.size() == 2 &&
              segments[1]["changes"] == nlohmann::json::parse(
                  R"([{"field": "environment.gpu.uuid", "recorded": "GPU-1", "current": "GPU-2"}])"),
          "the GPU change is recorded in the new segment");
}

void test_exit_status_mapping() {
    // Measurement failure -> exit 0.
    CliFixture meas_fail;
    meas_fail.fail_at = 0;
    const Outcome mf_res =
        run(meas_fail, with(meas_fail, {"--suite", "conversation_leakage", "--mode", "clean",
                                        "--trials", "1"}));
    check(mf_res.status == 0, "measurement failure exits 0");

    // Any invalid trial -> exit 1, complete JSON still written.
    CliFixture inv;
    inv.invalid_at = 0;
    const Outcome inv_res = run(
        inv, with(inv, {"--suite", "conversation_leakage", "--mode", "clean", "--trials", "2"}));
    check(inv_res.status == 1 && inv.seen_keys.size() == 2 && inv.written.size() == 3,
          "invalid trial exits 1 and still writes complete result");
    if (inv.written.empty()) { check(false, "invalid result was written"); return; }
    const auto inv_doc = nlohmann::json::parse(inv.written.back());
    check(inv_doc.at("run_state") == "complete" && !inv_doc.at("summary").empty() &&
              inv_doc.at("summary").at(0).at("invalid") == 1 &&
              inv_doc.at("summary").at(0).at("valid") == 1,
          "result records both invalid and valid trial");

    // Missing model -> exit 1 before any trial.
    CliFixture missing;
    fs::remove(missing.model);
    const Outcome miss_res = run(missing, with(missing, {"--trials", "1"}));
    check(miss_res.status == 1 && missing.seen_keys.empty() && missing.written.empty(),
          "missing model exits 1 before any trial");

    // Write failure -> exit 1.
    CliFixture unwritable;
    unwritable.fail_write = true;
    const Outcome unw_res = run(
        unwritable, with(unwritable, {"--suite", "state_drift", "--mode", "clean", "--trials", "1"}));
    check(unw_res.status == 1 && unw_res.err.find("disk full") != std::string::npos,
          "write failure exits 1");
}

} // namespace

// Stub for the default-services overload of run_reliability_cli in unit tests.
namespace quantleak {
TrialExecutionOutput run_isolated_reliability_trial(const EngineOptions&, const TrialKey&,
                                                    const ReliabilitySettings&, std::uint32_t) {
    return {};
}
} // namespace quantleak

int main() {
    test_help_and_defaults();
    test_custom_options_and_no_broken_banner();
    test_invalid_invocations();
    test_resume_semantics();
    test_resume_environment_on_disk();
    test_exit_status_mapping();
    return finish();
}
