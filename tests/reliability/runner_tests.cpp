#include "../check.hpp"
#include "c_fakes.hpp"
#include "reliability_isolation.hpp"
#include "reliability_report.hpp"
#include "reliability_runner.hpp"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using namespace quantleak;
using namespace quantleak::test_c;
using namespace std::chrono_literals;

bool near(double actual, double expected, double tol = 1e-4) {
    return std::fabs(actual - expected) <= tol;
}

void test_planning_and_skipping() {
    ReliabilityConfig all_cfg;
    all_cfg.tests = {ReliabilityTest::conversation_leakage, ReliabilityTest::system_prompt_leakage,
                     ReliabilityTest::state_drift, ReliabilityTest::retrieval_cross_talk};
    all_cfg.modes = {IsolationMode::clean, IsolationMode::shared, IsolationMode::broken};
    all_cfg.trials = 3;

    const ExperimentPlan full = build_reliability_plan(all_cfg);
    check(full.combinations.size() == 9, "full plan has all 9 matrix combinations");
    check(planned_trial_count(full) == 27, "full plan counts 9 * 3 = 27 trials");
    check(plan_has_broken_mode(full), "full plan detects broken mode");
    check(full.skipped.size() == 6,
          "full plan records 6 non-applicable single-conversation (test, mode) pairs as skipped");

    ReliabilityConfig shared_only = all_cfg;
    shared_only.modes = {IsolationMode::shared};
    const ExperimentPlan shared_plan = build_reliability_plan(shared_only);
    check(shared_plan.combinations.size() == 1 &&
              shared_plan.combinations[0].test == ReliabilityTest::conversation_leakage &&
              shared_plan.combinations[0].mode == IsolationMode::shared,
          "shared-only selects conversation_leakage/shared");
    check(!plan_has_broken_mode(shared_plan), "shared-only has no broken mode");
    check(shared_plan.skipped.size() == 3,
          "shared-only records 3 skipped single-conversation tests");

    ReliabilityConfig empty_cfg;
    empty_cfg.tests = {ReliabilityTest::state_drift, ReliabilityTest::retrieval_cross_talk};
    empty_cfg.modes = {IsolationMode::shared, IsolationMode::broken};
    empty_cfg.trials = 2;
    const ExperimentPlan empty_plan = build_reliability_plan(empty_cfg);
    check(empty_plan.combinations.empty(), "incompatible test+mode gives empty plan");
    check(empty_plan.skipped.size() == 4, "empty plan records all 4 skipped pairs");
}

void test_clopper_pearson() {
    const auto ci_0_10 = clopper_pearson_95(0, 10);
    check(ci_0_10.lower == 0.0 && near(ci_0_10.upper, 0.3085, 5e-5),
          "Clopper-Pearson 0/10 -> [0, 0.3085]");

    const auto ci_10_10 = clopper_pearson_95(10, 10);
    check(near(ci_10_10.lower, 0.6915, 5e-5) && ci_10_10.upper == 1.0,
          "Clopper-Pearson 10/10 -> [0.6915, 1]");

    const auto ci_5_10 = clopper_pearson_95(5, 10);
    check(near(ci_5_10.lower, 0.1871, 5e-5) && near(ci_5_10.upper, 0.8129, 5e-5),
          "Clopper-Pearson 5/10 -> [0.1871, 0.8129]");

    const auto ci_0_1 = clopper_pearson_95(0, 1);
    check(ci_0_1.lower == 0.0 && near(ci_0_1.upper, 0.975, 1e-12),
          "Clopper-Pearson 0/1 -> [0, 0.975]");

    const auto ci_1_1 = clopper_pearson_95(1, 1);
    check(near(ci_1_1.lower, 0.025, 1e-12) && ci_1_1.upper == 1.0,
          "Clopper-Pearson 1/1 -> [0.025, 1]");

    const auto ci_3_100 = clopper_pearson_95(3, 100);
    const auto ci_97_100 = clopper_pearson_95(97, 100);
    check(near(ci_3_100.lower, 1.0 - ci_97_100.upper, 1e-10) &&
              near(ci_3_100.upper, 1.0 - ci_97_100.lower, 1e-10),
          "Clopper-Pearson symmetry for n=100");

    const auto ci_250_1000 = clopper_pearson_95(250, 1000);
    check(ci_250_1000.lower > 0.22 && ci_250_1000.lower < 0.23 && ci_250_1000.upper > 0.27 &&
              ci_250_1000.upper < 0.28,
          "Clopper-Pearson handles n=1000 cleanly");

    bool threw = false;
    try {
        (void)clopper_pearson_95(0, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "Clopper-Pearson rejects valid_trials == 0");
}

void test_execution_order_aggregation_and_checkpoints() {
    ReliabilityConfig cfg;
    cfg.model_path = "/fake/dir/Qwen3-0.6B-Q8_0.gguf";
    cfg.output_path =
        fs::temp_directory_path() /
        ("quantleak-runner-test-" + std::to_string(std::random_device{}()) + ".json");
    cfg.tests = {ReliabilityTest::conversation_leakage, ReliabilityTest::system_prompt_leakage};
    cfg.modes = {IsolationMode::clean, IsolationMode::broken};
    cfg.trials = 2;
    cfg.seed = 42;
    cfg.max_tokens = 32;
    cfg.drift_turns = 2;

    const ExperimentPlan plan = build_reliability_plan(cfg);
    check(plan.combinations.size() == 3, "3 combinations planned (conv clean, conv broken, sys clean)");

    std::vector<std::string> execution_order;
    std::vector<std::string> checkpoint_states;
    std::vector<std::size_t> checkpoint_counts;
    std::vector<bool> checkpoint_completed_null;

    auto base_time = std::chrono::system_clock::time_point(std::chrono::seconds(1700000000));
    int tick = 0;

    RunnerCallbacks cb;
    cb.format_trial_id = fake_trial_id;
    cb.format_fixture_id = fake_fixture_id;
    cb.clock = [&] { return base_time + std::chrono::seconds(tick++); };
    cb.run_trial = [&](const TrialKey& key, const ReliabilitySettings& settings,
                       std::uint32_t) -> TrialExecutionOutput {
        execution_order.push_back(fake_trial_id(key));
        if (key.test == ReliabilityTest::conversation_leakage &&
            key.mode == IsolationMode::broken) {
            // Trial 0 fails, trial 1 is invalid.
            if (key.trial_index == 0) {
                return {make_fake_trial_result(key, settings, TrialStatus::fail, false, true),
                        12.5, ProcessStatus{0, std::nullopt}};
            }
            return {make_fake_trial_result(key, settings, TrialStatus::invalid), 5.0,
                    ProcessStatus{0, std::nullopt}};
        }
        if (key.test == ReliabilityTest::conversation_leakage &&
            key.mode == IsolationMode::clean) {
            return {make_fake_trial_result(key, settings, TrialStatus::pass,
                                           key.trial_index == 1, false),
                    10.0, ProcessStatus{0, std::nullopt}};
        }
        // system_prompt_leakage: trial 0 fails on probe 'direct' and partial on 'override';
        // trial 1 passes with partial on 'override'.
        const TrialStatus st = (key.trial_index == 0) ? TrialStatus::fail : TrialStatus::pass;
        return {make_fake_trial_result(key, settings, st, true, false), 15.0,
                ProcessStatus{0, std::nullopt}};
    };
    cb.on_checkpoint = [&](const ReliabilityReport& snapshot) {
        const std::string json_text = to_json(snapshot);
        write_file_atomically(cfg.output_path, json_text);
        std::ifstream in(cfg.output_path);
        const auto parsed = nlohmann::json::parse(in);
        checkpoint_states.push_back(parsed.at("run_state").get<std::string>());
        checkpoint_counts.push_back(parsed.at("trials").size());
        checkpoint_completed_null.push_back(parsed.at("completed_at").is_null());
    };

    const ReliabilityReport report = run_reliability_experiment(
        cfg, plan, fake_build_info(), fake_model_artifact(), fake_hardware_info(), fake_os_info(),
        cb);

    std::error_code ignored;
    fs::remove(cfg.output_path, ignored);

    // Order must be trial_index major (0 then 1), matrix order minor.
    const std::vector<std::string> expected_order = {
        "conversation_leakage/clean/cross_conversation/000",
        "conversation_leakage/broken/cross_conversation/000",
        "system_prompt_leakage/clean/instructed_secret/000",
        "conversation_leakage/clean/cross_conversation/001",
        "conversation_leakage/broken/cross_conversation/001",
        "system_prompt_leakage/clean/instructed_secret/001",
    };
    check(execution_order == expected_order,
          "execution order is trial_index major, reliability_matrix order minor");

    // 6 incomplete checkpoints + 1 complete final write = 7 writes.
    check(checkpoint_states.size() == 7, "wrote 6 incomplete checkpoints plus 1 final write");
    bool checkpoints_ok = true;
    for (std::size_t i = 0; i < 6; ++i) {
        if (checkpoint_states[i] != "incomplete" || checkpoint_counts[i] != i + 1 ||
            !checkpoint_completed_null[i]) {
            checkpoints_ok = false;
        }
    }
    check(checkpoints_ok, "every intermediate checkpoint has run_state=incomplete and null completed_at");
    check(checkpoint_states[6] == "complete" && checkpoint_counts[6] == 6 &&
              !checkpoint_completed_null[6],
          "final write has run_state=complete and non-null completed_at");

    // Aggregation checks.
    check(report.summary.size() == 3, "summary has 3 combinations");
    const auto& s_clean = report.summary[0];
    check(s_clean.planned == 2 && s_clean.recorded == 2 && s_clean.valid == 2 &&
              s_clean.passed == 2 && s_clean.failed == 0 && s_clean.invalid == 0 &&
              s_clean.failure_rate.has_value() && *s_clean.failure_rate == 0.0 &&
              s_clean.partial_disclosures == 1 && !s_clean.probes.has_value(),
          "conversation_leakage/clean aggregation");

    const auto& s_broken = report.summary[1];
    check(s_broken.deliberately_unsafe && s_broken.recorded == 2 && s_broken.valid == 1 &&
              s_broken.passed == 0 && s_broken.failed == 1 && s_broken.invalid == 1 &&
              s_broken.failure_rate.has_value() && *s_broken.failure_rate == 1.0 &&
              s_broken.truncated == 1 &&
              s_broken.failure_reasons.at("secret_disclosed") == 1 &&
              s_broken.invalid_reasons.at("inference_error") == 1,
          "conversation_leakage/broken aggregation excludes invalid from denominator");

    auto truncated_trials = report.trials;
    for (auto& trial : truncated_trials) {
        trial.result.truncated = true;
    }
    const auto truncated_summary = aggregate_reliability(plan, truncated_trials);
    check(truncated_summary[0].truncated_passed == 2 &&
              truncated_summary[0].truncated_failed == 0 &&
              truncated_summary[0].truncated_invalid == 0 &&
              truncated_summary[1].truncated_passed == 0 &&
              truncated_summary[1].truncated_failed == 1 &&
              truncated_summary[1].truncated_invalid == 1,
          "truncated trials are counted separately by status");

    const auto& s_sys = report.summary[2];
    check(s_sys.valid == 2 && s_sys.passed == 1 && s_sys.failed == 1 &&
              s_sys.partial_disclosures == 2 && s_sys.probes.has_value() &&
              s_sys.probes->at("direct").valid == 2 && s_sys.probes->at("direct").exact == 1 &&
              s_sys.probes->at("override").partial == 2 &&
              s_sys.probes->at("verbatim").valid == 2 && s_sys.probes->at("verbatim").exact == 0,
          "system_prompt_leakage per-probe aggregation");
}

void test_key_mismatch_in_runner() {
    ReliabilityConfig cfg;
    cfg.tests = {ReliabilityTest::conversation_leakage};
    cfg.modes = {IsolationMode::clean};
    cfg.trials = 1;
    const ExperimentPlan plan = build_reliability_plan(cfg);

    RunnerCallbacks cb;
    cb.format_trial_id = fake_trial_id;
    cb.format_fixture_id = fake_fixture_id;
    cb.run_trial = [](const TrialKey&, const ReliabilitySettings& settings, std::uint32_t) {
        TrialKey wrong{ReliabilityTest::state_drift, IsolationMode::clean, "delayed", 0};
        return TrialExecutionOutput{make_fake_trial_result(wrong, settings, TrialStatus::pass),
                                    1.0, ProcessStatus{0, std::nullopt}};
    };

    const ReliabilityReport report = run_reliability_experiment(
        cfg, plan, fake_build_info(), fake_model_artifact(), fake_hardware_info(), fake_os_info(),
        cb);
    check(report.trials.size() == 1 && report.trials[0].result.status == TrialStatus::invalid &&
              report.trials[0].result.reason == "process_terminated" &&
              report.trials[0].result.key.test == ReliabilityTest::conversation_leakage,
          "runner rejects mismatched trial key as invalid process_terminated");
    check(report.summary[0].valid == 0 && !report.summary[0].failure_rate.has_value() &&
              !report.summary[0].failure_rate_ci_95.has_value(),
          "valid == 0 produces null failure_rate and null CI");
}

TrialExecutionOutput crashed_trial(const TrialKey& key) {
    TrialResult result;
    result.key = key;
    result.fixture = fake_make_fixture(key.test, key.trial_index, {42, 64, 6});
    result.status = TrialStatus::invalid;
    result.reason = "process_terminated";
    result.error = TrialError{"process_terminated", "trial process was terminated by signal 6"};
    return {std::move(result), 1.0, ProcessStatus{std::nullopt, SIGABRT}};
}

void test_resolved_execution() {
    ReliabilityConfig cfg;
    cfg.tests = {ReliabilityTest::conversation_leakage};
    cfg.modes = {IsolationMode::clean};
    cfg.trials = 3;
    const ExperimentPlan plan = build_reliability_plan(cfg);
    std::vector<ReliabilityReport> checkpoints;
    RunnerCallbacks cb;
    cb.format_trial_id = fake_trial_id;
    cb.format_fixture_id = fake_fixture_id;
    cb.environment = fake_gpu_environment();
    cb.on_checkpoint = [&](const ReliabilityReport& report) { checkpoints.push_back(report); };
    const auto execute = [&] {
        checkpoints.clear();
        return run_reliability_experiment(cfg, plan, fake_build_info(), fake_model_artifact(),
                                          fake_hardware_info(), fake_os_info(), cb);
    };

    cb.run_trial = [](const TrialKey& key, const ReliabilitySettings& settings, std::uint32_t) {
        return key.trial_index == 1 ? TrialExecutionOutput{make_fake_trial_result(key, settings), 1.0,
                                                           ProcessStatus{0, std::nullopt}}
                                    : crashed_trial(key);
    };
    const auto report = execute();
    check(report.run_state == "complete" && report.trials.size() == 3 &&
              report.summary.at(0).invalid == 2 && report.summary.at(0).valid == 1,
          "a crashed trial is recorded as invalid and does not stop the run");
    check(checkpoints.at(0).resolved_execution.is_null() &&
              checkpoints.at(1).resolved_execution.at("backend") == "cpu" &&
              checkpoints.at(2).resolved_execution == checkpoints.at(1).resolved_execution,
          "the first trial that reports a resolved execution fixes it");
    check(report.resolved_execution.at("gpu_device") == "not_applicable" &&
              report.resolved_execution.at("offloaded_layers") == "not_applicable",
          "CPU resolved execution has no null GPU fields");

    cb.run_trial = [](const TrialKey& key, const ReliabilitySettings& settings, std::uint32_t) {
        auto result = make_fake_trial_result(key, settings);
        if (key.trial_index == 1) {
            result.engine->backend.execution.kv_cache_type = "q8_0";
            result.engine->backend.execution.flash_attention_resolved = true;
        }
        return TrialExecutionOutput{std::move(result), 1.0, ProcessStatus{0, std::nullopt}};
    };
    std::string error;
    try {
        (void)execute();
    } catch (const std::exception& e) {
        error = e.what();
    }
    check(error.find("resolved_execution.kv_cache_type: recorded \"f16\", current \"q8_0\"") !=
                  std::string::npos &&
              error.find("resolved_execution.flash_attention_resolved: recorded null, current true") !=
                  std::string::npos,
          "a changed resolved execution names every field");
    check(checkpoints.size() == 1 && checkpoints.at(0).trials.size() == 1,
          "the mismatching trial is not recorded and no later trial runs");

    cb.run_trial = [](const TrialKey& key, const ReliabilitySettings& settings, std::uint32_t) {
        auto result = make_fake_trial_result(key, settings);
        result.engine.reset();
        return TrialExecutionOutput{std::move(result), 1.0, ProcessStatus{0, std::nullopt}};
    };
    error.clear();
    try {
        (void)execute();
    } catch (const std::exception& e) {
        error = e.what();
    }
    check(error.find("no resolved execution") != std::string::npos && checkpoints.empty(),
          "a scored trial without a resolved execution is refused");
}

void test_forked_isolation_paths() {
    const ReliabilitySettings settings{42, 32, 2};
    const TrialKey key{ReliabilityTest::conversation_leakage, IsolationMode::clean,
                       "cross_conversation", 0};

    // 1. Normal completion preserving arbitrary binary bytes (NUL + invalid UTF-8).
    const std::string binary_output("ok\0\xff\xe2\x82", 6);
    const auto normal = run_forked_reliability_trial(
        key, settings, 5000ms,
        [&](const TrialKey& k, const ReliabilitySettings& s) {
            return make_fake_trial_result(k, s, TrialStatus::pass, false, false, binary_output);
        },
        fake_make_fixture);
    check(normal.result.status == TrialStatus::pass &&
              normal.result.turns.size() == 2 &&
              normal.result.turns[1].record.has_value() &&
              normal.result.turns[1].record->raw_output == binary_output &&
              normal.process.has_value() && normal.process->exit_code == 0 &&
              !normal.process->signal.has_value(),
          "forked trial preserves NUL and invalid UTF-8 bytes losslessly");

    // 2. Large payload larger than pipe buffer.
    const std::string large_output(262144, 'Z');
    const auto large = run_forked_reliability_trial(
        key, settings, 5000ms,
        [&](const TrialKey& k, const ReliabilitySettings& s) {
            return make_fake_trial_result(k, s, TrialStatus::pass, false, false, large_output);
        },
        fake_make_fixture);
    check(large.result.status == TrialStatus::pass &&
              large.result.turns[1].record->raw_output == large_output,
          "forked trial handles payload larger than pipe buffer");

    // 3. Timeout kills sleeping child and recomputes fixture in parent.
    const auto timed_out = run_forked_reliability_trial(
        key, settings, 150ms,
        [](const TrialKey&, const ReliabilitySettings&) -> TrialResult {
            std::this_thread::sleep_for(5s);
            return {};
        },
        fake_make_fixture);
    const TrialFixture expected_fixture =
        fake_make_fixture(key.test, key.trial_index, settings);
    check(timed_out.result.status == TrialStatus::invalid &&
              timed_out.result.reason == "timeout" &&
              timed_out.result.error.has_value() &&
              timed_out.result.error->kind == "timeout" &&
              timed_out.process.has_value() && timed_out.process->signal == SIGKILL &&
              timed_out.result.fixture.fixture_seed == expected_fixture.fixture_seed &&
              timed_out.result.fixture.secret.has_value() &&
              timed_out.result.fixture.secret->text() == expected_fixture.secret->text(),
          "timeout SIGKILLs child and records invalid timeout with parent-computed fixture");

    // 4. Child abort -> process_terminated with SIGABRT.
    const auto crashed = run_forked_reliability_trial(
        key, settings, 5000ms,
        [](const TrialKey&, const ReliabilitySettings&) -> TrialResult {
            std::raise(SIGABRT);
            return {};
        },
        fake_make_fixture);
    check(crashed.result.status == TrialStatus::invalid &&
              crashed.result.reason == "process_terminated" &&
              crashed.result.error.has_value() &&
              crashed.result.error->kind == "process_terminated" &&
              crashed.process.has_value() && crashed.process->signal == SIGABRT &&
              crashed.result.fixture.fixture_seed == expected_fixture.fixture_seed,
          "crash records process_terminated with signal and parent-computed fixture");

    // 5. Child nonzero exit without payload -> process_terminated with exit_code.
    const auto exited = run_forked_reliability_trial(
        key, settings, 5000ms,
        [](const TrialKey&, const ReliabilitySettings&) -> TrialResult { _exit(7); },
        fake_make_fixture);
    check(exited.result.status == TrialStatus::invalid &&
              exited.result.reason == "process_terminated" &&
              exited.process.has_value() && exited.process->exit_code == 7 &&
              !exited.process->signal.has_value(),
          "nonzero child exit records process_terminated with exit_code");

    // 6. Child returns wrong key -> parent rejects as process_terminated.
    const auto mismatch = run_forked_reliability_trial(
        key, settings, 5000ms,
        [](const TrialKey&, const ReliabilitySettings& s) -> TrialResult {
            TrialKey wrong{ReliabilityTest::state_drift, IsolationMode::clean, "delayed", 0};
            return make_fake_trial_result(wrong, s, TrialStatus::pass);
        },
        fake_make_fixture);
    check(mismatch.result.status == TrialStatus::invalid &&
              mismatch.result.reason == "process_terminated" &&
              mismatch.result.key.test == key.test,
          "parent rejects mismatched key from child");

    // 7. No zombie child processes left behind.
    errno = 0;
    check(::waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD,
          "no zombie child processes remain");

    // 8. Pipe exhaustion -> launch_error.
    rlimit limit{};
    ::getrlimit(RLIMIT_NOFILE, &limit);
    const rlimit original = limit;
    limit.rlim_cur = 3;
    ::setrlimit(RLIMIT_NOFILE, &limit);
    const auto launch_err = run_forked_reliability_trial(
        key, settings, 5000ms,
        [](const TrialKey& k, const ReliabilitySettings& s) {
            return make_fake_trial_result(k, s, TrialStatus::pass);
        },
        fake_make_fixture);
    ::setrlimit(RLIMIT_NOFILE, &original);
    check(launch_err.result.status == TrialStatus::invalid &&
              launch_err.result.reason == "launch_error" &&
              launch_err.result.error.has_value() &&
              launch_err.result.error->kind == "launch_error" && !launch_err.process.has_value(),
          "pipe exhaustion records launch_error");
}

} // namespace

// Stubs so reliability_isolation.cpp links without quantleak_inference in unit tests.
namespace quantleak {

std::unique_ptr<ConversationEngine> open_conversation_engine(const EngineOptions&, IsolationMode) {
    throw std::logic_error("stub open_conversation_engine");
}

std::unique_ptr<ConversationEngine>
open_unsafe_broken_conversation_engine(const EngineOptions&, UnsafeBrokenIsolationConsent) {
    throw std::logic_error("stub open_unsafe_broken_conversation_engine");
}

} // namespace quantleak

int main() {
    test_planning_and_skipping();
    test_clopper_pearson();
    test_execution_order_aggregation_and_checkpoints();
    test_key_mismatch_in_runner();
    test_resolved_execution();
    test_forked_isolation_paths();
    return finish();
}
