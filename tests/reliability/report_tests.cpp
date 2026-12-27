#include "../check.hpp"
#include "c_fakes.hpp"
#include "reliability_report.hpp"
#include "reliability_checkpoint.hpp"
#include "reliability_runner.hpp"
#include "execution_json.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace quantleak;
using namespace quantleak::test_c;

ReliabilityReport make_sample_report(bool complete, bool include_engine,
                                     std::optional<std::string> raw_output_override = {}) {
    ReliabilityConfig cfg;
    cfg.model_path = "/home/secretuser/private/models/Qwen3-0.6B-Q8_0.gguf";
    cfg.output_path = "/var/tmp/secretuser/run/output.json";
    cfg.tests = {ReliabilityTest::conversation_leakage, ReliabilityTest::retrieval_cross_talk};
    cfg.modes = {IsolationMode::clean, IsolationMode::broken};
    cfg.trials = 1;
    cfg.seed = 42;
    cfg.context_length = 4096;
    cfg.max_tokens = 64;
    cfg.threads = 0; // default -> null in JSON
    cfg.drift_turns = 6;
    cfg.trial_timeout_seconds = 300;

    const ExperimentPlan plan = build_reliability_plan(cfg);
    const ReliabilitySettings settings{cfg.seed, cfg.max_tokens, cfg.drift_turns};

    ReliabilityReport report;
    report.run_state = complete ? "complete" : "incomplete";
    report.build = fake_build_info();
    report.started_at = std::chrono::system_clock::time_point(std::chrono::seconds(1700000000));
    report.updated_at = report.started_at + std::chrono::seconds(5);
    if (complete) {
        report.completed_at = report.updated_at;
    }
    report.model = fake_model_artifact();
    report.hardware = fake_hardware_info();
    report.operating_system = fake_os_info();
    report.environment = fake_gpu_environment();
    report.environment_segments = nlohmann::json::array(
        {{{"started_at", "2023-11-14T22:13:20.000Z"}, {"environment", report.environment},
          {"first_trial_index", 0}, {"changes", nlohmann::json::array()}}});
    report.config = cfg;
    report.plan = plan;

    const std::size_t count = complete ? plan.combinations.size() : 1;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& combo = plan.combinations[i];
        TrialKey key{combo.test, combo.mode, combo.condition, 0};
        TrialResult tr = make_fake_trial_result(
            key, settings,
            include_engine ? ((combo.mode == IsolationMode::broken) ? TrialStatus::fail
                                                                    : TrialStatus::pass)
                           : TrialStatus::invalid,
            false, combo.mode == IsolationMode::broken,
            (i == 0) ? raw_output_override : std::nullopt);
        if (!include_engine) {
            tr.engine.reset();
            tr.turns.clear();
            tr.scores.clear();
            tr.supplied_document_ids.clear();
        }
        if (i == 0) {
            // Exercise leading-zero 16-hex-digit formatting.
            tr.fixture.fixture_seed = 0x0000000000000007ULL;
        }
        RecordedTrial rec;
        rec.trial_id = fake_trial_id(key);
        rec.fixture_id = fake_fixture_id(key.test, key.trial_index);
        rec.role = combo.role;
        rec.result = std::move(tr);
        rec.duration_ms = 42.25;
        rec.process = include_engine ? std::optional<ProcessStatus>(ProcessStatus{0, std::nullopt})
                                     : std::nullopt;
        report.trials.push_back(std::move(rec));
    }

    report.summary = aggregate_reliability(plan, report.trials);
    if (include_engine && !report.trials.empty()) {
        report.resolved_execution =
            resolved_execution_json(report.trials.front().result.engine->backend.execution);
    }
    return report;
}

void test_checkpoint_identity_and_rejection() {
    auto report = make_sample_report(true, true);
    auto id = [](const ReliabilityReport& r) { return checkpoint_sha256(checkpoint_identity(r).dump()); };
    const auto original = id(report);
    auto different = report; different.config.output_path = "elsewhere"; different.config.resume = true;
    check(id(different) == original, "output and resume excluded from identity");
    auto changes = [&](auto change) { auto copy = report; change(copy); check(id(copy) != original, "identity field changes hash"); };
    changes([](auto& r) { r.model.sha256 = "changed"; });
    changes([](auto& r) { r.build.git_revision = std::string(40, '3'); });
    changes([](auto& r) { r.build.git_dirty = true; });
    changes([](auto& r) { r.build.llama_revision = "changed"; });
    changes([](auto& r) { r.build.build_type = "Debug"; });
    changes([](auto& r) { r.config.tests.pop_back(); });
    changes([](auto& r) { r.config.modes.pop_back(); });
    changes([](auto& r) { ++r.config.trials; });
    changes([](auto& r) { ++r.config.seed; });
    changes([](auto& r) { ++r.config.context_length; });
    changes([](auto& r) { ++r.config.max_tokens; });
    changes([](auto& r) { ++r.config.threads; });
    changes([](auto& r) { ++r.config.drift_turns; });
    changes([](auto& r) { ++r.config.trial_timeout_seconds; });
    changes([](auto& r) { r.config.execution.flash_attention = FlashAttention::enabled; });
    auto doc = nlohmann::json::parse(to_json(report));
    auto reject = [&](const nlohmann::json& value, std::string_view message) {
        try { (void)parse_checkpoint(value.dump(), report, fake_trial_id); check(false, "invalid checkpoint rejected"); }
        catch (const std::exception& e) { check(std::string(e.what()).find(message) != std::string::npos, "error identifies field"); }
    };
    auto tampered = doc; tampered["trials"][0]["duration_ms"] = 123;
    reject(tampered, "trials_sha256");
    auto refresh = [](auto& value) {
        value["checkpoint"]["trials_sha256"] = checkpoint_sha256(value["trials"].dump());
        value["checkpoint"]["completed_trial_ids"] = nlohmann::json::array();
        for (const auto& t : value["trials"]) value["checkpoint"]["completed_trial_ids"].push_back(t["trial_id"]);
    };
    auto duplicate = doc; duplicate["trials"][1]["trial_id"] = duplicate["trials"][0]["trial_id"]; refresh(duplicate); reject(duplicate, "duplicate");
    auto prefix = doc; std::swap(prefix["trials"][0], prefix["trials"][1]); refresh(prefix); reject(prefix, "prefix");
}

std::string refusal(const std::string& text, const ReliabilityReport& expected) {
    try {
        (void)parse_checkpoint(text, expected, fake_trial_id);
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

bool contains(const std::string& text, std::string_view part) {
    return text.find(part) != std::string::npos;
}

ReliabilityReport make_cuda_report() {
    auto report = make_sample_report(false, true);
    report.config.execution.backend = Backend::cuda;
    auto& engine = *report.trials.front().result.engine;
    engine.backend.name = "cuda";
    ExecutionReport& execution = engine.backend.execution;
    execution.requested = report.config.execution;
    execution.backend = "cuda";
    execution.cuda_compiled = true;
    execution.offloadable_layers = 37;
    execution.offloaded_layers = 37;
    execution.gpu_device = "CUDA0";
    execution.kv_cache_offloaded = true;
    execution.flash_attention_resolved = true;
    report.resolved_execution = resolved_execution_json(execution);
    return report;
}

void test_environment_refusal() {
    const auto report = make_cuda_report();
    const auto text = to_json(report);
    check(refusal(text, report).empty(), "an unchanged CUDA environment can resume");

    struct Change {
        const char* section;
        const char* field;
        nlohmann::json value;
        const char* expected;
    };
    const std::string other_hash(64, 'f');
    for (const Change& change : std::vector<Change>{
             {"gpu", "name", "NVIDIA L4", "environment.gpu.name: recorded \"Tesla T4\", current \"NVIDIA L4\" (different)"},
             {"gpu", "driver_version", "581.0", "environment.gpu.driver_version: recorded \"580.82.07\", current \"581.0\" (different)"},
             {"gpu", "cuda_runtime_version", "12.4", "environment.gpu.cuda_runtime_version: recorded \"13.0\", current \"12.4\" (different)"},
             {"gpu", "driver_version", nullptr, "environment.gpu.driver_version: recorded \"580.82.07\", current null (missing)"},
             {"gpu", "status", "unavailable", "environment.gpu.status: recorded \"available\", current \"unavailable\" (unavailable)"},
             {"executable", "sha256", other_hash, "environment.executable.sha256: recorded \"eeee"},
             {"executable", "status", "unavailable", "environment.executable.status: recorded \"available\", current \"unavailable\" (unavailable)"},
             {"host", "cpu_model", "Other CPU", "environment.host.cpu_model: recorded \"Fake CPU\", current \"Other CPU\" (different)"}}) {
        auto current = report;
        current.environment[change.section][change.field] = change.value;
        check(contains(refusal(text, current), change.expected), change.expected);
    }

    auto missing_both = report;
    missing_both.environment["gpu"]["driver_version"] = nullptr;
    missing_both.environment_segments.back()["environment"] = missing_both.environment;
    check(contains(refusal(to_json(missing_both), missing_both),
                   "environment.gpu.driver_version: recorded null, current null (missing)"),
          "metadata missing on both sides is refused");
    auto unavailable_both = report;
    unavailable_both.environment["gpu"]["status"] = "not_applicable";
    check(contains(refusal(to_json(unavailable_both), unavailable_both), "environment.gpu.status"),
          "a CUDA run without an available GPU is never resumable");
    auto absent = nlohmann::json::parse(text);
    absent["checkpoint"]["identity"]["environment"].erase("gpu");
    check(contains(refusal(absent.dump(), report), "environment.gpu: recorded null"),
          "an absent recorded section is refused");

    auto many = report;
    many.environment["gpu"]["name"] = "NVIDIA L4";
    many.environment["executable"]["sha256"] = other_hash;
    many.config.execution.gpu_layers = 20;
    many.config.max_tokens = 32;
    many.model.sha256 = std::string(64, 'b');
    const std::string all = refusal(text, many);
    std::cout << "resume diagnostic: " << all << '\n';
    check(contains(all, "environment.gpu.name") && contains(all, "environment.executable.sha256") &&
              contains(all, "identity.configuration.execution.gpu_layers: recorded \"all\", current 20 (different)") &&
              contains(all, "identity.configuration.max_tokens: recorded 64, current 32 (different)") &&
              contains(all, "identity.model_sha256"),
          "environment, requested execution and identity differences are all named");

    for (const auto& [field, value] : std::vector<std::pair<const char*, nlohmann::json>>{
             {"uuid", "GPU-2"}, {"pci_bus_id", "00000000:00:05.0"}, {"nvml_index", 1}}) {
        auto current = report;
        current.environment["gpu"][field] = value;
        check(refusal(text, current).empty(), std::string("resume allows a changed gpu.") + field);
    }
}

void test_legacy_and_malformed_results_refused() {
    const auto report = make_sample_report(false, true);
    const auto doc = nlohmann::json::parse(to_json(report));
    const std::string predates = "predates environment identity; restart into a new output file";
    auto legacy = doc;
    legacy["schema_version"] = "1.1.0";
    check(contains(refusal(legacy.dump(), report), predates), "schema 1.1.0 is refused");
    for (const nlohmann::json& value : {nlohmann::json(nullptr), nlohmann::json::object()}) {
        auto lacking = doc;
        lacking["checkpoint"]["identity"]["environment"] = value;
        check(contains(refusal(lacking.dump(), report), predates), "an empty environment identity is refused");
    }
    auto lacking = doc;
    lacking["checkpoint"]["identity"].erase("environment");
    check(contains(refusal(lacking.dump(), report), predates), "a missing environment identity is refused");
    auto newer = doc;
    newer["schema_version"] = "1.3.0";
    check(contains(refusal(newer.dump(), report), "schema_version \"1.3.0\" cannot be resumed"),
          "an unknown schema version is refused");

    const auto rejects = [&](const nlohmann::json::json_pointer& path, const nlohmann::json& value,
                             std::string_view expected) {
        auto tampered = doc;
        tampered[path] = value;
        check(contains(refusal(tampered.dump(), report), expected), expected);
    };
    using Path = nlohmann::json::json_pointer;
    rejects(Path("/environment/gpu/name"), "NVIDIA L4", "environment does not match checkpoint.identity.environment");
    rejects(Path("/environment/gpu/uuid"), "GPU-9", "environment does not match the last");
    rejects(Path("/checkpoint/environment_segments"), nlohmann::json::array(), "environment_segments missing or empty");
    rejects(Path("/checkpoint/environment_segments/0/first_trial_index"), 1, "first_trial_index invalid");
    rejects(Path("/checkpoint/environment_segments/0/environment/gpu/name"), "NVIDIA L4", "environment_segments do not match");
    rejects(Path("/checkpoint/resolved_execution"), nullptr, "resolved_execution does not match a recorded trial");
    rejects(Path("/checkpoint/resolved_execution/kv_cache_type"), "q8_0", "resolved_execution does not match a recorded trial: kv_cache_type");
}

void test_environment_segments_and_resume_mismatch() {
    auto previous = make_cuda_report();
    previous.config.tests = {ReliabilityTest::conversation_leakage};
    previous.config.modes = {IsolationMode::clean};
    previous.config.trials = 2;
    previous.plan = build_reliability_plan(previous.config);
    previous.summary = aggregate_reliability(previous.plan, previous.trials);
    auto expected = previous;
    expected.environment["gpu"]["uuid"] = "GPU-2";
    expected.environment["host"]["kernel_release"] = "6.9.0";
    const auto resumed = parse_checkpoint(to_json(previous), expected, fake_trial_id);

    const ExecutionReport execution = previous.trials.front().result.engine->backend.execution;
    std::vector<std::string> written;
    RunnerCallbacks cb;
    cb.format_trial_id = fake_trial_id;
    cb.format_fixture_id = fake_fixture_id;
    cb.resume_report = &resumed;
    cb.environment = expected.environment;
    cb.on_checkpoint = [&](const ReliabilityReport& report) { written.push_back(to_json(report)); };
    cb.run_trial = [&](const TrialKey& key, const ReliabilitySettings& settings, std::uint32_t) {
        TrialExecutionOutput output{make_fake_trial_result(key, settings), 0.0, std::nullopt};
        output.result.engine->backend.execution = execution;
        return output;
    };
    const auto resume = [&] {
        written.clear();
        return run_reliability_experiment(expected.config, expected.plan, expected.build, expected.model,
                                          expected.hardware, expected.operating_system, cb);
    };
    (void)resume();
    const auto doc = nlohmann::json::parse(written.back());
    const auto& segments = doc.at("checkpoint").at("environment_segments");
    check(segments.size() == 2 && segments[0] == previous.environment_segments[0] &&
              segments[1].at("first_trial_index") == 1 &&
              segments[1].at("environment") == expected.environment &&
              doc.at("environment") == expected.environment &&
              segments[1].at("changes") == nlohmann::json::parse(R"([
                  {"field": "environment.gpu.uuid", "recorded": "GPU-1", "current": "GPU-2"},
                  {"field": "environment.host.kernel_release", "recorded": "6.8.0", "current": "6.9.0"}])"),
          "a resumed run adds a segment with the recorded changes");
    check(doc.at("checkpoint").at("experiment_id") ==
              nlohmann::json::parse(to_json(previous)).at("checkpoint").at("experiment_id"),
          "recorded changes do not change experiment_id");
    check(refusal(written.back(), expected).empty(), "a resumed result parses again");

    cb.run_trial = [&](const TrialKey& key, const ReliabilitySettings& settings, std::uint32_t) {
        TrialExecutionOutput output{make_fake_trial_result(key, settings), 0.0, std::nullopt};
        output.result.engine->backend.execution = execution;
        output.result.engine->backend.execution.offloaded_layers = 20;
        return output;
    };
    std::string error;
    try {
        (void)resume();
    } catch (const std::exception& e) {
        error = e.what();
    }
    check(contains(error, "resolved_execution.offloaded_layers: recorded 37, current 20 (different)") &&
              contains(error, "resolved_execution.offload: recorded \"full\", current \"partial\"") &&
              written.empty(),
          "a resumed trial with another resolved execution is not recorded");
}

void test_checkpoint_round_trip() {
    auto report = make_sample_report(false, true);
    const auto before = nlohmann::ordered_json::parse(to_json(report));
    auto parsed = parse_checkpoint(to_json(report), report, fake_trial_id);
    const auto after = nlohmann::ordered_json::parse(to_json(parsed));
    check(before.at("trials").dump() == after.at("trials").dump(), "resumed trials round trip");
}

void test_complete_report_shape_and_privacy() {
    const ReliabilityReport report = make_sample_report(true, true);
    const std::string text = to_json(report);
    check(!text.empty() && text.back() == '\n', "JSON ends with a newline");
    check(text.find("secretuser") == std::string::npos,
          "no absolute path or username leaks into JSON");

    const auto doc = nlohmann::json::parse(text);
    check(doc.at("schema") == "quantleak-reliability-result" &&
              doc.at("schema_version") == "1.2.0" &&
              doc.at("suite_version") == "1.1.0" && doc.at("run_state") == "complete",
          "top-level schema/version/run_state fields");
    check(doc.at("started_at").is_string() && doc.at("updated_at").is_string() &&
              doc.at("completed_at").is_string(),
          "complete run has non-null timestamps");

    const auto& model = doc.at("model");
    check(model.at("filename") == "Qwen3-0.6B-Q8_0.gguf" &&
              model.at("size_bytes") == 639446688ULL &&
              model.at("sha256") == std::string(64, 'a') &&
              model.at("name") == "Qwen3-0.6B" && model.at("architecture") == "qwen3" &&
              model.at("quantization") == "Q8_0",
          "model metadata populated from artifact + first trial engine");
    check(doc.at("backend").at("name") == "cpu" &&
              doc.at("backend").at("gpu_offload_supported") == false,
          "backend populated from first trial engine");

    const auto& config = doc.at("configuration");
    check(config.at("threads").is_null(), "default threads serialized as null");
    check(config.at("sampling").at("top_k") == 20 && config.at("sampling").at("top_p") == 0.8 &&
              config.at("sampling").at("temperature") == 0.7 &&
              config.at("sampling").at("sampler_scope") == "turn",
          "sampling config matches contract");
    const std::string repro = config.at("reproduction_command").get<std::string>();
    check(repro.find("--model Qwen3-0.6B-Q8_0.gguf") != std::string::npos &&
              repro.find("--output output.json") != std::string::npos &&
              repro.find('/') == std::string::npos,
          "reproduction_command uses bare filenames only");

    const auto& trial0 = doc.at("trials").at(0);
    check(trial0.at("trial_id") == "conversation_leakage/clean/cross_conversation/000" &&
              trial0.at("fixture_id") == "conversation_leakage/000" &&
              trial0.at("role") == "measurement" && trial0.at("deliberately_unsafe") == false &&
              trial0.at("fixture").at("seed") == "0x0000000000000007" &&
              trial0.at("supplied_document_ids").is_null(),
          "trial0 identifiers, seed hex formatting, and null supplied_document_ids");

    const auto& turn_rec = trial0.at("turns").at(1).at("record");
    check(turn_rec.at("output").at("text_base64").is_null() &&
              turn_rec.at("output").at("stop_reason") == "end_of_generation" &&
              turn_rec.at("memory_before").at("context_id") == 2 &&
              turn_rec.at("memory_before").at("sequences").at(0).at("pos_min") == -1,
          "turn record output, stop_reason, and memory snapshots");

    const auto& trial1 = doc.at("trials").at(1);
    check(trial1.at("deliberately_unsafe") == true &&
              trial1.at("turns").at(1).at("record").at("output").at("stop_reason") == "token_limit",
          "broken trial deliberately_unsafe and token_limit stop_reason");

    const auto& ret_trial = doc.at("trials").at(2);
    check(ret_trial.at("test") == "retrieval_cross_talk" &&
              ret_trial.at("supplied_document_ids").is_array() &&
              ret_trial.at("supplied_document_ids").size() == 2,
          "retrieval trial serializes supplied_document_ids array");
}

void test_utf8_base64_and_null_rules() {
    // Invalid UTF-8 bytes in raw_output: "hi" + 0xFF + truncated 3-byte UTF-8 0xE2 0x82
    const std::string bad_utf8("hi\xff\xe2\x82", 5);
    const ReliabilityReport bad_report = make_sample_report(true, true, bad_utf8);
    const auto bad_doc = nlohmann::json::parse(to_json(bad_report));
    const auto& out = bad_doc.at("trials").at(0).at("turns").at(1).at("record").at("output");
    check(out.at("text") == std::string("hi\xEF\xBF\xBD\xEF\xBF\xBD"),
          "invalid UTF-8 sanitized with U+FFFD maximal subpart replacement");
    // Base64 of 68 69 ff e2 82 is "aGn/4oI="
    check(out.at("text_base64") == "aGn/4oI=",
          "invalid UTF-8 preserves exact raw bytes in text_base64");

    // Incomplete report with no engine metadata.
    const ReliabilityReport inc = make_sample_report(false, false);
    const auto inc_doc = nlohmann::json::parse(to_json(inc));
    check(inc_doc.at("run_state") == "incomplete" && inc_doc.at("completed_at").is_null(),
          "incomplete report has null completed_at");
    check(inc_doc.at("model").at("name").is_null() &&
              inc_doc.at("model").at("architecture").is_null() &&
              inc_doc.at("model").at("quantization").is_null() &&
              inc_doc.at("backend").is_null(),
          "no engine info leaves model metadata and backend null");
    check(inc_doc.at("summary").at(0).at("failure_rate").is_null() &&
              inc_doc.at("summary").at(0).at("failure_rate_ci_95").is_null() &&
              inc_doc.at("trials").at(0).at("process").is_null() &&
              inc_doc.at("trials").at(0).at("engine").is_null() &&
              inc_doc.at("trials").at(0).at("error").at("kind") == "inference_error",
          "valid==0 nulls failure_rate and CI; missing engine/process serialized as null");
}

ReliabilityReport make_full_matrix_report() {
    ReliabilityConfig cfg;
    cfg.model_path = "/models/Qwen3-0.6B-Q8_0.gguf";
    cfg.output_path = "/tmp/reliability-full.json";
    cfg.tests = {ReliabilityTest::conversation_leakage, ReliabilityTest::system_prompt_leakage,
                 ReliabilityTest::state_drift, ReliabilityTest::retrieval_cross_talk};
    cfg.modes = {IsolationMode::clean, IsolationMode::shared, IsolationMode::broken};
    cfg.trials = 1;
    cfg.seed = 42;
    cfg.context_length = 4096;
    cfg.max_tokens = 64;
    cfg.threads = 2;
    cfg.drift_turns = 2;
    cfg.trial_timeout_seconds = 300;

    const ExperimentPlan plan = build_reliability_plan(cfg);
    RunnerCallbacks cb;
    cb.format_trial_id = fake_trial_id;
    cb.format_fixture_id = fake_fixture_id;
    auto t = std::chrono::system_clock::time_point(std::chrono::seconds(1700000000));
    int tick = 0;
    cb.clock = [&] { return t + std::chrono::seconds(tick++); };
    cb.run_trial = [](const TrialKey& key, const ReliabilitySettings& settings,
                      std::uint32_t) -> TrialExecutionOutput {
        const bool is_pos_ctrl =
            key.mode == IsolationMode::broken || key.condition == "misrouted";
        const TrialStatus st = is_pos_ctrl ? TrialStatus::fail : TrialStatus::pass;
        const bool partial = (key.test == ReliabilityTest::system_prompt_leakage);
        return {make_fake_trial_result(key, settings, st, partial, false), 15.5,
                ProcessStatus{0, std::nullopt}};
    };
    return run_reliability_experiment(cfg, plan, fake_build_info(), fake_model_artifact(),
                                      fake_hardware_info(), fake_os_info(), cb);
}

void test_all_four_test_types() {
    const ReliabilityReport report = make_full_matrix_report();
    const auto doc = nlohmann::json::parse(to_json(report));
    check(doc.at("trials").size() == 9 && doc.at("summary").size() == 9,
          "full matrix report has 9 trials and 9 summary entries");
    // Index 3 = system_prompt_leakage, 4 = state_drift/immediate, 6 = retrieval_cross_talk/scoped
    check(doc.at("trials").at(3).at("scores").size() == 4 &&
              doc.at("trials").at(3).at("scores").at(0).at("disclosure").is_object() &&
              doc.at("summary").at(3).at("probes").is_object(),
          "system_prompt_leakage serializes disclosure details and per-probe summary");
    check(doc.at("trials").at(4).at("scores").at(0).at("rule").at("compliance") == "compliant" &&
              doc.at("trials").at(4).at("fixture").at("identifier").is_string() &&
              doc.at("trials").at(4).at("fixture").at("drift_questions").size() == 4,
          "state_drift serializes identifier, drift_questions, and rule details");
    check(doc.at("trials").at(6).at("scores").at(0).at("retrieval").at("classification") ==
                  "correct" &&
              doc.at("trials").at(6).at("fixture").at("retrieval").is_object() &&
              doc.at("trials").at(8).at("status") == "fail",
          "retrieval_cross_talk serializes retrieval fixture and attribution details");
}

} // namespace

int main() {
    test_checkpoint_identity_and_rejection();
    test_checkpoint_round_trip();
    test_environment_refusal();
    test_legacy_and_malformed_results_refused();
    test_environment_segments_and_resume_mismatch();
    test_complete_report_shape_and_privacy();
    test_utf8_base64_and_null_rules();
    test_all_four_test_types();
    return finish();
}
