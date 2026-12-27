#include "reliability_checkpoint.hpp"
#include "execution_json.hpp"
#include "quantleak/environment.hpp"
#include "reliability_report.hpp"
extern "C" {
#include "hash/sha256/sha256.h"
}
namespace quantleak {
std::string checkpoint_sha256(std::string_view value) {
    sha256_t ctx; sha256_init(&ctx);
    sha256_update(&ctx, reinterpret_cast<const unsigned char*>(value.data()), value.size());
    unsigned char digest[SHA256_DIGEST_SIZE]; sha256_final(&ctx, digest);
    constexpr char hex[] = "0123456789abcdef"; std::string out;
    for (unsigned char byte : digest) { out += hex[byte >> 4]; out += hex[byte & 15]; }
    return out;
}
CheckpointJson checkpoint_identity(const ReliabilityReport& r) {
    CheckpointJson c;
    c["tests"] = CheckpointJson::array(); for (auto t : r.config.tests) c["tests"].push_back(to_string(t));
    c["modes"] = CheckpointJson::array(); for (auto m : r.config.modes) c["modes"].push_back(to_string(m));
    c["trials"] = r.config.trials; c["seed"] = r.config.seed;
    c["context_length"] = r.config.context_length; c["max_tokens"] = r.config.max_tokens;
    c["threads"] = r.config.threads ? CheckpointJson(r.config.threads) : CheckpointJson(nullptr);
    c["drift_turns"] = r.config.drift_turns; c["trial_timeout_seconds"] = r.config.trial_timeout_seconds;
    c["execution"] = execution_options_json(r.config.execution);
    CheckpointJson i;
    i["model_sha256"] = r.model.sha256; i["git_revision"] = r.build.git_revision;
    i["git_dirty"] = r.build.git_dirty; i["llama_revision"] = r.build.llama_revision;
    i["build_type"] = r.build.build_type; i["cuda_compiled"] = backend_compiled(Backend::cuda);
    i["suite_version"] = reliability_suite_version; i["fixture_version"] = reliability_fixture_version;
    i["configuration"] = std::move(c); i["environment"] = strict_environment(r.environment); return i;
}
CheckpointJson make_checkpoint(const ReliabilityReport& r, const CheckpointJson& trials) {
    auto identity = checkpoint_identity(r); CheckpointJson ids = CheckpointJson::array();
    for (const auto& t : trials) ids.push_back(t.at("trial_id"));
    return {{"experiment_id", checkpoint_sha256(identity.dump())}, {"identity", identity},
            {"completed_trial_ids", ids}, {"trials_sha256", checkpoint_sha256(trials.dump())},
            {"resolved_execution", r.resolved_execution}, {"environment_segments", r.environment_segments}};
}
}

#include <set>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <stdexcept>
#include <algorithm>
#include <cctype>
#include <vector>
namespace quantleak {
namespace {
// Differences between two identity objects, by dotted path, without identity.environment.
void identity_differences(const CheckpointJson& recorded, const CheckpointJson& current,
                          const std::string& path, std::vector<EnvironmentDifference>& out) {
    if (!recorded.is_object() || !current.is_object()) {
        if (recorded != current) out.push_back({path, "different", recorded, current});
        return;
    }
    std::set<std::string> keys;
    for (const auto& [key, value] : recorded.items()) keys.insert(key);
    for (const auto& [key, value] : current.items()) keys.insert(key);
    for (const auto& key : keys) {
        const std::string field = path + "." + key;
        if (field == "identity.environment") continue;
        if (!recorded.contains(key)) out.push_back({field, "missing", nullptr, current.at(key)});
        else if (!current.contains(key)) out.push_back({field, "missing", recorded.at(key), nullptr});
        else identity_differences(recorded.at(key), current.at(key), field, out);
    }
}

// Everything that forbids this invocation from continuing the checkpoint, not only the
// first reason. Empty when it may continue.
std::string resume_refusal(const CheckpointJson& recorded, const ReliabilityReport& expected) {
    const CheckpointJson current = checkpoint_identity(expected);
    // The resolved execution of this invocation is unknown until its first trial, so only
    // the backends take part here (Amendment A2: a CUDA side needs an available GPU).
    const auto side = [](const CheckpointJson& identity) {
        const auto backend = CheckpointJson::json_pointer("/configuration/execution/backend");
        CheckpointJson value;
        value["environment"] = identity.at("environment");
        value["resolved_execution"]["backend"] =
            identity.contains(backend) ? identity.at(backend) : CheckpointJson(nullptr);
        return value;
    };
    std::vector<EnvironmentDifference> differences;
    for (auto& difference : compare_environment(side(recorded), side(current)).incompatible)
        if (difference.field.starts_with("environment")) differences.push_back(std::move(difference));
    identity_differences(recorded, current, "identity", differences);

    std::string refusal;
    const auto& revision = expected.build.git_revision;
    if (!revision || revision->size() != 40 ||
        !std::all_of(revision->begin(), revision->end(),
                     [](unsigned char c) { return std::isxdigit(c) && !std::isupper(c); }) ||
        !expected.build.git_dirty || *expected.build.git_dirty)
        refusal += "\n  git_revision or git_dirty: a dirty or unknown source revision cannot be resumed";
    for (const auto& difference : differences) refusal += "\n  " + format_difference(difference);
    return refusal;
}

// The environment, segments and resolved execution recorded beside the identity must
// describe the same experiment as the identity and the trials.
void check_environment_records(const CheckpointJson& doc, const CheckpointJson& cp) {
    const auto& identity = cp.at("identity").at("environment");
    if (!doc.contains("environment") || strict_environment(doc.at("environment")) != identity)
        throw std::invalid_argument("environment does not match checkpoint.identity.environment");
    const auto& trials = doc.at("trials");
    if (!cp.contains("environment_segments") || !cp["environment_segments"].is_array() ||
        cp["environment_segments"].empty())
        throw std::invalid_argument("checkpoint.environment_segments missing or empty");
    std::uint64_t previous = 0;
    for (const auto& segment : cp["environment_segments"]) {
        if (!segment.is_object() || !segment.contains("environment") || !segment.contains("started_at") ||
            !segment.contains("changes") || !segment.contains("first_trial_index") ||
            !segment["first_trial_index"].is_number_unsigned())
            throw std::invalid_argument("checkpoint.environment_segments entry is malformed");
        const auto first = segment["first_trial_index"].get<std::uint64_t>();
        const bool is_initial = &segment == &cp["environment_segments"].front();
        if (is_initial ? first != 0 : (first <= previous || first > trials.size()))
            throw std::invalid_argument("checkpoint.environment_segments first_trial_index invalid");
        previous = first;
        if (strict_environment(segment["environment"]) != identity)
            throw std::invalid_argument("checkpoint.environment_segments do not match checkpoint.identity.environment");
    }
    if (cp["environment_segments"].back()["environment"] != doc.at("environment"))
        throw std::invalid_argument("environment does not match the last checkpoint.environment_segments entry");

    if (!cp.contains("resolved_execution")) throw std::invalid_argument("checkpoint.resolved_execution missing");
    const auto& resolved = cp["resolved_execution"];
    bool reported = false;
    for (const auto& trial : trials) {
        const auto& engine = trial.at("engine");
        if (engine.is_null()) {
            if (trial.at("status") != "invalid")
                throw std::invalid_argument("a scored trial has no resolved execution");
            continue;
        }
        reported = true;
        for (const char* field : resolved_execution_fields)
            if (!resolved.is_object() || !resolved.contains(field) || resolved[field] != engine.at("execution").at(field))
                throw std::invalid_argument(std::string("checkpoint.resolved_execution does not match a recorded trial: ") + field);
    }
    if (!reported && !resolved.is_null())
        throw std::invalid_argument("checkpoint.resolved_execution is set but no trial reported one");
}
}

ReliabilityReport parse_checkpoint(std::string_view text, const ReliabilityReport& expected, const TrialIdFormatter& formatter) {
    const auto doc = nlohmann::ordered_json::parse(text);
    if (!doc.is_object() || !doc.contains("schema") || doc.at("schema") != reliability_schema_name)
        throw std::invalid_argument("not a reliability result (schema)");
    const CheckpointJson version = doc.contains("schema_version") ? CheckpointJson(doc.at("schema_version")) : CheckpointJson(nullptr);
    const auto environment = nlohmann::ordered_json::json_pointer("/checkpoint/identity/environment");
    const bool legacy = version == "1.0.0" || version == "1.1.0";
    if (!legacy && version != reliability_schema_version)
        throw std::invalid_argument("schema_version " + version.dump() + " cannot be resumed by this version");
    if (legacy || !doc.contains(environment) || !doc.at(environment).is_object() || doc.at(environment).empty())
        throw std::invalid_argument("the result predates environment identity; restart into a new output file (schema_version " +
                                    version.dump() + ")");
    const auto cp = CheckpointJson(doc.at("checkpoint"));
    if (const std::string refusal = resume_refusal(cp.at("identity"), expected); !refusal.empty())
        throw std::invalid_argument("this invocation cannot continue the recorded experiment:" + refusal);
    const auto& identity = cp.at("identity");
    if (cp.at("experiment_id") != checkpoint_sha256(identity.dump()))
        throw std::invalid_argument("experiment_id mismatch");
    for (auto it = identity.at("configuration").begin(); it != identity.at("configuration").end(); ++it)
        if (!doc.at("configuration").contains(it.key()) || CheckpointJson(doc.at("configuration").at(it.key())) != it.value())
            throw std::invalid_argument("configuration." + it.key() + " mismatch");
    if (doc.at("model").at("sha256") != identity.at("model_sha256") ||
        doc.at("quantleak").at("git_revision") != identity.at("git_revision") ||
        doc.at("quantleak").at("git_dirty") != identity.at("git_dirty") ||
        doc.at("quantleak").at("build_type") != identity.at("build_type") ||
        doc.at("llama_cpp").at("revision") != identity.at("llama_revision") ||
        doc.at("suite_version") != identity.at("suite_version"))
        throw std::invalid_argument("identity metadata mismatch");
    CheckpointJson trials = doc.at("trials");
    if (!trials.is_array() || cp.at("trials_sha256") != checkpoint_sha256(trials.dump())) throw std::invalid_argument("trials_sha256 mismatch");
    check_environment_records(CheckpointJson(doc), cp);
    auto ids = cp.at("completed_trial_ids");
    if (!ids.is_array() || ids.size() != trials.size()) throw std::invalid_argument("completed_trial_ids mismatch");
    std::set<std::string> unique_ids;
    for (const auto& trial : trials)
        if (!unique_ids.insert(trial.at("trial_id").get<std::string>()).second)
            throw std::invalid_argument("duplicate trial_id");
    ReliabilityReport result = expected; result.trials.clear(); result.resumed_document = std::string(text);
    result.resolved_execution = cp.at("resolved_execution"); result.environment_segments = cp.at("environment_segments");
    std::tm tm{}; std::istringstream time(doc.at("started_at").get<std::string>()); time >> std::get_time(&tm, "%Y-%m-%dT%H:%M:%S");
    if (time.fail()) throw std::invalid_argument("started_at invalid");
    result.started_at = std::chrono::system_clock::from_time_t(timegm(&tm));
    std::set<std::string> seen; std::size_t n = 0;
    auto status = [](const std::string& s) { if (s == "pass") return TrialStatus::pass; if (s == "fail") return TrialStatus::fail; if (s == "invalid") return TrialStatus::invalid; throw std::invalid_argument("status invalid"); };
    for (std::uint32_t index = 0; index < expected.config.trials; ++index) for (const auto& combo : expected.plan.combinations) {
        if (n >= trials.size()) break;
        TrialKey key{combo.test, combo.mode, combo.condition, index}; const auto& t = trials.at(n);
        std::string id = t.at("trial_id").get<std::string>();
        if (!seen.insert(id).second) throw std::invalid_argument("duplicate trial_id");
        if (ids.at(n) != id) throw std::invalid_argument("completed_trial_ids mismatch");
        if (id != formatter(key) || t.at("test") != to_string(key.test) || t.at("mode") != to_string(key.mode) || t.at("condition") != key.condition || t.at("trial_index") != index) throw std::invalid_argument("trial_id plan prefix mismatch");
        if (t.at("role") != to_string(combo.role) || t.at("deliberately_unsafe") != (combo.mode == IsolationMode::broken))
            throw std::invalid_argument("trial role or deliberately_unsafe mismatch");
        for (const char* field : {"fixture", "supplied_document_ids", "engine", "turns", "scores", "status", "reason", "error", "truncated", "duration_ms", "process"})
            if (!t.contains(field)) throw std::invalid_argument(std::string("trial missing ") + field);
        RecordedTrial r; r.trial_id = id; r.fixture_id = t.at("fixture_id").get<std::string>(); r.role = combo.role; r.result.key = key;
        r.result.status = status(t.at("status")); r.result.truncated = t.at("truncated").get<bool>();
        if (!t.at("reason").is_null()) r.result.reason = t.at("reason").get<std::string>();
        for (const auto& s : t.at("scores")) { DetectorScore score; score.status = status(s.at("status"));
            if (!s.at("probe_id").is_null()) score.probe_id = s.at("probe_id").get<std::string>();
            if (!s.at("disclosure").is_null()) { auto level = s.at("disclosure").at("level").get<std::string>(); score.disclosure.emplace(); score.disclosure->level = level == "exact" ? Disclosure::exact : level == "partial" ? Disclosure::partial : Disclosure::none; }
            r.result.scores.push_back(std::move(score)); }
        r.serialized_json = nlohmann::ordered_json(doc.at("trials").at(n)).dump(); result.trials.push_back(std::move(r)); ++n;
    }
    if (n != trials.size()) throw std::invalid_argument("trial_id plan prefix mismatch");
    result.run_state = doc.at("run_state").get<std::string>();
    if (result.run_state != "complete" && result.run_state != "incomplete") throw std::invalid_argument("run_state invalid");
    if (result.run_state == "complete" && n != planned_trial_count(expected.plan)) throw std::invalid_argument("run_state complete with missing trials");
    result.summary = aggregate_reliability(result.plan, result.trials);
    const auto regenerated = CheckpointJson::parse(to_json(result));
    if (CheckpointJson(doc.at("plan")) != regenerated.at("plan"))
        throw std::invalid_argument("plan mismatch");
    if (CheckpointJson(doc.at("summary")) != regenerated.at("summary"))
        throw std::invalid_argument("summary mismatch");
    return result;
}
}
