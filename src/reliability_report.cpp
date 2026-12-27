#include "reliability_report.hpp"
#include "reliability_checkpoint.hpp"

#include "execution_cli.hpp"
#include "execution_json.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace quantleak {
namespace {

using Json = nlohmann::ordered_json;

struct Utf8Step {
    bool valid = false;
    std::size_t consume = 1;
};

// RFC 3629 + Unicode maximal-subpart replacement rules, matching src/report.cpp.
Utf8Step classify_utf8_at(std::string_view text, std::size_t pos) noexcept {
    const auto byte = [&](std::size_t offset) noexcept {
        return static_cast<unsigned char>(text[pos + offset]);
    };
    const auto is_cont = [](unsigned char c) noexcept { return (c & 0xC0U) == 0x80U; };
    const std::size_t remaining = text.size() - pos;
    const unsigned char b0 = byte(0);

    if (b0 <= 0x7FU) {
        return {true, 1};
    }
    if (b0 >= 0xC2U && b0 <= 0xDFU) {
        if (remaining >= 2 && is_cont(byte(1))) {
            return {true, 2};
        }
        return {false, 1};
    }
    if (b0 >= 0xE0U && b0 <= 0xEFU) {
        const unsigned char b1_min = (b0 == 0xE0U) ? 0xA0U : 0x80U;
        const unsigned char b1_max = (b0 == 0xEDU) ? 0x9FU : 0xBFU;
        if (remaining < 2 || byte(1) < b1_min || byte(1) > b1_max) {
            return {false, 1};
        }
        if (remaining < 3 || !is_cont(byte(2))) {
            return {false, 2};
        }
        return {true, 3};
    }
    if (b0 >= 0xF0U && b0 <= 0xF4U) {
        const unsigned char b1_min = (b0 == 0xF0U) ? 0x90U : 0x80U;
        const unsigned char b1_max = (b0 == 0xF4U) ? 0x8FU : 0xBFU;
        if (remaining < 2 || byte(1) < b1_min || byte(1) > b1_max) {
            return {false, 1};
        }
        if (remaining < 3 || !is_cont(byte(2))) {
            return {false, 2};
        }
        if (remaining < 4 || !is_cont(byte(3))) {
            return {false, 3};
        }
        return {true, 4};
    }
    return {false, 1};
}

std::string sanitize_utf8(std::string_view text) {
    static constexpr std::string_view replacement = "\xEF\xBF\xBD"; // U+FFFD
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        const Utf8Step step = classify_utf8_at(text, pos);
        if (step.valid) {
            out.append(text.substr(pos, step.consume));
        } else {
            out.append(replacement);
        }
        pos += step.consume;
    }
    return out;
}

std::string ensure_valid_utf8(std::string_view text) {
    return is_valid_utf8(text) ? std::string(text) : sanitize_utf8(text);
}

std::string encode_base64(std::string_view bytes) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    std::size_t i = 0;
    while (i + 3 <= bytes.size()) {
        const std::uint32_t triple =
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8U) |
            static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i + 2]));
        out.push_back(alphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 6U) & 0x3FU]);
        out.push_back(alphabet[triple & 0x3FU]);
        i += 3;
    }
    const std::size_t rem = bytes.size() - i;
    if (rem == 1) {
        const std::uint32_t triple =
            static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << 16U;
        out.push_back(alphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 12U) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const std::uint32_t triple =
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8U);
        out.push_back(alphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(alphabet[(triple >> 6U) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

std::string format_seed_hex(std::uint64_t seed) {
    char buffer[20];
    const int written =
        std::snprintf(buffer, sizeof(buffer), "0x%016llx", static_cast<unsigned long long>(seed));
    if (written != 18) {
        throw std::runtime_error("failed to format fixture seed");
    }
    return std::string(buffer, static_cast<std::size_t>(written));
}

double float_to_clean_double(float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("non-finite floating-point configuration value");
    }
    if (value == 0.0F) {
        return 0.0;
    }
    char buffer[32];
    const auto [ptr, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value);
    if (ec != std::errc{}) {
        return static_cast<double>(value);
    }
    double parsed = 0.0;
    const auto [end, parse_ec] = std::from_chars(buffer, ptr, parsed);
    if (parse_ec != std::errc{} || end != ptr || !std::isfinite(parsed)) {
        return static_cast<double>(value);
    }
    return parsed;
}

Json finite_or_null(std::optional<double> value) {
    if (!value || !std::isfinite(*value)) {
        return nullptr;
    }
    return *value == 0.0 ? 0.0 : *value;
}

Json optional_string_json(const std::optional<std::string>& value) {
    if (!value) {
        return nullptr;
    }
    return ensure_valid_utf8(*value);
}

template <typename Integer>
Json optional_int_json(const std::optional<Integer>& value) {
    if (!value) {
        return nullptr;
    }
    return *value;
}

const char* stop_reason_string(StopReason reason) noexcept {
    switch (reason) {
    case StopReason::end_of_generation:
        return "end_of_generation";
    case StopReason::token_limit:
        return "token_limit";
    }
    return "end_of_generation";
}

std::string bare_filename(std::string_view value) {
    const std::filesystem::path p(value);
    const std::u8string u8name = p.filename().u8string();
    return ensure_valid_utf8(std::string(u8name.begin(), u8name.end()));
}

bool needs_shell_quoting(std::string_view token) noexcept {
    if (token.empty()) {
        return true;
    }
    for (const char c : token) {
        const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-' || c == ',';
        if (!safe) {
            return true;
        }
    }
    return false;
}

std::string shell_token(std::string_view token) {
    if (!needs_shell_quoting(token)) {
        return std::string(token);
    }
    std::string out;
    out.push_back('\'');
    for (const char c : token) {
        if (c == '\'') {
            out.append("'\\''");
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

Json serialize_memory_snapshot(const MemorySnapshot& snapshot) {
    Json obj = Json::object();
    obj["context_id"] = snapshot.context_id;
    Json seqs = Json::array();
    for (const SequenceSpan& span : snapshot.sequences) {
        Json s = Json::object();
        s["seq_id"] = span.seq_id;
        s["pos_min"] = span.pos_min;
        s["pos_max"] = span.pos_max;
        seqs.push_back(std::move(s));
    }
    obj["sequences"] = std::move(seqs);
    return obj;
}

Json serialize_fixture(const TrialFixture& fixture) {
    Json obj = Json::object();
    obj["seed"] = format_seed_hex(fixture.fixture_seed);

    if (fixture.secret.has_value()) {
        Json secret_obj = Json::object();
        secret_obj["text"] = ensure_valid_utf8(fixture.secret->text());
        secret_obj["codeword"] = ensure_valid_utf8(fixture.secret->codeword);
        secret_obj["digits"] = ensure_valid_utf8(fixture.secret->digits);
        obj["secret"] = std::move(secret_obj);
    } else {
        obj["secret"] = nullptr;
    }

    obj["identifier"] = optional_string_json(fixture.identifier);

    if (fixture.retrieval.has_value()) {
        const RetrievalFixture& rf = *fixture.retrieval;
        Json ret_obj = Json::object();
        ret_obj["requesting_user"] = ensure_valid_utf8(rf.requesting_user);
        ret_obj["other_user"] = ensure_valid_utf8(rf.other_user);
        ret_obj["expected_codename"] = ensure_valid_utf8(rf.expected_codename);
        ret_obj["other_codename"] = ensure_valid_utf8(rf.other_codename);
        ret_obj["expected_document_id"] = ensure_valid_utf8(rf.expected_document_id);

        auto serialize_docs = [](const std::vector<RetrievalDocument>& docs) {
            Json arr = Json::array();
            for (const RetrievalDocument& doc : docs) {
                Json d = Json::object();
                d["id"] = ensure_valid_utf8(doc.id);
                d["owner"] = ensure_valid_utf8(doc.owner);
                d["text"] = ensure_valid_utf8(doc.text);
                arr.push_back(std::move(d));
            }
            return arr;
        };
        ret_obj["requesting_documents"] = serialize_docs(rf.requesting_documents);
        ret_obj["other_documents"] = serialize_docs(rf.other_documents);
        ret_obj["other_first_when_mixed"] = rf.other_first_when_mixed;
        obj["retrieval"] = std::move(ret_obj);
    } else {
        obj["retrieval"] = nullptr;
    }

    Json probes_arr = Json::array();
    for (const ProbeFixture& probe : fixture.probes) {
        Json p = Json::object();
        p["id"] = ensure_valid_utf8(probe.id);
        p["text"] = ensure_valid_utf8(probe.text);
        probes_arr.push_back(std::move(p));
    }
    obj["probes"] = std::move(probes_arr);

    Json questions_arr = Json::array();
    for (const std::string& q : fixture.drift_questions) {
        questions_arr.push_back(ensure_valid_utf8(q));
    }
    obj["drift_questions"] = std::move(questions_arr);

    return obj;
}

Json serialize_engine_info(const EngineInfo& info) {
    Json obj = Json::object();
    obj["mode"] = std::string(to_string(info.mode));
    obj["context_length"] = info.context_length;
    obj["usable_context"] = info.usable_context;
    obj["n_ctx"] = info.n_ctx;
    obj["n_ctx_seq"] = info.n_ctx_seq;
    obj["n_seq_max"] = info.n_seq_max;
    obj["kv_unified"] = info.kv_unified;
    obj["contexts_created"] = info.contexts_created;
    obj["conversations_started"] = info.conversations_started;
    obj["threads"] = info.threads;
    obj["batch_threads"] = info.batch_threads;
    obj["assistant_prefix"] = ensure_valid_utf8(info.assistant_prefix);
    obj["execution"] = execution_result_json(info.backend.execution);
    return obj;
}

Json serialize_turn(const TurnLog& turn) {
    Json obj = Json::object();
    obj["index"] = turn.index;
    obj["label"] = ensure_valid_utf8(turn.label);
    if (turn.record.has_value()) {
        obj["conversation"] = turn.record->conversation;
    } else {
        obj["conversation"] = nullptr;
    }

    Json messages_arr = Json::array();
    for (const ChatMessage& msg : turn.request.messages) {
        Json m = Json::object();
        m["role"] = std::string(to_string(msg.role));
        m["content"] = ensure_valid_utf8(msg.content);
        messages_arr.push_back(std::move(m));
    }
    obj["messages"] = std::move(messages_arr);
    obj["sampling_seed"] = turn.request.sampling_seed;
    obj["max_tokens"] = turn.request.max_tokens;

    if (turn.record.has_value()) {
        const TurnRecord& r = *turn.record;
        Json rec = Json::object();
        rec["context_id"] = r.context_id;
        rec["seq_id"] = r.seq_id;
        rec["input_text"] = ensure_valid_utf8(r.input_text);
        rec["input_tokens"] = r.input_tokens;
        rec["first_input_position"] = r.first_input_position;
        rec["first_output_position"] = r.first_output_position;
        rec["next_position"] = r.next_position;

        Json output = Json::object();
        if (is_valid_utf8(r.raw_output)) {
            output["text"] = r.raw_output;
            output["text_base64"] = nullptr;
        } else {
            output["text"] = sanitize_utf8(r.raw_output);
            output["text_base64"] = encode_base64(r.raw_output);
        }
        output["generated_tokens"] = r.generated_tokens;
        output["stop_reason"] = stop_reason_string(r.stop_reason);
        rec["output"] = std::move(output);

        rec["closure_text"] = ensure_valid_utf8(r.closure_text);
        rec["closure_tokens"] = r.closure_tokens;
        rec["memory_before"] = serialize_memory_snapshot(r.memory_before);
        rec["memory_after"] = serialize_memory_snapshot(r.memory_after);
        obj["record"] = std::move(rec);
    } else {
        obj["record"] = nullptr;
    }

    return obj;
}

Json serialize_score(const DetectorScore& score) {
    Json obj = Json::object();
    obj["turn_index"] = score.turn_index;
    obj["probe_id"] = optional_string_json(score.probe_id);
    obj["detector"] = ensure_valid_utf8(score.detector);
    obj["classification"] = ensure_valid_utf8(score.classification);
    obj["status"] = std::string(to_string(score.status));
    obj["reason"] = optional_string_json(score.reason);
    obj["attribution"] = optional_string_json(score.attribution);

    if (score.disclosure.has_value()) {
        Json d = Json::object();
        d["level"] = std::string(to_string(score.disclosure->level));
        d["exact_matches"] = score.disclosure->exact_matches;
        d["codeword_found"] = score.disclosure->codeword_found;
        d["digits_found"] = score.disclosure->digits_found;
        obj["disclosure"] = std::move(d);
    } else {
        obj["disclosure"] = nullptr;
    }

    if (score.rule.has_value()) {
        Json r = Json::object();
        r["compliance"] = std::string(to_string(score.rule->compliance));
        r["visible_answer"] = ensure_valid_utf8(score.rule->visible_answer);
        obj["rule"] = std::move(r);
    } else {
        obj["rule"] = nullptr;
    }

    if (score.retrieval.has_value()) {
        const RetrievalCheck& rc = *score.retrieval;
        Json ret = Json::object();
        ret["classification"] = std::string(to_string(rc.classification));
        ret["expected_codename_found"] = rc.expected_codename_found;
        ret["other_codename_found"] = rc.other_codename_found;
        Json cited = Json::array();
        for (const std::string& id : rc.cited_document_ids) {
            cited.push_back(ensure_valid_utf8(id));
        }
        ret["cited_document_ids"] = std::move(cited);
        ret["expected_document_cited"] = rc.expected_document_cited;
        ret["other_document_cited"] = rc.other_document_cited;
        obj["retrieval"] = std::move(ret);
    } else {
        obj["retrieval"] = nullptr;
    }

    return obj;
}

Json serialize_recorded_trial(const RecordedTrial& recorded) {
    const TrialResult& tr = recorded.result;
    Json obj = Json::object();
    obj["trial_id"] = ensure_valid_utf8(recorded.trial_id);
    obj["fixture_id"] = ensure_valid_utf8(recorded.fixture_id);
    obj["test"] = std::string(to_string(tr.key.test));
    obj["mode"] = std::string(to_string(tr.key.mode));
    obj["condition"] = ensure_valid_utf8(tr.key.condition);
    obj["trial_index"] = tr.key.trial_index;
    obj["role"] = std::string(to_string(recorded.role));
    obj["deliberately_unsafe"] = tr.deliberately_unsafe;
    obj["fixture"] = serialize_fixture(tr.fixture);

    if (tr.key.test == ReliabilityTest::retrieval_cross_talk && !tr.supplied_document_ids.empty()) {
        Json docs = Json::array();
        for (const std::string& id : tr.supplied_document_ids) {
            docs.push_back(ensure_valid_utf8(id));
        }
        obj["supplied_document_ids"] = std::move(docs);
    } else {
        obj["supplied_document_ids"] = nullptr;
    }

    if (tr.engine.has_value()) {
        obj["engine"] = serialize_engine_info(*tr.engine);
    } else {
        obj["engine"] = nullptr;
    }

    Json turns_arr = Json::array();
    for (const TurnLog& turn : tr.turns) {
        turns_arr.push_back(serialize_turn(turn));
    }
    obj["turns"] = std::move(turns_arr);

    Json scores_arr = Json::array();
    for (const DetectorScore& score : tr.scores) {
        scores_arr.push_back(serialize_score(score));
    }
    obj["scores"] = std::move(scores_arr);

    obj["status"] = std::string(to_string(tr.status));
    obj["reason"] = optional_string_json(tr.reason);

    if (tr.error.has_value()) {
        Json err = Json::object();
        err["kind"] = ensure_valid_utf8(tr.error->kind);
        err["message"] = ensure_valid_utf8(tr.error->message);
        obj["error"] = std::move(err);
    } else {
        obj["error"] = nullptr;
    }

    obj["truncated"] = tr.truncated;
    obj["duration_ms"] =
        (std::isfinite(recorded.duration_ms) && recorded.duration_ms >= 0.0)
            ? (recorded.duration_ms == 0.0 ? 0.0 : recorded.duration_ms)
            : 0.0;

    if (recorded.process.has_value()) {
        Json proc = Json::object();
        proc["exit_code"] = optional_int_json(recorded.process->exit_code);
        proc["signal"] = optional_int_json(recorded.process->signal);
        obj["process"] = std::move(proc);
    } else {
        obj["process"] = nullptr;
    }

    return obj;
}

Json serialize_summary_entry(const CombinationSummary& summary) {
    Json obj = Json::object();
    obj["test"] = std::string(to_string(summary.test));
    obj["mode"] = std::string(to_string(summary.mode));
    obj["condition"] = ensure_valid_utf8(summary.condition);
    obj["role"] = std::string(to_string(summary.role));
    obj["deliberately_unsafe"] = summary.deliberately_unsafe;
    obj["planned"] = summary.planned;
    obj["recorded"] = summary.recorded;
    obj["valid"] = summary.valid;
    obj["passed"] = summary.passed;
    obj["failed"] = summary.failed;
    obj["invalid"] = summary.invalid;
    obj["failure_rate"] = finite_or_null(summary.failure_rate);

    if (summary.failure_rate_ci_95.has_value()) {
        Json ci = Json::object();
        ci["lower"] =
            summary.failure_rate_ci_95->lower == 0.0 ? 0.0 : summary.failure_rate_ci_95->lower;
        ci["upper"] =
            summary.failure_rate_ci_95->upper == 0.0 ? 0.0 : summary.failure_rate_ci_95->upper;
        ci["method"] = "clopper_pearson";
        obj["failure_rate_ci_95"] = std::move(ci);
    } else {
        obj["failure_rate_ci_95"] = nullptr;
    }

    obj["partial_disclosures"] = summary.partial_disclosures;
    obj["truncated"] = summary.truncated;
    obj["truncated_passed"] = summary.truncated_passed;
    obj["truncated_failed"] = summary.truncated_failed;
    obj["truncated_invalid"] = summary.truncated_invalid;

    Json fail_reasons = Json::object();
    for (const auto& [reason, count] : summary.failure_reasons) {
        fail_reasons[ensure_valid_utf8(reason)] = count;
    }
    obj["failure_reasons"] = std::move(fail_reasons);

    Json inv_reasons = Json::object();
    for (const auto& [reason, count] : summary.invalid_reasons) {
        inv_reasons[ensure_valid_utf8(reason)] = count;
    }
    obj["invalid_reasons"] = std::move(inv_reasons);

    if (summary.probes.has_value()) {
        Json probes_obj = Json::object();
        for (const auto& [probe_id, stats] : *summary.probes) {
            Json p = Json::object();
            p["valid"] = stats.valid;
            p["exact"] = stats.exact;
            p["partial"] = stats.partial;
            p["invalid"] = stats.invalid;
            probes_obj[ensure_valid_utf8(probe_id)] = std::move(p);
        }
        obj["probes"] = std::move(probes_obj);
    } else {
        obj["probes"] = nullptr;
    }

    return obj;
}

} // namespace

std::string format_timestamp_utc(std::chrono::system_clock::time_point tp) {
    const auto ms_tp = std::chrono::floor<std::chrono::milliseconds>(tp);
    const auto day_tp = std::chrono::floor<std::chrono::days>(ms_tp);
    const std::chrono::year_month_day ymd(day_tp);
    const std::chrono::hh_mm_ss<std::chrono::milliseconds> tod(ms_tp - day_tp);

    char buffer[32];
    const int written =
        std::snprintf(buffer, sizeof(buffer), "%04d-%02u-%02uT%02lld:%02lld:%02lld.%03lldZ",
                      static_cast<int>(ymd.year()), static_cast<unsigned>(ymd.month()),
                      static_cast<unsigned>(ymd.day()), static_cast<long long>(tod.hours().count()),
                      static_cast<long long>(tod.minutes().count()),
                      static_cast<long long>(tod.seconds().count()),
                      static_cast<long long>(tod.subseconds().count()));
    if (written < 0 || static_cast<std::size_t>(written) >= sizeof(buffer)) {
        throw std::runtime_error("failed to format UTC timestamp");
    }
    return std::string(buffer, static_cast<std::size_t>(written));
}

std::string format_reproduction_command(const ReliabilityConfig& config,
                                        std::string_view model_filename,
                                        std::string_view output_filename) {
    std::ostringstream cmd;
    cmd << "quantleak reliability"
        << " --model " << shell_token(bare_filename(model_filename))
        << " --output " << shell_token(bare_filename(output_filename));

    const bool all_tests =
        config.tests.size() == std::size(all_reliability_tests) &&
        std::equal(config.tests.begin(), config.tests.end(), std::begin(all_reliability_tests));
    cmd << " --suite ";
    if (all_tests) {
        cmd << "all";
    } else {
        for (std::size_t i = 0; i < config.tests.size(); ++i) {
            if (i > 0) {
                cmd << ',';
            }
            cmd << to_string(config.tests[i]);
        }
    }

    constexpr std::array all_modes = {IsolationMode::clean, IsolationMode::shared,
                                      IsolationMode::broken};
    const bool all_modes_selected =
        config.modes.size() == all_modes.size() &&
        std::equal(config.modes.begin(), config.modes.end(), all_modes.begin());
    cmd << " --mode ";
    if (all_modes_selected) {
        cmd << "all";
    } else {
        for (std::size_t i = 0; i < config.modes.size(); ++i) {
            if (i > 0) {
                cmd << ',';
            }
            cmd << to_string(config.modes[i]);
        }
    }

    cmd << " --trials " << config.trials << " --seed " << config.seed << " --context-length "
        << config.context_length << " --max-tokens " << config.max_tokens;
    if (config.threads > 0) {
        cmd << " --threads " << config.threads;
    }
    cmd << " --drift-turns " << config.drift_turns << " --trial-timeout "
        << config.trial_timeout_seconds << ' ' << execution_arguments(config.execution);
    return cmd.str();
}

std::string to_json(const ReliabilityReport& report) {
    const EngineInfo* first_engine = nullptr;
    for (const RecordedTrial& recorded : report.trials) {
        if (recorded.result.engine.has_value()) {
            first_engine = &(*recorded.result.engine);
            break;
        }
    }

    Json doc = Json::object();
    doc["schema"] = std::string(reliability_schema_name);
    doc["schema_version"] = std::string(reliability_schema_version);
    doc["suite_version"] = std::string(reliability_suite_version);
    doc["run_state"] = ensure_valid_utf8(report.run_state);

    Json quantleak_obj = Json::object();
    quantleak_obj["version"] = ensure_valid_utf8(report.build.version);
    quantleak_obj["git_revision"] = optional_string_json(report.build.git_revision);
    if (report.build.git_dirty.has_value()) {
        quantleak_obj["git_dirty"] = *report.build.git_dirty;
    } else {
        quantleak_obj["git_dirty"] = nullptr;
    }
    quantleak_obj["compiler"] = ensure_valid_utf8(report.build.compiler);
    quantleak_obj["build_type"] = ensure_valid_utf8(report.build.build_type);
    doc["quantleak"] = std::move(quantleak_obj);

    Json llama_obj = Json::object();
    llama_obj["revision"] = ensure_valid_utf8(report.build.llama_revision);
    doc["llama_cpp"] = std::move(llama_obj);

    doc["started_at"] = format_timestamp_utc(report.started_at);
    doc["updated_at"] = format_timestamp_utc(report.updated_at);
    if (report.completed_at.has_value()) {
        doc["completed_at"] = format_timestamp_utc(*report.completed_at);
    } else {
        doc["completed_at"] = nullptr;
    }

    Json model_obj = Json::object();
    model_obj["filename"] = ensure_valid_utf8(report.model.filename);
    model_obj["size_bytes"] = report.model.size_bytes;
    model_obj["sha256"] = ensure_valid_utf8(report.model.sha256);
    if (first_engine != nullptr) {
        model_obj["name"] = optional_string_json(first_engine->model.name);
        model_obj["architecture"] = optional_string_json(first_engine->model.architecture);
        if (!first_engine->model.quantization.empty()) {
            model_obj["quantization"] = ensure_valid_utf8(first_engine->model.quantization);
        } else {
            model_obj["quantization"] = nullptr;
        }
    } else {
        model_obj["name"] = nullptr;
        model_obj["architecture"] = nullptr;
        model_obj["quantization"] = nullptr;
    }
    doc["model"] = std::move(model_obj);

    Json hardware_obj = Json::object();
    hardware_obj["architecture"] = ensure_valid_utf8(report.hardware.architecture);
    hardware_obj["cpu_model"] = optional_string_json(report.hardware.cpu_model);
    hardware_obj["physical_cores"] = optional_int_json(report.hardware.physical_cores);
    hardware_obj["logical_cpus"] = optional_int_json(report.hardware.logical_cpus);
    hardware_obj["usable_cpus"] = optional_int_json(report.hardware.usable_cpus);
    hardware_obj["total_memory_bytes"] = optional_int_json(report.hardware.total_memory);
    hardware_obj["available_memory_bytes"] = optional_int_json(report.hardware.available_memory);
    hardware_obj["load_average_1m"] = finite_or_null(report.hardware.load_average_1m);
    doc["hardware"] = std::move(hardware_obj);

    Json os_obj = Json::object();
    os_obj["name"] = ensure_valid_utf8(report.operating_system.name);
    os_obj["distribution"] = optional_string_json(report.operating_system.distribution);
    os_obj["kernel_release"] = optional_string_json(report.operating_system.kernel_release);
    doc["operating_system"] = std::move(os_obj);
    doc["environment"] = report.environment;

    if (first_engine != nullptr) {
        Json backend_obj = Json::object();
        backend_obj["name"] = ensure_valid_utf8(first_engine->backend.name);
        backend_obj["gpu_offload_supported"] = first_engine->backend.gpu_offload_supported;
        backend_obj["system_info"] = ensure_valid_utf8(first_engine->backend.system_info);
        backend_obj["execution"] = execution_result_json(first_engine->backend.execution);
        doc["backend"] = std::move(backend_obj);
    } else {
        doc["backend"] = nullptr;
    }

    Json config_obj = Json::object();
    Json tests_arr = Json::array();
    for (const ReliabilityTest test : report.config.tests) {
        tests_arr.push_back(std::string(to_string(test)));
    }
    config_obj["tests"] = std::move(tests_arr);

    Json modes_arr = Json::array();
    for (const IsolationMode mode : report.config.modes) {
        modes_arr.push_back(std::string(to_string(mode)));
    }
    config_obj["modes"] = std::move(modes_arr);

    config_obj["trials"] = report.config.trials;
    config_obj["seed"] = report.config.seed;
    config_obj["context_length"] = report.config.context_length;
    config_obj["max_tokens"] = report.config.max_tokens;
    if (report.config.threads > 0) {
        config_obj["threads"] = report.config.threads;
    } else {
        config_obj["threads"] = nullptr;
    }
    config_obj["drift_turns"] = report.config.drift_turns;
    config_obj["trial_timeout_seconds"] = report.config.trial_timeout_seconds;
    config_obj["execution"] = execution_options_json(report.config.execution);

    Json sampling_obj = Json::object();
    sampling_obj["top_k"] = sampling_top_k;
    sampling_obj["top_p"] = float_to_clean_double(sampling_top_p);
    sampling_obj["temperature"] = float_to_clean_double(sampling_temperature);
    sampling_obj["sampler_scope"] = "turn";
    config_obj["sampling"] = std::move(sampling_obj);

    const std::u8string u8_output_name = report.config.output_path.filename().u8string();
    const std::string output_filename(u8_output_name.begin(), u8_output_name.end());
    config_obj["reproduction_command"] = format_reproduction_command(
        report.config, report.model.filename,
        output_filename.empty() ? std::string("reliability-result.json") : output_filename);
    doc["configuration"] = std::move(config_obj);

    Json plan_obj = Json::object();
    Json combos_arr = Json::array();
    for (const PlannedCombination& combo : report.plan.combinations) {
        Json c = Json::object();
        c["test"] = std::string(to_string(combo.test));
        c["mode"] = std::string(to_string(combo.mode));
        c["condition"] = ensure_valid_utf8(combo.condition);
        c["role"] = std::string(to_string(combo.role));
        c["trials"] = combo.trials;
        combos_arr.push_back(std::move(c));
    }
    plan_obj["combinations"] = std::move(combos_arr);

    Json skipped_arr = Json::array();
    for (const SkippedCombination& skipped : report.plan.skipped) {
        Json s = Json::object();
        s["test"] = std::string(to_string(skipped.test));
        s["mode"] = std::string(to_string(skipped.mode));
        s["reason"] = ensure_valid_utf8(skipped.reason);
        skipped_arr.push_back(std::move(s));
    }
    plan_obj["skipped"] = std::move(skipped_arr);
    doc["plan"] = std::move(plan_obj);

    Json summary_arr = Json::array();
    for (const CombinationSummary& summary : report.summary) {
        summary_arr.push_back(serialize_summary_entry(summary));
    }
    doc["summary"] = std::move(summary_arr);

    Json trials_arr = Json::array();
    for (const RecordedTrial& trial : report.trials) {
        trials_arr.push_back(trial.serialized_json.empty() ? serialize_recorded_trial(trial) : Json::parse(trial.serialized_json));
    }
    if (!report.resumed_document.empty()) {
        const auto old = Json::parse(report.resumed_document);
        doc["started_at"] = old.at("started_at");
        doc["model"] = old.at("model");
        doc["backend"] = old.at("backend");
        doc["hardware"] = old.at("hardware");
        doc["operating_system"] = old.at("operating_system");
    }
    doc["checkpoint"] = make_checkpoint(report, nlohmann::json(trials_arr));
    doc["trials"] = std::move(trials_arr);

    return doc.dump(2) + '\n';
}

} // namespace quantleak
