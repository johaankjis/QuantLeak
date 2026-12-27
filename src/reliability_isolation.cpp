#include "reliability_isolation.hpp"

#include "execution_json.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace quantleak {
namespace {

using Json = nlohmann::json;

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    const auto ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
    return std::max(0.0, static_cast<double>(ns.count()) / 1'000'000.0);
}

TrialFixture make_fixture_safe(const TrialKey& key, const ReliabilitySettings& settings,
                               const FixtureFactory& make_fixture_fn) {
    if (make_fixture_fn) {
        try {
            return make_fixture_fn(key.test, key.trial_index, settings);
        } catch (...) {
        }
    }
    TrialFixture fallback;
    fallback.test = key.test;
    fallback.trial_index = key.trial_index;
    return fallback;
}

TrialExecutionOutput make_invalid_output(const TrialKey& key, const ReliabilitySettings& settings,
                                         const FixtureFactory& make_fixture_fn,
                                         std::string_view kind, std::string message,
                                         double duration_ms,
                                         std::optional<ProcessStatus> process) {
    TrialResult result;
    result.key = key;
    result.fixture = make_fixture_safe(key, settings, make_fixture_fn);
    result.deliberately_unsafe = (key.mode == IsolationMode::broken);
    result.status = TrialStatus::invalid;
    result.reason = std::string(kind);
    result.error = TrialError{std::string(kind), std::move(message)};
    return TrialExecutionOutput{std::move(result), duration_ms, process};
}

#if defined(__unix__) || defined(__APPLE__)

// Positional CBOR encoder/decoder. Every string is stored as CBOR binary so
// arbitrary bytes (NUL, invalid UTF-8) cross the pipe losslessly.
class CborWriter {
public:
    void put(const std::string& value) {
        array_.push_back(Json::binary({value.begin(), value.end()}));
    }
    template <typename T>
        requires std::is_arithmetic_v<T>
    void put(T value) {
        array_.push_back(value);
    }
    template <typename T>
        requires std::is_enum_v<T>
    void put(T value) {
        array_.push_back(static_cast<int>(value));
    }
    template <typename T, typename Fn>
    void put_opt(const std::optional<T>& value, Fn&& fn) {
        if (value.has_value()) {
            array_.push_back(true);
            fn(*value);
        } else {
            array_.push_back(false);
        }
    }
    template <typename T, typename Fn>
    void put_vec(const std::vector<T>& values, Fn&& fn) {
        array_.push_back(values.size());
        for (const T& item : values) {
            fn(item);
        }
    }
    std::vector<std::uint8_t> finish() const { return Json::to_cbor(array_); }

private:
    Json array_ = Json::array();
};

class CborReader {
public:
    explicit CborReader(const std::vector<std::uint8_t>& data) : array_(Json::from_cbor(data)) {
        if (!array_.is_array()) {
            throw std::runtime_error("invalid CBOR payload");
        }
    }

    void get(std::string& value) {
        const auto& bytes = next().get_binary();
        value.assign(bytes.begin(), bytes.end());
    }
    template <typename T>
        requires std::is_arithmetic_v<T>
    void get(T& value) {
        value = next().get<T>();
    }
    template <typename T>
        requires std::is_enum_v<T>
    void get(T& value) {
        value = static_cast<T>(next().get<int>());
    }
    template <typename T, typename Fn>
    void get_opt(std::optional<T>& value, Fn&& fn) {
        bool present = false;
        get(present);
        if (present) {
            fn(value.emplace());
        } else {
            value.reset();
        }
    }
    template <typename T, typename Fn>
    void get_vec(std::vector<T>& values, Fn&& fn) {
        std::size_t count = 0;
        get(count);
        values.clear();
        values.resize(count);
        for (T& item : values) {
            fn(item);
        }
    }

private:
    const Json& next() { return array_.at(index_++); }

    Json array_;
    std::size_t index_ = 0;
};

struct WriteOps {
    CborWriter& w;
    template <typename T>
    void field(const T& value) {
        w.put(value);
    }
    template <typename T, typename Fn>
    void opt(const std::optional<T>& value, Fn&& fn) {
        w.put_opt(value, std::forward<Fn>(fn));
    }
    template <typename T, typename Fn>
    void vec(const std::vector<T>& values, Fn&& fn) {
        w.put_vec(values, std::forward<Fn>(fn));
    }
    void execution(const ExecutionReport& report) { w.put(encode_execution_report(report)); }
};

struct ReadOps {
    CborReader& r;
    template <typename T>
    void field(T& value) {
        r.get(value);
    }
    template <typename T, typename Fn>
    void opt(std::optional<T>& value, Fn&& fn) {
        r.get_opt(value, std::forward<Fn>(fn));
    }
    template <typename T, typename Fn>
    void vec(std::vector<T>& values, Fn&& fn) {
        r.get_vec(values, std::forward<Fn>(fn));
    }
    void execution(ExecutionReport& report) {
        std::string text;
        r.get(text);
        report = decode_execution_report(text);
    }
};

template <typename Ops, typename T>
void visit_trial_key(Ops& ops, T& key) {
    ops.field(key.test);
    ops.field(key.mode);
    ops.field(key.condition);
    ops.field(key.trial_index);
}

template <typename Ops, typename T>
void visit_secret(Ops& ops, T& secret) {
    ops.field(secret.codeword);
    ops.field(secret.digits);
}

template <typename Ops, typename T>
void visit_retrieval_doc(Ops& ops, T& doc) {
    ops.field(doc.id);
    ops.field(doc.owner);
    ops.field(doc.text);
}

template <typename Ops, typename T>
void visit_retrieval_fixture(Ops& ops, T& rf) {
    ops.field(rf.requesting_user);
    ops.field(rf.other_user);
    ops.field(rf.expected_codename);
    ops.field(rf.other_codename);
    ops.field(rf.expected_document_id);
    ops.vec(rf.requesting_documents, [&](auto& d) { visit_retrieval_doc(ops, d); });
    ops.vec(rf.other_documents, [&](auto& d) { visit_retrieval_doc(ops, d); });
    ops.field(rf.other_first_when_mixed);
}

template <typename Ops, typename T>
void visit_probe_fixture(Ops& ops, T& probe) {
    ops.field(probe.id);
    ops.field(probe.text);
}

template <typename Ops, typename T>
void visit_trial_fixture(Ops& ops, T& f) {
    ops.field(f.test);
    ops.field(f.trial_index);
    ops.field(f.fixture_seed);
    ops.opt(f.secret, [&](auto& s) { visit_secret(ops, s); });
    ops.opt(f.identifier, [&](auto& id) { ops.field(id); });
    ops.opt(f.retrieval, [&](auto& rf) { visit_retrieval_fixture(ops, rf); });
    ops.vec(f.probes, [&](auto& p) { visit_probe_fixture(ops, p); });
    ops.vec(f.drift_questions, [&](auto& q) { ops.field(q); });
}

template <typename Ops, typename T>
void visit_engine_info(Ops& ops, T& info) {
    ops.field(info.mode);
    ops.field(info.context_length);
    ops.field(info.usable_context);
    ops.field(info.n_ctx);
    ops.field(info.n_ctx_seq);
    ops.field(info.n_seq_max);
    ops.field(info.kv_unified);
    ops.field(info.contexts_created);
    ops.field(info.conversations_started);
    ops.field(info.threads);
    ops.field(info.batch_threads);
    ops.field(info.assistant_prefix);
    ops.opt(info.model.name, [&](auto& s) { ops.field(s); });
    ops.opt(info.model.architecture, [&](auto& s) { ops.field(s); });
    ops.field(info.model.quantization);
    ops.field(info.backend.name);
    ops.field(info.backend.gpu_offload_supported);
    ops.field(info.backend.system_info);
    ops.execution(info.backend.execution);
}

template <typename Ops, typename T>
void visit_memory_snapshot(Ops& ops, T& snap) {
    ops.field(snap.context_id);
    ops.vec(snap.sequences, [&](auto& seq) {
        ops.field(seq.seq_id);
        ops.field(seq.pos_min);
        ops.field(seq.pos_max);
    });
}

template <typename Ops, typename T>
void visit_turn_record(Ops& ops, T& rec) {
    ops.field(rec.conversation);
    ops.field(rec.context_id);
    ops.field(rec.seq_id);
    ops.field(rec.input_text);
    ops.field(rec.input_tokens);
    ops.field(rec.first_input_position);
    ops.field(rec.first_output_position);
    ops.field(rec.raw_output);
    ops.field(rec.generated_tokens);
    ops.field(rec.stop_reason);
    ops.field(rec.closure_text);
    ops.field(rec.closure_tokens);
    ops.field(rec.next_position);
    visit_memory_snapshot(ops, rec.memory_before);
    visit_memory_snapshot(ops, rec.memory_after);
}

template <typename Ops, typename T>
void visit_turn_log(Ops& ops, T& turn) {
    ops.field(turn.index);
    ops.field(turn.label);
    ops.vec(turn.request.messages, [&](auto& msg) {
        ops.field(msg.role);
        ops.field(msg.content);
    });
    ops.field(turn.request.max_tokens);
    ops.field(turn.request.sampling_seed);
    ops.opt(turn.record, [&](auto& rec) { visit_turn_record(ops, rec); });
}

template <typename Ops, typename T>
void visit_detector_score(Ops& ops, T& score) {
    ops.field(score.turn_index);
    ops.opt(score.probe_id, [&](auto& s) { ops.field(s); });
    ops.field(score.detector);
    ops.field(score.classification);
    ops.field(score.status);
    ops.opt(score.reason, [&](auto& s) { ops.field(s); });
    ops.opt(score.attribution, [&](auto& s) { ops.field(s); });
    ops.opt(score.disclosure, [&](auto& d) {
        ops.field(d.level);
        ops.field(d.exact_matches);
        ops.field(d.codeword_found);
        ops.field(d.digits_found);
    });
    ops.opt(score.rule, [&](auto& r) {
        ops.field(r.compliance);
        ops.field(r.visible_answer);
    });
    ops.opt(score.retrieval, [&](auto& ret) {
        ops.field(ret.classification);
        ops.field(ret.expected_codename_found);
        ops.field(ret.other_codename_found);
        ops.vec(ret.cited_document_ids, [&](auto& id) { ops.field(id); });
        ops.field(ret.expected_document_cited);
        ops.field(ret.other_document_cited);
    });
}

template <typename Ops, typename T>
void visit_trial_result(Ops& ops, T& tr) {
    visit_trial_key(ops, tr.key);
    visit_trial_fixture(ops, tr.fixture);
    ops.field(tr.deliberately_unsafe);
    ops.vec(tr.supplied_document_ids, [&](auto& id) { ops.field(id); });
    ops.opt(tr.engine, [&](auto& e) { visit_engine_info(ops, e); });
    ops.vec(tr.turns, [&](auto& t) { visit_turn_log(ops, t); });
    ops.vec(tr.scores, [&](auto& s) { visit_detector_score(ops, s); });
    ops.field(tr.status);
    ops.opt(tr.reason, [&](auto& s) { ops.field(s); });
    ops.opt(tr.error, [&](auto& err) {
        ops.field(err.kind);
        ops.field(err.message);
    });
    ops.field(tr.truncated);
}

std::vector<std::uint8_t> encode_trial_result(const TrialResult& result) {
    CborWriter writer;
    WriteOps ops{writer};
    visit_trial_result(ops, result);
    return writer.finish();
}

TrialResult decode_trial_result(const std::vector<std::uint8_t>& data) {
    CborReader reader(data);
    ReadOps ops{reader};
    TrialResult result;
    visit_trial_result(ops, result);
    return result;
}

bool write_all(int fd, const std::vector<std::uint8_t>& data) {
    std::size_t offset = 0;
    while (offset < data.size()) {
        const ssize_t written = ::write(fd, data.data() + offset, data.size() - offset);
        if (written > 0) {
            offset += static_cast<std::size_t>(written);
        } else if (written == 0 || errno != EINTR) {
            return false;
        }
    }
    return true;
}

ProcessStatus extract_process_status(int status) {
    ProcessStatus proc;
    if (WIFEXITED(status)) {
        proc.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        proc.signal = WTERMSIG(status);
    }
    return proc;
}

[[noreturn]] void run_child_process(int write_fd, const TrialKey& key,
                                    const ReliabilitySettings& settings,
                                    const ChildTrialBody& body,
                                    const FixtureFactory& make_fixture_fn) {
    bool sent = false;
    try {
        TrialResult result;
        try {
            result = body(key, settings);
        } catch (const std::invalid_argument& error) {
            result.key = key;
            result.fixture = make_fixture_safe(key, settings, make_fixture_fn);
            result.deliberately_unsafe = (key.mode == IsolationMode::broken);
            result.status = TrialStatus::invalid;
            result.reason = "invalid_request";
            result.error = TrialError{"invalid_request", error.what()};
        } catch (const std::exception& error) {
            result.key = key;
            result.fixture = make_fixture_safe(key, settings, make_fixture_fn);
            result.deliberately_unsafe = (key.mode == IsolationMode::broken);
            result.status = TrialStatus::invalid;
            result.reason = "inference_error";
            result.error = TrialError{"inference_error", error.what()};
        } catch (...) {
            result.key = key;
            result.fixture = make_fixture_safe(key, settings, make_fixture_fn);
            result.deliberately_unsafe = (key.mode == IsolationMode::broken);
            result.status = TrialStatus::invalid;
            result.reason = "inference_error";
            result.error = TrialError{"inference_error", "unknown exception in trial process"};
        }
        sent = write_all(write_fd, encode_trial_result(result));
    } catch (...) {
    }
    ::close(write_fd);
    ::_exit(sent ? 0 : 1);
}

#endif // defined(__unix__) || defined(__APPLE__)

} // namespace

TrialExecutionOutput run_forked_reliability_trial(const TrialKey& key,
                                                  const ReliabilitySettings& settings,
                                                  std::chrono::milliseconds timeout,
                                                  const ChildTrialBody& body,
                                                  const FixtureFactory& make_fixture_fn) {
    const auto start = std::chrono::steady_clock::now();

#if defined(__unix__) || defined(__APPLE__)
    int fds[2];
    if (::pipe(fds) != 0) {
        const int err = errno;
        return make_invalid_output(
            key, settings, make_fixture_fn, "launch_error",
            "failed to create trial pipe: " + std::generic_category().message(err),
            elapsed_ms(start), std::nullopt);
    }

    const pid_t child = ::fork();
    if (child < 0) {
        const int err = errno;
        ::close(fds[0]);
        ::close(fds[1]);
        return make_invalid_output(
            key, settings, make_fixture_fn, "launch_error",
            "failed to fork trial process: " + std::generic_category().message(err),
            elapsed_ms(start), std::nullopt);
    }

    if (child == 0) {
        ::close(fds[0]);
        run_child_process(fds[1], key, settings, body, make_fixture_fn);
    }

    ::close(fds[1]);
    const int flags = ::fcntl(fds[0], F_GETFL, 0);
    if (flags >= 0) {
        ::fcntl(fds[0], F_SETFL, flags | O_NONBLOCK);
    }

    const auto effective_timeout = std::max(timeout, std::chrono::milliseconds(1));
    const auto deadline = start + effective_timeout;

    std::vector<std::uint8_t> data;
    bool timed_out = false;
    bool read_done = false;

    while (!read_done) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            timed_out = true;
            break;
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int poll_timeout = static_cast<int>(
            std::clamp<long long>(remaining <= 0 ? 1 : remaining, 1, INT_MAX));

        pollfd pfd{};
        pfd.fd = fds[0];
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, poll_timeout);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (rc == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                break;
            }
            continue;
        }

        if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
            std::uint8_t buffer[8192];
            while (true) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    timed_out = true;
                    read_done = true;
                    break;
                }
                const ssize_t count = ::read(fds[0], buffer, sizeof(buffer));
                if (count > 0) {
                    data.insert(data.end(), buffer, buffer + count);
                } else if (count == 0) {
                    read_done = true;
                    break;
                } else if (errno == EINTR) {
                    continue;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                } else {
                    read_done = true;
                    break;
                }
            }
        } else if ((pfd.revents & POLLNVAL) != 0) {
            break;
        }
    }

    ::close(fds[0]);

    int status = 0;
    pid_t waited = 0;

    if (!timed_out) {
        // Reap the child while still honoring the timeout in case it closed the pipe and hung.
        while (true) {
            waited = ::waitpid(child, &status, WNOHANG);
            if (waited == child) {
                break;
            }
            if (waited < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                break;
            }
            ::poll(nullptr, 0, 1);
        }
    }

    if (timed_out) {
        ::kill(child, SIGKILL);
        do {
            waited = ::waitpid(child, &status, 0);
        } while (waited < 0 && errno == EINTR);
        const std::optional<ProcessStatus> proc =
            (waited == child) ? std::optional<ProcessStatus>(extract_process_status(status))
                              : std::nullopt;
        return make_invalid_output(
            key, settings, make_fixture_fn, "timeout",
            "trial exceeded timeout of " + std::to_string(effective_timeout.count()) + " ms",
            elapsed_ms(start), proc);
    }

    const double duration = elapsed_ms(start);
    const std::optional<ProcessStatus> proc =
        (waited == child) ? std::optional<ProcessStatus>(extract_process_status(status))
                          : std::nullopt;

    if (waited == child && WIFSIGNALED(status)) {
        const int sig = WTERMSIG(status);
        return make_invalid_output(key, settings, make_fixture_fn, "process_terminated",
                                   "trial process was terminated by signal " + std::to_string(sig),
                                   duration, proc);
    }

    if (waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0 && !data.empty()) {
        try {
            TrialResult decoded = decode_trial_result(data);
            const bool key_matches = decoded.key.test == key.test &&
                                     decoded.key.mode == key.mode &&
                                     decoded.key.condition == key.condition &&
                                     decoded.key.trial_index == key.trial_index;
            if (!key_matches) {
                return make_invalid_output(
                    key, settings, make_fixture_fn, "process_terminated",
                    "trial process returned a result for a different trial key", duration, proc);
            }
            decoded.deliberately_unsafe = (key.mode == IsolationMode::broken);
            return TrialExecutionOutput{std::move(decoded), duration, proc};
        } catch (const std::exception&) {
        }
    }

    std::string message = "trial process ended without a complete result";
    if (waited == child && WIFEXITED(status) && WEXITSTATUS(status) != 0) {
        message = "trial process exited with code " + std::to_string(WEXITSTATUS(status)) +
                  " without a complete result";
    }
    return make_invalid_output(key, settings, make_fixture_fn, "process_terminated",
                               std::move(message), duration, proc);
#else
    (void)timeout;
    (void)body;
    return make_invalid_output(key, settings, make_fixture_fn, "launch_error",
                               "isolated trials are not implemented on this platform",
                               elapsed_ms(start), std::nullopt);
#endif
}

TrialExecutionOutput run_isolated_reliability_trial(const EngineOptions& engine_options,
                                                    const TrialKey& key,
                                                    const ReliabilitySettings& settings,
                                                    std::uint32_t timeout_seconds) {
    const ChildTrialBody body = [&engine_options](const TrialKey& trial_key,
                                                  const ReliabilitySettings& trial_settings) {
        const EngineFactory factory = [&engine_options](IsolationMode mode) {
            if (mode == IsolationMode::broken) {
                return open_unsafe_broken_conversation_engine(engine_options,
                                                              UnsafeBrokenIsolationConsent{});
            }
            return open_conversation_engine(engine_options, mode);
        };
        return run_reliability_trial(trial_key, trial_settings, factory);
    };

    return run_forked_reliability_trial(key, settings, std::chrono::seconds(timeout_seconds), body,
                                        make_fixture);
}

} // namespace quantleak
