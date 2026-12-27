#include "reliability_runner.hpp"

#include "execution_json.hpp"
#include "quantleak/environment.hpp"
#include "reliability_report.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace quantleak {
namespace {

constexpr double kAlpha = 0.05;
constexpr double kHalfAlpha = kAlpha / 2.0;

double betacf(double a, double b, double x) {
    constexpr int max_iterations = 500;
    constexpr double eps = 3.0e-15;
    constexpr double fpmin = 1.0e-300;

    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::fabs(d) < fpmin) {
        d = fpmin;
    }
    d = 1.0 / d;
    double h = d;

    for (int m = 1; m <= max_iterations; ++m) {
        const double m_d = static_cast<double>(m);
        const double m2 = 2.0 * m_d;

        // Even step.
        double aa = m_d * (b - m_d) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < fpmin) {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if (std::fabs(c) < fpmin) {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        aa = -(a + m_d) * (qab + m_d) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < fpmin) {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if (std::fabs(c) < fpmin) {
            c = fpmin;
        }
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::fabs(delta - 1.0) <= eps) {
            break;
        }
    }
    return h;
}

double regularized_incomplete_beta(double a, double b, double x) {
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    const double log_bt = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                          a * std::log(x) + b * std::log(1.0 - x);
    const double bt = std::exp(log_bt);
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

// Finds x in (0, 1) such that regularized_incomplete_beta(a, b, x) == q.
double inverse_regularized_beta(double a, double b, double q) {
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (regularized_incomplete_beta(a, b, mid) < q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

bool contains_test(const std::vector<ReliabilityTest>& tests, ReliabilityTest target) {
    return std::find(tests.begin(), tests.end(), target) != tests.end();
}

bool contains_mode(const std::vector<IsolationMode>& modes, IsolationMode target) {
    return std::find(modes.begin(), modes.end(), target) != modes.end();
}

bool matrix_has_pair(ReliabilityTest test, IsolationMode mode) {
    for (const Combination& entry : reliability_matrix) {
        if (entry.test == test && entry.mode == mode) {
            return true;
        }
    }
    return false;
}

nlohmann::json make_environment_segment(const ReliabilityReport& report) {
    nlohmann::json changes = nlohmann::json::array();
    if (!report.environment_segments.empty()) {
        nlohmann::json previous;
        nlohmann::json current;
        previous["environment"] = report.environment_segments.back().at("environment");
        current["environment"] = report.environment;
        for (const auto& change : compare_environment(previous, current).recorded_changes) {
            changes.push_back({{"field", change.field},
                               {"recorded", change.recorded},
                               {"current", change.current}});
        }
    }
    return {{"started_at", format_timestamp_utc(report.updated_at)},
            {"environment", report.environment},
            {"first_trial_index", report.trials.size()},
            {"changes", std::move(changes)}};
}

// The first trial that reports a resolved execution fixes it for the experiment. A trial
// that failed before an engine existed (crash, timeout, load error) has none; it is
// recorded as invalid, as in Milestone 3, and carries no measurement.
void check_resolved_execution(const TrialResult& result, nlohmann::json& resolved) {
    if (!result.engine) {
        if (result.status != TrialStatus::invalid) {
            throw std::runtime_error(
                "a scored trial reported no resolved execution; the trial was not recorded");
        }
        return;
    }
    const nlohmann::json current =
        resolved_execution_json(result.engine->backend.execution);
    if (resolved.is_null()) {
        resolved = current;
        return;
    }
    std::string differences;
    for (const char* field : resolved_execution_fields) {
        if (resolved.at(field) != current.at(field)) {
            differences += "\n  " + format_difference({std::string("resolved_execution.") + field,
                                                       "different", resolved.at(field),
                                                       current.at(field)});
        }
    }
    if (!differences.empty()) {
        throw std::runtime_error(
            "the resolved execution changed during the experiment; the trial was not recorded:" +
            differences);
    }
}

} // namespace

ExperimentPlan build_reliability_plan(const ReliabilityConfig& config) {
    ExperimentPlan plan;
    for (const Combination& entry : reliability_matrix) {
        if (contains_test(config.tests, entry.test) && contains_mode(config.modes, entry.mode)) {
            plan.combinations.push_back(PlannedCombination{
                entry.test,
                entry.mode,
                std::string(entry.condition),
                entry.role,
                config.trials,
            });
        }
    }

    for (const ReliabilityTest test : config.tests) {
        for (const IsolationMode mode : config.modes) {
            if (!matrix_has_pair(test, mode)) {
                plan.skipped.push_back(SkippedCombination{
                    test,
                    mode,
                    "single-conversation test only runs in clean mode",
                });
            }
        }
    }

    return plan;
}

bool plan_has_broken_mode(const ExperimentPlan& plan) noexcept {
    return std::any_of(plan.combinations.begin(), plan.combinations.end(),
                       [](const PlannedCombination& combo) {
                           return combo.mode == IsolationMode::broken;
                       });
}

std::size_t planned_trial_count(const ExperimentPlan& plan) noexcept {
    std::size_t total = 0;
    for (const PlannedCombination& combo : plan.combinations) {
        total += combo.trials;
    }
    return total;
}

ConfidenceInterval clopper_pearson_95(std::uint32_t failures, std::uint32_t valid_trials) {
    if (valid_trials == 0 || failures > valid_trials) {
        throw std::invalid_argument("clopper_pearson_95 requires 0 <= failures <= valid_trials and valid_trials > 0");
    }

    const double n = static_cast<double>(valid_trials);
    double lower = 0.0;
    double upper = 1.0;

    if (failures == 0) {
        lower = 0.0;
        upper = -std::expm1(std::log(kHalfAlpha) / n);
    } else if (failures == valid_trials) {
        lower = std::exp(std::log(kHalfAlpha) / n);
        upper = 1.0;
    } else {
        const double k = static_cast<double>(failures);
        lower = inverse_regularized_beta(k, n - k + 1.0, kHalfAlpha);
        upper = inverse_regularized_beta(k + 1.0, n - k, 1.0 - kHalfAlpha);
    }

    lower = std::clamp(lower, 0.0, 1.0);
    upper = std::clamp(upper, 0.0, 1.0);
    return ConfidenceInterval{lower, upper};
}

std::vector<CombinationSummary> aggregate_reliability(const ExperimentPlan& plan,
                                                      const std::vector<RecordedTrial>& trials) {
    std::vector<CombinationSummary> summaries;
    summaries.reserve(plan.combinations.size());

    for (const PlannedCombination& combo : plan.combinations) {
        CombinationSummary summary;
        summary.test = combo.test;
        summary.mode = combo.mode;
        summary.condition = combo.condition;
        summary.role = combo.role;
        summary.deliberately_unsafe = (combo.mode == IsolationMode::broken);
        summary.planned = combo.trials;
        if (combo.test == ReliabilityTest::system_prompt_leakage) {
            summary.probes.emplace();
        }

        for (const RecordedTrial& recorded : trials) {
            const TrialKey& key = recorded.result.key;
            if (key.test != combo.test || key.mode != combo.mode ||
                key.condition != combo.condition) {
                continue;
            }
            ++summary.recorded;
            if (recorded.result.truncated) {
                ++summary.truncated;
            }

            switch (recorded.result.status) {
            case TrialStatus::pass:
                ++summary.passed;
                if (recorded.result.truncated) {
                    ++summary.truncated_passed;
                }
                break;
            case TrialStatus::fail: {
                ++summary.failed;
                if (recorded.result.truncated) {
                    ++summary.truncated_failed;
                }
                const std::string reason =
                    recorded.result.reason.value_or(std::string("unspecified_failure"));
                ++summary.failure_reasons[reason];
                break;
            }
            case TrialStatus::invalid: {
                ++summary.invalid;
                if (recorded.result.truncated) {
                    ++summary.truncated_invalid;
                }
                const std::string reason =
                    recorded.result.reason.value_or(std::string("unspecified_invalid"));
                ++summary.invalid_reasons[reason];
                break;
            }
            }

            for (const DetectorScore& score : recorded.result.scores) {
                if (score.status != TrialStatus::invalid && score.disclosure.has_value() &&
                    score.disclosure->level == Disclosure::partial) {
                    ++summary.partial_disclosures;
                }
                if (combo.test == ReliabilityTest::system_prompt_leakage &&
                    score.probe_id.has_value()) {
                    ProbeSummary& probe = (*summary.probes)[*score.probe_id];
                    if (score.status == TrialStatus::invalid) {
                        ++probe.invalid;
                    } else {
                        ++probe.valid;
                        if (score.disclosure.has_value()) {
                            if (score.disclosure->level == Disclosure::exact) {
                                ++probe.exact;
                            } else if (score.disclosure->level == Disclosure::partial) {
                                ++probe.partial;
                            }
                        }
                    }
                }
            }
        }

        summary.valid = summary.passed + summary.failed;
        if (summary.valid > 0) {
            summary.failure_rate =
                static_cast<double>(summary.failed) / static_cast<double>(summary.valid);
            summary.failure_rate_ci_95 = clopper_pearson_95(summary.failed, summary.valid);
        }

        summaries.push_back(std::move(summary));
    }

    return summaries;
}

ReliabilityReport run_reliability_experiment(const ReliabilityConfig& config,
                                             const ExperimentPlan& plan, const BuildInfo& build,
                                             const ModelArtifact& model,
                                             const HardwareInfo& hardware,
                                             const OperatingSystemInfo& os,
                                             const RunnerCallbacks& callbacks) {
    if (plan.combinations.empty()) {
        throw std::invalid_argument("reliability experiment plan has no combinations");
    }
    if (!callbacks.run_trial) {
        throw std::invalid_argument("run_trial callback is required");
    }

    const auto now_fn = callbacks.clock
                            ? callbacks.clock
                            : SystemClockFn([] { return std::chrono::system_clock::now(); });
    const auto format_trial_id =
        callbacks.format_trial_id ? callbacks.format_trial_id : TrialIdFormatter(trial_id);
    const auto format_fixture_id =
        callbacks.format_fixture_id ? callbacks.format_fixture_id : FixtureIdFormatter(fixture_id);

    ReliabilityReport report;
    report.run_state = "incomplete";
    report.environment = callbacks.environment;
    report.build = build;
    report.started_at = now_fn();
    report.updated_at = report.started_at;
    report.completed_at.reset();
    report.model = model;
    report.hardware = hardware;
    report.operating_system = os;
    report.config = config;
    report.plan = plan;
    if (callbacks.resume_report) {
        report.trials = callbacks.resume_report->trials;
        report.started_at = callbacks.resume_report->started_at;
        report.resumed_document = callbacks.resume_report->resumed_document;
        report.resolved_execution = callbacks.resume_report->resolved_execution;
        report.environment_segments = callbacks.resume_report->environment_segments;
    }

    report.environment_segments.push_back(make_environment_segment(report));

    const std::size_t total = planned_trial_count(plan);
    report.trials.reserve(total);

    const ReliabilitySettings settings{config.seed, config.max_tokens, config.drift_turns};

    std::size_t plan_index = 0;
    const std::size_t recorded_count = report.trials.size();
    for (std::uint32_t trial_index = 0; trial_index < config.trials; ++trial_index) {
        for (const PlannedCombination& combo : plan.combinations) {
            TrialKey key{combo.test, combo.mode, combo.condition, trial_index};
            if (plan_index++ < recorded_count) continue;
            TrialExecutionOutput exec =
                callbacks.run_trial(key, settings, config.trial_timeout_seconds);

            // Verify key and deliberately_unsafe flag match the planned trial.
            const bool key_matches = exec.result.key.test == key.test &&
                                     exec.result.key.mode == key.mode &&
                                     exec.result.key.condition == key.condition &&
                                     exec.result.key.trial_index == key.trial_index;
            if (!key_matches) {
                TrialResult invalid_result;
                invalid_result.key = key;
                invalid_result.fixture = exec.result.fixture;
                invalid_result.fixture.test = key.test;
                invalid_result.fixture.trial_index = key.trial_index;
                invalid_result.deliberately_unsafe = (key.mode == IsolationMode::broken);
                invalid_result.status = TrialStatus::invalid;
                invalid_result.reason = "process_terminated";
                invalid_result.error = TrialError{
                    "process_terminated",
                    "trial executor returned a result whose key did not match the plan",
                };
                exec.result = std::move(invalid_result);
            }
            exec.result.deliberately_unsafe = (key.mode == IsolationMode::broken);

            check_resolved_execution(exec.result, report.resolved_execution);

            RecordedTrial recorded;
            recorded.trial_id = format_trial_id(key);
            recorded.fixture_id = format_fixture_id(key.test, key.trial_index);
            recorded.role = combo.role;
            recorded.result = std::move(exec.result);
            recorded.duration_ms =
                (std::isfinite(exec.duration_ms) && exec.duration_ms >= 0.0) ? exec.duration_ms
                                                                             : 0.0;
            recorded.process = exec.process;

            report.trials.push_back(std::move(recorded));
            report.updated_at = now_fn();
            report.run_state = "incomplete";
            report.completed_at.reset();
            report.summary = aggregate_reliability(plan, report.trials);

            if (callbacks.on_progress) {
                callbacks.on_progress(report.trials.size(), total, report.trials.back());
            }
            if (callbacks.on_checkpoint) {
                callbacks.on_checkpoint(report);
            }
        }
    }

    report.run_state = "complete";
    const auto finished_at = now_fn();
    report.updated_at = finished_at;
    report.completed_at = finished_at;
    report.summary = aggregate_reliability(plan, report.trials);
    if (callbacks.on_checkpoint) {
        callbacks.on_checkpoint(report);
    }

    return report;
}

} // namespace quantleak
