#ifndef QUANTLEAK_RELIABILITY_ISOLATION_HPP
#define QUANTLEAK_RELIABILITY_ISOLATION_HPP

#include "reliability_runner.hpp"

#include <chrono>
#include <cstdint>
#include <functional>

namespace quantleak {

using ChildTrialBody = std::function<TrialResult(const TrialKey&, const ReliabilitySettings&)>;
using FixtureFactory =
    std::function<TrialFixture(ReliabilityTest, std::uint32_t, const ReliabilitySettings&)>;

// Runs body inside an isolated child process with a strict timeout.
// On timeout, SIGKILLs and reaps the child and records an invalid "timeout" trial
// using make_fixture_fn in the parent. Crashes record "process_terminated";
// fork/pipe failures record "launch_error".
[[nodiscard]] TrialExecutionOutput
run_forked_reliability_trial(const TrialKey& key, const ReliabilitySettings& settings,
                             std::chrono::milliseconds timeout, const ChildTrialBody& body,
                             const FixtureFactory& make_fixture_fn);

// Real-engine isolated trial runner compiled into the quantleak executable.
[[nodiscard]] TrialExecutionOutput
run_isolated_reliability_trial(const EngineOptions& engine_options, const TrialKey& key,
                               const ReliabilitySettings& settings, std::uint32_t timeout_seconds);

} // namespace quantleak

#endif
