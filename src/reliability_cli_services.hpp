#ifndef QUANTLEAK_RELIABILITY_CLI_SERVICES_HPP
#define QUANTLEAK_RELIABILITY_CLI_SERVICES_HPP

#include "reliability_cli.hpp"
#include "reliability_runner.hpp"

#include "quantleak/environment.hpp"

#include <filesystem>
#include <functional>
#include <iosfwd>
#include <string_view>

namespace quantleak {

struct ReliabilityServices {
    std::function<TrialExecutionOutput(const EngineOptions&, const TrialKey&,
                                       const ReliabilitySettings&, std::uint32_t timeout_seconds)>
        run_trial;
    std::function<ModelArtifact(const std::filesystem::path&)> inspect_model;
    std::function<HardwareInfo()> hardware;
    std::function<OperatingSystemInfo()> operating_system;
    std::function<void(const std::filesystem::path&, std::string_view)> write_file;
    std::function<std::optional<std::string>(const std::filesystem::path&)> read_file;
    TrialIdFormatter format_trial_id;
    FixtureIdFormatter format_fixture_id;
    SystemClockFn clock;
    EnvironmentCapture environment; // empty: capture_environment
};

// Services-injected overload for unit tests.
int run_reliability_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err,
                        const ReliabilityServices& services);

} // namespace quantleak

#endif
