#ifndef QUANTLEAK_BENCHMARK_CLI_HPP
#define QUANTLEAK_BENCHMARK_CLI_HPP

#include "quantleak/benchmark.hpp"
#include "quantleak/report.hpp"

#include <filesystem>
#include <functional>
#include <iosfwd>
#include <string_view>

namespace quantleak {

struct BenchmarkServices {
    TrialRunner run_trial;
    std::function<ModelArtifact(const std::filesystem::path&)> inspect_model;
    std::function<HardwareInfo()> hardware;
    std::function<OperatingSystemInfo()> operating_system;
    std::function<void(const std::filesystem::path&, std::string_view)> write_file;
    // JSON text for BenchmarkReport::environment_json. Empty: capture_environment.
    std::function<std::string(const BuildInfo&, const HardwareInfo&, const OperatingSystemInfo&,
                              const ExecutionOptions&)>
        environment = {};
};

// argv is the full process argument vector, with "benchmark" at index 1.
int run_benchmark_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err,
                      const BenchmarkServices& services);

// Uses the real services.
int run_benchmark_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err);

} // namespace quantleak

#endif
