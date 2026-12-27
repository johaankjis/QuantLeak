// Replaces the inference library with a fake that selects its behavior by prompt.

#include "../check.hpp"
#include "quantleak/benchmark.hpp"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using namespace quantleak;
using namespace std::chrono_literals;

int calls = 0;

MeasuredGeneration full_generation() {
    MeasuredGeneration generation;
    generation.output = {"<think>\n\n</think>\n\nHi", 6, StopReason::token_limit};
    generation.prompt_tokens = 7;
    generation.threads = 3;
    generation.batch_threads = 4;
    generation.timings = {1ns, 2ns, 3ns, 4ns, 5ns, 6ns};
    generation.model = {"name", "architecture", "Q8_0"};
    generation.backend = {"cpu", true, "AVX2 = 1"};
    return generation;
}

TrialOutcome run(const std::string& prompt) {
    GenerationOptions options;
    options.prompt = prompt;
    return run_isolated_trial(options);
}

bool fails(const std::string& prompt, FailureKind kind, const std::string& message) {
    const TrialOutcome outcome = run(prompt);
    const auto* failure = std::get_if<TrialFailure>(&outcome);
    return failure != nullptr && failure->kind == kind && failure->message == message;
}

} // namespace

namespace quantleak {

MeasuredGeneration generate_measured(const GenerationOptions& options,
                                     const std::function<void()>& before_release) {
    ++calls;
    MeasuredGeneration generation = full_generation();
    if (options.prompt == "minimal") {
        generation.timings.time_to_first_token.reset();
        generation.timings.generation.reset();
        generation.model = {};
        generation.output = {"", 0, StopReason::end_of_generation};
    } else if (options.prompt == "bytes") {
        generation.output.text = std::string("a\0\xe2\x82", 4);
    } else if (options.prompt == "large") {
        generation.output.text.assign(1 << 20, 'x');
    } else if (options.prompt == "calls") {
        generation.prompt_tokens = static_cast<std::uint32_t>(calls);
    } else if (options.prompt == "invalid") {
        throw std::invalid_argument("bad request");
    } else if (options.prompt == "error") {
        throw std::runtime_error("bad \xff model");
    } else if (options.prompt == "unknown") {
        throw 1;
    } else if (options.prompt == "kill") {
        std::raise(SIGKILL);
    } else if (options.prompt == "exit") {
        _exit(3);
    } else if (options.prompt == "silent") {
        _exit(0);
    }
    before_release();
    return generation;
}

} // namespace quantleak

int main() {
    const TrialOutcome outcome = run("full");
    const auto* success = std::get_if<TrialSuccess>(&outcome);
    check(success != nullptr, "successful trial");
    if (success == nullptr) {
        return finish();
    }
    const MeasuredGeneration& actual = success->generation;
    const MeasuredGeneration expected = full_generation();
    check(actual.output.text == expected.output.text && actual.output.generated_tokens == 6 &&
              actual.output.stop_reason == StopReason::token_limit,
          "output crosses the process boundary");
    check(actual.prompt_tokens == 7 && actual.threads == 3 && actual.batch_threads == 4, "counts");
    check(actual.timings.model_load == 1ns && actual.timings.tokenization == 2ns &&
              actual.timings.context_setup == 3ns && actual.timings.prompt_evaluation == 4ns &&
              actual.timings.time_to_first_token == 5ns && actual.timings.generation == 6ns,
          "timings");
    check(actual.model.name == "name" && actual.model.architecture == "architecture" &&
              actual.model.quantization == "Q8_0" && actual.backend.name == "cpu" &&
              actual.backend.gpu_offload_supported && actual.backend.system_info == "AVX2 = 1",
          "metadata");
    check(success->total > 0ns, "total duration is measured");
    check(success->memory.before.status == Availability::available &&
              success->memory.loaded.status == Availability::available &&
              success->memory.peak_resident >= success->memory.loaded.resident,
          "memory is read in the trial process");
    check(success->memory.gpu.status == Availability::unsupported && !success->memory.gpu.peak_used,
          "CPU trial has no VRAM value");

    const auto minimal = std::get<TrialSuccess>(run("minimal")).generation;
    check(!minimal.timings.time_to_first_token && !minimal.timings.generation &&
              !minimal.model.name && !minimal.model.architecture && minimal.output.text.empty() &&
              minimal.output.stop_reason == StopReason::end_of_generation,
          "absent values stay absent");
    check(std::get<TrialSuccess>(run("bytes")).generation.output.text ==
              std::string("a\0\xe2\x82", 4),
          "NUL and invalid UTF-8 are preserved");
    check(std::get<TrialSuccess>(run("large")).generation.output.text ==
              std::string(1 << 20, 'x'),
          "output larger than the pipe buffer");

    check(std::get<TrialSuccess>(run("calls")).generation.prompt_tokens == 1 &&
              std::get<TrialSuccess>(run("calls")).generation.prompt_tokens == 1 && calls == 0,
          "process state does not reach another trial or the parent");

    // The parent's own peak must not leak into a trial's peak.
    std::vector<char> large(256U << 20, 1);
    const auto parent_peak = read_process_memory().peak_resident;
    check(large[large.size() / 2] == 1 && parent_peak > 256U << 20, "parent peak is large");
    std::vector<char>().swap(large);
    const auto child_peak = std::get<TrialSuccess>(run("full")).memory.peak_resident;
    check(child_peak && *child_peak < 200U << 20, "peak RSS excludes the parent's earlier peak");

    check(fails("invalid", FailureKind::invalid_request, "bad request"), "invalid request");
    check(fails("error", FailureKind::inference_error, "bad \xff model"), "inference error");
    check(fails("unknown", FailureKind::inference_error, "unknown exception"),
          "non-standard exception");

    const auto killed = std::get<TrialFailure>(run("kill"));
    check(killed.kind == FailureKind::process_terminated && killed.signal == SIGKILL &&
              !killed.exit_code,
          "terminating signal");
    const auto exited = std::get<TrialFailure>(run("exit"));
    check(exited.kind == FailureKind::process_terminated && exited.exit_code == 3 && !exited.signal,
          "nonzero exit");
    const auto silent = std::get<TrialFailure>(run("silent"));
    check(silent.kind == FailureKind::process_terminated && silent.exit_code == 0,
          "clean exit without a result");
    check(std::holds_alternative<TrialSuccess>(run("full")), "a crash does not affect later trials");

    errno = 0;
    check(waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD, "no child is left behind");

    rlimit limit{};
    getrlimit(RLIMIT_NOFILE, &limit);
    const rlimit original = limit;
    limit.rlim_cur = 16;
    setrlimit(RLIMIT_NOFILE, &limit);
    bool all = true;
    for (int i = 0; i < 20; ++i) {
        all = all && std::holds_alternative<TrialSuccess>(run("full"));
    }
    check(all, "descriptors are closed after each trial");
    limit.rlim_cur = 3;
    setrlimit(RLIMIT_NOFILE, &limit);
    check(std::get<TrialFailure>(run("full")).kind == FailureKind::launch_error, "launch error");
    setrlimit(RLIMIT_NOFILE, &original);
    return finish();
}
