// Without arguments, runs checks that need no model weights.
// With the verified Qwen3-0.6B GGUF as argv[1], runs only the real-model checks.

#include "quantleak/inference.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>

namespace {

namespace fs = std::filesystem;
using quantleak::GenerationOptions;
using quantleak::GenerationResult;
using quantleak::MeasuredGeneration;
using quantleak::StopReason;

int failures = 0;

void check(bool condition, std::string_view name) {
    std::cout << (condition ? "ok   " : "FAIL ") << name << '\n';
    if (!condition) {
        ++failures;
    }
}

// Returns the message of the expected exception, or an empty string.
template <typename Expected>
std::string check_throws(const std::function<void()>& action, std::string_view name) {
    try {
        action();
        std::cout << "  no exception\n";
    } catch (const Expected& error) {
        check(true, name);
        return error.what();
    } catch (const std::exception& error) {
        std::cout << "  unexpected " << typeid(error).name() << ": " << error.what() << '\n';
    }
    check(false, name);
    return {};
}

void run_model_free_checks() {
    GenerationOptions options;
    options.model_path = "quantleak-missing-directory/missing.gguf";
    options.prompt = "Hello";

    int calls = 0;
    const auto measure = [&] {
        (void)quantleak::generate_measured(options, [&] { ++calls; });
    };
    const auto generate = [&] { (void)quantleak::generate(options); };

    options.threads = quantleak::max_threads + 1;
    const std::string message =
        check_throws<std::invalid_argument>(measure, "threads above maximum");
    check(message.find(std::to_string(quantleak::max_threads)) != std::string::npos,
          "threads diagnostic states the maximum");
    check_throws<std::invalid_argument>(generate, "threads above maximum in generate");
    options.threads = UINT32_MAX;
    check_throws<std::invalid_argument>(measure, "threads beyond the signed range");

    // Accepted thread counts reach the missing-model error.
    for (const std::uint32_t threads : {0U, 1U, quantleak::max_threads}) {
        options.threads = threads;
        check_throws<std::runtime_error>(measure,
                                         std::to_string(threads) + " threads with missing model");
    }

    options.prompt.clear();
    check_throws<std::invalid_argument>(measure, "other options are validated");
    check(calls == 0, "callback is not called on failure");
}

#ifdef __linux__
bool is_mapped(const fs::path& file) {
    const std::string name = fs::canonical(file).string();
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) {
        if (line.ends_with(name)) {
            return true;
        }
    }
    return false;
}
#endif

void check_full_generation(const GenerationOptions& options) {
    int calls = 0;
    bool resident = true;
    const auto start = std::chrono::steady_clock::now();
    const MeasuredGeneration measured = quantleak::generate_measured(options, [&] {
        ++calls;
#ifdef __linux__
        resident = is_mapped(options.model_path);
#endif
    });
    const auto wall = std::chrono::steady_clock::now() - start;

    check(calls == 1, "callback is called once");
    check(resident, "model is resident during the callback");
#ifdef __linux__
    check(!is_mapped(options.model_path), "model is released on return");
#endif

    const auto& timings = measured.timings;
    const auto zero = std::chrono::nanoseconds::zero();
    check(timings.model_load > zero && timings.tokenization > zero &&
              timings.context_setup > zero && timings.prompt_evaluation > zero,
          "load, tokenization, setup and prompt durations are positive");
    const auto before_sampling =
        timings.tokenization + timings.context_setup + timings.prompt_evaluation;
    check(timings.model_load + before_sampling <= wall, "phases fit in the wall time");
    check(timings.time_to_first_token && *timings.time_to_first_token >= before_sampling,
          "time to first token covers tokenization, setup and prompt evaluation");
    check(timings.generation && *timings.generation > zero, "generation duration is positive");
    check(timings.time_to_first_token && timings.generation &&
              timings.model_load + *timings.time_to_first_token + *timings.generation <= wall,
          "generation follows the first token within the wall time");

    const GenerationResult plain = quantleak::generate(options);
    check(!plain.text.empty() && measured.output.text == plain.text &&
              measured.output.generated_tokens == plain.generated_tokens &&
              measured.output.stop_reason == plain.stop_reason,
          "same output as generate");
    check(measured.output.generated_tokens > 1 &&
              measured.output.generated_tokens <= options.max_tokens,
          "generated token count within limit");
    check(measured.threads > 0 && measured.batch_threads > 0, "default thread counts reported");

    check(measured.model.name && !measured.model.name->empty() &&
              measured.model.name->find('\0') == std::string::npos,
          "model name reported");
    check(measured.model.architecture == "qwen3", "model architecture");
    check(measured.model.quantization == "Q8_0", "model quantization");
    check(measured.backend.name == "cpu", "backend name");
    check(measured.backend.gpu_offload_supported ==
              quantleak::backend_compiled(quantleak::Backend::cuda),
          "GPU offload support matches the build");
    check(measured.backend.system_info.find("CPU") != std::string::npos, "system info reported");
}

void check_one_token(const GenerationOptions& options) {
    GenerationOptions one = options;
    one.max_tokens = 1;
    one.threads = 3;
    const MeasuredGeneration measured = quantleak::generate_measured(one);
    check(measured.output.generated_tokens == 1 &&
              measured.output.stop_reason == StopReason::token_limit,
          "one-token limit without a callback");
    check(measured.timings.time_to_first_token.has_value(), "one token has a time to first token");
    check(!measured.timings.generation, "one token has no generation duration");
    check(measured.threads == 3 && measured.batch_threads == 3, "thread override reported");

    // The capacity check is exact, which pins the reported prompt token count.
    one.context_length = measured.prompt_tokens + 1;
    check(quantleak::generate_measured(one).prompt_tokens == measured.prompt_tokens,
          "prompt and output exactly fill the context");
    --one.context_length;
    const std::string message = check_throws<std::invalid_argument>(
        [&] { (void)quantleak::generate_measured(one); }, "one token over the context");
    check(message.find("prompt (" + std::to_string(measured.prompt_tokens) + " tokens)") !=
              std::string::npos,
          "capacity diagnostic states the prompt tokens");
    check(message.find("context length " + std::to_string(one.context_length)) !=
              std::string::npos,
          "capacity diagnostic states the context length");
    check(message.find("trained") == std::string::npos,
          "capacity diagnostic omits a trained limit that does not apply");
}

void check_callback_exception(const GenerationOptions& options) {
    struct CallbackError : std::exception {
        const char* what() const noexcept override { return "callback"; }
    };
    GenerationOptions one = options;
    one.max_tokens = 1;
    check_throws<CallbackError>(
        [&] { (void)quantleak::generate_measured(one, [] { throw CallbackError(); }); },
        "callback exception propagates unchanged");
}

void run_model_checks(const fs::path& model) {
    GenerationOptions options;
    options.model_path = model;
    options.prompt = "Name three primary colors in one short sentence. /no_think";
    check_full_generation(options);
    check_one_token(options);
    check_callback_exception(options);
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "usage: " << argv[0] << " [MODEL]\n";
        return 2;
    }
    try {
        if (argc == 2) {
            run_model_checks(argv[1]);
        } else {
            run_model_free_checks();
        }
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    return 0;
}
