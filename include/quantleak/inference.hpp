#ifndef QUANTLEAK_INFERENCE_HPP
#define QUANTLEAK_INFERENCE_HPP

#include "quantleak/execution.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace quantleak {

inline constexpr std::uint32_t max_context_length = 32768;
inline constexpr std::uint32_t max_seed = UINT32_MAX - 1;
inline constexpr std::uint32_t max_threads = 512;

// Non-thinking sampling settings published for Qwen3, the development model.
inline constexpr std::int32_t sampling_top_k = 20;
inline constexpr float sampling_top_p = 0.8F;
inline constexpr float sampling_temperature = 0.7F;

struct GenerationOptions {
    std::filesystem::path model_path;
    std::string prompt;
    std::uint32_t max_tokens = 64;
    std::uint32_t seed = 42;
    std::uint32_t context_length = 2048;
    std::uint32_t threads = 0; // 0 selects the llama.cpp default
    ExecutionOptions execution; // defaults to the CPU backend
};

enum class StopReason {
    end_of_generation,
    token_limit,
};

struct GenerationResult {
    std::string text;
    std::uint32_t generated_tokens = 0;
    StopReason stop_reason = StopReason::end_of_generation;
};

// Runs one generation with a fresh context and sampler.
// Throws std::invalid_argument for invalid options, including a prompt that
// leaves insufficient room for the requested output, or std::runtime_error
// on model loading, template application, or inference failure.
[[nodiscard]] GenerationResult generate(const GenerationOptions& options);

// Durations between the boundaries defined in docs/milestones/m2-contract.md.
struct InferenceTimings {
    std::chrono::nanoseconds model_load{};
    std::chrono::nanoseconds tokenization{};
    std::chrono::nanoseconds context_setup{};
    std::chrono::nanoseconds prompt_evaluation{};
    std::optional<std::chrono::nanoseconds> time_to_first_token; // empty without a generated token
    std::optional<std::chrono::nanoseconds> generation;          // empty below two generated tokens
};

struct ModelMetadata {
    std::optional<std::string> name;         // GGUF general.name
    std::optional<std::string> architecture; // GGUF general.architecture
    std::string quantization;                // llama.cpp name of the GGUF file type
};

struct BackendMetadata {
    std::string name; // "cpu", or the lowercase registry name of the GPU backend in use
    bool gpu_offload_supported = false;
    std::string system_info; // llama_print_system_info
    ExecutionReport execution; // how this generation actually executed
};

struct MeasuredGeneration {
    GenerationResult output;
    std::uint32_t prompt_tokens = 0; // after applying the chat template
    std::uint32_t threads = 0;       // effective generation thread count
    std::uint32_t batch_threads = 0; // effective prompt processing thread count
    InferenceTimings timings;
    ModelMetadata model;
    BackendMetadata backend;
};

// Behaves like generate and also reports measurements. before_release, when
// set, runs once after the last timed boundary while the model and context are
// still resident.
[[nodiscard]] MeasuredGeneration
generate_measured(const GenerationOptions& options,
                  const std::function<void()>& before_release = {});

} // namespace quantleak

#endif
