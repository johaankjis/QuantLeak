#include "quantleak/inference.hpp"

#include "inference_timing.hpp"
#include "llama_support.hpp"

#include <llama.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace quantleak {
namespace {

using namespace detail;

void validate(const GenerationOptions& options) {
    validate_model_path(options.model_path);
    if (options.prompt.empty()) {
        throw std::invalid_argument("prompt must not be empty");
    }
    // The chat template API takes C strings and would silently truncate.
    if (options.prompt.find('\0') != std::string::npos) {
        throw std::invalid_argument("prompt must not contain a NUL character");
    }
    validate_context_length(options.context_length);
    if (options.max_tokens == 0 || options.max_tokens > options.context_length) {
        throw std::invalid_argument("max tokens must be between 1 and the context length");
    }
    validate_seed(options.seed);
    validate_threads(options.threads);
    validate_execution_options(options.execution);
}

void check_capacity(const llama_model* model, std::size_t prompt_tokens,
                    const GenerationOptions& options) {
    // Running past the trained context can index outside learned position tables.
    std::uint32_t capacity = options.context_length;
    std::string limits = "context length " + std::to_string(options.context_length);
    if (const std::int32_t trained = llama_model_n_ctx_train(model);
        trained > 0 && static_cast<std::uint32_t>(trained) < capacity) {
        capacity = static_cast<std::uint32_t>(trained);
        limits += ", model trained limit " + std::to_string(trained);
    }
    if (options.max_tokens > capacity || prompt_tokens > capacity - options.max_tokens) {
        throw std::invalid_argument("prompt (" + std::to_string(prompt_tokens) +
                                    " tokens) and max tokens (" +
                                    std::to_string(options.max_tokens) +
                                    ") exceed the usable context of " + std::to_string(capacity) +
                                    " tokens (" + limits + ")");
    }
}

} // namespace

GenerationResult generate(const GenerationOptions& options) {
    return generate_measured(options).output;
}

MeasuredGeneration generate_measured(const GenerationOptions& options,
                                     const std::function<void()>& before_release) {
    validate(options);
    ensure_backend_initialized();

    InferenceTimer timer;
    timer.load_started();
    // Declaration order matters: the context must be destroyed before its model.
    LoadedModel loaded = load_model(options.model_path, options.execution);
    const Model& model = loaded.model;
    timer.load_finished();

    const llama_vocab* vocab = llama_model_get_vocab(model.get());
    const llama_chat_message message{"user", options.prompt.c_str()};
    const std::vector<llama_token> prompt = tokenize(
        vocab, apply_chat_template(chat_template(model.get()), {&message, 1}, true), true);
    check_capacity(model.get(), prompt.size(), options);
    timer.prompt_tokenized();

    const Context context = create_context(
        model.get(), {.n_ctx = options.context_length}, options.threads, loaded.execution);
    const Batch batch = create_batch(context.get());
    const Sampler sampler = create_sampler(options.seed);
    timer.setup_finished();

    decode(context.get(), batch.get(), prompt, 0, 0);
    // Decoding can be asynchronous. Without this, prompt work would be
    // attributed to the first sample.
    guarded("failed to decode tokens", [&] { llama_synchronize(context.get()); });
    timer.prompt_evaluated();

    MeasuredGeneration result;
    GenerationResult& output = result.output;
    while (true) {
        const llama_token token = sample(sampler.get(), context.get());
        const bool end_of_generation = llama_vocab_is_eog(vocab, token);
        timer.token_sampled(end_of_generation);
        if (end_of_generation) {
            output.stop_reason = StopReason::end_of_generation;
            break;
        }
        append_piece(vocab, token, false, output.text);
        ++output.generated_tokens;
        if (output.generated_tokens == options.max_tokens) {
            output.stop_reason = StopReason::token_limit;
            break;
        }
        decode(context.get(), batch.get(), {&token, 1}, 0,
               prompt.size() + output.generated_tokens - 1);
    }

    result.prompt_tokens = static_cast<std::uint32_t>(prompt.size());
    result.threads = static_cast<std::uint32_t>(llama_n_threads(context.get()));
    result.batch_threads = static_cast<std::uint32_t>(llama_n_threads_batch(context.get()));
    result.timings = timer.timings();
    result.model = model_metadata(model.get());
    result.backend = backend_metadata(std::move(loaded.execution));
    if (before_release) {
        before_release();
    }
    return result;
}

} // namespace quantleak
