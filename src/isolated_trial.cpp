#include "quantleak/benchmark.hpp"
#include "quantleak/gpu_telemetry.hpp"

#include "execution_json.hpp"

#if defined(__unix__) || defined(__APPLE__)

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <system_error>
#include <type_traits>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace quantleak {
namespace {

using Json = nlohmann::json;
using std::chrono::nanoseconds;

// The outcome crosses the pipe as one CBOR array. The writer and reader are the
// same binary, so fields are positional. Strings are binary values because
// generated text need not be valid UTF-8.
class Writer {
public:
    void put(const std::string& value) {
        array_.push_back(Json::binary({value.begin(), value.end()}));
    }
    void put(nanoseconds value) { array_.push_back(value.count()); }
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
    template <typename T>
    void put(const std::optional<T>& value) {
        if (value) {
            put(*value);
        } else {
            array_.push_back(nullptr);
        }
    }
    std::vector<std::uint8_t> finish() const { return Json::to_cbor(array_); }

private:
    Json array_ = Json::array();
};

class Reader {
public:
    explicit Reader(const std::vector<std::uint8_t>& data) : array_(Json::from_cbor(data)) {}

    void get(std::string& value) {
        const auto& bytes = next().get_binary();
        value.assign(bytes.begin(), bytes.end());
    }
    void get(nanoseconds& value) { value = nanoseconds(next().get<nanoseconds::rep>()); }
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
    template <typename T>
    void get(std::optional<T>& value) {
        if (array_.at(index_).is_null()) {
            ++index_;
            value.reset();
        } else {
            get(value.emplace());
        }
    }

private:
    const Json& next() { return array_.at(index_++); }

    Json array_;
    std::size_t index_ = 0;
};

// Each visit function lists its fields once for both directions.
template <typename Memory, typename Visit>
void visit_process_memory(Memory& memory, Visit&& visit) {
    visit(memory.status);
    visit(memory.detail);
    visit(memory.resident);
    visit(memory.resident_anonymous);
    visit(memory.resident_file);
    visit(memory.peak_resident);
}

template <typename Success, typename Visit>
void visit_success(Success& success, Visit&& visit) {
    auto& generation = success.generation;
    visit(generation.output.text);
    visit(generation.output.generated_tokens);
    visit(generation.output.stop_reason);
    visit(generation.prompt_tokens);
    visit(generation.threads);
    visit(generation.batch_threads);
    visit(generation.timings.model_load);
    visit(generation.timings.tokenization);
    visit(generation.timings.context_setup);
    visit(generation.timings.prompt_evaluation);
    visit(generation.timings.time_to_first_token);
    visit(generation.timings.generation);
    visit(generation.model.name);
    visit(generation.model.architecture);
    visit(generation.model.quantization);
    visit(generation.backend.name);
    visit(generation.backend.gpu_offload_supported);
    visit(generation.backend.system_info);
    visit(success.total);
    visit_process_memory(success.memory.before, visit);
    visit_process_memory(success.memory.loaded, visit);
    visit(success.memory.peak_resident);
    // The execution report and GPU memory follow as encoded text; see encode().
}

template <typename Failure, typename Visit>
void visit_failure(Failure& failure, Visit&& visit) {
    visit(failure.kind);
    visit(failure.message);
    visit(failure.exit_code);
    visit(failure.signal);
}

std::vector<std::uint8_t> encode(const TrialOutcome& outcome) {
    Writer writer;
    const auto put = [&](const auto& field) { writer.put(field); };
    const auto* success = std::get_if<TrialSuccess>(&outcome);
    writer.put(success != nullptr);
    if (success != nullptr) {
        visit_success(*success, put);
        writer.put(encode_execution_report(success->generation.backend.execution));
        writer.put(encode_gpu_memory(success->memory.gpu));
    } else {
        visit_failure(std::get<TrialFailure>(outcome), put);
    }
    return writer.finish();
}

TrialOutcome decode(const std::vector<std::uint8_t>& data) {
    Reader reader(data);
    const auto get = [&](auto& field) { reader.get(field); };
    bool succeeded = false;
    reader.get(succeeded);
    if (succeeded) {
        TrialSuccess success;
        visit_success(success, get);
        std::string text;
        reader.get(text);
        success.generation.backend.execution = decode_execution_report(text);
        reader.get(text);
        success.memory.gpu = decode_gpu_memory(text);
        return success;
    }
    TrialFailure failure;
    visit_failure(failure, get);
    return failure;
}

TrialOutcome measure(const GenerationOptions& options) {
    try {
        TrialSuccess success;
        success.memory.before = read_process_memory();

        std::unique_ptr<GpuTelemetryProvider> gpu_provider;
        std::unique_ptr<GpuMemorySampler> gpu_sampler;
        if (options.execution.backend == Backend::cuda) {
            gpu_provider = make_nvml_provider();
            GpuSamplerOptions sampler_options;
            sampler_options.device_index = options.execution.main_gpu;
            sampler_options.pid = static_cast<std::uint32_t>(::getpid());
            gpu_sampler = std::make_unique<GpuMemorySampler>(*gpu_provider, sampler_options);
            gpu_sampler->record_baseline();
            gpu_sampler->start();
        }

        const auto start = std::chrono::steady_clock::now();
        success.generation = generate_measured(
            options, [&] { success.memory.loaded = read_process_memory(); });
        success.total = std::chrono::steady_clock::now() - start;
        // Linux stores the peak lazily, so a reading after the model is released can
        // be below one taken while it was resident.
        success.memory.peak_resident =
            std::max({success.memory.before.peak_resident, success.memory.loaded.peak_resident,
                      read_process_memory().peak_resident});
        if (gpu_sampler) {
            success.memory.gpu = gpu_sampler->stop();
        } else {
            success.memory.gpu = read_gpu_memory(success.generation.backend.name);
        }
        return success;
    } catch (const std::invalid_argument& error) {
        return TrialFailure{FailureKind::invalid_request, error.what(), {}, {}};
    } catch (const std::exception& error) {
        return TrialFailure{FailureKind::inference_error, error.what(), {}, {}};
    } catch (...) {
        return TrialFailure{FailureKind::inference_error, "unknown exception", {}, {}};
    }
}

bool write_all(int descriptor, const std::vector<std::uint8_t>& data) {
    std::size_t offset = 0;
    while (offset < data.size()) {
        const ssize_t written = write(descriptor, data.data() + offset, data.size() - offset);
        if (written > 0) {
            offset += static_cast<std::size_t>(written);
        } else if (written == 0 || errno != EINTR) {
            return false;
        }
    }
    return true;
}

std::vector<std::uint8_t> read_all(int descriptor) {
    std::vector<std::uint8_t> data;
    std::uint8_t buffer[8192];
    while (true) {
        const ssize_t count = read(descriptor, buffer, sizeof(buffer));
        if (count > 0) {
            data.insert(data.end(), buffer, buffer + count);
        } else if (count == 0 || errno != EINTR) {
            return data; // a read error leaves a truncated message, which decode rejects
        }
    }
}

// _exit skips the parent's atexit handlers and its copied stdio buffers.
[[noreturn]] void run_child(int descriptor, const GenerationOptions& options) {
    bool sent = false;
    try {
        sent = write_all(descriptor, encode(measure(options)));
    } catch (...) {
    }
    _exit(sent ? 0 : 1);
}

TrialFailure launch_failure(int error) {
    return {FailureKind::launch_error,
            "failed to start the trial process: " + std::generic_category().message(error), {}, {}};
}

} // namespace

TrialOutcome run_isolated_trial(const GenerationOptions& options) {
    int descriptors[2];
    if (pipe(descriptors) != 0) {
        return launch_failure(errno);
    }
    const pid_t child = fork();
    if (child < 0) {
        const int error = errno;
        close(descriptors[0]);
        close(descriptors[1]);
        return launch_failure(error);
    }
    if (child == 0) {
        close(descriptors[0]);
        run_child(descriptors[1], options);
    }

    close(descriptors[1]);
    const std::vector<std::uint8_t> data = read_all(descriptors[0]);
    close(descriptors[0]);
    int status = 0;
    pid_t waited = 0;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);

    TrialFailure failure{FailureKind::process_terminated, "", {}, {}};
    if (waited == child && WIFSIGNALED(status)) {
        failure.signal = WTERMSIG(status);
        failure.message = "trial process was terminated by signal " + std::to_string(*failure.signal);
        return failure;
    }
    if (waited == child && WIFEXITED(status)) {
        failure.exit_code = WEXITSTATUS(status);
        if (*failure.exit_code == 0) {
            try {
                return decode(data);
            } catch (const Json::exception&) {
            } catch (const std::invalid_argument&) {
            }
        }
    }
    failure.message = "trial process ended without a complete result";
    return failure;
}

} // namespace quantleak

#else

namespace quantleak {

TrialOutcome run_isolated_trial(const GenerationOptions&) {
    return TrialFailure{FailureKind::launch_error,
                        "isolated trials are not implemented on this platform", {}, {}};
}

} // namespace quantleak

#endif
