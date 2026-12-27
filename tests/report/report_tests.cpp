#include "quantleak/benchmark.hpp"
#include "quantleak/report.hpp"
#include "unprivileged_write.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<std::string> keys_of(const Json& obj) {
    check(obj.is_object(), "expected JSON object for key-order check");
    std::vector<std::string> keys;
    keys.reserve(obj.size());
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        keys.push_back(it.key());
    }
    return keys;
}

void check_keys(const Json& obj, const std::vector<std::string>& expected,
                const std::string& label) {
    const auto actual = keys_of(obj);
    if (actual != expected) {
        throw std::runtime_error("key order mismatch for " + label);
    }
}

std::string read_all(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    check(bool(file), "open for reading: " + path.string());
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

std::chrono::system_clock::time_point utc_time(int year, unsigned month, unsigned day, int hour,
                                               int minute, int second, int millisecond) {
    const std::chrono::year_month_day ymd{std::chrono::year{year}, std::chrono::month{month},
                                          std::chrono::day{day}};
    return std::chrono::sys_days{ymd} + std::chrono::hours{hour} + std::chrono::minutes{minute} +
           std::chrono::seconds{second} + std::chrono::milliseconds{millisecond};
}

void test_sha256_inspect(const std::filesystem::path& dir) {
    const auto empty_path = dir / "empty.gguf";
    {
        std::ofstream out(empty_path, std::ios::binary);
        check(bool(out), "create empty file");
    }
    const auto empty = quantleak::inspect_model_artifact(empty_path);
    check(empty.filename == "empty.gguf", "empty filename only");
    check(empty.size_bytes == 0ULL, "empty size");
    check(empty.sha256 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 of empty file");

    const auto abc_path = dir / "nested" / "abc.gguf";
    std::filesystem::create_directories(abc_path.parent_path());
    {
        std::ofstream out(abc_path, std::ios::binary);
        out.write("abc", 3);
        check(bool(out), "create abc file");
    }
    const auto abc = quantleak::inspect_model_artifact(abc_path);
    check(abc.filename == "abc.gguf", "filename strips directories");
    check(abc.size_bytes == 3ULL, "abc size");
    check(abc.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 of abc");

    // NIST FIPS 180-4 multi-chunk vector: 1,000,000 repetitions of 'a' (> 15 chunks).
    const auto million_path = dir / "million-a.gguf";
    {
        std::ofstream out(million_path, std::ios::binary);
        const std::string chunk(10000, 'a');
        for (int i = 0; i < 100; ++i) {
            out.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        }
        check(bool(out), "create million-a file");
    }
    const auto million = quantleak::inspect_model_artifact(million_path);
    check(million.filename == "million-a.gguf", "million-a filename");
    check(million.size_bytes == 1000000ULL, "million-a size");
    check(million.sha256 == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
          "SHA-256 of 1,000,000 'a' bytes");

    auto expect_throw = [](const std::filesystem::path& bad, const char* label) {
        bool threw = false;
        try {
            (void)quantleak::inspect_model_artifact(bad);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, std::string("inspect_model_artifact must throw on ") + label);
    };
    expect_throw(dir / "missing.gguf", "missing file");
    expect_throw(dir, "directory");
    expect_throw(std::filesystem::path{}, "empty path");
}

void test_utf8_validation() {
    struct Case {
        std::string bytes;
        bool valid;
        const char* label;
    };
    const std::vector<Case> cases = {
        {"", true, "empty"},
        {"hello world 123\n\t", true, "ascii"},
        {std::string("\x00", 1), true, "NUL byte"},
        {"\x7F", true, "max 1-byte"},
        {"\xC2\x80", true, "min 2-byte U+0080"},
        {"\xDF\xBF", true, "max 2-byte U+07FF"},
        {"caf\xC3\xA9", true, "UTF-8 accent"},
        {"\xE0\xA0\x80", true, "min 3-byte U+0800"},
        {"\xED\x9F\xBF", true, "just before surrogate U+D7FF"},
        {"\xEE\x80\x80", true, "just after surrogate U+E000"},
        {"\xEF\xBF\xBF", true, "max 3-byte U+FFFF"},
        {"\xF0\x90\x80\x80", true, "min 4-byte U+10000"},
        {"\xF4\x8F\xBF\xBF", true, "max 4-byte U+10FFFF"},
        {"\xF0\x9F\x98\x80", true, "4-byte emoji"},
        // Invalid cases
        {"\x80", false, "stray continuation 0x80"},
        {"\xBF", false, "stray continuation 0xBF"},
        {"\xC0\xAF", false, "overlong 2-byte 0xC0"},
        {"\xC1\xBF", false, "overlong 2-byte 0xC1"},
        {"\xE0\x80\xAF", false, "overlong 3-byte 0xE0 0x80"},
        {"\xE0\x9F\xBF", false, "overlong 3-byte 0xE0 0x9F"},
        {"\xED\xA0\x80", false, "surrogate U+D800"},
        {"\xED\xAD\xBF", false, "surrogate U+DB7F"},
        {"\xED\xB0\x80", false, "surrogate U+DC00"},
        {"\xED\xBF\xBF", false, "surrogate U+DFFF"},
        {"\xF0\x80\x80\xAF", false, "overlong 4-byte 0xF0 0x80"},
        {"\xF0\x8F\xBF\xBF", false, "overlong 4-byte 0xF0 0x8F"},
        {"\xF4\x90\x80\x80", false, "above U+10FFFF (U+110000)"},
        {"\xF5\x80\x80\x80", false, "lead byte 0xF5"},
        {"\xFE", false, "byte 0xFE"},
        {"\xFF", false, "byte 0xFF"},
        {"\xC2", false, "truncated 2-byte"},
        {"\xE2\x82", false, "truncated 3-byte"},
        {"\xF0\x9F\x98", false, "truncated 4-byte"},
        {"\xE2\x82\x28", false, "bad 3rd byte in 3-byte"},
        {"\xF0\x9F\x98\x20", false, "bad 4th byte in 4-byte"},
    };
    for (const auto& tc : cases) {
        check(quantleak::is_valid_utf8(tc.bytes) == tc.valid,
              std::string("UTF-8 check failed for: ") + tc.label);
    }
}

quantleak::BenchmarkReport make_base_report() {
    quantleak::BenchmarkReport report;
    report.build = {
        "0.2.0",
        "0123456789abcdef0123456789abcdef01234567",
        false,
        "7b923e60af99239b876f33c192b736623ab573cf",
        "GNU 14.4.0",
        "Release",
    };
    report.started_at = utc_time(2026, 1, 2, 3, 4, 5, 67);
    report.completed_at = utc_time(2026, 1, 2, 3, 4, 9, 890);
    report.model = {
        "Qwen3-0.6B-Q8_0.gguf",
        639446688ULL,
        "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    };
    report.hardware = {
        "x86_64",
        "Example CPU",
        4U,
        8U,
        4U,
        16ULL * 1024ULL * 1024ULL * 1024ULL,
        10ULL * 1024ULL * 1024ULL * 1024ULL,
        1.25,
    };
    report.operating_system = {
        "Linux",
        "Debian GNU/Linux 12 (bookworm)",
        "6.1.0-test",
    };
    report.config.generation.model_path = "/abs/should/not/appear/Qwen3-0.6B-Q8_0.gguf";
    report.config.generation.prompt = "Hello";
    report.config.generation.context_length = 2048;
    report.config.generation.max_tokens = 64;
    report.config.generation.seed = 42;
    report.config.generation.threads = 0;
    report.config.repetitions = 2;
    report.config.warmup = 1;
    return report;
}

quantleak::TrialSuccess make_completed_trial(std::string text, std::uint32_t generated_tokens,
                                             quantleak::StopReason stop_reason) {
    quantleak::TrialSuccess success;
    success.generation.output = {std::move(text), generated_tokens, stop_reason};
    success.generation.prompt_tokens = 12;
    success.generation.threads = 4;
    success.generation.batch_threads = 4;
    success.generation.timings.model_load = std::chrono::microseconds(12500);       // 12.5 ms
    success.generation.timings.tokenization = std::chrono::microseconds(500);       // 0.5 ms
    success.generation.timings.context_setup = std::chrono::microseconds(2250);     // 2.25 ms
    success.generation.timings.prompt_evaluation = std::chrono::microseconds(24000); // 24.0 ms
    if (generated_tokens >= 1) {
        success.generation.timings.time_to_first_token = std::chrono::microseconds(27500); // 27.5
    }
    if (generated_tokens >= 2) {
        success.generation.timings.generation = std::chrono::microseconds(80000); // 80.0 ms
    }
    success.generation.model = {"Qwen3-0.6B", "qwen3", "Q8_0"};
    success.generation.backend = {"cpu", false, "CPU : AVX2 = 1"};
    success.total = std::chrono::microseconds(125500); // 125.5 ms
    success.memory.before = {quantleak::Availability::available, "/proc/self/status", 10485760ULL,
                             4194304ULL, 6291456ULL, 10485760ULL};
    success.memory.loaded = {quantleak::Availability::available, "/proc/self/status", 700000000ULL,
                             100000000ULL, 600000000ULL, 710000000ULL};
    success.memory.peak_resident = 710000000ULL;
    success.memory.gpu = {quantleak::Availability::unsupported,
                          "CPU backend does not use GPU memory", std::nullopt};
    return success;
}

void test_full_document_and_key_order() {
    auto report = make_base_report();

    // Trial 0: completed with valid UTF-8 and 5 generated tokens.
    report.result.trials.push_back(
        {0, make_completed_trial("Hello there!", 5, quantleak::StopReason::end_of_generation)});

    // Trial 1: failed with invalid UTF-8 in error message and signal.
    quantleak::TrialFailure failure;
    failure.kind = quantleak::FailureKind::process_terminated;
    failure.message = std::string("crash \xE2\x82 end");
    failure.exit_code = std::nullopt;
    failure.signal = 9;
    report.result.trials.push_back({1, failure});

    // Warmup trial 0: completed with truncated UTF-8 at token limit (1 token -> null generation).
    auto warmup = make_completed_trial(std::string("hi\xF0\x9F\x98"), 1,
                                       quantleak::StopReason::token_limit);
    warmup.memory.before.resident = std::nullopt;
    warmup.memory.loaded.resident_anonymous = std::nullopt;
    warmup.memory.loaded.resident_file = std::nullopt;
    report.result.warmup_trials.push_back({0, warmup});

    // Hand-built aggregate values (serialized directly as given).
    auto& agg = report.result.aggregate;
    agg.completed_trials = 1;
    agg.failed_trials = 1;
    agg.model_load_ms = {1, 12.5, 12.5, 12.5};
    agg.tokenization_ms = {1, 0.5, 0.5, 0.5};
    agg.context_setup_ms = {1, 2.25, 2.25, 2.25};
    agg.prompt_evaluation_ms = {1, 24.0, 24.0, 24.0};
    agg.prompt_tokens_per_second = {1, 500.0, 500.0, 500.0};
    agg.time_to_first_token_ms = {1, 27.5, 27.5, 27.5};
    agg.generation_ms = {1, 80.0, 80.0, 80.0};
    agg.generation_tokens_per_second = {1, 50.0, 50.0, 50.0};
    agg.total_ms = {1, 125.5, 125.5, 125.5};
    agg.prompt_tokens = {1, 12.0, 12.0, 12.0};
    agg.generated_tokens = {1, 5.0, 5.0, 5.0};
    agg.peak_rss_bytes = {1, 710000000.0, 710000000.0, 710000000.0};
    agg.peak_vram_bytes = {0, std::nullopt, std::nullopt, std::nullopt};

    const std::string text = quantleak::to_json(report);
    check(!text.empty() && text.back() == '\n', "JSON ends with newline");
    check(text.find("/abs/should/not/appear") == std::string::npos,
          "absolute model path must not appear in JSON");
    check(text.find("\"top_p\": 0.8") != std::string::npos, "0.8F formatted as 0.8");
    check(text.find("0.8000000") == std::string::npos, "no float noise for 0.8F");
    check(text.find("\"temperature\": 0.7") != std::string::npos, "0.7F formatted as 0.7");
    check(text.find("0.6999999") == std::string::npos, "no float noise for 0.7F");

    const Json doc = Json::parse(text);
    check_keys(doc,
               {"schema_version", "quantleak", "llama_cpp", "started_at", "completed_at", "model",
                "hardware", "operating_system", "environment", "backend", "configuration",
                "measurement_availability", "aggregate", "trials", "warmup_trials"},
               "root");
    check_keys(doc["quantleak"], {"version", "git_revision", "git_dirty", "compiler", "build_type"},
               "quantleak");
    check_keys(doc["llama_cpp"], {"revision"}, "llama_cpp");
    check_keys(doc["model"],
               {"filename", "size_bytes", "sha256", "name", "architecture", "quantization"},
               "model");
    check_keys(doc["hardware"],
               {"architecture", "cpu_model", "physical_cores", "logical_cpus", "usable_cpus",
                "total_memory_bytes", "available_memory_bytes", "load_average_1m"},
               "hardware");
    check_keys(doc["operating_system"], {"name", "distribution", "kernel_release"},
               "operating_system");
    check_keys(doc["backend"], {"name", "gpu_offload_supported", "system_info", "execution"},
               "backend");
    check_keys(doc["configuration"],
               {"prompt", "repetitions", "warmup", "context_length", "max_tokens", "seed",
                "threads_requested", "threads", "batch_threads", "sampling", "execution",
                "trial_isolation", "model_load"},
               "configuration");
    check_keys(doc["configuration"]["sampling"], {"top_k", "top_p", "temperature"}, "sampling");
    check_keys(doc["measurement_availability"], {"timing", "process_memory", "gpu_memory"},
               "measurement_availability");
    check_keys(doc["aggregate"], {"completed_trials", "failed_trials", "metrics"}, "aggregate");

    const std::vector<std::string> metric_keys = {
        "model_load_ms",          "tokenization_ms",
        "context_setup_ms",       "prompt_evaluation_ms",
        "prompt_tokens_per_second", "time_to_first_token_ms",
        "generation_ms",          "generation_tokens_per_second",
        "total_ms",               "prompt_tokens",
        "generated_tokens",       "peak_rss_bytes",
        "peak_vram_bytes",
    };
    check_keys(doc["aggregate"]["metrics"], metric_keys, "aggregate.metrics");
    check_keys(doc["aggregate"]["metrics"]["model_load_ms"], {"count", "median", "min", "max"},
               "statistic");

    // Verify exact values.
    check(doc["schema_version"] == "1.2.0", "schema_version");
    check(doc["quantleak"]["version"] == "0.2.0", "quantleak.version");
    check(doc["quantleak"]["git_revision"] == "0123456789abcdef0123456789abcdef01234567",
          "quantleak.git_revision");
    check(doc["quantleak"]["git_dirty"] == false, "quantleak.git_dirty");
    check(doc["quantleak"]["compiler"] == "GNU 14.4.0", "quantleak.compiler");
    check(doc["quantleak"]["build_type"] == "Release", "quantleak.build_type");
    check(doc["llama_cpp"]["revision"] == "7b923e60af99239b876f33c192b736623ab573cf",
          "llama_cpp.revision");
    check(doc["started_at"] == "2026-01-02T03:04:05.067Z", "started_at UTC");
    check(doc["completed_at"] == "2026-01-02T03:04:09.890Z", "completed_at UTC");
    check(doc["model"]["filename"] == "Qwen3-0.6B-Q8_0.gguf", "model.filename");
    check(doc["model"]["size_bytes"] == 639446688ULL, "model.size_bytes");
    check(doc["model"]["name"] == "Qwen3-0.6B", "model.name");
    check(doc["model"]["architecture"] == "qwen3", "model.architecture");
    check(doc["model"]["quantization"] == "Q8_0", "model.quantization");
    check(doc["configuration"]["threads_requested"].is_null(), "threads_requested null when 0");
    check(doc["configuration"]["threads"] == 4, "effective threads");
    check(doc["configuration"]["batch_threads"] == 4, "effective batch_threads");
    check(doc["configuration"]["trial_isolation"] == "process", "trial_isolation");
    check(doc["configuration"]["model_load"] == "per_trial", "model_load");
    check(doc["measurement_availability"]["timing"]["status"] == "available", "timing available");
    check(doc["measurement_availability"]["process_memory"]["status"] == "available",
          "process_memory available");
    check(doc["measurement_availability"]["process_memory"]["detail"] == "/proc/self/status",
          "process_memory detail");
    check(doc["measurement_availability"]["gpu_memory"]["status"] == "unsupported",
          "gpu_memory unsupported");

    // Completed trial 0.
    const Json& t0 = doc["trials"][0];
    check_keys(t0, {"index", "status", "metrics", "memory", "execution", "output", "error"},
               "trial 0");
    check_keys(t0["metrics"], metric_keys, "trial 0 metrics");
    check_keys(t0["memory"],
               {"rss_before_bytes", "rss_loaded_bytes", "rss_loaded_anonymous_bytes",
                "rss_loaded_file_bytes", "gpu"},
               "trial 0 memory");
    check_keys(t0["output"], {"text", "text_base64", "stop_reason"}, "trial 0 output");
    check(t0["index"] == 0 && t0["status"] == "completed", "t0 status");
    check(t0["metrics"]["model_load_ms"] == 12.5, "t0 model_load_ms");
    check(t0["metrics"]["tokenization_ms"] == 0.5, "t0 tokenization_ms");
    check(t0["metrics"]["context_setup_ms"] == 2.25, "t0 context_setup_ms");
    check(t0["metrics"]["prompt_evaluation_ms"] == 24.0, "t0 prompt_evaluation_ms");
    check(t0["metrics"]["time_to_first_token_ms"] == 27.5, "t0 ttft");
    check(t0["metrics"]["generation_ms"] == 80.0, "t0 generation_ms");
    check(t0["metrics"]["total_ms"] == 125.5, "t0 total_ms");
    check(t0["metrics"]["prompt_tokens"] == 12, "t0 prompt_tokens");
    check(t0["metrics"]["generated_tokens"] == 5, "t0 generated_tokens");
    check(t0["metrics"]["peak_rss_bytes"] == 710000000ULL, "t0 peak_rss_bytes");
    check(t0["metrics"]["peak_vram_bytes"].is_null(), "t0 peak_vram_bytes null");
    check(t0["metrics"]["prompt_tokens_per_second"] == 500.0, "t0 prompt_tokens_per_second");
    check(t0["metrics"]["generation_tokens_per_second"] == 50.0,
          "t0 generation_tokens_per_second");
    check(t0["output"]["text"] == "Hello there!", "t0 text");
    check(t0["output"]["text_base64"].is_null(), "t0 text_base64 null for valid UTF-8");
    check(t0["output"]["stop_reason"] == "end_of_generation", "t0 stop_reason");
    check(t0["error"].is_null(), "t0 error null");

    // Failed trial 1.
    const Json& t1 = doc["trials"][1];
    check_keys(t1, {"index", "status", "metrics", "memory", "execution", "output", "error"},
               "trial 1");
    check_keys(t1["error"], {"kind", "message", "exit_code", "signal"}, "trial 1 error");
    check(t1["index"] == 1 && t1["status"] == "failed", "t1 status");
    check(t1["metrics"].is_null() && t1["memory"].is_null() && t1["output"].is_null(),
          "t1 measurements null");
    check(t1["error"]["kind"] == "process_terminated", "t1 error kind");
    check(t1["error"]["message"] == "crash \xEF\xBF\xBD end", "t1 sanitized error message");
    check(t1["error"]["exit_code"].is_null() && t1["error"]["signal"] == 9, "t1 signal");

    // Warmup trial 0: truncated UTF-8 with base64 and single-token null generation metrics.
    const Json& w0 = doc["warmup_trials"][0];
    check(w0["metrics"]["generation_ms"].is_null(), "1-token generation_ms is null");
    check(w0["metrics"]["generation_tokens_per_second"].is_null(), "1-token gen rate is null");
    check(w0["memory"]["rss_before_bytes"].is_null(), "nullable rss_before_bytes");
    check(w0["memory"]["rss_loaded_anonymous_bytes"].is_null(), "nullable rss_loaded_anon");
    check(w0["memory"]["rss_loaded_file_bytes"].is_null(), "nullable rss_loaded_file");
    check(w0["output"]["text"] == "hi\xEF\xBF\xBD", "invalid UTF-8 replaced with U+FFFD");
    // Exact hand-computed RFC 4648 base64 of bytes {0x68, 0x69, 0xF0, 0x9F, 0x98}: "aGnw" + "n5g="
    check(w0["output"]["text_base64"] == "aGnwn5g=", "exact base64 of truncated UTF-8 output");
    check(w0["output"]["stop_reason"] == "token_limit", "w0 stop_reason");
}

void test_no_completed_trials_and_nulls() {
    auto report = make_base_report();
    report.build.git_revision = std::nullopt;
    report.build.git_dirty = std::nullopt;
    report.hardware.cpu_model = std::nullopt;
    report.hardware.physical_cores = std::nullopt;
    report.hardware.logical_cpus = std::nullopt;
    report.hardware.usable_cpus = std::nullopt;
    report.hardware.total_memory = std::nullopt;
    report.hardware.available_memory = std::nullopt;
    report.hardware.load_average_1m = std::numeric_limits<double>::quiet_NaN();
    report.operating_system.distribution = std::nullopt;
    report.operating_system.kernel_release = std::nullopt;
    report.config.generation.threads = 6;
    report.config.repetitions = 1;
    report.config.warmup = 1;

    // Warmup succeeded, but measured trial 0 failed. Measurement availability and
    // model/backend/thread metadata MUST come from measured trials only.
    report.result.warmup_trials.push_back(
        {0, make_completed_trial("ok", 2, quantleak::StopReason::end_of_generation)});
    report.result.trials.push_back(
        {0, quantleak::TrialFailure{quantleak::FailureKind::launch_error, "fork failed", 1,
                                    std::nullopt}});
    report.result.aggregate.completed_trials = 0;
    report.result.aggregate.failed_trials = 1;
    // Inject non-finite numbers on a zero-count stat to prove NaN/Inf are never emitted.
    report.result.aggregate.model_load_ms = {0, std::numeric_limits<double>::infinity(),
                                             std::numeric_limits<double>::quiet_NaN(), 1.0};

    const std::string text = quantleak::to_json(report);
    check(text.find("NaN") == std::string::npos && text.find("Infinity") == std::string::npos,
          "never emit NaN or Infinity");

    const Json doc = Json::parse(text);
    check(doc["quantleak"]["git_revision"].is_null(), "git_revision null");
    check(doc["quantleak"]["git_dirty"].is_null(), "git_dirty null");
    check(doc["hardware"]["load_average_1m"].is_null(), "NaN load_average_1m serialized as null");
    check(doc["model"]["name"].is_null() && doc["model"]["architecture"].is_null() &&
              doc["model"]["quantization"].is_null(),
          "model metadata null without completed measured trial");
    check(doc["backend"].is_null(), "backend null without completed measured trial");
    check(doc["configuration"]["threads_requested"] == 6, "threads_requested set");
    check(doc["configuration"]["threads"].is_null() &&
              doc["configuration"]["batch_threads"].is_null(),
          "effective threads null without completed measured trial");
    check(doc["measurement_availability"]["timing"]["status"] == "unavailable",
          "timing unavailable");
    check(doc["measurement_availability"]["process_memory"]["status"] == "unavailable",
          "process_memory unavailable");
    check(doc["measurement_availability"]["gpu_memory"]["status"] == "unavailable",
          "gpu_memory unavailable");
    check(doc["aggregate"]["completed_trials"] == 0 && doc["aggregate"]["failed_trials"] == 1,
          "aggregate counts");
    check(doc["aggregate"]["metrics"]["model_load_ms"]["count"] == 0 &&
              doc["aggregate"]["metrics"]["model_load_ms"]["median"].is_null() &&
              doc["aggregate"]["metrics"]["model_load_ms"]["min"].is_null() &&
              doc["aggregate"]["metrics"]["model_load_ms"]["max"].is_null(),
          "zero-count stat emits nulls");
    check(doc["trials"][0]["error"]["kind"] == "launch_error" &&
              doc["trials"][0]["error"]["exit_code"] == 1,
          "launch_error serialized");
}

void test_failure_kinds_zero_tokens_and_availability() {
    auto report = make_base_report();
    report.config.repetitions = 4;
    report.config.warmup = 0;

    // Trial 0: completed with 0 generated tokens, 0 prompt_evaluation duration,
    // missing peak_resident (unsupported platform), and available GPU memory.
    auto t0 = make_completed_trial("", 0, quantleak::StopReason::end_of_generation);
    t0.generation.timings.prompt_evaluation = std::chrono::nanoseconds(0);
    t0.memory.before.status = quantleak::Availability::unsupported;
    t0.memory.before.detail = "not supported on this OS";
    t0.memory.loaded.status = quantleak::Availability::unsupported;
    t0.memory.loaded.detail = "not supported on this OS";
    t0.memory.peak_resident = std::nullopt;
    t0.memory.gpu = {quantleak::Availability::available, "mock GPU", 268435456ULL};
    report.result.trials.push_back({0, t0});

    report.result.trials.push_back(
        {1, quantleak::TrialFailure{quantleak::FailureKind::invalid_request, "bad prompt",
                                    std::nullopt, std::nullopt}});
    report.result.trials.push_back(
        {2, quantleak::TrialFailure{quantleak::FailureKind::inference_error, "decode failed", 1,
                                    std::nullopt}});
    report.result.trials.push_back(
        {3, quantleak::TrialFailure{quantleak::FailureKind::process_terminated, "killed",
                                    std::nullopt, 15}});

    const Json doc = Json::parse(quantleak::to_json(report));
    check(doc["trials"][0]["metrics"]["prompt_tokens_per_second"].is_null(),
          "0 prompt_evaluation_ms -> null prompt_tokens_per_second");
    check(doc["trials"][0]["metrics"]["time_to_first_token_ms"].is_null(),
          "0 generated_tokens -> null time_to_first_token_ms");
    check(doc["trials"][0]["metrics"]["generation_ms"].is_null(),
          "0 generated_tokens -> null generation_ms");
    check(doc["trials"][0]["metrics"]["generation_tokens_per_second"].is_null(),
          "0 generated_tokens -> null generation_tokens_per_second");
    check(doc["trials"][0]["metrics"]["peak_rss_bytes"].is_null(), "null peak_rss_bytes");
    check(doc["trials"][0]["metrics"]["peak_vram_bytes"] == 268435456ULL, "peak_vram_bytes");
    check(doc["measurement_availability"]["process_memory"]["status"] == "unsupported",
          "process_memory unsupported when peak_resident absent and reader unsupported");
    check(doc["measurement_availability"]["process_memory"]["detail"] ==
              "not supported on this OS",
          "process_memory unsupported detail");
    check(doc["measurement_availability"]["gpu_memory"]["status"] == "available",
          "gpu_memory available when peak_used present");
    check(doc["trials"][1]["error"]["kind"] == "invalid_request", "invalid_request enum");
    check(doc["trials"][2]["error"]["kind"] == "inference_error", "inference_error enum");
    check(doc["trials"][3]["error"]["kind"] == "process_terminated", "process_terminated enum");
}

void test_atomic_write(const std::filesystem::path& dir) {
    const auto nested = dir / "sub" / "deep" / "result.json";
    quantleak::write_file_atomically(nested, "{\"v\":1}\n");
    check(read_all(nested) == "{\"v\":1}\n", "atomic create with missing parent dirs");

    quantleak::write_file_atomically(nested, "{\"v\":2}\n");
    check(read_all(nested) == "{\"v\":2}\n", "atomic replacement updates content");

    // Verify no leftover temp files exist in the destination directory.
    int entry_count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(nested.parent_path())) {
        (void)entry;
        ++entry_count;
    }
    check(entry_count == 1, "no temporary files left after successful write");

    // Writing to an existing directory must fail and leave no temp files.
    bool threw = false;
    try {
        quantleak::write_file_atomically(nested.parent_path(), "bad");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "write to directory fails");

    // Writing beneath a regular file must fail and leave that file untouched.
    threw = false;
    try {
        quantleak::write_file_atomically(nested / "child.json", "bad");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "write with file as parent fails");
    check(read_all(nested) == "{\"v\":2}\n", "existing file untouched after parent failure");

    // Writing into a read-only directory must fail and leave the existing file untouched.
    const auto ro_dir = dir / "readonly";
    std::filesystem::create_directory(ro_dir);
    const auto protected_file = ro_dir / "keep.json";
    quantleak::write_file_atomically(protected_file, "original-content\n");
    std::filesystem::permissions(ro_dir,
                                 std::filesystem::perms::owner_read |
                                     std::filesystem::perms::owner_exec,
                                 std::filesystem::perm_options::replace);
    // Permissions do not bind root, so the write runs in an unprivileged child.
    const auto denied = quantleak::test::write_as_unprivileged(ro_dir, "keep.json", "new-content\n");
    std::filesystem::permissions(ro_dir, std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace);
    check(denied == quantleak::test::ChildWrite::permission_denied,
          "write into read-only directory fails with permission denied, got: " +
              quantleak::test::describe(denied));
    check(read_all(protected_file) == "original-content\n",
          "failed atomic write leaves existing file untouched");
    check(std::distance(std::filesystem::directory_iterator(ro_dir),
                        std::filesystem::directory_iterator{}) == 1,
          "failed atomic write leaves no temporary files");

    // Control: the same child succeeds once the directory is writable, so the failure
    // above came from the directory's permissions.
    const auto allowed =
        quantleak::test::write_as_unprivileged(ro_dir, "keep.json", "new-content\n");
    check(allowed == quantleak::test::ChildWrite::written,
          "unprivileged write into writable directory succeeds, got: " +
              quantleak::test::describe(allowed));
    check(read_all(protected_file) == "new-content\n", "unprivileged write replaced the content");
}

} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("quantleak-report-test-" + std::to_string(std::random_device{}()));
    try {
        check(std::filesystem::create_directory(dir), "create temp test dir");
        test_sha256_inspect(dir);
        test_utf8_validation();
        test_full_document_and_key_order();
        test_no_completed_trials_and_nulls();
        test_failure_kinds_zero_tokens_and_availability();
        test_atomic_write(dir);
        std::filesystem::remove_all(dir);
        std::cout << "Report tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
        std::cerr << "Report test failed: " << error.what() << '\n';
        return 1;
    }
}
