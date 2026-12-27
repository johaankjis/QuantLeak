#include "cli.hpp"
#include "quantleak/inference.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
quantleak::GenerationOptions captured;
int calls = 0;
bool fail_generation = false;
struct Result { int status; std::string out, err; };
Result run(std::vector<std::string> args) {
    std::vector<const char*> argv;
    for (const auto& arg : args) argv.push_back(arg.c_str());
    std::ostringstream out, err;
    int status = quantleak::run_cli(static_cast<int>(argv.size()), argv.data(), out, err);
    return {status, out.str(), err.str()};
}
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}
namespace quantleak {
GenerationResult generate(const GenerationOptions& options) {
    ++calls; captured = options;
    if (fail_generation) throw std::runtime_error("fake failure");
    return {"generated", 1, StopReason::token_limit};
}
}
int main() {
    std::filesystem::path directory;
    try {
        const auto candidate = std::filesystem::temp_directory_path()
            / ("quantleak-cli-" + std::to_string(std::random_device{}()));
        check(std::filesystem::create_directory(candidate), "create temporary test directory");
        directory = candidate;
        const auto path = directory / "fake-model";
        { std::ofstream file(path); file << "fake"; check(bool(file), "create fake model"); }
        const auto model = path.string();
        auto valid = std::vector<std::string>{"quantleak", "generate", "--model", model, "--prompt", "hello"};
        auto result = run(valid);
        check(result.status == 0 && result.out == "generated\n" && result.err.empty(), "generation output");
        check(calls == 1 && captured.max_tokens == 64 && captured.context_length == 2048 && captured.seed == 42, "defaults");
        auto specified = valid;
        specified.insert(specified.end(), {"--max-tokens", "3", "--seed", "4294967294", "--context-length", "8"});
        result = run(specified);
        check(result.status == 0 && captured.max_tokens == 3 && captured.seed == 4294967294u && captured.context_length == 8, "options");
        auto literal_flag = valid;
        literal_flag.back() = "--help";
        result = run(literal_flag);
        check(result.status == 0 && captured.prompt == "--help", "prompt may look like a flag");
        for (auto args : std::vector<std::vector<std::string>>{{"quantleak", "--help"}, {"quantleak", "generate", "--help"}}) {
            result = run(args); check(result.status == 0 && result.out.find("Usage:") != std::string::npos && result.err.empty(), "help");
        }
        std::vector<std::vector<std::string>> invalid = {
            {"quantleak"}, {"quantleak", "other"}, {"quantleak", "--help", "extra"},
            {"quantleak", "generate"}, {"quantleak", "generate", "--model"},
            {"quantleak", "generate", "--model", model, "--prompt", ""},
            {"quantleak", "generate", "--model", "", "--prompt", "x"},
        };
        for (const auto& suffix : std::vector<std::vector<std::string>>{
                 {"extra"}, {"--help"}, {"--prompt", "again"}, {"--model"},
                 {"--seed", "-1"}, {"--seed", "+1"}, {"--seed", "4294967295"},
                 {"--seed", "4294967296"}, {"--seed", "1x"}, {"--seed", ""},
                 {"--context-length", "0"}, {"--context-length", "32769"},
                 {"--max-tokens", "0"}, {"--max-tokens", "2049"},
                 {"--max-tokens", "1", "--max-tokens", "2"}}) {
            auto args = valid; args.insert(args.end(), suffix.begin(), suffix.end()); invalid.push_back(args);
        }
        for (const auto& args : invalid) {
            int before = calls; result = run(args);
            check(result.status == 2 && !result.err.empty() && result.out.empty() && calls == before, "invalid invocation");
        }
        for (const auto& bad : {path.parent_path().string(), path.string() + ".missing"}) {
            auto args = valid; args[3] = bad; result = run(args);
            check(result.status == 1 && !result.err.empty(), "invalid model");
        }
        fail_generation = true; result = run(valid);
        check(result.status == 1 && result.err.find("fake failure") != std::string::npos, "generation failure");
        fail_generation = false;
        std::vector<const char*> argv; for (const auto& arg : valid) argv.push_back(arg.c_str());
        std::ostringstream out, err; out.setstate(std::ios::badbit);
        check(quantleak::run_cli(static_cast<int>(argv.size()), argv.data(), out, err) == 1 && !err.str().empty(), "stream failure");
        std::filesystem::remove_all(directory);
        std::cout << "CLI tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::error_code ignored;
        if (!directory.empty()) std::filesystem::remove_all(directory, ignored);
        std::cerr << "CLI test failed: " << e.what() << '\n';
        return 1;
    }
}
