#include "cli.hpp"

#include "benchmark_cli.hpp"
#include "execution_cli.hpp"
#include "reliability_cli.hpp"
#include "quantleak/inference.hpp"

#include <charconv>
#include <exception>
#include <stdexcept>
#include <fstream>
#include <ostream>
#include <string>
#include <string_view>
#include <system_error>

namespace {
constexpr std::string_view usage =
    "Usage:\n"
    "  quantleak generate --model FILE --prompt TEXT [--max-tokens N] [--seed N] [--context-length N]\n"
    "    [--backend cpu|cuda] [--gpu-layers N|all]\n"
    "  quantleak benchmark --model FILE --prompt TEXT --output FILE [OPTIONS]\n"
    "  quantleak reliability --model FILE --output FILE [OPTIONS]\n"
    "  quantleak --help\n"
    "  quantleak generate --help\n"
    "  quantleak benchmark --help\n"
    "  quantleak reliability --help\n";

bool parse_number(std::string_view value, std::uint32_t& result) {
    auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), result);
    return ec == std::errc{} && end == value.data() + value.size();
}
}

namespace quantleak {
int run_cli(int argc, const char* const argv[], std::ostream& out, std::ostream& err) {
    auto invalid = [&](std::string_view message) {
        err << "Error: " << message << "\n" << usage;
        return 2;
    };
    auto help = [&] {
        out << usage;
        out.flush();
        if (!out) { err << "Error: failed to write output\n"; return 1; }
        return 0;
    };
    if (argc == 2 && std::string_view(argv[1]) == "--help") return help();
    if (argc >= 2 && std::string_view(argv[1]) == "benchmark") return run_benchmark_cli(argc, argv, out, err);
    if (argc >= 2 && std::string_view(argv[1]) == "reliability") return run_reliability_cli(argc, argv, out, err);
    if (argc < 2 || std::string_view(argv[1]) != "generate")
        return invalid("expected the generate, benchmark or reliability command or --help");
    if (argc == 3 && std::string_view(argv[2]) == "--help") return help();

    GenerationOptions options;
    bool model = false, prompt = false, tokens = false, seed = false, context = false;
    ExecutionOptionParser execution;
    for (int i = 2; i < argc; ++i) {
        std::string_view option(argv[i]);
        if (ExecutionOptionParser::is_execution_option(option)) {
            if (++i >= argc) {
                err << "Error: missing value for " << option << "\n"; return 2;
            }
            try {
                execution.apply(option, argv[i]);
            } catch (const std::invalid_argument& e) {
                return invalid(e.what());
            }
            continue;
        }
        bool* seen = nullptr;
        if (option == "--model") seen = &model;
        else if (option == "--prompt") seen = &prompt;
        else if (option == "--max-tokens") seen = &tokens;
        else if (option == "--seed") seen = &seed;
        else if (option == "--context-length") seen = &context;
        else { err << "Error: unknown argument '" << option << "'\n"; return 2; }
        if (*seen) { err << "Error: repeated option '" << option << "'\n"; return 2; }
        *seen = true;
        if (++i >= argc) {
            err << "Error: missing value for " << option << "\n"; return 2;
        }
        std::string_view value(argv[i]);
        if (option == "--model") options.model_path = value;
        else if (option == "--prompt") options.prompt = value;
        else {
            std::uint32_t number = 0;
            if (!parse_number(value, number)) {
                err << "Error: " << option << " requires an unsigned base-ten integer\n"; return 2;
            }
            if (option == "--max-tokens") options.max_tokens = number;
            else if (option == "--seed") options.seed = number;
            else options.context_length = number;
        }
    }
    if (!model || options.model_path.empty()) return invalid("--model requires a nonempty FILE");
    if (!prompt || options.prompt.empty()) return invalid("--prompt requires nonempty TEXT");
    if (options.context_length == 0 || options.context_length > max_context_length)
        return invalid("--context-length must be between 1 and 32768");
    if (options.max_tokens == 0 || options.max_tokens > options.context_length)
        return invalid("--max-tokens must be between 1 and the context length (" +
                       std::to_string(options.context_length) + ")");
    if (options.seed > max_seed) return invalid("--seed must be between 0 and 4294967294");
    try {
        options.execution = execution.finish();
    } catch (const std::invalid_argument& e) {
        return invalid(e.what());
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(options.model_path, ec)) {
        err << "Error: model is missing or is not a regular file: " << options.model_path.string() << '\n';
        return 1;
    }
    std::ifstream file(options.model_path, std::ios::binary);
    if (!file) { err << "Error: cannot read model file: " << options.model_path.string() << '\n'; return 1; }
    try {
        auto result = generate(options);
        out << result.text << '\n';
        out.flush();
        if (!out) { err << "Error: failed to write generated text\n"; return 1; }
    } catch (const std::exception& e) {
        err << "Error: generation failed: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
}
