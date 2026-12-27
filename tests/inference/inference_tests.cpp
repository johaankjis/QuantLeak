// Without arguments, runs checks that need no model weights.
// With a GGUF chat model path as argv[1], runs only the real-model checks.

#include "quantleak/inference.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>

namespace {

namespace fs = std::filesystem;
using quantleak::GenerationOptions;
using quantleak::GenerationResult;
using quantleak::StopReason;

int failures = 0;

void check(bool condition, std::string_view name) {
    std::cout << (condition ? "ok   " : "FAIL ") << name << '\n';
    if (!condition) {
        ++failures;
    }
}

template <typename Expected>
void check_throws(const GenerationOptions& options, std::string_view name) {
    try {
        (void)quantleak::generate(options);
        std::cout << "  no exception\n";
        check(false, name);
    } catch (const std::exception& error) {
        const bool matches = dynamic_cast<const Expected*>(&error) != nullptr;
        if (!matches) {
            std::cout << "  unexpected " << typeid(error).name() << ": " << error.what() << '\n';
        }
        check(matches, name);
    }
}

class TemporaryDirectory {
public:
    TemporaryDirectory() {
        std::random_device random;
        do {
            path_ = fs::temp_directory_path() /
                    ("quantleak-inference-" + std::to_string(random()) + std::to_string(random()));
        } while (!fs::create_directory(path_));
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }
    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

    fs::path write(const std::string& name, const std::string& contents) const {
        const fs::path file = path_ / name;
        std::ofstream stream(file, std::ios::binary);
        stream << contents;
        stream.close();
        if (!stream) {
            throw std::runtime_error("cannot write test file");
        }
        return file;
    }
    const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

void run_model_free_checks() {
    const TemporaryDirectory directory;
    GenerationOptions valid;
    valid.model_path = directory.path() / "missing.gguf";
    valid.prompt = "Hello";

    const auto invalid = [&](std::string_view name,
                             const std::function<void(GenerationOptions&)>& change) {
        GenerationOptions options = valid;
        change(options);
        check_throws<std::invalid_argument>(options, name);
    };
    invalid("empty model path", [](auto& o) { o.model_path.clear(); });
    invalid("NUL in model path", [](auto& o) { o.model_path = std::string("a\0b", 3); });
    invalid("empty prompt", [](auto& o) { o.prompt.clear(); });
    invalid("NUL in prompt", [](auto& o) { o.prompt = std::string("a\0b", 3); });
    invalid("zero max tokens", [](auto& o) { o.max_tokens = 0; });
    invalid("zero context length", [](auto& o) { o.context_length = 0; });
    invalid("context length above maximum",
            [](auto& o) { o.context_length = quantleak::max_context_length + 1; });
    invalid("max tokens above context length", [](auto& o) {
        o.context_length = 16;
        o.max_tokens = 17;
    });
    invalid("reserved entropy seed", [](auto& o) { o.seed = UINT32_MAX; });

    // Boundary values pass validation and reach the missing-model error.
    GenerationOptions options = valid;
    options.seed = quantleak::max_seed;
    options.context_length = quantleak::max_context_length;
    options.max_tokens = options.context_length;
    check_throws<std::runtime_error>(options, "upper boundary options with missing model");
    options.seed = 0;
    options.context_length = 1;
    options.max_tokens = 1;
    check_throws<std::runtime_error>(options, "lower boundary options with missing model");

    const auto bad_model = [&](std::string_view name, const fs::path& path) {
        GenerationOptions bad = valid;
        bad.model_path = path;
        check_throws<std::runtime_error>(bad, name);
    };
    bad_model("missing model", valid.model_path);
    bad_model("directory as model", directory.path());
    bad_model("empty model file", directory.write("empty.gguf", ""));
    bad_model("non-GGUF model file", directory.write("text.gguf", "this is not a model"));
    bad_model("truncated GGUF header",
              directory.write("truncated.gguf", std::string("GGUF\x03\0\0\0", 8)));
    bad_model("GGUF without metadata or tensors",
              directory.write("bare.gguf", std::string("GGUF\x03\0\0\0", 8) + std::string(16, '\0')));
}

void run_model_checks(const fs::path& model) {
    GenerationOptions options;
    options.model_path = model;
    options.prompt = "Name three primary colors in one short sentence. /no_think";

    const GenerationResult first = quantleak::generate(options);
    std::cout << "response (" << first.generated_tokens << " tokens): " << first.text << '\n';
    check(first.text.find_first_not_of(" \t\r\n") != std::string::npos, "nonempty response");
    check(first.generated_tokens > 0 && first.generated_tokens <= options.max_tokens,
          "token count within limit");
    check((first.stop_reason == StopReason::token_limit) ==
                  (first.generated_tokens == options.max_tokens),
          "stop reason matches token count");

    const GenerationResult second = quantleak::generate(options);
    check(second.text == first.text && second.generated_tokens == first.generated_tokens &&
              second.stop_reason == first.stop_reason,
          "same seed repeats the result");

    GenerationOptions one = options;
    one.max_tokens = 1;
    const GenerationResult single = quantleak::generate(one);
    check(single.generated_tokens == 1 && single.stop_reason == StopReason::token_limit,
          "one-token limit");
    check(first.text.starts_with(single.text), "one-token result is a prefix of the full result");

    // Sampling must depend on the seed. An open-ended prompt that several seeds
    // all answer identically would mean the seed is ignored.
    GenerationOptions varied = options;
    varied.prompt = "Invent a name for a fantasy city and describe it. /no_think";
    varied.max_tokens = 32;
    varied.seed = 1;
    const std::string baseline = quantleak::generate(varied).text;
    bool differs = false;
    for (std::uint32_t seed = 2; seed <= 4 && !differs; ++seed) {
        varied.seed = seed;
        differs = quantleak::generate(varied).text != baseline;
    }
    check(differs, "different seeds vary the result");

    // A prompt longer than the default 2048-token batch must be split.
    GenerationOptions longer = options;
    longer.context_length = 4096;
    longer.max_tokens = 1;
    longer.prompt.clear();
    for (int i = 0; i < 2500; ++i) {
        longer.prompt += "word ";
    }
    longer.prompt += "/no_think";
    check(quantleak::generate(longer).generated_tokens == 1, "prompt spanning several batches");

    longer.context_length = 2048;
    check_throws<std::invalid_argument>(longer, "prompt exceeding the context");

    GenerationOptions tight = options;
    tight.context_length = 32;
    tight.max_tokens = 32;
    check_throws<std::invalid_argument>(tight, "output budget leaving no room for the prompt");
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
