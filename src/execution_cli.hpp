#ifndef QUANTLEAK_EXECUTION_CLI_HPP
#define QUANTLEAK_EXECUTION_CLI_HPP

// Shared parsing of --backend and --gpu-layers for every command. Frozen for
// Milestone 4A; see docs/milestones/m4a-contract.md, section "Command options".

#include "quantleak/execution.hpp"

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace quantleak {

inline constexpr std::uint32_t max_gpu_layers = 4096;

inline constexpr std::string_view execution_usage =
    "[--backend cpu|cuda] [--gpu-layers N|all]";

class ExecutionOptionParser {
public:
    // True when option is an execution option, which it then applies. Throws
    // std::invalid_argument for a repeated option or an invalid value.
    bool apply(std::string_view option, std::string_view value) {
        if (option == "--backend") {
            once(backend_seen_, option);
            const auto backend = parse_backend(value);
            if (!backend) {
                throw std::invalid_argument("--backend must be cpu or cuda");
            }
            options_.backend = *backend;
            return true;
        }
        if (option == "--gpu-layers") {
            once(layers_seen_, option);
            if (value == "all") {
                all_layers_ = true;
                return true;
            }
            std::uint32_t layers = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), layers);
            if (error != std::errc{} || end != value.data() + value.size() || layers == 0 ||
                layers > max_gpu_layers) {
                throw std::invalid_argument("--gpu-layers must be all or between 1 and " +
                                            std::to_string(max_gpu_layers));
            }
            options_.gpu_layers = layers;
            return true;
        }
        return false;
    }

    [[nodiscard]] static bool is_execution_option(std::string_view option) {
        return option == "--backend" || option == "--gpu-layers";
    }

    // Validates the combination and the build. Throws std::invalid_argument.
    [[nodiscard]] ExecutionOptions finish() const {
        if (layers_seen_ && options_.backend != Backend::cuda) {
            throw std::invalid_argument("--gpu-layers requires --backend cuda");
        }
        if (!backend_compiled(options_.backend)) {
            throw std::invalid_argument(
                "this build does not include the " + std::string(to_string(options_.backend)) +
                " backend; configure with -DQUANTLEAK_ENABLE_CUDA=ON on a CUDA system");
        }
        validate_execution_options(options_);
        return options_;
    }

private:
    static void once(bool& seen, std::string_view option) {
        if (seen) {
            throw std::invalid_argument("repeated option '" + std::string(option) + "'");
        }
        seen = true;
    }

    ExecutionOptions options_;
    bool backend_seen_ = false;
    bool layers_seen_ = false;
    bool all_layers_ = false; // gpu_layers stays empty, meaning all
};

// Command-line form of the options, for reproduction commands.
[[nodiscard]] inline std::string execution_arguments(const ExecutionOptions& options) {
    std::string text = "--backend " + std::string(to_string(options.backend));
    if (options.backend == Backend::cuda) {
        text += " --gpu-layers " +
                (options.gpu_layers ? std::to_string(*options.gpu_layers) : std::string("all"));
    }
    return text;
}

} // namespace quantleak

#endif
