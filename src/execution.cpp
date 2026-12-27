// Hardware-independent parts of execution backend selection. Worker A owns the
// llama.cpp side (src/inference.cpp, src/llama_support.*, src/conversation.cpp).

#include "quantleak/execution.hpp"

#include "execution_cli.hpp"

#include <stdexcept>
#include <string>

namespace quantleak {

bool backend_compiled(Backend backend) noexcept {
    switch (backend) {
    case Backend::cpu:
        return true;
    case Backend::cuda:
#if defined(QUANTLEAK_CUDA_BUILD)
        return true;
#else
        return false;
#endif
    }
    return false;
}

void validate_execution_options(const ExecutionOptions& options) {
    if (options.backend == Backend::cpu) {
        if (options.gpu_layers) {
            throw std::invalid_argument("GPU layers require the cuda backend");
        }
        if (options.main_gpu != 0) {
            throw std::invalid_argument("a main GPU requires the cuda backend");
        }
        return;
    }
    if (options.gpu_layers && (*options.gpu_layers == 0 || *options.gpu_layers > max_gpu_layers)) {
        throw std::invalid_argument("GPU layers must be between 1 and " +
                                    std::to_string(max_gpu_layers) + ", or all");
    }
}

} // namespace quantleak
