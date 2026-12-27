#include "quantleak/build_info.hpp"

#include "quantleak_git_revision.hpp"

#include <string_view>

namespace quantleak {

BuildInfo build_info() {
    BuildInfo info{QUANTLEAK_VERSION, {}, {}, QUANTLEAK_LLAMA_REVISION, QUANTLEAK_COMPILER,
                   QUANTLEAK_BUILD_TYPE};
    if (constexpr std::string_view revision = QUANTLEAK_GIT_REVISION; !revision.empty()) {
        info.git_revision = revision;
        info.git_dirty = QUANTLEAK_GIT_DIRTY != 0;
    }
    return info;
}

} // namespace quantleak
