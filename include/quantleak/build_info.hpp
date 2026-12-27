#ifndef QUANTLEAK_BUILD_INFO_HPP
#define QUANTLEAK_BUILD_INFO_HPP

#include <optional>
#include <string>

namespace quantleak {

struct BuildInfo {
    std::string version;
    std::optional<std::string> git_revision; // empty outside a Git checkout
    std::optional<bool> git_dirty;           // tracked files differed from git_revision
    std::string llama_revision;
    std::string compiler;
    std::string build_type;
};

[[nodiscard]] BuildInfo build_info();

} // namespace quantleak

#endif
