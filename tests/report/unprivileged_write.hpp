#ifndef QUANTLEAK_TESTS_UNPRIVILEGED_WRITE_HPP
#define QUANTLEAK_TESTS_UNPRIVILEGED_WRITE_HPP

// Runs write_file_atomically in a forked child that file permissions apply to. As root
// the child becomes "nobody"; otherwise it keeps the caller's identity, so both kinds of
// host take the same path and expect the same result.

#include "quantleak/report.hpp"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <grp.h>
#include <pwd.h>
#include <sys/wait.h>
#include <unistd.h>

namespace quantleak::test {

enum class ChildWrite { written, permission_denied, other_failure, setup_failed };

inline std::string describe(ChildWrite result) {
    switch (result) {
    case ChildWrite::written: return "written";
    case ChildWrite::permission_denied: return "permission denied";
    case ChildWrite::other_failure: return "a different write failure";
    case ChildWrite::setup_failed: return "child setup failed (could not drop root?)";
    }
    return "unknown";
}

// Gives directory and the file in it to the unprivileged user when run as root.
inline ChildWrite write_as_unprivileged(const std::filesystem::path& directory,
                                        const std::string& filename, const std::string& contents) {
    const bool root = ::geteuid() == 0;
    uid_t uid = 65534;
    gid_t gid = 65534;
    if (root) {
        if (const passwd* nobody = ::getpwnam("nobody")) {
            uid = nobody->pw_uid;
            gid = nobody->pw_gid;
        }
        // Owned by the child, so the owner permission bits decide, as they do without root.
        if (::chown(directory.c_str(), uid, gid) != 0 ||
            ::chown((directory / filename).c_str(), uid, gid) != 0) {
            return ChildWrite::setup_failed;
        }
    }

    const pid_t child = ::fork();
    if (child < 0) {
        return ChildWrite::setup_failed;
    }
    if (child == 0) {
        // Enter the directory first: its parents may be closed to the unprivileged user.
        ChildWrite result = ChildWrite::setup_failed;
        if (::chdir(directory.c_str()) == 0 &&
            (!root || (::setgroups(0, nullptr) == 0 && ::setgid(gid) == 0 && ::setuid(uid) == 0 &&
                       ::geteuid() != 0))) {
            try {
                write_file_atomically(filename, contents);
                result = ChildWrite::written;
            } catch (const std::exception& error) {
                result = std::string(error.what()).find(std::strerror(EACCES)) != std::string::npos
                             ? ChildWrite::permission_denied
                             : ChildWrite::other_failure;
            }
        }
        ::_exit(static_cast<int>(result));
    }

    int status = 0;
    while (::waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) {
            return ChildWrite::setup_failed;
        }
    }
    return WIFEXITED(status) ? static_cast<ChildWrite>(WEXITSTATUS(status))
                             : ChildWrite::setup_failed;
}

} // namespace quantleak::test

#endif
