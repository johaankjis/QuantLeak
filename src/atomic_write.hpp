#ifndef QUANTLEAK_ATOMIC_WRITE_HPP
#define QUANTLEAK_ATOMIC_WRITE_HPP

// File-operation seam of write_file_atomically (quantleak/report.hpp), so tests can
// make any step fail, including where permissions do not apply (root). POSIX only.

#if defined(__unix__) || defined(__APPLE__)

#include <filesystem>
#include <functional>
#include <string_view>

#include <sys/types.h>

namespace quantleak {

// Each operation has the POSIX contract of its name, including errno.
struct AtomicWriteOperations {
    std::function<int(const char* path, int flags, mode_t mode)> open;
    std::function<ssize_t(int fd, const void* data, std::size_t size)> write;
    std::function<int(int fd)> fsync;
    std::function<int(int fd)> close;
    std::function<int(const char* from, const char* to)> rename;
};

[[nodiscard]] AtomicWriteOperations posix_atomic_write_operations();

void write_file_atomically(const std::filesystem::path& path, std::string_view contents,
                           const AtomicWriteOperations& operations);

} // namespace quantleak

#endif
#endif
