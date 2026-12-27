// write_file_atomically (quantleak/report.hpp) and its file-operation seam.

#include "atomic_write.hpp"
#include "quantleak/report.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#else
#include <fstream>
#endif

namespace quantleak {
namespace {

std::string make_temp_filename(const std::filesystem::path& target_filename,
                               std::uint64_t attempt) {
    std::random_device rd;
    const std::uint64_t r1 = (static_cast<std::uint64_t>(rd()) << 32U) | rd();
    const std::uint64_t r2 = (static_cast<std::uint64_t>(rd()) << 32U) | rd();
    char suffix[64];
#if defined(__unix__) || defined(__APPLE__)
    const long long pid = static_cast<long long>(::getpid());
#else
    const long long pid = 0;
#endif
    std::snprintf(suffix, sizeof(suffix), ".%lld.%llx%llx.%llu.tmp", pid,
                  static_cast<unsigned long long>(r1), static_cast<unsigned long long>(r2),
                  static_cast<unsigned long long>(attempt));
    const std::u8string u8name = target_filename.u8string();
    return ".quantleak-" + std::string(u8name.begin(), u8name.end()) + suffix;
}

// Validates path and creates its parent directory, which is returned.
std::filesystem::path prepare_output_directory(const std::filesystem::path& path) {
    const auto& native = path.native();
    if (native.empty() || native.find(std::filesystem::path::value_type{}) != native.npos) {
        throw std::runtime_error("output path is invalid");
    }
    const std::filesystem::path filename = path.filename();
    if (filename.empty() || filename == "." || filename == "..") {
        throw std::runtime_error("output path must name a file");
    }

    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        throw std::runtime_error("output path names a directory");
    }

    std::filesystem::path dir = path.parent_path();
    if (dir.empty()) {
        dir = ".";
    } else {
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            throw std::runtime_error("failed to create output directory: " + ec.message());
        }
    }
    return dir;
}

} // namespace

#if defined(__unix__) || defined(__APPLE__)

AtomicWriteOperations posix_atomic_write_operations() {
    return {[](const char* path, int flags, mode_t mode) { return ::open(path, flags, mode); },
            [](int fd, const void* data, std::size_t size) { return ::write(fd, data, size); },
            [](int fd) { return ::fsync(fd); },
            [](int fd) { return ::close(fd); },
            [](const char* from, const char* to) { return ::rename(from, to); }};
}

void write_file_atomically(const std::filesystem::path& path, std::string_view contents,
                           const AtomicWriteOperations& operations) {
    struct TempFileGuard {
        const AtomicWriteOperations& operations;
        int fd = -1;
        std::filesystem::path temp_path;
        bool committed = false;

        ~TempFileGuard() {
            if (fd >= 0) {
                operations.close(fd);
            }
            if (!committed && !temp_path.empty()) {
                std::error_code ignored;
                std::filesystem::remove(temp_path, ignored);
            }
        }
    };

    const std::filesystem::path dir = prepare_output_directory(path);
    const std::filesystem::path filename = path.filename();
    TempFileGuard guard{operations};
    for (std::uint64_t attempt = 0; attempt < 64; ++attempt) {
        const std::filesystem::path candidate = dir / make_temp_filename(filename, attempt);
        const int fd = operations.open(candidate.c_str(),
                                       O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        if (fd >= 0) {
            guard.fd = fd;
            guard.temp_path = candidate;
            break;
        }
        if (errno != EEXIST) {
            throw std::runtime_error(std::string("failed to create temporary output file: ") +
                                     std::strerror(errno));
        }
    }
    if (guard.fd < 0) {
        throw std::runtime_error("failed to allocate a unique temporary output file");
    }

    std::size_t written_total = 0;
    while (written_total < contents.size()) {
        const ssize_t n = operations.write(guard.fd, contents.data() + written_total,
                                           contents.size() - written_total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("failed to write output file: ") +
                                     std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("failed to write output file: zero-byte write");
        }
        written_total += static_cast<std::size_t>(n);
    }

    if (operations.fsync(guard.fd) != 0) {
        const int err = errno;
        if (err != EINVAL && err != EROFS && err != ENOTSUP) {
            throw std::runtime_error(std::string("failed to flush output file: ") +
                                     std::strerror(err));
        }
    }

    const int close_rc = operations.close(guard.fd);
    guard.fd = -1;
    if (close_rc != 0 && errno != EINTR) {
        throw std::runtime_error(std::string("failed to close output file: ") +
                                 std::strerror(errno));
    }

    if (operations.rename(guard.temp_path.c_str(), path.c_str()) != 0) {
        throw std::runtime_error(std::string("failed to replace output file: ") +
                                 std::strerror(errno));
    }
    guard.committed = true;
}

void write_file_atomically(const std::filesystem::path& path, std::string_view contents) {
    write_file_atomically(path, contents, posix_atomic_write_operations());
}

#else

void write_file_atomically(const std::filesystem::path& path, std::string_view contents) {
    const std::filesystem::path dir = prepare_output_directory(path);
    const std::filesystem::path filename = path.filename();
    std::error_code ec;
    std::filesystem::path temp_path;
    for (std::uint64_t attempt = 0; attempt < 64; ++attempt) {
        const std::filesystem::path candidate = dir / make_temp_filename(filename, attempt);
        if (!std::filesystem::exists(candidate, ec)) {
            temp_path = candidate;
            break;
        }
    }
    if (temp_path.empty()) {
        throw std::runtime_error("failed to allocate a unique temporary output file");
    }

    try {
        {
            std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("failed to open temporary output file");
            }
            if (!contents.empty()) {
                out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
            }
            out.flush();
            if (!out) {
                throw std::runtime_error("failed to write temporary output file");
            }
        }
        std::filesystem::rename(temp_path, path, ec);
        if (ec) {
            throw std::runtime_error("failed to replace output file: " + ec.message());
        }
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temp_path, ignored);
        throw;
    }
}

#endif

} // namespace quantleak
