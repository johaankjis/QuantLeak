// write_file_atomically with injected file-operation failures. The target directory is
// writable throughout, so the results do not depend on the user, root included.

#include "../check.hpp"
#include "atomic_write.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>

#include <unistd.h>

namespace {

using namespace quantleak;
namespace fs = std::filesystem;

std::string read_all(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::ptrdiff_t entries(const fs::path& dir) {
    return std::distance(fs::directory_iterator(dir), fs::directory_iterator{});
}

// Fails with errno set to error.
int fail(int error) {
    errno = error;
    return -1;
}

void expect_failure(const fs::path& dir, const std::string& name, const std::string& step,
                    int error, const std::function<void(AtomicWriteOperations&)>& inject) {
    const fs::path existing = dir / "keep.json";
    std::ofstream(existing, std::ios::binary) << "original\n";
    for (const fs::path& target : {existing, dir / "new.json"}) {
        const std::string label = name + " (" + target.filename().string() + "): ";
        AtomicWriteOperations operations = posix_atomic_write_operations();
        // Every descriptor opened must be closed again, whatever fails.
        int open_files = 0;
        operations.open = [&, real = operations.open](const char* path, int flags, mode_t mode) {
            const int fd = real(path, flags, mode);
            open_files += fd >= 0 ? 1 : 0;
            return fd;
        };
        operations.close = [&, real = operations.close](int fd) {
            --open_files;
            return real(fd);
        };
        inject(operations);
        std::string message;
        try {
            write_file_atomically(target, "replacement\n", operations);
        } catch (const std::runtime_error& failure) {
            message = failure.what();
        }
        check(message.find(step) != std::string::npos &&
                  message.find(std::strerror(error)) != std::string::npos,
              label + "error names the step and cause");
        check(read_all(existing) == "original\n", label + "existing file untouched");
        check(entries(dir) == 1, label + "no temporary or partial file left");
        check(open_files == 0, label + "no file descriptor leaked");
    }
}

void test_failures(const fs::path& dir) {
    for (const int error : {EACCES, EPERM, EROFS}) {
        expect_failure(dir, "create denied, errno " + std::to_string(error),
                       "failed to create temporary output file", error, [error](auto& operations) {
                           operations.open = [error](const char*, int, mode_t) {
                               return fail(error);
                           };
                       });
    }
    expect_failure(dir, "disk full after a partial write", "failed to write output file", ENOSPC,
                   [](auto& operations) {
                       operations.write = [real = operations.write, calls = 0](
                                              int fd, const void* data,
                                              std::size_t size) mutable -> ssize_t {
                           return calls++ == 0 ? real(fd, data, std::min<std::size_t>(size, 3))
                                               : fail(ENOSPC);
                       };
                   });
    expect_failure(dir, "flush error", "failed to flush output file", EIO, [](auto& operations) {
        operations.fsync = [](int) { return fail(EIO); };
    });
    expect_failure(dir, "close error", "failed to close output file", EIO, [](auto& operations) {
        operations.close = [real = operations.close](int fd) {
            real(fd);
            return fail(EIO);
        };
    });
    expect_failure(dir, "replace denied", "failed to replace output file", EACCES,
                   [](auto& operations) {
                       operations.rename = [](const char*, const char*) { return fail(EACCES); };
                   });
}

void test_recoverable_conditions(const fs::path& dir) {
    AtomicWriteOperations operations = posix_atomic_write_operations();
    int opens = 0;
    operations.open = [&, real = operations.open](const char* path, int flags, mode_t mode) {
        return opens++ == 0 ? fail(EEXIST) : real(path, flags, mode);
    };
    int writes = 0;
    operations.write = [&, real = operations.write](int fd, const void* data,
                                                    std::size_t size) -> ssize_t {
        return writes++ == 0 ? fail(EINTR) : real(fd, data, std::min<std::size_t>(size, 4));
    };
    operations.fsync = [](int) { return fail(EINVAL); }; // file system without fsync
    const fs::path target = dir / "keep.json";
    write_file_atomically(target, "replacement\n", operations);
    check(read_all(target) == "replacement\n",
          "name collision, interrupted and short writes, and unsupported fsync are handled");
    check(opens == 2 && writes == 4, "the injected conditions were exercised");
    check(entries(dir) == 1, "no temporary file left after success");
}

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() /
                         ("quantleak-atomic-write-test-" + std::to_string(std::random_device{}()));
    std::cout << "effective uid: " << ::geteuid() << '\n';
    try {
        fs::create_directory(dir);
        test_failures(dir);
        test_recoverable_conditions(dir);
    } catch (const std::exception& error) {
        check(false, error.what());
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    return finish();
}
