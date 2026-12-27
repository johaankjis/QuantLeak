#ifndef QUANTLEAK_TESTS_CHECK_HPP
#define QUANTLEAK_TESTS_CHECK_HPP

#include <iostream>
#include <string_view>

inline int failures = 0;

inline void check(bool condition, std::string_view name) {
    std::cout << (condition ? "ok   " : "FAIL ") << name << '\n';
    if (!condition) {
        ++failures;
    }
}

inline int finish() {
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    return 0;
}

#endif
