#include "quantleak/environment.hpp"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream f(argv[1]); nlohmann::json fixture; f >> fixture;
    int failed = 0;
    for (const auto& test : fixture.at("cases")) {
        auto got = quantleak::compare_environment(test.at("recorded"),test.at("current"));
        nlohmann::json incompatible = nlohmann::json::array(), changes = nlohmann::json::array();
        for (const auto& d : got.incompatible) incompatible.push_back({{"field",d.field},{"kind",d.kind}});
        for (const auto& d : got.recorded_changes) changes.push_back(d.field);
        const auto& expected = test.at("expected");
        if (got.compatible() != expected.at("compatible") || incompatible != expected.at("incompatible") || changes != expected.at("recorded_changes")) {
            std::cerr << test.at("name") << ": " << incompatible << " " << changes << '\n'; ++failed;
        }
    }
    // Amendment A2: 23 normative cases; a truncated fixture must not pass silently.
    if (fixture.at("cases").size() != 23) {
        std::cerr << "expected 23 fixture cases, found " << fixture.at("cases").size() << '\n'; ++failed;
    }
    std::cout << fixture.at("cases").size() << " cases, " << failed << " failed\n";
    return failed ? 1 : 0;
}
