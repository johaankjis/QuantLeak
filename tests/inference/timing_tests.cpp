// Drives the timing boundaries with a controlled clock. Needs no model.

#include "inference_timing.hpp"

#include <chrono>
#include <iostream>
#include <string_view>

namespace {

using namespace std::chrono_literals;
using quantleak::InferenceTimings;

int failures = 0;

void check(bool condition, std::string_view name) {
    std::cout << (condition ? "ok   " : "FAIL ") << name << '\n';
    if (!condition) {
        ++failures;
    }
}

struct ManualClock {
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<ManualClock>;
    static constexpr bool is_steady = true;

    static time_point now() { return current; }
    static void advance(duration step) { current += step; }

    // A nonzero origin exposes any use of an unset boundary.
    static inline time_point current{1h};
};

using Timer = quantleak::InferenceTimer<ManualClock>;

// Every step has a distinct length, so a misplaced boundary changes a result.
Timer timer_after_prompt() {
    Timer timer;
    timer.load_started();
    ManualClock::advance(1000ns);
    timer.load_finished();
    ManualClock::advance(200ns);
    timer.prompt_tokenized();
    ManualClock::advance(30ns);
    timer.setup_finished();
    ManualClock::advance(50000ns);
    timer.prompt_evaluated();
    return timer;
}

void sample_after(Timer& timer, std::chrono::nanoseconds step, bool end_of_generation = false) {
    ManualClock::advance(step);
    timer.token_sampled(end_of_generation);
}

void check_prompt_phases(const InferenceTimings& timings, std::string_view name) {
    check(timings.model_load == 1000ns && timings.tokenization == 200ns &&
              timings.context_setup == 30ns && timings.prompt_evaluation == 50000ns,
          name);
}

void test_no_token() {
    Timer timer = timer_after_prompt();
    sample_after(timer, 4ns, true);
    const InferenceTimings timings = timer.timings();
    check_prompt_phases(timings, "no token: load, tokenization, setup and prompt durations");
    check(!timings.time_to_first_token, "no token: no time to first token");
    check(!timings.generation, "no token: no generation duration");
}

void test_one_token() {
    Timer timer = timer_after_prompt();
    sample_after(timer, 4ns);
    const InferenceTimings limited = timer.timings();
    check_prompt_phases(limited, "one token: load, tokenization, setup and prompt durations");
    check(limited.time_to_first_token == 50234ns,
          "one token: time to first token starts after loading");
    check(!limited.generation, "one token: no generation duration");

    sample_after(timer, 700ns, true);
    const InferenceTimings ended = timer.timings();
    check(ended.time_to_first_token == 50234ns && !ended.generation,
          "one token: end of generation adds no duration");
}

void test_many_tokens() {
    Timer timer = timer_after_prompt();
    sample_after(timer, 4ns);
    sample_after(timer, 10ns);
    check(timer.timings().generation == 10ns, "two tokens: one interval without prompt work");
    sample_after(timer, 20ns);
    sample_after(timer, 40ns);

    ManualClock::advance(9000ns);
    const InferenceTimings timings = timer.timings();
    check_prompt_phases(timings, "many tokens: load, tokenization, setup and prompt durations");
    check(timings.time_to_first_token == 50234ns, "many tokens: first token is kept");
    check(timings.generation == 70ns, "many tokens: generation ends at the last token");

    sample_after(timer, 700ns, true);
    check(timer.timings().generation == 70ns,
          "many tokens: end of generation does not extend the duration");
}

void test_equal_instants() {
    Timer timer = timer_after_prompt();
    sample_after(timer, 4ns);
    sample_after(timer, 0ns);
    check(timer.timings().generation == 0ns,
          "two tokens at the same instant have a zero, not a missing, duration");
}

} // namespace

int main() {
    test_no_token();
    test_one_token();
    test_many_tokens();
    test_equal_instants();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    return 0;
}
