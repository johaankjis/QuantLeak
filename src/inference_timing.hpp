#ifndef QUANTLEAK_INFERENCE_TIMING_HPP
#define QUANTLEAK_INFERENCE_TIMING_HPP

#include "quantleak/inference.hpp"

#include <chrono>
#include <optional>

namespace quantleak {

// Records the inference boundaries of docs/milestones/m2-contract.md. Each
// member function reads the clock once and must be called at its boundary, in
// declaration order. Clock provides time_point and a static now().
template <typename Clock = std::chrono::steady_clock>
class InferenceTimer {
public:
    void load_started() { load_start_ = Clock::now(); }
    void load_finished() { load_end_ = Clock::now(); }
    void prompt_tokenized() { tokenize_end_ = Clock::now(); }
    void setup_finished() { setup_end_ = Clock::now(); }
    void prompt_evaluated() { prompt_end_ = Clock::now(); }

    // An end-of-generation token is not a boundary and leaves the timings unchanged.
    void token_sampled(bool end_of_generation) {
        const TimePoint now = Clock::now();
        if (end_of_generation) {
            return;
        }
        if (!first_token_) {
            first_token_ = now;
        } else {
            later_token_ = now;
        }
    }

    [[nodiscard]] InferenceTimings timings() const {
        InferenceTimings result;
        result.model_load = between(load_start_, load_end_);
        result.tokenization = between(load_end_, tokenize_end_);
        result.context_setup = between(tokenize_end_, setup_end_);
        result.prompt_evaluation = between(setup_end_, prompt_end_);
        if (first_token_) {
            result.time_to_first_token = between(load_end_, *first_token_);
        }
        if (later_token_) {
            result.generation = between(*first_token_, *later_token_);
        }
        return result;
    }

private:
    using TimePoint = typename Clock::time_point;

    static std::chrono::nanoseconds between(TimePoint begin, TimePoint end) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin);
    }

    TimePoint load_start_{};
    TimePoint load_end_{};
    TimePoint tokenize_end_{};
    TimePoint setup_end_{};
    TimePoint prompt_end_{};
    std::optional<TimePoint> first_token_;
    std::optional<TimePoint> later_token_; // most recent token after the first
};

} // namespace quantleak

#endif
