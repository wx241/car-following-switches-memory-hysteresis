// The first part: what each model does behind a leader at a constant speed, measured at five steps.
//
// The leader holds one of 13 speeds, and for the optimal velocity model and the intelligent driver model also a
// fourteenth, 32 m/s. A start is one of 40 spacings in geometric steps from 0.5 to 3 times s_ref = 2 + v, at one of three
// speeds (the leader's, 1 m/s above, and 1 m/s below but not below zero), and for a model with memory, one of its two
// starting states. Each start runs for 3,600 s at k of 1, 2, 4, 8 and 16. The program writes, for each start and k,
// the counts of the whole run, the steps in each regime over the window of the last 1,200 s, the statistics of that
// window and of its two halves, and the number and mean length of the periods, and for a model with guards their
// activations over the run and over the window. It forms no description and no class.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "loop.hpp"
#include "window.hpp"

#include "car_following/compare.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <generator>
#include <ranges>

namespace rate_test {

inline constexpr std::array<double, 14> part1_speeds{1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 32};
// The speeds every arm runs; the last speed of the list is run only by the arms that run_fast_leader names.
inline constexpr std::size_t common_speeds = 13;
inline constexpr std::size_t spacings_per_speed = 40;
inline constexpr std::size_t start_speeds = 3;
inline constexpr std::size_t starts_per_memory = spacings_per_speed * start_speeds;
inline constexpr std::array<std::size_t, 5> part1_steps{1, 2, 4, 8, 16};
inline constexpr std::size_t run_seconds = 3600;
inline constexpr std::size_t window_seconds = 1200;
static_assert(starts_per_memory == 120 && window_seconds < run_seconds);
static_assert(std::ranges::is_sorted(part1_steps) && part1_steps.back() <= max_substeps);

// Whether an arm runs the leader at 32 m/s, which is above the speed that the optimal velocity model, the intelligent
// driver model and Ni's model at its published values are willing to drive.
[[nodiscard]] constexpr auto run_fast_leader(const std::size_t arm_index) noexcept -> bool
{
    const auto f = arms::families[arm_index];
    return arms::names[arm_index] == "ovm" || f == vector_family::idm || f == vector_family::ni;
}

// The number of leader speeds an arm runs.
[[nodiscard]] constexpr auto speeds_of(const std::size_t arm_index) noexcept -> std::size_t
{
    return run_fast_leader(arm_index) ? part1_speeds.size() : common_speeds;
}

// One start: the leader's speed, the start's speed and spacing, and its memory.
struct start_spec {
    std::size_t speed_index;
    double leader_speed;
    std::size_t start;  // speed_index_of_start * 40 + spacing_index
    double speed;
    double spacing;
    memory_start memory;
};

// The 120 starts at a leader speed for one memory state, in order of start speed and spacing.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto starts_at(const std::size_t speed_index, const memory_start m) -> std::generator<start_spec>
{
    const auto v = part1_speeds[speed_index];
    const auto s_ref = 2.0 + v;
    const auto offsets = std::array{0.0, 1.0, -1.0};
    for (std::size_t si = 0; si < start_speeds; ++si) {
        for (std::size_t j = 0; j < spacings_per_speed; ++j) {
            const auto factor = 0.5 * std::pow(6.0, static_cast<double>(j) / 39.0);
            co_yield start_spec{speed_index, v, si * spacings_per_speed + j, larger<C>(0.0, v + offsets[si]),
                                factor * s_ref, m};
        }
    }
}

// What one start gives at one step.
struct step_record {
    std::size_t k = 0;
    double end_time = 0.0;
    run_counts counts{};                                 // over the whole run
    std::array<std::size_t, regime_codes> window_regimes{};  // over the window
    std::size_t window_guards = 0;                           // over the window
    window_stats window{};
    half_stats halves{};
    oscillation_stats oscillation{};
};

struct start_record {
    start_spec spec;
    std::array<step_record, part1_steps.size()> steps{};
};

// The ring of a job: the last 1,200 s at the largest k of the first part, used by every k in turn.
struct part1_workspace {
    sample_ring ring{steps_in(window_seconds, part1_steps.back())};
};

} // namespace rate_test
