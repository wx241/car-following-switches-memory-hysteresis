// The run of one start of the first part at each step of the part, one step after another.
//
// Each run lasts 3,600 s and passes every step's end to the job's ring. The counts of the steps in each regime are
// copied when the window of the last 1,200 s starts, so that the window's own counts are their difference at the end.
// The leader starts at position zero and has no length, so the spacing is the leader's position less the follower's.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "leaders.hpp"
#include "loop.hpp"
#include "part1.hpp"
#include "window.hpp"

#include "car_following/compare.hpp"

#include <array>
#include <cstddef>

namespace rate_test {

template <arm A, cf::comparison_policy C>
[[nodiscard]] auto make_part1_run(const typename A::template params<float>& p, const start_spec& s, const std::size_t k)
    -> follower_run<A, double, C>
{
    return follower_run<A, double, C>{p, s.memory,
                                      profile_leader<double, constant_profile, C>(constant_profile{s.leader_speed}, k),
                                      k, 0.0, start_by_spacing<double>{s.spacing, s.speed}};
}

// The regime counts of a window: the counts at its end less those at its start.
[[nodiscard]] inline auto window_counts(const run_counts& start, const run_counts& end) noexcept
    -> std::array<std::size_t, regime_codes>
{
    auto out = std::array<std::size_t, regime_codes>{};
    for (std::size_t i = 0; i < regime_codes; ++i) {
        out[i] = end.regimes[i] - start.regimes[i];
    }
    return out;
}

// One start at one step: run to the window's start, copy the counts, run to the end, and take the window's numbers.
template <arm A, cf::comparison_policy C>
[[nodiscard]] auto run_step(const typename A::template params<float>& p, const start_spec& s, const std::size_t k,
                            sample_ring& ring) -> step_record
{
    ring.clear();
    auto run = make_part1_run<A, C>(p, s, k);
    const auto push = [&ring](const trajectory_sample<double>& x) {
        ring.push({x.spacing, x.v, x.v_leader});
    };
    run.advance(steps_in(run_seconds - window_seconds, k), push);
    const auto at_window = run.counts();
    run.advance(steps_in(window_seconds, k), push);
    const auto n = steps_in(window_seconds, k);
    const auto dt = run.dt();
    return {.k = k,
            .end_time = static_cast<double>(run.counts().steps) * dt,
            .counts = run.counts(),
            .window_regimes = window_counts(at_window, run.counts()),
            .window_guards = run.counts().guard_activations - at_window.guard_activations,
            .window = window_statistics<C>(ring, n, dt),
            .halves = half_statistics<C>(ring, n, dt),
            .oscillation = oscillation_statistics<C>(ring, n, dt)};
}

// One start at every step of the part.
template <arm A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_start(const typename A::template params<float>& p, const start_spec& s, part1_workspace& w)
    -> start_record
{
    auto rec = start_record{.spec = s};
    for (std::size_t i = 0; i < part1_steps.size(); ++i) {
        rec.steps[i] = run_step<A, C>(p, s, part1_steps[i], w.ring);
    }
    return rec;
}

} // namespace rate_test
