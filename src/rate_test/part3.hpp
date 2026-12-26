// The third part's replays: each model behind a recorded leader, from the recorded follower's first state.
//
// The replay runs at k = 4 in the double instance, with the stored value at -cc7 for a model with memory. A recorded
// follower whose first speed is below zero starts at zero, and is counted, since the kernels take a square root of the
// speed. The speed and the gap are kept at every frame. A replay that collides stops there, and its later frames are
// not numbers; one whose gap exceeds 200 m is marked. The analysis leaves both out and counts them.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "leaders.hpp"
#include "loop.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"

#include <cstddef>
#include <limits>
#include <vector>

namespace rate_test {

inline constexpr std::size_t part3_k = 4;
inline constexpr double part3_gap_limit = 200.0;

struct recorded_replay {
    std::vector<float> speed;
    std::vector<float> gap;
    bool collided = false;
    bool gap_exceeded = false;
    bool clamped_start = false;
    std::size_t emergency_steps = 0;
};

template <arm A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto replay_recorded(const typename A::template params<float>& p, const cf::Episode& ep,
                                   const std::size_t k = part3_k) -> recorded_replay
{
    const auto n = ep.frames.size();
    const auto& f0 = ep.frames[0];
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    auto out = recorded_replay{.speed = std::vector<float>(n, nan), .gap = std::vector<float>(n, nan)};
    out.clamped_start = C::lt(f0.v_follower, 0.0f);
    const auto v0 = out.clamped_start ? 0.0 : static_cast<double>(f0.v_follower);
    // The leader reads the episode's frames by reference, and the episode outlives the run.
    auto run = follower_run<A, double, C>{p, later_parts_memory<A>(), recorded_leader<double, C>(ep, k), k,
                                         static_cast<double>(ep.header.L_leader),
                                         start_at<double>{static_cast<double>(f0.x_follower), v0}};
    const auto first = run.sample();
    out.speed[0] = static_cast<float>(first.v);
    out.gap[0] = static_cast<float>(first.spacing);
    run.advance((n - 1) * k, [&](const trajectory_sample<double>& s) {
        if (s.step % k != 0) {
            return;
        }
        out.speed[s.step / k] = static_cast<float>(s.v);
        out.gap[s.step / k] = static_cast<float>(s.spacing);
        out.gap_exceeded = out.gap_exceeded || C::gt(s.spacing, part3_gap_limit);
    });
    out.collided = run.counts().collided;
    out.emergency_steps = run.counts().emergency_steps;
    return out;
}

} // namespace rate_test
