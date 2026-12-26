// Three synthetic episodes for the self-test, built in code: a leader that follows a piecewise linear speed profile,
// and a follower driven by the intelligent driver model in double with fixed parameters.
#pragma once

#include "car_following/episode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <span>
#include <vector>

namespace second_test {

// A knot of the leader's speed profile: a time in seconds and a speed in metres per second.
struct Knot {
    double t;
    double v;
};

// The leader's speed at time t, linear between the knots and constant beyond the ends.
[[nodiscard]] constexpr auto piecewise_speed(const std::span<const Knot> knots, const double t) noexcept -> double
{
    if (t <= knots.front().t) {
        return knots.front().v;
    }
    const auto next = std::ranges::find_if(knots, [t](const Knot& k) { return k.t > t; });
    if (next == knots.end()) {
        return knots.back().v;
    }
    const auto& a = *std::prev(next);
    return a.v + (next->v - a.v) * (t - a.t) / (next->t - a.t);
}

// The follower that produces the observations: the intelligent driver model in double with v0 30 m/s, s0 2 m,
// T 1.2 s, a 1.5 m/s^2 and b 2 m/s^2.
[[nodiscard]] inline auto synthetic_follower_accel(const double gap, const double dv, const double v) noexcept -> double
{
    const auto s_star = 2.0 + v * 1.2 + v * dv / (2.0 * std::sqrt(1.5 * 2.0));
    const auto r = v / 30.0;
    return 1.5 * (1.0 - r * r * r * r - (s_star / gap) * (s_star / gap));
}

struct SyntheticSpec {
    std::int32_t id;
    std::int32_t n_frames;
    double gap0;
    double v_follower0;
    std::span<const Knot> leader;
};

// An episode of frames 0.1 s apart. The leader moves by the trapezoidal rule on its speeds, and the follower by forward
// Euler on its acceleration.
[[nodiscard]] inline auto make_episode(const SyntheticSpec& s) -> cf::Episode
{
    constexpr double dt = 0.1;
    constexpr double length = 4.5;
    auto ep = cf::Episode{};
    ep.header = cf::EpisodeHeader{.episode_id = s.id,
                                  .n_frames = s.n_frames,
                                  .L_leader = static_cast<float>(length),
                                  .L_follower = static_cast<float>(length)};
    auto xl = s.gap0 + length;
    auto xf = 0.0;
    auto vf = s.v_follower0;
    for (std::int32_t k = 0; k < s.n_frames; ++k) {
        // In place: the two vehicles' states, frame by frame.
        const auto t = dt * k;
        const auto vl = piecewise_speed(s.leader, t);
        const auto gap = xl - xf - length;
        ep.frames.push_back({k, static_cast<float>(xl), static_cast<float>(vl), static_cast<float>(xf),
                             static_cast<float>(vf), static_cast<float>(gap), static_cast<float>(vf - vl)});
        const auto a = synthetic_follower_accel(gap, vf - vl, vf);
        xl += 0.5 * (vl + piecewise_speed(s.leader, t + dt)) * dt;
        xf += vf * dt;
        vf = std::max(0.0, vf + a * dt);
    }
    return ep;
}

inline constexpr std::array<Knot, 8> stop_and_go{
    {{0, 10}, {5, 0}, {10, 0}, {16, 9}, {25, 9}, {30, 2}, {34, 2}, {40, 8}}};
inline constexpr std::array<Knot, 8> long_stop{{{0, 8}, {6, 0}, {9, 0}, {15, 12}, {30, 12}, {36, 1}, {42, 6}, {60, 6}}};
inline constexpr std::array<Knot, 3> no_stop{{{0, 15}, {20, 12}, {40, 15}}};

// Three episodes of 400, 600 and 400 frames, with identifiers 0, 26 and 52 as in a run.
[[nodiscard]] inline auto synthetic_episodes() -> std::vector<cf::Episode>
{
    return {make_episode({0, 400, 20.0, 12.0, stop_and_go}), make_episode({26, 600, 15.0, 9.5, long_stop}),
            make_episode({52, 400, 30.0, 15.0, no_stop})};
}

} // namespace second_test
