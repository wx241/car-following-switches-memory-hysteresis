// A model with a delay replayed as a recursion over arrays, written here without the library's delay buffer, replay
// or models, to check the delayed replay at one step per frame.
//
// At step k the stimulus is computed from the frame's gap, the follower's speed and the leader's speed; the stimulus
// d = tau / h steps back, with d not necessarily whole, is the one j = floor(d) steps back moved toward the one j + 1
// steps back by the fraction d - j; before the start the stimulus is the first one as first computed. The response
// gives the acceleration from that stimulus. Where the model keeps its own acceleration in the stimulus, its last
// element, the acceleration of step k is written there once computed. The speed moves by forward Euler floored at
// zero, the position by the old speed.
#pragma once

#include "car_following/episode.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace car_following::testing {

// The follower's speeds at every frame.
template <std::size_t N, bool KeepsAcceleration, class Stimulus, class Response>
[[nodiscard]] auto delayed_recursion(const Episode& episode, const float tau, const Stimulus& stimulus,
                                     const Response& response) -> std::vector<float>
{
    using values = std::array<float, N>;
    const auto n = episode.frames.size();
    const auto dt = frame_interval(episode);
    const auto d = tau / dt;
    const auto j = static_cast<std::size_t>(d);
    const auto w = d - static_cast<float>(j);
    auto x = std::vector<float>(n);
    auto v = std::vector<float>(n);
    auto history = std::vector<values>{};
    x[0] = episode.frames[0].x_follower;
    v[0] = episode.frames[0].v_follower;
    const auto first = stimulus(episode.frames[0].x_leader - x[0] - episode.header.L_leader, v[0],
                                episode.frames[0].v_leader);
    const auto back = [&](const std::size_t k, const std::size_t steps) {
        return (k >= steps) ? history[k - steps] : first;
    };
    for (std::size_t k = 0; k + 1 < n; ++k) {
        const auto gap = episode.frames[k].x_leader - x[k] - episode.header.L_leader;
        history.push_back(stimulus(gap, v[k], episode.frames[k].v_leader));
        const auto newer = back(k, j);
        const auto older = back(k, j + 1);
        auto past = values{};
        for (std::size_t m = 0; m < N; ++m) {
            past[m] = newer[m] + (older[m] - newer[m]) * w;
        }
        const auto a = response(past);
        if constexpr (KeepsAcceleration) {
            history[k][N - 1] = a;
        }
        x[k + 1] = x[k] + v[k] * dt;
        v[k + 1] = std::max(0.0f, v[k] + a * dt);
    }
    return v;
}

} // namespace car_following::testing
