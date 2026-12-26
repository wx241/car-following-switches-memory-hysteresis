// The scalar replay: a model drives the follower behind the recorded leader, one frame at a time, with the episode's
// frame interval dt as the step.
//
// The follower starts at its recorded position and speed. At each frame the model gives an acceleration from the gap,
// the speed difference and the speed, and the replay moves the follower by forward Euler: the speed to
// max(0, v + a dt), the position by the old speed, v dt. A model with memory starts from the follower's recorded
// acceleration at the first frame, and also sees the leader's speed and its acceleration read from the record.
#pragma once

#include "compare.hpp"
#include "episode.hpp"
#include "model.hpp"
#include "observed_accel.hpp"
#include "position.hpp"
#include "settings.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace car_following {

struct replay_result {
    std::vector<position> x_sim;  // the simulated follower's positions, in the precision of position.hpp
    std::vector<float> v_sim;  // the simulated follower's speeds
    std::vector<float> s_sim;  // the simulated spacings
};

namespace detail {

struct no_replay_state {};

template <model M>
[[nodiscard]] auto make_replay_state(const Episode& episode) noexcept
{
    if constexpr (stateful_model<M>) {
        return make_initial_state<M>(episode, observed_initial_accel(episode));
    } else {
        return no_replay_state{};
    }
}

} // namespace detail

// Replays into a result whose vectors already hold one element per frame the episode holds. An episode that holds no
// frame leaves the result as it is.
template <model M, comparison_policy C = plain>
auto replay_episode_into(const Episode& episode, const typename M::template params<float>& p, const settings& s,
                         replay_result& result) noexcept -> void
{
    const auto n = episode.frames.size();
    if (n == 0) {
        return;
    }
    const auto L_leader = episode.header.L_leader;
    const auto dt = frame_interval(episode);
    result.x_sim[0] = to_position(episode.frames[0].x_follower);
    result.v_sim[0] = episode.frames[0].v_follower;
    result.s_sim[0] = gap_between(to_position(episode.frames[0].x_leader), result.x_sim[0], L_leader);
    [[maybe_unused]] auto state = detail::make_replay_state<M>(episode);
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // In-place updates of the replay's own arrays, the inner loop of every experiment.
        const auto x_leader_k = episode.frames[k].x_leader;
        const auto v_leader_k = episode.frames[k].v_leader;
        const auto gap_k = gap_between(to_position(x_leader_k), result.x_sim[k], L_leader);
        const auto dv_k = result.v_sim[k] - v_leader_k;
        auto a_k = 0.0f;
        if constexpr (stateful_model<M>) {
            a_k = M::template step<C>(gap_k, dv_k, result.v_sim[k], v_leader_k, observed_leader_accel(episode, k),
                                      state, p, s, dt);
        } else {
            a_k = M::template acceleration<C>(gap_k, dv_k, result.v_sim[k], p, s);
        }
        result.v_sim[k + 1] = std::max(0.0f, result.v_sim[k] + a_k * dt);
        result.x_sim[k + 1] = advance_position(result.x_sim[k], result.v_sim[k], dt);
        result.s_sim[k + 1] = gap_between(to_position(episode.frames[k + 1].x_leader), result.x_sim[k + 1], L_leader);
    }
}

// Replays into a new result.
template <model M, comparison_policy C = plain>
[[nodiscard]] auto replay_episode(const Episode& episode, const typename M::template params<float>& p,
                                  const settings& s) -> replay_result
{
    const auto n = episode.frames.size();
    auto result = replay_result{
        .x_sim = std::vector<position>(n),
        .v_sim = std::vector<float>(n),
        .s_sim = std::vector<float>(n),
    };
    replay_episode_into<M, C>(episode, p, s, result);
    return result;
}

} // namespace car_following
