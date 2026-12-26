// The autoregressive objective with k integration steps per frame, for eight parameter vectors at a time and for one.
//
// The replay of replay_ar_simd.hpp takes one forward Euler step of the frame interval dt per frame; this one takes
// k = `settings::ar_substeps` steps of h = dt / k. Within a frame the leader's position and speed are interpolated
// linearly between the two recorded frames, and its acceleration is held at the frame's observed value. The residual is
// scored at the frames only, so every k is scored against the same data. A model's own terms that depend on the step
// use the sub-step: SUMO's collision guard and its bounds in finalizeSpeed divide by h. At k = 1 the leader's values
// are the frame's own and the step is dt / 1.0f, which is dt exactly, so the objective equals that of
// replay_ar_simd.hpp.
//
// This file holds the interpolation of the leader, the vector replay and its evaluator, and the scalar replay, which
// scores the speed residual with the scalar models' own arithmetic, one parameter vector at a time, and can also return
// the follower's speed at every frame or the root mean squared error of the spacing of the same trajectory. Of the
// models with memory, the vector replay supports SUMO's formulation only, the one that has a vector kernel at a step
// other than the frame interval.
#pragma once

#include "compare.hpp"
#include "episode.hpp"
#include "model.hpp"
#include "observed_accel.hpp"
#include "position.hpp"
#include "reflect.hpp"
#include "replay.hpp"
#include "replay_ar_simd.hpp"
#include "replay_simd.hpp"
#include "settings.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace car_following {

// The leader's position or speed at fraction j / n_sub of the frame from k to k + 1, given its values at the two
// frames; the frame's own value at j = 0.
template <comparison_policy C = plain>
[[nodiscard]] inline auto leader_within_frame(const float at_k, const float at_k1, const std::size_t j,
                                              const std::size_t n_sub) noexcept -> float
{
    if (C::eq(j, std::size_t{0})) {
        return at_k;
    }
    const auto frac = static_cast<float>(j) / static_cast<float>(n_sub);
    return at_k + (at_k1 - at_k) * frac;
}

// A model the vector replay can integrate at a sub-step: a stateless one, or one whose kernel has `step_dt`.
template <class M>
concept vector_substep_model = vector_stateless_model<M>
    || (vector_stateful_model<M>
        && requires(const f32x8 x, const lane_params<M>& p, const settings& s) {
               { vector_kernel<M>::template step_dt<plain>(x, x, x, x, x, x, p, s, x) } noexcept
                   -> std::same_as<f32x8>;
           });

// The acceleration of model M over a sub-step of length h.
template <vector_substep_model M, comparison_policy C>
[[nodiscard]] auto substep_acceleration(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                        const f32x8 a_leader, const f32x8 a_prev, const lane_params<M>& p,
                                        const settings& s, const f32x8 h) noexcept -> f32x8
{
    if constexpr (vector_stateful_model<M>) {
        return vector_kernel<M>::template step_dt<C>(gap, dv, speed, v_leader, a_leader, a_prev, p, s, h);
    } else {
        return vector_kernel<M>::template acceleration<C>(gap, dv, speed, p, s);
    }
}

// The lanes moved from frame k to k + 1 in n_sub forward Euler steps of length h.
template <vector_substep_model M, comparison_policy C>
[[nodiscard]] auto advance_frame_substeps(const lane_state& lane, const Episode& episode, const std::size_t k,
                                          const lane_params<M>& p, const settings& s, const std::size_t n_sub,
                                          const f32x8 h) noexcept -> lane_state
{
    const auto& f0 = episode.frames[k];
    const auto& f1 = episode.frames[k + 1];
    const auto a_leader = vector_stateful_model<M> ? f32x8{observed_leader_accel(episode, k)} : f32x8{0.0f};
    auto out = lane;
    for (std::size_t j = 0; j < n_sub; ++j) {
        // In place: the lanes' state through the sub-steps of one frame, the inner loop of the replay.
        const auto x_leader_j = leader_position_within_frame<C>(f0.x_leader, f1.x_leader, j, n_sub);
        const auto v_leader_j = f32x8{leader_within_frame<C>(f0.v_leader, f1.v_leader, j, n_sub)};
        const auto gap = gap_lanes(x_leader_j, out.x, episode.header.L_leader);
        const auto dv = out.v - v_leader_j;
        const auto acc = substep_acceleration<M, C>(gap, dv, out.v, v_leader_j, a_leader, out.a_prev, p, s, h);
        out = {
            .x = advance_lanes(out.x, out.v, h),
            .v = simd::max(f32x8{0.0f}, out.v + acc * h),
            .a_prev = vector_stateful_model<M> ? acc : out.a_prev,
        };
    }
    return out;
}

// replay_episode_ar_simd with n_sub steps per frame.
template <vector_substep_model Base, std::size_t P, ar_observable Obs = ar_observable::spacing,
          comparison_policy C = plain>
[[nodiscard]] auto replay_episode_ar_substep_simd(const Episode& episode, const std::span<const float> params_soa,
                                                  const std::size_t n_active, const std::size_t n_sub,
                                                  const settings& s) noexcept -> lane_objectives
{
    constexpr auto d = parameter_count<Base::template params>;
    const auto n = static_cast<std::size_t>(episode.header.n_frames);
    const auto phi = lane_coefficients<P>(params_soa, d);
    const auto p = load_lane_parameters<Base::template params>(params_soa);
    const auto h = f32x8{frame_interval(episode) / static_cast<float>(n_sub)};
    auto lane = initial_lanes(episode);
    auto acc = seeded_ar_accumulator<Obs, P>(lane, episode);
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // In place: the lanes' state and the likelihood's running state, the outer loop of the replay.
        lane = advance_frame_substeps<Base, C>(lane, episode, k, p, s, n_sub, h);
        ar_score<C>(acc, phi, ar_residual<Obs>(lane, episode, k + 1), k + 1, s.ar_residual_stride);
    }
    return ar_lane_objectives<C>(acc, n_active);
}

// The sub-stepped autoregressive objective of each parameter vector, at settings::ar_substeps steps per frame.
template <vector_substep_model Base, std::size_t P, ar_observable Obs = ar_observable::spacing,
          comparison_policy C = plain>
struct ar_substep_simd_evaluator {
    using augmented = ar_augmented<Base, P>;

    [[nodiscard]] static auto evaluate(const Episode& episode,
                                       const std::span<const std::array<float, augmented::param_count>> param_sets,
                                       const settings& s) -> std::vector<float>
    {
        return evaluate_in_batches<augmented::param_count>(
            param_sets, [&](const std::vector<float>& soa, const std::size_t n_active) {
                return replay_episode_ar_substep_simd<Base, P, Obs, C>(episode, soa, n_active, s.ar_substeps, s);
            });
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The scalar reference
// ---------------------------------------------------------------------------------------------------------------------

// The objective of the scalar replay, and the follower's speed at every frame when asked for.
struct substep_replay {
    float objective;
    std::vector<float> speeds;
};

// The two scores of one scalar replay: the objective on the speed, and the root mean squared error of the spacing.
struct substep_scores {
    float objective;
    float rmse_spacing;
};

// What the scalar replay keeps besides its objective: nothing, the follower's speed at every frame, or the running sum
// of the squared error of the spacing.
enum class substep_extra : std::uint8_t { none, speeds, spacing };

// The follower of the scalar replay: its position, in the precision of position.hpp, and its speed.
struct scalar_follower {
    position x;
    float v;
};

// The follower moved from frame k to k + 1 in n_sub forward Euler steps of length h, with the scalar model's own
// arithmetic. A model with memory updates its state in place.
template <model Base, comparison_policy C, class State>
[[nodiscard]] auto scalar_frame_substeps(const scalar_follower follower, State& state, const Episode& episode,
                                         const std::size_t k, const typename Base::template params<float>& p,
                                         const settings& s, const std::size_t n_sub, const float h) noexcept
    -> scalar_follower
{
    const auto& f0 = episode.frames[k];
    const auto& f1 = episode.frames[k + 1];
    const auto L = episode.header.L_leader;
    [[maybe_unused]] const auto a_leader = stateful_model<Base> ? observed_leader_accel(episode, k) : 0.0f;
    auto x = follower.x;
    auto v = follower.v;
    for (std::size_t j = 0; j < n_sub; ++j) {
        // In place: the follower and the model's state through the sub-steps of one frame, the inner loop.
        const auto x_l = leader_position_within_frame<C>(f0.x_leader, f1.x_leader, j, n_sub);
        const auto v_l = leader_within_frame<C>(f0.v_leader, f1.v_leader, j, n_sub);
        const auto gap = gap_between(x_l, x, L);
        const auto dv = v - v_l;
        auto a = 0.0f;
        if constexpr (stateful_model<Base>) {
            a = Base::template step<C>(gap, dv, v, v_l, a_leader, state, p, s, h);
        } else {
            a = Base::template acceleration<C>(gap, dv, v, p, s);
        }
        x = advance_position(x, v, h);
        v = std::max(0.0f, v + a * h);
    }
    return {x, v};
}

namespace detail {

// The squared error of the simulated spacing at frame k, with the follower at x: the gap of position.hpp less the
// recorded spacing, as replay.hpp and compute_gof in gof.hpp form it.
[[nodiscard]] inline auto squared_spacing_error(const Episode& episode, const std::size_t k, const position x) noexcept
    -> float
{
    const auto& f = episode.frames[k];
    const auto ds = gap_between(to_position(f.x_leader), x, episode.header.L_leader) - f.s_obs;
    return ds * ds;
}

// What the scalar replay returns: its objective, the speeds when Extra asks for them, and the root mean squared error
// of the spacing when Extra asks for it.
struct substep_outcome {
    float objective;
    std::vector<float> speeds;
    float rmse_spacing;
};

// The scalar replay, keeping what Extra names. The squared errors of the spacing are summed in float over every frame
// in order, frame 0 included, and divided by the number of frames before the square root, as compute_gof does.
template <model Base, std::size_t P, substep_extra Extra, comparison_policy C>
[[nodiscard]] auto replay_ar_substep_scalar(const Episode& episode,
                                            const std::span<const float, parameter_count<Base::template params> + P>
                                                params,
                                            const std::size_t n_sub, const settings& s) -> substep_outcome
{
    constexpr auto d = parameter_count<Base::template params>;
    constexpr auto keep_speeds = Extra == substep_extra::speeds;
    constexpr auto keep_spacing = Extra == substep_extra::spacing;
    const auto n = static_cast<std::size_t>(episode.header.n_frames);
    const auto h = frame_interval(episode) / static_cast<float>(n_sub);
    const auto p = make_parameters<Base::template params, float>(params);
    const auto phi = ar_phi_from_z<P>(params.template subspan<d, P>());
    auto follower = scalar_follower{to_position(episode.frames[0].x_follower), episode.frames[0].v_follower};
    auto state = make_replay_state<Base>(episode);
    auto speeds = keep_speeds ? std::vector<float>(n, 0.0f) : std::vector<float>{};
    auto sum_sq_spacing = 0.0f;
    if constexpr (keep_speeds) {
        speeds[0] = follower.v;
    }
    if constexpr (keep_spacing) {
        sum_sq_spacing += squared_spacing_error(episode, 0, follower.x);
    }
    auto acc = empty_ar_accumulator<float, P>();
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // In place: the follower, the speeds, the sum of the spacing's squared errors and the likelihood's running
        // state, the outer loop of the replay.
        follower = scalar_frame_substeps<Base, C>(follower, state, episode, k, p, s, n_sub, h);
        if constexpr (keep_speeds) {
            speeds[k + 1] = follower.v;
        }
        if constexpr (keep_spacing) {
            sum_sq_spacing += squared_spacing_error(episode, k + 1, follower.x);
        }
        ar_score<C>(acc, phi, follower.v - episode.frames[k + 1].v_follower, k + 1, s.ar_residual_stride);
    }
    const auto rmse = keep_spacing ? std::sqrt(sum_sq_spacing / static_cast<float>(n)) : 0.0f;
    return {ar_objective<C>(acc.sum_sq, acc.n_used), std::move(speeds), rmse};
}

} // namespace detail

// The autoregressive objective of order P on the speed residual, from the scalar model Base at n_sub steps per frame.
// The parameter vector holds Base's parameters and then z1 to zP.
template <model Base, std::size_t P, comparison_policy C = plain>
[[nodiscard]] auto replay_episode_ar_substep_scalar(
    const Episode& episode, const std::span<const float, parameter_count<Base::template params> + P> params,
    const std::size_t n_sub, const settings& s) -> float
{
    return detail::replay_ar_substep_scalar<Base, P, substep_extra::none, C>(episode, params, n_sub, s).objective;
}

// The same, with the follower's speed at every frame.
template <model Base, std::size_t P, comparison_policy C = plain>
[[nodiscard]] auto replay_episode_ar_substep_scalar_speeds(
    const Episode& episode, const std::span<const float, parameter_count<Base::template params> + P> params,
    const std::size_t n_sub, const settings& s) -> substep_replay
{
    auto out = detail::replay_ar_substep_scalar<Base, P, substep_extra::speeds, C>(episode, params, n_sub, s);
    return {out.objective, std::move(out.speeds)};
}

// The same objective, with the root mean squared error of the spacing of the same simulated trajectory. Both scores
// come from one replay.
template <model Base, std::size_t P, comparison_policy C = plain>
[[nodiscard]] auto replay_episode_ar_substep_scalar_scores(
    const Episode& episode, const std::span<const float, parameter_count<Base::template params> + P> params,
    const std::size_t n_sub, const settings& s) -> substep_scores
{
    const auto out = detail::replay_ar_substep_scalar<Base, P, substep_extra::spacing, C>(episode, params, n_sub, s);
    return {out.objective, out.rmse_spacing};
}

} // namespace car_following
