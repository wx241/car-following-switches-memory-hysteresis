// Models with a delay, and their scalar replay.
//
// A model with a delay reacts at time t to a stimulus seen at t - T. Its state holds a `delay_buffer` of the stimulus
// at each integration step; its step pushes the current stimulus and reads the one T back. The delay is the parameter
// annotated `[[=delay{}]]`, and its upper bound sizes the buffer at compile time (delay_buffer.hpp).
//
// The replay moves the follower behind the recorded leader in n_sub forward Euler steps of h = dt / n_sub per frame,
// where dt is the episode's frame interval, with the leader's position and speed interpolated linearly within the
// frame, as the sub-stepped replay does: the speed to v + a h floored at zero, and the position by the old speed, v h.
// At n_sub = 1 the scheme is that of replay.hpp, except that a speed that is not a number is carried on rather than
// turned into zero.
//
// Before it starts, it refuses an empty episode, an episode with a value that is not finite, a parameter vector
// outside the box of bounds, which includes a delay outside [0, upper bound], and a number of sub-steps that is zero
// or above `delay_max_substeps`. The last two are the conditions under which the buffer holds every step the delay
// reaches. A model that cannot run some episodes or at some integration steps, such as one whose acceleration would
// depend on itself where the delay is below one step, provides `check_run(episode, p, h)`, and the replay refuses
// where it fails. A model that declares a member named `check_run` of another form is not a model with a delay, so
// that a mistaken form fails to compile instead of being skipped.
//
// It counts each of the model's guards' activations, the floor of the speed at zero, `replay_guard::speed_floor`,
// the steps that begin with a gap of zero or less, the steps whose gap or acceleration is not finite, and, for a
// model for which zero speed is absorbing, the steps that begin at zero speed. Every step lies between two reported
// frames, so every step counted is one whose frames are reported.
//
// Every comparison here goes through the comparison policy.
//
// Models with a delay run in this scalar replay only. The vector replays and the gradient hold one stored acceleration
// per lane and do not carry a history.
#pragma once

#include "compare.hpp"
#include "counted_replay.hpp"
#include "delay_buffer.hpp"
#include "episode.hpp"
#include "guard.hpp"
#include "model.hpp"
#include "parameter_space.hpp"
#include "reflect.hpp"
#include "replay_substep_simd.hpp"
#include "settings.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <format>
#include <meta>
#include <string>
#include <string_view>

namespace car_following {

namespace detail {

// Whether the class reflected by `type`, or one of its bases, declares a member with the given name, of any kind and
// form.
consteval auto has_member_named(const std::meta::info type, const std::string_view name) -> bool
{
    constexpr auto context = std::meta::access_context::unchecked();
    for (const auto m : std::meta::members_of(type, context)) {
        if (std::meta::has_identifier(m) && std::meta::identifier_of(m) == name) {  // compile time
            return true;
        }
    }

    for (const auto base : std::meta::bases_of(type, context)) {
        if (has_member_named(std::meta::type_of(base), name)) {  // compile time
            return true;
        }
    }
    return false;
}

// Whether class M or one of its bases declares a member with the given name, read by reflection.
template <class M>
consteval auto declares_member(const std::string_view name) -> bool
{
    return has_member_named(^^M, name);
}

} // namespace detail

// A model that declares `check_run` declares it in the form the replay calls: nothing, if the run can be replayed;
// otherwise the reason it cannot.
template <class M>
concept well_formed_run_check = !detail::declares_member<M>("check_run")
    || requires(const Episode& episode, const typename M::template params<float>& p, float h) {
    { M::template check_run<plain>(episode, p, h) } -> std::same_as<std::expected<void, std::string>>;
};

template <class M>
concept delayed_model = model_description<M> && has_initial_state<M> && guard_enumeration<typename M::guard_kind>
    && delay_parameter_count<M::template params> == 1  // compile time
    && well_formed_run_check<M>
    && requires(float gap, float dv, float speed, float step_dt, typename M::state& st,
                const typename M::template params<float>& p, guard_counts<typename M::guard_kind>& counts) {
    { M::template step<plain>(gap, dv, speed, st, p, step_dt, counts) } noexcept -> std::same_as<float>;
    { M::template zero_speed_absorbs<plain>(p) } noexcept -> std::same_as<bool>;
};

// The value of the delay in a parameter vector.
template <delayed_model M>
[[nodiscard]] constexpr auto delay_of(const typename M::template params<float>& p) noexcept -> float
{
    constexpr auto member = parameter_members<M::template params>[delay_parameter_index<M::template params>];
    return p.[:member:];
}

// A model with a delay that refuses some runs, by the episode or the integration step h: its `check_run` says why, or
// nothing.
template <class M>
concept checks_its_run = delayed_model<M> && detail::declares_member<M>("check_run");

// The length of an integration step at n_sub steps per frame of the episode. The replay and a model's `check_run` use
// this one expression, so that both see the same step.
[[nodiscard]] constexpr auto delayed_step_length(const Episode& episode, const std::size_t n_sub) noexcept -> float
{
    return frame_interval(episode) / static_cast<float>(n_sub);
}

namespace detail {

// Nothing, if the run can be replayed and fits the model's history; otherwise the reason it cannot.
template <delayed_model M, comparison_policy C>
[[nodiscard]] auto check_delayed_run(const Episode& episode, const typename M::template params<float>& p,
                                     const std::size_t n_sub) -> std::expected<void, std::string>
{
    static_assert(parameter_bounds<M::template params>[delay_parameter_index<M::template params>].lower == 0.0f,
                  "the delay's bounds start at zero, so that the box keeps it within what the buffer holds");
    if (C::eq(episode.frames.size(), std::size_t{0})) {
        return std::unexpected(std::string{"the episode has no frames"});
    }
    if (!episode_is_finite(episode)) {
        return std::unexpected(std::string{"the episode holds a value that is not finite"});
    }
    if (const auto outside = first_out_of_bounds<M::template params, C>(p)) {
        return std::unexpected(std::format("the parameter {} is outside its bounds", *outside));
    }
    if (C::eq(n_sub, std::size_t{0}) || C::gt(n_sub, delay_max_substeps)) {
        return std::unexpected(std::format("{} sub-steps per frame is outside [1, {}]", n_sub, delay_max_substeps));
    }
    if constexpr (checks_its_run<M>) {
        return M::template check_run<C>(episode, p, delayed_step_length(episode, n_sub));
    }
    return {};
}

// The follower moved from frame k to k + 1 in n_sub steps of length h, with the steps and guards counted into out.
template <delayed_model M, comparison_policy C>
[[nodiscard]] auto delayed_frame(const follower_state follower, typename M::state& state, const Episode& episode,
                                 const std::size_t k, const typename M::template params<float>& p,
                                 const std::size_t n_sub, const float h, const bool absorbing,
                                 counted_replay<typename M::guard_kind>& out) noexcept -> follower_state
{
    const auto& f0 = episode.frames[k];
    const auto& f1 = episode.frames[k + 1];
    const auto L = episode.header.L_leader;
    auto x = follower.x;
    auto v = follower.v;
    for (std::size_t j = 0; C::lt(j, n_sub); ++j) {
        // In place: the follower, the model's history and the counts through the sub-steps, the inner loop.
        const auto x_l = leader_position_within_frame<C>(f0.x_leader, f1.x_leader, j, n_sub);
        const auto v_l = leader_within_frame<C>(f0.v_leader, f1.v_leader, j, n_sub);
        const auto gap = gap_between(x_l, x, L);
        if (C::le(gap, 0.0f)) {
            ++out.steps.non_positive_gap;
        }
        if (absorbing && C::eq(v, 0.0f)) {
            ++out.steps.zero_speed;
        }
        const auto a = M::template step<C>(gap, v - v_l, v, state, p, h, out.guards);
        if (!std::isfinite(gap) || !std::isfinite(a)) {
            ++out.steps.non_finite;
        }
        x = advance_position(x, v, h);
        v = floor_guard<C>(v + a * h, 0.0f, replay_guard::speed_floor, out.replay_guards);
    }
    return {x, v};
}

// The replay of a run already checked.
template <delayed_model M, comparison_policy C>
[[nodiscard]] auto run_delayed(const Episode& episode, const typename M::template params<float>& p,
                               const std::size_t n_sub) -> counted_replay<typename M::guard_kind>
{
    const auto n = episode.frames.size();
    const auto L = episode.header.L_leader;
    const auto h = delayed_step_length(episode, n_sub);
    const auto absorbing = M::template zero_speed_absorbs<C>(p);
    auto out = make_counted_replay<typename M::guard_kind>(n);
    auto state = make_initial_state<M>(episode, observed_initial_accel(episode));
    auto follower = follower_state{to_position(episode.frames[0].x_follower), episode.frames[0].v_follower};
    out.frames.x_sim[0] = follower.x;
    out.frames.v_sim[0] = follower.v;
    out.frames.s_sim[0] = gap_between(to_position(episode.frames[0].x_leader), follower.x, L);
    for (std::size_t k = 0; C::lt(k + 1, n); ++k) {
        // In place: the follower and the result's arrays, the outer loop of the replay.
        follower = delayed_frame<M, C>(follower, state, episode, k, p, n_sub, h, absorbing, out);
        out.frames.x_sim[k + 1] = follower.x;
        out.frames.v_sim[k + 1] = follower.v;
        out.frames.s_sim[k + 1] = gap_between(to_position(episode.frames[k + 1].x_leader), follower.x, L);
    }
    return out;
}

} // namespace detail

// Replays a model with a delay at n_sub steps per frame, or says why it cannot.
template <delayed_model M, comparison_policy C = plain>
[[nodiscard]] auto replay_delayed(const Episode& episode, const typename M::template params<float>& p,
                                  const std::size_t n_sub)
    -> std::expected<counted_replay<typename M::guard_kind>, std::string>
{
    return detail::check_delayed_run<M, C>(episode, p, n_sub).transform([&] {
        return detail::run_delayed<M, C>(episode, p, n_sub);
    });
}

} // namespace car_following
