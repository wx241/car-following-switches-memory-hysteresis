// Models that set the follower's position from the leader's past trajectory, and their scalar replay.
//
// Such a model gives the follower's position from the leader's front position a delay tau earlier; it does not give an
// acceleration. It provides two positions: `start_position`, the model's own rule alone, from the leader's position tau
// back, the leader's length and the parameters; and `position`, the rule for a step of length h from the last
// position, which may also constrain the motion over the step, with the replay's guard counts. The delay is the
// parameter annotated `[[=delay{}]]`, read here by reflection.
//
// The replay steps once per frame, h = the episode's frame interval, and reads the leader tau back by linear
// interpolation between recorded frames: at frame f the leader is taken at the fractional frame f - tau / h, which is
// a recorded frame exactly where tau is a whole number of frames.
//
// Before the first tau of an episode the leader's past is unknown, so the replay holds the follower to its recorded
// position and speed at every frame f with f h < tau, and at frame 0 in any case. The first frame the model sets,
// `first_model_frame`, is the first at which f h >= tau. There the follower is put at `start_position`, the model's
// rule alone, with no constraint on the motion from the frame before; this is the jump from the record, and the replay
// records it as the model's position less the recorded one at that frame. The speed reported at that frame, the jump
// over h, is not a speed of the model, so the frames to score begin at `first_scored_frame`, the frame after it. From
// there on each frame is a step of `position` from the frame before, and its speed is the change of position over h.
// When the episode ends before the model sets a frame, `first_model_frame` is n, the number of frames, no jump is
// recorded, and `first_scored_frame` is n + 1, so that no frame is scored. These choices are this code's: the model's
// author gives no rule for the start.
//
// Before it starts, the replay refuses an empty episode, an episode with a value that is not finite among those
// `episode_is_finite` reads, among the follower's recorded positions and speeds of the frames held to the record, or
// the follower's recorded position at the jump, and a parameter vector outside the box of bounds. It counts each of
// the model's guards' activations and the steps that begin with a gap of zero or less. Only the steps of `position`
// are counted; the frames held to the record and the jump are not steps. It does not count steps that are not finite,
// and `steps.non_finite` stays zero: with every value it reads finite and the parameters within their bounds, a
// position is a sum and difference of recorded positions and of V h, which is not finite only by an overflow at
// positions near the largest float, about 3.4e38 m.
//
// Every comparison here goes through the comparison policy.
#pragma once

#include "compare.hpp"
#include "counted_replay.hpp"
#include "episode.hpp"
#include "guard.hpp"
#include "model.hpp"
#include "parameter_space.hpp"
#include "reflect.hpp"
#include "settings.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <format>
#include <optional>
#include <ranges>
#include <string>

namespace car_following {

template <class M>
concept position_setting_model = model_description<M> && guard_enumeration<typename M::guard_kind>
    && delay_parameter_count<M::template params> == 1  // compile time
    && requires(position x_last, position x_leader_past, float L_leader, float h,
                const typename M::template params<float>& p, guard_counts<typename M::guard_kind>& counts) {
    { M::start_position(x_leader_past, L_leader, p) } noexcept -> std::same_as<position>;
    { M::template position<plain>(x_last, x_leader_past, L_leader, p, h, counts) } noexcept -> std::same_as<position>;
};

// The replay of a model that sets its own position: the follower at every frame, with the counts; the first frame
// the model sets and the first frame to score, its successor; and the jump at the first frame the model sets, if the
// episode reaches it.
template <guard_enumeration E>
struct position_replay {
    counted_replay<E> counted;
    std::size_t first_model_frame = 0;
    std::size_t first_scored_frame = 0;
    std::optional<float> jump;
};

// The value of the delay in a parameter vector.
template <position_setting_model M>
[[nodiscard]] constexpr auto position_delay_of(const typename M::template params<float>& p) noexcept -> float
{
    constexpr auto member = parameter_members<M::template params>[delay_parameter_index<M::template params>];
    return p.[:member:];
}

namespace detail {

// The first frame the model sets: the first after frame 0 at which f h >= tau, or n if the episode ends before it.
template <position_setting_model M, comparison_policy C>
[[nodiscard]] auto first_position_frame(const typename M::template params<float>& p, const std::size_t n,
                                        const float h) noexcept -> std::size_t pre(n >= 1)
{
    const auto lag = position_delay_of<M>(p) / h;
    auto f = std::size_t{1};
    while (C::lt(f, n) && C::lt(static_cast<float>(f), lag)) {
        // In place: the frame counter of the search.
        ++f;
    }
    return f;
}

// Whether the follower's record is finite where the replay reads it: position and speed at the frames held to it,
// and the position at the jump.
template <comparison_policy C>
[[nodiscard]] auto record_is_finite(const Episode& episode, const std::size_t first) noexcept -> bool
{
    const auto held_finite = [](const FrameData& f) {
        return std::isfinite(f.x_follower) && std::isfinite(f.v_follower);
    };
    const auto& frames = episode.frames;
    return std::ranges::all_of(frames | std::views::take(first), held_finite)
           && (!C::lt(first, frames.size()) || std::isfinite(frames[first].x_follower));
}

// The first frame the model sets, if the run can be replayed; otherwise the reason it cannot.
template <position_setting_model M, comparison_policy C>
[[nodiscard]] auto check_position_run(const Episode& episode, const typename M::template params<float>& p)
    -> std::expected<std::size_t, std::string>
{
    if (C::eq(episode.frames.size(), std::size_t{0})) {
        return std::unexpected(std::string{"the episode has no frames"});
    }
    if (!episode_is_finite(episode)) {
        return std::unexpected(std::string{"the episode holds a value that is not finite"});
    }
    if (const auto outside = first_out_of_bounds<M::template params, C>(p)) {
        return std::unexpected(std::format("the parameter {} is outside its bounds", *outside));
    }
    const auto first = first_position_frame<M, C>(p, episode.frames.size(), frame_interval(episode));
    if (!record_is_finite<C>(episode, first)) {
        return std::unexpected(std::string{"the follower's record is not finite where the replay reads it"});
    }
    return first;
}

// The leader's front position at the fractional frame q >= 0, interpolated linearly between recorded frames.
template <comparison_policy C>
[[nodiscard]] auto leader_at_frame(const Episode& episode, const float q) noexcept -> position pre(q >= 0.0f)
{
    const auto& f = episode.frames;
    const auto j = static_cast<std::size_t>(q);
    const auto w = q - static_cast<float>(j);
    if (C::gt(w, 0.0f)) {
        const auto x_j = to_position(f[j].x_leader);
        return x_j + (to_position(f[j + 1].x_leader) - x_j) * static_cast<position>(w);
    }
    return to_position(f[j].x_leader);
}

// The frames before the first the model sets, held to the record.
template <guard_enumeration E, comparison_policy C>
auto hold_to_record(const Episode& episode, const std::size_t first, counted_replay<E>& out) noexcept -> void
{
    const auto L = episode.header.L_leader;
    for (std::size_t f = 0; C::lt(f, first); ++f) {
        // In place: the result's arrays.
        const auto& frame = episode.frames[f];
        out.frames.x_sim[f] = to_position(frame.x_follower);
        out.frames.v_sim[f] = frame.v_follower;
        out.frames.s_sim[f] = gap_between(to_position(frame.x_leader), to_position(frame.x_follower), L);
    }
}

// The follower at frame f, set at position x, with the frame before it already set.
template <guard_enumeration E>
auto set_frame(const Episode& episode, const std::size_t f, const position x, counted_replay<E>& out) noexcept -> void
    pre(f >= 1)
{
    // In place: the result's arrays. The speed is the change of position over the frame, rounded to float once.
    out.frames.x_sim[f] = x;
    out.frames.v_sim[f] =
        static_cast<float>((x - out.frames.x_sim[f - 1]) / static_cast<position>(frame_interval(episode)));
    out.frames.s_sim[f] = gap_between(to_position(episode.frames[f].x_leader), x, episode.header.L_leader);
}

// The jump at the first frame the model sets: the model's rule alone. Returns the model's position less the record's.
template <position_setting_model M, comparison_policy C>
auto jump_to_model(const Episode& episode, const typename M::template params<float>& p, const std::size_t first,
                   counted_replay<typename M::guard_kind>& out) noexcept -> position
{
    const auto lag = position_delay_of<M>(p) / frame_interval(episode);
    const auto x_leader_past = leader_at_frame<C>(episode, static_cast<float>(first) - lag);
    const auto x = M::start_position(x_leader_past, episode.header.L_leader, p);
    set_frame(episode, first, x, out);
    return x - episode.frames[first].x_follower;
}

// The frames after the first the model sets, each one step of `position` of length h, with the steps and guards
// counted.
template <position_setting_model M, comparison_policy C>
auto step_positions(const Episode& episode, const typename M::template params<float>& p, const std::size_t first,
                    counted_replay<typename M::guard_kind>& out) noexcept -> void
{
    const auto n = episode.frames.size();
    const auto L = episode.header.L_leader;
    const auto h = frame_interval(episode);
    const auto lag = position_delay_of<M>(p) / h;
    for (std::size_t f = first + 1; C::lt(f, n); ++f) {
        // In place: the follower, the result's arrays and the counts, the loop of the replay.
        if (C::le(out.frames.s_sim[f - 1], 0.0f)) {
            ++out.steps.non_positive_gap;
        }
        const auto x_leader_past = leader_at_frame<C>(episode, static_cast<float>(f) - lag);
        const auto x
            = M::template position<C>(out.frames.x_sim[f - 1], x_leader_past, L, p, h, out.guards);
        set_frame(episode, f, x, out);
    }
}

// The replay of a run already checked, whose first frame set by the model is `first`.
template <position_setting_model M, comparison_policy C>
[[nodiscard]] auto run_position_setting(const Episode& episode, const typename M::template params<float>& p,
                                        const std::size_t first) -> position_replay<typename M::guard_kind>
{
    using E = typename M::guard_kind;
    auto out = position_replay<E>{
        .counted = make_counted_replay<E>(episode.frames.size()),
        .first_model_frame = first,
        .first_scored_frame = first + 1,
        .jump = std::nullopt,
    };
    hold_to_record<E, C>(episode, first, out.counted);
    if (C::lt(first, episode.frames.size())) {
        out.jump = jump_to_model<M, C>(episode, p, first, out.counted);
        step_positions<M, C>(episode, p, first, out.counted);
    }
    return out;
}

} // namespace detail

// Replays a model that sets its own position behind the recorded leader, or says why it cannot.
template <position_setting_model M, comparison_policy C = plain>
[[nodiscard]] auto replay_position_setting(const Episode& episode, const typename M::template params<float>& p)
    -> std::expected<position_replay<typename M::guard_kind>, std::string>
{
    return detail::check_position_run<M, C>(episode, p).transform([&](const std::size_t first) {
        return detail::run_position_setting<M, C>(episode, p, first);
    });
}

} // namespace car_following
