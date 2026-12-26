// Models that advance their own state by their own step, and their replay.
//
// Such a model is defined as a map from the state at the start of a step of its own length to the state at its end,
// and not as an acceleration to be integrated, so no replay may apply it at another step. Its `advance` takes the
// follower's position and speed, the gap to the leader and the leader's speed at the start of the step, and returns
// the follower's position and speed at its end. Its `admissible` says whether a parameter vector lies in the model's
// parameter space. The replay refuses a vector whose step is not positive, one outside the box of bounds, and one
// outside the parameter space; behind an episode, it also refuses one of fewer than two frames or with a value that is
// not finite.
//
// The replay starts the follower from a given state and steps it at t_n = n tau, computed as n times tau and not by
// adding tau, with the leader taken at t_n from a trajectory: a synthetic leader, or the recorded frames of an episode
// interpolated linearly between frames. It reports the follower at each frame, at t = f dt for the frame interval dt,
// the episode's or the one given with a synthetic leader: its speed interpolated
// linearly within the step that holds the frame, and its position by the trapezoidal rule on that speed, which at
// the step's end gives the model's own position. The speed is the model's and is not floored again here.
//
// It counts each guard's activations, the steps that begin with a gap of zero or less, and the steps whose gap or
// resulting speed is not finite, which can come only from a synthetic leader, since an episode with such a value is
// refused. Every step that starts at or before the last frame is counted in full, its guards included, although only
// the frames up to the last are reported from the last step.
//
// Every comparison here goes through the comparison policy.
#pragma once

#include "compare.hpp"
#include "counted_replay.hpp"
#include "episode.hpp"
#include "guard.hpp"
#include "model.hpp"
#include "parameter_space.hpp"
#include "settings.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <format>
#include <string>

namespace car_following {

template <class M>
concept self_stepping_model = model_description<M> && guard_enumeration<typename M::guard_kind>
    && std::same_as<typename M::state, follower_state>
    && requires(const follower_state& st, float gap, float v_leader, const typename M::template params<float>& p,
                guard_counts<typename M::guard_kind>& counts) {
    { M::step_length(p) } noexcept -> std::same_as<float>;
    { M::template advance<plain>(st, gap, v_leader, p, counts) } noexcept -> std::same_as<follower_state>;
    { M::template admissible<plain>(p) } noexcept -> std::same_as<bool>;
};

// The leader's front position, in the precision of position.hpp, and speed at one time.
struct leader_point {
    position x;
    float v;
};

// A leader's trajectory: its position and speed at any time from 0 to the end of the replay, and its length.
template <class L>
concept leader_trajectory = requires(const L& leader, float t) {
    { leader.at(t) } noexcept -> std::same_as<leader_point>;
    { leader.length() } noexcept -> std::same_as<float>;
};

// The recorded leader of an episode of at least two frames, interpolated linearly between frames. A time past the
// last frame interpolates within the last interval.
template <comparison_policy C = plain>
class recorded_leader {
public:
    explicit recorded_leader(const Episode& episode) noexcept pre(episode.frames.size() >= 2)
        : episode_{&episode}
    {
    }

    [[nodiscard]] auto at(const float t) const noexcept -> leader_point
    {
        const auto& f = episode_->frames;
        const auto position = t / frame_interval(*episode_);
        const auto last = f.size() - 2;
        const auto whole = static_cast<std::size_t>(position);
        const auto k = C::lt(whole, last) ? whole : last;
        const auto w = position - static_cast<float>(k);
        const auto x_k = to_position(f[k].x_leader);
        return {x_k + (to_position(f[k + 1].x_leader) - x_k) * static_cast<car_following::position>(w),
                f[k].v_leader + (f[k + 1].v_leader - f[k].v_leader) * w};
    }

    [[nodiscard]] auto length() const noexcept -> float
    {
        return episode_->header.L_leader;
    }

private:
    const Episode* episode_;
};

static_assert(leader_trajectory<recorded_leader<>>);

namespace detail {

template <self_stepping_model M, comparison_policy C>
[[nodiscard]] auto check_self_stepping_run(const typename M::template params<float>& p)
    -> std::expected<void, std::string>
{
    if (!C::gt(M::step_length(p), 0.0f)) {
        return std::unexpected(std::format("the step {} s is not positive", M::step_length(p)));
    }
    if (const auto outside = first_out_of_bounds<M::template params, C>(p)) {
        return std::unexpected(std::format("the parameter {} is outside its bounds", *outside));
    }
    if (!M::template admissible<C>(p)) {
        return std::unexpected(std::string{"the parameter vector is outside the model's parameter space"});
    }
    return {};
}

// The step that starts at t_n = n tau, counted into out.
template <self_stepping_model M, leader_trajectory Leader, comparison_policy C>
[[nodiscard]] auto counted_step(const Leader& leader, const follower_state& start, const std::size_t n,
                                const typename M::template params<float>& p,
                                counted_replay<typename M::guard_kind>& out) noexcept -> follower_state
{
    const auto t_n = static_cast<float>(n) * M::step_length(p);
    const auto lead = leader.at(t_n);
    const auto gap = gap_between(lead.x, start.x, leader.length());
    if (C::le(gap, 0.0f)) {
        ++out.steps.non_positive_gap;
    }
    const auto end = M::template advance<C>(start, gap, lead.v, p, out.guards);
    if (!std::isfinite(gap) || !std::isfinite(end.v)) {
        ++out.steps.non_finite;
    }
    return end;
}

// The replay of a run already checked.
template <self_stepping_model M, leader_trajectory Leader, comparison_policy C>
[[nodiscard]] auto run_self_stepping(const Leader& leader, const follower_state& start, const std::size_t n_frames,
                                     const float frame_dt, const typename M::template params<float>& p)
    -> counted_replay<typename M::guard_kind>
{
    const auto tau = M::step_length(p);
    auto out = make_counted_replay<typename M::guard_kind>(n_frames);
    auto n = std::size_t{0};
    auto begin = start;
    auto end = counted_step<M, Leader, C>(leader, begin, n, p, out);
    for (std::size_t f = 0; C::lt(f, n_frames); ++f) {
        // In place: the step that holds the frame and the result's arrays, the loop of the replay.
        const auto t = static_cast<float>(f) * frame_dt;
        while (C::le(static_cast<float>(n + 1) * tau, t)) {
            // In place: the model's steps up to the frame.
            ++n;
            begin = end;
            end = counted_step<M, Leader, C>(leader, begin, n, p, out);
        }
        const auto theta = t - static_cast<float>(n) * tau;
        const auto v = begin.v + (end.v - begin.v) * (theta / tau);
        const auto x = advance_position(begin.x, begin.v + v, 0.5f * theta);
        out.frames.x_sim[f] = x;
        out.frames.v_sim[f] = v;
        out.frames.s_sim[f] = gap_between(leader.at(t).x, x, leader.length());
    }
    return out;
}

} // namespace detail

// Replays a model that advances by its own step behind a leader's trajectory, for n_frames frames frame_dt apart from
// the given start, or says why it cannot.
template <self_stepping_model M, leader_trajectory Leader, comparison_policy C = plain>
[[nodiscard]] auto replay_self_stepping(const Leader& leader, const follower_state& start, const std::size_t n_frames,
                                        const float frame_dt, const typename M::template params<float>& p)
    -> std::expected<counted_replay<typename M::guard_kind>, std::string>
{
    return detail::check_self_stepping_run<M, C>(p).transform([&] {
        return detail::run_self_stepping<M, Leader, C>(leader, start, n_frames, frame_dt, p);
    });
}

// The same behind the recorded leader of an episode, from the follower's recorded start, for every frame.
template <self_stepping_model M, comparison_policy C = plain>
[[nodiscard]] auto replay_self_stepping(const Episode& episode, const typename M::template params<float>& p)
    -> std::expected<counted_replay<typename M::guard_kind>, std::string>
{
    if (C::lt(episode.frames.size(), std::size_t{2})) {
        return std::unexpected(std::string{"the episode has fewer than two frames"});
    }
    if (!episode_is_finite(episode)) {
        return std::unexpected(std::string{"the episode holds a value that is not finite"});
    }
    const auto start = follower_state{to_position(episode.frames[0].x_follower), episode.frames[0].v_follower};
    return replay_self_stepping<M, recorded_leader<C>, C>(recorded_leader<C>{episode}, start, episode.frames.size(),
                                                          frame_interval(episode), p);
}

} // namespace car_following
