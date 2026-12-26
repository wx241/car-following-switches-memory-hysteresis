// Accelerations read from the recorded episode: the leader's at each frame, and the follower's at the first frame.
//
// Where the episode changes leader between two frames, the leader's position jumps; a change is recognized when the
// leader's movement over a frame departs from what its speeds imply by more than 1 m, and the acceleration across it is
// taken from the next frame instead, or is zero. Every difference of the leader's is over the episode's frame interval,
// and the threshold of 1 m is a distance, the same at every frame rate. The follower's starting acceleration is taken
// over 0.1 s at every rate that is a multiple of 10 frames per second, and over one frame at another rate.
#pragma once

#include "episode.hpp"

#include <cstddef>
#include <cstdint>

namespace car_following {

// The largest departure, in metres over one frame, of the leader's movement from its speeds that is not a change of
// leader.
inline constexpr float leader_change_jump = 1.0f;

// Whether the leader changes between frames k - 1 and k.
[[nodiscard]] inline auto leader_changes_at(const Episode& episode, std::size_t k) noexcept -> bool
{
    const auto& f = episode.frames;
    if (k == 0 || k >= f.size()) {
        return false;
    }
    const auto moved = f[k].x_leader - f[k - 1].x_leader;
    const auto expected = 0.5f * (f[k].v_leader + f[k - 1].v_leader) * frame_interval(episode);
    const auto departure = moved - expected;
    return departure > leader_change_jump || departure < -leader_change_jump;
}

// The leader's acceleration at frame k, from its speeds, skipping a change of leader.
[[nodiscard]] inline auto observed_leader_accel(const Episode& episode, std::size_t k) noexcept -> float
{
    const auto& f = episode.frames;
    const auto dt = frame_interval(episode);
    const auto j = (k == 0) ? std::size_t{1} : k;
    if (!leader_changes_at(episode, j)) {
        return (f[j].v_leader - f[j - 1].v_leader) / dt;
    }
    if (j + 1 < f.size() && !leader_changes_at(episode, j + 1)) {
        return (f[j + 1].v_leader - f[j].v_leader) / dt;
    }
    return 0.0f;
}

// The rate whose frame interval, 0.1 s, the starting state of a model with memory is taken over.
inline constexpr std::int32_t initial_accel_rate = 10;

// The frame and the interval the follower's starting acceleration is taken over: at a rate that is a multiple of 10
// frames per second, the frame 0.1 s after the first and the single-precision value of 0.1 s, so that a file at 10 Hz
// and a file at 30 Hz with the same samples every 0.1 s start from the same two samples and the same bits; at another
// rate, the next frame and the episode's frame interval.
struct initial_accel_span {
    std::size_t frame;
    float interval;
};

[[nodiscard]] constexpr auto initial_accel_span_at(const std::int32_t rate) noexcept -> initial_accel_span
{
    if (rate % initial_accel_rate == 0) {
        return {static_cast<std::size_t>(rate / initial_accel_rate), frame_interval_at<float>(initial_accel_rate)};
    }
    return {1, frame_interval_at<float>(rate)};
}

static_assert(initial_accel_span_at(10).frame == 1
              && initial_accel_span_at(10).interval == frame_interval_at<float>(10));
static_assert(initial_accel_span_at(30).frame == 3
              && initial_accel_span_at(30).interval == frame_interval_at<float>(10));
static_assert(initial_accel_span_at(25).frame == 1
              && initial_accel_span_at(25).interval == frame_interval_at<float>(25));

// The number of frames an episode needs for its starting acceleration to be taken over its full span.
[[nodiscard]] constexpr auto initial_accel_frames(const std::int32_t rate) noexcept -> std::size_t
{
    return initial_accel_span_at(rate).frame + 1;
}

// The follower's acceleration at the first frame, the starting state of a model with memory: the change of its speed
// over the span of initial_accel_span_at, divided by its interval, or zero if the episode is shorter than the span.
[[nodiscard]] inline auto observed_initial_accel(const Episode& episode) noexcept -> float
{
    const auto& f = episode.frames;
    const auto span = initial_accel_span_at(episode.frame_rate);
    return (f.size() > span.frame) ? (f[span.frame].v_follower - f[0].v_follower) / span.interval : 0.0f;
}

} // namespace car_following
