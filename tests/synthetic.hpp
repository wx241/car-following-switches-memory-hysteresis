// Synthetic leaders and episodes for the tests, and a fixed source of uniform numbers.
#pragma once

#include "car_following/episode.hpp"
#include "car_following/replay_self_stepping.hpp"
#include "car_following/settings.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace car_following::testing {

inline constexpr float test_leader_length = 5.0f;

// The frame interval of the tests' episodes, that of a file of version 1, 0.1 s.
inline constexpr float test_frame_interval = frame_interval_at<float>(version_1_frame_rate);

// A leader at constant speed v from position x0.
struct constant_speed_leader {
    float x0;
    float v;

    [[nodiscard]] auto at(const float t) const noexcept -> leader_point
    {
        return {x0 + v * t, v};
    }

    [[nodiscard]] auto length() const noexcept -> float
    {
        return test_leader_length;
    }
};

// A leader whose speed oscillates, v(t) = v_mean + amplitude sin(omega t), from position x0.
struct oscillating_leader {
    float x0;
    float v_mean;
    float amplitude;
    float omega;

    [[nodiscard]] auto at(const float t) const noexcept -> leader_point
    {
        const auto x = x0 + v_mean * t + amplitude / omega * (1.0f - std::cos(omega * t));
        return {x, v_mean + amplitude * std::sin(omega * t)};
    }

    [[nodiscard]] auto length() const noexcept -> float
    {
        return test_leader_length;
    }
};

// A leader at constant speed v from position x0, replaced from time t_cut on by one `drop` metres behind it at the
// same speed, as when a vehicle cuts in between.
struct cut_in_leader {
    float x0;
    float v;
    float t_cut;
    float drop;

    [[nodiscard]] auto at(const float t) const noexcept -> leader_point
    {
        const auto behind = (t >= t_cut) ? drop : 0.0f;
        return {x0 + v * t - behind, v};
    }

    [[nodiscard]] auto length() const noexcept -> float
    {
        return test_leader_length;
    }
};

// A leader at speed v0 from position x0 that steps to speed v1 at time t_step.
struct speed_step_leader {
    float x0;
    float v0;
    float v1;
    float t_step;

    [[nodiscard]] auto at(const float t) const noexcept -> leader_point
    {
        if (t < t_step) {
            return {x0 + v0 * t, v0};
        }
        return {x0 + v0 * t_step + v1 * (t - t_step), v1};
    }

    [[nodiscard]] auto length() const noexcept -> float
    {
        return test_leader_length;
    }
};

static_assert(leader_trajectory<constant_speed_leader> && leader_trajectory<oscillating_leader>);
static_assert(leader_trajectory<cut_in_leader> && leader_trajectory<speed_step_leader>);

// An episode of n frames behind the given leader, sampled every 0.1 s, with the follower starting at position 0 and
// speed v0. The follower's later frames are not used by the replays and hold the same start.
template <leader_trajectory Leader>
[[nodiscard]] auto synthetic_episode(const Leader& leader, const std::size_t n, const float v0) -> Episode
{
    auto episode = Episode{};
    episode.header.n_frames = static_cast<std::int32_t>(n);
    episode.header.L_leader = leader.length();
    episode.header.L_follower = test_leader_length;
    episode.frames.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        const auto lead = leader.at(static_cast<float>(k) * test_frame_interval);
        episode.frames[k] = FrameData{
            .frame_id = static_cast<std::int32_t>(k),
            .x_leader = static_cast<float>(lead.x),
            .v_leader = lead.v,
            .x_follower = 0.0f,
            .v_follower = v0,
            .s_obs = 0.0f,
            .dv_obs = 0.0f,
        };
    }
    return episode;
}

// The same, with the follower's record moving at constant speed v0 from x0: x = x0 + v0 t.
template <leader_trajectory Leader>
[[nodiscard]] auto episode_with_record(const Leader& leader, const std::size_t n, const float x0, const float v0)
    -> Episode
{
    auto episode = synthetic_episode(leader, n, v0);
    for (std::size_t k = 0; k < n; ++k) {
        episode.frames[k].x_follower = x0 + v0 * static_cast<float>(k) * test_frame_interval;
    }
    return episode;
}

// The leader's starting position that gives a first gap of gap0 to a follower at 0.
[[nodiscard]] constexpr auto leader_start_for_gap(const float gap0) noexcept -> float
{
    return gap0 + test_leader_length;
}

// A fixed xorshift source of numbers uniform on [0, 1).
struct uniform_draws {
    std::uint64_t s = 0x9E3779B97F4A7C15ull;

    auto operator()() noexcept -> float
    {
        // In place: the generator's state.
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<float>(s >> 40) / static_cast<float>(1ull << 24);
    }
};

} // namespace car_following::testing
