// The result of a replay that counts what its guards and its states did.
//
// The replays of the models with a delay and of the models that advance by their own step return a `counted_replay`:
// the follower at every frame, as a `replay_result`, together with each guard's activations by kind, the model's own
// and the replay's, and the counts of the integration steps that began in a state the model treats specially or that
// is not finite. The kernels of those models take the replay's `guard_counts` by reference as their last argument and
// add to it where a guard fires; the replay counts the steps itself. The type is separate from `replay_result`, whose
// layout the other replays keep.
#pragma once

#include "episode.hpp"
#include "guard.hpp"
#include "position.hpp"
#include "replay.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace car_following {

// A follower's position, in the precision of position.hpp, and speed.
struct follower_state {
    position x;
    float v;
};

// The integration steps that began with a gap of zero or less, a collision or an overlap; those that began at zero
// speed, counted only for a model for which zero speed is absorbing; and those whose gap or result was not finite.
// A value that is not finite is carried on, not replaced, so that it shows in the frames as well as in the count.
struct step_counts {
    std::size_t non_positive_gap = 0;
    std::size_t zero_speed = 0;
    std::size_t non_finite = 0;
};

// The guards a replay applies itself: the floor of the integrated speed at zero.
enum class replay_guard : std::uint8_t { speed_floor };

template <guard_enumeration E>
struct counted_replay {
    replay_result frames;
    guard_counts<E> guards{};
    guard_counts<replay_guard> replay_guards{};
    step_counts steps{};
};

// An empty result with room for n frames.
template <guard_enumeration E>
[[nodiscard]] auto make_counted_replay(const std::size_t n) -> counted_replay<E>
{
    return counted_replay<E>{
        .frames = replay_result{
            .x_sim = std::vector<position>(n),
            .v_sim = std::vector<float>(n),
            .s_sim = std::vector<float>(n),
        },
    };
}

// Whether every value a replay reads from the episode is finite: the leader's length, its positions and speeds, and
// the follower's start. The replays refuse an episode for which this fails.
[[nodiscard]] inline auto episode_is_finite(const Episode& episode) noexcept -> bool
{
    const auto leader_finite = [](const FrameData& f) {
        return std::isfinite(f.x_leader) && std::isfinite(f.v_leader);
    };
    const auto start_finite = episode.frames.empty()
                              || (std::isfinite(episode.frames[0].x_follower)
                                  && std::isfinite(episode.frames[0].v_follower));
    return std::isfinite(episode.header.L_leader) && start_finite
           && std::ranges::all_of(episode.frames, leader_finite);
}

} // namespace car_following
