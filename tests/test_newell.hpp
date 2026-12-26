// Tests of Newell's simplified model and of the replay of models that set their own position: the trajectory shifted
// by tau and d from the jump on, at a delay of whole frames and one between frames against an interpolation written
// here; the cap at V behind a faster leader; the floor of the position after a change of leader; the equilibrium and
// settling; the start held to the record and the jump by equation 1 alone; and the refusals.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/models/newell.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_position_setting.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <ranges>
#include <string_view>
#include <utility>

namespace car_following::testing {

namespace detail {

[[nodiscard]] inline auto newell_defaults() -> newell_params<float>
{
    return make_parameters<newell_params, float>(parameter_defaults<newell_params>);
}

// The leader's recorded front position at the fractional frame q, interpolated linearly in double.
[[nodiscard]] inline auto recorded_leader_at(const Episode& episode, const double q) -> double
{
    const auto j = static_cast<std::size_t>(std::floor(q));
    const auto w = q - static_cast<double>(j);
    const double a = episode.frames[j].x_leader;
    const double b = (w > 0.0) ? episode.frames[j + 1].x_leader : a;
    return a * (1.0 - w) + b * w;
}

} // namespace detail

struct test_newell_shifted_trajectory {
    static constexpr std::string_view name = "Newell: the trajectory is the leader's shifted by tau and d";

    static auto run(checker& c) -> void
    {
        const auto p = detail::newell_defaults();
        const auto leader = oscillating_leader{.x0 = 100.0f, .v_mean = 15.0f, .amplitude = 3.0f, .omega = 0.3f};
        const auto episode = episode_with_record(leader, 600, 60.0f, 15.0f);
        const auto run = replay_position_setting<newell>(episode, p);
        if (!c.expect(run.has_value(), "the replay runs")) {
            return;
        }
        const auto& frames = run->counted.frames;
        auto exact = true;
        auto worst_speed = 0.0;
        for (std::size_t f = run->first_model_frame; f < frames.x_sim.size(); ++f) {
            exact = exact && frames.x_sim[f] == newell::start_position(to_position(episode.frames[f - 10].x_leader),
                                                                         test_leader_length, p);
        }
        for (std::size_t f = run->first_scored_frame; f < frames.x_sim.size(); ++f) {
            const auto leader_speed = (episode.frames[f - 10].x_leader - episode.frames[f - 11].x_leader) / 0.1;
            worst_speed = nan_max(worst_speed, std::abs(frames.v_sim[f] - leader_speed));
        }
        c.expect(run->first_model_frame == 10, "tau = 1 s is ten frames");
        c.expect(exact, "every position from the jump on is the leader's ten frames back less d, exactly");
        c.note(std::format("largest difference of the speed from the leader's ten frames back: {:.2e} m/s",
                           worst_speed));
        c.expect(worst_speed < 2e-3, "the scored speed is the leader's, shifted");
        c.expect(run->counted.guards[newell::guard_kind::desired_speed] == 0, "V never binds");
        c.expect(run->counted.guards[newell::guard_kind::position_floor] == 0, "the floor never binds");
        check_fractional_delay(c, episode);
    }

    // tau = 1.23 s, 12.3 frames: the leader is read between frames with a weight of 0.7 on the later one, against an
    // interpolation written here.
    static auto check_fractional_delay(checker& c, const Episode& episode) -> void
    {
        auto p = detail::newell_defaults();
        p.tau = 1.23f;
        const auto run = replay_position_setting<newell>(episode, p);
        if (!c.expect(run.has_value(), "the replay at tau = 1.23 s runs")) {
            return;
        }
        auto worst = 0.0;
        for (std::size_t f = run->first_model_frame; f < 600; ++f) {
            const auto q = static_cast<double>(f) - 12.3;
            const auto want = detail::recorded_leader_at(episode, q) - test_leader_length - p.gap_at_rest;
            worst = nan_max(worst, std::abs(run->counted.frames.x_sim[f] - want));
        }
        c.expect(run->first_model_frame == 13, "the first frame the model sets is the first at or after 1.23 s");
        c.note(std::format("tau = 1.23 s: largest difference from the interpolation in double: {:.2e} m", worst));
        c.expect(worst < 5e-4, "the leader is interpolated between frames");
        c.expect(run->counted.guards[newell::guard_kind::desired_speed] == 0
                     && run->counted.guards[newell::guard_kind::position_floor] == 0,
                 "neither V nor the floor binds at tau = 1.23 s");
    }
};

struct test_newell_cap_at_V {
    static constexpr std::string_view name = "Newell: behind a leader faster than V the follower moves at V";

    static auto run(checker& c) -> void
    {
        const auto p = detail::newell_defaults();
        const auto leader = constant_speed_leader{.x0 = leader_start_for_gap(40.0f), .v = 35.0f};
        const auto episode = episode_with_record(leader, 600, 0.0f, 30.0f);
        const auto run = replay_position_setting<newell>(episode, p);
        if (!c.expect(run.has_value(), "the replay runs")) {
            return;
        }
        const auto& frames = run->counted.frames;
        const auto scored = std::views::iota(run->first_scored_frame, std::size_t{600});
        const auto at_V = std::ranges::all_of(scored, [&](const std::size_t f) {
            return std::abs(frames.v_sim[f] - p.V) < 5e-3f;
        });
        const auto growing = std::ranges::all_of(scored, [&](const std::size_t f) {
            return frames.s_sim[f] > frames.s_sim[f - 1];
        });
        c.expect(at_V, "every scored frame moves at V");
        c.expect(growing, "the gap grows at every scored frame");
        const auto first = run->first_model_frame;
        const auto expected_growth = (35.0 - 30.0) * 0.1 * static_cast<double>(599 - first);
        c.expect_near(frames.s_sim[599] - frames.s_sim[first], expected_growth, 0.05, "the gap grows at 5 m/s");
        c.expect(run->counted.guards[newell::guard_kind::desired_speed] == 600 - run->first_scored_frame,
                 std::format("V binds at every step: {}", run->counted.guards[newell::guard_kind::desired_speed]));
        c.expect(run->counted.guards[newell::guard_kind::position_floor] == 0, "the floor never binds");
    }
};

struct test_newell_floor_after_cut_in {
    static constexpr std::string_view name
        = "Newell: the floor holds the follower after a vehicle cuts in, then it settles";

    static auto run(checker& c) -> void
    {
        const auto p = detail::newell_defaults();
        // In equilibrium at 10 m/s, 12 m behind the leader. At 5 s a vehicle cuts in 10.5 m behind the leader, and
        // from frame 60 Newell's position, f - 10.5 m, is behind the follower's, 59 m, until frame 70: the floor binds
        // at frames 60 to 69.
        const auto leader = cut_in_leader{.x0 = leader_start_for_gap(12.0f), .v = 10.0f, .t_cut = 5.0f, .drop = 10.5f};
        const auto episode = episode_with_record(leader, 300, 0.0f, 10.0f);
        const auto run = replay_position_setting<newell>(episode, p);
        if (!c.expect(run.has_value(), "the replay runs")) {
            return;
        }
        const auto& frames = run->counted.frames;
        c.expect(run->counted.guards[newell::guard_kind::position_floor] == 10,
                 std::format("ten activations of the floor: {}",
                             run->counted.guards[newell::guard_kind::position_floor]));
        const auto held = std::ranges::all_of(std::views::iota(std::size_t{60}, std::size_t{70}),
                                              [&](const std::size_t f) {
                                                  return frames.x_sim[f] == frames.x_sim[59] && frames.v_sim[f] == 0.0f;
                                              });
        c.expect(held, "the follower stands while the floor binds");
        const auto forward = std::ranges::all_of(std::views::iota(run->first_scored_frame, std::size_t{300}),
                                                 [&](const std::size_t f) {
                                                     return frames.x_sim[f] >= frames.x_sim[f - 1];
                                                 });
        c.expect(forward, "the position never moves backward after the jump");
        c.expect_near(frames.s_sim.back(), newell::equilibrium_gap(10.0f, p), 1e-3, "it settles at Newell's gap");
        c.expect_near(frames.v_sim.back(), 10.0, 1e-2, "at the leader's speed");
    }
};

struct test_newell_equilibrium {
    static constexpr std::string_view name = "Newell: the equilibrium gap is d + v tau, and the follower keeps it";

    static auto run(checker& c) -> void
    {
        auto p = detail::newell_defaults();
        p.tau = 1.4f;
        p.gap_at_rest = 3.0f;
        for (const auto v : {0.0f, 5.0f, 15.0f, 25.0f}) {
            // Newell's s = d + v tau, with d the leader's length plus the gap at rest, net of the leader's length.
            const auto d = static_cast<double>(test_leader_length) + p.gap_at_rest;
            const auto want = d + static_cast<double>(v) * p.tau - test_leader_length;
            c.expect_near(newell::equilibrium_gap(v, p), want, 1e-5, std::format("the formula at {} m/s", v));
            const auto leader = constant_speed_leader{.x0 = leader_start_for_gap(static_cast<float>(want) + 6.0f),
                                                      .v = v};
            const auto run = replay_position_setting<newell>(episode_with_record(leader, 400, 0.0f, v), p);
            if (c.expect(run.has_value(), "the replay runs")) {
                const auto& frames = run->counted.frames;
                const auto kept = std::ranges::all_of(std::views::iota(run->first_scored_frame, std::size_t{400}),
                                                      [&](const std::size_t f) {
                                                          return std::abs(frames.s_sim[f] - want) < 2e-3
                                                                 && std::abs(frames.v_sim[f] - v) < 2e-2;
                                                      });
                c.expect(kept, std::format("at {} m/s every scored frame is in equilibrium", v));
            }
        }
    }
};

struct test_newell_start_and_jump {
    static constexpr std::string_view name = "Newell: the start is held to the record, and the jump is by equation 1";

    static auto run(checker& c) -> void
    {
        const auto p = detail::newell_defaults();
        // Newell's position at t = tau is 23 m. Records reaching 22 m, 1 m behind it; -35 m, 58 m behind it, beyond
        // what V allows in a frame; and 45 m, 22 m ahead of it, which the floor would forbid.
        const auto leader = constant_speed_leader{.x0 = 30.0f, .v = 15.0f};
        constexpr auto records = std::array{std::pair{7.0f, 1.0}, std::pair{-50.0f, 58.0}, std::pair{30.0f, -22.0}};
        for (const auto& [x0, jump] : records) {
            const auto episode = episode_with_record(leader, 100, x0, 15.0f);
            const auto run = replay_position_setting<newell>(episode, p);
            if (!c.expect(run.has_value(), "the replay runs")) {
                return;
            }
            const auto& frames = run->counted.frames;
            const auto held = std::ranges::all_of(std::views::iota(std::size_t{0}, std::size_t{10}),
                                                  [&](const std::size_t f) {
                                                      return frames.x_sim[f] == episode.frames[f].x_follower
                                                             && frames.v_sim[f] == episode.frames[f].v_follower;
                                                  });
            c.expect(held, "frames 0 to 9 are the record's positions and speeds");
            c.expect(run->first_model_frame == 10 && run->first_scored_frame == 11, "the model starts at frame 10");
            c.expect_near(frames.x_sim[10], 23.0, 1e-5, "the jump puts the follower at equation 1's position");
            c.expect_near(run->jump.value_or(0.0f), jump, 1e-4, std::format("the jump of {} m is recorded", jump));
            c.expect(run->counted.guards.activations == std::array<std::size_t, 2>{},
                     "neither V nor the floor binds at or after the jump");
        }
        check_first_frames(c, episode_with_record(leader, 100, 7.0f, 15.0f));
    }

    // The first frame the model sets at other delays, and an episode that ends before tau.
    static auto check_first_frames(checker& c, const Episode& episode) -> void
    {
        auto p = detail::newell_defaults();
        using case_ = std::pair<float, std::size_t>;
        constexpr auto cases = std::array{case_{0.0f, 1}, case_{0.05f, 1}, case_{0.1f, 1}, case_{0.35f, 4},
                                          case_{2.0f, 20}};
        for (const auto& [tau, first] : cases) {
            p.tau = tau;
            const auto run = replay_position_setting<newell>(episode, p);
            c.expect(run.has_value() && run->first_model_frame == first,
                     std::format("tau = {} s starts the model at frame {}", tau, first));
        }
        p.tau = 1.0f;
        auto short_episode = episode;
        short_episode.frames.resize(5);
        const auto run = replay_position_setting<newell>(short_episode, p);
        if (c.expect(run.has_value(), "an episode shorter than tau runs")) {
            c.expect(run->first_model_frame == 5 && !run->jump.has_value(), "it is held to the record throughout");
            c.expect(run->first_scored_frame == 6, "the first frame to score is n + 1, so none is scored");
            c.expect(run->counted.frames.x_sim[4] == short_episode.frames[4].x_follower, "the last frame is recorded");
        }
    }
};

struct test_newell_refusals {
    static constexpr std::string_view name = "Newell: the replay refuses an empty episode, values not finite, the box";

    static auto run(checker& c) -> void
    {
        const auto p = detail::newell_defaults();
        const auto leader = constant_speed_leader{.x0 = 30.0f, .v = 15.0f};
        const auto episode = episode_with_record(leader, 100, 7.0f, 15.0f);
        constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
        c.expect(!replay_position_setting<newell>(Episode{}, p).has_value(), "an empty episode is refused");
        auto not_finite = episode;
        not_finite.frames[40].x_leader = nan;
        c.expect(!replay_position_setting<newell>(not_finite, p).has_value(), "a leader with NaN is refused");
        not_finite = episode;
        not_finite.frames[3].v_follower = std::numeric_limits<float>::infinity();
        c.expect(!replay_position_setting<newell>(not_finite, p).has_value(), "a held speed that is infinite");
        not_finite = episode;
        not_finite.frames[10].x_follower = nan;
        c.expect(!replay_position_setting<newell>(not_finite, p).has_value(), "a recorded position of NaN at the jump");
        not_finite = episode;
        not_finite.frames[10].v_follower = nan;
        c.expect(replay_position_setting<newell>(not_finite, p).has_value(), "the speed at the jump is not read");
        not_finite = episode;
        not_finite.frames[50].x_follower = nan;
        c.expect(replay_position_setting<newell>(not_finite, p).has_value(), "the record after the jump is not read");
        auto q = p;
        q.tau = 3.5f;
        c.expect(!replay_position_setting<newell>(episode, q).has_value(), "a delay above its bound is refused");
        q = p;
        q.tau = -0.1f;
        c.expect(!replay_position_setting<newell>(episode, q).has_value(), "a negative delay is refused");
        q = p;
        q.V = 50.0f;
        const auto refused = replay_position_setting<newell>(episode, q);
        c.expect(!refused && refused.error().contains("V"), "a desired speed above its bound is refused");
    }
};

} // namespace car_following::testing
