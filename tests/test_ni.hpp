// Tests of Ni's longitudinal control model in the delayed replay: the floor of s_star out of equilibrium, the
// equilibrium of equation 7 with the floor where it binds, settling behind a leader at constant speed, the refusals,
// and the delayed response to a step in the leader's speed against a recursion at whole and fractional delays.
#pragma once

#include "delayed_recursion.hpp"
#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/counted_replay.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_delayed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace detail {

[[nodiscard]] inline auto ni_defaults() -> ni_params<float>
{
    return make_parameters<ni_params, float>(parameter_defaults<ni_params>);
}

// An aggressive driver, b > B, with a short reaction time, so that s_star reaches its floor l above
// v = tau / -gamma = 0.2 / 0.4583 = 0.44 m/s, well below V.
[[nodiscard]] inline auto ni_aggressive() -> ni_params<float>
{
    auto p = ni_defaults();
    p.b = 12.0f;
    p.B = 1.0f;
    p.tau = 0.2f;
    return p;
}

// Equation 6 without a floor, gamma v^2 + v tau + l, in double.
[[nodiscard]] inline auto ni_equation_6(const double v, const ni_params<float>& p) -> double
{
    const double gamma = 0.5 * (1.0 / p.b - 1.0 / p.B);
    return gamma * v * v + v * p.tau + test_leader_length + p.m;
}

} // namespace detail

struct test_ni_floor_out_of_equilibrium {
    static constexpr std::string_view name = "Ni: the floor of s_star is counted out of equilibrium";

    static auto run(checker& c) -> void
    {
        const auto p = detail::ni_defaults();
        const auto l = test_leader_length + p.m;
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(20.0f), 15.0f}, 601, 0.0f);
        auto st = ni::initial_state(episode, 0.0f);
        auto counts = guard_counts<ni::guard_kind>{};
        // At rest behind a leader at 15 m/s: s_star = -15^2 / 12 + 7.5 = -11.25 m, floored at l = 7.5 m.
        const auto a = ni::step<plain>(20.0f, -15.0f, 0.0f, st, p, test_frame_interval, counts);
        c.expect(counts[ni::guard_kind::desired_spacing_floor] == 1, "the floor fires at rest behind a moving leader");
        c.expect_near(a, 4.0 * (1.0 - std::exp(1.0 - 25.0 / l)), 1e-5, "and s_star is l in equation 2");
        // At 15 m/s behind a leader at 15 m/s: s_star = 12.5 - 18.75 + 15 + 7.5 = 16.25 m, above the floor.
        auto moving = ni::initial_state(episode, 0.0f);
        const auto b = ni::step<plain>(30.0f, 0.0f, 15.0f, moving, p, test_frame_interval, counts);
        c.expect(counts[ni::guard_kind::desired_spacing_floor] == 1, "the floor does not fire above l");
        c.expect_near(b, 4.0 * (0.5 - std::exp(1.0 - 35.0 / 16.25)), 1e-5, "equation 2 with equation 3's s_star");
        const auto run = replay_delayed<ni>(episode, p, 4);
        if (c.expect(run.has_value(), "the replay from rest runs")) {
            c.note(std::format("from rest behind a leader at 15 m/s: {} activations of the floor in {} steps",
                               run->guards[ni::guard_kind::desired_spacing_floor], 600 * 4));
            c.expect(run->guards[ni::guard_kind::desired_spacing_floor] > 0, "the replay counts the floor");
            c.expect(run->guards[ni::guard_kind::desired_spacing_floor] < 600 * 4, "and not at every step");
        }
    }
};

struct test_ni_equilibrium {
    static constexpr std::string_view name = "Ni: the equilibrium of equation 7, with the floor where it binds";

    static auto run(checker& c) -> void
    {
        const auto p = detail::ni_defaults();
        for (const auto v : {0.0f, 5.0f, 10.0f, 20.0f, 29.0f}) {
            const auto want = detail::ni_equation_6(v, p) * (1.0 - std::log(1.0 - v / static_cast<double>(p.V)));
            check_at(c, p, v, want, "defaults");
        }
        c.expect_near(ni::equilibrium_spacing(0.0f, p, test_leader_length), 7.5, 1e-6, "l at rest");
        const auto q = detail::ni_aggressive();
        const auto l = static_cast<double>(test_leader_length) + q.m;
        for (const auto v : {2.0f, 5.0f, 10.0f, 20.0f}) {
            c.expect(detail::ni_equation_6(v, q) < l, std::format("equation 6 is below l at {} m/s", v));
            const auto want = l * (1.0 - std::log(1.0 - v / static_cast<double>(q.V)));
            check_at(c, q, v, want, "aggressive");
        }
    }

    // The library's equilibrium spacing against the expected one, and no acceleration there.
    static auto check_at(checker& c, const ni_params<float>& p, const float v, const double want,
                         const std::string_view which) -> void
    {
        const auto s = ni::equilibrium_spacing(v, p, test_leader_length);
        c.expect_near(s, want, 1e-5 * want, std::format("{}: the spacing at {} m/s", which, v));
        const auto episode = synthetic_episode(constant_speed_leader{s, v}, 2, v);
        auto st = ni::initial_state(episode, 0.0f);
        auto counts = guard_counts<ni::guard_kind>{};
        const auto a = ni::step<plain>(s - test_leader_length, 0.0f, v, st, p, test_frame_interval, counts);
        c.expect_near(a, 0.0, 1e-4, std::format("{}: no acceleration in equilibrium at {} m/s", which, v));
    }
};

struct test_ni_settling {
    static constexpr std::string_view name = "Ni: settling behind a leader at constant speed";

    static auto run(checker& c) -> void
    {
        for (const auto v : {5.0f, 15.0f, 25.0f}) {
            check(c, detail::ni_defaults(), v, 1501, "defaults");
        }
        // Where the floor binds, s_star = l and the damping is light, so the run is longer.
        check(c, detail::ni_aggressive(), 20.0f, 3001, "aggressive, the floor binding");
    }

    // From 8 m beyond the equilibrium gap, behind a leader at v, for n frames at one step per frame. The tolerance is
    // a thousandth of the gap. The position is in double, so its rounding does not move the gap. The speed is in
    // single precision and settles within a few units in its last place of the leader's, a few 1e-6 m/s, and the
    // model's ratio of its gains in speed and gap turns that into an offset of the settled gap. That ratio is 13.6 s
    // at the defaults at 25 m/s, an offset of about 5e-5 m against a tolerance of 0.037 m, and, with s_star at its
    // floor, l / (V - v) = 0.75 s for the aggressive run at 20 m/s.
    static auto check(checker& c, const ni_params<float>& p, const float v, const std::size_t n,
                      const std::string_view which) -> void
    {
        const auto gap = ni::equilibrium_spacing(v, p, test_leader_length) - test_leader_length;
        const auto leader = constant_speed_leader{.x0 = leader_start_for_gap(gap + 8.0f), .v = v};
        const auto run = replay_delayed<ni>(synthetic_episode(leader, n, v), p, 1);
        if (c.expect(run.has_value(), "the replay runs")) {
            c.note(std::format("{}: at {} m/s after {} s the gap is {:.4f} m, the equilibrium's {:.4f} m; the speed "
                               "less the leader's is {:.2e} m/s",
                               which, v, (n - 1) / 10, run->frames.s_sim.back(), gap, run->frames.v_sim.back() - v));
            c.expect_near(run->frames.s_sim.back(), gap, 1e-3 * gap, std::format("{}: settles at {} m/s", which, v));
            c.expect_near(run->frames.v_sim.back(), v, 0.01, std::format("{}: at {} m/s", which, v));
        }
    }
};

struct test_ni_refusals {
    static constexpr std::string_view name
        = "Ni: the replay refuses a parameter outside its bounds, an infinite length, and l of zero or less";

    static auto run(checker& c) -> void
    {
        const auto episode = synthetic_episode(constant_speed_leader{30.0f, 15.0f}, 10, 15.0f);
        auto outside = detail::ni_defaults();
        outside.b = 0.5f;
        c.expect(!replay_delayed<ni>(episode, outside, 1).has_value(), "b below its bound is refused");
        auto changed = episode;
        changed.header.L_leader = std::numeric_limits<float>::infinity();
        c.expect(!replay_delayed<ni>(changed, detail::ni_defaults(), 1).has_value(), "an infinite length is refused");
        auto p = detail::ni_defaults();
        p.m = 0.0f;
        changed.header.L_leader = 0.0f;
        const auto refused = replay_delayed<ni>(changed, p, 1);
        c.expect(!refused && refused.error().contains("not positive"), "l = 0, a leader of length 0 and m = 0");
        changed.header.L_leader = -2.0f;
        p.m = 1.0f;
        c.expect(!replay_delayed<ni>(changed, p, 1).has_value(), "l = -1 m is refused");
        changed.header.L_leader = 0.0f;
        c.expect(replay_delayed<ni>(changed, p, 1).has_value(), "l = 1 m, a leader of length 0 and m = 1 m, runs");
    }
};

namespace detail {

// Ni's model as a recursion: the stimulus is the gap, the follower's speed and the leader's speed, the last as the
// replay passes it to the model, the follower's speed less the speed difference.
[[nodiscard]] inline auto ni_by_recursion(const Episode& episode, const ni_params<float>& p) -> std::vector<float>
{
    const auto L = episode.header.L_leader;
    const auto stimulus = [](const float gap, const float v, const float v_leader) {
        return std::array<float, 3>{gap, v, v - (v - v_leader)};
    };
    const auto response = [&p, L](const std::array<float, 3>& s) {
        const auto l = L + p.m;
        const auto raw = s[1] * s[1] / (2.0f * p.b) - s[2] * s[2] / (2.0f * p.B) + s[1] * p.tau + l;
        const auto s_star = std::max(raw, l);
        return p.A * (1.0f - s[1] / p.V - std::exp(1.0f - (s[0] + L) / s_star));
    };
    return delayed_recursion<3, false>(episode, p.tau, stimulus, response);
}

} // namespace detail

struct test_ni_recursion {
    static constexpr std::string_view name = "Ni: the delayed response to a step in the leader's speed, by recursion";

    static auto run(checker& c) -> void
    {
        // The leader steps from 15 to 22 m/s at 3 s; the follower starts in equilibrium at 15 m/s for each tau.
        auto p = detail::ni_defaults();
        for (const auto tau : {0.5f, 0.53f, 1.0f, 1.17f}) {
            p.tau = tau;
            const auto gap = ni::equilibrium_spacing(15.0f, p, test_leader_length) - test_leader_length;
            const auto leader = speed_step_leader{.x0 = leader_start_for_gap(gap), .v0 = 15.0f, .v1 = 22.0f,
                                                  .t_step = 3.0f};
            const auto episode = synthetic_episode(leader, 300, 15.0f);
            const auto run = replay_delayed<ni>(episode, p, 1);
            if (!c.expect(run.has_value(), std::format("the replay runs at tau = {} s", tau))) {
                return;
            }
            const auto want = detail::ni_by_recursion(episode, p);
            auto worst = 0.0f;
            for (std::size_t f = 0; f < want.size(); ++f) {
                worst = nan_max(worst, std::abs(run->frames.v_sim[f] - want[f]));
            }
            c.note(std::format("tau = {} s: largest difference from the recursion {:.2e} m/s", tau, worst));
            c.expect(worst < 1e-4f, std::format("the replay is the recursion at tau = {} s", tau));
            check_onset(c, *run, tau);
        }
    }

    // The leader's new speed enters the stimulus at the step from frame 30. The step from frame k reads the stimulus
    // d = tau / 0.1 steps back, between the stimuli floor(d) and floor(d) + 1 steps back, so the first step to see the
    // new speed is k = 30 + floor(d), and the follower's speed first leaves its equilibrium at frame k + 1. A model
    // that read the current stimulus would leave it at frame 31.
    static auto check_onset(checker& c, const counted_replay<ni::guard_kind>& run, const float tau) -> void
    {
        const auto reads = 30 + static_cast<std::size_t>(tau / delayed_step_length(Episode{}, 1));
        auto first_change = std::size_t{0};
        for (std::size_t f = 1; f < run.frames.v_sim.size() && first_change == 0; ++f) {
            if (std::abs(run.frames.v_sim[f] - 15.0f) > 1e-3f) {
                first_change = f;
            }
        }
        c.expect(first_change == reads + 1,
                 std::format("tau = {} s: the speed first changes at frame {}, {} expected", tau, first_change,
                             reads + 1));
    }
};

} // namespace car_following::testing
