// Tests of the model of Gazis, Herman and Rothery and of its delayed replay: the linear model at T = 0, the linear
// delayed model against its solution by the method of steps, the first integral at T = 0, zero speed, collisions, the
// guards, and the refusals.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/gazis_herman_rothery.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay.hpp"
#include "car_following/replay_delayed.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <ranges>
#include <string_view>
#include <vector>

namespace car_following::testing {

using ghr = gazis_herman_rothery;

namespace detail {

// The linear model of Gazis' equation 33 without a delay, written as a stateless model of the library.
template <class V>
struct linear_params {
    [[=bound{0.0f, 5.0f}, =initial{0.6f}]] V lambda;
};

struct linear_model {
    template <class V>
    using params = linear_params<V>;
    static constexpr std::string_view name = "linear";

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const float /*gap*/, const float dv, const float /*speed*/,
                                           const params<float>& p, const settings& /*unused*/) noexcept -> float
    {
        return p.lambda * -dv;
    }
};

static_assert(stateless_model<linear_model>);

// The follower's speed less the leader's for the linear delayed model u'(t) = -lambda u(t - T), with u = u0 for
// t <= 0, by the method of steps: u(t) = u0 sum over k = 0 .. floor(t / T) + 1 of (-lambda)^k (t - (k - 1) T)^k / k!.
[[nodiscard]] inline auto linear_delayed_solution(const double u0, const double lambda, const double T, const double t)
    -> double
{
    const auto terms = static_cast<int>(std::floor(t / T)) + 1;
    auto sum = 0.0;
    auto factorial = 1.0;
    for (auto k = 0; k <= terms; ++k) {
        factorial *= (k == 0) ? 1.0 : static_cast<double>(k);
        sum += std::pow(-lambda, k) * std::pow(std::max(0.0, t - (k - 1) * T), k) / factorial;
    }
    return u0 * sum;
}

// The first integral at T = 0 for m = 1 and l = 2, ln v + lambda / s, with s front to front.
[[nodiscard]] inline auto first_integral(const double v, const double s, const double lambda) -> double
{
    return std::log(v) + lambda / s;
}

} // namespace detail

struct test_ghr_linear_without_delay {
    static constexpr std::string_view name = "GHR: m = 0, l = 0, T = 0 is the linear model, bit for bit";

    static auto run(checker& c) -> void
    {
        const auto leader = oscillating_leader{.x0 = leader_start_for_gap(30.0f), .v_mean = 15.0f, .amplitude = 3.0f,
                                               .omega = 0.3f};
        const auto episode = synthetic_episode(leader, 600, 12.0f);
        const auto p = gazis_herman_rothery_params<float>{.lambda = 0.6f, .m = 0.0f, .l = 0.0f, .T = 0.0f};
        const auto delayed = replay_delayed<ghr>(episode, p, 1);
        const auto linear = replay_episode<detail::linear_model>(episode, {.lambda = 0.6f}, settings{});
        if (c.expect(delayed.has_value(), "the delayed replay runs")) {
            c.expect(std::ranges::equal(delayed->frames.x_sim, linear.x_sim), "the same positions");
            c.expect(std::ranges::equal(delayed->frames.v_sim, linear.v_sim), "the same speeds");
            c.expect(std::ranges::equal(delayed->frames.s_sim, linear.s_sim), "the same gaps");
            c.expect(delayed->steps.non_positive_gap == 0 && delayed->steps.zero_speed == 0, "no special steps");
        }
    }
};

struct test_ghr_linear_delayed_closed_form {
    static constexpr std::string_view name = "GHR: the linear delayed model against the method of steps, k = 1 to 64";

    static auto run(checker& c) -> void
    {
        constexpr auto lambda = 0.6f;
        constexpr auto T = 0.75f;
        constexpr auto v_leader = 15.0f;
        constexpr auto v0 = 10.0f;
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(30.0f), v_leader}, 201, v0);
        const auto p = gazis_herman_rothery_params<float>{.lambda = lambda, .m = 0.0f, .l = 0.0f, .T = T};
        auto errors = std::vector<double>{};
        for (const auto k : {1uz, 4uz, 16uz, 64uz}) {
            const auto run = replay_delayed<ghr>(episode, p, k);
            if (!c.expect(run.has_value(), std::format("the replay runs at k = {}", k))) {
                return;
            }
            auto worst = 0.0;
            for (std::size_t f = 0; f < run->frames.v_sim.size(); ++f) {
                const auto t = 0.1 * static_cast<double>(f);
                const auto exact = v_leader + detail::linear_delayed_solution(v0 - v_leader, lambda, T, t);
                worst = nan_max(worst, std::abs(run->frames.v_sim[f] - exact));
            }
            errors.push_back(worst);
        }
        for (std::size_t i = 0; i + 1 < errors.size(); ++i) {
            const auto order = std::log(errors[i] / errors[i + 1]) / std::log(4.0);
            c.note(std::format("k = {}: error {:.3e}, observed order to the next {:.3f}", 1u << (2 * i), errors[i],
                               order));
            c.expect(order > 0.85 && order < 1.15, "first order, as forward Euler");
        }
        c.expect(errors.back() < 0.01, std::format("the error at k = 64 is {}", errors.back()));
    }
};

struct test_ghr_first_integral {
    static constexpr std::string_view name = "GHR: at T = 0, m = 1, l = 2, ln v + lambda / s is conserved";

    static auto run(checker& c) -> void
    {
        constexpr auto lambda = 40.0f;
        constexpr auto v_leader = 15.0f;
        constexpr auto v0 = 10.0f;
        constexpr auto gap0 = 25.0f;
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(gap0), v_leader}, 1501, v0);
        const auto p = gazis_herman_rothery_params<float>{.lambda = lambda, .m = 1.0f, .l = 2.0f, .T = 0.0f};
        const auto I0 = detail::first_integral(v0, gap0 + test_leader_length, lambda);
        c.expect(I0 > std::log(v_leader), "the start is inside the condition for reaching the leader's speed");
        const auto predicted = lambda / (I0 - std::log(v_leader)) - test_leader_length;
        auto drifts = std::vector<double>{};
        for (const auto k : {1uz, 4uz}) {
            const auto run = replay_delayed<ghr>(episode, p, k);
            if (!c.expect(run.has_value(), "the replay runs")) {
                return;
            }
            auto drift = 0.0;
            for (std::size_t f = 0; f < run->frames.v_sim.size(); ++f) {
                const auto s = run->frames.s_sim[f] + test_leader_length;
                const auto integral = detail::first_integral(run->frames.v_sim[f], s, lambda);
                drift = nan_max(drift, std::abs(integral - I0));
            }
            drifts.push_back(drift);
            c.note(std::format("k = {}: largest drift {:.3e}, final gap {:.4f} m, predicted {:.4f} m", k, drift,
                               run->frames.s_sim.back(), predicted));
            c.expect_near(run->frames.s_sim.back(), predicted, (k == 1 ? 0.02 : 0.002) * predicted,
                          std::format("the final gap at k = {} is the one the first integral predicts", k));
            c.expect_near(run->frames.v_sim.back(), v_leader, 1e-3, "the follower reaches the leader's speed");
        }
        // Four times the steps cut the drift about four times, as for a method of first order. The comparison stops at
        // k = 4 because the speed is in single precision. Near the leader's speed the change a h of one step falls
        // below half a unit in the last place of the speed, about 4.8e-7 m/s at 15 m/s, and is lost, so the follower
        // stalls short of the leader's speed and its gap grows. At k = 16 that loss, not the step, sets the drift.
        c.expect(drifts[1] < drifts[0] / 3.0 && drifts[1] < 1e-3, "the drift shrinks with the step");
    }
};


struct test_ghr_zero_speed_absorbing {
    static constexpr std::string_view name = "GHR: with m > 0 a stopped follower stays stopped, and is counted";

    static auto run(checker& c) -> void
    {
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(20.0f), 15.0f}, 301, 0.0f);
        const auto absorbing = gazis_herman_rothery_params<float>{.lambda = 20.0f, .m = 1.0f, .l = 2.0f, .T = 0.5f};
        const auto stopped = replay_delayed<ghr>(episode, absorbing, 4);
        if (c.expect(stopped.has_value(), "the replay runs")) {
            const auto stays_stopped = std::ranges::all_of(stopped->frames.v_sim, [](const float v) {
                return v == 0.0f;
            });
            c.expect(stays_stopped, "the speed stays zero");
            c.expect(stopped->steps.zero_speed == 300 * 4, "every step is counted as beginning at zero speed");
        }
        const auto linear = gazis_herman_rothery_params<float>{.lambda = 0.6f, .m = 0.0f, .l = 0.0f, .T = 0.5f};
        const auto restarted = replay_delayed<ghr>(episode, linear, 4);
        if (c.expect(restarted.has_value(), "the replay runs")) {
            c.expect(restarted->frames.v_sim.back() > 10.0f, "with m = 0 the follower restarts");
            c.expect(restarted->steps.zero_speed == 0, "with m = 0 zero speed is not counted");
        }
    }
};

struct test_ghr_collision_and_guards {
    static constexpr std::string_view name = "GHR: a collision of the linear model, and both guards, are counted";

    static auto run(checker& c) -> void
    {
        // m = 0, l = 0: v - lambda s is conserved, and v0 - lambda s0 = 25 - 0.5 * 10 > 10 = v_leader collides.
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(5.0f), 10.0f}, 301, 25.0f);
        const auto p = gazis_herman_rothery_params<float>{.lambda = 0.5f, .m = 0.0f, .l = 0.0f, .T = 0.0f};
        const auto run = replay_delayed<ghr>(episode, p, 2);
        if (c.expect(run.has_value(), "the replay runs")) {
            c.note(std::format("{} steps with a gap of zero or less, {} spacings floored", run->steps.non_positive_gap,
                               run->guards[ghr::guard_kind::spacing_floor]));
            c.expect_near(run->frames.s_sim.back(), 5.0 - 15.0 / 0.5, 0.5, "the gap ends at gap0 - (v0 - vl) / lambda");
            c.expect(run->steps.non_positive_gap > 0, "the overlapping steps are counted");
            c.expect(run->guards[ghr::guard_kind::spacing_floor] > 0, "the spacing's floor is counted");
            c.expect(run->guards[ghr::guard_kind::negative_speed] == 0, "the replay's speeds are never negative");
        }
        auto st = ghr::initial_state(episode, 0.0f);
        auto counts = guard_counts<ghr::guard_kind>{};
        const auto defaults = make_parameters<gazis_herman_rothery_params, float>(
            parameter_defaults<gazis_herman_rothery_params>);
        const auto a = ghr::step<plain>(20.0f, 1.0f, -1.0f, st, defaults, test_frame_interval, counts);
        c.expect(a == 0.0f && counts[ghr::guard_kind::negative_speed] == 1, "a negative speed is floored at zero");
        check_spacing_floor(c, episode);
    }

    // With l = 2 the floor changes the acceleration: a spacing of -5 m is read as 0.1 m.
    static auto check_spacing_floor(checker& c, const Episode& episode) -> void
    {
        const auto p = gazis_herman_rothery_params<float>{.lambda = 1.0f, .m = 0.0f, .l = 2.0f, .T = 0.0f};
        auto st = ghr::initial_state(episode, 0.0f);
        auto counts = guard_counts<ghr::guard_kind>{};
        const auto floored = ghr::step<plain>(-10.0f, -1.0f, 10.0f, st, p, test_frame_interval, counts);
        c.note(std::format("at a spacing of -5 m with l = 2 the acceleration is {} m/s^2", floored));
        c.expect(floored == 1.0f / std::pow(ghr::spacing_floor, 2.0f), "the spacing is read as the floor");
        c.expect(counts[ghr::guard_kind::spacing_floor] == 1, "one activation of the spacing's floor");
        const auto unfloored = ghr::step<plain>(5.0f, -1.0f, 10.0f, st, p, test_frame_interval, counts);
        c.expect(unfloored == 1.0f / std::pow(10.0f, 2.0f), "a spacing of 10 m is read as it is");
        c.expect(counts[ghr::guard_kind::spacing_floor] == 1, "and the floor does not fire");
    }
};

struct test_ghr_refusals {
    static constexpr std::string_view name = "GHR: the replay refuses a delay out of bounds and too many sub-steps";

    static auto run(checker& c) -> void
    {
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(30.0f), 15.0f}, 101, 15.0f);
        auto p = make_parameters<gazis_herman_rothery_params, float>(parameter_defaults<gazis_herman_rothery_params>);
        p.T = 2.0f;
        c.expect(replay_delayed<ghr>(episode, p, 64).has_value(), "the largest delay at the most sub-steps runs");
        c.expect(!replay_delayed<ghr>(episode, p, 65).has_value(), "65 sub-steps are refused");
        c.expect(!replay_delayed<ghr>(episode, p, 0).has_value(), "0 sub-steps are refused");
        p.T = 2.01f;
        c.expect(!replay_delayed<ghr>(episode, p, 1).has_value(), "a delay above its bound is refused");
        p.T = -0.01f;
        c.expect(!replay_delayed<ghr>(episode, p, 1).has_value(), "a negative delay is refused");
        p.T = 1.0f;
        p.lambda = 101.0f;
        c.expect(!replay_delayed<ghr>(episode, p, 1).has_value(), "a sensitivity above its bound is refused");
        p.lambda = 20.0f;
        c.expect(!replay_delayed<ghr>(Episode{}, p, 1).has_value(), "an empty episode is refused");
        auto not_finite = episode;
        not_finite.frames[50].x_leader = std::numeric_limits<float>::quiet_NaN();
        c.expect(!replay_delayed<ghr>(not_finite, p, 1).has_value(), "an episode with NaN is refused");
        not_finite = episode;
        not_finite.frames[7].v_leader = std::numeric_limits<float>::infinity();
        c.expect(!replay_delayed<ghr>(not_finite, p, 1).has_value(), "an episode with an infinity is refused");
    }
};

struct test_ghr_non_finite_counted {
    static constexpr std::string_view name = "GHR: an acceleration that overflows is counted and not made zero";

    static auto run(checker& c) -> void
    {
        // m = 2 and a follower at 1e15 m/s: lambda v^2 dv overflows float to an infinite deceleration.
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(30.0f), 15.0f}, 11, 1e15f);
        const auto p = gazis_herman_rothery_params<float>{.lambda = 100.0f, .m = 2.0f, .l = 0.0f, .T = 0.0f};
        const auto run = replay_delayed<ghr>(episode, p, 1);
        if (c.expect(run.has_value(), "the replay runs")) {
            c.note(std::format("{} steps not finite; the speed at the second frame is {}", run->steps.non_finite,
                               run->frames.v_sim[1]));
            c.expect(run->steps.non_finite > 0, "the steps that are not finite are counted");
            c.expect(!std::isfinite(run->frames.v_sim.back()) || run->replay_guards[replay_guard::speed_floor] > 0,
                     "the speed is either carried as not finite or floored and counted");
        }
    }
};

} // namespace car_following::testing
