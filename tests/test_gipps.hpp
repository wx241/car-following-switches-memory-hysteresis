// Tests of Gipps' model: its step against Wilson's map, its uniform flow, the continuity of its minimum, Wilson's
// condition at the corners of the box, and the draw, penalty and refusal that share that condition.
//
// Wilson (2001, IMA Journal of Applied Mathematics 66) is written here in his own notation, in double precision:
// positive braking rates B and B_hat, the safety margin theta = tau / 2, and the effective size S, so that h - S, the
// spacing less the effective size, is the library's gap less m.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/gipps.hpp"
#include "car_following/parameter_space.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_self_stepping.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace car_following::testing {

namespace detail {

[[nodiscard]] inline auto gipps_defaults() -> gipps_params<float>
{
    return make_parameters<gipps_params, float>(parameter_defaults<gipps_params>);
}

// Wilson's map (2.11) for one vehicle: the state after one step of tau, or nothing where his square root is of a
// negative number or the speed is negative, where the map is not defined.
struct wilson_state {
    double x;
    double v;
};

[[nodiscard]] inline auto wilson_map(const wilson_state& st, const double gap_less_m, const double u,
                                     const gipps_params<float>& p) -> std::optional<wilson_state>
{
    const double A = p.a;
    const double B = -static_cast<double>(p.b);
    const double B_hat = -static_cast<double>(p.b_hat);
    const double V = p.V;
    const double tau = p.tau;
    const double theta = tau / 2.0;
    const double arg = B * B * (tau / 2.0 + theta) * (tau / 2.0 + theta)
                       + B * (2.0 * gap_less_m - st.v * tau + u * u / B_hat);
    if (arg < 0.0 || st.v < 0.0) {
        return std::nullopt;
    }
    const double F = -B * (tau / 2.0 + theta) + std::sqrt(arg);                                      // (2.3)
    const double free = st.v + 2.5 * A * tau * (1.0 - st.v / V) * std::sqrt(0.025 + st.v / V);       // (2.1)
    const double v_next = std::min(free, F);                                                          // (2.1)
    return wilson_state{st.x + tau / 2.0 * st.v + tau / 2.0 * v_next, v_next};                        // (2.9)
}

// The gap in uniform flow at speed v from Wilson's quadratic (3.7):
// (B / B_hat - 1) v^2 - 2 B (tau + theta) v + 2 B (h - S) = 0.
[[nodiscard]] inline auto wilson_uniform_gap(const double v, const gipps_params<float>& p) -> double
{
    const double B = -static_cast<double>(p.b);
    const double B_hat = -static_cast<double>(p.b_hat);
    const double tau = p.tau;
    const double theta = tau / 2.0;
    const double h_less_S = (2.0 * B * (tau + theta) * v - (B / B_hat - 1.0) * v * v) / (2.0 * B);
    return p.m + h_less_S;
}

} // namespace detail

struct test_gipps_step_is_wilson_map {
    static constexpr std::string_view name = "Gipps: one step of tau against Wilson's map (2.8) to (2.11)";

    static auto run(checker& c) -> void
    {
        const auto p = detail::gipps_defaults();
        auto compared = std::size_t{0};
        for (const auto gap : {-3.0f, 0.5f, 1.5f, 2.0f, 5.0f, 10.0f, 20.0f, 40.0f, 80.0f}) {
            for (const auto v : {0.0f, 3.0f, 10.0f, 18.0f, 25.0f}) {
                for (const auto u : {0.0f, 5.0f, 12.0f, 20.0f}) {
                    auto counts = guard_counts<gipps::guard_kind>{};
                    const auto got = gipps::advance<plain>({100.0f, v}, gap, u, p, counts);
                    const auto want = detail::wilson_map({100.0, v}, gap - p.m, u, p);
                    // Wilson's map where it is defined and its speed is positive, so that the floor at zero
                    // does not bind; it must not have fired there.
                    if (want && want->v > 1e-4) {
                        ++compared;
                        c.expect(counts[gipps::guard_kind::speed_floor] == 0, "the floor did not bind");
                        c.expect_near(got.v, want->v, 1e-4 * (1.0 + std::abs(want->v)), "speed");
                        c.expect_near(got.x, want->x, 1e-4 * (1.0 + std::abs(want->x)), "position");
                    }
                }
            }
        }
        c.expect(compared >= 100, std::format("states compared: {}", compared));
        follow_oscillating_leader(c, p);
    }

    // Fifty steps behind a leader whose speed oscillates, the library's steps and Wilson's map side by side.
    static auto follow_oscillating_leader(checker& c, const gipps_params<float>& p) -> void
    {
        const auto leader = oscillating_leader{.x0 = 25.0f, .v_mean = 12.0f, .amplitude = 4.0f, .omega = 0.4f};
        auto mine = follower_state{0.0f, 12.0f};
        auto his = detail::wilson_state{0.0, 12.0};
        auto worst = 0.0;
        auto counts = guard_counts<gipps::guard_kind>{};
        for (std::size_t n = 0; n < 50; ++n) {
            const auto lead = leader.at(static_cast<float>(n) * p.tau);
            const auto gap_mine = lead.x - mine.x - leader.length();
            const auto gap_his = static_cast<double>(lead.x) - his.x - leader.length();
            mine = gipps::advance<plain>(mine, gap_mine, lead.v, p, counts);
            his = detail::wilson_map(his, gap_his - p.m, lead.v, p).value_or(detail::wilson_state{0.0, -1.0});
            worst = nan_max(worst, nan_max(std::abs(mine.x - his.x), std::abs(mine.v - his.v)));
        }
        c.expect(worst < 1e-3, std::format("50 steps behind an oscillating leader, largest difference {}", worst));
        c.expect(counts[gipps::guard_kind::speed_floor] == 0, "the floor did not bind behind the oscillating leader");
    }
};

struct test_gipps_negative_safe_speed {
    static constexpr std::string_view name = "Gipps: a negative safe speed is floored at zero and counted once";

    static auto run(checker& c) -> void
    {
        const auto p = detail::gipps_defaults();
        // A stopped follower 1 m behind a stopped leader, within the margin m = 1.5 m.
        constexpr auto gap = 1.0f;
        auto counts = guard_counts<gipps::guard_kind>{};
        const auto v_safe = gipps::safe_speed<plain>(gap, 0.0f, 0.0f, p, counts);
        c.note(std::format("the safe speed is {} m/s", v_safe));
        c.expect(v_safe < 0.0f, "the safe speed is negative");
        auto step_counts = guard_counts<gipps::guard_kind>{};
        const auto next = gipps::advance<plain>({0.0f, 0.0f}, gap, 0.0f, p, step_counts);
        c.expect(next.v == 0.0f && next.x == 0.0f, "the next speed is zero and the follower does not move");
        c.expect(step_counts[gipps::guard_kind::speed_floor] == 1, "one activation of the floor");
        c.expect(step_counts[gipps::guard_kind::safe_root] == 0 && step_counts[gipps::guard_kind::negative_speed] == 0,
                 "no other guard fired");
        const auto leader = constant_speed_leader{.x0 = leader_start_for_gap(gap), .v = 0.0f};
        const auto run = replay_self_stepping<gipps>(leader, follower_state{0.0f, 0.0f}, 31, test_frame_interval, p);
        if (c.expect(run.has_value(), "the replay runs")) {
            const auto steps = static_cast<std::size_t>(3.0f / p.tau) + 1;
            c.expect(run->guards[gipps::guard_kind::speed_floor] == steps,
                     std::format("the replay counts the floor at each of its {} steps: {}", steps,
                                 run->guards[gipps::guard_kind::speed_floor]));
            c.expect(run->frames.v_sim.back() == 0.0f, "the follower stays stopped");
        }
    }
};

struct test_gipps_uniform_flow {
    static constexpr std::string_view name = "Gipps: uniform flow against Wilson's (3.7), and settling behind a leader";

    static auto run(checker& c) -> void
    {
        const auto p = detail::gipps_defaults();
        for (const auto v : {2.0f, 5.0f, 10.0f, 15.0f, 19.0f}) {
            const auto gap = detail::wilson_uniform_gap(v, p);
            c.expect_near(gipps::equilibrium_gap(v, p), gap, 1e-4 * gap, std::format("equilibrium gap at {}", v));
            auto counts = guard_counts<gipps::guard_kind>{};
            const auto next = gipps::advance<plain>({0.0f, v}, static_cast<float>(gap), v, p, counts);
            c.expect_near(next.v, v, 1e-3, std::format("uniform flow is a fixed point at {}", v));
            const auto start = leader_start_for_gap(static_cast<float>(gap) + 3.0f);
            const auto leader = constant_speed_leader{.x0 = start, .v = v};
            const auto run = replay_self_stepping<gipps>(leader, follower_state{0.0f, v}, 3000, test_frame_interval, p);
            if (c.expect(run.has_value(), "the replay runs")) {
                c.expect_near(run->frames.s_sim.back(), gap, 0.02, std::format("settles at the gap of {} m/s", v));
                c.expect_near(run->frames.v_sim.back(), v, 0.01, std::format("settles at {} m/s", v));
            }
        }
    }
};

struct test_gipps_minimum_is_continuous {
    static constexpr std::string_view name = "Gipps: the minimum is continuous where the two speeds are equal";

    static auto run(checker& c) -> void
    {
        const auto p = detail::gipps_defaults();
        for (const auto v : {5.0f, 10.0f, 16.0f}) {
            const auto u = v;
            auto counts = guard_counts<gipps::guard_kind>{};
            const double v_free = gipps::free_speed<plain>(v, p, counts);
            const double b = p.b;
            const double bt = b * p.tau;
            // The gap at which the safe speed of equation 8 equals the free speed.
            const double crossing
                = p.m + 0.5 * (v * p.tau + u * u / p.b_hat + (bt * bt - (v_free - bt) * (v_free - bt)) / b);
            auto jump = [&](const double eps) {
                const auto below = gipps::next_speed<plain>(static_cast<float>(crossing - eps), v, u, p, counts);
                const auto above = gipps::next_speed<plain>(static_cast<float>(crossing + eps), v, u, p, counts);
                c.expect(below < static_cast<float>(v_free), "below the crossing the safe speed binds");
                c.expect(above == static_cast<float>(v_free), "above the crossing the free speed binds");
                return static_cast<double>(above - below);
            };
            const auto wide = jump(1e-1);
            const auto narrow = jump(1e-2);
            // The safe speed's slope in the gap is below 1 / tau, so no jump means a step below 0.2 / tau at 0.1.
            c.expect(wide < 0.2 / p.tau && narrow < wide / 5.0,
                     std::format("at {} m/s the step across the crossing shrinks: {} then {}", v, wide, narrow));
        }
    }
};

namespace detail {

// The corner of the box given by the bits of i, bit j choosing the upper bound of parameter j.
[[nodiscard]] inline auto gipps_corner(const std::size_t i) -> gipps_params<float>
{
    constexpr auto& bounds = parameter_bounds<gipps_params>;
    auto values = std::array<float, bounds.size()>{};
    for (std::size_t j = 0; j < values.size(); ++j) {
        values[j] = ((i >> j) & 1u) != 0 ? bounds[j].upper : bounds[j].lower;
    }
    return make_parameters<gipps_params, float>(values);
}

// Whether the uniform-flow gap of Wilson's (3.7) increases with the speed over [0, V], sampled finely, so that the
// speed-headway function is single-valued: the property that Wilson's condition stands for, checked without it.
[[nodiscard]] inline auto uniform_flow_single_valued(const gipps_params<float>& p) -> bool
{
    constexpr auto samples = 2000;
    auto previous = wilson_uniform_gap(0.0, p);
    for (auto i = 1; i <= samples; ++i) {
        const auto gap = wilson_uniform_gap(p.V * static_cast<double>(i) / samples, p);
        if (gap <= previous) {
            return false;
        }
        previous = gap;
    }
    return true;
}

} // namespace detail

struct test_gipps_condition_at_corners {
    static constexpr std::string_view name = "Gipps: Wilson's (3.13) and (3.14) at the 64 corners of the box";

    static auto run(checker& c) -> void
    {
        auto admissible_corners = std::size_t{0};
        for (std::size_t i = 0; i < 64; ++i) {
            const auto p = detail::gipps_corner(i);
            const auto admissible = gipps::admissible(p);
            admissible_corners += admissible ? 1 : 0;
            c.expect(admissible == detail::uniform_flow_single_valued(p),
                     std::format("corner {}: the condition agrees with a single-valued uniform flow", i));
        }
        c.note(std::format("{} of 64 corners meet the condition", admissible_corners));
        c.expect(admissible_corners > 0 && admissible_corners < 64, "the box is cut by the condition");
        c.expect(gipps::admissible(detail::gipps_defaults()), "the defaults meet the condition");
        check_bound_on_V(c);
    }

    // The defaults' largest V, from the code's own excess, which is affine in V; and the condition's equality.
    static auto check_bound_on_V(checker& c) -> void
    {
        auto at = detail::gipps_defaults();
        at.V = 0.0f;
        const double excess_at_0 = gipps::violation(at);
        at.V = 1.0f;
        const double slope = gipps::violation(at) - excess_at_0;
        const auto V_max = -excess_at_0 / slope;
        c.note(std::format("the defaults' largest V by the code's condition is {:.2f} m/s", V_max));
        c.expect_near(V_max, 54.4, 0.05, "the 54 m/s of the design");
        // b = -8, b_hat = -4, V = 12 and tau = 1 meet the condition with equality, exactly in float.
        auto edge = gipps_params<float>{.a = 1.7f, .b = -8.0f, .m = 1.5f, .V = 12.0f, .b_hat = -4.0f, .tau = 1.0f};
        c.expect(gipps::violation(edge) == 0.0f, "the edge vector has no excess");
        c.expect(gipps::admissible(edge), "equality is admitted, as Wilson's (3.13) excludes only a strict excess");
        edge.V = std::nextafter(12.0f, 13.0f);
        c.expect(!gipps::admissible(edge), "one unit in the last place beyond it is not");
    }
};

namespace detail {

// Whether a vector lies in the box and meets Wilson's condition, computed in double from the bounds and the
// paper's inequality, without the library's predicate. A margin of 1e-5 allows for the rounding of float.
[[nodiscard]] inline auto in_space_independently(const gipps_params<float>& p) -> bool
{
    const auto values = std::array<double, 6>{p.a, p.b, p.m, p.V, p.b_hat, p.tau};
    auto in_box = true;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& b = parameter_bounds<gipps_params>[i];
        in_box = in_box && values[i] >= b.lower && values[i] <= b.upper;
    }
    const double B = -static_cast<double>(p.b);
    const double B_hat = -static_cast<double>(p.b_hat);
    const double wilson_bound = 1.5 * static_cast<double>(p.tau) / (1.0 / B_hat - 1.0 / B);
    const auto meets = (B_hat >= B) || static_cast<double>(p.V) <= wilson_bound * (1.0 + 1e-5);
    return in_box && meets;
}

// A source that repeats one vector's draws: a in the middle, b = -8, m in the middle, V = 40, b_hat = -1 and
// tau = 0.3, the worst corner for the condition, approached from inside the box.
struct worst_corner_draws {
    std::size_t i = 0;

    auto operator()() noexcept -> float
    {
        constexpr auto cycle = std::array{0.5f, 0.0f, 0.5f, 0.999f, 0.999f, 0.0f};
        // In place: the position in the cycle.
        const auto u = cycle[i % cycle.size()];
        ++i;
        return u;
    }
};

} // namespace detail

struct test_gipps_draw_penalty_refusal {
    static constexpr std::string_view name = "Gipps: rejection draw, penalty and refusal share one predicate";

    static auto run(checker& c) -> void
    {
        auto uniform = uniform_draws{};
        auto rejected = std::size_t{0};
        for (std::size_t i = 0; i < 2000; ++i) {
            rejected += gipps::admissible(draw_in_box<gipps>(uniform)) ? 0 : 1;
        }
        c.note(std::format("{} of 2000 vectors drawn from the box are outside the condition", rejected));
        c.expect(rejected > 0, "some of the box is outside the condition");
        for (std::size_t i = 0; i < 500; ++i) {
            const auto drawn = draw_admissible<gipps>(uniform, 1000);
            if (c.expect(drawn.has_value(), "a vector is drawn")) {
                c.expect(detail::in_space_independently(*drawn), "every drawn vector is in the box and the condition");
                c.expect(admissibility_penalty<gipps>(*drawn, 1e3f) == 0.0f, "no penalty inside");
            }
        }
        auto worst = detail::worst_corner_draws{};
        c.expect(!draw_admissible<gipps>(worst, 10).has_value(), "the draw fails when no draw is admissible");
        c.expect(!draw_admissible<gipps>(uniform, 0).has_value(), "the draw fails with no draws allowed");
        check_penalty_and_refusal(c);
    }

    static auto check_penalty_and_refusal(checker& c) -> void
    {
        // The corner with b = -8, b_hat = -1, V = 40 and tau = 0.3, the worst for the condition.
        const auto bad = detail::gipps_corner(0b011001);
        c.expect(!gipps::admissible(bad) && admissibility_penalty<gipps>(bad, 1e3f) > 1e3f, "a penalty outside");
        auto out_of_box = detail::gipps_defaults();
        out_of_box.tau = 2.0f;
        c.expect(gipps::violation(out_of_box) < 0.0f && !gipps::admissible(out_of_box),
                 "a vector within the condition but outside the box is not admissible");
        c.expect(admissibility_penalty<gipps>(out_of_box, 1e3f) == 1e3f, "and its penalty is the weight");
        auto not_a_number = detail::gipps_defaults();
        not_a_number.V = std::numeric_limits<float>::quiet_NaN();
        c.expect(admissibility_penalty<gipps>(not_a_number, 1e3f) == 1e3f, "a vector with NaN gets the weight");
        const auto leader = constant_speed_leader{30.0f, 10.0f};
        const auto start = follower_state{0.0f, 10.0f};
        c.expect(!replay_self_stepping<gipps>(leader, start, 100, test_frame_interval, bad),
                 "the replay refuses a vector outside the condition");
        const auto boxed = replay_self_stepping<gipps>(leader, start, 100, test_frame_interval, out_of_box);
        c.expect(!boxed && boxed.error().find("tau") != std::string::npos, "the replay refuses tau outside its bounds");
        auto zero_step = detail::gipps_defaults();
        zero_step.tau = 0.0f;
        c.expect(!replay_self_stepping<gipps>(leader, start, 100, test_frame_interval, zero_step),
                 "the replay refuses a step of zero");
    }
};

struct test_gipps_recorded_leader {
    static constexpr std::string_view name = "Gipps: the replay behind recorded frames, and its frames at steps' ends";

    static auto run(checker& c) -> void
    {
        auto p = detail::gipps_defaults();
        p.tau = 0.5f;
        const auto leader = oscillating_leader{.x0 = leader_start_for_gap(20.0f), .v_mean = 12.0f, .amplitude = 3.0f,
                                               .omega = 0.2f};
        const auto episode = synthetic_episode(leader, 600, 12.0f);
        const auto recorded = replay_self_stepping<gipps>(episode, p);
        const auto direct =
            replay_self_stepping<gipps>(leader, follower_state{0.0f, 12.0f}, 600, test_frame_interval, p);
        if (!c.expect(recorded.has_value() && direct.has_value(), "both replays run")) {
            return;
        }
        auto worst = 0.0f;
        for (std::size_t f = 0; f < 600; ++f) {
            worst = nan_max(worst, std::abs(recorded->frames.s_sim[f] - direct->frames.s_sim[f]));
        }
        c.note(std::format("largest difference of the gaps, recorded against direct leader: {} m", worst));
        c.expect(worst < 0.05f, "the leader interpolated between frames gives nearly the same replay");
        auto state = follower_state{0.0f, 12.0f};
        auto counts = guard_counts<gipps::guard_kind>{};
        for (std::size_t n = 0; n < 20; ++n) {
            const auto lead = leader.at(static_cast<float>(n) * p.tau);
            state = gipps::advance<plain>(state, lead.x - state.x - leader.length(), lead.v, p, counts);
            const auto f = 5 * (n + 1);
            c.expect_near(direct->frames.x_sim[f], state.x, 1e-3, std::format("position at the end of step {}", n));
            c.expect_near(direct->frames.v_sim[f], state.v, 1e-3, std::format("speed at the end of step {}", n));
        }
        c.expect(!replay_self_stepping<gipps>(synthetic_episode(leader, 1, 12.0f), p).has_value(),
                 "an episode of one frame is refused");
    }
};

namespace detail {

// A leader at constant speed whose position is not a number after 1 s.
struct leader_lost_after_one_second {
    [[nodiscard]] auto at(const float t) const noexcept -> leader_point
    {
        const auto x = (t > 1.0f) ? std::numeric_limits<float>::quiet_NaN() : 30.0f + 10.0f * t;
        return {x, 10.0f};
    }

    [[nodiscard]] auto length() const noexcept -> float
    {
        return test_leader_length;
    }
};

} // namespace detail

struct test_gipps_non_finite_leader {
    static constexpr std::string_view name = "Gipps: a gap that is not a number is counted, not driven through";

    static auto run(checker& c) -> void
    {
        const auto p = detail::gipps_defaults();
        const auto run = replay_self_stepping<gipps>(detail::leader_lost_after_one_second{}, {0.0f, 10.0f}, 50,
                                                     test_frame_interval, p);
        if (c.expect(run.has_value(), "the replay runs")) {
            c.note(std::format("{} steps not finite; the last speed is {}", run->steps.non_finite,
                               run->frames.v_sim.back()));
            c.expect(run->steps.non_finite > 0, "the steps that are not finite are counted");
            c.expect(std::isnan(run->frames.v_sim.back()), "the speed is carried as not a number, not as free driving");
            c.expect(std::isfinite(run->frames.v_sim[5]), "the speed before the leader is lost is finite");
        }
    }
};

} // namespace car_following::testing
