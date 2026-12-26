// Gipps' model (Gipps 1981, "A behavioural car-following model for computer simulation", Transportation Research
// Part B 15, pages 105 to 111), run by Gipps' own scheme.
//
// The speed one reaction time tau ahead is the smaller of two speeds (equation 9): the speed the free acceleration
// reaches (equation 2),
//     v + 2.5 a tau (1 - v / V) sqrt(0.025 + v / V),
// and the highest speed from which the follower could still stop safely if the leader braked as hard as the follower
// expects (equation 8, with Gipps' safety margin theta set to tau / 2),
//     b tau + sqrt(b^2 tau^2 - b [2 (gap - m) - v tau - v_leader^2 / b_hat]),
// where a is the maximum acceleration the driver wishes to undertake, b < 0 the most severe braking it wishes to
// undertake, V the desired speed, and b_hat < 0 the follower's estimate of the leader's most severe braking. Wilson
// (2001, "An analysis of Gipps's car-following model of highway traffic", IMA Journal of Applied Mathematics 66,
// equation 2.1, page 512) writes the same with positive braking rates B = -b and B_hat = -b_hat.
//
// The model steps once per reaction time: from the state at the start of a step to the speed at its end, with the
// position moved by the trapezoidal rule, x + (tau / 2)(v + v_next), which Wilson uses (equations 2.8 and 2.9, page
// 513) as one suitable integration scheme and which agrees with Gipps' equation 4. tau is part of the model, not a step
// to be refined, so the model is of the kind that advances its own state (replay_self_stepping.hpp).
//
// In uniform flow at speed v (Wilson, equation 3.7, page 515),
//     gap - m = 1.5 tau v + (v^2 / 2)(1 / b_hat - 1 / b).
// The uniform flow's speed is a single-valued function of the gap for speeds below V provided that
// V (1 / b - 1 / b_hat) <= 1.5 tau (Wilson, equations 3.13 and 3.14, pages 516 to 518; 3.13 excludes only a strict
// excess, so equality is admitted), which holds whenever |b_hat| >= |b| and otherwise bounds V. Two speeds have an
// interval of gaps: at v = V any larger gap is also an equilibrium, and, with the floor at zero below, at v = 0 every
// gap up to m is one. No box of independent bounds meets the condition everywhere, so the parameter space is the box
// of bounds intersected with the condition. `admissible` holds exactly there; it is the one predicate by which vectors
// are drawn, penalized and refused (parameter_space.hpp), and `violation` is the condition's excess.
//
// Four choices are this code's, not the paper's.
// - The gap is net of the leader's length, so Gipps' x_leader - s_leader - x is gap - m, with m the margin of the
//   leader's effective size over its length. m is the parameter, in place of s_leader.
// - A negative argument of the safe speed's root is taken as zero, guard `safe_root`.
// - The next speed is floored at zero, guard `speed_floor`, as every model's speed is in the library. The safe speed
//   is negative where the gap is short enough, for example below m behind a stopped leader.
// - A negative speed is taken as zero inside the free speed's root, guard `negative_speed`, which would otherwise give
//   a value that is not a number for v < -0.025 V. With the floor above, it fires only for a starting speed below
//   zero.
// The three guards go through the comparison policy and are counted. A value that is not a number passes through
// every guard and through the minimum unchanged, so that the replay counts it instead of turning it into a speed.
//
// The defaults follow the paper's trial simulation (page 107). Two are means of its distributions: a = 1.7 m/s^2 and
// V = 20 m/s. b = -2a and b_hat = min(-3, (b - 3) / 2) are its rules, applied to those means, and tau = 2/3 s is its
// constant. The margin m = 1.5 m is this code's split of the mean effective size, s = 6.5 m, assuming a leader of about
// 5 m. The bounds are wide boxes around the defaults.
#pragma once

#include "../counted_replay.hpp"
#include "../guard.hpp"
#include "../model.hpp"
#include "../parameter_space.hpp"
#include "../replay_self_stepping.hpp"

#include <cmath>
#include <cstdint>

namespace car_following {

// The value type is T, so that the desired speed can keep its name, V, as in the paper.
template <class T>
struct gipps_params {
    [[=bound{0.5f, 4.0f}, =initial{1.7f}]] T a;
    [[=bound{-8.0f, -1.0f}, =initial{-3.4f}]] T b;
    [[=bound{0.0f, 4.0f}, =initial{1.5f}]] T m;
    [[=bound{10.0f, 40.0f}, =initial{20.0f}]] T V;
    [[=bound{-8.0f, -1.0f}, =initial{-3.2f}]] T b_hat;
    [[=bound{0.3f, 1.5f}, =initial{0.6666667f}]] T tau;
};

struct gipps {
    template <class T>
    using params = gipps_params<T>;
    static constexpr std::string_view name = "Gipps";

    enum class guard_kind : std::uint8_t { negative_speed, safe_root, speed_floor };

    using state = follower_state;

    [[nodiscard]] static constexpr auto step_length(const params<float>& p) noexcept -> float
    {
        return p.tau;
    }

    // The excess of a vector over Wilson's condition, V (1 / b - 1 / b_hat) - 1.5 tau; zero or negative where the
    // condition holds.
    [[nodiscard]] static constexpr auto violation(const params<float>& p) noexcept -> float
    {
        return p.V * (1.0f / p.b - 1.0f / p.b_hat) - 1.5f * p.tau;
    }

    // Whether the vector lies in the parameter space: within the box and within Wilson's condition for a single-valued
    // uniform flow, equations 3.13 and 3.14.
    template <comparison_policy C = plain>
    [[nodiscard]] static constexpr auto admissible(const params<float>& p) noexcept -> bool
    {
        return within_bounds<gipps_params, C>(p) && C::le(violation(p), 0.0f);
    }

    // The speed the free acceleration reaches one reaction time ahead, equation 2.
    template <comparison_policy C>
    [[nodiscard]] static auto free_speed(const float speed, const params<float>& p,
                                         guard_counts<guard_kind>& counts) noexcept -> float
    {
        const auto r = speed / p.V;
        const auto r_root = floor_guard<C>(speed, 0.0f, guard_kind::negative_speed, counts) / p.V;
        return speed + 2.5f * p.a * p.tau * (1.0f - r) * std::sqrt(0.025f + r_root);
    }

    // The highest safe speed one reaction time ahead, equation 8.
    template <comparison_policy C>
    [[nodiscard]] static auto safe_speed(const float gap, const float speed, const float v_leader,
                                         const params<float>& p, guard_counts<guard_kind>& counts) noexcept -> float
    {
        const auto bt = p.b * p.tau;
        const auto inner = bt * bt - p.b * (2.0f * (gap - p.m) - speed * p.tau - v_leader * v_leader / p.b_hat);
        return bt + std::sqrt(floor_guard<C>(inner, 0.0f, guard_kind::safe_root, counts));
    }

    // The speed one reaction time ahead, equation 9, floored at zero.
    template <comparison_policy C>
    [[nodiscard]] static auto next_speed(const float gap, const float speed, const float v_leader,
                                         const params<float>& p, guard_counts<guard_kind>& counts) noexcept -> float
    {
        const auto v_free = free_speed<C>(speed, p, counts);
        const auto v_safe = safe_speed<C>(gap, speed, v_leader, p, counts);
        // The free speed is taken only where it is the smaller, so that a safe speed that is not a number is kept.
        const auto v_next = C::lt(v_free, v_safe) ? v_free : v_safe;
        return floor_guard<C>(v_next, 0.0f, guard_kind::speed_floor, counts);
    }

    // One step of tau: the speed by equation 9 and the position by the trapezoidal rule, Wilson's map (2.11).
    template <comparison_policy C>
    [[nodiscard]] static auto advance(const state& st, const float gap, const float v_leader, const params<float>& p,
                                      guard_counts<guard_kind>& counts) noexcept -> state
    {
        const auto v_next = next_speed<C>(gap, st.v, v_leader, p, counts);
        return {advance_position(st.x, st.v + v_next, 0.5f * p.tau), v_next};
    }

    // The gap in uniform flow at speed v below V, Wilson's equation 3.7.
    [[nodiscard]] static constexpr auto equilibrium_gap(const float v, const params<float>& p) noexcept -> float
    {
        return p.m + 1.5f * p.tau * v + 0.5f * v * v * (1.0f / p.b_hat - 1.0f / p.b);
    }
};

static_assert(self_stepping_model<gipps>);
static_assert(constrained_model<gipps>);
static_assert(!stateless_model<gipps> && !stateful_model<gipps>);
static_assert(parameter_count<gipps::params> == 6);
static_assert(gipps::admissible(make_parameters<gipps_params, float>(parameter_defaults<gipps_params>)));

} // namespace car_following
