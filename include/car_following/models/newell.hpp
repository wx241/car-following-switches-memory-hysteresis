// Newell's simplified car-following model (Newell 2002, "A simplified car-following theory: a lower order model",
// Transportation Research Part B 36, pages 195 to 205).
//
// The follower's trajectory is the leader's, shifted by a time tau and a distance d (equation 1, page 197):
//     x(t + tau) = x_leader(t) - d.
// Newell restricts the model to speeds below the follower's desired speed V, and states that behind a leader faster
// than V the follower travels at V and the two vehicles separate (page 196, the dashed line of his Figure 2; pages 198
// and 199). This code writes that statement as the smaller of Newell's position and the position reached by moving at
// V from the last step of length h,
//     x(t + tau) = min(x_leader(t) - d, x(t + tau - h) + V h),
// a formalisation that is this code's own. The position never moves backward: a position below the last one is
// raised to it, so that the speed is never negative. Both constraints apply to a step from the model's own last
// position; at the first frame the model sets, the follower is put at equation 1 alone (`start_position`; see
// replay_position_setting.hpp).
//
// Positions are front positions, so d is the leader's length plus the gap at rest. The replays pass the gap net of the
// leader's length, so the parameter is the gap at rest, d - L_leader, in the same way as Gipps' margin.
//
// The model sets the follower's position and not its acceleration, so it is of the kind that sets its own position
// (replay_position_setting.hpp). Its guard enumeration counts steps of two kinds. `desired_speed` counts the steps at
// which V binds: behind a leader faster than V, and also in a catch-up, where reaching Newell's position within the
// step would need a speed above V, for example after a leader that jumped ahead by a change of leader. It is the
// model's rule and not a guard, counted so that those steps are known. `position_floor` counts the steps at which the
// position would have moved backward, which after the start happens only where the recorded leader's position moves
// backward, as at a change of leader to a vehicle behind the last. Both go through the comparison policy. A position
// that is not a number passes through both unchanged.
//
// In equilibrium at a constant speed v (Newell's s = d + v tau, pages 196 and 198), the gap is the gap at rest plus
// v tau, single-valued for 0 < v < V. At v = V any larger gap is also an equilibrium, so the spacing is
// interval-valued there, and behind a leader faster than V the gap grows without bound. At v = 0 the floor makes the
// spacing interval-valued too: behind a stopped leader, equation 1 puts a stopped follower at the gap at rest, and a
// follower that stands closer, as after a stopped vehicle has cut in ahead of it, is held there by the floor, so every
// gap up to the gap at rest is an equilibrium at rest.
//
// Newell names no values. The three defaults, tau = 1 s, a gap at rest of 2 m and V = 30 m/s, are this code's first
// choices, and so are the bounds.
#pragma once

#include "../compare.hpp"
#include "../guard.hpp"
#include "../model.hpp"
#include "../reflect.hpp"
#include "../replay_position_setting.hpp"

#include <cstdint>
#include <string_view>

namespace car_following {

// The value type is T, so that the desired speed can keep its name, V, as in the paper.
template <class T>
struct newell_params {
    // First choice; Newell names no value. The time shift of equation 1, in s.
    [[=bound{0.0f, 3.0f}, =initial{1.0f}, =delay{}]] T tau;
    // First choice; Newell names no value. The gap at rest, d less the leader's length, in m.
    [[=bound{0.0f, 10.0f}, =initial{2.0f}]] T gap_at_rest;
    // First choice; Newell names no value. The desired speed, in m/s.
    [[=bound{10.0f, 45.0f}, =initial{30.0f}]] T V;
};

struct newell {
    template <class T>
    using params = newell_params<T>;
    static constexpr std::string_view name = "Newell";

    enum class guard_kind : std::uint8_t { desired_speed, position_floor };

    // Equation 1 alone: the leader's front position tau back less d.
    [[nodiscard]] static constexpr auto start_position(const car_following::position x_leader_past,
                                                       const float L_leader, const params<float>& p) noexcept
        -> car_following::position
    {
        return x_leader_past - to_position(L_leader) - to_position(p.gap_at_rest);
    }

    // The position after a step of length h, from the last position and the leader's position tau back: equation 1,
    // capped by the desired speed and floored at the last position.
    template <comparison_policy C>
    [[nodiscard]] static auto position(const car_following::position x_last,
                                       const car_following::position x_leader_past, const float L_leader,
                                       const params<float>& p, const float h,
                                       guard_counts<guard_kind>& counts) noexcept -> car_following::position
    {
        const auto shifted = start_position(x_leader_past, L_leader, p);
        const auto at_desired_speed = advance_position(x_last, p.V, h);
        if (C::lt(at_desired_speed, shifted)) {
            // The counts are the replay's tally, carried through its loop.
            counts.add(guard_kind::desired_speed);
            return at_desired_speed;
        }
        return floor_guard<C>(shifted, x_last, guard_kind::position_floor, counts);
    }

    // The gap in equilibrium at speed v, 0 <= v < V: Newell's s = d + v tau, net of the leader's length. At v = 0 it
    // is the gap at rest, the largest of the interval of gaps at rest.
    [[nodiscard]] static constexpr auto equilibrium_gap(const float v, const params<float>& p) noexcept -> float
        pre(v >= 0.0f && v < p.V)
    {
        return p.gap_at_rest + v * p.tau;
    }
};

static_assert(position_setting_model<newell>);
static_assert(!stateless_model<newell> && !stateful_model<newell>);
static_assert(parameter_count<newell::params> == 3);
static_assert(delay_parameter_index<newell::params> == 0);

} // namespace car_following
