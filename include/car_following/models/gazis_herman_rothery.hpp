// The model of Gazis, Herman and Rothery (1961, "Nonlinear follow-the-leader models of traffic flow", Operations
// Research 9, pages 545 to 567), the General Motors family, as Gazis (2002, Traffic Theory, equation 63, page 36)
// gives it:
//     a(t + T) = lambda v_follower(t + T)^m (v_leader(t) - v_follower(t)) / (x_leader(t) - x_follower(t))^l.
// Gazis prints the follower's speed in the numerator without a time; it is taken at t + T, as Helbing and Tilch (1998,
// "Generalized force model of traffic dynamics", arXiv cond-mat/9806243, equation 5, page 2) state it. The spacing is
// front to front, so it is the gap plus the leader's length, which the state keeps from the episode. With m = 0 and
// l = 0 it is the linear model, Gazis' equation 33 (page 21).
//
// The stimulus, the gap and the leader's speed less the follower's, is read T back from a `delay_buffer`, interpolated
// linearly between integration steps; T is the parameter annotated as the delay. The follower's speed in the
// numerator is the current one.
//
// The acceleration is zero whenever the speeds are equal, at any spacing, so the equilibrium spacing is
// interval-valued. With T = 0 the model has a first integral, this code's derivation by separating the variables in
// dv / v^m = lambda ds / s^l, of which Gazis' equations 58 to 62 (pages 34 and 35) give three cases, m = 0 with l = 0,
// m = 0 with l = 1, and m = 1 with l = 2:
//     v^(1 - m) / (1 - m) - lambda s^(1 - l) / (1 - l),
// with a logarithm in place of a term whose exponent is 1, so the spacing at which the follower ends behind a leader
// at constant speed is fixed by its start, where it ends at all: for m = 1 and l = 2, ln v + lambda / s is constant,
// and a slow, far follower with ln v0 + lambda / s0 < ln v_leader never reaches the leader's speed. For m = 0 and
// l = 0, v - lambda s is constant, and with s front to front a fast follower with
// v0 - lambda (s0 - L_leader) > v_leader, that is v0 - lambda gap0 > v_leader, collides. With m > 0 zero speed
// is absorbing: a stopped follower never restarts, and the replay counts the steps that begin at zero speed.
//
// Guards, both through the comparison policy and counted: the spacing is floored at `spacing_floor` before the power
// l, and the follower's speed at zero before the power m. A value that is not a number passes through both unchanged.
//
// The exponents' defaults are those Gazis reports for the Lincoln Tunnel, m = 1 and l = 2. Lambda's default, the
// delay's and every bound are this code's own choices, and the bounds are wide.
#pragma once

#include "../counted_replay.hpp"
#include "../delay_buffer.hpp"
#include "../episode.hpp"
#include "../guard.hpp"
#include "../model.hpp"
#include "../replay_delayed.hpp"

#include <cmath>
#include <cstdint>

namespace car_following {

// The value type is V, so that the delay can keep its name, T, as in Gazis.
template <class V>
struct gazis_herman_rothery_params {
    // The default and the bounds are this code's own choices. Its unit is m^(l - m) s^(m - 1).
    [[=bound{0.0f, 100.0f}, =initial{20.0f}]] V lambda;
    // The bounds are this code's own choices.
    [[=bound{0.0f, 2.0f}, =initial{1.0f}]] V m;
    [[=bound{0.0f, 4.0f}, =initial{2.0f}]] V l;
    // The default and the bounds are this code's own choices.
    [[=bound{0.0f, 2.0f}, =initial{1.0f}, =delay{}]] V T;
};

struct gazis_herman_rothery {
    template <class V>
    using params = gazis_herman_rothery_params<V>;
    static constexpr std::string_view name = "GHR";

    // The smallest spacing, front to front, raised to the power l.
    static constexpr float spacing_floor = 0.1f;

    enum class guard_kind : std::uint8_t { negative_speed, spacing_floor };

    // The stimulus at one integration step: the gap and the leader's speed less the follower's.
    struct stimulus {
        float gap;
        float relative_speed;
    };

    struct state {
        delay_buffer<stimulus, delay_capacity<gazis_herman_rothery_params>> history;
        float L_leader;
    };

    [[nodiscard]] static auto initial_state(const Episode& episode, const float /*a0*/) noexcept -> state
    {
        return state{.history = {}, .L_leader = episode.header.L_leader};
    }

    // Whether zero speed is absorbing, m > 0.
    template <comparison_policy C>
    [[nodiscard]] static auto zero_speed_absorbs(const params<float>& p) noexcept -> bool
    {
        return C::gt(p.m, 0.0f);
    }

    // The acceleration now, from the stimulus T back. dv is the follower's speed less the leader's. The current
    // stimulus is pushed first, so that T = 0 reads it.
    template <comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, state& st,
                                   const params<float>& p, const float step_dt,
                                   guard_counts<guard_kind>& counts) noexcept -> float
    {
        // In place: the history is the model's state, carried from step to step.
        st.history.push({gap, -dv});
        const auto past = st.history.at(p.T / step_dt);
        const auto s = floor_guard<C>(past.gap + st.L_leader, spacing_floor, guard_kind::spacing_floor, counts);
        const auto v = floor_guard<C>(speed, 0.0f, guard_kind::negative_speed, counts);
        return p.lambda * std::pow(v, p.m) * past.relative_speed / std::pow(s, p.l);
    }
};

static_assert(delayed_model<gazis_herman_rothery>);
static_assert(!stateful_model<gazis_herman_rothery>);
static_assert(delay_parameter_index<gazis_herman_rothery::params> == 3);

} // namespace car_following
