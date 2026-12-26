// Ni's longitudinal control model (Ni, Leonard, Jia and Wang 2016, "Vehicle longitudinal control and traffic stream
// modeling", Transportation Science 50, pages 1016 to 1031), which the paper calls LCM. The acceleration a reaction
// time tau later is (equations 2 and 3, page 1017)
//     a(t + tau) = A [1 - v(t) / V - exp(1 - s(t) / s_star(t))],
//     s_star(t) = v(t)^2 / (2 b) - v_leader(t)^2 / (2 B) + v(t) tau + l,   s_star >= l,
// with A the largest acceleration from rest, V the desired speed, b > 0 the deceleration the driver believes it can
// apply in an emergency, B > 0 the driver's estimate of the leader's emergency deceleration, and l the leader's
// effective length, its length plus buffers. The spacing s is front to front (their Figure 1), so s = gap + L_leader,
// and l = L_leader + m with the margin m as the parameter, as for Gipps' model; the state keeps the leader's length
// from the episode.
//
// The stimulus, the gap, the follower's speed and the leader's speed, is read tau back from a `delay_buffer`,
// interpolated linearly between integration steps; tau is the parameter annotated as the delay. The paper's own
// simulation steps once per tau = 1 s (section 5.3, page 1028); this code integrates the delay equation at the replay's
// step instead.
//
// The floor s_star >= l of equation 3 is a guard, `desired_spacing_floor`, through the comparison policy and counted.
// It is active out of equilibrium at the defaults too, for example for a follower at rest behind a moving leader. A
// value that is not a number passes through it unchanged.
//
// In equilibrium (a = 0, equal speeds; equation 7, page 1018, from equations 5 and 6)
//     s = s_star(v) (1 - ln(1 - v / V)),   s_star(v) = gamma v^2 + v tau + l,   gamma = (1 / b - 1 / B) / 2
// (equation 4). Equation 6 has no floor; this code applies the floor of equation 3 in equilibrium too, as
// max(l, gamma v^2 + v tau + l). It is single-valued for 0 < v < V. Behind a leader faster than V the gap grows
// without bound. With b > B, gamma is negative, the driver Ni and colleagues call aggressive, and s_star reaches its
// floor where v > tau / -gamma, 36 m/s at the defaults, beyond V; inside the box the floor can bind below V, where the
// equilibrium's s_star is flat at l.
//
// At rest the equilibrium is interval-valued. Equation 7 gives s = l at v = 0, but the replay's floor of the speed at
// zero holds a stopped follower behind a stopped leader at any shorter spacing, where equation 2 gives
// A [1 - exp(1 - s / l)] < 0, so every spacing up to l is an equilibrium at rest.
//
// The model has no guard on the speed: the replay floors the speed at zero, as for every model, and counts it.
//
// The effective length l = L_leader + m must be positive, or s / s_star is 0 / 0 or changes sign. `check_run` refuses
// an episode and vector for which it is zero or less, which with m >= 0 happens only where the episode's leader length
// is zero or less. This code chose a refusal over a floor of l, so that such an episode is reported, not replayed.
//
// The defaults are the deterministic simulation's values (section 5.3, page 1028): V = 30 m/s, A = 4 m/s^2,
// B = 6 m/s^2, b = 9 m/s^2 and tau = 1 s, with l = 7.5 m, which this code splits into a leader of 5 m and a margin
// m = 2.5 m, an assumption of its own. The bounds are wide.
#pragma once

#include "../compare.hpp"
#include "../counted_replay.hpp"
#include "../delay_buffer.hpp"
#include "../episode.hpp"
#include "../guard.hpp"
#include "../model.hpp"
#include "../reflect.hpp"
#include "../replay_delayed.hpp"

#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>

namespace car_following {

// The value type is T, so that the desired speed and the decelerations can keep their names, V, b and B.
template <class T>
struct ni_params {
    // The largest acceleration from rest, in m/s^2.
    [[=bound{0.5f, 6.0f}, =initial{4.0f}]] T A;
    // The desired speed, in m/s.
    [[=bound{10.0f, 45.0f}, =initial{30.0f}]] T V;
    // The deceleration the driver believes it can apply in an emergency, in m/s^2.
    [[=bound{1.0f, 12.0f}, =initial{9.0f}]] T b;
    // The driver's estimate of the leader's emergency deceleration, in m/s^2.
    [[=bound{1.0f, 12.0f}, =initial{6.0f}]] T B;
    // The perception-reaction time, in s.
    [[=bound{0.0f, 2.0f}, =initial{1.0f}, =delay{}]] T tau;
    // The leader's effective length less its length, in m; this code's split of Ni and colleagues' l.
    [[=bound{0.0f, 5.0f}, =initial{2.5f}]] T m;
};

struct ni {
    template <class T>
    using params = ni_params<T>;
    static constexpr std::string_view name = "LCM";

    enum class guard_kind : std::uint8_t { desired_spacing_floor };

    // The stimulus at one integration step.
    struct stimulus {
        float gap;
        float speed;
        float leader_speed;
    };

    struct state {
        delay_buffer<stimulus, delay_capacity<ni_params>> history;
        float L_leader;
    };

    [[nodiscard]] static auto initial_state(const Episode& episode, const float /*a0*/) noexcept -> state
    {
        return state{.history = {}, .L_leader = episode.header.L_leader};
    }

    // Zero speed is never absorbing.
    template <comparison_policy C>
    [[nodiscard]] static auto zero_speed_absorbs(const params<float>& /*p*/) noexcept -> bool
    {
        return false;
    }

    // Nothing, if the effective length l = L_leader + m of the episode and vector is positive; otherwise why not.
    template <comparison_policy C>
    [[nodiscard]] static auto check_run(const Episode& episode, const params<float>& p, const float /*h*/)
        -> std::expected<void, std::string>
    {
        const auto l = episode.header.L_leader + p.m;
        if (!C::gt(l, 0.0f)) {
            return std::unexpected(std::format("the leader's effective length l = {} m is not positive", l));
        }
        return {};
    }

    // The desired spacing of equation 3, floored at the effective length l.
    template <comparison_policy C>
    [[nodiscard]] static auto desired_spacing(const float speed, const float leader_speed, const float l,
                                              const params<float>& p, guard_counts<guard_kind>& counts) noexcept
        -> float
    {
        const auto raw = speed * speed / (2.0f * p.b) - leader_speed * leader_speed / (2.0f * p.B) + speed * p.tau + l;
        return floor_guard<C>(raw, l, guard_kind::desired_spacing_floor, counts);
    }

    // The acceleration now, equation 2, from the stimulus tau back. dv is the follower's speed less the leader's. The
    // current stimulus is pushed first, so that tau = 0 reads it.
    template <comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, state& st,
                                   const params<float>& p, const float step_dt,
                                   guard_counts<guard_kind>& counts) noexcept -> float
    {
        // In place: the history is the model's state, carried from step to step.
        st.history.push({gap, speed, speed - dv});
        const auto past = st.history.at(p.tau / step_dt);
        const auto l = st.L_leader + p.m;
        const auto s_star = desired_spacing<C>(past.speed, past.leader_speed, l, p, counts);
        const auto s = past.gap + st.L_leader;
        return p.A * (1.0f - past.speed / p.V - std::exp(1.0f - s / s_star));
    }

    // The spacing in equilibrium at speed v, 0 <= v < V, front to front: equation 7 with the floor of equation 3. At
    // v = 0 it is l, the largest of the interval of spacings at rest.
    template <comparison_policy C = plain>
    [[nodiscard]] static auto equilibrium_spacing(const float v, const params<float>& p, const float L_leader) noexcept
        -> float pre(v >= 0.0f && v < p.V)
    {
        const auto l = L_leader + p.m;
        const auto gamma = 0.5f * (1.0f / p.b - 1.0f / p.B);
        const auto s_star = floor_at<C>(gamma * v * v + v * p.tau + l, l);
        return s_star * (1.0f - std::log(1.0f - v / p.V));
    }
};

static_assert(delayed_model<ni>);
static_assert(checks_its_run<ni>);
static_assert(!stateful_model<ni>);
static_assert(parameter_count<ni::params> == 6);
static_assert(delay_parameter_index<ni::params> == 4);

} // namespace car_following
