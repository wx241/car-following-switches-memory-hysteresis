// Helly's model (Helly 1959, "Simulation of bottlenecks in single-lane traffic flow", in Herman, editor, Theory of
// Traffic Flow, Elsevier, 1961, pages 207 to 238), as Ni (2026, Traffic Flow Theory, second edition, section 16.5.2,
// pages 396 and 397) gives it, a secondary source through which the model is cited:
//     a(t + tau) = alpha1 (v_leader(t) - v(t)) + alpha2 (s(t) - s_star(t)),
//     s_star(t) = beta1 + beta2 v(t) + beta3 a(t),
// with s the spacing. Ni defines spacing as the separation of consecutive vehicles measured at the same point of each,
// s_i = x_(i-1) - x_i (page 24), and measures it from front bumper to front bumper in his problems (pages 128 and 325),
// so here s is front to front, s = gap + L_leader; the state keeps the leader's length from the episode.
//
// The stimulus, the spacing, the leader's speed less the follower's, the follower's speed and its acceleration, is
// read tau back from a `delay_buffer`, interpolated linearly between integration steps; tau is the parameter annotated
// as the delay. A step pushes the current stimulus with an acceleration of zero, reads the stimulus tau back, computes
// the acceleration, and writes it into the newest stimulus, where later steps read it as a(t). The history before the
// start is the first state held constant, so the acceleration before the start is zero; that is this code's choice.
//
// With beta3 not zero and tau below one integration step the acceleration would depend on itself, so `check_run`
// refuses such a run, and the delayed replay with it. With beta3 = 0 the model is linear, and behind a leader at
// constant speed the method of steps gives its exact solution.
//
// In equilibrium (a = 0, equal speeds) s = beta1 + beta2 v, single-valued for every v > 0. The model has no desired
// speed, so it follows any leader and never shows unbounded following. It has no guard of its own; its speed is floored
// at zero by the replay, as every model's is, and counted there. That floor makes v = 0 interval-valued: behind a
// stopped leader at a spacing below beta1 the acceleration is negative, the floor holds a stopped follower at zero
// speed, and so every spacing up to beta1 is an equilibrium at rest.
//
// The defaults are Helly's recommended values as Ni gives them: alpha1 = 0.5, alpha2 = 0.125, beta1 = 20, beta2 = 1
// and beta3 = 0. Ni states no units and no tau. beta1 = 20 is read here as 20 ft, 6.096 m, and tau is 1 s; both are
// this code's own choices. Since s is front to front, beta1 = 6.096 m leaves a
// gap at rest of about 1 m behind a leader of 5 m, and a negative one, an overlap, behind a leader longer than
// 6.096 m. The units below assume SI. The bounds are wide.
#pragma once

#include "../compare.hpp"
#include "../counted_replay.hpp"
#include "../delay_buffer.hpp"
#include "../episode.hpp"
#include "../guard.hpp"
#include "../model.hpp"
#include "../reflect.hpp"
#include "../replay_delayed.hpp"

#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>

namespace car_following {

template <class T>
struct helly_params {
    // The weight of the speed difference, in 1/s.
    [[=bound{0.0f, 2.0f}, =initial{0.5f}]] T alpha1;
    // The weight of the spacing's departure from s_star, in 1/s^2.
    [[=bound{0.0f, 1.0f}, =initial{0.125f}]] T alpha2;
    // Helly's 20, read here as 20 ft. In m.
    [[=bound{0.0f, 20.0f}, =initial{6.096f}]] T beta1;
    // In s.
    [[=bound{0.0f, 3.0f}, =initial{1.0f}]] T beta2;
    // In s^2.
    [[=bound{0.0f, 1.0f}, =initial{0.0f}]] T beta3;
    // The default of 1 s is this code's own choice.
    [[=bound{0.0f, 2.0f}, =initial{1.0f}, =delay{}]] T tau;
};

struct helly {
    template <class T>
    using params = helly_params<T>;
    static constexpr std::string_view name = "Helly";

    // The model has no guard of its own.
    enum class guard_kind : std::uint8_t {};

    // The stimulus at one integration step.
    struct stimulus {
        float spacing;
        float relative_speed;
        float speed;
        float acceleration;
    };

    struct state {
        delay_buffer<stimulus, delay_capacity<helly_params>> history;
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

    // Nothing, if the model can run the episode at integration step h; otherwise why not: with beta3 not zero, the
    // delay must be at least one step, so that a(t) is read from a step already computed.
    template <comparison_policy C>
    [[nodiscard]] static auto check_run(const Episode& /*episode*/, const params<float>& p, const float h)
        -> std::expected<void, std::string>
    {
        if (!C::eq(p.beta3, 0.0f) && C::lt(p.tau / h, 1.0f)) {
            return std::unexpected(
                std::format("with beta3 = {} the delay of {} s is below one integration step of {} s", p.beta3, p.tau,
                            h));
        }
        return {};
    }

    // The acceleration now, from the stimulus tau back. dv is the follower's speed less the leader's.
    template <comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, state& st,
                                   const params<float>& p, const float step_dt,
                                   guard_counts<guard_kind>& /*counts*/) noexcept -> float
        pre(p.beta3 == 0.0f || p.tau / step_dt >= 1.0f)
    {
        // In place: the history is the model's state, carried from step to step.
        const auto now = stimulus{gap + st.L_leader, -dv, speed, 0.0f};
        st.history.push(now);
        const auto past = st.history.at(p.tau / step_dt);
        const auto s_star = p.beta1 + p.beta2 * past.speed + p.beta3 * past.acceleration;
        const auto a = p.alpha1 * past.relative_speed + p.alpha2 * (past.spacing - s_star);
        st.history.replace_newest({now.spacing, now.relative_speed, now.speed, a});
        return a;
    }

    // The spacing in equilibrium at speed v >= 0, front to front: beta1 + beta2 v; at v = 0, the largest of the
    // interval of spacings at rest.
    [[nodiscard]] static constexpr auto equilibrium_spacing(const float v, const params<float>& p) noexcept -> float
        pre(v >= 0.0f)
    {
        return p.beta1 + p.beta2 * v;
    }
};

static_assert(delayed_model<helly>);
static_assert(checks_its_run<helly>);
static_assert(!stateful_model<helly>);
static_assert(delay_parameter_index<helly::params> == 5);

} // namespace car_following
