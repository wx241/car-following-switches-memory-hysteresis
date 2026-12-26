// The models written for this test, and three wrappers of the library's Wiedemann 99 kernels.
//
// The four controls compute in the carried type T. Their values are fixed, each held as a reflected parameter
// whose bounds are the value itself, so that the output files and the record name them by reflection.
// - The optimal velocity model of Bando and colleagues with the linear velocity function V(s) = (s - s0) / T, clipped
//   to [0, v_cap]: a = (V(s) - v) / tau. Its equilibrium spacing is s0 + T v. The control for lag.
// - The matching band, adapted from rule (3) of Kerner, Klenov and Wolf: the speed becomes
//   max(0, min(v_free, (s - s0) / T1, v + d)), with d = a dt beyond the synchronization distance s0 + T2 v and
//   d = clamp(v_l - v, -a dt, a dt) within it. It sets its speed.
// - The coasting band, adapted from Newell's two curves as Yeo describes them: zero acceleration from s0 + T1 v to
//   s0 + T2 v, (V1(s) - v) / tau below and (V2(s) - v) / tau above, with V1 = (s - s0) / T1 and V2 = (s - s0) / T2
//   clipped to [0, v_cap].
// - Laval and Leclercq's model, equations (4.4) to (4.6) and (4.11) of their paper: x_f(t) = x_l(t - eta tau_N) -
//   eta d_N and v_f(t) = v_l(t - eta tau_N)(1 - etadot tau_N) - etadot d_N, from a history of the leader's positions and
//   speeds. A driver at eta = 1 enters the timid mode when the leader's acceleration turns negative after being zero or
//   positive; in the mode eta rises at eps to 1 + alpha and falls back to 1; it may enter again once eta is back at 1
//   and the leader's acceleration has been zero or positive. It sets its position and speed.
//
// Ni's longitudinal control model is also written here in the carried type, for the second form of its arm. It is
// the library's kernel, `car_following::ni::step`, with the same operations in the same order, on a history of the
// stimulus held in T. In the float instance it gives the library's kernel bit for bit; in the double instance it
// computes in double throughout, from the loop's gap, speed difference and speed and from the parameters widened from
// single precision.
//
// The wrappers are models in the library's sense, so that the library's replay can run them:
// - SUMO's Wiedemann 99 with a memory of the sign only: the kernel is passed -cc7 where the true stored value is zero
//   or negative and +cc7 otherwise, and the true value it returns is stored.
// - Chaudhari's equations with their held value, whose floor on speed uses the frame's 0.1 s, so the sub-step is
//   dropped.
// - Chaudhari's equations with the following rule their authors propose, minus the speed difference in place of the
//   stored value, which stores nothing.
#pragma once

#include "core.hpp"

#include "car_following/compare.hpp"
#include "car_following/guard.hpp"
#include "car_following/model.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/models/w99.hpp"
#include "car_following/models/w99_chaudhari.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/reflect.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace rate_test {

// ---------------------------------------------------------------------------------------------------------------------
// The parameters of the controls
// ---------------------------------------------------------------------------------------------------------------------

template <class V>
struct linear_ovm_params {
    [[=cf::bound{2.0f, 2.0f}, =cf::initial{2.0f}]] V s0;
    [[=cf::bound{1.0f, 1.0f}, =cf::initial{1.0f}]] V T;
    [[=cf::bound{0.4f, 0.4f}, =cf::initial{0.4f}]] V tau;
    [[=cf::bound{30.0f, 30.0f}, =cf::initial{30.0f}]] V v_cap;
};

template <class V>
struct matching_band_params {
    [[=cf::bound{2.0f, 2.0f}, =cf::initial{2.0f}]] V s0;
    [[=cf::bound{1.0f, 1.0f}, =cf::initial{1.0f}]] V T1;
    [[=cf::bound{1.5f, 1.5f}, =cf::initial{1.5f}]] V T2;
    [[=cf::bound{0.5f, 0.5f}, =cf::initial{0.5f}]] V a;
    [[=cf::bound{30.0f, 30.0f}, =cf::initial{30.0f}]] V v_free;
};

template <class V>
struct coasting_band_params {
    [[=cf::bound{2.0f, 2.0f}, =cf::initial{2.0f}]] V s0;
    [[=cf::bound{1.0f, 1.0f}, =cf::initial{1.0f}]] V T1;
    [[=cf::bound{1.5f, 1.5f}, =cf::initial{1.5f}]] V T2;
    [[=cf::bound{0.4f, 0.4f}, =cf::initial{0.4f}]] V tau;
    [[=cf::bound{30.0f, 30.0f}, =cf::initial{30.0f}]] V v_cap;
};

template <class V>
struct laval_leclercq_params {
    [[=cf::bound{1.0f, 1.0f}, =cf::initial{1.0f}]] V tau_N;
    [[=cf::bound{7.0f, 7.0f}, =cf::initial{7.0f}]] V d_N;
    [[=cf::bound{0.3f, 0.3f}, =cf::initial{0.3f}]] V alpha;
    [[=cf::bound{0.02f, 0.02f}, =cf::initial{0.02f}]] V eps;
};

// The control's values, its reflected defaults.
template <template <class> class Params>
[[nodiscard]] constexpr auto control_values() -> Params<float>
{
    return cf::make_parameters<Params, float>(cf::parameter_defaults<Params>);
}

// ---------------------------------------------------------------------------------------------------------------------
// The kernels of the controls
// ---------------------------------------------------------------------------------------------------------------------

struct linear_ovm {
    // V(s) = (s - s0) / T clipped to [0, v_cap].
    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static constexpr auto velocity(const T gap, const linear_ovm_params<float>& p) noexcept -> T
    {
        return clamped<C>((gap - T(p.s0)) / T(p.T), T{0}, T(p.v_cap));
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static constexpr auto acceleration(const T gap, const T speed,
                                                     const linear_ovm_params<float>& p) noexcept -> T
    {
        return (velocity<C>(gap, p) - speed) / T(p.tau);
    }

    template <carried T>
    [[nodiscard]] static constexpr auto equilibrium_spacing(const T speed, const linear_ovm_params<float>& p) noexcept
        -> T
    {
        return T(p.s0) + T(p.T) * speed;
    }
};

struct matching_band {
    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static constexpr auto change(const T gap, const T speed, const T v_leader, const T dt,
                                               const matching_band_params<float>& p) noexcept -> T
    {
        const auto most = T(p.a) * dt;
        if (C::gt(gap, T(p.s0) + T(p.T2) * speed)) {
            return most;
        }
        return clamped<C>(v_leader - speed, -most, most);
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static constexpr auto new_speed(const T gap, const T speed, const T v_leader, const T dt,
                                                  const matching_band_params<float>& p) noexcept -> T
    {
        const auto safe = (gap - T(p.s0)) / T(p.T1);
        const auto wanted = speed + change<C>(gap, speed, v_leader, dt, p);
        return larger<C>(T{0}, smaller<C>(smaller<C>(T(p.v_free), safe), wanted));
    }
};

struct coasting_band {
    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static constexpr auto acceleration(const T gap, const T speed,
                                                     const coasting_band_params<float>& p) noexcept -> T
    {
        const auto near_edge = T(p.s0) + T(p.T1) * speed;
        const auto far_edge = T(p.s0) + T(p.T2) * speed;
        if (C::lt(gap, near_edge)) {
            return (clamped<C>((gap - T(p.s0)) / T(p.T1), T{0}, T(p.v_cap)) - speed) / T(p.tau);
        }
        if (C::gt(gap, far_edge)) {
            return (clamped<C>((gap - T(p.s0)) / T(p.T2), T{0}, T(p.v_cap)) - speed) / T(p.tau);
        }
        return T{0};
    }
};

// The history of the leader that Laval and Leclercq's model reads: one sample per step, newest last, filled before the
// start with the leader's starting speed held. Its length covers the longest lag, (1 + alpha) tau_N, at the smallest
// step, from the reflected upper bounds, and three samples more.
template <carried T>
struct lagged_leader {
    T x;
    T v;
};

inline constexpr std::size_t laval_leclercq_history = [] consteval {
    constexpr auto& b = cf::parameter_bounds<laval_leclercq_params>;
    const auto longest = (1.0 + static_cast<double>(b[2].upper)) * static_cast<double>(b[0].upper);
    const auto steps = longest * static_cast<double>(max_substeps) * static_cast<double>(frames_per_second);
    const auto whole = static_cast<std::size_t>(steps);
    return whole + 4;
}();
static_assert(cf::parameter_names<laval_leclercq_params>[0] == "tau_N"
              && cf::parameter_names<laval_leclercq_params>[2] == "alpha");

template <carried T>
class leader_history {
public:
    constexpr leader_history() noexcept = default;

    // Fills the history with the leader driving at its first speed before its first sample.
    constexpr leader_history(const leader_sample<T>& first, const T dt) noexcept
    {
        for (std::size_t i = 0; i < laval_leclercq_history; ++i) {
            const auto back = static_cast<T>(laval_leclercq_history - 1 - i);
            ring_[i] = {first.x - first.v * back * dt, first.v};
        }
        newest_ = laval_leclercq_history - 1;
    }

    constexpr auto push(const T x, const T v) noexcept -> void
    {
        // In place: the history is the model's state, one sample per step.
        newest_ = (newest_ + 1) % laval_leclercq_history;
        ring_[newest_] = {x, v};
    }

    // The leader `steps` steps before the newest sample, interpolated linearly.
    [[nodiscard]] constexpr auto at(const T steps) const noexcept -> lagged_leader<T>
    {
        const auto j = static_cast<std::size_t>(steps);
        const auto w = steps - static_cast<T>(j);
        const auto& a = back(j);
        const auto& b = back(j + 1);
        return {a.x + (b.x - a.x) * w, a.v + (b.v - a.v) * w};
    }

private:
    [[nodiscard]] constexpr auto back(const std::size_t j) const noexcept -> const lagged_leader<T>&
    {
        return ring_[(newest_ + laval_leclercq_history - j) % laval_leclercq_history];
    }

    std::array<lagged_leader<T>, laval_leclercq_history> ring_{};
    std::size_t newest_ = 0;
};

enum class timid_phase : std::uint8_t { idle, rising, falling };

template <carried T>
struct laval_leclercq_state {
    leader_history<T> history;
    T eta = T{1};
    timid_phase phase = timid_phase::idle;
    bool armed = false;
    std::size_t triggers = 0;
};

struct laval_leclercq {
    // The mode before eta moves: at eta = 1 a zero or positive acceleration arms the driver, and a negative one
    // triggers an armed driver.
    template <cf::comparison_policy C, carried T>
    static constexpr auto update_mode(laval_leclercq_state<T>& st, const float a_leader) noexcept -> void
    {
        if (st.phase != timid_phase::idle) {
            return;
        }
        if (C::ge(a_leader, 0.0f)) {
            st.armed = true;
        } else if (st.armed) {
            st.phase = timid_phase::rising;
            st.armed = false;
            ++st.triggers;
        }
    }

    // eta moved over one step, clamped at 1 + alpha and at 1.
    template <cf::comparison_policy C, carried T>
    static constexpr auto move_eta(laval_leclercq_state<T>& st, const T dt,
                                   const laval_leclercq_params<float>& p) noexcept -> void
    {
        const auto top = T{1} + T(p.alpha);
        if (st.phase == timid_phase::rising) {
            st.eta = st.eta + T(p.eps) * dt;
            if (C::ge(st.eta, top)) {
                st.eta = top;
                st.phase = timid_phase::falling;
            }
        } else if (st.phase == timid_phase::falling) {
            st.eta = st.eta - T(p.eps) * dt;
            if (C::le(st.eta, T{1})) {
                st.eta = T{1};
                st.phase = timid_phase::idle;
            }
        }
    }

    // etadot on the side of the step's end.
    template <carried T>
    [[nodiscard]] static constexpr auto eta_rate(const laval_leclercq_state<T>& st,
                                                 const laval_leclercq_params<float>& p) noexcept -> T
    {
        if (st.phase == timid_phase::rising) {
            return T(p.eps);
        }
        if (st.phase == timid_phase::falling) {
            return -T(p.eps);
        }
        return T{0};
    }

    // The follower's position and speed at the end of the step, whose leader sample is `next`.
    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static constexpr auto step(const step_inputs<T>& in, laval_leclercq_state<T>& st,
                                             const laval_leclercq_params<float>& p) noexcept -> step_result<T>
    {
        // In place: the history and the mode are the model's state.
        st.history.push(in.next.x, in.next.v);
        update_mode<C>(st, in.a_leader);
        move_eta<C>(st, in.dt, p);
        const auto rate = eta_rate(st, p);
        const auto lag = st.history.at(st.eta * T(p.tau_N) / in.dt);
        const auto x = lag.x - st.eta * T(p.d_N);
        const auto v = lag.v * (T{1} - rate * T(p.tau_N)) - rate * T(p.d_N);
        return {v, x, no_regime};
    }

    // The spacing at eta = 1 behind a leader that has held speed v: d_N + tau_N v.
    template <carried T>
    [[nodiscard]] static constexpr auto spacing_at_rest_of_mode(const T speed,
                                                                const laval_leclercq_params<float>& p) noexcept -> T
    {
        return T(p.d_N) + T(p.tau_N) * speed;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Ni's longitudinal control model in the carried type
// ---------------------------------------------------------------------------------------------------------------------

// The stimulus of Ni's model at one step, in the carried type.
template <carried T>
struct ni_stimulus {
    T gap;
    T speed;
    T leader_speed;
};

// The length of the history: the reaction time's upper bound at the smallest step of this test, and three steps
// more.
inline constexpr std::size_t ni_history_length = [] consteval {
    constexpr auto delay = cf::delay_parameter_index<cf::ni_params>;
    const auto upper = static_cast<double>(cf::parameter_bounds<cf::ni_params>[delay].upper);
    const auto steps = upper * static_cast<double>(max_substeps) * static_cast<double>(frames_per_second);
    const auto whole = static_cast<std::size_t>(steps);
    return whole + 4;
}();

// The last stimuli pushed, one per step, as the library's delay buffer keeps them: the first push fills the ring, and
// a read d steps back interpolates linearly between the two whole steps around it.
template <carried T>
class ni_history {
public:
    constexpr auto push(const ni_stimulus<T>& s) noexcept -> void
    {
        // In place: the history is the model's state, one stimulus per step.
        if (!seeded_) {
            ring_.fill(s);
            seeded_ = true;
            return;
        }
        newest_ = (newest_ + 1) % ni_history_length;
        ring_[newest_] = s;
    }

    // The stimulus `steps` steps back: a + (b - a) w, member by member, as the library's buffer forms it.
    [[nodiscard]] constexpr auto at(const T steps) const noexcept -> ni_stimulus<T>
    {
        const auto j = static_cast<std::size_t>(steps);
        const auto w = steps - static_cast<T>(j);
        const auto& a = back(j);
        const auto& b = back(j + 1);
        return {a.gap + (b.gap - a.gap) * w, a.speed + (b.speed - a.speed) * w,
                a.leader_speed + (b.leader_speed - a.leader_speed) * w};
    }

private:
    [[nodiscard]] constexpr auto back(const std::size_t j) const noexcept -> const ni_stimulus<T>&
    {
        return ring_[(newest_ + ni_history_length - j) % ni_history_length];
    }

    std::array<ni_stimulus<T>, ni_history_length> ring_{};
    std::size_t newest_ = 0;
    bool seeded_ = false;
};

template <carried T>
struct ni_carried_state {
    ni_history<T> history;
    T L_leader;
    cf::guard_counts<cf::ni::guard_kind> guards;
};

struct ni_carried {
    // The desired spacing of equation 3 of Ni and colleagues, floored at the effective length l, as the library forms
    // it.
    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static constexpr auto desired_spacing(const T speed, const T leader_speed, const T l,
                                                        const cf::ni_params<float>& p,
                                                        cf::guard_counts<cf::ni::guard_kind>& counts) noexcept -> T
    {
        const auto raw = speed * speed / (T{2} * T(p.b)) - leader_speed * leader_speed / (T{2} * T(p.B))
                         + speed * T(p.tau) + l;
        return cf::floor_guard<C>(raw, l, cf::ni::guard_kind::desired_spacing_floor, counts);
    }

    // The acceleration now, from the stimulus a reaction time back, with the current stimulus pushed first.
    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto acceleration(const T gap, const T dv, const T speed, ni_carried_state<T>& st,
                                           const cf::ni_params<float>& p, const T step_dt) noexcept -> T
    {
        // In place: the history and the counts are the model's state, carried from step to step.
        st.history.push({gap, speed, speed - dv});
        const auto past = st.history.at(T(p.tau) / step_dt);
        const auto l = st.L_leader + T(p.m);
        const auto s_star = desired_spacing<C>(past.speed, past.leader_speed, l, p, st.guards);
        const auto s = past.gap + st.L_leader;
        return T(p.A) * (T{1} - past.speed / T(p.V) - std::exp(T{1} - s / s_star));
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The wrappers of the Wiedemann 99 kernels
// ---------------------------------------------------------------------------------------------------------------------

struct w99_sumo_sign_only {
    template <class V>
    using params = cf::w99_params_without_cc9<V>;
    using kernel = cf::w99_sumo;
    using state = kernel::state;
    static constexpr std::string_view name = "W99SumoSignOnly";

    [[nodiscard]] static auto initial_state(const float a0) noexcept -> state
    {
        return {a0};
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const float gap, const float dv, const float speed, const float v_leader,
                                       const float a_leader, const state& st, const params<float>& p,
                                       const cf::settings& s, const float step_dt) noexcept -> kernel::regime_result
    {
        const auto sign_only = C::le(st.a_prev, 0.0f) ? -p.cc7 : p.cc7;
        return kernel::classify_and_accelerate<C>(gap, dv, speed, v_leader, a_leader, sign_only, p, s, step_dt);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, const float v_leader,
                                   const float a_leader, state& st, const params<float>& p, const cf::settings& s,
                                   const float step_dt) noexcept -> float
    {
        // In place: the true stored value is the model's state.
        const auto r = classify<C>(gap, dv, speed, v_leader, a_leader, st, p, s, step_dt);
        st.a_prev = r.acceleration;
        return r.acceleration;
    }
};

static_assert(cf::stateful_model<w99_sumo_sign_only>);

struct w99_chaudhari_held {
    template <class V>
    using params = cf::w99_params<V>;
    using kernel = cf::w99_chaudhari;
    using state = kernel::state;
    static constexpr std::string_view name = "W99ChaudhariHeld";

    [[nodiscard]] static auto initial_state(const float a0) noexcept -> state
    {
        return kernel::initial_state(a0);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const float gap, const float dv, const float speed, const float v_leader,
                                       const float a_leader, const state& st, const params<float>& p) noexcept
        -> kernel::regime_result
    {
        return kernel::classify_and_accelerate<C>(gap, dv, speed, v_leader, a_leader, st.a_prev, p);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, const float v_leader,
                                   const float a_leader, state& st, const params<float>& p,
                                   const cf::settings& /*s*/, const float /*step_dt*/) noexcept
        -> float
    {
        // In place: the held value is the model's state.
        const auto r = classify<C>(gap, dv, speed, v_leader, a_leader, st, p);
        st.a_prev = r.acceleration;
        return r.acceleration;
    }
};

static_assert(cf::stateful_model<w99_chaudhari_held>);

struct w99_chaudhari_rule {
    template <class V>
    using params = cf::w99_params<V>;
    using kernel = cf::w99_chaudhari;
    static constexpr std::string_view name = "W99ChaudhariRule";

    // A placeholder that nothing reads, so that the replay passes the leader's speed and acceleration.
    struct state {
        float placeholder;
    };

    [[nodiscard]] static auto initial_state(const float a0) noexcept -> state
    {
        return {a0};
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const float gap, const float dv, const float speed, const float v_leader,
                                       const float a_leader, const params<float>& p) noexcept -> kernel::regime_result
    {
        return kernel::classify_and_accelerate<C>(gap, dv, speed, v_leader, a_leader, -dv, p);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, const float v_leader,
                                   const float a_leader, state& /*st*/, const params<float>& p,
                                   const cf::settings& /*s*/, const float /*step_dt*/) noexcept
        -> float
    {
        return classify<C>(gap, dv, speed, v_leader, a_leader, p).acceleration;
    }
};

static_assert(cf::stateful_model<w99_chaudhari_rule>);
static_assert(w99_chaudhari_rule::name != w99_chaudhari_held::name);

} // namespace rate_test
