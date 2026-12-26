// The objective of a calibration and its gradient, by forward-mode automatic differentiation.
//
// The models are written once, as templates over the value type, and evaluated at float for the objective's value, at double for checks by finite differences, and at dual
// numbers for the value and gradient together. The three models are the intelligent driver model, its variant with one
// threshold, and SUMO's Wiedemann 99 with its switches replaced by gates (the sign of the held acceleration gated at a
// tenth of the width); at width 0 each is its hard form. The objective is the root mean squared error of the spacing,
// or the likelihood of the speed's residual under an error model of order two, scored every `stride` frames, by default
// at every frame, whose two coefficients come from the last two parameters through tanh. The order and types of every
// operation are fixed, since they decide the last bit of the derivatives.
//
// The stride counts frames at 10 frames per second, so the objective takes only episodes sampled at that rate, and
// check_frame_rate refuses any other. A stride of 1 scores every 0.1 s.
#pragma once

#include "compare.hpp"
#include "dual.hpp"
#include "episode.hpp"
#include "models/idm_step.hpp"
#include "models/w99_sumo.hpp"
#include "observed_accel.hpp"
#include "position.hpp"
#include "settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <concepts>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <string>
#include <type_traits>

namespace car_following::gradient {

// The frame rate of the episodes the objective takes, in frames per second. The stride counts frames at this rate.
inline constexpr std::int32_t frame_rate = version_1_frame_rate;
static_assert(frame_rate == 10);

// The models and objectives, with the codes the library's C interface takes.
enum class model_code : int { idm = 0, idm_step = 1, w99_sumo_blend = 2 };
enum class objective_code : int { rmse_spacing = 0, ar2_speed = 1 };

struct configuration {
    model_code model = model_code::idm;
    float width = 0.0f;
    objective_code objective = objective_code::rmse_spacing;
    std::size_t stride = 1;
};

static_assert(configuration{}.stride == 1);

// Nothing, if the episode is sampled at the objective's frame rate; otherwise why it is not.
[[nodiscard]] inline auto check_frame_rate(const Episode& episode) -> std::expected<void, std::string>
{
    if (episode.frame_rate != frame_rate) {
        return std::unexpected(std::format("episode {} is sampled at {} frames per second, and the objective takes "
                                           "only {}",
                                           episode.header.episode_id, episode.frame_rate, frame_rate));
    }
    return {};
}

// The number of parameters: the model's, and two more for the error model's coefficients.
[[nodiscard]] constexpr auto dimension(model_code m, objective_code o) noexcept -> std::size_t
{
    const std::size_t base = (m == model_code::w99_sumo_blend) ? parameter_count<w99_sumo::params>
                                                               : parameter_count<idm::params>;
    return base + (o == objective_code::ar2_speed ? 2 : 0);
}

// The value type of a number, a float or a double, or of a dual's value.
template <class T>
struct value_type_of {
    using type = T;
};

template <class T, std::size_t N>
struct value_type_of<Dual<T, N>> {
    using type = T;
};

template <class T>
using value_type_t = typename value_type_of<T>::type;

// The gates a < b and a <= b; at width 0, the comparison itself as 0 or 1.
template <comparison_policy C, class T>
[[nodiscard]] auto gate_lt(const T& a, const T& b, float h) -> T
{
    if (C::eq(h, 0.0f)) {
        return T{C::lt(a, b) ? 1.0f : 0.0f};
    }
    return tgate((b - a) / h);
}

template <comparison_policy C, class T>
[[nodiscard]] auto gate_le(const T& a, const T& b, float h) -> T
{
    if (C::eq(h, 0.0f)) {
        return T{C::le(a, b) ? 1.0f : 0.0f};
    }
    return tgate((b - a) / h);
}

// The intelligent driver model, with parameters v0, s0, T, a and b.
template <class T>
[[nodiscard]] auto idm_acc(const T& gap, const T& dv, const T& speed, const T* p) -> T
{
    const auto& v0 = p[0];
    const auto& s0 = p[1];
    const auto& Th = p[2];
    const auto& a = p[3];
    const auto& b = p[4];
    const auto s_star = s0 + speed * Th + speed * dv / (2.0f * tsqrt(a * b));
    const auto v_ratio = speed / v0;
    const auto v_term = v_ratio * v_ratio * v_ratio * v_ratio;
    const auto s_term = (s_star / gap) * (s_star / gap);
    return a * (1.0f - v_term - s_term);
}

// The intelligent driver model with one threshold.
template <comparison_policy C, class T>
[[nodiscard]] auto idm_step_acc(const T& gap, const T& dv, const T& speed, const T* p, float h) -> T
{
    const auto s_star = p[1] + speed * p[2] + speed * dv / (2.0f * tsqrt(p[3] * p[4]));
    const auto inside = C::eq(h, 0.0f) ? T{C::lt(gap, s_star) ? 1.0f : 0.0f} : tgate((s_star - gap) / h);
    return idm_acc(gap, dv, speed, p) - idm_step::jump * inside;
}

} // namespace car_following::gradient

#include "gradient_sumo.hpp"

namespace car_following::gradient {

// The error model's two coefficients from the last two parameters, phi_1 = r0 - r1 r0 and phi_2 = r1, with r = tanh.
template <class T, std::size_t D>
[[nodiscard]] auto error_model_coefficients(const std::array<T, D>& p) -> std::array<T, 2>
{
    auto phi = std::array<T, 2>{};
    const auto base = D - 2;
    const auto r0 = ttanh(p[base]);
    phi[0] = r0;
    const auto r1 = ttanh(p[base + 1]);
    const auto w0 = phi[0] - r1 * phi[0];
    phi[0] = w0;
    phi[1] = r1;
    return phi;
}

// The acceleration of the configured model at one frame, whose step is the episode's frame interval.
template <comparison_policy C, class T, std::size_t D>
[[nodiscard]] auto model_acceleration(const Episode& ep, std::size_t k, const T& gap, const T& dv, const T& v,
                                      const T& a_prev, const std::array<T, D>& p, const configuration& c) -> T
{
    if (c.model == model_code::idm) {
        return idm_acc(gap, dv, v, p.data());
    }
    if (c.model == model_code::idm_step) {
        return idm_step_acc<C>(gap, dv, v, p.data(), c.width);
    }
    return sumo_acc<C>(gap, dv, v, ep.frames[k].v_leader, observed_leader_accel(ep, k), a_prev, p.data(), c.width,
                       frame_interval(ep));
}

// The likelihood from the sum of squared whitened residuals Q over m of them, 0.5 m log(Q / m), computed in double.
// For a dual its derivative is that of the logarithm, 0.5 m Q' / Q, in the dual's value type.
template <class T>
[[nodiscard]] auto likelihood(const T& sum, std::size_t n_used) -> T
{
    const auto m = static_cast<float>(n_used);
    const auto q = value_of(sum);
    if constexpr (std::is_floating_point_v<T>) {
        return static_cast<T>(0.5 * static_cast<double>(m) * std::log(static_cast<double>(q) / m));
    } else {
        // The value is rounded to the dual's own value type, so that a dual in double precision keeps the value that
        // the objective in double precision gives.
        auto out = T{static_cast<value_type_t<T>>(0.5 * static_cast<double>(m) * std::log(static_cast<double>(q) / m))};
        for (std::size_t i = 0; i < out.g.size(); ++i) {
            if constexpr (std::is_same_v<value_type_t<T>, float>) {
                out.g[i] = 0.5f * m * sum.g[i] / q;
            } else {
                out.g[i] = 0.5 * static_cast<double>(m) * sum.g[i] / q;
            }
        }
        return out;
    }
}

// The type in which the objective carries the follower's position for the value type T: the position of
// position.hpp for float, double for double, and dual numbers over that position for single-precision dual numbers.
template <class T>
struct position_type {
    using type = std::conditional_t<std::same_as<T, float>, position, T>;
};

template <std::size_t N>
struct position_type<Dual<float, N>> {
    using type = Dual<position, N>;
};

template <class T>
using position_of = typename position_type<T>::type;

// A value of type T in its position's type, exactly.
template <class T>
[[nodiscard]] constexpr auto widen(const T& value) -> position_of<T>
{
    if constexpr (std::same_as<position_of<T>, T>) {
        return value;
    } else if constexpr (std::same_as<T, float>) {
        return static_cast<position_of<T>>(value);
    } else {
        auto out = position_of<T>{static_cast<position>(value.v)};
        std::ranges::transform(value.g, out.g.begin(), [](const float d) { return static_cast<position>(d); });
        return out;
    }
}

// A position of type position_of<T> rounded to T, the value and each derivative once.
template <class T>
[[nodiscard]] constexpr auto narrow(const position_of<T>& x) -> T
{
    if constexpr (std::same_as<position_of<T>, T>) {
        return x;
    } else if constexpr (std::same_as<T, float>) {
        return static_cast<float>(x);
    } else {
        auto out = T{static_cast<float>(x.v)};
        std::ranges::transform(x.g, out.g.begin(), [](const position d) { return static_cast<float>(d); });
        return out;
    }
}

// The gap at frame k: the recorded leader's position less the follower's less the leader's length, formed in the
// position's type and rounded to T once, as gap_between in position.hpp forms it.
template <class T>
[[nodiscard]] auto objective_gap(const Episode& ep, const std::size_t k, const position_of<T>& x) -> T
{
    return narrow<T>(position_of<T>{ep.frames[k].x_leader} - x - ep.header.L_leader);
}

// The running state of the replay inside the objective.
template <class T>
struct objective_state {
    position_of<T> x;
    T v;
    T a_prev;
    T sum;
    std::size_t n_used = 0;
    std::array<T, 2> hist{T{0.0f}, T{0.0f}};
};

// Adds frame k + 1's contribution to the objective after the replay has moved the follower to it.
template <comparison_policy C, class T>
void score_frame(const Episode& ep, std::size_t k, const std::array<T, 2>& phi, const configuration& c,
                 objective_state<T>& st)
{
    const auto& f1 = ep.frames[k + 1];
    if (c.objective == objective_code::rmse_spacing) {
        const auto ds = objective_gap<T>(ep, k + 1, st.x) - f1.s_obs;
        st.sum = st.sum + ds * ds;
        return;
    }
    if ((k + 1) % c.stride != 0) {
        return;
    }
    const auto err = st.v - f1.v_follower;
    if ((k + 1) / c.stride >= 2) {
        auto w = err;
        w = w - phi[0] * st.hist[0];
        w = w - phi[1] * st.hist[1];
        st.sum = st.sum + w * w;
        ++st.n_used;
    }
    st.hist[1] = st.hist[0];
    st.hist[0] = err;
}

// The objective at parameters p, replaying the episode as the scalar replay does.
template <comparison_policy C, class T, std::size_t D>
[[nodiscard]] auto objective(const Episode& ep, const std::array<T, D>& p, const configuration& c) -> T
{
    const auto n = static_cast<std::size_t>(ep.header.n_frames);
    const auto dt = frame_interval(ep);
    auto st = objective_state<T>{position_of<T>{ep.frames[0].x_follower}, T{ep.frames[0].v_follower},
                                 T{observed_initial_accel(ep)}, T{0.0f}};
    if (c.objective == objective_code::rmse_spacing) {
        const auto s0 = objective_gap<T>(ep, 0, st.x);
        const auto e0 = s0 - ep.frames[0].s_obs;
        st.sum = e0 * e0;
    }
    const auto phi = (c.objective == objective_code::ar2_speed) ? error_model_coefficients(p) : std::array<T, 2>{};
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // The replay's state advances in place, frame by frame.
        const auto& f0 = ep.frames[k];
        const auto gap = objective_gap<T>(ep, k, st.x);
        const auto dv = st.v - f0.v_leader;
        const auto a = model_acceleration<C>(ep, k, gap, dv, st.v, st.a_prev, p, c);
        if (c.model == model_code::w99_sumo_blend) {
            st.a_prev = a;
        }
        const auto v_next = tmax(T{0.0f}, st.v + a * dt);
        st.x = st.x + widen(st.v) * dt;
        st.v = v_next;
        score_frame<C>(ep, k, phi, c, st);
    }
    if (c.objective == objective_code::rmse_spacing) {
        return tsqrt(st.sum / static_cast<float>(n));
    }
    return likelihood(st.sum, st.n_used);
}

// The value and gradient at x in single-precision dual numbers, the value in single precision, and the value in double
// precision.
template <std::size_t D, comparison_policy C = plain>
[[nodiscard]] auto value_grad(const Episode& ep, const double* x, double* grad, const configuration& c) -> double
{
    auto p = std::array<Dual<float, D>, D>{};
    for (std::size_t i = 0; i < D; ++i) {
        p[i] = Dual<float, D>::input(static_cast<float>(x[i]), i);
    }
    const auto r = objective<C>(ep, p, c);
    for (std::size_t i = 0; i < D; ++i) {
        grad[i] = r.g[i];
    }
    return r.v;
}

template <std::size_t D, comparison_policy C = plain>
[[nodiscard]] auto value_float(const Episode& ep, const double* x, const configuration& c) -> double
{
    auto p = std::array<float, D>{};
    for (std::size_t i = 0; i < D; ++i) {
        p[i] = static_cast<float>(x[i]);
    }
    return objective<C>(ep, p, c);
}

template <std::size_t D, comparison_policy C = plain>
[[nodiscard]] auto value_double(const Episode& ep, const double* x, const configuration& c) -> double
{
    auto p = std::array<double, D>{};
    for (std::size_t i = 0; i < D; ++i) {
        p[i] = x[i];
    }
    return objective<C>(ep, p, c);
}

// The value and gradient in double-precision dual numbers.
template <std::size_t D, comparison_policy C = plain>
[[nodiscard]] auto value_grad_double(const Episode& ep, const double* x, double* grad, const configuration& c)
    -> double
{
    auto p = std::array<Dual<double, D>, D>{};
    for (std::size_t i = 0; i < D; ++i) {
        p[i] = Dual<double, D>::input(x[i], i);
    }
    const auto r = objective<C>(ep, p, c);
    for (std::size_t i = 0; i < D; ++i) {
        grad[i] = r.g[i];
    }
    return r.v;
}

// The dimensions the models and objectives give, as a compile-time list, so that a run-time dimension is dispatched to
// its instantiation by `template for` rather than a hand-written switch.
inline constexpr auto dimensions = std::array<std::size_t, 4>{5, 7, 9, 11};

static_assert(dimension(model_code::idm, objective_code::rmse_spacing) == 5);
static_assert(dimension(model_code::idm, objective_code::ar2_speed) == 7);
static_assert(dimension(model_code::w99_sumo_blend, objective_code::rmse_spacing) == 9);
static_assert(dimension(model_code::w99_sumo_blend, objective_code::ar2_speed) == 11);

// Calls f.template operator()<D>() for the D equal to the run-time dimension d, or returns `otherwise`.
template <class F>
[[nodiscard]] auto dispatch(std::size_t d, double otherwise, F&& f) -> double
{
    template for (constexpr std::size_t D : dimensions) {
        if (d == D) {
            return f.template operator()<D>();
        }
    }
    return otherwise;
}

} // namespace car_following::gradient
