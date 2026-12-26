// Four car-following rules with one band of equilibrium spacings, for values that may carry derivatives.
//
// The band lies between the near edge s0 + T1 v and the far edge s0 + (T1 + w) v, where v is the follower's speed.
// Inside the band the acceleration is zero, so the follower keeps its speed. Outside it, an acceleration brings the
// follower back to the nearer edge. The rules differ only in that acceleration. With T = T1 below the near edge and
// T = T1 + w beyond the far edge, and V = (s - s0) / T held between 0 and `speed_cap`:
// - newell, adapted from the two curves of Newell (1962): (V - v) / tau. For a speed up to the cap it is
//   zero at the edge.
// - newell_jump: the same, plus `edge_jump` beyond the far edge and minus `edge_jump` below the near edge.
// - gradual_push: b times the distance from the edge over `ramp_length`, held between -b and b.
// - sudden_push: b beyond the far edge and -b below the near edge.
//
// In the first three rules s0, T1 and w enter the formula of the acceleration. In the last they enter only the
// comparisons that choose the side of the band.
//
// The kernels are templates over the value type: float, double, or a dual number of dual.hpp, whose comparisons act on
// the value. The spacing is the gap between the vehicles.
#pragma once

#include "../compare.hpp"
#include "../dual.hpp"
#include "../reflect.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <meta>

namespace car_following::spacing_band {

enum class rule : std::uint8_t { newell, newell_jump, gradual_push, sudden_push };

inline constexpr auto rules = std::define_static_array(std::meta::enumerators_of(^^rule));
inline constexpr std::size_t rule_count = rules.size();

// The place of a spacing relative to the band.
enum class side : std::int8_t { below = -1, inside = 0, beyond = 1 };

inline constexpr float speed_cap = 30.0f;   // m/s
inline constexpr float edge_jump = 0.5f;    // m/s^2
inline constexpr float ramp_length = 1.0f;  // m

// The parameters of the two rules adapted from Newell.
template <class V>
struct easing_params {
    [[=bound{1.0f, 5.0f}, =initial{2.0f}]] V s0;    // the spacing at rest, m
    [[=bound{0.5f, 2.0f}, =initial{1.0f}]] V T1;    // the time gap of the near edge, s
    [[=bound{0.2f, 1.5f}, =initial{0.5f}]] V w;     // the width of the band, s
    [[=bound{0.3f, 2.0f}, =initial{0.5f}]] V tau;   // the time in which the speed adapts, s
};

// The parameters of the two rules that push. The first three are those of the rules adapted from Newell.
template <class V>
struct push_params {
    [[=bound{1.0f, 5.0f}, =initial{2.0f}]] V s0;
    [[=bound{0.5f, 2.0f}, =initial{1.0f}]] V T1;
    [[=bound{0.2f, 1.5f}, =initial{0.5f}]] V w;
    [[=bound{1.0f, 3.0f}, =initial{2.0f}]] V b;     // the size of the push, m/s^2
};

inline constexpr std::size_t dimension = parameter_count<easing_params>;
static_assert(parameter_count<push_params> == dimension);

[[nodiscard]] consteval auto shares_the_band() -> bool
{
    for (std::size_t i = 0; i + 1 < dimension; ++i) {
        const auto a = parameter_bounds<easing_params>[i];
        const auto b = parameter_bounds<push_params>[i];
        if (parameter_names<easing_params>[i] != parameter_names<push_params>[i] || a.lower != b.lower
            || a.upper != b.upper) {
            return false;
        }
    }
    return true;
}

static_assert(shares_the_band());

[[nodiscard]] consteval auto eases(const rule r) noexcept -> bool
{
    return r == rule::newell || r == rule::newell_jump;
}

namespace detail {

template <rule R, class V>
struct params_of {
    using type = push_params<V>;
};

template <rule R, class V>
    requires(eases(R))
struct params_of<R, V> {
    using type = easing_params<V>;
};

} // namespace detail

template <rule R, class V>
using params = typename detail::params_of<R, V>::type;

// The bounds of a rule's parameters.
template <rule R>
inline constexpr auto bounds = [] consteval {
    if constexpr (eases(R)) {
        return parameter_bounds<easing_params>;
    } else {
        return parameter_bounds<push_params>;
    }
}();

// The parameters of a rule from an array of values.
template <rule R, class T>
[[nodiscard]] constexpr auto make_params(const std::array<T, dimension>& values) -> params<R, T>
{
    if constexpr (eases(R)) {
        return make_parameters<easing_params, T>(values);
    } else {
        return make_parameters<push_params, T>(values);
    }
}

// The side of the band on which a spacing lies. An edge belongs to the band.
template <comparison_policy C, class T, class P>
[[nodiscard]] constexpr auto side_of(const T& gap, const T& speed, const P& p) -> side
{
    if (C::lt(gap, p.s0 + p.T1 * speed)) {
        return side::below;
    }
    return C::gt(gap, p.s0 + (p.T1 + p.w) * speed) ? side::beyond : side::inside;
}

// The acceleration of rule R at a spacing and a speed, on a side that side_of gave.
template <rule R, class T>
[[nodiscard]] constexpr auto acceleration_on(const side where, const T& gap, const T& speed, const params<R, T>& p) -> T
{
    if (where == side::inside) {
        return T{0.0f};
    }
    const auto sign = (where == side::beyond) ? T{1.0f} : T{-1.0f};
    const auto time_gap = (where == side::beyond) ? p.T1 + p.w : p.T1;
    if constexpr (eases(R)) {
        const auto wanted = tmin(tmax((gap - p.s0) / time_gap, T{0.0f}), T{speed_cap});
        const auto eased = (wanted - speed) / p.tau;
        return (R == rule::newell_jump) ? eased + sign * T{edge_jump} : eased;
    } else if constexpr (R == rule::gradual_push) {
        const auto distance = (gap - p.s0 - time_gap * speed) / T{ramp_length};
        return p.b * tmin(tmax(distance, T{-1.0f}), T{1.0f});
    } else {
        return sign * p.b;
    }
}

template <rule R, comparison_policy C = plain, class T>
[[nodiscard]] constexpr auto acceleration(const T& gap, const T& speed, const params<R, T>& p) -> T
{
    return acceleration_on<R>(side_of<C>(gap, speed, p), gap, speed, p);
}

} // namespace car_following::spacing_band
