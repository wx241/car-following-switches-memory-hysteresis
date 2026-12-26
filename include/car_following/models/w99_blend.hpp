// Wiedemann 99 with the switches between its regimes replaced by smooth gates, and the gates themselves.
//
// Each comparison that chooses a regime of the base formulation becomes a logistic gate of width h,
// `settings::w99_blend_width`; at h = 0 the gate is the comparison itself, and the model is that of w99.hpp. The gates
// on the speed difference have a tenth of the width.
//
// The gates weigh the braking of a regime also at gaps where the regime does not hold. There the denominator of the
// braking is zero or negative, and the braking is taken at its floor, which is its limit as the gap falls to the zero
// of the denominator while the two speeds differ. At nearly equal speeds, the braking still changes sharply at the zero
// of the denominator, which is the gap cc0 for the regime of emergency.
#pragma once

#include "w99.hpp"

#include <algorithm>
#include <cmath>

namespace car_following {

// The logistic gate, clamped at plus and minus 30.
[[nodiscard]] inline auto w99_gate(float x) noexcept -> float
{
    const auto z = std::clamp(x, -30.0f, 30.0f);
    return 1.0f / (1.0f + std::exp(-z));
}

// The gate that stands for a < b, and the one for a <= b; at h = 0 each is the comparison as 0 or 1.
template <comparison_policy C>
[[nodiscard]] inline auto w99_blend_lt(float a, float b, float h) noexcept -> float
{
    if (C::eq(h, 0.0f)) {
        return C::lt(a, b) ? 1.0f : 0.0f;
    }
    return w99_gate((b - a) / h);
}

template <comparison_policy C>
[[nodiscard]] inline auto w99_blend_le(float a, float b, float h) noexcept -> float
{
    if (C::eq(h, 0.0f)) {
        return C::le(a, b) ? 1.0f : 0.0f;
    }
    return w99_gate((b - a) / h);
}

// The braking -dv^2 / (2 room) + offset, no harder than b_min, which it takes where no room is left.
template <comparison_policy C>
[[nodiscard]] inline auto w99_blend_braking(float dv, float room, float offset, float b_min) noexcept -> float
{
    return C::gt(room, 0.0f) ? std::max(-0.5f * dv * dv / room + offset, b_min) : b_min;
}

struct w99_blend {
    template <class V>
    using params = w99_params<V>;
    using state = w99::state;
    static constexpr std::string_view name = "W99Blend";
    static constexpr float own_step = w99::own_step;

    [[nodiscard]] static auto initial_state(float a0) noexcept -> state
    {
        return w99::initial_state(a0);
    }

    // The weight of each regime's gate, each in the unit interval.
    struct gates {
        float beyond, unhurried, opening, apart, closing;
    };

    template <comparison_policy C>
    [[nodiscard]] static auto gates_of(float gap, float dv, float abx, float sdx, float h,
                                       const params<float>& p) noexcept -> gates
    {
        const auto h_dv = 0.1f * h;
        const auto k6 = p.cc6 / 17000.0f * (gap * gap);
        const auto sdv = p.cc5 - (gap - sdx) / p.cc3;
        return {
            .beyond = w99_blend_le<C>(sdx, gap, h),
            .unhurried = w99_blend_le<C>(dv, sdv, h_dv),
            .opening = w99_blend_lt<C>(dv, p.cc4 - k6, h_dv),
            .apart = w99_blend_lt<C>(abx, gap, h),
            .closing = w99_blend_lt<C>(p.cc5 + k6, dv, h_dv),
        };
    }

    template <comparison_policy C>
    [[nodiscard]] static auto step(float gap, float dv, float speed, float v_leader, float a_leader, state& /*st*/,
                                   const params<float>& p, const settings& s, float /*step_dt*/) noexcept -> float
    {
        const auto abx = p.cc0 + p.cc1 * std::min(speed, v_leader);
        const auto sdx = abx + p.cc2;
        const auto b_min = -10.0f + std::sqrt(speed);
        const auto b_max = C::le(speed, 22.22f) ? p.cc8 - (p.cc8 - p.cc9) * speed / 22.22f : p.cc9;
        const auto g = gates_of<C>(gap, dv, abx, sdx, s.w99_blend_width, p);
        const auto a_closing = w99_blend_braking<C>(dv, gap - abx, 0.0f, b_min);
        const auto a_emergency = std::min(w99_blend_braking<C>(dv, gap - p.cc0, a_leader, b_min), -p.cc7);
        // Below sdx: closing or following, whose acceleration is zero, above abx, and emergency below it.
        const auto inside = g.apart * (g.closing * a_closing) + (1.0f - g.apart) * a_emergency;
        const auto held = g.beyond * a_closing + (1.0f - g.beyond) * inside;
        const auto not_free = (1.0f - g.beyond * g.unhurried) * (1.0f - g.opening);
        const auto a = (1.0f - not_free) * (g.apart * b_max) + not_free * held;
        return std::max(a, -speed / own_step);
    }
};

static_assert(stateful_model<w99_blend>);

} // namespace car_following
