// SUMO's Wiedemann 99 with its switches replaced by smooth gates.
//
// Each comparison of SUMO's formulation becomes a gate of width h, `settings::w99_blend_width`, a tenth of it for the
// speed and acceleration comparisons, and the sign of the held acceleration a gate of width
// `settings::w99_sumo_sign_width` when that is not negative.
#pragma once

#include "w99_blend.hpp"
#include "w99_sumo.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace car_following {

// The gates of this model, the same as those of w99_blend.hpp, under their own names.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_blend_gate_lt(float a, float b, float h) noexcept -> float
{
    return w99_blend_lt<C>(a, b, h);
}

template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_blend_gate_le(float a, float b, float h) noexcept -> float
{
    return w99_blend_le<C>(a, b, h);
}

struct w99_sumo_blend {
    template <class V>
    using params = w99_params_without_cc9<V>;
    using state = w99_sumo::state;
    static constexpr std::string_view name = "W99SumoBlend";

    [[nodiscard]] static auto initial_state(float a0) noexcept -> state
    {
        return {a0};
    }

    template <comparison_policy C>
    [[nodiscard]] static auto sign_scale(float h, const settings& s) noexcept -> float
    {
        return C::ge(s.w99_sumo_sign_width, 0.0f) ? s.w99_sumo_sign_width : 0.1f * h;
    }

    // The emergency regime's acceleration, blended.
    template <comparison_policy C>
    [[nodiscard]] static auto emergency(float gap, float dvs, float speed, float v_leader, float a_leader, float sdvo,
                                        float h, float h_v, float dt, const params<float>& p) noexcept -> float
    {
        const auto w_guard =
            w99_sumo_blend_gate_lt<C>(gap - speed * dt, p.cc0 * w99_sumo::collision_min_gap_factor, h);
        const auto a_guard = w_guard * (-speed / dt);
        if (!C::gt(v_leader, 0.0f)) {
            return a_guard;
        }
        const auto floor = -10.0f + 0.5f * std::sqrt(speed);
        const auto bound = [&](float a) { return std::min(-p.cc7, std::max(a, floor)); };
        const auto denom = p.cc0 - gap;
        const auto a_far = C::gt(h, 0.0f)
            ? bound(std::min(a_leader + dvs * dvs / std::min(denom, -0.1f * h), 0.0f))
            : (C::lt(denom, 0.0f) ? bound(std::min(a_leader + dvs * dvs / denom, 0.0f)) : floor);
        const auto a_close = bound(std::min(a_leader + 0.5f * (dvs - sdvo), 0.0f));
        const auto w_far = w99_sumo_blend_gate_lt<C>(p.cc0, gap, h);
        const auto a_near = w_far * a_far + (1.0f - w_far) * a_close;
        const auto w_closing_in = w99_sumo_blend_gate_lt<C>(dvs, 0.0f, h_v);
        return w_closing_in * a_near + (1.0f - w_closing_in) * bound(a_guard);
    }

    // The free regime's acceleration, blended.
    template <comparison_policy C>
    [[nodiscard]] static auto free_driving(float gap, float dvs, float speed, float sdxc, float sdxo, float h,
                                           const params<float>& p) noexcept -> float
    {
        const auto a_max = p.cc8 + w99_sumo::cc9_fixed * std::min(speed, 22.22f) + 0.5f;
        const auto near_o = std::max(sdxo - gap, C::gt(h, 0.0f) ? 0.1f * h : std::numeric_limits<float>::min());
        const auto w_inside = w99_sumo_blend_gate_lt<C>(gap, sdxo, h);
        const auto a_free_in = w_inside * std::min(dvs * dvs / near_o, a_max) + (1.0f - w_inside) * a_max;
        return w99_sumo_blend_gate_lt<C>(sdxc, gap, h) * a_free_in;
    }

    // The distance threshold sdxc, with the slower vehicle's speed blended between the follower's and the leader's.
    template <comparison_policy C>
    [[nodiscard]] static auto blended_sdxc(float dvs, float speed, float v_leader, float a_leader, float h_v,
                                           float h_a, const params<float>& p) noexcept -> float
    {
        if (!C::gt(v_leader, 0.0f)) {
            return p.cc0;
        }
        const auto not_first = 1.0f - w99_sumo_blend_gate_le<C>(0.0f, dvs, h_v);
        const auto not_second = 1.0f - w99_sumo_blend_gate_lt<C>(a_leader, 1.0f, h_a);
        const auto p_follower = 1.0f - not_first * not_second;
        const auto v_slower = p_follower * speed + (1.0f - p_follower) * v_leader;
        return p.cc0 + p.cc1 * std::max(0.0f, v_slower);
    }

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(float gap, float dv, float speed, float v_leader, float a_leader,
                                           float a_prev, const params<float>& p, const settings& s,
                                           float step_dt) noexcept -> float
    {
        const auto dt = step_dt;
        const auto h = s.w99_blend_width;
        const auto h_v = 0.1f * h;
        const auto h_a = 0.1f * h;
        const auto dvs = -dv;
        const auto sdxc = blended_sdxc<C>(dvs, speed, v_leader, a_leader, h_v, h_a, p);
        const auto sdxo = sdxc + p.cc2;
        const auto sdxv = sdxo + p.cc3 * (dvs - p.cc4);
        const auto sdv = p.cc6 * gap * gap / 10000.0f;
        const auto sdvc = C::gt(speed, 0.0f) ? p.cc4 - sdv : 0.0f;
        const auto sdvo = sdv + p.cc5 * w99_sumo_blend_gate_lt<C>(p.cc5, v_leader, h_v);
        const auto a_emergency = emergency<C>(gap, dvs, speed, v_leader, a_leader, sdvo, h, h_v, dt, p);
        const auto a_closing = 0.5f * dvs * dvs / std::min(sdxc - gap - 0.1f, -0.1f);
        const auto w_down = w99_sumo_blend_gate_le<C>(a_prev, 0.0f, sign_scale<C>(h, s));
        const auto a_following = w_down * std::min(a_prev, -p.cc7) + (1.0f - w_down) * std::max(a_prev, p.cc7);
        const auto a_free = free_driving<C>(gap, dvs, speed, sdxc, sdxo, h, p);
        const auto g_emergency = w99_sumo_blend_gate_lt<C>(dvs, sdvo, h_v) * w99_sumo_blend_gate_le<C>(gap, sdxc, h);
        const auto g_closing = w99_sumo_blend_gate_lt<C>(dvs, sdvc, h_v) * w99_sumo_blend_gate_lt<C>(gap, sdxv, h);
        const auto g_following = w99_sumo_blend_gate_lt<C>(dvs, sdvo, h_v) * w99_sumo_blend_gate_lt<C>(gap, sdxo, h);
        const auto rest = 1.0f - g_emergency;
        const auto w_closing = rest * g_closing;
        const auto rest2 = rest * (1.0f - g_closing);
        const auto w_following = rest2 * g_following;
        const auto w_free = rest2 * (1.0f - g_following);
        auto a = g_emergency * a_emergency + w_closing * a_closing + w_following * a_following + w_free * a_free;
        a = std::min(a, p.cc8);
        a = std::min(a, (w99_sumo::v0 - speed) / dt);
        a = std::max(a, -w99_sumo::emergency_decel);
        a = std::max(a, -speed / dt);
        return a;
    }

    template <comparison_policy C>
    [[nodiscard]] static auto step(float gap, float dv, float speed, float v_leader, float a_leader, state& st,
                                   const params<float>& p, const settings& s,
                                   float step_dt) noexcept -> float
    {
        // In-place update of the model's state, which the replay carries from step to step.
        const auto a = acceleration<C>(gap, dv, speed, v_leader, a_leader, st.a_prev, p, s, step_dt);
        st.a_prev = a;
        return a;
    }
};

static_assert(stateful_model<w99_sumo_blend>);

} // namespace car_following
