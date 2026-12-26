// SUMO's Wiedemann 99 with gates, written once over the value type for the gradient library.
//
// The same formulation as models/w99_sumo_blend.hpp, except that the gate on the sign of the held acceleration always
// has a tenth of the width, and that every quantity has the value type T, a float, a double or a dual number. The
// leader's speed and acceleration come from the record and stay floats, entering as constants. The order and types of
// every operation are fixed, since they decide the last bit of a dual's derivatives. Included by gradient.hpp, after
// the gates.
#pragma once

#include <limits>

namespace car_following::gradient {

// The distance thresholds sdxc, sdxo and sdxv and the speed thresholds sdvc and sdvo.
template <class T>
struct sumo_thresholds {
    T sdxc, sdxo, sdxv, sdvc, sdvo;
};

template <comparison_policy C, class T>
[[nodiscard]] auto sumo_thresholds_of(const T& gap, const T& dvs, const T& speed, float v_leader, const T& vl,
                                      const T& al, const T* p, float h) -> sumo_thresholds<T>
{
    const auto& cc0 = p[0];
    const auto& cc1 = p[1];
    const auto h_v = 0.1f * h;
    const auto h_a = 0.1f * h;
    auto sdxc = cc0;
    if (C::gt(v_leader, 0.0f)) {
        const auto not_first = 1.0f - gate_le<C>(T{0.0f}, dvs, h_v);
        const auto not_second = 1.0f - gate_lt<C>(al, T{1.0f}, h_a);
        const auto p_follower = 1.0f - not_first * not_second;
        const auto v_slower = p_follower * speed + (1.0f - p_follower) * vl;
        sdxc = cc0 + cc1 * tmax(T{0.0f}, v_slower);
    }
    const auto sdxo = sdxc + p[2];
    const auto sdxv = sdxo + p[3] * (dvs - p[4]);
    const auto sdv = p[6] * gap * gap / 10000.0f;
    const auto sdvc = C::gt(speed, 0.0f) ? p[4] - sdv : T{0.0f};
    const auto sdvo = sdv + p[5] * gate_lt<C>(p[5], vl, h_v);
    return {sdxc, sdxo, sdxv, sdvc, sdvo};
}

// The emergency regime's acceleration, with the collision guard over the replay's step dt.
template <comparison_policy C, class T>
[[nodiscard]] auto sumo_emergency(const T& gap, const T& dvs, const T& speed, float v_leader, const T& al,
                                  const T& sdvo, const T* p, float h, float dt) -> T
{
    const auto& cc0 = p[0];
    const auto& cc7 = p[7];
    const auto h_v = 0.1f * h;
    const auto w_guard = gate_lt<C>(gap - speed * dt, cc0 * w99_sumo::collision_min_gap_factor, h);
    const auto a_guard = w_guard * (-speed / dt);
    if (!C::gt(v_leader, 0.0f)) {
        return a_guard;
    }
    const auto floor = -10.0f + 0.5f * tsqrt(speed);
    const auto bound = [&](const T& a) { return tmin(-cc7, tmax(a, floor)); };
    const auto denom = cc0 - gap;
    T a_far;
    if (C::gt(h, 0.0f)) {
        a_far = bound(tmin(al + dvs * dvs / tmin(denom, T{-0.1f * h}), T{0.0f}));
    } else {
        a_far = C::lt(denom, 0.0f) ? bound(tmin(al + dvs * dvs / denom, T{0.0f})) : floor;
    }
    const auto a_close = bound(tmin(al + 0.5f * (dvs - sdvo), T{0.0f}));
    const auto w_far = gate_lt<C>(cc0, gap, h);
    const auto a_near = w_far * a_far + (1.0f - w_far) * a_close;
    const auto w_closing_in = gate_lt<C>(dvs, T{0.0f}, h_v);
    return w_closing_in * a_near + (1.0f - w_closing_in) * bound(a_guard);
}

// The free regime's acceleration.
template <comparison_policy C, class T>
[[nodiscard]] auto sumo_free(const T& gap, const T& dvs, const T& speed, const sumo_thresholds<T>& t, const T* p,
                             float h) -> T
{
    const auto a_max = p[8] + w99_sumo::cc9_fixed * tmin(speed, T{22.22f}) + 0.5f;
    const auto near_o = tmax(t.sdxo - gap, T{C::gt(h, 0.0f) ? 0.1f * h : std::numeric_limits<float>::min()});
    const auto w_inside = gate_lt<C>(gap, t.sdxo, h);
    const auto a_free_in = w_inside * tmin(dvs * dvs / near_o, a_max) + (1.0f - w_inside) * a_max;
    return gate_lt<C>(t.sdxc, gap, h) * a_free_in;
}

// SUMO's finalizeSpeed over the replay's step dt.
template <class T>
[[nodiscard]] auto sumo_finalize(T a, const T& speed, const T* p, float dt) -> T
{
    a = tmin(a, p[8]);
    a = tmin(a, (w99_sumo::v0 - speed) / dt);
    a = tmax(a, T{-w99_sumo::emergency_decel});
    a = tmax(a, -speed / dt);
    return a;
}

// The acceleration, from the gap, the speed difference, the speed, the leader's recorded speed and acceleration, and
// the held acceleration, at the gates' width h and the replay's step dt.
template <comparison_policy C, class T>
[[nodiscard]] auto sumo_acc(const T& gap, const T& dv, const T& speed, float v_leader, float a_leader,
                            const T& a_prev, const T* p, float h, float dt) -> T
{
    const auto& cc7 = p[7];
    const auto h_v = 0.1f * h;
    const auto dvs = -dv;
    const T vl{v_leader};
    const T al{a_leader};
    const auto t = sumo_thresholds_of<C>(gap, dvs, speed, v_leader, vl, al, p, h);
    const auto a_emergency = sumo_emergency<C>(gap, dvs, speed, v_leader, al, t.sdvo, p, h, dt);
    const auto a_closing = 0.5f * dvs * dvs / tmin(t.sdxc - gap - 0.1f, T{-0.1f});
    const auto w_down = gate_le<C>(a_prev, T{0.0f}, 0.1f * h);
    const auto a_following = w_down * tmin(a_prev, -cc7) + (1.0f - w_down) * tmax(a_prev, cc7);
    const auto a_free = sumo_free<C>(gap, dvs, speed, t, p, h);
    const auto g_emergency = gate_lt<C>(dvs, t.sdvo, h_v) * gate_le<C>(gap, t.sdxc, h);
    const auto g_closing = gate_lt<C>(dvs, t.sdvc, h_v) * gate_lt<C>(gap, t.sdxv, h);
    const auto g_following = gate_lt<C>(dvs, t.sdvo, h_v) * gate_lt<C>(gap, t.sdxo, h);
    const auto w_emergency = g_emergency;
    const auto rest = 1.0f - g_emergency;
    const auto w_closing = rest * g_closing;
    const auto rest2 = rest * (1.0f - g_closing);
    const auto w_following = rest2 * g_following;
    const auto w_free = rest2 * (1.0f - g_following);
    const auto a = w_emergency * a_emergency + w_closing * a_closing + w_following * a_following + w_free * a_free;
    return sumo_finalize(a, speed, p, dt);
}

} // namespace car_following::gradient
