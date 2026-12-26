// Wiedemann 99 as SUMO implements it, made deterministic.
//
// The source is SUMO's `MSCFModel_W99::followSpeed`, with the bounds of `MSCFModel::finalizeSpeed`, read in 2026 from
// SUMO's main branch. It departs from SUMO as follows: SUMO's two random draws are replaced by their midpoints, cc6 is
// divided by 10000, the acceleration is capped at cc8, the deceleration at 9 m/s^2 and the speed at v0 = 33.3 m/s, and
// cc9 is fixed at 1.5, where it has no effect.
//
// The state is the previous acceleration, which the regime of following holds. With `settings::w99_sumo_memoryless`,
// that regime returns cc7 when the leader is faster and -cc7 otherwise, holding nothing.
#pragma once

#include "w99.hpp"

#include <algorithm>
#include <cmath>

namespace car_following {

struct w99_sumo {
    template <class V>
    using params = w99_params_without_cc9<V>;
    static constexpr std::string_view name = "W99Sumo";
    static constexpr float v0 = 33.3f;
    static constexpr float cc9_fixed = 1.5f;
    static constexpr float emergency_decel = 9.0f;
    static constexpr float collision_min_gap_factor = 0.1f;
    // The step of 0.1 s at which an arm that holds the model's step fixed runs the terms that divide by the step, the
    // collision guard and the bounds of finalizeSpeed, whatever step the replay takes.
    static constexpr float own_step = 0.1f;

    struct state {
        float a_prev;
    };

    struct regime_result {
        w99_regime regime;
        float acceleration;
    };

    [[nodiscard]] static auto initial_state(float a0) noexcept -> state
    {
        return {a0};
    }

    // The thresholds of SUMO's computeThresholds, with sdxc, sdxo and sdxv the distances and sdvc and sdvo the speed
    // differences. dvs is SUMO's speed difference, the leader's speed less the follower's.
    struct thresholds {
        float sdxc, sdxo, sdxv, sdvc, sdvo;
    };

    template <comparison_policy C>
    [[nodiscard]] static auto compute_thresholds(float gap, float dvs, float speed, float v_leader, float a_leader,
                                                 const params<float>& p) noexcept -> thresholds
    {
        auto sdxc = p.cc0;
        if (C::gt(v_leader, 0.0f)) {
            const auto v_slower = (C::ge(dvs, 0.0f) || C::lt(a_leader, 1.0f)) ? speed : v_leader;
            sdxc = p.cc0 + p.cc1 * std::max(0.0f, v_slower);
        }
        const auto sdxo = sdxc + p.cc2;
        const auto sdxv = sdxo + p.cc3 * (dvs - p.cc4);
        const auto sdv = p.cc6 * gap * gap / 10000.0f;
        const auto sdvc = C::gt(speed, 0.0f) ? p.cc4 - sdv : 0.0f;
        const auto sdvo = C::gt(v_leader, p.cc5) ? sdv + p.cc5 : sdv;
        return {sdxc, sdxo, sdxv, sdvc, sdvo};
    }

    // Decelerate to increase the distance.
    template <comparison_policy C>
    [[nodiscard]] static auto emergency(float gap, float dvs, float speed, float v_leader, float a_leader, float sdvo,
                                        const params<float>& p, float step_dt) noexcept -> float
    {
        auto a = 0.0f;
        if (C::lt(gap - speed * step_dt, p.cc0 * collision_min_gap_factor)) {
            a = -speed / step_dt;
        }
        if (C::gt(v_leader, 0.0f)) {
            if (C::lt(dvs, 0.0f)) {
                a = C::gt(gap, p.cc0) ? std::min(a_leader + dvs * dvs / (p.cc0 - gap), 0.0f)
                                      : std::min(a_leader + 0.5f * (dvs - sdvo), 0.0f);
            }
            a = C::gt(a, -p.cc7) ? -p.cc7 : std::max(a, -10.0f + 0.5f * std::sqrt(speed));
        }
        return a;
    }

    // Keep the distance: hold the previous acceleration at a size of at least cc7, or, without memory, take cc7 by
    // the sign of the speed difference.
    template <comparison_policy C>
    [[nodiscard]] static auto following(float dvs, float a_prev, const params<float>& p, const settings& s) noexcept
        -> float
    {
        if (s.w99_sumo_memoryless) {
            return C::gt(dvs, 0.0f) ? p.cc7 : -p.cc7;
        }
        return C::le(a_prev, 0.0f) ? std::min(a_prev, -p.cc7) : std::max(a_prev, p.cc7);
    }

    template <comparison_policy C>
    [[nodiscard]] static auto free_driving(float gap, float dvs, float speed, float sdxc, float sdxo,
                                           const params<float>& p) noexcept -> float
    {
        auto a = 0.0f;
        if (C::gt(gap, sdxc)) {
            const auto a_max = p.cc8 + cc9_fixed * std::min(speed, 22.22f) + 0.5f;
            a = C::lt(gap, sdxo) ? std::min(dvs * dvs / (sdxo - gap), a_max) : a_max;
        }
        return a;
    }

    // SUMO's finalizeSpeed.
    [[nodiscard]] static auto finalize(float a, float speed, const params<float>& p, float step_dt) noexcept -> float
    {
        a = std::min(a, p.cc8);
        a = std::min(a, (v0 - speed) / step_dt);
        a = std::max(a, -emergency_decel);
        a = std::max(a, -speed / step_dt);
        return a;
    }

    template <comparison_policy C>
    [[nodiscard]] static auto classify_and_accelerate(float gap, float dv, float speed, float v_leader, float a_leader,
                                                      float a_prev, const params<float>& p, const settings& s,
                                                      float step_dt) noexcept -> regime_result
    {
        const auto dvs = -dv;
        const auto t = compute_thresholds<C>(gap, dvs, speed, v_leader, a_leader, p);
        auto r = regime_result{};
        if (C::lt(dvs, t.sdvo) && C::le(gap, t.sdxc)) {
            r = {w99_regime::emergency, emergency<C>(gap, dvs, speed, v_leader, a_leader, t.sdvo, p, step_dt)};
        } else if (C::lt(dvs, t.sdvc) && C::lt(gap, t.sdxv)) {
            // The gap exceeds sdxc here, so the denominator is below -0.1.
            r = {w99_regime::closing, 0.5f * dvs * dvs / (t.sdxc - gap - 0.1f)};
        } else if (C::lt(dvs, t.sdvo) && C::lt(gap, t.sdxo)) {
            r = {w99_regime::following, following<C>(dvs, a_prev, p, s)};
        } else {
            r = {w99_regime::free, free_driving<C>(gap, dvs, speed, t.sdxc, t.sdxo, p)};
        }
        r.acceleration = finalize(r.acceleration, speed, p, step_dt);
        return r;
    }

    template <comparison_policy C>
    [[nodiscard]] static auto step(float gap, float dv, float speed, float v_leader, float a_leader, state& st,
                                   const params<float>& p, const settings& s,
                                   float step_dt) noexcept -> float
    {
        // In-place update of the model's state, which the replay carries from step to step.
        const auto r = classify_and_accelerate<C>(gap, dv, speed, v_leader, a_leader, st.a_prev, p, s, step_dt);
        st.a_prev = r.acceleration;
        return r.acceleration;
    }
};

static_assert(stateful_model<w99_sumo>);

} // namespace car_following
