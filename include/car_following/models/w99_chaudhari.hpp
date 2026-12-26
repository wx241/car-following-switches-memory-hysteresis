// Wiedemann 99 in the equations of Chaudhari and colleagues.
//
// The source is Chaudhari, Srinivasan, Chilukuri, Treiber and Okhrin (2022), Transportation Research Record 2676(1),
// in its unmodified form: the regime conditions are the four cases on page 725, the thresholds are equations 1 to 6,
// and the accelerations are the paper's "existing" equations on page 726, 7 to 9 for free driving, 12 and 13 for
// closing, the following rule, and 17 and 18 for emergency. The speed difference is the follower's speed less the
// leader's, as in the paper, and cc6 is divided by 17000, as in equations 4 and 5.
//
// It departs from the paper in three places. Equation 6 is printed as SDV = CC5 + (DX - SDX) / CC3; with CC3 negative,
// that threshold falls as the gap grows while the paper's Figure 1 draws it rising, so the sign here is the one that
// agrees with the figure, SDV = CC5 - (DX - SDX) / CC3. The four cases leave two situations unassigned: a gap at or
// below CC0 with a speed difference at or above OPDV is given the maximum deceleration, and a gap between ABX and SDX
// with the speed difference exactly at OPDV falls through to following. Equation 2's slower vehicle's speed is read as
// the smaller of the two speeds. The paper integrates with the Beeman scheme and a reaction time; this model runs in
// a forward Euler replay with no delay, like every other model here.
//
// The regime of following holds only the sign of the previous acceleration, returning cc7 or -cc7 by it. The floor on
// the acceleration, minus the speed over a step, uses the model's own step of 0.1 s, `own_step`, at every frame rate
// and every sub-step, and not the step the replay takes.
#pragma once

#include "w99.hpp"

#include <algorithm>
#include <cmath>

namespace car_following {

struct w99_chaudhari {
    template <class V>
    using params = w99_params<V>;
    static constexpr std::string_view name = "W99Chaudhari";
    // The model's own step, by which the floor on the acceleration divides the speed, at every rate and sub-step.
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

    // The regime and acceleration before the floor on speed.
    template <comparison_policy C>
    [[nodiscard]] static auto classify(float gap, float dv, float speed, float a_leader, float a_prev, float v_slow,
                                       const params<float>& p) noexcept -> regime_result
    {
        const auto abx = p.cc0 + p.cc1 * v_slow;
        const auto sdx = abx + p.cc2;
        const auto k6 = p.cc6 / 17000.0f * (gap * gap);
        const auto cldv = p.cc5 + k6;
        const auto opdv = p.cc4 - k6;
        const auto sdv = p.cc5 - (gap - sdx) / p.cc3;
        const auto b_min = -10.0f + std::sqrt(speed);

        if ((C::ge(gap, sdx) && C::le(dv, sdv)) || C::lt(dv, opdv)) {
            const auto b_max = C::le(speed, 22.22f) ? p.cc8 - (p.cc8 - p.cc9) * speed / 22.22f : p.cc9;
            return {w99_regime::free, C::gt(gap, abx) ? b_max : 0.0f};
        }
        if (C::ge(gap, sdx)) {
            return {w99_regime::closing, std::max(-0.5f * dv * dv / (gap - abx), b_min)};
        }
        if (C::gt(gap, abx)) {
            if (C::gt(dv, cldv)) {
                return {w99_regime::closing, std::max(-0.5f * dv * dv / (gap - abx), b_min)};
            }
            return {w99_regime::following, C::le(a_prev, 0.0f) ? -p.cc7 : p.cc7};
        }
        if (C::gt(gap, p.cc0)) {
            return {w99_regime::emergency, std::max(-0.5f * dv * dv / (gap - p.cc0) + a_leader, b_min)};
        }
        return {w99_regime::emergency, b_min};
    }

    template <comparison_policy C>
    [[nodiscard]] static auto classify_and_accelerate(float gap, float dv, float speed, float v_leader, float a_leader,
                                                      float a_prev, const params<float>& p) noexcept -> regime_result
    {
        auto r = classify<C>(gap, dv, speed, a_leader, a_prev, std::min(speed, v_leader), p);
        r.acceleration = std::max(r.acceleration, -speed / own_step);
        return r;
    }

    // The replay's step is accepted and ignored, since the floor on the acceleration uses the model's own step.
    template <comparison_policy C>
    [[nodiscard]] static auto step(float gap, float dv, float speed, float v_leader, float a_leader, state& st,
                                   const params<float>& p, const settings& /*unused*/,
                                   float /*step_dt*/) noexcept -> float
    {
        // In-place update of the model's state, which the replay carries from step to step.
        const auto r = classify_and_accelerate<C>(gap, dv, speed, v_leader, a_leader, st.a_prev, p);
        st.a_prev = r.acceleration;
        return r.acceleration;
    }
};

static_assert(stateful_model<w99_chaudhari>);

} // namespace car_following
