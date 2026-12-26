// The base formulation of Wiedemann 99, and the parameters every Wiedemann 99 formulation shares.
//
// The source of the formulation is Chaudhari, Srinivasan, Chilukuri, Treiber and Okhrin (2022), Transportation Research
// Record 2676(1): the four cases on page 725 and equations 1 to 6 for the regimes, equations 7 to 9 for free driving,
// 12 and 13 for closing, and 17 and 18 for emergency, read as w99_chaudhari.hpp reads them, with its floor on the
// acceleration, minus the speed over the model's own step. The accelerations differ from the paper's in two regimes. In
// following, the acceleration is zero where the paper returns cc7 or -cc7 by the sign of the previous acceleration, so
// the follower keeps its speed and the model stores nothing. In emergency, the deceleration above cc0 is at least cc7,
// the minimum that SUMO's formulation has, unless the floor is smaller. So a follower too close to its leader brakes
// also when the two speeds are equal.
//
// Behind a leader at a steady speed v above zero, a follower at the same speed keeps its gap if the gap lies between
// cc0 + cc1 v and cc0 + cc1 v + cc2, the two ends left out, and at no other gap. Behind a leader that stands still, a
// follower that stands still stays at any gap below cc0 + cc2.
//
// The speed difference is the follower's speed less the leader's.
//
// The bounds are those of Wiedemann (1974) and of the model's developer; the defaults are published ones (Lownes and
// Machemehl 2006, Fellendorf and Vortisch 2010).
#pragma once

#include "../model.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>

namespace car_following {

template <class V>
struct w99_params {
    [[=bound{0.5f, 3.0f}, =initial{1.5f}]] V cc0;
    [[=bound{0.5f, 3.0f}, =initial{0.9f}]] V cc1;
    [[=bound{1.0f, 8.0f}, =initial{4.0f}]] V cc2;
    [[=bound{-20.0f, -2.0f}, =initial{-8.0f}]] V cc3;
    [[=bound{-1.0f, -0.1f}, =initial{-0.35f}]] V cc4;
    [[=bound{0.1f, 1.0f}, =initial{0.35f}]] V cc5;
    [[=bound{0.0f, 20.0f}, =initial{11.44f}]] V cc6;
    [[=bound{0.1f, 1.0f}, =initial{0.25f}]] V cc7;
    [[=bound{1.0f, 5.0f}, =initial{3.5f}]] V cc8;
    [[=bound{0.5f, 3.0f}, =initial{1.5f}]] V cc9;
};

// The Wiedemann 99 box without cc9, which SUMO's formulation fixes (models/w99_sumo.hpp).
template <class V>
struct w99_params_without_cc9 {
    [[=bound{0.5f, 3.0f}, =initial{1.5f}]] V cc0;
    [[=bound{0.5f, 3.0f}, =initial{0.9f}]] V cc1;
    [[=bound{1.0f, 8.0f}, =initial{4.0f}]] V cc2;
    [[=bound{-20.0f, -2.0f}, =initial{-8.0f}]] V cc3;
    [[=bound{-1.0f, -0.1f}, =initial{-0.35f}]] V cc4;
    [[=bound{0.1f, 1.0f}, =initial{0.35f}]] V cc5;
    [[=bound{0.0f, 20.0f}, =initial{11.44f}]] V cc6;
    [[=bound{0.1f, 1.0f}, =initial{0.25f}]] V cc7;
    [[=bound{1.0f, 5.0f}, =initial{3.5f}]] V cc8;
};

// The second box is the first without its last member, which reflection checks.
static_assert([] consteval {
    constexpr auto& full = parameter_bounds<w99_params>;
    constexpr auto& cut = parameter_bounds<w99_params_without_cc9>;
    for (std::size_t i = 0; i < cut.size(); ++i) {
        if (full[i].lower != cut[i].lower || full[i].upper != cut[i].upper) {
            return false;
        }
    }
    return cut.size() + 1 == full.size();
}());

struct w99 {
    template <class V>
    using params = w99_params<V>;
    static constexpr std::string_view name = "W99";
    // The model's own step, by which the floor on the acceleration divides the speed, at every rate and sub-step.
    static constexpr float own_step = 0.1f;

    // The model stores nothing. The empty state makes the replay pass the leader's speed and acceleration.
    struct state {};

    struct regime_result {
        w99_regime regime;
        float acceleration;
    };

    [[nodiscard]] static auto initial_state(float /*a0*/) noexcept -> state
    {
        return {};
    }

    // The regime and acceleration before the floor on speed.
    template <comparison_policy C>
    [[nodiscard]] static auto classify(float gap, float dv, float speed, float a_leader, float v_slow,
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
            return {w99_regime::following, 0.0f};
        }
        if (C::gt(gap, p.cc0)) {
            const auto braking = std::max(-0.5f * dv * dv / (gap - p.cc0) + a_leader, b_min);
            return {w99_regime::emergency, std::min(braking, -p.cc7)};
        }
        return {w99_regime::emergency, b_min};
    }

    template <comparison_policy C>
    [[nodiscard]] static auto classify_and_accelerate(float gap, float dv, float speed, float v_leader, float a_leader,
                                                      const params<float>& p) noexcept -> regime_result
    {
        auto r = classify<C>(gap, dv, speed, a_leader, std::min(speed, v_leader), p);
        r.acceleration = std::max(r.acceleration, -speed / own_step);
        return r;
    }

    // The replay's step is accepted and ignored, since the floor on the acceleration uses the model's own step.
    template <comparison_policy C>
    [[nodiscard]] static auto step(float gap, float dv, float speed, float v_leader, float a_leader, state& /*st*/,
                                   const params<float>& p, const settings& /*unused*/,
                                   float /*step_dt*/) noexcept -> float
    {
        return classify_and_accelerate<C>(gap, dv, speed, v_leader, a_leader, p).acceleration;
    }
};

static_assert(stateful_model<w99>);

} // namespace car_following
