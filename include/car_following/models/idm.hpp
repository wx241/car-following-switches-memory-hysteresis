// The intelligent driver model (Treiber, Hennecke and Helbing 2000), with the acceleration exponent fixed at 4.
//
// The bounds are those of Montanino and Punzo (2015).
#pragma once

#include "../model.hpp"

#include <cmath>

namespace car_following {

// The value type is V, so that the time headway can keep its name, T, which the output files use.
template <class V>
struct idm_params {
    [[=bound{21.7f, 30.7f}, =initial{33.3f}]] V v0;
    [[=bound{0.1f, 3.0f}, =initial{2.0f}]] V s0;
    [[=bound{0.1f, 3.0f}, =initial{1.5f}]] V T;
    [[=bound{0.5f, 4.0f}, =initial{1.4f}]] V a;
    [[=bound{0.5f, 2.5f}, =initial{2.0f}]] V b;
};

struct idm {
    template <class V>
    using params = idm_params<V>;
    static constexpr std::string_view name = "IDM";

    // The desired gap s*, which the threshold variant also uses.
    [[nodiscard]] static auto desired_gap(float dv, float speed, const params<float>& p) noexcept -> float
    {
        return p.s0 + speed * p.T + speed * dv / (2.0f * std::sqrt(p.a * p.b));
    }

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(float gap, float dv, float speed, const params<float>& p,
                                           const settings& /*unused*/) noexcept -> float
    {
        const auto s_star = desired_gap(dv, speed, p);
        const auto v_ratio = speed / p.v0;
        const auto v_term = v_ratio * v_ratio * v_ratio * v_ratio;  // (v/v0)^4
        const auto s_term = (s_star / gap) * (s_star / gap);        // (s*/gap)^2
        return p.a * (1.0f - v_term - s_term);
    }
};

static_assert(stateless_model<idm>);
static_assert(parameter_names<idm::params>[2] == "T");

} // namespace car_following
