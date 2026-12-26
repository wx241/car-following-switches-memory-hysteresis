// The intelligent driver model with one switch: a drop in acceleration while the gap is below the desired gap.
//
// The drop is 3.585 m/s^2. At `settings::idm_step_width` = 0 it is a hard switch on gap < s*, and above 0 the logistic
// gate of the blended Wiedemann models.
#pragma once

#include "idm.hpp"
#include "w99_blend.hpp"

namespace car_following {

struct idm_step {
    template <class V>
    using params = idm_params<V>;
    static constexpr std::string_view name = "IDMStep";
    static constexpr float jump = 3.585f;

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(float gap, float dv, float speed, const params<float>& p,
                                           const settings& s) noexcept -> float
    {
        const auto s_star = idm::desired_gap(dv, speed, p);
        const auto h = s.idm_step_width;
        const auto inside = C::eq(h, 0.0f) ? (C::lt(gap, s_star) ? 1.0f : 0.0f) : w99_gate((s_star - gap) / h);
        return idm::acceleration<C>(gap, dv, speed, p, s) - jump * inside;
    }
};

static_assert(stateless_model<idm_step>);

} // namespace car_following
