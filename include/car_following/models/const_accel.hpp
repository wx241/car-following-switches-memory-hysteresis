// A follower that keeps a constant acceleration, the simplest model and a reference for the others.
#pragma once

#include "../model.hpp"

namespace car_following {

template <class V>
struct const_accel_params {
    [[=bound{-2.0f, 2.0f}, =initial{0.0f}]] V a0;
};

struct const_accel {
    template <class V>
    using params = const_accel_params<V>;
    static constexpr std::string_view name = "ConstAccel";

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(float /*gap*/, float /*dv*/, float /*speed*/, const params<float>& p,
                                           const settings& /*unused*/) noexcept -> float
    {
        return p.a0;
    }
};

static_assert(stateless_model<const_accel>);

} // namespace car_following
