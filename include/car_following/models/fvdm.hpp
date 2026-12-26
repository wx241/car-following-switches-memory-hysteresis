// The full velocity difference model and its two reduced forms.
//
// The optimal velocity is v_max (tanh(gap - d_c) + tanh(d_c)) / (1 + tanh(d_c)), and the acceleration is
// alpha (v_opt - v) plus lambda times the leader's speed less the follower's. The reduced forms fix lambda at 0.7266,
// and then alpha at 0.0868. Alpha's upper bound is 5.
#pragma once

#include "../model.hpp"

#include <cmath>

namespace car_following {

namespace detail {

[[nodiscard]] inline auto fvdm_optimal_velocity(float gap, float v_max, float d_c) noexcept -> float
{
    const auto tanh_dc = std::tanh(d_c);
    return v_max * (std::tanh(gap - d_c) + tanh_dc) / (1.0f + tanh_dc);
}

} // namespace detail

template <class V>
struct fvdm_params {
    [[=bound{0.05f, 5.0f}, =initial{2.0f}]] V alpha;
    [[=bound{0.0f, 3.0f}, =initial{1.0f}]] V lambda;
    [[=bound{10.0f, 40.0f}, =initial{33.3f}]] V v_max;
    [[=bound{1.0f, 50.0f}, =initial{25.0f}]] V d_c;
};

template <class V>
struct fvdm_r_params {
    [[=bound{0.05f, 5.0f}, =initial{2.0f}]] V alpha;
    [[=bound{10.0f, 40.0f}, =initial{33.3f}]] V v_max;
    [[=bound{1.0f, 50.0f}, =initial{25.0f}]] V d_c;
};

template <class V>
struct fvdm_r2_params {
    [[=bound{10.0f, 40.0f}, =initial{33.3f}]] V v_max;
    [[=bound{1.0f, 50.0f}, =initial{25.0f}]] V d_c;
};

struct fvdm {
    template <class V>
    using params = fvdm_params<V>;
    static constexpr std::string_view name = "FVDM";

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(float gap, float dv, float speed, const params<float>& p,
                                           const settings& /*unused*/) noexcept -> float
    {
        const auto v_opt = detail::fvdm_optimal_velocity(gap, p.v_max, p.d_c);
        const auto delta_v = -dv;
        return p.alpha * (v_opt - speed) + p.lambda * delta_v;
    }
};

struct fvdm_r {
    template <class V>
    using params = fvdm_r_params<V>;
    static constexpr std::string_view name = "FVDM_r";
    static constexpr float lambda_fixed = 0.7266f;

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(float gap, float dv, float speed, const params<float>& p,
                                           const settings& /*unused*/) noexcept -> float
    {
        const auto v_opt = detail::fvdm_optimal_velocity(gap, p.v_max, p.d_c);
        const auto delta_v = -dv;
        return p.alpha * (v_opt - speed) + lambda_fixed * delta_v;
    }
};

struct fvdm_r2 {
    template <class V>
    using params = fvdm_r2_params<V>;
    static constexpr std::string_view name = "FVDM_r2";
    static constexpr float alpha_fixed = 0.0868f;
    static constexpr float lambda_fixed = 0.7266f;

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(float gap, float dv, float speed, const params<float>& p,
                                           const settings& /*unused*/) noexcept -> float
    {
        const auto v_opt = detail::fvdm_optimal_velocity(gap, p.v_max, p.d_c);
        const auto delta_v = -dv;
        return alpha_fixed * (v_opt - speed) + lambda_fixed * delta_v;
    }
};

static_assert(stateless_model<fvdm> && stateless_model<fvdm_r> && stateless_model<fvdm_r2>);

} // namespace car_following
