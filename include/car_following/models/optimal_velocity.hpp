// The optimal velocity model of Bando, Hasebe, Nakayama, Shibata and Sugiyama (1995, "Dynamical model of traffic
// congestion and numerical simulation", Physical Review E 51, equations 1 and 2, page 1036), in the form of Helbing
// and Tilch (1998, "Generalized force model of traffic dynamics", arXiv cond-mat/9806243, equations 7 to 9, page 2):
//     dv/dt = kappa (V(s) - v),   V(s) = V1 + V2 tanh(C1 s - C2),
// with s the gap net of the leader's length (Helbing and Tilch, equation 9) and a dimensional V. No delay and no
// switch.
//
// V(s) is floored at zero through the comparison policy, which makes the model's kink at V's zero visible to the
// policy's counts. A value that is not a number passes through the floor unchanged.
//
// Equilibrium: s = (artanh((v - V1) / V2) + C2) / C1, single-valued for max(0, V(0)) < v < V1 + V2, with
// V(0) = V1 - V2 tanh(C2). Two cases follow from the sign of V(0).
// - V(0) < 0, as at the defaults, where V(0) = -0.50 m/s and V reaches zero at a gap of 2.32 m: the floor makes every
//   gap from zero up to V's zero an equilibrium at zero speed, so the spacing is interval-valued at v = 0.
// - V(0) >= 0: the floor never acts at a gap of zero or more, and behind a stopped leader the follower does not stop
//   at a positive gap: with V(0) > 0 it drives into the leader, a collision, and with V(0) = 0 it stops only as the gap
//   reaches zero.
// Behind a leader at or above V1 + V2, 14.66 m/s at the defaults, no gap gives the leader's speed, the follower falls
// behind, and the following is unbounded.
//
// The defaults are Helbing and Tilch's values fitted to city traffic in Stuttgart (page 2): kappa = 0.85 1/s,
// V1 = 6.75 m/s, V2 = 7.91 m/s, C1 = 0.13 1/m and C2 = 1.57. The bounds are wide.
#pragma once

#include "../guard.hpp"
#include "../model.hpp"

#include <algorithm>
#include <cmath>

namespace car_following {

// The value type is T, so that the optimal velocity's coefficients can keep their names, V1 and V2.
template <class T>
struct optimal_velocity_params {
    [[=bound{0.1f, 5.0f}, =initial{0.85f}]] T kappa;
    [[=bound{0.0f, 20.0f}, =initial{6.75f}]] T V1;
    [[=bound{0.5f, 20.0f}, =initial{7.91f}]] T V2;
    [[=bound{0.01f, 1.0f}, =initial{0.13f}]] T C1;
    [[=bound{0.0f, 5.0f}, =initial{1.57f}]] T C2;
};

struct optimal_velocity {
    template <class T>
    using params = optimal_velocity_params<T>;
    static constexpr std::string_view name = "OVM";

    // The optimal velocity V(s), equation 8 of Helbing and Tilch, floored at zero.
    template <comparison_policy C>
    [[nodiscard]] static auto optimal_speed(const float gap, const params<float>& p) noexcept -> float
    {
        return floor_at<C>(p.V1 + p.V2 * std::tanh(p.C1 * gap - p.C2), 0.0f);
    }

    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const float gap, const float /*dv*/, const float speed,
                                           const params<float>& p, const settings& /*unused*/) noexcept -> float
    {
        return p.kappa * (optimal_speed<C>(gap, p) - speed);
    }

    // The gap in equilibrium at speed v, for max(0, V(0)) < v < V1 + V2.
    [[nodiscard]] static auto equilibrium_gap(const float v, const params<float>& p) noexcept -> float
        pre(v > std::max(0.0f, p.V1 - p.V2 * std::tanh(p.C2)) && v < p.V1 + p.V2)
    {
        return (std::atanh((v - p.V1) / p.V2) + p.C2) / p.C1;
    }
};

static_assert(stateless_model<optimal_velocity>);
static_assert(parameter_count<optimal_velocity::params> == 5);

} // namespace car_following
