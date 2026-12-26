// Tests of Bando's optimal velocity model: against the full velocity difference model with lambda = 0 and the same
// optimal velocity, its equilibrium formula, its floor, and settling behind a leader at constant speed.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/models/fvdm.hpp"
#include "car_following/models/optimal_velocity.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <string_view>

namespace car_following::testing {

struct test_ovm_matches_fvdm {
    static constexpr std::string_view name = "OVM: the full velocity difference model with lambda = 0, same V";

    static auto run(checker& c) -> void
    {
        // The library's FVDM has V(s) = v_max (tanh(s - d_c) + tanh(d_c)) / (1 + tanh(d_c)), which is Helbing and
        // Tilch's form with C1 = 1, C2 = d_c, V1 = v_max tanh(d_c) / (1 + tanh(d_c)) and V2 = v_max / (1 + tanh(d_c)).
        const auto f = fvdm_params<float>{.alpha = 0.85f, .lambda = 0.0f, .v_max = 30.0f, .d_c = 2.0f};
        const auto t = std::tanh(f.d_c);
        const auto o = optimal_velocity_params<float>{
            .kappa = f.alpha, .V1 = f.v_max * t / (1.0f + t), .V2 = f.v_max / (1.0f + t), .C1 = 1.0f, .C2 = f.d_c};
        auto worst = 0.0f;
        for (auto i = 0; i <= 120; ++i) {
            const auto gap = 0.5f * static_cast<float>(i);
            for (const auto speed : {0.0f, 5.0f, 15.0f, 29.0f}) {
                for (const auto dv : {-3.0f, 0.0f, 4.0f}) {
                    const auto a_ovm = optimal_velocity::acceleration<plain>(gap, dv, speed, o, settings{});
                    const auto a_fvdm = fvdm::acceleration<plain>(gap, dv, speed, f, settings{});
                    worst = nan_max(worst, std::abs(a_ovm - a_fvdm) / (1.0f + std::abs(a_fvdm)));
                }
            }
        }
        c.expect(worst < 1e-5f, std::format("largest relative difference of the accelerations {}", worst));
        // The replays are compared where the slope of V stays below 1 / 0.1 s, so that forward Euler is stable and a
        // difference in the last bit is not amplified: a leader at 27 +- 1.5 m/s, followed at about 3.1 m.
        const auto leader = oscillating_leader{.x0 = leader_start_for_gap(3.1f), .v_mean = 27.0f, .amplitude = 1.5f,
                                               .omega = 0.25f};
        const auto episode = synthetic_episode(leader, 1200, 27.0f);
        const auto r_ovm = replay_episode<optimal_velocity>(episode, o, settings{});
        const auto r_fvdm = replay_episode<fvdm>(episode, f, settings{});
        auto worst_gap = 0.0f;
        for (std::size_t k = 0; k < r_ovm.s_sim.size(); ++k) {
            worst_gap = nan_max(worst_gap, std::abs(r_ovm.s_sim[k] - r_fvdm.s_sim[k]));
        }
        c.expect(worst_gap < 1e-3f, std::format("largest difference of the replays' gaps {} m", worst_gap));
    }
};

struct test_ovm_equilibrium {
    static constexpr std::string_view name = "OVM: the equilibrium formula, the floor, and settling behind a leader";

    static auto run(checker& c) -> void
    {
        const auto p = make_parameters<optimal_velocity_params, float>(parameter_defaults<optimal_velocity_params>);
        for (const auto v : {2.0f, 5.0f, 10.0f, 14.0f}) {
            const auto gap = optimal_velocity::equilibrium_gap(v, p);
            c.expect_near(optimal_velocity::optimal_speed<plain>(gap, p), v, 1e-4, std::format("V(s(v)) = v at {}", v));
        }
        // V's zero, from Helbing and Tilch's V(s) = 0, outside the equilibrium formula's range, which excludes v = 0.
        const auto zero_gap = (std::atanh(-p.V1 / p.V2) + p.C2) / p.C1;
        c.expect(p.V1 - p.V2 * std::tanh(p.C2) < 0.0f, "V(0) is negative at the defaults");
        c.expect_near(zero_gap, 2.3205, 1e-3, "V(s) reaches zero at a gap of 2.32 m");
        c.expect(optimal_velocity::optimal_speed<plain>(zero_gap - 0.5f, p) == 0.0f, "V(s) is floored below it");
        c.expect(optimal_velocity::optimal_speed<plain>(zero_gap + 0.5f, p) > 0.0f, "and positive above it");
        c.expect(optimal_velocity::acceleration<plain>(1.0f, 0.0f, 0.0f, p, settings{}) == 0.0f,
                 "a stopped follower at a gap below the zero of V(s) is in equilibrium");
        for (const auto v : {5.0f, 10.0f}) {
            const auto gap = optimal_velocity::equilibrium_gap(v, p);
            const auto leader = constant_speed_leader{.x0 = leader_start_for_gap(gap + 5.0f), .v = v};
            const auto run = replay_episode<optimal_velocity>(synthetic_episode(leader, 1500, v), p, settings{});
            c.expect_near(run.s_sim.back(), gap, 0.01, std::format("settles at the equilibrium gap of {} m/s", v));
            c.expect_near(run.v_sim.back(), v, 1e-3, std::format("settles at {} m/s", v));
        }
    }
};

} // namespace car_following::testing
