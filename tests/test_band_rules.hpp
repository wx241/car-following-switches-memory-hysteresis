// Tests of the four rules that share one band of spacings, of their gradients and of their loops.
#pragma once

#include "runner.hpp"

#include "../src/band_rules/band_replay.hpp"
#include "../src/rate_test/models.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numbers>
#include <vector>

namespace car_following::testing {

namespace band_test {

namespace band = spacing_band;
using band_rules::point;

// s0, T1, w and the fourth parameter, each exact in single precision.
inline constexpr auto usual = point{2.0, 1.0, 0.5, 1.5};

// An episode behind a leader whose speed varies, made up here.
[[nodiscard]] inline auto wavy_episode(const std::size_t n) -> Episode
{
    auto ep = Episode{};
    ep.header.episode_id = 1;
    ep.header.n_frames = static_cast<std::int32_t>(n);
    ep.header.L_leader = 5.0f;
    auto x = 30.0;
    for (std::size_t k = 0; k < n; ++k) {
        const auto t = 0.1 * static_cast<double>(k);
        const auto v = 10.0 + 2.5 * std::sin(0.35 * t) + 1.5 * std::sin(0.13 * t + 1.0);
        ep.frames.push_back({.frame_id = static_cast<std::int32_t>(k),
                             .x_leader = static_cast<float>(x),
                             .v_leader = static_cast<float>(v),
                             .x_follower = 0.0f,
                             .v_follower = 11.0f});
        x += 0.1 * v;
    }
    return ep;
}

template <class F>
void for_each_rule(F&& f)
{
    template for (constexpr auto r : band::rules) {
        constexpr auto R = [:r:];
        f.template operator()<R>();
    }
}

} // namespace band_test

// The rule adapted from Newell agrees with the coasting band of the test of hysteresis, whose far edge has the time gap T2.
struct test_band_newell_is_coasting_band {
    static constexpr auto name = "band rules: the rule adapted from Newell is the coasting band";

    static void run(checker& c)
    {
        namespace band = spacing_band;
        const auto p = band::make_params<band::rule::newell>(band_test::usual);
        const auto q = rate_test::coasting_band_params<float>{
            .s0 = 2.0f, .T1 = 1.0f, .T2 = 1.5f, .tau = 1.5f, .v_cap = band::speed_cap};
        auto worst = 0.0;
        for (auto gap = -1.0; gap < 60.0; gap += 0.25) {
            for (auto v = 0.0; v < 32.0; v += 0.5) {
                const auto a = band::acceleration<band::rule::newell>(gap, v, p);
                const auto b = rate_test::coasting_band::acceleration<plain>(gap, v, q);
                worst = nan_max(worst, std::abs(a - b));
            }
        }
        c.expect_near(worst, 0.0, 1e-12, "largest difference of the accelerations");
    }
};

// The acceleration just outside each edge: zero in the two rules without a jump, and the known jump in the others.
struct test_band_jumps_at_edges {
    static constexpr auto name = "band rules: the jumps at the edges";

    static void run(checker& c)
    {
        namespace band = spacing_band;
        constexpr auto jumps = std::array{0.0, 0.5, 0.0, band_test::usual[3]};
        constexpr auto nearby = 1e-9;
        band_test::for_each_rule([&]<band::rule R>() {
            const auto p = band::make_params<R>(band_test::usual);
            const auto jump = jumps[static_cast<std::size_t>(R)];
            for (const auto v : {0.5, 8.0, 29.0}) {
                const auto near_edge = p.s0 + p.T1 * v;
                const auto far_edge = p.s0 + (p.T1 + p.w) * v;
                c.expect_near(band::acceleration<R>(near_edge - nearby, v, p), -jump, 1e-8, "below the near edge");
                c.expect_near(band::acceleration<R>(far_edge + nearby, v, p), jump, 1e-8, "beyond the far edge");
                c.expect(band::acceleration<R>(0.5 * (near_edge + far_edge), v, p) == 0.0, "inside the band");
            }
        });
    }
};

// The gradient equals the central difference where no comparison changes, and it is exactly zero along s0, T1 and w in
// the sudden push. The value with the gradient equals the value without it.
struct test_band_gradient {
    static constexpr auto name = "band rules: the gradient of the objective";

    static void run(checker& c)
    {
        namespace band = spacing_band;
        const auto ep = band_test::wavy_episode(400);
        const auto truth = band_rules::point{2.5, 1.2, 0.4, 1.3};
        band_test::for_each_rule([&]<band::rule R>() {
            auto observed = std::vector<double>(ep.frames.size());
            const auto s = band_rules::simulate<R>(ep, truth, observed);
            c.expect(s.finite && s.frames_beyond > 0 && s.frames_below > 0, "the follower crosses both edges");
            const auto r = band_rules::objective_with_gradient<R>(ep, observed, band_test::usual);
            c.expect(r.value == band_rules::objective<R>(ep, observed, band_test::usual), "one value from both");
            for (std::size_t i = 0; i < band::dimension; ++i) {
                if (R == band::rule::sudden_push && i < 3) {
                    c.expect(r.gradient[i] == 0.0, "zero along a parameter that enters only comparisons");
                    continue;
                }
                constexpr auto d = 1e-7;
                auto up = band_test::usual;
                auto down = band_test::usual;
                up[i] += d;
                down[i] -= d;
                const auto slope = (band_rules::objective<R>(ep, observed, up)
                                    - band_rules::objective<R>(ep, observed, down)) / (2.0 * d);
                c.expect_near(r.gradient[i], slope, 1e-3 * (1.0 + std::abs(slope)),
                              std::format("rule {}, parameter {}", static_cast<int>(R), i));
            }
        });
    }
};

// Behind a leader that changes its speed slowly, every rule traces a loop of area w (v2^2 - v1^2) / 2.
struct test_band_loop_area {
    static constexpr auto name = "band rules: one loop area for the four rules";

    static void run(checker& c)
    {
        namespace band = spacing_band;
        const auto expected = band_test::usual[2] * (20.0 * 20.0 - 10.0 * 10.0) / 2.0;
        band_test::for_each_rule([&]<band::rule R>() {
            const auto ratio = band_rules::loop_area<R>(band_test::usual, {10.0, 20.0, 2400.0, 0.0125}) / expected;
            c.expect_near(ratio, 1.0, 0.01, std::format("rule {}", static_cast<int>(R)));
            c.note(std::format("rule {}: {:.5f} of the area", static_cast<int>(R), ratio));
        });
    }
};

} // namespace car_following::testing
