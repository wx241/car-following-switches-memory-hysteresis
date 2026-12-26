// Tests of the base formulation of Wiedemann 99 and of its version with smoothed thresholds: known accelerations in
// each regime, the range of gaps at which a follower rests, and the agreement of the scalar and the vector kernels and
// of the smoothed version at zero width.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/models/w99.hpp"
#include "car_following/models/w99_blend.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay.hpp"
#include "car_following/replay_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <string_view>

namespace car_following::testing {

namespace detail {

// What a kernel of Wiedemann 99 reads at one step.
struct w99_inputs {
    float gap, speed, v_leader, a_leader;
};

[[nodiscard]] inline auto w99_defaults() -> w99_params<float>
{
    return make_parameters<w99_params, float>(parameter_defaults<w99_params>);
}

template <class M>
[[nodiscard]] auto w99_acceleration(const w99_inputs& in, const w99_params<float>& p, const settings& s) -> float
{
    auto state = M::initial_state(0.0f);
    return M::template step<plain>(in.gap, in.speed - in.v_leader, in.speed, in.v_leader, in.a_leader, state, p, s,
                                   test_frame_interval);
}

// The first lane of the vector kernel, with the same inputs in every lane.
template <class M>
[[nodiscard]] auto w99_lane_acceleration(const w99_inputs& in, const w99_params<float>& p, const settings& s) -> float
{
    const auto lanes = w99_params<f32x8>{f32x8{p.cc0}, f32x8{p.cc1}, f32x8{p.cc2}, f32x8{p.cc3}, f32x8{p.cc4},
                                         f32x8{p.cc5}, f32x8{p.cc6}, f32x8{p.cc7}, f32x8{p.cc8}, f32x8{p.cc9}};
    return vector_kernel<M>::template step<plain>(f32x8{in.gap}, f32x8{in.speed - in.v_leader}, f32x8{in.speed},
                                                  f32x8{in.v_leader}, f32x8{in.a_leader}, f32x8{0.0f}, lanes, s,
                                                  f32x8{test_frame_interval})[0];
}

[[nodiscard]] inline auto w99_random_params(uniform_draws& uniform) -> w99_params<float>
{
    constexpr auto bounds = parameter_bounds<w99_params>;
    auto values = std::array<float, parameter_count<w99_params>>{};
    for (std::size_t j = 0; j < values.size(); ++j) {
        values[j] = bounds[j].lower + (bounds[j].upper - bounds[j].lower) * static_cast<float>(uniform());
    }
    return make_parameters<w99_params, float>(values);
}

// A state from below cc0 to far beyond the range of gaps, a third of them at equal speeds and some at rest.
[[nodiscard]] inline auto w99_random_inputs(uniform_draws& uniform) -> w99_inputs
{
    const auto speed = std::max(0.0f, 32.0f * static_cast<float>(uniform()) - 2.0f);
    const auto difference = 8.0f * static_cast<float>(uniform()) - 4.0f;
    const auto v_leader = (uniform() < 1.0 / 3.0) ? speed : std::max(0.0f, speed - difference);
    return {.gap = 120.0f * static_cast<float>(uniform()) - 2.0f, .speed = speed, .v_leader = v_leader,
            .a_leader = 6.0f * static_cast<float>(uniform()) - 3.0f};
}

} // namespace detail

struct test_w99_known_accelerations {
    static constexpr std::string_view name = "W99: known accelerations in each regime";

    static auto run(checker& c) -> void
    {
        // At the defaults and 20 m/s, the range of gaps runs from 19.5 to 23.5 m.
        const auto p = detail::w99_defaults();
        const auto b_min = -10.0 + std::sqrt(20.0);
        const auto expect = [&](const detail::w99_inputs& in, const double want, const std::string_view what) {
            c.expect_near(detail::w99_acceleration<w99>(in, p, settings{}), want, 1e-4, what);
        };
        expect({21.0f, 20.0f, 20.0f, 0.0f}, 0.0, "following at the leader's speed");
        expect({21.0f, 20.2f, 20.0f, 0.0f}, 0.0, "following, slightly faster than the leader");
        expect({21.0f, 19.9f, 20.0f, 0.0f}, 0.0, "following, slightly slower than the leader");
        expect({21.0f, 20.0f, 20.0f, 2.0f}, 0.0, "following an accelerating leader");
        expect({20.5f, 21.2f, 20.0f, 0.0f}, -0.72, "closing inside the range: -1.44 / (2 * 1)");
        expect({19.6f, 23.0f, 20.0f, 0.0f}, -10.0 + std::sqrt(23.0), "closing at the near edge, at the floor");
        expect({24.0f, 30.0f, 20.0f, 0.0f}, -10.0 + std::sqrt(30.0), "closing beyond the range, at the floor");
        expect({30.5f, 30.6f, 30.0f, 0.0f}, 0.0, "following, where cc6 raises the threshold of closing above 0.6");
        expect({21.0f, 18.0f, 20.0f, 0.0f}, 3.5 - 2.0 * 18.0 / 22.22, "inside the range of a leader driving away");
        expect({15.0f, 17.0f, 20.0f, 0.0f}, 0.0, "too close to a leader driving away");
        expect({29.5f, 24.0f, 20.0f, 0.0f}, -0.8, "closing beyond the range: -16 / (2 * 10)");
        expect({60.0f, 20.0f, 20.0f, 0.0f}, 3.5 - 2.0 * 20.0 / 22.22, "free driving");
        expect({60.0f, 25.0f, 25.0f, 0.0f}, 1.5, "free driving above 22.22 m/s");
        expect({15.0f, 20.0f, 20.0f, 0.0f}, -0.25, "too close at the leader's speed");
        expect({15.0f, 20.0f, 20.0f, 2.0f}, -0.25, "too close to an accelerating leader");
        expect({11.5f, 24.0f, 20.0f, -1.0f}, -1.8, "too close and faster: -16 / (2 * 10) - 1");
        expect({1.0f, 20.0f, 20.0f, 0.0f}, b_min, "within the standstill gap");
        expect({1.0f, 0.0f, 0.0f, 0.0f}, 0.0, "standing still within the standstill gap");
        expect({1.0f, 0.2f, 0.2f, 0.0f}, -2.0, "the floor at the speed over the model's own step");
    }
};

struct test_w99_faster_never_accelerates {
    static constexpr std::string_view name = "W99: a faster follower never accelerates inside the range";

    static auto run(checker& c) -> void
    {
        auto uniform = uniform_draws{};
        auto worst = -1.0f;
        auto below = -1.0f;
        for (auto i = 0; i < 20000; ++i) {
            const auto p = detail::w99_random_params(uniform);
            const auto v_leader = 30.0f * static_cast<float>(uniform());
            const auto speed = v_leader + 0.001f + 5.0f * static_cast<float>(uniform());
            const auto abx = p.cc0 + p.cc1 * v_leader;
            const auto a_leader = 6.0f * static_cast<float>(uniform()) - 3.0f;
            const auto within = abx + p.cc2 * (0.001f + 0.998f * static_cast<float>(uniform()));
            const auto too_close = p.cc0 + (abx - p.cc0) * 0.999f * static_cast<float>(uniform());
            worst = nan_max(worst, detail::w99_acceleration<w99>({within, speed, v_leader, a_leader}, p, settings{}));
            const auto braking = detail::w99_acceleration<w99>({too_close, speed, v_leader, a_leader}, p, settings{});
            below = nan_max(below, braking + std::min(p.cc7, speed / w99::own_step));
        }
        c.expect(worst <= 0.0f, std::format("largest acceleration inside the range {} m/s^2", worst));
        c.expect(below <= 0.0f, std::format("largest acceleration below the range, plus cc7, {} m/s^2", below));
    }
};

struct test_w99_rest_range {
    static constexpr std::string_view name = "W99: a follower rests from cc0 + cc1 v to cc2 further, and nowhere else";

    static auto run(checker& c) -> void
    {
        auto uniform = uniform_draws{};
        for (auto i = 0; i < 50; ++i) {
            const auto p = detail::w99_random_params(uniform);
            const auto v = 3.0f + 25.0f * static_cast<float>(uniform());
            const auto abx = p.cc0 + p.cc1 * v;
            for (const auto gap : {abx + 0.05f, abx + 0.5f * p.cc2, abx + p.cc2 - 0.05f}) {
                c.expect(largest_move(gap, v, p) < 0.02f, std::format("rests at {} m, range from {} m", gap, abx));
            }
            const auto sdx = abx + p.cc2;
            for (const auto gap : {p.cc0 + 0.4f * (abx - p.cc0), abx - 0.05f, sdx + 0.05f, sdx + 5.0f}) {
                c.expect(largest_move(gap, v, p) > 0.05f, std::format("leaves {} m, range from {} m", gap, abx));
            }
        }
    }

    // The largest change of the gap in 30 s behind a leader at the follower's own steady speed.
    static auto largest_move(const float gap, const float v, const w99_params<float>& p) -> float
    {
        const auto leader = constant_speed_leader{leader_start_for_gap(gap), v};
        const auto r = replay_episode<w99>(synthetic_episode(leader, 301, v), p, settings{});
        auto largest = 0.0f;
        for (const auto s : r.s_sim) {
            largest = nan_max(largest, std::abs(s - gap));
        }
        return largest;
    }
};

struct test_w99_kernels_agree {
    static constexpr std::string_view name = "W99: scalar, vector and smoothed kernels agree at zero width";

    static auto run(checker& c) -> void
    {
        auto uniform = uniform_draws{};
        const auto hard = settings{};
        auto smooth = settings{};
        smooth.w99_blend_width = 0.5f;
        auto vector = 0.0f;
        auto blend = 0.0f;
        auto blend_vector = 0.0f;
        auto smooth_vector = 0.0f;
        for (auto i = 0; i < 100000; ++i) {
            const auto p = detail::w99_random_params(uniform);
            const auto in = detail::w99_random_inputs(uniform);
            const auto a = detail::w99_acceleration<w99>(in, p, hard);
            const auto b = detail::w99_acceleration<w99_blend>(in, p, smooth);
            vector = nan_max(vector, std::abs(detail::w99_lane_acceleration<w99>(in, p, hard) - a));
            blend = nan_max(blend, std::abs(detail::w99_acceleration<w99_blend>(in, p, hard) - a));
            blend_vector = nan_max(blend_vector, std::abs(detail::w99_lane_acceleration<w99_blend>(in, p, hard) - a));
            const auto lane = detail::w99_lane_acceleration<w99_blend>(in, p, smooth);
            smooth_vector = nan_max(smooth_vector, std::abs(lane - b));
        }
        c.expect(vector <= 0.0f, std::format("vector against scalar {}", vector));
        c.expect(blend <= 0.0f, std::format("smoothed at zero width against scalar {}", blend));
        c.expect(blend_vector <= 0.0f, std::format("smoothed vector at zero width against scalar {}", blend_vector));
        c.expect(smooth_vector < 1e-3f, std::format("smoothed vector against smoothed scalar {}", smooth_vector));
    }
};

struct test_w99_blend_smooths_edges {
    static constexpr std::string_view name = "W99 with smoothed thresholds: no jump at the two edges of the range";

    static auto run(checker& c) -> void
    {
        const auto p = detail::w99_defaults();
        auto s = settings{};
        s.w99_blend_width = 0.5f;
        constexpr auto step = 0.0001f;
        for (const auto speed : {19.5f, 20.0f, 20.5f, 22.0f}) {
            auto hard = 0.0f;
            auto smooth = 0.0f;
            for (auto i = 0; i < 200000; ++i) {
                const auto here = detail::w99_inputs{10.0f + step * static_cast<float>(i), speed, 20.0f, 0.0f};
                const auto next = detail::w99_inputs{here.gap + step, speed, 20.0f, 0.0f};
                hard = nan_max(hard, std::abs(detail::w99_acceleration<w99>(next, p, settings{})
                                              - detail::w99_acceleration<w99>(here, p, settings{})));
                smooth = nan_max(smooth, std::abs(detail::w99_acceleration<w99_blend>(next, p, s)
                                                  - detail::w99_acceleration<w99_blend>(here, p, s)));
            }
            c.expect(hard > 0.2f, std::format("largest step of the hard model at {} m/s: {}", speed, hard));
            c.expect(smooth < 0.05f, std::format("largest step of the smoothed model at {} m/s: {}", speed, smooth));
        }
    }
};

} // namespace car_following::testing
