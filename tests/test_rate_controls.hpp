// Tests of the test of equilibria and hysteresis on its controls, whose answers are known in closed form: the optimal
// velocity model and the matching band in the first part; the loops of the optimal velocity model, both bands and
// Laval and Leclercq's model in the second; a uniform ring; the replay behind a recorded leader; and every comparison
// of the controls' kernels reached through the comparison policy.
#pragma once

#include "counting_policy.hpp"
#include "runner.hpp"
#include "test_rate_pieces.hpp"

#include "../src/rate_test/arms.hpp"
#include "../src/rate_test/part1.hpp"
#include "../src/rate_test/part1_run.hpp"
#include "../src/rate_test/part2_run.hpp"
#include "../src/rate_test/part3.hpp"
#include "../src/rate_test/part4.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <numbers>
#include <string_view>
#include <vector>

namespace car_following::testing {

// Every start of one memory state at a speed of the first part.
template <rate::arm A, class C = plain>
[[nodiscard]] auto rate_part1_speed(const std::size_t speed_index) -> std::vector<rate::start_record>
{
    auto w = rate::part1_workspace{};
    const auto p = rate::control_values<A::template params>();
    auto out = std::vector<rate::start_record>{};
    for (const auto& s : rate::starts_at(speed_index, rate::memory_start{})) {
        out.push_back(rate::run_start<A, C>(p, s, w));
    }
    return out;
}

// The tolerances of these tests are conventions of the tests: 0.1 m for a final spacing, which the controls reach to
// rounding after 3,600 s; 2, 5 and 10 percent against a closed form, which the step and the bins move by less; and
// 0.1 s for the time of a peak, a frame.
struct test_rate_ovm_single_valued {
    static constexpr std::string_view name = "rate test: every start of the optimal velocity model ends at s0 + T v";

    static auto run(checker& c) -> void
    {
        for (const auto i : {std::size_t{0}, std::size_t{6}, std::size_t{12}}) {
            const auto v = rate::part1_speeds[i];
            auto worst = 0.0;
            auto collided = false;
            for (const auto& r : rate_part1_speed<rate::ovm_arm>(i)) {
                const auto& last = r.steps.back();
                worst = std::max(worst, std::abs(last.window.final_spacing - (2.0 + v)));
                collided = collided || last.counts.collided;
            }
            c.expect(!collided && worst < 0.1,
                     std::format("{} m/s: the largest distance of a final spacing from s0 + T v is {}", v, worst));
        }
    }
};

struct test_rate_matching_band_interval {
    static constexpr std::string_view name = "rate test: the matching band keeps every start inside its band";

    static auto run(checker& c) -> void
    {
        for (const auto i : {std::size_t{0}, std::size_t{7}, std::size_t{12}}) {
            const auto v = rate::part1_speeds[i];
            const auto lo = 2.0 + 1.0 * v;
            const auto hi = 2.0 + 1.5 * v;
            auto inside_kept = true;
            auto others_inside = true;
            for (const auto& r : rate_part1_speed<rate::matching_band_arm>(i)) {
                const auto began_inside = r.spec.start < 40 && r.spec.spacing >= lo && r.spec.spacing <= hi;
                const auto ended = r.steps.back().window.final_spacing;
                c.expect(r.steps.back().k == 16, "the last step is k = 16");
                inside_kept = inside_kept && (!began_inside || std::abs(ended - r.spec.spacing) <= 0.1);
                others_inside = others_inside && (began_inside || (ended >= lo - 1e-6 && ended <= hi + 1e-6));
            }
            c.expect(inside_kept, std::format("{} m/s: every start inside the band ends within 0.1 m of its start", v));
            c.expect(others_inside, std::format("{} m/s: every other start ends inside the band", v));
        }
    }
};

[[nodiscard]] inline auto rate_config(const double v_max, const double v_min, const double period) -> rate::leader_config
{
    return {45, v_max, v_min, 12, period};
}

// A few replicates, which the controls need, since their replicates differ by rounding only.
inline constexpr auto rate_test_replication = rate::replication{4, 6};

template <rate::arm A>
[[nodiscard]] auto rate_area(const double v_max, const double v_min, const double period, const std::size_t k) -> double
{
    const auto r = rate::run_cosine<A>(rate::control_values<A::template params>(), rate_config(v_max, v_min, period), k,
                                       rate_test_replication, nullptr);
    return r.pairs.area;
}

struct test_rate_ovm_lag {
    static constexpr std::string_view name = "rate test: the optimal velocity model's loop is tau T 2 pi^2 r^2 / P";

    static auto run(checker& c) -> void
    {
        for (const auto period : {320.0, 1280.0}) {
            const auto a = rate_area<rate::ovm_arm>(20.0, 10.0, period, 4);
            const auto expected = 0.4 * 1.0 * 2.0 * std::numbers::pi * std::numbers::pi * 25.0 / period;
            c.expect(std::abs(a / expected - 1.0) < 0.02, std::format("P = {}: area {}, closed form {}", period, a,
                                                                      expected));
        }
    }
};

struct test_rate_band_loops {
    static constexpr std::string_view name = "rate test: the loops of the two bands against their closed forms";

    static auto run(checker& c) -> void
    {
        const auto coasting = rate_area<rate::coasting_band_arm>(20.0, 10.0, 1280.0, 4);
        c.expect(std::abs(coasting / 75.0 - 1.0) < 0.10, std::format("coasting band, 10 to 20 m/s: {}", coasting));
        const auto low = rate_area<rate::coasting_band_arm>(8.0, 2.0, 640.0, 4);
        c.expect(std::abs(low / 15.0 - 1.0) < 0.10, std::format("coasting band, 2 to 8 m/s: {}", low));
        const auto matching = rate_area<rate::matching_band_arm>(20.0, 10.0, 1280.0, 16);
        const auto expected = -(0.5) * (400.0 - 2.25 * 100.0) / (2.0 * 1.5);
        c.expect(std::abs(matching / expected - 1.0) < 0.05, std::format("matching band, 10 to 20 m/s: {} against {}",
                                                                         matching, expected));
        const auto small = rate_area<rate::matching_band_arm>(20.0, 14.0, 1280.0, 16);
        c.expect(std::abs(small) < 0.05, std::format("matching band, 14 to 20 m/s, has no loop: {}", small));
    }
};

struct test_rate_laval_leclercq {
    static constexpr std::string_view name = "rate test: Laval and Leclercq's excursion and its loop";

    static auto run(checker& c) -> void
    {
        // Behind a constant leader the model holds eta = 1, at the spacing d_N + tau_N v.
        const auto p = rate::control_values<rate::laval_leclercq_params>();
        const auto still = rate::run_steady<rate::laval_leclercq_arm>(p, 0, 8, 4, 1, rate::replication{3, 2});
        c.expect(std::abs(still.pairs.area) < 1e-9 && still.own_range_spacing < 1e-9,
                 "no loop and no movement behind a constant leader");
        c.expect(std::isnan(still.own.period) && still.own.periods == 0, "no period of its own behind it");
        // One triggered excursion lasts 2 alpha / eps = 30 s.
        auto run = rate::follower_run<rate::laval_leclercq_arm, double>{
            p, {}, rate::profile_leader<double>(rate::cosine_profile{20.0, 19.0, 1280.0, 10.0}, 4), 4, 0.0,
            rate::start_by_spacing<double>{27.0, 20.0}};
        auto peak = 1.0;
        auto peak_time = 0.0;
        run.advance(rate::steps_in(60, 4), [&](const rate::trajectory_sample<double>& s) {
            if (run.model_state().eta > peak) {
                peak = run.model_state().eta;
                peak_time = s.t;
            }
        });
        c.expect(run.model_state().triggers == 1, std::format("{} trigger in 60 s", run.model_state().triggers));
        // alpha is 0.3f widened to double, so the peak is 1.3 within single precision.
        c.expect(std::abs(peak - 1.3) < 1e-6 && std::abs(peak_time - 25.0) < 0.1,
                 std::format("eta peaks at {} at {} s, 1 + alpha 15 s after the trigger at 10 s expected", peak,
                             peak_time));
        c.expect(run.model_state().eta == 1.0, "eta returns to 1 after the excursion");
        // At k = 16 the area of 25,000 bins against the exact area by quadrature from the same leader, 8.342 and
        // 8.737 m^2/s at 640 and 1,280 s for 10 to 20 m/s. The raw loop must agree too.
        for (const auto [period, area] : std::array{std::pair{640.0, 8.342}, std::pair{1280.0, 8.737}}) {
            const auto r = rate::run_cosine<rate::laval_leclercq_arm>(p, rate_config(20.0, 10.0, period), 16,
                                                                      rate::replication{3, 2}, nullptr);
            c.expect(r.bins == 25000, std::format("P = {}: {} bins", period, r.bins));
            c.expect(std::abs(r.pairs.area / area - 1.0) < 0.05,
                     std::format("P = {}: the area is {}, exactly {}", period, r.pairs.area, area));
            c.expect(std::abs(r.raw_median_area / area - 1.0) < 0.05,
                     std::format("P = {}: the raw loop is {}", period, r.raw_median_area));
        }
    }
};

// The period and the orbit area of an oscillation of the follower's own, from a made-up path.
struct test_rate_own_oscillation {
    static constexpr std::string_view name = "rate test: the period and the orbit area of an own oscillation";

    static auto run(checker& c) -> void
    {
        constexpr auto dt = 0.01;
        auto s = std::vector<double>{};
        auto v = std::vector<double>{};
        for (std::size_t i = 0; i < 100000; ++i) {
            const auto theta = 2.0 * std::numbers::pi * static_cast<double>(i) * dt / 25.0;
            s.push_back(30.0 - 0.6 * std::sin(theta));
            v.push_back(15.0 + 0.5 * std::cos(theta));
        }
        const auto o = rate::own_oscillation_of<plain>(s, v, dt);
        c.expect_near(o.period, 25.0, 0.02, "the period of 25 s");
        c.expect_near(o.orbit_area, std::numbers::pi * 0.6 * 0.5, 1e-3, "the orbit area pi A_s A_v");
        c.expect(o.periods == 39, std::format("{} whole periods in 1,000 s", o.periods));
    }
};

struct test_rate_ring {
    static constexpr std::string_view name = "rate test: a uniform ring stays uniform, and Edie's cells add up";

    static auto run(checker& c) -> void
    {
        const auto ring = rate::ring_spec{"A", std::vector<float>(20, 5.0f)};
        const auto r = rate::run_ring<rate::ovm_arm>(rate::control_values<rate::linear_ovm_params>(), ring);
        c.expect(!r.collided, "no collision");
        // The equilibrium speed of the ring's gap of 8 m is 6 m/s.
        const auto worst = std::ranges::max(r.speed_std);
        c.expect(worst < 1e-3 && std::abs(r.mean_speed[3] - 6.0) < 1e-3,
                 std::format("largest standard deviation {}, mean speed {}", worst, r.mean_speed[3]));
        auto distance = 0.0;
        auto time = 0.0;
        for (const auto& row : r.cells) {
            for (const auto& cell : row) {
                distance += cell.distance;
                time += cell.time;
                c.expect(std::abs(cell.distance / cell.time - 6.0) < 1e-3, "flow over density is the speed");
            }
        }
        c.expect(std::abs(time - 20.0 * 300.0) < 1e-6, std::format("the cars spend {} s in the cells", time));
        c.expect(std::abs(distance - 20.0 * 300.0 * 6.0) < 1.0, std::format("the cars travel {} m", distance));
    }
};

struct test_rate_recorded_replay {
    static constexpr std::string_view name = "rate test: the replay behind a recorded leader, with a clamped start";

    static auto run(checker& c) -> void
    {
        const auto p = rate::control_values<rate::linear_ovm_params>();
        const auto ep = rate_episode(400, 6.0f, -0.3f);
        const auto r = rate::replay_recorded<rate::ovm_arm>(p, ep);
        c.expect(r.clamped_start && r.speed[0] == 0.0f, "a negative first speed starts at zero and is counted");
        c.expect(!r.collided && !std::isnan(r.speed.back()), "the replay reaches the last frame");
        // At the last frame the follower is close to the leader's speed of a time tau T earlier.
        c.expect(std::abs(r.gap.back() - (2.0f + 1.0f * r.speed.back())) < 1.5f,
                 std::format("the gap {} follows the speed {}", r.gap.back(), r.speed.back()));
        const auto ok = rate::replay_recorded<rate::ovm_arm>(p, rate_episode(400, 6.0f, 5.0f));
        c.expect(!ok.clamped_start && ok.speed[0] == 5.0f, "a positive first speed is kept");
    }
};

struct test_rate_comparisons_through_policy {
    static constexpr std::string_view name = "rate test: the controls' comparisons go through the policy";

    static auto run(checker& c) -> void
    {
        outcomes().clear();
        static_cast<void>(rate_part1_speed<rate::ovm_arm, counting>(12));
        static_cast<void>(rate_part1_speed<rate::matching_band_arm, counting>(12));
        static_cast<void>(rate_part1_speed<rate::coasting_band_arm, counting>(12));
        static_cast<void>(rate_part1_speed<rate::matching_band_arm, counting>(0));
        static_cast<void>(rate_part1_speed<rate::coasting_band_arm, counting>(0));
        static_cast<void>(rate_part1_speed<rate::ovm_arm, counting>(0));
        static_cast<void>(rate::run_cosine<rate::laval_leclercq_arm, counting>(
            rate::control_values<rate::laval_leclercq_params>(), rate_config(20.0, 10.0, 80.0), 1,
            rate::replication{3, 2}, nullptr));
        auto places = std::size_t{0};
        for (const auto& [place, counts] : outcomes()) {
            if (!place.file.ends_with("models.hpp") || place.file.find("rate_test") == std::string::npos) {
                continue;
            }
            ++places;
            c.expect(counts.taken > 0 && counts.not_taken > 0,
                     std::format("models.hpp line {} column {}: {} taken, {} not", place.line, place.column,
                                 counts.taken, counts.not_taken));
        }
        c.expect(places >= 12, std::format("{} places of the controls' kernels were counted", places));
        outcomes().clear();
    }
};

} // namespace car_following::testing
