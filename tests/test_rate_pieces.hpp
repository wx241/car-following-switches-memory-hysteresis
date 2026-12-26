// Tests of the pieces of the test of equilibria and hysteresis: the leaders' sequences against their closed forms, the
// sequences of starts, leaders and jobs, the window's statistics, the steps in each regime over the window, the sign
// of the loop area, the binning and the pair areas against closed forms, the file of records, the reader of the file
// of vectors, the wrapper with the sign only, and the loop's float instance against the library's replay, bit for
// bit, on synthetic episodes.
#pragma once

#include "runner.hpp"

#include "../src/rate_test/check.hpp"
#include "../src/rate_test/jobs.hpp"
#include "../src/rate_test/leaders.hpp"
#include "../src/rate_test/part1.hpp"
#include "../src/rate_test/part1_run.hpp"
#include "../src/rate_test/part2.hpp"
#include "../src/rate_test/records.hpp"
#include "../src/rate_test/vectors.hpp"
#include "../src/rate_test/window.hpp"

#include "car_following/episode.hpp"
#include "car_following/models/w99.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_substep_simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <numbers>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace rate = rate_test;

// A recorded-looking episode: a leader whose speed swings about a mean, and a follower 20 m behind at the leader's
// speed a second earlier. The first follower speed is set apart, so that a test can make it negative.
[[nodiscard]] inline auto rate_episode(const std::size_t frames, const float mean, const float first_speed)
    -> Episode
{
    auto ep = Episode{};
    ep.header = {7, 1, 2, 1, 0, static_cast<std::int32_t>(frames), 4.5f, 4.5f};
    for (std::size_t f = 0; f < frames; ++f) {
        const auto t = rate::frame_seconds * static_cast<double>(f);
        const auto v = mean + 2.0 * std::sin(0.3 * t);
        const auto x = 100.0 + mean * t - 2.0 / 0.3 * (std::cos(0.3 * t) - 1.0);
        const auto vf = (f == 0) ? static_cast<double>(first_speed) : mean + 2.0 * std::sin(0.3 * (t - 1.0));
        const auto xf = x - 20.0 - 4.5;
        ep.frames.push_back({static_cast<std::int32_t>(f), static_cast<float>(x), static_cast<float>(v),
                             static_cast<float>(xf), static_cast<float>(vf), 20.0f, static_cast<float>(vf - v)});
    }
    return ep;
}

struct test_rate_cosine_leader {
    static constexpr std::string_view name = "rate test: the cosine leader's sequence against its closed form";

    static auto run(checker& c) -> void
    {
        const auto profile = rate::cosine_profile{20.0, 10.0, 320.0, 317.25};
        const auto k = std::size_t{16};
        const auto dt = rate::step_of<double>(16);
        auto worst_v = 0.0;
        auto worst_x = 0.0;
        auto worst_a = 0.0;
        auto previous = 20.0;
        auto j = std::size_t{0};
        for (const auto block : rate::profile_leader<double>(profile, k)) {
            for (const auto& s : block) {
                const auto t = static_cast<double>(j) * dt;
                const auto tau = t - 317.25;
                const auto omega = 2.0 * std::numbers::pi / 320.0;
                const auto v = (t < 317.25) ? 20.0 : 15.0 + 5.0 * std::cos(omega * tau);
                const auto x = (t < 317.25) ? 20.0 * t
                                            : 20.0 * 317.25 + 15.0 * tau + 5.0 / omega * std::sin(omega * tau);
                const auto a = (j == 0) ? 0.0 : (v - previous) / dt;
                worst_v = nan_max(worst_v, std::abs(s.v - v));
                worst_x = nan_max(worst_x, std::abs(s.x - x));
                worst_a = nan_max(worst_a, std::abs(static_cast<double>(s.a) - a));
                c.expect(s.t == t, "the sample's time is its index times the step");
                previous = v;
                ++j;
            }
            if (j >= 3 * rate::leader_block_size + 7 || j > 160 * 1000) {
                break;
            }
        }
        c.expect(worst_v < 1e-12 && worst_x < 1e-9 && worst_a < 1e-5,
                 std::format("largest differences: speed {}, position {}, acceleration {}", worst_v, worst_x, worst_a));
        c.expect(j >= 3 * rate::leader_block_size, "the sequence goes on across blocks");
    }
};

struct test_rate_position_is_integral {
    static constexpr std::string_view name = "rate test: the cosine leader's position is the integral of its speed";

    static auto run(checker& c) -> void
    {
        const auto p = rate::cosine_profile{8.0, 2.0, 20.0, 300.0};
        auto worst = 0.0;
        for (auto t = 0.0; t < 400.0; t += 0.37) {
            const auto h = 1e-4;
            const auto derivative = (p.position(t + h) - p.position(t - h)) / (2.0 * h);
            worst = nan_max(worst, std::abs(derivative - p.speed(t)));
        }
        c.expect(worst < 1e-6, std::format("largest difference of dx/dt and the speed {}", worst));
        c.expect(std::abs(p.position(300.0) - 2400.0) < 1e-9, "the position is continuous at the end of the warm-up");
    }
};

struct test_rate_recorded_leader {
    static constexpr std::string_view name = "rate test: the recorded leader's sequence is the library's interpolation";

    static auto run(checker& c) -> void
    {
        const auto ep = rate_episode(50, 10.0f, 9.0f);
        for (const auto k : {std::size_t{1}, std::size_t{4}, std::size_t{16}}) {
            auto count = std::size_t{0};
            auto same = true;
            for (const auto block : rate::recorded_leader<float>(ep, k)) {
                for (const auto& s : block) {
                    const auto frame = count / k;
                    const auto j = count % k;
                    if (frame + 1 < ep.frames.size()) {
                        const auto& f0 = ep.frames[frame];
                        const auto& f1 = ep.frames[frame + 1];
                        same = same && s.x == leader_position_within_frame(f0.x_leader, f1.x_leader, j, k)
                               && s.v == leader_within_frame(f0.v_leader, f1.v_leader, j, k)
                               && s.a == observed_leader_accel(ep, frame);
                    }
                    ++count;
                }
            }
            c.expect(same, std::format("k = {}: every sample equals the library's", k));
            c.expect(count == 49 * k + 1, std::format("k = {}: {} samples, (n - 1) k + 1 expected", k, count));
        }
    }
};

struct test_rate_sequences {
    static constexpr std::string_view name = "rate test: the sequences of starts, leaders and jobs";

    static auto run(checker& c) -> void
    {
        const auto starts = rate::starts_at(7, rate::memory_start{}) | std::ranges::to<std::vector>();
        c.expect(starts.size() == 120, "120 starts per memory state");
        c.expect(std::abs(starts[0].spacing - 0.5 * 12.0) < 1e-12 && std::abs(starts[39].spacing - 3.0 * 12.0) < 1e-9,
                 "the spacings run from 0.5 to 3 times s_ref");
        c.expect(std::abs(starts[1].spacing / starts[0].spacing - std::pow(6.0, 1.0 / 39.0)) < 1e-12,
                 "the spacings are in geometric steps of 6^(1/39)");
        c.expect(starts[40].speed == 11.0 && starts[80].speed == 9.0 && starts[0].speed == 10.0,
                 "the start speeds are the leader's, 1 m/s above and 1 m/s below");
        const auto configs = rate::part2_configs() | std::ranges::to<std::vector>();
        c.expect(configs.size() == 46, std::format("46 leaders, {} given", configs.size()));
        c.expect(std::abs(configs[8].period - 320.0) < 1e-9 && std::abs(configs[12].period - 1280.0) < 1e-9
                     && std::abs(configs[9].period - 452.548) < 1e-3,
                 "the periods run from 20 s in steps of sqrt(2)");
        c.expect(configs[26].v_min == 18.0 && configs[26].period_index == 8 && configs[45].v_min == 12.0,
                 "the sizes not already run follow at the five longest periods");
        const auto controls = rate::run_plan{{0, 1, 2, 3}, std::nullopt, {4, 6}};
        const auto empty = rate::vector_store{};
        c.expect(std::ranges::distance(rate::part1_jobs(controls, empty)) == 14 + 13 + 13,
                 "the first part has 13 jobs for each control but Laval and Leclercq's, and 14 for the optimal "
                 "velocity model, which also runs the leader at 32 m/s");
        auto ks_of_part2 = std::vector<std::size_t>{};
        auto limit_arms = std::vector<std::size_t>{};
        for (const auto& j : rate::part2_jobs(controls, empty)) {
            ks_of_part2.push_back(j.k);
            if (j.k == rate::limit_step) {
                limit_arms.push_back(j.arm);
            }
        }
        c.expect(ks_of_part2.size() == 4 * 46 * 3 + 30 + 4 * 6 * 3 * 8 * 5,
                 std::format("the second part has the cosine and steady jobs of four controls, and the optimal "
                             "velocity model at k = 64: {} given",
                             ks_of_part2.size()));
        c.expect(std::ranges::none_of(ks_of_part2, [](const std::size_t k) { return k == 2 || k == 8; }),
                 "the second part runs its own steps, and not the first part's");
        c.expect(limit_arms.size() == 30 && std::ranges::all_of(limit_arms, [](const std::size_t a) { return a == 0; }),
                 "of the controls only the optimal velocity model runs k = 64, behind 30 leaders");
        blocks_and_keys(c);
    }

    // The blocks of the intelligent driver model in each part, the step of the limit for the arm without memory, and
    // the key of a warm-up.
    static auto blocks_and_keys(checker& c) -> void
    {
        auto store = rate::vector_store{};
        for (const auto b : {rate::block::idm_10_20, rate::block::idm_2_8, rate::block::idm_box,
                             rate::block::idm_screened}) {
            store.blocks[b] = {std::vector<float>(5, 1.0f)};
        }
        store.blocks[rate::block::w99_sumo] = {std::vector<float>(9, 1.0f)};
        const auto idm = *rate::arm_index("idm");
        const auto memoryless = *rate::arm_index("w99_sumo_memoryless");
        const auto plan = rate::run_plan{{idm, memoryless}, std::nullopt, {4, 6}};
        auto part1_blocks = std::vector<rate::block>{};
        for (const auto& j : rate::part1_jobs(plan, store)) {
            part1_blocks.push_back(j.vectors);
        }
        c.expect(part1_blocks.size() == 4 * 14 + 13,
                 std::format("the first part runs every block of the intelligent driver model at 14 speeds, and the "
                             "arm without memory at 13: {} jobs",
                             part1_blocks.size()));
        c.expect(std::ranges::count(part1_blocks, rate::block::idm_screened) == 14,
                 "idm_screened runs in the first part");
        auto box_tops = std::vector<double>{};
        auto limit_jobs = std::size_t{0};
        for (const auto& j : rate::part2_jobs(plan, store)) {
            if (j.vectors == rate::block::idm_box) {
                box_tops.push_back(j.config.v_max);
            }
            limit_jobs += (j.k == rate::limit_step) ? 1 : 0;
        }
        c.expect(!box_tops.empty() && std::ranges::all_of(box_tops, [](const double v) { return v >= 10.0; }),
                 "idm_box runs behind the leaders whose top speed is 20 m/s and the steady leaders above 10 m/s only");
        c.expect(std::ranges::count(box_tops, 20.0) == 33 * 3,
                 "idm_box runs behind the 33 cosine leaders of top speed 20 m/s at three steps");
        c.expect(limit_jobs == 60, std::format("the arm without memory and idm_screened each run 30 leaders at k = 64, "
                                               "{} given",
                                               limit_jobs));
        const auto filtered = rate::run_plan{{idm}, std::vector{rate::block::idm_screened}, {4, 6}};
        c.expect(std::ranges::distance(rate::part1_jobs(filtered, store)) == 14,
                 "--blocks restricts a run to its blocks");
        const auto a = rate::warm_up_of(rate::warm_up_key(1, 0, 8, 3));
        const auto b = rate::warm_up_of(rate::warm_up_key(1, 0, 9, 3));
        c.expect(a != b && a >= 300.0 && a < 900.0 && b >= 300.0 && b < 900.0,
                 "the warm-up of the steady leader is keyed by the period, and lies in 300 to 900 s");
    }
};

// A ring filled with a sine of the speed about 10 m/s of period 40 s and a spacing rising at 0.01 m/s.
[[nodiscard]] inline auto sine_ring(const std::size_t n, const double dt) -> rate::sample_ring
{
    auto ring = rate::sample_ring{n};
    for (std::size_t i = 0; i < n; ++i) {
        const auto t = static_cast<double>(i) * dt;
        ring.push({20.0 + 0.01 * t + 0.5 * std::sin(2.0 * std::numbers::pi * t / 40.0),
                   10.0 + 0.2 * std::sin(2.0 * std::numbers::pi * t / 40.0), 10.0});
    }
    return ring;
}

struct test_rate_window_statistics {
    static constexpr std::string_view name = "rate test: the window's statistics on a synthetic oscillation";

    static auto run(checker& c) -> void
    {
        const auto dt = rate::step_of<double>(16);
        const auto ring = sine_ring(48000, dt);
        const auto w = rate::window_statistics(ring, 48000, dt);
        c.expect_near(w.mean_v, 10.0 + 0.4 / (15.0 * std::numbers::pi), 1e-6, "the mean speed over 7.5 periods");
        c.expect_near(w.slope, 0.01, 2e-4, "the slope of the spacing's trend");
        c.expect_near(w.speed_range, 0.4, 1e-6, "the range of the speed");
        c.expect_near(w.dv_range, 0.4, 1e-6, "the range of the speed difference");
        c.expect_near(w.detrended_range, 1.0, 0.02, "the range of the spacing about its trend");
        const auto o = rate::oscillation_statistics(ring, 48000, dt);
        // The first sample lies on the mean and has not fallen below it by the band, so it arms no crossing.
        c.expect(o.crossings == 7 && o.periods == 6, std::format("{} crossings, {} periods", o.crossings, o.periods));
        c.expect_near(o.period, 40.0, 0.01, "the period between upward crossings");
        const auto h = rate::half_statistics(ring, 48000, dt);
        c.expect_near(h.slope_first, 0.01, 1e-3, "the slope of the first half");
        c.expect_near(h.slope_second, 0.01, 1e-3, "the slope of the second half");
        c.expect(h.low_second > h.low_first && h.high_second > h.high_first, "the halves' ranges of spacing move up");
        c.expect(rate::window_statistics(ring, 100, dt).n == 100, "a window of the last n samples");
        // A jitter of a twentieth of the range on top of the sine stays inside the band of a tenth of the range.
        auto jitter = rate::sample_ring{48000};
        for (std::size_t i = 0; i < 48000; ++i) {
            const auto t = static_cast<double>(i) * dt;
            const auto wobble = (i % 2 == 0) ? 0.01 : -0.01;
            jitter.push({20.0, 10.0 + 0.2 * std::sin(2.0 * std::numbers::pi * t / 40.0) + wobble, 10.0});
        }
        const auto j = rate::oscillation_statistics(jitter, 48000, dt);
        c.expect(j.crossings == 7, std::format("a jitter inside the band adds no crossing: {}", j.crossings));
    }
};

// The steps in each regime are counted over the window of the last 1,200 s, not over the whole run.
struct test_rate_window_regimes {
    static constexpr std::string_view name = "rate test: the steps in each regime are counted over the window";

    static auto run(checker& c) -> void
    {
        auto ring = rate::sample_ring{rate::steps_in(rate::window_seconds, 1)};
        const auto spec = rate::start_spec{0, 10.0, 0, 10.0, 12.0, {}};
        const auto p = rate::control_values<rate::linear_ovm_params>();
        const auto s = rate::run_step<rate::ovm_arm, plain>(p, spec, 1, ring);
        c.expect(s.window_regimes[rate::no_regime] == rate::steps_in(rate::window_seconds, 1)
                     && s.counts.regimes[rate::no_regime] == rate::steps_in(rate::run_seconds, 1),
                 std::format("{} steps in the window and {} in the run", s.window_regimes[rate::no_regime],
                             s.counts.regimes[rate::no_regime]));
        c.expect(s.end_time == static_cast<double>(rate::run_seconds), "the run lasts 3,600 s");
    }
};

struct test_rate_loop_area_sign {
    static constexpr std::string_view name = "rate test: the loop area is the closed integral of s dv, with its sign";

    static auto run(checker& c) -> void
    {
        // A rectangle traversed with the larger spacing while the speed rises: (v, s) = (0, 2) -> (2, 2) -> (2, 0)
        // -> (0, 0) -> back to (0, 2). The speed rises at s = 2 and falls at s = 0, so the area is +2 times 2 = 4 m^2/s.
        auto b = rate::phase_binner<>{0.0, 4.0, 4, 8};
        const auto corners = std::array<std::pair<double, double>, 4>{{{0.0, 2.0}, {2.0, 2.0}, {2.0, 0.0}, {0.0, 0.0}}};
        for (std::size_t cycle = 2; cycle < 8; ++cycle) {
            for (std::size_t i = 0; i < 4; ++i) {
                const auto t = 4.0 * static_cast<double>(cycle) + static_cast<double>(i) + 0.5;
                b.add(t, corners[i].second, corners[i].first);
            }
        }
        b.finish();
        auto paths = rate::mean_paths{};
        rate::append_path(paths, b.bins());
        c.expect_near(rate::mean_path_area(paths), 4.0, 1e-12, "the area of the rectangle's mean path");
        c.expect(b.raw_areas().size() == 6 && b.empty_bins() == 0, "six cycles and no empty bin");
        c.expect_near(b.raw_areas()[0], 4.0, 1e-12, "the raw loop of each cycle");
        c.expect_near(rate::scatter_of(std::span{b.bins()}).about_s, 0.0, 1e-12, "no spread about the bins' means");
        // An ellipse s = 10 + 2 cos, v = 15 + 5 sin: the spacing is larger while the speed rises, area +pi 2 5.
        auto e = rate::phase_binner<>{0.0, 100.0, 1000, 8};
        for (auto t = 200.0; t < 800.0; t += 0.01) {
            const auto phi = 2.0 * std::numbers::pi * t / 100.0;
            e.add(t, 10.0 + 2.0 * std::cos(phi), 15.0 + 5.0 * std::sin(phi));
        }
        e.finish();
        auto ellipse = rate::mean_paths{};
        rate::append_path(ellipse, e.bins());
        c.expect_near(rate::mean_path_area(ellipse), std::numbers::pi * 10.0, 1e-3, "the ellipse's area and sign");
    }
};

struct test_rate_vectors_file {
    static constexpr std::string_view name = "rate test: the reader of the file of vectors checks names and order";

    static auto run(checker& c) -> void
    {
        auto good = std::string{"block,slot,index,name,value\n"};
        for (std::size_t slot = 0; slot < 2; ++slot) {
            for (std::size_t i = 0; i < 5; ++i) {
                good += std::format("idm_2_8,{},{},{},{}\n", slot, i, parameter_names<idm_params>[i],
                                    1.25f + static_cast<float>(i));
            }
        }
        const auto store = rate::parse_vectors(good);
        c.expect(store.has_value() && store->slots(rate::block::idm_2_8) == 2, "two complete slots are read");
        if (store) {
            const auto p = rate::parameters_at<rate::idm_arm>(*store, rate::block::idm_2_8, 1);
            c.expect(p.v0 == 1.25f && p.b == 5.25f, "the values land on their reflected members");
        }
        auto renamed = good;
        renamed.replace(renamed.find(",v0,"), 4, ",V0,");
        c.expect(!rate::parse_vectors(renamed).has_value(), "a wrong name is refused");
        c.expect(!rate::parse_vectors("block,slot,index,name,value\nidm_2_8,0,1,s0,2\n").has_value(),
                 "a parameter out of order is refused");
        c.expect(!rate::parse_vectors("block,slot,index,name,value\nidm_2_8,0,0,v0,2\n").has_value(),
                 "an incomplete slot is refused");
        c.expect(!rate::parse_vectors("slot,block\n").has_value(), "a file without the header is refused");
    }
};

struct test_rate_sign_only {
    static constexpr std::string_view name = "rate test: the arm with the sign only returns exactly +-cc7 in following";

    static auto run(checker& c) -> void
    {
        const auto p = make_parameters<w99_params_without_cc9, float>(parameter_defaults<w99_params_without_cc9>);
        auto st = rate::w99_sumo_sign_only::state{-3.0f};
        auto following = 0;
        for (const auto dv : {-0.1f, -0.05f, 0.0f, 0.05f, 0.1f}) {
            for (const auto held : {-3.0f, -0.3f, 0.0f, 0.4f, 2.5f}) {
                st.a_prev = held;
                const auto r = rate::w99_sumo_sign_only::classify<plain>(14.0f, dv, 10.0f, 10.0f - dv, 0.0f, st, p,
                                                                          settings{}, rate::frame_seconds_float);
                if (r.regime == w99_regime::following) {
                    ++following;
                    c.expect(r.acceleration == (held <= 0.0f ? -p.cc7 : p.cc7),
                             std::format("held {} gives {}", held, r.acceleration));
                }
            }
        }
        c.expect(following > 10, std::format("{} states in following", following));
    }
};

struct test_rate_float_instance_bits {
    static constexpr std::string_view name = "rate test: the float instance equals the library's replay, bit for bit";

    static auto run(checker& c) -> void
    {
        const auto mid = [](const std::size_t q, const auto& bounds) {
            return static_cast<float>(0.5 * (static_cast<double>(bounds[q].lower) + bounds[q].upper));
        };
        const auto params_of = [&]<class A>(std::type_identity<A>, const std::size_t slot) {
            constexpr auto& b = parameter_bounds<A::template params>;
            auto values = std::array<float, b.size()>{};
            for (std::size_t q = 0; q < b.size(); ++q) {
                values[q] = mid(q, b) * (1.0f + 0.05f * static_cast<float>(slot));
            }
            return make_parameters<A::template params, float>(values);
        };
        for (const auto& [mean, first] : {std::pair{12.0f, 11.0f}, std::pair{3.0f, -0.2f}, std::pair{1.5f, 0.0f}}) {
            const auto ep = rate_episode(600, mean, first);
            const auto rows = rate::check_episode(ep, params_of, 2);
            const auto bad = std::ranges::count_if(rows, [](const rate::check_row& r) { return r.mismatches > 0; });
            const auto whole = std::ranges::all_of(rows, [&](const rate::check_row& r) {
                return !r.collided && r.compared == ep.frames.size();
            });
            c.expect(rows.size() == 6 * 2 * rate::part1_steps.size(), "six paths at two slots and the five steps");
            c.expect(bad == 0, std::format("mean {}: {} comparisons differ", mean, bad));
            c.expect(whole, std::format("mean {}: every run without a collision is compared over every frame", mean));
        }
    }
};

// An episode whose leader is put 100 m behind the follower's start from frame 50 on, so that every run collides in
// the frame that ends at frame 50: at its last step when k is 1, and at a step within it, or at its last, otherwise,
// since the leader's samples within a frame lie between the frame's two samples.
[[nodiscard]] inline auto colliding_episode() -> Episode
{
    auto ep = rate_episode(120, 12.0f, 11.0f);
    const auto behind = ep.frames[0].x_follower - 100.0f;
    for (auto& f : ep.frames | std::views::drop(50)) {
        f.x_leader = behind;
        f.v_leader = 0.0f;
    }
    return ep;
}

struct test_rate_check_collision {
    static constexpr std::string_view name = "rate test: a run that collides is compared up to its collision";

    static auto run(checker& c) -> void
    {
        auto counts = rate::run_counts{};
        counts.steps = 200;
        counts.collided = true;
        c.expect(rate::recorded_frames(counts, 4, 120) == 51, "200 steps at k = 4 record frames 0 to 50");
        counts.steps = 203;
        c.expect(rate::recorded_frames(counts, 4, 120) == 51, "a collision within frame 51 does not record it");
        counts.collided = false;
        c.expect(rate::recorded_frames(counts, 4, 120) == 120, "a run without a collision is compared over all");

        const auto ep = colliding_episode();
        const auto p = make_parameters<idm::params, float>(std::array{30.333214f, 0.15246357f, 0.33726826f,
                                                                      3.7860603f, 1.085022f});
        for (const auto k : rate::part1_steps) {
            const auto row = rate::check_one<rate::check_path<idm, rate::idm_arm>>(p, ep, 3, k);
            const auto expected_low = (k == 1) ? std::size_t{51} : std::size_t{50};
            c.expect(row.collided, std::format("k = {}: the run collides", k));
            c.expect(row.compared >= expected_low && row.compared <= 51,
                     std::format("k = {}: frames 0 to 49 or 50 compared, {} compared", k, row.compared));
            c.expect(row.mismatches == 0, std::format("k = {}: {} frames differ before the collision", k,
                                                      row.mismatches));
        }
    }
};

} // namespace car_following::testing
