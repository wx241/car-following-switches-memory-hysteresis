// Tests of Ni's arm in the test of equilibria and hysteresis: the loop's float instance against the library's delayed
// replay, bit for bit, with the activations of the floor of s_star; the arm at rest behind a steady leader; and the
// blocks and jobs of the arm in the first and second parts. Tests of the arm's second form, in the carried type: its
// kernel in float against the library's kernel, bit for bit, with the activations of the floor; the form at rest in
// double; and its jobs, in the first part only.
//
// The loop stops at a collision and the library's replay goes on, so the two are compared at the frames the loop
// reached, the counts of the floor are compared on runs that did not collide, and a run that collided in the loop must
// meet a gap of zero or less in the library's replay too.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"
#include "test_rate_pieces.hpp"

#include "../src/rate_test/arms.hpp"
#include "../src/rate_test/check.hpp"
#include "../src/rate_test/jobs.hpp"
#include "../src/rate_test/loop.hpp"
#include "../src/rate_test/models.hpp"
#include "../src/rate_test/part2_run.hpp"
#include "../src/rate_test/vectors.hpp"

#include "car_following/episode.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_delayed.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace car_following::testing {

namespace detail {

[[nodiscard]] inline auto ni_published() -> ni_params<float>
{
    return make_parameters<ni_params, float>(parameter_defaults<ni_params>);
}

// The published values with another reaction time.
[[nodiscard]] inline auto ni_with_tau(const float tau) -> ni_params<float>
{
    auto p = ni_published();
    p.tau = tau;
    return p;
}

// A driver with b > B, whose s_star reaches its floor l above v = tau / -gamma = 0.35 / 0.4583 = 0.76 m/s. It
// collides behind every leader of the test below.
[[nodiscard]] inline auto ni_floor_binding() -> ni_params<float>
{
    auto p = ni_published();
    p.b = 12.0f;
    p.B = 1.0f;
    p.tau = 0.35f;
    return p;
}

// A recorded-looking episode with a leader of the arm's length.
[[nodiscard]] inline auto ni_rate_episode(const std::size_t frames, const float mean, const float first_speed)
    -> Episode
{
    auto ep = rate_episode(frames, mean, first_speed);
    ep.header.L_leader = rate_test::ni_leader_length;
    return ep;
}

struct ni_bits {
    std::size_t mismatches = 0;
    bool collided = false;
    std::size_t library_non_positive_gaps = 0;
    std::size_t loop_guards = 0;
    std::size_t library_guards = 0;
    std::vector<float> speeds;
};

// The float instance of Ni's arm and the library's delayed replay on one episode at one step.
[[nodiscard]] inline auto ni_compare(const ni_params<float>& p, const Episode& ep, const std::size_t k) -> ni_bits
{
    const auto [loop, counts] = rate_test::float_instance_speeds<rate_test::ni_arm>(p, ep, k);
    const auto library = replay_delayed<ni>(ep, p, k);
    auto out = ni_bits{.mismatches = 0,
                       .collided = counts.collided,
                       .library_non_positive_gaps = 0,
                       .loop_guards = counts.guard_activations,
                       .library_guards = 0,
                       .speeds = loop};
    if (!library) {
        out.mismatches = loop.size();
        return out;
    }
    out.library_guards = library->guards[ni::guard_kind::desired_spacing_floor];
    out.library_non_positive_gaps = library->steps.non_positive_gap;
    const auto reached = std::min(loop.size(), counts.steps / k + 1);
    for (std::size_t f = 0; f < reached; ++f) {
        if (f >= library->frames.v_sim.size() || !rate_test::same_bits(loop[f], library->frames.v_sim[f])) {
            ++out.mismatches;
        }
    }
    return out;
}

// The kernel of the second form in float and the library's kernel, stepped side by side on the same varying inputs:
// the steps whose results differ in their bits, and the activations of the floor in each.
struct ni_kernel_bits {
    std::size_t mismatches = 0;
    std::size_t carried_guards = 0;
    std::size_t library_guards = 0;
};

[[nodiscard]] inline auto ni_kernel_compare(const ni_params<float>& p, const std::size_t k) -> ni_kernel_bits
{
    const auto h = rate_test::kernel_step(k);
    auto library = ni::state{.history = {}, .L_leader = rate_test::ni_leader_length};
    auto library_counts = guard_counts<ni::guard_kind>{};
    auto carried = rate_test::ni_carried_state<float>{.history = {}, .L_leader = rate_test::ni_leader_length,
                                                      .guards = {}};
    auto out = ni_kernel_bits{};
    for (std::size_t i = 0; i < 2000; ++i) {
        const auto x = static_cast<float>(i);
        const auto gap = 20.0f + 5.0f * std::sin(0.05f * x);
        const auto dv = 0.5f * std::cos(0.03f * x);
        const auto speed = 12.0f + 2.0f * std::sin(0.02f * x);
        const auto a = ni::step<plain>(gap, dv, speed, library, p, h, library_counts);
        const auto b = rate_test::ni_carried::acceleration<plain>(gap, dv, speed, carried, p, h);
        out.mismatches += rate_test::same_bits(a, b) ? 0 : 1;
    }
    out.library_guards = library_counts[ni::guard_kind::desired_spacing_floor];
    out.carried_guards = carried.guards[ni::guard_kind::desired_spacing_floor];
    return out;
}

// A form of Ni's arm in the loop's double instance, from 3 m beyond the equilibrium spacing at 14 m/s behind a leader
// at 15 m/s, after 600 s at k = 4: the run's last sample and its counts.
template <class A>
[[nodiscard]] auto ni_rest_run(const ni_params<float>& p)
{
    namespace rate = rate_test;
    const auto s_e = A::template start_spacing<double>(p, 15.0);
    auto run = rate::follower_run<A, double>{
        p, rate::memory_start{}, rate::profile_leader<double, rate::constant_profile>(rate::constant_profile{15.0}, 4),
        4, 0.0, rate::start_by_spacing<double>{s_e + 3.0, 14.0}};
    const auto ignore = [](const rate::trajectory_sample<double>& /*x*/) {
        // The test reads only the end of the run.
    };
    run.advance(rate::steps_in(600, 4), ignore);
    return std::pair{run.sample(), run.counts()};
}

} // namespace detail

struct test_rate_ni_carried_kernel_bits {
    static constexpr std::string_view name =
        "rate test: the kernel of Ni's second form in float equals the library's kernel, bit for bit";

    static auto run(checker& c) -> void
    {
        const auto vectors = std::vector<std::pair<std::string_view, ni_params<float>>>{
            {"published", detail::ni_published()},
            {"tau = 0", detail::ni_with_tau(0.0f)},
            {"tau = 0.73 s", detail::ni_with_tau(0.73f)},
            {"floor binding", detail::ni_floor_binding()},
            {"tau = 2 s", detail::ni_with_tau(2.0f)}};
        auto floors = std::size_t{0};
        for (const auto& [which, p] : vectors) {
            // At k = 64 and tau = 2 s the read is 1,280 steps back, the deepest the test of equilibria makes.
            for (const auto k : {std::size_t{1}, std::size_t{4}, std::size_t{16}, std::size_t{64}}) {
                const auto r = detail::ni_kernel_compare(p, k);
                const auto where = std::format("{}, k = {}", which, k);
                c.expect(r.mismatches == 0, std::format("{}: {} of 2000 steps differ", where, r.mismatches));
                c.expect(r.carried_guards == r.library_guards,
                         std::format("{}: the floor fired {} times in the second form and {} in the library", where,
                                     r.carried_guards, r.library_guards));
                floors += r.carried_guards;
            }
        }
        c.note(std::format("{} activations of the floor compared", floors));
        c.expect(floors > 0, "the floor fires, so its count is compared");
    }
};

struct test_rate_ni_double_rest {
    static constexpr std::string_view name = "rate test: Ni's second form comes to rest in double precision";

    static auto run(checker& c) -> void
    {
        namespace rate = rate_test;
        const auto p = detail::ni_published();
        const auto s_e = rate::ni_double_arm::start_spacing<double>(p, 15.0);
        c.expect(s_e == rate::ni_arm::start_spacing<double>(p, 15.0), "the two forms start from the same spacing");
        const auto [end, counts] = detail::ni_rest_run<rate::ni_double_arm>(p);
        const auto [single_end, single_counts] = detail::ni_rest_run<rate::ni_arm>(p);
        c.expect_near(end.spacing, s_e, 1e-4, "the gap settles near the single-precision equilibrium spacing");
        c.expect_near(end.v, 15.0, 1e-9, "and the speed at the leader's, to the precision of double");
        c.expect(counts.guard_activations == 0, "the floor does not fire at 15 m/s at the published values");
        // A path that narrowed any value to single precision would give the single form's run, bit for bit.
        c.expect(end.spacing != single_end.spacing && std::abs(end.spacing - single_end.spacing) < 1e-3,
                 std::format("the two forms end apart, by {} m, and close", end.spacing - single_end.spacing));
    }
};

struct test_rate_ni_float_instance_bits {
    static constexpr std::string_view name =
        "rate test: Ni's arm in the float instance equals the library's delayed replay, bit for bit";

    static auto run(checker& c) -> void
    {
        const auto episodes = std::vector<std::pair<std::string_view, Episode>>{
            {"a leader swinging about 12 m/s", detail::ni_rate_episode(600, 12.0f, 11.0f)},
            {"a leader swinging about 3 m/s, follower from rest", detail::ni_rate_episode(600, 3.0f, 0.0f)},
            {"a steady leader at 15 m/s, follower 40 m back at 8 m/s",
             synthetic_episode(constant_speed_leader{leader_start_for_gap(40.0f), 15.0f}, 600, 8.0f)},
            {"a steady leader at 15 m/s, follower 80 m back at 2 m/s",
             synthetic_episode(constant_speed_leader{leader_start_for_gap(80.0f), 15.0f}, 600, 2.0f)}};
        const auto vectors = std::vector<std::pair<std::string_view, ni_params<float>>>{
            {"published", detail::ni_published()},
            {"tau = 0", detail::ni_with_tau(0.0f)},
            {"tau = 0.73 s", detail::ni_with_tau(0.73f)},
            {"floor binding", detail::ni_floor_binding()}};
        auto floors = std::size_t{0};
        auto whole = std::size_t{0};
        auto collided = std::size_t{0};
        for (const auto& [what, ep] : episodes) {
            for (const auto& [which, p] : vectors) {
                for (const auto k : {std::size_t{1}, std::size_t{4}, std::size_t{16}}) {
                    const auto r = detail::ni_compare(p, ep, k);
                    const auto where = std::format("{}, {}, k = {}", what, which, k);
                    c.expect(r.mismatches == 0, std::format("{}: {} frames differ", where, r.mismatches));
                    if (r.collided) {
                        ++collided;
                        c.expect(r.library_non_positive_gaps > 0,
                                 std::format("{}: the loop collided and the replay met no gap of zero or less", where));
                        continue;
                    }
                    ++whole;
                    c.expect(r.loop_guards == r.library_guards,
                             std::format("{}: the floor fired {} times in the loop and {} in the replay", where,
                                         r.loop_guards, r.library_guards));
                    floors += r.loop_guards;
                }
            }
        }
        c.note(std::format("{} runs compared whole, {} up to a collision, {} activations of the floor compared", whole,
                           collided, floors));
        c.expect(floors > 0 && whole >= 24, "the floor fires in runs compared whole, so its count is compared");
        const auto& swinging = episodes[0].second;
        const auto without = detail::ni_compare(detail::ni_with_tau(0.0f), swinging, 4).speeds;
        const auto with = detail::ni_compare(detail::ni_with_tau(0.73f), swinging, 4).speeds;
        c.expect(without != with, "the reaction time changes the speeds, so the history is read");
    }
};

struct test_rate_ni_rest {
    static constexpr std::string_view name = "rate test: Ni's arm comes to rest at its equilibrium spacing";

    static auto run(checker& c) -> void
    {
        namespace rate = rate_test;
        const auto p = detail::ni_published();
        const auto s_e = rate::ni_arm::start_spacing<double>(p, 15.0);
        c.expect_near(s_e + rate::ni_leader_length, ni::equilibrium_spacing(15.0f, p, rate::ni_leader_length), 1e-5,
                      "the starting spacing is the equilibrium spacing less the leader's length");
        // From 3 m beyond the equilibrium spacing at 14 m/s, behind a leader at 15 m/s, for 600 s at k = 4.
        auto run = rate::follower_run<rate::ni_arm, double>{
            p, rate::memory_start{},
            rate::profile_leader<double, rate::constant_profile>(rate::constant_profile{15.0}, 4), 4, 0.0,
            rate::start_by_spacing<double>{s_e + 3.0, 14.0}};
        const auto ignore = [](const rate::trajectory_sample<double>& /*x*/) {
            // The test reads only the end of the run.
        };
        run.advance(rate::steps_in(600, 4), ignore);
        c.expect_near(run.sample().spacing, s_e, 1e-3, "the gap settles at the equilibrium spacing");
        c.expect_near(run.sample().v, 15.0, 1e-5, "and the speed at the leader's");
        c.expect(run.counts().guard_activations == 0, "the floor does not fire at 15 m/s at the published values");
        // Behind the steady leader of the second part: replicates that come to rest give a loop of no area.
        const auto steady = rate::run_steady<rate::ni_arm>(p, 0, 8, 4, 1, rate::replication{3, 2});
        c.expect(steady.replicates_kept == 3, "no replicate collides");
        c.expect(std::abs(steady.pairs.area) < 1e-9,
                 std::format("the area behind the steady leader is {} m^2/s, zero at rest", steady.pairs.area));
        c.expect(steady.guards == 0.0, "the kept cycles count no activation of the floor");
    }
};

struct test_rate_ni_jobs {
    static constexpr std::string_view name = "rate test: the blocks and jobs of Ni's arm";

    static auto run(checker& c) -> void
    {
        namespace rate = rate_test;
        auto store = rate::vector_store{};
        store.blocks[rate::block::ni_published] = {std::vector<float>(6, 1.0f)};
        store.blocks[rate::block::ni_10_20] = std::vector<std::vector<float>>(101, std::vector<float>(6, 1.0f));
        const auto ni_index = *rate::arm_index("ni");
        const auto plan = rate::run_plan{{ni_index}, std::nullopt, {4, 6}};
        c.expect(std::ranges::distance(rate::part1_jobs(plan, store)) == 102 * 14,
                 "the first part runs 102 vectors at the 14 speeds, the leader at 32 m/s among them");
        auto cosine = std::size_t{0};
        auto steady = std::size_t{0};
        auto wrong = std::size_t{0};
        for (const auto& j : rate::part2_jobs(plan, store)) {
            const auto k_ok = j.k == 1 || j.k == 4 || j.k == 16;
            if (j.steady) {
                ++steady;
                wrong += (j.vectors != rate::block::ni_published || j.config.v_max < 10.0 || !k_ok) ? 1 : 0;
            } else {
                ++cosine;
                wrong += (j.config.v_max != 20.0 || !k_ok) ? 1 : 0;
            }
        }
        c.expect(cosine == 33 * 102 * 3,
                 std::format("the cosine leaders of top speed 20 m/s at 102 vectors and three steps: {} jobs", cosine));
        c.expect(steady == 5 * 3 * 8 * 5,
                 std::format("the steady leader at five middle speeds above 10 m/s, the published values only: {} "
                             "jobs",
                             steady));
        c.expect(wrong == 0, std::format("{} jobs outside the arm's blocks, ranges or steps", wrong));
        using rate::block;
        c.expect(rate::part2_blocks_of_family(rate::vector_family::ni)
                     == std::vector<block>{block::ni_published, block::ni_10_20},
                 "the second part needs both of the arm's blocks");
        c.expect(rate::part2_blocks_of_family(rate::vector_family::idm)
                     == std::vector<block>{block::idm_10_20, block::idm_2_8, block::idm_screened, block::idm_box},
                 "and the intelligent driver model's four blocks");
        c.expect(rate::part2_blocks_of_family(rate::vector_family::w99_sumo) == std::vector<block>{block::w99_sumo},
                 "and a formulation its one block");
        const auto text = std::string{"block,slot,index,name,value\n"
                                      "ni_published,0,0,A,4\nni_published,0,1,V,30\nni_published,0,2,b,9\n"
                                      "ni_published,0,3,B,6\nni_published,0,4,tau,1\nni_published,0,5,m,2.5\n"};
        const auto both = rate::run_plan{{ni_index, *rate::arm_index("ni_double")}, std::nullopt, {4, 6}};
        c.expect(std::ranges::distance(rate::part1_jobs(both, store)) == 2 * 102 * 14,
                 "the second form runs the first part's jobs of the first");
        const auto alone = rate::run_plan{{*rate::arm_index("ni_double")}, std::nullopt, {4, 6}};
        auto wrong_jobs = std::size_t{0};
        auto jobs = std::size_t{0};
        for (const auto& j : rate::part1_jobs(alone, store)) {
            ++jobs;
            const auto ok = (j.vectors == rate::block::ni_published && j.slot == 0)
                            || (j.vectors == rate::block::ni_10_20 && j.slot < 101);
            wrong_jobs += (ok && j.speed_index < 14) ? 0 : 1;
        }
        c.expect(jobs == 102 * 14 && wrong_jobs == 0,
                 std::format("on its own, {} jobs at both blocks and the 14 speeds, {} outside them", jobs,
                             wrong_jobs));
        const auto second = rate::run_plan{{*rate::arm_index("ni_double")}, std::nullopt, {4, 6}};
        c.expect(std::ranges::distance(rate::part2_jobs(second, store)) == 0, "and no job of the second part");
        const auto read = rate::parse_vectors(text);
        if (c.expect(read.has_value(), "the reader takes the block of the published values")) {
            const auto q = rate::parameters_at<rate::ni_arm>(*read, block::ni_published, 0);
            c.expect(q.A == 4.0f && q.V == 30.0f && q.b == 9.0f && q.B == 6.0f && q.tau == 1.0f && q.m == 2.5f,
                     "in member order");
        }
    }
};

} // namespace car_following::testing
