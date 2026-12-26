// The self-test of the transversality test, part one: the centres and values, the memoryless version of Chaudhari's
// formulation, the flip value and the loop. It builds its episodes in code and reads and writes no file.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "flip.hpp"
#include "grid.hpp"
#include "job.hpp"
#include "output.hpp"
#include "trace.hpp"

#include "car_following/models/w99_chaudhari.hpp"
#include "car_following/replay.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace second_test {

struct TestResult {
    std::string name;
    bool pass;
    std::string detail;
};

[[nodiscard]] constexpr auto yes_no(const bool b) noexcept -> std::string_view
{
    return b ? "yes" : "no";
}

inline constexpr std::uint64_t random_seed = 20261119;

// A draw uniform on [0, 1): the top 53 bits of one 64-bit draw, scaled by 2^-53. It is written out, so that every
// standard library gives the same values.
[[nodiscard]] inline auto unit_draw(std::mt19937_64& rng) -> double
{
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

// ---------------------------------------------------------------------------------------------------------------------
// The centres and the values
// ---------------------------------------------------------------------------------------------------------------------

// The centres are the midpoints of the boxes.
[[nodiscard]] inline auto test_centres() -> TestResult
{
    constexpr auto w99 = std::array{1.75f, 1.75f, 4.5f, -11.0f, -0.55f, 0.55f, 10.0f, 0.55f, 3.0f, 1.75f};
    constexpr auto idm = std::array{26.2f, 1.55f, 1.55f, 2.25f, 1.5f};
    const auto sumo = centre_point<sumo_arm>();
    const auto chaudhari = centre_point<chaudhari_arm>();
    const auto threshold = centre_point<idm_step_arm>();
    const auto sumo_ok =
        std::ranges::equal(std::span{sumo}.first(9), std::span{w99}.first(9)) && sumo[9] == 0.0f && sumo[10] == 0.0f;
    const auto chaudhari_ok = std::ranges::equal(std::span{chaudhari}.first(10), w99) && chaudhari[10] == 0.0f;
    const auto idm_ok =
        std::ranges::equal(std::span{threshold}.first(5), idm) && threshold[5] == 0.0f && threshold[6] == 0.0f;
    return {"centres as rule item 2 lists them", sumo_ok && chaudhari_ok && idm_ok,
            std::format("SUMO {}, Chaudhari {}, one-threshold {}", yes_no(sumo_ok), yes_no(chaudhari_ok),
                        yes_no(idm_ok))};
}

// The 401 values of each set are every 20th point of the grid at one step per frame, strictly increasing from the
// lower to the upper end of the box, and value 200 is the centre.
[[nodiscard]] inline auto test_values() -> TestResult
{
    auto detail = std::string{};
    auto pass = true;
    for (const auto& set : sets) {
        // In place: the result and the detail over the sets.
        const auto values = set_values(set, value_intervals);
        const auto axis = set_axis(set);
        const auto grid = grid_values(axis, base_intervals);
        const auto centre =
            visit_arm(set.arm, [&]<class A>(std::type_identity<A>) { return centre_point<A>()[set.param_index]; });
        const auto ok = values.size() == 401 && values.front() == static_cast<float>(axis.lo)
                        && values.back() == static_cast<float>(axis.hi)
                        && std::ranges::adjacent_find(values, std::ranges::greater_equal{}) == values.end()
                        && std::ranges::equal(values, grid | std::views::stride(20))
                        && same_float(values[value_intervals / 2], centre);
        pass = pass && ok;
        std::format_to(std::back_inserter(detail), "{} {}: {}; ", set_key(set), values[value_intervals / 2], yes_no(ok));
    }
    return {"values of parts two and three", pass, detail};
}

// ---------------------------------------------------------------------------------------------------------------------
// The memoryless version of Chaudhari's formulation
// ---------------------------------------------------------------------------------------------------------------------

using ChaudhariParams = std::array<float, cf::parameter_count<cf::w99_params>>;

struct RandomState {
    StepInputs in;
    float a_prev;
    ChaudhariParams p;
};

[[nodiscard]] inline auto random_params(std::mt19937_64& rng) -> ChaudhariParams
{
    constexpr auto& b = cf::parameter_bounds<cf::w99_params>;
    auto p = ChaudhariParams{};
    for (std::size_t q = 0; q < p.size(); ++q) {
        // In place: one draw per parameter, in order.
        p[q] = static_cast<float>(b[q].lower + (b[q].upper - b[q].lower) * unit_draw(rng));
    }
    return p;
}

// A random state of the follower and the leader: a gap of 0 to 40 m, speeds of 0 to 25 m/s, a speed difference of -3
// to 3 m/s, which favours the following regime, and a few exact zeros. The draws are taken in the order written.
[[nodiscard]] inline auto random_state(std::mt19937_64& rng) -> RandomState
{
    const auto speed = (unit_draw(rng) < 0.05) ? 0.0f : static_cast<float>(25.0 * unit_draw(rng));
    const auto dv = (unit_draw(rng) < 0.05) ? ((unit_draw(rng) < 0.5) ? 0.0f : -0.0f)
                                            : static_cast<float>(6.0 * unit_draw(rng) - 3.0);
    const auto gap = static_cast<float>(40.0 * unit_draw(rng));
    const auto a_leader = static_cast<float>(4.0 * unit_draw(rng) - 2.0);
    const auto a_prev = static_cast<float>(6.0 * unit_draw(rng) - 3.0);
    const auto p = random_params(rng);
    return {StepInputs{gap, dv, speed, std::max(0.0f, speed - dv), a_leader}, a_prev, p};
}

[[nodiscard]] inline auto kernel_at(const RandomState& s, const float stored) -> cf::w99_chaudhari::regime_result
{
    return cf::w99_chaudhari::classify_and_accelerate<cf::plain>(s.in.gap, s.in.dv, s.in.speed, s.in.v_leader,
                                                                 s.in.a_leader, stored,
                                                                 cf::make_parameters<cf::w99_params, float>(s.p));
}

[[nodiscard]] inline auto rule_at(const RandomState& s) -> cf::w99_chaudhari::regime_result
{
    return chaudhari_paper_rule::classify<cf::plain>(s.in.gap, s.in.dv, s.in.speed, s.in.v_leader, s.in.a_leader,
                                                     cf::make_parameters<cf::w99_params, float>(s.p));
}

[[nodiscard]] inline auto same_result(const cf::w99_chaudhari::regime_result& a,
                                      const cf::w99_chaudhari::regime_result& b) -> bool
{
    return a.regime == b.regime && same_float(a.acceleration, b.acceleration);
}

struct MemorylessCounts {
    std::size_t agree_cases{};
    std::size_t agree_failures{};
    std::size_t following{};
    std::size_t rule_failures{};
    std::size_t outside{};
    std::size_t outside_failures{};
};

// One random state through the three checks: the rule equals the kernel where the stored value and minus dv give the
// same test; in following it returns +cc7 for dv < 0 and -cc7 otherwise, before the floor; outside following it equals
// the kernel for every stored value.
inline auto check_memoryless(const RandomState& s, MemorylessCounts& c) -> void
{
    const auto rule = rule_at(s);
    const auto kernel = kernel_at(s, s.a_prev);
    if ((s.a_prev <= 0.0f) == (-s.in.dv <= 0.0f)) {
        ++c.agree_cases;
        c.agree_failures += same_result(rule, kernel) ? 0 : 1;
    }
    if (rule.regime == cf::w99_regime::following) {
        ++c.following;
        const auto cc7 = s.p[7];
        const auto before_floor = (s.in.dv < 0.0f) ? cc7 : -cc7;
        const auto expected = std::max(before_floor, -s.in.speed / cf::w99_chaudhari::own_step);
        c.rule_failures += same_float(rule.acceleration, expected) ? 0 : 1;
        return;
    }
    ++c.outside;
    for (const auto stored : {-5.0f, -s.p[7], -0.0f, 0.0f, s.p[7], 5.0f, s.a_prev}) {
        c.outside_failures += same_result(rule, kernel_at(s, stored)) ? 0 : 1;
    }
}

[[nodiscard]] inline auto test_memoryless_version() -> std::vector<TestResult>
{
    auto rng = std::mt19937_64{random_seed};
    auto c = MemorylessCounts{};
    for (std::size_t i = 0; i < 200000; ++i) {
        check_memoryless(random_state(rng), c);
    }
    return {{"memoryless Chaudhari equals the kernel where the stored value and minus dv give the same test",
             c.agree_failures == 0 && c.agree_cases > 1000,
             std::format("{} states, {} differ", c.agree_cases, c.agree_failures)},
            {"memoryless Chaudhari in following returns +cc7 for dv < 0 and -cc7 otherwise, before the floor",
             c.rule_failures == 0 && c.following > 1000,
             std::format("{} states in following, {} differ", c.following, c.rule_failures)},
            {"memoryless Chaudhari outside following equals the kernel for every stored value",
             c.outside_failures == 0 && c.outside > 1000,
             std::format("{} states outside following, {} differ", c.outside, c.outside_failures)}};
}

// The sub-step replay of each version at one step per frame gives, frame by frame, the speeds of the library's
// one-step replay of the same model, bit for bit.
template <arm_policy A, class OneStep>
[[nodiscard]] auto one_step_mismatches(const Episode& ep, const std::size_t n_points) -> std::size_t
{
    auto rng = std::mt19937_64{random_seed + 1};
    const auto s = run_settings(false);
    auto mismatches = std::size_t{0};
    for (std::size_t i = 0; i < n_points; ++i) {
        // In place: a count over the points.
        auto p = centre_point<A>();
        if (i > 0) {
            std::ranges::copy(random_params(rng), p.begin());
        }
        const auto speeds = objective_with_speeds<A>(ep, p, 1, s).speeds;
        const auto one = cf::replay_episode<OneStep>(ep, model_params<A>(p), s);
        mismatches += std::ranges::equal(speeds, one.v_sim, same_float) ? 0 : 1;
    }
    return mismatches;
}

[[nodiscard]] inline auto test_wrapper_one_step(const std::span<const Episode> eps) -> TestResult
{
    const auto with = std::ranges::fold_left(eps, std::size_t{0}, [](const std::size_t n, const Episode& ep) {
        return n + one_step_mismatches<chaudhari_arm, cf::w99_chaudhari>(ep, 40);
    });
    const auto without = std::ranges::fold_left(eps, std::size_t{0}, [](const std::size_t n, const Episode& ep) {
        return n + one_step_mismatches<chaudhari_rule_arm, chaudhari_paper_rule>(ep, 40);
    });
    return {"Chaudhari's wrapper at one step per frame gives the one-step replay's speeds bit for bit",
            with == 0 && without == 0,
            std::format("{} episodes by 40 points: {} mismatches with memory, {} without", eps.size(), with, without)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The flip value
// ---------------------------------------------------------------------------------------------------------------------

// find_flip on two step functions with known flips, and side_from_flip.
[[nodiscard]] inline auto test_find_flip() -> TestResult
{
    const auto up = find_flip([](const float v) { return v >= 0.3f; }, -1.0f, 1.0f);
    const auto down = find_flip([](const float v) { return v < 0.3f; }, -1.0f, 1.0f);
    const auto none = find_flip([](const float) { return true; }, -1.0f, 1.0f);
    const auto at = Flip{false, true, 0.5f};
    const auto pass = up.value == 0.3f && down.value == 0.3f && !none.value && none.at_lo && side_from_flip(at, 0.5f)
                      && !side_from_flip(at, std::nextafter(0.5f, 0.0f)) && side_from_flip(none, 0.9f);
    return {"bisection finds a known flip in either direction", pass,
            std::format("increasing {}, decreasing {}, constant has none {}", up.value.value_or(0.0f),
                        down.value.value_or(0.0f), yes_no(!none.value))};
}

// On a random state and point, the side at 1,001 evenly spaced values of the scanned parameter changes at most once,
// and the bisected flip value lies between the last value before the change and the first after it. Returns whether
// the reading passed and whether the side changed.
template <arm_policy A>
[[nodiscard]] auto check_reading(const SetSpec& set, const HeldStep<A>& held, const point_of<A>& p)
    -> std::pair<bool, bool>
{
    const auto box = box_axis<A>(set.param_index);
    const auto grid = grid_values(box, 1000);
    const auto sides = grid | std::views::transform([&](const float v) {
                           return static_cast<std::uint8_t>(holds_at<A>(held, p, set.param_index, v, set.selected));
                       })
                       | std::ranges::to<std::vector>();
    const auto changes = count_pairs(sides, [](const std::uint8_t a, const std::uint8_t b) { return a != b; });
    const auto flip = flip_at<A>(held, p, set, box);
    if (changes == 0) {
        return {!flip.value, false};
    }
    const auto after =
        static_cast<std::size_t>(std::ranges::adjacent_find(sides, std::ranges::not_equal_to{}) - sides.begin()) + 1;
    const auto bracketed = flip.value && *flip.value > grid[after - 1] && *flip.value <= grid[after];
    return {changes == 1 && bracketed, true};
}

template <arm_policy A>
[[nodiscard]] auto random_point(std::mt19937_64& rng) -> point_of<A>
{
    auto p = point_of<A>{};
    for (std::size_t q = 0; q < count_of<typename A::model>; ++q) {
        // In place: one draw per parameter, in order.
        const auto box = box_axis<A>(q);
        p[q] = static_cast<float>(box.lo + (box.hi - box.lo) * unit_draw(rng));
    }
    return p;
}

template <arm_policy A>
[[nodiscard]] auto random_arm_state(std::mt19937_64& rng) -> typename A::state
{
    if constexpr (std::is_same_v<typename A::state, no_state>) {
        return {};
    } else {
        return {static_cast<float>(-3.0 + 6.0 * unit_draw(rng))};
    }
}

[[nodiscard]] inline auto test_reading(const SetSpec& set) -> TestResult
{
    const auto s = run_settings(needs_memoryless_switch(set));
    auto rng = std::mt19937_64{random_seed + 2};
    auto bad = std::size_t{0};
    auto flipping = std::size_t{0};
    constexpr auto n_states = std::size_t{4000};
    for (std::size_t i = 0; i < n_states; ++i) {
        // In place: the counts over the random states.
        const auto rs = random_state(rng);
        const auto frame = cf::frame_interval_at<float>(frame_rate);
        const auto h = (i % 2 == 0) ? frame : frame / 16.0f;
        const auto [ok, flips] = visit_arm(set.arm, [&]<class A>(std::type_identity<A>) {
            // The point is drawn before the state.
            const auto p = random_point<A>(rng);
            const auto st = random_arm_state<A>(rng);
            return check_reading<A>(set, HeldStep<A>{rs.in, st, s, h}, p);
        });
        bad += ok ? 0 : 1;
        flipping += flips ? 1 : 0;
    }
    return {std::format("side changes at most once along the box and the flip value is bracketed, {}", set_key(set)),
            bad == 0 && flipping >= 20,
            std::format("{} random states, {} with a change, {} failed", n_states, flipping, bad)};
}

} // namespace second_test
