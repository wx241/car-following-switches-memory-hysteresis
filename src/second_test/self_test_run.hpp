// The self-test of the transversality test, part three: the loop against the library's replay, the straddling pair and
// the job; and the runner, which calls every test of a list fixed at compile time in its order and prints the results.
#pragma once

#include "arms.hpp"
#include "data.hpp"
#include "job.hpp"
#include "phases.hpp"
#include "self_test.hpp"
#include "synthetic.hpp"
#include "tables.hpp"
#include "tests.hpp"
#include "trace.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <iterator>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace second_test {

// ---------------------------------------------------------------------------------------------------------------------
// The loop against the library's replay
// ---------------------------------------------------------------------------------------------------------------------

// Every set, every step count and nine values along the box, both ends and the midpoint among them, on each synthetic
// episode. The loop checks itself against the library's replay on every call and stops at the first disagreement, so a
// pass means no disagreement.
[[nodiscard]] inline auto test_loop_against_library(const std::span<const Episode> eps) -> TestResult
{
    auto replays = std::size_t{0};
    auto failure = std::optional<Failure>{};
    auto scratch = Scratch{};
    for (const auto& set : sets) {
        const auto values = set_values(set, 8);
        for (const auto& ep : eps) {
            for (const auto k : step_counts) {
                // In place: the count of replays and the first failure.
                const auto r = visit_arm(set.arm, [&]<class A>(std::type_identity<A>) {
                    return compute_k<A>(ep, set, values, k, JobConfig{.intervals = 8}, scratch);
                });
                replays += values.size();
                if (!r && !failure) {
                    failure = r.error();
                }
            }
        }
    }
    return {"this program's loop equals the library's replay bit for bit in every set and step count", !failure,
            failure ? failure->message : std::format("{} replays checked", replays)};
}

// The check itself reports a difference of the objective, of one speed and of the sign of zero.
[[nodiscard]] inline auto test_difference_reported() -> TestResult
{
    const auto speeds = std::vector<float>{1.0f, 2.0f, 3.0f};
    auto other = speeds;
    other[2] = std::nextafter(3.0f, 4.0f);
    const auto same = replay_difference(1.0f, speeds, 1.0f, speeds);
    const auto objective_differs = replay_difference(1.0f, speeds, -1.0f, speeds);
    const auto speed_differs = replay_difference(1.0f, speeds, 1.0f, other);
    const auto zero_sign = replay_difference(0.0f, speeds, -0.0f, speeds);
    const auto pass = !same && objective_differs && speed_differs && speed_differs->contains("frame 2") && zero_sign;
    return {"the bit-for-bit check reports a different objective, speed or sign of zero", pass,
            speed_differs.value_or("no difference reported")};
}

// ---------------------------------------------------------------------------------------------------------------------
// The straddling pair and the job
// ---------------------------------------------------------------------------------------------------------------------

// A list entry for a synthetic episode, with the objectives the library's replay gives at two neighbouring indices of
// the grid at sixteen steps per frame, with the memory switch on.
[[nodiscard]] inline auto synthetic_entry(const Episode& ep, const std::uint32_t index) -> StraddleEntry
{
    const auto at = [&](const std::uint32_t i) {
        auto p = centre_point<sumo_arm>();
        p[sets[straddle_set].param_index] = straddle_value(i);
        return objective<sumo_arm>(ep, p, straddle_k, run_settings(true));
    };
    return {ep.header.episode_id, index, index + 1, at(index), at(index + 1)};
}

[[nodiscard]] inline auto test_straddle(const Episode& ep) -> TestResult
{
    auto scratch = Scratch{};
    const auto entry = synthetic_entry(ep, 64000);
    auto wrong = entry;
    wrong.objective_hi = std::nextafter(entry.objective_hi, 0.0f);
    const auto cfg = JobConfig{};
    const auto r = compute_straddle(ep, entry, cfg, scratch);
    const auto w = compute_straddle(ep, wrong, cfg, scratch);
    const auto pass = r && w && r->sides[0].matches && r->sides[1].matches && w->sides[0].matches && !w->sides[1].matches;
    return {"straddling pair: the refinement run's objectives are matched bit for bit, and a changed one is not", pass,
            r ? std::format("values {} and {}, flip step {}", r->sides[0].value, r->sides[1].value, r->flip_substep)
              : r.error().message};
}

// The self-test's job: 40 intervals for part one, 20 for parts two and three, so that value j of part two is point 2 j
// of part one's grid at one step per frame.
inline constexpr std::size_t test_base = 40;
inline constexpr std::size_t test_intervals = 20;

[[nodiscard]] inline auto job_texts(const std::span<const Episode> eps, const std::span<const StraddleEntry> list,
                                    const std::size_t threads)
    -> Checked<std::pair<std::vector<std::string>, std::vector<EpisodeResult>>>
{
    const auto cfg = JobConfig{.base = test_base, .intervals = test_intervals, .threads = threads};
    return run_job(eps, list, cfg).transform([&](std::vector<EpisodeResult> res) {
        auto texts = table_files
                     | std::views::transform([&](const std::string_view f) { return table_text(f, eps, res, cfg); })
                     | std::ranges::to<std::vector>();
        return std::pair{std::move(texts), std::move(res)};
    });
}

// Part one's curves and part two's replays of Chaudhari's formulation agree at the values they share.
[[nodiscard]] inline auto shared_value_mismatches(const std::span<const EpisodeResult> res) -> std::size_t
{
    auto bad = std::size_t{0};
    for (const auto& r : res) {
        for (std::size_t i = 0; i < curve_keys.size(); ++i) {
            // In place: a count over the curves and their shared values.
            const auto& key = curve_keys[i];
            const auto set_slot = (key.ver == version::on) ? std::size_t{4} : std::size_t{5};
            const auto y = rebuild_curve(r.curves[i].rows, test_base * key.k() + 1);
            const auto& rows = r.sets[set_slot][key.k_slot].rows;
            for (std::size_t j = 0; j < rows.size(); ++j) {
                bad += same_float(y[2 * j * key.k()], rows[j].objective) ? 0 : 1;
            }
        }
    }
    return bad;
}

[[nodiscard]] inline auto job_tests(const std::span<const Episode> eps) -> std::vector<TestResult>
{
    const auto list = std::vector{synthetic_entry(eps[1], 1000)};
    const auto one = job_texts(eps, list, 1);
    const auto four = job_texts(eps, list, 4);
    if (!one || !four) {
        return {{"the self-test's job", false, one ? four.error().message : one.error().message}};
    }
    const auto lines = std::ranges::count(one->first[2], '\n');
    const auto expected_lines =
        static_cast<std::ptrdiff_t>(sets.size() * eps.size() * step_counts.size() * (test_intervals + 1) + 1);
    const auto shared = shared_value_mismatches(one->second);
    const auto straddle_ok = one->second[1].straddle && one->second[1].straddle->sides[0].matches
                             && one->second[1].straddle->sides[1].matches && !one->second[0].straddle;
    return {{"output bytes the same with 1 and with 4 threads", one->first == four->first, ""},
            {"one line of replays per set, episode, step count and value", lines == expected_lines,
             std::format("{} lines, {} expected", lines, expected_lines)},
            {"part one's curves and part two's replays agree at shared values", shared == 0,
             std::format("{} differ", shared)},
            {"the job's straddling pair matches its objectives", straddle_ok, ""}};
}

[[nodiscard]] inline auto test_settings() -> TestResult
{
    const auto s = run_settings(false);
    return {"settings after the tests",
            s.ar_residual_stride == residual_stride && !s.w99_sumo_memoryless && s.idm_step_width == 0.0f,
            std::format("ar_residual_stride {}, w99_sumo_memoryless {}, idm_step_width {}", s.ar_residual_stride,
                        s.w99_sumo_memoryless, s.idm_step_width)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------------------------------------------------

// The tests in the order they run. Each takes the synthetic episodes and returns one result or several.
inline constexpr auto self_tests = std::tuple{
    [](std::span<const Episode>) { return test_centres(); },
    [](std::span<const Episode>) { return test_values(); },
    [](std::span<const Episode>) { return test_classes(); },
    [](std::span<const Episode>) { return test_quantiles(); },
    [](std::span<const Episode>) { return test_following(); },
    [](std::span<const Episode>) { return test_straddle_parsing(); },
    [](std::span<const Episode>) { return test_refusals(); },
    [](std::span<const Episode>) { return test_args(); },
    [](std::span<const Episode>) { return test_memoryless_version(); },
    [](std::span<const Episode> eps) { return test_wrapper_one_step(eps); },
    [](std::span<const Episode>) { return test_find_flip(); },
    [](std::span<const Episode>) {
        return sets | std::views::transform([](const SetSpec& s) { return test_reading(s); })
               | std::ranges::to<std::vector>();
    },
    [](std::span<const Episode> eps) { return test_loop_against_library(eps); },
    [](std::span<const Episode>) { return test_difference_reported(); },
    [](std::span<const Episode> eps) { return test_straddle(eps[1]); },
    [](std::span<const Episode> eps) { return job_tests(eps); },
    [](std::span<const Episode>) { return test_settings(); },
};

[[nodiscard]] inline auto all_results(const std::span<const Episode> eps) -> std::vector<TestResult>
{
    auto results = std::vector<TestResult>{};
    template for (const auto& test : self_tests) {
        auto r = test(eps);
        if constexpr (std::is_same_v<decltype(r), TestResult>) {
            results.push_back(std::move(r));
        } else {
            std::ranges::move(r, std::back_inserter(results));
        }
    }
    return results;
}

[[nodiscard]] inline auto run_self_tests() -> int
{
    const auto eps = synthetic_episodes();
    const auto results = all_results(eps);
    for (const auto& r : results) {
        std::println("{} {}: {}", r.pass ? "PASS" : "FAIL", r.name, r.detail);
    }
    const auto n_fail = std::ranges::count_if(results, [](const TestResult& r) { return !r.pass; });
    std::println("{} tests, {} failed. {}", results.size(), n_fail, n_fail == 0 ? "SELF-TEST PASS" : "SELF-TEST FAIL");
    return n_fail == 0 ? 0 : 1;
}

} // namespace second_test
