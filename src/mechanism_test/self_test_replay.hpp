// The self-test of the hold, the traced replay, the floor flag and the job, on traces and episodes built in code.
#pragma once

#include "classify.hpp"
#include "files.hpp"
#include "job.hpp"
#include "output.hpp"
#include "scan.hpp"
#include "self_test_cases.hpp"
#include "synthetic.hpp"
#include "trace.hpp"

#include "car_following/episode.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/reflect.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace mechanism_test {

struct test_result {
    std::string name;
    bool pass;
    std::string detail;
};

[[nodiscard]] inline auto test_cases(std::string name, const std::vector<test_case>& cases) -> test_result
{
    const auto failed = cases | std::views::filter([](const test_case& c) { return !c.pass; })
                        | std::views::transform([](const test_case& c) {
                              return std::format("\n      failed: {}; got {}", c.name, c.got);
                          })
                        | std::views::join | std::ranges::to<std::string>();
    const auto passed = static_cast<std::size_t>(std::ranges::count_if(cases, &test_case::pass));
    return {std::move(name), failed.empty(), std::format("{} of {} cases pass{}", passed, cases.size(), failed)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The hold, against the kernel
// ---------------------------------------------------------------------------------------------------------------------

// A state in the regime of following at the centre of the box: at a speed of 10 m/s behind a leader at 10 m/s, with a
// gap of 21 m, the tests of emergency braking and of closing fail and the test of following holds, and the bounds leave
// a value between -9 and 3 unchanged, so the kernel returns the hold of the stored acceleration.
[[nodiscard]] inline auto test_latch() -> test_result
{
    constexpr auto stored = std::array{0.0f, -0.0f, 0.1f, -0.1f, 0.55f, -0.55f, 2.0f, -2.0f, 1e-30f};
    const auto p = cf::make_parameters<sumo::params, float>(centre);
    const auto cc7 = centre[cc7_index];
    const auto agree = static_cast<std::size_t>(std::ranges::count_if(stored, [&](const float a) {
        const auto r = sumo::classify_and_accelerate<cf::plain>(21.0f, 0.0f, 10.0f, 10.0f, 0.0f, a, p, run_settings, 0.1f);
        return r.regime == w99_regime::following && same_float(r.acceleration, latch(a, cc7));
    }));
    const auto zero_negative = latch(0.0f, cc7) == -cc7 && !positive(0.0f) && !positive(-0.0f) && positive(1e-30f);
    return {"the hold agrees with the kernel's following regime, and zero counts as negative",
            agree == stored.size() && zero_negative && cc7 == test_cc7,
            std::format("{} of {} stored values agree; cc7 at the centre is {}", agree, stored.size(), cc7)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The traced replay
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto same_steps(const steps_view a, const steps_view b) -> bool
{
    return std::ranges::equal(a, b, [](const step& x, const step& y) {
        return same_float(x.a_prev, y.a_prev) && same_float(x.output, y.output) && x.regime == y.regime
               && x.floor == y.floor;
    });
}

// The values of cc4 at which the replays of the self-test run: five points across the range.
[[nodiscard]] inline auto test_values() -> std::array<float, 5>
{
    const auto a = box_axis(cc4_index);
    return {grid_value(a, 0, 8), grid_value(a, 1, 8), grid_value(a, 4, 8), grid_value(a, 7, 8), grid_value(a, 8, 8)};
}

using regime_counts = std::array<std::size_t, regime_names.size()>;

// Whether one traced replay has a sub-step per frame and step, starts from the episode's initial value, has the scan's
// objective, and reads at each sub-step the output of the one before; and its sub-steps by regime.
[[nodiscard]] inline auto chained_replay(const cf::Episode& ep, const point& p, const std::size_t k, const trace& t)
    -> std::pair<bool, regime_counts>
{
    const auto& s = t.steps;
    const auto chained = s.size() == (ep.frames.size() - 1) * k
                         && same_float(s.front().a_prev, cf::observed_initial_accel(ep))
                         && same_float(t.objective, objective(ep, p, k))
                         && std::ranges::all_of(s | std::views::pairwise, [](const auto& ab) {
                                const auto& [a, b] = ab;
                                return same_float(b.a_prev, a.output);
                            });
    const auto counts = std::ranges::fold_left(s, regime_counts{}, [](regime_counts c, const step& x) {
        ++c[std::to_underlying(x.regime)];
        return c;
    });
    return {chained, counts};
}

// Every traced replay agrees bit for bit with the library's replay, each sub-step reads as its stored acceleration the
// output of the one before, and the first reads the episode's initial value.
[[nodiscard]] inline auto test_replay(const std::span<const cf::Episode> eps) -> test_result
{
    auto t = trace{};
    auto work = scratch{};
    auto replays = std::size_t{0};
    auto chained = true;
    auto regimes = regime_counts{};
    for (const auto& [ep, k, x] : std::views::cartesian_product(eps, step_counts, test_values())) {
        // In place: the shared trace, and the tallies of the replays.
        const auto p = point_at(x);
        const auto done = traced_replay(replay_inputs{ep, p, k}, t, work);
        if (!done) {
            return {"the traced replay agrees with the library's replay bit for bit", false, done.error().message};
        }
        ++replays;
        const auto [ok, counts] = chained_replay(ep, p, k, t);
        chained = chained && ok;
        std::ranges::transform(regimes, counts, regimes.begin(), std::plus{});
    }
    return {"the traced replay agrees with the library's replay bit for bit, and each step reads the output before it",
            chained,
            std::format("{} replays; sub-steps by regime: emergency {}, closing {}, following {}, free {}", replays,
                        regimes[0], regimes[1], regimes[2], regimes[3])};
}

// The outcome of the restores of one episode: whether every check held, how many were tried, and on how many the
// objective changed with a restore to another value.
struct restore_tally {
    bool ok{true};
    std::size_t tried{};
    std::size_t changed{};
};

// The restores of one episode at the first sub-step, a third, half way and the last.
[[nodiscard]] inline auto restores_of(const cf::Episode& ep) -> std::optional<restore_tally>
{
    const auto in = replay_inputs{ep, centre, causal_k};
    auto plain = trace{};
    auto restored = trace{};
    auto work = scratch{};
    if (!traced_replay(in, plain, work)) {
        return std::nullopt;
    }
    const auto n = plain.steps.size();
    auto tally = restore_tally{};
    for (const auto d : {std::size_t{0}, n / 3, n / 2, n - 1}) {
        // In place: the tally, and the trace each restore reuses.
        ++tally.tried;
        if (!restored_replay(in, restore{d, plain.steps[d].output}, restored, work)) {
            return std::nullopt;
        }
        tally.ok = tally.ok && same_steps(plain.steps, restored.steps) && same_float(plain.objective, restored.objective);
        const auto value = plain.steps[d].output + 0.25f;
        if (!restored_replay(in, restore{d, value}, restored, work)) {
            return std::nullopt;
        }
        tally.ok = tally.ok && same_steps(steps_view{plain.steps}.first(d + 1), steps_view{restored.steps}.first(d + 1));
        tally.ok = tally.ok && (d + 1 >= restored.steps.size() || same_float(restored.steps[d + 1].a_prev, value));
        tally.changed += same_float(plain.objective, restored.objective) ? 0 : 1;
    }
    return tally;
}

// The restored replay. A restore that sets the stored acceleration to the value it already has reproduces the checked
// replay. A restore to another value leaves every step up to the restored one unchanged and gives the next step that
// value to read.
[[nodiscard]] inline auto test_restore(const std::span<const cf::Episode> eps) -> test_result
{
    constexpr std::string_view name = "a restore to the stored value reproduces the replay, and a restore to another "
                                      "value changes only later steps";
    auto total = restore_tally{};
    for (const auto& ep : eps) {
        // In place: the tally over the episodes.
        const auto tally = restores_of(ep);
        if (!tally) {
            return {"the restored replay", false, "failed"};
        }
        total = {total.ok && tally->ok, total.tried + tally->tried, total.changed + tally->changed};
    }
    return {std::string{name}, total.ok,
            std::format("{} restores tried; the objective changed on {} of those to another value", total.tried,
                        total.changed)};
}

// The floor flag: the kernel's bound and the replay's clamp.
[[nodiscard]] inline auto test_floor() -> test_result
{
    const auto h = 0.1f / 16.0f;
    const auto ok = floor_binds(1.0f, -1.0f / h, h) && !floor_binds(1.0f, -1.0f, h) && floor_binds(0.0f, -0.0f, h)
                    && floor_binds(0.0f, 0.0f, h) && !floor_binds(0.0f, 0.55f, h) && floor_binds(0.001f, -9.0f, h);
    return {"the floor flag reads the kernel's bound and the replay's clamp", ok, ""};
}

// ---------------------------------------------------------------------------------------------------------------------
// The job
// ---------------------------------------------------------------------------------------------------------------------

// The base of the self-test's grid, in place of 8,000.
inline constexpr std::size_t test_base = 40;

struct test_job {
    std::vector<episode_jumps> jumps;
    std::string jumps_csv;
    std::string summary_csv;
};

[[nodiscard]] inline auto run_test_job(const std::span<const cf::Episode> eps, const std::size_t threads)
    -> checked<test_job>
{
    return run_job(eps, job_config{.base = test_base, .threads = threads, .verbose = false})
        .transform([eps](std::vector<episode_jumps> jumps) {
            auto jumps_csv = jumps_text(eps, jumps);
            auto summary_csv = summary_text(eps, jumps);
            return test_job{std::move(jumps), std::move(jumps_csv), std::move(summary_csv)};
        });
}

[[nodiscard]] inline auto test_thread_independence(const test_job& one, const test_job& four) -> test_result
{
    const auto same = one.jumps_csv == four.jumps_csv && one.summary_csv == four.summary_csv;
    return {"the output does not depend on the number of threads", same,
            std::format("{} bytes of jumps with one thread and {} with four", one.jumps_csv.size(),
                        four.jumps_csv.size())};
}

} // namespace mechanism_test
