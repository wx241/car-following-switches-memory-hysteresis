// The computation of every curve, trajectory and straddling pair of every episode on several threads.
//
// The job runs in two phases. In the first the SUMO formulation's memory switch is off, and the workers compute the
// curves of part one and every set that does not need the switch on. In the second it is on, and they compute the SUMO
// formulation without memory and the straddling pairs. A worker takes a whole episode at a time, and each result goes to
// its own slot, so the output does not depend on the number of threads.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "curve.hpp"
#include "data.hpp"
#include "following.hpp"
#include "grid.hpp"
#include "stats.hpp"
#include "trace.hpp"

#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace second_test {

// ---------------------------------------------------------------------------------------------------------------------
// The results
// ---------------------------------------------------------------------------------------------------------------------

// One replay of part two: its value, its objective, its quantities and its counts. The rates of its transversal
// crossings are pooled into its set's result and then released.
struct ReplayRow {
    float value{};
    float objective{};
    ReplayStats stats{};
    std::size_t rate_count{};
    std::optional<double> rate_p5{};
    std::optional<double> rate_median{};
    StepCounts counts{};
};

// One set at one step count on one episode: the replays at every value, the rates pooled over them, and, for a set of
// part three, the quantities at the midpoint.
struct KResult {
    std::vector<ReplayRow> rows{};
    std::size_t rate_count{};
    std::optional<double> rate_p5{};
    std::optional<double> rate_median{};
    std::optional<FollowingStats> following{};
};

using SetResult = std::array<KResult, step_counts.size()>;

struct StraddleSide {
    float value{};
    float objective{};
    bool matches{};
    ReplayStats stats{};
};

// One straddling pair: the list's entry, the two trajectories, and the first sub-step at which their regimes differ,
// the pair's flip step, or -1 if they never differ.
struct StraddleResult {
    StraddleEntry entry{};
    std::array<StraddleSide, 2> sides{};
    std::int64_t flip_substep{-1};
};

struct EpisodeResult {
    std::array<CurveResult, curves_per_episode> curves{};
    std::array<SetResult, sets.size()> sets{};
    std::optional<StraddleResult> straddle{};
};

struct JobConfig {
    std::size_t base{base_intervals};        // part one: 8,000 k intervals at k steps per frame
    std::size_t intervals{value_intervals};  // parts two and three: 400 intervals, 401 values
    std::size_t threads{default_threads};
    bool verbose{};
    // The settings of every replay of the job. Part one and the sets that run without the memory switch use them as
    // they are; the set that needs the switch and the straddling pairs use them with the switch on.
    cf::settings settings{run_settings(false)};
};

[[nodiscard]] constexpr auto midpoint_slot(const JobConfig& cfg) noexcept -> std::size_t
{
    return cfg.intervals / 2;
}

// The job's settings, with the memory switch turned on if the replay needs it.
[[nodiscard]] constexpr auto settings_for(const JobConfig& cfg, const bool needs_switch) noexcept -> cf::settings
{
    auto s = cfg.settings;
    s.w99_sumo_memoryless = s.w99_sumo_memoryless || needs_switch;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// One set on one episode
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto pooled_stats(std::vector<double> rates)
    -> std::pair<std::optional<double>, std::optional<double>>
{
    std::ranges::sort(rates);
    return {percentile5_sorted(rates), median_sorted(rates)};
}

// The row of one replay, with its rates moved into pool.
[[nodiscard]] inline auto make_row(const float value, const Trace& t, const std::size_t k, std::vector<double>& pool)
    -> ReplayRow
{
    auto stats = replay_stats(t.steps, value, k);
    auto rates = std::exchange(stats.rates, {});
    pool.insert(pool.end(), rates.begin(), rates.end());
    const auto count = rates.size();
    const auto [p5, median] = pooled_stats(std::move(rates));
    return ReplayRow{value, t.objective, std::move(stats), count, p5, median, t.counts};
}

// The quantities of part three at the midpoint. cc7 is parameter 7 of both Wiedemann 99 formulations; the
// one-threshold model has no following regime and no cc7.
template <arm_policy A>
[[nodiscard]] auto midpoint_following(const Episode& ep, const point_of<A>& centre, const Trace& trace,
                                      const std::size_t k) -> FollowingStats
{
    if constexpr (std::is_same_v<A, idm_step_arm>) {
        return following_stats(trace.steps, k, std::vector<bool>(ep.frames.size(), false), false);
    } else {
        static_assert(cf::parameter_names<A::model::template params>[7] == "cc7");
        return following_stats(trace.steps, k, fast_leader_frames(ep, centre[7]), true);
    }
}

template <arm_policy A>
[[nodiscard]] auto compute_k(const Episode& ep, const SetSpec& set, const std::span<const float> values,
                             const std::size_t k, const JobConfig& cfg, Scratch& scratch) -> Checked<KResult>
{
    const auto centre = centre_point<A>();
    const auto box = box_axis<A>(set.param_index);
    const auto settings = settings_for(cfg, needs_memoryless_switch(set));
    auto out = KResult{};
    auto pool = std::vector<double>{};
    auto trace = Trace{};
    for (std::size_t j = 0; j < values.size(); ++j) {
        // In place: the rows and the pool of rates of one set at one step count.
        auto p = centre;
        p[set.param_index] = values[j];
        if (const auto done = traced_replay<A>(ReplayInputs<A>{ep, p, k, set, box, settings}, trace, scratch); !done) {
            return std::unexpected(done.error());
        }
        out.rows.push_back(make_row(values[j], trace, k, pool));
        if (set.following && j == midpoint_slot(cfg)) {
            out.following = midpoint_following<A>(ep, centre, trace, k);
        }
    }
    out.rate_count = pool.size();
    std::tie(out.rate_p5, out.rate_median) = pooled_stats(std::move(pool));
    return out;
}

[[nodiscard]] inline auto compute_set(const Episode& ep, const SetSpec& set, const JobConfig& cfg, Scratch& scratch)
    -> Checked<SetResult>
{
    const auto values = set_values(set, cfg.intervals);
    auto out = SetResult{};
    for (std::size_t s = 0; s < step_counts.size(); ++s) {
        // In place: one slot per step count.
        auto r = visit_arm(set.arm, [&]<class A>(std::type_identity<A>) {
            return compute_k<A>(ep, set, values, step_counts[s], cfg, scratch);
        });
        if (!r) {
            return std::unexpected(r.error());
        }
        out[s] = std::move(*r);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The straddling pair of one episode
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto straddle_value(const std::uint32_t index) -> float
{
    return grid_value(box_axis<sumo_arm>(sets[straddle_set].param_index), index, base_intervals * straddle_k);
}

[[nodiscard]] inline auto first_difference(const std::span<const SubStep> a, const std::span<const SubStep> b)
    -> std::int64_t
{
    const auto n = std::min(a.size(), b.size());
    const auto at = std::ranges::mismatch(a.first(n), b.first(n), std::equal_to{}, &SubStep::regime, &SubStep::regime);
    return (at.in1 == a.first(n).end()) ? std::int64_t{-1} : static_cast<std::int64_t>(at.in1 - a.begin());
}

// One side of a straddling pair: the trajectory at the given index of the grid at sixteen steps per frame.
[[nodiscard]] inline auto straddle_side(const Episode& ep, const std::uint32_t index, const float first,
                                        const cf::settings& settings, Trace& trace, Scratch& scratch)
    -> Checked<StraddleSide>
{
    const auto& set = sets[straddle_set];
    auto p = centre_point<sumo_arm>();
    p[set.param_index] = straddle_value(index);
    const auto box = box_axis<sumo_arm>(set.param_index);
    if (const auto done = traced_replay<sumo_arm>(ReplayInputs<sumo_arm>{ep, p, straddle_k, set, box, settings},
                                                  trace, scratch);
        !done) {
        return std::unexpected(done.error());
    }
    auto stats = replay_stats(trace.steps, p[set.param_index], straddle_k);
    stats.rates = {};
    return StraddleSide{p[set.param_index], trace.objective, same_float(trace.objective, first), std::move(stats)};
}

// The two trajectories of a straddling pair, along cc4 of the SUMO formulation without memory at sixteen steps per
// frame. Each objective must equal the listed one bit for bit, which is recorded here and judged by the analysis.
[[nodiscard]] inline auto compute_straddle(const Episode& ep, const StraddleEntry& entry, const JobConfig& cfg,
                                           Scratch& scratch) -> Checked<StraddleResult>
{
    const auto settings = settings_for(cfg, true);
    auto traces = std::array<Trace, 2>{};
    auto lo = straddle_side(ep, entry.index_lo, entry.objective_lo, settings, traces[0], scratch);
    if (!lo) {
        return std::unexpected(lo.error());
    }
    auto hi = straddle_side(ep, entry.index_hi, entry.objective_hi, settings, traces[1], scratch);
    if (!hi) {
        return std::unexpected(hi.error());
    }
    return StraddleResult{entry, {std::move(*lo), std::move(*hi)}, first_difference(traces[0].steps, traces[1].steps)};
}

} // namespace second_test
