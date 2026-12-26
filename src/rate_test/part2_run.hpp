// The runs of the second part for one arm and vector: a cosine leader at one period and step, or the steady leader at
// one middle speed, period, step and repeat.
//
// The follower starts at the leader's speed v_max, at the arm's starting spacing, with the stored value at -cc7 for a
// model with memory. Each replicate is binned on its own, and the mean paths of the replicates that did not collide
// give the pair areas. The steps in each regime, the activations of a model's guards and the change of the gap are
// counted over the kept cycles. Behind the steady leader, the first replicate's kept path also gives the period T and
// the orbit area O of the follower's own oscillation. The path of replicate 0 at the vector of slot 0, a block's
// midpoint or its one vector, at k = 1 is kept at every step behind a cosine leader.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "leaders.hpp"
#include "loop.hpp"
#include "part2.hpp"
#include "window.hpp"

#include "car_following/compare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <vector>

namespace rate_test {

// One sample of a kept path: the time since the end of the warm-up, the leader's and the follower's speeds, and the
// spacing.
struct path_sample {
    float tau;
    float v_leader;
    float v;
    float spacing;
};

// The follower's own oscillation over a path: the mean time between upward crossings of the mean speed, the number of
// whole periods, and the mean over those periods of the area of each period's path, closed by a segment.
struct own_oscillation {
    double period = std::numeric_limits<double>::quiet_NaN();
    double orbit_area = std::numeric_limits<double>::quiet_NaN();
    std::size_t periods = 0;
};

struct loop_result {
    std::size_t replicates_kept = 0;
    std::size_t replicates_collided = 0;
    std::size_t bins = 0;
    std::vector<double> empty_bins;  // per replicate, in replicate order
    std::vector<double> collided;    // 1 for a replicate that collided, per replicate
    pair_table pairs;                // over the kept replicates, in replicate order
    double mean_path_area = std::numeric_limits<double>::quiet_NaN();
    double raw_median_area = std::numeric_limits<double>::quiet_NaN();
    double raw_mean_area = std::numeric_limits<double>::quiet_NaN();
    std::size_t raw_cycles = 0;
    double scatter_spacing = 0.0;
    double scatter_speed = 0.0;
    double own_std_spacing = 0.0;
    double own_range_spacing = 0.0;
    std::array<double, regime_codes> regimes{};  // steps over the kept cycles, summed over the kept replicates
    double guards = 0.0;                         // activations over the kept cycles, summed over the kept replicates
    double gap_change_per_cycle = std::numeric_limits<double>::quiet_NaN();
    own_oscillation own{};
};

// The number of steps that reach the time t at k steps per frame.
[[nodiscard]] inline auto steps_to_reach(const double t, const std::size_t k) -> std::size_t
{
    return static_cast<std::size_t>(std::ceil(t * static_cast<double>(frames_per_second) * static_cast<double>(k))) + 1;
}

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto own_oscillation_of(const std::span<const double> s, const std::span<const double> v, const double dt)
    -> own_oscillation
{
    auto out = own_oscillation{};
    if (v.empty()) {
        return out;
    }
    const auto [lo, hi] = std::ranges::minmax(v);
    const auto mean = std::ranges::fold_left(v, 0.0, std::plus{}) / static_cast<double>(v.size());
    const auto band = crossing_band_share * (hi - lo);
    auto crossings = std::vector<std::size_t>{};
    auto armed = false;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const auto crossed = armed && C::ge(v[i], mean);
        armed = (armed && !crossed) || C::lt(v[i], mean - band);
        if (crossed) {
            crossings.push_back(i);
        }
    }
    if (crossings.size() < 2) {
        return out;
    }
    out.periods = crossings.size() - 1;
    out.period = static_cast<double>(crossings.back() - crossings.front()) * dt / static_cast<double>(out.periods);
    auto total = 0.0;
    for (std::size_t p = 0; p + 1 < crossings.size(); ++p) {
        const auto from = crossings[p];
        const auto count = crossings[p + 1] - from;
        total += detail::closed_area(s.subspan(from, count), v.subspan(from, count));
    }
    out.orbit_area = total / static_cast<double>(out.periods);
    return out;
}

// What the replicates of a leader add up to while they run.
template <cf::comparison_policy C>
struct replicate_totals {
    mean_paths paths;
    std::vector<double> raw;
    scatter_sums scatter;
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    double gap_change = 0.0;
};

// Fills the summary of a result from the totals of its kept replicates.
template <cf::comparison_policy C>
auto summarize(const replicate_totals<C>& t, const std::size_t kept_cycles, loop_result& out) -> void
{
    out.pairs = pair_areas(t.paths);
    out.mean_path_area = mean_path_area(t.paths);
    out.raw_cycles = t.raw.size();
    out.raw_median_area = detail::median_of<C>(t.raw);
    if (!t.raw.empty()) {
        out.raw_mean_area = std::ranges::fold_left(t.raw, 0.0, std::plus{}) / static_cast<double>(t.raw.size());
    }
    const auto& x = t.scatter;
    if (x.samples > 0.0) {
        const auto mean_s = x.sum_s / x.samples;
        out.scatter_spacing = std::sqrt(larger<C>(0.0, x.about_s / x.samples));
        out.scatter_speed = std::sqrt(larger<C>(0.0, x.about_v / x.samples));
        out.own_std_spacing = std::sqrt(larger<C>(0.0, x.sum_ss / x.samples - mean_s * mean_s));
        out.own_range_spacing = t.high - t.low;
    }
    if (out.replicates_kept > 0) {
        out.gap_change_per_cycle = t.gap_change / static_cast<double>(out.replicates_kept * kept_cycles);
    }
}

// One replicate behind a leader of the given profile: binned, its regimes and gap counted over the kept cycles, and
// its kept samples passed to a sink.
template <arm A, class Profile, cf::comparison_policy C, class Sink>
auto run_replicate(const typename A::template params<float>& p, const Profile& profile, const double start_speed,
                   const double period, const std::size_t k, const replication& rep, replicate_totals<C>& totals,
                   loop_result& out, const Sink& keep) -> void
{
    const auto n_bins = bins_for(period, k);
    auto b = phase_binner<C>{profile.warm_up, period, n_bins, rep.cycles_run()};
    const auto start = start_by_spacing<double>{A::template start_spacing<double>(p, start_speed), start_speed};
    auto run = follower_run<A, double, C>{p, later_parts_memory<A>(), profile_leader<double, Profile, C>(profile, k), k,
                                         0.0, start};
    const auto first = profile.warm_up + static_cast<double>(cycles_dropped) * period;
    const auto last = profile.warm_up + static_cast<double>(rep.cycles_run()) * period;
    auto first_s = std::numeric_limits<double>::quiet_NaN();
    auto last_s = first_s;
    const auto sink = [&](const trajectory_sample<double>& s) {
        b.add(s.t, s.spacing, s.v);
        if (b.kept(s.t)) {
            first_s = std::isnan(first_s) ? s.spacing : first_s;
            last_s = s.spacing;
            keep(s);
        }
    };
    run.advance(steps_to_reach(first, k), sink);
    const auto at_first = run.counts();
    run.advance(steps_to_reach(last, k) - std::min(run.counts().steps, steps_to_reach(last, k)), sink);
    b.finish();
    out.empty_bins.push_back(static_cast<double>(b.empty_bins()));
    out.collided.push_back(run.counts().collided ? 1.0 : 0.0);
    if (run.counts().collided) {
        ++out.replicates_collided;
        return;
    }
    ++out.replicates_kept;
    for (std::size_t i = 0; i < regime_codes; ++i) {
        out.regimes[i] += static_cast<double>(run.counts().regimes[i] - at_first.regimes[i]);
    }
    out.guards += static_cast<double>(run.counts().guard_activations - at_first.guard_activations);
    append_path(totals.paths, b.bins());
    totals.raw.insert(totals.raw.end(), b.raw_areas().begin(), b.raw_areas().end());
    const auto x = scatter_of<C>(b.bins());
    totals.scatter = {totals.scatter.samples + x.samples, totals.scatter.about_s + x.about_s,
                      totals.scatter.about_v + x.about_v, totals.scatter.sum_s + x.sum_s,
                      totals.scatter.sum_ss + x.sum_ss};
    totals.low = smaller<C>(totals.low, b.spacing_low());
    totals.high = larger<C>(totals.high, b.spacing_high());
    totals.gap_change += last_s - first_s;
}

// The cosine runs of one leader at one step.
template <arm A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_cosine(const typename A::template params<float>& p, const leader_config& config,
                              const std::size_t k, const replication& rep, std::vector<path_sample>* const path)
    -> loop_result
{
    auto totals = replicate_totals<C>{};
    auto out = loop_result{};
    out.bins = bins_for(config.period, k);
    for (std::size_t r = 0; r < rep.replicates; ++r) {
        const auto tw = warm_up_of(warm_up_key(0, config.index, config.period_index, r));
        const auto profile = cosine_profile{config.v_max, config.v_min, config.period, tw};
        auto* const kept = (r == 0) ? path : nullptr;
        const auto keep = [&](const trajectory_sample<double>& s) {
            if (kept != nullptr) {
                kept->push_back({static_cast<float>(s.t - tw), static_cast<float>(s.v_leader),
                                 static_cast<float>(s.v), static_cast<float>(s.spacing)});
            }
        };
        run_replicate<A, cosine_profile, C>(p, profile, config.v_max, config.period, k, rep, totals, out, keep);
    }
    summarize(totals, rep.kept_cycles, out);
    return out;
}

// The steady leader's runs at one middle speed, period, step and repeat: a set of replicates of its own, binned by the
// phase of the period.
template <arm A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_steady(const typename A::template params<float>& p, const std::size_t speed_index,
                              const std::size_t period_index, const std::size_t k, const std::size_t repeat,
                              const replication& rep) -> loop_result
{
    const auto v = steady_speeds[speed_index];
    const auto period = period_at(period_index);
    auto totals = replicate_totals<C>{};
    auto out = loop_result{};
    out.bins = bins_for(period, k);
    auto first_s = std::vector<double>{};
    auto first_v = std::vector<double>{};
    for (std::size_t r = 0; r < rep.replicates; ++r) {
        const auto tw = warm_up_of(warm_up_key(repeat, speed_index, period_index, r));
        const auto keep = [&](const trajectory_sample<double>& s) {
            if (r == 0) {
                first_s.push_back(s.spacing);
                first_v.push_back(s.v);
            }
        };
        run_replicate<A, steady_profile, C>(p, steady_profile{v, tw}, v, period, k, rep, totals, out, keep);
    }
    summarize(totals, rep.kept_cycles, out);
    out.own = own_oscillation_of<C>(first_s, first_v, step_of<double>(k));
    return out;
}

} // namespace rate_test
