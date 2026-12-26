// The text of the outputs of the transversality test, and its record.
//
// Every float is converted to double, which is exact, and printed by std::format's default, the shortest text that
// reads back to the same double, so a reader in double gets the float's exact value. A value that does not exist is an
// empty field.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "data.hpp"
#include "job.hpp"

#include "car_following/replay_simd.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

// The build script passes its compiler options in this macro, so that the record can state them.
#ifndef SECOND_TEST_BUILD_FLAGS
#define SECOND_TEST_BUILD_FLAGS "not recorded, because the program was not built by build_second_test.bat"
#endif

namespace second_test {

[[nodiscard]] inline auto num(const float f) -> std::string
{
    return std::format("{}", static_cast<double>(f));
}

[[nodiscard]] inline auto num(const std::optional<double> d) -> std::string
{
    return d ? std::format("{}", *d) : std::string{};
}

[[nodiscard]] inline auto set_key(const SetSpec& s) -> std::string
{
    return std::format("{},{},{}", set_model_name(s), version_name(s.ver), s.param_name);
}

// ---------------------------------------------------------------------------------------------------------------------
// Part one
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::string_view curve_changes_header =
    "episode,model,parameter,memory,k,index,value,objective,failure\n";
inline constexpr std::string_view curve_summary_header =
    "episode,model,parameter,memory,k,points,changes_full,changes_subgrid,failure_points,failure_runs,failure_changes,"
    "rows\n";

[[nodiscard]] inline auto curve_rows_text(const std::int32_t id, const CurveKey& key, const CurveResult& c)
    -> std::string
{
    auto out = std::string{};
    for (const auto& r : c.rows) {
        // In place: the block of one curve.
        std::format_to(std::back_inserter(out), "{},{},{},{},{},{},{},{},{}\n", id, curve_model_name, curve_param_name,
                       version_name(key.ver), key.k(), r.index, num(r.value), num(r.objective),
                       is_failure(r.objective) ? 1 : 0);
    }
    return out;
}

[[nodiscard]] inline auto curve_line(const std::int32_t id, const CurveKey& key, const CurveResult& c) -> std::string
{
    const auto& s = c.summary;
    return std::format("{},{},{},{},{},{},{},{},{},{},{},{}\n", id, curve_model_name, curve_param_name,
                       version_name(key.ver), key.k(), s.points, s.jumps, s.subgrid_jumps, s.failure_points,
                       s.failure_runs, s.failure_changes, s.rows);
}

// Writes the curves through sink in the order: version, episode, step count, index.
template <class Sink, class Text>
auto write_curves(const Sink& sink, const std::string_view header, const std::span<const Episode> eps,
                  const std::span<const EpisodeResult> res, const Text& text) -> void
{
    sink(header);
    for (const auto v : curve_versions) {
        for (std::size_t e = 0; e < eps.size(); ++e) {
            for (std::size_t i = 0; i < curve_keys.size(); ++i) {
                if (curve_keys[i].ver == v) {
                    sink(text(eps[e].header.episode_id, curve_keys[i], res[e].curves[i]));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Part two
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::string_view replays_header =
    "model,memory,parameter,episode,k,value_index,value,objective,substeps,sided_steps,no_flip_steps,crossings,"
    "transversal,pushed_back,returning,unclassified,crossings_gap_part,near_misses,margin,rate_count,rate_p5,"
    "rate_median,last_event_substep,regime_changes,floor_binds,floor_binds_zero_speed,clamp_binds,unreadable_steps\n";

inline constexpr std::string_view transversality_header =
    "model,memory,parameter,episode,k,values,substeps,sided_steps,no_flip_steps,crossings,transversal,pushed_back,"
    "returning,unclassified,crossings_gap_part,near_misses,smallest_margin,rate_count,rate_p5,rate_median,"
    "regime_changes,floor_binds,floor_binds_zero_speed,clamp_binds,unreadable_steps\n";

inline constexpr std::string_view regime_changes_header = "model,memory,parameter,episode,k,scope,from,to,count\n";

[[nodiscard]] inline auto class_counts(const ReplayStats& s) -> std::string
{
    return std::format("{},{},{},{},{}", s.crossings, s.classes[0], s.classes[1], s.classes[2], s.classes[3]);
}

[[nodiscard]] inline auto counts_text(const StepCounts& c) -> std::string
{
    return std::format("{},{},{},{}", c.floor_binds, c.floor_binds_zero_speed, c.clamp_binds, c.unreadable);
}

[[nodiscard]] inline auto replay_line(const SetSpec& set, const std::int32_t id, const std::size_t k,
                                      const std::size_t j, const ReplayRow& r) -> std::string
{
    const auto& s = r.stats;
    return std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", set_key(set), id, k, j,
                       num(r.value), num(r.objective), s.substeps, s.sided, s.no_flip, class_counts(s),
                       s.crossings_gap_part, s.near_misses, num(s.margin), r.rate_count, num(r.rate_p5),
                       num(r.rate_median), s.last_event, s.regime_changes, counts_text(r.counts));
}

[[nodiscard]] constexpr auto operator+(const StepCounts& a, const StepCounts& b) noexcept -> StepCounts
{
    return {a.floor_binds + b.floor_binds, a.floor_binds_zero_speed + b.floor_binds_zero_speed,
            a.clamp_binds + b.clamp_binds, a.unreadable + b.unreadable};
}

// The sum of two replays' quantities, with the smaller margin.
[[nodiscard]] inline auto add_stats(ReplayStats s, const ReplayStats& r) -> ReplayStats
{
    s.substeps += r.substeps;
    s.sided += r.sided;
    s.no_flip += r.no_flip;
    s.crossings += r.crossings;
    std::ranges::transform(s.classes, r.classes, s.classes.begin(), std::plus{});
    s.crossings_gap_part += r.crossings_gap_part;
    s.near_misses += r.near_misses;
    if (r.margin) {
        s.margin = s.margin ? std::min(*s.margin, *r.margin) : *r.margin;
    }
    s.regime_changes += r.regime_changes;
    std::ranges::transform(s.regime_pairs, r.regime_pairs, s.regime_pairs.begin(), std::plus{});
    return s;
}

// The sums over the values of one set at one step count, and the smallest margin over them.
[[nodiscard]] inline auto summed(const KResult& kr) -> std::pair<ReplayStats, StepCounts>
{
    return std::ranges::fold_left(kr.rows, std::pair<ReplayStats, StepCounts>{},
                                  [](std::pair<ReplayStats, StepCounts> acc, const ReplayRow& r) {
                                      return std::pair{add_stats(std::move(acc.first), r.stats), acc.second + r.counts};
                                  });
}

[[nodiscard]] inline auto transversality_line(const SetSpec& set, const std::int32_t id, const std::size_t k,
                                              const KResult& kr) -> std::string
{
    const auto [s, c] = summed(kr);
    return std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", set_key(set), id, k, kr.rows.size(),
                       s.substeps, s.sided, s.no_flip, class_counts(s), s.crossings_gap_part, s.near_misses,
                       num(s.margin), kr.rate_count, num(kr.rate_p5), num(kr.rate_median), s.regime_changes,
                       counts_text(c));
}

[[nodiscard]] inline auto regime_names_of(const SetSpec& set) -> std::array<std::string_view, max_regimes>
{
    return visit_arm(set.arm, []<class A>(std::type_identity<A>) { return A::regime_names; });
}

[[nodiscard]] inline auto pairs_lines(const SetSpec& set, const std::int32_t id, const std::size_t k,
                                      const std::string_view scope, const RegimePairs& pairs) -> std::string
{
    const auto names = regime_names_of(set);
    auto out = std::string{};
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        // In place: one line per ordered pair that occurs.
        if (pairs[i] == 0) {
            continue;
        }
        std::format_to(std::back_inserter(out), "{},{},{},{},{},{},{}\n", set_key(set), id, k, scope,
                       names[i / max_regimes], names[i % max_regimes], pairs[i]);
    }
    return out;
}

// Writes one line or block per set, episode and step count.
template <class Sink, class Text>
auto write_sets(const Sink& sink, const std::string_view header, const std::span<const Episode> eps,
                const std::span<const EpisodeResult> res, const Text& text) -> void
{
    sink(header);
    for (std::size_t s = 0; s < sets.size(); ++s) {
        for (std::size_t e = 0; e < eps.size(); ++e) {
            for (std::size_t ks = 0; ks < step_counts.size(); ++ks) {
                sink(text(sets[s], eps[e].header.episode_id, step_counts[ks], res[e].sets[s][ks]));
            }
        }
    }
}

[[nodiscard]] inline auto replay_block(const SetSpec& set, const std::int32_t id, const std::size_t k,
                                       const KResult& kr) -> std::string
{
    auto out = std::string{};
    for (std::size_t j = 0; j < kr.rows.size(); ++j) {
        // In place: the block of one set at one step count.
        out += replay_line(set, id, k, j, kr.rows[j]);
    }
    return out;
}

[[nodiscard]] inline auto regime_block(const SetSpec& set, const std::int32_t id, const std::size_t k,
                                       const KResult& kr, const std::size_t mid) -> std::string
{
    return pairs_lines(set, id, k, "all", summed(kr).first.regime_pairs)
           + pairs_lines(set, id, k, "midpoint", kr.rows[mid].stats.regime_pairs);
}

} // namespace second_test
