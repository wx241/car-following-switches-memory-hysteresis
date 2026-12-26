// The quantities read from the record of one replay: the classes of crossing, the near misses and the margin of part
// two, and the following stays of part three.
//
// A sub-step with a side is one at which the scanned comparison flips inside the box. Its gated quantity is the scanned
// value less the flip value, in double, and the sign of that quantity is the side the flip value gives. A crossing is a
// sub-step whose side differs from the side of the sub-step before it.
#pragma once

#include "core.hpp"
#include "flip.hpp"

#include "car_following/compare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

namespace second_test {

inline constexpr std::int8_t no_side = -1;

// One sub-step. The flip value is not a number when the scanned comparison does not flip inside the box.
struct SubStep {
    float dv;
    float flip;
    Regime regime;
    std::int8_t side;  // 1 when the scanned comparison holds, 0 when it does not, no_side without a flip value
    Part part;
};

[[nodiscard]] constexpr auto has_side(const SubStep& s) noexcept -> bool
{
    return s.side != no_side;
}

[[nodiscard]] inline auto gated(const float x, const SubStep& s) noexcept -> double
{
    return static_cast<double>(x) - static_cast<double>(s.flip);
}

// ---------------------------------------------------------------------------------------------------------------------
// The crossings
// ---------------------------------------------------------------------------------------------------------------------

enum class CrossingClass : std::uint8_t { transversal, pushed_back, returning, unclassified };

// The class of the crossing at sub-step i. Unclassified if step i + 1 does not exist or has no side, if the binding
// part of the SUMO formulation's closing test differs among steps i - 1, i and i + 1, or if the change before or after
// is exactly zero, since a zero has no sign. Returning if step i + 1 is back on the old side. Transversal if the two
// changes have the same sign, and pushed back if they have opposite signs.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto classify_crossing(const std::span<const SubStep> s, const std::size_t i, const float x) noexcept
    -> CrossingClass
    pre(i > 0 && i < s.size())
{
    if (i + 1 >= s.size() || !has_side(s[i + 1])) {
        return CrossingClass::unclassified;
    }
    if (s[i - 1].part != s[i].part || s[i + 1].part != s[i].part) {
        return CrossingClass::unclassified;
    }
    if (s[i + 1].side == s[i - 1].side) {
        return CrossingClass::returning;
    }
    const auto before = gated(x, s[i]) - gated(x, s[i - 1]);
    const auto after = gated(x, s[i + 1]) - gated(x, s[i]);
    if (C::eq(before, 0.0) || C::eq(after, 0.0)) {
        return CrossingClass::unclassified;
    }
    return (C::gt(before, 0.0) == C::gt(after, 0.0)) ? CrossingClass::transversal : CrossingClass::pushed_back;
}

// The rate of a transversal crossing: the smaller of the two changes divided by the step 0.1/k s, in the parameter's
// units per second.
[[nodiscard]] inline auto crossing_rate(const std::span<const SubStep> s, const std::size_t i, const float x,
                                        const std::size_t k) noexcept -> double
{
    const auto before = std::abs(gated(x, s[i]) - gated(x, s[i - 1]));
    const auto after = std::abs(gated(x, s[i + 1]) - gated(x, s[i]));
    return std::min(before, after) * static_cast<double>(k) / frame_seconds;
}

[[nodiscard]] inline auto crossing_indices(const std::span<const SubStep> s) -> std::vector<std::size_t>
{
    return std::views::iota(std::size_t{1}, std::max<std::size_t>(s.size(), 1))
           | std::views::filter([s](const std::size_t i) {
                 return has_side(s[i]) && has_side(s[i - 1]) && s[i].side != s[i - 1].side;
             })
           | std::ranges::to<std::vector>();
}

// The distance in sub-steps from each sub-step to the nearest crossing, or the largest size_t if there is none.
[[nodiscard]] inline auto distance_to_crossings(const std::size_t n, const std::span<const std::size_t> crossings)
    -> std::vector<std::size_t>
{
    constexpr auto far = std::numeric_limits<std::size_t>::max();
    auto d = std::vector<std::size_t>(n, far);
    auto last = std::optional<std::size_t>{};
    for (std::size_t i = 0, c = 0; i < n; ++i) {
        // In place: one pass over the sub-steps, carrying the last crossing behind and the next one ahead.
        while (c < crossings.size() && crossings[c] <= i) {
            last = crossings[c++];
        }
        const auto back = last ? i - *last : far;
        const auto ahead = (c < crossings.size()) ? crossings[c] - i : far;
        d[i] = std::min(back, ahead);
    }
    return d;
}

// Whether sub-step i, which has a side, is a near miss: its absolute gated quantity is smaller than the larger of its
// changes to the neighbouring sub-steps that have a side.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto is_near_miss(const std::span<const SubStep> s, const std::size_t i, const float x) noexcept -> bool
{
    const auto g = gated(x, s[i]);
    auto largest = -1.0;
    if (i > 0 && has_side(s[i - 1])) {
        largest = std::max(largest, std::abs(g - gated(x, s[i - 1])));
    }
    if (i + 1 < s.size() && has_side(s[i + 1])) {
        largest = std::max(largest, std::abs(gated(x, s[i + 1]) - g));
    }
    return C::lt(std::abs(g), largest);
}

using RegimePairs = std::array<std::size_t, max_regimes * max_regimes>;

// The quantities of part two for one replay.
struct ReplayStats {
    std::size_t substeps{};
    std::size_t sided{};
    std::size_t no_flip{};
    std::array<std::size_t, 4> classes{};  // by CrossingClass
    std::size_t crossings{};
    std::size_t crossings_gap_part{};
    std::size_t near_misses{};
    std::optional<double> margin{};
    std::vector<double> rates{};           // of the transversal crossings, in the order of the sub-steps
    std::int64_t last_event{-1};           // the last pushed-back or returning crossing or near miss
    RegimePairs regime_pairs{};
    std::size_t regime_changes{};
};

[[nodiscard]] inline auto regime_pairs_of(const std::span<const SubStep> s) -> RegimePairs
{
    auto pairs = RegimePairs{};
    for (const auto& [a, b] : s | std::views::pairwise) {
        // In place: a count per ordered pair of regimes.
        if (a.regime != b.regime) {
            ++pairs[a.regime * max_regimes + b.regime];
        }
    }
    return pairs;
}

// The crossings: their classes, their rates, the binding part and the last crossing that is not transversal.
template <cf::comparison_policy C = cf::plain>
auto add_crossings(ReplayStats& r, const std::span<const SubStep> s, const std::span<const std::size_t> crossings,
                   const float x, const std::size_t k) -> void
{
    for (const auto i : crossings) {
        // In place: the counts of one replay.
        const auto c = classify_crossing<C>(s, i, x);
        ++r.classes[static_cast<std::size_t>(c)];
        if (c == CrossingClass::transversal) {
            r.rates.push_back(crossing_rate(s, i, x, k));
        }
        if (c == CrossingClass::pushed_back || c == CrossingClass::returning) {
            r.last_event = std::max(r.last_event, static_cast<std::int64_t>(i));
        }
        if (s[i].part == Part::gap) {
            ++r.crossings_gap_part;
        }
    }
}

// The margin and the near misses, over the sub-steps with a side that lie at least one frame, k sub-steps, from every
// crossing.
template <cf::comparison_policy C = cf::plain>
auto add_margin(ReplayStats& r, const std::span<const SubStep> s, const std::span<const std::size_t> crossings,
                const float x, const std::size_t k) -> void
{
    const auto distance = distance_to_crossings(s.size(), crossings);
    for (std::size_t i = 0; i < s.size(); ++i) {
        // In place: the margin and the counts of one replay.
        if (!has_side(s[i]) || distance[i] < k) {
            continue;
        }
        const auto g = std::abs(gated(x, s[i]));
        r.margin = r.margin ? std::min(*r.margin, g) : g;
        if (is_near_miss<C>(s, i, x)) {
            ++r.near_misses;
            r.last_event = std::max(r.last_event, static_cast<std::int64_t>(i));
        }
    }
}

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto replay_stats(const std::span<const SubStep> s, const float x, const std::size_t k) -> ReplayStats
{
    auto r = ReplayStats{};
    r.substeps = s.size();
    r.sided = static_cast<std::size_t>(std::ranges::count_if(s, has_side));
    r.no_flip = r.substeps - r.sided;
    const auto crossings = crossing_indices(s);
    r.crossings = crossings.size();
    add_crossings<C>(r, s, crossings, x, k);
    add_margin<C>(r, s, crossings, x, k);
    r.regime_pairs = regime_pairs_of(s);
    r.regime_changes = std::ranges::fold_left(r.regime_pairs, std::size_t{0}, std::plus{});
    return r;
}

// The median, the mean of the two middle values when the count is even, and the 5th percentile, the smallest value with
// at least 5 percent of the values at or below it, the value of rank ceil(0.05 n). Both take a sorted range.
[[nodiscard]] inline auto median_sorted(const std::span<const double> v) -> std::optional<double>
{
    if (v.empty()) {
        return std::nullopt;
    }
    const auto m = v.size() / 2;
    return (v.size() % 2 != 0) ? v[m] : (v[m - 1] + v[m]) / 2.0;
}

[[nodiscard]] inline auto percentile5_sorted(const std::span<const double> v) -> std::optional<double>
{
    if (v.empty()) {
        return std::nullopt;
    }
    const auto rank = (v.size() + 19) / 20;
    return v[rank - 1];
}

[[nodiscard]] inline auto sorted_median(std::vector<double> v) -> std::optional<double>
{
    std::ranges::sort(v);
    return median_sorted(v);
}

} // namespace second_test
