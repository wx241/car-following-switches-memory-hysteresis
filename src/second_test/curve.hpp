// The changes along a curve of objectives: its rows and its counts of jumps and failures.
//
// The replay's value for failure is the largest float. A curve is written as rows, one at its first point and one at
// every point whose objective differs in its bits from the one before, so that the objective at any point is that of
// the last row at or before it.
#pragma once

#include "car_following/compare.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace second_test {

namespace cf = car_following;

// A failure is the largest float, either infinity or a value that is not a number: every value outside
// [-largest, largest).
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto is_failure(const float y) noexcept -> bool
{
    constexpr auto largest = std::numeric_limits<float>::max();
    return !(C::ge(y, -largest) && C::lt(y, largest));
}

// A jump is a nonzero change between two neighbouring points that are both not failures. Zero and negative zero are
// equal here.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto is_jump(const float a, const float b) noexcept -> bool
{
    return !is_failure<C>(a) && !is_failure<C>(b) && !C::eq(a, b);
}

// A change that is written as a row: any change of the bits of the objective.
[[nodiscard]] constexpr auto bits_differ(const float a, const float b) noexcept -> bool
{
    return std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b);
}

// The number of neighbouring pairs of y for which pred holds.
template <class R, class Pred>
[[nodiscard]] constexpr auto count_pairs(R&& y, const Pred& pred) -> std::size_t
{
    return static_cast<std::size_t>(std::ranges::count_if(std::forward<R>(y) | std::views::pairwise,
                                                          [&](const auto& ab) {
                                                              const auto [a, b] = ab;
                                                              return pred(a, b);
                                                          }));
}

// The jumps on the grid at one step per frame, which is every k-th point.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto count_subgrid_jumps(const std::span<const float> y, const std::size_t k) -> std::size_t
{
    return count_pairs(y | std::views::stride(k), is_jump<C>);
}

// A run of failures starts at a failure that is the first point or follows a point that is not one.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto count_failure_runs(const std::span<const float> y) -> std::size_t
{
    const auto first = (!y.empty() && is_failure<C>(y.front())) ? std::size_t{1} : std::size_t{0};
    return first + count_pairs(y, [](const float a, const float b) { return !is_failure<C>(a) && is_failure<C>(b); });
}

// One row: a point where the curve starts or changes.
struct ChangeRow {
    std::uint32_t index;
    float value;
    float objective;
};

struct CurveSummary {
    std::size_t points{};
    std::size_t jumps{};            // nonzero changes between neighbouring points that are not failures
    std::size_t subgrid_jumps{};    // the same on every k-th point, the grid at one step per frame
    std::size_t failure_points{};
    std::size_t failure_runs{};
    std::size_t failure_changes{};  // changes to or from a failure, which are not jumps
    std::size_t rows{};
};

struct CurveResult {
    CurveSummary summary;
    std::vector<ChangeRow> rows;
};

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto summary_of(const std::span<const float> y, const std::size_t k, const std::size_t rows)
    -> CurveSummary
{
    return {.points = y.size(),
            .jumps = count_pairs(y, is_jump<C>),
            .subgrid_jumps = count_subgrid_jumps<C>(y, k),
            .failure_points = static_cast<std::size_t>(std::ranges::count_if(y, is_failure<C>)),
            .failure_runs = count_failure_runs<C>(y),
            .failure_changes = count_pairs(y, [](const float a, const float b) {
                return is_failure<C>(a) != is_failure<C>(b);
            }),
            .rows = rows};
}

// The rows and the counts of one curve. The number of intervals must be a multiple of k, so that the grid at one step
// per frame ends at the last point.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto summarize_curve(const std::span<const float> values, const std::span<const float> y,
                                   const std::size_t k) -> CurveResult
    pre(values.size() == y.size() && k > 0)
{
    auto rows = std::views::iota(std::size_t{0}, y.size())
                | std::views::filter([y](const std::size_t i) { return i == 0 || bits_differ(y[i - 1], y[i]); })
                | std::views::transform([&](const std::size_t i) {
                      return ChangeRow{static_cast<std::uint32_t>(i), values[i], y[i]};
                  })
                | std::ranges::to<std::vector>();
    const auto summary = summary_of<C>(y, k, rows.size());
    return {summary, std::move(rows)};
}

// The objective at every point, rebuilt from the rows alone.
[[nodiscard]] inline auto rebuild_curve(const std::span<const ChangeRow> rows, const std::size_t n_points)
    -> std::vector<float>
{
    auto y = std::vector<float>(n_points);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        // In place: each row fills its own stretch of the curve.
        const auto end = (r + 1 < rows.size()) ? std::size_t{rows[r + 1].index} : n_points;
        std::ranges::fill(std::span{y}.subspan(rows[r].index, end - rows[r].index), rows[r].objective);
    }
    return y;
}

} // namespace second_test
