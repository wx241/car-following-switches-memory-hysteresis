// The constants of the transversality test and the grid of values along one parameter.
//
// A parameter is scanned over its whole calibration box. At k integration steps per frame the grid has 8,000 k
// intervals, so that the grid at one step per frame is every k-th point of every finer grid. Every value is computed in
// double and rounded once to float.
//
// The constants that count frames, the scoring interval, the grid and the step counts, are those of episodes at 10
// frames per second, `frame_rate`, and the test refuses an episode at any other rate.
#pragma once

#include "car_following/episode.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <ranges>
#include <string>
#include <vector>

namespace second_test {

namespace cf = car_following;

using Error = std::string;
template <class T>
using Result = std::expected<T, Error>;

// The frame rate of every episode the test reads, in frames per second.
inline constexpr std::int32_t frame_rate = cf::version_1_frame_rate;
static_assert(frame_rate == 10);

// The objective scores the speed residual of every frame, every 0.1 s at the test's frame rate, with an
// autoregressive error of order two whose two parameters, z1 and z2, are zero.
inline constexpr std::size_t residual_stride = 1;
static_assert(residual_stride == 1);
inline constexpr std::size_t ar_order = 2;

// At k steps per frame a curve has 8,000 k intervals and 8,000 k + 1 points.
inline constexpr std::size_t base_intervals = 8000;

// The step counts, in increasing order.
inline constexpr std::array<std::size_t, 5> step_counts{1, 2, 4, 8, 16};
static_assert(std::ranges::is_sorted(step_counts) && step_counts.front() == 1);

// The settings of every replay of the test: the scoring interval above, the plain models, and the SUMO formulation
// with or without the memory of its following regime.
[[nodiscard]] constexpr auto run_settings(const bool memoryless) noexcept -> cf::settings
{
    return {.w99_sumo_memoryless = memoryless, .ar_residual_stride = residual_stride};
}

// An interval of a parameter, in double.
struct Axis {
    double lo;
    double hi;
};

[[nodiscard]] constexpr auto midpoint(const Axis a) noexcept -> double
{
    return (a.lo + a.hi) / 2.0;
}

// The number of intervals at k steps per frame, for a grid of base intervals at one step per frame.
[[nodiscard]] constexpr auto grid_intervals(const std::size_t base, const std::size_t k) noexcept -> std::size_t
{
    return base * k;
}

// The value at point i of a grid of n intervals over the whole range, lo + i (hi - lo) / n, in double and rounded once
// to float. For the points of the grid at one step per frame, i = j k and n = 8,000 k, the product i (hi - lo) is exact
// in double, so the point equals point j of that grid bit for bit.
[[nodiscard]] constexpr auto grid_value(const Axis a, const std::size_t i, const std::size_t n) noexcept -> float
    pre(n > 0)
{
    return static_cast<float>(a.lo + static_cast<double>(i) * (a.hi - a.lo) / static_cast<double>(n));
}

[[nodiscard]] inline auto grid_values(const Axis a, const std::size_t n) -> std::vector<float>
{
    return std::views::iota(std::size_t{0}, n + 1)
           | std::views::transform([a, n](const std::size_t i) { return grid_value(a, i, n); })
           | std::ranges::to<std::vector>();
}

} // namespace second_test
