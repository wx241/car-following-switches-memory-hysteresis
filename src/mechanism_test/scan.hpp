// The scan of the objective along one parameter of SUMO's Wiedemann 99: the model and its settings, the parameter
// point, the grid of values, the objective at each value, and the jumps and failures along a curve.
//
// The objective is the likelihood of the autoregressive error model of order two on the speed residual, scored at
// every frame, with z1 = z2 = 0, from the scalar replay at k steps per frame with the memory of the regime of following
// on. The other parameters sit at the midpoint of the box.
#pragma once

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_substep_simd.hpp"
#include "car_following/settings.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace mechanism_test {

namespace cf = car_following;

using sumo = cf::w99_sumo;

// ---------------------------------------------------------------------------------------------------------------------
// The constants of the experiment
// ---------------------------------------------------------------------------------------------------------------------

// The frame rate of every episode the experiment reads, in frames per second. The constants below that count frames,
// the scoring interval, the grid and the step counts, and the frames a visit must last, are those of this rate, and an
// episode at any other rate is refused.
inline constexpr std::int32_t frame_rate = cf::version_1_frame_rate;
static_assert(frame_rate == 10);

// The residual is scored at every frame, one every 0.1 s at the experiment's frame rate.
inline constexpr std::size_t residual_stride = 1;
static_assert(residual_stride == 1);

// The order of the error model. Its two parameters, z1 and z2, are zero.
inline constexpr std::size_t ar_order = 2;

// At k steps per frame a curve has 8,000 k intervals and 8,000 k + 1 points.
inline constexpr std::size_t base_intervals = 8000;

// The step counts, in increasing order.
inline constexpr std::array<std::size_t, 5> step_counts{1, 2, 4, 8, 16};
static_assert(std::ranges::is_sorted(step_counts) && step_counts.front() == 1);

// The settings every evaluation uses: the memory on and the residual at every frame.
inline constexpr cf::settings run_settings{.w99_sumo_memoryless = false, .ar_residual_stride = residual_stride};

inline constexpr std::size_t model_param_count = cf::parameter_count<sumo::params>;
inline constexpr auto model_param_names = cf::parameter_names<sumo::params>;
inline constexpr auto model_bounds = cf::parameter_bounds<sumo::params>;

// A parameter vector of the model followed by z1 and z2, the layout the scalar replay reads.
inline constexpr std::size_t point_size = model_param_count + ar_order;
using point = std::array<float, point_size>;

// The place of a parameter in the model's vector, found by its name at compile time.
[[nodiscard]] consteval auto parameter_index(const std::string_view name) -> std::size_t
{
    const auto found = std::ranges::find(model_param_names, name);
    if (found == model_param_names.end()) {
        throw "the model has no parameter of this name";
    }
    return static_cast<std::size_t>(found - model_param_names.begin());
}

// The parameter scanned, cc4, and the parameter of the hold of the regime of following, cc7.
inline constexpr std::size_t cc4_index = parameter_index("cc4");
inline constexpr std::size_t cc7_index = parameter_index("cc7");

// ---------------------------------------------------------------------------------------------------------------------
// The centre and the grid
// ---------------------------------------------------------------------------------------------------------------------

// An interval of a parameter, in double.
struct axis {
    double lo;
    double hi;
};

[[nodiscard]] constexpr auto midpoint(const axis a) noexcept -> double
{
    return (a.lo + a.hi) / 2.0;
}

// The box of parameter q.
[[nodiscard]] constexpr auto box_axis(const std::size_t q) noexcept -> axis
{
    return {static_cast<double>(model_bounds[q].lower), static_cast<double>(model_bounds[q].upper)};
}

// The centre: the midpoint of each parameter's range, computed in double and rounded once to float, followed by
// z1 = z2 = 0.
static_assert(ar_order == 2, "the centre lists z1 and z2");
inline constexpr point centre = []<std::size_t... Q>(std::index_sequence<Q...>) consteval {
    return point{static_cast<float>(midpoint(box_axis(Q)))..., 0.0f, 0.0f};
}(std::make_index_sequence<model_param_count>{});

// The centre with the scanned parameter set to x.
[[nodiscard]] constexpr auto point_at(const float x) noexcept -> point
{
    auto p = centre;
    p[cc4_index] = x;
    return p;
}

// The number of intervals at k steps per frame, for a grid of base intervals at one step per frame.
[[nodiscard]] constexpr auto grid_intervals(const std::size_t base, const std::size_t k) noexcept -> std::size_t
{
    return base * k;
}

// The value at point i of a grid of n intervals over the whole range, lo + i (hi - lo) / n, computed in double and
// rounded once to float. At i = j k and n = 8,000 k the point equals point j of the grid at one step per frame.
[[nodiscard]] constexpr auto grid_value(const axis a, const std::size_t i, const std::size_t n) noexcept -> float
{
    return static_cast<float>(a.lo + static_cast<double>(i) * (a.hi - a.lo) / static_cast<double>(n));
}

[[nodiscard]] inline auto grid_values(const axis a, const std::size_t n) -> std::vector<float>
{
    return std::views::iota(std::size_t{0}, n + 1)
           | std::views::transform([a, n](const std::size_t i) { return grid_value(a, i, n); })
           | std::ranges::to<std::vector>();
}

// ---------------------------------------------------------------------------------------------------------------------
// The objective
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto point_span(const point& p) noexcept -> std::span<const float, point_size>
{
    return std::span<const float, point_size>{p};
}

// The objective at point p and k steps per frame.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto objective(const cf::Episode& ep, const point& p, const std::size_t k) -> float
{
    return cf::replay_episode_ar_substep_scalar<sumo, ar_order, C>(ep, point_span(p), k, run_settings);
}

// The objectives along cc4 through the centre, at each value given.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto curve_objectives(const cf::Episode& ep, const std::span<const float> values, const std::size_t k)
    -> std::vector<float>
{
    return values | std::views::transform([&](const float x) { return objective<C>(ep, point_at(x), k); })
           | std::ranges::to<std::vector>();
}

// ---------------------------------------------------------------------------------------------------------------------
// The changes along a curve
// ---------------------------------------------------------------------------------------------------------------------

// The replay's value for a failure is the largest float. A value that is not finite counts as a failure too; the
// comparisons are false for a value that is not a number, so it is one.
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

// The number of neighbouring pairs of y for which pred holds.
template <class Pred>
[[nodiscard]] constexpr auto count_pairs(const std::span<const float> y, const Pred pred) -> std::size_t
{
    return static_cast<std::size_t>(std::ranges::count_if(y | std::views::pairwise, [&](const auto& ab) {
        const auto [a, b] = ab;
        return pred(a, b);
    }));
}

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto count_jumps(const std::span<const float> y) -> std::size_t
{
    return count_pairs(y, [](const float a, const float b) { return is_jump<C>(a, b); });
}

// The changes to or from a failure, which are not jumps.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto count_failure_changes(const std::span<const float> y) -> std::size_t
{
    return count_pairs(y, [](const float a, const float b) { return is_failure<C>(a) != is_failure<C>(b); });
}

} // namespace mechanism_test
