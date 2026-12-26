// The types and constants shared by the check of the switch counts.
//
// The check moves one coordinate of the step map at a time and records, at every evaluation, which comparisons of the
// kernel ran and how each came out. This file holds the record of those outcomes, the recorder the traced kernels
// write into, the state of one step, and the map of floats to ordered integers that bisection uses.
#pragma once

#include "car_following/compare.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace switch_check {

namespace cf = car_following;

// The step map has three outputs that the check measures: the next speed, the stored acceleration of a model with a
// memory, and the acceleration the kernel returned before the clamp at zero.
inline constexpr std::size_t output_count = 3;
inline constexpr std::size_t next_speed = 0;
inline constexpr std::size_t stored_accel = 1;
inline constexpr std::size_t returned_accel = 2;
inline constexpr std::array<std::string_view, output_count> output_names{"next_speed", "stored_accel",
                                                                         "returned_accel"};

// The thresholds of a jump: 1e-4 m/s in the next speed and 1e-3 m/s^2 in the stored and the returned acceleration.
inline constexpr std::array<double, output_count> jump_threshold{1e-4, 1e-3, 1e-3};

// A crossing is a jump in an output if the change at the finest separation exceeds the threshold and is at least
// this share of the change at eight times that separation.
inline constexpr double jump_ratio = 0.9;
inline constexpr double coarse_factor = 8.0;
inline constexpr int halvings_for_coarse = 3;

// Each segment holds 2,001 evenly spaced values over a tenth of the coordinate's range.
inline constexpr std::size_t grid_points = 2001;
inline constexpr double segment_fraction = 0.1;

// The separations start at a hundredth of the segment and halve down to no fewer than four units in the last place of
// the coordinate's value at the crossing.
inline constexpr double first_separation_fraction = 0.01;
inline constexpr double finest_ulps = 4.0;

// A guard against an endless search inside one interval of the grid. More crossings than this between two
// neighbouring values are reported as an event.
inline constexpr std::size_t max_crossings_per_interval = 64;

// The largest number of comparisons a trace can hold, one bit each in a 64-bit word.
inline constexpr std::size_t max_comparisons = 64;

// The outcomes of the comparisons one evaluation executed. Bit k of `executed` says comparison k ran, and bit k of
// `outcome` holds its result when it ran.
struct Signature {
    std::uint64_t executed{};
    std::uint64_t outcome{};
    friend constexpr auto operator==(const Signature&, const Signature&) noexcept -> bool = default;
};

// The recorder a traced kernel writes into. Each comparison goes through the policy C and is recorded under its
// identifier; the result is returned so that the traced code branches on it exactly as the kernel does. The recorder
// is mutated in place because it sits on the hot path of every evaluation.
template <cf::comparison_policy C = cf::plain>
class Trace {
public:
    constexpr auto record(const std::size_t id, const bool result) noexcept -> bool
    {
        const auto bit = std::uint64_t{1} << id;
        executed_ |= bit;
        outcome_ |= result ? bit : std::uint64_t{0};
        return result;
    }

    constexpr auto lt(const std::size_t id, const float a, const float b) noexcept -> bool
    {
        return record(id, C::lt(a, b));
    }

    constexpr auto le(const std::size_t id, const float a, const float b) noexcept -> bool
    {
        return record(id, C::le(a, b));
    }

    constexpr auto gt(const std::size_t id, const float a, const float b) noexcept -> bool
    {
        return record(id, C::gt(a, b));
    }

    constexpr auto ge(const std::size_t id, const float a, const float b) noexcept -> bool
    {
        return record(id, C::ge(a, b));
    }

    constexpr auto eq(const std::size_t id, const float a, const float b) noexcept -> bool
    {
        return record(id, C::eq(a, b));
    }

    // std::min(a, b) is (b < a) ? b : a, so the recorded outcome is b < a.
    constexpr auto min(const std::size_t id, const float a, const float b) noexcept -> float
    {
        return lt(id, b, a) ? b : a;
    }

    // std::max(a, b) is (a < b) ? b : a, so the recorded outcome is a < b.
    constexpr auto max(const std::size_t id, const float a, const float b) noexcept -> float
    {
        return lt(id, a, b) ? b : a;
    }

    [[nodiscard]] constexpr auto signature() const noexcept -> Signature
    {
        return {executed_, outcome_};
    }

private:
    std::uint64_t executed_{};
    std::uint64_t outcome_{};
};

// One listed comparison: the identifier it is reported under, its place in the library (a file under car_following
// and a line), what it tests, and whether it is expected never to change outcome on the states of the data.
struct ComparisonInfo {
    std::string_view id;
    std::string_view file;
    int line;
    std::string_view test;
    bool expect_no_crossing;
};

// The inputs of the step map other than the parameters. The stored acceleration a_prev is read only by the models
// with a memory.
struct StepState {
    float gap;
    float speed;
    float v_leader;
    float a_leader;
    float a_prev;
};

// What a kernel returns: the acceleration, and the stored acceleration after the step for a model with a memory, or
// zero for a model without one.
struct KernelOutput {
    float acceleration;
    float stored;
};

[[nodiscard]] constexpr auto same_bits(const float a, const float b) noexcept -> bool
{
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

[[nodiscard]] constexpr auto same_bits(const KernelOutput& a, const KernelOutput& b) noexcept -> bool
{
    return same_bits(a.acceleration, b.acceleration) && same_bits(a.stored, b.stored);
}

// One evaluation of the step map: the signature of the comparisons, the three outputs, and whether the traced copy
// agreed with the library's kernel bit for bit.
struct Evaluation {
    Signature signature;
    std::array<float, output_count> outputs;
    bool matches_kernel;
};

[[nodiscard]] inline auto all_finite(const Evaluation& e) noexcept -> bool
{
    return std::isfinite(e.outputs[0]) && std::isfinite(e.outputs[1]) && std::isfinite(e.outputs[2]);
}

// Floats mapped to integers in the same order, so that bisection works on representable values and ends at two
// neighbouring floats in at most 32 steps. Both zeros map to zero.
[[nodiscard]] constexpr auto to_ordered(const float x) noexcept -> std::int64_t
{
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto magnitude = static_cast<std::int64_t>(bits & 0x7fffffffu);
    return (bits & 0x80000000u) != 0 ? -magnitude : magnitude;
}

[[nodiscard]] constexpr auto from_ordered(const std::int64_t o) noexcept -> float
{
    return o >= 0 ? std::bit_cast<float>(static_cast<std::uint32_t>(o))
                  : std::bit_cast<float>(0x80000000u | static_cast<std::uint32_t>(-o));
}

[[nodiscard]] constexpr auto float_midpoint(const float a, const float b) noexcept -> float
{
    const auto oa = to_ordered(a);
    return from_ordered(oa + (to_ordered(b) - oa) / 2);
}

[[nodiscard]] constexpr auto neighbours(const float a, const float b) noexcept -> bool
{
    return to_ordered(b) - to_ordered(a) <= 1;
}

static_assert(from_ordered(to_ordered(-1.5f)) == -1.5f);
static_assert(from_ordered(to_ordered(2.0f)) == 2.0f);
static_assert(to_ordered(-0.0f) == to_ordered(0.0f));
static_assert(neighbours(0.0f, std::numeric_limits<float>::denorm_min()));
static_assert(float_midpoint(-1.0f, 1.0f) == 0.0f);

} // namespace switch_check
