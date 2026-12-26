// The precision of positions in every replay, and the arithmetic that every replay uses on them.
//
// A replay carries the follower's position, and forms the leader's position within a frame, in the type `position`,
// and eight lanes of them in `position_lanes`. Every other quantity, the speed, the acceleration, the step and the gap
// that the models read, stays in single precision. The arithmetic is fixed here, once:
// - advancing a position by a speed v over a step h converts v and h to the position's type, multiplies, and then
//   adds, with no fused multiply-add;
// - the leader's position at fraction j / n of a frame is formed in the position's type from the two recorded
//   positions;
// - the gap is the leader's position less the follower's less the leader's length, formed in the position's type and
//   rounded to single precision once.
#pragma once

#include "compare.hpp"
#include "simd.hpp"

#include <concepts>
#include <cstddef>

namespace car_following {

using position = double;
using position_lanes = simd::f64x8;

// ---------------------------------------------------------------------------------------------------------------------
// One follower
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] constexpr auto to_position(const float x) noexcept -> position
{
    return static_cast<position>(x);
}

// x + v h, with v and h converted to the position's type first.
[[nodiscard]] constexpr auto advance_position(const position x, const float v, const float h) noexcept -> position
{
    return x + static_cast<position>(v) * static_cast<position>(h);
}

// The leader's position less the follower's less the length, rounded to single precision once.
[[nodiscard]] constexpr auto gap_between(const position x_leader, const position x, const float length) noexcept
    -> float
{
    return static_cast<float>(x_leader - x - static_cast<position>(length));
}

// The leader's position at fraction j / n_sub of the frame from the recorded positions at_k and at_k1; the frame's own
// value at j = 0.
template <comparison_policy C = plain>
[[nodiscard]] constexpr auto leader_position_within_frame(const float at_k, const float at_k1, const std::size_t j,
                                                          const std::size_t n_sub) noexcept -> position
{
    if (C::eq(j, std::size_t{0})) {
        return to_position(at_k);
    }
    const auto frac = static_cast<position>(j) / static_cast<position>(n_sub);
    return to_position(at_k) + (to_position(at_k1) - to_position(at_k)) * frac;
}

// ---------------------------------------------------------------------------------------------------------------------
// Eight lanes
// ---------------------------------------------------------------------------------------------------------------------

// x in every lane.
[[nodiscard]] inline auto position_lanes_of(const position x) noexcept -> position_lanes
{
    return position_lanes{x};
}

// Eight single-precision values in the position's type.
template <class P = position_lanes>
[[nodiscard]] auto widen_lanes(const simd::f32x8 v) noexcept -> P
{
    if constexpr (std::same_as<P, simd::f32x8>) {
        return v;
    } else {
        return P::from(v);
    }
}

// Eight positions rounded to single precision.
template <class P = position_lanes>
[[nodiscard]] auto narrow_lanes(const P x) noexcept -> simd::f32x8
{
    if constexpr (std::same_as<P, simd::f32x8>) {
        return x;
    } else {
        return x.to_f32x8();
    }
}

// x + v h in every lane, with v and h converted to the position's type first.
[[nodiscard]] inline auto advance_lanes(const position_lanes x, const simd::f32x8 v, const simd::f32x8 h) noexcept
    -> position_lanes
{
    return x + widen_lanes(v) * widen_lanes(h);
}

// The leader's position less the followers' less the length, rounded to single precision once, in every lane.
[[nodiscard]] inline auto gap_lanes(const position x_leader, const position_lanes x, const float length) noexcept
    -> simd::f32x8
{
    return narrow_lanes(position_lanes_of(x_leader) - x - position_lanes_of(to_position(length)));
}

} // namespace car_following
