// The flip value: the value of the scanned parameter at which the scanned comparison changes its answer at one
// sub-step, found by bisecting on the kernel's own answer with the step's state and inputs held.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "grid.hpp"

#include "car_following/compare.hpp"
#include "car_following/settings.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace second_test {

// Whether the comparison holds at each end of the box, and the flip value when the two differ.
struct Flip {
    bool at_lo;
    bool at_hi;
    std::optional<float> value;
};

// Bisects the box on the answer of holds until the two ends are neighbouring floats, and returns the upper end as the
// flip value. It evaluates both ends and assumes no direction. Each midpoint is computed in double and rounded to
// float, and moved to the next float if the rounding lands on an end, so every pass narrows the bracket.
template <cf::comparison_policy C = cf::plain, class Holds>
[[nodiscard]] auto find_flip(const Holds& holds, float lo, float hi) noexcept -> Flip
{
    const auto at_lo = holds(lo);
    const auto at_hi = holds(hi);
    if (at_lo == at_hi) {
        return {at_lo, at_hi, std::nullopt};
    }
    while (!C::eq(std::nextafter(lo, hi), hi)) {
        // In place: the bracket narrows, about thirty times per sub-step of every replay.
        auto mid = static_cast<float>((static_cast<double>(lo) + static_cast<double>(hi)) / 2.0);
        if (C::eq(mid, lo) || C::eq(mid, hi)) {
            mid = std::nextafter(lo, hi);
        }
        if (holds(mid) == at_lo) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return {at_lo, at_hi, hi};
}

// The side the flip value gives to the value x: the answer at the upper end of the box for x at or above the flip
// value, and at the lower end below it. With no flip value the answer is the same at both ends.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto side_from_flip(const Flip& f, const float x) noexcept -> bool
{
    if (!f.value) {
        return f.at_lo;
    }
    return C::ge(x, *f.value) ? f.at_hi : f.at_lo;
}

// What a reading of one sub-step holds fixed: the step's inputs, the arm's state, the settings and the sub-step.
template <arm_policy A>
struct HeldStep {
    const StepInputs& in;
    const typename A::state& st;
    const cf::settings& s;
    float h;
};

// Whether the scanned comparison holds at one sub-step when parameter q is set to value.
template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto holds_at(const HeldStep<A>& held, point_of<A> p, const std::size_t q, const float value,
                            const Regime selected) noexcept -> bool
{
    p[q] = value;
    return A::template read<C>(held.in, held.st, model_params<A>(p), held.s, held.h).regime == selected;
}

// The flip value of one sub-step along the set's parameter.
template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto flip_at(const HeldStep<A>& held, const point_of<A>& p, const SetSpec& set, const Axis box) noexcept
    -> Flip
{
    return find_flip<C>([&](const float v) { return holds_at<A, C>(held, p, set.param_index, v, set.selected); },
                        static_cast<float>(box.lo), static_cast<float>(box.hi));
}

// Which part of the SUMO formulation's closing test, dvs < sdvc and gap < sdxv, binds: the gap part if moving cc3 by
// one part in a thousand moves the flip value along cc4 or takes it out of the box, and the speed part otherwise.
enum class Part : std::uint8_t { none, speed, gap };

template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto binding_part(const HeldStep<A>& held, point_of<A> p, const SetSpec& set, const Axis box,
                                const float flip) noexcept -> Part
{
    p[3] = static_cast<float>(static_cast<double>(p[3]) * cc3_move_factor);
    const auto moved = flip_at<A, C>(held, p, set, box);
    return (moved.value && C::eq(*moved.value, flip)) ? Part::speed : Part::gap;
}

} // namespace second_test
