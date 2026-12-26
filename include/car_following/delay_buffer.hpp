// The history a model with a delay reads its stimulus from.
//
// `delay_buffer<S, N>` keeps the last N states pushed, one per integration step, in a ring over a `std::array`, with
// no allocation. Its first push seeds it: the first state fills the whole ring, so that the history before the start is
// that state held constant. `at(d)` returns the state d steps back, d >= 0 and not necessarily whole, by linear
// interpolation between the two stored steps around it; `at(0)` is the newest state. The result is continuous in d and
// has a kink at each whole number of steps. `replace_newest` overwrites the newest state, for a model that stores in it
// a value computed from the history.
//
// A state is an aggregate of floats; the interpolation runs over its members, read by reflection.
//
// A model's buffer is sized at compile time from its delay's upper bound, the parameter annotated `[[=delay{}]]`, from
// `delay_max_substeps`, the most integration steps per frame a replay may take, and from the highest frame rate an
// episode may carry: the delay then spans at most upper * delay_max_substeps * rate steps, and the buffer holds that
// many and three more. At a lower rate the delay spans fewer steps, and the larger ring changes no value read.
#pragma once

#include "episode.hpp"
#include "reflect.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <meta>
#include <type_traits>

namespace car_following {

// The most integration steps per frame that a replay of a model with a delay may take, at any frame rate.
inline constexpr std::size_t delay_max_substeps = 64;

// The highest frame rate an episode may carry, which sizes the histories.
inline constexpr std::int32_t delay_max_frame_rate = std::ranges::max(frame_rates);
static_assert(delay_max_frame_rate == 30);

namespace detail {

// True if every non-static data member of S is a float.
template <class S>
consteval auto all_members_float() -> bool
{
    for (const auto m : members_of(^^S)) {
        if (std::meta::remove_cv(std::meta::type_of(m)) != ^^float) {  // compile time
            return false;
        }
    }

    return true;
}

} // namespace detail

template <class S>
concept history_state = std::is_aggregate_v<S> && std::semiregular<S> && detail::all_members_float<S>();

// a + (b - a) w, member by member. At w = 0 it is a exactly.
template <history_state S>
[[nodiscard]] constexpr auto interpolate(const S& a, const S& b, const float w) noexcept -> S
{
    auto out = a;
    template for (constexpr auto m : std::define_static_array(detail::members_of(^^S))) {
        out.[:m:] = a.[:m:] + (b.[:m:] - a.[:m:]) * w;
    }
    return out;
}

template <history_state S, std::size_t N>
    requires(N >= 2)  // compile time
class delay_buffer {
public:
    static constexpr std::size_t capacity = N;

    // The largest delay, in steps, that `at` can read.
    static constexpr float max_steps = static_cast<float>(N - 2);

    // Appends the state of the newest step; the first call fills the ring with it.
    constexpr auto push(const S& state) noexcept -> void
    {
        // In place: the ring is the model's state, updated once per integration step.
        if (!seeded_) {
            ring_.fill(state);
            seeded_ = true;
            return;
        }
        newest_ = (newest_ + 1) % N;
        ring_[newest_] = state;
    }

    // Replaces the newest state, for a model whose state at a step holds a value that the step itself computes, such
    // as the acceleration it returns.
    constexpr auto replace_newest(const S& state) noexcept -> void pre(seeded())
    {
        // In place: the ring is the model's state, updated once per integration step.
        ring_[newest_] = state;
    }

    // The state j whole steps back.
    [[nodiscard]] constexpr auto back(const std::size_t j) const noexcept -> S pre(j < N)
    {
        return ring_[(newest_ + N - j) % N];
    }

    // The state `steps` steps back, interpolated linearly between the whole steps around it.
    [[nodiscard]] constexpr auto at(const float steps) const noexcept -> S
        pre(seeded() && steps >= 0.0f && steps <= max_steps)
    {
        const auto j = static_cast<std::size_t>(steps);
        const auto w = steps - static_cast<float>(j);
        return interpolate(back(j), back(j + 1), w);
    }

    [[nodiscard]] constexpr auto seeded() const noexcept -> bool
    {
        return seeded_;
    }

private:
    std::array<S, N> ring_{};
    std::size_t newest_ = 0;
    bool seeded_ = false;
};

// The capacity of the history of a model whose parameters Params carry one delay: the delay's upper bound in steps at
// delay_max_substeps per frame at the highest frame rate, rounded up, and three more.
template <template <class> class Params>
inline constexpr std::size_t delay_capacity = [] consteval {
    const auto upper = parameter_bounds<Params>[delay_parameter_index<Params>].upper;
    const auto steps = static_cast<double>(upper) * static_cast<double>(delay_max_substeps)
                       * static_cast<double>(delay_max_frame_rate);
    const auto whole = static_cast<std::size_t>(steps);
    const auto rounded_up = (static_cast<double>(whole) < steps) ? whole + 1 : whole;  // compile time
    return rounded_up + 3;
}();

} // namespace car_following
