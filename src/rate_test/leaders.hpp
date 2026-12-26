// The leaders: a constant speed, the slowly varying cosine, and a recorded leader, as lazy sequences of samples.
//
// Each leader is a std::generator that yields blocks of samples, one sample per step of the loop. The loop takes one
// block at a time and steps through it in a plain loop, so the coroutine resumes once per block and never inside the
// loop's step. A synthetic leader is a speed profile, a type with the speed and the position at a time, the position
// being the exact integral of the speed; its generator never ends, so that a run can be extended. A recorded leader is
// interpolated within each frame in the carried type and ends with its last frame.
//
// The acceleration that the formulations of Wiedemann 99 read is, for a synthetic leader, its change of speed over the
// previous step divided by the step, and zero at the first step; for a recorded leader, the library's observed
// acceleration of the frame, held across the frame's sub-steps.
#pragma once

#include "core.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/observed_accel.hpp"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <generator>
#include <numbers>
#include <span>

namespace rate_test {

template <carried T>
using leader_block = std::span<const leader_sample<T>>;

inline constexpr std::size_t leader_block_size = 4096;

// A synthetic leader's speed and position at a time.
template <class P>
concept speed_profile = requires(const P& p, double t) {
    { p.speed(t) } -> std::same_as<double>;
    { p.position(t) } -> std::same_as<double>;
};

// A leader at a constant speed from position x0.
struct constant_profile {
    double v;
    double x0 = 0.0;

    template <cf::comparison_policy C = cf::plain>
    [[nodiscard]] constexpr auto speed(const double /*t*/) const noexcept -> double
    {
        return v;
    }

    template <cf::comparison_policy C = cf::plain>
    [[nodiscard]] constexpr auto position(const double t) const noexcept -> double
    {
        return x0 + v * t;
    }
};

// The steady leader of the second part: a constant speed, with the warm-up of a replicate, from which the phase of a
// period is counted.
struct steady_profile {
    double v;
    double warm_up;

    template <cf::comparison_policy C = cf::plain>
    [[nodiscard]] constexpr auto speed(const double /*t*/) const noexcept -> double
    {
        return v;
    }

    template <cf::comparison_policy C = cf::plain>
    [[nodiscard]] constexpr auto position(const double t) const noexcept -> double
    {
        return v * t;
    }
};

// The leader of the second part: v_max until t_w = warm_up, then a cosine from v_max down to v_min and back with
// period P, for ever.
struct cosine_profile {
    double v_max;
    double v_min;
    double period;
    double warm_up;
    double x0 = 0.0;

    [[nodiscard]] constexpr auto mean() const noexcept -> double
    {
        return 0.5 * (v_max + v_min);
    }

    [[nodiscard]] constexpr auto half_range() const noexcept -> double
    {
        return 0.5 * (v_max - v_min);
    }

    [[nodiscard]] constexpr auto omega() const noexcept -> double
    {
        return 2.0 * std::numbers::pi / period;
    }

    template <cf::comparison_policy C = cf::plain>
    [[nodiscard]] auto speed(const double t) const noexcept -> double
    {
        if (C::lt(t, warm_up)) {
            return v_max;
        }
        return mean() + half_range() * std::cos(omega() * (t - warm_up));
    }

    template <cf::comparison_policy C = cf::plain>
    [[nodiscard]] auto position(const double t) const noexcept -> double
    {
        if (C::lt(t, warm_up)) {
            return x0 + v_max * t;
        }
        const auto tau = t - warm_up;
        return x0 + v_max * warm_up + mean() * tau + half_range() / omega() * std::sin(omega() * tau);
    }
};

static_assert(speed_profile<constant_profile> && speed_profile<cosine_profile> && speed_profile<steady_profile>);

// The samples of a synthetic leader at times j dt, j = 0, 1, 2 and so on, in blocks, for ever.
template <carried T, speed_profile P, cf::comparison_policy C = cf::plain>
auto profile_leader(const P profile, const std::size_t k) -> std::generator<leader_block<T>>
{
    const auto dt = step_of<T>(k);
    auto block = std::array<leader_sample<T>, leader_block_size>{};
    auto previous_speed = static_cast<T>(profile.template speed<C>(0.0));
    for (std::size_t first = 0;; first += leader_block_size) {
        for (std::size_t i = 0; i < leader_block_size; ++i) {
            // In place: the block is refilled before each yield.
            const auto j = first + i;
            const auto t = static_cast<T>(j) * dt;
            const auto v = static_cast<T>(profile.template speed<C>(static_cast<double>(t)));
            const auto a = C::eq(j, std::size_t{0}) ? 0.0f : static_cast<float>((v - previous_speed) / dt);
            block[i] = {t, profile.template position<C>(static_cast<double>(t)), v, a};
            previous_speed = v;
        }
        co_yield leader_block<T>{block};
    }
}

// The leader's position or speed at sub-step j of n within a frame, interpolated in the carried type; the frame's own
// value at j = 0.
template <carried T, cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto within_frame(const float at_k, const float at_k1, const std::size_t j,
                                          const std::size_t n) noexcept -> T
{
    if (C::eq(j, std::size_t{0})) {
        return static_cast<T>(at_k);
    }
    const auto frac = static_cast<T>(j) / static_cast<T>(n);
    return static_cast<T>(at_k) + (static_cast<T>(at_k1) - static_cast<T>(at_k)) * frac;
}

// The samples of a recorded leader at k sub-steps per frame, one block per frame, and the last frame's own sample at
// the end, (n - 1) k + 1 samples in all.
template <carried T, cf::comparison_policy C = cf::plain>
auto recorded_leader(const cf::Episode& episode, const std::size_t k) -> std::generator<leader_block<T>>
{
    const auto dt = step_of<T>(k);
    const auto& f = episode.frames;
    auto block = std::array<leader_sample<T>, max_substeps>{};
    for (std::size_t frame = 0; frame + 1 < f.size(); ++frame) {
        const auto a = cf::observed_leader_accel(episode, frame);
        for (std::size_t j = 0; j < k; ++j) {
            // In place: the block is refilled before each yield.
            const auto t = static_cast<T>(frame * k + j) * dt;
            block[j] = {t, cf::leader_position_within_frame<C>(f[frame].x_leader, f[frame + 1].x_leader, j, k),
                        within_frame<T, C>(f[frame].v_leader, f[frame + 1].v_leader, j, k), a};
        }
        co_yield leader_block<T>{block.data(), k};
    }
    if (!f.empty()) {
        const auto last = f.size() - 1;
        block[0] = {static_cast<T>(last * k) * dt, cf::to_position(f[last].x_leader), static_cast<T>(f[last].v_leader),
                    cf::observed_leader_accel(episode, last)};
        co_yield leader_block<T>{block.data(), 1};
    }
}

} // namespace rate_test
