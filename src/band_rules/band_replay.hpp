// The replay of the rules of spacing_band.hpp behind a leader, the objective of a calibration with its gradient, and the
// area of the hysteresis loop. Everything is computed in double precision or in dual numbers over it.
//
// One step of length h moves the follower by v h and then sets its speed to max(0, v + a h), where a is the
// acceleration at the start of the step.
#pragma once

#include "car_following/compare.hpp"
#include "car_following/dual.hpp"
#include "car_following/episode.hpp"
#include "car_following/models/spacing_band.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>

namespace band_rules {

namespace cf = car_following;
namespace band = car_following::spacing_band;

using point = std::array<double, band::dimension>;
using dual = cf::Dual<double, band::dimension>;

// The objective scores the frames from this one on. The frames before it are the recorded start.
inline constexpr std::size_t first_scored_frame = 2;

// The point as constants, or as the inputs of a differentiation.
template <class T>
[[nodiscard]] constexpr auto carry(const point& p) -> std::array<T, band::dimension>
{
    auto out = std::array<T, band::dimension>{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        if constexpr (std::same_as<T, dual>) {
            out[i] = dual::input(p[i], i);
        } else {
            out[i] = p[i];
        }
    }
    return out;
}

// What the follower does at one frame: its speed, its gap, and its side of the band.
template <class T>
struct frame_state {
    std::size_t frame;
    T speed;
    T gap;
    band::side where;
};

// Replays rule R behind the recorded leader from the follower's recorded first frame, one step per frame, and calls
// visit with the state at every frame.
template <band::rule R, class T, class Visit>
void replay(const cf::Episode& ep, const point& at, Visit&& visit)
{
    const auto p = band::make_params<R>(carry<T>(at));
    const auto h = T{cf::frame_interval<double>(ep)};
    const auto length = static_cast<double>(ep.header.L_leader);
    auto x = T{static_cast<double>(ep.frames.front().x_follower)};
    auto v = T{static_cast<double>(ep.frames.front().v_follower)};
    for (std::size_t k = 0; k < ep.frames.size(); ++k) {
        // The follower's state advances in place, frame by frame.
        const auto gap = T{static_cast<double>(ep.frames[k].x_leader) - length} - x;
        const auto where = band::side_of<cf::plain>(gap, v, p);
        visit(frame_state<T>{k, v, gap, where});
        const auto a = band::acceleration_on<R>(where, gap, v, p);
        x = x + v * h;
        v = cf::tmax(T{0.0}, v + a * h);
    }
}

// What a replay without noise shows of a true parameter vector.
struct summary {
    double smallest_gap = std::numeric_limits<double>::infinity();
    std::size_t frames_beyond = 0;
    std::size_t frames_below = 0;
    bool finite = true;
};

// Writes the simulated speeds and returns the summary.
template <band::rule R>
[[nodiscard]] auto simulate(const cf::Episode& ep, const point& at, const std::span<double> speeds) -> summary
{
    auto out = summary{};
    replay<R, double>(ep, at, [&](const frame_state<double>& s) {
        speeds[s.frame] = s.speed;
        out.smallest_gap = std::min(out.smallest_gap, s.gap);
        out.frames_beyond += (s.where == band::side::beyond) ? 1u : 0u;
        out.frames_below += (s.where == band::side::below) ? 1u : 0u;
        out.finite = out.finite && std::isfinite(s.speed) && std::isfinite(s.gap);
    });
    return out;
}

struct value_and_gradient {
    double value;
    point gradient;
};

// The number of frames the objective scores.
[[nodiscard]] constexpr auto scored_frames(const std::size_t n_frames) noexcept -> std::size_t
{
    return n_frames > first_scored_frame ? n_frames - first_scored_frame : 0;
}

// The sum of the squared differences between the simulated and the given speeds over the scored frames.
template <band::rule R, class T>
[[nodiscard]] auto sum_of_squares(const cf::Episode& ep, const std::span<const double> observed, const point& at) -> T
{
    auto sum = T{0.0};
    replay<R, T>(ep, at, [&](const frame_state<T>& s) {
        if (s.frame >= first_scored_frame) {
            const auto e = s.speed - T{observed[s.frame]};
            sum = sum + e * e;
        }
    });
    return sum;
}

// The objective (M / 2) ln(S / M), for the sum S of the squared differences over M frames, in nats.
[[nodiscard]] inline auto nats(const double sum, const std::size_t m) -> double
{
    return 0.5 * static_cast<double>(m) * std::log(sum / static_cast<double>(m));
}

template <band::rule R>
[[nodiscard]] auto objective(const cf::Episode& ep, const std::span<const double> observed, const point& at) -> double
{
    return nats(sum_of_squares<R, double>(ep, observed, at), scored_frames(ep.frames.size()));
}

template <band::rule R>
[[nodiscard]] auto objective_with_gradient(const cf::Episode& ep, const std::span<const double> observed,
                                           const point& at) -> value_and_gradient
{
    const auto m = scored_frames(ep.frames.size());
    const auto sum = sum_of_squares<R, dual>(ep, observed, at);
    auto out = value_and_gradient{nats(sum.v, m), {}};
    std::ranges::transform(sum.g, out.gradient.begin(),
                           [&](const double g) { return 0.5 * static_cast<double>(m) * g / sum.v; });
    return out;
}

// A leader whose speed swings between two values as a cosine, starting at the lower one.
struct swing {
    double slowest;
    double fastest;
    double period;
    double step;
};

inline constexpr std::size_t swing_cycles = 3;

// The area of the loop that the follower traces in its last cycle, the integral of the spacing over the speed, positive
// when the loop runs counterclockwise in the plane of speed against spacing.
template <band::rule R>
[[nodiscard]] auto loop_area(const point& at, const swing& leader) -> double
{
    const auto p = band::make_params<R>(at);
    const auto steps = static_cast<std::size_t>(std::llround(leader.period / leader.step));
    const auto mean = 0.5 * (leader.slowest + leader.fastest);
    const auto amplitude = 0.5 * (leader.fastest - leader.slowest);
    const auto omega = 2.0 * std::numbers::pi / static_cast<double>(steps);
    auto v = leader.slowest;
    auto s = p.s0 + (p.T1 + 0.5 * p.w) * v;
    auto area = 0.0;
    for (std::size_t i = 0; i < swing_cycles * steps; ++i) {
        // The state advances in place, step by step.
        const auto v_leader = mean - amplitude * std::cos(omega * static_cast<double>(i % steps));
        const auto a = band::acceleration<R>(s, v, p);
        const auto v_next = std::max(0.0, v + a * leader.step);
        const auto s_next = s + (v_leader - v) * leader.step;
        if (i >= (swing_cycles - 1) * steps) {
            area += 0.5 * (s + s_next) * (v_next - v);
        }
        s = s_next;
        v = v_next;
    }
    return area;
}

} // namespace band_rules
