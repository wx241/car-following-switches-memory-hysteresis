// The last 1,200 s of a run of the first part, and the statistics of a window of it.
//
// A run keeps its samples in a ring that holds 1,200 s at the largest step. A window is the last n samples, read in
// order as a lazy sequence, so that each statistic is one pass over it. The statistics are the means of the
// follower's and the leader's speeds, the straight-line trend of the spacing and the range about it, the ranges of
// the speed and of the speed difference, and the final, mean and standard deviation of the spacing; the trend and the
// range of the spacing in each half of the window; and the upward crossings of the mean speed and the whole periods
// between them. A crossing is armed when the speed falls below the mean by a tenth of the window's own range of speed.
#pragma once

#include "core.hpp"

#include "car_following/compare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <generator>
#include <limits>
#include <utility>
#include <vector>

namespace rate_test {

struct window_sample {
    double spacing;
    double v;
    double v_leader;
};

class sample_ring {
public:
    explicit sample_ring(const std::size_t capacity) : buffer_(capacity)
    {
    }

    auto clear() noexcept -> void
    {
        count_ = 0;
    }

    auto push(const window_sample& s) noexcept -> void
    {
        // In place: the ring is refilled at every step of a run.
        buffer_[count_ % buffer_.size()] = s;
        ++count_;
    }

    [[nodiscard]] auto size() const noexcept -> std::size_t
    {
        return std::min(count_, buffer_.size());
    }

    // The last n samples, oldest first; all of them if fewer are held.
    [[nodiscard]] auto last(const std::size_t n) const -> std::generator<const window_sample&>
    {
        const auto m = std::min(n, size());
        for (std::size_t i = count_ - m; i < count_; ++i) {
            co_yield buffer_[i % buffer_.size()];
        }
    }

private:
    std::vector<window_sample> buffer_;
    std::size_t count_ = 0;
};

// A running range, through the comparison policy.
template <cf::comparison_policy C>
struct running_range {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();

    auto add(const double x) noexcept -> void
    {
        lo = smaller<C>(lo, x);
        hi = larger<C>(hi, x);
    }

    [[nodiscard]] auto width() const noexcept -> double
    {
        return hi - lo;
    }
};

struct window_stats {
    std::size_t n = 0;
    double mean_v = 0.0;
    double mean_v_leader = 0.0;
    double slope = 0.0;               // m/s, of the spacing's straight-line trend
    double detrended_range = 0.0;     // m, of the spacing about its trend
    double speed_range = 0.0;
    double dv_range = 0.0;            // of v_leader - v
    double final_spacing = 0.0;
    double mean_spacing = 0.0;
    double spacing_std = 0.0;
};

namespace detail {

struct trend_sums {
    double n = 0.0, i = 0.0, ii = 0.0, s = 0.0, is = 0.0, ss = 0.0, v = 0.0, vl = 0.0;
};

// The trend's intercept and slope per sample, by least squares; a flat trend for a single sample.
template <cf::comparison_policy C>
[[nodiscard]] auto trend_of(const trend_sums& t) noexcept -> std::pair<double, double>
{
    const auto denominator = t.n * t.ii - t.i * t.i;
    const auto per_sample = C::eq(denominator, 0.0) ? 0.0 : (t.n * t.is - t.i * t.s) / denominator;
    return {(t.s - per_sample * t.i) / t.n, per_sample};
}

} // namespace detail

// The statistics of the last n samples of a run at step dt.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto window_statistics(const sample_ring& ring, const std::size_t n, const double dt) -> window_stats
{
    auto t = detail::trend_sums{};
    auto speed = running_range<C>{};
    auto dv = running_range<C>{};
    auto out = window_stats{};
    for (const auto& s : ring.last(n)) {
        // In place: the sums of one pass.
        t = {t.n + 1.0, t.i + t.n, t.ii + t.n * t.n, t.s + s.spacing, t.is + t.n * s.spacing,
             t.ss + s.spacing * s.spacing, t.v + s.v, t.vl + s.v_leader};
        speed.add(s.v);
        dv.add(s.v_leader - s.v);
        out.final_spacing = s.spacing;
    }
    if (C::eq(t.n, 0.0)) {
        return out;
    }
    const auto [intercept, per_sample] = detail::trend_of<C>(t);
    auto residual = running_range<C>{};
    auto index = 0.0;
    for (const auto& s : ring.last(n)) {
        residual.add(s.spacing - (intercept + per_sample * index));
        index += 1.0;
    }
    const auto mean_s = t.s / t.n;
    out.n = static_cast<std::size_t>(t.n);
    out.mean_v = t.v / t.n;
    out.mean_v_leader = t.vl / t.n;
    out.slope = per_sample / dt;
    out.detrended_range = residual.width();
    out.speed_range = speed.width();
    out.dv_range = dv.width();
    out.mean_spacing = mean_s;
    out.spacing_std = std::sqrt(larger<C>(0.0, t.ss / t.n - mean_s * mean_s));
    return out;
}

// The trend and the range of the spacing in each half of a window.
struct half_stats {
    double slope_first = 0.0;   // m/s
    double slope_second = 0.0;  // m/s
    double low_first = 0.0;
    double high_first = 0.0;
    double low_second = 0.0;
    double high_second = 0.0;
};

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto half_statistics(const sample_ring& ring, const std::size_t n, const double dt) -> half_stats
{
    const auto m = std::min(n, ring.size());
    const auto half = m / 2;
    auto sums = std::array<detail::trend_sums, 2>{};
    auto ranges = std::array<running_range<C>, 2>{};
    auto i = std::size_t{0};
    for (const auto& s : ring.last(n)) {
        // In place: the sums of one pass, split at the middle of the window.
        const auto h = (i < half) ? 0U : 1U;
        auto& t = sums[h];
        t = {t.n + 1.0, t.i + t.n, t.ii + t.n * t.n, t.s + s.spacing, t.is + t.n * s.spacing, 0.0, 0.0, 0.0};
        ranges[h].add(s.spacing);
        ++i;
    }
    const auto slope = [&](const detail::trend_sums& t) {
        return C::eq(t.n, 0.0) ? 0.0 : detail::trend_of<C>(t).second / dt;
    };
    return {slope(sums[0]), slope(sums[1]), ranges[0].lo, ranges[0].hi, ranges[1].lo, ranges[1].hi};
}

// The periods of a window: its upward crossings of the mean speed and the whole periods between them.
struct oscillation_stats {
    std::size_t crossings = 0;  // upward crossings of the mean speed
    std::size_t periods = 0;    // whole periods between the first and last upward crossing
    double period = 0.0;        // s, their mean length; zero without a whole period
};

// The share of the window's range of speed by which the speed must fall below its mean to arm a crossing.
inline constexpr double crossing_band_share = 0.1;

namespace detail {

// The mean and the range of the follower's speed over a window.
template <cf::comparison_policy C>
[[nodiscard]] auto speed_summary(const sample_ring& ring, const std::size_t n) -> std::pair<double, double>
{
    auto sum = 0.0;
    auto count = 0.0;
    auto range = running_range<C>{};
    for (const auto& s : ring.last(n)) {
        sum += s.v;
        count += 1.0;
        range.add(s.v);
    }
    return {sum / count, range.width()};
}

} // namespace detail

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto oscillation_statistics(const sample_ring& ring, const std::size_t n, const double dt)
    -> oscillation_stats
{
    auto out = oscillation_stats{};
    if (ring.size() == 0) {
        return out;
    }
    const auto [mean_v, range_v] = detail::speed_summary<C>(ring, n);
    const auto band = crossing_band_share * range_v;
    auto armed = false;
    auto i = std::size_t{0};
    auto first = std::size_t{0};
    auto last = std::size_t{0};
    for (const auto& s : ring.last(n)) {
        // In place: one pass; a crossing is armed when the speed falls below the mean less the band, and counts when
        // the speed then reaches the mean.
        const auto crossed = armed && C::ge(s.v, mean_v);
        armed = (armed && !crossed) || C::lt(s.v, mean_v - band);
        if (crossed) {
            first = (out.crossings == 0) ? i : first;
            last = i;
            ++out.crossings;
        }
        ++i;
    }
    out.periods = (out.crossings > 0) ? out.crossings - 1 : 0;
    if (out.periods > 0) {
        out.period = static_cast<double>(last - first) * dt / static_cast<double>(out.periods);
    }
    return out;
}

} // namespace rate_test
