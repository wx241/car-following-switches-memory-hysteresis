// The second part: loops behind the slowly varying leader, and the control behind a steady leader.
//
// The leader holds v_max for a warm-up of 300 s plus an extra of up to 600 s, and then follows a cosine from v_max down
// to v_min and back with period P. The sweep of period runs 10 to 20 m/s and 2 to 8 m/s at 13 periods from 20 to
// 1,280 s in steps of sqrt(2); the sweep of size holds v_max at 20 m/s with v_min of 18, 16, 14, 12 and 10 m/s at the
// five longest periods, its runs at 10 m/s being the sweep of period's own. Each leader is run by a number of
// replicates, each with its own extra, for two dropped cycles and a number of kept cycles; both numbers are arguments.
//
// Each replicate's kept samples are binned by the phase of the leader's cycle, 25,000 bins or a quarter of the samples
// of one cycle if fewer. A bin's mean spacing and mean speed in each kept cycle are formed first, and their mean
// over the kept cycles, each cycle with equal weight, makes the replicate's mean path. The equal weight matters
// where a period is not a whole number of steps, since a bin then holds a different number of samples in different
// cycles. The pair area of two paths is the closed integral of the spacing of one against the speed of
// the other, averaged over the two orders, and the area of a leader is the mean of the pair areas over all pairs of
// two different replicates. Every area is the closed integral of s dv, the negative of the usual shoelace sum, half
// the sum of v_i s_(i+1) - v_(i+1) s_i. The raw loop is each kept cycle's own path closed by a straight segment.
//
// The control behind a steady leader puts the leader at the constant middle speed of a range or of a size, and for
// each of the five longest periods runs its own set of replicates, whose extras are keyed by the period too, and bins
// them by the phase of that period. A replicate that collides is left out and counted.
#pragma once

#include "core.hpp"

#include "car_following/compare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <generator>
#include <limits>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace rate_test {

inline constexpr std::size_t period_count = 13;
inline constexpr std::size_t longest_periods = 5;
inline constexpr std::size_t steady_repeats = 8;
inline constexpr std::size_t cycles_dropped = 2;
inline constexpr double warm_up_seconds = 300.0;
inline constexpr double warm_up_extra = 600.0;
// At most 25,000 bins, or a quarter of the samples of one cycle if fewer.
inline constexpr std::size_t most_bins = 25000;
inline constexpr std::array<double, 5> size_sweep_v_min{18, 16, 14, 12, 10};
static_assert(size_sweep_v_min.back() == 10.0, "the last size is the sweep of period's own range");

// The second part's own steps, and the step at which the arm without memory also runs the five longest periods.
inline constexpr std::array<std::size_t, 3> part2_steps{1, 4, 16};
inline constexpr std::size_t limit_step = 64;
static_assert(limit_step <= max_substeps);

// The number of replicates and of kept cycles, which the program's arguments set.
struct replication {
    std::size_t replicates = 128;
    std::size_t kept_cycles = 6;

    [[nodiscard]] constexpr auto cycles_run() const noexcept -> std::size_t
    {
        return cycles_dropped + kept_cycles;
    }

    [[nodiscard]] constexpr auto pairs() const noexcept -> std::size_t
    {
        return replicates * (replicates - 1) / 2;
    }
};

inline constexpr std::size_t most_replicates = 4096;

// Period i, 20 sqrt(2)^i s.
[[nodiscard]] inline auto period_at(const std::size_t i) -> double
{
    return 20.0 * std::pow(2.0, static_cast<double>(i) / 2.0);
}

// One leader of the second part.
struct leader_config {
    std::size_t index;
    double v_max;
    double v_min;
    std::size_t period_index;
    double period;
};

// The 46 leaders: both ranges at all 13 periods, then the sizes not already run at the five longest periods.
[[nodiscard]] inline auto part2_configs() -> std::generator<leader_config>
{
    auto index = std::size_t{0};
    for (const auto [v_max, v_min] : std::array{std::pair{20.0, 10.0}, std::pair{8.0, 2.0}}) {
        for (std::size_t i = 0; i < period_count; ++i) {
            co_yield leader_config{index++, v_max, v_min, i, period_at(i)};
        }
    }
    for (const auto v_min : size_sweep_v_min | std::views::take(size_sweep_v_min.size() - 1)) {
        for (std::size_t i = period_count - longest_periods; i < period_count; ++i) {
            co_yield leader_config{index++, 20.0, v_min, i, period_at(i)};
        }
    }
}

[[nodiscard]] constexpr auto is_longest(const std::size_t period_index) noexcept -> bool
{
    return period_index >= period_count - longest_periods;
}

// The middle speeds of the steady leader: of the two ranges and of the sizes.
inline constexpr std::array<double, 6> steady_speeds{15.0, 5.0, 19.0, 18.0, 17.0, 16.0};

// A uniform number in [0, 1) from a 64-bit key, by SplitMix64, written out so that every compiler gives the same.
[[nodiscard]] constexpr auto uniform_of(std::uint64_t key) noexcept -> double
{
    key += 0x9E3779B97F4A7C15ULL;
    key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ULL;
    key = (key ^ (key >> 27)) * 0x94D049BB133111EBULL;
    key = key ^ (key >> 31);
    return static_cast<double>(key >> 11) * 0x1.0p-53;
}

// The key of a warm-up: the repeat (0 for the cosine leaders, 1 to 8 for the steady leader), the group (the leader's
// index, or the steady speed's), the period's index and the replicate.
[[nodiscard]] constexpr auto warm_up_key(const std::size_t repeat, const std::size_t group,
                                         const std::size_t period_index, const std::size_t r) noexcept -> std::uint64_t
{
    return (static_cast<std::uint64_t>(repeat) << 48) | (static_cast<std::uint64_t>(group) << 32)
           | (static_cast<std::uint64_t>(period_index) << 20) | static_cast<std::uint64_t>(r);
}

static_assert(most_replicates <= (std::size_t{1} << 20) && period_count <= (std::size_t{1} << 12));

[[nodiscard]] constexpr auto warm_up_of(const std::uint64_t key) noexcept -> double
{
    return warm_up_seconds + warm_up_extra * uniform_of(key);
}

// The number of bins at period P and k steps per frame.
[[nodiscard]] inline auto bins_for(const double period, const std::size_t k) -> std::size_t
{
    const auto samples = static_cast<std::size_t>(
        std::floor(period * static_cast<double>(frames_per_second) * static_cast<double>(k)));
    return std::min(most_bins, samples / 4);
}

// The sums of a bin over every kept sample, which give the scatter about the bin's mean, and the sums of its means
// per cycle: those of the current cycle, and the sums over the cycles already closed with their count.
struct bin_sums {
    double n = 0.0, s = 0.0, v = 0.0, ss = 0.0, vv = 0.0;
    double cycle_n = 0.0, cycle_s = 0.0, cycle_v = 0.0;
    double means_s = 0.0, means_v = 0.0, cycles = 0.0;
};

// The bins and the raw loops of one replicate.
template <cf::comparison_policy C = cf::plain>
class phase_binner {
public:
    phase_binner(const double warm_up, const double period, const std::size_t n_bins, const std::size_t cycles_run)
        : warm_up_{warm_up}, period_{period}, cycles_run_{cycles_run}, bins_(n_bins)
    {
    }

    // Whether a time lies in the kept cycles.
    [[nodiscard]] auto kept(const double t) const noexcept -> bool
    {
        const auto tau = (t - warm_up_) / period_;
        return !(C::lt(tau, static_cast<double>(cycles_dropped)) || C::ge(tau, static_cast<double>(cycles_run_)));
    }

    auto add(const double t, const double s, const double v) -> void
    {
        const auto tau = (t - warm_up_) / period_;
        if (C::lt(tau, static_cast<double>(cycles_dropped)) || C::ge(tau, static_cast<double>(cycles_run_))) {
            return;
        }
        const auto cycle = static_cast<std::size_t>(std::floor(tau));
        const auto phase = tau - static_cast<double>(cycle);
        if (!open_ || cycle != cycle_) {
            close_bins();
        }
        const auto index = static_cast<std::size_t>(phase * static_cast<double>(bins_.size()));
        auto& b = bins_[std::min(bins_.size() - 1, index)];
        b.n += 1.0;
        b.s += s;
        b.v += v;
        b.ss += s * s;
        b.vv += v * v;
        b.cycle_n += 1.0;
        b.cycle_s += s;
        b.cycle_v += v;
        lo_ = smaller<C>(lo_, s);
        hi_ = larger<C>(hi_, s);
        add_raw(cycle, s, v);
    }

    // Closes the last cycle's raw loop and its bins.
    auto finish() -> void
    {
        close_bins();
        close_cycle();
    }

    [[nodiscard]] auto bins() const noexcept -> const std::vector<bin_sums>&
    {
        return bins_;
    }

    [[nodiscard]] auto raw_areas() const noexcept -> const std::vector<double>&
    {
        return raw_;
    }

    [[nodiscard]] auto spacing_low() const noexcept -> double
    {
        return lo_;
    }

    [[nodiscard]] auto spacing_high() const noexcept -> double
    {
        return hi_;
    }

    [[nodiscard]] auto empty_bins() const noexcept -> std::size_t
    {
        const auto empty = [](const bin_sums& b) { return b.cycles == 0.0; };
        return static_cast<std::size_t>(std::ranges::count_if(bins_, empty));
    }

private:
    // Adds each bin's mean in the cycle that ends to the sums of the means, and starts the bins of the next cycle.
    auto close_bins() noexcept -> void
    {
        for (auto& b : bins_) {
            // In place: the bins of a replicate are closed once per cycle.
            if (b.cycle_n > 0.0) {
                b.means_s += b.cycle_s / b.cycle_n;
                b.means_v += b.cycle_v / b.cycle_n;
                b.cycles += 1.0;
            }
            b.cycle_n = 0.0;
            b.cycle_s = 0.0;
            b.cycle_v = 0.0;
        }
    }

    auto add_raw(const std::size_t cycle, const double s, const double v) -> void
    {
        if (!open_ || cycle != cycle_) {
            close_cycle();
            open_ = true;
            cycle_ = cycle;
            first_s_ = s;
            first_v_ = v;
            sum_ = 0.0;
        } else {
            sum_ += last_v_ * s - v * last_s_;
        }
        last_s_ = s;
        last_v_ = v;
    }

    auto close_cycle() -> void
    {
        if (!open_) {
            return;
        }
        const auto closing = last_v_ * first_s_ - first_v_ * last_s_;
        raw_.push_back(-0.5 * (sum_ + closing));
        open_ = false;
    }

    double warm_up_;
    double period_;
    std::size_t cycles_run_;
    std::vector<bin_sums> bins_;
    std::vector<double> raw_;
    double lo_ = std::numeric_limits<double>::infinity();
    double hi_ = -std::numeric_limits<double>::infinity();
    bool open_ = false;
    std::size_t cycle_ = 0;
    double first_s_ = 0.0, first_v_ = 0.0, last_s_ = 0.0, last_v_ = 0.0, sum_ = 0.0;
};

// The mean paths of the kept replicates, one row of bins each, in row-major order.
struct mean_paths {
    std::size_t rows = 0;
    std::size_t bins = 0;
    std::vector<double> spacing;
    std::vector<double> speed;

    [[nodiscard]] auto spacing_of(const std::size_t r) const -> std::span<const double>
    {
        return std::span{spacing}.subspan(r * bins, bins);
    }

    [[nodiscard]] auto speed_of(const std::size_t r) const -> std::span<const double>
    {
        return std::span{speed}.subspan(r * bins, bins);
    }
};

// Appends a replicate's mean path, the mean over the cycles of each bin's mean in a cycle. An empty bin has no mean;
// the path then holds the bin's previous mean, and the replicate's count of empty bins, which the output carries,
// marks it.
inline auto append_path(mean_paths& paths, const std::span<const bin_sums> bins) -> void
{
    paths.bins = bins.size();
    ++paths.rows;
    auto last = std::pair{0.0, 0.0};
    for (const auto& b : bins) {
        // In place: the paths of a leader are filled replicate by replicate.
        last = (b.cycles == 0.0) ? last : std::pair{b.means_s / b.cycles, b.means_v / b.cycles};
        paths.spacing.push_back(last.first);
        paths.speed.push_back(last.second);
    }
}

namespace detail {

// The area of the closed polygon through the points (v_i, s_i) in order: the closed integral of s dv.
[[nodiscard]] inline auto closed_area(const std::span<const double> s, const std::span<const double> v) -> double
{
    auto sum = 0.0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const auto j = (i + 1) % s.size();
        sum += v[i] * s[j] - v[j] * s[i];
    }
    return -0.5 * sum;
}

// The closed integral of the spacing s_a against the speed v_b, and of s_b against v_a, in one pass.
[[nodiscard]] inline auto cross_areas(const std::span<const double> s_a, const std::span<const double> v_a,
                                      const std::span<const double> s_b, const std::span<const double> v_b)
    -> std::pair<double, double>
{
    auto ab = 0.0;
    auto ba = 0.0;
    const auto n = s_a.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto j = (i + 1 == n) ? 0 : i + 1;
        ab += v_b[i] * s_a[j] - v_b[j] * s_a[i];
        ba += v_a[i] * s_b[j] - v_a[j] * s_b[i];
    }
    return {-0.5 * ab, -0.5 * ba};
}

template <cf::comparison_policy C>
[[nodiscard]] auto median_of(std::vector<double> x) -> double
{
    if (x.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::ranges::sort(x, [](const double a, const double b) { return C::lt(a, b); });
    const auto m = x.size() / 2;
    return (x.size() % 2 == 1) ? x[m] : 0.5 * (x[m - 1] + x[m]);
}

} // namespace detail

// The pair area of two paths: the mean of the spacing of each against the speed of the other. The pair area of a path
// with itself is its own area, closed_area.
[[nodiscard]] inline auto pair_area(const std::span<const double> s_a, const std::span<const double> v_a,
                                    const std::span<const double> s_b, const std::span<const double> v_b) -> double
{
    const auto [ab, ba] = detail::cross_areas(s_a, v_a, s_b, v_b);
    return 0.5 * (ab + ba);
}

// The pair areas of a leader's mean paths: the own areas, the pair areas of the pairs (i, j) with i < j in row-major
// order, the sum of each replicate's pair areas with the others, and the mean over the pairs, the area of the leader.
struct pair_table {
    std::vector<double> own;
    std::vector<double> pairs;
    std::vector<double> sums;
    double area = std::numeric_limits<double>::quiet_NaN();
};

[[nodiscard]] inline auto pair_areas(const mean_paths& paths) -> pair_table
{
    const auto n = paths.rows;
    auto out = pair_table{};
    out.own = std::vector<double>(n);
    out.sums = std::vector<double>(n, 0.0);
    out.pairs.reserve(n * (n > 0 ? n - 1 : 0) / 2);
    auto total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        out.own[i] = detail::closed_area(paths.spacing_of(i), paths.speed_of(i));
        for (std::size_t j = i + 1; j < n; ++j) {
            // In place: the table is filled pair by pair.
            const auto a = pair_area(paths.spacing_of(i), paths.speed_of(i), paths.spacing_of(j), paths.speed_of(j));
            out.pairs.push_back(a);
            out.sums[i] += a;
            out.sums[j] += a;
            total += a;
        }
    }
    if (n >= 2) {
        out.area = total / static_cast<double>(out.pairs.size());
    }
    return out;
}

// The area of the equal-weight mean of the paths.
[[nodiscard]] inline auto mean_path_area(const mean_paths& paths) -> double
{
    if (paths.rows == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    auto s = std::vector<double>(paths.bins, 0.0);
    auto v = std::vector<double>(paths.bins, 0.0);
    for (std::size_t r = 0; r < paths.rows; ++r) {
        for (std::size_t b = 0; b < paths.bins; ++b) {
            s[b] += paths.spacing_of(r)[b];
            v[b] += paths.speed_of(r)[b];
        }
    }
    const auto n = static_cast<double>(paths.rows);
    std::ranges::for_each(s, [n](double& x) { x /= n; });
    std::ranges::for_each(v, [n](double& x) { x /= n; });
    return detail::closed_area(s, v);
}

// The scatter of the samples about their bin's mean, pooled over the replicates given.
struct scatter_sums {
    double samples = 0.0;
    double about_s = 0.0;
    double about_v = 0.0;
    double sum_s = 0.0;
    double sum_ss = 0.0;
};

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto scatter_of(const std::span<const bin_sums> bins) -> scatter_sums
{
    auto out = scatter_sums{};
    for (const auto& x : bins) {
        if (C::eq(x.n, 0.0)) {
            continue;
        }
        out.samples += x.n;
        out.about_s += x.ss - x.s * x.s / x.n;
        out.about_v += x.vv - x.v * x.v / x.n;
        out.sum_s += x.s;
        out.sum_ss += x.ss;
    }
    return out;
}

} // namespace rate_test
