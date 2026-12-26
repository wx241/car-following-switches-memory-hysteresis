// The detector: it moves one coordinate along a segment, finds where the recorded comparisons change outcome, narrows
// each change by bisection, and measures each output's change at a fine and a coarse separation to tell a jump from a
// continuous change. It also looks for changes in an output that no comparison explains.
#pragma once

#include "switch_check_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <meta>
#include <optional>
#include <ranges>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace switch_check {

using cmp = cf::plain;

// A probe evaluates the step map with the scanned coordinate set to a value.
template <class F>
concept Probe = std::is_nothrow_invocable_r_v<Evaluation, const F&, float>;

// The array of f(o) for each output o.
template <class F>
[[nodiscard]] constexpr auto per_output(const F& f)
{
    return [&f]<std::size_t... o>(std::index_sequence<o...>) {
        return std::array{f(o)...};
    }(std::make_index_sequence<output_count>{});
}

// Whether pred(o) holds for some output o.
template <class F>
[[nodiscard]] constexpr auto some_output(const F& pred) -> bool
{
    return std::ranges::any_of(std::views::iota(std::size_t{0}, output_count), pred);
}

// One segment: its two ends after any truncation, the untruncated length that sets the separations, and whether each
// end is a truncation edge that the step map cannot be evaluated beyond.
struct SegmentSpec {
    double lower;
    double upper;
    double nominal_length;
    bool lower_is_edge;
    bool upper_is_edge;
};

// The change of each output across a crossing at the finest separation and at eight times it, the larger magnitude
// of each output at the two points of the finest separation, and the signatures at those two points and the place of
// the right one.
struct Change {
    std::array<double, output_count> fine{};
    std::array<double, output_count> coarse{};
    std::array<double, output_count> scale{};
    bool resolved{};
    bool finite{};
    Signature window_left{};
    Signature window_right{};
    float window_right_x{};
    // The two ends of the coarse window, at eight times the finest separation, do not have the signatures of the two
    // ends of the finest window, so the coarse change includes another surface.
    bool coarse_other_surface{};
};

// The spacing of floats at a magnitude.
[[nodiscard]] inline auto float_spacing(const double magnitude) noexcept -> double
{
    const auto f = static_cast<float>(std::min(magnitude, static_cast<double>(std::numeric_limits<float>::max())));
    return static_cast<double>(std::nextafter(f, std::numeric_limits<float>::infinity())) - static_cast<double>(f);
}

// A change that passes the threshold and the ratio but is no larger than this many units in the last place of the
// output's own value is rounding of the output, not a jump. Without this floor, an output of large magnitude, such as
// an acceleration of 1e5 m/s^2 at a negative gap, whose spacing of floats exceeds the threshold, would show every
// rounding step as a jump.
inline constexpr double output_rounding_ulps = 4.0;

[[nodiscard]] inline auto passes_ratio(const Change& c, const std::size_t o) noexcept -> bool
{
    return c.resolved && c.finite && cmp::gt(c.fine[o], jump_threshold[o])
        && cmp::ge(c.fine[o], jump_ratio * c.coarse[o]);
}

[[nodiscard]] inline auto above_rounding(const Change& c, const std::size_t o) noexcept -> bool
{
    return cmp::gt(c.fine[o], output_rounding_ulps * float_spacing(c.scale[o]));
}

// A change measured where an output is not a finite number, or with too few separations, is not classified; the
// scanner reports it as an event instead.
[[nodiscard]] inline auto jumps_in(const Change& c) noexcept -> std::array<bool, output_count>
{
    return per_output([&c](const std::size_t o) { return passes_ratio(c, o) && above_rounding(c, o); });
}

// Whether some output passed the threshold and the ratio only by rounding of its own value.
[[nodiscard]] inline auto rounding_only(const Change& c) noexcept -> bool
{
    return some_output([&c](const std::size_t o) { return passes_ratio(c, o) && !above_rounding(c, o); });
}

[[nodiscard]] inline auto any_of(const std::array<bool, output_count>& a) noexcept -> bool
{
    return a[0] || a[1] || a[2];
}

[[nodiscard]] inline auto exceeds_threshold(const Change& c) noexcept -> bool
{
    return some_output([&c](const std::size_t o) { return cmp::gt(c.fine[o], jump_threshold[o]); });
}

struct CrossingRecord {
    float below;
    float above;
    Signature below_signature;
    Signature above_signature;
    Change change;
    std::array<bool, output_count> jump;
    bool rounding;   // Some output passed the threshold and the ratio only by rounding of its value.
    bool hidden;     // Found inside an interval whose two ends had the same signature.
    bool composite;  // Other surfaces lie inside the finest separation; see analyse_crossing.
    bool undecided;  // The coarse window reaches another surface and an output that changed by more than its
                     // threshold did not pass the ratio, so the crossing is not called continuous.
};

// Whether a crossing whose coarse window reaches another surface has an output that changed by more than its
// threshold at the finest separation and was not classified as a jump. Such a crossing may have failed the ratio only
// because the coarse change includes the other surface.
[[nodiscard]] inline auto undecided_by_coarse_window(const Change& c, const std::array<bool, output_count>& jump) noexcept
    -> bool
{
    return c.coarse_other_surface
        && some_output([&](const std::size_t o) { return cmp::gt(c.fine[o], jump_threshold[o]) && !jump[o]; });
}

// The events. An unexplained change is a jump with no change of any listed comparison. A rounding change is one that
// passed the threshold and the ratio but is within the rounding floor of the output; it is reported, so that changes
// produced by rounding are found. A crossing whose finest separation reaches another surface is reported as
// surfaces_too_close, and one left undecided because its coarse window reaches another surface as
// coarse_window_other_surface.
enum class EventKind : std::uint8_t {
    unexplained, unexplained_rounding, non_finite, unresolved, surfaces_too_close, coarse_window_other_surface,
    too_many_crossings, mismatch
};

inline constexpr auto event_kind_names = [] consteval {
    constexpr auto kinds = std::define_static_array(std::meta::enumerators_of(^^EventKind));
    auto names = std::array<std::string_view, kinds.size()>{};
    for (std::size_t k = 0; k < kinds.size(); ++k) {
        names[k] = std::meta::identifier_of(kinds[k]);
    }
    return names;
}();
inline constexpr std::size_t event_kind_count = event_kind_names.size();
static_assert(event_kind_count == 8);

struct EventRecord {
    EventKind kind;
    float x;
    std::array<float, output_count> outputs;
    std::array<double, output_count> change;
};

struct SegmentResult {
    std::vector<CrossingRecord> crossings;
    std::vector<EventRecord> events;
    bool changed_between_crossings{};
    std::size_t zooms{};
    std::size_t evaluations{};
    std::optional<float> mismatch_at;
};

struct Sample {
    float x;
    Evaluation e;
};

// Of two slopes, the one of smaller magnitude, preferring the first on a tie; either may be missing.
[[nodiscard]] inline auto smaller_slope(const std::optional<double> first, const std::optional<double> second) noexcept
    -> std::optional<double>
{
    return (second && (!first || cmp::lt(std::abs(*second), std::abs(*first)))) ? second : first;
}

// The scanner keeps its working state in members and mutates them, because it runs once per segment on the hot path
// of the check.
template <Probe F>
class SegmentScanner {
public:
    SegmentScanner(const F& probe, const SegmentSpec& spec) noexcept
        : probe_(probe), spec_(spec)
    {
    }

    [[nodiscard]] auto run() -> SegmentResult
    {
        scan_grid();
        if (result_.mismatch_at) {
            return std::move(result_);
        }
        for (std::size_t i = 0; i + 1 < grid_.size(); ++i) {
            scan_interval(i);
        }
        return std::move(result_);
    }

private:
    const F& probe_;
    SegmentSpec spec_;
    SegmentResult result_{};
    std::vector<Sample> grid_{};
    std::optional<float> last_window_right_{};

    auto sample(const float x) -> Sample
    {
        const auto e = probe_(x);
        ++result_.evaluations;
        if (!e.matches_kernel && !result_.mismatch_at) {
            result_.mismatch_at = x;
        }
        return {x, e};
    }

    void add_event(const EventKind kind, const Sample& s, const std::array<double, output_count>& change = {})
    {
        result_.events.push_back({kind, s.x, s.e.outputs, change});
    }

    void scan_grid()
    {
        grid_.reserve(grid_points);
        const auto width = spec_.upper - spec_.lower;
        for (std::size_t i = 0; i < grid_points; ++i) {
            const auto x = static_cast<float>(spec_.lower
                                              + width * static_cast<double>(i) / static_cast<double>(grid_points - 1));
            grid_.push_back(sample(x));
            if (!all_finite(grid_.back().e)) {
                add_event(EventKind::non_finite, grid_.back());
            }
        }
    }

    void scan_interval(const std::size_t i)
    {
        const auto& a = grid_[i];
        const auto& b = grid_[i + 1];
        if (!(a.e.signature == b.e.signature)) {
            find_crossings(a, b, false);
            return;
        }
        result_.changed_between_crossings = result_.changed_between_crossings
                                         || some_output([&](const std::size_t o) {
                                                return !same_bits(a.e.outputs[o], b.e.outputs[o]);
                                            });
        screen_interval(i);
    }

    // Finds the changes of signature between a and b, walking from a. Each step bisects to two neighbouring floats
    // whose signatures differ. It finds the changes that the grid's spacing resolves: a surface crossed twice between
    // two neighbouring values of the grid, so that both ends have the same signature, is not found here, and only the
    // screen of unexplained changes can come upon it. A crossing that lies inside the finest separation of the
    // crossing analysed before it is part of that crossing at the detector's resolution, so it is not analysed again.
    void find_crossings(const Sample& a, const Sample& b, const bool hidden)
    {
        auto current = a;
        for (std::size_t found = 0; !(current.e.signature == b.e.signature); ++found) {
            if (found == max_crossings_per_interval) {
                add_event(EventKind::too_many_crossings, current);
                return;
            }
            const auto [below, above] = bisect(current, b);
            if (!last_window_right_ || cmp::ge(below.x, *last_window_right_)) {
                last_window_right_ = analyse_crossing(below, above, hidden);
            }
            current = above;
        }
    }

    auto bisect(Sample lo, Sample hi) -> std::pair<Sample, Sample>
    {
        const auto target = lo.e.signature;
        while (!neighbours(lo.x, hi.x)) {
            const auto mid = sample(float_midpoint(lo.x, hi.x));
            (mid.e.signature == target ? lo : hi) = mid;
        }
        return {lo, hi};
    }

    // The events a measured crossing raises.
    void crossing_events(const Sample& below, const Change& change, const bool composite, const bool undecided,
                         const bool same_ends)
    {
        if (undecided) {
            add_event(EventKind::coarse_window_other_surface, below, change.fine);
        }
        if (!change.resolved) {
            add_event(EventKind::unresolved, below, change.fine);
        }
        if (!change.finite) {
            add_event(EventKind::non_finite, below, change.fine);
        }
        if (composite && same_ends && exceeds_threshold(change)) {
            add_event(EventKind::surfaces_too_close, below, change.fine);
        }
    }

    // Measures one crossing and records it, and returns the right end of its finest separation.
    //
    // Other surfaces can lie inside the finest separation. An example is a model that tests both dv > c and dv < c for
    // one threshold c: where dv equals c at exactly one float, neither holds there, and the one surface shows as two
    // crossings a float apart. At the detector's resolution such surfaces are one crossing, a
    // composite one, and it is attributed by the signatures at the two ends of the finest separation. If those two
    // signatures are equal, no comparison explains the change, and a change above a threshold is reported as
    // surfaces_too_close.
    auto analyse_crossing(const Sample& below, const Sample& above, const bool hidden) -> float
    {
        const auto change = measure(below, above);
        const auto composite =
            !(change.window_left == below.e.signature) || !(change.window_right == above.e.signature);
        const auto& left = composite ? change.window_left : below.e.signature;
        const auto& right = composite ? change.window_right : above.e.signature;
        const auto jump = jumps_in(change);
        const auto undecided = undecided_by_coarse_window(change, jump);
        result_.crossings.push_back(
            {below.x, above.x, left, right, change, jump, rounding_only(change), hidden, composite, undecided});
        crossing_events(below, change, composite, undecided, left == right);
        return change.window_right_x;
    }

    // The points at which a change over separation h is measured around the crossing between two neighbouring floats.
    // At a truncation edge the measurement is one-sided: the value at the edge is compared with the value h inside
    // it, which approaches the limit from inside.
    [[nodiscard]] auto measurement_points(const float below, const float above, const double h) const noexcept
        -> std::pair<float, float>
    {
        const auto lower = static_cast<float>(spec_.lower);
        const auto upper = static_cast<float>(spec_.upper);
        if (spec_.lower_is_edge && cmp::eq(below, lower)) {
            return {below, static_cast<float>(static_cast<double>(below) + h)};
        }
        if (spec_.upper_is_edge && cmp::eq(above, upper)) {
            return {static_cast<float>(static_cast<double>(above) - h), above};
        }
        const auto centre = (static_cast<double>(below) + static_cast<double>(above)) / 2.0;
        const auto left = static_cast<float>(centre - h / 2.0);
        const auto right = static_cast<float>(centre + h / 2.0);
        return {spec_.lower_is_edge ? std::max(left, lower) : left, spec_.upper_is_edge ? std::min(right, upper) : right};
    }

    struct Measured {
        std::array<double, output_count> change;
        std::array<double, output_count> scale;
        bool finite;
        Signature left;
        Signature right;
        float right_x;
    };

    auto change_at(const float below, const float above, const double h) -> Measured
    {
        const auto [left, right] = measurement_points(below, above, h);
        const auto l = sample(left);
        const auto r = sample(right);
        const auto lo = [&l](const std::size_t o) { return static_cast<double>(l.e.outputs[o]); };
        const auto ro = [&r](const std::size_t o) { return static_cast<double>(r.e.outputs[o]); };
        return {per_output([&](const std::size_t o) { return std::abs(ro(o) - lo(o)); }),
                per_output([&](const std::size_t o) { return std::max(std::abs(lo(o)), std::abs(ro(o))); }),
                all_finite(l.e) && all_finite(r.e),
                l.e.signature,
                r.e.signature,
                right};
    }

    // The separations halve from a hundredth of the segment to the last one that is still at least four units in the
    // last place of the value at the crossing. Only the finest and eight times the finest enter the decision, so only
    // those two are evaluated.
    auto measure(const Sample& below_sample, const Sample& above_sample) -> Change
    {
        const auto below = below_sample.x;
        const auto above = above_sample.x;
        const auto spacing = std::max(static_cast<double>(above) - static_cast<double>(below),
                                      static_cast<double>(std::numeric_limits<float>::denorm_min()));
        const auto finest_allowed = finest_ulps * spacing;
        auto h = spec_.nominal_length * first_separation_fraction;
        auto halvings = 0;
        while (cmp::ge(h / 2.0, finest_allowed)) {
            h /= 2.0;
            ++halvings;
        }
        const auto fine = change_at(below, above, h);
        const auto coarse = change_at(below, above, h * coarse_factor);
        const auto coarse_other = !(coarse.left == fine.left) || !(coarse.right == fine.right);
        return {fine.change, coarse.change, fine.scale, halvings >= halvings_for_coarse,
                fine.finite && coarse.finite, fine.left, fine.right, fine.right_x, coarse_other};
    }

    // The slope of an output over neighbouring interval j, if that interval shares the signature and is finite.
    [[nodiscard]] auto slope_of(const std::size_t j, const Signature& sig, const std::size_t o) const noexcept
        -> std::optional<double>
    {
        if (j >= grid_.size() - 1 || !(grid_[j].e.signature == sig) || !(grid_[j + 1].e.signature == sig)
            || !all_finite(grid_[j].e) || !all_finite(grid_[j + 1].e)) {
            return std::nullopt;
        }
        const auto dx = static_cast<double>(grid_[j + 1].x) - static_cast<double>(grid_[j].x);
        if (cmp::le(dx, 0.0)) {
            return std::nullopt;
        }
        return (static_cast<double>(grid_[j + 1].e.outputs[o]) - static_cast<double>(grid_[j].e.outputs[o])) / dx;
    }

    [[nodiscard]] static auto residual(const Sample& a, const Sample& b, const std::size_t o,
                                       const double slope) noexcept -> double
    {
        const auto d = static_cast<double>(b.e.outputs[o]) - static_cast<double>(a.e.outputs[o]);
        return std::abs(d - slope * (static_cast<double>(b.x) - static_cast<double>(a.x)));
    }

    // The departure of interval i's change in output o from the change that a neighbouring interval's slope predicts,
    // with the slope used. Of the two neighbours, the slope of smaller magnitude is used. An interval that holds a
    // jump then does not make its neighbours look like jumps, since their other neighbour has the smaller slope, and a
    // steep continuous change spread over two intervals is still searched, since each of them has a flat neighbour.
    // With no usable neighbour the slope is zero and the departure is the change itself. At i = 0 the index i - 1
    // wraps to the largest size and is refused by slope_of.
    [[nodiscard]] auto departure(const std::size_t i, const std::size_t o) const noexcept -> std::pair<double, double>
    {
        const auto& a = grid_[i];
        const auto used = smaller_slope(slope_of(i - 1, a.e.signature, o), slope_of(i + 1, a.e.signature, o))
                              .value_or(0.0);
        return {residual(a, grid_[i + 1], o, used), used};
    }

    // An interval with no change of signature is searched further if an output's change across it departs from what a
    // neighbour predicts by more than that output's threshold. The output that departs most, relative to its
    // threshold, is searched; on a tie the first.
    void screen_interval(const std::size_t i)
    {
        const auto& a = grid_[i];
        const auto& b = grid_[i + 1];
        if (!all_finite(a.e) || !all_finite(b.e)) {
            return;
        }
        auto worst = 0.0;
        auto worst_output = std::optional<std::size_t>{};
        auto worst_slope = 0.0;
        for (std::size_t o = 0; o < output_count; ++o) {
            // In place: the running worst over the three outputs.
            const auto [r, slope] = departure(i, o);
            const auto ratio = r / jump_threshold[o];
            if (cmp::gt(ratio, 1.0) && cmp::gt(ratio, worst)) {
                worst = ratio;
                worst_output = o;
                worst_slope = slope;
            }
        }
        if (worst_output) {
            zoom(a, b, *worst_output, worst_slope);
        }
    }

    // Applies the test of a jump to two neighbouring floats that the zoom reached.
    void judge_zoomed(const Sample& a, const Sample& b)
    {
        const auto change = measure(a, b);
        if (!(change.window_left == a.e.signature) || !(change.window_right == b.e.signature)) {
            return;  // The window reaches a surface next to the interval, whose crossing explains the change.
        }
        if (any_of(jumps_in(change))) {
            add_event(EventKind::unexplained, a, change.fine);
        } else if (rounding_only(change)) {
            add_event(EventKind::unexplained_rounding, a, change.fine);
        }
    }

    // Halves the interval toward the half whose change departs more from the neighbours' slope, down to two
    // neighbouring floats, and applies the test of a jump there. A change of signature met on the way is a crossing
    // that the grid missed, and is handled as one.
    void zoom(Sample a, Sample b, const std::size_t o, const double slope)
    {
        ++result_.zooms;
        while (!neighbours(a.x, b.x)) {
            const auto m = sample(float_midpoint(a.x, b.x));
            if (!(m.e.signature == a.e.signature)) {
                find_crossings(a, m, true);
                find_crossings(m, b, true);
                return;
            }
            if (!all_finite(m.e)) {
                return;
            }
            (cmp::ge(residual(a, m, o, slope), residual(m, b, o, slope)) ? b : a) = m;
        }
        judge_zoomed(a, b);
    }
};

template <Probe F>
[[nodiscard]] auto scan_segment(const F& probe, const SegmentSpec& spec) -> SegmentResult
{
    return SegmentScanner<F>{probe, spec}.run();
}

} // namespace switch_check
