// The quantities of part three for one replay at the midpoint of the box: the following stays, the sign changes of the
// speed difference within them, and the settled amplitudes.
//
// A following stay is a run of consecutive sub-steps in the following regime. Its settled sub-steps are those at and
// after the first sign change of the speed difference within the stay, in frames whose leader's slope is below cc7 in
// size; its unconditioned sub-steps drop the condition on the frame.
#pragma once

#include "core.hpp"
#include "stats.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

namespace second_test {

struct Stay {
    std::size_t start{};
    std::size_t length{};
    std::size_t sign_changes{};
    std::size_t settled{};
    std::size_t unconditioned{};
    std::optional<double> settled_peak{};
    std::optional<double> unconditioned_peak{};
};

struct FollowingStats {
    std::size_t substeps{};
    std::size_t regime_changes{};
    std::size_t following{};
    std::size_t following_pairs{};
    std::size_t sign_changes{};
    std::size_t fast_leader_following{};
    std::size_t stays_one_frame{};
    std::vector<Stay> stays{};
    std::vector<double> settled_values{};        // |dv| at every settled sub-step
    std::vector<double> unconditioned_values{};  // |dv| at every sub-step after the first sign change of its stay
    std::optional<double> median_stay_seconds{};
    std::optional<double> settled_amplitude{};
    std::optional<double> unconditioned_amplitude{};
    std::optional<double> settled_peak{};
};

// The sign of the speed difference as the SUMO formulation's rule without memory takes it: the leader faster, dv < 0.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto leader_faster(const float dv) noexcept -> bool
{
    return C::lt(dv, 0.0f);
}

// For each frame, whether the leader's slope, the forward difference of its recorded speed over the frame divided by
// 0.1 s, is at or above cc7 in size.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto fast_leader_frames(const Episode& ep, const float cc7) -> std::vector<bool>
    pre(ep.frames.size() >= 2)
{
    const auto& f = ep.frames;
    return std::views::iota(std::size_t{0}, f.size() - 1) | std::views::transform([&](const std::size_t i) {
               const auto slope =
                   (static_cast<double>(f[i + 1].v_leader) - static_cast<double>(f[i].v_leader)) / frame_seconds;
               return C::ge(std::abs(slope), static_cast<double>(cc7));
           })
           | std::ranges::to<std::vector>();
}

[[nodiscard]] inline auto max_of(const std::optional<double> a, const double b) noexcept -> double
{
    return a ? std::max(*a, b) : b;
}

// The first sign change of the speed difference within the stay from start to end, and the count of them.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto sign_changes_within(const std::span<const SubStep> s, const std::size_t start, const std::size_t end)
    -> std::pair<std::size_t, std::optional<std::size_t>>
{
    auto count = std::size_t{0};
    auto first = std::optional<std::size_t>{};
    for (std::size_t i = start + 1; i < end; ++i) {
        // In place: a count over the stay.
        if (leader_faster<C>(s[i].dv) != leader_faster<C>(s[i - 1].dv)) {
            ++count;
            if (!first) {
                first = i;
            }
        }
    }
    return {count, first};
}

// One stay from sub-step start to sub-step end, exclusive. Its settled and unconditioned values are appended to out.
template <cf::comparison_policy C = cf::plain>
auto stay_of(const std::span<const SubStep> s, const std::size_t start, const std::size_t end, const std::size_t k,
             const std::vector<bool>& fast, FollowingStats& out) -> Stay
{
    const auto [changes, settled_from] = sign_changes_within<C>(s, start, end);
    auto stay = Stay{.start = start, .length = end - start, .sign_changes = changes};
    for (std::size_t i = settled_from.value_or(end); i < end; ++i) {
        // In place: the stay's counts and peaks, and the values pooled over the replay.
        const auto size = std::abs(static_cast<double>(s[i].dv));
        ++stay.unconditioned;
        stay.unconditioned_peak = max_of(stay.unconditioned_peak, size);
        out.unconditioned_values.push_back(size);
        if (fast[i / k]) {
            continue;
        }
        ++stay.settled;
        stay.settled_peak = max_of(stay.settled_peak, size);
        out.settled_values.push_back(size);
    }
    return stay;
}

template <cf::comparison_policy C = cf::plain>
auto add_stays(FollowingStats& out, const std::span<const SubStep> s, const std::size_t k,
               const std::vector<bool>& fast) -> void
{
    for (std::size_t i = 0; i < s.size();) {
        // In place: the walk jumps from the end of one stay to the next sub-step.
        if (s[i].regime != w99_following) {
            ++i;
            continue;
        }
        auto end = i;
        while (end < s.size() && s[end].regime == w99_following) {
            ++end;
        }
        out.stays.push_back(stay_of<C>(s, i, end, k, fast, out));
        i = end;
    }
}

// The medians of part three, from the stays and the settled values.
inline auto finish_following(FollowingStats& out, const std::size_t k) -> void
{
    const auto tau = frame_seconds / static_cast<double>(k);
    out.stays_one_frame =
        static_cast<std::size_t>(std::ranges::count_if(out.stays, [k](const Stay& st) { return st.length >= k; }));
    out.median_stay_seconds = sorted_median(out.stays | std::views::transform([tau](const Stay& st) {
                                                return static_cast<double>(st.length) * tau;
                                            })
                                            | std::ranges::to<std::vector>());
    out.settled_amplitude = sorted_median(out.settled_values);
    out.unconditioned_amplitude = sorted_median(out.unconditioned_values);
    out.settled_peak = sorted_median(out.stays
                                     | std::views::filter([](const Stay& st) { return st.settled_peak.has_value(); })
                                     | std::views::transform([](const Stay& st) { return *st.settled_peak; })
                                     | std::ranges::to<std::vector>());
}

// The counts of the following regime over the whole replay.
template <cf::comparison_policy C = cf::plain>
auto count_following(FollowingStats& out, const std::span<const SubStep> s, const std::size_t k,
                     const std::vector<bool>& fast, const bool has_following) -> void
{
    for (std::size_t i = 0; i < s.size(); ++i) {
        // In place: the counts of one replay.
        if (i > 0 && s[i].regime != s[i - 1].regime) {
            ++out.regime_changes;
        }
        if (!has_following || s[i].regime != w99_following) {
            continue;
        }
        ++out.following;
        if (fast[i / k]) {
            ++out.fast_leader_following;
        }
        if (i > 0 && s[i - 1].regime == w99_following) {
            ++out.following_pairs;
            if (leader_faster<C>(s[i].dv) != leader_faster<C>(s[i - 1].dv)) {
                ++out.sign_changes;
            }
        }
    }
}

// The quantities of part three for one trajectory. For the one-threshold model, which has no following regime,
// has_following is false, the stays are empty and the share of regime changes is its quantity.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto following_stats(const std::span<const SubStep> s, const std::size_t k, const std::vector<bool>& fast,
                                   const bool has_following) -> FollowingStats
{
    auto out = FollowingStats{};
    out.substeps = s.size();
    count_following<C>(out, s, k, fast, has_following);
    if (has_following) {
        add_stays<C>(out, s, k, fast);
    }
    finish_following(out, k);
    return out;
}

} // namespace second_test
