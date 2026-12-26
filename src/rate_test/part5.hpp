// The fifth part: whether a start survives a real leader, on the runs of a group.
//
// A group is a set of runs of one pair of cars at one set speed, each run an episode. A start is the recorded
// follower's gap and speed at the first frame of a run. Every start of a group is replayed behind the recorded leader of
// every run of the group, for that leader's frames, and behind a leader that holds the mean speed of its own run's
// leader exactly, for as many frames as its own run has. The replay runs at k = 4 in the double instance, with the
// stored value at -cc7 for a model with memory. The final gap of a replay is the median of its gap over the last 10 s
// of its leader.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "leaders.hpp"
#include "loop.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rate_test {

inline constexpr std::size_t part5_k = 4;
inline constexpr std::size_t final_gap_seconds = 10;

// A group: its name and the places of its runs in the list of episodes.
struct run_group {
    std::string name;
    std::vector<std::size_t> runs;
};

// One replay of a start: the start's run, the leader's run or none for the steady leader, and what it ended at.
struct start_replay {
    std::size_t start_run;
    std::int64_t leader_run;  // -1 for the steady leader
    double start_gap;
    double start_speed;
    double leader_mean_speed;
    double final_gap;
    bool collided;
};

// The median of the last values of a series.
[[nodiscard]] inline auto median_of_last(std::vector<double> gaps, const std::size_t last) -> double
{
    if (gaps.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const auto from = gaps.size() - std::min(last, gaps.size());
    auto tail = std::vector<double>(gaps.begin() + static_cast<std::ptrdiff_t>(from), gaps.end());
    std::ranges::sort(tail);
    const auto m = tail.size() / 2;
    return (tail.size() % 2 == 1) ? tail[m] : 0.5 * (tail[m - 1] + tail[m]);
}

[[nodiscard]] inline auto leader_mean_speed(const cf::Episode& ep) -> double
{
    const auto sum = std::ranges::fold_left(ep.frames, 0.0, [](const double s, const cf::FrameData& f) {
        return s + static_cast<double>(f.v_leader);
    });
    return sum / static_cast<double>(ep.frames.size());
}

// A run behind a leader's generator from a start, its gap kept once per frame.
template <arm A, cf::comparison_policy C>
[[nodiscard]] auto frame_gaps(follower_run<A, double, C>& run, const std::size_t frames)
    -> std::pair<std::vector<double>, bool>
{
    auto gaps = std::vector<double>{run.sample().spacing};
    run.advance((frames - 1) * part5_k, [&gaps](const trajectory_sample<double>& s) {
        if (s.step % part5_k == 0) {
            gaps.push_back(s.spacing);
        }
    });
    return {std::move(gaps), run.counts().collided};
}

template <arm A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto replay_group(const typename A::template params<float>& p, const std::span<const cf::Episode> eps,
                                const run_group& g) -> std::vector<start_replay>
{
    const auto last = final_gap_seconds * static_cast<std::size_t>(frames_per_second);
    auto out = std::vector<start_replay>{};
    for (const auto s : g.runs) {
        const auto& f0 = eps[s].frames[0];
        const auto gap = static_cast<double>(f0.x_leader - f0.x_follower - eps[s].header.L_leader);
        const auto speed = std::max(0.0, static_cast<double>(f0.v_follower));
        for (const auto l : g.runs) {
            // The episode outlives the run, which reads its frames by reference.
            const auto& leader = eps[l];
            auto run = follower_run<A, double, C>{p, later_parts_memory<A>(), recorded_leader<double, C>(leader, part5_k),
                                                 part5_k, static_cast<double>(leader.header.L_leader),
                                                 start_by_spacing<double>{gap, speed}};
            const auto [gaps, collided] = frame_gaps<A, C>(run, leader.frames.size());
            out.push_back({s, static_cast<std::int64_t>(l), gap, speed, leader_mean_speed(leader),
                           median_of_last(gaps, last), collided});
        }
        const auto v = leader_mean_speed(eps[s]);
        auto run = follower_run<A, double, C>{p, later_parts_memory<A>(),
                                             profile_leader<double, constant_profile, C>(constant_profile{v}, part5_k),
                                             part5_k, 0.0, start_by_spacing<double>{gap, speed}};
        const auto [gaps, collided] = frame_gaps<A, C>(run, eps[s].frames.size());
        out.push_back({s, -1, gap, speed, v, median_of_last(gaps, last), collided});
    }
    return out;
}

} // namespace rate_test
