// Tests that every count the new replays keep agrees with a recount from the replayed trajectory.
//
// The recount recomputes each condition from the frames the replay reports, with formulas written here, not by reading
// the replay's branches. The replays are run where a step starts at a frame: the delayed replay at one sub-step per
// frame and without delay, so that the stimulus is the frame's own, Gipps' model at tau = 0.5 s, five frames, and
// Newell's model at tau = 1 s, ten frames, from the frame after the jump on.
//
// A count is compared only where the model and its replay can produce it, and each count compared must be non-zero in
// at least one scenario of its test, so that no count is checked only as zero against zero. Each test names the counts
// it leaves out and why.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/models/gazis_herman_rothery.hpp"
#include "car_following/models/gipps.hpp"
#include "car_following/models/helly.hpp"
#include "car_following/models/newell.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/replay_delayed.hpp"
#include "car_following/replay_position_setting.hpp"
#include "car_following/replay_self_stepping.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace car_following::testing {

namespace detail {

// The counts of the delayed replay of GHR, recomputed from its frames, with T = 0 and one sub-step per frame.
[[nodiscard]] inline auto recount_ghr(const counted_replay<gazis_herman_rothery::guard_kind>& run,
                                      const Episode& episode, const gazis_herman_rothery_params<float>& p)
    -> counted_replay<gazis_herman_rothery::guard_kind>
{
    using kind = gazis_herman_rothery::guard_kind;
    auto out = counted_replay<kind>{};
    const auto L = episode.header.L_leader;
    for (std::size_t k = 0; k + 1 < run.frames.v_sim.size(); ++k) {
        const auto gap = run.frames.s_sim[k];
        const auto v = run.frames.v_sim[k];
        const auto s = gap + L;
        const auto s_used = (s < gazis_herman_rothery::spacing_floor) ? gazis_herman_rothery::spacing_floor : s;
        const auto v_used = (v < 0.0f) ? 0.0f : v;
        const auto a = p.lambda * std::pow(v_used, p.m) * (episode.frames[k].v_leader - v) / std::pow(s_used, p.l);
        out.steps.non_positive_gap += (gap <= 0.0f) ? 1 : 0;
        out.steps.zero_speed += (p.m > 0.0f && v == 0.0f) ? 1 : 0;
        out.steps.non_finite += (!std::isfinite(gap) || !std::isfinite(a)) ? 1 : 0;
        out.guards.activations[std::to_underlying(kind::spacing_floor)] += (s < gazis_herman_rothery::spacing_floor);
        out.guards.activations[std::to_underlying(kind::negative_speed)] += (v < 0.0f);
        out.replay_guards.activations[0] += (v + a * test_frame_interval < 0.0f) ? 1 : 0;
    }
    return out;
}

// The counts of Gipps' replay at tau = 0.5 s, recomputed in double from its frames at the starts of its steps. Every
// step that starts at or before the last frame is counted.
[[nodiscard]] inline auto recount_gipps(const counted_replay<gipps::guard_kind>& run, const leader_point& leader,
                                        const gipps_params<float>& p) -> counted_replay<gipps::guard_kind>
{
    using kind = gipps::guard_kind;
    auto out = counted_replay<kind>{};
    const double bt = static_cast<double>(p.b) * p.tau;
    for (std::size_t f = 0; f < run.frames.v_sim.size(); f += 5) {
        const double gap = run.frames.s_sim[f];
        const double v = run.frames.v_sim[f];
        const double u = leader.v;
        const double inner = bt * bt - p.b * (2.0 * (gap - p.m) - v * p.tau - u * u / p.b_hat);
        const double v_safe = bt + std::sqrt(inner < 0.0 ? 0.0 : inner);
        const double v_free = v + 2.5 * p.a * p.tau * (1.0 - v / p.V) * std::sqrt(0.025 + (v < 0.0 ? 0.0 : v) / p.V);
        const double v_next = (v_free < v_safe) ? v_free : v_safe;
        out.steps.non_positive_gap += (gap <= 0.0) ? 1 : 0;
        out.steps.non_finite += (!std::isfinite(gap) || !std::isfinite(v_next)) ? 1 : 0;
        out.guards.activations[std::to_underlying(kind::negative_speed)] += (v < 0.0);
        out.guards.activations[std::to_underlying(kind::safe_root)] += (inner < 0.0);
        out.guards.activations[std::to_underlying(kind::speed_floor)] += (v_next < 0.0);
    }
    return out;
}

// The counts of a replay by name: the steps' counts, the replay's floor of the speed, and each guard of the model.
template <class E>
[[nodiscard]] auto named_counts(const counted_replay<E>& r) -> std::vector<std::pair<std::string, std::size_t>>
{
    auto out = std::vector<std::pair<std::string, std::size_t>>{
        {"steps with a gap of zero or less", r.steps.non_positive_gap},
        {"steps at zero speed", r.steps.zero_speed},
        {"steps not finite", r.steps.non_finite},
        {"the replay's floor of the speed", r.replay_guards.activations[0]},
    };
    for (std::size_t i = 0; i < r.guards.activations.size(); ++i) {
        out.emplace_back(std::string{guard_kind_names<E>[i]}, r.guards.activations[i]);
    }
    return out;
}

// Each count of the replay against its recount, except the ones left out; each compared count is added to totals.
template <class E>
auto compare_counts(checker& c, const std::string_view scenario, const counted_replay<E>& run,
                    const counted_replay<E>& recount, const std::span<const std::string_view> left_out,
                    std::map<std::string, std::size_t>& totals) -> void
{
    const auto got = named_counts(run);
    const auto want = named_counts(recount);
    auto line = std::string{scenario};
    for (std::size_t i = 0; i < got.size(); ++i) {
        const auto& [name, count] = got[i];
        if (std::ranges::contains(left_out, std::string_view{name})) {
            continue;
        }
        c.expect(count == want[i].second, std::format("{}: {} counted {}, recounted {}", scenario, name, count,
                                                      want[i].second));
        totals[name] += count;
        line += std::format("; {} {}", name, count);
    }
    c.note(line);
}

// Every count compared was non-zero in some scenario.
inline auto expect_all_reached(checker& c, const std::map<std::string, std::size_t>& totals) -> void
{
    for (const auto& [name, total] : totals) {
        c.expect(total > 0, std::format("{} is non-zero in some scenario", name));
    }
}

// The counts of the delayed replay of Helly's model, recomputed from its frames, with tau = 0, beta3 = 0 and one
// sub-step per frame.
[[nodiscard]] inline auto recount_helly(const counted_replay<helly::guard_kind>& run, const Episode& episode,
                                        const helly_params<float>& p) -> counted_replay<helly::guard_kind>
{
    auto out = counted_replay<helly::guard_kind>{};
    const auto L = episode.header.L_leader;
    for (std::size_t k = 0; k + 1 < run.frames.v_sim.size(); ++k) {
        const auto gap = run.frames.s_sim[k];
        const auto v = run.frames.v_sim[k];
        const auto a = p.alpha1 * (episode.frames[k].v_leader - v) + p.alpha2 * (gap + L - (p.beta1 + p.beta2 * v));
        out.steps.non_positive_gap += (gap <= 0.0f) ? 1 : 0;
        out.steps.non_finite += (!std::isfinite(gap) || !std::isfinite(a)) ? 1 : 0;
        out.replay_guards.activations[0] += (v + a * test_frame_interval < 0.0f) ? 1 : 0;
    }
    return out;
}

// The counts of the delayed replay of Ni's model, recomputed from its frames, with tau = 0 and one sub-step per frame.
[[nodiscard]] inline auto recount_ni(const counted_replay<ni::guard_kind>& run, const Episode& episode,
                                     const ni_params<float>& p) -> counted_replay<ni::guard_kind>
{
    auto out = counted_replay<ni::guard_kind>{};
    const auto L = episode.header.L_leader;
    const auto l = L + p.m;
    for (std::size_t k = 0; k + 1 < run.frames.v_sim.size(); ++k) {
        const auto gap = run.frames.s_sim[k];
        const auto v = run.frames.v_sim[k];
        const auto u = episode.frames[k].v_leader;
        const auto raw = v * v / (2.0f * p.b) - u * u / (2.0f * p.B) + l;
        const auto s_star = (raw < l) ? l : raw;
        const auto a = p.A * (1.0f - v / p.V - std::exp(1.0f - (gap + L) / s_star));
        out.steps.non_positive_gap += (gap <= 0.0f) ? 1 : 0;
        out.steps.non_finite += (!std::isfinite(gap) || !std::isfinite(a)) ? 1 : 0;
        out.guards.activations[0] += (raw < l) ? 1 : 0;
        out.replay_guards.activations[0] += (v + a * test_frame_interval < 0.0f) ? 1 : 0;
    }
    return out;
}

// The counts of the replay of Newell's model, recomputed from its frames, with tau = 1 s, ten frames, for the steps
// after the jump.
[[nodiscard]] inline auto recount_newell(const position_replay<newell::guard_kind>& run, const Episode& episode,
                                         const newell_params<float>& p) -> counted_replay<newell::guard_kind>
{
    using kind = newell::guard_kind;
    auto out = counted_replay<kind>{};
    const auto& frames = run.counted.frames;
    for (std::size_t f = run.first_model_frame + 1; f < frames.x_sim.size(); ++f) {
        const auto x_last = frames.x_sim[f - 1];
        const auto shifted
            = newell::start_position(to_position(episode.frames[f - 10].x_leader), episode.header.L_leader, p);
        const auto capped = advance_position(x_last, p.V, test_frame_interval) < shifted;
        out.steps.non_positive_gap += (frames.s_sim[f - 1] <= 0.0f) ? 1 : 0;
        out.guards.activations[std::to_underlying(kind::desired_speed)] += capped ? 1 : 0;
        out.guards.activations[std::to_underlying(kind::position_floor)] += (!capped && shifted < x_last) ? 1 : 0;
    }
    return out;
}

} // namespace detail

struct test_ghr_counts_recounted {
    static constexpr std::string_view name = "GHR: the replay's counts against a recount from its frames";

    // Every count is compared: each can be produced, and some scenario below produces it.
    static auto run(checker& c) -> void
    {
        using P = gazis_herman_rothery_params<float>;
        struct scenario {
            std::string_view name;
            Episode episode;
            P p;
        };
        const auto behind = [](const float gap0, const float v_leader, const std::size_t n, const float v0) {
            return synthetic_episode(constant_speed_leader{leader_start_for_gap(gap0), v_leader}, n, v0);
        };
        const auto linear = [](const float lambda) {
            return P{.lambda = lambda, .m = 0.0f, .l = 0.0f, .T = 0.0f};
        };
        const auto absorbing = P{.lambda = 20.0f, .m = 1.0f, .l = 2.0f, .T = 0.0f};
        const auto scenarios = std::array{
            scenario{"collision", behind(5.0f, 10.0f, 301, 25.0f), linear(0.5f)},
            scenario{"hard braking", behind(4.0f, 0.0f, 51, 20.0f), linear(15.0f)},
            scenario{"stopped, m = 1", behind(20.0f, 15.0f, 101, 0.0f), absorbing},
            scenario{"a negative starting speed, m = 1", behind(20.0f, 15.0f, 21, -1.0f), absorbing},
            scenario{"an overflow, m = 2", behind(30.0f, 15.0f, 11, 1e15f),
                     P{.lambda = 100.0f, .m = 2.0f, .l = 0.0f, .T = 0.0f}},
        };
        auto totals = std::map<std::string, std::size_t>{};
        for (const auto& s : scenarios) {
            const auto run = replay_delayed<gazis_herman_rothery>(s.episode, s.p, 1);
            if (c.expect(run.has_value(), std::format("{}: the replay runs", s.name))) {
                detail::compare_counts(c, s.name, *run, detail::recount_ghr(*run, s.episode, s.p), {}, totals);
            }
        }
        detail::expect_all_reached(c, totals);
    }
};

struct test_gipps_counts_recounted {
    static constexpr std::string_view name = "Gipps: the replay's counts against a recount from its frames";

    // Left out: zero speed, which is not absorbing in Gipps' model, so its replay does not count it; the replay's floor
    // of the speed, which this replay does not apply, since the model floors its own speed, guard speed_floor; and the
    // steps not finite, which behind a finite leader do not arise, since an overflow in the safe speed's root gives an
    // infinite safe speed that the minimum discards, and an infinite negative free speed is floored at zero before it
    // is counted. The test of a leader that is lost shows that count.
    static constexpr auto left_out = std::array<std::string_view, 3>{
        "steps at zero speed", "the replay's floor of the speed", "steps not finite"};

    static auto run(checker& c) -> void
    {
        auto p = make_parameters<gipps_params, float>(parameter_defaults<gipps_params>);
        p.tau = 0.5f;
        using scenario = std::tuple<std::string_view, leader_point, float>;
        const auto scenarios = std::array{
            scenario{"overlap behind a stopped leader", leader_point{4.0f, 0.0f}, 5.0f},
            scenario{"behind a moving leader", leader_point{60.0f, 15.0f}, 10.0f},
            scenario{"a negative starting speed", leader_point{60.0f, 15.0f}, -1.0f},
        };
        auto totals = std::map<std::string, std::size_t>{};
        for (const auto& [scenario_name, leader, v0] : scenarios) {
            const auto lead = constant_speed_leader{static_cast<float>(leader.x), leader.v};
            const auto run = replay_self_stepping<gipps>(lead, {0.0f, v0}, 101, test_frame_interval, p);
            if (c.expect(run.has_value(), std::format("{}: the replay runs", scenario_name))) {
                detail::compare_counts(c, scenario_name, *run, detail::recount_gipps(*run, leader, p), left_out,
                                       totals);
            }
        }
        detail::expect_all_reached(c, totals);
    }
};

struct test_helly_ni_counts_recounted {
    static constexpr std::string_view name = "Helly and Ni: the replays' counts against a recount from their frames";

    // Left out: zero speed, which is not absorbing in either model, so the replay does not count it.
    static constexpr auto left_out = std::array<std::string_view, 1>{"steps at zero speed"};

    // The last scenario's leader at 3e38 m/s makes alpha1 times the speed difference overflow.
    static auto run(checker& c) -> void
    {
        const auto helly_p = [](const float alpha1, const float alpha2) {
            auto p = make_parameters<helly_params, float>(parameter_defaults<helly_params>);
            p.alpha1 = alpha1;
            p.alpha2 = alpha2;
            p.tau = 0.0f;
            return p;
        };
        using helly_scenario = std::tuple<std::string_view, Episode, helly_params<float>>;
        const auto scenarios = std::array{
            helly_scenario{"Helly, hard braking into a stopped leader", behind(4.0f, 0.0f, 101, 20.0f),
                           helly_p(2.0f, 1.0f)},
            helly_scenario{"Helly, behind a moving leader", behind(30.0f, 15.0f, 301, 10.0f), helly_p(0.5f, 0.125f)},
            helly_scenario{"Helly, an overflow", behind(30.0f, 3e38f, 6, 0.0f), helly_p(2.0f, 0.125f)},
        };
        auto totals = std::map<std::string, std::size_t>{};
        for (const auto& [scenario, episode, p] : scenarios) {
            const auto run = replay_delayed<helly>(episode, p, 1);
            if (c.expect(run.has_value(), std::format("{}: the replay runs", scenario))) {
                detail::compare_counts(c, scenario, *run, detail::recount_helly(*run, episode, p), left_out, totals);
            }
        }
        detail::expect_all_reached(c, totals);
        run_ni(c);
    }

    // The last scenario's leader is recorded 1 km behind the follower, so exp(1 - s / s_star) overflows.
    static auto run_ni(checker& c) -> void
    {
        auto p = make_parameters<ni_params, float>(parameter_defaults<ni_params>);
        p.tau = 0.0f;
        using ni_scenario = std::tuple<std::string_view, Episode>;
        const auto scenarios = std::array{
            ni_scenario{"Ni, from rest behind a moving leader", behind(20.0f, 15.0f, 601, 0.0f)},
            ni_scenario{"Ni, fast into a stopped leader", behind(10.0f, 0.0f, 101, 25.0f)},
            ni_scenario{"Ni, a leader recorded behind the follower",
                        synthetic_episode(constant_speed_leader{-1000.0f, 15.0f}, 11, 15.0f)},
        };
        auto totals = std::map<std::string, std::size_t>{};
        for (const auto& [scenario, episode] : scenarios) {
            const auto run = replay_delayed<ni>(episode, p, 1);
            if (c.expect(run.has_value(), std::format("{}: the replay runs", scenario))) {
                detail::compare_counts(c, scenario, *run, detail::recount_ni(*run, episode, p), left_out, totals);
            }
        }
        detail::expect_all_reached(c, totals);
    }

    [[nodiscard]] static auto behind(const float gap0, const float v_leader, const std::size_t n, const float v0)
        -> Episode
    {
        return synthetic_episode(constant_speed_leader{leader_start_for_gap(gap0), v_leader}, n, v0);
    }
};

struct test_newell_counts_recounted {
    static constexpr std::string_view name = "Newell: the replay's counts against a recount from its frames";

    // Left out: zero speed, which is not absorbing; the steps not finite, which this replay does not count; and the
    // replay's floor of the speed, which it does not apply, the model's floor of the position taking its place.
    static constexpr auto left_out = std::array<std::string_view, 3>{
        "steps at zero speed", "steps not finite", "the replay's floor of the speed"};

    static auto run(checker& c) -> void
    {
        const auto p = make_parameters<newell_params, float>(parameter_defaults<newell_params>);
        const auto at_10 = cut_in_leader{.x0 = leader_start_for_gap(12.0f), .v = 10.0f, .t_cut = 5.0f, .drop = 10.5f};
        const auto mixed = oscillating_leader{.x0 = leader_start_for_gap(40.0f), .v_mean = 25.0f, .amplitude = 10.0f,
                                              .omega = 0.3f};
        using scenario = std::tuple<std::string_view, Episode>;
        const auto scenarios = std::array{
            scenario{"a stopped vehicle cuts in overlapping",
                     synthetic_episode(cut_in_leader{.x0 = 7.0f, .v = 0.0f, .t_cut = 2.0f, .drop = 4.0f}, 101, 0.0f)},
            scenario{"behind a leader faster than V",
                     episode_with_record(constant_speed_leader{leader_start_for_gap(40.0f), 35.0f}, 301, 0.0f, 30.0f)},
            scenario{"a vehicle cuts in at 10 m/s", episode_with_record(at_10, 301, 0.0f, 10.0f)},
            scenario{"behind a leader from 15 to 35 m/s", episode_with_record(mixed, 601, 0.0f, 25.0f)},
        };
        auto totals = std::map<std::string, std::size_t>{};
        for (const auto& [scenario_name, episode] : scenarios) {
            const auto run = replay_position_setting<newell>(episode, p);
            if (c.expect(run.has_value(), std::format("{}: the replay runs", scenario_name))) {
                detail::compare_counts(c, scenario_name, run->counted, detail::recount_newell(*run, episode, p),
                                       left_out, totals);
            }
        }
        detail::expect_all_reached(c, totals);
    }
};

} // namespace car_following::testing
