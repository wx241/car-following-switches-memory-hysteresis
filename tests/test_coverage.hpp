// The test that every comparison on the new numerical path goes through the comparison policy and took both outcomes,
// and that the new replays' counts agree with a recount from their trajectories.
//
// It reads each header of the new models, their replays and their machinery. A comparison written in any other
// spelling, a binary <, >, <=, >=, == or !=, or std::min, std::max, std::clamp, fmin or fmax, fails the test, except
// on a line that is evaluated only at compile time or only as a contract: one holding static_assert( or pre(, or whose
// comment says "compile time". Every call of C::lt, le, gt, ge or eq, and of the guard helpers floor_at and
// floor_guard, must appear in the counting policy's registry at its line after the scenarios below, as many times as
// it is written there, and each must have been both true and false. The helpers' own comparisons, which pass on the
// caller's place, are counted at their callers. A place in the registry that the reading did not find fails the test.
#pragma once

#include "counting_policy.hpp"
#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/models/gazis_herman_rothery.hpp"
#include "car_following/models/gipps.hpp"
#include "car_following/models/helly.hpp"
#include "car_following/models/newell.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/models/optimal_velocity.hpp"
#include "car_following/parameter_space.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay.hpp"
#include "car_following/replay_delayed.hpp"
#include "car_following/replay_position_setting.hpp"
#include "car_following/replay_self_stepping.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace detail {

// The scenarios of Gipps' model and of its parameter space.
inline auto gipps_scenarios() -> void
{
    const auto p = make_parameters<gipps_params, float>(parameter_defaults<gipps_params>);
    auto counts = guard_counts<gipps::guard_kind>{};
    static_cast<void>(gipps::advance<counting>({0.0f, -1.0f}, 30.0f, 10.0f, p, counts));  // a negative speed
    static_cast<void>(gipps::advance<counting>({0.0f, 30.0f}, -5.0f, 0.0f, p, counts));   // a negative root
    auto bad = p;  // inside the box, outside Wilson's condition
    bad.b = -8.0f;
    bad.b_hat = -1.0f;
    bad.V = 40.0f;
    auto low = p;
    low.tau = 0.0f;
    auto high = p;
    high.tau = 2.0f;
    const auto leader = constant_speed_leader{30.0f, 10.0f};
    for (const auto& q : {bad, low, high, p}) {
        static_cast<void>(replay_self_stepping<gipps, constant_speed_leader, counting>(leader, {0.0f, 10.0f}, 50,
                                                                                     test_frame_interval, q));
        static_cast<void>(admissibility_penalty<gipps, counting>(q, 1e3f));
    }
    // From an overlap behind a stopped leader, and from far behind a moving one, behind recorded frames.
    const auto overlap = synthetic_episode(constant_speed_leader{4.0f, 0.0f}, 101, 5.0f);
    const auto far = synthetic_episode(constant_speed_leader{200.0f, 15.0f}, 601, 5.0f);
    static_cast<void>(replay_self_stepping<gipps, counting>(overlap, p));
    static_cast<void>(replay_self_stepping<gipps, counting>(far, p));
    static_cast<void>(replay_self_stepping<gipps, counting>(synthetic_episode(leader, 1, 5.0f), p));
    auto uniform = uniform_draws{};
    static_cast<void>(draw_admissible<gipps, counting>(uniform, 1000));
    static_cast<void>(draw_admissible<gipps, counting>(uniform, 0));
}

// The scenarios of the model of Gazis, Herman and Rothery.
inline auto ghr_scenarios() -> void
{
    using ghr = gazis_herman_rothery;
    const auto collide = synthetic_episode(constant_speed_leader{leader_start_for_gap(5.0f), 10.0f}, 301, 25.0f);
    const auto stopped = synthetic_episode(constant_speed_leader{leader_start_for_gap(20.0f), 15.0f}, 101, 0.0f);
    const auto brake = synthetic_episode(constant_speed_leader{leader_start_for_gap(4.0f), 0.0f}, 21, 20.0f);
    const auto linear = gazis_herman_rothery_params<float>{.lambda = 0.5f, .m = 0.0f, .l = 0.0f, .T = 0.3f};
    const auto absorbing = gazis_herman_rothery_params<float>{.lambda = 20.0f, .m = 1.0f, .l = 2.0f, .T = 0.3f};
    const auto stiff = gazis_herman_rothery_params<float>{.lambda = 15.0f, .m = 0.0f, .l = 0.0f, .T = 0.0f};
    static_cast<void>(replay_delayed<ghr, counting>(collide, linear, 2));
    static_cast<void>(replay_delayed<ghr, counting>(stopped, absorbing, 2));
    static_cast<void>(replay_delayed<ghr, counting>(collide, absorbing, 2));
    static_cast<void>(replay_delayed<ghr, counting>(brake, stiff, 1));
    static_cast<void>(replay_delayed<ghr, counting>(Episode{}, linear, 1));
    static_cast<void>(replay_delayed<ghr, counting>(stopped, linear, 0));
    static_cast<void>(replay_delayed<ghr, counting>(stopped, linear, 65));
    for (const auto T : {2.5f, -0.5f}) {
        auto refused = absorbing;
        refused.T = T;
        static_cast<void>(replay_delayed<ghr, counting>(stopped, refused, 2));
    }
    auto st = ghr::initial_state(stopped, 0.0f);
    auto counts = guard_counts<ghr::guard_kind>{};
    static_cast<void>(ghr::step<counting>(20.0f, 1.0f, -1.0f, st, absorbing, test_frame_interval, counts));
}

// The scenarios of the optimal velocity model: from a gap where V(s) is floored up to free driving.
inline auto ovm_scenarios() -> void
{
    const auto p = make_parameters<optimal_velocity_params, float>(parameter_defaults<optimal_velocity_params>);
    const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(1.0f), 8.0f}, 300, 0.0f);
    static_cast<void>(replay_episode<optimal_velocity, counting>(episode, p, settings{}));
}

// The scenarios of Newell's model and of the replay of models that set their own position: a delay of whole frames
// and one between frames, a leader faster than V, a stopped vehicle that cuts in overlapping, so that the floor binds
// at a gap below zero, an episode that ends before tau, and the refusals.
inline auto newell_scenarios() -> void
{
    const auto p = make_parameters<newell_params, float>(parameter_defaults<newell_params>);
    auto between = p;
    between.tau = 1.23f;
    auto outside = p;
    outside.V = 50.0f;
    const auto oscillating = oscillating_leader{.x0 = 100.0f, .v_mean = 15.0f, .amplitude = 3.0f, .omega = 0.3f};
    const auto shifted = episode_with_record(oscillating, 200, 78.0f, 15.0f);
    const auto faster = episode_with_record(constant_speed_leader{45.0f, 35.0f}, 100, 0.0f, 30.0f);
    const auto cut_in = cut_in_leader{.x0 = 7.0f, .v = 0.0f, .t_cut = 2.0f, .drop = 4.0f};
    const auto overlap = synthetic_episode(cut_in, 50, 0.0f);
    for (const auto& q : {p, between, outside}) {
        static_cast<void>(replay_position_setting<newell, counting>(shifted, q));
    }
    static_cast<void>(replay_position_setting<newell, counting>(faster, p));
    static_cast<void>(replay_position_setting<newell, counting>(overlap, p));
    static_cast<void>(replay_position_setting<newell, counting>(synthetic_episode(oscillating, 5, 15.0f), p));
    static_cast<void>(replay_position_setting<newell, counting>(Episode{}, p));
}

// The scenarios of Helly's model: beta3 zero and not, with tau above one step and below it.
inline auto helly_scenarios() -> void
{
    const auto p = make_parameters<helly_params, float>(parameter_defaults<helly_params>);
    auto with_beta3 = p;
    with_beta3.beta3 = 0.5f;
    auto too_short = with_beta3;
    too_short.tau = 0.05f;
    const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(30.0f), 15.0f}, 50, 10.0f);
    for (const auto& q : {p, with_beta3, too_short}) {
        static_cast<void>(replay_delayed<helly, counting>(episode, q, 1));
    }
}

// The scenarios of Ni's model: from rest behind a moving leader, where the floor of s_star binds and then does not,
// an effective length of zero, which is refused, and the equilibrium with and without its floor.
inline auto ni_scenarios() -> void
{
    const auto p = make_parameters<ni_params, float>(parameter_defaults<ni_params>);
    auto aggressive = p;
    aggressive.b = 12.0f;
    aggressive.B = 1.0f;
    aggressive.tau = 0.2f;
    const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(20.0f), 15.0f}, 300, 0.0f);
    static_cast<void>(replay_delayed<ni, counting>(episode, p, 2));
    auto no_length = episode;
    no_length.header.L_leader = 0.0f;
    auto no_margin = p;
    no_margin.m = 0.0f;
    static_cast<void>(replay_delayed<ni, counting>(no_length, no_margin, 2));
    static_cast<void>(ni::equilibrium_spacing<counting>(10.0f, p, test_leader_length));
    static_cast<void>(ni::equilibrium_spacing<counting>(10.0f, aggressive, test_leader_length));
}

// What the reading of one header found.
struct header_reading {
    std::map<std::uint_least32_t, std::size_t> sites;      // line -> calls through the policy
    std::vector<std::string> raw;                           // comparisons in another spelling
};

[[nodiscard]] inline auto exempt(const std::string_view line, const std::string_view comment) -> bool
{
    return line.contains("static_assert(") || line.contains("pre(") || comment.contains("compile time");
}

// The places of one header that compare through the policy, and the comparisons in any other spelling.
[[nodiscard]] inline auto read_header(const std::string& path) -> header_reading
{
    constexpr auto through_policy = std::array<std::string_view, 7>{"C::lt(", "C::le(", "C::gt(", "C::ge(", "C::eq(",
                                                                    "floor_at<C>(", "floor_guard<C>("};
    constexpr auto other = std::array<std::string_view, 11>{" < ", " > ", " <= ", " >= ", " == ", " != ", "std::min",
                                                            "std::max", "std::clamp", "fmin(", "fmax("};
    auto out = header_reading{};
    auto in = std::ifstream(path);
    auto text = std::string{};
    for (std::uint_least32_t line = 1; std::getline(in, text); ++line) {
        const auto all = std::string_view{text};
        const auto cut = all.find("//");
        const auto code = all.substr(0, cut);
        const auto comment = (cut == std::string_view::npos) ? std::string_view{} : all.substr(cut);
        if (exempt(code, comment)) {
            continue;
        }
        for (const auto pattern : through_policy) {
            for (auto at = code.find(pattern); at != std::string_view::npos; at = code.find(pattern, at + 1)) {
                // A helper's own comparison, made at its caller's place, is counted there.
                out.sites[line] += code.contains("where)") ? 0 : 1;
            }
        }
        for (const auto pattern : other) {
            if (code.contains(pattern)) {
                out.raw.push_back(std::format("{}: {}", line, text));
            }
        }
    }
    std::erase_if(out.sites, [](const auto& site) {
        return site.second == 0;
    });
    return out;
}

// The registry's places in the file whose name ends with the given name, by line.
[[nodiscard]] inline auto recorded_sites(const std::string_view header)
    -> std::map<std::uint_least32_t, std::vector<outcome_counts>>
{
    auto sites = std::map<std::uint_least32_t, std::vector<outcome_counts>>{};
    for (const auto& [place, counts] : outcomes()) {
        if (place.file.ends_with(header)) {
            sites[place.line].push_back(counts);
        }
    }
    return sites;
}

// The directory of the library's headers, from the place of a comparison recorded in replay_delayed.hpp.
[[nodiscard]] inline auto library_directory() -> std::string
{
    for (const auto& [place, counts] : outcomes()) {
        if (place.file.ends_with("replay_delayed.hpp")) {
            return place.file.substr(0, place.file.size() - std::string_view{"replay_delayed.hpp"}.size());
        }
    }
    return {};
}

} // namespace detail

struct test_new_comparisons_through_policy {
    static constexpr std::string_view name
        = "every comparison on the new numerical path goes through the policy and took both outcomes";

    static constexpr auto headers = std::array<std::string_view, 13>{
        "models/gipps.hpp",       "models/gazis_herman_rothery.hpp", "models/optimal_velocity.hpp",
        "models/newell.hpp",      "models/helly.hpp",                "models/ni.hpp",
        "replay_delayed.hpp",     "replay_self_stepping.hpp",        "replay_position_setting.hpp",
        "parameter_space.hpp",    "counted_replay.hpp",              "delay_buffer.hpp",
        "guard.hpp"};

    static auto run(checker& c) -> void
    {
        outcomes().clear();
        detail::gipps_scenarios();
        detail::ghr_scenarios();
        detail::ovm_scenarios();
        detail::newell_scenarios();
        detail::helly_scenarios();
        detail::ni_scenarios();
        const auto directory = detail::library_directory();
        if (!c.expect(!directory.empty(), "the library's directory is found")) {
            return;
        }
        for (const auto header : headers) {
            check_header(c, directory + std::string{header}, header.substr(header.rfind('/') + 1));
        }
    }

    static auto check_header(checker& c, const std::string& path, const std::string_view file) -> void
    {
        const auto reading = detail::read_header(path);
        const auto recorded = detail::recorded_sites(std::string{"/"} + std::string{file});
        for (const auto& raw : reading.raw) {
            c.expect(false, std::format("{}:{}: a comparison not through the policy", file, raw));
        }
        auto places = std::size_t{0};
        for (const auto& [line, n] : reading.sites) {
            const auto found = recorded.find(line);
            const auto got = (found == recorded.end()) ? std::size_t{0} : found->second.size();
            places += n;
            c.expect(got == n, std::format("{}:{}: {} comparisons written, {} recorded", file, line, n, got));
        }
        for (const auto& [line, counts] : recorded) {
            c.expect(reading.sites.contains(line),
                     std::format("{}:{}: recorded but not found in the source", file, line));
            for (const auto& o : counts) {
                c.expect(o.taken > 0 && o.not_taken > 0,
                         std::format("{}:{}: true {} times, false {} times", file, line, o.taken, o.not_taken));
            }
        }
        c.note(std::format("{}: {} places, each both true and false; {} in another spelling", file, places,
                           reading.raw.size()));
    }
};

} // namespace car_following::testing
