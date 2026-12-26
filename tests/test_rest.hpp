// Tests that at rest the equilibrium spacing of Newell's, Helly's and Ni's models is interval-valued: a stopped
// follower behind a stopped leader at a spacing shorter than the model's spacing at rest stays where it is, held by a
// floor, Newell's floor of the position, and the replay's floor of the speed for Helly's and Ni's models.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/models/helly.hpp"
#include "car_following/models/newell.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_delayed.hpp"
#include "car_following/replay_position_setting.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <ranges>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace detail {

// Whether the follower stands still, at speed zero, at the gap it starts the given frame with, to the end.
[[nodiscard]] inline auto stands_from(const replay_result& frames, const std::size_t from) -> bool
{
    const auto gap = frames.s_sim[from];
    const auto x = frames.x_sim[from];
    return std::ranges::all_of(std::views::iota(from, frames.x_sim.size()), [&](const std::size_t f) {
        return frames.v_sim[f] == 0.0f && frames.x_sim[f] == x && frames.s_sim[f] == gap;
    });
}

} // namespace detail

struct test_rest_is_interval_valued {
    static constexpr std::string_view name = "Newell, Helly and Ni: every shorter gap is an equilibrium at rest";

    static auto run(checker& c) -> void
    {
        // Newell: stopped at the gap at rest, 2 m, until a stopped vehicle cuts in 1 m ahead at 3 s; from frame 40 the
        // floor holds the follower at that gap.
        const auto newell_p = make_parameters<newell_params, float>(parameter_defaults<newell_params>);
        const auto stopped = cut_in_leader{.x0 = leader_start_for_gap(2.0f), .v = 0.0f, .t_cut = 3.0f, .drop = 1.0f};
        const auto newell_run = replay_position_setting<newell>(synthetic_episode(stopped, 200, 0.0f), newell_p);
        if (c.expect(newell_run.has_value(), "Newell's replay runs")) {
            const auto& frames = newell_run->counted.frames;
            c.expect(frames.s_sim[40] == frames.s_sim.back() && std::abs(frames.s_sim.back() - 1.0f) < 1e-5f,
                     "Newell: the gap stays at 1 m, below the gap at rest");
            c.expect(detail::stands_from(frames, 40), "Newell: the follower stands from frame 40");
            c.expect(newell_run->counted.guards[newell::guard_kind::position_floor] == 200 - 40,
                     "Newell: the floor holds it at every step from frame 40");
        }
        // Helly: a spacing of 5.5 m, below beta1 = 6.096 m.
        const auto helly_p = make_parameters<helly_params, float>(parameter_defaults<helly_params>);
        const auto helly_run = replay_delayed<helly>(synthetic_episode(constant_speed_leader{5.5f, 0.0f}, 200, 0.0f),
                                                     helly_p, 2);
        if (c.expect(helly_run.has_value(), "Helly's replay runs")) {
            c.expect(detail::stands_from(helly_run->frames, 0), "Helly: the follower stands at a gap of 0.5 m");
            c.expect(helly_run->replay_guards[replay_guard::speed_floor] == 199 * 2,
                     "Helly: the speed's floor holds it at every step");
        }
        // Ni: a spacing of 6 m, below l = 7.5 m.
        const auto ni_p = make_parameters<ni_params, float>(parameter_defaults<ni_params>);
        const auto ni_episode = synthetic_episode(constant_speed_leader{6.0f, 0.0f}, 200, 0.0f);
        const auto ni_run = replay_delayed<ni>(ni_episode, ni_p, 2);
        if (c.expect(ni_run.has_value(), "Ni's replay runs")) {
            c.expect(detail::stands_from(ni_run->frames, 0), "Ni: the follower stands at a gap of 1 m");
            c.expect(ni_run->replay_guards[replay_guard::speed_floor] == 199 * 2,
                     "Ni: the speed's floor holds it at every step");
        }
    }
};

} // namespace car_following::testing
