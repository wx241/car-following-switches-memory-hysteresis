// The replay loop of the transversality test. It records the regime, the speed difference and the flip value at every
// sub-step, and checks itself on every call against the library's scalar replay, objective and speed at every frame
// bit for bit, and each regime's acceleration against the step's.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "flip.hpp"
#include "grid.hpp"
#include "stats.hpp"

#include "car_following/compare.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/replay_ar_simd.hpp"
#include "car_following/replay_substep_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace second_test {

// Exit codes of the program for the failures of a worker: a worker that stopped, a replay that disagrees with the
// library's or a regime's acceleration that disagrees with the step's, and a side that disagrees with its flip value.
inline constexpr int exit_worker_failed = 5;
inline constexpr int exit_replay_disagrees = 7;
inline constexpr int exit_side_disagrees = 8;

struct Failure {
    int code;
    std::string message;
};

template <class T>
using Checked = std::expected<T, Failure>;

[[nodiscard]] constexpr auto same_float(const float a, const float b) noexcept -> bool
{
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

// Counts taken while the replay runs.
struct StepCounts {
    std::size_t floor_binds{};             // Chaudhari's floor on speed equals the result
    std::size_t floor_binds_zero_speed{};  // the same at zero speed, where the floor is zero
    std::size_t clamp_binds{};             // the replay's clamp at zero speed changes the speed
    std::size_t unreadable{};              // the one-threshold model's side could not be read
};

struct Trace {
    std::vector<SubStep> steps;
    float objective{};
    StepCounts counts;
};

// The inputs of one replay: the episode, the parameter point, the step count, the set, its box and the settings. The
// scanned value is point[set.param_index].
template <arm_policy A>
struct ReplayInputs {
    const Episode& ep;
    const point_of<A>& point;
    std::size_t k;
    const SetSpec& set;
    Axis box;
    const cf::settings& s;
};

template <arm_policy A>
[[nodiscard]] auto side_message(const ReplayInputs<A>& r, const std::size_t index, const bool holds, const Flip& flip)
    -> std::string
{
    return std::format("the side disagrees with the flip value: episode {}, {} {} along {}, k {}, value {}, sub-step "
                       "{}, holds {}, flip value {}, at the ends {} and {}",
                       r.ep.header.episode_id, A::model_name, version_name(r.set.ver), r.set.param_name, r.k,
                       r.point[r.set.param_index], index, holds,
                       flip.value.value_or(std::numeric_limits<float>::quiet_NaN()), flip.at_lo, flip.at_hi);
}

// The flip value, the side and, where the set asks, the binding part at one sub-step. The side at the scanned value
// must agree with the side the flip value gives, and a disagreement stops the run.
template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto probe_step(const ReplayInputs<A>& r, const HeldStep<A>& held, const Reading& reading,
                              const std::size_t index) -> Checked<SubStep>
{
    const auto x = r.point[r.set.param_index];
    const auto flip = flip_at<A, C>(held, r.point, r.set, r.box);
    const auto holds = reading.regime == r.set.selected;
    if (holds != side_from_flip<C>(flip, x)) {
        return std::unexpected(Failure{exit_side_disagrees, side_message(r, index, holds, flip)});
    }
    const auto part = (r.set.reads_part && flip.value) ? binding_part<A, C>(held, r.point, r.set, r.box, *flip.value)
                                                       : Part::none;
    const auto side = flip.value ? static_cast<std::int8_t>(holds ? 1 : 0) : no_side;
    return SubStep{held.in.dv, flip.value.value_or(std::numeric_limits<float>::quiet_NaN()), reading.regime, side,
                   part};
}

// The counts at one sub-step: Chaudhari's floor, read by comparing the returned acceleration with minus the speed
// divided by 0.1 s, and the replay's clamp.
template <arm_policy A, cf::comparison_policy C = cf::plain>
auto count_step(StepCounts& c, const StepInputs& in, const Reading& reading, const float a, const float h) noexcept
    -> void
{
    if constexpr (A::counts_floor) {
        if (C::eq(a, -in.speed / cf::w99_chaudhari::own_step)) {
            ++c.floor_binds;
            if (C::eq(in.speed, 0.0f)) {
                ++c.floor_binds_zero_speed;
            }
        }
    }
    if (C::lt(in.speed + a * h, 0.0f)) {
        ++c.clamp_binds;
    }
    if constexpr (std::is_same_v<A, idm_step_arm>) {
        if (reading.regime == idm_unreadable) {
            ++c.unreadable;
        }
    }
}

// What the loop carries from one sub-step to the next.
template <arm_policy A>
struct LoopState {
    cf::position x;
    float v;
    typename A::state st;
};

template <arm_policy A>
[[nodiscard]] auto step_message(const ReplayInputs<A>& r, const float read_a, const float step_a,
                                const std::size_t index) -> std::string
{
    return std::format("the regime's call returned {} and step returned {}: episode {}, {} {} along {}, k {}, "
                       "sub-step {}",
                       read_a, step_a, r.ep.header.episode_id, A::model_name, version_name(r.set.ver),
                       r.set.param_name, r.k, index);
}

// One sub-step of the loop: the reading, the probe and the check of the acceleration before the step, then the
// forward Euler step.
template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_substep(const ReplayInputs<A>& r, const StepInputs& in, const float h, LoopState<A>& ls,
                               Trace& out) -> Checked<void>
{
    const auto p = model_params<A>(r.point);
    const auto reading = A::template read<C>(in, ls.st, p, r.s, h);
    const auto index = out.steps.size();
    const auto probed = probe_step<A, C>(r, HeldStep<A>{in, ls.st, r.s, h}, reading, index);
    if (!probed) {
        return std::unexpected(probed.error());
    }
    const auto a = A::template step<C>(in, ls.st, p, r.s, h);
    if (!same_float(a, reading.acceleration)) {
        return std::unexpected(Failure{exit_replay_disagrees, step_message(r, reading.acceleration, a, index)});
    }
    count_step<A, C>(out.counts, in, reading, a, h);
    out.steps.push_back(*probed);
    ls.x = cf::advance_position(ls.x, ls.v, h);
    ls.v = std::max(0.0f, ls.v + a * h);
    return {};
}

// One frame of the loop: k sub-steps in the order and on the values of the library's scalar replay. The trace's
// vector is reserved by the caller, so this hot loop does not allocate.
template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_frame(const ReplayInputs<A>& r, const std::size_t frame, LoopState<A>& ls, Trace& out)
    -> Checked<void>
{
    const auto& f0 = r.ep.frames[frame];
    const auto& f1 = r.ep.frames[frame + 1];
    const auto h = cf::frame_interval(r.ep) / static_cast<float>(r.k);
    const auto L = r.ep.header.L_leader;
    const auto a_leader = cf::observed_leader_accel(r.ep, frame);
    for (std::size_t j = 0; j < r.k; ++j) {
        // In place: the follower, the model's state and the trace, the inner loop of the test.
        const auto x_l = cf::leader_position_within_frame<C>(f0.x_leader, f1.x_leader, j, r.k);
        const auto v_l = cf::leader_within_frame<C>(f0.v_leader, f1.v_leader, j, r.k);
        const auto in = StepInputs{cf::gap_between(x_l, ls.x, L), ls.v - v_l, ls.v, v_l, a_leader};
        if (const auto done = run_substep<A, C>(r, in, h, ls, out); !done) {
            return done;
        }
    }
    return {};
}

// The loop of one replay, with the speed at every frame and the objective scored as the library scores it.
template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto traced_loop(const ReplayInputs<A>& r, Trace& out, std::vector<float>& speeds) -> Checked<void>
{
    const auto n = static_cast<std::size_t>(r.ep.header.n_frames);
    auto ls = LoopState<A>{cf::to_position(r.ep.frames[0].x_follower), r.ep.frames[0].v_follower, A::initial(r.ep)};
    const auto phi = cf::ar_phi_from_z<ar_order>(std::span<const float, point_size<A>>{r.point}.template last<ar_order>());
    auto acc = cf::empty_ar_accumulator<float, ar_order>();
    speeds.assign(n, 0.0f);
    speeds[0] = ls.v;
    out.steps.clear();
    out.steps.reserve((n - 1) * r.k);
    out.counts = {};
    for (std::size_t frame = 0; frame + 1 < n; ++frame) {
        // In place: the loop's state, the speeds and the likelihood's running state.
        if (const auto done = run_frame<A, C>(r, frame, ls, out); !done) {
            return done;
        }
        speeds[frame + 1] = ls.v;
        cf::ar_score<C>(acc, phi, ls.v - r.ep.frames[frame + 1].v_follower, frame + 1, r.s.ar_residual_stride);
    }
    out.objective = cf::ar_objective<C>(acc.sum_sq, acc.n_used);
    return {};
}

// Why two replays differ, or nothing if their objectives and their speeds at every frame agree bit for bit.
[[nodiscard]] inline auto replay_difference(const float mine, const std::span<const float> my_speeds,
                                            const float theirs, const std::span<const float> their_speeds)
    -> std::optional<std::string>
{
    if (!same_float(mine, theirs)) {
        return std::format("objective {} here and {} from the library's replay", mine, theirs);
    }
    if (my_speeds.size() != their_speeds.size()) {
        return std::format("{} speeds here and {} from the library's replay", my_speeds.size(), their_speeds.size());
    }
    const auto at = std::ranges::mismatch(my_speeds, their_speeds, same_float);
    if (at.in1 == my_speeds.end()) {
        return std::nullopt;
    }
    const auto frame = static_cast<std::size_t>(at.in1 - my_speeds.begin());
    return std::format("speed at frame {} is {} here and {} from the library's replay", frame, *at.in1, *at.in2);
}

// Scratch space of one worker, reused from replay to replay so that the hot loop does not allocate.
struct Scratch {
    std::vector<float> speeds;
};

// One replay of the loop, checked against the library's scalar replay with the speeds.
template <arm_policy A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto traced_replay(const ReplayInputs<A>& r, Trace& out, Scratch& scratch) -> Checked<void>
{
    if (const auto done = traced_loop<A, C>(r, out, scratch.speeds); !done) {
        return done;
    }
    const auto theirs = objective_with_speeds<A>(r.ep, r.point, r.k, r.s);
    if (const auto why = replay_difference(out.objective, scratch.speeds, theirs.objective, theirs.speeds)) {
        return std::unexpected(Failure{
            exit_replay_disagrees,
            std::format("the loop disagrees with the library's replay: episode {}, {} {} along {}, k {}, value {}: {}",
                        r.ep.header.episode_id, A::model_name, version_name(r.set.ver), r.set.param_name, r.k,
                        r.point[r.set.param_index], *why)});
    }
    return {};
}

} // namespace second_test
