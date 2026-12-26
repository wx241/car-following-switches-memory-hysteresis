// The traced replay: the scalar replay of SUMO's Wiedemann 99 at k steps per frame, which records at every sub-step the
// stored acceleration before the step, the output after the bounds, the regime and whether the speed floor binds.
//
// Each traced replay is checked against the library's scalar replay: the objective and the speed at every frame must
// agree bit for bit, and a disagreement stops the run. With a restore it is the restored replay, which sets the stored
// acceleration, after one sub-step has run, to a given value; nothing else runs that replay, so it has no reference.
#pragma once

#include "scan.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/model.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_ar_simd.hpp"
#include "car_following/replay_substep_simd.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mechanism_test {

// ---------------------------------------------------------------------------------------------------------------------
// The failures that stop the run
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr int exit_worker_failed = 5;
inline constexpr int exit_replay_disagrees = 7;

struct failure {
    int code;
    std::string message;
};

template <class T>
using checked = std::expected<T, failure>;

// Equal bit patterns.
[[nodiscard]] inline auto same_float(const float a, const float b) noexcept -> bool
{
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

// ---------------------------------------------------------------------------------------------------------------------
// The record of one replay
// ---------------------------------------------------------------------------------------------------------------------

// One sub-step. The stored acceleration is the state's before the step, which the regime of following reads. The
// output is the acceleration the kernel returns after its bounds, which the step stores.
struct step {
    float a_prev;
    float output;
    cf::w99_regime regime;
    bool floor;
};

struct trace {
    std::vector<step> steps;
    float objective{};
};

// The inputs of one replay: the episode, the parameter point and the step count.
struct replay_inputs {
    const cf::Episode& ep;
    const point& p;
    std::size_t k;
};

// The change of the restored replay: after sub-step after_step has run, the stored acceleration is set to value.
struct restore {
    std::size_t after_step;
    float value;
};

// Whether the speed floor binds at a sub-step: the kernel's bound a = max(a, -speed / h), read by comparing the output
// with -speed / h, or the replay's clamp v = max(0, v + a h). A step at which a regime's own value equals the floor,
// and a step at zero speed with an output of zero, count as binding too.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto floor_binds(const float speed, const float a, const float h) noexcept -> bool
{
    return C::eq(a, -speed / h) || C::lt(speed + a * h, 0.0f);
}

// ---------------------------------------------------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------------------------------------------------

// What the loop carries from one sub-step to the next.
struct loop_state {
    cf::position x;
    float v;
    sumo::state state;
};

// What stays fixed through one replay.
struct replay_context {
    const replay_inputs& in;
    sumo::params<float> params;
    float h;
    std::optional<restore> change;
};

[[nodiscard]] inline auto step_disagreement(const replay_inputs& in, const float read, const float stepped,
                                            const float stored, const std::size_t index) -> failure
{
    return {exit_replay_disagrees,
            std::format("the regime's call returned {}, step returned {} and stored {}: episode {}, k {}, cc4 {}, "
                        "sub-step {}",
                        read, stepped, stored, in.ep.header.episode_id, in.k, in.p[cc4_index], index)};
}

// One frame: the k sub-steps of the library's scalar replay, in the same order and on the same values. Before each
// step the regime is read by the kernel's own classify_and_accelerate, which does not change the state, and the
// acceleration it returns must equal the step's, bit for bit; after the step the stored acceleration must equal the
// output. The caller reserves the trace, so this loop does not allocate.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_frame(const replay_context& ctx, const std::size_t frame, loop_state& ls, trace& out)
    -> checked<void>
{
    const auto& ep = ctx.in.ep;
    const auto& f0 = ep.frames[frame];
    const auto& f1 = ep.frames[frame + 1];
    const auto k = ctx.in.k;
    const auto L = ep.header.L_leader;
    const auto a_leader = cf::observed_leader_accel(ep, frame);
    for (std::size_t j = 0; j < k; ++j) {
        // In place: the follower, the model's state and the trace, the inner loop of every traced replay.
        const auto x_l = cf::leader_position_within_frame<C>(f0.x_leader, f1.x_leader, j, k);
        const auto v_l = cf::leader_within_frame<C>(f0.v_leader, f1.v_leader, j, k);
        const auto gap = cf::gap_between(x_l, ls.x, L);
        const auto dv = ls.v - v_l;
        const auto index = out.steps.size();
        const auto a_prev = ls.state.a_prev;
        const auto reading =
            sumo::classify_and_accelerate<C>(gap, dv, ls.v, v_l, a_leader, a_prev, ctx.params, run_settings, ctx.h);
        const auto a = sumo::step<C>(gap, dv, ls.v, v_l, a_leader, ls.state, ctx.params, run_settings, ctx.h);
        if (!same_float(a, reading.acceleration) || !same_float(ls.state.a_prev, a)) {
            return std::unexpected(step_disagreement(ctx.in, reading.acceleration, a, ls.state.a_prev, index));
        }
        out.steps.push_back(step{a_prev, a, reading.regime, floor_binds<C>(ls.v, a, ctx.h)});
        if (ctx.change && ctx.change->after_step == index) {
            ls.state.a_prev = ctx.change->value;
        }
        ls.x = cf::advance_position(ls.x, ls.v, ctx.h);
        ls.v = std::max(0.0f, ls.v + a * ctx.h);
    }
    return {};
}

// One replay with the speed at every frame, scored as the library scores it.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto traced_loop(const replay_inputs& in, const std::optional<restore> change, trace& out,
                               std::vector<float>& speeds) -> checked<void>
{
    const auto& ep = in.ep;
    const auto n = static_cast<std::size_t>(ep.header.n_frames);
    const auto ctx = replay_context{in, cf::make_parameters<sumo::params, float>(in.p),
                                    cf::frame_interval(ep) / static_cast<float>(in.k), change};
    const auto phi = cf::ar_phi_from_z<ar_order>(point_span(in.p).subspan<model_param_count, ar_order>());
    auto ls = loop_state{cf::to_position(ep.frames[0].x_follower), ep.frames[0].v_follower,
                         sumo::initial_state(cf::observed_initial_accel(ep))};
    auto acc = cf::empty_ar_accumulator<float, ar_order>();
    speeds.assign(n, 0.0f);
    speeds[0] = ls.v;
    out.steps.clear();
    out.steps.reserve((n - 1) * in.k);
    for (std::size_t frame = 0; frame + 1 < n; ++frame) {
        // In place: the follower, the speeds and the likelihood's running state, the outer loop of the replay.
        const auto done = run_frame<C>(ctx, frame, ls, out);
        if (!done) {
            return done;
        }
        speeds[frame + 1] = ls.v;
        cf::ar_score<C>(acc, phi, ls.v - ep.frames[frame + 1].v_follower, frame + 1, run_settings.ar_residual_stride);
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
    return std::format("speed at frame {} is {} here and {} from the library's replay", at.in1 - my_speeds.begin(),
                       *at.in1, *at.in2);
}

// Scratch space of one worker, reused from replay to replay.
struct scratch {
    std::vector<float> speeds;
};

// One traced replay, checked against the library's scalar replay with the speeds.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto traced_replay(const replay_inputs& in, trace& out, scratch& work) -> checked<void>
{
    const auto done = traced_loop<C>(in, std::nullopt, out, work.speeds);
    if (!done) {
        return done;
    }
    const auto theirs =
        cf::replay_episode_ar_substep_scalar_speeds<sumo, ar_order, C>(in.ep, point_span(in.p), in.k, run_settings);
    if (const auto why = replay_difference(out.objective, work.speeds, theirs.objective, theirs.speeds)) {
        return std::unexpected(failure{exit_replay_disagrees,
                                       std::format("the traced replay disagrees with the library's replay: episode {}, "
                                                   "k {}, cc4 {}: {}",
                                                   in.ep.header.episode_id, in.k, in.p[cc4_index], *why)});
    }
    return {};
}

// The restored replay. The self-test checks that a restore which sets the stored acceleration to the value it already
// has reproduces the checked replay bit for bit.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto restored_replay(const replay_inputs& in, const restore change, trace& out, scratch& work)
    -> checked<void>
{
    return traced_loop<C>(in, change, out, work.speeds);
}

} // namespace mechanism_test
