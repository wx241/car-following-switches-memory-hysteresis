// The check of the build: the loop's float instance against the library's sub-stepped scalar replay, bit for bit.
//
// For six kernel paths (the intelligent driver model, SUMO's formulation with and without its memory, Chaudhari's
// equations with their held value and with their authors' rule, and the formulation with the sign only), the loop is
// run in single precision behind the recorded leader, from the recorded follower's first state with no clamp of a
// negative first speed, seeded with the follower's first observed acceleration as the library's replay is, at each k
// of the first part. Its speed at every frame must equal the library's as a bit pattern, a value that is not a number
// on both sides counting as a match. The library's replay is passed the parameters followed by zeros for the two
// autoregressive values, on which the speeds do not depend. The loop also reports the steps a formulation of
// Wiedemann 99 took in its emergency regime, which the library's replay does not return.
//
// A run of the loop stops at a collision, at the step whose end has a gap at or below zero, and its later frames hold
// no speed. The library's replay does not stop there. A run that collided is therefore compared over the frames it
// recorded, frame 0 and each frame whose last step it took, and its row says that it collided. A run that did not
// collide is compared over every frame, so that a frame it did not record is a difference.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "leaders.hpp"
#include "loop.hpp"
#include "models.hpp"
#include "part1.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/models/idm.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_substep_simd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace rate_test {

inline constexpr std::size_t check_ar_order = 2;
inline constexpr std::size_t check_slots = 4;

// One kernel path: the library's model, and the arm that runs the same kernel in the loop.
template <class Model, arm Arm>
struct check_path {
    using model = Model;
    using arm_type = Arm;
};

using check_paths = std::tuple<check_path<cf::idm, idm_arm>, check_path<cf::w99_sumo, w99_arm<sumo_spec>>,
                               check_path<cf::w99_sumo, w99_arm<sumo_memoryless_spec>>,
                               check_path<w99_chaudhari_held, w99_arm<chaudhari_spec>>,
                               check_path<w99_chaudhari_rule, w99_arm<chaudhari_rule_spec>>,
                               check_path<w99_sumo_sign_only, w99_arm<sumo_sign_spec>>>;

// The settings the library's replay is given for an arm.
template <arm A>
[[nodiscard]] constexpr auto settings_of() noexcept -> cf::settings
{
    if constexpr (requires { A::kernel_settings; }) {
        return A::kernel_settings;
    } else {
        return cf::settings{};
    }
}

[[nodiscard]] inline auto same_bits(const float a, const float b) noexcept -> bool
{
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b) || (std::isnan(a) && std::isnan(b));
}

struct check_row {
    std::int32_t episode;
    std::string_view path;
    std::size_t slot;
    std::size_t k;
    std::size_t frames;
    std::size_t mismatches;
    std::optional<std::size_t> first_mismatch;
    std::size_t emergency_steps;
    bool collided;
    std::size_t compared;  // the frames compared
};

// The frames a run recorded: frame 0 and each frame whose last step it took. A run that collided took its colliding
// step and no other after it.
[[nodiscard]] constexpr auto recorded_frames(const run_counts& counts, const std::size_t k,
                                             const std::size_t frames) noexcept -> std::size_t
{
    return counts.collided ? std::min(frames, counts.steps / k + 1) : frames;
}

// The loop's float instance: the follower's speed at every frame, and the run's counts.
template <arm A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto float_instance_speeds(const typename A::template params<float>& p, const cf::Episode& ep,
                                         const std::size_t k) -> std::pair<std::vector<float>, run_counts>
{
    const auto& f0 = ep.frames[0];
    const auto m = memory_start{memory_start::kind::value, cf::observed_initial_accel(ep)};
    auto run = follower_run<A, float, C>{p, m, recorded_leader<float, C>(ep, k), k, ep.header.L_leader,
                                        start_at<float>{f0.x_follower, f0.v_follower}};
    auto speeds = std::vector<float>(ep.frames.size(), std::numeric_limits<float>::quiet_NaN());
    speeds[0] = f0.v_follower;
    run.advance((ep.frames.size() - 1) * k, [&](const trajectory_sample<float>& s) {
        if (s.step % k == 0) {
            speeds[s.step / k] = s.v;
        }
    });
    return {speeds, run.counts()};
}

// The library's replay at the same point and step.
template <class Model>
[[nodiscard]] auto library_speeds(const typename Model::template params<float>& p, const cf::Episode& ep,
                                  const std::size_t k, const cf::settings& s) -> std::vector<float>
{
    constexpr auto d = cf::parameter_count<Model::template params>;
    auto values = std::array<float, d + check_ar_order>{};
    constexpr auto members = std::define_static_array(cf::detail::members_of(^^typename Model::template params<float>));
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0}, d))) {
        values[i] = p.[:members[i]:];
    }
    return cf::replay_episode_ar_substep_scalar_speeds<Model, check_ar_order>(
               ep, std::span<const float, d + check_ar_order>{values}, k, s)
        .speeds;
}

template <class Path>
[[nodiscard]] auto check_one(const typename Path::arm_type::template params<float>& p, const cf::Episode& ep,
                             const std::size_t slot, const std::size_t k) -> check_row
{
    using A = typename Path::arm_type;
    const auto [loop, counts] = float_instance_speeds<A>(p, ep, k);
    const auto library = library_speeds<typename Path::model>(p, ep, k, settings_of<A>());
    const auto compared = recorded_frames(counts, k, loop.size());
    auto row = check_row{ep.header.episode_id, A::name, slot, k, ep.frames.size(), 0, std::nullopt,
                         counts.emergency_steps, counts.collided, compared};
    for (std::size_t f = 0; f < compared; ++f) {
        if (f >= library.size() || !same_bits(loop[f], library[f])) {
            ++row.mismatches;
            row.first_mismatch = row.first_mismatch.value_or(f);
        }
    }
    return row;
}

// Every path at every slot and step for one episode, the parameters of each path taken by a callable from its arm.
template <class Parameters>
[[nodiscard]] auto check_episode(const cf::Episode& ep, const Parameters& parameters_of,
                                 const std::size_t slots = check_slots) -> std::vector<check_row>
{
    auto rows = std::vector<check_row>{};
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0},
                                                                               std::tuple_size_v<check_paths>))) {
        using Path = std::tuple_element_t<i, check_paths>;
        for (std::size_t slot = 0; slot < slots; ++slot) {
            for (const auto k : part1_steps) {
                rows.push_back(check_one<Path>(parameters_of(std::type_identity<typename Path::arm_type>{}, slot), ep,
                                               slot, k));
            }
        }
    }
    return rows;
}

} // namespace rate_test
