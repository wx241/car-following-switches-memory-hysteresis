// The models, the arms, the sets of trajectories and the flip value of the transversality test.
//
// The test scans one parameter of a switching car-following model over its box, replays every episode at each value
// with k integration steps per frame, and reads at every sub-step which side of the scanned comparison the step is on
// and the value of the parameter at which that comparison flips, found by calling the kernel. The models are SUMO's
// formulation of Wiedemann 99 with and without the memory of its following regime, Chaudhari's formulation with its
// memory and with the following rule its authors propose, which stores nothing, and the intelligent driver model with
// one threshold.
#pragma once

#include "grid.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/model.hpp"
#include "car_following/models/idm.hpp"
#include "car_following/models/idm_step.hpp"
#include "car_following/models/w99.hpp"
#include "car_following/models/w99_chaudhari.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/reflect.hpp"
#include "car_following/settings.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <meta>
#include <string_view>
#include <type_traits>
#include <utility>

namespace second_test {

using cf::Episode;

// ---------------------------------------------------------------------------------------------------------------------
// The constants of parts two and three
// ---------------------------------------------------------------------------------------------------------------------

// Parts two and three take 401 values per parameter, every 20th point of the grid at one step per frame, so the
// midpoint of the box, point 4,000, is value 200.
inline constexpr std::size_t value_intervals = 400;
static_assert(base_intervals % value_intervals == 0 && value_intervals % 2 == 0);

// The length of a frame in seconds, in double, at the test's frame rate. Rates and durations divide or multiply by it.
// The replay itself steps by the float frame interval over k.
inline constexpr double frame_seconds = cf::frame_interval_at<double>(frame_rate);

// The step count at which the straddling values are run.
inline constexpr std::size_t straddle_k = 16;
static_assert(step_counts.back() == straddle_k);

// The SUMO formulation's closing test along cc4 has a speed part and a gap part. The part that binds is read by moving
// cc3 by one part in a thousand and bisecting again.
inline constexpr double cc3_move_factor = 1.001;

// A value of the intelligent driver model's acceleration at or beyond this size makes the one-threshold model's side
// unreadable. Below it a float's spacing is at most 1/16, so subtracting the drop of 3.585 always changes the value.
inline constexpr float idm_readable_limit = 1.0e6f;

// ---------------------------------------------------------------------------------------------------------------------
// Chaudhari's formulation in the sub-step replay
// ---------------------------------------------------------------------------------------------------------------------

// Chaudhari's formulation with its memory, under its own name. The kernel's floor on speed uses the frame's step of
// 0.1 s at every sub-step, so the sub-step the replay passes is dropped.
struct chaudhari_held {
    template <class V>
    using params = cf::w99_params<V>;
    using kernel = cf::w99_chaudhari;
    using state = kernel::state;
    static constexpr std::string_view name = "W99ChaudhariHeldStep";

    [[nodiscard]] static auto initial_state(const float a0) noexcept -> state
    {
        return kernel::initial_state(a0);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, const float v_leader,
                                   const float a_leader, state& st, const params<float>& p, const cf::settings& s,
                                   const float /*step_dt*/) noexcept -> float
    {
        return kernel::step<C>(gap, dv, speed, v_leader, a_leader, st, p, s, kernel::own_step);
    }
};

static_assert(cf::stateful_model<chaudhari_held>);

// Chaudhari's formulation with the following rule its authors propose: the kernel's classification with minus the
// speed difference in place of the stored acceleration. The following regime then returns +cc7 when the leader is
// faster, dv < 0, and -cc7 otherwise, before the floor; a dv of positive zero gives an argument of negative zero, which
// is at or below zero. It has the stateful interface, the one through which the replay passes the leader's speed and
// acceleration, and its state is a placeholder that nothing reads and step never writes.
struct chaudhari_paper_rule {
    template <class V>
    using params = cf::w99_params<V>;
    using kernel = cf::w99_chaudhari;
    static constexpr std::string_view name = "W99ChaudhariPaperFollowingRule";

    struct state {
        float placeholder;
    };

    [[nodiscard]] static auto initial_state(const float a0) noexcept -> state
    {
        return {a0};
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const float gap, const float dv, const float speed, const float v_leader,
                                       const float a_leader, const params<float>& p) noexcept -> kernel::regime_result
    {
        return kernel::classify_and_accelerate<C>(gap, dv, speed, v_leader, a_leader, -dv, p);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, const float v_leader,
                                   const float a_leader, state& /*st*/, const params<float>& p,
                                   const cf::settings& /*s*/, const float /*step_dt*/) noexcept -> float
    {
        return classify<C>(gap, dv, speed, v_leader, a_leader, p).acceleration;
    }
};

static_assert(cf::stateful_model<chaudhari_paper_rule>);
static_assert(chaudhari_paper_rule::name != chaudhari_held::name);

// ---------------------------------------------------------------------------------------------------------------------
// The regimes
// ---------------------------------------------------------------------------------------------------------------------

// A regime is a small code: a Wiedemann 99 regime, or for the one-threshold model its side of the surface, or
// unreadable where the intelligent driver model's own acceleration is not finite or too large.
using Regime = std::uint8_t;
inline constexpr std::size_t max_regimes = 4;

enum class idm_side : Regime { above, below, unreadable, unused };

// The names of an enumeration's values, read by reflection, in their order.
template <class E>
    requires std::is_enum_v<E>
consteval auto enumerator_names() -> std::array<std::string_view, max_regimes>
{
    auto out = std::array<std::string_view, max_regimes>{};
    auto i = std::size_t{0};
    for (const auto e : std::meta::enumerators_of(^^E)) {
        out[i++] = std::meta::identifier_of(e);
    }
    return out;
}

inline constexpr auto w99_regime_names = enumerator_names<cf::w99_regime>();
inline constexpr auto idm_regime_names = enumerator_names<idm_side>();
static_assert(w99_regime_names == std::array<std::string_view, max_regimes>{"emergency", "closing", "following", "free"});
static_assert(idm_regime_names == std::array<std::string_view, max_regimes>{"above", "below", "unreadable", "unused"});

[[nodiscard]] constexpr auto code(const cf::w99_regime r) noexcept -> Regime
{
    return std::to_underlying(r);
}

[[nodiscard]] constexpr auto code(const idm_side r) noexcept -> Regime
{
    return std::to_underlying(r);
}

inline constexpr Regime w99_closing = code(cf::w99_regime::closing);
inline constexpr Regime w99_following = code(cf::w99_regime::following);
inline constexpr Regime w99_free = code(cf::w99_regime::free);
inline constexpr Regime idm_below = code(idm_side::below);
inline constexpr Regime idm_unreadable = code(idm_side::unreadable);

// What the replay passes to a kernel at one sub-step.
struct StepInputs {
    float gap;
    float dv;
    float speed;
    float v_leader;
    float a_leader;
};

// The regime a kernel returns at one sub-step, and the acceleration with it.
struct Reading {
    Regime regime;
    float acceleration;
};

} // namespace second_test
