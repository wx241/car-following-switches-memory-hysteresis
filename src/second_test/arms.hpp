// The arms of the transversality test, its sets of trajectories, and the curves of its part one.
//
// An arm is one way of calling a kernel in the replay. It names the model the library's replay is called with, the
// state the loop carries, how the loop steps it, and how the regime is read at a sub-step without changing the state.
// The reading passes the same time step as the step, so the acceleration it returns is the one the replay applies.
#pragma once

#include "core.hpp"
#include "curve.hpp"
#include "grid.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/model.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_substep_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <meta>
#include <numeric>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace second_test {

template <class M>
using params_of = typename M::template params<float>;

template <class M>
inline constexpr std::size_t count_of = cf::parameter_count<M::template params>;

struct no_state {};

// ---------------------------------------------------------------------------------------------------------------------
// The four arms
// ---------------------------------------------------------------------------------------------------------------------

// The SUMO formulation, with the sub-step passed to the kernel.
struct sumo_arm {
    using model = cf::w99_sumo;
    using state = model::state;
    static constexpr std::string_view model_name = "w99_sumo";
    static constexpr bool counts_floor = false;
    static constexpr auto regime_names = w99_regime_names;

    [[nodiscard]] static auto initial(const Episode& ep) noexcept -> state
    {
        return model::initial_state(cf::observed_initial_accel(ep));
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const StepInputs& in, state& st, const params_of<model>& p, const cf::settings& s,
                                   const float h) noexcept -> float
    {
        return model::step<C>(in.gap, in.dv, in.speed, in.v_leader, in.a_leader, st, p, s, h);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto read(const StepInputs& in, const state& st, const params_of<model>& p,
                                   const cf::settings& s, const float h) noexcept -> Reading
    {
        const auto r = model::classify_and_accelerate<C>(in.gap, in.dv, in.speed, in.v_leader, in.a_leader, st.a_prev,
                                                         p, s, h);
        return {code(r.regime), r.acceleration};
    }
};

// Chaudhari's formulation with its memory.
struct chaudhari_arm {
    using model = chaudhari_held;
    using state = model::state;
    static constexpr std::string_view model_name = "w99_chaudhari";
    static constexpr bool counts_floor = true;
    static constexpr auto regime_names = w99_regime_names;

    [[nodiscard]] static auto initial(const Episode& ep) noexcept -> state
    {
        return model::initial_state(cf::observed_initial_accel(ep));
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const StepInputs& in, state& st, const params_of<model>& p, const cf::settings& s,
                                   const float h) noexcept -> float
    {
        return model::step<C>(in.gap, in.dv, in.speed, in.v_leader, in.a_leader, st, p, s, h);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto read(const StepInputs& in, const state& st, const params_of<model>& p,
                                   const cf::settings& /*s*/, const float /*h*/) noexcept -> Reading
    {
        const auto r = model::kernel::classify_and_accelerate<C>(in.gap, in.dv, in.speed, in.v_leader, in.a_leader,
                                                                 st.a_prev, p);
        return {code(r.regime), r.acceleration};
    }
};

// Chaudhari's formulation with the following rule its authors propose, which stores nothing.
struct chaudhari_rule_arm {
    using model = chaudhari_paper_rule;
    using state = model::state;
    static constexpr std::string_view model_name = "w99_chaudhari";
    static constexpr bool counts_floor = true;
    static constexpr auto regime_names = w99_regime_names;

    [[nodiscard]] static auto initial(const Episode& ep) noexcept -> state
    {
        return model::initial_state(cf::observed_initial_accel(ep));
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const StepInputs& in, state& st, const params_of<model>& p, const cf::settings& s,
                                   const float h) noexcept -> float
    {
        return model::step<C>(in.gap, in.dv, in.speed, in.v_leader, in.a_leader, st, p, s, h);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto read(const StepInputs& in, const state& /*st*/, const params_of<model>& p,
                                   const cf::settings& /*s*/, const float /*h*/) noexcept -> Reading
    {
        const auto r = model::classify<C>(in.gap, in.dv, in.speed, in.v_leader, in.a_leader, p);
        return {code(r.regime), r.acceleration};
    }
};

// The one-threshold model. It returns no regime, so its side is read from the difference of its acceleration and the
// intelligent driver model's at the same point, which is exactly zero above the surface and about -3.585 below it.
struct idm_step_arm {
    using model = cf::idm_step;
    using state = no_state;
    static constexpr std::string_view model_name = "idm_step";
    static constexpr bool counts_floor = false;
    static constexpr auto regime_names = idm_regime_names;

    [[nodiscard]] static auto initial(const Episode& /*ep*/) noexcept -> state
    {
        return {};
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const StepInputs& in, state& /*st*/, const params_of<model>& p,
                                   const cf::settings& s, const float /*h*/) noexcept -> float
    {
        return model::acceleration<C>(in.gap, in.dv, in.speed, p, s);
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto read(const StepInputs& in, const state& /*st*/, const params_of<model>& p,
                                   const cf::settings& s, const float /*h*/) noexcept -> Reading
    {
        const auto with_step = model::acceleration<C>(in.gap, in.dv, in.speed, p, s);
        const auto base = cf::idm::acceleration<C>(in.gap, in.dv, in.speed, p, s);
        const auto readable = C::lt(std::abs(base), idm_readable_limit);
        const auto side = !readable ? idm_side::unreadable
                                    : (C::eq(with_step, base) ? idm_side::above : idm_side::below);
        return {code(side), with_step};
    }
};

template <class A>
concept arm_policy = cf::model<typename A::model>
    && requires(const Episode& ep, const StepInputs& in, typename A::state& st, const params_of<typename A::model>& p,
                const cf::settings& s, const float h) {
           { A::initial(ep) } noexcept -> std::same_as<typename A::state>;
           { A::template step<cf::plain>(in, st, p, s, h) } noexcept -> std::same_as<float>;
           { A::template read<cf::plain>(in, st, p, s, h) } noexcept -> std::same_as<Reading>;
           { A::model_name } -> std::convertible_to<std::string_view>;
           { A::counts_floor } -> std::convertible_to<bool>;
       };

// The arms as a type list, indexed by their kind.
template <arm_policy... As>
struct arm_list {
    static constexpr std::size_t size = sizeof...(As);

    template <std::size_t I>
    using at = As...[I];
};

enum class arm_kind : std::uint8_t { sumo, chaudhari, chaudhari_rule, idm_step };
using arms = arm_list<sumo_arm, chaudhari_arm, chaudhari_rule_arm, idm_step_arm>;

template <arm_kind K>
using arm_of = arms::at<std::to_underlying(K)>;

static_assert(std::is_same_v<arm_of<arm_kind::sumo>, sumo_arm> && std::is_same_v<arm_of<arm_kind::chaudhari>, chaudhari_arm>
              && std::is_same_v<arm_of<arm_kind::chaudhari_rule>, chaudhari_rule_arm>
              && std::is_same_v<arm_of<arm_kind::idm_step>, idm_step_arm>);

inline constexpr auto arm_indices = [] {
    auto out = std::array<std::size_t, arms::size>{};
    std::ranges::iota(out, std::size_t{0});
    return out;
}();

// Calls f with std::type_identity of the arm's type, so each arm runs with its own types and no virtual call enters the
// replay.
template <class F>
[[nodiscard]] auto visit_arm(const arm_kind kind, F&& f) -> decltype(auto)
{
    template for (constexpr std::size_t i : arm_indices) {
        if (std::to_underlying(kind) == i) {
            return std::forward<F>(f)(std::type_identity<arms::at<i>>{});
        }
    }
    std::unreachable();
}

// ---------------------------------------------------------------------------------------------------------------------
// The parameter points
// ---------------------------------------------------------------------------------------------------------------------

// A parameter vector of an arm's model followed by z1 and z2, the layout the library's autoregressive replay reads.
template <arm_policy A>
inline constexpr std::size_t point_size = count_of<typename A::model> + ar_order;

template <arm_policy A>
using point_of = std::array<float, point_size<A>>;

template <arm_policy A>
[[nodiscard]] constexpr auto model_params(const point_of<A>& p) -> params_of<typename A::model>
{
    return cf::make_parameters<A::model::template params, float>(p);
}

template <arm_policy A>
[[nodiscard]] constexpr auto box_axis(const std::size_t q) -> Axis
{
    const auto b = cf::parameter_bounds<A::model::template params>[q];
    return {static_cast<double>(b.lower), static_cast<double>(b.upper)};
}

// The centre of the box: the midpoint of each range, computed in double and rounded once to float, followed by
// z1 = z2 = 0.
template <arm_policy A>
[[nodiscard]] constexpr auto centre_point() -> point_of<A>
{
    auto p = point_of<A>{};
    std::ranges::transform(std::views::iota(std::size_t{0}, count_of<typename A::model>), p.begin(),
                           [](const std::size_t q) { return static_cast<float>(midpoint(box_axis<A>(q))); });
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------
// The sets of trajectories
// ---------------------------------------------------------------------------------------------------------------------

enum class version : std::uint8_t { on, off, none };

inline constexpr auto version_names = [] consteval {
    auto out = std::array<std::string_view, 3>{};
    auto i = std::size_t{0};
    for (const auto e : std::meta::enumerators_of(^^version)) {
        out[i++] = std::meta::identifier_of(e);
    }
    return out;
}();

[[nodiscard]] constexpr auto version_name(const version v) noexcept -> std::string_view
{
    return version_names[std::to_underlying(v)];
}

// One set of trajectories of parts two and three: an arm, a version, the scanned parameter and the regime that the
// scanned comparison selects when it holds. For the SUMO formulation the version is the memory switch of the settings.
struct SetSpec {
    arm_kind arm;
    version ver;
    std::size_t param_index;
    std::string_view param_name;
    Regime selected;
    bool reads_part;  // only the SUMO formulation along cc4: record which part of the closing test binds
    bool following;   // the set's trajectory at the midpoint enters part three
};

template <arm_kind K>
[[nodiscard]] consteval auto make_set(const version v, const std::size_t q, const Regime selected,
                                      const bool reads_part, const bool following) -> SetSpec
{
    return {K, v, q, cf::parameter_names<arm_of<K>::model::template params>[q], selected, reads_part, following};
}

// The seven sets, by model (the SUMO formulation, Chaudhari's, the one-threshold model), version (on before off) and
// parameter (cc3 before cc4).
inline constexpr std::array sets{
    make_set<arm_kind::sumo>(version::on, 3, w99_closing, false, false),
    make_set<arm_kind::sumo>(version::on, 4, w99_closing, true, true),
    make_set<arm_kind::sumo>(version::off, 3, w99_closing, false, false),
    make_set<arm_kind::sumo>(version::off, 4, w99_closing, true, true),
    make_set<arm_kind::chaudhari>(version::on, 4, w99_free, false, true),
    make_set<arm_kind::chaudhari_rule>(version::off, 4, w99_free, false, true),
    make_set<arm_kind::idm_step>(version::none, 1, idm_below, false, true),
};
static_assert(sets[0].param_name == "cc3" && sets[1].param_name == "cc4" && sets[4].param_name == "cc4"
              && sets[6].param_name == "s0");

// The set whose trajectories at sixteen steps per frame carry the straddling values: the SUMO formulation without
// memory along cc4.
inline constexpr std::size_t straddle_set = 3;
static_assert(sets[straddle_set].arm == arm_kind::sumo && sets[straddle_set].ver == version::off
              && sets[straddle_set].param_name == "cc4");

// Whether a set runs with the memory switch on. Only the SUMO formulation without memory does.
[[nodiscard]] constexpr auto needs_memoryless_switch(const SetSpec& s) noexcept -> bool
{
    return s.arm == arm_kind::sumo && s.ver == version::off;
}

[[nodiscard]] inline auto set_model_name(const SetSpec& s) -> std::string_view
{
    return visit_arm(s.arm, []<class A>(std::type_identity<A>) { return A::model_name; });
}

[[nodiscard]] inline auto set_axis(const SetSpec& s) -> Axis
{
    return visit_arm(s.arm, [&]<class A>(std::type_identity<A>) { return box_axis<A>(s.param_index); });
}

// The values of a set along its parameter: value j is point j (8,000 / intervals) of the grid at one step per frame.
[[nodiscard]] inline auto set_values(const SetSpec& s, const std::size_t intervals) -> std::vector<float>
{
    const auto axis = set_axis(s);
    const auto stride = base_intervals / intervals;
    return std::views::iota(std::size_t{0}, intervals + 1)
           | std::views::transform([&](const std::size_t j) { return grid_value(axis, j * stride, base_intervals); })
           | std::ranges::to<std::vector>();
}

// ---------------------------------------------------------------------------------------------------------------------
// The objective, and part one: Chaudhari's formulation along cc4
// ---------------------------------------------------------------------------------------------------------------------

// The objective: the library's scalar replay at k steps per frame, scored on the speed residual.
template <arm_policy A>
[[nodiscard]] auto objective(const Episode& ep, const point_of<A>& p, const std::size_t k, const cf::settings& s)
    -> float
{
    return cf::replay_episode_ar_substep_scalar<typename A::model, ar_order>(
        ep, std::span<const float, point_size<A>>{p}, k, s);
}

// The same with the follower's speed at every frame.
template <arm_policy A>
[[nodiscard]] auto objective_with_speeds(const Episode& ep, const point_of<A>& p, const std::size_t k,
                                         const cf::settings& s) -> cf::substep_replay
{
    return cf::replay_episode_ar_substep_scalar_speeds<typename A::model, ar_order>(
        ep, std::span<const float, point_size<A>>{p}, k, s);
}

inline constexpr std::size_t curve_param_index = 4;
inline constexpr std::string_view curve_param_name = "cc4";
inline constexpr std::string_view curve_model_name = "w99_chaudhari";
inline constexpr std::array curve_versions{version::on, version::off};
static_assert(cf::parameter_names<cf::w99_params>[curve_param_index] == curve_param_name);

struct CurveKey {
    version ver;
    std::size_t k_slot;

    [[nodiscard]] constexpr auto k() const noexcept -> std::size_t
    {
        return step_counts[k_slot];
    }
};

inline constexpr std::size_t curves_per_episode = curve_versions.size() * step_counts.size();

// The curves of one episode in the order they are written: version, then step count.
inline constexpr auto curve_keys = [] {
    auto keys = std::array<CurveKey, curves_per_episode>{};
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = CurveKey{curve_versions[i / step_counts.size()], i % step_counts.size()};
    }
    return keys;
}();

template <class F>
[[nodiscard]] auto visit_curve_arm(const version v, F&& f) -> decltype(auto)
{
    if (v == version::on) {
        return std::forward<F>(f)(std::type_identity<chaudhari_arm>{});
    }
    return std::forward<F>(f)(std::type_identity<chaudhari_rule_arm>{});
}

[[nodiscard]] inline auto curve_values(const std::size_t base, const std::size_t k) -> std::vector<float>
{
    return grid_values(box_axis<chaudhari_arm>(curve_param_index), grid_intervals(base, k));
}

// One curve of part one: the objective at every point of the grid, summarized as rows and counts.
[[nodiscard]] inline auto compute_curve(const Episode& ep, const CurveKey& key, const std::size_t base,
                                        const cf::settings& settings) -> CurveResult
{
    const auto values = curve_values(base, key.k());
    const auto y = visit_curve_arm(key.ver, [&]<class A>(std::type_identity<A>) {
        const auto centre = centre_point<A>();
        return values | std::views::transform([&](const float x) {
                   auto p = centre;
                   p[curve_param_index] = x;
                   return objective<A>(ep, p, key.k(), settings);
               })
               | std::ranges::to<std::vector>();
    });
    return summarize_curve(values, y, key.k());
}

} // namespace second_test
