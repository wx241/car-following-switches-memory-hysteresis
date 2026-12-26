// The arms of the test: one way each of running a model in the loop, as a compile-time list.
//
// An arm names its model's parameters, the family of vectors it runs at, how it enters the loop, whether it has a
// memory whose two starting states the first part tries, which parts it takes part in, its state in the carried type,
// its start, its step and its starting spacing in the second part. The list is walked with `template for` and indexed
// with pack indexing, so that each arm runs with its own types and no virtual call enters the loop.
//
// The twelve arms: the four controls, the intelligent driver model, SUMO's Wiedemann 99 with its memory, without it by
// the library's switch and with the sign only, Chaudhari's equations with their held value and with their authors'
// rule, and Ni's longitudinal control model in two forms. Laval and Leclercq's model takes part in the second part
// only. Ni's model takes part in the first and second parts through the library's kernel in single precision, and in
// the first part also through the same kernel computed in the carried type.
//
// An arm whose model counts the activations of its guards in its state gives their total through
// `guard_activations`, and the loop carries it in its counts.
#pragma once

#include "core.hpp"
#include "models.hpp"

#include "car_following/compare.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/idm.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/models/w99.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/reflect.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace rate_test {

// The family of parameter vectors an arm runs at: its control values, or a block of the file of vectors.
enum class vector_family : std::uint8_t { control, w99_sumo, w99_chaudhari, idm, ni };

// The parts of the test, as bits: the steady leader, the cosine leader, the replays and the rings on the Arizona
// episodes, and the steady leaders and the replays on Jiang's episodes.
enum class part : std::uint8_t { one = 1, two = 2, three = 4, four = 8, five = 16, six = 32 };
inline constexpr std::uint8_t all_parts = 63;
inline constexpr std::uint8_t only_part_one = 1;
inline constexpr std::uint8_t only_part_two = 2;
inline constexpr std::uint8_t parts_one_and_two = 3;

[[nodiscard]] constexpr auto takes_part(const std::uint8_t mask, const part p) noexcept -> bool
{
    return (mask & std::to_underlying(p)) != 0;
}

struct no_state {};

// The single-precision inputs of a library kernel, formed from the carried type.
struct kernel_inputs {
    float gap;
    float dv;
    float speed;
    float v_leader;
    float a_leader;
    float h;
};

template <carried T>
[[nodiscard]] constexpr auto narrowed(const step_inputs<T>& in) noexcept -> kernel_inputs
{
    return {static_cast<float>(in.gap), static_cast<float>(in.dv), static_cast<float>(in.speed),
            static_cast<float>(in.v_leader), in.a_leader, in.h};
}

// The spacing 1.5 s_ref, s_ref = 2 + v, at which the second to fourth parts start the formulations of Wiedemann 99.
template <carried T>
[[nodiscard]] constexpr auto w99_start_spacing(const T speed) noexcept -> T
{
    return T{1.5} * (T{2} + speed);
}

// ---------------------------------------------------------------------------------------------------------------------
// The controls
// ---------------------------------------------------------------------------------------------------------------------

struct ovm_arm {
    static constexpr std::string_view name = "ovm";
    template <class V>
    using params = linear_ovm_params<V>;
    static constexpr auto family = vector_family::control;
    static constexpr auto kind = model_kind::acceleration;
    static constexpr bool has_memory = false;
    static constexpr std::uint8_t parts = all_parts;
    template <carried T>
    using state = no_state;

    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& /*p*/, const memory_start& /*m*/,
                                      const leader_sample<T>& /*first*/, const T /*dt*/) noexcept -> state<T>
    {
        return {};
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& /*st*/, const params<float>& p) noexcept
        -> step_result<T>
    {
        return {linear_ovm::acceleration<C>(in.gap, in.speed, p), T{}, no_regime};
    }

    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& p, const T speed) noexcept -> T
    {
        return linear_ovm::equilibrium_spacing(speed, p);
    }
};

struct matching_band_arm {
    static constexpr std::string_view name = "matching_band";
    template <class V>
    using params = matching_band_params<V>;
    static constexpr auto family = vector_family::control;
    static constexpr auto kind = model_kind::speed;
    static constexpr bool has_memory = false;
    static constexpr std::uint8_t parts = all_parts;
    template <carried T>
    using state = no_state;

    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& /*p*/, const memory_start& /*m*/,
                                      const leader_sample<T>& /*first*/, const T /*dt*/) noexcept -> state<T>
    {
        return {};
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& /*st*/, const params<float>& p) noexcept
        -> step_result<T>
    {
        return {matching_band::new_speed<C>(in.gap, in.speed, in.v_leader, in.dt, p), T{}, no_regime};
    }

    // The middle of the band.
    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& p, const T speed) noexcept -> T
    {
        return T(p.s0) + T{0.5} * (T(p.T1) + T(p.T2)) * speed;
    }
};

struct coasting_band_arm {
    static constexpr std::string_view name = "coasting_band";
    template <class V>
    using params = coasting_band_params<V>;
    static constexpr auto family = vector_family::control;
    static constexpr auto kind = model_kind::acceleration;
    static constexpr bool has_memory = false;
    static constexpr std::uint8_t parts = all_parts;
    template <carried T>
    using state = no_state;

    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& /*p*/, const memory_start& /*m*/,
                                      const leader_sample<T>& /*first*/, const T /*dt*/) noexcept -> state<T>
    {
        return {};
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& /*st*/, const params<float>& p) noexcept
        -> step_result<T>
    {
        return {coasting_band::acceleration<C>(in.gap, in.speed, p), T{}, no_regime};
    }

    // The middle of the band.
    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& p, const T speed) noexcept -> T
    {
        return T(p.s0) + T{0.5} * (T(p.T1) + T(p.T2)) * speed;
    }
};

struct laval_leclercq_arm {
    static constexpr std::string_view name = "laval_leclercq";
    template <class V>
    using params = laval_leclercq_params<V>;
    static constexpr auto family = vector_family::control;
    static constexpr auto kind = model_kind::position;
    static constexpr bool has_memory = false;
    static constexpr std::uint8_t parts = only_part_two;
    template <carried T>
    using state = laval_leclercq_state<T>;

    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& /*p*/, const memory_start& /*m*/,
                                      const leader_sample<T>& first, const T dt) noexcept -> state<T>
    {
        return state<T>{.history = leader_history<T>{first, dt}};
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& st, const params<float>& p) noexcept
        -> step_result<T>
    {
        return laval_leclercq::step<C>(in, st, p);
    }

    // eta = 1 behind a leader that has held its speed.
    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& p, const T speed) noexcept -> T
    {
        return laval_leclercq::spacing_at_rest_of_mode(speed, p);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The intelligent driver model and the formulations of Wiedemann 99
// ---------------------------------------------------------------------------------------------------------------------

struct idm_arm {
    static constexpr std::string_view name = "idm";
    template <class V>
    using params = cf::idm_params<V>;
    static constexpr auto family = vector_family::idm;
    static constexpr auto kind = model_kind::acceleration;
    static constexpr bool has_memory = false;
    static constexpr std::uint8_t parts = all_parts;
    template <carried T>
    using state = no_state;

    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& /*p*/, const memory_start& /*m*/,
                                      const leader_sample<T>& /*first*/, const T /*dt*/) noexcept -> state<T>
    {
        return {};
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& /*st*/, const params<float>& p) noexcept
        -> step_result<T>
    {
        const auto f = narrowed(in);
        return {T(cf::idm::acceleration<C>(f.gap, f.dv, f.speed, p, cf::settings{})), T{}, no_regime};
    }

    // The equilibrium spacing (s0 + v T) / sqrt(1 - (v / v0)^4).
    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& p, const T speed) noexcept -> T
    {
        const auto r = speed / T(p.v0);
        return (T(p.s0) + speed * T(p.T)) / std::sqrt(T{1} - r * r * r * r);
    }
};

// A formulation of Wiedemann 99 as an arm. The spec names the model, the settings, the memory and how the kernel is
// classified from the state; the arm stores the returned acceleration where the model stores one.
template <class Spec>
struct w99_arm {
    static constexpr std::string_view name = Spec::name;
    using model = typename Spec::model;
    template <class V>
    using params = typename model::template params<V>;
    static constexpr auto family = Spec::family;
    static constexpr auto kind = model_kind::acceleration;
    static constexpr bool has_memory = Spec::has_memory;
    static constexpr std::uint8_t parts = all_parts;
    static constexpr cf::settings kernel_settings = Spec::kernel_settings;
    template <carried T>
    using state = typename model::state;

    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& p, const memory_start& m,
                                      const leader_sample<T>& /*first*/, const T /*dt*/) noexcept -> state<T>
    {
        return model::initial_state(stored_value(m, p.cc7));
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& st, const params<float>& p) noexcept
        -> step_result<T>
    {
        // In place: the stored value is the model's state, written as the model's own step writes it.
        const auto r = Spec::template classify<C>(narrowed(in), st, p);
        if constexpr (Spec::stores) {
            st.a_prev = r.acceleration;
        }
        return {T(r.acceleration), T{}, std::to_underlying(r.regime)};
    }

    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& /*p*/, const T speed) noexcept -> T
    {
        return w99_start_spacing(speed);
    }
};

struct sumo_spec {
    static constexpr std::string_view name = "w99_sumo";
    using model = cf::w99_sumo;
    static constexpr auto family = vector_family::w99_sumo;
    static constexpr bool has_memory = true;
    static constexpr bool stores = true;
    static constexpr cf::settings kernel_settings{};

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const kernel_inputs& f, const model::state& st,
                                       const model::params<float>& p) noexcept -> model::regime_result
    {
        return model::classify_and_accelerate<C>(f.gap, f.dv, f.speed, f.v_leader, f.a_leader, st.a_prev, p,
                                                 kernel_settings, f.h);
    }
};

struct sumo_memoryless_spec {
    static constexpr std::string_view name = "w99_sumo_memoryless";
    using model = cf::w99_sumo;
    static constexpr auto family = vector_family::w99_sumo;
    static constexpr bool has_memory = false;
    static constexpr bool stores = true;
    static constexpr cf::settings kernel_settings{.w99_sumo_memoryless = true};

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const kernel_inputs& f, const model::state& st,
                                       const model::params<float>& p) noexcept -> model::regime_result
    {
        return model::classify_and_accelerate<C>(f.gap, f.dv, f.speed, f.v_leader, f.a_leader, st.a_prev, p,
                                                 kernel_settings, f.h);
    }
};

struct sumo_sign_spec {
    static constexpr std::string_view name = "w99_sumo_sign";
    using model = w99_sumo_sign_only;
    static constexpr auto family = vector_family::w99_sumo;
    static constexpr bool has_memory = true;
    static constexpr bool stores = true;
    static constexpr cf::settings kernel_settings{};

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const kernel_inputs& f, const model::state& st,
                                       const model::params<float>& p) noexcept -> cf::w99_sumo::regime_result
    {
        return model::classify<C>(f.gap, f.dv, f.speed, f.v_leader, f.a_leader, st, p, kernel_settings, f.h);
    }
};

struct chaudhari_spec {
    static constexpr std::string_view name = "w99_chaudhari";
    using model = w99_chaudhari_held;
    static constexpr auto family = vector_family::w99_chaudhari;
    static constexpr bool has_memory = true;
    static constexpr bool stores = true;
    static constexpr cf::settings kernel_settings{};

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const kernel_inputs& f, const model::state& st,
                                       const model::params<float>& p) noexcept -> cf::w99_chaudhari::regime_result
    {
        return model::classify<C>(f.gap, f.dv, f.speed, f.v_leader, f.a_leader, st, p);
    }
};

struct chaudhari_rule_spec {
    static constexpr std::string_view name = "w99_chaudhari_rule";
    using model = w99_chaudhari_rule;
    static constexpr auto family = vector_family::w99_chaudhari;
    static constexpr bool has_memory = false;
    static constexpr bool stores = false;
    static constexpr cf::settings kernel_settings{};

    template <cf::comparison_policy C>
    [[nodiscard]] static auto classify(const kernel_inputs& f, const model::state& /*st*/,
                                       const model::params<float>& p) noexcept -> cf::w99_chaudhari::regime_result
    {
        return model::classify<C>(f.gap, f.dv, f.speed, f.v_leader, f.a_leader, p);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Ni's longitudinal control model
// ---------------------------------------------------------------------------------------------------------------------

// The length of the leader that Ni's arm gives its model. The test's leaders have no length, so the gap the loop forms
// is the spacing; the model adds this length to the gap to form its spacing, front to front, and to form its effective
// length l, this length plus the margin m.
inline constexpr float ni_leader_length = 5.0f;

// The model's state, its history of stimuli and the leader's length, and the activations of its guard.
struct ni_arm_state {
    cf::ni::state model;
    cf::guard_counts<cf::ni::guard_kind> guards;
};

// The model reacts to the stimulus a reaction time back, read from its history. It has no stored value that the first
// part's starts set, so it has no memory in the sense of this list.
struct ni_arm {
    static constexpr std::string_view name = "ni";
    template <class V>
    using params = cf::ni_params<V>;
    static constexpr auto family = vector_family::ni;
    static constexpr auto kind = model_kind::acceleration;
    static constexpr bool has_memory = false;
    static constexpr std::uint8_t parts = parts_one_and_two;
    template <carried T>
    using state = ni_arm_state;

    // An empty history, which the first step fills with its stimulus, so that the past before the start is the start.
    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& /*p*/, const memory_start& /*m*/,
                                      const leader_sample<T>& /*first*/, const T /*dt*/) noexcept -> state<T>
    {
        return state<T>{.model = {.history = {}, .L_leader = ni_leader_length}, .guards = {}};
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& st, const params<float>& p) noexcept
        -> step_result<T>
    {
        // In place: the history and the counts are the model's state, carried from step to step.
        const auto f = narrowed(in);
        return {T(cf::ni::step<C>(f.gap, f.dv, f.speed, st.model, p, f.h, st.guards)), T{}, no_regime};
    }

    // The equilibrium spacing of the model at the speed, front to front, less the leader's length.
    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& p, const T speed) noexcept -> T
    {
        return T(cf::ni::equilibrium_spacing(static_cast<float>(speed), p, ni_leader_length)) - T(ni_leader_length);
    }

    template <carried T>
    [[nodiscard]] static auto guard_activations(const state<T>& st) noexcept -> std::size_t
    {
        return std::ranges::fold_left(st.guards.activations, std::size_t{0}, std::plus{});
    }
};

// The same model, vectors, starts and steps as ni_arm, with the kernel computed in the carried type: in the double
// instance, the gap, the speed difference, the speed, the history and the arithmetic are double, and nothing is
// narrowed to single precision. It takes part in the first part only.
struct ni_double_arm {
    static constexpr std::string_view name = "ni_double";
    template <class V>
    using params = cf::ni_params<V>;
    static constexpr auto family = vector_family::ni;
    static constexpr auto kind = model_kind::acceleration;
    static constexpr bool has_memory = false;
    static constexpr std::uint8_t parts = only_part_one;
    template <carried T>
    using state = ni_carried_state<T>;

    // An empty history, which the first step fills with its stimulus, as for ni_arm.
    template <carried T>
    [[nodiscard]] static auto initial(const params<float>& /*p*/, const memory_start& /*m*/,
                                      const leader_sample<T>& /*first*/, const T /*dt*/) noexcept -> state<T>
    {
        return state<T>{.history = {}, .L_leader = T(ni_leader_length), .guards = {}};
    }

    template <cf::comparison_policy C, carried T>
    [[nodiscard]] static auto step(const step_inputs<T>& in, state<T>& st, const params<float>& p) noexcept
        -> step_result<T>
    {
        // In place: the history and the counts are the model's state, carried from step to step.
        return {ni_carried::acceleration<C>(in.gap, in.dv, in.speed, st, p, in.dt), T{}, no_regime};
    }

    // The starting spacing of ni_arm, so that the two forms start from the same states.
    template <carried T>
    [[nodiscard]] static auto start_spacing(const params<float>& p, const T speed) noexcept -> T
    {
        return ni_arm::start_spacing(p, speed);
    }

    template <carried T>
    [[nodiscard]] static auto guard_activations(const state<T>& st) noexcept -> std::size_t
    {
        return std::ranges::fold_left(st.guards.activations, std::size_t{0}, std::plus{});
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The list
// ---------------------------------------------------------------------------------------------------------------------

template <class A>
concept arm = requires {
    { A::name } -> std::convertible_to<std::string_view>;
    { A::family } -> std::convertible_to<vector_family>;
    { A::kind } -> std::convertible_to<model_kind>;
    { A::has_memory } -> std::convertible_to<bool>;
    { A::parts } -> std::convertible_to<std::uint8_t>;
} && cf::parameter_count<A::template params> > 0
    && requires(const step_inputs<double>& in, typename A::template state<double>& st,
                const typename A::template params<float>& p) {
           { A::template step<cf::plain, double>(in, st, p) } noexcept -> std::same_as<step_result<double>>;
           { A::template start_spacing<double>(p, 1.0) } noexcept -> std::same_as<double>;
       };

// An arm whose state counts the activations of its model's guards.
template <class A, class T>
concept counts_guards = requires(const typename A::template state<T>& st) {
    { A::template guard_activations<T>(st) } noexcept -> std::same_as<std::size_t>;
};

template <arm... As>
struct arm_list {
    static constexpr std::size_t size = sizeof...(As);

    template <std::size_t I>
    using at = As...[I];

    static constexpr std::array<std::string_view, size> names{As::name...};
    static constexpr std::array<std::uint8_t, size> parts{As::parts...};
    static constexpr std::array<vector_family, size> families{As::family...};
};

using arms = arm_list<ovm_arm, matching_band_arm, coasting_band_arm, laval_leclercq_arm, idm_arm, w99_arm<sumo_spec>,
                      w99_arm<sumo_memoryless_spec>, w99_arm<sumo_sign_spec>, w99_arm<chaudhari_spec>,
                      w99_arm<chaudhari_rule_spec>, ni_arm, ni_double_arm>;

static_assert(arms::names[3] == "laval_leclercq" && arms::names[5] == "w99_sumo" && arms::names[10] == "ni"
              && arms::names[11] == "ni_double" && arms::size == 12);
static_assert(counts_guards<ni_arm, double> && counts_guards<ni_double_arm, double> && !counts_guards<idm_arm, double>);

inline constexpr auto arm_indices = [] {
    auto out = std::array<std::size_t, arms::size>{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = i;
    }
    return out;
}();

// The arm with this name, if there is one.
[[nodiscard]] constexpr auto arm_index(const std::string_view name) noexcept -> std::optional<std::size_t>
{
    for (std::size_t i = 0; i < arms::size; ++i) {
        if (arms::names[i] == name) {
            return i;
        }
    }
    return std::nullopt;
}

// Calls f with std::type_identity of the arm at index i.
template <class F>
[[nodiscard]] auto visit_arm(const std::size_t i, F&& f) -> decltype(auto)
{
    template for (constexpr std::size_t j : arm_indices) {
        if (i == j) {
            return std::forward<F>(f)(std::type_identity<arms::at<j>>{});
        }
    }
    std::unreachable();
}

// The starting states of an arm's memory that the first part tries: both stored values, or none.
template <arm A>
[[nodiscard]] constexpr auto memory_starts() noexcept
{
    if constexpr (A::has_memory) {
        return std::array{memory_start{memory_start::kind::negative}, memory_start{memory_start::kind::positive}};
    } else {
        return std::array{memory_start{memory_start::kind::none}};
    }
}

// The start of the second to sixth parts: the stored value at -cc7 for an arm with memory.
template <arm A>
[[nodiscard]] constexpr auto later_parts_memory() noexcept -> memory_start
{
    if constexpr (A::has_memory) {
        return memory_start{memory_start::kind::negative};
    } else {
        return memory_start{memory_start::kind::none};
    }
}

} // namespace rate_test
