// What a car-following model is, as concepts.
//
// A model is a type with a parameter aggregate `params<T>` (see reflect.hpp), a name, and either a stateless
// acceleration or a stateful step. The kernels take the parameters as `params<float>`, the settings, and a comparison
// policy as a template parameter. The speed difference is dv = v_follower - v_leader.
//
// A model with memory starts from the follower's acceleration at the first frame, `initial_state(a0)`, or, when it
// needs the episode as well, such as the leader's length, from `initial_state(episode, a0)`. `make_initial_state`
// calls the form the model provides.
#pragma once

#include "compare.hpp"
#include "episode.hpp"
#include "reflect.hpp"
#include "settings.hpp"

#include <concepts>
#include <cstdint>
#include <string_view>

namespace car_following {

// The Wiedemann 99 regimes.
enum class w99_regime : std::uint8_t { emergency, closing, following, free };

template <class M>
concept model_description = requires {
    { M::name } -> std::convertible_to<std::string_view>;
} && parameter_count<M::template params> > 0;

template <class M>
concept stateless_model = model_description<M>
    && requires(float gap, float dv, float speed, const typename M::template params<float>& p, const settings& s) {
    { M::template acceleration<plain>(gap, dv, speed, p, s) } noexcept -> std::same_as<float>;
};

// A model whose state starts from the follower's first acceleration alone.
template <class M>
concept starts_from_acceleration = requires(float a0) {
    { M::initial_state(a0) } noexcept -> std::same_as<typename M::state>;
};

// A model whose state starts from the episode and the follower's first acceleration.
template <class M>
concept starts_from_episode = requires(const Episode& episode, float a0) {
    { M::initial_state(episode, a0) } noexcept -> std::same_as<typename M::state>;
};

template <class M>
concept has_initial_state = starts_from_acceleration<M> || starts_from_episode<M>;

template <class M>
concept stateful_model = model_description<M> && has_initial_state<M>
    && requires(float gap, float dv, float speed, float v_leader, float a_leader, float step_dt, typename M::state& st,
                const typename M::template params<float>& p, const settings& s) {
    { M::template step<plain>(gap, dv, speed, v_leader, a_leader, st, p, s, step_dt) } noexcept -> std::same_as<float>;
};

// The starting state of a model with memory, from whichever form of `initial_state` it provides.
template <has_initial_state M>
[[nodiscard]] auto make_initial_state(const Episode& episode, const float a0) noexcept -> typename M::state
{
    if constexpr (starts_from_episode<M>) {
        return M::initial_state(episode, a0);
    } else {
        return M::initial_state(a0);
    }
}

template <class M>
concept model = stateless_model<M> || stateful_model<M>;

} // namespace car_following
