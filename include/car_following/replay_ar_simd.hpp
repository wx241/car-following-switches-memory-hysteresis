// The replay scored by the likelihood of an autoregressive error model, eight parameter vectors at a time.
//
// The replay is the vector replay of replay_simd.hpp; only the score differs. With residuals e_t and an autoregressive
// process of order P with coefficients phi, the whitened residual is e_t - sum_k phi_k e_{t-k}, and Q is the sum of its
// squares over the residuals after the first P, which are conditioned on. With the innovation variance integrated out
// under the Jeffreys prior, the negative log marginal likelihood is, up to a constant, (m / 2) log(Q / m), where m is
// the number of residuals scored. The value is comparable between parameter vectors on one episode, not between
// episodes. The formulation follows Zhang, Wang and Sun (2024) for the autoregressive residual of a car-following
// model.
//
// The residual is the spacing or the speed (`ar_observable`). The spacing error is cumulative, and an autoregressive
// fit on it runs to the edge of the stationary region; the speed is the residual the experiments use. Only every
// `settings::ar_residual_stride`-th frame's residual is scored, so the error model describes the residual sampled at
// that interval while the simulation runs every frame.
//
// The coefficients are not sampled directly. The sampler works on Fisher-transformed partial autocorrelations z_k,
// which tanh and the Levinson-Durbin recursion map to coefficients inside the stationary region for any real z. They
// follow the model's parameters in each parameter vector. This file holds that map, the replay, the description of the
// model augmented by the error model's parameters, and the evaluator that replays any number of vectors eight at a
// time.
#pragma once

#include "compare.hpp"
#include "episode.hpp"
#include "model.hpp"
#include "reflect.hpp"
#include "replay_simd.hpp"
#include "settings.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

namespace car_following {

// The residual the error model is placed on.
enum class ar_observable { spacing, speed };

// The autoregressive coefficients from Fisher-transformed partial autocorrelations, by the Levinson-Durbin recursion:
// at order k the new coefficient is r_k = tanh(z_k), and each earlier one j becomes phi_j - r_k phi_{k-1-j}.
template <std::size_t P>
[[nodiscard]] inline auto ar_phi_from_z(const std::span<const float, P> z) noexcept -> std::array<float, P>
{
    auto phi = std::array<float, P>{};
    auto work = std::array<float, P>{};
    for (std::size_t k = 0; k < P; ++k) {
        // In place: the recursion updates the lower orders' coefficients at each order.
        const auto r = std::tanh(z[k]);
        for (std::size_t j = 0; j < k; ++j) {
            work[j] = phi[j] - r * phi[k - 1 - j];
        }
        for (std::size_t j = 0; j < k; ++j) {
            phi[j] = work[j];
        }
        phi[k] = r;
    }
    return phi;
}

// The half-width of the error model's box in Fisher-transformed coordinates. A z of 3 is a partial autocorrelation of
// 0.995, so the box covers all but the edge of the stationary region and keeps the sampler's proposals finite.
inline constexpr float ar_box_default_half_width = 3.0f;

// The description of model Base with the P parameters of the error model, z1 to zP, after its own. The acceleration is
// Base's and ignores them, so the mean dynamics are unchanged and only the score differs.
template <model Base, std::size_t P>
    requires(P <= 4)
struct ar_augmented {
    using base_model = Base;
    static constexpr std::size_t base_count = parameter_count<Base::template params>;
    static constexpr std::size_t param_count = base_count + P;
    static constexpr std::size_t ar_order = P;
    static constexpr std::string_view name = Base::name;

    static constexpr auto param_names = [] consteval {
        constexpr auto z_names = std::array<std::string_view, 4>{"z1", "z2", "z3", "z4"};
        auto out = std::array<std::string_view, param_count>{};
        std::ranges::copy(parameter_names<Base::template params>, out.begin());
        std::ranges::copy_n(z_names.begin(), P, out.begin() + base_count);
        return out;
    }();

    // The base model's defaults, and zero for every z.
    static constexpr auto default_params = [] consteval {
        auto out = std::array<float, param_count>{};
        std::ranges::copy(parameter_defaults<Base::template params>, out.begin());
        return out;
    }();

    // The base model's box, and [-half_width, half_width] for every z.
    [[nodiscard]] static constexpr auto bounds(const float half_width = ar_box_default_half_width) noexcept
        -> std::array<bound, param_count>
    {
        auto out = std::array<bound, param_count>{};
        std::ranges::copy(parameter_bounds<Base::template params>, out.begin());
        std::ranges::fill(out | std::views::drop(base_count), bound{-half_width, half_width});
        return out;
    }
};

// a * b + c rounded once, in float and in every lane.
[[nodiscard]] inline auto fused_multiply_add(const float a, const float b, const float c) noexcept -> float
{
    return std::fma(a, b, c);
}

[[nodiscard]] inline auto fused_multiply_add(const f32x8 a, const f32x8 b, const f32x8 c) noexcept -> f32x8
{
    return simd::fma(a, b, c);
}

// The running state of the likelihood: the P most recent residuals scored, lag 1 first, the sum of the squared
// whitened residuals, and how many were summed. T is float for one parameter vector and f32x8 for eight.
template <class T, std::size_t P>
struct ar_accumulator {
    std::array<T, P> hist;
    T sum_sq;
    std::size_t n_used;
};

template <class T, std::size_t P>
[[nodiscard]] auto empty_ar_accumulator() noexcept -> ar_accumulator<T, P>
{
    auto out = ar_accumulator<T, P>{.hist = {}, .sum_sq = T{0.0f}, .n_used = 0};
    std::ranges::fill(out.hist, T{0.0f});
    return out;
}

// Scores the residual err of frame `frame`. Only every stride-th frame's residual is used. The first P used are
// conditioned on and only fill the history; each later one is whitened by the coefficients phi and its square added.
template <comparison_policy C, class T, std::size_t P>
auto ar_score(ar_accumulator<T, P>& acc, const std::array<T, P>& phi, const T err, const std::size_t frame,
              const std::size_t stride) noexcept -> void
{
    // In place: the likelihood's running state, updated once per frame in the inner loop.
    if (!C::eq(frame % stride, std::size_t{0})) {
        return;
    }
    if (C::ge(frame / stride, P)) {
        auto whitened = err;
        for (std::size_t j = 0; j < P; ++j) {
            whitened = fused_multiply_add(-phi[j], acc.hist[j], whitened);
        }
        acc.sum_sq = fused_multiply_add(whitened, whitened, acc.sum_sq);
        ++acc.n_used;
    }
    if constexpr (P > 0) {
        std::ranges::copy_backward(acc.hist.begin(), acc.hist.end() - 1, acc.hist.end());
        acc.hist[0] = err;
    }
}

// The negative log marginal likelihood (m / 2) log(Q / m) in double, rounded to float. Where nothing was scored, or Q
// is zero, negative, infinite or not a number, it is the largest float, which a sampler rejects.
template <comparison_policy C>
[[nodiscard]] inline auto ar_objective(const float sum_sq, const std::size_t n_used) noexcept -> float
{
    constexpr auto worst = std::numeric_limits<float>::max();
    if (C::eq(n_used, std::size_t{0})) {
        return worst;
    }
    const auto m = static_cast<double>(n_used);
    const auto q = static_cast<double>(sum_sq);
    return (C::gt(q, 0.0) && std::isfinite(q)) ? static_cast<float>(0.5 * m * std::log(q / m)) : worst;
}

// The objective of each of the first n_active lanes.
template <comparison_policy C, std::size_t P>
[[nodiscard]] auto ar_lane_objectives(const ar_accumulator<f32x8, P>& acc, const std::size_t n_active) noexcept
    -> lane_objectives
{
    alignas(simd::avx2_tag::alignment) auto buf = std::array<float, lanes>{};
    acc.sum_sq.store_aligned(buf.data());
    auto out = lane_objectives{.n_active = n_active};
    std::ranges::transform(buf | std::views::take(n_active), out.value.begin(),
                           [&](const float q) { return ar_objective<C>(q, acc.n_used); });
    return out;
}

// Each lane's coefficients, from the P values that follow the d parameters of the model in the packed layout. Every
// lane is mapped, active or not.
template <std::size_t P>
[[nodiscard]] auto lane_coefficients(const std::span<const float> params_soa, const std::size_t d) noexcept
    -> std::array<f32x8, P>
{
    alignas(simd::avx2_tag::alignment) auto lane_phi = std::array<std::array<float, lanes>, P>{};
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        // In place: one lane's coefficients written into the vectors' layout.
        auto z = std::array<float, P>{};
        for (std::size_t k = 0; k < P; ++k) {
            z[k] = params_soa[(d + k) * lanes + lane];
        }
        const auto phi = ar_phi_from_z<P>(std::span<const float, P>{z});
        for (std::size_t k = 0; k < P; ++k) {
            lane_phi[k][lane] = phi[k];
        }
    }
    auto out = std::array<f32x8, P>{};
    std::ranges::transform(lane_phi, out.begin(), [](const auto& row) { return f32x8::load_aligned(row.data()); });
    return out;
}

// The history before the first frame: the spacing residual at frame 0, or for the speed zero, since the follower
// starts at its recorded speed. At order zero there is no history.
template <ar_observable Obs, std::size_t P>
[[nodiscard]] auto seeded_ar_accumulator(const lane_state& lane, const Episode& episode) noexcept
    -> ar_accumulator<f32x8, P>
{
    auto acc = empty_ar_accumulator<f32x8, P>();
    if constexpr (P > 0 && Obs == ar_observable::spacing) {
        acc.hist[0] = spacing_residual(lane.x, episode, 0);
    }
    return acc;
}

// The residual of the observable at frame k.
template <ar_observable Obs>
[[nodiscard]] auto ar_residual(const lane_state& lane, const Episode& episode, const std::size_t k) noexcept -> f32x8
{
    if constexpr (Obs == ar_observable::spacing) {
        return spacing_residual(lane.x, episode, k);
    } else {
        return lane.v - f32x8{episode.frames[k].v_follower};
    }
}

// Replays one episode with a parameter vector in each lane and returns each lane's negative log marginal likelihood
// under the autoregressive error model of order P. Each lane's vector holds Base's parameters and then z1 to zP.
template <vector_model Base, std::size_t P, ar_observable Obs = ar_observable::spacing, comparison_policy C = plain>
[[nodiscard]] auto replay_episode_ar_simd(const Episode& episode, const std::span<const float> params_soa,
                                          const std::size_t n_active, const settings& s) noexcept -> lane_objectives
{
    constexpr auto d = parameter_count<Base::template params>;
    const auto n = static_cast<std::size_t>(episode.header.n_frames);
    const auto phi = lane_coefficients<P>(params_soa, d);
    const auto p = load_lane_parameters<Base::template params>(params_soa);
    auto lane = initial_lanes(episode);
    auto acc = seeded_ar_accumulator<Obs, P>(lane, episode);
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // In place: the lanes' state and the likelihood's running state, the inner loop of the replay.
        lane = advance_frame<Base, C>(lane, episode, k, p, s);
        ar_score<C>(acc, phi, ar_residual<Obs>(lane, episode, k + 1), k + 1, s.ar_residual_stride);
    }
    return ar_lane_objectives<C>(acc, n_active);
}

// The objectives of any number of parameter vectors of D values, replayed eight at a time; the last batch fills
// fewer lanes. `replay` takes the packed batch and its number of active lanes.
template <std::size_t D, class Replay>
[[nodiscard]] auto evaluate_in_batches(const std::span<const std::array<float, D>> param_sets, const Replay& replay)
    -> std::vector<float>
{
    auto out = std::vector<float>(param_sets.size());
    for (std::size_t start = 0; start < param_sets.size(); start += lanes) {
        // In place: each batch writes its own part of the result.
        const auto n_active = std::min(lanes, param_sets.size() - start);
        const auto r = replay(pack_params_soa<D>(param_sets.subspan(start, n_active)), n_active);
        std::ranges::copy_n(r.value.begin(), static_cast<std::ptrdiff_t>(n_active),
                            out.begin() + static_cast<std::ptrdiff_t>(start));
    }
    return out;
}

// The autoregressive objective of each parameter vector, in the layout ar_augmented<Base, P> describes.
template <vector_model Base, std::size_t P, ar_observable Obs = ar_observable::spacing, comparison_policy C = plain>
struct ar_simd_evaluator {
    using augmented = ar_augmented<Base, P>;

    [[nodiscard]] static auto evaluate(const Episode& episode,
                                       const std::span<const std::array<float, augmented::param_count>> param_sets,
                                       const settings& s) -> std::vector<float>
    {
        return evaluate_in_batches<augmented::param_count>(
            param_sets, [&](const std::vector<float>& soa, const std::size_t n_active) {
                return replay_episode_ar_simd<Base, P, Obs, C>(episode, soa, n_active, s);
            });
    }
};

} // namespace car_following
