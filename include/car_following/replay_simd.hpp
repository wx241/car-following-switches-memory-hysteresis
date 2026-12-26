// The vector replay: up to eight parameter vectors replayed at once on one episode, one in each lane of an AVX2
// register.
//
// Each kernel computes every regime's acceleration in every lane and picks among them with selects, so it does not
// branch on the data. The kernels write some multiply-adds as fused multiply-adds, which the scalar models do not, so
// their results can differ in the last place from the scalar models'. The operand order of every min and max and the
// type of every constant are fixed, since they decide the last bit. This file holds
// - the per-lane result, and the packing of parameter vectors into lanes, parameter by parameter;
// - the vector kernels of the intelligent driver model and its variant with a step, the full velocity difference
//   model and its two reduced forms, the constant acceleration, the base formulation of Wiedemann 99, hard and
//   blended, and the two formulations with memory, that of Chaudhari and colleagues (2022) and SUMO's, hard and
//   blended;
// - the replay that scores each lane by its root mean squared spacing error.
// A model's kernel is found through `vector_kernel<M>`, and the concepts below say which models have one. Every
// comparison goes through the comparison policy C, on vectors as on floats.
#pragma once

#include "compare.hpp"
#include "episode.hpp"
#include "model.hpp"
#include "models/const_accel.hpp"
#include "models/fvdm.hpp"
#include "models/idm.hpp"
#include "models/idm_step.hpp"
#include "models/w99.hpp"
#include "models/w99_blend.hpp"
#include "models/w99_chaudhari.hpp"
#include "models/w99_sumo.hpp"
#include "models/w99_sumo_blend.hpp"
#include "observed_accel.hpp"
#include "position.hpp"
#include "reflect.hpp"
#include "settings.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <meta>
#include <ranges>
#include <span>
#include <vector>

namespace car_following {

using f32x8 = simd::f32x8;
inline constexpr std::size_t lanes = f32x8::lanes;

// The objectives of the lanes of one replay. Only the first n_active are results; the rest are zero.
struct lane_objectives {
    std::array<float, lanes> value{};
    std::size_t n_active{};
};

// The first n_active lanes of v.
[[nodiscard]] inline auto to_lane_objectives(const f32x8 v, const std::size_t n_active) noexcept -> lane_objectives
{
    alignas(simd::avx2_tag::alignment) auto buf = std::array<float, lanes>{};
    v.store_aligned(buf.data());
    auto out = lane_objectives{.n_active = n_active};
    std::ranges::copy_n(buf.begin(), static_cast<std::ptrdiff_t>(std::min(n_active, lanes)), out.value.begin());
    return out;
}

// Up to eight parameter vectors of N values each, laid out parameter by parameter: element p * lanes + lane holds
// parameter p of that lane. Lanes without a vector hold zeros.
template <std::size_t N>
[[nodiscard]] auto pack_params_soa(const std::span<const std::array<float, N>> param_sets) -> std::vector<float>
{
    auto result = std::vector<float>(N * lanes, 0.0f);
    const auto n = std::min(param_sets.size(), lanes);
    for (std::size_t lane = 0; lane < n; ++lane) {
        for (std::size_t p = 0; p < N; ++p) {
            result[p * lanes + lane] = param_sets[lane][p];  // in place: filling the new layout
        }
    }
    return result;
}

// A model's parameters with one vector in each lane, read from the packed layout in member order.
template <template <class> class Params>
[[nodiscard]] auto load_lane_parameters(const std::span<const float> params_soa) noexcept -> Params<f32x8>
{
    auto out = Params<f32x8>{};
    constexpr auto members = std::define_static_array(detail::members_of(^^Params<f32x8>));
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0}, members.size()))) {
        out.[:members[i]:] = f32x8::load(params_soa.data() + i * lanes);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------------------------------------------------------

// The intelligent driver model's desired gap, s0 + v T + v dv / (2 sqrt(a b)), with the first sum fused.
[[nodiscard]] inline auto idm_desired_gap_simd(const f32x8 dv, const f32x8 speed, const idm_params<f32x8>& p) noexcept
    -> f32x8
{
    const auto two_sqrt_ab = f32x8{2.0f} * simd::sqrt(p.a * p.b);
    return p.s0 + simd::fma(speed, p.T, speed * dv / two_sqrt_ab);
}

// The intelligent driver model, a (1 - (v/v0)^4 - (s*/gap)^2), with the fourth power taken as a square of a square.
[[nodiscard]] inline auto idm_accel_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                         const idm_params<f32x8>& p) noexcept -> f32x8
{
    const auto one = f32x8{1.0f};
    const auto s_star = idm_desired_gap_simd(dv, speed, p);
    const auto v_ratio = speed / p.v0;
    const auto v_ratio_sq = v_ratio * v_ratio;
    const auto free_term = v_ratio_sq * v_ratio_sq;
    const auto gap_ratio = s_star / gap;
    const auto interaction = gap_ratio * gap_ratio;
    return p.a * (one - free_term - interaction);
}

// The logistic gate 1 / (1 + e^-x), with x clamped to [-30, 30].
[[nodiscard]] inline auto w99_gate_simd(const f32x8 x) noexcept -> f32x8
{
    const auto one = f32x8{1.0f};
    const auto lo = f32x8{-30.0f};
    const auto hi = f32x8{30.0f};
    return one / (one + simd::exp(-simd::min(hi, simd::max(lo, x))));
}

// The intelligent driver model less the drop idm_step::jump while the gap is below s*, a hard switch at a width of
// zero and the logistic gate of that width otherwise.
template <comparison_policy C>
[[nodiscard]] inline auto idm_step_accel_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                              const idm_params<f32x8>& p, const settings& s) noexcept -> f32x8
{
    const auto base = idm_accel_simd(gap, dv, speed, p);
    const auto s_star = idm_desired_gap_simd(dv, speed, p);
    const auto width = s.idm_step_width;
    const auto inside = C::eq(width, 0.0f) ? simd::select(C::lt(gap, s_star), f32x8{1.0f}, f32x8{0.0f})
                                           : w99_gate_simd((s_star - gap) / f32x8{width});
    return base - f32x8{idm_step::jump} * inside;
}

// The full velocity difference model. Its hyperbolic tangents are computed from the exponential, with the argument
// clamped at 9, where tanh is 1 to float precision: without the clamp e^2x overflows above x of about 44, and the
// ratio is infinity over infinity.
[[nodiscard]] inline auto fvdm_accel_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                          const fvdm_params<f32x8>& p) noexcept -> f32x8
{
    const auto one = f32x8{1.0f};
    const auto two = f32x8{2.0f};
    const auto tanh_limit = f32x8{9.0f};
    const auto e2dc = simd::exp(two * simd::min(p.d_c, tanh_limit));
    const auto tanh_dc = (e2dc - one) / (e2dc + one);
    const auto inv_ov_denom = one / (one + tanh_dc);
    const auto gap_arg = simd::max(-tanh_limit, simd::min(gap - p.d_c, tanh_limit));
    const auto e2x = simd::exp(two * gap_arg);
    const auto tanh_gap = (e2x - one) / (e2x + one);
    const auto v_opt = p.v_max * (tanh_gap + tanh_dc) * inv_ov_denom;
    const auto delta_v = -dv;  // the leader's speed less the follower's
    return simd::fma(p.alpha, v_opt - speed, p.lambda * delta_v);
}

// The base formulation of Wiedemann 99, as the scalar model w99 computes it. The cases are applied from the last tested
// to the first, so the earlier take precedence. The regime of following has zero acceleration.
template <comparison_policy C>
[[nodiscard]] inline auto w99_step_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                        const f32x8 a_leader, const w99_params<f32x8>& p) noexcept -> f32x8
{
    const auto zero = f32x8{0.0f};
    const auto neg_half = f32x8{-0.5f};
    const auto v_ref = f32x8{22.22f};
    const auto abx = p.cc0 + p.cc1 * simd::min(speed, v_leader);
    const auto sdx = abx + p.cc2;
    const auto k6 = p.cc6 / f32x8{17000.0f} * (gap * gap);
    const auto cldv = p.cc5 + k6;
    const auto opdv = p.cc4 - k6;
    const auto sdv = p.cc5 - (gap - sdx) / p.cc3;
    const auto b_min = f32x8{-10.0f} + simd::sqrt(speed);
    const auto b_max = simd::select(C::le(speed, v_ref), p.cc8 - (p.cc8 - p.cc9) * speed / v_ref, p.cc9);
    const auto a_free = simd::select(C::gt(gap, abx), b_max, zero);
    const auto a_closing = simd::max(neg_half * dv * dv / (gap - abx), b_min);
    const auto a_emerg = simd::min(simd::max(neg_half * dv * dv / (gap - p.cc0) + a_leader, b_min), -p.cc7);
    const auto emergency = simd::select(C::gt(gap, p.cc0), a_emerg, b_min);
    const auto following = simd::select(C::gt(gap, abx), simd::select(C::gt(dv, cldv), a_closing, zero), emergency);
    const auto closing = simd::select(C::ge(gap, sdx), a_closing, following);
    const auto chosen = simd::select((C::ge(gap, sdx) & C::le(dv, sdv)) | C::lt(dv, opdv), a_free, closing);
    return simd::max(chosen, -speed / f32x8{w99::own_step});
}

// The weight that a < b holds, and that a <= b holds. When hard, each is the comparison itself as 1 or 0, so that a
// blended kernel at a width of zero is its hard kernel; otherwise each is the gate of (b - a) / h.
template <comparison_policy C>
[[nodiscard]] inline auto w99_blend_lt_simd(const f32x8 a, const f32x8 b, const f32x8 h, const bool hard) noexcept
    -> f32x8
{
    if (hard) {
        return simd::select(C::lt(a, b), f32x8{1.0f}, f32x8{0.0f});
    }
    return w99_gate_simd((b - a) / h);
}

template <comparison_policy C>
[[nodiscard]] inline auto w99_blend_le_simd(const f32x8 a, const f32x8 b, const f32x8 h, const bool hard) noexcept
    -> f32x8
{
    if (hard) {
        return simd::select(C::le(a, b), f32x8{1.0f}, f32x8{0.0f});
    }
    return w99_gate_simd((b - a) / h);
}

// The four regimes mixed by their gates as a chain of complements, so that the weights stay in the unit interval and
// sum to one: emergency first, then closing, then following against free driving.
[[nodiscard]] inline auto w99_blend_mix_simd(const f32x8 g_emerg, const f32x8 g_closing, const f32x8 g_follow,
                                             const f32x8 a_emerg, const f32x8 a_closing, const f32x8 a_follow,
                                             const f32x8 a_free) noexcept -> f32x8
{
    const auto one = f32x8{1.0f};
    const auto rest = one - g_emerg;
    const auto rest2 = rest * (one - g_closing);
    return g_emerg * a_emerg + rest * g_closing * a_closing + rest2 * g_follow * a_follow
           + rest2 * (one - g_follow) * a_free;
}

// The blended base formulation's braking, -dv^2 / (2 room) + offset, no harder than b_min, which it takes where no room
// is left.
template <comparison_policy C>
[[nodiscard]] inline auto w99_blend_braking_simd(const f32x8 dv, const f32x8 room, const f32x8 offset,
                                                 const f32x8 b_min) noexcept -> f32x8
{
    return simd::select(C::gt(room, f32x8{0.0f}), simd::max(f32x8{-0.5f} * dv * dv / room + offset, b_min), b_min);
}

// The base formulation of Wiedemann 99 with each comparison that chooses a regime blended over the width h, and over
// h_dv for those on the speed difference, as the scalar model w99_blend computes it.
template <comparison_policy C>
[[nodiscard]] inline auto w99_blend_step_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                              const f32x8 a_leader, const w99_params<f32x8>& p, const f32x8 h,
                                              const f32x8 h_dv, const bool hard) noexcept -> f32x8
{
    const auto one = f32x8{1.0f};
    const auto v_ref = f32x8{22.22f};
    const auto abx = p.cc0 + p.cc1 * simd::min(speed, v_leader);
    const auto sdx = abx + p.cc2;
    const auto b_min = f32x8{-10.0f} + simd::sqrt(speed);
    const auto b_max = simd::select(C::le(speed, v_ref), p.cc8 - (p.cc8 - p.cc9) * speed / v_ref, p.cc9);
    const auto k6 = p.cc6 / f32x8{17000.0f} * (gap * gap);
    const auto sdv = p.cc5 - (gap - sdx) / p.cc3;
    const auto g_beyond = w99_blend_le_simd<C>(sdx, gap, h, hard);
    const auto g_unhurried = w99_blend_le_simd<C>(dv, sdv, h_dv, hard);
    const auto g_opening = w99_blend_lt_simd<C>(dv, p.cc4 - k6, h_dv, hard);
    const auto g_apart = w99_blend_lt_simd<C>(abx, gap, h, hard);
    const auto g_closing = w99_blend_lt_simd<C>(p.cc5 + k6, dv, h_dv, hard);
    const auto a_closing = w99_blend_braking_simd<C>(dv, gap - abx, f32x8{0.0f}, b_min);
    const auto a_emergency = simd::min(w99_blend_braking_simd<C>(dv, gap - p.cc0, a_leader, b_min), -p.cc7);
    const auto inside = g_apart * (g_closing * a_closing) + (one - g_apart) * a_emergency;
    const auto held = g_beyond * a_closing + (one - g_beyond) * inside;
    const auto not_free = (one - g_beyond * g_unhurried) * (one - g_opening);
    const auto a = (one - not_free) * (g_apart * b_max) + not_free * held;
    return simd::max(a, -speed / f32x8{w99_blend::own_step});
}

// Wiedemann 99 in the equations of Chaudhari and colleagues (2022), as the scalar model w99_chaudhari computes it.
// The cases are applied from the last tested to the first, so the earlier take precedence. The state is the previous
// acceleration, whose sign the following regime holds; the replay stores the result as the next state.
template <comparison_policy C>
[[nodiscard]] inline auto w99_chaudhari_step_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                                  const f32x8 v_leader, const f32x8 a_leader, const f32x8 a_prev,
                                                  const w99_params<f32x8>& p) noexcept -> f32x8
{
    const auto zero = f32x8{0.0f};
    const auto neg_half = f32x8{-0.5f};
    const auto v_ref = f32x8{22.22f};
    const auto dt_v = f32x8{w99_chaudhari::own_step};
    const auto v_slow = simd::min(speed, v_leader);
    const auto abx = p.cc0 + p.cc1 * v_slow;
    const auto sdx = abx + p.cc2;
    const auto k6 = p.cc6 / f32x8{17000.0f} * (gap * gap);
    const auto cldv = p.cc5 + k6;
    const auto opdv = p.cc4 - k6;
    const auto sdv = p.cc5 - (gap - sdx) / p.cc3;
    const auto b_min = f32x8{-10.0f} + simd::sqrt(speed);
    const auto b_max = simd::select(C::le(speed, v_ref), p.cc8 - (p.cc8 - p.cc9) * speed / v_ref, p.cc9);
    const auto a_free = simd::select(C::gt(gap, abx), b_max, zero);
    const auto a_closing = simd::max(neg_half * dv * dv / (gap - abx), b_min);
    const auto a_follow = simd::select(C::le(a_prev, zero), -p.cc7, p.cc7);
    const auto a_emerg = simd::max(neg_half * dv * dv / (gap - p.cc0) + a_leader, b_min);
    const auto emergency = simd::select(C::gt(gap, p.cc0), a_emerg, b_min);
    const auto following = simd::select(C::gt(gap, abx), simd::select(C::gt(dv, cldv), a_closing, a_follow), emergency);
    const auto closing = simd::select(C::ge(gap, sdx), a_closing, following);
    const auto chosen = simd::select((C::ge(gap, sdx) & C::le(dv, sdv)) | C::lt(dv, opdv), a_free, closing);
    return simd::max(chosen, -speed / dt_v);
}

// The thresholds of SUMO's computeThresholds in every lane: sdxc, sdxo and sdxv on the gap, sdvc and sdvo on the
// speed difference dvs, the leader's speed less the follower's.
struct w99_sumo_lane_thresholds {
    f32x8 sdxc;
    f32x8 sdxo;
    f32x8 sdxv;
    f32x8 sdvc;
    f32x8 sdvo;
};

template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_thresholds_simd(const f32x8 gap, const f32x8 dvs, const f32x8 speed,
                                                   const f32x8 v_leader, const f32x8 a_leader,
                                                   const w99_params_without_cc9<f32x8>& p) noexcept
    -> w99_sumo_lane_thresholds
{
    const auto zero = f32x8{0.0f};
    const auto one = f32x8{1.0f};
    const auto v_slower = simd::select(C::ge(dvs, zero) | C::lt(a_leader, one), speed, v_leader);
    const auto sdxc = simd::select(C::gt(v_leader, zero), p.cc0 + p.cc1 * simd::max(zero, v_slower), p.cc0);
    const auto sdxo = sdxc + p.cc2;
    const auto sdv = p.cc6 * gap * gap / f32x8{10000.0f};
    return {
        .sdxc = sdxc,
        .sdxo = sdxo,
        .sdxv = sdxo + p.cc3 * (dvs - p.cc4),
        .sdvc = simd::select(C::gt(speed, zero), p.cc4 - sdv, zero),
        .sdvo = simd::select(C::gt(v_leader, p.cc5), sdv + p.cc5, sdv),
    };
}

// SUMO's regime that decelerates to increase the distance, with its collision guard over the step dt.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_emergency_simd(const f32x8 gap, const f32x8 dvs, const f32x8 speed,
                                                  const f32x8 v_leader, const f32x8 a_leader, const f32x8 sdvo,
                                                  const w99_params_without_cc9<f32x8>& p, const f32x8 dt) noexcept
    -> f32x8
{
    const auto zero = f32x8{0.0f};
    const auto half = f32x8{0.5f};
    const auto a_guard = simd::select(C::lt(gap - speed * dt, p.cc0 * f32x8{w99_sumo::collision_min_gap_factor}),
                                      -speed / dt, zero);
    const auto a_near = simd::select(C::gt(gap, p.cc0), simd::min(a_leader + dvs * dvs / (p.cc0 - gap), zero),
                                     simd::min(a_leader + half * (dvs - sdvo), zero));
    const auto a_e = simd::select(C::lt(dvs, zero), a_near, a_guard);
    const auto a_e_bounded =
        simd::select(C::gt(a_e, -p.cc7), -p.cc7, simd::max(a_e, f32x8{-10.0f} + half * simd::sqrt(speed)));
    return simd::select(C::gt(v_leader, zero), a_e_bounded, a_guard);
}

// SUMO's regime that keeps the distance: the previous acceleration held at a size of at least cc7, or, without
// memory, cc7 by the sign of the speed difference.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_following_simd(const f32x8 dvs, const f32x8 a_prev,
                                                  const w99_params_without_cc9<f32x8>& p, const settings& s) noexcept
    -> f32x8
{
    const auto zero = f32x8{0.0f};
    if (s.w99_sumo_memoryless) {
        return simd::select(C::gt(dvs, zero), p.cc7, -p.cc7);
    }
    return simd::select(C::le(a_prev, zero), simd::min(a_prev, -p.cc7), simd::max(a_prev, p.cc7));
}

// SUMO's free driving, approaching sdxo from inside it.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_free_simd(const f32x8 gap, const f32x8 dvs, const f32x8 speed,
                                             const w99_sumo_lane_thresholds& t,
                                             const w99_params_without_cc9<f32x8>& p) noexcept -> f32x8
{
    const auto a_max = p.cc8 + f32x8{w99_sumo::cc9_fixed} * simd::min(speed, f32x8{22.22f}) + f32x8{0.5f};
    const auto inside = simd::select(C::lt(gap, t.sdxo), simd::min(dvs * dvs / (t.sdxo - gap), a_max), a_max);
    return simd::select(C::gt(gap, t.sdxc), inside, f32x8{0.0f});
}

// SUMO's finalizeSpeed over the step dt: the acceleration capped at cc8 and at what reaches v0, and bounded below by
// the emergency deceleration and by what stops the follower.
[[nodiscard]] inline auto w99_sumo_finalize_simd(const f32x8 acc, const f32x8 speed, const f32x8 cc8,
                                                 const f32x8 dt) noexcept -> f32x8
{
    const auto capped = simd::min(simd::min(acc, cc8), (f32x8{w99_sumo::v0} - speed) / dt);
    return simd::max(simd::max(capped, f32x8{-w99_sumo::emergency_decel}), -speed / dt);
}

// Wiedemann 99 as SUMO implements it, made deterministic as the scalar model w99_sumo is, over the step dt. The cases
// are applied from the last tested to the first, so the earlier take precedence.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_step_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                             const f32x8 a_leader, const f32x8 a_prev,
                                             const w99_params_without_cc9<f32x8>& p, const settings& s,
                                             const f32x8 dt) noexcept -> f32x8
{
    const auto dvs = -dv;
    const auto t = w99_sumo_thresholds_simd<C>(gap, dvs, speed, v_leader, a_leader, p);
    const auto a_emerg = w99_sumo_emergency_simd<C>(gap, dvs, speed, v_leader, a_leader, t.sdvo, p, dt);
    const auto a_closing = f32x8{0.5f} * dvs * dvs / (t.sdxc - gap - f32x8{0.1f});
    const auto a_follow = w99_sumo_following_simd<C>(dvs, a_prev, p, s);
    const auto a_free = w99_sumo_free_simd<C>(gap, dvs, speed, t, p);
    const auto following = simd::select(C::lt(dvs, t.sdvo) & C::lt(gap, t.sdxo), a_follow, a_free);
    const auto closing = simd::select(C::lt(dvs, t.sdvc) & C::lt(gap, t.sdxv), a_closing, following);
    const auto chosen = simd::select(C::lt(dvs, t.sdvo) & C::le(gap, t.sdxc), a_emerg, closing);
    return w99_sumo_finalize_simd(chosen, speed, p.cc8, dt);
}

// The widths of the blended SUMO model's gates: h on the gap, a tenth of it on speeds and accelerations, and the
// sign gate's own width. A width of exactly zero makes its gates the hard comparisons.
struct w99_sumo_blend_widths {
    float width;
    float sign_width;
    bool hard;
    bool hard_sign;
    f32x8 h;
    f32x8 h_v;
    f32x8 h_a;
};

template <comparison_policy C>
[[nodiscard]] inline auto make_w99_sumo_blend_widths(const float width, const float sign_width) noexcept
    -> w99_sumo_blend_widths
{
    return {
        .width = width,
        .sign_width = sign_width,
        .hard = C::eq(width, 0.0f),
        .hard_sign = C::eq(sign_width, 0.0f),
        .h = f32x8{width},
        .h_v = f32x8{0.1f * width},
        .h_a = f32x8{0.1f * width},
    };
}

// SUMO's thresholds with the slower vehicle's speed and the leader's speed test blended.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_blend_thresholds_simd(const f32x8 gap, const f32x8 dvs, const f32x8 speed,
                                                         const f32x8 v_leader, const f32x8 a_leader,
                                                         const w99_params_without_cc9<f32x8>& p,
                                                         const w99_sumo_blend_widths& w) noexcept
    -> w99_sumo_lane_thresholds
{
    const auto zero = f32x8{0.0f};
    const auto one = f32x8{1.0f};
    const auto not_first = one - w99_blend_le_simd<C>(zero, dvs, w.h_v, w.hard);
    const auto not_second = one - w99_blend_lt_simd<C>(a_leader, one, w.h_a, w.hard);
    const auto p_follower = one - not_first * not_second;
    const auto v_slower = p_follower * speed + (one - p_follower) * v_leader;
    const auto sdxc = simd::select(C::gt(v_leader, zero), p.cc0 + p.cc1 * simd::max(zero, v_slower), p.cc0);
    const auto sdxo = sdxc + p.cc2;
    const auto sdv = p.cc6 * gap * gap / f32x8{10000.0f};
    return {
        .sdxc = sdxc,
        .sdxo = sdxo,
        .sdxv = sdxo + p.cc3 * (dvs - p.cc4),
        .sdvc = simd::select(C::gt(speed, zero), p.cc4 - sdv, zero),
        .sdvo = sdv + p.cc5 * w99_blend_lt_simd<C>(p.cc5, v_leader, w.h_v, w.hard),
    };
}

// The blended emergency regime's deceleration behind a leader farther than cc0. Hard, its denominator cc0 - gap is
// used only where negative; blended, it is capped at -0.1 h, as in the scalar model.
template <comparison_policy C, class Bound>
[[nodiscard]] inline auto w99_sumo_blend_far_simd(const f32x8 gap, const f32x8 dvs, const f32x8 a_leader,
                                                  const f32x8 cc0, const f32x8 floor_v, const Bound& bound,
                                                  const w99_sumo_blend_widths& w) noexcept -> f32x8
{
    const auto zero = f32x8{0.0f};
    const auto denom = cc0 - gap;
    if (w.hard) {
        const auto safe_denom = simd::select(C::lt(denom, zero), denom, f32x8{-1.0f});
        return simd::select(C::lt(denom, zero), bound(simd::min(a_leader + dvs * dvs / safe_denom, zero)), floor_v);
    }
    return bound(simd::min(a_leader + dvs * dvs / simd::min(denom, f32x8{-0.1f * w.width}), zero));
}

// SUMO's regime that decelerates to increase the distance, blended, over the replay's step dt.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_blend_emergency_simd(const f32x8 gap, const f32x8 dvs, const f32x8 speed,
                                                        const f32x8 v_leader, const f32x8 a_leader, const f32x8 sdvo,
                                                        const w99_params_without_cc9<f32x8>& p,
                                                        const w99_sumo_blend_widths& w, const f32x8 dt_v) noexcept
    -> f32x8
{
    const auto zero = f32x8{0.0f};
    const auto half = f32x8{0.5f};
    const auto one = f32x8{1.0f};
    const auto w_guard =
        w99_blend_lt_simd<C>(gap - speed * dt_v, p.cc0 * f32x8{w99_sumo::collision_min_gap_factor}, w.h, w.hard);
    const auto a_guard = w_guard * (-speed / dt_v);
    const auto floor_v = f32x8{-10.0f} + half * simd::sqrt(speed);
    const auto bound = [&](const f32x8 a) { return simd::min(-p.cc7, simd::max(a, floor_v)); };
    const auto a_far = w99_sumo_blend_far_simd<C>(gap, dvs, a_leader, p.cc0, floor_v, bound, w);
    const auto a_close = bound(simd::min(a_leader + half * (dvs - sdvo), zero));
    const auto w_far = w99_blend_lt_simd<C>(p.cc0, gap, w.h, w.hard);
    const auto a_near = w_far * a_far + (one - w_far) * a_close;
    const auto w_closing_in = w99_blend_lt_simd<C>(dvs, zero, w.h_v, w.hard);
    return simd::select(C::gt(v_leader, zero), w_closing_in * a_near + (one - w_closing_in) * bound(a_guard), a_guard);
}

// SUMO's following regime, blended: the held acceleration's sign gated at the sign width.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_blend_following_simd(const f32x8 a_prev, const w99_params_without_cc9<f32x8>& p,
                                                        const w99_sumo_blend_widths& w) noexcept -> f32x8
{
    const auto one = f32x8{1.0f};
    const auto w_down = w99_blend_le_simd<C>(a_prev, f32x8{0.0f}, f32x8{w.sign_width}, w.hard_sign);
    return w_down * simd::min(a_prev, -p.cc7) + (one - w_down) * simd::max(a_prev, p.cc7);
}

// SUMO's free driving, blended. Inside sdxo the distance left is held at or above 0.1 h, as in the scalar model, and
// at the smallest normal float when hard.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_blend_free_simd(const f32x8 gap, const f32x8 dvs, const f32x8 speed,
                                                   const w99_sumo_lane_thresholds& t,
                                                   const w99_params_without_cc9<f32x8>& p,
                                                   const w99_sumo_blend_widths& w) noexcept -> f32x8
{
    const auto one = f32x8{1.0f};
    const auto a_max = p.cc8 + f32x8{w99_sumo::cc9_fixed} * simd::min(speed, f32x8{22.22f}) + f32x8{0.5f};
    const auto near_o =
        simd::max(t.sdxo - gap, f32x8{w.hard ? std::numeric_limits<float>::min() : 0.1f * w.width});
    const auto w_inside = w99_blend_lt_simd<C>(gap, t.sdxo, w.h, w.hard);
    const auto a_free_in = w_inside * simd::min(dvs * dvs / near_o, a_max) + (one - w_inside) * a_max;
    return w99_blend_lt_simd<C>(t.sdxc, gap, w.h, w.hard) * a_free_in;
}

// SUMO's formulation with its thresholds blended, lane for lane the scalar model w99_sumo_blend at the replay's step
// dt.
// At a width of exactly zero every gate is the hard comparison.
template <comparison_policy C>
[[nodiscard]] inline auto w99_sumo_blend_step_simd(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                                   const f32x8 v_leader, const f32x8 a_leader, const f32x8 a_prev,
                                                   const w99_params_without_cc9<f32x8>& p,
                                                   const w99_sumo_blend_widths& w, const f32x8 dt) noexcept -> f32x8
{
    const auto dvs = -dv;
    const auto t = w99_sumo_blend_thresholds_simd<C>(gap, dvs, speed, v_leader, a_leader, p, w);
    const auto a_emerg = w99_sumo_blend_emergency_simd<C>(gap, dvs, speed, v_leader, a_leader, t.sdvo, p, w, dt);
    const auto a_closing = f32x8{0.5f} * dvs * dvs / simd::min(t.sdxc - gap - f32x8{0.1f}, f32x8{-0.1f});
    const auto a_follow = w99_sumo_blend_following_simd<C>(a_prev, p, w);
    const auto a_free = w99_sumo_blend_free_simd<C>(gap, dvs, speed, t, p, w);
    const auto g_emerg = w99_blend_lt_simd<C>(dvs, t.sdvo, w.h_v, w.hard) * w99_blend_le_simd<C>(gap, t.sdxc, w.h, w.hard);
    const auto g_closing =
        w99_blend_lt_simd<C>(dvs, t.sdvc, w.h_v, w.hard) * w99_blend_lt_simd<C>(gap, t.sdxv, w.h, w.hard);
    const auto g_follow =
        w99_blend_lt_simd<C>(dvs, t.sdvo, w.h_v, w.hard) * w99_blend_lt_simd<C>(gap, t.sdxo, w.h, w.hard);
    const auto acc = w99_blend_mix_simd(g_emerg, g_closing, g_follow, a_emerg, a_closing, a_follow, a_free);
    return w99_sumo_finalize_simd(acc, speed, p.cc8, dt);
}

// ---------------------------------------------------------------------------------------------------------------------
// Each model's kernel
// ---------------------------------------------------------------------------------------------------------------------

// The vector kernel of model M. A stateless model's has `acceleration`; a stateful model's has `step`, which takes the
// previous acceleration and the replay's step dt and returns the new acceleration, which the replay keeps as the next
// state. SUMO's formulation also has `step_dt`, the same kernel under the name by which the sub-stepped replay knows
// the kernels it may run at a sub-step. A model without a specialization has no vector replay.
template <class M>
struct vector_kernel {};

template <>
struct vector_kernel<idm> {
    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                           const idm_params<f32x8>& p, const settings& /*unused*/) noexcept -> f32x8
    {
        return idm_accel_simd(gap, dv, speed, p);
    }
};

template <>
struct vector_kernel<const_accel> {
    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const f32x8 /*gap*/, const f32x8 /*dv*/, const f32x8 /*speed*/,
                                           const const_accel_params<f32x8>& p, const settings& /*unused*/) noexcept
        -> f32x8
    {
        return p.a0;
    }
};

template <>
struct vector_kernel<idm_step> {
    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                           const idm_params<f32x8>& p, const settings& s) noexcept -> f32x8
    {
        return idm_step_accel_simd<C>(gap, dv, speed, p, s);
    }
};

template <>
struct vector_kernel<fvdm> {
    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                           const fvdm_params<f32x8>& p, const settings& /*unused*/) noexcept -> f32x8
    {
        return fvdm_accel_simd(gap, dv, speed, p);
    }
};

template <>
struct vector_kernel<fvdm_r> {
    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                           const fvdm_r_params<f32x8>& p, const settings& /*unused*/) noexcept -> f32x8
    {
        const auto full = fvdm_params<f32x8>{p.alpha, f32x8{fvdm_r::lambda_fixed}, p.v_max, p.d_c};
        return fvdm_accel_simd(gap, dv, speed, full);
    }
};

template <>
struct vector_kernel<fvdm_r2> {
    template <comparison_policy C>
    [[nodiscard]] static auto acceleration(const f32x8 gap, const f32x8 dv, const f32x8 speed,
                                           const fvdm_r2_params<f32x8>& p, const settings& /*unused*/) noexcept
        -> f32x8
    {
        const auto full =
            fvdm_params<f32x8>{f32x8{fvdm_r2::alpha_fixed}, f32x8{fvdm_r2::lambda_fixed}, p.v_max, p.d_c};
        return fvdm_accel_simd(gap, dv, speed, full);
    }
};

template <>
struct vector_kernel<w99> {
    template <comparison_policy C>
    [[nodiscard]] static auto step(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                   const f32x8 a_leader, const f32x8 /*a_prev*/, const w99_params<f32x8>& p,
                                   const settings& /*unused*/, const f32x8 /*dt*/) noexcept -> f32x8
    {
        return w99_step_simd<C>(gap, dv, speed, v_leader, a_leader, p);
    }
};

template <>
struct vector_kernel<w99_blend> {
    // The speed difference's thresholds are blended over a tenth of the width.
    template <comparison_policy C>
    [[nodiscard]] static auto step(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                   const f32x8 a_leader, const f32x8 /*a_prev*/, const w99_params<f32x8>& p,
                                   const settings& s, const f32x8 /*dt*/) noexcept -> f32x8
    {
        const auto width = s.w99_blend_width;
        return w99_blend_step_simd<C>(gap, dv, speed, v_leader, a_leader, p, f32x8{width}, f32x8{0.1f * width},
                                      C::eq(width, 0.0f));
    }
};

template <>
struct vector_kernel<w99_chaudhari> {
    template <comparison_policy C>
    [[nodiscard]] static auto step(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                   const f32x8 a_leader, const f32x8 a_prev, const w99_params<f32x8>& p,
                                   const settings& /*unused*/, const f32x8 /*dt*/) noexcept -> f32x8
    {
        return w99_chaudhari_step_simd<C>(gap, dv, speed, v_leader, a_leader, a_prev, p);
    }
};

template <>
struct vector_kernel<w99_sumo> {
    template <comparison_policy C>
    [[nodiscard]] static auto step(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                   const f32x8 a_leader, const f32x8 a_prev, const w99_params_without_cc9<f32x8>& p,
                                   const settings& s, const f32x8 dt) noexcept -> f32x8
    {
        return w99_sumo_step_simd<C>(gap, dv, speed, v_leader, a_leader, a_prev, p, s, dt);
    }

    template <comparison_policy C>
    [[nodiscard]] static auto step_dt(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                      const f32x8 a_leader, const f32x8 a_prev,
                                      const w99_params_without_cc9<f32x8>& p, const settings& s,
                                      const f32x8 dt) noexcept -> f32x8
    {
        return w99_sumo_step_simd<C>(gap, dv, speed, v_leader, a_leader, a_prev, p, s, dt);
    }
};

template <>
struct vector_kernel<w99_sumo_blend> {
    template <comparison_policy C>
    [[nodiscard]] static auto step(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                   const f32x8 a_leader, const f32x8 a_prev, const w99_params_without_cc9<f32x8>& p,
                                   const settings& s, const f32x8 dt) noexcept -> f32x8
    {
        const auto width = s.w99_blend_width;
        const auto w = make_w99_sumo_blend_widths<C>(width, w99_sumo_blend::sign_scale<C>(width, s));
        return w99_sumo_blend_step_simd<C>(gap, dv, speed, v_leader, a_leader, a_prev, p, w, dt);
    }
};

// The parameters of model M with one vector in each lane.
template <class M>
using lane_params = typename M::template params<f32x8>;

template <class M>
concept vector_stateless_model = stateless_model<M>
    && requires(const f32x8 x, const lane_params<M>& p, const settings& s) {
    { vector_kernel<M>::template acceleration<plain>(x, x, x, p, s) } noexcept -> std::same_as<f32x8>;
};

template <class M>
concept vector_stateful_model = stateful_model<M>
    && requires(const f32x8 x, const lane_params<M>& p, const settings& s) {
    { vector_kernel<M>::template step<plain>(x, x, x, x, x, x, p, s, x) } noexcept -> std::same_as<f32x8>;
};

template <class M>
concept vector_model = vector_stateless_model<M> || vector_stateful_model<M>;

// ---------------------------------------------------------------------------------------------------------------------
// The replay
// ---------------------------------------------------------------------------------------------------------------------

// The followers of the lanes: position, in the precision of position.hpp, speed, and the previous acceleration, which
// only a model with memory reads.
struct lane_state {
    position_lanes x;
    f32x8 v;
    f32x8 a_prev;
};

// Every lane at the recorded first frame, with the memory seeded from the follower's recorded first acceleration.
[[nodiscard]] inline auto initial_lanes(const Episode& episode) noexcept -> lane_state
{
    return {
        .x = position_lanes_of(to_position(episode.frames[0].x_follower)),
        .v = f32x8{episode.frames[0].v_follower},
        .a_prev = f32x8{observed_initial_accel(episode)},
    };
}

// The simulated spacing at frame k less the recorded one.
[[nodiscard]] inline auto spacing_residual(const position_lanes x_sim, const Episode& episode,
                                           const std::size_t k) noexcept -> f32x8
{
    const auto s_sim = gap_lanes(to_position(episode.frames[k].x_leader), x_sim, episode.header.L_leader);
    return s_sim - f32x8{episode.frames[k].s_obs};
}

// The acceleration of model M at frame k of the replay, whose step is dt. A stateless model ignores the leader's
// acceleration, the memory and the step.
template <vector_model M, comparison_policy C>
[[nodiscard]] auto lane_acceleration(const f32x8 gap, const f32x8 dv, const f32x8 speed, const f32x8 v_leader,
                                     const Episode& episode, const std::size_t k, const f32x8 a_prev,
                                     const lane_params<M>& p, const settings& s, const f32x8 dt) noexcept -> f32x8
{
    if constexpr (vector_stateful_model<M>) {
        const auto a_leader = f32x8{observed_leader_accel(episode, k)};
        return vector_kernel<M>::template step<C>(gap, dv, speed, v_leader, a_leader, a_prev, p, s, dt);
    } else {
        return vector_kernel<M>::template acceleration<C>(gap, dv, speed, p, s);
    }
}

// The lanes moved from frame k to k + 1 by forward Euler over the frame interval dt: the position by the old speed, the
// speed to max(0, v + a dt). A model with memory keeps the acceleration as its state.
template <vector_model M, comparison_policy C>
[[nodiscard]] auto advance_frame(const lane_state& lane, const Episode& episode, const std::size_t k,
                                 const lane_params<M>& p, const settings& s) noexcept -> lane_state
{
    const auto dt = f32x8{frame_interval(episode)};
    const auto v_leader_k = f32x8{episode.frames[k].v_leader};
    const auto gap = gap_lanes(to_position(episode.frames[k].x_leader), lane.x, episode.header.L_leader);
    const auto dv = lane.v - v_leader_k;
    const auto acc = lane_acceleration<M, C>(gap, dv, lane.v, v_leader_k, episode, k, lane.a_prev, p, s, dt);
    return {
        .x = advance_lanes(lane.x, lane.v, dt),
        .v = simd::max(f32x8{0.0f}, lane.v + acc * dt),
        .a_prev = vector_stateful_model<M> ? acc : lane.a_prev,
    };
}

// Replays one episode with a parameter vector in each lane and returns each lane's root mean squared spacing error
// over all frames, the first included. The squares are summed with fused multiply-adds.
template <vector_model M, comparison_policy C = plain>
[[nodiscard]] auto replay_episode_simd(const Episode& episode, const std::span<const float> params_soa,
                                       const std::size_t n_active, const settings& s) noexcept -> lane_objectives
{
    const auto n = static_cast<std::size_t>(episode.header.n_frames);
    const auto p = load_lane_parameters<M::template params>(params_soa);
    auto lane = initial_lanes(episode);
    const auto err_0 = spacing_residual(lane.x, episode, 0);
    auto sum_sq = simd::fma(err_0, err_0, f32x8{0.0f});
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // In place: the lanes' state and running sum, the inner loop of the replay.
        lane = advance_frame<M, C>(lane, episode, k, p, s);
        const auto err = spacing_residual(lane.x, episode, k + 1);
        sum_sq = simd::fma(err, err, sum_sq);
    }
    return to_lane_objectives(simd::sqrt(sum_sq / f32x8{static_cast<float>(n)}), n_active);
}

} // namespace car_following
