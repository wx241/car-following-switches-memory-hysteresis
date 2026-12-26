// The traced copies of the kernels that contain comparisons, and the policies that tie each to its model.
//
// Each traced copy repeats its kernel's operations in the same order and records every atomic comparison: each part of
// an if condition, each conditional expression, and each minimum and maximum. Every evaluation also calls the
// library's kernel and compares the two results bit for bit, so a copy cannot drift from the kernel it describes.
//
// A policy names its kernel, the label its rows carry, an enumeration of its comparisons, and the table that describes
// each of them in the output files. Reflection checks that the enumeration and the table have the same length.
#pragma once

#include "switch_check_core.hpp"
#include "switch_check_places.hpp"

#include "car_following/episode.hpp"
#include "car_following/model.hpp"
#include "car_following/models/const_accel.hpp"
#include "car_following/models/fvdm.hpp"
#include "car_following/models/idm.hpp"
#include "car_following/models/idm_step.hpp"
#include "car_following/models/w99.hpp"
#include "car_following/models/w99_blend.hpp"
#include "car_following/models/w99_chaudhari.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/reflect.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <meta>
#include <string>
#include <string_view>

namespace switch_check {

// The settings the check runs with: the threshold model's width at zero, a hard switch, and SUMO's formulation with
// its memory.
inline constexpr cf::settings run_settings{};

// The frame rate of every episode the check reads, in frames per second, and the step of its step map, one frame. The
// check refuses an episode at any other rate.
inline constexpr std::int32_t frame_rate = cf::version_1_frame_rate;
inline constexpr float frame_step = cf::frame_interval_at<float>(frame_rate);

// ---------------------------------------------------------------------------------------------------------------------
// The base formulation of Wiedemann 99.
// ---------------------------------------------------------------------------------------------------------------------
struct W99Check {
    using kernel = cf::w99;
    using params = kernel::params<float>;
    static constexpr std::string_view label = "W99";
    static constexpr std::string_view id_prefix = "w99";

    enum id : std::size_t {
        slower_speed_min, free_gap_ge_sdx, dv_le_sdv, dv_lt_opdv, speed_le_limit, free_gap_gt_abx, closing_gap_ge_sdx,
        closing_far_max, inside_gap_gt_abx, dv_gt_cldv, closing_near_max, gap_gt_cc0, emergency_max,
        emergency_min, speed_floor_max, count
    };

    static constexpr std::array<ComparisonInfo, count> comparisons{{
        listed(id_prefix, slower_speed_min, place_of(w99_source, "std::min(speed, v_leader)"),
               "min(speed, v_leader): v_leader < speed", false),
        listed(id_prefix, free_gap_ge_sdx, place_of(w99_source, "C::ge(gap, sdx)", 0, 2), "gap >= sdx", false),
        listed(id_prefix, dv_le_sdv, place_of(w99_source, "C::le(dv, sdv)"), "dv <= sdv", false),
        listed(id_prefix, dv_lt_opdv, place_of(w99_source, "C::lt(dv, opdv)"), "dv < opdv", false),
        listed(id_prefix, speed_le_limit, place_of(w99_source, "C::le(speed, 22.22f)"), "speed <= 22.22", true),
        listed(id_prefix, free_gap_gt_abx, place_of(w99_source, "C::gt(gap, abx)", 0, 2), "gap > abx", false),
        listed(id_prefix, closing_gap_ge_sdx, place_of(w99_source, "C::ge(gap, sdx)", 1, 2), "gap >= sdx", false),
        listed(id_prefix, closing_far_max,
               place_of(w99_source, "std::max(-0.5f * dv * dv / (gap - abx), b_min)", 0, 2),
               "max(-0.5 dv dv / (gap - abx), b_min): first < b_min", false),
        listed(id_prefix, inside_gap_gt_abx, place_of(w99_source, "C::gt(gap, abx)", 1, 2), "gap > abx", false),
        listed(id_prefix, dv_gt_cldv, place_of(w99_source, "C::gt(dv, cldv)"), "dv > cldv", false),
        listed(id_prefix, closing_near_max,
               place_of(w99_source, "std::max(-0.5f * dv * dv / (gap - abx), b_min)", 1, 2),
               "max(-0.5 dv dv / (gap - abx), b_min): first < b_min", false),
        listed(id_prefix, gap_gt_cc0, place_of(w99_source, "C::gt(gap, p.cc0)"), "gap > cc0", false),
        listed(id_prefix, emergency_max,
               place_of(w99_source, "std::max(-0.5f * dv * dv / (gap - p.cc0) + a_leader, b_min)"),
               "max(-0.5 dv dv / (gap - cc0) + a_leader, b_min): first < b_min", false),
        listed(id_prefix, emergency_min, place_of(w99_source, "std::min(braking, -p.cc7)"),
               "min(braking, -cc7): -cc7 < braking", false),
        listed(id_prefix, speed_floor_max, place_of(w99_source, "std::max(r.acceleration, -speed / own_step)"),
               "max(acceleration, -speed / 0.1): first < second", false),
    }};

    struct thresholds {
        float abx, sdx, cldv, opdv, sdv, b_min;
    };

    // The thresholds of equations 1 to 6 and the floor of equation 13.
    template <cf::comparison_policy C>
    static auto thresholds_of(const float gap, const float speed, const float v_leader, const params& p,
                              Trace<C>& t) noexcept -> thresholds
    {
        const auto v_slow = t.min(slower_speed_min, speed, v_leader);
        const auto abx = p.cc0 + p.cc1 * v_slow;
        const auto sdx = abx + p.cc2;
        const auto k6 = p.cc6 / 17000.0f * (gap * gap);
        const auto cldv = p.cc5 + k6;
        const auto opdv = p.cc4 - k6;
        const auto sdv = p.cc5 - (gap - sdx) / p.cc3;
        const auto b_min = -10.0f + std::sqrt(speed);
        return {abx, sdx, cldv, opdv, sdv, b_min};
    }

    // Case 1, free driving.
    template <cf::comparison_policy C>
    static auto free_driving(const float gap, const float speed, const params& p, const thresholds& h,
                             Trace<C>& t) noexcept -> float
    {
        const auto b_max = t.le(speed_le_limit, speed, 22.22f) ? p.cc8 - (p.cc8 - p.cc9) * speed / 22.22f : p.cc9;
        return t.gt(free_gap_gt_abx, gap, h.abx) ? b_max : 0.0f;
    }

    // The gap below SDX, where the regime is closing, following or emergency.
    template <cf::comparison_policy C>
    static auto inside_sdx(const StepState& s, const float dv, const params& p, const thresholds& h,
                           Trace<C>& t) noexcept -> float
    {
        const auto gap = s.gap;
        if (t.gt(inside_gap_gt_abx, gap, h.abx)) {
            if (t.gt(dv_gt_cldv, dv, h.cldv)) {
                return t.max(closing_near_max, -0.5f * dv * dv / (gap - h.abx), h.b_min);
            }
            return 0.0f;
        }
        if (t.gt(gap_gt_cc0, gap, p.cc0)) {
            const auto braking = t.max(emergency_max, -0.5f * dv * dv / (gap - p.cc0) + s.a_leader, h.b_min);
            return t.min(emergency_min, braking, -p.cc7);
        }
        return h.b_min;
    }

    template <cf::comparison_policy C>
    static auto traced(const StepState& s, const float dv, const params& p, const cf::settings& /*unused*/,
                       Trace<C>& t) noexcept -> KernelOutput
    {
        const auto gap = s.gap;
        const auto h = thresholds_of(gap, s.speed, s.v_leader, p, t);
        // The || and && short-circuit as in the kernel, so a part that is not evaluated is not recorded as executed.
        const auto free = (t.ge(free_gap_ge_sdx, gap, h.sdx) && t.le(dv_le_sdv, dv, h.sdv))
                       || t.lt(dv_lt_opdv, dv, h.opdv);
        const auto acceleration = free ? free_driving(gap, s.speed, p, h, t)
                                  : t.ge(closing_gap_ge_sdx, gap, h.sdx)
                                      ? t.max(closing_far_max, -0.5f * dv * dv / (gap - h.abx), h.b_min)
                                      : inside_sdx(s, dv, p, h, t);
        return {t.max(speed_floor_max, acceleration, -s.speed / kernel::own_step), 0.0f};
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Wiedemann 99 in the equations of Chaudhari and colleagues.
// ---------------------------------------------------------------------------------------------------------------------
struct W99ChaudhariCheck {
    using kernel = cf::w99_chaudhari;
    using params = kernel::params<float>;
    static constexpr std::string_view label = "W99Chaudhari";
    static constexpr std::string_view id_prefix = "chaudhari";

    enum id : std::size_t {
        slower_speed_min, free_gap_ge_sdx, dv_le_sdv, dv_lt_opdv, speed_le_limit, free_gap_gt_abx, closing_gap_ge_sdx,
        closing_far_max, inside_gap_gt_abx, dv_gt_cldv, closing_near_max, a_prev_le_0, gap_gt_cc0, emergency_max,
        speed_floor_max, count
    };

    static constexpr std::array<ComparisonInfo, count> comparisons{{
        listed(id_prefix, slower_speed_min, place_of(w99_chaudhari_source, "std::min(speed, v_leader)"),
               "min(speed, v_leader): v_leader < speed", false),
        listed(id_prefix, free_gap_ge_sdx, place_of(w99_chaudhari_source, "C::ge(gap, sdx)", 0, 2), "gap >= sdx", false),
        listed(id_prefix, dv_le_sdv, place_of(w99_chaudhari_source, "C::le(dv, sdv)"), "dv <= sdv", false),
        listed(id_prefix, dv_lt_opdv, place_of(w99_chaudhari_source, "C::lt(dv, opdv)"), "dv < opdv", false),
        listed(id_prefix, speed_le_limit, place_of(w99_chaudhari_source, "C::le(speed, 22.22f)"), "speed <= 22.22", true),
        listed(id_prefix, free_gap_gt_abx, place_of(w99_chaudhari_source, "C::gt(gap, abx)", 0, 2), "gap > abx", false),
        listed(id_prefix, closing_gap_ge_sdx, place_of(w99_chaudhari_source, "C::ge(gap, sdx)", 1, 2), "gap >= sdx", false),
        listed(id_prefix, closing_far_max,
               place_of(w99_chaudhari_source, "std::max(-0.5f * dv * dv / (gap - abx), b_min)", 0, 2),
               "max(-0.5 dv dv / (gap - abx), b_min): first < b_min", false),
        listed(id_prefix, inside_gap_gt_abx, place_of(w99_chaudhari_source, "C::gt(gap, abx)", 1, 2), "gap > abx", false),
        listed(id_prefix, dv_gt_cldv, place_of(w99_chaudhari_source, "C::gt(dv, cldv)"), "dv > cldv", false),
        listed(id_prefix, closing_near_max,
               place_of(w99_chaudhari_source, "std::max(-0.5f * dv * dv / (gap - abx), b_min)", 1, 2),
               "max(-0.5 dv dv / (gap - abx), b_min): first < b_min", false),
        listed(id_prefix, a_prev_le_0, place_of(w99_chaudhari_source, "C::le(a_prev, 0.0f)"), "a_prev <= 0", false),
        listed(id_prefix, gap_gt_cc0, place_of(w99_chaudhari_source, "C::gt(gap, p.cc0)"), "gap > cc0", false),
        listed(id_prefix, emergency_max,
               place_of(w99_chaudhari_source, "std::max(-0.5f * dv * dv / (gap - p.cc0) + a_leader, b_min)"),
               "max(-0.5 dv dv / (gap - cc0) + a_leader, b_min): first < b_min", false),
        listed(id_prefix, speed_floor_max, place_of(w99_chaudhari_source, "std::max(r.acceleration, -speed / own_step)"),
               "max(acceleration, -speed / 0.1): first < second", false),
    }};

    struct thresholds {
        float abx, sdx, cldv, opdv, sdv, b_min;
    };

    // The thresholds of equations 1 to 6 and the floor of equation 13.
    template <cf::comparison_policy C>
    static auto thresholds_of(const float gap, const float speed, const float v_leader, const params& p,
                              Trace<C>& t) noexcept -> thresholds
    {
        const auto v_slow = t.min(slower_speed_min, speed, v_leader);
        const auto abx = p.cc0 + p.cc1 * v_slow;
        const auto sdx = abx + p.cc2;
        const auto k6 = p.cc6 / 17000.0f * (gap * gap);
        const auto cldv = p.cc5 + k6;
        const auto opdv = p.cc4 - k6;
        const auto sdv = p.cc5 - (gap - sdx) / p.cc3;
        const auto b_min = -10.0f + std::sqrt(speed);
        return {abx, sdx, cldv, opdv, sdv, b_min};
    }

    // Case 1, free driving.
    template <cf::comparison_policy C>
    static auto free_driving(const float gap, const float speed, const params& p, const thresholds& h,
                             Trace<C>& t) noexcept -> float
    {
        const auto b_max = t.le(speed_le_limit, speed, 22.22f) ? p.cc8 - (p.cc8 - p.cc9) * speed / 22.22f : p.cc9;
        return t.gt(free_gap_gt_abx, gap, h.abx) ? b_max : 0.0f;
    }

    // The gap below SDX, where the regime is closing, following or emergency.
    template <cf::comparison_policy C>
    static auto inside_sdx(const StepState& s, const float dv, const params& p, const thresholds& h,
                           Trace<C>& t) noexcept -> float
    {
        const auto gap = s.gap;
        if (t.gt(inside_gap_gt_abx, gap, h.abx)) {
            if (t.gt(dv_gt_cldv, dv, h.cldv)) {
                return t.max(closing_near_max, -0.5f * dv * dv / (gap - h.abx), h.b_min);
            }
            return t.le(a_prev_le_0, s.a_prev, 0.0f) ? -p.cc7 : p.cc7;
        }
        if (t.gt(gap_gt_cc0, gap, p.cc0)) {
            return t.max(emergency_max, -0.5f * dv * dv / (gap - p.cc0) + s.a_leader, h.b_min);
        }
        return h.b_min;
    }

    template <cf::comparison_policy C>
    static auto traced(const StepState& s, const float dv, const params& p, const cf::settings& /*unused*/,
                       Trace<C>& t) noexcept -> KernelOutput
    {
        const auto gap = s.gap;
        const auto h = thresholds_of(gap, s.speed, s.v_leader, p, t);
        // The || and && short-circuit as in the kernel, so a part that is not evaluated is not recorded as executed.
        const auto free = (t.ge(free_gap_ge_sdx, gap, h.sdx) && t.le(dv_le_sdv, dv, h.sdv))
                       || t.lt(dv_lt_opdv, dv, h.opdv);
        const auto acceleration = free ? free_driving(gap, s.speed, p, h, t)
                                  : t.ge(closing_gap_ge_sdx, gap, h.sdx)
                                      ? t.max(closing_far_max, -0.5f * dv * dv / (gap - h.abx), h.b_min)
                                      : inside_sdx(s, dv, p, h, t);
        // The kernel's step stores the acceleration it returns.
        const auto a = t.max(speed_floor_max, acceleration, -s.speed / kernel::own_step);
        return {a, a};
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Wiedemann 99 as SUMO implements it, with its memory, at the replay's step.
// ---------------------------------------------------------------------------------------------------------------------
struct W99SumoCheck {
    using kernel = cf::w99_sumo;
    using params = kernel::params<float>;
    static constexpr std::string_view label = "W99Sumo_memory";
    static constexpr std::string_view id_prefix = "sumo";

    enum id : std::size_t {
        thresholds_v_leader_gt_0, dvs_ge_0, a_leader_lt_1, slower_speed_max, speed_gt_0,
        v_leader_gt_cc5, emergency_dvs_lt_sdvo, gap_le_sdxc, collision, emergency_v_leader_gt_0, dvs_lt_0,
        gap_gt_cc0, approach_far_min, approach_near_min, a_gt_minus_cc7, emergency_floor_max, dvs_lt_sdvc,
        gap_lt_sdxv, following_dvs_lt_sdvo, following_gap_lt_sdxo, memoryless, dvs_gt_0, a_prev_le_0,
        held_negative_min, held_positive_max, gap_gt_sdxc, speed_cap, free_gap_lt_sdxo, free_min, cc8_min,
        v0_min, emergency_decel_max, speed_floor_max, count
    };

    static constexpr std::array<ComparisonInfo, count> comparisons{{
        listed(id_prefix, thresholds_v_leader_gt_0, place_of(w99_sumo_source, "C::gt(v_leader, 0.0f)", 0, 2), "v_leader > 0", false),
        listed(id_prefix, dvs_ge_0, place_of(w99_sumo_source, "C::ge(dvs, 0.0f)"), "dvs >= 0", false),
        listed(id_prefix, a_leader_lt_1, place_of(w99_sumo_source, "C::lt(a_leader, 1.0f)"), "a_leader < 1", false),
        listed(id_prefix, slower_speed_max, place_of(w99_sumo_source, "std::max(0.0f, v_slower)"), "max(0, v_slower): 0 < v_slower",
               false),
        listed(id_prefix, speed_gt_0, place_of(w99_sumo_source, "C::gt(speed, 0.0f)"), "speed > 0", false),
        listed(id_prefix, v_leader_gt_cc5, place_of(w99_sumo_source, "C::gt(v_leader, p.cc5)"), "v_leader > cc5", false),
        listed(id_prefix, emergency_dvs_lt_sdvo, place_of(w99_sumo_source, "C::lt(dvs, t.sdvo)", 0, 2), "dvs < sdvo", false),
        listed(id_prefix, gap_le_sdxc, place_of(w99_sumo_source, "C::le(gap, t.sdxc)"), "gap <= sdxc", false),
        listed(id_prefix, collision, place_of(w99_sumo_source, "C::lt(gap - speed * step_dt, p.cc0 * collision_min_gap_factor)"),
               "gap - speed dt < cc0 * 0.1", false),
        listed(id_prefix, emergency_v_leader_gt_0, place_of(w99_sumo_source, "C::gt(v_leader, 0.0f)", 1, 2), "v_leader > 0", false),
        listed(id_prefix, dvs_lt_0, place_of(w99_sumo_source, "C::lt(dvs, 0.0f)"), "dvs < 0", false),
        listed(id_prefix, gap_gt_cc0, place_of(w99_sumo_source, "C::gt(gap, p.cc0)"), "gap > cc0", false),
        listed(id_prefix, approach_far_min, place_of(w99_sumo_source, "std::min(a_leader + dvs * dvs / (p.cc0 - gap), 0.0f)"),
               "min(a_leader + dvs dvs / (cc0 - gap), 0): 0 < first", false),
        listed(id_prefix, approach_near_min, place_of(w99_sumo_source, "std::min(a_leader + 0.5f * (dvs - sdvo), 0.0f)"),
               "min(a_leader + 0.5 (dvs - sdvo), 0): 0 < first", false),
        listed(id_prefix, a_gt_minus_cc7, place_of(w99_sumo_source, "C::gt(a, -p.cc7)"), "a > -cc7", false),
        listed(id_prefix, emergency_floor_max, place_of(w99_sumo_source, "std::max(a, -10.0f + 0.5f * std::sqrt(speed))"),
               "max(a, -10 + 0.5 sqrt(speed)): a < second", false),
        listed(id_prefix, dvs_lt_sdvc, place_of(w99_sumo_source, "C::lt(dvs, t.sdvc)"), "dvs < sdvc", false),
        listed(id_prefix, gap_lt_sdxv, place_of(w99_sumo_source, "C::lt(gap, t.sdxv)"), "gap < sdxv", false),
        listed(id_prefix, following_dvs_lt_sdvo, place_of(w99_sumo_source, "C::lt(dvs, t.sdvo)", 1, 2), "dvs < sdvo", false),
        listed(id_prefix, following_gap_lt_sdxo, place_of(w99_sumo_source, "C::lt(gap, t.sdxo)"), "gap < sdxo", false),
        listed(id_prefix, memoryless, place_of(w99_sumo_source, "if (s.w99_sumo_memoryless)"),
               "w99_sumo_memoryless is set (a setting, false in this check)", true),
        listed(id_prefix, dvs_gt_0, place_of(w99_sumo_source, "C::gt(dvs, 0.0f)"), "dvs > 0 (memoryless variant only)", true),
        listed(id_prefix, a_prev_le_0, place_of(w99_sumo_source, "C::le(a_prev, 0.0f)"), "a_prev <= 0", false),
        listed(id_prefix, held_negative_min, place_of(w99_sumo_source, "std::min(a_prev, -p.cc7)"), "min(a_prev, -cc7): -cc7 < a_prev",
               false),
        listed(id_prefix, held_positive_max, place_of(w99_sumo_source, "std::max(a_prev, p.cc7)"), "max(a_prev, cc7): a_prev < cc7",
               false),
        listed(id_prefix, gap_gt_sdxc, place_of(w99_sumo_source, "C::gt(gap, sdxc)"), "gap > sdxc", false),
        listed(id_prefix, speed_cap, place_of(w99_sumo_source, "std::min(speed, 22.22f)"), "min(speed, 22.22): 22.22 < speed",
               true),
        listed(id_prefix, free_gap_lt_sdxo, place_of(w99_sumo_source, "C::lt(gap, sdxo)"), "gap < sdxo", false),
        listed(id_prefix, free_min, place_of(w99_sumo_source, "std::min(dvs * dvs / (sdxo - gap), a_max)"),
               "min(dvs dvs / (sdxo - gap), a_max): a_max < first", false),
        listed(id_prefix, cc8_min, place_of(w99_sumo_source, "std::min(a, p.cc8)"), "min(a, cc8): cc8 < a", false),
        listed(id_prefix, v0_min, place_of(w99_sumo_source, "std::min(a, (v0 - speed) / step_dt)"),
               "min(a, (v0 - speed) / dt): second < a", true),
        listed(id_prefix, emergency_decel_max, place_of(w99_sumo_source, "std::max(a, -emergency_decel)"), "max(a, -9): a < -9", false),
        listed(id_prefix, speed_floor_max, place_of(w99_sumo_source, "std::max(a, -speed / step_dt)"),
               "max(a, -speed / dt): a < second", false),
    }};

    // The step of the replay.
    static constexpr float step_dt = frame_step;

    struct thresholds {
        float sdxc, sdxo, sdxv, sdv, sdvc, sdvo;
    };

    // SUMO's computeThresholds.
    template <cf::comparison_policy C>
    static auto thresholds_of(const StepState& s, const float dvs, const params& p, Trace<C>& t) noexcept -> thresholds
    {
        const auto slower = [&] {
            return (t.ge(dvs_ge_0, dvs, 0.0f) || t.lt(a_leader_lt_1, s.a_leader, 1.0f)) ? s.speed : s.v_leader;
        };
        const auto sdxc = t.gt(thresholds_v_leader_gt_0, s.v_leader, 0.0f)
                            ? p.cc0 + p.cc1 * t.max(slower_speed_max, 0.0f, slower())
                            : p.cc0;
        const auto sdxo = sdxc + p.cc2;
        const auto sdxv = sdxo + p.cc3 * (dvs - p.cc4);
        const auto sdv = p.cc6 * s.gap * s.gap / 10000.0f;
        const auto sdvc = t.gt(speed_gt_0, s.speed, 0.0f) ? p.cc4 - sdv : 0.0f;
        const auto sdvo = t.gt(v_leader_gt_cc5, s.v_leader, p.cc5) ? sdv + p.cc5 : sdv;
        return {sdxc, sdxo, sdxv, sdv, sdvc, sdvo};
    }

    // The leader's part of the regime that decelerates to increase the distance.
    template <cf::comparison_policy C>
    static auto emergency_behind_moving_leader(const StepState& s, const float dvs, const float a, const params& p,
                                               const thresholds& h, Trace<C>& t) noexcept -> float
    {
        const auto approach = !t.lt(dvs_lt_0, dvs, 0.0f) ? a
                              : t.gt(gap_gt_cc0, s.gap, p.cc0)
                                  ? t.min(approach_far_min, s.a_leader + dvs * dvs / (p.cc0 - s.gap), 0.0f)
                                  : t.min(approach_near_min, s.a_leader + 0.5f * (dvs - h.sdvo), 0.0f);
        return t.gt(a_gt_minus_cc7, approach, -p.cc7)
                 ? -p.cc7
                 : t.max(emergency_floor_max, approach, -10.0f + 0.5f * std::sqrt(s.speed));
    }

    // The regime that decelerates to increase the distance.
    template <cf::comparison_policy C>
    static auto emergency(const StepState& s, const float dvs, const params& p, const thresholds& h,
                          Trace<C>& t) noexcept -> float
    {
        const auto collision_a =
            t.lt(collision, s.gap - s.speed * step_dt, p.cc0 * kernel::collision_min_gap_factor) ? -s.speed / step_dt
                                                                                                 : 0.0f;
        return t.gt(emergency_v_leader_gt_0, s.v_leader, 0.0f)
                 ? emergency_behind_moving_leader(s, dvs, collision_a, p, h, t)
                 : collision_a;
    }

    // The regime that keeps the distance, with the memory switch read from the settings as the kernel reads it.
    template <cf::comparison_policy C>
    static auto following(const float dvs, const float a_prev, const float cc7, const cf::settings& set,
                          Trace<C>& t) noexcept -> float
    {
        if (t.record(memoryless, set.w99_sumo_memoryless)) {
            return t.gt(dvs_gt_0, dvs, 0.0f) ? cc7 : -cc7;
        }
        return t.le(a_prev_le_0, a_prev, 0.0f) ? t.min(held_negative_min, a_prev, -cc7)
                                                  : t.max(held_positive_max, a_prev, cc7);
    }

    // Free driving.
    template <cf::comparison_policy C>
    static auto free_driving(const StepState& s, const float dvs, const float cc8, const thresholds& h,
                             Trace<C>& t) noexcept -> float
    {
        if (!t.gt(gap_gt_sdxc, s.gap, h.sdxc)) {
            return 0.0f;
        }
        const auto a_max = cc8 + kernel::cc9_fixed * t.min(speed_cap, s.speed, 22.22f) + 0.5f;
        return t.lt(free_gap_lt_sdxo, s.gap, h.sdxo) ? t.min(free_min, dvs * dvs / (h.sdxo - s.gap), a_max) : a_max;
    }

    // SUMO's finalizeSpeed.
    template <cf::comparison_policy C>
    static auto finalize(const float a, const float speed, const float cc8, Trace<C>& t) noexcept -> float
    {
        const auto a1 = t.min(cc8_min, a, cc8);
        const auto a2 = t.min(v0_min, a1, (kernel::v0 - speed) / step_dt);
        const auto a3 = t.max(emergency_decel_max, a2, -kernel::emergency_decel);
        return t.max(speed_floor_max, a3, -speed / step_dt);
    }

    // The regime, with the short-circuit of each && as in the kernel.
    template <cf::comparison_policy C>
    static auto regime_acceleration(const StepState& s, const float dvs, const params& p, const cf::settings& set,
                                    const thresholds& h, Trace<C>& t) noexcept -> float
    {
        if (t.lt(emergency_dvs_lt_sdvo, dvs, h.sdvo) && t.le(gap_le_sdxc, s.gap, h.sdxc)) {
            return emergency(s, dvs, p, h, t);
        }
        if (t.lt(dvs_lt_sdvc, dvs, h.sdvc) && t.lt(gap_lt_sdxv, s.gap, h.sdxv)) {
            return 0.5f * dvs * dvs / (h.sdxc - s.gap - 0.1f);
        }
        if (t.lt(following_dvs_lt_sdvo, dvs, h.sdvo) && t.lt(following_gap_lt_sdxo, s.gap, h.sdxo)) {
            return following(dvs, s.a_prev, p.cc7, set, t);
        }
        return free_driving(s, dvs, p.cc8, h, t);
    }

    template <cf::comparison_policy C>
    static auto traced(const StepState& s, const float dv, const params& p, const cf::settings& set,
                       Trace<C>& t) noexcept -> KernelOutput
    {
        const auto dvs = -dv;
        const auto h = thresholds_of(s, dvs, p, t);
        // The kernel's step stores the acceleration it returns.
        const auto result = finalize(regime_acceleration(s, dvs, p, set, h, t), s.speed, p.cc8, t);
        return {result, result};
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The intelligent driver model with one switch, run with its width at zero.
// ---------------------------------------------------------------------------------------------------------------------
struct IDMStepCheck {
    using kernel = cf::idm_step;
    using params = kernel::params<float>;
    static constexpr std::string_view label = "IDMStep_0.00";
    static constexpr std::string_view id_prefix = "idm_step";

    enum id : std::size_t { width_eq_0, gap_lt_s_star, count };

    static constexpr std::array<ComparisonInfo, count> comparisons{{
        listed(id_prefix, width_eq_0, place_of(idm_step_source, "C::eq(h, 0.0f)"),
               "idm_step_width == 0 (a setting, zero in this check)", true),
        listed(id_prefix, gap_lt_s_star, place_of(idm_step_source, "C::lt(gap, s_star)"), "gap < s_star", false),
    }};

    template <cf::comparison_policy C>
    static auto traced(const StepState& s, const float dv, const params& p, const cf::settings& set,
                       Trace<C>& t) noexcept -> KernelOutput
    {
        const auto s_star = cf::idm::desired_gap(dv, s.speed, p);
        const auto h = set.idm_step_width;
        // The gate is kept so that the copy stays the kernel's, although the check runs with the width at zero.
        const auto inside = t.eq(width_eq_0, h, 0.0f) ? (t.lt(gap_lt_s_star, s.gap, s_star) ? 1.0f : 0.0f)
                                                      : cf::w99_gate((s_star - s.gap) / h);
        // The intelligent driver model's own kernel has no comparison, so it is called.
        return {cf::idm::acceleration<C>(s.gap, dv, s.speed, p, set) - kernel::jump * inside, 0.0f};
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// A control: a model whose kernel has no comparison. Its trace holds only the clamp at zero.
// ---------------------------------------------------------------------------------------------------------------------
template <cf::stateless_model K>
struct ControlCheck {
    using kernel = K;
    using params = typename K::template params<float>;
    static constexpr std::string_view label = K::name;
    static constexpr std::string_view id_prefix = K::name;

    enum id : std::size_t { count };

    static constexpr std::array<ComparisonInfo, 0> comparisons{};

    template <cf::comparison_policy C>
    static auto traced(const StepState& s, const float dv, const params& p, const cf::settings& set,
                       Trace<C>& /*unused*/) noexcept -> KernelOutput
    {
        return {K::template acceleration<C>(s.gap, dv, s.speed, p, set), 0.0f};
    }
};

using IDMControl = ControlCheck<cf::idm>;
using FVDMControl = ControlCheck<cf::fvdm>;
using ConstAccelControl = ControlCheck<cf::const_accel>;

// ---------------------------------------------------------------------------------------------------------------------
// The generic layer over the model policies.
// ---------------------------------------------------------------------------------------------------------------------

// The number of comparisons an enumeration lists, its last enumerator being the count.
template <class E>
consteval auto listed_comparisons() -> std::size_t
{
    return std::meta::enumerators_of(^^E).size() - 1;
}

// Whether row k of a model's table carries the identifier of enumerator k, so that the rows follow the enumeration.
template <class M>
consteval auto rows_follow_enumeration() -> bool
{
    for (std::size_t k = 0; k < M::comparisons.size(); ++k) {
        const auto expected = std::string{M::id_prefix} + "."
                            + std::string{std::meta::identifier_of(std::meta::enumerators_of(^^typename M::id)[k])};
        if (M::comparisons[k].id != expected) {
            return false;
        }
    }
    return true;
}

template <class M>
concept CheckedModel = cf::model<typename M::kernel>
    && (M::comparisons.size() + 1 <= max_comparisons)
    && (listed_comparisons<typename M::id>() == M::comparisons.size())
    && rows_follow_enumeration<M>()
    && requires(const StepState& s, float dv, const typename M::params& p, const cf::settings& set,
                Trace<cf::plain>& t) {
           { M::template traced<cf::plain>(s, dv, p, set, t) } noexcept -> std::same_as<KernelOutput>;
       };

template <CheckedModel M>
inline constexpr std::size_t param_count_v = cf::parameter_count<M::kernel::template params>;

// Whether the kernel stores an acceleration from step to step. A model that takes a step with an empty state does not.
template <CheckedModel M>
inline constexpr bool stateful_v = cf::stateful_model<typename M::kernel>
    && requires(const typename M::kernel::state& st) { st.a_prev; };

template <CheckedModel M>
inline constexpr auto param_names_v = cf::parameter_names<M::kernel::template params>;

template <CheckedModel M>
inline constexpr auto bounds_v = cf::parameter_bounds<M::kernel::template params>;

// The clamp at zero of the replay is the last comparison of every model's list.
template <CheckedModel M>
inline constexpr std::size_t clamp_id_v = M::comparisons.size();

inline constexpr ComparisonInfo clamp_info =
    listed("replay.speed_clamp", place_of(replay_source, "std::max(0.0f, result.v_sim[k] + a_k * dt)"),
           "max(0, speed + a dt): 0 < speed + a dt", false);

template <CheckedModel M>
consteval auto all_comparisons() -> std::array<ComparisonInfo, M::comparisons.size() + 1>
{
    auto out = std::array<ComparisonInfo, M::comparisons.size() + 1>{};
    std::ranges::copy(M::comparisons, out.begin());
    out.back() = clamp_info;
    return out;
}

// Where a point came from: the episode and frame of its state, or -1 for a synthetic state.
struct Origin {
    int episode_id{-1};
    int frame{-1};
};

template <CheckedModel M>
struct ModelPoint {
    StepState state;
    std::array<float, param_count_v<M>> params;
    Origin origin;
};

// The library's kernel, called as the replay calls it.
template <CheckedModel M>
auto real_kernel(const StepState& s, const float dv, const typename M::params& p, const cf::settings& set) noexcept
    -> KernelOutput
{
    using K = typename M::kernel;
    if constexpr (cf::stateful_model<K>) {
        auto state = K::initial_state(s.a_prev);  // The kernel's step writes into its state.
        const auto a =
            K::template step<cf::plain>(s.gap, dv, s.speed, s.v_leader, s.a_leader, state, p, set, frame_step);
        if constexpr (stateful_v<M>) {
            return {a, state.a_prev};
        } else {
            return {a, 0.0f};
        }
    } else {
        return {K::template acceleration<cf::plain>(s.gap, dv, s.speed, p, set), 0.0f};
    }
}

// One frame of the step map at dt = 0.1 s, as the scalar replay takes it: the speed difference, the kernel and the
// clamp of the next speed at zero.
template <CheckedModel M, cf::comparison_policy C = cf::plain>
auto evaluate(const ModelPoint<M>& point, const cf::settings& set) noexcept -> Evaluation
{
    auto trace = Trace<C>{};
    const auto params = cf::make_parameters<M::kernel::template params, float>(point.params);
    const auto& s = point.state;
    const auto dv = s.speed - s.v_leader;
    const auto copy = M::template traced<C>(s, dv, params, set, trace);
    const auto real = real_kernel<M>(s, dv, params, set);
    const auto v_next = trace.max(clamp_id_v<M>, 0.0f, s.speed + real.acceleration * frame_step);
    return {trace.signature(), {v_next, real.stored, real.acceleration}, same_bits(copy, real)};
}

} // namespace switch_check
