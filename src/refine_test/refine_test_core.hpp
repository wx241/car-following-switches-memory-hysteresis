// The model, the grid and the curves of the refinement test.
//
// The test follows the objective of SUMO's formulation of Wiedemann 99 along two of its parameters, cc3 and cc4, as
// the replay's step is refined over five step counts per frame, 1 to 16 or 3 to 48, on episodes at 10 or 30 frames per
// second. It does so with the model's memory on and off, in a main arm, which runs the kernel at the sub-step, and in a
// held arm, which runs the kernel's own terms at the model's own step of 0.1 s while the replay integrates at the
// sub-step. Every other parameter sits at the midpoint of its box and the error model's parameters z1 and z2 at zero.
// A second design follows cc4 in the main arm under two scores of one replay: the objective on the speed and the root
// mean squared error of the spacing.
//
// Along each curve the program records where the score changes. Since the score is a step function of the parameter,
// a row at each change keeps the whole curve.
#pragma once

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/model.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_substep_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace refine {

namespace fs = std::filesystem;
namespace cf = car_following;
using cf::Episode;

using Error = std::string;
template <class T>
using Result = std::expected<T, Error>;

// ---------------------------------------------------------------------------------------------------------------------
// The constants of the test
// ---------------------------------------------------------------------------------------------------------------------

// The frame rates of the episodes a run may read, in frames per second. Every episode of a run has one rate.
inline constexpr std::array<std::int32_t, 2> run_rates{10, 30};

// The rate at which the objective is scored: one residual every 0.1 s, every frame at 10 Hz and every third at 30 Hz.
inline constexpr std::int32_t scoring_rate = 10;
static_assert(std::ranges::all_of(run_rates, [](const std::int32_t r) { return r % scoring_rate == 0; }));

// The order of the correlated error sequence. Its two parameters z1 and z2 are zero.
inline constexpr std::size_t ar_order = 2;

// At k steps per frame and r frames per second a curve has base_intervals k r / 10 intervals, so that the grids of a
// 10 Hz run at 3k steps and of a 30 Hz run at k steps are the same.
inline constexpr std::size_t base_intervals = 8000;

// The two lists of step counts. Each has five entries, in increasing order; the second is allowed at 10 Hz only, where
// its steps are those of the first list at 30 Hz.
enum class StepList : std::uint8_t { from_one, from_three };

inline constexpr std::size_t step_list_size = 5;
inline constexpr std::array<std::array<std::size_t, step_list_size>, 2> step_lists{{{1, 2, 4, 8, 16},
                                                                                     {3, 6, 12, 24, 48}}};
static_assert(std::ranges::all_of(step_lists, [](const auto& l) { return std::ranges::is_sorted(l); }));
static_assert(step_lists[0].front() == 1 && step_lists[1].front() == 3);

[[nodiscard]] constexpr auto step_list_name(const StepList l) noexcept -> std::string_view
{
    return (l == StepList::from_one) ? "1-16" : "3-48";
}

// The scale of a run: the frame rate of its episodes and its list of step counts. Everything that counts frames or
// steps follows from it. At 10 Hz with the list 1 to 16 the stride is one frame, a curve at k steps has 8,000 k
// intervals, and the common points are every k-th point.
struct Scale {
    std::int32_t rate{scoring_rate};
    StepList list{StepList::from_one};

    // The step count at a place in the list.
    [[nodiscard]] constexpr auto k(const std::size_t slot) const noexcept -> std::size_t
    {
        return step_lists[static_cast<std::size_t>(list)][slot];
    }

    // The scoring stride in frames: rate / 10, so that one residual is scored every 0.1 s.
    [[nodiscard]] constexpr auto stride() const noexcept -> std::size_t
    {
        return static_cast<std::size_t>(rate / scoring_rate);
    }

    // The number of intervals of a curve at the step count of a place: base k r / 10, in integers.
    [[nodiscard]] constexpr auto intervals(const std::size_t base, const std::size_t slot) const noexcept -> std::size_t
    {
        return base * k(slot) * stride();
    }

    // The distance in points between neighbouring common points, the points of the grid of a 10 Hz run at one step per
    // frame, which every grid contains: k r / 10.
    [[nodiscard]] constexpr auto common_stride(const std::size_t slot) const noexcept -> std::size_t
    {
        return k(slot) * stride();
    }

    // The replay's step h at the step count of a place, in seconds: the frame interval over k, in single precision.
    [[nodiscard]] constexpr auto step(const std::size_t slot) const noexcept -> float
    {
        return cf::frame_interval_at<float>(rate) / static_cast<float>(k(slot));
    }
};

inline constexpr Scale ten_hz_scale{};

static_assert(ten_hz_scale.stride() == 1 && ten_hz_scale.k(0) == 1 && ten_hz_scale.k(4) == 16
              && ten_hz_scale.intervals(base_intervals, 0) == 8000 && ten_hz_scale.common_stride(3) == 8);
static_assert(Scale{30, StepList::from_one}.stride() == 3
              && Scale{30, StepList::from_one}.intervals(base_intervals, 0)
                     == Scale{10, StepList::from_three}.intervals(base_intervals, 0)
              && Scale{30, StepList::from_one}.intervals(base_intervals, 4) == 384000);
static_assert(std::bit_cast<std::uint32_t>(Scale{30, StepList::from_one}.step(2))
              == std::bit_cast<std::uint32_t>(Scale{10, StepList::from_three}.step(2)));

// The scale of a run at a rate with a list, or why the two cannot run together.
[[nodiscard]] inline auto run_scale(const std::int32_t rate, const StepList list) -> std::expected<Scale, std::string>
{
    if (!std::ranges::contains(run_rates, rate)) {
        return std::unexpected(std::format("the episodes are sampled at {} frames per second, and a run takes 10 or 30",
                                           rate));
    }
    if (list == StepList::from_three && rate != scoring_rate) {
        return std::unexpected(std::format("the step counts 3 to 48 run at 10 frames per second only, and the episodes "
                                           "are sampled at {}",
                                           rate));
    }
    return Scale{rate, list};
}

// A parameter vector of the SUMO formulation followed by z1 and z2, the layout the scalar replay reads.
inline constexpr std::size_t model_param_count = cf::parameter_count<cf::w99_sumo::params>;
inline constexpr std::size_t point_size = model_param_count + ar_order;
using Point = std::array<float, point_size>;

// The two parameters scanned.
struct ParamSpec {
    std::size_t index;
    std::string_view name;
};

inline constexpr std::array scanned_params{ParamSpec{3, "cc3"}, ParamSpec{4, "cc4"}};
static_assert(std::ranges::all_of(scanned_params, [](const ParamSpec& p) {
    return cf::parameter_names<cf::w99_sumo::params>[p.index] == p.name;
}));

// ---------------------------------------------------------------------------------------------------------------------
// The arms and the memory
// ---------------------------------------------------------------------------------------------------------------------

// The main arm runs the kernel as the replay calls it, at the sub-step. The held arm runs the model below, which calls
// the kernel with the model's own step of 0.1 s.
enum class Arm : std::uint8_t { main, held };

// Whether the SUMO formulation holds its previous acceleration in its regime of following.
enum class Memory : std::uint8_t { on, off };

inline constexpr std::array arms{Arm::main, Arm::held};
inline constexpr std::array memories{Memory::on, Memory::off};

[[nodiscard]] constexpr auto arm_name(const Arm a) noexcept -> std::string_view
{
    return (a == Arm::main) ? "main" : "held";
}

[[nodiscard]] constexpr auto memory_name(const Memory m) noexcept -> std::string_view
{
    return (m == Memory::on) ? "on" : "off";
}

// The settings of the kernels with the memory on or off at a scale. Each curve is computed with the settings of its
// memory, and the scoring stride is the scale's.
[[nodiscard]] constexpr auto run_settings(const Memory m, const Scale& scale) noexcept -> cf::settings
{
    return cf::settings{.w99_sumo_memoryless = (m == Memory::off), .ar_residual_stride = scale.stride()};
}

// The score of a curve: the objective on the speed, or the root mean squared error of the spacing of the same replay.
enum class Score : std::uint8_t { speed, spacing };

[[nodiscard]] constexpr auto score_name(const Score s) noexcept -> std::string_view
{
    return (s == Score::speed) ? "speed" : "spacing";
}

// One curve of an episode: the parameter, the arm, the memory, the step count and the score. The parameter and the
// step count are places in scanned_params and in the run's list of step counts.
struct CurveKey {
    std::size_t param_slot;
    Arm arm;
    Memory memory;
    std::size_t k_slot;
    Score score{Score::speed};

    [[nodiscard]] constexpr auto k(const Scale& scale) const noexcept -> std::size_t
    {
        return scale.k(k_slot);
    }

    [[nodiscard]] constexpr auto param() const noexcept -> const ParamSpec&
    {
        return scanned_params[param_slot];
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The designs
// ---------------------------------------------------------------------------------------------------------------------

// A design names the curves the program computes for each episode: the parameters scanned, as places in
// scanned_params, the arms, and the scores, each in the order of the rows. Every design runs both settings of the
// memory and every step count. Models gives the model of each arm, indexed by Arm.
template <class D>
concept curve_design = requires {
    { D::name } -> std::convertible_to<std::string_view>;
    D::param_slots.size();
    D::arms.size();
    D::scores.size();
    typename D::models;
} && D::param_slots.size() > 0 && D::arms.size() > 0 && D::scores.size() > 0;

// The number of curves of one episode under design D.
template <curve_design D>
inline constexpr std::size_t curves_per_episode =
    D::param_slots.size() * D::arms.size() * memories.size() * step_list_size * D::scores.size();

// The curve at a place in the order in which the rows are written: by parameter, then arm, then memory (on before off),
// then step count, then score. The curves of one replay, which differ only in their score, are neighbours.
template <curve_design D>
[[nodiscard]] constexpr auto key_at(const std::size_t i) noexcept -> CurveKey
{
    const auto n_scores = D::scores.size();
    const auto score_slot = i % n_scores;
    const auto k_slot = (i / n_scores) % step_list_size;
    const auto memory_slot = (i / (n_scores * step_list_size)) % memories.size();
    const auto arm_slot = (i / (n_scores * step_list_size * memories.size())) % D::arms.size();
    const auto param_place = i / (n_scores * step_list_size * memories.size() * D::arms.size());
    return CurveKey{D::param_slots[param_place], D::arms[arm_slot], memories[memory_slot], k_slot,
                    D::scores[score_slot]};
}

// Every curve of one episode under design D, in the order of the rows. Within an episode the rows follow this array,
// and the episodes follow their identifiers.
template <curve_design D>
inline constexpr auto curve_keys = [] consteval {
    auto keys = std::array<CurveKey, curves_per_episode<D>>{};
    std::ranges::generate(keys, [i = std::size_t{0}] mutable { return key_at<D>(i++); });
    return keys;
}();

// The place of a curve's score in its design's scores: 0 for the first curve of a replay.
template <curve_design D>
[[nodiscard]] constexpr auto score_slot(const std::size_t i) noexcept -> std::size_t
{
    return i % D::scores.size();
}

// ---------------------------------------------------------------------------------------------------------------------
// The held arm's model
// ---------------------------------------------------------------------------------------------------------------------

// SUMO's formulation with its step held at the model's own step of 0.1 s, `w99_sumo::own_step`. It forwards every call
// to the kernel, but passes the model's own step in place of the sub-step h the replay gives, so the collision guard
// and the bounds, which divide by the step, keep the surfaces they have at one step per frame of 0.1 s. The replay
// still integrates with h and still interpolates the leader within the frame. The state is the kernel's own, so the
// acceleration it stores is the one the regime of following reads.
struct held_w99_sumo {
    template <class V>
    using params = cf::w99_sumo::params<V>;
    using state = cf::w99_sumo::state;
    static constexpr std::string_view name = "W99SumoHeldStep";

    [[nodiscard]] static auto initial_state(const float a0) noexcept -> state
    {
        return cf::w99_sumo::initial_state(a0);
    }

    // The last argument is the sub-step the replay passes. It is ignored on purpose.
    template <cf::comparison_policy C>
    [[nodiscard]] static auto step(const float gap, const float dv, const float speed, const float v_leader,
                                   const float a_leader, state& st, const params<float>& p, const cf::settings& s,
                                   [[maybe_unused]] const float step_dt) noexcept -> float
    {
        return cf::w99_sumo::step<C>(gap, dv, speed, v_leader, a_leader, st, p, s, cf::w99_sumo::own_step);
    }
};

static_assert(cf::stateful_model<held_w99_sumo> && !cf::stateless_model<held_w99_sumo>);
static_assert(std::is_same_v<held_w99_sumo::state, cf::w99_sumo::state>);
static_assert(std::is_same_v<held_w99_sumo::params<float>, cf::w99_sumo::params<float>>);
static_assert(held_w99_sumo::name != cf::w99_sumo::name);

// The models of the arms, in the order of Arm, so that an arm indexes the pack.
template <cf::model... Ms>
struct model_list {
    static constexpr std::size_t size = sizeof...(Ms);

    template <std::size_t I>
    using at = Ms...[I];
};

using arm_models = model_list<cf::w99_sumo, held_w99_sumo>;
static_assert(arm_models::size == arms.size());
static_assert(std::is_same_v<arm_models::at<static_cast<std::size_t>(Arm::main)>, cf::w99_sumo>);
static_assert(std::is_same_v<arm_models::at<static_cast<std::size_t>(Arm::held)>, held_w99_sumo>);

// Calls f with std::type_identity of the arm's model in Models, so each curve is evaluated by the model's own type and
// no virtual call enters the replay.
template <class Models, class F>
[[nodiscard]] auto visit_arm(const Arm arm, F&& f)
    -> std::invoke_result_t<F, std::type_identity<typename Models::template at<0>>>
{
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0}, Models::size))) {
        if (static_cast<std::size_t>(arm) == i) {
            return std::forward<F>(f)(std::type_identity<typename Models::template at<i>>{});
        }
    }
    std::unreachable();
}

// The refinement test: cc3 and cc4, the main and the held arm, and the score on the speed.
struct refinement_design {
    static constexpr std::string_view name = "refinement";
    static constexpr std::array param_slots{std::size_t{0}, std::size_t{1}};
    static constexpr std::array arms{Arm::main, Arm::held};
    static constexpr std::array scores{Score::speed};
    using models = arm_models;
};

// The refinement test with a second score: cc4 in the main arm, under the score on the speed and the root mean squared
// error of the spacing, both from one replay at each point.
struct second_score_design {
    static constexpr std::string_view name = "second-score";
    static constexpr std::array param_slots{std::size_t{1}};
    static constexpr std::array arms{Arm::main};
    static constexpr std::array scores{Score::speed, Score::spacing};
    using models = arm_models;
};

static_assert(curve_design<refinement_design> && curve_design<second_score_design>);
static_assert(curves_per_episode<second_score_design> == 20);
static_assert(curve_keys<second_score_design>[0].score == Score::speed
              && curve_keys<second_score_design>[1].score == Score::spacing
              && curve_keys<second_score_design>[1].k(ten_hz_scale) == 1
              && curve_keys<second_score_design>[2].k(ten_hz_scale) == 2
              && curve_keys<second_score_design>[19].memory == Memory::off
              && curve_keys<second_score_design>[19].param().name == "cc4");
static_assert(curves_per_episode<refinement_design> == 40);
static_assert(curve_keys<refinement_design>[0].arm == Arm::main
              && curve_keys<refinement_design>[step_list_size].memory == Memory::off
              && curve_keys<refinement_design>[2 * step_list_size].arm == Arm::held
              && curve_keys<refinement_design>[20].param().name == "cc4");

// ---------------------------------------------------------------------------------------------------------------------
// The centre and the grid
// ---------------------------------------------------------------------------------------------------------------------

// An interval of a parameter, in double.
struct Axis {
    double lo;
    double hi;
};

[[nodiscard]] constexpr auto midpoint(const Axis a) noexcept -> double
{
    return (a.lo + a.hi) / 2.0;
}

// The box of parameter q, from the bounds the parameters carry.
[[nodiscard]] constexpr auto box_axis(const std::size_t q) noexcept -> Axis
{
    const auto& b = cf::parameter_bounds<cf::w99_sumo::params>[q];
    return {static_cast<double>(b.lower), static_cast<double>(b.upper)};
}

// The centre: the midpoint of each parameter's range, computed in double and rounded once to float, followed by
// z1 = z2 = 0.
[[nodiscard]] constexpr auto centre_point() noexcept -> Point
{
    auto p = Point{};
    std::ranges::transform(std::views::iota(std::size_t{0}, model_param_count), p.begin(),
                           [](const std::size_t q) { return static_cast<float>(midpoint(box_axis(q))); });
    return p;
}

// The point p with parameter q set to x.
[[nodiscard]] constexpr auto with_value(Point p, const std::size_t q, const float x) noexcept -> Point
{
    p[q] = x;
    return p;
}

// The value at point i of a grid of n intervals over the whole range, lo + i (hi - lo) / n, computed in double and
// rounded once to float. For the common points, i = j c and n = 8,000 c with c = k r / 10, the product i (hi - lo) is
// exact in double: the difference hi - lo of two floats is exact and has at most 27 significant bits for cc3 and cc4,
// and i has at most 19 bits, since the finest grid, 48 steps at 10 Hz or 16 at 30 Hz, has 384,000 intervals. So the
// product has at most 46 bits, the quotient is the correctly rounded value of the same real number as
// j (hi - lo) / 8,000, and every c-th point equals the point of the coarsest grid bit for bit. The self-test checks
// this for both lists and both rates.
[[nodiscard]] constexpr auto grid_value(const Axis a, const std::size_t i, const std::size_t n) noexcept -> float
{
    return static_cast<float>(a.lo + static_cast<double>(i) * (a.hi - a.lo) / static_cast<double>(n));
}

[[nodiscard]] inline auto grid_values(const Axis a, const std::size_t n) -> std::vector<float>
{
    return std::views::iota(std::size_t{0}, n + 1)
           | std::views::transform([a, n](const std::size_t i) { return grid_value(a, i, n); })
           | std::ranges::to<std::vector>();
}

// ---------------------------------------------------------------------------------------------------------------------
// The objective
// ---------------------------------------------------------------------------------------------------------------------

// The objective: the likelihood of order two on the speed residual from the scalar replay at k steps per frame.
template <cf::model M>
[[nodiscard]] auto objective(const Episode& ep, const Point& p, const std::size_t k, const cf::settings& s) -> float
{
    return cf::replay_episode_ar_substep_scalar<M, ar_order>(ep, std::span<const float, point_size>{p}, k, s);
}

// The objectives along parameter q through the centre, at each value given.
template <cf::model M>
[[nodiscard]] auto curve_objectives(const Episode& ep, const Point& centre, const std::size_t q,
                                    const std::span<const float> values, const std::size_t k, const cf::settings& s)
    -> std::vector<float>
{
    return values
           | std::views::transform([&](const float x) { return objective<M>(ep, with_value(centre, q, x), k, s); })
           | std::ranges::to<std::vector>();
}

// Whether a list of scores asks for the error of the spacing.
template <auto Scores>
inline constexpr bool needs_spacing = std::ranges::contains(Scores, Score::spacing);

// The scores Scores of one replay at point p, in their order. With the score on the speed alone the replay is the one
// of objective; otherwise one replay gives both scores.
template <cf::model M, auto Scores>
[[nodiscard]] auto point_scores(const Episode& ep, const Point& p, const std::size_t k, const cf::settings& s)
    -> std::array<float, Scores.size()>
{
    if constexpr (needs_spacing<Scores>) {
        const auto both =
            cf::replay_episode_ar_substep_scalar_scores<M, ar_order>(ep, std::span<const float, point_size>{p}, k, s);
        auto out = std::array<float, Scores.size()>{};
        std::ranges::transform(Scores, out.begin(), [&](const Score c) {
            return (c == Score::speed) ? both.objective : both.rmse_spacing;
        });
        return out;
    } else {
        static_assert(Scores.size() == 1 && Scores[0] == Score::speed);
        return {objective<M>(ep, p, k, s)};
    }
}

// The curves of every score of Scores along parameter q through the centre, one per score, from one replay at each
// value given.
template <cf::model M, auto Scores>
[[nodiscard]] auto curve_scores(const Episode& ep, const Point& centre, const std::size_t q,
                                const std::span<const float> values, const std::size_t k, const cf::settings& s)
    -> std::array<std::vector<float>, Scores.size()>
{
    auto out = std::array<std::vector<float>, Scores.size()>{};
    std::ranges::for_each(out, [&](std::vector<float>& y) { y.reserve(values.size()); });
    for (const auto x : values) {
        // In place: each replay appends its scores to the curves, which may be long.
        const auto scores = point_scores<M, Scores>(ep, with_value(centre, q, x), k, s);
        for (std::size_t c = 0; c < Scores.size(); ++c) {
            out[c].push_back(scores[c]);
        }
    }
    return out;
}

// The curve of one score alone along parameter q through the centre. The self-test compares it with the curves of a
// job, which take every score of a replay at once.
template <cf::model M>
[[nodiscard]] auto one_score_curve(const Episode& ep, const Point& centre, const std::size_t q,
                                   const std::span<const float> values, const std::size_t k, const cf::settings& s,
                                   const Score score) -> std::vector<float>
{
    if (score == Score::speed) {
        return curve_objectives<M>(ep, centre, q, values, k, s);
    }
    return std::move(curve_scores<M, std::array{Score::spacing}>(ep, centre, q, values, k, s)[0]);
}

// ---------------------------------------------------------------------------------------------------------------------
// The changes along a curve
// ---------------------------------------------------------------------------------------------------------------------

// The objective's value for failure is the largest float. A value that is not finite counts as a failure too, so a
// NaN and both infinities are treated as the failure value is. The comparisons are false for a NaN, so a NaN is a
// failure.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto is_failure(const float y) noexcept -> bool
{
    constexpr auto largest = std::numeric_limits<float>::max();
    return !(C::ge(y, -largest) && C::lt(y, largest));
}

// A jump is a nonzero change between two neighbouring points that are both not failures. Zero and negative zero are
// equal here, so a change between them is not a jump.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto is_jump(const float a, const float b) noexcept -> bool
{
    return !is_failure<C>(a) && !is_failure<C>(b) && !C::eq(a, b);
}

// A change that is written as a row: any change of the bits of the objective. It includes the changes to and from a
// failure, which the row's flag marks, and a change between zero and negative zero.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto bits_differ(const float a, const float b) noexcept -> bool
{
    return !C::eq(std::bit_cast<std::uint32_t>(a), std::bit_cast<std::uint32_t>(b));
}

template <class R, class Pred>
[[nodiscard]] constexpr auto count_pairs(R&& y, const Pred pred) -> std::size_t
{
    return static_cast<std::size_t>(
        std::ranges::count_if(std::forward<R>(y) | std::views::pairwise, [&](const auto& ab) {
            const auto [a, b] = ab;
            return pred(a, b);
        }));
}

[[nodiscard]] constexpr auto count_jumps(const std::span<const float> y) -> std::size_t
{
    return count_pairs(y, [](const float a, const float b) { return is_jump(a, b); });
}

// The jumps on the common points, which are every c-th point for the common stride c of the curve.
[[nodiscard]] constexpr auto count_subgrid_jumps(const std::span<const float> y, const std::size_t c) -> std::size_t
{
    return count_pairs(y | std::views::stride(c), [](const float a, const float b) { return is_jump(a, b); });
}

[[nodiscard]] constexpr auto count_failure_changes(const std::span<const float> y) -> std::size_t
{
    return count_pairs(y, [](const float a, const float b) { return is_failure(a) != is_failure(b); });
}

// A run of failures starts at a failure that is the first point or follows a point that is not one.
[[nodiscard]] constexpr auto count_failure_runs(const std::span<const float> y) -> std::size_t
{
    const auto first = (!y.empty() && is_failure(y.front())) ? std::size_t{1} : std::size_t{0};
    return first + count_pairs(y, [](const float a, const float b) { return !is_failure(a) && is_failure(b); });
}

[[nodiscard]] constexpr auto count_failures(const std::span<const float> y) -> std::size_t
{
    return static_cast<std::size_t>(std::ranges::count_if(y, [](const float v) { return is_failure(v); }));
}

// One row of the output: a point where the curve starts or changes. Because the treads are flat, the objective holds
// from this index to the one before the next row's.
struct ChangeRow {
    std::uint32_t index;
    float value;
    float objective;
};

struct CurveSummary {
    std::size_t points{};
    std::size_t jumps{};            // nonzero changes between neighbouring points that are not failures
    std::size_t subgrid_jumps{};    // the same on the common points, the grid of a 10 Hz run at one step per frame
    std::size_t failure_points{};
    std::size_t failure_runs{};
    std::size_t failure_changes{};  // changes to or from a failure, which are not jumps
    std::size_t rows{};
};

struct CurveResult {
    CurveSummary summary;
    std::vector<ChangeRow> rows;
};

// The rows and the counts of one curve, whose common points are every common_stride-th point. The number of intervals
// must be a multiple of common_stride, so that the common points end at the last point.
[[nodiscard]] inline auto summarize_curve(const std::span<const float> values, const std::span<const float> y,
                                          const std::size_t common_stride) -> CurveResult
{
    auto rows = std::views::iota(std::size_t{0}, y.size())
                | std::views::filter([y](const std::size_t i) { return i == 0 || bits_differ(y[i - 1], y[i]); })
                | std::views::transform([&](const std::size_t i) {
                      return ChangeRow{static_cast<std::uint32_t>(i), values[i], y[i]};
                  })
                | std::ranges::to<std::vector>();
    const auto summary = CurveSummary{.points = y.size(),
                                      .jumps = count_jumps(y),
                                      .subgrid_jumps = count_subgrid_jumps(y, common_stride),
                                      .failure_points = count_failures(y),
                                      .failure_runs = count_failure_runs(y),
                                      .failure_changes = count_failure_changes(y),
                                      .rows = rows.size()};
    return {summary, std::move(rows)};
}

// The objective at every point, rebuilt from the rows alone. The self-test uses it to check that the rows keep the
// curve exactly.
[[nodiscard]] inline auto rebuild_curve(const std::span<const ChangeRow> rows, const std::size_t n_points)
    -> std::vector<float>
{
    const auto end_of = [&](const std::size_t r) {
        return (r + 1 < rows.size()) ? std::size_t{rows[r + 1].index} : n_points;
    };
    return std::views::iota(std::size_t{0}, rows.size())
           | std::views::transform([&](const std::size_t r) {
                 return std::views::repeat(rows[r].objective, end_of(r) - rows[r].index);
             })
           | std::views::join | std::ranges::to<std::vector>();
}

} // namespace refine
