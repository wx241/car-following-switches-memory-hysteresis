// The self-test of the refinement test. It builds its episodes in code and reads no file and writes no file.
#pragma once

#include "refine_test_controls.hpp"
#include "refine_test_core.hpp"
#include "refine_test_data.hpp"
#include "refine_test_job.hpp"

#include "car_following/compare.hpp"
#include "car_following/gof.hpp"
#include "car_following/replay.hpp"
#include "car_following/replay_ar_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace refine {

struct TestResult {
    std::string name;
    bool pass;
    std::string detail;
};

[[nodiscard]] constexpr auto yes_no(const bool b) noexcept -> std::string_view
{
    return b ? "yes" : "no";
}

[[nodiscard]] inline auto same_bits(const std::span<const float> a, const std::span<const float> b) -> bool
{
    return std::ranges::equal(a, b, [](const float x, const float y) { return !bits_differ(x, y); });
}

// ---------------------------------------------------------------------------------------------------------------------
// The synthetic episodes
// ---------------------------------------------------------------------------------------------------------------------

// A knot of the leader's speed profile: a time in seconds and a speed in metres per second.
struct Knot {
    double t;
    double v;
};

// The leader's speed at time t, linear between the knots and constant beyond the ends.
[[nodiscard]] constexpr auto piecewise_speed(const std::span<const Knot> knots, const double t) noexcept -> double
{
    if (t <= knots.front().t) {
        return knots.front().v;
    }
    const auto next = std::ranges::find_if(knots, [t](const Knot& k) { return k.t > t; });
    if (next == knots.end()) {
        return knots.back().v;
    }
    const auto& a = *std::prev(next);
    return a.v + (next->v - a.v) * (t - a.t) / (next->t - a.t);
}

// The follower that produces the synthetic observations: the intelligent driver model in double with fixed
// parameters (v0 30 m/s, s0 2 m, T 1.2 s, a 1.5 m/s^2, b 2 m/s^2).
[[nodiscard]] inline auto synthetic_follower_accel(const double gap, const double dv, const double v) noexcept -> double
{
    const auto s_star = 2.0 + v * 1.2 + v * dv / (2.0 * std::sqrt(1.5 * 2.0));
    const auto r = v / 30.0;
    return 1.5 * (1.0 - r * r * r * r - (s_star / gap) * (s_star / gap));
}

struct SyntheticSpec {
    std::int32_t id;
    std::int32_t n_frames;
    double gap0;
    double v_follower0;
    std::span<const Knot> leader;
};

// An episode of frames 0.1 s apart: the leader follows its speed profile, and the follower the model above, both
// integrated in double and recorded in float.
[[nodiscard]] inline auto make_episode(const SyntheticSpec& s) -> Episode
{
    constexpr double dt = 0.1;
    constexpr double length = 4.5;
    auto ep = Episode{};
    ep.header = EpisodeHeader{.episode_id = s.id,
                              .n_frames = s.n_frames,
                              .L_leader = static_cast<float>(length),
                              .L_follower = static_cast<float>(length)};
    auto xl = s.gap0 + length;
    auto xf = 0.0;
    auto vf = s.v_follower0;
    for (std::int32_t k = 0; k < s.n_frames; ++k) {
        // In place: the two vehicles' states are integrated from frame to frame.
        const auto t = dt * k;
        const auto vl = piecewise_speed(s.leader, t);
        const auto gap = xl - xf - length;
        ep.frames.push_back({k, static_cast<float>(xl), static_cast<float>(vl), static_cast<float>(xf),
                             static_cast<float>(vf), static_cast<float>(gap), static_cast<float>(vf - vl)});
        const auto a = synthetic_follower_accel(gap, vf - vl, vf);
        xl += 0.5 * (vl + piecewise_speed(s.leader, t + dt)) * dt;
        xf += vf * dt;
        vf = std::max(0.0, vf + a * dt);
    }
    return ep;
}

inline constexpr std::array<Knot, 8> stop_and_go{
    {{0, 10}, {5, 0}, {10, 0}, {16, 9}, {25, 9}, {30, 2}, {34, 2}, {40, 8}}};
inline constexpr std::array<Knot, 8> long_stop{
    {{0, 8}, {6, 0}, {9, 0}, {15, 12}, {30, 12}, {36, 1}, {42, 6}, {60, 6}}};
inline constexpr std::array<Knot, 3> no_stop{{{0, 15}, {20, 12}, {40, 15}}};

// Three episodes of 400, 600 and 400 frames, with identifiers 0, 26 and 52 as in the run.
[[nodiscard]] inline auto synthetic_episodes() -> std::vector<Episode>
{
    return {make_episode({0, 400, 20.0, 12.0, stop_and_go}), make_episode({26, 600, 15.0, 9.5, long_stop}),
            make_episode({52, 400, 30.0, 15.0, no_stop})};
}

// ---------------------------------------------------------------------------------------------------------------------
// The changes along a made-up curve
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr auto nan_f = std::numeric_limits<float>::quiet_NaN();
inline constexpr auto inf_f = std::numeric_limits<float>::infinity();
inline constexpr auto max_f = std::numeric_limits<float>::max();

// Fifteen points, so fourteen intervals and a sub-grid at k = 2 of points 0, 2, ..., 14. The jumps are 1 to 2, 3 to 4,
// 4 to 5 and 5 to 0. The failures are points 4, 5, 7 and 10, in three runs, with six changes to or from them. Rows are
// at 0, 2, 4 and 6 to 14 (zero to negative zero changes the bits but is no jump). On the sub-grid, 1, 2, NaN, 3, 3,
// inf, 5, -0, the jumps are 1 to 2 and 5 to -0.
inline constexpr std::array<float, 15> made_up{1, 1, 2, 2, nan_f, nan_f, 3, max_f, 3, 4, inf_f, 4, 5, 0.0f, -0.0f};
static_assert(count_jumps(made_up) == 4);
static_assert(count_subgrid_jumps(made_up, 2) == 2);
static_assert(count_failures(made_up) == 4);
static_assert(count_failure_runs(made_up) == 3);
static_assert(count_failure_changes(made_up) == 6);

[[nodiscard]] inline auto test_made_up_curve() -> TestResult
{
    const auto values = std::views::iota(0, 15)
                        | std::views::transform([](const int i) { return static_cast<float>(i); })
                        | std::ranges::to<std::vector>();
    const auto c = summarize_curve(values, made_up, 2);
    const auto indices = c.rows | std::views::transform(&ChangeRow::index) | std::ranges::to<std::vector>();
    const auto expected_rows = std::vector<std::uint32_t>{0, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    const auto& s = c.summary;
    const auto pass = s.points == 15 && s.jumps == 4 && s.subgrid_jumps == 2 && s.failure_points == 4
                      && s.failure_runs == 3 && s.failure_changes == 6 && indices == expected_rows
                      && same_bits(rebuild_curve(c.rows, made_up.size()), made_up);
    return {"changes, sub-grid jumps and failure runs on a made-up curve", pass,
            std::format("{} jumps (4), {} on the sub-grid (2), {} failures (4) in {} runs (3), {} changes to or from a "
                        "failure (6), rows at {}",
                        s.jumps, s.subgrid_jumps, s.failure_points, s.failure_runs, s.failure_changes, indices)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The grid
// ---------------------------------------------------------------------------------------------------------------------

// The three scales a run may have: 10 frames per second with each list, and 30 with the list 1 to 16.
inline constexpr std::array test_scales{Scale{10, StepList::from_one}, Scale{10, StepList::from_three},
                                        Scale{30, StepList::from_one}};

// Whether the grid at a place of a scale's list has 8,000 k r / 10 + 1 points from lo to hi, strictly increasing, and
// every (k r / 10)-th point, a common point, equals the point of the coarsest grid bit for bit.
[[nodiscard]] inline auto grid_as_required(const Axis axis, const std::span<const float> g,
                                           const std::span<const float> coarse, const Scale& scale,
                                           const std::size_t slot) -> bool
{
    const auto sub = g | std::views::stride(scale.common_stride(slot)) | std::ranges::to<std::vector>();
    return g.size() == scale.intervals(base_intervals, slot) + 1 && g.front() == static_cast<float>(axis.lo)
           && g.back() == static_cast<float>(axis.hi)
           && std::ranges::adjacent_find(g, std::ranges::greater_equal{}) == g.end() && same_bits(sub, coarse);
}

// The grids of every scale along a parameter. The grids of a 10 Hz run at 3k steps and of a 30 Hz run at k steps are
// also the same, bit for bit.
[[nodiscard]] inline auto test_grid(const ParamSpec& p) -> TestResult
{
    const auto axis = box_axis(p.index);
    const auto coarse = grid_values(axis, base_intervals);
    auto pass = true;
    auto detail = std::string{};
    for (const auto& scale : test_scales) {
        for (std::size_t slot = 0; slot < step_list_size; ++slot) {
            // In place: the verdict and the text gather every grid of the test.
            const auto g = grid_values(axis, scale.intervals(base_intervals, slot));
            const auto ok = grid_as_required(axis, g, coarse, scale, slot);
            pass = pass && ok;
            detail += std::format("{} Hz k {}: {} points, {}; ", scale.rate, scale.k(slot), g.size(),
                                  ok ? "as required" : "NOT as required");
        }
    }
    const auto same = std::ranges::all_of(std::views::iota(std::size_t{0}, step_list_size), [&](const std::size_t s) {
        return same_bits(grid_values(axis, test_scales[1].intervals(base_intervals, s)),
                         grid_values(axis, test_scales[2].intervals(base_intervals, s)));
    });
    return {std::format("grid along {}", p.name), pass && same,
            detail + std::format("the grids at 10 Hz, 3 to 48, and at 30 Hz, 1 to 16, {}", same ? "equal" : "DIFFER")};
}

// ---------------------------------------------------------------------------------------------------------------------
// The scalar likelihood against the vector evaluator, at one step per frame
// ---------------------------------------------------------------------------------------------------------------------

// Two values agree when they differ by at most 1e-4 of the larger magnitude, or by 1e-4 nats when both are below 1 in
// magnitude; one point in a hundred may differ more, since the vector kernels use fused multiply-adds and the scalar
// models do not.
inline constexpr double agreement_tolerance = 1e-4;
inline constexpr std::size_t agreement_exception_divisor = 100;
inline constexpr std::size_t n_random_points = 32;
inline constexpr std::uint64_t random_seed = 20261119;

[[nodiscard]] inline auto relative_difference(const float s, const float v) noexcept -> double
{
    if (!bits_differ(s, v)) {
        return 0.0;
    }
    if (is_failure(s) || is_failure(v)) {
        return (is_failure(s) == is_failure(v)) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    const auto ds = static_cast<double>(s);
    const auto dv = static_cast<double>(v);
    return std::abs(ds - dv) / std::max({1.0, std::abs(ds), std::abs(dv)});
}

// A uniform value in [0, 1) with 53 random bits of the engine's next output. The map is written out, so that the draws
// are the same with every standard library.
[[nodiscard]] inline auto uniform01(std::mt19937_64& rng) -> double
{
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

// A point drawn uniformly from the box, with z1 = z2 = 0.
[[nodiscard]] inline auto random_point(std::mt19937_64& rng) -> Point
{
    auto x = Point{};
    for (std::size_t q = 0; q < model_param_count; ++q) {
        // In place: the draws are taken from the engine in the order of the parameters.
        const auto box = box_axis(q);
        x[q] = static_cast<float>(box.lo + (box.hi - box.lo) * uniform01(rng));
    }
    return x;
}

// The centre, 32 points drawn uniformly from the box, and the 8,001 points of the grid at one step per frame along the
// parameter.
[[nodiscard]] inline auto test_points(const ParamSpec& p) -> std::vector<Point>
{
    const auto centre = centre_point();
    auto rng = std::mt19937_64{random_seed};
    auto pts = std::vector<Point>{centre};
    std::ranges::generate_n(std::back_inserter(pts), n_random_points, [&] { return random_point(rng); });
    std::ranges::transform(grid_values(box_axis(p.index), base_intervals), std::back_inserter(pts),
                           [&](const float v) { return with_value(centre, p.index, v); });
    return pts;
}

template <cf::model M>
[[nodiscard]] auto objectives_at(const Episode& ep, const std::span<const Point> pts, const std::size_t k,
                                 const cf::settings& s) -> std::vector<float>
{
    return pts | std::views::transform([&](const Point& x) { return objective<M>(ep, x, k, s); })
           | std::ranges::to<std::vector>();
}

[[nodiscard]] inline auto test_agreement(const Episode& ep, const ParamSpec& p, const Memory memory) -> TestResult
{
    const auto s = run_settings(memory, ten_hz_scale);
    const auto pts = test_points(p);
    const auto vec = cf::ar_simd_evaluator<cf::w99_sumo, ar_order, cf::ar_observable::speed>::evaluate(ep, pts, s);
    const auto scalar = objectives_at<cf::w99_sumo>(ep, pts, 1, s);
    const auto rel = std::views::zip_transform(relative_difference, scalar, vec) | std::ranges::to<std::vector>();
    const auto outside =
        static_cast<std::size_t>(std::ranges::count_if(rel, [](const double r) { return r > agreement_tolerance; }));
    const auto allowed = pts.size() / agreement_exception_divisor;
    return {std::format("scalar against vector at k = 1, episode {}, {}, memory {}", ep.header.episode_id, p.name,
                        memory_name(memory)),
            outside <= allowed,
            std::format("{} points, {} outside the tolerance (at most {} allowed), largest relative difference {}",
                        pts.size(), outside, allowed, std::ranges::max(rel))};
}

// ---------------------------------------------------------------------------------------------------------------------
// The two scores of one replay
// ---------------------------------------------------------------------------------------------------------------------

// The replay that gives both scores must give the objective of the replay that gives one, bit for bit, at every step
// count. At one step per frame its error of the spacing must equal, bit for bit, the error that compute_gof gives for
// the library's replay at one step per frame, which is written apart from the scalar replay.
[[nodiscard]] inline auto scores_agree(const Episode& ep, const Point& x, const cf::settings& s) -> bool
{
    const auto span = std::span<const float, point_size>{x};
    const auto at_one = cf::replay_episode_ar_substep_scalar_scores<cf::w99_sumo, ar_order>(ep, span, 1, s);
    const auto at_four = cf::replay_episode_ar_substep_scalar_scores<cf::w99_sumo, ar_order>(ep, span, 4, s);
    const auto p = cf::make_parameters<cf::w99_sumo::params, float>(x);
    const auto gof = cf::compute_gof(cf::replay_episode<cf::w99_sumo>(ep, p, s), ep);
    return !bits_differ(at_one.objective, objective<cf::w99_sumo>(ep, x, 1, s))
           && !bits_differ(at_four.objective, objective<cf::w99_sumo>(ep, x, 4, s))
           && !bits_differ(at_one.rmse_spacing, gof.rmse_s);
}

[[nodiscard]] inline auto test_two_scores(const Episode& ep, const ParamSpec& p, const Memory memory) -> TestResult
{
    const auto s = run_settings(memory, ten_hz_scale);
    const auto pts = test_points(p);
    const auto differ = static_cast<std::size_t>(
        std::ranges::count_if(pts, [&](const Point& x) { return !scores_agree(ep, x, s); }));
    return {std::format("two scores of one replay, episode {}, {}, memory {}", ep.header.episode_id, p.name,
                        memory_name(memory)),
            differ == 0,
            std::format("{} points, {} where the objective at k = 1 or 4, or the spacing's error at k = 1 against "
                        "compute_gof, differs in its bits",
                        pts.size(), differ)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The held arm
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto count_differing(const std::span<const float> a, const std::span<const float> b)
    -> std::size_t
{
    return static_cast<std::size_t>(std::ranges::count_if(std::views::zip(a, b), [](const auto& ab) {
        const auto [x, y] = ab;
        return bits_differ(x, y);
    }));
}

// At one step per frame the held arm agrees with the kernel bit for bit, since there the sub-step and the frame's step
// are the same number.
[[nodiscard]] inline auto test_held_identical(const Episode& ep, const ParamSpec& p, const Memory memory) -> TestResult
{
    const auto s = run_settings(memory, ten_hz_scale);
    const auto pts = test_points(p);
    const auto differ =
        count_differing(objectives_at<cf::w99_sumo>(ep, pts, 1, s), objectives_at<held_w99_sumo>(ep, pts, 1, s));
    return {std::format("held arm bit-identical to the kernel at k = 1, episode {}, {}, memory {}",
                        ep.header.episode_id, p.name, memory_name(memory)),
            differ == 0, std::format("{} points, {} differ in their bits", pts.size(), differ)};
}

// A state of the emergency regime at the centre: the leader stopped, so sdxc = cc0 = 1.75 m, and the gap below it.
struct GuardState {
    float gap;
    float speed;
};

// What the kernel and the held arm give at a guard state.
struct HoldingCase {
    bool premise;
    cf::w99_sumo::regime_result at_frame;
    cf::w99_sumo::regime_result at_sub;
    float held;
    float stored;
};

// For a state where gap - 0.1 speed < 0.1 cc0 but gap - (0.1 / 8) speed is above it, the collision guard fires with a
// step of 0.1 s and not with 0.1 / 8 s. The held arm is called with the sub-step 0.1 / 8, as the replay would call it.
[[nodiscard]] inline auto holding_case(const GuardState g, const Memory memory) noexcept -> HoldingCase
{
    using cf::plain;
    const auto s = run_settings(memory, ten_hz_scale);
    const auto p = cf::make_parameters<cf::w99_sumo::params, float>(centre_point());
    constexpr auto frame = cf::w99_sumo::own_step;
    const auto sub = cf::frame_interval_at<float>(ten_hz_scale.rate) / 8.0f;  // the replay's sub-step at k = 8
    const auto floor = p.cc0 * cf::w99_sumo::collision_min_gap_factor;
    const auto premise = plain::lt(g.gap - g.speed * frame, floor) && !plain::lt(g.gap - g.speed * sub, floor);
    constexpr auto v_leader = 0.0f;
    const auto dv = g.speed - v_leader;
    auto state = held_w99_sumo::initial_state(0.0f);
    const auto held = held_w99_sumo::step<plain>(g.gap, dv, g.speed, v_leader, 0.0f, state, p, s, sub);
    return {premise,
            cf::w99_sumo::classify_and_accelerate<plain>(g.gap, dv, g.speed, v_leader, 0.0f, 0.0f, p, s, frame),
            cf::w99_sumo::classify_and_accelerate<plain>(g.gap, dv, g.speed, v_leader, 0.0f, 0.0f, p, s, sub), held,
            state.a_prev};
}

// The held arm must return what the kernel returns with 0.1 s, differ from what it returns with 0.1 / 8 s, and store
// what it returns.
[[nodiscard]] inline auto test_holding(const GuardState g, const Memory memory) -> TestResult
{
    const auto c = holding_case(g, memory);
    const auto emergency =
        c.at_frame.regime == cf::w99_regime::emergency && c.at_sub.regime == cf::w99_regime::emergency;
    const auto pass = c.premise && emergency && !bits_differ(c.held, c.at_frame.acceleration)
                      && bits_differ(c.held, c.at_sub.acceleration) && !bits_differ(c.stored, c.held);
    return {std::format("held arm keeps the guard's step, gap {} m, speed {} m/s, memory {}", g.gap, g.speed,
                        memory_name(memory)),
            pass,
            std::format("premise {}, emergency regime {}, wrapper {} m/s^2, kernel at 0.1 s {}, kernel at 0.1/8 s {}, "
                        "stored {}",
                        yes_no(c.premise), yes_no(emergency), c.held, c.at_frame.acceleration,
                        c.at_sub.acceleration, c.stored)};
}

// Not a pass or fail: how many points give a different objective in the two arms at eight steps per frame. On
// synthetic episodes the guard and the bounds may never bind, so zero is possible and is not an error.
[[nodiscard]] inline auto held_difference_count(const Episode& ep, const ParamSpec& p) -> std::size_t
{
    const auto s = run_settings(Memory::on, ten_hz_scale);
    const auto pts = test_points(p);
    return count_differing(objectives_at<cf::w99_sumo>(ep, pts, 8, s), objectives_at<held_w99_sumo>(ep, pts, 8, s));
}

// ---------------------------------------------------------------------------------------------------------------------
// The job: the order of the output, and the rows against the curves
// ---------------------------------------------------------------------------------------------------------------------

// The self-test's job has 40 intervals at one step per frame at 10 frames per second, so its curves have
// 40 k r / 10 + 1 points.
inline constexpr std::size_t test_base = 40;

template <curve_design D>
struct JobOutput {
    std::vector<EpisodeCurves<D>> curves;
    std::string changes;
    std::string curves_csv;
    Scale scale;
};

template <curve_design D>
[[nodiscard]] auto test_job(const std::span<const Episode> eps, const std::size_t threads, const Scale& scale)
    -> Result<JobOutput<D>>
{
    return run_job<D>(eps, JobConfig{.base = test_base, .threads = threads, .verbose = false, .scale = scale})
        .transform([&](std::vector<EpisodeCurves<D>> c) {
            auto changes = changes_text<D>(eps, c, scale);
            auto table = curves_text<D>(eps, c, scale);
            return JobOutput<D>{std::move(c), std::move(changes), std::move(table), scale};
        });
}

// The output does not depend on the number of threads or their timing.
template <curve_design D>
[[nodiscard]] auto test_thread_independence(const JobOutput<D>& one, const JobOutput<D>& four) -> TestResult
{
    const auto same = one.changes == four.changes && one.curves_csv == four.curves_csv;
    return {"output bytes the same with 1 and with 4 threads", same,
            std::format("changes {} bytes and {} bytes, curves {} bytes and {} bytes", one.changes.size(),
                        four.changes.size(), one.curves_csv.size(), four.curves_csv.size())};
}

// A curve of the job, recomputed directly, against the curve rebuilt from its rows; and the curve's rows in increasing
// order of index, with the counts the summary gives. The curve is recomputed for its own score alone.
template <curve_design D>
[[nodiscard]] auto check_job_curve(const Episode& ep, const CurveKey& key, const CurveResult& c, const Grids& g,
                                   const Scale& scale) -> bool
{
    const auto values = g.of(key);
    const auto s = run_settings(key.memory, scale);
    const auto y = visit_arm<typename D::models>(key.arm, [&]<class M>(std::type_identity<M>) {
        return one_score_curve<M>(ep, centre_point(), key.param().index, values, key.k(scale), s, key.score);
    });
    const auto increasing =
        std::ranges::adjacent_find(c.rows, std::ranges::greater_equal{}, &ChangeRow::index) == c.rows.end();
    return increasing && same_bits(rebuild_curve(c.rows, values.size()), y) && c.summary.jumps == count_jumps(y)
           && c.summary.subgrid_jumps == count_subgrid_jumps(y, scale.common_stride(key.k_slot))
           && values.size() == test_base * scale.k(key.k_slot) * static_cast<std::size_t>(scale.rate / 10) + 1;
}

template <curve_design D>
[[nodiscard]] auto test_rows_rebuild(const std::span<const Episode> eps, const JobOutput<D>& job) -> TestResult
{
    const auto grids = make_grids(test_base, job.scale);
    const auto cells = std::views::cartesian_product(std::views::iota(std::size_t{0}, eps.size()),
                                                     std::views::iota(std::size_t{0}, curve_keys<D>.size()));
    const auto checked = static_cast<std::size_t>(std::ranges::distance(cells));
    const auto failed = static_cast<std::size_t>(std::ranges::count_if(cells, [&](const auto& ei) {
        const auto [e, i] = ei;
        return !check_job_curve<D>(eps[e], curve_keys<D>[i], job.curves[e][i], grids, job.scale);
    }));
    const auto jumps = std::ranges::fold_left(cells | std::views::transform([&](const auto& ei) {
                                                  const auto [e, i] = ei;
                                                  return job.curves[e][i].summary.jumps;
                                              }),
                                              std::size_t{0}, std::plus{});
    return {std::format("rows rebuild every curve of the job exactly, design {}, {} frames per second", D::name,
                        job.scale.rate),
            failed == 0 && checked == eps.size() * curves_per_episode<D>,
            std::format("{} curves checked, {} failed, {} jumps in all", checked, failed, jumps)};
}

// One row of the changes text read back, with the value and the objective read as doubles.
struct ReadRow {
    std::string key;  // episode, parameter, arm, memory, k, rate, h and score, as written
    std::uint32_t index{};
    double value{};
    double objective{};
    bool failure{};
};

[[nodiscard]] inline auto split_on(const std::string_view text, const char c) -> std::vector<std::string_view>
{
    return text | std::views::split(c)
           | std::views::transform([](const auto r) { return std::string_view{r.begin(), r.end()}; })
           | std::ranges::to<std::vector>();
}

template <class T>
[[nodiscard]] auto parse_number(const std::string_view s) -> std::optional<T>
{
    auto x = T{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), x);
    return (ec == std::errc{} && end == s.data() + s.size()) ? std::optional{x} : std::nullopt;
}

[[nodiscard]] inline auto read_row(const std::string_view line) -> std::optional<ReadRow>
{
    const auto f = split_on(line, ',');
    if (f.size() != 12) {
        return std::nullopt;
    }
    const auto index = parse_number<std::uint32_t>(f[8]);
    const auto value = parse_number<double>(f[9]);
    const auto objective = parse_number<double>(f[10]);
    if (!index || !value || !objective || (f[11] != "0" && f[11] != "1")) {
        return std::nullopt;
    }
    return ReadRow{std::format("{},{},{},{},{},{},{},{}", f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]), *index,
                   *value, *objective, f[11] == "1"};
}

// Whether a row read back is the row computed: the same curve, rate, step and index, and the value and objective
// equal, as doubles, to the floats computed. Two NaNs count as equal, since a failure's objective is not used.
[[nodiscard]] inline auto row_matches(const ReadRow& got, const std::int32_t id, const CurveKey& key,
                                      const ChangeRow& want, const Scale& scale) -> bool
{
    const auto key_text = std::format("{},{},{},{},{},{},{},{}", id, key.param().name, arm_name(key.arm),
                                      memory_name(key.memory), key.k(scale), scale.rate,
                                      static_cast<double>(scale.step(key.k_slot)), score_name(key.score));
    const auto same = [](const double d, const float f) {
        return d == static_cast<double>(f) || (std::isnan(d) && std::isnan(f));
    };
    return got.key == key_text && got.index == want.index && same(got.value, want.value)
           && same(got.objective, want.objective) && got.failure == is_failure(want.objective);
}

// The rows the job computed, in the order they are written, each with its episode and curve.
struct WrittenRow {
    std::int32_t id;
    CurveKey key;
    ChangeRow row;
};

template <curve_design D>
[[nodiscard]] auto written_rows(const std::span<const Episode> eps, const JobOutput<D>& job) -> std::vector<WrittenRow>
{
    const auto rows_of = [&](const auto& ei) {
        const auto [e, i] = ei;
        return job.curves[e][i].rows | std::views::transform([&eps, e, i](const ChangeRow& r) {
                   return WrittenRow{eps[e].header.episode_id, curve_keys<D>[i], r};
               });
    };
    return std::views::cartesian_product(std::views::iota(std::size_t{0}, eps.size()),
                                         std::views::iota(std::size_t{0}, curve_keys<D>.size()))
           | std::views::transform(rows_of) | std::views::join | std::ranges::to<std::vector>();
}

// The changes text, read back line by line in double, gives every computed row exactly, in the order written.
template <curve_design D>
[[nodiscard]] auto test_text_round_trip(const std::span<const Episode> eps, const JobOutput<D>& job) -> TestResult
{
    const auto lines = split_on(job.changes, '\n')
                       | std::views::filter([](const std::string_view s) { return !s.empty(); })
                       | std::ranges::to<std::vector>();
    const auto header_ok = !lines.empty() && std::string{lines.front()} + "\n" == changes_header;
    const auto want = written_rows<D>(eps, job);
    const auto mismatches = static_cast<std::size_t>(
        std::ranges::count_if(std::views::iota(std::size_t{0}, want.size()), [&](const std::size_t r) {
            const auto got = (r + 1 < lines.size()) ? read_row(lines[r + 1]) : std::nullopt;
            return !(got && row_matches(*got, want[r].id, want[r].key, want[r].row, job.scale));
        }));
    const auto next = want.size() + 1;
    const auto pass = header_ok && mismatches == 0 && next == lines.size();
    return {std::format("changes text read back in double gives every row exactly, in order, {} frames per second",
                        job.scale.rate),
            pass,
            std::format("header {}, {} rows read, {} lines in the text, {} mismatches", yes_no(header_ok), next - 1,
                        lines.size(), mismatches)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The output folder, the arguments and the reading of an episode
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto test_refusals() -> TestResult
{
    const auto none = [](const fs::path&) { return false; };
    const auto has_curves = [](const fs::path& p) { return p.filename() == summary_file; };
    const auto episodes = fs::path{"C:/data/Episodes"};
    const auto inside = refusal_reason(fs::path{"C:/data/episodes/output-refine"}, episodes, none);
    const auto existing = refusal_reason(fs::path{"C:/somewhere/output-refine"}, episodes, has_curves);
    const auto clean = refusal_reason(fs::path{"C:/somewhere/output-refine"}, episodes, none);
    const auto beside = refusal_reason(fs::path{"C:/data/episodes-output"}, episodes, none);
    const auto pass = inside.has_value() && existing.has_value() && !clean.has_value() && !beside.has_value();
    return {"output folder refused inside the episodes folder and when an output file exists", pass,
            std::format("inside the episodes folder refused {}, existing file refused {}, clean folder accepted {}, "
                        "folder beside the episodes accepted {}",
                        yes_no(inside.has_value()), yes_no(existing.has_value()), yes_no(!clean.has_value()),
                        yes_no(!beside.has_value()))};
}

[[nodiscard]] inline auto parses(const std::initializer_list<std::string_view> args) -> bool
{
    return parse_args(std::vector<std::string_view>(args)).has_value();
}

[[nodiscard]] inline auto threads_parsed(const std::initializer_list<std::string_view> args, const std::size_t want)
    -> bool
{
    const auto run = parse_args(std::vector<std::string_view>(args));
    return run && std::holds_alternative<RunArgs>(*run) && std::get<RunArgs>(*run).threads == want;
}

[[nodiscard]] inline auto design_parsed(const std::initializer_list<std::string_view> args, const DesignChoice want)
    -> bool
{
    const auto run = parse_args(std::vector<std::string_view>(args));
    return run && std::holds_alternative<RunArgs>(*run) && std::get<RunArgs>(*run).design == want;
}

[[nodiscard]] inline auto steps_parsed(const std::initializer_list<std::string_view> args, const StepList want)
    -> bool
{
    const auto run = parse_args(std::vector<std::string_view>(args));
    return run && std::holds_alternative<RunArgs>(*run) && std::get<RunArgs>(*run).steps == want;
}

[[nodiscard]] inline auto test_args() -> TestResult
{
    const auto default_ok = threads_parsed({"--out-dir", "o", "--episode-ids", "i", "--episodes-dir", "e"},
                                           default_threads);
    const auto three_ok =
        threads_parsed({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--threads", "3"}, 3);
    const auto refused = !parses({}) && !parses({"--episodes-dir", "e"})
                         && !parses({"--episodes-dir", "e", "--out-dir", "o"})
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir"})
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--threads", "0"})
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--threads", "65"})
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--threads", "4x"})
                         && !parses({"--episodes-dir", "e", "--episodes-dir", "f", "--episode-ids", "i", "--out-dir",
                                     "o"})
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--episode-ids", "j", "--out-dir",
                                     "o"})
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--self-test", "x"})
                         && !parses({"--self-test", "--threads"}) && !parses({"--scoring-stride", "--self-test"});
    const auto stride_rate = [](const std::initializer_list<std::string_view> a, const std::int32_t want) {
        const auto run = parse_args(std::vector<std::string_view>(a));
        return run && std::holds_alternative<StrideArgs>(*run) && std::get<StrideArgs>(*run).rate == want;
    };
    const auto self = parses({"--self-test"}) && stride_rate({"--scoring-stride"}, 10)
                      && stride_rate({"--scoring-stride", "--rate", "30"}, 30)
                      && stride_rate({"--scoring-stride", "--rate", "10"}, 10)
                      && !parses({"--scoring-stride", "--rate", "25"}) && !parses({"--scoring-stride", "--rate"});
    const auto designs = design_parsed({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o"},
                                       DesignChoice::refinement)
                         && design_parsed({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--design",
                                           "second-score"},
                                          DesignChoice::second_score)
                         && design_parsed({"--design", "refinement", "--episodes-dir", "e", "--episode-ids", "i",
                                           "--out-dir", "o"},
                                          DesignChoice::refinement)
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--design", "x"})
                         && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--design",
                                     "second-score", "--design", "refinement"});
    const auto steps = steps_parsed({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o"},
                                    StepList::from_one)
                       && steps_parsed({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--steps",
                                        "3-48"},
                                       StepList::from_three)
                       && steps_parsed({"--steps", "1-16", "--episodes-dir", "e", "--episode-ids", "i", "--out-dir",
                                        "o"},
                                       StepList::from_one)
                       && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--steps", "3"})
                       && !parses({"--episodes-dir", "e", "--episode-ids", "i", "--out-dir", "o", "--steps", "1-16",
                                   "--steps", "3-48"});
    return {"arguments", default_ok && three_ok && refused && self && designs && steps,
            std::format("default threads {}, three threads {}, bad arguments refused {}, self-test {}, designs {}, "
                        "step counts {}",
                        yes_no(default_ok), yes_no(three_ok), yes_no(refused), yes_no(self), yes_no(designs),
                        yes_no(steps))};
}

// The bytes of an episode file, built in memory: the header, the extension if the episode is of version 2, then the
// frames. For version 2 the header's count of frames holds the marker, and the extension holds the true count and the
// rate.
[[nodiscard]] inline auto episode_bytes(const Episode& ep) -> std::vector<std::byte>
{
    const auto offset = cf::frames_offset(ep);
    auto out = std::vector<std::byte>(offset + ep.frames.size() * sizeof(FrameData));
    auto header = ep.header;
    if (ep.format_version == 2) {
        header.n_frames = cf::version_2_marker;
        const auto extension = cf::EpisodeExtension{2, ep.header.n_frames, ep.frame_rate};
        std::memcpy(out.data() + sizeof(EpisodeHeader), &extension, sizeof(extension));
    }
    std::memcpy(out.data(), &header, sizeof(EpisodeHeader));
    std::memcpy(out.data() + offset, ep.frames.data(), ep.frames.size() * sizeof(FrameData));
    return out;
}

// The episode as a file of version 2 at the given rate.
[[nodiscard]] inline auto as_version_2(Episode ep, const std::int32_t rate) -> Episode
{
    ep.format_version = 2;
    ep.frame_rate = rate;
    return ep;
}

// The bytes with the 4-byte integer at the offset replaced by the value.
[[nodiscard]] inline auto with_int_at(std::vector<std::byte> bytes, const std::size_t offset, const std::int32_t value)
    -> std::vector<std::byte>
{
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
    return bytes;
}

// The bytes with the header's count of frames one too many.
[[nodiscard]] inline auto with_wrong_count(std::vector<std::byte> bytes, const Episode& ep) -> std::vector<std::byte>
{
    const auto n_wrong = ep.header.n_frames + 1;
    std::memcpy(bytes.data() + offsetof(EpisodeHeader, n_frames), &n_wrong, sizeof(n_wrong));
    return bytes;
}

[[nodiscard]] inline auto test_parsing(const Episode& ep) -> TestResult
{
    const auto bytes = episode_bytes(ep);
    const auto back = parse_episode(bytes);
    const auto round_trip = back && std::ranges::equal(episode_bytes(*back), bytes);
    const auto truncated = parse_episode(std::span{bytes}.first(bytes.size() - 1));
    const auto wrong_count = parse_episode(with_wrong_count(bytes, ep));
    const auto wrong_id =
        back.and_then([&](Episode e) { return check_identifier(std::move(e), ep.header.episode_id + 1); });
    const auto pass = round_trip && !truncated && !wrong_count && !wrong_id;
    return {"episode parsing", pass,
            std::format("round trip {}, truncated file refused {}, wrong frame count refused {}, wrong identifier "
                        "refused {}",
                        yes_no(round_trip), yes_no(!truncated), yes_no(!wrong_count), yes_no(!wrong_id))};
}

// The offsets of the version field and of the count of frames in a file of version 2.
inline constexpr std::size_t version_offset = sizeof(EpisodeHeader) + offsetof(cf::EpisodeExtension, version);
inline constexpr std::size_t extension_count_offset = sizeof(EpisodeHeader) + offsetof(cf::EpisodeExtension, n_frames);

// Whether the bytes parse, and the parsed episode then carries the identifier and the test's frame rate.
[[nodiscard]] inline auto loads(const std::vector<std::byte>& bytes, const std::int32_t id) -> bool
{
    return parse_episode(bytes).and_then([id](Episode e) { return check_identifier(std::move(e), id); }).has_value();
}

// A file of version 2 at 10 frames per second reads back to the same bytes, and one with a wrong version field, a count
// other than the frames present, trailing bytes that are not a whole frame, or a rate a run does not take, 25 frames
// per second, is refused. At 30 frames per second the file loads, and one with three frames, fewer than the memory's
// start reads, is refused.
[[nodiscard]] inline auto test_parsing_version_2(const Episode& ep) -> TestResult
{
    const auto id = ep.header.episode_id;
    const auto rate = cf::version_1_frame_rate;
    const auto bytes = episode_bytes(as_version_2(ep, rate));
    const auto back = parse_episode(bytes);
    const auto round_trip = back && back->format_version == 2 && back->frame_rate == rate
                            && std::ranges::equal(episode_bytes(*back), bytes) && loads(bytes, id);
    const auto wrong_version = !loads(with_int_at(bytes, version_offset, 3), id);
    const auto wrong_count = !loads(with_int_at(bytes, extension_count_offset, ep.header.n_frames + 1), id);
    auto trailing = bytes;
    trailing.resize(bytes.size() + sizeof(FrameData) / 2);
    const auto partial_frame = !loads(trailing, id);
    const auto twenty_five = !loads(episode_bytes(as_version_2(ep, 25)), id);
    const auto thirty = loads(episode_bytes(as_version_2(ep, 30)), id);
    const auto first_frames = [&ep](const std::int32_t n) {
        auto e = ep;
        e.frames.resize(static_cast<std::size_t>(n));
        e.header.n_frames = n;
        return e;
    };
    const auto short_thirty = !loads(episode_bytes(as_version_2(first_frames(3), 30)), id)
                              && loads(episode_bytes(as_version_2(first_frames(4), 30)), id)
                              && loads(episode_bytes(as_version_2(first_frames(3), rate)), id);
    const auto pass = round_trip && wrong_version && wrong_count && partial_frame && twenty_five && thirty
                      && short_thirty;
    return {"episode parsing, version 2", pass,
            std::format("round trip at {} frames per second {}, wrong version refused {}, wrong frame count refused "
                        "{}, part of a frame after the frames refused {}, 25 frames per second refused {}, 30 frames "
                        "per second read {}, three frames refused and four read at 30, three read at 10 {}",
                        rate, yes_no(round_trip), yes_no(wrong_version), yes_no(wrong_count), yes_no(partial_frame),
                        yes_no(twenty_five), yes_no(thirty), yes_no(short_thirty))};
}

// ---------------------------------------------------------------------------------------------------------------------
// The controls
// ---------------------------------------------------------------------------------------------------------------------

// The controls' job in the self-test has 400 intervals at one step per frame. The switch times of neighbouring steps
// then lie about ten intervals apart at every step count, so no two jumps fall in one interval.
inline constexpr std::size_t control_test_base = 400;

// The absolute values of the nonzero changes between neighbouring rows of a curve that are both not failures.
[[nodiscard]] inline auto row_jumps(const std::span<const ChangeRow> rows) -> std::vector<double>
{
    return rows | std::views::pairwise | std::views::filter([](const auto& ab) {
               const auto [a, b] = ab;
               return is_jump(a.objective, b.objective);
           })
           | std::views::transform([](const auto& ab) {
                 const auto [a, b] = ab;
                 return std::abs(static_cast<double>(b.objective) - static_cast<double>(a.objective));
             })
           | std::ranges::to<std::vector>();
}

// A statistic of the jumps; the median is the mean of the two middle values when the count is even, and the 90th
// percentile the value of rank ceil(0.9 n) in increasing order.
[[nodiscard]] inline auto jump_statistic(std::vector<double> jumps, const Statistic statistic) -> double
{
    std::ranges::sort(jumps);
    const auto n = jumps.size();
    switch (statistic) {
    case Statistic::count:
        return static_cast<double>(n);
    case Statistic::median:
        return (n % 2 == 1) ? jumps[n / 2] : 0.5 * (jumps[n / 2 - 1] + jumps[n / 2]);
    case Statistic::q90:
        return jumps[(9 * n + 9) / 10 - 1];
    case Statistic::largest:
        return jumps.back();
    case Statistic::sum:
        return std::ranges::fold_left(jumps, 0.0, std::plus{});
    }
    std::unreachable();
}

// The least-squares slope of log y on log k over the step counts. The slope is the same for either list, since the
// second is three times the first.
[[nodiscard]] inline auto fitted_exponent(const std::span<const double> y) -> double
{
    const auto xs = step_lists[0] | std::views::transform([](const std::size_t k) {
                        return std::log(static_cast<double>(k));
                    })
                    | std::ranges::to<std::vector>();
    const auto ys =
        y | std::views::transform([](const double v) { return std::log(v); }) | std::ranges::to<std::vector>();
    const auto mean = [](const std::span<const double> v) {
        return std::ranges::fold_left(v, 0.0, std::plus{}) / static_cast<double>(v.size());
    };
    const auto mx = mean(xs);
    const auto my = mean(ys);
    const auto sxy = std::ranges::fold_left(std::views::zip_transform([&](const double x, const double v) {
                                                return (x - mx) * (v - my);
                                            }, xs, ys),
                                            0.0, std::plus{});
    const auto sxx = std::ranges::fold_left(xs | std::views::transform([&](const double x) {
                                                return (x - mx) * (x - mx);
                                            }),
                                            0.0, std::plus{});
    return sxy / sxx;
}

// The fitted exponent of a statistic over the step counts for one control episode, score and memory. A statistic that
// is zero at some step count gives an exponent that is not a number.
template <curve_design D>
[[nodiscard]] auto control_exponent(const EpisodeCurves<control_design<D>>& curves, const KnownExponent& known)
    -> double
{
    constexpr auto& keys = curve_keys<control_design<D>>;
    const auto values = std::views::iota(std::size_t{0}, keys.size())
                        | std::views::filter([&](const std::size_t i) {
                              return keys[i].memory == known.memory && keys[i].score == known.score;
                          })
                        | std::views::transform([&](const std::size_t i) {
                              const auto jumps = row_jumps(curves[i].rows);
                              return jumps.empty() ? 0.0 : jump_statistic(jumps, known.statistic);
                          })
                        | std::ranges::to<std::vector>();
    return std::ranges::all_of(values, [](const double v) { return v > 0.0; })
               ? fitted_exponent(values)
               : std::numeric_limits<double>::quiet_NaN();
}

// Every control episode's fitted exponents, under every score of design D that has known exponents, lie within
// control_tolerance of the known values, and each curve at the first step count of the list has at least 20 jumps, so
// that every episode enters the analysis.
template <curve_design D>
[[nodiscard]] auto test_control_exponents(const std::span<const Episode> eps,
                                          const std::span<const EpisodeCurves<control_design<D>>> curves) -> TestResult
{
    const auto checked = known_exponents | std::views::filter([](const KnownExponent& known) {
                             return std::ranges::contains(D::scores, known.score);
                         })
                         | std::ranges::to<std::vector>();
    auto worst = 0.0;
    auto fewest = std::numeric_limits<std::size_t>::max();
    for (std::size_t e = 0; e < eps.size(); ++e) {
        // In place: the largest distance and the fewest jumps over the episodes.
        for (const auto& known : checked) {
            const auto got = control_exponent<D>(curves[e], known);
            worst = std::isnan(got) ? std::numeric_limits<double>::infinity()
                                    : std::max(worst, std::abs(got - known.value));
        }
        for (std::size_t i = 0; i < curves[e].size(); ++i) {
            if (curve_keys<control_design<D>>[i].k_slot == 0) {
                fewest = std::min(fewest, curves[e][i].summary.jumps);
            }
        }
    }
    return {std::format("controls of design {}: the known exponents of the jumps", D::name),
            worst <= control_tolerance && fewest >= 20,
            std::format("{} episodes, {} known exponents each, largest distance from them {} (at most {}), fewest "
                        "jumps at the first step count {} (at least 20)",
                        eps.size(), checked.size(), worst, control_tolerance, fewest)};
}

// The control model runs through the same job as the episodes, at a scale, and its exponents are those of its
// construction.
template <curve_design D>
[[nodiscard]] auto control_test(const Scale& scale) -> TestResult
{
    const auto eps = control_episodes(scale.rate);
    const auto job = run_job<control_design<D>>(
        eps, JobConfig{.base = control_test_base, .threads = 4, .verbose = false, .scale = scale});
    if (!job) {
        return {std::format("the controls' job of design {}", D::name), false, job.error()};
    }
    auto result = test_control_exponents<D>(eps, *job);
    result.name += std::format(", {} frames per second, step counts {}", scale.rate, step_list_name(scale.list));
    return result;
}

// The controls of both designs at 10 frames per second with the step counts 1 to 16, and of the refinement design at
// 10 frames per second with 3 to 48 and at 30 frames per second with 1 to 16.
[[nodiscard]] inline auto control_tests() -> std::vector<TestResult>
{
    return {control_test<refinement_design>(ten_hz_scale), control_test<second_score_design>(ten_hz_scale),
            control_test<refinement_design>(test_scales[1]), control_test<refinement_design>(test_scales[2])};
}

// The median over the control episodes of the fitted exponents of the median, the 90th percentile, the largest and the
// sum of the jumps, under the score on the spacing with the memory off, as text.
[[nodiscard]] inline auto control_spacing_exponents() -> std::string
{
    const auto eps = control_episodes(ten_hz_scale.rate);
    const auto job = run_job<control_design<second_score_design>>(
        eps, JobConfig{.base = control_test_base, .threads = 4, .verbose = false});
    if (!job) {
        return job.error();
    }
    const auto median_of = [&](const Statistic statistic) {
        auto values = std::views::iota(std::size_t{0}, eps.size()) | std::views::transform([&](const std::size_t e) {
                          return control_exponent<second_score_design>(
                              (*job)[e], KnownExponent{Score::spacing, Memory::off, statistic, 0.0});
                      })
                      | std::ranges::to<std::vector>();
        std::ranges::sort(values);
        const auto n = values.size();
        return (n % 2 == 1) ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
    };
    return std::format("median {:.4f}, 90th percentile {:.4f}, largest {:.4f}, sum {:.4f}",
                       median_of(Statistic::median), median_of(Statistic::q90), median_of(Statistic::largest),
                       median_of(Statistic::sum));
}

// ---------------------------------------------------------------------------------------------------------------------
// All the tests
// ---------------------------------------------------------------------------------------------------------------------

// The comparison with the vector evaluator and the identity of the arms, on the first two episodes, then the guard.
[[nodiscard]] inline auto model_tests(const std::span<const Episode> eps) -> std::vector<TestResult>
{
    auto results = std::vector<TestResult>{};
    for (const auto& ep : eps.first(2)) {
        for (const auto& p : scanned_params) {
            for (const auto memory : memories) {
                // In place: the results are collected in the order they are printed.
                results.push_back(test_agreement(ep, p, memory));
                results.push_back(test_held_identical(ep, p, memory));
                results.push_back(test_two_scores(ep, p, memory));
            }
        }
    }
    for (const auto memory : memories) {
        results.push_back(test_holding({0.5f, 4.0f}, memory));
        results.push_back(test_holding({0.2f, 0.5f}, memory));
    }
    return results;
}

template <curve_design D>
[[nodiscard]] auto job_tests(const std::span<const Episode> eps) -> std::vector<TestResult>
{
    const auto one = test_job<D>(eps, 1, ten_hz_scale);
    const auto four = test_job<D>(eps, 4, ten_hz_scale);
    if (!one || !four) {
        return {{std::format("the self-test's job, design {}", D::name), false, one ? four.error() : one.error()}};
    }
    return {test_thread_independence<D>(*one, *four), test_rows_rebuild<D>(eps, *one),
            test_text_round_trip<D>(eps, *one)};
}

// The self-test's episodes taken as if sampled at 30 frames per second, for the job at that rate: its grid, its common
// points, its stride and its tables.
[[nodiscard]] inline auto at_thirty(const std::span<const Episode> eps) -> std::vector<Episode>
{
    return eps | std::views::transform([](Episode e) {
               e.frame_rate = 30;
               e.format_version = 2;
               return e;
           })
           | std::ranges::to<std::vector>();
}

// The job of design D at 30 frames per second with the step counts 1 to 16: the rows rebuild every curve, the counts
// on the common points and the table read back.
template <curve_design D>
[[nodiscard]] auto job_tests_at_thirty(const std::span<const Episode> eps) -> std::vector<TestResult>
{
    const auto thirty = at_thirty(eps);
    const auto job = test_job<D>(thirty, 4, test_scales[2]);
    if (!job) {
        return {{std::format("the self-test's job at 30 frames per second, design {}", D::name), false, job.error()}};
    }
    return {test_rows_rebuild<D>(thirty, *job), test_text_round_trip<D>(thirty, *job)};
}

// The settings a run at 10 frames per second uses: the scoring interval of one frame and, in the phase that runs first,
// the memory on.
[[nodiscard]] inline auto test_settings() -> TestResult
{
    const auto s = run_settings(Memory::on, ten_hz_scale);
    return {"settings after the tests", s.ar_residual_stride == 1 && !s.w99_sumo_memoryless,
            std::format("ar_residual_stride {}, w99_sumo_memoryless {}", s.ar_residual_stride, s.w99_sumo_memoryless)};
}

// The scale of a run: 10 and 30 frames per second are taken with the step counts 1 to 16, 3 to 48 at 10 only, and 25
// at neither; the episodes of a run must share one rate; and the stride, the grid and the step agree between a 10 Hz
// run at 3k steps and a 30 Hz run at k steps.
[[nodiscard]] inline auto test_scale_rules(const Episode& ep) -> TestResult
{
    const auto taken = run_scale(10, StepList::from_one).has_value() && run_scale(10, StepList::from_three).has_value()
                       && run_scale(30, StepList::from_one).has_value();
    const auto refused = !run_scale(30, StepList::from_three) && !run_scale(25, StepList::from_one)
                         && !run_scale(20, StepList::from_one);
    auto other = ep;
    other.frame_rate = 30;
    const auto mixed = std::array{ep, other};
    const auto same = std::array{ep, ep};
    const auto one_rate = !common_rate(mixed) && common_rate(same) == std::optional{10}.value()
                          && !common_rate(std::span<const Episode>{});
    const auto thirty = Scale{30, StepList::from_one};
    const auto ten_three = Scale{10, StepList::from_three};
    const auto agree = std::ranges::all_of(std::views::iota(std::size_t{0}, step_list_size), [&](const std::size_t s) {
        return thirty.intervals(base_intervals, s) == ten_three.intervals(base_intervals, s)
               && same_bits(std::array{thirty.step(s)}, std::array{ten_three.step(s)})
               && thirty.common_stride(s) == ten_three.common_stride(s);
    });
    const auto stride = thirty.stride() == 3 && ten_hz_scale.stride() == 1
                        && run_settings(Memory::on, thirty).ar_residual_stride == 3;
    return {"the scale of a run", taken && refused && one_rate && agree && stride,
            std::format("rates and lists taken {}, refused {}; one rate per run {}; 10 Hz at 3k and 30 Hz at k agree "
                        "in intervals, h and common stride {}; strides 1 and 3 {}",
                        yes_no(taken), yes_no(refused), yes_no(one_rate), yes_no(agree), yes_no(stride))};
}

[[nodiscard]] inline auto all_tests(const std::span<const Episode> eps) -> std::vector<TestResult>
{
    auto results = std::vector<TestResult>{test_made_up_curve(),  test_grid(scanned_params[0]),
                                           test_grid(scanned_params[1]), test_refusals(),
                                           test_args(),           test_parsing(eps[1]),
                                           test_parsing_version_2(eps[1]), test_scale_rules(eps[1])};
    std::ranges::move(model_tests(eps), std::back_inserter(results));
    std::ranges::move(job_tests<refinement_design>(eps), std::back_inserter(results));
    std::ranges::move(job_tests<second_score_design>(eps), std::back_inserter(results));
    std::ranges::move(job_tests_at_thirty<refinement_design>(eps), std::back_inserter(results));
    std::ranges::move(control_tests(), std::back_inserter(results));
    results.push_back(test_settings());
    return results;
}

[[nodiscard]] inline auto run_self_tests() -> int
{
    const auto eps = synthetic_episodes();
    const auto results = all_tests(eps);
    for (const auto& r : results) {
        std::println("{} {}: {}", r.pass ? "PASS" : "FAIL", r.name, r.detail);
    }
    std::println("Not judged: points of the k = 1 grid along cc3 and cc4 where the held arm differs from the main arm "
                 "at k = 8 on synthetic episode {}, memory on: {} and {} of {}.",
                 eps[0].header.episode_id, held_difference_count(eps[0], scanned_params[0]),
                 held_difference_count(eps[0], scanned_params[1]), test_points(scanned_params[0]).size());
    std::println("Not judged: the controls' exponents under the score on the spacing with the memory off, medians over "
                 "the {} control episodes: {}.",
                 control_specs.size(), control_spacing_exponents());
    const auto n_fail = std::ranges::count_if(results, [](const TestResult& r) { return !r.pass; });
    std::println("{} tests, {} failed. {}", results.size(), n_fail, n_fail == 0 ? "SELF-TEST PASS" : "SELF-TEST FAIL");
    return n_fail == 0 ? 0 : 1;
}

} // namespace refine
