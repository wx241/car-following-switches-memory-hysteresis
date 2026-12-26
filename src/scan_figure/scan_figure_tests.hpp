// The self-test of the scans. It builds its episodes in code and reads no file. It checks the scalar likelihood
// against the vector evaluator, the curves, the counts of changes and distinct values, the number of scored residuals,
// the episode rule and the reading of an episode.
#pragma once

#include "scan_figure_core.hpp"
#include "scan_figure_record.hpp"

#include "car_following/replay_ar_simd.hpp"
#include "car_following/replay_substep_simd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <iterator>
#include <limits>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <vector>

namespace scan_figure {

struct TestResult {
    std::string name;
    bool pass;
    std::string detail;
};

// ---------------------------------------------------------------------------------------------------------------------
// Synthetic episodes
// ---------------------------------------------------------------------------------------------------------------------

// A knot of the leader's speed profile: a time in seconds and a speed in metres per second.
struct Knot {
    double t;
    double v;
};

// The leader's speed at time t, linear between the knots and constant beyond the ends.
[[nodiscard]] constexpr auto piecewise_speed(std::span<const Knot> knots, const double t) noexcept -> double
{
    if (cmp::le(t, knots.front().t)) {
        return knots.front().v;
    }
    const auto next = std::ranges::find_if(knots, [t](const Knot& k) { return cmp::gt(k.t, t); });
    if (next == knots.end()) {
        return knots.back().v;
    }
    const auto& a = *std::prev(next);
    return a.v + (next->v - a.v) * (t - a.t) / (next->t - a.t);
}

// The follower that produces the synthetic observations: the intelligent driver model in double with fixed parameters
// (v0 30 m/s, s0 2 m, T 1.2 s, a 1.5 m/s^2, b 2 m/s^2). Any plausible follower serves.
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

// An episode of frames 0.1 s apart. The leader's position is the trapezoidal integral of its speed, so no change of
// leader is found. Positions are of the front of each vehicle and the gap subtracts the leader's length, as the
// replay does. The follower moves by the replay's forward Euler step.
[[nodiscard]] inline auto make_episode(const SyntheticSpec& s) -> cf::Episode
{
    constexpr double dt = 0.1;
    constexpr double length = 4.5;
    auto ep = cf::Episode{};
    ep.header = cf::EpisodeHeader{.episode_id = s.id,
                                  .n_frames = s.n_frames,
                                  .L_leader = static_cast<float>(length),
                                  .L_follower = static_cast<float>(length)};
    auto xl = s.gap0 + length;
    auto xf = 0.0;
    auto vf = s.v_follower0;
    for (std::int32_t k = 0; k < s.n_frames; ++k) {
        // In place: the two vehicles move frame by frame.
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

// Three episodes. The first two stop and go and meet the rule; the third never stops and does not.
inline constexpr std::array<Knot, 8> stop_and_go{{{0, 10}, {5, 0}, {10, 0}, {16, 9}, {25, 9}, {30, 2}, {34, 2}, {40, 8}}};
inline constexpr std::array<Knot, 8> long_stop{{{0, 8}, {6, 0}, {9, 0}, {15, 12}, {30, 12}, {36, 1}, {42, 6}, {60, 6}}};
inline constexpr std::array<Knot, 3> no_stop{{{0, 15}, {20, 12}, {40, 15}}};

[[nodiscard]] inline auto synthetic_episodes() -> std::array<cf::Episode, 3>
{
    return {make_episode({0, 400, 20.0, 12.0, stop_and_go}), make_episode({1, 600, 15.0, 9.5, long_stop}),
            make_episode({2, 400, 30.0, 15.0, no_stop})};
}

// ---------------------------------------------------------------------------------------------------------------------
// The scalar likelihood against the vector evaluator
// ---------------------------------------------------------------------------------------------------------------------

// The two may differ by rounding, since the vector kernels use fused multiply-adds and the scalar models do not, and a
// threshold can turn that into a larger difference at a few points. Two values agree when they differ by at most 1e-4
// of the larger magnitude, or by 1e-4 nats when both are below 1 in magnitude. The test allows one point in a hundred
// outside that tolerance.
inline constexpr double agreement_tolerance = 1e-4;
inline constexpr std::size_t agreement_exception_divisor = 100;
inline constexpr std::size_t n_random_points = 32;
inline constexpr std::uint64_t agreement_seed = 20261118;

[[nodiscard]] inline auto relative_difference(const float s, const float v) noexcept -> double
{
    if (std::bit_cast<std::uint32_t>(s) == std::bit_cast<std::uint32_t>(v)) {
        return 0.0;
    }
    if (!is_scored(s) || !is_scored(v)) {
        return (is_scored(s) == is_scored(v)) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    const auto ds = static_cast<double>(s);
    const auto dv = static_cast<double>(v);
    return std::abs(ds - dv) / std::max({1.0, std::abs(ds), std::abs(dv)});
}

// A draw in [0, 1): the generator's 64 bits scaled by 2^-64 in double, held below 1 where the rounding to double
// reaches it. The map is written out so that every compiler draws the same values.
[[nodiscard]] inline auto unit_draw(std::mt19937_64& g) noexcept -> double
{
    return std::min(static_cast<double>(g()) * 0x1.0p-64, 0x1.fffffffffffffp-1);
}

// A point drawn uniformly from the box, with z1 = z2 = 0.
template <cf::model M>
[[nodiscard]] auto random_point(std::mt19937_64& g) -> Point<M>
{
    auto p = Point<M>{};
    for (std::size_t q = 0; q < param_count<M>; ++q) {
        // In place: the generator advances draw by draw, in the order of the parameters.
        const auto box = box_axis<M>(q);
        p[q] = static_cast<float>(box.lo + (box.hi - box.lo) * unit_draw(g));
    }
    return p;
}

// The centre, 32 points drawn uniformly from the box with z1 = z2 = 0, and the 8,001 points of the whole range along
// the curve's parameter.
template <cf::model M>
[[nodiscard]] auto agreement_points(const CurveSpec& spec) -> std::vector<Point<M>>
{
    const auto centre = centre_point<M>();
    auto rng = std::mt19937_64{agreement_seed};
    auto pts = std::vector<Point<M>>{centre};
    for (std::size_t i = 0; i < n_random_points; ++i) {
        // In place: the points are drawn strictly in order from the one generator.
        pts.push_back(random_point<M>(rng));
    }
    pts.append_range(grid_values(window_axis<M>(spec.param, Window::full)) | std::views::transform([&](const float x) {
                         auto p = centre;
                         p[spec.param] = x;
                         return p;
                     }));
    return pts;
}

struct Agreement {
    std::size_t n{};
    std::size_t identical{};
    std::size_t outside{};
    double largest{};
    double largest_absolute{};  // in nats, over the points where both values are scored
};

// The vector evaluator against the scalar objective at one step per frame.
template <cf::model M>
[[nodiscard]] auto compare_with_vector(const cf::Episode& ep, std::span<const Point<M>> pts, const cf::settings& set)
    -> Agreement
{
    const auto vec = cf::ar_simd_evaluator<M, ar_order, cf::ar_observable::speed>::evaluate(ep, pts, set);
    const auto scalar = pts | std::views::transform([&](const Point<M>& p) { return objective<M>(ep, p, 1, set); })
                        | std::ranges::to<std::vector>();
    const auto rel = std::views::zip_transform(relative_difference, scalar, vec) | std::ranges::to<std::vector>();
    const auto same_bits = std::views::zip_transform(
        [](const float s, const float v) { return std::bit_cast<std::uint32_t>(s) == std::bit_cast<std::uint32_t>(v); },
        scalar, vec);
    const auto absolute = std::views::zip_transform(
        [](const float s, const float v) {
            return (is_scored(s) && is_scored(v)) ? std::abs(static_cast<double>(s) - static_cast<double>(v)) : 0.0;
        },
        scalar, vec);
    return {.n = pts.size(),
            .identical = static_cast<std::size_t>(std::ranges::count(same_bits, true)),
            .outside = static_cast<std::size_t>(
                std::ranges::count_if(rel, [](const double r) { return cmp::gt(r, agreement_tolerance); })),
            .largest = std::ranges::max(rel),
            .largest_absolute = std::ranges::max(absolute)};
}

[[nodiscard]] inline auto spec_label(const CurveSpec& spec) -> std::string
{
    return visit_model(spec.model, [&]<class M>(std::type_identity<M>) {
        return std::format("{}, memory {}, {}", M::name, memory_name(spec.memory),
                           cf::parameter_names<M::template params>[spec.param]);
    });
}

[[nodiscard]] inline auto test_agreement(const cf::Episode& ep, const CurveSpec& spec) -> TestResult
{
    return visit_model(spec.model, [&]<class M>(std::type_identity<M>) {
        const auto pts = agreement_points<M>(spec);
        const auto a = compare_with_vector<M>(ep, pts, settings_for(spec.memory));
        const auto allowed = a.n / agreement_exception_divisor;
        return TestResult{std::format("scalar against vector, episode {}, {}", ep.header.episode_id, spec_label(spec)),
                          a.outside <= allowed,
                          std::format("{} points, {} bit-identical, {} outside the tolerance (at most {} allowed), "
                                      "largest relative difference {}, largest absolute difference {} nats",
                                      a.n, a.identical, a.outside, allowed, a.largest, a.largest_absolute)};
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// The curves, the counts, the residual count and the reading
// ---------------------------------------------------------------------------------------------------------------------

// The value at the middle of a narrow window should round to the centre itself.
[[nodiscard]] inline auto expected_middle(const Curve& c) -> float
{
    return visit_model(c.spec.model, [&]<class M>(std::type_identity<M>) { return centre_point<M>()[c.spec.param]; });
}

[[nodiscard]] inline auto check_curve(const Curve& c) -> TestResult
{
    const auto sizes_ok = c.values.size() == n_points && c.objectives.size() == n_points;
    const auto all_scored = sizes_ok && count_unscored(c.objectives) == 0;
    const auto sorted = std::ranges::is_sorted(c.values);
    const auto ends_ok = (c.window == Window::full) ? cmp::eq(c.values.front(), static_cast<float>(c.axis.lo))
                                                          && cmp::eq(c.values.back(), static_cast<float>(c.axis.hi))
                                                    : cmp::eq(c.values[n_intervals / 2], expected_middle(c));
    return {std::format("curve machinery, {}", curve_label(c)), sizes_ok && all_scored && sorted && ends_ok,
            std::format("{} values, {} objectives, {} not scored, values sorted {}, ends or middle as expected {}, "
                        "{} changes, {} distinct values",
                        c.values.size(), c.objectives.size(), count_unscored(c.objectives), yes_no(sorted),
                        yes_no(ends_ok), count_changes(c.objectives), count_distinct_scored(c.objectives))};
}

// A made-up sequence with known counts. The values are exact in binary, so the sizes of its changes between scored
// points are exact: 0.00390625, 0.0078125 and 2.5, whose median is 0.0078125 and whose sum is 2.51171875.
inline constexpr auto nan_f = std::numeric_limits<float>::quiet_NaN();
inline constexpr auto inf_f = std::numeric_limits<float>::infinity();
inline constexpr auto max_f = std::numeric_limits<float>::max();
inline constexpr std::array<float, 14> made_up{0.25f, 0.25390625f, 0.26171875f, 0.26171875f, nan_f, nan_f, 2.0f,
                                               max_f, 2.0f,        -0.5f,       -0.5f,       inf_f, 0.0f, -0.0f};
inline constexpr std::size_t made_up_changes = 9;
inline constexpr std::size_t made_up_distinct = 6;
inline constexpr std::size_t made_up_unscored = 4;
static_assert(count_changes(made_up) == made_up_changes);
static_assert(count_distinct_scored(made_up) == made_up_distinct);
static_assert(count_unscored(made_up) == made_up_unscored);

[[nodiscard]] inline auto test_counting() -> TestResult
{
    const auto changes = count_changes(made_up);
    const auto distinct = count_distinct_scored(made_up);
    const auto unscored = count_unscored(made_up);
    const auto s = summarize_changes(made_up);
    const auto sizes_ok = s && s->count == 3 && s->median == 0.0078125 && s->largest == 2.5 && s->sum == 2.51171875;
    return {"change and distinct-value counting on a made-up sequence",
            changes == made_up_changes && distinct == made_up_distinct && unscored == made_up_unscored && sizes_ok,
            std::format("changes {} (expected {}), distinct {} (expected {}), not scored {} (expected {}), "
                        "sizes of the nonzero changes as expected {}",
                        changes, made_up_changes, distinct, made_up_distinct, unscored, made_up_unscored,
                        yes_no(sizes_ok))};
}

// The objective rebuilt from the speeds the scalar replay reports, using the frames that scored_residual_count says
// are scored: the sum of squares by fused multiply-adds, and how many were summed.
[[nodiscard]] inline auto rebuilt_objective(const cf::Episode& ep, std::span<const float> speeds)
    -> std::pair<float, std::size_t>
{
    auto sum_sq = 0.0f;
    auto m = std::size_t{0};
    for (auto t = residual_stride * ar_order; t < ep.frames.size(); t += residual_stride, ++m) {
        // In place: the running sum over the scored frames.
        const auto err = speeds[t] - ep.frames[t].v_follower;
        sum_sq = cf::fused_multiply_add(err, err, sum_sq);
    }
    const auto q = static_cast<double>(sum_sq);
    const auto md = static_cast<double>(m);
    const auto valid = m > 0 && cmp::gt(q, 0.0) && std::isfinite(q);
    return {valid ? static_cast<float>(0.5 * md * std::log(q / md)) : max_f, m};
}

// With z1 = z2 = 0 both coefficients are tanh(0) = 0, so each whitened residual equals the residual, and the sum is
// accumulated by the same fused multiply-add. So the rebuilt objective must equal the replay's bit for bit, which
// checks the count of scored residuals.
[[nodiscard]] inline auto test_residual_count(const cf::Episode& ep, const std::size_t n_sub) -> TestResult
{
    using M = cf::w99_sumo;
    const auto p = centre_point<M>();
    const auto replay = cf::replay_episode_ar_substep_scalar_speeds<M, ar_order>(
        ep, std::span<const float, point_size<M>>{p}, n_sub, settings_for(Memory::on));
    const auto [rebuilt, m] = rebuilt_objective(ep, replay.speeds);
    const auto pass = m == scored_residual_count(ep.frames.size())
                   && std::bit_cast<std::uint32_t>(rebuilt) == std::bit_cast<std::uint32_t>(replay.objective);
    return {std::format("scored residual count, episode {}, {} steps per frame", ep.header.episode_id, n_sub), pass,
            std::format("{} frames, m {} by the formula and {} by the loop, objective {} returned and {} rebuilt",
                        ep.frames.size(), scored_residual_count(ep.frames.size()), m, replay.objective, rebuilt)};
}

[[nodiscard]] inline auto test_criteria(std::span<const cf::Episode> eps) -> TestResult
{
    auto short_one = eps[0];
    short_one.frames.resize(static_cast<std::size_t>(min_frames - 1));
    short_one.header.n_frames = min_frames - 1;
    const std::array c{criteria_of(eps[0]), criteria_of(eps[1]), criteria_of(eps[2]), criteria_of(short_one)};
    const auto pass = c[0].qualifies() && c[1].qualifies() && !c[2].qualifies() && !c[2].stops() && c[2].long_enough()
                   && !c[3].qualifies() && !c[3].long_enough();
    return {"episode rule on synthetic episodes", pass,
            std::format("lowest follower speeds {}, {}, {} m/s; largest closing speeds {}, {}, {} m/s; qualifies {}, "
                        "{}, {}, and {} when cut to {} frames",
                        c[0].lowest_follower_speed, c[1].lowest_follower_speed, c[2].lowest_follower_speed,
                        c[0].largest_closing_speed, c[1].largest_closing_speed, c[2].largest_closing_speed,
                        yes_no(c[0].qualifies()), yes_no(c[1].qualifies()), yes_no(c[2].qualifies()),
                        yes_no(c[3].qualifies()), min_frames - 1)};
}

// The bytes of an episode file, built in memory: the header, the extension if the episode is of version 2, then the
// frames. For version 2 the header's count of frames holds the marker, and the extension holds the true count and the
// rate.
[[nodiscard]] inline auto episode_bytes(const cf::Episode& ep) -> std::vector<std::byte>
{
    const auto offset = cf::frames_offset(ep);
    auto out = std::vector<std::byte>(offset + ep.frames.size() * sizeof(cf::FrameData));
    auto header = ep.header;
    if (ep.format_version == 2) {
        header.n_frames = cf::version_2_marker;
        const auto extension = cf::EpisodeExtension{2, ep.header.n_frames, ep.frame_rate};
        std::memcpy(out.data() + sizeof(cf::EpisodeHeader), &extension, sizeof(extension));
    }
    std::memcpy(out.data(), &header, sizeof(cf::EpisodeHeader));
    std::memcpy(out.data() + offset, ep.frames.data(), ep.frames.size() * sizeof(cf::FrameData));
    return out;
}

// The episode as a file of version 2 at the given rate.
[[nodiscard]] inline auto as_version_2(cf::Episode ep, const std::int32_t rate) -> cf::Episode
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

[[nodiscard]] inline auto test_parsing(const cf::Episode& ep) -> TestResult
{
    const auto bytes = episode_bytes(ep);
    const auto back = parse_episode(bytes);
    const auto round_trip = back && std::ranges::equal(episode_bytes(*back), bytes);
    const auto truncated = parse_episode(std::span{bytes}.first(bytes.size() - 1));
    auto too_many = bytes;
    const auto n_wrong = ep.header.n_frames + 1;
    std::memcpy(too_many.data() + offsetof(cf::EpisodeHeader, n_frames), &n_wrong, sizeof(n_wrong));
    const auto wrong_count = parse_episode(too_many);
    return {"episode parsing", round_trip && !truncated && !wrong_count,
            std::format("round trip {}, truncated file refused {}, wrong frame count refused {}", yes_no(round_trip),
                        yes_no(!truncated), yes_no(!wrong_count))};
}

// The offsets of the version field and of the count of frames in a file of version 2.
inline constexpr std::size_t version_offset = sizeof(cf::EpisodeHeader) + offsetof(cf::EpisodeExtension, version);
inline constexpr std::size_t extension_count_offset =
    sizeof(cf::EpisodeHeader) + offsetof(cf::EpisodeExtension, n_frames);

// Whether the bytes parse, and the parsed episode then carries the identifier and the scans' frame rate.
[[nodiscard]] inline auto loads(const std::vector<std::byte>& bytes, const std::int32_t id) -> bool
{
    return parse_episode(bytes).and_then([id](cf::Episode e) { return check_episode(std::move(e), id); }).has_value();
}

// A file of version 2 at the scans' rate reads back to the same bytes, and one with a wrong version field, a count
// other than the frames present, trailing bytes that are not a whole frame, or a rate other than the scans' is
// refused.
[[nodiscard]] inline auto test_parsing_version_2(const cf::Episode& ep) -> TestResult
{
    const auto id = ep.header.episode_id;
    const auto bytes = episode_bytes(as_version_2(ep, frame_rate));
    const auto back = parse_episode(bytes);
    const auto round_trip = back && back->format_version == 2 && back->frame_rate == frame_rate
                            && std::ranges::equal(episode_bytes(*back), bytes) && loads(bytes, id);
    const auto wrong_version = !loads(with_int_at(bytes, version_offset, 3), id);
    const auto wrong_count = !loads(with_int_at(bytes, extension_count_offset, ep.header.n_frames + 1), id);
    auto trailing = bytes;
    trailing.resize(bytes.size() + sizeof(cf::FrameData) / 2);
    const auto partial_frame = !loads(trailing, id);
    const auto other_rates = std::ranges::none_of(std::array{25, 30}, [&](const std::int32_t rate) {
        return loads(episode_bytes(as_version_2(ep, rate)), id);
    });
    const auto pass = round_trip && wrong_version && wrong_count && partial_frame && other_rates;
    return {"episode parsing, version 2", pass,
            std::format("round trip at {} frames per second {}, wrong version refused {}, wrong frame count refused "
                        "{}, part of a frame after the frames refused {}, 25 and 30 frames per second refused {}",
                        frame_rate, yes_no(round_trip), yes_no(wrong_version), yes_no(wrong_count),
                        yes_no(partial_frame), yes_no(other_rates))};
}

// The tests on the first two synthetic episodes: the scalar objective against the vector one for each curve at one
// step per frame, and the count of scored residuals at one and eight steps per frame.
[[nodiscard]] inline auto episode_tests(std::span<const cf::Episode> eps) -> std::vector<TestResult>
{
    const auto per_episode = [](const cf::Episode& ep) {
        auto out = curve_specs | std::views::filter([](const CurveSpec& s) { return s.n_sub == 1; })
                   | std::views::transform([&ep](const CurveSpec& s) { return test_agreement(ep, s); })
                   | std::ranges::to<std::vector>();
        out.push_back(test_residual_count(ep, 1));
        out.push_back(test_residual_count(ep, 8));
        return out;
    };
    return eps.first(2) | std::views::transform(per_episode) | std::views::join | std::ranges::to<std::vector>();
}

[[nodiscard]] inline auto run_self_tests() -> int
{
    const auto eps = synthetic_episodes();
    auto results = std::vector<TestResult>{test_counting(), test_criteria(eps), test_parsing(eps[0]),
                                           test_parsing_version_2(eps[0])};
    results.append_range(episode_tests(eps));
    results.append_range(run_all_curves(eps[0], false) | std::views::transform(check_curve));
    for (const auto& r : results) {
        std::println("{} {}: {}", r.pass ? "PASS" : "FAIL", r.name, r.detail);
    }
    const auto n_fail = std::ranges::count_if(results, [](const TestResult& r) { return !r.pass; });
    std::println("{} tests, {} failed; ar_residual_stride {}, w99_sumo_memoryless {}", results.size(), n_fail,
                 scan_settings.ar_residual_stride, scan_settings.w99_sumo_memoryless);
    return n_fail == 0 ? 0 : 1;
}

} // namespace scan_figure
