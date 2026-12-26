// The tests of the detector on made-up functions whose answer is known, the self-tests of the traced copies and the
// step map, and the tests of the reading of an episode file. The thresholds are the ones in switch_check_core.hpp and
// are not changed here.
#pragma once

#include "switch_check_data.hpp"
#include "switch_check_models.hpp"
#include "switch_check_report.hpp"
#include "switch_check_scan.hpp"

#include "car_following/observed_accel.hpp"
#include "car_following/replay.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace switch_check {

// The made-up functions put their feature at this value of a coordinate whose range is 1, so the segment runs from
// 0.32 to 0.42 and the grid's spacing is 5e-5.
inline constexpr float test_feature = 0.3713f;
inline constexpr float test_centre = 0.37f;
inline constexpr std::size_t test_clamp_id = 2;

// A made-up step map. The function gives the acceleration from the coordinate and records its own comparisons with
// ids 0 and 1. The next speed adds the clamp at zero, as the replay does.
template <class A>
[[nodiscard]] auto test_probe(const A accel, const float speed) noexcept
{
    return [accel, speed](const float x) noexcept -> Evaluation {
        auto t = Trace<>{};
        const auto a = accel(x, t);
        const auto v = t.max(test_clamp_id, 0.0f, speed + a * 0.1f);
        return {t.signature(), {v, a, a}, true};
    };
}

[[nodiscard]] inline auto test_spec(const float centre, const bool truncate_at_zero) -> SegmentSpec
{
    return segment_for(Coordinate{"x", 0, 1.0, truncate_at_zero, false, 0.0, 0.0}, centre);
}

[[nodiscard]] inline auto count_events(const SegmentResult& r, const EventKind kind) noexcept -> std::size_t
{
    return static_cast<std::size_t>(
        std::ranges::count_if(r.events, [kind](const EventRecord& e) { return e.kind == kind; }));
}

[[nodiscard]] inline auto count_jumps(const SegmentResult& r) noexcept -> std::size_t
{
    return static_cast<std::size_t>(
        std::ranges::count_if(r.crossings, [](const CrossingRecord& c) { return any_of(c.jump); }));
}

[[nodiscard]] inline auto near(const double value, const double target, const double tolerance) noexcept -> bool
{
    return cmp::le(std::abs(value - target), tolerance);
}

[[nodiscard]] inline auto print_result(const std::string_view name, const bool pass) -> bool
{
    std::cout << std::format("{}  {}\n", pass ? "PASS" : "FAIL", name);
    return pass;
}

// A jump of a known size, J in the acceleration on a slope of 1, at a speed of 10 m/s.
[[nodiscard]] inline auto step_result(const float jump, const float speed) -> SegmentResult
{
    const auto f = [jump](const float x, Trace<>& t) noexcept {
        return x + (t.gt(0, x, test_feature) ? jump : 0.0f);
    };
    return scan_segment(test_probe(f, speed), test_spec(test_centre, false));
}

[[nodiscard]] inline auto test_known_jump() -> bool
{
    const auto r = step_result(0.5f, 10.0f);
    return r.crossings.size() == 1 && r.events.empty() && r.crossings[0].jump == std::array{true, true, true}
        && near(r.crossings[0].change.fine[returned_accel], 0.5, 1e-3)
        && near(r.crossings[0].change.fine[next_speed], 0.05, 1e-4) && r.changed_between_crossings;
}

// A jump of 1.25 times the threshold is a jump in every output, and one of 0.75 times it is not.
[[nodiscard]] inline auto test_threshold_jumps() -> bool
{
    const auto above = step_result(1.25e-3f, 10.0f);
    const auto below = step_result(0.75e-3f, 10.0f);
    return above.crossings.size() == 1 && above.crossings[0].jump == std::array{true, true, true}
        && below.crossings.size() == 1 && !any_of(below.crossings[0].jump) && above.events.empty()
        && below.events.empty();
}

[[nodiscard]] inline auto test_kink() -> bool
{
    const auto f = [](const float x, Trace<>& t) noexcept {
        return 3.0f * t.min(0, x, test_feature);
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(test_centre, false));
    return r.crossings.size() == 1 && count_jumps(r) == 0 && r.events.empty();
}

// A logistic step of width 2e-6, far narrower than the grid's spacing of 5e-5 and with no comparison. It is
// continuous, so it must give no jump and no unexplained change, and the screen must have searched it.
[[nodiscard]] inline auto test_steep_logistic() -> bool
{
    const auto f = [](const float x, Trace<>& /*unused*/) noexcept {
        return 2.0f / (1.0f + std::exp(-(x - test_feature) / 2e-6f));
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(test_centre, false));
    return r.crossings.empty() && r.events.empty() && r.zooms > 0;
}

// A square root at the edge of its domain, on a coordinate truncated at zero. The crossing at zero is measured from
// above and is continuous.
[[nodiscard]] inline auto test_sqrt_edge() -> bool
{
    const auto f = [](const float x, Trace<>& t) noexcept {
        return t.gt(0, x, 0.0f) ? std::sqrt(x) : 0.0f;
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(0.02f, true));
    return r.crossings.size() == 1 && r.crossings[0].below == 0.0f && count_jumps(r) == 0 && r.events.empty();
}

// Two surfaces 2e-6 apart, inside one interval of the grid: a jump of 1 and a jump of -0.5.
[[nodiscard]] inline auto test_close_surfaces() -> bool
{
    const auto f = [](const float x, Trace<>& t) noexcept {
        return x + (t.gt(0, x, test_feature) ? 1.0f : 0.0f) - (t.gt(1, x, test_feature + 2e-6f) ? 0.5f : 0.0f);
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(test_centre, false));
    return r.crossings.size() == 2 && count_jumps(r) == 2 && r.events.empty()
        && near(r.crossings[0].change.fine[returned_accel], 1.0, 1e-3)
        && near(r.crossings[1].change.fine[returned_accel], 0.5, 1e-3);
}

// A jump of 2 m/s^2 in the acceleration of a follower at 0.05 m/s, whom the clamp stops on both sides. The next speed
// does not jump, and the returned acceleration does.
[[nodiscard]] inline auto test_clamp_hides_jump() -> bool
{
    const auto f = [](const float x, Trace<>& t) noexcept {
        return t.gt(0, x, test_feature) ? -3.0f : -1.0f;
    };
    const auto r = scan_segment(test_probe(f, 0.05f), test_spec(test_centre, false));
    return r.crossings.size() == 1 && !r.crossings[0].jump[next_speed] && r.crossings[0].jump[returned_accel]
        && near(r.crossings[0].change.fine[returned_accel], 2.0, 1e-6) && r.events.empty();
}

// A jump of 0.5 whose comparison is not recorded must be reported once as unexplained.
[[nodiscard]] inline auto test_unrecorded_jump() -> bool
{
    const auto f = [](const float x, Trace<>& /*unused*/) noexcept {
        return x + (cmp::gt(x, test_feature) ? 0.5f : 0.0f);
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(test_centre, false));
    return r.crossings.empty() && count_events(r, EventKind::unexplained) == 1 && r.events.size() == 1;
}

// Whether comparison 0 changed outcome at a crossing.
[[nodiscard]] inline auto first_comparison_changed(const CrossingRecord& c) noexcept -> bool
{
    return ((c.below_signature.outcome ^ c.above_signature.outcome) & 1u) != 0;
}

// A pole, 1 / d with d = x - x0, whose sign is recorded. It is a jump, and its size tells it from a switch. The clamp
// at zero adds a second crossing, a kink, where 10 + 0.1 / d reaches zero at d = -0.01. The pole lies halfway between
// two floats, so that no evaluated value is infinite.
[[nodiscard]] inline auto test_pole() -> bool
{
    const auto f = [](const float x, Trace<>& t) noexcept {
        const auto pole = static_cast<double>(test_feature)
                        + 0.5 * static_cast<double>(std::nextafter(test_feature, 1.0f) - test_feature);
        const auto d = static_cast<float>(static_cast<double>(x) - pole);
        t.gt(0, d, 0.0f);
        return 1.0f / d;
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(test_centre, false));
    const auto pole = std::ranges::find_if(r.crossings, first_comparison_changed);
    return r.crossings.size() == 2 && pole != r.crossings.end() && pole->jump[returned_accel]
        && cmp::gt(pole->change.fine[returned_accel], 1e3) && count_jumps(r) == 1
        && count_events(r, EventKind::unexplained) == 0;
}

// A logarithm that is not a number below its feature must give events of their own and no jump.
[[nodiscard]] inline auto test_non_finite() -> bool
{
    const auto f = [](const float x, Trace<>& /*unused*/) noexcept {
        return std::log(x - test_feature);
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(test_centre, false));
    return count_events(r, EventKind::non_finite) > 0 && count_events(r, EventKind::unexplained) == 0
        && count_jumps(r) == 0;
}

// A function that the coordinate reaches only through a comparison never changes between crossings.
[[nodiscard]] inline auto test_comparison_only() -> bool
{
    const auto f = [](const float x, Trace<>& t) noexcept {
        return t.gt(0, x, test_feature) ? 1.0f : 2.0f;
    };
    const auto r = scan_segment(test_probe(f, 10.0f), test_spec(test_centre, false));
    return r.crossings.size() == 1 && count_jumps(r) == 1 && !r.changed_between_crossings;
}

struct TestCase {
    std::string_view name;
    bool (*run)();
};

inline constexpr std::array detector_tests{
    TestCase{"detector: a jump of known size", test_known_jump},
    TestCase{"detector: jumps just above and just below the threshold", test_threshold_jumps},
    TestCase{"detector: a kink with no jump", test_kink},
    TestCase{"detector: a steep continuous logistic step narrower than the grid", test_steep_logistic},
    TestCase{"detector: a square root at the edge of its domain", test_sqrt_edge},
    TestCase{"detector: two surfaces close together", test_close_surfaces},
    TestCase{"detector: a jump hidden by the clamp at zero", test_clamp_hides_jump},
    TestCase{"detector: a jump with no recorded comparison is unexplained", test_unrecorded_jump},
    TestCase{"detector: a pole is a jump of large size", test_pole},
    TestCase{"detector: values that are not finite are events", test_non_finite},
    TestCase{"detector: a coordinate that enters only through a comparison", test_comparison_only},
};

// Runs every test in order, printing each result, and passes if all pass.
template <std::size_t N>
[[nodiscard]] auto run_tests(const std::array<TestCase, N>& tests) -> bool
{
    return std::ranges::fold_left(tests, true, [](const bool all, const TestCase& t) {
        return print_result(t.name, t.run()) && all;
    });
}

// The base formulation of Wiedemann 99 at its defaults, follower and leader at 20 m/s, moved along the gap. Below
// cc0 + 20 cc1 = 19.5 m the follower brakes by cc7 = 0.25 m/s^2, from there to cc2 = 4 m further its acceleration is
// zero, and beyond it is that of free driving, 3.5 - 2 * 20 / 22.22 m/s^2. Each edge must jump by the difference in the
// returned acceleration and by a tenth of that, one step of 0.1 s, in the next speed, and the model stores nothing.
[[nodiscard]] inline auto test_w99_range_edges() -> bool
{
    const auto edge_jumps = [](const float edge, const double jump) {
        const auto p = ModelPoint<W99Check>{
            {edge + 0.01f, 20.0f, 20.0f, 0.0f, 0.0f}, cf::parameter_defaults<cf::w99::params>, Origin{}};
        const auto probe = [&p](const float x) noexcept {
            return evaluate<W99Check>(with_value<W99Check>(p, 0, x), run_settings);
        };
        const auto r = scan_segment(probe, segment_for(coordinates<W99Check>()[0], p.state.gap));
        return std::ranges::any_of(r.crossings, [edge, jump](const CrossingRecord& c) {
            return near(c.below, edge, 1e-4) && near(c.change.fine[returned_accel], jump, 1e-3)
                && near(c.change.fine[next_speed], 0.1 * jump, 1e-4) && c.jump[next_speed] && !c.jump[stored_accel];
        });
    };
    return edge_jumps(19.5f, 0.25) && edge_jumps(23.5f, 3.5 - 2.0 * 20.0 / 22.22);
}

// ---------------------------------------------------------------------------------------------------------------------
// The self-tests of the traced copies and of the step map, on made-up states.
// ---------------------------------------------------------------------------------------------------------------------

// The number of made-up points on which each traced copy is compared with its kernel, and the number on which the
// step map is compared with one frame of the replay.
inline constexpr std::size_t self_test_match_points = 200000;
inline constexpr std::size_t self_test_replay_points = 5000;

template <CheckedModel M>
[[nodiscard]] auto synthetic_points(const std::size_t count, const std::uint64_t seed) -> std::vector<ModelPoint<M>>
{
    const auto pool = synthetic_frames(count, seed);
    auto points = draw_points<M>(pool, count, seed + 1);
    for (std::size_t i = 0; i < points.size(); i += 33) {
        points[i].state.a_prev = 0.0f;  // In place: a stored acceleration of exactly zero at every 33rd point.
    }
    return points;
}

// The listed comparisons not seen with both outcomes, each with the outcomes that were seen.
template <CheckedModel M>
[[nodiscard]] auto unseen_text(const std::uint64_t seen_true, const std::uint64_t seen_false) -> std::string
{
    constexpr auto list = all_comparisons<M>();
    return std::views::iota(std::size_t{0}, list.size())
           | std::views::filter([&](const std::size_t k) { return (seen_true & seen_false & (std::uint64_t{1} << k)) == 0; })
           | std::views::transform([&](const std::size_t k) {
                 const auto bit = std::uint64_t{1} << k;
                 const auto seen = std::string{(seen_true & bit) != 0 ? "true" : ""} + ((seen_false & bit) != 0 ? "false" : "");
                 return std::format(" {} (seen: {})", list[k].id, seen.empty() ? "never" : seen);
             })
           | std::views::join | std::ranges::to<std::string>();
}

// The traced copy and the kernel agree bit for bit at every made-up point. The test also reports how many listed
// comparisons were seen with both outcomes.
template <CheckedModel M>
[[nodiscard]] auto test_bit_match(const std::string_view name, const std::uint64_t seed) -> bool
{
    struct tally {
        std::size_t mismatches;
        std::uint64_t seen_true;
        std::uint64_t seen_false;
    };
    const auto points = synthetic_points<M>(self_test_match_points, seed);
    const auto t = std::ranges::fold_left(points, tally{}, [](const tally a, const ModelPoint<M>& p) {
        const auto e = evaluate<M>(p, run_settings);
        return tally{a.mismatches + (e.matches_kernel ? 0 : 1), a.seen_true | (e.signature.executed & e.signature.outcome),
                     a.seen_false | (e.signature.executed & ~e.signature.outcome)};
    });
    const auto both = std::popcount(t.seen_true & t.seen_false);
    const auto missing = unseen_text<M>(t.seen_true, t.seen_false);
    std::cout << std::format("      {}: {} points, {} mismatches, {} of {} comparisons seen with both outcomes;"
                             " not both:{}\n",
                             name, points.size(), t.mismatches, both, all_comparisons<M>().size(),
                             missing.empty() ? " none" : missing);
    return print_result(std::format("traced copy of {} matches its kernel bit for bit", name), t.mismatches == 0);
}

// Builds an episode of two frames whose first frame gives the point's state, so that one frame of the scalar replay
// can be compared with the step map.
template <CheckedModel M>
[[nodiscard]] auto two_frame_episode(const ModelPoint<M>& p) -> cf::Episode
{
    constexpr auto length = 4.5f;
    constexpr auto dt = frame_step;
    const auto& s = p.state;
    const auto x0 = 100.0f;
    const auto xl0 = x0 + s.gap + length;
    const auto vl1 = s.v_leader + s.a_leader * dt;
    return cf::Episode{
        .header = {.n_frames = 2, .L_leader = length},
        .frames = {{0, xl0, s.v_leader, x0, s.speed, 0.0f, 0.0f},
                   {1, xl0 + 0.5f * (s.v_leader + vl1) * dt, vl1, x0 + s.speed * dt, s.speed + s.a_prev * dt, 0.0f,
                    0.0f}},
    };
}

template <CheckedModel M>
[[nodiscard]] auto replay_agrees(const ModelPoint<M>& p) -> bool
{
    const auto ep = two_frame_episode<M>(p);
    const auto params = cf::make_parameters<M::kernel::template params, float>(p.params);
    const auto r = cf::replay_episode<typename M::kernel>(ep, params, run_settings);
    const auto& f0 = ep.frames[0];
    // The inputs as the replay itself forms them, and the stored acceleration as the replay seeds it.
    const auto gap = cf::gap_between(cf::to_position(f0.x_leader), cf::to_position(f0.x_follower), ep.header.L_leader);
    const auto state = StepState{gap, f0.v_follower, f0.v_leader,
                                 cf::observed_leader_accel(ep, 0), cf::observed_initial_accel(ep)};
    const auto e = evaluate<M>(ModelPoint<M>{state, p.params, p.origin}, run_settings);
    return e.matches_kernel && same_bits(e.outputs[next_speed], r.v_sim[1]);
}

template <CheckedModel M>
[[nodiscard]] auto test_replay_frame(const std::string_view name, const std::uint64_t seed) -> bool
{
    const auto points = synthetic_points<M>(self_test_replay_points, seed);
    const auto failures = std::ranges::count_if(points, [](const ModelPoint<M>& p) { return !replay_agrees<M>(p); });
    return print_result(std::format("step map of {} agrees with one frame of replay_episode ({} points, {} differ)", name,
                                    points.size(), failures),
                        failures == 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// The reading of an episode file, on files written to the folder for temporary files.
// ---------------------------------------------------------------------------------------------------------------------

// An episode of four finite frames at the given rate, to be written as a file of version 2.
[[nodiscard]] inline auto file_test_episode(const std::int32_t rate) -> cf::Episode
{
    return cf::Episode{
        .header = {.episode_id = 7, .n_frames = 4, .L_leader = 4.5f, .L_follower = 4.5f},
        .frames = {{0, 30.0f, 10.0f, 10.0f, 10.0f, 15.5f, 0.0f},
                   {1, 31.0f, 10.0f, 11.0f, 10.0f, 15.5f, 0.0f},
                   {2, 32.0f, 10.0f, 12.0f, 10.0f, 15.5f, 0.0f},
                   {3, 33.0f, 10.0f, 13.0f, 10.0f, 15.5f, 0.0f}},
        .frame_rate = rate,
        .format_version = 2,
    };
}

// The bytes of a file of version 2: the header with the marker in its count of frames, the extension with the true
// count and the rate, then the frames.
[[nodiscard]] inline auto version_2_file_bytes(const cf::Episode& ep) -> std::vector<std::byte>
{
    const auto offset = sizeof(cf::EpisodeHeader) + sizeof(cf::EpisodeExtension);
    auto out = std::vector<std::byte>(offset + ep.frames.size() * sizeof(cf::FrameData));
    auto header = ep.header;
    header.n_frames = cf::version_2_marker;
    const auto extension = cf::EpisodeExtension{2, ep.header.n_frames, ep.frame_rate};
    std::memcpy(out.data(), &header, sizeof(header));
    std::memcpy(out.data() + sizeof(cf::EpisodeHeader), &extension, sizeof(extension));
    std::memcpy(out.data() + offset, ep.frames.data(), ep.frames.size() * sizeof(cf::FrameData));
    return out;
}

// The bytes with the 4-byte integer at the offset replaced by the value.
[[nodiscard]] inline auto with_int_at(std::vector<std::byte> bytes, const std::size_t offset, const std::int32_t value)
    -> std::vector<std::byte>
{
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
    return bytes;
}

inline auto write_test_file(const std::filesystem::path& path, const std::vector<std::byte>& bytes) -> void
{
    auto out = std::ofstream(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

// Whether read_episode accepts the bytes, written to a file of the tests' own, which is removed afterwards.
[[nodiscard]] inline auto reads_episode(const std::vector<std::byte>& bytes) -> bool
{
    const auto path = std::filesystem::temp_directory_path() / "switch_check_test_episode.bin";
    write_test_file(path, bytes);
    const auto read = read_episode(path);
    auto ec = std::error_code{};
    std::filesystem::remove(path, ec);
    return read.has_value() && read->frame_rate == frame_rate && read->header.n_frames == 4
        && read->frames.size() == 4;
}

// A file of version 2 at the check's rate is read, and one with a wrong version field, a count other than the frames
// present, trailing bytes that are not a whole frame, or a rate other than the check's is refused.
[[nodiscard]] inline auto test_episode_files() -> bool
{
    constexpr auto version_offset = sizeof(cf::EpisodeHeader) + offsetof(cf::EpisodeExtension, version);
    constexpr auto count_offset = sizeof(cf::EpisodeHeader) + offsetof(cf::EpisodeExtension, n_frames);
    const auto valid = version_2_file_bytes(file_test_episode(frame_rate));
    auto trailing = valid;
    trailing.resize(valid.size() + sizeof(cf::FrameData) / 2);
    const auto results = std::array{
        print_result(std::format("episode file: a valid file of version 2 at {} frames per second is read", frame_rate),
                     reads_episode(valid)),
        print_result("episode file: a version field other than 2 is refused",
                     !reads_episode(with_int_at(valid, version_offset, 3))),
        print_result("episode file: a count other than the frames present is refused",
                     !reads_episode(with_int_at(valid, count_offset, 5))),
        print_result("episode file: trailing bytes that are not a whole frame are refused", !reads_episode(trailing)),
        print_result("episode file: a valid file at 25 frames per second is refused",
                     !reads_episode(version_2_file_bytes(file_test_episode(25)))),
        print_result("episode file: a valid file at 30 frames per second is refused",
                     !reads_episode(version_2_file_bytes(file_test_episode(30)))),
    };
    return std::ranges::all_of(results, std::identity{});
}

} // namespace switch_check
