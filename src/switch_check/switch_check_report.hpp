// The check of one model over its points, the counts it keeps for each listed comparison and for each set of
// comparisons that changed together, and the rows it writes to the output files.
//
// The counts are taken on the step map, the map from the follower's state to its next state, whose outputs are the
// next speed and the stored acceleration. The acceleration the kernel returned before the clamp at zero is a
// diagnostic: its jumps are counted in columns of their own and do not make a comparison a switch.
#pragma once

#include "switch_check_data.hpp"
#include "switch_check_models.hpp"
#include "switch_check_scan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <map>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace switch_check {

// The most rows of one kind of event written to check_events.csv for one model. Every event is counted in
// check_record.txt whether or not its row is written.
inline constexpr std::size_t max_event_rows_per_kind = 2000;

// A crossing jumps on the step map if the next speed or the stored acceleration jumps.
[[nodiscard]] inline auto step_map_jump(const CrossingRecord& c) noexcept -> bool
{
    return c.jump[next_speed] || c.jump[stored_accel];
}

// A crossing whose only jump is in the returned acceleration, as where the clamp at zero gives the same next speed on
// both sides and the model stores nothing.
[[nodiscard]] inline auto returned_only(const CrossingRecord& c) noexcept -> bool
{
    return c.jump[returned_accel] && !step_map_jump(c);
}

struct ComparisonStats {
    std::uint64_t crossings{};
    std::uint64_t one_side{};
    std::uint64_t step_jumps{};
    std::uint64_t returned_only{};
    std::array<std::uint64_t, output_count> output_jumps{};
    std::uint64_t small_dv_crossings{};
    std::uint64_t small_dv_step_jumps{};
    std::uint64_t hidden{};
    std::uint64_t rounding{};
    std::uint64_t composite{};
    std::uint64_t coarse_other{};
    std::uint64_t undecided{};
    std::array<std::vector<float>, output_count> sizes{};
    std::vector<std::uint64_t> step_jumps_by_coordinate{};
};

// The counts of one set of comparisons that changed outcome together at a crossing.
struct SetStats {
    std::uint64_t crossings{};
    std::uint64_t step_jumps{};
    std::uint64_t returned_only{};
    std::array<std::vector<float>, 2> sizes{};  // The next speed and the stored acceleration.
};

struct ParamRole {
    std::string name;
    std::uint64_t segments{};
    std::uint64_t segments_with_change{};
};

struct ModelStats {
    std::string name;
    bool stateful{};
    std::vector<ComparisonInfo> comparisons;
    std::vector<ComparisonStats> per_comparison;
    std::map<std::uint64_t, SetStats> sets{};
    std::vector<std::string> coordinate_names;
    std::vector<ParamRole> params;
    std::uint64_t points{};
    std::uint64_t segments{};
    std::uint64_t evaluations{};
    std::uint64_t crossings{};
    std::uint64_t step_jump_crossings{};
    std::uint64_t returned_only_crossings{};
    std::uint64_t any_jump_crossings{};
    std::uint64_t undecided_crossings{};
    std::uint64_t zooms{};
    std::array<std::uint64_t, event_kind_count> events{};
    std::array<std::uint64_t, event_kind_count> event_rows{};
    std::string event_csv{};
};

template <CheckedModel M>
[[nodiscard]] auto point_text(const ModelPoint<M>& p) -> std::string
{
    const auto params = p.params | std::views::transform([](const float x) { return std::format("{:.9g}", x); })
                        | std::views::join_with('|') | std::ranges::to<std::string>();
    return std::format("gap={:.9g};speed={:.9g};v_leader={:.9g};a_leader={:.9g};a_prev={:.9g};params={}", p.state.gap,
                       p.state.speed, p.state.v_leader, p.state.a_leader, p.state.a_prev, params);
}

// The counts are accumulated in place, since one model's check adds to them once per segment.
template <CheckedModel M>
void record_event(ModelStats& stats, const EventRecord& e, const ModelPoint<M>& p, const std::size_t point_index,
                  const std::string_view coordinate)
{
    const auto k = static_cast<std::size_t>(e.kind);
    ++stats.events[k];
    if (stats.event_rows[k] == max_event_rows_per_kind) {
        return;
    }
    ++stats.event_rows[k];
    stats.event_csv += std::format("{},{},{},{},{},{},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},\"{}\"\n",
                                   stats.name, event_kind_names[k], point_index, p.origin.episode_id, p.origin.frame,
                                   coordinate, e.x, e.outputs[0], e.outputs[1], e.outputs[2], e.change[0], e.change[1],
                                   e.change[2], point_text(p));
}

// Adds one crossing to the counts of one comparison that changed outcome at it, in place.
inline void count_for_comparison(ComparisonStats& s, const CrossingRecord& c, const std::size_t coordinate,
                                 const bool small_dv)
{
    const auto step = step_map_jump(c);
    ++s.crossings;
    s.hidden += c.hidden ? 1 : 0;
    s.rounding += c.rounding ? 1 : 0;
    s.composite += c.composite ? 1 : 0;
    s.coarse_other += c.change.coarse_other_surface ? 1 : 0;
    s.undecided += c.undecided ? 1 : 0;
    s.small_dv_crossings += small_dv ? 1 : 0;
    s.step_jumps += step ? 1 : 0;
    s.small_dv_step_jumps += (step && small_dv) ? 1 : 0;
    s.returned_only += returned_only(c) ? 1 : 0;
    s.step_jumps_by_coordinate[coordinate] += step ? 1 : 0;
    for (std::size_t o = 0; o < output_count; ++o) {
        s.output_jumps[o] += c.jump[o] ? 1 : 0;
        if (c.jump[o]) {
            s.sizes[o].push_back(static_cast<float>(c.change.fine[o]));
        }
    }
}

// Adds one crossing to the counts of the set of comparisons that changed outcome at it, in place.
inline void count_for_set(SetStats& s, const CrossingRecord& c)
{
    ++s.crossings;
    s.step_jumps += step_map_jump(c) ? 1 : 0;
    s.returned_only += returned_only(c) ? 1 : 0;
    for (const auto o : {next_speed, stored_accel}) {
        if (c.jump[o]) {
            s.sizes[o == next_speed ? 0 : 1].push_back(static_cast<float>(c.change.fine[o]));
        }
    }
}

// Attributes one crossing to the comparisons executed on both sides whose outcome differs, counts beside them the
// comparisons executed on one side only, and counts the set that changed together.
inline void attribute_crossing(ModelStats& stats, const CrossingRecord& c, const std::size_t coordinate,
                               const bool small_dv)
{
    const auto both = c.below_signature.executed & c.above_signature.executed;
    const auto changed = (c.below_signature.outcome ^ c.above_signature.outcome) & both;
    const auto one_side = c.below_signature.executed ^ c.above_signature.executed;
    ++stats.crossings;
    stats.step_jump_crossings += step_map_jump(c) ? 1 : 0;
    stats.returned_only_crossings += returned_only(c) ? 1 : 0;
    stats.any_jump_crossings += any_of(c.jump) ? 1 : 0;
    stats.undecided_crossings += c.undecided ? 1 : 0;
    count_for_set(stats.sets[changed], c);
    for (std::size_t k = 0; k < stats.per_comparison.size(); ++k) {
        const auto bit = std::uint64_t{1} << k;
        stats.per_comparison[k].one_side += (one_side & bit) != 0 ? 1 : 0;
        if ((changed & bit) != 0) {
            count_for_comparison(stats.per_comparison[k], c, coordinate, small_dv);
        }
    }
}

template <CheckedModel M>
void accumulate(ModelStats& stats, const SegmentResult& r, const ModelPoint<M>& p, const std::size_t point_index,
                const Coordinate& coordinate, const std::size_t coordinate_index)
{
    ++stats.segments;
    stats.evaluations += r.evaluations;
    stats.zooms += r.zooms;
    for (const auto& c : r.crossings) {
        const auto q = with_value<M>(p, coordinate.slot, c.below);
        const auto small_dv = cmp::lt(std::abs(static_cast<double>(q.state.speed) - q.state.v_leader),
                                      small_speed_difference);
        attribute_crossing(stats, c, coordinate_index, small_dv);
    }
    for (const auto& e : r.events) {
        record_event<M>(stats, e, p, point_index, coordinate.name);
    }
    if (coordinate.is_parameter) {
        auto& role = stats.params[coordinate.slot - state_slots];
        ++role.segments;
        role.segments_with_change += r.changed_between_crossings ? 1 : 0;
    }
}

template <CheckedModel M>
[[nodiscard]] auto empty_stats(const std::string_view name, std::span<const Coordinate> coords) -> ModelStats
{
    constexpr auto list = all_comparisons<M>();
    auto per_comparison = std::vector<ComparisonStats>(list.size());
    for (auto& s : per_comparison) {
        s.step_jumps_by_coordinate.assign(coords.size(), 0);
    }
    return ModelStats{
        .name = std::string{name},
        .stateful = stateful_v<M>,
        .comparisons = {list.begin(), list.end()},
        .per_comparison = std::move(per_comparison),
        .coordinate_names = coords | std::views::transform(&Coordinate::name) | std::ranges::to<std::vector>(),
        .params = param_names_v<M>
                  | std::views::transform([](const std::string_view n) { return ParamRole{std::string{n}, 0, 0}; })
                  | std::ranges::to<std::vector>(),
    };
}

// A mismatch between a traced copy and its kernel, which stops the check.
struct MismatchReport {
    std::string model;
    std::string coordinate;
    float x;
    std::string point;
    std::size_t point_index;
};

// Checks one model over its points: every coordinate through every point, one segment each.
template <CheckedModel M>
[[nodiscard]] auto check_model(const std::string_view name, std::span<const ModelPoint<M>> points,
                               const cf::settings& set) -> std::expected<ModelStats, MismatchReport>
{
    const auto coords = coordinates<M>();
    auto stats = empty_stats<M>(name, coords);
    for (std::size_t i = 0; i < points.size(); ++i) {
        // In place: the counts grow segment by segment.
        const auto& p = points[i];
        for (std::size_t c = 0; c < coords.size(); ++c) {
            const auto slot = coords[c].slot;
            const auto probe = [&p, &set, slot](const float x) noexcept {
                return evaluate<M>(with_value<M>(p, slot, x), set);
            };
            const auto r = scan_segment(probe, segment_for(coords[c], value_of<M>(p, slot)));
            if (r.mismatch_at) {
                return std::unexpected(MismatchReport{stats.name, coords[c].name, *r.mismatch_at, point_text(p), i});
            }
            accumulate<M>(stats, r, p, i, coords[c], c);
        }
    }
    stats.points = points.size();
    return stats;
}

[[nodiscard]] inline auto median_and_max(std::vector<float> v) -> std::pair<double, double>
{
    if (v.empty()) {
        return {std::nan(""), std::nan("")};
    }
    const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
    std::ranges::nth_element(v, mid);
    const auto upper = static_cast<double>(*mid);
    const auto lower = v.size() % 2 == 1 ? upper : static_cast<double>(*std::ranges::max_element(v.begin(), mid));
    return {(lower + upper) / 2.0, static_cast<double>(*std::ranges::max_element(v))};
}

// The median and the largest of a list of sizes, with nine significant digits so that a float round-trips, or two
// empty fields where the output does not exist.
[[nodiscard]] inline auto sizes_text(const std::vector<float>& v, const bool shown) -> std::string
{
    const auto [median, largest] = median_and_max(v);
    return shown ? std::format("{:.9g},{:.9g},", median, largest) : std::string{",,"};
}

[[nodiscard]] inline auto jump_coordinates_text(const ModelStats& m, const ComparisonStats& s) -> std::string
{
    return std::views::iota(std::size_t{0}, s.step_jumps_by_coordinate.size())
           | std::views::filter([&s](const std::size_t c) { return s.step_jumps_by_coordinate[c] > 0; })
           | std::views::transform([&](const std::size_t c) {
                 return std::format("{}:{}", m.coordinate_names[c], s.step_jumps_by_coordinate[c]);
             })
           | std::views::join_with(';') | std::ranges::to<std::string>();
}

inline constexpr std::string_view comparisons_header =
    "model,comparison,file_line,test,expected_no_crossing,crossings,one_side_crossings,step_map_jumps,switch,"
    "share_step_map_jump,jumps_next_speed,jumps_stored_accel,jumps_returned_accel,returned_only_jumps,"
    "median_jump_next_speed,max_jump_next_speed,median_jump_stored_accel,max_jump_stored_accel,"
    "median_jump_returned_accel,max_jump_returned_accel,crossings_small_dv,step_map_jumps_small_dv,"
    "hidden_crossings,rounding_crossings,composite_crossings,coarse_window_other_surface,undecided_coarse_window,"
    "step_map_jump_coordinates\n";

[[nodiscard]] inline auto comparison_row(const ModelStats& m, const std::size_t k) -> std::string
{
    const auto& info = m.comparisons[k];
    const auto& s = m.per_comparison[k];
    const auto share =
        s.crossings > 0 ? static_cast<double>(s.step_jumps) / static_cast<double>(s.crossings) : std::nan("");
    const auto stored = m.stateful ? std::format("{}", s.output_jumps[stored_accel]) : std::string{};
    const auto head = std::format("{},{},{}:{},\"{}\",{},{},{},{},{},{:.9g},{},{},{},{},", m.name, info.id, info.file,
                                  info.line, info.test, info.expect_no_crossing ? 1 : 0, s.crossings, s.one_side,
                                  s.step_jumps, s.step_jumps > 0 ? 1 : 0, share, s.output_jumps[next_speed], stored,
                                  s.output_jumps[returned_accel], s.returned_only);
    const auto sizes = std::views::iota(std::size_t{0}, output_count) | std::views::transform([&](const std::size_t o) {
                           return sizes_text(s.sizes[o], o != stored_accel || m.stateful);
                       })
                       | std::views::join | std::ranges::to<std::string>();
    return head + sizes
         + std::format("{},{},{},{},{},{},{},\"{}\"\n", s.small_dv_crossings, s.small_dv_step_jumps, s.hidden,
                       s.rounding, s.composite, s.coarse_other, s.undecided, jump_coordinates_text(m, s));
}

[[nodiscard]] inline auto comparison_rows(const ModelStats& m) -> std::string
{
    return std::views::iota(std::size_t{0}, m.comparisons.size())
           | std::views::transform([&m](const std::size_t k) { return comparison_row(m, k); }) | std::views::join
           | std::ranges::to<std::string>();
}

inline constexpr std::string_view sets_header =
    "model,set,crossings,step_map_jumps,returned_only_jumps,median_jump_next_speed,max_jump_next_speed,"
    "median_jump_stored_accel,max_jump_stored_accel\n";

// The comparison identifiers of a set joined by '+', or "none" for a crossing at which no comparison executed on both
// sides changed outcome.
[[nodiscard]] inline auto set_text(const ModelStats& m, const std::uint64_t mask) -> std::string
{
    const auto text = std::views::iota(std::size_t{0}, m.comparisons.size())
                      | std::views::filter([mask](const std::size_t k) { return (mask & (std::uint64_t{1} << k)) != 0; })
                      | std::views::transform([&m](const std::size_t k) { return m.comparisons[k].id; })
                      | std::views::join_with('+') | std::ranges::to<std::string>();
    return text.empty() ? std::string{"none"} : text;
}

[[nodiscard]] inline auto set_row(const ModelStats& m, const std::uint64_t mask, const SetStats& s) -> std::string
{
    auto stored = sizes_text(s.sizes[1], m.stateful);
    stored.back() = '\n';
    return std::format("{},{},{},{},{},", m.name, set_text(m, mask), s.crossings, s.step_jumps, s.returned_only)
         + sizes_text(s.sizes[0], true) + stored;
}

[[nodiscard]] inline auto set_rows(const ModelStats& m) -> std::string
{
    return m.sets | std::views::transform([&m](const auto& entry) { return set_row(m, entry.first, entry.second); })
           | std::views::join | std::ranges::to<std::string>();
}

inline constexpr std::string_view params_header =
    "model,parameter,segments,segments_with_change_between_crossings,share\n";

[[nodiscard]] inline auto param_rows(const ModelStats& m) -> std::string
{
    return m.params | std::views::transform([&m](const ParamRole& r) {
               const auto share = r.segments > 0
                                    ? static_cast<double>(r.segments_with_change) / static_cast<double>(r.segments)
                                    : std::nan("");
               return std::format("{},{},{},{},{:.9g}\n", m.name, r.name, r.segments, r.segments_with_change, share);
           })
           | std::views::join | std::ranges::to<std::string>();
}

inline constexpr std::string_view events_header =
    "model,kind,point,episode_id,frame,coordinate,value,next_speed,stored_accel,returned_accel,"
    "change_next_speed,change_stored_accel,change_returned_accel,point_values\n";

// The notes that apply to every model, written once at the head of check_record.txt.
inline constexpr std::string_view record_notes =
    "A comparison is a switch if a crossing of it jumps on the step map, in the next speed or the stored "
    "acceleration. A jump in the returned acceleration alone is a diagnostic and is counted apart.\n"
    "The share of crossings with a step-map jump, share_step_map_jump, is a property of the sampled points and "
    "segments, not of the model alone.\n"
    "An unexplained_rounding event is a change of one or a few spacings of floats in an output of large "
    "magnitude, where that spacing exceeds the threshold. It comes from the arithmetic of single precision at "
    "that magnitude, not from a feature of a kernel.\n"
    "The column coarse_window_other_surface counts every crossing whose coarse window reaches another surface. "
    "Such a crossing is undecided, and counted in undecided_coarse_window and given an event of the same name, "
    "when some output, the returned acceleration included, changed by more than its threshold without passing "
    "the jump test. An undecided crossing is neither a jump nor continuous, so the continuous crossings of a "
    "comparison are its crossings minus its step-map jumps minus those of its undecided crossings that are not "
    "step-map jumps. A crossing that is both a step-map jump and undecided counts as a jump.\n";

// For each comparison that no segment crossed, a sentence that says what that does and does not show.
[[nodiscard]] inline auto zero_crossing_notes(const ModelStats& m) -> std::string
{
    return std::views::iota(std::size_t{0}, m.comparisons.size())
           | std::views::filter([&m](const std::size_t k) { return m.per_comparison[k].crossings == 0; })
           | std::views::transform([&m](const std::size_t k) {
                 return std::format("  {} ({}:{}) had no crossing. This is a limit of the sample, and it is not "
                                    "evidence that the comparison is continuous.\n",
                                    m.comparisons[k].id, m.comparisons[k].file, m.comparisons[k].line);
             })
           | std::views::join | std::ranges::to<std::string>();
}

[[nodiscard]] inline auto model_record(const ModelStats& m) -> std::string
{
    const auto head = std::format("model {}: points {}, segments {}, evaluations {}, crossings {}, crossings with a "
                                  "step-map jump {}, crossings with a jump in the returned acceleration only {}, "
                                  "crossings undecided by the coarse window {}, interval searches {}\n",
                                  m.name, m.points, m.segments, m.evaluations, m.crossings, m.step_jump_crossings,
                                  m.returned_only_crossings, m.undecided_crossings, m.zooms);
    const auto events = std::views::iota(std::size_t{0}, event_kind_count)
                        | std::views::transform([&m](const std::size_t k) {
                              return std::format("  events {}: {} (rows written {})\n", event_kind_names[k],
                                                 m.events[k], m.event_rows[k]);
                          })
                        | std::views::join | std::ranges::to<std::string>();
    return head + events + zero_crossing_notes(m);
}

// The number of fields in one line of a file of comma-separated values, counting a comma inside double quotes as
// text.
[[nodiscard]] inline auto csv_fields(const std::string_view line) noexcept -> std::size_t
{
    struct scan {
        std::size_t fields;
        bool quoted;
    };
    return std::ranges::fold_left(line, scan{1, false}, [](const scan s, const char ch) {
               const auto quoted = ch == '"' ? !s.quoted : s.quoted;
               return scan{s.fields + ((ch == ',' && !quoted) ? 1 : 0), quoted};
           })
        .fields;
}

// Whether every line of rows has as many fields as the header.
[[nodiscard]] inline auto rows_match_header(const std::string_view header, const std::string_view rows) -> bool
{
    const auto expected = csv_fields(header.substr(0, header.find('\n')));
    return std::ranges::all_of(std::views::split(rows, '\n'), [expected](const auto line) {
        const auto text = std::string_view{line.begin(), line.end()};
        return text.empty() || csv_fields(text) == expected;
    });
}

// A control passes if no crossing jumps in any output, the returned acceleration included, and no change is
// unexplained. Its only comparison is the clamp at zero, which must be a kink.
[[nodiscard]] inline auto control_passes(const ModelStats& m) noexcept -> bool
{
    return m.any_jump_crossings == 0 && m.events[static_cast<std::size_t>(EventKind::unexplained)] == 0;
}

} // namespace switch_check
