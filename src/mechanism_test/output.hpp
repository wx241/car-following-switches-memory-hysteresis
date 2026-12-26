// The outputs: the file of jumps, the summary and the record.
//
// A row of each comma-separated file is a record type whose members are its columns, in order. The header is
// generated from the members' names by reflection, and a row from the members' values, so that a column cannot be
// added to one and forgotten in the other. A member whose name would be a keyword ends in an underscore, which its
// column's name drops. A cell that does not apply to a row is an empty optional and is written empty.
#pragma once

#include "classify.hpp"
#include "files.hpp"
#include "job.hpp"
#include "scan.hpp"

#include "car_following/episode.hpp"
#include "car_following/replay_simd.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iterator>
#include <limits>
#include <meta>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The build script passes its compiler options in this macro, so that the record can state them.
#ifndef MECHANISM_TEST_BUILD_FLAGS
#define MECHANISM_TEST_BUILD_FLAGS "not recorded, because the program was not built by its build script"
#endif

namespace mechanism_test {

// ---------------------------------------------------------------------------------------------------------------------
// Rows as records
// ---------------------------------------------------------------------------------------------------------------------

namespace columns {

consteval auto members_of(const std::meta::info type) -> std::vector<std::meta::info>
{
    return std::meta::nonstatic_data_members_of(type, std::meta::access_context::unchecked());
}

consteval auto column_name(const std::meta::info member) -> std::string
{
    auto name = std::string{std::meta::identifier_of(member)};
    if (name.ends_with('_')) {
        name.pop_back();
    }
    return name;
}

consteval auto header_of(const std::meta::info type) -> std::string
{
    auto header = std::string{};
    for (const auto m : members_of(type)) {
        header += (header.empty() ? "" : ",") + column_name(m);
    }
    return header + "\n";
}

template <class T>
inline constexpr bool is_optional = false;

template <class T>
inline constexpr bool is_optional<std::optional<T>> = true;

} // namespace columns

// The header line of the file whose rows are Record.
template <class Record>
inline constexpr std::string_view csv_header = std::define_static_string(columns::header_of(^^Record));

// One cell: a float as the double it converts to exactly, printed as the shortest text that reads back to that double;
// a flag as 1 or 0; an empty optional as nothing; anything else as std::format prints it.
template <class T>
[[nodiscard]] auto cell(const T& x) -> std::string
{
    if constexpr (columns::is_optional<T>) {
        return x ? cell(*x) : std::string{};
    } else if constexpr (std::same_as<T, float>) {
        return std::format("{}", static_cast<double>(x));
    } else if constexpr (std::same_as<T, bool>) {
        return x ? "1" : "0";
    } else {
        return std::format("{}", x);
    }
}

// One line of the file whose rows are Record.
template <class Record>
[[nodiscard]] auto csv_line(const Record& row) -> std::string
{
    constexpr auto members = std::define_static_array(columns::members_of(^^Record));
    auto line = std::string{};
    template for (constexpr std::size_t i : std::define_static_array(std::views::iota(std::size_t{0}, members.size()))) {
        if constexpr (i > 0) {
            line += ',';
        }
        line += cell(row.[:members[i]:]);
    }
    return line + "\n";
}

// ---------------------------------------------------------------------------------------------------------------------
// The file of jumps and the summary
// ---------------------------------------------------------------------------------------------------------------------

// One row of mechanism_jumps.csv: the jump, its class, the visit's cells, the re-timing's cells and the restored
// objective.
struct jump_record {
    std::int32_t episode;
    std::size_t k;
    std::uint32_t index;
    float value_lo;
    float value_hi;
    float objective_lo;
    float objective_hi;
    std::string_view class_;
    std::string_view detail;
    std::optional<std::size_t> first_step;
    std::optional<std::string_view> visit_side;
    std::optional<std::size_t> visit_steps;
    std::optional<float> held_before;
    std::optional<float> stored_output;
    std::optional<float> held_after;
    std::optional<double> held_change;
    std::optional<bool> reset;
    std::optional<std::string_view> sign;
    std::optional<std::size_t> remaining_steps;
    std::optional<bool> floor_binds;
    std::optional<std::string_view> retiming_kind;
    std::optional<std::size_t> moved_steps;
    std::optional<std::string_view> departing_regime;
    std::optional<float> restored_objective;
};

// One row of mechanism_summary.csv: the counts of one curve.
struct summary_record {
    std::int32_t episode;
    std::size_t k;
    std::size_t jumps;
    std::size_t failure_changes;
    std::size_t visits;
    std::size_t retimings;
    std::size_t others;
};

// The columns the analysis reads.
static_assert(csv_header<jump_record>
              == "episode,k,index,value_lo,value_hi,objective_lo,objective_hi,class,detail,first_step,visit_side,"
                 "visit_steps,held_before,stored_output,held_after,held_change,reset,sign,remaining_steps,floor_binds,"
                 "retiming_kind,moved_steps,departing_regime,restored_objective\n");
static_assert(csv_header<summary_record> == "episode,k,jumps,failure_changes,visits,retimings,others\n");

// A restored objective that is a failure, one that is not finite or is the largest float, is written as the largest
// float, the replay's failure value. The text of an infinity or of a value that is not a number depends on the library
// that prints it, and the analysis must read this cell, so one form is written for every failure.
[[nodiscard]] inline auto failure_as_largest(const float x) noexcept -> float
{
    return is_failure(x) ? std::numeric_limits<float>::max() : x;
}

[[nodiscard]] inline auto jump_record_of(const std::int32_t id, const std::size_t k, const jump_row& j) -> jump_record
{
    const auto& v = j.cls.found_visit;
    const auto& r = j.cls.found_retiming;
    const auto of_visit = [&v](const auto field) { return v.transform(field); };
    const auto of_retiming = [&r](const auto field) { return r.transform(field); };
    return {
        .episode = id,
        .k = k,
        .index = j.index,
        .value_lo = j.value_lo,
        .value_hi = j.value_hi,
        .objective_lo = j.objective_lo,
        .objective_hi = j.objective_hi,
        .class_ = name_of(class_names, j.cls.cls),
        .detail = name_of(reason_names, j.cls.why),
        .first_step = j.cls.first_step,
        .visit_side = of_visit([](const visit& x) { return name_of(side_names, x.who); }),
        .visit_steps = of_visit([](const visit& x) { return x.steps; }),
        .held_before = of_visit([](const visit& x) { return x.held_before; }),
        .stored_output = of_visit([](const visit& x) { return x.stored; }),
        .held_after = of_visit([](const visit& x) { return x.held_after; }),
        .held_change = of_visit([](const visit& x) { return x.held_change; }),
        .reset = of_visit([](const visit& x) { return x.reset; }),
        .sign = of_visit([](const visit& x) { return std::string_view{x.opposite_sign ? "opposite" : "same"}; }),
        .remaining_steps = of_visit([](const visit& x) { return x.remaining_steps; }),
        .floor_binds = of_visit([](const visit& x) { return x.floor_binds; }),
        .retiming_kind = of_retiming([](const retiming& x) { return name_of(kind_names, x.kind); }),
        .moved_steps = of_retiming([](const retiming& x) { return x.moved_steps; }),
        .departing_regime = of_retiming([](const retiming& x) { return name_of(regime_names, x.departing); }),
        .restored_objective = j.restored.transform(failure_as_largest),
    };
}

// One line of the file of jumps.
[[nodiscard]] inline auto jump_line(const std::int32_t id, const std::size_t k, const jump_row& j) -> std::string
{
    return csv_line(jump_record_of(id, k, j));
}

[[nodiscard]] inline auto class_count(const curve_result& c, const jump_class cls) -> std::size_t
{
    return static_cast<std::size_t>(std::ranges::count(c.rows, cls, [](const jump_row& j) { return j.cls.cls; }));
}

[[nodiscard]] inline auto summary_record_of(const std::int32_t id, const std::size_t k, const curve_result& c)
    -> summary_record
{
    return {id, k, c.rows.size(), c.failure_changes, class_count(c, jump_class::visit),
            class_count(c, jump_class::retiming), class_count(c, jump_class::other)};
}

// Every curve, episodes in the order read, then step counts in increasing order: the pair (e, s) of each.
[[nodiscard]] inline auto curves_in_order(const std::size_t n_episodes)
{
    return std::views::cartesian_product(std::views::iota(std::size_t{0}, n_episodes),
                                         std::views::iota(std::size_t{0}, step_counts.size()));
}

// Writes the file of jumps through sink one curve at a time, so the whole table is never held as text: episodes by
// identifier, then the step count, then the index.
template <class Sink>
void write_jumps(const Sink& sink, const std::span<const cf::Episode> eps, const std::span<const episode_jumps> jumps)
{
    sink(csv_header<jump_record>);
    for (const auto [e, s] : curves_in_order(eps.size())) {
        sink(jumps[e][s].rows
             | std::views::transform([&](const jump_row& j) {
                   return jump_line(eps[e].header.episode_id, step_counts[s], j);
               })
             | std::views::join | std::ranges::to<std::string>());
    }
}

[[nodiscard]] inline auto jumps_text(const std::span<const cf::Episode> eps, const std::span<const episode_jumps> jumps)
    -> std::string
{
    auto out = std::string{};
    write_jumps([&out](const std::string_view s) { out += s; }, eps, jumps);
    return out;
}

[[nodiscard]] inline auto summary_text(const std::span<const cf::Episode> eps,
                                       const std::span<const episode_jumps> jumps) -> std::string
{
    return std::string{csv_header<summary_record>}
           + (curves_in_order(eps.size()) | std::views::transform([&](const auto es) {
                  const auto [e, s] = es;
                  return csv_line(summary_record_of(eps[e].header.episode_id, step_counts[s], jumps[e][s]));
              })
              | std::views::join | std::ranges::to<std::string>());
}

// ---------------------------------------------------------------------------------------------------------------------
// The record
// ---------------------------------------------------------------------------------------------------------------------

#ifdef __AVX2__
inline constexpr std::string_view avx2_state = "defined";
#else
inline constexpr std::string_view avx2_state = "not defined";
#endif

[[nodiscard]] inline auto record_build() -> std::string
{
    return std::format("The build\n  compiler GCC {}\n  options {}\n  __AVX2__ {}\n  vector lanes {}\n\n", __VERSION__,
                       MECHANISM_TEST_BUILD_FLAGS, avx2_state, cf::lanes);
}

// The line that reports the scoring stride, from the settings the run uses.
[[nodiscard]] inline auto scoring_stride_record() -> std::string
{
    return cf::scoring_stride_line(run_settings.ar_residual_stride);
}

[[nodiscard]] inline auto record_rule(const std::size_t threads, const std::size_t base, const fs::path& ids_file,
                                      const std::size_t n_listed) -> std::string
{
    return std::format(
        "The rule of the mechanism experiment\n"
        "  Episodes: the {} identifiers of the list {}, read by building the names episode_NNNN.bin.\n"
        "  Model: {} in the main arm with the memory on (w99_sumo_memoryless read back as {}).\n"
        "  Parameter scanned: cc4. The others are at the midpoint of the box of bounds(); z1 = z2 = 0; the scoring "
        "interval is {} frames (ar_residual_stride read back as {}).\n"
        "  Step counts: 1, 2, 4, 8 and 16. At k steps per frame the curve has {} k + 1 points over the whole range, "
        "valued lo + i (hi - lo) / ({} k) in double and rounded once to float.\n"
        "  A failure is a value that is not finite or is the largest float. A jump is a nonzero change between "
        "neighbouring points that are both not failures.\n"
        "  Both sides of every jump are replayed by the program's own replay loop, and each replay is checked bit "
        "for bit against replay_episode_ar_substep_scalar and against the scan's value.\n"
        "  The restored replay: at {} steps per frame, for a visit of one step with a reset, at least {} frames of "
        "remaining time and no step of it at which the floor binds. A restored objective that is a failure is "
        "written as the largest float.\n"
        "  The held value before a visit is the output stored at the step before it, after the bounds. A moved "
        "stay whose departing regime is emergency braking, closing or free driving is not a re-timing when its "
        "compared steps lie in different frames.\n"
        "  Rows: sorted by episode, k and index.\n"
        "  Threads: {}, each taking whole episodes.\n\n",
        n_listed, ids_file.string(), sumo::name, run_settings.w99_sumo_memoryless, residual_stride,
        run_settings.ar_residual_stride, base, base, causal_k, remaining_frames, threads);
}

[[nodiscard]] inline auto record_episodes(const std::span<const fs::path> paths,
                                          const std::span<const cf::Episode> eps) -> std::string
{
    return std::format("The episodes read, {} of them\n", eps.size())
           + (std::views::zip(paths, eps) | std::views::transform([](const auto pe) {
                  const auto& [path, ep] = pe;
                  return std::format("  episode {} ({}): {} frames\n", ep.header.episode_id, path.string(),
                                     ep.header.n_frames);
              })
              | std::views::join | std::ranges::to<std::string>())
           + "\n";
}

[[nodiscard]] inline auto record_centre(const grids& values) -> std::string
{
    const auto lines = std::views::iota(std::size_t{0}, model_param_count) | std::views::transform([](const std::size_t q) {
                           const auto box = box_axis(q);
                           return std::format("  {} = {} (box {} to {}, midpoint in double {})\n", model_param_names[q],
                                              centre[q], box.lo, box.hi, midpoint(box));
                       })
                       | std::views::join | std::ranges::to<std::string>();
    return "The centre\n" + lines
           + std::format("  z1 = {}, z2 = {}\nThe range scanned\n  cc4: {} to {} in float\n\n", centre[model_param_count],
                         centre[model_param_count + 1], values[0].front(), values[0].back());
}

// The per-curve counts, the same numbers as mechanism_summary.csv, one line per curve.
[[nodiscard]] inline auto record_curves(const std::span<const cf::Episode> eps,
                                        const std::span<const episode_jumps> jumps) -> std::string
{
    return "The curves: jumps, changes to or from a failure, and the jumps of each class\n"
           + (curves_in_order(eps.size()) | std::views::transform([&](const auto es) {
                  const auto [e, s] = es;
                  const auto c = summary_record_of(eps[e].header.episode_id, step_counts[s], jumps[e][s]);
                  return std::format("  episode {}, k {}: {} jumps, {} changes to or from a failure, {} visits, {} "
                                     "re-timings, {} other\n",
                                     c.episode, c.k, c.jumps, c.failure_changes, c.visits, c.retimings, c.others);
              })
              | std::views::join | std::ranges::to<std::string>());
}

[[nodiscard]] inline auto record_text(const job_config& cfg, const fs::path& ids_file,
                                      const std::span<const fs::path> paths, const std::span<const cf::Episode> eps,
                                      const std::span<const episode_jumps> jumps) -> std::string
{
    return "mechanism_test record\n\n" + record_build() + record_rule(cfg.threads, cfg.base, ids_file, eps.size())
           + scoring_stride_record() + "\n" + record_episodes(paths, eps) + record_centre(make_grids(cfg.base))
           + record_curves(eps, jumps);
}

} // namespace mechanism_test
