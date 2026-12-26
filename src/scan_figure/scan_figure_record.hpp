// The choice of the episode and the output files of the scans: scans.csv, one row per point of every curve,
// scan_record.txt, which states the build, the rule, the episodes read, the centres and a line per curve, and
// episodes_read.txt, the paths of the episode files read.
#pragma once

#include "scan_figure_core.hpp"

#include <cstddef>
#include <format>
#include <iterator>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The build script passes its compiler flags in this macro, so that scan_record.txt can state them.
#ifndef BUILD_FLAGS
#define BUILD_FLAGS "not recorded, because the program was not built by its build script"
#endif

namespace scan_figure {

// Every curve of the figure for one episode, each spec in both windows, in the order of curve_specs.
[[nodiscard]] inline auto run_all_curves(const cf::Episode& ep, const bool verbose) -> std::vector<Curve>
{
    return std::views::cartesian_product(curve_specs, windows) | std::views::transform([&](const auto& sw) {
               const auto& [spec, window] = sw;
               auto c = run_curve(ep, spec, window);
               if (verbose) {
                   std::println("  done: {}", curve_label(c));
               }
               return c;
           })
           | std::ranges::to<std::vector>();
}

// ---------------------------------------------------------------------------------------------------------------------
// Choosing the episode
// ---------------------------------------------------------------------------------------------------------------------

struct Trial {
    fs::path path;
    Criteria criteria;
};

struct Selection {
    std::vector<Trial> trials;  // every episode read, in order of identifier
    std::optional<cf::Episode> chosen;
    std::string outcome;
};

// Reads the episodes of the list in order of identifier and chooses the first that meets the rule on its recorded
// data. No scan takes part in the choice, so the episode is not chosen by its result. The selection grows in place,
// episode by episode.
[[nodiscard]] inline auto select_episode(const fs::path& dir, const std::span<const std::int32_t> ids)
    -> Result<Selection>
{
    auto sel = Selection{};
    for (const auto id : ids) {
        const auto path = episode_path(dir, id);
        auto ep = load_episode(path, id);
        if (!ep) {
            return std::unexpected(ep.error());
        }
        const auto c = criteria_of(*ep);
        sel.trials.push_back({path, c});
        if (c.qualifies()) {
            sel.chosen = std::move(*ep);
            sel.outcome = std::format("chose episode {}, the first in the list that meets the rule", id);
            return sel;
        }
    }
    sel.outcome = std::format("stopped without an episode, because none of the {} identifiers meets the rule",
                              ids.size());
    return sel;
}

// ---------------------------------------------------------------------------------------------------------------------
// The output files
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::string_view csv_header =
    "episode_id,model,memory,parameter,window,n_sub,index,value,objective,finite,m\n";

// One row per point. Floats are printed by std::format's default, the shortest text that reads back to the same float.
[[nodiscard]] inline auto csv_rows(const Curve& c) -> std::string
{
    auto out = std::string{};
    for (std::size_t i = 0; i < c.values.size(); ++i) {
        // In place: the rows of 8,001 points are appended to one string.
        const auto y = c.objectives[i];
        std::format_to(std::back_inserter(out), "{},{},{},{},{},{},{},{},{},{},{}\n", c.episode_id, c.model_name,
                       memory_name(c.spec.memory), c.param_name, window_name(c.window), c.spec.n_sub, i, c.values[i], y,
                       is_scored(y) ? 1 : 0, c.m);
    }
    return out;
}

[[nodiscard]] inline auto write_text(const fs::path& path, const std::string_view text) -> std::expected<void, Error>
{
    auto out = std::ofstream(path, std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.close();
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path.string()));
    }
    return {};
}

[[nodiscard]] inline auto record_build() -> std::string
{
#ifdef __AVX2__
    constexpr std::string_view avx2 = "defined";
#else
    constexpr std::string_view avx2 = "not defined";
#endif
    return std::format("The build\n  GCC {}\n  options {}\n  __AVX2__ {}\n  vector lanes {}\n\n", __VERSION__,
                       BUILD_FLAGS, avx2, cf::lanes);
}

// The line that reports the scoring stride, from the settings the scans use.
[[nodiscard]] inline auto scoring_stride_record() -> std::string
{
    return cf::scoring_stride_line(scan_settings.ar_residual_stride);
}

[[nodiscard]] inline auto record_rule(const fs::path& ids_file, const std::size_t n_listed) -> std::string
{
    return std::format(
        "The rule that fixes everything before the scans\n"
        "  The episodes are the {} of the list {}, read in its order by building the names episode_NNNN.bin.\n"
        "  The episode is the one with the lowest identifier that has at least {} frames, an observed follower "
        "speed below {} m/s at some frame, and a follower speed less leader speed above {} m/s at some frame. No "
        "scan takes part in the choice.\n"
        "  A change is a difference between the scores of neighbouring points, or a scored value beside one that is "
        "not finite or is the failure value. No size of a change is a threshold.\n"
        "  The other parameters are at the midpoint of the box of bounds(); z1 = z2 = 0; the scoring interval is {} "
        "frames (ar_residual_stride read back as {}).\n"
        "  Each window has {} points, valued lo + i (hi - lo) / {} in double and rounded once to float.\n\n",
        n_listed, ids_file.string(), min_frames, stop_speed, closing_speed, residual_stride,
        scan_settings.ar_residual_stride, n_points, n_intervals);
}

[[nodiscard]] constexpr auto yes_no(const bool b) noexcept -> std::string_view
{
    return b ? "yes" : "no";
}

[[nodiscard]] inline auto trial_line(const Trial& t) -> std::string
{
    const auto& c = t.criteria;
    return std::format("  episode {} ({}): {} frames, lowest follower speed {} m/s, largest follower speed less "
                       "leader speed {} m/s; at least {} frames {}, stops {}, closes in {}, meets the rule {}\n",
                       c.id, t.path.string(), c.n_frames, c.lowest_follower_speed, c.largest_closing_speed, min_frames,
                       yes_no(c.long_enough()), yes_no(c.stops()), yes_no(c.closes()), yes_no(c.qualifies()));
}

[[nodiscard]] inline auto record_trials(const Selection& sel) -> std::string
{
    const auto lines = sel.trials | std::views::transform(trial_line) | std::views::join | std::ranges::to<std::string>();
    const auto chosen = sel.chosen ? std::format("  chosen episode {}: {} frames, {} scored residuals\n",
                                                 sel.chosen->header.episode_id, sel.chosen->header.n_frames,
                                                 scored_residual_count(sel.chosen->frames.size()))
                                   : std::string{};
    return "The episodes read, in order of identifier\n" + lines
         + std::format("  outcome: {}\n", sel.outcome) + chosen + "\n";
}

template <cf::model M>
[[nodiscard]] auto record_centre() -> std::string
{
    const auto centre = centre_point<M>();
    const auto lines = std::views::iota(std::size_t{0}, param_count<M>) | std::views::transform([&](const std::size_t q) {
                           const auto box = box_axis<M>(q);
                           return std::format("  {} = {} (box {} to {}, midpoint in double {})\n",
                                              cf::parameter_names<M::template params>[q], centre[q], box.lo, box.hi,
                                              midpoint(box));
                       })
                       | std::views::join | std::ranges::to<std::string>();
    return std::format("The centre of {}\n", M::name) + lines
         + std::format("  z1 = {}, z2 = {}\n\n", centre[param_count<M>], centre[param_count<M> + 1]);
}

// The five numbers of a curve: its distinct scored values, its changes, and the median, the largest and the sum of
// the nonzero changes between scored points.
[[nodiscard]] inline auto change_text(std::span<const float> y) -> std::string
{
    const auto s = summarize_changes(y);
    return s ? std::format("{} nonzero changes between scored points, median {}, largest {}, sum {}", s->count,
                           s->median, s->largest, s->sum)
             : std::string{"no nonzero change between scored points"};
}

[[nodiscard]] inline auto curve_line(const Curve& c) -> std::string
{
    return std::format("  {}: window {} to {} in double, {} to {} in float; {} points, {} distinct values, {} changes; "
                       "{}; {} points not scored, m = {}\n",
                       curve_label(c), c.axis.lo, c.axis.hi, c.values.front(), c.values.back(), c.values.size(),
                       count_distinct_scored(c.objectives), count_changes(c.objectives), change_text(c.objectives),
                       count_unscored(c.objectives), c.m);
}

// One line per curve under a heading. A change is as the rule defines it, and distinct values are counted among the
// scored points. An empty group writes nothing.
[[nodiscard]] inline auto record_curves(const std::string_view heading, std::span<const Curve> curves) -> std::string
{
    if (curves.empty()) {
        return {};
    }
    return std::format("{}\n", heading)
         + (curves | std::views::transform(curve_line) | std::views::join | std::ranges::to<std::string>());
}

[[nodiscard]] inline auto episodes_read_text(const Selection& sel) -> std::string
{
    return sel.trials | std::views::transform([](const Trial& t) { return fs::absolute(t.path).string() + "\n"; })
           | std::views::join | std::ranges::to<std::string>();
}

// The identifiers of the episodes read, in the form of the list.
[[nodiscard]] inline auto ids_read_text(const Selection& sel) -> std::string
{
    const auto ids = sel.trials | std::views::transform([](const Trial& t) { return t.criteria.id; })
                     | std::ranges::to<std::vector>();
    return cf::episode_ids_text(ids);
}

[[nodiscard]] inline auto all_rows(std::span<const Curve> curves) -> std::string
{
    return curves | std::views::transform(csv_rows) | std::views::join | std::ranges::to<std::string>();
}

[[nodiscard]] inline auto write_outputs(const fs::path& dir, const fs::path& ids_file, const std::size_t n_listed,
                                        const Selection& sel, std::span<const Curve> chosen_curves)
    -> std::expected<void, Error>
{
    const auto csv = std::string{csv_header} + all_rows(chosen_curves);
    const auto record = record_build() + record_rule(ids_file, n_listed) + scoring_stride_record() + "\n"
                      + record_trials(sel) + record_centre<cf::w99_sumo>()
                      + record_centre<cf::idm>()
                      + record_curves("The curves of the chosen episode", chosen_curves);
    return write_text(dir / "episodes_read.txt", episodes_read_text(sel))
        .and_then([&] { return write_text(dir / cf::episode_ids_read_file, ids_read_text(sel)); })
        .and_then([&] { return write_text(dir / "scans.csv", csv); })
        .and_then([&] { return write_text(dir / "scan_record.txt", record); });
}

} // namespace scan_figure
