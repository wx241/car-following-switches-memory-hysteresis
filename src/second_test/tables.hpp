// The tables of part three and of the straddling pairs, every table by its file name, and the record of a run.
#pragma once

#include "arms.hpp"
#include "data.hpp"
#include "job.hpp"
#include "output.hpp"

#include "car_following/replay_simd.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <span>
#include <string>
#include <string_view>

namespace second_test {

// ---------------------------------------------------------------------------------------------------------------------
// Part three
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::string_view following_header =
    "model,memory,parameter,episode,k,value,substeps,regime_changes,following_substeps,following_pairs,sign_changes,"
    "stays,stays_one_frame,median_stay_seconds,settled_substeps,settled_amplitude,unconditioned_substeps,"
    "unconditioned_amplitude,fast_leader_following_substeps,stays_with_settled,settled_peak\n";

inline constexpr std::string_view stays_header =
    "model,memory,parameter,episode,k,stay,start,length,seconds,sign_changes,settled_substeps,settled_peak,"
    "unconditioned_substeps,unconditioned_peak\n";

[[nodiscard]] inline auto following_line(const SetSpec& set, const std::int32_t id, const std::size_t k,
                                         const KResult& kr, const std::size_t mid) -> std::string
{
    if (!set.following || !kr.following) {
        return {};
    }
    const auto& f = *kr.following;
    const auto with_settled = std::ranges::count_if(f.stays, [](const Stay& st) { return st.settled_peak.has_value(); });
    return std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", set_key(set), id, k,
                       num(kr.rows[mid].value), f.substeps, f.regime_changes, f.following, f.following_pairs,
                       f.sign_changes, f.stays.size(), f.stays_one_frame, num(f.median_stay_seconds),
                       f.settled_values.size(), num(f.settled_amplitude), f.unconditioned_values.size(),
                       num(f.unconditioned_amplitude), f.fast_leader_following, with_settled, num(f.settled_peak));
}

[[nodiscard]] inline auto stays_lines(const SetSpec& set, const std::int32_t id, const std::size_t k,
                                      const KResult& kr) -> std::string
{
    if (!set.following || !kr.following) {
        return {};
    }
    const auto tau = frame_seconds / static_cast<double>(k);
    auto out = std::string{};
    for (std::size_t i = 0; i < kr.following->stays.size(); ++i) {
        // In place: one line per stay.
        const auto& st = kr.following->stays[i];
        std::format_to(std::back_inserter(out), "{},{},{},{},{},{},{},{},{},{},{},{}\n", set_key(set), id, k, i,
                       st.start, st.length, static_cast<double>(st.length) * tau, st.sign_changes, st.settled,
                       num(st.settled_peak), st.unconditioned, num(st.unconditioned_peak));
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The straddling pairs
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::string_view straddle_out_header =
    "episode,index_lo,index_hi,value_lo,value_hi,refine_objective_lo,refine_objective_hi,objective_lo,objective_hi,"
    "matches_lo,matches_hi,flip_substep,crossings_lo,transversal_lo,pushed_back_lo,returning_lo,unclassified_lo,"
    "near_misses_lo,last_event_lo,crossings_hi,transversal_hi,pushed_back_hi,returning_hi,unclassified_hi,"
    "near_misses_hi,last_event_hi\n";

[[nodiscard]] inline auto straddle_side_text(const ReplayStats& s) -> std::string
{
    return std::format("{},{},{}", class_counts(s), s.near_misses, s.last_event);
}

[[nodiscard]] inline auto straddle_line(const StraddleResult& r) -> std::string
{
    const auto& [lo, hi] = r.sides;
    return std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", r.entry.episode, r.entry.index_lo,
                       r.entry.index_hi, num(lo.value), num(hi.value), num(r.entry.objective_lo),
                       num(r.entry.objective_hi), num(lo.objective), num(hi.objective), lo.matches ? 1 : 0,
                       hi.matches ? 1 : 0, r.flip_substep, straddle_side_text(lo.stats), straddle_side_text(hi.stats));
}

[[nodiscard]] inline auto straddle_text(const std::span<const EpisodeResult> res) -> std::string
{
    return std::string{straddle_out_header}
           + (res | std::views::filter([](const EpisodeResult& r) { return r.straddle.has_value(); })
              | std::views::transform([](const EpisodeResult& r) { return straddle_line(*r.straddle); })
              | std::views::join | std::ranges::to<std::string>());
}

// ---------------------------------------------------------------------------------------------------------------------
// Every table
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::array table_files{curve_changes_file,  curve_summary_file, replays_file, transversality_file,
                                        regime_changes_file, following_file,     stays_file,   straddle_file};

// Writes the table of one file through sink. The run writes each to its file; the self-test compares them across
// numbers of threads.
template <class Sink>
auto write_table(const std::string_view file, const Sink& sink, const std::span<const Episode> eps,
                 const std::span<const EpisodeResult> res, const JobConfig& cfg) -> void
{
    const auto mid = midpoint_slot(cfg);
    const auto with_mid = [mid](const auto& text) {
        return [mid, &text](const SetSpec& s, const std::int32_t id, const std::size_t k, const KResult& kr) {
            return text(s, id, k, kr, mid);
        };
    };
    if (file == curve_changes_file) {
        write_curves(sink, curve_changes_header, eps, res, curve_rows_text);
    } else if (file == curve_summary_file) {
        write_curves(sink, curve_summary_header, eps, res, curve_line);
    } else if (file == replays_file) {
        write_sets(sink, replays_header, eps, res, replay_block);
    } else if (file == transversality_file) {
        write_sets(sink, transversality_header, eps, res, transversality_line);
    } else if (file == regime_changes_file) {
        write_sets(sink, regime_changes_header, eps, res, with_mid(regime_block));
    } else if (file == following_file) {
        write_sets(sink, following_header, eps, res, with_mid(following_line));
    } else if (file == stays_file) {
        write_sets(sink, stays_header, eps, res, stays_lines);
    } else if (file == straddle_file) {
        sink(straddle_text(res));
    }
}

[[nodiscard]] inline auto table_text(const std::string_view file, const std::span<const Episode> eps,
                                     const std::span<const EpisodeResult> res, const JobConfig& cfg) -> std::string
{
    auto out = std::string{};
    write_table(file, [&](const std::string_view s) { out += s; }, eps, res, cfg);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The record
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto record_build() -> std::string
{
    return std::format("The build\n  GCC {}\n  options {}\n  vector lanes {}\n\n", __VERSION__,
                       SECOND_TEST_BUILD_FLAGS, cf::lanes);
}

// The line that reports the scoring stride, from the settings the run uses.
[[nodiscard]] inline auto scoring_stride_record() -> std::string
{
    return cf::scoring_stride_line(run_settings(false).ar_residual_stride);
}

[[nodiscard]] inline auto record_rule(const JobConfig& cfg, const std::size_t n_straddle, const fs::path& ids_file,
                                      const std::size_t n_listed) -> std::string
{
    const auto& s = cfg.settings;
    return std::format(
        "The rule that fixes everything before the run\n"
        "  Episodes: the {} identifiers of the list {}, read by building the names episode_NNNN.bin.\n"
        "  Part one: {} along {}, memory on ({}, the kernel with the sub-step dropped) and off ({}, the kernel's "
        "classify_and_accelerate with minus the speed difference as the stored acceleration; its state is a placeholder "
        "that nothing reads). At k steps per frame {} k + 1 points over the whole box.\n"
        "  Parts two and three: {} values per set, every {}th point of the grid at one step per frame; the midpoint is "
        "value {}. Seven sets: the SUMO formulation in the main arm with memory on and off along cc3 and cc4, "
        "Chaudhari's formulation in both versions along cc4, and the one-threshold model along s0 (idm_step_width "
        "read as {}).\n"
        "  Straddling values: {} pairs, along cc4 of the SUMO formulation without memory at k {}.\n"
        "  Step counts: 1, 2, 4, 8 and 16. Scoring interval {} frames (ar_residual_stride read as {}); z1 = z2 = 0.\n"
        "  Every replay of the program's own replay loop was checked bit for bit against "
        "replay_episode_ar_substep_scalar, objective and speed at every frame, and every regime's acceleration "
        "against step's.\n"
        "  Threads: {}, each taking whole episodes; the phase with w99_sumo_memoryless false runs and joins before "
        "the phase with it true.\n\n",
        n_listed, ids_file.string(), curve_model_name, curve_param_name, chaudhari_held::name,
        chaudhari_paper_rule::name, cfg.base, cfg.intervals + 1, base_intervals / cfg.intervals, midpoint_slot(cfg),
        s.idm_step_width, n_straddle, straddle_k, residual_stride, s.ar_residual_stride, cfg.threads);
}

template <arm_policy A>
[[nodiscard]] auto record_centre_of() -> std::string
{
    const auto c = centre_point<A>();
    auto out = std::format("  {} ({}):", A::model_name, A::model::name);
    for (std::size_t q = 0; q < count_of<typename A::model>; ++q) {
        // In place: one entry per parameter.
        const auto box = box_axis<A>(q);
        std::format_to(std::back_inserter(out), " {} = {} (box {} to {});", cf::parameter_names<A::model::template params>[q],
                       c[q], box.lo, box.hi);
    }
    return out + "\n";
}

[[nodiscard]] inline auto record_episodes(const std::span<const fs::path> paths, const std::span<const Episode> eps)
    -> std::string
{
    auto out = std::format("The episodes read, {} of them\n", eps.size());
    for (std::size_t e = 0; e < eps.size(); ++e) {
        // In place: one line per episode.
        std::format_to(std::back_inserter(out), "  episode {} ({}): {} frames\n", eps[e].header.episode_id,
                       paths[e].string(), eps[e].header.n_frames);
    }
    return out + "\n";
}

// The counts of Chaudhari's floor and of the replay's clamp, by set and step count, summed over the episodes and the
// values.
[[nodiscard]] inline auto record_counts(const std::span<const EpisodeResult> res) -> std::string
{
    auto out = std::string{"The counts summed over episodes and values: floor of Chaudhari's formulation binds (of which "
                           "at zero speed), the replay's clamp at zero speed binds, unreadable sides\n"};
    for (std::size_t s = 0; s < sets.size(); ++s) {
        for (std::size_t ks = 0; ks < step_counts.size(); ++ks) {
            // In place: one line per set and step count.
            const auto c = std::ranges::fold_left(res, StepCounts{}, [&](const StepCounts& acc, const EpisodeResult& r) {
                return acc + summed(r.sets[s][ks]).second;
            });
            std::format_to(std::back_inserter(out), "  {} k {}: {} ({}), {}, {}\n", set_key(sets[s]), step_counts[ks],
                           c.floor_binds, c.floor_binds_zero_speed, c.clamp_binds, c.unreadable);
        }
    }
    return out + "\n";
}

// The record of the run. Its last line gives the memory switch of the settings the job ran with, which part one and
// every set without the switch used as they are, and which the job leaves unchanged.
[[nodiscard]] inline auto record_text(const JobConfig& cfg, const fs::path& ids_file,
                                      const std::span<const fs::path> paths, const std::span<const Episode> eps,
                                      const std::span<const StraddleEntry> straddle,
                                      const std::span<const EpisodeResult> res) -> std::string
{
    return "second_test record\n\n" + record_build() + record_rule(cfg, straddle.size(), ids_file, eps.size())
           + scoring_stride_record() + "\n" + record_episodes(paths, eps)
           + "The centres\n" + record_centre_of<sumo_arm>() + record_centre_of<chaudhari_arm>()
           + record_centre_of<idm_step_arm>() + "\n" + record_counts(res)
           + std::format("w99_sumo_memoryless after the job: {}\n", cfg.settings.w99_sumo_memoryless);
}

} // namespace second_test
