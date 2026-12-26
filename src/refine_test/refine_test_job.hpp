// The computation of every curve of every episode on several threads, and the text of the outputs.
//
// The job runs in two phases, the memory on and then the memory off, and the second starts after every thread of the
// first has joined. Within a phase, a worker takes a whole episode at a time and computes every curve of that episode
// with the phase's settings: every parameter, arm, step count and score of the design. Each curve's result goes to its
// own slot, fixed by the episode and the curve. The output is then written from the slots in a fixed order, so it does
// not depend on which thread computed what, or when.
#pragma once

#include "refine_test_controls.hpp"
#include "refine_test_core.hpp"
#include "refine_test_data.hpp"

#include "car_following/observed_accel.hpp"
#include "car_following/replay_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <format>
#include <functional>
#include <iterator>
#include <mutex>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// The build script passes its compiler options in this macro, so that the record can state them.
#ifndef BUILD_FLAGS
#define BUILD_FLAGS "not recorded, because the program was not built by its build script"
#endif

namespace refine {

// ---------------------------------------------------------------------------------------------------------------------
// The grids
// ---------------------------------------------------------------------------------------------------------------------

// The values of every curve, by parameter and place in the run's list of step counts. They are the same for every
// episode, arm and memory setting, and are read by every thread without being written.
struct Grids {
    std::size_t base{};
    std::array<Axis, scanned_params.size()> axes{};
    std::array<std::array<std::vector<float>, step_list_size>, scanned_params.size()> values{};

    [[nodiscard]] auto of(const CurveKey& c) const noexcept -> std::span<const float>
    {
        return values[c.param_slot][c.k_slot];
    }
};

[[nodiscard]] inline auto make_grids(const std::size_t base, const Scale& scale) -> Grids
{
    auto g = Grids{.base = base};
    for (std::size_t p = 0; p < scanned_params.size(); ++p) {
        // In place: each parameter fills its own row of the grids.
        g.axes[p] = box_axis(scanned_params[p].index);
        for (std::size_t slot = 0; slot < step_list_size; ++slot) {
            g.values[p][slot] = grid_values(g.axes[p], scale.intervals(base, slot));
        }
    }
    return g;
}

// The number of frame steps that one curve takes: one replay of n - 1 frames at k steps per frame at each of its
// points.
[[nodiscard]] constexpr auto curve_work(const std::size_t n_frames, const std::size_t base, const Scale& scale,
                                        const std::size_t slot) noexcept -> double
{
    return static_cast<double>(n_frames - 1) * static_cast<double>(scale.k(slot))
           * static_cast<double>(scale.intervals(base, slot) + 1);
}

// The work of every replay of one episode under design D. The curves of one replay, which differ only in their score,
// share its work.
template <curve_design D>
[[nodiscard]] auto episode_work(const std::size_t n_frames, const std::size_t base, const Scale& scale) -> double
{
    return std::ranges::fold_left(curve_keys<D> | std::views::stride(D::scores.size())
                                      | std::views::transform([&](const CurveKey& c) {
                                            return curve_work(n_frames, base, scale, c.k_slot);
                                        }),
                                  0.0, std::plus{});
}

// ---------------------------------------------------------------------------------------------------------------------
// One curve
// ---------------------------------------------------------------------------------------------------------------------

// The curves of every score of design D along the key's parameter, arm, memory and step count, from one replay at each
// point, in the order of D's scores.
template <curve_design D>
[[nodiscard]] auto replay_curves(const Episode& ep, const Point& centre, const CurveKey& key, const Grids& grids,
                                 const Scale& scale) -> std::array<std::vector<float>, D::scores.size()>
{
    const auto values = grids.of(key);
    const auto s = run_settings(key.memory, scale);
    return visit_arm<typename D::models>(key.arm, [&]<class M>(std::type_identity<M>) {
        return curve_scores<M, D::scores>(ep, centre, key.param().index, values, key.k(scale), s);
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// The phases
// ---------------------------------------------------------------------------------------------------------------------

template <curve_design D>
using EpisodeCurves = std::array<CurveResult, curves_per_episode<D>>;

struct JobConfig {
    std::size_t base{base_intervals};
    std::size_t threads{default_threads};
    bool verbose{};
    Scale scale{};
};

// What the workers of one phase share besides their inputs: the next episode to take, the first error, and the
// console. The mutex guards the error and the console only.
class PhaseLog {
public:
    PhaseLog(const Memory memory, const std::size_t n_episodes, const bool verbose) noexcept
        : memory_{memory}, n_episodes_{n_episodes}, verbose_{verbose}
    {
    }

    [[nodiscard]] auto take() noexcept -> std::size_t
    {
        return next_.fetch_add(1);
    }

    [[nodiscard]] auto stopped() const noexcept -> bool
    {
        return stop_.load();
    }

    auto fail(std::string message) -> void
    {
        const auto lock = std::scoped_lock{mutex_};
        if (!error_) {
            error_ = std::move(message);
        }
        stop_.store(true);
    }

    auto done(const std::int32_t id) -> void
    {
        const auto lock = std::scoped_lock{mutex_};
        ++finished_;
        if (!verbose_) {
            return;
        }
        std::println("memory {}: episode {} done ({} of {})", memory_name(memory_), id, finished_, n_episodes_);
        // Standard output sent to a file is fully buffered, so each progress line is flushed to be seen at once.
        std::fflush(stdout);
    }

    [[nodiscard]] auto error() const -> std::optional<Error>
    {
        const auto lock = std::scoped_lock{mutex_};
        return error_;
    }

private:
    Memory memory_;
    std::size_t n_episodes_;
    bool verbose_;
    std::atomic<std::size_t> next_{0};
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    std::optional<Error> error_;
    std::size_t finished_{};
};

struct PhaseInputs {
    std::span<const Episode> episodes;
    std::span<const std::size_t> order;  // the episodes' places, longest first
    const Grids& grids;
    const Point& centre;
    Scale scale;
};

// Every curve of one episode with the phase's memory setting, written into that episode's own slots. Each replay
// fills the slots of its scores, which follow one another.
template <curve_design D>
auto compute_episode(const PhaseInputs& in, const Memory memory, const std::size_t e, EpisodeCurves<D>& out) -> void
{
    constexpr auto& keys = curve_keys<D>;
    for (std::size_t i = 0; i < keys.size(); i += D::scores.size()) {
        // In place: each curve goes to its own slot of the episode's results.
        if (keys[i].memory != memory) {
            continue;
        }
        const auto values = in.grids.of(keys[i]);
        const auto ys = replay_curves<D>(in.episodes[e], in.centre, keys[i], in.grids, in.scale);
        for (std::size_t c = 0; c < ys.size(); ++c) {
            out[i + c] = summarize_curve(values, ys[c], in.scale.common_stride(keys[i].k_slot));
        }
    }
}

// One worker: takes whole episodes until none is left or another worker has failed. It catches every exception, since
// one escaping a thread would end the program without a record.
template <curve_design D>
auto work(const PhaseInputs& in, const Memory memory, const std::span<EpisodeCurves<D>> out, PhaseLog& log) noexcept
    -> void
{
    try {
        for (auto i = log.take(); i < in.order.size() && !log.stopped(); i = log.take()) {
            const auto e = in.order[i];
            compute_episode<D>(in, memory, e, out[e]);
            log.done(in.episodes[e].header.episode_id);
        }
    } catch (const std::exception& ex) {
        try {
            log.fail(std::format("a worker stopped with memory {}: {}", memory_name(memory), ex.what()));
        } catch (...) {
            std::terminate();
        }
    }
}

// One phase. The jthreads join when the inner block ends, before the phase's error is read.
template <curve_design D>
[[nodiscard]] auto run_phase(const PhaseInputs& in, const Memory memory, const std::size_t threads,
                             const std::span<EpisodeCurves<D>> out, const bool verbose) -> std::optional<Error>
{
    auto log = PhaseLog{memory, in.order.size(), verbose};
    {
        auto workers = std::vector<std::jthread>{};
        workers.reserve(threads);
        for (std::size_t t = 0; t < threads; ++t) {
            workers.emplace_back([&] { work<D>(in, memory, out, log); });
        }
    }

    return log.error();
}

// The episodes' places, longest first, so that the last episodes to start are short ones. The order changes only
// which thread computes which episode, not the output.
[[nodiscard]] inline auto longest_first(const std::span<const Episode> eps) -> std::vector<std::size_t>
{
    auto order = std::views::iota(std::size_t{0}, eps.size()) | std::ranges::to<std::vector>();
    std::ranges::stable_sort(order, std::ranges::greater{},
                             [eps](const std::size_t e) { return eps[e].frames.size(); });
    return order;
}

// Every curve of every episode under design D: the memory-on phase, then the memory-off phase.
template <curve_design D>
[[nodiscard]] auto run_job(const std::span<const Episode> eps, const JobConfig& cfg)
    -> Result<std::vector<EpisodeCurves<D>>>
{
    const auto grids = make_grids(cfg.base, cfg.scale);
    const auto centre = centre_point();
    const auto order = longest_first(eps);
    const auto in = PhaseInputs{eps, order, grids, centre, cfg.scale};
    auto out = std::vector<EpisodeCurves<D>>(eps.size());
    for (const auto memory : memories) {
        if (const auto error = run_phase<D>(in, memory, cfg.threads, std::span{out}, cfg.verbose)) {
            return std::unexpected(*error);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The output text
// ---------------------------------------------------------------------------------------------------------------------

// The names of the files and of their columns are those the analysis script reads. The column rate is the episodes'
// frame rate and h the replay's step in seconds. The column score names the curve's score, speed or spacing, and the
// column objective holds the curve's value under that score.
inline constexpr std::string_view changes_header =
    "episode,parameter,arm,memory,k,rate,h,score,index,value,objective,failure\n";
inline constexpr std::string_view curves_header =
    "episode,parameter,arm,memory,k,rate,h,score,points,changes_full,changes_subgrid,failure_points,failure_runs,"
    "failure_changes,rows\n";

// The rows of one curve. The value and the score are floats. Each is converted to double, which is exact, and printed
// by std::format's default, the shortest text that reads back to the same double. So a reader in double, such as
// Python's float(), gets the float's exact value, and the difference of two neighbouring scores is not disturbed by
// decimal rounding. The shortest text for the float itself would read back as a different double. The failure flag is
// 1 for a failure value and 0 otherwise. The step h is a float, printed in the same way.
[[nodiscard]] inline auto change_rows_text(const std::int32_t id, const CurveKey& key, const CurveResult& c,
                                           const Scale& scale) -> std::string
{
    auto out = std::string{};
    out.reserve(c.rows.size() * 96);
    const auto h = static_cast<double>(scale.step(key.k_slot));
    for (const auto& r : c.rows) {
        // In place: the rows are appended to one buffer, since a curve may have many.
        std::format_to(std::back_inserter(out), "{},{},{},{},{},{},{},{},{},{},{},{}\n", id, key.param().name,
                       arm_name(key.arm), memory_name(key.memory), key.k(scale), scale.rate, h,
                       score_name(key.score), r.index, static_cast<double>(r.value),
                       static_cast<double>(r.objective), is_failure(r.objective) ? 1 : 0);
    }
    return out;
}

[[nodiscard]] inline auto curve_line(const std::int32_t id, const CurveKey& key, const CurveSummary& s,
                                     const Scale& scale) -> std::string
{
    return std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", id, key.param().name, arm_name(key.arm),
                       memory_name(key.memory), key.k(scale), scale.rate,
                       static_cast<double>(scale.step(key.k_slot)), score_name(key.score), s.points, s.jumps,
                       s.subgrid_jumps, s.failure_points, s.failure_runs, s.failure_changes, s.rows);
}

// Writes a table through sink, one curve at a time: episodes in their order, which is by identifier, and within an
// episode the order of curve_keys. The run's sink writes to a file, so the whole table is never held in memory; the
// self-test's sink appends to a string.
template <curve_design D, class Sink, class Text>
auto write_table(Sink&& sink, const std::string_view header, const std::span<const Episode> eps,
                 const std::span<const EpisodeCurves<D>> curves, Text&& text) -> void
{
    sink(header);
    for (std::size_t e = 0; e < eps.size(); ++e) {
        for (std::size_t i = 0; i < curve_keys<D>.size(); ++i) {
            sink(text(eps[e].header.episode_id, curve_keys<D>[i], curves[e][i]));
        }
    }
}

// A table as one string.
template <curve_design D, class Text>
[[nodiscard]] auto table_text(const std::string_view header, const std::span<const Episode> eps,
                              const std::span<const EpisodeCurves<D>> curves, Text&& text) -> std::string
{
    auto out = std::string{};
    write_table<D>([&](const std::string_view s) { out += s; }, header, eps, curves, std::forward<Text>(text));
    return out;
}

// The rows of the table of changes of one curve at a scale, as the writers of the table take them.
[[nodiscard]] inline auto change_rows_at(const Scale& scale)
{
    return [scale](const std::int32_t id, const CurveKey& k, const CurveResult& c) {
        return change_rows_text(id, k, c, scale);
    };
}

template <curve_design D>
[[nodiscard]] auto changes_text(const std::span<const Episode> eps, const std::span<const EpisodeCurves<D>> curves,
                                const Scale& scale) -> std::string
{
    return table_text<D>(changes_header, eps, curves, change_rows_at(scale));
}

template <curve_design D>
[[nodiscard]] auto curves_text(const std::span<const Episode> eps, const std::span<const EpisodeCurves<D>> curves,
                               const Scale& scale) -> std::string
{
    const auto line = [scale](const std::int32_t id, const CurveKey& k, const CurveResult& c) {
        return curve_line(id, k, c.summary, scale);
    };
    return table_text<D>(curves_header, eps, curves, line);
}

// ---------------------------------------------------------------------------------------------------------------------
// The record
// ---------------------------------------------------------------------------------------------------------------------

// The number of scored residuals of an episode. The replay forms the residual of frames 1 to n - 1 and uses the frames
// that are multiples of the stride s, at indices 1 to floor((n - 1) / s). The first two indices only fill the history
// of the error model, so m = floor((n - 1) / s) - 1 when that is positive, and 0 otherwise.
[[nodiscard]] constexpr auto scored_residual_count(const std::size_t n_frames, const std::size_t stride) noexcept
    -> std::size_t
{
    if (n_frames == 0) {
        return 0;
    }
    const auto last_index = (n_frames - 1) / stride;
    return (last_index >= ar_order) ? last_index - ar_order + 1 : 0;
}

static_assert(scored_residual_count(400, 1) == 398 && scored_residual_count(300, 1) == 298
              && scored_residual_count(2, 1) == 0);
static_assert(scored_residual_count(400, 10) == 38 && scored_residual_count(20, 10) == 0);
// A 10 Hz episode of 468 frames and a 30 Hz file of 1,402 frames, its frames every 0.1 s and two in between, score the
// same 466 instants.
static_assert(scored_residual_count(468, ten_hz_scale.stride()) == 466
              && scored_residual_count(1402, Scale{30, StepList::from_one}.stride()) == 466);

[[nodiscard]] inline auto record_build() -> std::string
{
#ifdef __AVX2__
    constexpr std::string_view avx2 = "defined";
#else
    constexpr std::string_view avx2 = "not defined";
#endif
    return std::format("The build\n  GCC __VERSION__ {}\n  options {}\n  __AVX2__ {}\n  vector lanes {}\n\n",
                       __VERSION__, BUILD_FLAGS, avx2, cf::lanes);
}

// The line that reports the scoring stride, from the settings a run at the scale uses.
[[nodiscard]] inline auto scoring_stride_record(const Scale& scale) -> std::string
{
    return cf::scoring_stride_line(run_settings(Memory::on, scale).ar_residual_stride);
}

// The step counts of a scale, each with its step h in seconds and its number of intervals, as one text.
[[nodiscard]] inline auto step_lines(const Scale& scale, const std::size_t base) -> std::string
{
    return std::views::iota(std::size_t{0}, step_list_size) | std::views::transform([&](const std::size_t slot) {
               return std::format("k = {}: h = {} s, {} intervals", scale.k(slot),
                                  static_cast<double>(scale.step(slot)), scale.intervals(base, slot));
           })
           | std::views::join_with(std::string_view{"; "}) | std::ranges::to<std::string>();
}

// The name of the machine the run is on, from the environment, or a word that says it is not known.
[[nodiscard]] inline auto machine_name() -> std::string
{
    const auto* const name = std::getenv("COMPUTERNAME");
    return (name == nullptr) ? std::string{"not known, since COMPUTERNAME is not set"} : std::string{name};
}

// The names of a design's parameters, arms or scores, joined by ", ".
template <class R, class Name>
[[nodiscard]] auto joined_names(const R& items, const Name name) -> std::string
{
    return items | std::views::transform(name) | std::views::join_with(std::string_view{", "})
           | std::ranges::to<std::string>();
}

template <curve_design D>
[[nodiscard]] auto design_lines() -> std::string
{
    return std::format(
        "  Design: {}. Parameters scanned: {}. Arms: {}. Scores: {}.\n"
        "  The score speed is the likelihood of order two of the speed residual; the score spacing is the root mean "
        "squared error of the spacing over every frame of the same replay.\n",
        D::name, joined_names(D::param_slots, [](const std::size_t q) { return scanned_params[q].name; }),
        joined_names(D::arms, arm_name), joined_names(D::scores, score_name));
}

// The model of each arm of design D, as "main W99Sumo, held W99SumoHeldStep".
template <curve_design D>
[[nodiscard]] auto arm_model_names() -> std::string
{
    return joined_names(D::arms, [](const Arm arm) {
        const auto name = visit_arm<typename D::models>(arm, []<class M>(std::type_identity<M>) {
            return M::name;
        });
        return std::format("{} {}", arm_name(arm), name);
    });
}

// The rule of the memory's start at the scale's rate.
[[nodiscard]] inline auto memory_start_line(const Scale& scale) -> std::string
{
    const auto span = cf::initial_accel_span_at(scale.rate);
    return std::format("  Memory's start: the follower's speed at frame {} less its speed at frame 0, divided by {} s "
                       "in single precision.\n",
                       span.frame, static_cast<double>(span.interval));
}

template <curve_design D>
[[nodiscard]] auto record_rule(const JobConfig& cfg, const fs::path& ids_file, const std::size_t n_listed)
    -> std::string
{
    const auto& scale = cfg.scale;
    return std::format(
        "The rule that fixes everything before the run\n"
        "  Machine: {}.\n"
        "  Episodes: the {} identifiers of the list {}, read by building the names episode_NNNN.bin.\n"
        "  Frame rate: {} frames per second.\n{}"
        "  Models: {}. The held arm, where the design has it, calls the kernel's step with {} s at every sub-step. "
        "Each arm runs with the memory on and with it off (w99_sumo_memoryless false and true).\n"
        "  The parameters not scanned are at the midpoint of the box of bounds(); z1 = z2 = 0; the scoring interval "
        "is {} frames, {} s (ar_residual_stride read back as {}).\n{}"
        "  Step counts: {} ({}). At k steps per frame and r frames per second a curve has {} k r / 10 + 1 points "
        "over the whole range, valued lo + i (hi - lo) / ({} k r / 10) in double and rounded once to float.\n"
        "  The common points are every (k r / 10)-th point, the points of the grid at one step per frame at 10 frames "
        "per second.\n"
        "  A failure is a value that is not finite or is the largest float. A jump is a nonzero change between "
        "neighbouring points that are both not failures.\n"
        "  Rows: the first point of each curve and every point whose score differs in its bits from the one before, "
        "sorted by episode, parameter, arm, memory (on, off), k, score and index.\n"
        "  Threads: {}, each taking whole episodes; the memory-on phase runs and joins before the memory-off "
        "phase starts.\n\n",
        machine_name(), n_listed, ids_file.string(), scale.rate, design_lines<D>(), arm_model_names<D>(),
        cf::w99_sumo::own_step, scale.stride(), static_cast<double>(scale.stride()) / static_cast<double>(scale.rate),
        run_settings(Memory::on, scale).ar_residual_stride, memory_start_line(scale), step_list_name(scale.list),
        step_lines(scale, cfg.base), cfg.base, cfg.base, cfg.threads);
}

// The controls: the model, its episodes and its curves, which the control tables hold.
template <curve_design D>
[[nodiscard]] auto record_controls(const std::span<const Episode> eps,
                                   const std::span<const EpisodeCurves<control_design<D>>> curves, const Scale& scale)
    -> std::string
{
    const auto head = std::format(
        "The controls\n"
        "  Model: {}, which reads cc4 as a switch time from {} s to {} s over cc4's box, returns plus or minus {} "
        "m/s^2, the sign changing at every step, before the switch, and after it 0 with the memory off or its last "
        "value before the switch with the memory on.\n{}"
        "  Episodes: {} made up in the program at the run's frame rate, a leader at {} m/s and a recorded follower "
        "that speeds up from {} m/s at a constant rate.\n",
        control_switch::name, control_switch::first_time, control_switch::last_time, control_switch::amplitude,
        design_lines<control_design<D>>(), eps.size(), control_leader_speed, control_follower_speed);
    return head + record_curves<control_design<D>>(eps, curves, scale) + "\n";
}

[[nodiscard]] inline auto record_episodes(const std::span<const fs::path> paths, const std::span<const Episode> eps,
                                          const Scale& scale) -> std::string
{
    auto out = std::format("The episodes read, {} of them\n", eps.size());
    for (std::size_t e = 0; e < eps.size(); ++e) {
        // In place: one line per episode appended to the section.
        std::format_to(std::back_inserter(out),
                       "  episode {} ({}): version {} of the format, {} frames at {} frames per second, {} scored "
                       "residuals\n",
                       eps[e].header.episode_id, paths[e].string(), eps[e].format_version, eps[e].frames.size(),
                       eps[e].frame_rate, scored_residual_count(eps[e].frames.size(), scale.stride()));
    }
    return out + "\n";
}

[[nodiscard]] inline auto record_centre(const Grids& grids) -> std::string
{
    const auto centre = centre_point();
    const auto& names = cf::parameter_names<cf::w99_sumo::params>;
    auto out = std::string{"The centre\n"};
    for (std::size_t q = 0; q < model_param_count; ++q) {
        // In place: one line per parameter appended to the section.
        const auto box = box_axis(q);
        std::format_to(std::back_inserter(out), "  {} = {} (box {} to {}, midpoint in double {})\n", names[q],
                       centre[q], box.lo, box.hi, midpoint(box));
    }
    std::format_to(std::back_inserter(out), "  z1 = {}, z2 = {}\nThe ranges scanned\n", centre[model_param_count],
                   centre[model_param_count + 1]);
    for (std::size_t p = 0; p < scanned_params.size(); ++p) {
        // In place: one line per parameter scanned appended to the section.
        std::format_to(std::back_inserter(out), "  {}: {} to {} in double, {} to {} in float\n", scanned_params[p].name,
                       grids.axes[p].lo, grids.axes[p].hi, grids.values[p][0].front(), grids.values[p][0].back());
    }
    return out + "\n";
}

// The per-curve counts, the same numbers as the summary file, one line per curve.
template <curve_design D>
[[nodiscard]] auto record_curves(const std::span<const Episode> eps, const std::span<const EpisodeCurves<D>> curves,
                                 const Scale& scale) -> std::string
{
    const auto line = [scale](const std::int32_t id, const CurveKey& k, const CurveResult& c) {
        const auto& s = c.summary;
        return std::format("  episode {}, {}, {}, memory {}, k {}, score {}: {} points, {} jumps, {} on the common "
                           "points, {} failure points in {} runs, {} changes to or from a failure, {} rows\n",
                           id, k.param().name, arm_name(k.arm), memory_name(k.memory), k.k(scale),
                           score_name(k.score), s.points, s.jumps, s.subgrid_jumps, s.failure_points, s.failure_runs,
                           s.failure_changes, s.rows);
    };
    return table_text<D>("The curves: points, jumps on the full grid, jumps on the common points, failure points, "
                         "runs of failure points, changes to or from a failure, rows written\n",
                         eps, curves, line);
}

// The curves of a run and of its controls.
template <curve_design D>
struct RunCurves {
    std::vector<EpisodeCurves<D>> curves;
    std::vector<EpisodeCurves<control_design<D>>> controls;
};

// Every curve of the episodes, and then every curve of the control episodes.
template <curve_design D>
[[nodiscard]] auto run_with_controls(const std::span<const Episode> eps, const std::span<const Episode> control_eps,
                                     const JobConfig& cfg) -> Result<RunCurves<D>>
{
    return run_job<D>(eps, cfg).and_then([&](std::vector<EpisodeCurves<D>> curves) {
        return run_job<control_design<D>>(control_eps, cfg).transform([&](auto controls) {
            return RunCurves<D>{std::move(curves), std::move(controls)};
        });
    });
}

template <curve_design D>
[[nodiscard]] auto record_text(const JobConfig& cfg, const fs::path& ids_file, const std::span<const fs::path> paths,
                               const std::span<const Episode> eps, const std::span<const Episode> control_eps,
                               const RunCurves<D>& run) -> std::string
{
    return "refine_test record\n\n" + record_build() + record_rule<D>(cfg, ids_file, eps.size())
           + scoring_stride_record(cfg.scale) + "\n" + record_episodes(paths, eps, cfg.scale)
           + record_centre(make_grids(cfg.base, cfg.scale)) + record_controls<D>(control_eps, run.controls, cfg.scale)
           + record_curves<D>(eps, run.curves, cfg.scale);
}

} // namespace refine
