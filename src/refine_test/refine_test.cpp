// The refinement test: the objective of SUMO's formulation of Wiedemann 99 along cc3 and cc4 over many episodes, as
// the replay's step is refined over five step counts per frame, with the model's memory on and off, in a main arm and
// in an arm that holds the kernel's step at 0.1 s. With --design second-score it follows cc4 in the main arm under two
// scores of one replay, the objective on the speed and the root mean squared error of the spacing.
//
// The episodes of a run share one frame rate, 10 or 30 frames per second, which the program reads from them. The step
// counts are 1, 2, 4, 8 and 16, or with --steps 3-48 they are 3, 6, 12, 24 and 48, which a run at 10 frames per second
// only may take. The objective is scored every 0.1 s at either rate, and the grid of a curve has 8,000 k r / 10
// intervals at k steps per frame and r frames per second.
//
// Usage:
//   refine_test --episodes-dir <folder> --episode-ids <file> --out-dir <folder> [--threads N]
//               [--design refinement|second-score] [--steps 1-16|3-48]
//   refine_test --self-test
//   refine_test --scoring-stride [--rate 10|30]
//
// The file given by --episode-ids lists the identifiers of the episodes, in the form that
// car_following/episode_list.hpp describes. The program opens only the files episode_NNNN.bin of those identifiers in
// the episodes folder, whose names it builds. It never lists a folder. After the episodes it computes the same curves
// of a made-up control model on made-up episodes built in the program (refine_test_controls.hpp). It writes seven
// files into the output folder and nothing anywhere else: episodes_read.txt and episode_ids_read.txt as soon as the
// episodes are read, then refine_changes.csv, refine_summary.csv, refine_control_changes.csv,
// refine_control_summary.csv and refine_record.txt when every curve is done. It refuses an output folder inside the
// episodes folder or one that holds any of the seven files. It measures no time.
//
// The self-test builds its episodes in code and reads and writes no file. The option --scoring-stride prints the line
// that reports the scoring stride of a run at 10 frames per second, or at the rate --rate gives, which the record of
// such a run also holds, and stops. The second score, --design second-score, runs at 10 frames per second only, since
// its error of the spacing is a mean over every frame and not over the instants every 0.1 s.
//
// Exit codes: 0 when every file was written, 1 when a self-test failed, 2 for bad arguments, 3 when the list or an
// episode could not be read, or when the episodes do not share one rate or their rate cannot run with the step counts,
// 4 when the output folder was refused, 5 when a worker failed, 6 when an output could not be written, and 70 when an
// exception stopped the program.

#include "refine_test_controls.hpp"
#include "refine_test_core.hpp"
#include "refine_test_data.hpp"
#include "refine_test_job.hpp"
#include "refine_test_tests.hpp"

#include "car_following/program_main.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace refine {
namespace {

template <class... F>
struct overloaded : F... {
    using F::operator()...;
};

// An exit code and the message printed with it.
struct Failure {
    int code;
    Error message;
};

// Writes a table of changes one curve at a time, so the whole table is never held as text.
template <curve_design D>
[[nodiscard]] auto write_changes(const fs::path& path, const std::span<const Episode> eps,
                                 const std::span<const EpisodeCurves<D>> curves, const Scale& scale)
    -> std::expected<void, Error>
{
    auto out = std::ofstream(path, std::ios::binary);
    write_table<D>([&](const std::string_view s) { out.write(s.data(), static_cast<std::streamsize>(s.size())); },
                changes_header, eps, curves, change_rows_at(scale));
    out.close();
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path.string()));
    }
    return {};
}

template <curve_design D>
[[nodiscard]] auto write_outputs(const fs::path& dir, const JobConfig& cfg, const fs::path& ids_file,
                                 const LoadedSet& set, const std::span<const Episode> control_eps,
                                 const RunCurves<D>& run) -> std::expected<void, Failure>
{
    using C = control_design<D>;
    const auto& scale = cfg.scale;
    return write_changes<D>(dir / changes_file, set.episodes, run.curves, scale)
        .and_then([&] { return write_text(dir / summary_file, curves_text<D>(set.episodes, run.curves, scale)); })
        .and_then([&] { return write_changes<C>(dir / control_changes_file, control_eps, run.controls, scale); })
        .and_then([&] {
            return write_text(dir / control_summary_file, curves_text<C>(control_eps, run.controls, scale));
        })
        .and_then([&] {
            return write_text(dir / record_file,
                              record_text<D>(cfg, ids_file, set.paths, set.episodes, control_eps, run));
        })
        .transform_error([](Error e) { return Failure{6, std::move(e)}; });
}

template <curve_design D>
[[nodiscard]] auto total_work(const std::span<const Episode> eps, const Scale& scale) -> double
{
    return std::ranges::fold_left(eps | std::views::transform([&](const Episode& e) {
                                      return episode_work<D>(e.frames.size(), base_intervals, scale);
                                  }),
                                  0.0, std::plus{});
}

// The identifiers of the episodes read, in the form of the list.
[[nodiscard]] auto ids_read_text(const std::span<const Episode> eps) -> std::string
{
    const auto ids = eps | std::views::transform([](const Episode& e) { return e.header.episode_id; })
                     | std::ranges::to<std::vector>();
    return cf::episode_ids_text(ids);
}

// Reads the episodes of the list and writes episodes_read.txt and episode_ids_read.txt at once, even after an error,
// so that a run script can hash every episode file the program opened.
[[nodiscard]] auto read_listed(const RunArgs& args, const fs::path& dir, const std::span<const std::int32_t> ids)
    -> std::expected<LoadedSet, Failure>
{
    auto set = load_episodes(args.episodes_dir, ids);
    const auto listed = write_text(dir / episodes_read_file, episodes_read_text(set.paths)).and_then([&] {
        return write_text(dir / ids_read_file, ids_read_text(set.episodes));
    });
    if (set.error) {
        return std::unexpected(Failure{3, *set.error});
    }
    if (!listed) {
        return std::unexpected(Failure{6, listed.error()});
    }
    return set;
}

[[nodiscard]] auto read_episodes(const RunArgs& args, const fs::path& dir) -> std::expected<LoadedSet, Failure>
{
    return cf::read_episode_ids(args.episode_ids_file)
        .transform_error([](Error e) { return Failure{3, std::move(e)}; })
        .and_then([&](const std::vector<std::int32_t>& ids) { return read_listed(args, dir, ids); });
}

// The scale of the run: the episodes' one frame rate with the step counts asked for. The second score is refused at a
// rate other than 10 frames per second.
[[nodiscard]] auto scale_of(const RunArgs& args, const LoadedSet& set) -> std::expected<Scale, Failure>
{
    return common_rate(set.episodes)
        .and_then([&](const std::int32_t rate) -> Result<std::int32_t> {
            if (args.design == DesignChoice::second_score && rate != scoring_rate) {
                return std::unexpected(std::format("the design second-score runs at 10 frames per second only, and "
                                                   "the episodes are sampled at {}",
                                                   rate));
            }
            return rate;
        })
        .and_then([&](const std::int32_t rate) { return run_scale(rate, args.steps); })
        .transform_error([](Error e) { return Failure{3, std::move(e)}; });
}

// The output folder, prepared, after the episodes folder is found to be a folder.
[[nodiscard]] auto output_folder(const RunArgs& args) -> std::expected<fs::path, Failure>
{
    if (!fs::is_directory(args.episodes_dir)) {
        return std::unexpected(Failure{3, std::format("{} is not a folder", args.episodes_dir.string())});
    }
    return prepare_out_dir(args.out_dir, args.episodes_dir).transform_error([](const Error& e) {
        return Failure{4, std::format("The output folder is refused: {}", e)};
    });
}

// Every curve of every episode under design D and of every control episode, with the console's lines before and
// after.
template <curve_design D>
[[nodiscard]] auto compute(const RunArgs& args, const LoadedSet& set, const std::span<const Episode> control_eps,
                           const JobConfig& cfg) -> std::expected<RunCurves<D>, Failure>
{
    std::println("Design {}: read {} episodes; {:.4g} frame steps to compute on {} threads, and {:.4g} for {} control "
                 "episodes.",
                 D::name, set.episodes.size(), total_work<D>(set.episodes, cfg.scale), args.threads,
                 total_work<control_design<D>>(control_eps, cfg.scale), control_eps.size());
    std::fflush(stdout);
    auto curves = run_with_controls<D>(set.episodes, control_eps, cfg).transform_error([](Error e) {
        return Failure{5, std::move(e)};
    });
    if (curves) {
        std::println("Every curve done.");
        std::fflush(stdout);
    }
    return curves;
}

// The run under design D.
template <curve_design D>
[[nodiscard]] auto run_scaled(const RunArgs& args, const fs::path& dir, const LoadedSet& set, const Scale& scale)
    -> std::expected<fs::path, Failure>
{
    const auto cfg = JobConfig{.base = base_intervals, .threads = args.threads, .verbose = true, .scale = scale};
    const auto control_eps = control_episodes(scale.rate);
    return compute<D>(args, set, control_eps, cfg).and_then([&](const RunCurves<D>& run) {
        return write_outputs<D>(dir, cfg, args.episode_ids_file, set, control_eps, run).transform([&] {
            return dir;
        });
    });
}

template <curve_design D>
[[nodiscard]] auto run_design(const RunArgs& args) -> int
{
    const auto done = output_folder(args).and_then([&](const fs::path& dir) {
        return read_episodes(args, dir).and_then([&](const LoadedSet& set) {
            return scale_of(args, set).and_then([&](const Scale& scale) {
                return run_scaled<D>(args, dir, set, scale);
            });
        });
    });
    if (!done) {
        std::println(stderr, "{}", done.error().message);
        return done.error().code;
    }
    std::println("Wrote {}, {}, {}, {}, {}, {} and {} in {}", episodes_read_file, ids_read_file, changes_file,
                 summary_file, control_changes_file, control_summary_file, record_file, done->string());
    return 0;
}

[[nodiscard]] auto run_test(const RunArgs& args) -> int
{
    if (args.design == DesignChoice::second_score) {
        return run_design<second_score_design>(args);
    }
    return run_design<refinement_design>(args);
}

[[nodiscard]] auto print_stride(const StrideArgs& a) -> int
{
    std::print("{}", scoring_stride_record(Scale{a.rate, StepList::from_one}));
    return 0;
}

[[nodiscard]] auto run(const std::span<char*> argv) -> int
{
    const auto words = argv | std::views::drop(1)
                       | std::views::transform([](const char* a) { return std::string_view{a}; })
                       | std::ranges::to<std::vector>();
    const auto args = parse_args(words);
    if (!args) {
        std::println(stderr, "{}", args.error());
        return 2;
    }
    return std::visit(overloaded{[](const SelfTestArgs&) { return run_self_tests(); },
                                 [](const StrideArgs& a) { return print_stride(a); },
                                 [](const RunArgs& r) { return run_test(r); }},
                      *args);
}

} // namespace
} // namespace refine

auto main(const int argc, char** argv) -> int
{
    return car_following::run_main([&] {
        return refine::run(std::span{argv, static_cast<std::size_t>(argc)});
    });
}
