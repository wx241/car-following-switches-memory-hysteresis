// The check of the switch counts.
//
// For each car-following model whose kernel has comparisons, the program finds which comparisons make one step of
// the replay jump. It moves one coordinate at a time through points built from observed frames and parameters drawn
// from the model's box, and it reports, for each listed comparison, how often its outcome changed and how often the
// step map jumped there. Three models whose kernels have no comparison serve as controls.
//
// Usage:
//   switch_check --self-test
//   switch_check --episodes-dir DIR --episode-ids FILE --out-dir DIR
//
// The file given by --episode-ids lists the identifiers of the episodes, in the form that
// car_following/episode_list.hpp describes. The program reads only the episode files of those identifiers, whose names
// it builds in DIR, and it writes only into the output folder it is given. It refuses a folder that already holds any
// of its output files. It writes the list of episode files read and the list of their identifiers before the models
// run, and each model's rows as soon as that model finishes. It runs on one thread. It scores nothing, so it has no
// scoring stride to report.
//
// The record gives, for each control, the number of crossings with a jump and of unexplained changes, which the
// reading of the code says are zero; the program reports them and judges nothing by them.
//
// Exit codes: 0 when the self-test passed or the run wrote every output, 1 for bad arguments or a failed self-test, the
// codes that run_check lists for the run, and 70 when an exception stopped the program.

#include "switch_check_core.hpp"
#include "switch_check_data.hpp"
#include "switch_check_models.hpp"
#include "switch_check_report.hpp"
#include "switch_check_scan.hpp"
#include "switch_check_tests.hpp"

#include "car_following/models/fvdm.hpp"
#include "car_following/program_main.hpp"
#include "car_following/reflect.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

// The build script passes its compiler flags in this macro, so that the record can state them.
#ifndef BUILD_FLAGS
#define BUILD_FLAGS "not recorded, because the program was not built by its build script"
#endif

namespace switch_check {

namespace fs = std::filesystem;

[[nodiscard]] inline auto settings_text(const cf::settings& set) -> std::string
{
    return std::format("idm_step_width {}\nw99_sumo_memoryless {}\nfvdm_alpha_upper {}\n", set.idm_step_width,
                       set.w99_sumo_memoryless, cf::parameter_bounds<cf::fvdm::params>[0].upper);
}

[[nodiscard]] inline auto compiler_text() -> std::string
{
    return std::format("GCC {}, flags {}", __VERSION__, BUILD_FLAGS);
}

[[nodiscard]] inline auto constants_text(const fs::path& ids_file, const std::size_t n_listed) -> std::string
{
    return std::format(
        "points_per_model {}\nbase_seed {}\nepisodes: the {} identifiers of the list {}\ngrid_points {}\n"
        "segment_fraction {}\nfirst_separation_fraction {}\nfinest_ulps {}\ncoarse_factor {}\njump_ratio {}\n"
        "jump_threshold next_speed {} stored_accel {} returned_accel {}\n"
        "ranges: gap {} speed {} v_leader {} a_leader {} a_prev {} (drawn from {} to {})\n"
        "small_speed_difference {}\nmax_crossings_per_interval {}\nmax_event_rows_per_kind {}\n",
        points_per_model, base_seed, n_listed, ids_file.string(), grid_points,
        segment_fraction, first_separation_fraction, finest_ulps, coarse_factor, jump_ratio, jump_threshold[0],
        jump_threshold[1], jump_threshold[2], gap_range, speed_range, leader_speed_range, leader_accel_range,
        stored_accel_range, stored_accel_lower, stored_accel_upper, small_speed_difference, max_crossings_per_interval,
        max_event_rows_per_kind);
}

// The models in the order they are checked. The seed of each is base_seed plus its place here.
template <CheckedModel... Ms>
struct ModelList {};

using AllModels = ModelList<W99Check, W99ChaudhariCheck, W99SumoCheck, IDMStepCheck, IDMControl, FVDMControl,
                            ConstAccelControl>;

template <CheckedModel M>
inline constexpr bool is_control_v = M::comparisons.size() == 0;

// The places 0 to N - 1, as a static array that `template for` can walk.
template <std::size_t N>
inline constexpr auto places = std::define_static_array(std::views::iota(std::size_t{0}, N));

// ---------------------------------------------------------------------------------------------------------------------
// The self-test.
// ---------------------------------------------------------------------------------------------------------------------

// The number of made-up points per model in the full scan of the self-test.
inline constexpr std::size_t self_test_scan_points = 40;

// Whether the rows of one model's check have the columns of their headers.
[[nodiscard]] inline auto rows_have_their_columns(const ModelStats& stats) -> bool
{
    return rows_match_header(comparisons_header, comparison_rows(stats))
        && rows_match_header(sets_header, set_rows(stats)) && rows_match_header(params_header, param_rows(stats))
        && rows_match_header(events_header, stats.event_csv);
}

// Runs the full check of one model on made-up points. A traced model passes if no mismatch stops it; a control
// passes if, besides, no crossing jumps and no change is unexplained.
template <CheckedModel M>
[[nodiscard]] auto self_test_scan(const std::uint64_t seed) -> bool
{
    const auto label = std::string{M::label};
    const auto points = synthetic_points<M>(self_test_scan_points, seed);
    const auto stats = check_model<M>(label, points, run_settings);
    if (!stats) {
        std::cout << std::format("      mismatch in {} along {} at {:.9g}: {}\n", label, stats.error().coordinate,
                                 stats.error().x, stats.error().point);
        return print_result(std::format("full scan of {} on made-up points", label), false);
    }
    std::cout << model_record(*stats);
    const auto columns_pass = print_result(
        std::format("rows written for {} have the columns of their headers", label), rows_have_their_columns(*stats));
    const auto pass = !is_control_v<M> || control_passes(*stats);
    const auto what = is_control_v<M> ? "control shows no jump and no unexplained change" : "no mismatch";
    return print_result(std::format("full scan of {} on made-up points: {}", label, what), pass) && columns_pass;
}

// The self-tests of one model, with seeds from `seed` on.
template <CheckedModel M>
[[nodiscard]] auto self_test_model(const std::uint64_t seed) -> bool
{
    const auto label = std::string{M::label};
    const auto bit_match = is_control_v<M> || test_bit_match<M>(label, seed);
    const auto replay = test_replay_frame<M>(label, seed + 1);
    const auto scan = self_test_scan<M>(seed + 2);
    return bit_match && replay && scan;
}

template <CheckedModel... Ms>
[[nodiscard]] auto self_test_models(ModelList<Ms...> /*list*/) -> bool
{
    auto pass = true;
    template for (constexpr auto i : places<sizeof...(Ms)>) {
        pass = self_test_model<Ms...[i]>(base_seed + 1000 + 10 * i) && pass;
    }
    return pass;
}

[[nodiscard]] inline auto self_test() -> int
{
    std::cout << "Detector tests\n";
    const auto detector = run_tests(detector_tests);
    std::cout << "Episode file tests\n";
    const auto files = test_episode_files();
    std::cout << "Model tests\n";
    const auto range_edges =
        print_result("W99 jumps by known sizes at the edges of its range of gaps", test_w99_range_edges());
    const auto models = self_test_models(AllModels{});
    const auto pass = detector && files && range_edges && models;
    std::cout << (pass ? "SELF-TEST PASS\n" : "SELF-TEST FAIL\n");
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// The run on observed states.
// ---------------------------------------------------------------------------------------------------------------------

// The files the run writes. The run refuses to start if any of them exists, so each is written once.
inline constexpr std::array<std::string_view, 7> output_files{
    "check_comparisons.csv", "check_sets.csv",    "check_events.csv",          "check_params.csv",
    "check_record.txt",      "episodes_read.txt", cf::episode_ids_read_file};

// Checks the output folder before anything is computed: it must hold none of the files the run writes. It is created
// if it is missing.
[[nodiscard]] inline auto prepare_out_dir(const fs::path& out_dir) -> std::expected<fs::path, std::string>
{
    auto ec = std::error_code{};
    const auto dir = fs::weakly_canonical(fs::absolute(out_dir, ec), ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be resolved: {}", out_dir.string(), ec.message()));
    }
    const auto taken = std::ranges::find_if(output_files, [&](const std::string_view name) {
        return fs::exists(dir / name, ec) || ec;
    });
    if (taken != output_files.end()) {
        return std::unexpected(std::format("{} already exists, and the check runs once", (dir / *taken).string()));
    }
    fs::create_directories(dir, ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be created: {}", dir.string(), ec.message()));
    }
    return dir;
}

// Appends to a file and flushes it, so that what a finished model wrote survives a later crash.
[[nodiscard]] inline auto append_text(const fs::path& path, const std::string_view text) -> bool
{
    auto f = std::ofstream(path, std::ios::binary | std::ios::app);
    f << text;
    f.flush();
    return static_cast<bool>(f);
}

[[nodiscard]] inline auto write_headers(const fs::path& dir) -> bool
{
    return append_text(dir / "check_comparisons.csv", comparisons_header)
        && append_text(dir / "check_sets.csv", sets_header) && append_text(dir / "check_events.csv", events_header)
        && append_text(dir / "check_params.csv", params_header);
}

// The state of a run, updated in place as each model finishes.
struct RunState {
    fs::path dir;
    std::size_t control_jumps{};
    std::size_t control_unexplained{};
    int controls_finished{};
    bool write_failed{};
    std::optional<MismatchReport> mismatch{};
};

[[nodiscard]] inline auto append_model(const fs::path& dir, const ModelStats& stats, const std::uint64_t seed) -> bool
{
    return append_text(dir / "check_comparisons.csv", comparison_rows(stats))
        && append_text(dir / "check_sets.csv", set_rows(stats))
        && append_text(dir / "check_events.csv", stats.event_csv)
        && append_text(dir / "check_params.csv", param_rows(stats))
        && append_text(dir / "check_record.txt", std::format("model {} seed {}\n", stats.name, seed) + model_record(stats));
}

[[nodiscard]] inline auto append_mismatch(const fs::path& dir, const MismatchReport& m) -> bool
{
    const auto row = std::format("{},mismatch,{},,,{},{:.9g},,,,,,,\"{}\"\n", m.model, m.point_index, m.coordinate, m.x,
                                 m.point);
    const auto line = std::format("model {}: STOPPED by a mismatch of the traced copy along {} at {:.9g}\n", m.model,
                                  m.coordinate, m.x);
    return append_text(dir / "check_events.csv", row) && append_text(dir / "check_record.txt", line);
}

// Records a control's counts of crossings with a jump and of unexplained changes.
inline void finish_control(const ModelStats& stats, RunState& run)
{
    const auto jumps = stats.any_jump_crossings;
    const auto unexplained = stats.events[static_cast<std::size_t>(EventKind::unexplained)];
    run.control_jumps += jumps;
    run.control_unexplained += unexplained;
    ++run.controls_finished;
    const auto line = std::format("  control: {} crossings with a jump, {} unexplained changes\n", jumps, unexplained);
    run.write_failed = !append_text(run.dir / "check_record.txt", line) || run.write_failed;
}

// Checks one model and appends its rows to the output files as soon as it finishes.
template <CheckedModel M>
void run_model(std::span<const FrameState> pool, const std::uint64_t seed, RunState& run)
{
    const auto label = std::string{M::label};
    std::cout << std::format("Checking {} ...\n", label) << std::flush;
    const auto points = draw_points<M>(pool, points_per_model, seed);
    const auto stats = check_model<M>(label, points, run_settings);
    if (!stats) {
        run.mismatch = stats.error();
        run.write_failed = !append_mismatch(run.dir, stats.error()) || run.write_failed;
        return;
    }
    run.write_failed = !append_model(run.dir, *stats, seed) || run.write_failed;
    if constexpr (is_control_v<M>) {
        finish_control(*stats, run);
    }
    std::cout << model_record(*stats) << std::flush;
}

template <CheckedModel... Ms>
void run_models(ModelList<Ms...> /*list*/, std::span<const FrameState> pool, RunState& run)
{
    template for (constexpr auto i : places<sizeof...(Ms)>) {
        if (!run.mismatch && !run.write_failed) {
            run_model<Ms...[i]>(pool, base_seed + i, run);
        }
    }
}

[[nodiscard]] inline auto episodes_text(const EpisodeSet& set) -> std::string
{
    return set.paths | std::views::transform([](const fs::path& p) { return p.string() + "\n"; }) | std::views::join
           | std::ranges::to<std::string>();
}

[[nodiscard]] inline auto run_header(const fs::path& episodes_dir, const fs::path& ids_file, const EpisodeSet& set)
    -> std::string
{
    return std::format("switch_check record\n{}\n{}{}episodes_dir {}\nepisodes read {}\nframes pooled {}\n"
                       "detector tests: each agreed with its known answer\n{}",
                       compiler_text(), constants_text(ids_file, set.ids.size()), settings_text(run_settings),
                       episodes_dir.string(), set.paths.size(), set.frames.size(), record_notes);
}

// Writes the lists of the episodes read, the head of the record and the headers of the tables as soon as the episodes
// are loaded, so that the episodes can be hashed even if a model fails later.
[[nodiscard]] inline auto start_outputs(const fs::path& dir, const fs::path& episodes_dir, const fs::path& ids_file,
                                        const EpisodeSet& set) -> bool
{
    return append_text(dir / "episodes_read.txt", episodes_text(set))
        && append_text(dir / cf::episode_ids_read_file, cf::episode_ids_text(set.ids))
        && append_text(dir / "check_record.txt", run_header(episodes_dir, ids_file, set)) && write_headers(dir);
}

// The last line of the record: the number of controls that finished and their counts summed. A run stopped by a
// mismatch or a failed write may not have reached every control, and the line says so.
[[nodiscard]] inline auto controls_text(const RunState& run) -> std::string
{
    const auto stopped = run.mismatch.has_value() || run.write_failed;
    return std::format("controls: {}{} finished; {} crossings with a jump and {} unexplained changes in all\n",
                       stopped ? "the run stopped early; " : "", run.controls_finished, run.control_jumps,
                       run.control_unexplained);
}

// Checks every model on the observed states. The exit code is 0 when every output was written, 4 if a traced copy
// disagrees with its kernel, and 2, 3, 6 or 7 if a detector test, the list or the episodes, a write or the output
// folder fail. The controls' counts decide no exit code.
[[nodiscard]] inline auto run_check(const fs::path& episodes_dir, const fs::path& ids_file, const fs::path& out_dir)
    -> int
{
    const auto dir = prepare_out_dir(out_dir);
    if (!dir) {
        std::cout << std::format("The output folder is refused: {}\n", dir.error());
        return 7;
    }
    std::cout << "Detector tests\n";
    if (!run_tests(detector_tests)) {
        std::cout << "A detector test failed. The models are not checked.\n";
        return 2;
    }
    const auto set = cf::read_episode_ids(ids_file).and_then([&](const std::vector<cf::episode_id>& ids) {
        return load_episodes(episodes_dir, ids);
    });
    if (!set) {
        std::cout << std::format("Episodes could not be read: {}\n", set.error());
        return 3;
    }
    auto run = RunState{*dir};
    run.write_failed = !start_outputs(*dir, episodes_dir, ids_file, *set);
    run_models(AllModels{}, set->frames, run);
    run.write_failed = !append_text(*dir / "check_record.txt", controls_text(run)) || run.write_failed;
    if (run.write_failed) {
        std::cout << std::format("The outputs could not be written to {}\n", dir->string());
        return 6;
    }
    return run.mismatch ? 4 : 0;
}

struct Arguments {
    bool self_test{};
    fs::path episodes_dir;
    fs::path episode_ids_file;
    fs::path out_dir;
};

// Reads the arguments: --self-test alone, or both folders and the list.
[[nodiscard]] inline auto parse_arguments(std::span<char* const> args) -> std::optional<Arguments>
{
    auto a = Arguments{};
    for (std::size_t i = 1; i < args.size(); ++i) {
        const auto arg = std::string_view{args[i]};
        const auto has_value = i + 1 < args.size();
        if (arg == "--self-test") {
            a.self_test = true;
        } else if (arg == "--episodes-dir" && has_value) {
            a.episodes_dir = args[++i];
        } else if (arg == "--episode-ids" && has_value) {
            a.episode_ids_file = args[++i];
        } else if (arg == "--out-dir" && has_value) {
            a.out_dir = args[++i];
        } else {
            return std::nullopt;
        }
    }
    const auto valid = a.self_test ? a.episodes_dir.empty() && a.episode_ids_file.empty() && a.out_dir.empty()
                                   : !a.episodes_dir.empty() && !a.episode_ids_file.empty() && !a.out_dir.empty();
    return valid ? std::optional{a} : std::nullopt;
}

} // namespace switch_check

int main(int argc, char** argv)
{
    using namespace switch_check;
    return car_following::run_main([&] {
        const auto args = parse_arguments(std::span<char* const>{argv, static_cast<std::size_t>(argc)});
        if (!args) {
            std::cout << "Usage: switch_check --self-test\n"
                         "       switch_check --episodes-dir DIR --episode-ids FILE --out-dir DIR\n";
            return 1;
        }
        return args->self_test ? self_test() : run_check(args->episodes_dir, args->episode_ids_file, args->out_dir);
    });
}
