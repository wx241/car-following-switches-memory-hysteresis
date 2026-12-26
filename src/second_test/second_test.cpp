// The transversality test: the jumps of the objective of Chaudhari's formulation of Wiedemann 99, the measurement of
// transversality, and the measurement of chattering and oscillation.
//
// Usage:
//   second_test --episodes-dir <folder> --episode-ids <file> --straddle-file <file> --out-dir <folder> [--threads N]
//   second_test --self-test
//   second_test --scoring-stride
//
// The file given by --episode-ids lists the identifiers of the episodes, in the form that
// car_following/episode_list.hpp describes. The program opens only the files episode_NNNN.bin of those identifiers in
// the episodes folder, whose names it builds, and the list of straddling values. It never lists a folder. It writes
// episodes_read.txt and episode_ids_read.txt as soon as the episodes are read, and the other files that data.hpp names
// when every computation is done, into the output folder and nowhere else. It refuses an output folder that holds any
// of its files. The self-test builds its episodes in code and reads and writes no file. The option --scoring-stride
// prints the line that reports the scoring stride, which the record also holds, and stops. The program measures no
// time.
//
// Exit codes: 0 when every file was written, 1 when a self-test failed, 2 for bad arguments, 3 when the list of
// identifiers or an episode could not be read, 4 when the output folder was refused, 5 when a worker failed, 6 when an
// output could not be written, 7 when the loop disagreed with the library's replay or a regime's acceleration with the
// step's, 8 when a side disagreed with its flip value, 9 when the list of straddling values could not be read or names
// an episode that was not read, and 70 when an exception stopped the program. The list may hold any number of
// straddling pairs, at most one per episode, and the record gives the number.

#include "data.hpp"
#include "job.hpp"
#include "phases.hpp"
#include "self_test_run.hpp"
#include "tables.hpp"

#include "car_following/program_main.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace second_test {
namespace {

template <class... F>
struct overloaded : F... {
    using F::operator()...;
};

inline constexpr int exit_episode_unreadable = 3;
inline constexpr int exit_folder_refused = 4;
inline constexpr int exit_not_written = 6;

// Writes one table to its file through a sink that writes as it goes, so that the large table of replays is never held
// as text.
[[nodiscard]] auto write_one(const fs::path& dir, const std::string_view file, const std::span<const Episode> eps,
                             const std::span<const EpisodeResult> res, const JobConfig& cfg)
    -> std::expected<void, Error>
{
    const auto path = dir / file;
    auto out = std::ofstream(path, std::ios::binary);
    write_table(
        file, [&](const std::string_view s) { out.write(s.data(), static_cast<std::streamsize>(s.size())); }, eps,
        res, cfg);
    out.close();
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path.string()));
    }
    return {};
}

[[nodiscard]] auto write_outputs(const fs::path& dir, const JobConfig& cfg, const fs::path& ids_file,
                                 const LoadedSet& set,
                                 const std::span<const StraddleEntry> straddle,
                                 const std::span<const EpisodeResult> res) -> std::expected<void, Error>
{
    for (const auto file : table_files) {
        if (auto w = write_one(dir, file, set.episodes, res, cfg); !w) {
            return w;
        }
    }
    return write_text(dir / record_file, record_text(cfg, ids_file, set.paths, set.episodes, straddle, res));
}

// Reads the list and its episodes and writes episodes_read.txt and episode_ids_read.txt at once, even after an error,
// so that every episode file the program opened can be hashed.
[[nodiscard]] auto read_episodes(const RunArgs& args, const fs::path& dir) -> std::expected<LoadedSet, int>
{
    const auto ids = cf::read_episode_ids(args.episode_ids_file);
    if (!ids) {
        std::println(stderr, "{}", ids.error());
        return std::unexpected(exit_episode_unreadable);
    }
    auto set = load_episodes(args.episodes_dir, *ids);
    const auto listed = write_text(dir / episodes_read_file, episodes_read_text(set.paths)).and_then([&] {
        return write_text(dir / ids_read_file, ids_read_text(set.episodes));
    });
    if (set.error) {
        std::println(stderr, "{}", *set.error);
        return std::unexpected(exit_episode_unreadable);
    }
    if (!listed) {
        std::println(stderr, "{}", listed.error());
        return std::unexpected(exit_not_written);
    }
    return set;
}

// The list of straddling values, or the exit code that refuses it.
[[nodiscard]] auto read_straddle(const RunArgs& args) -> std::expected<std::vector<StraddleEntry>, int>
{
    auto straddle = read_straddle_file(args.straddle_file);
    if (!straddle) {
        std::println(stderr, "The list of straddling values is refused: {}", straddle.error());
        return std::unexpected(exit_straddle_unreadable);
    }
    return std::move(*straddle);
}

[[nodiscard]] auto run_test(const RunArgs& args) -> int
{
    if (!fs::is_directory(args.episodes_dir)) {
        std::println(stderr, "{} is not a folder", args.episodes_dir.string());
        return exit_episode_unreadable;
    }
    const auto straddle = read_straddle(args);
    if (!straddle) {
        return straddle.error();
    }
    const auto dir = prepare_out_dir(args.out_dir);
    if (!dir) {
        std::println(stderr, "The output folder is refused: {}", dir.error());
        return exit_folder_refused;
    }
    const auto set = read_episodes(args, *dir);
    if (!set) {
        return set.error();
    }
    if (const auto refusal = straddle_episode_refusal(*straddle, set->episodes)) {
        std::println(stderr, "The list of straddling values {} is refused: {}", args.straddle_file.string(), *refusal);
        return exit_straddle_unreadable;
    }
    std::println("Read {} episodes and {} straddling pairs; running on {} threads.", set->episodes.size(),
                 straddle->size(), args.threads);
    std::fflush(stdout);
    const auto cfg = JobConfig{.threads = args.threads, .verbose = true};
    const auto res = run_job(set->episodes, *straddle, cfg);
    if (!res) {
        std::println(stderr, "{}", res.error().message);
        return res.error().code;
    }
    std::println("Every computation is done.");
    std::fflush(stdout);
    if (const auto w = write_outputs(*dir, cfg, args.episode_ids_file, *set, *straddle, *res); !w) {
        std::println(stderr, "{}", w.error());
        return exit_not_written;
    }
    std::println("Wrote every output into {}", dir->string());
    return 0;
}

} // namespace
} // namespace second_test

int main(int argc, char** argv)
{
    using namespace second_test;
    return car_following::run_main([&] {
        const auto words = std::span{argv, static_cast<std::size_t>(argc)} | std::views::drop(1)
                           | std::views::transform([](const char* a) { return std::string_view{a}; })
                           | std::ranges::to<std::vector>();
        const auto args = parse_args(words);
        if (!args) {
            std::println(stderr, "{}", args.error());
            return 2;
        }
        return std::visit(overloaded{[](const SelfTestArgs&) { return run_self_tests(); },
                                     [](const StrideArgs&) {
                                         std::print("{}", scoring_stride_record());
                                         return 0;
                                     },
                                     [](const RunArgs& r) { return run_test(r); }},
                          *args);
    });
}
