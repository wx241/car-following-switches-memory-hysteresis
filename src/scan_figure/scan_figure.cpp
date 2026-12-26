// The scans for the figure: the objective along one parameter at a time, on one episode chosen by a fixed rule.
//
// Usage:
//   scan_figure --episodes-dir <folder> --episode-ids <file> --out-dir <folder>
//   scan_figure --self-test
//   scan_figure --scoring-stride
//
// The file given by --episode-ids lists the identifiers of the episodes, in the form that
// car_following/episode_list.hpp describes. The program opens only files named episode_NNNN.bin in the episodes
// folder. It builds the names for the listed identifiers in their order, and stops when an episode is chosen or the
// list ends; it never lists a folder. It writes four files into the output folder and nothing anywhere else: scans.csv,
// scan_record.txt, episodes_read.txt, which names the episode files read so that they can be hashed, and
// episode_ids_read.txt with their identifiers. The self-test builds its episodes in code and reads no file. The option
// --scoring-stride prints the line that reports the scoring stride, which the record also holds, and stops.
//
// Exit codes: 0 when an episode was chosen and every file was written, 1 when a self-test failed, 2 for bad arguments
// or an error of the run, among them a list in which no episode meets the rule, and 70 when an exception stopped the
// program.

#include "scan_figure_core.hpp"
#include "scan_figure_record.hpp"
#include "scan_figure_tests.hpp"

#include "car_following/program_main.hpp"

#include <cstddef>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace scan_figure {

template <class... F>
struct overloaded : F... {
    using F::operator()...;
};

struct RunArgs {
    fs::path episodes_dir;
    fs::path episode_ids_file;
    fs::path out_dir;
};

// Refuses to overwrite scans.csv, since the scans run once, and creates the folder if it is missing.
[[nodiscard]] inline auto prepare_out_dir(const fs::path& out_dir) -> Result<fs::path>
{
    const auto dir = fs::weakly_canonical(fs::absolute(out_dir));
    if (fs::exists(dir / "scans.csv")) {
        return std::unexpected(std::format("{} already exists, and the scans run once", (dir / "scans.csv").string()));
    }
    fs::create_directories(dir);
    return dir;
}

// The scans once the output folder is ready: the choice of the episode, its curves, and the three files.
[[nodiscard]] inline auto scan_into(const RunArgs& args, const fs::path& dir) -> int
{
    const auto ids = cf::read_episode_ids(args.episode_ids_file);
    if (!ids) {
        std::println(stderr, "{}", ids.error());
        return 2;
    }
    const auto sel = select_episode(args.episodes_dir, *ids);
    if (!sel) {
        std::println(stderr, "{}", sel.error());
        return 2;
    }
    std::println("{}", sel->outcome);
    const auto curves = sel->chosen ? run_all_curves(*sel->chosen, true) : std::vector<Curve>{};
    const auto written = write_outputs(dir, args.episode_ids_file, ids->size(), *sel, curves);
    if (!written) {
        std::println(stderr, "{}", written.error());
        return 2;
    }
    std::println("wrote scans.csv, scan_record.txt, episodes_read.txt and episode_ids_read.txt in {}", dir.string());
    if (!sel->chosen) {
        std::println(stderr, "no episode of the list meets the rule; the files record the episodes read");
        return 2;
    }
    return 0;
}

// The run: exit code 0 when an episode was chosen and every file was written, and 2 on an error, among them a list in
// which no episode meets the rule, whose files are still written to record the episodes read.
[[nodiscard]] inline auto run_scans(const RunArgs& args) -> int
{
    if (!fs::is_directory(args.episodes_dir)) {
        std::println(stderr, "{} is not a folder", args.episodes_dir.string());
        return 2;
    }
    const auto dir = prepare_out_dir(args.out_dir);
    if (!dir) {
        std::println(stderr, "{}", dir.error());
        return 2;
    }
    return scan_into(args, *dir);
}

struct SelfTestArgs {};

// The request to print the scoring stride and stop.
struct StrideArgs {};

using Args = std::variant<SelfTestArgs, StrideArgs, RunArgs>;

inline constexpr std::string_view usage =
    "usage: scan_figure --episodes-dir <folder> --episode-ids <file> --out-dir <folder>\n"
    "       scan_figure --self-test\n"
    "       scan_figure --scoring-stride";

// The value of a flag among pairs of a flag and its value, or nothing if the flag is absent or given twice.
[[nodiscard]] inline auto value_of(const std::span<const std::string_view> args, const std::string_view flag)
    -> std::optional<std::string_view>
{
    auto pairs = args | std::views::chunk(2);
    const auto count = std::ranges::count_if(pairs, [&](const auto pair) { return pair[0] == flag; });
    const auto found = std::ranges::find_if(pairs, [&](const auto pair) { return pair[0] == flag; });
    return count == 1 ? std::optional{(*found)[1]} : std::nullopt;
}

// Reads the arguments: --self-test alone, --scoring-stride alone, or the two folders and the list in any order.
[[nodiscard]] inline auto parse_args(std::span<char* const> argv) -> Result<Args>
{
    const auto args = argv | std::views::drop(1)
                      | std::views::transform([](const char* a) { return std::string_view{a}; })
                      | std::ranges::to<std::vector>();
    if (args.size() == 1 && args[0] == "--self-test") {
        return Args{SelfTestArgs{}};
    }
    if (args.size() == 1 && args[0] == "--scoring-stride") {
        return Args{StrideArgs{}};
    }
    if (args.size() != 6) {
        return std::unexpected(Error{usage});
    }
    const auto episodes = value_of(args, "--episodes-dir");
    const auto ids = value_of(args, "--episode-ids");
    const auto out = value_of(args, "--out-dir");
    if (!episodes || !ids || !out) {
        return std::unexpected(Error{usage});
    }
    return Args{RunArgs{fs::path{*episodes}, fs::path{*ids}, fs::path{*out}}};
}

} // namespace scan_figure

int main(int argc, char** argv)
{
    using namespace scan_figure;
    return car_following::run_main([&] {
        const auto args = parse_args(std::span{argv, static_cast<std::size_t>(argc)});
        if (!args) {
            std::println(stderr, "{}", args.error());
            return 2;
        }
        return std::visit(overloaded{[](const SelfTestArgs&) { return run_self_tests(); },
                                     [](const StrideArgs&) {
                                         std::print("{}", scoring_stride_record());
                                         return 0;
                                     },
                                     [](const RunArgs& r) { return run_scans(r); }},
                          *args);
    });
}
