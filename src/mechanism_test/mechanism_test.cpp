// The mechanism experiment: the jumps of the objective along cc4 of SUMO's Wiedemann 99, with the memory of
// the regime of following on, at 1, 2, 4, 8 and 16 steps per frame. Each jump is classified, from the traces of the
// two replays on its sides, as a visit, a re-timing or other, and a visit of one step with a reset at 16 steps per
// frame is replayed again with the stored acceleration restored after the visit, the restored replay.
//
// Usage:
//   mechanism_test --episodes-dir <folder> --episode-ids <file> --out-dir <folder> [--threads N]
//   mechanism_test --self-test
//   mechanism_test --scoring-stride
//
// The file given by --episode-ids lists the identifiers of the episodes, in the form that
// car_following/episode_list.hpp describes. The program opens only the files episode_NNNN.bin of those identifiers in
// the episodes folder, whose names it builds. It never lists a folder. It writes five files into the output folder and
// nothing anywhere else: episodes_read.txt and episode_ids_read.txt as soon as the episodes are read, then
// mechanism_jumps.csv, mechanism_summary.csv and mechanism_record.txt when every episode is done. It refuses an output
// folder that holds any of the five files. It measures no time and keeps no count of evaluations. The self-test builds
// its traces and its episodes in code and reads and writes no file. The option --scoring-stride prints the line that
// reports the scoring stride, which the record also holds, and stops.
//
// Exit codes: 0 when every file was written, 1 when a self-test failed, 2 for bad arguments, 3 when the list or an
// episode could not be read, 4 when the output folder was refused, 5 when a worker failed, 6 when an output could not
// be written, 7 when a traced replay disagreed with the library's replay or with the scan, and 70 when an exception
// stopped the program.

#include "files.hpp"
#include "job.hpp"
#include "output.hpp"
#include "self_test.hpp"

#include "car_following/program_main.hpp"

#include <charconv>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

namespace mechanism_test {
namespace {

template <class... F>
struct overloaded : F... {
    using F::operator()...;
};

struct self_test_args {};

// The request to print the scoring stride and stop.
struct stride_args {};

struct run_args {
    fs::path episodes_dir;
    fs::path episode_ids_file;
    fs::path out_dir;
    std::size_t threads{default_threads};
};

using args = std::variant<self_test_args, stride_args, run_args>;

constexpr std::string_view usage =
    "usage: mechanism_test --episodes-dir <folder> --episode-ids <file> --out-dir <folder> [--threads N]\n"
    "       mechanism_test --self-test\n"
    "       mechanism_test --scoring-stride";

[[nodiscard]] auto parse_threads(const std::string_view s) -> std::optional<std::size_t>
{
    auto n = std::size_t{0};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size() || n < 1 || n > max_threads) {
        return std::nullopt;
    }
    return n;
}

// The value given after each flag, or nothing if the flag is absent. A flag given twice, an unknown flag, or a flag
// with no value after it makes the arguments invalid.
struct flag_values {
    std::optional<std::string_view> episodes;
    std::optional<std::string_view> ids;
    std::optional<std::string_view> out;
    std::optional<std::string_view> threads;
};

[[nodiscard]] auto slot_of(flag_values& v, const std::string_view flag) noexcept -> std::optional<std::string_view>*
{
    if (flag == "--episodes-dir") {
        return &v.episodes;
    }
    if (flag == "--episode-ids") {
        return &v.ids;
    }
    if (flag == "--out-dir") {
        return &v.out;
    }
    if (flag == "--threads") {
        return &v.threads;
    }
    return nullptr;
}

[[nodiscard]] auto collect_flags(const std::span<const std::string_view> words) -> std::optional<flag_values>
{
    if (words.size() % 2 != 0) {
        return std::nullopt;
    }
    auto v = flag_values{};
    for (const auto pair : words | std::views::chunk(2)) {
        // In place: each flag fills its own slot once.
        auto* const slot = slot_of(v, pair[0]);
        if (slot == nullptr || slot->has_value()) {
            return std::nullopt;
        }
        *slot = pair[1];
    }
    return v;
}

[[nodiscard]] auto parse_args(const std::span<const std::string_view> words) -> result<args>
{
    if (words.size() == 1 && words[0] == "--self-test") {
        return args{self_test_args{}};
    }
    if (words.size() == 1 && words[0] == "--scoring-stride") {
        return args{stride_args{}};
    }
    const auto flags = collect_flags(words);
    if (!flags || !flags->episodes || !flags->ids || !flags->out) {
        return std::unexpected(error{usage});
    }
    const auto threads = flags->threads ? parse_threads(*flags->threads) : std::optional{default_threads};
    if (!threads) {
        return std::unexpected(std::format("the number of threads must be 1 to {}\n{}", max_threads, usage));
    }
    return args{run_args{fs::path{*flags->episodes}, fs::path{*flags->ids}, fs::path{*flags->out}, *threads}};
}

// Writes mechanism_jumps.csv one curve at a time, so that the whole table is never held as text.
[[nodiscard]] auto write_outputs(const fs::path& dir, const job_config& cfg, const fs::path& ids_file,
                                 const loaded_set& set, const std::span<const episode_jumps> jumps)
    -> std::expected<void, error>
{
    return write_file(dir / jumps_file, [&](const auto& sink) { write_jumps(sink, set.episodes, jumps); })
        .and_then([&] { return write_text(dir / summary_file, summary_text(set.episodes, jumps)); })
        .and_then([&] {
            return write_text(dir / record_file, record_text(cfg, ids_file, set.paths, set.episodes, jumps));
        });
}

// Reads the list and its episodes and writes episodes_read.txt and episode_ids_read.txt at once, even after an error,
// so that every episode file the program opened can be hashed.
[[nodiscard]] auto read_episodes(const run_args& a, const fs::path& dir) -> std::expected<loaded_set, int>
{
    const auto ids = cf::read_episode_ids(a.episode_ids_file);
    if (!ids) {
        std::println(stderr, "{}", ids.error());
        return std::unexpected(3);
    }
    auto set = load_episodes(a.episodes_dir, *ids);
    const auto listed = write_text(dir / episodes_read_file, episodes_read_text(set.paths)).and_then([&] {
        return write_text(dir / ids_read_file, ids_read_text(set.episodes));
    });
    if (set.failure) {
        std::println(stderr, "{}", *set.failure);
        return std::unexpected(3);
    }
    if (!listed) {
        std::println(stderr, "{}", listed.error());
        return std::unexpected(6);
    }
    return set;
}

// The run after the episodes are read: the job, then the outputs.
[[nodiscard]] auto run_on(const run_args& a, const fs::path& dir, const loaded_set& set) -> int
{
    std::println("Read {} episodes; running on {} threads.", set.episodes.size(), a.threads);
    std::fflush(stdout);
    const auto cfg = job_config{.base = base_intervals, .threads = a.threads, .verbose = true};
    const auto jumps = run_job(set.episodes, cfg);
    if (!jumps) {
        std::println(stderr, "{}", jumps.error().message);
        return jumps.error().code;
    }
    const auto written = write_outputs(dir, cfg, a.episode_ids_file, set, *jumps);
    if (!written) {
        std::println(stderr, "{}", written.error());
        return 6;
    }
    std::println("Wrote {}, {}, {}, {} and {} in {}", episodes_read_file, ids_read_file, jumps_file, summary_file,
                 record_file, dir.string());
    return 0;
}

[[nodiscard]] auto run_test(const run_args& a) -> int
{
    if (!fs::is_directory(a.episodes_dir)) {
        std::println(stderr, "{} is not a folder", a.episodes_dir.string());
        return 3;
    }
    const auto dir = prepare_out_dir(a.out_dir);
    if (!dir) {
        std::println(stderr, "The output folder is refused: {}", dir.error());
        return 4;
    }
    const auto set = read_episodes(a, *dir);
    if (!set) {
        return set.error();
    }
    return run_on(a, *dir, *set);
}

[[nodiscard]] auto run(const std::span<char*> argv) -> int
{
    const auto words = argv | std::views::drop(1)
                       | std::views::transform([](const char* w) { return std::string_view{w}; })
                       | std::ranges::to<std::vector>();
    const auto parsed = parse_args(words);
    if (!parsed) {
        std::println(stderr, "{}", parsed.error());
        return 2;
    }
    return std::visit(overloaded{[](const self_test_args&) { return run_self_tests(); },
                                 [](const stride_args&) {
                                     std::print("{}", scoring_stride_record());
                                     return 0;
                                 },
                                 [](const run_args& r) { return run_test(r); }},
                      *parsed);
}

} // namespace
} // namespace mechanism_test

int main(int argc, char** argv)
{
    return car_following::run_main([&] {
        return mechanism_test::run(std::span{argv, static_cast<std::size_t>(argc)});
    });
}
