// The inputs of the transversality test, its output folder and its arguments.
//
// The test reads the episodes whose identifiers a list file gives, by building their names, and never lists a folder.
// It also reads the list of straddling values: for each episode that enters the test along cc4, two neighbouring
// points of the grid at sixteen steps per frame between which the objective of the SUMO formulation without memory
// jumps most, and the objectives recorded there.
#pragma once

#include "core.hpp"
#include "curve.hpp"
#include "grid.hpp"

#include "car_following/episode.hpp"
#include "car_following/episode_list.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace second_test {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------------------------------------------------
// The episodes
// ---------------------------------------------------------------------------------------------------------------------

// A file larger than this is refused before it is read: about 600,000 frames, far more than any episode.
inline constexpr std::uintmax_t max_episode_bytes = 16u * 1024u * 1024u;

[[nodiscard]] inline auto episode_path(const fs::path& dir, const std::int32_t id) -> fs::path
{
    auto path = dir / std::format("episode_{:04d}.bin", id);
    path.make_preferred();
    return path;
}

// Reads one episode of either version. Its size is checked before it is read, its count of frames against the bytes it
// holds, and it must have two frames, which the replay needs, carry the identifier its name carries, and be sampled at
// the test's frame rate.
[[nodiscard]] inline auto load_episode(const fs::path& path, const std::int32_t id) -> Result<cf::Episode>
{
    auto ec = std::error_code{};
    const auto size = fs::file_size(path, ec);
    if (ec) {
        return std::unexpected(std::format("{}: cannot read its size: {}", path.string(), ec.message()));
    }
    if (size > max_episode_bytes) {
        return std::unexpected(std::format("{}: it is {} bytes, more than an episode can be", path.string(), size));
    }
    return cf::read_episode(path).and_then([&](cf::Episode ep) -> Result<cf::Episode> {
        if (ep.header.n_frames < 2) {
            return std::unexpected(std::format("{}: it holds {} frames, fewer than two", path.string(),
                                               ep.header.n_frames));
        }
        if (ep.header.episode_id != id) {
            return std::unexpected(std::format("{}: its header gives the identifier {}", path.string(),
                                               ep.header.episode_id));
        }
        if (ep.frame_rate != frame_rate) {
            return std::unexpected(std::format("{}: it is sampled at {} frames per second, and the test runs at {}",
                                               path.string(), ep.frame_rate, frame_rate));
        }
        return ep;
    });
}

// The episodes read so far, and the error that stopped the reading, if one did. The paths of the episodes read are
// kept even after an error, so that every file opened can be hashed.
struct LoadedSet {
    std::vector<fs::path> paths{};
    std::vector<cf::Episode> episodes{};
    std::optional<Error> error{};
};

// Reads the episodes of the identifiers given, in their order, and stops at the first that cannot be read.
[[nodiscard]] inline auto load_episodes(const fs::path& dir, const std::span<const std::int32_t> ids) -> LoadedSet
{
    auto set = LoadedSet{};
    for (const auto id : ids) {
        // In place: the set grows until an episode cannot be read.
        const auto path = episode_path(dir, id);
        auto ep = load_episode(path, id);
        if (!ep) {
            set.error = ep.error();
            return set;
        }
        set.paths.push_back(path);
        set.episodes.push_back(std::move(*ep));
    }
    return set;
}

// The identifiers of the episodes read, in the form of the list.
[[nodiscard]] inline auto ids_read_text(const std::span<const cf::Episode> eps) -> std::string
{
    const auto ids = eps | std::views::transform([](const cf::Episode& e) { return e.header.episode_id; })
                     | std::ranges::to<std::vector>();
    return cf::episode_ids_text(ids);
}

[[nodiscard]] inline auto episodes_read_text(const std::span<const fs::path> paths) -> std::string
{
    return paths | std::views::transform([](const fs::path& p) { return fs::absolute(p).string() + "\n"; })
           | std::views::join | std::ranges::to<std::string>();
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

// ---------------------------------------------------------------------------------------------------------------------
// The list of straddling values
// ---------------------------------------------------------------------------------------------------------------------

struct StraddleEntry {
    std::int32_t episode;
    std::uint32_t index_lo;
    std::uint32_t index_hi;
    float objective_lo;
    float objective_hi;
};

inline constexpr std::string_view straddle_header = "episode,index_lo,index_hi,objective_lo,objective_hi";

// A list larger than this is refused before it is read. A list holds at most one entry per episode, and an entry
// takes about 40 bytes, so 1,340 entries take about 54 kB.
inline constexpr std::uintmax_t max_straddle_bytes = 1024u * 1024u;

// The exit code for a list that cannot be read or that names an episode that was not read. A list may hold any number
// of entries, one for each episode that it names; the program records the number.
inline constexpr int exit_straddle_unreadable = 9;

template <class T>
[[nodiscard]] auto parse_number(const std::string_view s) noexcept -> std::optional<T>
{
    auto x = T{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), x);
    return (ec == std::errc{} && end == s.data() + s.size()) ? std::optional{x} : std::nullopt;
}

[[nodiscard]] inline auto split_on(const std::string_view line, const char sep) -> std::vector<std::string_view>
{
    return line | std::views::split(sep)
           | std::views::transform([](auto r) { return std::string_view{r.begin(), r.end()}; })
           | std::ranges::to<std::vector>();
}

// An objective of the list must be a finite float written exactly, as the double that equals the float. A text that
// reads as a double that is not a float is refused.
[[nodiscard]] inline auto exact_float(const std::string_view s) -> std::optional<float>
{
    return parse_number<double>(s).and_then([](const double d) -> std::optional<float> {
        const auto f = static_cast<float>(d);
        if (!std::isfinite(d) || static_cast<double>(f) != d || is_failure(f)) {
            return std::nullopt;
        }
        return f;
    });
}

[[nodiscard]] inline auto check_entry(const StraddleEntry& e) -> Result<StraddleEntry>
{
    if (e.episode < 0) {
        return std::unexpected(std::format("episode {} is negative", e.episode));
    }
    if (e.index_hi != e.index_lo + 1 || e.index_hi > base_intervals * straddle_k) {
        return std::unexpected(std::format("the indices {} and {} are not neighbouring points of the grid at k {}",
                                           e.index_lo, e.index_hi, straddle_k));
    }
    return e;
}

[[nodiscard]] inline auto parse_straddle_line(const std::string_view line) -> Result<StraddleEntry>
{
    const auto f = split_on(line, ',');
    if (f.size() != 5) {
        return std::unexpected(std::format("the line '{}' does not have five fields", line));
    }
    const auto episode = parse_number<std::int32_t>(f[0]);
    const auto lo = parse_number<std::uint32_t>(f[1]);
    const auto hi = parse_number<std::uint32_t>(f[2]);
    const auto y_lo = exact_float(f[3]);
    const auto y_hi = exact_float(f[4]);
    if (!episode || !lo || !hi || !y_lo || !y_hi) {
        return std::unexpected(std::format("the line '{}' is not valid", line));
    }
    return check_entry(StraddleEntry{*episode, *lo, *hi, *y_lo, *y_hi});
}

// The lines of a text without their line ends, LF or CRLF, and without empty lines.
[[nodiscard]] inline auto text_lines(const std::string_view text) -> std::vector<std::string_view>
{
    return split_on(text, '\n') | std::views::transform([](const std::string_view l) {
               return (!l.empty() && l.back() == '\r') ? l.substr(0, l.size() - 1) : l;
           })
           | std::views::filter([](const std::string_view l) { return !l.empty(); }) | std::ranges::to<std::vector>();
}

// Parses the whole list: the header, then one line per episode, in increasing order of episode, each at most once.
[[nodiscard]] inline auto parse_straddle_text(const std::string_view text) -> Result<std::vector<StraddleEntry>>
{
    const auto lines = text_lines(text);
    if (lines.empty() || lines.front() != straddle_header) {
        return std::unexpected(std::format("the first line must be '{}'", straddle_header));
    }
    auto entries = std::vector<StraddleEntry>{};
    for (const auto line : lines | std::views::drop(1)) {
        // In place: the list grows line by line, and the first bad line ends it.
        const auto e = parse_straddle_line(line);
        if (!e) {
            return std::unexpected(e.error());
        }
        if (!entries.empty() && e->episode <= entries.back().episode) {
            return std::unexpected(std::format("episode {} is out of order or repeated", e->episode));
        }
        entries.push_back(*e);
    }
    return entries;
}

[[nodiscard]] inline auto read_straddle_file(const fs::path& path) -> Result<std::vector<StraddleEntry>>
{
    auto ec = std::error_code{};
    const auto size = fs::file_size(path, ec);
    if (ec) {
        return std::unexpected(std::format("{}: cannot read its size: {}", path.string(), ec.message()));
    }
    if (size > max_straddle_bytes) {
        return std::unexpected(std::format("{}: it is {} bytes, too large", path.string(), size));
    }
    auto in = std::ifstream(path, std::ios::binary);
    auto text = std::ostringstream{};
    text << in.rdbuf();
    if (!in) {
        return std::unexpected(std::format("{}: cannot read it", path.string()));
    }
    return parse_straddle_text(text.str()).transform_error([&](const Error& e) {
        return std::format("{}: {}", path.string(), e);
    });
}

// Why a list that was read is refused because it names an episode that was not read, or nothing if every entry names
// one. The parser cannot apply this rule, since it runs before the episodes are read.
[[nodiscard]] inline auto straddle_episode_refusal(const std::span<const StraddleEntry> entries,
                                                   const std::span<const cf::Episode> eps) -> std::optional<Error>
{
    const auto read = [&](const StraddleEntry& e) {
        return std::ranges::contains(eps, e.episode, [](const cf::Episode& ep) { return ep.header.episode_id; });
    };
    const auto outside = std::ranges::find_if_not(entries, read);
    if (outside == entries.end()) {
        return std::nullopt;
    }
    return std::format("it names episode {}, which is not one of the episodes read", outside->episode);
}

// ---------------------------------------------------------------------------------------------------------------------
// The output folder
// ---------------------------------------------------------------------------------------------------------------------

// The files a run writes. The run refuses to start if any of them exists, so each is written once.
inline constexpr std::string_view curve_changes_file = "second_curve_changes.csv";
inline constexpr std::string_view curve_summary_file = "second_curve_summary.csv";
inline constexpr std::string_view replays_file = "second_replays.csv";
inline constexpr std::string_view transversality_file = "second_transversality.csv";
inline constexpr std::string_view regime_changes_file = "second_regime_changes.csv";
inline constexpr std::string_view following_file = "second_following.csv";
inline constexpr std::string_view stays_file = "second_stays.csv";
inline constexpr std::string_view straddle_file = "second_straddle.csv";
inline constexpr std::string_view record_file = "second_record.txt";
inline constexpr std::string_view episodes_read_file = "episodes_read.txt";
inline constexpr std::string_view ids_read_file = cf::episode_ids_read_file;
inline constexpr std::array output_files{curve_changes_file,  curve_summary_file, replays_file, transversality_file,
                                         regime_changes_file, following_file,     stays_file,   straddle_file,
                                         record_file,         episodes_read_file, ids_read_file};

// Why an output folder is refused, or nothing if it is not: a folder that holds any output file is refused. The test
// for a file is passed in, so the self-test checks the refusal without writing anything.
[[nodiscard]] inline auto refusal_reason(const fs::path& dir, const std::function<bool(const fs::path&)>& exists)
    -> std::optional<Error>
{
    const auto found = std::ranges::find_if(output_files, [&](const std::string_view f) { return exists(dir / f); });
    if (found != output_files.end()) {
        return std::format("{} already exists, and the test runs once", (dir / *found).string());
    }
    return std::nullopt;
}

[[nodiscard]] inline auto prepare_out_dir(const fs::path& out_dir) -> Result<fs::path>
{
    auto ec = std::error_code{};
    const auto dir = fs::weakly_canonical(fs::absolute(out_dir, ec), ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be resolved: {}", out_dir.string(), ec.message()));
    }
    const auto exists = [](const fs::path& p) {
        auto e = std::error_code{};
        return fs::exists(p, e) || static_cast<bool>(e);
    };
    if (const auto reason = refusal_reason(dir, exists)) {
        return std::unexpected(*reason);
    }
    fs::create_directories(dir, ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be created: {}", dir.string(), ec.message()));
    }
    return dir;
}

// ---------------------------------------------------------------------------------------------------------------------
// The arguments
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::size_t default_threads = 8;
inline constexpr std::size_t max_threads = 64;

struct SelfTestArgs {};

// The request to print the scoring stride and stop.
struct StrideArgs {};

struct RunArgs {
    fs::path episodes_dir;
    fs::path episode_ids_file;
    fs::path straddle_file;
    fs::path out_dir;
    std::size_t threads{default_threads};
};

using Args = std::variant<SelfTestArgs, StrideArgs, RunArgs>;

inline constexpr std::string_view usage =
    "usage: second_test --episodes-dir <folder> --episode-ids <file> --straddle-file <file> --out-dir <folder> "
    "[--threads N]\n"
    "       second_test --self-test\n"
    "       second_test --scoring-stride";

struct FlagValues {
    std::optional<std::string_view> episodes{};
    std::optional<std::string_view> ids{};
    std::optional<std::string_view> straddle{};
    std::optional<std::string_view> out{};
    std::optional<std::string_view> threads{};
};

// The member of FlagValues that a flag fills, or none for an unknown flag.
using FlagSlot = std::optional<std::string_view> FlagValues::*;

[[nodiscard]] inline auto flag_slot(FlagValues& v, const std::string_view flag) noexcept
    -> std::optional<std::string_view>*
{
    constexpr auto flags = std::array<std::pair<std::string_view, FlagSlot>, 5>{
        {{"--episodes-dir", &FlagValues::episodes},
         {"--episode-ids", &FlagValues::ids},
         {"--straddle-file", &FlagValues::straddle},
         {"--out-dir", &FlagValues::out},
         {"--threads", &FlagValues::threads}}};
    const auto found = std::ranges::find(flags, flag, &std::pair<std::string_view, FlagSlot>::first);
    return (found == flags.end()) ? nullptr : &(v.*(found->second));
}

// The value after each flag. A flag given twice, an unknown flag, or a flag with no value makes the arguments invalid.
[[nodiscard]] inline auto collect_flags(const std::span<const std::string_view> args) -> std::optional<FlagValues>
{
    auto v = FlagValues{};
    if (args.size() % 2 != 0) {
        return std::nullopt;
    }
    for (std::size_t i = 0; i < args.size(); i += 2) {
        // In place: each flag fills its slot once.
        auto* const slot = flag_slot(v, args[i]);
        if (slot == nullptr || slot->has_value()) {
            return std::nullopt;
        }
        *slot = args[i + 1];
    }
    return v;
}

[[nodiscard]] inline auto parse_threads(const std::string_view s) -> std::optional<std::size_t>
{
    return parse_number<std::size_t>(s).and_then([](const std::size_t n) {
        return (n >= 1 && n <= max_threads) ? std::optional{n} : std::nullopt;
    });
}

[[nodiscard]] inline auto parse_args(const std::span<const std::string_view> args) -> Result<Args>
{
    if (args.size() == 1 && args[0] == "--self-test") {
        return Args{SelfTestArgs{}};
    }
    if (args.size() == 1 && args[0] == "--scoring-stride") {
        return Args{StrideArgs{}};
    }
    const auto flags = collect_flags(args);
    if (!flags || !flags->episodes || !flags->ids || !flags->straddle || !flags->out) {
        return std::unexpected(Error{usage});
    }
    const auto threads = flags->threads ? parse_threads(*flags->threads) : std::optional{default_threads};
    if (!threads) {
        return std::unexpected(std::format("the number of threads must be 1 to {}\n{}", max_threads, usage));
    }
    return Args{RunArgs{fs::path{*flags->episodes}, fs::path{*flags->ids}, fs::path{*flags->straddle},
                        fs::path{*flags->out}, *threads}};
}

} // namespace second_test
