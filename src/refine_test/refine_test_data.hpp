// The episodes the refinement test reads, the output folder it writes into, and its arguments.
#pragma once

#include "refine_test_core.hpp"

#include "car_following/episode_list.hpp"
#include "car_following/observed_accel.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace refine {

using cf::EpisodeHeader;
using cf::FrameData;

// ---------------------------------------------------------------------------------------------------------------------
// The episodes
// ---------------------------------------------------------------------------------------------------------------------

// A file larger than this is refused before it is read. An episode holds a 32-byte header and 28 bytes per frame, so
// this allows about 600,000 frames, far more than any episode.
inline constexpr std::uintmax_t max_episode_bytes = 16u * 1024u * 1024u;

static_assert(std::is_trivially_copyable_v<EpisodeHeader> && std::is_trivially_copyable_v<FrameData>);

// The name of an episode is built from its identifier. The folder is never listed.
[[nodiscard]] inline auto episode_path(const fs::path& dir, const std::int32_t id) -> fs::path
{
    auto path = dir / std::format("episode_{:04d}.bin", id);
    path.make_preferred();
    return path;
}

// Parses an episode file's bytes of either version: the header, the extension of version 2, then the frames. The count
// of frames is checked against the bytes actually present, and the episode needs two frames, which the replay and the
// initial acceleration read.
[[nodiscard]] inline auto parse_episode(const std::span<const std::byte> bytes) -> Result<Episode>
{
    constexpr auto header_size = sizeof(EpisodeHeader);
    if (bytes.size() < header_size) {
        return std::unexpected(Error{"the file is shorter than an episode header"});
    }
    auto header_only = Episode{};
    std::memcpy(&header_only.header, bytes.data(), header_size);
    return cf::complete_header(std::move(header_only), bytes).and_then([&](Episode ep) -> Result<Episode> {
        constexpr auto frame_size = sizeof(FrameData);
        const auto offset = cf::frames_offset(ep);
        const auto body = bytes.size() - offset;
        const auto n = ep.header.n_frames;
        if (n < 2 || body % frame_size != 0 || body / frame_size != static_cast<std::size_t>(n)) {
            return std::unexpected(
                std::format("the header gives {} frames, but the file holds {} bytes after the header", n, body));
        }
        ep.frames.resize(static_cast<std::size_t>(n));
        std::memcpy(ep.frames.data(), bytes.data() + offset, body);
        return ep;
    });
}

[[nodiscard]] inline auto read_file_bytes(const fs::path& path) -> Result<std::vector<std::byte>>
{
    auto ec = std::error_code{};
    const auto size = fs::file_size(path, ec);
    if (ec) {
        return std::unexpected(std::format("cannot read its size: {}", ec.message()));
    }
    if (size > max_episode_bytes) {
        return std::unexpected(std::format("it is {} bytes, more than an episode can be", size));
    }
    auto bytes = std::vector<std::byte>(static_cast<std::size_t>(size));
    auto in = std::ifstream(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes.size())) {
        return std::unexpected(Error{"cannot read all of its bytes"});
    }
    return bytes;
}

// Checks that an episode's header carries the identifier its name carries, that it is sampled at a rate a run takes,
// and that it has the frames its memory's start reads, four at 30 frames per second.
[[nodiscard]] inline auto check_identifier(Episode ep, const std::int32_t id) -> Result<Episode>
{
    if (ep.header.episode_id != id) {
        return std::unexpected(std::format("its header gives the identifier {}", ep.header.episode_id));
    }
    if (!std::ranges::contains(run_rates, ep.frame_rate)) {
        return std::unexpected(
            std::format("it is sampled at {} frames per second, and a run takes 10 or 30", ep.frame_rate));
    }
    if (ep.frames.size() < cf::initial_accel_frames(ep.frame_rate)) {
        return std::unexpected(std::format("it has {} frames, and the memory's start at {} frames per second reads {}",
                                           ep.frames.size(), ep.frame_rate, cf::initial_accel_frames(ep.frame_rate)));
    }
    return ep;
}

// The one frame rate of the episodes of a run, or why they have none.
[[nodiscard]] inline auto common_rate(const std::span<const Episode> eps) -> Result<std::int32_t>
{
    if (eps.empty()) {
        return std::unexpected(Error{"the list names no episode"});
    }
    const auto rate = eps.front().frame_rate;
    const auto other = std::ranges::find_if(eps, [rate](const Episode& e) { return e.frame_rate != rate; });
    if (other != eps.end()) {
        return std::unexpected(std::format("episode {} is sampled at {} frames per second and episode {} at {}, and "
                                           "a run's episodes share one rate",
                                           eps.front().header.episode_id, rate, other->header.episode_id,
                                           other->frame_rate));
    }
    return rate;
}

[[nodiscard]] inline auto load_episode(const fs::path& path, const std::int32_t id) -> Result<Episode>
{
    return read_file_bytes(path)
        .and_then([](const std::vector<std::byte>& b) { return parse_episode(b); })
        .and_then([id](Episode ep) { return check_identifier(std::move(ep), id); })
        .transform_error([&](const Error& e) { return std::format("{}: {}", path.string(), e); });
}

// The episodes read so far, and the error that stopped the reading, if one did. The paths of the episodes read are
// kept even after an error, so that a run script can hash every file opened.
struct LoadedSet {
    std::vector<fs::path> paths;
    std::vector<Episode> episodes;
    std::optional<Error> error;
};

// The set with one more episode read, or with the error that stopped the reading.
[[nodiscard]] inline auto add_episode(LoadedSet set, const fs::path& dir, const std::int32_t id) -> LoadedSet
{
    const auto path = episode_path(dir, id);
    auto ep = load_episode(path, id);
    if (!ep) {
        set.error = ep.error();
        return set;
    }
    set.paths.push_back(path);
    set.episodes.push_back(std::move(*ep));
    return set;
}

// Reads the episodes of the identifiers given, in their order, and stops at the first that cannot be read.
[[nodiscard]] inline auto load_episodes(const fs::path& dir, const std::span<const std::int32_t> ids) -> LoadedSet
{
    return std::ranges::fold_left(ids, LoadedSet{}, [&](LoadedSet set, const std::int32_t id) {
        return set.error ? std::move(set) : add_episode(std::move(set), dir, id);
    });
}

[[nodiscard]] inline auto episodes_read_text(const std::span<const fs::path> paths) -> std::string
{
    return paths | std::views::transform([](const fs::path& p) { return fs::absolute(p).string() + "\n"; })
           | std::views::join | std::ranges::to<std::string>();
}

// ---------------------------------------------------------------------------------------------------------------------
// The output folder
// ---------------------------------------------------------------------------------------------------------------------

// The files the run writes. The run refuses to start if any of them exists, so each is written once.
// The controls' two tables have names of their own, so that no two files of a run share a name.
inline constexpr std::string_view changes_file = "refine_changes.csv";
inline constexpr std::string_view summary_file = "refine_summary.csv";
inline constexpr std::string_view control_changes_file = "refine_control_changes.csv";
inline constexpr std::string_view control_summary_file = "refine_control_summary.csv";
inline constexpr std::string_view record_file = "refine_record.txt";
inline constexpr std::string_view episodes_read_file = "episodes_read.txt";
inline constexpr std::string_view ids_read_file = cf::episode_ids_read_file;
inline constexpr std::array output_files{changes_file,  summary_file,       control_changes_file, control_summary_file,
                                         record_file,   episodes_read_file, ids_read_file};

[[nodiscard]] inline auto lowercase(std::string s) -> std::string
{
    std::ranges::transform(s, s.begin(), [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// Whether dir is the folder given or lies inside it, comparing the paths' text without regard to case, as the file
// system does on Windows.
[[nodiscard]] inline auto lies_within(const fs::path& dir, const fs::path& folder) -> bool
{
    const auto text = [](const fs::path& p) {
        auto s = lowercase(p.lexically_normal().generic_string());
        return s.ends_with('/') ? s : s + "/";
    };
    return text(dir).starts_with(text(folder));
}

// Why an output folder is refused, or nothing if it is not. A folder inside the episodes folder is refused, so that
// the inputs are never written over, and so is a folder that holds any output file. The test for a file is passed in,
// so the self-test can check the refusals without writing anything.
[[nodiscard]] inline auto refusal_reason(const fs::path& dir, const fs::path& episodes_dir,
                                         const std::function<bool(const fs::path&)>& exists) -> std::optional<Error>
{
    if (lies_within(dir, episodes_dir)) {
        return std::format("{} lies inside the episodes folder", dir.string());
    }
    const auto found = std::ranges::find_if(output_files, [&](const std::string_view f) { return exists(dir / f); });
    if (found != output_files.end()) {
        return std::format("{} already exists, and the test runs once", (dir / *found).string());
    }
    return std::nullopt;
}

// A folder resolved to its absolute form, with links and dots resolved as far as the folder exists.
[[nodiscard]] inline auto resolve_folder(const fs::path& given) -> Result<fs::path>
{
    auto ec = std::error_code{};
    const auto dir = fs::weakly_canonical(fs::absolute(given, ec), ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be resolved: {}", given.string(), ec.message()));
    }
    return dir;
}

[[nodiscard]] inline auto create_folder(const fs::path& dir) -> Result<fs::path>
{
    auto ec = std::error_code{};
    fs::create_directories(dir, ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be created: {}", dir.string(), ec.message()));
    }
    return dir;
}

// Resolves the output folder, refuses it if refusal_reason says so, and creates it if it is missing.
[[nodiscard]] inline auto prepare_out_dir(const fs::path& out_dir, const fs::path& episodes_dir) -> Result<fs::path>
{
    const auto exists = [](const fs::path& p) {
        auto e = std::error_code{};
        return fs::exists(p, e) || static_cast<bool>(e);
    };
    const auto refuse = [&](const fs::path& dir, const fs::path& episodes) -> Result<fs::path> {
        if (const auto reason = refusal_reason(dir, episodes, exists)) {
            return std::unexpected(*reason);
        }
        return dir;
    };
    return resolve_folder(episodes_dir).and_then([&](const fs::path& episodes) {
        return resolve_folder(out_dir)
            .and_then([&](const fs::path& dir) { return refuse(dir, episodes); })
            .and_then(create_folder);
    });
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
// The arguments
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::size_t default_threads = 8;
inline constexpr std::size_t max_threads = 64;

struct SelfTestArgs {};

// The request to print the scoring stride of a run at a frame rate, 10 unless --rate gives another, and stop.
struct StrideArgs {
    std::int32_t rate{scoring_rate};
};

// The design a run computes: the refinement test, or the refinement test with a second score.
enum class DesignChoice : std::uint8_t { refinement, second_score };

inline constexpr std::array design_names{std::pair{DesignChoice::refinement, refinement_design::name},
                                         std::pair{DesignChoice::second_score, second_score_design::name}};

struct RunArgs {
    fs::path episodes_dir;
    fs::path episode_ids_file;
    fs::path out_dir;
    std::size_t threads{default_threads};
    DesignChoice design{DesignChoice::refinement};
    StepList steps{StepList::from_one};
};

using Args = std::variant<SelfTestArgs, StrideArgs, RunArgs>;

inline constexpr std::string_view usage =
    "usage: refine_test --episodes-dir <folder> --episode-ids <file> --out-dir <folder> [--threads N]\n"
    "                   [--design refinement|second-score] [--steps 1-16|3-48]\n"
    "       refine_test --self-test\n"
    "       refine_test --scoring-stride [--rate 10|30]";

// A count from 1 to max_threads, written in full.
[[nodiscard]] inline auto parse_threads(const std::string_view s) -> std::optional<std::size_t>
{
    auto n = std::size_t{0};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size() || n < 1 || n > max_threads) {
        return std::nullopt;
    }
    return n;
}

// The design named, written in full.
[[nodiscard]] inline auto parse_design(const std::string_view s) -> std::optional<DesignChoice>
{
    const auto found = std::ranges::find(design_names, s, [](const auto& d) { return d.second; });
    return (found == design_names.end()) ? std::nullopt : std::optional{found->first};
}

// The list of step counts named, 1-16 or 3-48.
[[nodiscard]] inline auto parse_steps(const std::string_view s) -> std::optional<StepList>
{
    for (const auto l : {StepList::from_one, StepList::from_three}) {
        if (s == step_list_name(l)) {
            return l;
        }
    }
    return std::nullopt;
}

// The value given after a flag, or nothing if the flag is absent. A flag given twice, or a flag with no value after
// it, makes the arguments invalid.
struct FlagValues {
    std::optional<std::string_view> episodes;
    std::optional<std::string_view> ids;
    std::optional<std::string_view> out;
    std::optional<std::string_view> threads;
    std::optional<std::string_view> design;
    std::optional<std::string_view> steps;
};

[[nodiscard]] inline auto slot_of(FlagValues& v, const std::string_view flag) noexcept
    -> std::optional<std::string_view>*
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
    if (flag == "--design") {
        return &v.design;
    }
    if (flag == "--steps") {
        return &v.steps;
    }
    return nullptr;
}

[[nodiscard]] inline auto collect_flags(const std::span<const std::string_view> args) -> std::optional<FlagValues>
{
    if (args.size() % 2 != 0) {
        return std::nullopt;
    }
    auto v = FlagValues{};
    for (const auto pair : args | std::views::chunk(2)) {
        // In place: each flag fills its own slot of the values being collected.
        auto* const slot = slot_of(v, pair[0]);
        if (slot == nullptr || slot->has_value()) {
            return std::nullopt;
        }
        *slot = pair[1];
    }
    return v;
}

[[nodiscard]] inline auto parse_args(const std::span<const std::string_view> args) -> Result<Args>
{
    if (args.size() == 1 && args[0] == "--self-test") {
        return Args{SelfTestArgs{}};
    }
    if (args.size() == 1 && args[0] == "--scoring-stride") {
        return Args{StrideArgs{}};
    }
    if (args.size() == 3 && args[0] == "--scoring-stride" && args[1] == "--rate") {
        const auto rate = std::ranges::find_if(run_rates, [&](const std::int32_t r) {
            return args[2] == std::to_string(r);
        });
        if (rate == run_rates.end()) {
            return std::unexpected(std::format("the rate must be 10 or 30\n{}", usage));
        }
        return Args{StrideArgs{*rate}};
    }
    const auto flags = collect_flags(args);
    if (!flags || !flags->episodes || !flags->ids || !flags->out) {
        return std::unexpected(Error{usage});
    }
    const auto threads = flags->threads ? parse_threads(*flags->threads) : std::optional{default_threads};
    if (!threads) {
        return std::unexpected(std::format("the number of threads must be 1 to {}\n{}", max_threads, usage));
    }
    const auto design = flags->design ? parse_design(*flags->design) : std::optional{DesignChoice::refinement};
    if (!design) {
        return std::unexpected(std::format("the design must be refinement or second-score\n{}", usage));
    }
    const auto steps = flags->steps ? parse_steps(*flags->steps) : std::optional{StepList::from_one};
    if (!steps) {
        return std::unexpected(std::format("the step counts must be 1-16 or 3-48\n{}", usage));
    }
    return Args{RunArgs{fs::path{*flags->episodes}, fs::path{*flags->ids}, fs::path{*flags->out}, *threads, *design,
                        *steps}};
}

} // namespace refine
