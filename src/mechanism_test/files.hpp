// The files of the experiment: the episodes it reads, whose names it builds, and the output folder it writes into.
#pragma once

#include "scan.hpp"

#include "car_following/episode.hpp"
#include "car_following/episode_list.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace mechanism_test {

namespace cf = car_following;
namespace fs = std::filesystem;

using error = std::string;
template <class T>
using result = std::expected<T, error>;

// ---------------------------------------------------------------------------------------------------------------------
// The episodes
// ---------------------------------------------------------------------------------------------------------------------

// A file larger than this is refused before it is read. An episode holds a 32-byte header and 28 bytes per frame, so
// this allows about 600,000 frames, far more than any episode.
inline constexpr std::uintmax_t max_episode_bytes = 16u * 1024u * 1024u;

// The name of an episode, built from its identifier. The folder is never listed.
[[nodiscard]] inline auto episode_path(const fs::path& dir, const std::int32_t id) -> fs::path
{
    auto path = dir / std::format("episode_{:04d}.bin", id);
    path.make_preferred();
    return path;
}

// Checks what the reader does not: the size of the file before it is read, two frames at least, which the replay
// needs, and the identifier that the name carries.
[[nodiscard]] inline auto checked_size(const fs::path& path) -> result<fs::path>
{
    auto ec = std::error_code{};
    const auto size = fs::file_size(path, ec);
    if (ec) {
        return std::unexpected(std::format("cannot read its size: {}", ec.message()));
    }
    if (size > max_episode_bytes) {
        return std::unexpected(std::format("it is {} bytes, more than an episode can be", size));
    }
    return path;
}

[[nodiscard]] inline auto checked_episode(cf::Episode ep, const std::int32_t id) -> result<cf::Episode>
{
    if (ep.header.n_frames < 2) {
        return std::unexpected(std::format("it holds {} frames, and the replay needs two", ep.header.n_frames));
    }
    if (ep.header.episode_id != id) {
        return std::unexpected(std::format("its header gives the identifier {}", ep.header.episode_id));
    }
    if (ep.frame_rate != frame_rate) {
        return std::unexpected(std::format("it is sampled at {} frames per second, and the experiment runs at {}",
                                           ep.frame_rate, frame_rate));
    }
    return ep;
}

[[nodiscard]] inline auto load_episode(const fs::path& path, const std::int32_t id) -> result<cf::Episode>
{
    return checked_size(path)
        .and_then([](const fs::path& p) { return cf::read_episode(p); })
        .and_then([id](cf::Episode ep) { return checked_episode(std::move(ep), id); })
        .transform_error([&](const error& e) { return std::format("{}: {}", path.string(), e); });
}

// The episodes read so far, and the error that stopped the reading, if one did. The paths of the episodes read are
// kept even after an error, so that every file opened can be hashed.
struct loaded_set {
    std::vector<fs::path> paths;
    std::vector<cf::Episode> episodes;
    std::optional<error> failure;
};

// Reads the episodes of the identifiers given, in their order, and stops at the first that cannot be read.
[[nodiscard]] inline auto load_episodes(const fs::path& dir, const std::span<const std::int32_t> ids) -> loaded_set
{
    return std::ranges::fold_left(ids, loaded_set{}, [&](loaded_set set, const std::int32_t id) {
        if (set.failure) {
            return set;
        }
        const auto path = episode_path(dir, id);
        auto ep = load_episode(path, id);
        if (!ep) {
            set.failure = ep.error();
            return set;
        }
        set.paths.push_back(path);
        set.episodes.push_back(std::move(*ep));
        return set;
    });
}

// The identifiers of the episodes read, in the form of the list.
[[nodiscard]] inline auto ids_read_text(const std::span<const cf::Episode> eps) -> std::string
{
    const auto ids = eps | std::views::transform([](const cf::Episode& e) { return e.header.episode_id; })
                     | std::ranges::to<std::vector>();
    return cf::episode_ids_text(ids);
}

// The list of the episode files read, one absolute path per line.
[[nodiscard]] inline auto episodes_read_text(const std::span<const fs::path> paths) -> std::string
{
    return paths | std::views::transform([](const fs::path& p) { return fs::absolute(p).string() + "\n"; })
           | std::views::join | std::ranges::to<std::string>();
}

// ---------------------------------------------------------------------------------------------------------------------
// The output folder
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::string_view jumps_file = "mechanism_jumps.csv";
inline constexpr std::string_view summary_file = "mechanism_summary.csv";
inline constexpr std::string_view record_file = "mechanism_record.txt";
inline constexpr std::string_view episodes_read_file = "episodes_read.txt";
inline constexpr std::string_view ids_read_file = cf::episode_ids_read_file;
inline constexpr std::array output_files{jumps_file, summary_file, record_file, episodes_read_file, ids_read_file};

// Why an output folder is refused, or nothing if it is not: a folder that holds any output file is refused, since the
// experiment runs once. The test for a file is passed in, so that the self-test can check the refusal without writing.
template <std::predicate<const fs::path&> Exists>
[[nodiscard]] auto refusal_reason(const fs::path& dir, const Exists& exists) -> std::optional<error>
{
    const auto found = std::ranges::find_if(output_files, [&](const std::string_view f) { return exists(dir / f); });
    if (found == output_files.end()) {
        return std::nullopt;
    }
    return std::format("{} already exists, and the experiment runs once", (dir / *found).string());
}

// Whether a file exists, counting a file that cannot be tested as existing.
[[nodiscard]] inline auto exists_or_unknown(const fs::path& p) -> bool
{
    auto ec = std::error_code{};
    return fs::exists(p, ec) || static_cast<bool>(ec);
}

// Resolves the output folder, refuses it if refusal_reason says so, and creates it if it is missing.
[[nodiscard]] inline auto prepare_out_dir(const fs::path& out_dir) -> result<fs::path>
{
    auto ec = std::error_code{};
    const auto dir = fs::weakly_canonical(fs::absolute(out_dir, ec), ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be resolved: {}", out_dir.string(), ec.message()));
    }
    if (const auto reason = refusal_reason(dir, exists_or_unknown)) {
        return std::unexpected(*reason);
    }
    fs::create_directories(dir, ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be created: {}", dir.string(), ec.message()));
    }
    return dir;
}

// Writes text through write, which receives a function that appends a piece, and reports whether the file was written.
template <class Writer>
[[nodiscard]] auto write_file(const fs::path& path, const Writer& write) -> std::expected<void, error>
{
    auto out = std::ofstream(path, std::ios::binary);
    write([&](const std::string_view s) { out.write(s.data(), static_cast<std::streamsize>(s.size())); });
    out.close();
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path.string()));
    }
    return {};
}

[[nodiscard]] inline auto write_text(const fs::path& path, const std::string_view text) -> std::expected<void, error>
{
    return write_file(path, [text](const auto& sink) { sink(text); });
}

} // namespace mechanism_test
