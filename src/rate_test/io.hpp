// The files the program reads besides the vectors, and the output folder it writes into.
//
// The recorded episodes are read by the names built from the identifiers of a list that the run is given, one
// identifier per line; the folder is never listed. The rings of the fourth part are built from the headers of the
// episodes, and the groups of the fifth part are read from a file with the header group,episode. An output folder
// that already holds any file the run would write is refused, since each run is made once.
#pragma once

#include "core.hpp"
#include "part4.hpp"
#include "part5.hpp"
#include "vectors.hpp"

#include "car_following/episode.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <generator>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace rate_test {

[[nodiscard]] inline auto read_text(const fs::path& path) -> result<std::string>
{
    auto in = std::ifstream(path, std::ios::binary);
    if (!in) {
        return std::unexpected(std::format("cannot open {}", path.string()));
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>{});
}

// The lines of a text after its first, without their line ends, skipping empty lines.
[[nodiscard]] inline auto data_lines(const std::string& text, const bool has_header) -> std::vector<std::string>
{
    auto out = text | std::views::split('\n') | std::views::transform([](const auto r) {
                   auto s = std::string{r.begin(), r.end()};
                   if (s.ends_with('\r')) {
                       s.pop_back();
                   }
                   return s;
               })
               | std::views::filter([](const std::string& s) { return !s.empty(); }) | std::ranges::to<std::vector>();
    if (has_header && !out.empty()) {
        out.erase(out.begin());
    }
    return out;
}

[[nodiscard]] inline auto episode_path(const fs::path& dir, const std::int32_t id) -> fs::path
{
    auto path = dir / std::format("episode_{:04d}.bin", id);
    path.make_preferred();
    return path;
}

[[nodiscard]] inline auto read_ids(const std::vector<std::string>& lines) -> result<std::vector<std::int32_t>>
{
    auto ids = std::vector<std::int32_t>{};
    for (const auto& line : lines) {
        const auto first = detail::split_commas(line).front();
        const auto id = detail::parse_number<std::int32_t>(first);
        if (!id) {
            return std::unexpected(std::format("an identifier that does not parse: {}", line));
        }
        ids.push_back(*id);
    }
    return ids;
}

// The episodes named by identifier, each checked to hold two frames, the identifier its name carries and the test's
// frame rate.
[[nodiscard]] inline auto read_episodes(const fs::path& dir, const std::span<const std::int32_t> ids)
    -> result<std::vector<cf::Episode>>
{
    auto out = std::vector<cf::Episode>{};
    for (const auto id : ids) {
        auto ep = cf::read_episode(episode_path(dir, id));
        if (!ep) {
            return std::unexpected(ep.error());
        }
        if (ep->header.n_frames < 2 || ep->header.episode_id != id) {
            return std::unexpected(std::format("episode {} has {} frames and the identifier {}", id,
                                               ep->header.n_frames, ep->header.episode_id));
        }
        if (ep->frame_rate != frames_per_second) {
            return std::unexpected(std::format("episode {} is sampled at {} frames per second, and the test runs at {}",
                                               id, ep->frame_rate, frames_per_second));
        }
        out.push_back(std::move(*ep));
    }
    return out;
}

namespace detail {

// The cars of one run: each car's leader where the car has an episode of its own, and each car's length.
struct run_cars {
    std::map<std::int32_t, std::int32_t> leader_of;
    std::map<std::int32_t, float> length_of;
};

[[nodiscard]] inline auto cars_by_run(const std::span<const cf::Episode> eps) -> result<std::map<std::int32_t, run_cars>>
{
    auto out = std::map<std::int32_t, run_cars>{};
    for (const auto& ep : eps) {
        const auto& h = ep.header;
        auto& run = out[h.lane];
        const auto [it, fresh] = run.leader_of.emplace(h.follower_id, h.leader_id);
        if (!fresh && it->second != h.leader_id) {
            return std::unexpected(std::format("car {} of run {} has two leaders, {} and {}", h.follower_id, h.lane,
                                               it->second, h.leader_id));
        }
        run.length_of.emplace(h.follower_id, h.L_follower);
        run.length_of.emplace(h.leader_id, h.L_leader);
    }
    return out;
}

// The ring of one run in order from its cars: a car without an episode of its own follows the only car that no
// episode names as a leader.
[[nodiscard]] inline auto ring_of(const std::int32_t run, run_cars cars) -> result<ring_spec>
{
    auto unled = std::vector<std::int32_t>{};
    auto unknown = std::vector<std::int32_t>{};
    for (const auto& [car, length] : cars.length_of) {
        if (!std::ranges::contains(cars.leader_of | std::views::values, car)) {
            unled.push_back(car);
        }
        if (!cars.leader_of.contains(car)) {
            unknown.push_back(car);
        }
    }
    if (unknown.size() > 1 || unled.size() != unknown.size()) {
        return std::unexpected(std::format("the order of the cars of run {} cannot be completed", run));
    }
    if (unknown.size() == 1) {
        cars.leader_of.emplace(unknown[0], unled[0]);
    }
    auto order = std::vector<std::int32_t>{cars.length_of.begin()->first};
    while (order.size() < cars.length_of.size()) {
        const auto next = cars.leader_of.at(order.back());
        if (std::ranges::contains(order, next)) {
            return std::unexpected(std::format("the cars of run {} close a ring before all are in it", run));
        }
        order.push_back(next);
    }
    if (cars.leader_of.at(order.back()) != order.front()) {
        return std::unexpected(std::format("the cars of run {} do not close a ring", run));
    }
    return ring_spec{std::to_string(run),
                     order | std::views::transform([&](const std::int32_t c) { return cars.length_of.at(c); })
                         | std::ranges::to<std::vector>()};
}

} // namespace detail

// The rings, one per run in the order of the runs' numbers, each with its cars' lengths by position, 0 first; the car
// at position i follows the car at position i + 1, and the last follows the first. The run, the cars and their lengths
// come from the headers of the episodes.
[[nodiscard]] inline auto rings_from_headers(const std::span<const cf::Episode> eps) -> result<std::vector<ring_spec>>
{
    return detail::cars_by_run(eps).and_then([](const std::map<std::int32_t, detail::run_cars>& runs)
                                                 -> result<std::vector<ring_spec>> {
        auto out = std::vector<ring_spec>{};
        for (const auto& [run, cars] : runs) {
            auto ring = detail::ring_of(run, cars);
            if (!ring) {
                return std::unexpected(ring.error());
            }
            out.push_back(std::move(*ring));
        }
        return out;
    });
}

// The groups of the fifth part, from a file with the header group,episode and one row per run: each group's name and
// the places of its runs in the list of identifiers.
[[nodiscard]] inline auto parse_groups(const std::string& text, const std::span<const std::int32_t> ids)
    -> result<std::vector<run_group>>
{
    auto by_name = std::map<std::string, std::vector<std::size_t>>{};
    for (const auto& line : data_lines(text, true)) {
        const auto cells = detail::split_commas(line);
        const auto id = cells.size() == 2 ? detail::parse_number<std::int32_t>(cells[1]) : std::nullopt;
        const auto place = id ? std::ranges::find(ids, *id) : ids.end();
        if (!id || cells[0].empty() || place == ids.end()) {
            return std::unexpected(std::format("a row of the groups that does not parse or names an unlisted episode: {}",
                                               line));
        }
        by_name[std::string{cells[0]}].push_back(static_cast<std::size_t>(place - ids.begin()));
    }
    auto out = std::vector<run_group>{};
    for (const auto& [name, runs] : by_name) {
        if (runs.size() < 2) {
            return std::unexpected(std::format("group {} has fewer than two runs", name));
        }
        out.push_back({name, runs});
    }
    return out;
}

// Why an output folder is refused, or nothing: any of the files exists, or cannot be tested.
[[nodiscard]] inline auto prepare_out_dir(const fs::path& out_dir, const std::span<const std::string_view> files)
    -> result<fs::path>
{
    auto ec = std::error_code{};
    const auto absolute = fs::absolute(out_dir, ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be made absolute: {}", out_dir.string(), ec.message()));
    }
    const auto dir = fs::weakly_canonical(absolute, ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be resolved: {}", out_dir.string(), ec.message()));
    }
    for (const auto f : files) {
        if (fs::exists(dir / f, ec) || ec) {
            return std::unexpected(std::format("{} already exists, and each run is made once", (dir / f).string()));
        }
    }
    fs::create_directories(dir, ec);
    if (ec) {
        return std::unexpected(std::format("{} cannot be created: {}", dir.string(), ec.message()));
    }
    return dir;
}

// Writes the pieces a lazy sequence yields, and reports whether the file was written.
[[nodiscard]] inline auto write_pieces(const fs::path& path, std::generator<std::string> pieces) -> result<void>
{
    auto out = std::ofstream(path, std::ios::binary);
    for (const auto& piece : pieces) {
        out.write(piece.data(), static_cast<std::streamsize>(piece.size()));
    }
    out.close();
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path.string()));
    }
    return {};
}

} // namespace rate_test
