// The points of the check: the episode files that give the states, the parameters drawn from each model's box, the
// coordinates moved through each point, and the segment along each coordinate.
#pragma once

#include "switch_check_models.hpp"
#include "switch_check_scan.hpp"

#include "car_following/episode.hpp"
#include "car_following/episode_list.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/position.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <meta>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <system_error>
#include <vector>

namespace switch_check {

// The number of points drawn for each model.
inline constexpr std::size_t points_per_model = 20000;

// The seed of the generator of each model's points. A model's seed is this plus its place in the list of models, so
// that each model's points are fixed and differ from the others'.
inline constexpr std::uint64_t base_seed = 20261118;

// The ranges of the state coordinates. A segment is a tenth of a range, centred on the point.
// The gap: 0 to 80 m, so a segment is 8 m long.
inline constexpr double gap_range = 80.0;
// The follower's speed: 0 to 20 m/s, since the speeds on Interstate 80 stay below 19 m/s. A segment is 2 m/s long.
inline constexpr double speed_range = 20.0;
// The leader's speed, as the follower's.
inline constexpr double leader_speed_range = 20.0;
// The leader's acceleration: -4 to 4 m/s^2, so a segment is 0.8 m/s^2 long.
inline constexpr double leader_accel_range = 8.0;
// The stored acceleration: drawn uniformly from -9 to 5 m/s^2, which covers zero and the floor of 9 m/s^2 of SUMO's
// formulation. A segment is 1.4 m/s^2 long.
inline constexpr double stored_accel_lower = -9.0;
inline constexpr double stored_accel_upper = 5.0;
inline constexpr double stored_accel_range = stored_accel_upper - stored_accel_lower;

// A crossing at a speed difference smaller than this, in m/s, is also counted apart. Chaudhari's formulation joins
// two branches at the gap cc0 over a width of about 0.05 dv^2 m, which is below four units in the last place of a gap
// of a few metres when |dv| is below about 0.005 m/s.
inline constexpr double small_speed_difference = 0.01;

// The state of one observed frame, as the replay forms it.
struct FrameState {
    float gap;
    float speed;
    float v_leader;
    float a_leader;
    Origin origin;
};

[[nodiscard]] inline auto episode_path(const std::filesystem::path& dir, const int id) -> std::filesystem::path
{
    return dir / std::format("episode_{:04d}.bin", id);
}

[[nodiscard]] inline auto frames_are_finite(const cf::Episode& ep) noexcept -> bool
{
    return std::isfinite(ep.header.L_leader) && std::ranges::all_of(ep.frames, [](const cf::FrameData& f) {
               return std::isfinite(f.x_leader) && std::isfinite(f.v_leader) && std::isfinite(f.x_follower)
                   && std::isfinite(f.v_follower);
           });
}

// The frames of an episode whose header is read, from a file of the given size, checked against the bytes it holds,
// with two frames required, at the check's frame rate.
[[nodiscard]] inline auto read_frames(cf::Episode ep, std::ifstream& in, const std::uintmax_t size,
                                      const std::filesystem::path& path) -> std::expected<cf::Episode, std::string>
{
    const auto n = ep.header.n_frames;
    const auto expected_size =
        cf::frames_offset(ep) + static_cast<std::uintmax_t>(std::max(n, 0)) * sizeof(cf::FrameData);
    if (n < 2 || expected_size != size) {
        return std::unexpected(std::format("{} holds {} bytes, which does not match {} frames", path.string(), size, n));
    }
    if (ep.frame_rate != frame_rate) {
        return std::unexpected(std::format("{} is sampled at {} frames per second, and the check runs at {}",
                                           path.string(), ep.frame_rate, frame_rate));
    }
    ep.frames.resize(static_cast<std::size_t>(n));
    if (!in.read(reinterpret_cast<char*>(ep.frames.data()),
                 static_cast<std::streamsize>(ep.frames.size() * sizeof(cf::FrameData)))) {
        return std::unexpected(std::format("cannot read the frames of {}", path.string()));
    }
    return ep;
}

// Reads one episode file of either version, checking the frame count in the header against the bytes the file holds
// before reading the frames, and requiring two frames, the check's frame rate and finite values.
[[nodiscard]] inline auto read_episode(const std::filesystem::path& path) -> std::expected<cf::Episode, std::string>
{
    auto ec = std::error_code{};
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::unexpected(std::format("cannot read the size of {}: {}", path.string(), ec.message()));
    }
    auto in = std::ifstream(path, std::ios::binary);
    auto header_only = cf::Episode{};
    if (!in || size < sizeof(cf::EpisodeHeader)
        || !in.read(reinterpret_cast<char*>(&header_only.header), sizeof(cf::EpisodeHeader))) {
        return std::unexpected(std::format("cannot read the header of {}", path.string()));
    }
    return cf::complete_header(std::move(header_only), in)
        .transform_error([&](const std::string& why) { return std::format("{}: {}", path.string(), why); })
        .and_then([&](cf::Episode e) { return read_frames(std::move(e), in, size, path); })
        .and_then([&](cf::Episode e) -> std::expected<cf::Episode, std::string> {
            if (!frames_are_finite(e)) {
                return std::unexpected(std::format("{} holds a value that is not a finite number", path.string()));
            }
            return e;
        });
}

// The states of the frames at which the replay calls the kernel, k = 0 to n - 2: the gap to the observed follower and
// the leader's observed acceleration.
[[nodiscard]] inline auto frame_states(const cf::Episode& ep) -> std::vector<FrameState>
{
    return std::views::iota(std::size_t{0}, ep.frames.size() - 1) | std::views::transform([&ep](const std::size_t k) {
               const auto& f = ep.frames[k];
               return FrameState{cf::gap_between(cf::to_position(f.x_leader), cf::to_position(f.x_follower),
                                                 ep.header.L_leader),
                                 f.v_follower, f.v_leader,
                                 cf::observed_leader_accel(ep, k), Origin{ep.header.episode_id, static_cast<int>(k)}};
           })
           | std::ranges::to<std::vector>();
}

struct EpisodeSet {
    std::vector<std::filesystem::path> paths;
    std::vector<cf::episode_id> ids;
    std::vector<FrameState> frames;
};

// The set with one more episode read. The header must carry the identifier that the name carries.
[[nodiscard]] inline auto add_episode(EpisodeSet set, const std::filesystem::path& dir, const cf::episode_id id)
    -> std::expected<EpisodeSet, std::string>
{
    const auto path = episode_path(dir, id);
    return read_episode(path).and_then([&](const cf::Episode& ep) -> std::expected<EpisodeSet, std::string> {
        if (ep.header.episode_id != id) {
            return std::unexpected(
                std::format("{}: its header gives the identifier {}", path.string(), ep.header.episode_id));
        }
        const auto states = frame_states(ep);
        set.paths.push_back(path);
        set.ids.push_back(id);
        set.frames.append_range(states);
        return std::move(set);
    });
}

// Reads the episodes of the identifiers given by constructing their names. The folder is never listed. The first file
// that cannot be read stops the reading.
[[nodiscard]] inline auto load_episodes(const std::filesystem::path& dir, const std::span<const cf::episode_id> ids)
    -> std::expected<EpisodeSet, std::string>
{
    auto set = EpisodeSet{};
    for (const auto id : ids) {
        // In place: the set grows episode by episode until one cannot be read.
        auto grown = add_episode(std::move(set), dir, id);
        if (!grown) {
            return std::unexpected(std::move(grown.error()));
        }
        set = std::move(*grown);
    }
    return set;
}

// A draw in [0, 1) from the top 53 bits of the generator's output, so that the points do not depend on how a standard
// library implements its distributions.
[[nodiscard]] inline auto unit_draw(std::mt19937_64& g) noexcept -> double
{
    return static_cast<double>(g() >> 11) * 0x1.0p-53;
}

[[nodiscard]] inline auto uniform_draw(std::mt19937_64& g, const double lower, const double upper) noexcept -> float
{
    return static_cast<float>(lower + (upper - lower) * unit_draw(g));
}

[[nodiscard]] inline auto index_draw(std::mt19937_64& g, const std::size_t n) noexcept -> std::size_t
{
    return std::min(static_cast<std::size_t>(unit_draw(g) * static_cast<double>(n)), n - 1);
}

// One point: a frame drawn from the pool, parameters drawn uniformly from the box, and for a model with a memory a
// stored acceleration drawn uniformly from -9 to 5 m/s^2. The draws are taken in that order.
template <CheckedModel M>
[[nodiscard]] auto draw_point(std::span<const FrameState> pool, std::mt19937_64& g) -> ModelPoint<M>
{
    const auto& f = pool[index_draw(g, pool.size())];
    auto params = std::array<float, param_count_v<M>>{};
    for (std::size_t j = 0; j < params.size(); ++j) {
        // In place: the generator advances draw by draw, in the order of the parameters.
        params[j] = uniform_draw(g, bounds_v<M>[j].lower, bounds_v<M>[j].upper);
    }
    const auto a_prev = stateful_v<M> ? uniform_draw(g, stored_accel_lower, stored_accel_upper) : 0.0f;
    return {{f.gap, f.speed, f.v_leader, f.a_leader, a_prev}, params, f.origin};
}

// The points of one model, drawn in sequence from one generator.
template <CheckedModel M>
[[nodiscard]] auto draw_points(std::span<const FrameState> pool, const std::size_t count, const std::uint64_t seed)
    -> std::vector<ModelPoint<M>>
{
    auto g = std::mt19937_64{seed};
    auto out = std::vector<ModelPoint<M>>{};
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        // In place: each point advances the one generator, so the points are drawn strictly in order.
        out.push_back(draw_point<M>(pool, g));
    }
    return out;
}

// One made-up state. A share of them sits exactly on the values where comparisons of the kernels change: a stopped
// follower, a stopped leader, equal speeds.
[[nodiscard]] inline auto synthetic_frame(std::mt19937_64& g) -> FrameState
{
    const auto gap = uniform_draw(g, -2.0, 60.0);
    const auto speed = unit_draw(g) < 0.05 ? 0.0f : uniform_draw(g, 0.0, 18.0);
    const auto u = unit_draw(g);
    const auto v_leader = u < 0.05 ? 0.0f : (u < 0.10 ? speed : uniform_draw(g, 0.0, 18.0));
    const auto a_leader = uniform_draw(g, -4.0, 4.0);
    return {gap, speed, v_leader, a_leader, Origin{}};
}

// Made-up states for the self-test, so that it needs no recorded episode.
[[nodiscard]] inline auto synthetic_frames(const std::size_t count, const std::uint64_t seed) -> std::vector<FrameState>
{
    auto g = std::mt19937_64{seed};
    auto out = std::vector<FrameState>{};
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        // In place: each state advances the one generator, so the states are drawn strictly in order.
        out.push_back(synthetic_frame(g));
    }
    return out;
}

// One coordinate of a point. Slots 0 to 4 are the members of StepState in order; slot 5 + j is parameter j.
struct Coordinate {
    std::string name;
    std::size_t slot;
    double range;
    bool truncate_at_zero;
    bool is_parameter;
    double box_lower;
    double box_upper;
};

inline constexpr auto state_members =
    std::define_static_array(std::meta::nonstatic_data_members_of(^^StepState, std::meta::access_context::unchecked()));
inline constexpr std::size_t state_slots = state_members.size();
static_assert(state_slots == 5);

// The name of state slot i, the name of its member.
[[nodiscard]] consteval auto state_name(const std::size_t i) -> std::string_view
{
    return std::meta::identifier_of(state_members[i]);
}

// A coordinate of the state: its range, and whether its segment stops at zero.
[[nodiscard]] inline auto state_coordinate(const std::size_t slot, const std::string_view name, const double range,
                                           const bool truncate_at_zero) -> Coordinate
{
    return {std::string{name}, slot, range, truncate_at_zero, false, 0.0, 0.0};
}

template <CheckedModel M>
[[nodiscard]] auto coordinates() -> std::vector<Coordinate>
{
    auto out = std::vector<Coordinate>{
        state_coordinate(0, state_name(0), gap_range, false),
        state_coordinate(1, state_name(1), speed_range, true),
        state_coordinate(2, state_name(2), leader_speed_range, true),
        state_coordinate(3, state_name(3), leader_accel_range, false),
    };
    if constexpr (stateful_v<M>) {
        out.push_back(state_coordinate(4, state_name(4), stored_accel_range, false));
    }
    out.append_range(std::views::iota(std::size_t{0}, param_count_v<M>) | std::views::transform([](const std::size_t j) {
                         const auto lower = static_cast<double>(bounds_v<M>[j].lower);
                         const auto upper = static_cast<double>(bounds_v<M>[j].upper);
                         return Coordinate{std::string{param_names_v<M>[j]}, state_slots + j, upper - lower, false,
                                           true, lower, upper};
                     }));
    return out;
}

template <CheckedModel M>
[[nodiscard]] constexpr auto value_of(const ModelPoint<M>& p, const std::size_t slot) noexcept -> float
{
    if (slot >= state_slots) {
        return p.params[slot - state_slots];
    }
    auto value = 0.0f;
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0}, state_slots))) {
        if (slot == i) {
            value = p.state.[:state_members[i]:];
        }
    }
    return value;
}

template <CheckedModel M>
[[nodiscard]] constexpr auto with_value(ModelPoint<M> p, const std::size_t slot, const float x) noexcept
    -> ModelPoint<M>
{
    if (slot >= state_slots) {
        p.params[slot - state_slots] = x;
        return p;
    }
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0}, state_slots))) {
        if (slot == i) {
            p.state.[:state_members[i]:] = x;
        }
    }
    return p;
}

// The segment along a coordinate through a value: a tenth of the range centred on the value, truncated at zero for
// the speeds and at the box for the parameters. A truncated end is an edge. A segment that reaches its floor or the
// top of the box exactly also ends at an edge, since the step map is not evaluated beyond it.
[[nodiscard]] inline auto segment_for(const Coordinate& c, const float centre) noexcept -> SegmentSpec
{
    const auto length = c.range * segment_fraction;
    const auto lower = static_cast<double>(centre) - length / 2.0;
    const auto upper = static_cast<double>(centre) + length / 2.0;
    const auto floor = c.is_parameter ? c.box_lower : 0.0;
    const auto has_floor = c.is_parameter || c.truncate_at_zero;
    const auto lower_is_edge = has_floor && cf::plain::le(lower, floor);
    const auto upper_is_edge = c.is_parameter && cf::plain::ge(upper, c.box_upper);
    return {lower_is_edge ? floor : lower, upper_is_edge ? c.box_upper : upper, length, lower_is_edge, upper_is_edge};
}

} // namespace switch_check
