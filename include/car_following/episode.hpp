// The episode: one follower behind one leader, sampled at a fixed frame rate.
//
// The binary layout is a header of eight 4-byte fields followed by n_frames records of seven 4-byte fields, written in
// the machine's byte order with no padding. Reflection checks the absence of padding at compile time. The reader does
// not trust the header's count of frames: it checks it against the bytes the file holds and reports any mismatch as an
// error.
//
// A file comes in one of two versions. Version 1 has no field for a version or a rate, and its frames are 0.1 s apart,
// 10 frames per second. In version 2 the header's count of frames holds -2, which no file of version 1 can hold, and
// three 4-byte integers follow the header: the version, 2, the number of frames, and the frame rate in frames per
// second, one of 10, 25 and 30. The frames follow in the same layout. In memory the marker is never seen: the reader
// puts the true number of frames into `header.n_frames`, and the rate and the version into members of `Episode` that
// are not part of the header. The writer writes the marker back for version 2.
//
// The frame interval is computed from the integer rate in the precision of its use, 1.0f / rate in float and
// 1.0 / rate in double, so that each precision's interval is its correctly rounded value, and at 10 frames per second
// the bit pattern of 0.1f or of 0.1.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <istream>
#include <meta>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace car_following {

struct FrameData {
    std::int32_t frame_id{};
    float x_leader{};
    float v_leader{};
    float x_follower{};
    float v_follower{};
    float s_obs{};
    float dv_obs{};
};

struct EpisodeHeader {
    std::int32_t episode_id{};
    std::int32_t follower_id{};
    std::int32_t leader_id{};
    std::int32_t lane{};
    std::int32_t start_frame{};
    std::int32_t n_frames{};
    float L_leader{};
    float L_follower{};
};

// The three integers that follow the header in a file of version 2.
struct EpisodeExtension {
    std::int32_t version{};
    std::int32_t n_frames{};
    std::int32_t frame_rate{};
};

// The frame rates an episode may carry, in frames per second, and the rate of a file of version 1.
inline constexpr std::array<std::int32_t, 3> frame_rates{10, 25, 30};
inline constexpr std::int32_t version_1_frame_rate = 10;

// The value of the header's count of frames that marks a file of version 2.
inline constexpr std::int32_t version_2_marker = -2;

struct Episode {
    EpisodeHeader header{};
    std::vector<FrameData> frames{};
    std::int32_t frame_rate = version_1_frame_rate;  // frames per second; on disk only in version 2
    std::int32_t format_version = 1;                 // the version of the file it was read from or is written as
};

namespace detail {

// True if the members of T fill it exactly, so that its bytes on disk are its members and nothing else.
template <class T>
consteval auto has_no_padding() -> bool
{
    std::size_t sum = 0;
    for (const auto m : std::meta::nonstatic_data_members_of(^^T, std::meta::access_context::unchecked())) {
        sum += std::meta::size_of(m);
    }
    return sum == sizeof(T);
}

} // namespace detail

static_assert(detail::has_no_padding<FrameData>() && sizeof(FrameData) == 28);
static_assert(detail::has_no_padding<EpisodeHeader>() && sizeof(EpisodeHeader) == 32);
static_assert(detail::has_no_padding<EpisodeExtension>() && sizeof(EpisodeExtension) == 12);
static_assert(offsetof(EpisodeHeader, n_frames) == 20);

// ---------------------------------------------------------------------------------------------------------------------
// The frame interval
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] constexpr auto is_frame_rate(const std::int32_t rate) noexcept -> bool
{
    return std::ranges::contains(frame_rates, rate);
}

// The time between two frames at the given rate, in the precision T.
template <std::floating_point T>
[[nodiscard]] constexpr auto frame_interval_at(const std::int32_t rate) noexcept -> T
{
    return T{1} / static_cast<T>(rate);
}

// The time between two frames of the episode, in the precision T.
template <std::floating_point T = float>
[[nodiscard]] constexpr auto frame_interval(const Episode& episode) noexcept -> T
{
    return frame_interval_at<T>(episode.frame_rate);
}

namespace detail {

// The bit patterns each allowed rate's interval must have in float and in double.
struct interval_bits {
    std::int32_t rate;
    std::uint32_t single_bits;
    std::uint64_t double_bits;
};

inline constexpr std::array expected_interval_bits{
    interval_bits{10, std::bit_cast<std::uint32_t>(0.1f), std::bit_cast<std::uint64_t>(0.1)},
    interval_bits{25, std::bit_cast<std::uint32_t>(0.04f), std::bit_cast<std::uint64_t>(0.04)},
    interval_bits{30, std::bit_cast<std::uint32_t>(0x1.111112p-5f), std::bit_cast<std::uint64_t>(0x1.1111111111111p-5)},
};

[[nodiscard]] consteval auto interval_has_bits(const interval_bits& b) -> bool
{
    return std::bit_cast<std::uint32_t>(frame_interval_at<float>(b.rate)) == b.single_bits
           && std::bit_cast<std::uint64_t>(frame_interval_at<double>(b.rate)) == b.double_bits;
}

// At 30 frames per second with k sub-steps the step has the bits of the step at 10 frames per second with 3k.
[[nodiscard]] consteval auto steps_agree_at_thirty(const float k) -> bool
{
    return std::bit_cast<std::uint32_t>(frame_interval_at<float>(30) / k)
           == std::bit_cast<std::uint32_t>(frame_interval_at<float>(10) / (3.0f * k));
}

} // namespace detail

static_assert(detail::expected_interval_bits.size() == frame_rates.size());
static_assert(std::ranges::all_of(detail::expected_interval_bits, [](const detail::interval_bits& b) {
    return is_frame_rate(b.rate) && detail::interval_has_bits(b);
}));
static_assert(std::ranges::all_of(std::array{1.0f, 2.0f, 4.0f, 8.0f, 16.0f}, detail::steps_agree_at_thirty));

// ---------------------------------------------------------------------------------------------------------------------
// The versions of the file
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] constexpr auto marks_version_2(const EpisodeHeader& header) noexcept -> bool
{
    return header.n_frames == version_2_marker;
}

// Nothing, if the extension of a file of version 2 is valid; otherwise why it is not.
[[nodiscard]] inline auto check_extension(const EpisodeExtension& e) -> std::expected<void, std::string>
{
    if (e.version != 2) {
        return std::unexpected(std::format("the header marks version 2, but the version field holds {}", e.version));
    }
    if (e.n_frames < 0) {
        return std::unexpected(std::format("the version 2 extension gives {} frames", e.n_frames));
    }
    if (!is_frame_rate(e.frame_rate)) {
        return std::unexpected(std::format("the frame rate {} is not one of 10, 25 and 30", e.frame_rate));
    }
    return {};
}

// The episode with the true count, the rate and the version of a valid extension.
[[nodiscard]] inline auto with_extension(Episode episode, const EpisodeExtension& e) -> Episode
{
    episode.header.n_frames = e.n_frames;
    episode.frame_rate = e.frame_rate;
    episode.format_version = 2;
    return episode;
}

// The extension of a file of version 2 from the bytes that follow its header, checked, or why it cannot be read.
[[nodiscard]] inline auto parse_extension(const std::span<const std::byte> after_header)
    -> std::expected<EpisodeExtension, std::string>
{
    if (after_header.size() < sizeof(EpisodeExtension)) {
        return std::unexpected(std::string{"the file is shorter than a version 2 header"});
    }
    auto e = EpisodeExtension{};
    std::memcpy(&e, after_header.data(), sizeof(EpisodeExtension));
    return check_extension(e).transform([e] { return e; });
}

// The same, read from a stream positioned after the header.
[[nodiscard]] inline auto read_extension(std::istream& in) -> std::expected<EpisodeExtension, std::string>
{
    auto bytes = std::array<std::byte, sizeof(EpisodeExtension)>{};
    if (!in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        return std::unexpected(std::string{"the file is shorter than a version 2 header"});
    }
    return parse_extension(bytes);
}

// The number of bytes before the first frame in a file of the episode's version.
[[nodiscard]] constexpr auto frames_offset(const Episode& episode) noexcept -> std::size_t
{
    return sizeof(EpisodeHeader) + (episode.format_version == 2 ? sizeof(EpisodeExtension) : 0);
}

// The episode read from a file whose header is already read: unchanged for version 1, with its extension read and
// applied for version 2.
[[nodiscard]] inline auto complete_header(Episode episode, std::istream& in) -> std::expected<Episode, std::string>
{
    if (!marks_version_2(episode.header)) {
        return episode;
    }
    return read_extension(in).transform([&](const EpisodeExtension& e) { return with_extension(episode, e); });
}

// The same from the bytes of a whole file, whose first bytes are the header.
[[nodiscard]] inline auto complete_header(Episode episode, const std::span<const std::byte> file)
    -> std::expected<Episode, std::string>
{
    if (!marks_version_2(episode.header)) {
        return episode;
    }
    return parse_extension(file.subspan(sizeof(EpisodeHeader))).transform([&](const EpisodeExtension& e) {
        return with_extension(episode, e);
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Reading and writing
// ---------------------------------------------------------------------------------------------------------------------

namespace detail {

// The frames of an episode whose header and extension are read, checked against the bytes the file holds.
[[nodiscard]] inline auto read_frames(Episode episode, std::istream& in, const std::size_t size,
                                      const std::filesystem::path& path) -> std::expected<Episode, std::string>
{
    const auto offset = frames_offset(episode);
    const auto count = episode.header.n_frames;
    if (count < 0 || size < offset || static_cast<std::size_t>(count) != (size - offset) / sizeof(FrameData)
        || (size - offset) % sizeof(FrameData) != 0) {
        return std::unexpected(path.string() + " holds a number of frames other than its header says");
    }
    episode.frames.resize(static_cast<std::size_t>(count));
    in.read(reinterpret_cast<char*>(episode.frames.data()),
            static_cast<std::streamsize>(episode.frames.size() * sizeof(FrameData)));
    if (!in) {
        return std::unexpected("cannot read the frames of " + path.string());
    }
    return episode;
}

} // namespace detail

// Reads an episode file of either version, as this repository's converter writes them.
[[nodiscard]] inline auto read_episode(const std::filesystem::path& path) -> std::expected<Episode, std::string>
{
    auto in = std::ifstream(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return std::unexpected("cannot open " + path.string());
    }
    const auto size = static_cast<std::size_t>(in.tellg());
    in.seekg(0);
    auto episode = Episode{};
    if (size < sizeof(EpisodeHeader)) {
        return std::unexpected(path.string() + " is shorter than a header");
    }
    in.read(reinterpret_cast<char*>(&episode.header), sizeof(EpisodeHeader));
    return complete_header(std::move(episode), in)
        .transform_error([&](const std::string& why) { return path.string() + ": " + why; })
        .and_then([&](Episode e) { return detail::read_frames(std::move(e), in, size, path); });
}

namespace detail {

// The header as it is written: for version 2, with the marker in place of the count.
[[nodiscard]] constexpr auto header_on_disk(const Episode& episode) noexcept -> EpisodeHeader
{
    auto header = episode.header;
    if (episode.format_version == 2) {
        header.n_frames = version_2_marker;
    }
    return header;
}

// Nothing, if the episode can be written in its version; otherwise why it cannot.
[[nodiscard]] inline auto check_writable(const Episode& episode) -> std::expected<void, std::string>
{
    if (episode.format_version != 1 && episode.format_version != 2) {
        return std::unexpected(std::format("there is no episode format of version {}", episode.format_version));
    }
    if (episode.format_version == 1 && episode.frame_rate != version_1_frame_rate) {
        return std::unexpected(std::format("version 1 cannot hold a frame rate of {}", episode.frame_rate));
    }
    if (episode.format_version == 2) {
        return check_extension({2, episode.header.n_frames, episode.frame_rate});
    }
    return {};
}

} // namespace detail

// Writes an episode in the layout of its version. Version 2 writes the marker into the header's count of frames and
// the true count into the extension.
[[nodiscard]] inline auto write_episode(const std::filesystem::path& path, const Episode& episode)
    -> std::expected<void, std::string>
{
    if (const auto writable = detail::check_writable(episode); !writable) {
        return std::unexpected("cannot write " + path.string() + ": " + writable.error());
    }
    auto out = std::ofstream(path, std::ios::binary);
    if (!out) {
        return std::unexpected("cannot create " + path.string());
    }
    const auto header = detail::header_on_disk(episode);
    out.write(reinterpret_cast<const char*>(&header), sizeof(EpisodeHeader));
    if (episode.format_version == 2) {
        const auto extension = EpisodeExtension{2, episode.header.n_frames, episode.frame_rate};
        out.write(reinterpret_cast<const char*>(&extension), sizeof(EpisodeExtension));
    }
    out.write(reinterpret_cast<const char*>(episode.frames.data()),
              static_cast<std::streamsize>(episode.frames.size() * sizeof(FrameData)));
    // The stream is flushed and closed before it is tested, so that a write the buffer held until then, which can fail
    // on a full disk, is tested too.
    out.flush();
    out.close();
    if (!out) {
        return std::unexpected("cannot write " + path.string());
    }
    return {};
}

} // namespace car_following
