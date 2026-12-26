// Tests of the two versions of the episode file and of the frame interval: a file of version 2 at 10 frames per second
// reads to the same episode as its twin of version 1, the marker and the extension are on disk where the format puts
// them, every malformed extension is refused, and the histories of the models with a delay hold the longest delay at
// the highest frame rate and the most sub-steps. The gradient's objective refuses an episode at a rate other than 10
// frames per second.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/delay_buffer.hpp"
#include "car_following/episode.hpp"
#include "car_following/gradient.hpp"
#include "car_following/models/gazis_herman_rothery.hpp"
#include "car_following/models/helly.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/parameter_space.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace detail {

// A file of the tests' own, in the folder for temporary files.
[[nodiscard]] inline auto format_test_path(const std::string_view name) -> std::filesystem::path
{
    return std::filesystem::temp_directory_path() / std::format("car_following_test_{}.bin", name);
}

[[nodiscard]] inline auto file_bytes(const std::filesystem::path& path) -> std::vector<char>
{
    auto in = std::ifstream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

[[nodiscard]] inline auto int_at(const std::vector<char>& bytes, const std::size_t offset) -> std::int32_t
{
    auto value = std::int32_t{};
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

// Whether two episodes have the same header and the same frames, bit for bit.
[[nodiscard]] inline auto same_episode(const Episode& a, const Episode& b) -> bool
{
    return a.frames.size() == b.frames.size()
           && std::memcmp(&a.header, &b.header, sizeof(EpisodeHeader)) == 0
           && std::memcmp(a.frames.data(), b.frames.data(), a.frames.size() * sizeof(FrameData)) == 0;
}

[[nodiscard]] inline auto test_episode() -> Episode
{
    auto episode = synthetic_episode(constant_speed_leader{40.0f, 12.0f}, 25, 11.0f);
    episode.header.episode_id = 7;
    return episode;
}

// The bytes of a file whose header marks version 2 and whose extension holds the given integers, with n frames.
[[nodiscard]] inline auto version_2_bytes(const EpisodeExtension& e, const std::size_t n) -> std::vector<char>
{
    auto header = test_episode().header;
    header.n_frames = version_2_marker;
    auto bytes = std::vector<char>(sizeof(EpisodeHeader) + sizeof(EpisodeExtension) + n * sizeof(FrameData));
    std::memcpy(bytes.data(), &header, sizeof(header));
    std::memcpy(bytes.data() + sizeof(EpisodeHeader), &e, sizeof(e));
    return bytes;
}

inline auto write_bytes(const std::filesystem::path& path, const std::vector<char>& bytes) -> void
{
    auto out = std::ofstream(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

} // namespace detail

struct test_episode_twin_versions {
    static constexpr std::string_view name = "episode file: version 2 at 10 per second reads as its version 1 twin";

    static auto run(checker& c) -> void
    {
        const auto one = detail::test_episode();
        auto two = one;
        two.format_version = 2;
        const auto path_1 = detail::format_test_path("version_1");
        const auto path_2 = detail::format_test_path("version_2");
        c.expect(write_episode(path_1, one).has_value() && write_episode(path_2, two).has_value(), "both are written");
        const auto bytes_1 = detail::file_bytes(path_1);
        const auto bytes_2 = detail::file_bytes(path_2);
        c.expect(bytes_2.size() == bytes_1.size() + sizeof(EpisodeExtension), "version 2 is 12 bytes longer");
        c.expect(detail::int_at(bytes_2, 20) == version_2_marker, "the count's field on disk holds -2");
        c.expect(detail::int_at(bytes_2, 32) == 2 && detail::int_at(bytes_2, 36) == 25
                     && detail::int_at(bytes_2, 40) == 10,
                 "the extension holds the version, the count and the rate");
        c.expect(std::equal(bytes_1.begin() + 32, bytes_1.end(), bytes_2.begin() + 44),
                 "the frames are the same bytes");
        const auto read_1 = read_episode(path_1);
        const auto read_2 = read_episode(path_2);
        c.expect(read_1.has_value() && read_2.has_value(), "both are read");
        if (read_1 && read_2) {
            c.expect(detail::same_episode(*read_1, *read_2) && detail::same_episode(*read_1, one),
                     "the two read to the same header, with the true count, and the same frames");
            c.expect(read_1->frame_rate == 10 && read_2->frame_rate == 10, "both are at 10 frames per second");
            c.expect(read_1->format_version == 1 && read_2->format_version == 2, "each keeps its version");
            c.expect(std::bit_cast<std::uint32_t>(frame_interval(*read_2)) == std::bit_cast<std::uint32_t>(0.1f)
                         && std::bit_cast<std::uint64_t>(frame_interval<double>(*read_2))
                                == std::bit_cast<std::uint64_t>(0.1),
                     "the interval is 0.1f in float and 0.1 in double");
        }
        std::filesystem::remove(path_1);
        std::filesystem::remove(path_2);
    }
};

struct test_episode_version_2_refusals {
    static constexpr std::string_view name = "episode file: a malformed version 2 file is refused";

    static auto run(checker& c) -> void
    {
        const auto path = detail::format_test_path("malformed");
        const auto refused = [&](const std::vector<char>& bytes, const std::string_view what) {
            detail::write_bytes(path, bytes);
            c.expect(!read_episode(path).has_value(), std::format("refused: {}", what));
        };
        refused(detail::version_2_bytes({3, 4, 10}, 4), "a version field other than 2");
        refused(detail::version_2_bytes({2, 4, 20}, 4), "a rate other than 10, 25 and 30");
        refused(detail::version_2_bytes({2, 5, 10}, 4), "a count other than the frames present");
        refused(detail::version_2_bytes({2, -1, 10}, 0), "a negative count");
        auto short_extension = detail::version_2_bytes({2, 0, 10}, 0);
        short_extension.resize(sizeof(EpisodeHeader) + 8);
        refused(short_extension, "an extension cut short");
        detail::write_bytes(path, detail::version_2_bytes({2, 4, 30}, 4));
        const auto thirty = read_episode(path);
        c.expect(thirty.has_value() && thirty->frame_rate == 30 && thirty->header.n_frames == 4,
                 "a valid file at 30 frames per second is read with its true count");
        auto at_thirty = detail::test_episode();
        at_thirty.frame_rate = 30;
        c.expect(!write_episode(path, at_thirty).has_value(), "version 1 cannot be written at 30 frames per second");
        std::filesystem::remove(path);
    }
};

struct test_gradient_frame_rate {
    static constexpr std::string_view name = "gradient objective: only an episode at 10 per second is taken";

    static auto run(checker& c) -> void
    {
        c.expect(gradient::frame_rate == 10 && gradient::configuration{}.stride == 1,
                 "the objective's rate is 10 frames per second, and the stride is 1 frame");
        const auto path = detail::format_test_path("gradient_rate");
        for (const auto rate : frame_rates) {
            auto episode = detail::test_episode();
            episode.format_version = 2;
            episode.frame_rate = rate;
            const auto read = write_episode(path, episode).and_then([&] { return read_episode(path); });
            c.expect(read.has_value() && read->frame_rate == rate,
                     std::format("a valid file at {} frames per second is read", rate));
            const auto accepted = read.has_value() && gradient::check_frame_rate(*read).has_value();
            c.expect(accepted == (rate == gradient::frame_rate),
                     std::format("the objective {} an episode at {} frames per second",
                                 rate == gradient::frame_rate ? "takes" : "refuses", rate));
        }
        std::filesystem::remove(path);
    }
};

struct test_delay_capacity_at_highest_rate {
    static constexpr std::string_view name = "delay buffer: the longest delay fits at 30 per second and 64 sub-steps";

    template <template <class> class Params, class History>
    static auto check(checker& c, const std::string_view model) -> void
    {
        const auto upper = parameter_bounds<Params>[delay_parameter_index<Params>].upper;
        const auto h = frame_interval_at<float>(delay_max_frame_rate) / static_cast<float>(delay_max_substeps);
        c.expect(upper / h <= History::max_steps,
                 std::format("{}: the delay of {} s is {} steps, within the {} the history reads", model, upper,
                             upper / h, History::max_steps));
    }

    static auto run(checker& c) -> void
    {
        check<gazis_herman_rothery_params, decltype(gazis_herman_rothery::state{}.history)>(c, "Gazis-Herman-Rothery");
        check<helly_params, decltype(helly::state{}.history)>(c, "Helly");
        check<ni_params, decltype(ni::state{}.history)>(c, "Ni");
    }
};

} // namespace car_following::testing
