// Tests of the list of episode identifiers: a file is read back as written, each form the list refuses is refused with
// its line, and the line that reports the scoring stride has its fixed form.
#pragma once

#include "runner.hpp"

#include "car_following/episode_list.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace detail {

// A path in the temporary folder for a list written by a test.
[[nodiscard]] inline auto list_test_path(const std::string_view name) -> std::filesystem::path
{
    return std::filesystem::temp_directory_path() / std::format("car_following_test_{}.txt", name);
}

inline auto write_list_bytes(const std::filesystem::path& path, const std::string_view text) -> void
{
    auto out = std::ofstream(path, std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace detail

struct test_episode_list_file {
    static constexpr std::string_view name = "episode list: a file is read back as written, and bad files are refused";

    static auto run(checker& c) -> void
    {
        const auto path = detail::list_test_path("episode_list");
        const auto ids = std::vector<episode_id>{0, 26, 52, 1326, 13264};
        detail::write_list_bytes(path, episode_ids_text(ids));
        const auto read = read_episode_ids(path);
        c.expect(read.has_value() && *read == ids, "a list written by episode_ids_text is read back unchanged");
        constexpr auto refused = std::array<std::string_view, 6>{"", "0\n26", "0\r\n26\r\n", "26\n0\n", "0\n0\n",
                                                                 "007\n"};
        for (const auto text : refused) {
            detail::write_list_bytes(path, text);
            c.expect(!read_episode_ids(path).has_value(), std::format("the text {:?} is refused", text));
        }
        detail::write_list_bytes(path, std::string(static_cast<std::size_t>(max_list_bytes) + 1, '1'));
        const auto large = read_episode_ids(path);
        c.expect(!large.has_value() && large.error().contains("more than a list can be"),
                 "a file larger than a list can be is refused before it is parsed");
        std::filesystem::remove(path);
        c.expect(!read_episode_ids(path).has_value(), "a missing file is refused");
    }
};

struct test_episode_list_refusals {
    static constexpr std::string_view name = "episode list: each refusal names its fault and its line";

    static auto run(checker& c) -> void
    {
        const auto check = [&](const std::string_view text, const list_fault fault, const std::size_t line) {
            const auto parsed = parse_episode_ids(text);
            c.expect(!parsed.has_value() && parsed.error() == list_error{fault, line},
                     std::format("the text {:?} is refused at line {} for: {}", text, line, fault_text(fault)));
        };
        check("", list_fault::empty, 0);
        check("3\n4", list_fault::no_final_line_feed, 2);
        check("3\nx\n", list_fault::not_a_number, 2);
        check("3\n04\n", list_fault::leading_zero, 2);
        check("3\n123456\n", list_fault::too_large, 2);
        check("3\n4\n4\n", list_fault::not_increasing, 3);
        c.expect(describe(list_error{list_fault::leading_zero, 2}) == "line 2: the number has a leading zero",
                 "a refusal is described with its line and its fault");
    }
};

struct test_scoring_stride_line {
    static constexpr std::string_view name = "scoring stride: the reported line has its fixed form";

    static auto run(checker& c) -> void
    {
        c.expect(scoring_stride_line(10) == "Scoring stride in frames: 10\n", "the line for a stride of 10");
        c.expect(scoring_stride_line(1) == "Scoring stride in frames: 1\n", "the line for a stride of 1");
    }
};

} // namespace car_following::testing
