// The list of episode identifiers that a program reads, and the line with which a program reports its scoring stride.
//
// A list is a text file with one identifier on each line. An identifier is a decimal number from 0 to 99999,
// written without a sign and without leading zeros. Every line ends with a line feed, the identifiers are strictly
// increasing, and the list holds at least one. No other form is accepted, so two lists of the same identifiers have
// the same bytes. A program writes the identifiers it read into a file of the same form, episode_ids_read.txt, so that
// a run script or an analysis can compare it with the list byte for byte.
//
// The parser and the writer are constexpr, and the static assertions at the end of this file test them.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace car_following {

using episode_id = std::int32_t;

// The largest identifier. A recorded episode's file name has four digits, and a synthetic episode's has five.
inline constexpr episode_id max_listed_id = 99999;

// A list longer than this is refused before it is read. It allows every identifier from 0 to 99999.
inline constexpr std::uintmax_t max_list_bytes = 1024u * 1024u;

// The file into which a program writes the identifiers it read.
inline constexpr std::string_view episode_ids_read_file = "episode_ids_read.txt";

// Why a list is refused.
enum class list_fault {
    empty,
    no_final_line_feed,
    not_a_number,
    leading_zero,
    too_large,
    not_increasing,
};

// A refusal: what is wrong, and on which line, counted from 1. An empty list has line 0.
struct list_error {
    list_fault fault;
    std::size_t line;

    friend constexpr auto operator==(const list_error&, const list_error&) -> bool = default;
};

namespace detail {

[[nodiscard]] constexpr auto is_digit(const char c) noexcept -> bool
{
    return c >= '0' && c <= '9';
}

// The identifier of one line, without its line feed.
[[nodiscard]] constexpr auto parse_listed_id(const std::string_view text, const std::size_t line)
    -> std::expected<episode_id, list_error>
{
    if (text.empty() || !std::ranges::all_of(text, is_digit)) {
        return std::unexpected(list_error{list_fault::not_a_number, line});
    }
    if (text.size() > 1 && text.front() == '0') {
        return std::unexpected(list_error{list_fault::leading_zero, line});
    }
    if (text.size() > 5) {
        return std::unexpected(list_error{list_fault::too_large, line});
    }
    return std::ranges::fold_left(text, episode_id{0},
                                  [](const episode_id n, const char c) { return n * 10 + (c - '0'); });
}

// The identifiers so far with one more line taken in, or the first refusal.
[[nodiscard]] constexpr auto take_line(std::expected<std::vector<episode_id>, list_error> ids,
                                       const std::string_view text, const std::size_t line)
    -> std::expected<std::vector<episode_id>, list_error>
{
    return std::move(ids).and_then([&](std::vector<episode_id> so_far) {
        return parse_listed_id(text, line).and_then(
            [&](const episode_id id) -> std::expected<std::vector<episode_id>, list_error> {
                if (!so_far.empty() && id <= so_far.back()) {
                    return std::unexpected(list_error{list_fault::not_increasing, line});
                }
                so_far.push_back(id);
                return std::move(so_far);
            });
    });
}

// The decimal digits of an identifier that is not negative.
[[nodiscard]] constexpr auto digits_of(const episode_id id) -> std::string
{
    auto reversed = std::string{};
    auto n = id;
    do {
        reversed.push_back(static_cast<char>('0' + n % 10));
        n /= 10;
    } while (n > 0);
    return reversed | std::views::reverse | std::ranges::to<std::string>();
}

} // namespace detail

// The identifiers of a list's text, or the first refusal.
[[nodiscard]] constexpr auto parse_episode_ids(const std::string_view text)
    -> std::expected<std::vector<episode_id>, list_error>
{
    if (text.empty()) {
        return std::unexpected(list_error{list_fault::empty, 0});
    }
    if (text.back() != '\n') {
        return std::unexpected(list_error{list_fault::no_final_line_feed, static_cast<std::size_t>(
                                                                              std::ranges::count(text, '\n') + 1)});
    }
    // Splitting the text without its last line feed gives no line at all for a text of one empty line.
    if (text == "\n") {
        return std::unexpected(list_error{list_fault::not_a_number, 1});
    }
    auto lines = text.substr(0, text.size() - 1) | std::views::split('\n')
                       | std::views::transform([](auto r) { return std::string_view{r.begin(), r.end()}; });
    auto numbered = std::views::zip(lines, std::views::iota(std::size_t{1}));
    return std::ranges::fold_left(numbered, std::expected<std::vector<episode_id>, list_error>{},
                                  [](auto ids, const auto& line_and_number) {
                                      const auto& [line, number] = line_and_number;
                                      return detail::take_line(std::move(ids), line, number);
                                  });
}

// The text of a list of identifiers, in the form parse_episode_ids takes.
[[nodiscard]] constexpr auto episode_ids_text(const std::span<const episode_id> ids) -> std::string
{
    return ids | std::views::transform([](const episode_id id) { return detail::digits_of(id) + "\n"; })
           | std::views::join | std::ranges::to<std::string>();
}

[[nodiscard]] constexpr auto fault_text(const list_fault fault) noexcept -> std::string_view
{
    switch (fault) {
    case list_fault::empty:
        return "the list is empty";
    case list_fault::no_final_line_feed:
        return "the last line does not end with a line feed";
    case list_fault::not_a_number:
        return "the line is not a number written in decimal digits";
    case list_fault::leading_zero:
        return "the number has a leading zero";
    case list_fault::too_large:
        return "the number is larger than 99999";
    case list_fault::not_increasing:
        return "the number is not larger than the one before it";
    }
    return "the list is refused";
}

[[nodiscard]] inline auto describe(const list_error& e) -> std::string
{
    return std::format("line {}: {}", e.line, fault_text(e.fault));
}

// Reads a list file, refusing a file larger than max_list_bytes and any text parse_episode_ids refuses.
[[nodiscard]] inline auto read_episode_ids(const std::filesystem::path& path)
    -> std::expected<std::vector<episode_id>, std::string>
{
    auto ec = std::error_code{};
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::unexpected(std::format("the list of identifiers {} cannot be read: {}", path.string(),
                                           ec.message()));
    }
    if (size > max_list_bytes) {
        return std::unexpected(std::format("the list of identifiers {} is {} bytes, more than a list can be",
                                           path.string(), size));
    }
    auto in = std::ifstream(path, std::ios::binary);
    auto text = std::string(static_cast<std::size_t>(size), '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(text.size())) {
        return std::unexpected(std::format("the list of identifiers {} cannot be read", path.string()));
    }
    return parse_episode_ids(text).transform_error([&](const list_error& e) {
        return std::format("the list of identifiers {} is refused at {}", path.string(), describe(e));
    });
}

// The line with which a program reports its scoring stride, in its record and in answer to --scoring-stride. A run
// script reads it, so its form is fixed.
inline constexpr std::string_view scoring_stride_prefix = "Scoring stride in frames: ";

[[nodiscard]] inline auto scoring_stride_line(const std::size_t stride) -> std::string
{
    return std::format("{}{}\n", scoring_stride_prefix, stride);
}

namespace detail {

[[nodiscard]] consteval auto parses_to(const std::string_view text, const std::initializer_list<episode_id> ids)
    -> bool
{
    const auto parsed = parse_episode_ids(text);
    return parsed.has_value() && std::ranges::equal(*parsed, ids);
}

[[nodiscard]] consteval auto refused_with(const std::string_view text, const list_error expected) -> bool
{
    const auto parsed = parse_episode_ids(text);
    return !parsed.has_value() && parsed.error() == expected;
}

[[nodiscard]] consteval auto round_trips(const std::string_view text) -> bool
{
    const auto parsed = parse_episode_ids(text);
    return parsed.has_value() && episode_ids_text(*parsed) == text;
}

} // namespace detail

static_assert(detail::parses_to("0\n", {0}));
static_assert(detail::parses_to("0\n26\n52\n9999\n99999\n", {0, 26, 52, 9999, 99999}));
static_assert(detail::round_trips("0\n7\n10\n1326\n9999\n"));
static_assert(detail::refused_with("", {list_fault::empty, 0}));
static_assert(detail::refused_with("0\n1", {list_fault::no_final_line_feed, 2}));
static_assert(detail::refused_with("\n", {list_fault::not_a_number, 1}));
static_assert(detail::refused_with("0\n\n1\n", {list_fault::not_a_number, 2}));
static_assert(detail::refused_with("0\n\n", {list_fault::not_a_number, 2}));
static_assert(detail::refused_with("0\r\n", {list_fault::not_a_number, 1}));
static_assert(detail::refused_with(" 1\n", {list_fault::not_a_number, 1}));
static_assert(detail::refused_with("-1\n", {list_fault::not_a_number, 1}));
static_assert(detail::refused_with("1\n026\n", {list_fault::leading_zero, 2}));
static_assert(detail::refused_with("100000\n", {list_fault::too_large, 1}));
static_assert(detail::refused_with("5\n5\n", {list_fault::not_increasing, 2}));
static_assert(detail::refused_with("5\n4\n", {list_fault::not_increasing, 2}));

} // namespace car_following
