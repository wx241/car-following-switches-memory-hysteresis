// The place of each listed comparison in the library: the file under car_following and the line of the comparison in
// that file.
//
// The line is not written by hand. The text of each kernel's file is embedded at compile time, and the line is found
// by searching that text for the comparison's expression, so it follows the file when the file changes. An expression
// that is missing, or that appears a number of times other than the one stated, stops the build.
#pragma once

#include "switch_check_core.hpp"

#include <cstddef>
#include <meta>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace switch_check {

// A file of the library and its text.
struct SourceFile {
    std::string_view name;
    std::span<const unsigned char> text;
};

// A place in the library: a file and a line, counted from 1.
struct SourcePlace {
    std::string_view file;
    int line;
};

inline constexpr unsigned char w99_text[] = {
#embed "../../include/car_following/models/w99.hpp"
};
inline constexpr unsigned char w99_chaudhari_text[] = {
#embed "../../include/car_following/models/w99_chaudhari.hpp"
};
inline constexpr unsigned char w99_sumo_text[] = {
#embed "../../include/car_following/models/w99_sumo.hpp"
};
inline constexpr unsigned char idm_step_text[] = {
#embed "../../include/car_following/models/idm_step.hpp"
};
inline constexpr unsigned char replay_text[] = {
#embed "../../include/car_following/replay.hpp"
};

inline constexpr SourceFile w99_source{"car_following/models/w99.hpp", w99_text};
inline constexpr SourceFile w99_chaudhari_source{"car_following/models/w99_chaudhari.hpp", w99_chaudhari_text};
inline constexpr SourceFile w99_sumo_source{"car_following/models/w99_sumo.hpp", w99_sumo_text};
inline constexpr SourceFile idm_step_source{"car_following/models/idm_step.hpp", idm_step_text};
inline constexpr SourceFile replay_source{"car_following/replay.hpp", replay_text};

namespace detail {

// Whether `snippet` starts at position i of the text.
consteval auto starts_at(const std::span<const unsigned char> text, const std::size_t i, const std::string_view snippet)
    -> bool
{
    if (i + snippet.size() > text.size()) {
        return false;
    }
    for (std::size_t k = 0; k < snippet.size(); ++k) {
        if (text[i + k] != static_cast<unsigned char>(snippet[k])) {
            return false;
        }
    }
    return true;
}

// The line, counted from 1, on which position i of the text lies.
consteval auto line_at(const std::span<const unsigned char> text, const std::size_t i) -> int
{
    auto line = 1;
    for (std::size_t k = 0; k < i; ++k) {
        line += text[k] == '\n' ? 1 : 0;
    }
    return line;
}

} // namespace detail

// The place of occurrence `nth` (from 0) of `snippet` in the file, which must hold exactly `of` occurrences.
consteval auto place_of(const SourceFile& file, const std::string_view snippet, const std::size_t nth = 0,
                        const std::size_t of = 1) -> SourcePlace
{
    auto count = std::size_t{0};
    auto line = 0;
    for (std::size_t i = 0; i < file.text.size(); ++i) {
        if (detail::starts_at(file.text, i, snippet)) {
            line = count == nth ? detail::line_at(file.text, i) : line;
            ++count;
        }
    }
    if (count != of || nth >= of) {
        throw "a comparison's expression is missing from its file, or appears another number of times";
    }
    return {file.name, line};
}

// One row of a table of comparisons, under an identifier given in full.
consteval auto listed(const std::string_view id, const SourcePlace place, const std::string_view test,
                      const bool expect_no_crossing) -> ComparisonInfo
{
    return {id, place.file, place.line, test, expect_no_crossing};
}

// The name of an enumerator of E, read by reflection.
template <class E>
consteval auto enumerator_name(const E value) -> std::string_view
{
    for (const auto e : std::meta::enumerators_of(^^E)) {
        if (std::meta::extract<E>(e) == value) {
            return std::meta::identifier_of(e);
        }
    }
    throw "the value is not an enumerator";
}

// The identifier of a comparison: the kernel's prefix, a dot, and the name of the comparison's enumerator.
template <class E>
consteval auto comparison_id(const std::string_view prefix, const E which) -> std::string_view
{
    return std::define_static_string(std::string{prefix} + "." + std::string{enumerator_name(which)});
}

// One row of a table of comparisons, named by its kernel's prefix and its enumerator.
template <class E>
    requires std::is_enum_v<E>
consteval auto listed(const std::string_view prefix, const E which, const SourcePlace place,
                      const std::string_view test, const bool expect_no_crossing) -> ComparisonInfo
{
    return listed(comparison_id(prefix, which), place, test, expect_no_crossing);
}

} // namespace switch_check
