// Guards on the numerical path, and the counts of their activations.
//
// A guard replaces a value that would make a model's formula fail, such as the negative argument of a square root,
// with the nearest value the formula accepts. Each model that has guards names them in a scoped enumeration, and its
// replays count each guard's activations by kind in a `guard_counts` over that enumeration. The kinds' number and
// names are read from the enumeration by reflection.
//
// The comparison that decides whether a guard fires goes through the comparison policy, at the place where the guard
// is written: the helpers take a `std::source_location` whose default is evaluated at their caller, and pass it on.
#pragma once

#include "compare.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <meta>
#include <source_location>
#include <string_view>
#include <type_traits>
#include <utility>

namespace car_following {

template <class E>
concept guard_enumeration = std::is_scoped_enum_v<E>;

// The number of kinds of guard in enumeration E.
template <guard_enumeration E>
inline constexpr std::size_t guard_kind_count = std::meta::enumerators_of(^^E).size();

// The names of the kinds of guard in enumeration E, in their order of declaration.
template <guard_enumeration E>
inline constexpr auto guard_kind_names = [] consteval {
    auto names = std::array<std::string_view, guard_kind_count<E>>{};
    const auto enumerators = std::meta::enumerators_of(^^E);
    for (std::size_t i = 0; i < names.size(); ++i) {  // compile time
        names[i] = std::meta::identifier_of(enumerators[i]);
    }
    return names;
}();

// The activations of each kind of guard over a replay.
template <guard_enumeration E>
struct guard_counts {
    std::array<std::size_t, guard_kind_count<E>> activations{};

    constexpr auto add(const E kind) noexcept -> void
    {
        ++activations[std::to_underlying(kind)];
    }

    [[nodiscard]] constexpr auto operator[](const E kind) const noexcept -> std::size_t
    {
        return activations[std::to_underlying(kind)];
    }
};

// The value, or the floor where the value is below it. The comparison is counted at the caller's place.
template <comparison_policy C>
[[nodiscard]] constexpr auto floor_at(const float value, const float floor,
                                      const std::source_location where = std::source_location::current()) noexcept
    -> float
{
    return C::lt(value, floor, where) ? floor : value;
}

// The same, counting the activation in the replay's counts under the given kind. The value is a float, or a position
// in the precision of position.hpp.
template <comparison_policy C, guard_enumeration E, std::floating_point T>
[[nodiscard]] constexpr auto floor_guard(const T value, const T floor, const E kind, guard_counts<E>& counts,
                                         const std::source_location where = std::source_location::current()) noexcept
    -> T
{
    if (C::lt(value, floor, where)) {
        // The counts are the replay's tally of activations, carried through its loop.
        counts.add(kind);
        return floor;
    }
    return value;
}

} // namespace car_following
