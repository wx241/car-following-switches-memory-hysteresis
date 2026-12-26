// Comparisons on the numerical path, as a policy.
//
// Every comparison a kernel makes goes through a policy type given as a template parameter. The default, `plain`,
// compares and nothing more, so the kernels compute exactly what a bare `<` would. A test build can substitute a policy
// that also records, per place in the source, which outcomes each comparison took, to show that every branch of every
// kernel was reached. The place is the caller's `std::source_location`, taken by a default argument and discarded by
// `plain` at no cost.
#pragma once

#include <concepts>
#include <source_location>

namespace car_following {

// A policy provides lt, le, gt, ge and eq for any operands whose operators exist, scalar or vector.
template <class C>
concept comparison_policy = requires(float a, float b) {
    { C::lt(a, b) } -> std::convertible_to<bool>;
    { C::le(a, b) } -> std::convertible_to<bool>;
    { C::gt(a, b) } -> std::convertible_to<bool>;
    { C::ge(a, b) } -> std::convertible_to<bool>;
    { C::eq(a, b) } -> std::convertible_to<bool>;
};

struct plain {
    template <class A, class B>
    [[nodiscard]] static constexpr auto lt(const A& a, const B& b,
                                           std::source_location = std::source_location::current()) noexcept
    {
        return a < b;
    }

    template <class A, class B>
    [[nodiscard]] static constexpr auto le(const A& a, const B& b,
                                           std::source_location = std::source_location::current()) noexcept
    {
        return a <= b;
    }

    template <class A, class B>
    [[nodiscard]] static constexpr auto gt(const A& a, const B& b,
                                           std::source_location = std::source_location::current()) noexcept
    {
        return a > b;
    }

    template <class A, class B>
    [[nodiscard]] static constexpr auto ge(const A& a, const B& b,
                                           std::source_location = std::source_location::current()) noexcept
    {
        return a >= b;
    }

    template <class A, class B>
    [[nodiscard]] static constexpr auto eq(const A& a, const B& b,
                                           std::source_location = std::source_location::current()) noexcept
    {
        return a == b;
    }
};

static_assert(comparison_policy<plain>);

} // namespace car_following
