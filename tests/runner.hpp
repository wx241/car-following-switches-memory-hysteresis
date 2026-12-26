// A small test runner with no dependencies.
//
// A test is a type with a name and a static `run` that takes a `checker`. The tests are registered at compile time as
// a `type_list`, and `run_tests` runs each in order, reports every failed check with its place, and returns the number
// of tests that failed. An exception that escapes a test fails it, whatever its type.
//
// `nan_max` is the larger of two values in which a value that is not a number wins, so that a largest error taken over
// a run is not a number if any error was, and every bound checked on it fails.
#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <format>
#include <iostream>
#include <limits>
#include <source_location>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace car_following::testing {

template <class... Ts>
struct type_list {};

// The larger of a and b, or the one that is not a number.
template <std::floating_point T>
[[nodiscard]] constexpr auto nan_max(const T a, const T b) noexcept -> T
{
    if (std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    return (a < b) ? b : a;
}

// The checks of one test and the failures among them.
class checker {
public:
    // Records a check; returns its outcome.
    auto expect(const bool ok, const std::string_view what,
                const std::source_location where = std::source_location::current()) -> bool
    {
        ++checks_;
        if (!ok) {
            failures_.push_back(std::format("{}:{}: {}", where.file_name(), where.line(), what));
        }
        return ok;
    }

    // Records that actual lies within tolerance of expected.
    auto expect_near(const double actual, const double expected, const double tolerance, const std::string_view what,
                     const std::source_location where = std::source_location::current()) -> bool
    {
        const auto ok = std::abs(actual - expected) <= tolerance;
        return expect(ok, std::format("{}: {} is not within {} of {}", what, actual, tolerance, expected), where);
    }

    // A line of information printed with the test's result.
    auto note(std::string text) -> void
    {
        notes_.push_back(std::move(text));
    }

    [[nodiscard]] auto checks() const noexcept -> std::size_t
    {
        return checks_;
    }

    [[nodiscard]] auto failures() const noexcept -> const std::vector<std::string>&
    {
        return failures_;
    }

    [[nodiscard]] auto notes() const noexcept -> const std::vector<std::string>&
    {
        return notes_;
    }

private:
    std::size_t checks_ = 0;
    std::vector<std::string> failures_;
    std::vector<std::string> notes_;
};

template <class T>
concept test_case = requires(checker& c) {
    { T::name } -> std::convertible_to<std::string_view>;
    T::run(c);
};

namespace detail {

// Runs one test; returns whether it passed.
template <test_case T>
auto run_one() -> bool
{
    auto c = checker{};
    auto escaped = std::string{};
    try {
        T::run(c);
    } catch (const std::exception& e) {
        escaped = e.what();
    } catch (...) {
        escaped = "an exception not derived from std::exception";
    }
    const auto passed = c.failures().empty() && escaped.empty() && c.checks() > 0;
    std::cout << std::format("{} {} ({} checks)\n", passed ? "PASS" : "FAIL", T::name, c.checks());
    for (const auto& n : c.notes()) {
        std::cout << std::format("     {}\n", n);
    }
    for (const auto& f : c.failures()) {
        std::cout << std::format("     failed: {}\n", f);
    }
    if (!escaped.empty()) {
        std::cout << std::format("     exception: {}\n", escaped);
    }
    return passed;
}

} // namespace detail

// Runs every test of the list in order; returns the number that failed.
template <test_case... Ts>
auto run_tests(type_list<Ts...> /*tests*/) -> std::size_t
{
    auto failed = std::size_t{0};
    template for (constexpr auto t : {std::type_identity<Ts>{}...}) {
        if (!detail::run_one<typename decltype(t)::type>()) {
            ++failed;
        }
    }
    std::cout << std::format("{} of {} tests passed\n", sizeof...(Ts) - failed, sizeof...(Ts));
    return failed;
}

} // namespace car_following::testing
