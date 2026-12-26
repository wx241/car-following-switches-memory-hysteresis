// The handler that every program's main runs its work through.
//
// An exception that reaches main would otherwise end the program after partial output with no word of why. The handler
// catches it, flushes what the program has written to the standard output, reports the exception on the standard
// error, and returns exit_exception, a code no program uses for anything else.
#pragma once

#include <concepts>
#include <cstdio>
#include <exception>
#include <functional>
#include <type_traits>
#include <utility>

namespace car_following {

// The exit code of a program stopped by an exception.
inline constexpr int exit_exception = 70;

namespace detail {

// Writes the report without allocating, so that it works when memory has run out.
inline auto report_exception(const char* const what) noexcept -> void
{
    std::fflush(stdout);
    std::fputs("stopped by an exception: ", stderr);
    std::fputs(what, stderr);
    std::fputs("; exit code 70\n", stderr);
    std::fflush(stderr);
}

} // namespace detail

static_assert(exit_exception == 70, "the report above names the code");

// Runs the work of main, which returns the program's exit code, and returns exit_exception if it throws.
template <std::invocable F>
    requires std::same_as<std::invoke_result_t<F>, int>
[[nodiscard]] auto run_main(F&& work) noexcept -> int
{
    try {
        return std::invoke(std::forward<F>(work));
    } catch (const std::exception& e) {
        detail::report_exception(e.what());
        return exit_exception;
    } catch (...) {
        detail::report_exception("an exception of an unknown type");
        return exit_exception;
    }
}

} // namespace car_following
