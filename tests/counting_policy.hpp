// A comparison policy that records the outcomes of every comparison by its place in the source.
//
// `counting` compares as `plain` does and also adds the outcome to a registry keyed by the file, line and column of
// the comparison, which is the caller's `std::source_location`, or the place a guard helper was called from. A test
// resets the registry, runs code through the policy, and reads which outcomes each place took.
//
// Recording may allocate, so the policy's functions are not noexcept. The kernels that call them are, so an allocation
// that fails inside a kernel ends the test program, which is the right outcome for a test.
#pragma once

#include "car_following/compare.hpp"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <map>
#include <source_location>
#include <string>

namespace car_following::testing {

struct source_place {
    std::string file;
    std::uint_least32_t line;
    std::uint_least32_t column;

    auto operator<=>(const source_place&) const = default;
};

struct outcome_counts {
    std::size_t taken = 0;      // the comparison was true
    std::size_t not_taken = 0;  // the comparison was false
};

using outcome_registry = std::map<source_place, outcome_counts>;

// The registry the policy writes to.
inline auto outcomes() noexcept -> outcome_registry&
{
    static auto registry = outcome_registry{};
    return registry;
}

struct counting {
    template <class A, class B>
    static auto lt(const A& a, const B& b, const std::source_location where = std::source_location::current())
        -> bool
    {
        return record(a < b, where);
    }

    template <class A, class B>
    static auto le(const A& a, const B& b, const std::source_location where = std::source_location::current())
        -> bool
    {
        return record(a <= b, where);
    }

    template <class A, class B>
    static auto gt(const A& a, const B& b, const std::source_location where = std::source_location::current())
        -> bool
    {
        return record(a > b, where);
    }

    template <class A, class B>
    static auto ge(const A& a, const B& b, const std::source_location where = std::source_location::current())
        -> bool
    {
        return record(a >= b, where);
    }

    template <class A, class B>
    static auto eq(const A& a, const B& b, const std::source_location where = std::source_location::current())
        -> bool
    {
        return record(a == b, where);
    }

private:
    static auto record(const bool outcome, const std::source_location& where) -> bool
    {
        // In place: the registry is the policy's record, shared by every comparison of the run.
        auto& counts = outcomes()[source_place{where.file_name(), where.line(), where.column()}];
        if (outcome) {
            ++counts.taken;
        } else {
            ++counts.not_taken;
        }
        return outcome;
    }
};

static_assert(comparison_policy<counting>);

} // namespace car_following::testing
