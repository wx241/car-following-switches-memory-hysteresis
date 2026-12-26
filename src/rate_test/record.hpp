// The run record: what was built, what was asked, what was read, the grids and the counts. It holds no time.
#pragma once

#include "arms.hpp"
#include "jobs.hpp"
#include "part1.hpp"
#include "part2.hpp"
#include "part3.hpp"
#include "part4.hpp"
#include "part5.hpp"
#include "vectors.hpp"
#include "window.hpp"

#include "car_following/reflect.hpp"

#include <cstddef>
#include <format>
#include <generator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#ifndef RATE_TEST_BUILD_FLAGS
#define RATE_TEST_BUILD_FLAGS "unknown"
#endif

namespace rate_test {

struct run_request {
    std::string mode;  // part1 to part6, check or constants
    run_plan plan;
    std::size_t threads;
    std::string vectors_path;
    std::string inputs_path;  // the episodes folder, or empty
    std::string ids_path;     // the list of identifiers, or empty
    std::string groups_path;  // the groups of the fifth part, or empty
    std::vector<std::string> arguments;
};

// The values of every block read, by reflected name.
[[nodiscard]] inline auto vector_lines(const vector_store& store) -> std::generator<std::string>
{
    for (const auto& [b, slots] : store.blocks) {
        const auto names = detail::names_of(b);
        for (std::size_t s = 0; s < slots.size(); ++s) {
            auto line = std::format("  {} slot {}:", block_name(b), s);
            for (std::size_t i = 0; i < slots[s].size(); ++i) {
                line += std::format(" {}={}", names[i], slots[s][i]);
            }
            co_yield line + "\n";
        }
    }
}

// The control values of every arm of the selection that has them, by reflected name.
[[nodiscard]] inline auto control_lines(const std::span<const std::size_t> chosen) -> std::generator<std::string>
{
    for (const auto a : chosen) {
        auto line = visit_arm(a, []<class A>(std::type_identity<A>) {
            auto out = std::format("  {}:", A::name);
            if constexpr (A::family == vector_family::control) {
                constexpr auto& names = cf::parameter_names<A::template params>;
                constexpr auto& values = cf::parameter_defaults<A::template params>;
                for (std::size_t i = 0; i < names.size(); ++i) {
                    out += std::format(" {}={}", names[i], values[i]);
                }
            } else {
                out += " the file of vectors";
            }
            return out;
        });
        co_yield line + "\n";
    }
}

[[nodiscard]] inline auto grid_text(const run_request& r) -> std::string
{
    auto periods = std::string{};
    for (std::size_t i = 0; i < period_count; ++i) {
        periods += std::format(" {}", period_at(i));
    }
    auto fast = std::string{};
    for (std::size_t a = 0; a < arms::size; ++a) {
        fast += run_fast_leader(a) ? std::format(" {}", arms::names[a]) : std::string{};
    }
    const auto& rep = r.plan.rep;
    return std::format(
        "Grids:\n  first part: speeds {}, the last run only by{}; {} spacings from 0.5 to 3 s_ref at {} start speeds; "
        "steps {}; runs of {} s with a window of the last {} s; a crossing armed at {} of the window's range of "
        "speed\n  second part: periods{}; steps {}, and {} for w99_sumo_memoryless, ovm and idm at idm_screened at "
        "the five longest periods; "
        "replicates {}; cycles {} with {} dropped and {} kept; warm-up {} s plus up to {} s; at most {} bins; steady "
        "speeds {}, {} repeats\n  third and sixth parts: k = {}, gap limit {} m\n  fourth part: ring {} m, start {} "
        "m/s, moved {} m, k = {}, {} s kept from {} s, cells {} s by {} m\n  fifth part: k = {}, final gap over the "
        "last {} s\n",
        part1_speeds, fast, spacings_per_speed, start_speeds, part1_steps, run_seconds, window_seconds,
        crossing_band_share, periods, part2_steps, limit_step, rep.replicates, rep.cycles_run(), cycles_dropped,
        rep.kept_cycles, warm_up_seconds, warm_up_extra, most_bins, steady_speeds, steady_repeats, part3_k,
        part3_gap_limit, ring_length, ring_start_speed, ring_displacement, ring_k, ring_seconds, ring_kept_from,
        edie_seconds, edie_metres, part5_k, final_gap_seconds);
}

[[nodiscard]] inline auto record_text(const run_request& r, const vector_store& store, const std::string& counts)
    -> std::string
{
    auto text = std::format("rate_test record\n\nBuild flags: {}\nThis program measures no time.\n\nArguments:",
                            RATE_TEST_BUILD_FLAGS);
    for (const auto& a : r.arguments) {
        text += " " + a;
    }
    const auto none_if_empty = [](const std::string& s) { return s.empty() ? std::string{"none"} : s; };
    text += std::format("\nMode: {}\nThreads: {}\nVectors: {}\nInputs: {}\nIdentifiers: {}\nGroups: {}\n"
                        "Replicates: {}\nKept cycles: {}\nArms:",
                        r.mode, r.threads, none_if_empty(r.vectors_path), none_if_empty(r.inputs_path),
                        none_if_empty(r.ids_path), none_if_empty(r.groups_path), r.plan.rep.replicates,
                        r.plan.rep.kept_cycles);
    for (const auto a : r.plan.arms) {
        text += std::format(" {}", arms::names[a]);
    }
    text += "\nBlocks:";
    if (!r.plan.blocks) {
        text += " every block";
    }
    for (const auto b : r.plan.blocks.value_or(std::vector<block>{})) {
        text += std::format(" {}", block_name(b));
    }
    text += "\nControl values:\n";
    for (const auto& line : control_lines(r.plan.arms)) {
        text += line;
    }
    text += "Vectors read:\n";
    for (const auto& line : vector_lines(store)) {
        text += line;
    }
    return text + grid_text(r) + "Counts:\n" + counts;
}

} // namespace rate_test
