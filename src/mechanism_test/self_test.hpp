// The self-test, and its tests of the job's rows, of the cells written and of the refusal of an output folder. It
// builds its traces and its episodes in code, and reads and writes no file.
#pragma once

#include "classify.hpp"
#include "files.hpp"
#include "job.hpp"
#include "output.hpp"
#include "scan.hpp"
#include "self_test_cases.hpp"
#include "self_test_replay.hpp"
#include "synthetic.hpp"

#include "car_following/episode.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace mechanism_test {

// ---------------------------------------------------------------------------------------------------------------------
// The job's rows
// ---------------------------------------------------------------------------------------------------------------------

// What the rows of the curves hold: whether they agree with the scan, the jumps of each class, and the restored replays.
struct row_tally {
    bool ok{true};
    std::array<std::size_t, class_names.size()> classes{};
    std::size_t restored{};
};

// The rows of one curve against the scan's own count of jumps and failures on the same curve, and the rule of the
// restoring set.
[[nodiscard]] inline auto curve_tally(const cf::Episode& ep, const std::span<const float> values, const std::size_t k,
                                      const curve_result& c) -> row_tally
{
    const auto y = curve_objectives(ep, values, k);
    auto tally = row_tally{.ok = c.rows.size() == count_jumps(y) && c.failure_changes == count_failure_changes(y)};
    for (const auto& j : c.rows) {
        // In place: the tally of the rows.
        ++tally.classes[std::to_underlying(j.cls.cls)];
        tally.ok = tally.ok && j.restored.has_value() == in_causal_set(j.cls, k) && same_float(j.objective_hi, y[j.index])
                   && same_float(j.objective_lo, y[j.index - 1]) && j.cls.first_step.has_value();
        tally.restored += j.restored ? 1 : 0;
    }
    return tally;
}

[[nodiscard]] inline auto split_commas(const std::string_view line) -> std::vector<std::string_view>
{
    return line | std::views::split(',')
           | std::views::transform([](const auto r) { return std::string_view{r.begin(), r.end()}; })
           | std::ranges::to<std::vector>();
}

// The lines of a file that are not empty, and whether each has the given number of cells.
[[nodiscard]] inline auto line_cells(const std::string_view text, const std::size_t cells) -> std::pair<std::size_t, bool>
{
    const auto lines = text | std::views::split('\n') | std::views::transform([](const auto r) {
                           return std::string_view{r.begin(), r.end()};
                       })
                       | std::views::filter([](const std::string_view s) { return !s.empty(); })
                       | std::ranges::to<std::vector>();
    return {lines.size(), std::ranges::all_of(lines, [cells](const std::string_view s) {
                return split_commas(s).size() == cells;
            })};
}

// The rows of the job against the scan's own count of jumps on the same curve, the rule for the restored replay, and
// the number of cells in every line of the file of jumps.
[[nodiscard]] inline auto test_job_rows(const std::span<const cf::Episode> eps, const test_job& job) -> test_result
{
    const auto values = make_grids(test_base);
    const auto total = std::ranges::fold_left(curves_in_order(eps.size()), row_tally{}, [&](row_tally t, const auto es) {
        const auto [e, s] = es;
        const auto c = curve_tally(eps[e], values[s], step_counts[s], job.jumps[e][s]);
        return row_tally{t.ok && c.ok,
                         {t.classes[0] + c.classes[0], t.classes[1] + c.classes[1], t.classes[2] + c.classes[2]},
                         t.restored + c.restored};
    });
    const auto cells = static_cast<std::size_t>(std::ranges::count(csv_header<jump_record>, ',')) + 1;
    const auto [lines, cells_ok] = line_cells(job.jumps_csv, cells);
    const auto rows = total.classes[0] + total.classes[1] + total.classes[2];
    return {"the job's rows are the scan's jumps, each with a first difference, and every line has the header's cells",
            total.ok && cells_ok && lines == rows + 1,
            std::format("{} jumps on the synthetic episodes: {} visits, {} re-timings, {} other; {} restored replays; {} "
                        "cells per line",
                        rows, total.classes[0], total.classes[1], total.classes[2], total.restored, cells)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The cells and the output folder
// ---------------------------------------------------------------------------------------------------------------------

// The text of the largest float, which a restored objective that is a failure is written as. The analysis's own test
// reads the same text as a failure.
inline constexpr std::string_view failure_text = "3.4028234663852886e+38";

[[nodiscard]] inline auto parse_float(const std::string_view s) -> std::optional<float>
{
    auto x = 0.0f;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), x);
    return (ec == std::errc{} && end == s.data() + s.size()) ? std::optional{x} : std::nullopt;
}

[[nodiscard]] inline auto restored_cell(const float x) -> std::string
{
    return cell(failure_as_largest(x));
}

// A restored objective that is not finite, or is the largest float, is written as the largest float, alone and as the
// last cell of a row of the file of jumps. A finite one is written as it is.
[[nodiscard]] inline auto test_restored_cell() -> test_result
{
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto largest = std::numeric_limits<float>::max();
    const auto cells = restored_cell(inf) == failure_text && restored_cell(-inf) == failure_text
                       && restored_cell(nan) == failure_text && restored_cell(-nan) == failure_text
                       && restored_cell(largest) == failure_text && restored_cell(-1.5f) == "-1.5";
    const auto read_back = parse_float(failure_text);
    const auto p = make_visit_pair(-1.0f, 0.3f);
    const auto row_with = [&](const std::optional<float> restored) {
        return jump_line(26, 16, jump_row{7, -0.5f, -0.25f, 1.0f, 2.0f, classify(p.stay, p.visitor, 4, test_cc7),
                                          restored});
    };
    const auto lines = row_with(nan).ends_with(std::format(",{}\n", failure_text)) && row_with(1.25f).ends_with(",1.25\n")
                       && row_with(std::nullopt).ends_with(",\n");
    return {"a restored objective that is a failure is written as the largest float",
            cells && lines && read_back && *read_back == largest, std::format("the text is {}", restored_cell(nan))};
}

[[nodiscard]] inline auto test_refusals() -> test_result
{
    const auto none = [](const fs::path&) { return false; };
    const auto has_record = [](const fs::path& p) { return p.filename() == fs::path{record_file}; };
    const auto ok = !refusal_reason(fs::path{"somewhere"}, none).has_value()
                    && refusal_reason(fs::path{"somewhere"}, has_record).has_value();
    return {"an output folder that holds an output is refused", ok, ""};
}

// ---------------------------------------------------------------------------------------------------------------------
// All the tests
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto job_tests(const std::span<const cf::Episode> eps) -> std::vector<test_result>
{
    const auto one = run_test_job(eps, 1);
    const auto four = run_test_job(eps, 4);
    if (!one || !four) {
        return {{"the job runs on the synthetic episodes", false, (!one ? one.error() : four.error()).message}};
    }
    return {test_thread_independence(*one, *four), test_job_rows(eps, *one)};
}

[[nodiscard]] inline auto run_self_tests() -> int
{
    const auto eps = synthetic_episodes();
    auto results = std::vector<test_result>{
        test_latch(),
        test_cases("the classes of a visit", visit_cases()),
        test_cases("the reset set and the restoring set", set_cases()),
        test_cases("the classes of a moved entry", entry_cases()),
        test_cases("the classes of a moved exit", exit_cases()),
        test_cases("the class other", other_cases()),
        test_floor(),
        test_replay(eps),
        test_restore(eps),
        test_restored_cell(),
        test_refusals(),
    };
    std::ranges::move(job_tests(eps), std::back_inserter(results));
    for (const auto& r : results) {
        std::println("{}: {}{}{}", r.pass ? "pass" : "FAIL", r.name, r.detail.empty() ? "" : ": ", r.detail);
    }
    const auto failed = static_cast<std::size_t>(std::ranges::count_if(results, [](const test_result& r) { return !r.pass; }));
    std::println("{} of {} self-tests passed.", results.size() - failed, results.size());
    return failed == 0 ? 0 : 1;
}

} // namespace mechanism_test
