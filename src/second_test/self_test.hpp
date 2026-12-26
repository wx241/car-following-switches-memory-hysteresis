// The self-test of the transversality test, part two: the quantities on made-up traces, the inputs and arguments, the
// loop against the library's replay, the straddling pair and the job; and the runner of every test.
#pragma once

#include "arms.hpp"
#include "data.hpp"
#include "following.hpp"
#include "job.hpp"
#include "phases.hpp"
#include "stats.hpp"
#include "synthetic.hpp"
#include "tables.hpp"
#include "tests.hpp"
#include "trace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace second_test {

// ---------------------------------------------------------------------------------------------------------------------
// The classes of crossing, the near misses and the margin on a made-up trace
// ---------------------------------------------------------------------------------------------------------------------

// A trace with the scanned value at zero, so that the gated quantity is minus the flip value. A gated quantity that is
// not a number marks a sub-step without a flip value. The regime is closing where the comparison holds, following where
// it does not, and free without a flip value.
[[nodiscard]] inline auto made_up_trace(const std::span<const double> g) -> std::vector<SubStep>
{
    return g | std::views::transform([](const double v) {
               if (std::isnan(v)) {
                   return SubStep{0.0f, std::numeric_limits<float>::quiet_NaN(), w99_free, no_side, Part::none};
               }
               const auto holds = v >= 0.0;
               return SubStep{0.0f, static_cast<float>(-v), holds ? w99_closing : w99_following,
                              static_cast<std::int8_t>(holds ? 1 : 0), Part::none};
           })
           | std::ranges::to<std::vector>();
}

inline constexpr auto nan_d = std::numeric_limits<double>::quiet_NaN();

// Crossings at 2 (transversal), 5 (returning), 6 (pushed back) and 11 (unclassified, no side after).
inline constexpr std::array<double, 15> made_up_g{-3, -1, 1, 2, 0.5, -0.5, 0.5, 0.25, nan_d, -1, -1.25, 1, nan_d, -2, -2};

[[nodiscard]] inline auto near_one(const std::vector<double>& r, const double want) -> bool
{
    return r.size() == 1 && std::abs(r[0] - want) < 1e-9;
}

[[nodiscard]] inline auto test_classes() -> TestResult
{
    const auto s = made_up_trace(made_up_g);
    const auto one = replay_stats(s, 0.0f, 1);
    const auto two = replay_stats(s, 0.0f, 2);
    auto parts = s;
    parts[1].part = Part::gap;
    const auto mixed = replay_stats(parts, 0.0f, 1);
    const auto classes_ok = one.crossings == 4 && one.classes == std::array<std::size_t, 4>{1, 1, 1, 1};
    const auto k1_ok = one.near_misses == 3 && one.margin == 0.25 && one.last_event == 10 && near_one(one.rates, 10.0);
    const auto k2_ok = two.near_misses == 0 && two.margin == 1.0 && two.last_event == 6 && near_one(two.rates, 20.0);
    const auto regimes_ok = one.regime_changes == 8 && one.regime_pairs[w99_following * max_regimes + w99_closing] == 3
                            && one.regime_pairs[w99_closing * max_regimes + w99_following] == 1
                            && one.regime_pairs[w99_closing * max_regimes + w99_free] == 2
                            && one.regime_pairs[w99_free * max_regimes + w99_following] == 2;
    const auto parts_ok = mixed.classes == std::array<std::size_t, 4>{0, 1, 1, 2} && mixed.sided == 13 && mixed.no_flip == 2;
    // A crossing at sub-step 2 whose change after is exactly zero is unclassified, has no rate and is not an event. At
    // k 2 no other sub-step is far enough from the crossing to be a near miss.
    const auto flat = replay_stats(made_up_trace(std::array<double, 5>{-2, -1, 1, 1, 2}), 0.0f, 2);
    const auto zero_ok = flat.crossings == 1 && flat.classes == std::array<std::size_t, 4>{0, 0, 0, 1}
                         && flat.rates.empty() && flat.last_event == -1 && flat.near_misses == 0;
    return {"classes, rates, near misses, margins and regime changes on a made-up trace",
            classes_ok && k1_ok && k2_ok && regimes_ok && parts_ok && zero_ok,
            std::format("classes {} {} {} {}; at k 1 {} near misses, margin {}, last event {}; at k 2 {} near misses, "
                        "margin {}; {} regime changes; with a part changed, classes {} {} {} {}",
                        one.classes[0], one.classes[1], one.classes[2], one.classes[3], one.near_misses,
                        one.margin.value_or(-1.0), one.last_event, two.near_misses, two.margin.value_or(-1.0),
                        one.regime_changes, mixed.classes[0], mixed.classes[1], mixed.classes[2], mixed.classes[3])};
}

[[nodiscard]] inline auto test_quantiles() -> TestResult
{
    const auto ramp = [](const std::size_t n) {
        return std::views::iota(std::size_t{1}, n + 1)
               | std::views::transform([](const std::size_t i) { return static_cast<double>(i); })
               | std::ranges::to<std::vector>();
    };
    const auto pass = percentile5_sorted(ramp(1)) == 1.0 && percentile5_sorted(ramp(20)) == 1.0
                      && percentile5_sorted(ramp(21)) == 2.0 && percentile5_sorted(ramp(40)) == 2.0
                      && percentile5_sorted(ramp(41)) == 3.0 && median_sorted(ramp(4)) == 2.5
                      && median_sorted(ramp(5)) == 3.0 && !median_sorted({}) && !percentile5_sorted({});
    return {"5th percentile and median", pass, ""};
}

// ---------------------------------------------------------------------------------------------------------------------
// Part three on a made-up trace
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto made_up_following() -> std::vector<SubStep>
{
    constexpr auto other = w99_free;
    constexpr auto f = w99_following;
    constexpr auto regimes = std::array<Regime, 10>{other, f, f, f, f, f, other, f, f, other};
    constexpr auto dvs = std::array{0.0f, 1.0f, 0.5f, -0.2f, 0.1f, 0.3f, 0.0f, -1.0f, -2.0f, 0.0f};
    return std::views::zip(regimes, dvs) | std::views::transform([](const auto& rd) {
               const auto [regime, dv] = rd;
               return SubStep{dv, 0.0f, regime, 0, Part::none};
           })
           | std::ranges::to<std::vector>();
}

[[nodiscard]] inline auto test_following() -> TestResult
{
    const auto s = made_up_following();
    auto fast = std::vector<bool>(10, false);
    fast[5] = true;
    const auto r = following_stats(s, 1, fast, true);
    const auto d = [](const float x) { return static_cast<double>(x); };
    const auto counts_ok = r.following == 7 && r.following_pairs == 5 && r.sign_changes == 2 && r.regime_changes == 4
                           && r.fast_leader_following == 1 && r.stays.size() == 2 && r.stays_one_frame == 2;
    const auto stay_ok = r.stays[0].start == 1 && r.stays[0].length == 5 && r.stays[0].sign_changes == 2
                         && r.stays[0].settled == 2 && r.stays[0].unconditioned == 3
                         && r.stays[0].settled_peak == d(0.2f) && r.stays[0].unconditioned_peak == d(0.3f)
                         && r.stays[1].settled == 0 && !r.stays[1].settled_peak;
    const auto medians_ok = r.settled_amplitude == (d(0.2f) + d(0.1f)) / 2.0 && r.unconditioned_amplitude == d(0.2f)
                            && r.settled_peak == d(0.2f) && r.median_stay_seconds
                            && std::abs(*r.median_stay_seconds - 0.35) < 1e-7;
    const auto idm = following_stats(s, 1, fast, false);
    const auto idm_ok = idm.following == 0 && idm.stays.empty() && idm.regime_changes == 4;
    return {"following stays, sign changes and settled amplitudes on a made-up trace",
            counts_ok && stay_ok && medians_ok && idm_ok,
            std::format("{} following, {} pairs, {} sign changes, {} stays, settled amplitude {}, peak {}", r.following,
                        r.following_pairs, r.sign_changes, r.stays.size(), r.settled_amplitude.value_or(-1.0),
                        r.settled_peak.value_or(-1.0))};
}

// ---------------------------------------------------------------------------------------------------------------------
// The list of straddling values, the output folder and the arguments
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto test_straddle_parsing() -> TestResult
{
    const auto head = std::string{straddle_header} + "\r\n";
    const auto good = parse_straddle_text(head + "26,10,11,123.5,124.25\r\n52,0,1,-3,4\n");
    const auto refused = [&](const std::string_view line) { return !parse_straddle_text(head + std::string{line} + "\n"); };
    const auto good_ok = good && good->size() == 2 && (*good)[0].objective_hi == 124.25f && (*good)[1].index_hi == 1;
    const auto bad_ok = refused("-26,10,11,1,2") && refused("26,10,12,1,2") && refused("26,128000,128001,1,2")
                        && refused("26,10,11,0.1,2") && refused("26,10,11,inf,2") && refused("26,10,11,1")
                        && !parse_straddle_text(head + "52,0,1,1,2\n26,0,1,1,2\n")
                        && !parse_straddle_text("episode,x\n26,0,1,1,2\n");
    const auto empty = parse_straddle_text(head);
    const auto empty_ok = empty && empty->empty();
    return {"list of straddling values parsed, bad lists refused, and a list of any length accepted",
            good_ok && bad_ok && empty_ok,
            std::format("good list read {}, bad lists refused {}, empty list read {}", yes_no(good_ok), yes_no(bad_ok),
                        yes_no(empty_ok))};
}

[[nodiscard]] inline auto test_refusals() -> TestResult
{
    const auto none = [](const fs::path&) { return false; };
    const auto has_replays = [](const fs::path& p) { return p.filename() == replays_file; };
    const auto existing = refusal_reason(fs::path{"C:/somewhere/output-second"}, has_replays);
    const auto clean = refusal_reason(fs::path{"C:/somewhere/output-second"}, none);
    return {"output folder refused when an output file exists", existing.has_value() && !clean.has_value(),
            std::format("existing file refused {}, clean folder accepted {}", yes_no(existing.has_value()),
                        yes_no(!clean.has_value()))};
}

[[nodiscard]] inline auto parses(const std::initializer_list<std::string_view> args) -> bool
{
    return parse_args(std::vector<std::string_view>(args)).has_value();
}

[[nodiscard]] inline auto test_args() -> TestResult
{
    const auto run = parse_args(std::vector<std::string_view>{"--out-dir", "o", "--straddle-file", "s", "--episode-ids",
                                                              "i", "--episodes-dir", "e"});
    const auto default_ok = run && std::get<RunArgs>(*run).threads == default_threads
                            && std::get<RunArgs>(*run).straddle_file == fs::path{"s"}
                            && std::get<RunArgs>(*run).episode_ids_file == fs::path{"i"};
    const auto with = [](const std::initializer_list<std::string_view> rest) {
        auto words = std::vector<std::string_view>{"--episodes-dir", "e", "--episode-ids", "i"};
        words.append_range(rest);
        return parse_args(words).has_value();
    };
    const auto refused =
        !parses({}) && !with({"--out-dir", "o"})
        && !parses({"--episodes-dir", "e", "--straddle-file", "s", "--out-dir", "o"})
        && !with({"--straddle-file", "s", "--out-dir", "o", "--threads", "0"})
        && !with({"--straddle-file", "s", "--out-dir", "o", "--threads", "65"})
        && !with({"--straddle-file", "s", "--straddle-file", "t", "--out-dir", "o"})
        && !with({"--episode-ids", "j", "--straddle-file", "s", "--out-dir", "o"})
        && !with({"--straddle-file", "s", "--out-dir"}) && !parses({"--self-test", "x"})
        && !parses({"--scoring-stride", "x"});
    const auto self = parses({"--self-test"}) && parses({"--scoring-stride"});
    return {"arguments", default_ok && refused && self,
            std::format("defaults {}, bad arguments refused {}, self-test {}", yes_no(default_ok), yes_no(refused),
                        yes_no(self))};
}

} // namespace second_test
