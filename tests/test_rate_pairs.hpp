// Tests of the second part's binning and pair areas against closed forms, and of the file of records written at
// offsets, on made-up paths only.
//
// A path is an ellipse in the plane of speed and spacing, s = c_s + A_s sin(theta + phi_s) and
// v = c_v + A_v cos(theta + phi_v), traversed once per leader period. The closed integral of the spacing of path a
// against the speed of path b is -pi A_s,a A_v,b cos(phi_s,a - phi_v,b), so the pair area of two such paths, the mean
// of the two orders, and the own area of one are known in closed form. The bins of the binner and the polygon of the
// mean path change these by a relative 1e-5 at 1,000 bins, which the tolerance of 1e-4 covers.
#pragma once

#include "runner.hpp"
#include "test_rate_pieces.hpp"

#include "../src/rate_test/part2.hpp"
#include "../src/rate_test/records.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace car_following::testing {

struct rate_ellipse {
    double c_s, a_s, phi_s, c_v, a_v, phi_v;
};

// The closed integral of the spacing of a against the speed of b over one turn.
[[nodiscard]] constexpr auto rate_cross_exact(const rate_ellipse& a, const rate_ellipse& b) noexcept -> double
{
    return -std::numbers::pi * a.a_s * b.a_v * std::cos(a.phi_s - b.phi_v);
}

// One replicate's bins: three leader periods of 100 s sampled at 0.01 s, of which the binner keeps the third.
[[nodiscard]] inline auto rate_binned(const rate_ellipse& e, const std::size_t n_bins) -> rate::phase_binner<plain>
{
    constexpr auto period = 100.0;
    auto b = rate::phase_binner<plain>{0.0, period, n_bins, 3};
    for (std::size_t i = 0; i < 30000; ++i) {
        const auto t = 0.01 * static_cast<double>(i);
        const auto theta = 2.0 * std::numbers::pi * t / period;
        b.add(t, e.c_s + e.a_s * std::sin(theta + e.phi_s), e.c_v + e.a_v * std::cos(theta + e.phi_v));
    }
    b.finish();
    return b;
}

struct test_rate_pair_areas {
    static constexpr std::string_view name = "rate test: the binning and the pair areas against closed forms";

    static auto run(checker& c) -> void
    {
        const auto paths = std::array{rate_ellipse{20.0, 2.0, std::numbers::pi, 10.0, 0.5, 0.0},
                                      rate_ellipse{25.0, 1.0, 0.4, 12.0, 0.8, 1.9},
                                      rate_ellipse{18.0, 3.0, 2.5, 9.0, 0.3, -0.7}};
        auto mean = rate::mean_paths{};
        for (const auto& e : paths) {
            const auto b = rate_binned(e, 1000);
            c.expect(b.empty_bins() == 0, "no bin of a kept replicate is empty");
            rate::append_path(mean, b.bins());
        }
        const auto table = rate::pair_areas(mean);
        const auto near_rel = [](const double x, const double y) { return std::abs(x - y) <= 1e-4 * std::abs(y); };
        c.expect(table.own[0] > 0.0, "the larger spacing held while speeding up gives a positive own area");
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const auto own = rate_cross_exact(paths[i], paths[i]);
            c.expect(near_rel(table.own[i], own), std::format("own area {}: {} against {}", i, table.own[i], own));
            const auto by_pair = rate::pair_area(mean.spacing_of(i), mean.speed_of(i), mean.spacing_of(i),
                                                 mean.speed_of(i));
            c.expect(by_pair == table.own[i], "the pair area of a path with itself is its closed area");
        }
        auto k = std::size_t{0};
        for (std::size_t i = 0; i < paths.size(); ++i) {
            for (std::size_t j = i + 1; j < paths.size(); ++j) {
                const auto ab = rate_cross_exact(paths[i], paths[j]);
                const auto ba = rate_cross_exact(paths[j], paths[i]);
                c.expect(std::abs(ab - ba) > 0.1, "the two orders differ, so the mean of both is tested");
                c.expect(near_rel(table.pairs[k], 0.5 * (ab + ba)),
                         std::format("pair ({}, {}): {} against {}", i, j, table.pairs[k], 0.5 * (ab + ba)));
                ++k;
            }
        }
        const auto n = static_cast<double>(paths.size());
        const auto own_sum = table.own[0] + table.own[1] + table.own[2];
        const auto from_mean = (n * n * rate::mean_path_area(mean) - own_sum) / (n * (n - 1.0));
        c.expect(std::abs(from_mean - table.area) <= 1e-9 * std::abs(table.area) + 1e-12,
                 "the mean over pairs is N^2 times the mean path's area less the own areas, over N (N - 1)");
        c.expect(std::abs(table.sums[0] - (table.pairs[0] + table.pairs[1])) < 1e-12, "a replicate's sum of pairs");
    }
};

// A bin's mean is the mean over the kept cycles of each cycle's own mean, so a cycle with more samples in a bin weighs
// no more than one with fewer.
struct test_rate_cycles_equal_weight {
    static constexpr std::string_view name = "rate test: each kept cycle has equal weight in a bin's mean";

    static auto run(checker& c) -> void
    {
        auto b = rate::phase_binner<plain>{0.0, 10.0, 10, 4};
        for (std::size_t i = 0; i < 1000; ++i) {
            const auto t = 20.0 + 0.01 * static_cast<double>(i);
            b.add(t, 1.0, 5.0);
        }
        for (std::size_t i = 0; i < 400; ++i) {
            const auto t = 30.0 + 0.025 * static_cast<double>(i);
            b.add(t, 3.0, 7.0);
        }
        b.finish();
        auto paths = rate::mean_paths{};
        rate::append_path(paths, b.bins());
        const auto s = paths.spacing_of(0);
        const auto v = paths.speed_of(0);
        c.expect(std::ranges::all_of(s, [](const double x) { return x == 2.0; })
                     && std::ranges::all_of(v, [](const double x) { return x == 6.0; }),
                 std::format("the mean of the two cycles' means, 2 and 6, in every bin: {} and {}", s[0], v[0]));
        c.expect(b.empty_bins() == 0 && b.bins()[0].n > 100.0, "every bin holds samples of both cycles");
    }
};

struct test_rate_records_file {
    static constexpr std::string_view name = "rate test: records written at their offsets in any order give one file";

    static auto run(checker& c) -> void
    {
        struct small_record {
            std::int32_t job;
            std::int32_t index;
            double value;
        };
        const auto header = rate::header_text<small_record>("test", sizeof(small_record), 6, "");
        c.expect(header.has_value() && header->size() == rate::header_bytes, "the header has its fixed size");
        c.expect(header->find("field value float64 8 8") != std::string::npos, "the header names each field");
        const auto write = [&](const std::filesystem::path& path, const std::array<std::size_t, 3>& order) {
            auto file = rate::record_file{};
            static_cast<void>(file.open(path, *header, sizeof(small_record), 6));
            for (const auto job : order) {
                const auto records = std::array{small_record{static_cast<std::int32_t>(job), 0, 0.5 * double(job)},
                                                small_record{static_cast<std::int32_t>(job), 1, -1.0 * double(job)}};
                static_cast<void>(file.write_at(2 * job, std::as_bytes(std::span{records})));
            }
            static_cast<void>(file.close());
            auto in = std::ifstream(path, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{});
        };
        const auto dir = std::filesystem::temp_directory_path();
        const auto a = write(dir / "rate_test_records_a.bin", {0, 1, 2});
        const auto b = write(dir / "rate_test_records_b.bin", {2, 0, 1});
        c.expect(a.size() == rate::header_bytes + 6 * sizeof(small_record) && a == b,
                 "the bytes do not depend on the order of the jobs");
        std::filesystem::remove(dir / "rate_test_records_a.bin");
        std::filesystem::remove(dir / "rate_test_records_b.bin");
    }
};

} // namespace car_following::testing
