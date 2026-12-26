// Tests of the delay buffer: its reads at a delay of zero, below one step and at whole numbers of steps, its seeding,
// and when a model with a delay pushes its stimulus.
#pragma once

#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/delay_buffer.hpp"
#include "car_following/episode.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/gazis_herman_rothery.hpp"
#include "car_following/settings.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <string_view>

namespace car_following::testing {

struct test_delay_buffer_reads {
    static constexpr std::string_view name = "delay buffer: T = 0, T below a step, T a whole number of steps, seeding";

    struct sample {
        float a;
        float b;
    };

    static auto run(checker& c) -> void
    {
        auto seeded = delay_buffer<sample, 16>{};
        seeded.push({7.0f, -7.0f});
        c.expect(seeded.at(9.5f).a == 7.0f && seeded.at(9.5f).b == -7.0f, "the first push holds before the start");
        auto buffer = delay_buffer<sample, 16>{};
        for (std::size_t k = 0; k < 40; ++k) {
            buffer.push({static_cast<float>(k), 2.0f * static_cast<float>(k)});
        }
        c.expect(buffer.at(0.0f).a == 39.0f && buffer.at(0.0f).b == 78.0f, "T = 0 reads the newest state exactly");
        c.expect_near(buffer.at(0.25f).a, 38.75, 1e-6, "T a quarter step back");
        c.expect_near(buffer.at(0.25f).b, 77.5, 1e-5, "T a quarter step back, second member");
        for (const auto rate : frame_rates) {
            const auto dt = frame_interval_at<float>(rate);
            for (const auto steps : {1, 3, 7, 14}) {
                const auto h = dt / 4.0f;
                const auto T = static_cast<float>(steps) * dt / 4.0f;
                const auto expected = 39.0 - steps;
                c.expect_near(buffer.at(T / h).a, expected, 1e-4,
                              std::format("T = {} whole steps at {} frames per second", steps, rate));
            }
        }
        c.expect(buffer.at(14.0f).a == 25.0f, "the farthest step the buffer can read");
    }
};

struct test_delay_push_timing {
    static constexpr std::string_view name = "delay buffer: the stimulus is pushed before it is read";

    static auto run(checker& c) -> void
    {
        for (const auto rate : frame_rates) {
            run_at(c, frame_interval_at<float>(rate));
        }
    }

    static auto run_at(checker& c, const float h) -> void
    {
        using ghr = gazis_herman_rothery;
        constexpr auto dvs = std::array{-1.0f, -2.0f, -3.0f, -4.0f, -5.0f};
        for (const auto T : {0.0f, h, 2.0f * h}) {
            const auto p = gazis_herman_rothery_params<float>{.lambda = 1.0f, .m = 0.0f, .l = 0.0f, .T = T};
            auto st = ghr::initial_state(Episode{}, 0.0f);
            auto counts = guard_counts<ghr::guard_kind>{};
            const auto lag = static_cast<std::size_t>(T / h + 0.5f);
            for (std::size_t k = 0; k < dvs.size(); ++k) {
                const auto a = ghr::step<plain>(20.0f, dvs[k], 10.0f, st, p, h, counts);
                const auto expected = -dvs[k >= lag ? k - lag : 0];
                c.expect_near(a, expected, 1e-5, std::format("T = {} steps, step {}, frame interval {}", lag, k, h));
            }
        }
    }
};

} // namespace car_following::testing
