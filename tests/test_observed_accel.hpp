// Tests of the follower's starting acceleration, the starting state of a model with memory. At 10 frames per second it
// is the change of the speed over the first frame, divided by the frame interval. At 30 frames per
// second it is the change over the first three frames, 0.1 s, divided by the single-precision value of 0.1 s, so that a
// file at 30 Hz whose every third frame is a 10 Hz episode starts from the same bits. At 25 frames per second it is the
// change over one frame. An episode too short for its span starts from zero.
#pragma once

#include "runner.hpp"

#include "car_following/episode.hpp"
#include "car_following/observed_accel.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace detail {

// An episode at the given rate whose follower's speed at frame i is speeds[i].
[[nodiscard]] inline auto speed_episode(const std::int32_t rate, const std::vector<float>& speeds) -> Episode
{
    auto ep = Episode{};
    ep.frame_rate = rate;
    ep.format_version = (rate == version_1_frame_rate) ? 1 : 2;
    for (std::size_t i = 0; i < speeds.size(); ++i) {
        ep.frames.push_back(FrameData{.frame_id = static_cast<std::int32_t>(i),
                                      .x_leader = 30.0f,
                                      .v_leader = 10.0f,
                                      .x_follower = 0.0f,
                                      .v_follower = speeds[i],
                                      .s_obs = 25.0f,
                                      .dv_obs = speeds[i] - 10.0f});
    }
    ep.header.n_frames = static_cast<std::int32_t>(speeds.size());
    return ep;
}

[[nodiscard]] inline auto bits(const float x) noexcept -> std::uint32_t
{
    return std::bit_cast<std::uint32_t>(x);
}

} // namespace detail

struct test_initial_accel_rule {
    static constexpr std::string_view name =
        "observed acceleration: the starting state is taken over 0.1 s at 10 and 30 Hz and over one frame at 25 Hz";

    static auto run(checker& c) -> void
    {
        // Speeds with no exact quotient, so that a change of divisor shows in the bits.
        const auto ten = detail::speed_episode(10, {13.1f, 13.37f, 13.9f, 14.2f});
        const auto over_frame_ten = (ten.frames[1].v_follower - ten.frames[0].v_follower) / frame_interval(ten);
        c.expect(detail::bits(observed_initial_accel(ten)) == detail::bits(over_frame_ten),
                 "at 10 Hz the start is the change over one frame over the frame interval");

        // A 30 Hz file whose frames 0, 3, 6 and 9 are the 10 Hz episode's frames, with other speeds in between.
        const auto thirty = detail::speed_episode(30, {13.1f, 12.0f, 15.5f, 13.37f, 11.0f, 16.0f, 13.9f, 9.0f, 18.0f,
                                                       14.2f});
        c.expect(detail::bits(observed_initial_accel(thirty)) == detail::bits(observed_initial_accel(ten)),
                 std::format("at 30 Hz the start has the bits of the 10 Hz episode's: {} and {}",
                             observed_initial_accel(thirty), observed_initial_accel(ten)));
        const auto over_one_frame = (thirty.frames[1].v_follower - thirty.frames[0].v_follower)
                                    / frame_interval(thirty);
        c.expect(observed_initial_accel(thirty) != over_one_frame, "and it is not the change over one frame at 30 Hz");
        const auto over_three = (thirty.frames[3].v_follower - thirty.frames[0].v_follower)
                                / (3.0f * frame_interval(thirty));
        c.note(std::format("dividing by three times 1/30 s in single precision gives {} where the rule gives {}",
                           over_three, observed_initial_accel(thirty)));

        const auto twenty_five = detail::speed_episode(25, {13.1f, 13.37f, 13.9f});
        const auto over_frame = (twenty_five.frames[1].v_follower - twenty_five.frames[0].v_follower)
                                / frame_interval(twenty_five);
        c.expect(detail::bits(observed_initial_accel(twenty_five)) == detail::bits(over_frame),
                 "at 25 Hz the start is the change over one frame");

        c.expect(observed_initial_accel(detail::speed_episode(30, {13.1f, 12.0f, 15.5f})) == 0.0f
                     && observed_initial_accel(detail::speed_episode(10, {13.1f})) == 0.0f,
                 "an episode shorter than its span starts from zero");
        c.expect(initial_accel_frames(10) == 2 && initial_accel_frames(30) == 4 && initial_accel_frames(25) == 2,
                 "the frames an episode needs: two at 10 and 25 Hz, four at 30 Hz");
    }
};

} // namespace car_following::testing
