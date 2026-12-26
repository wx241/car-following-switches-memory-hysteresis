// The controls of the refinement test: a made-up model whose exponents are known from its construction, the design
// that scans it, and the made-up episodes it runs on.
//
// The model reads one parameter, cc4, as the time at which a switch acts, and ignores the gap and the speeds. It counts
// its own steps, so the time of step i is i h for the step h the replay gives. Before the switch it returns plus or
// minus a small acceleration, the sign changing at every step. After the switch it returns zero with the memory off,
// and with the memory on it returns the value it stored at its last step before the switch.
//
// Moving cc4 across the time of one step moves that step across the switch, and changes nothing else.
// - With the memory off, the acceleration of that one step changes by the amplitude, so the speed changes by the
//   amplitude times h for the rest of the episode. Each jump of the score is of the order of h, so the median and the
//   largest jump shrink like 1/k, and their sum keeps its size.
// - With the memory on, the stored value changes sign, and the changed value acts for the rest of the episode. Each
//   jump keeps its size as h shrinks, so the median and the largest jump keep their size, and their sum grows like k.
// With either setting of the memory, refining by k makes k times as many steps fall in the range of switch times, so
// the number of jumps grows like k. The known exponents are those of known_exponents below. They hold at first order
// in h; the self-test checks the fitted exponents against them within control_tolerance.
//
// Under the score on the spacing, the root mean squared error is a sum in single precision over every frame. With the
// memory off its jumps, of the order of h, come within a few units of its last place at 16 steps per frame, which
// distorts the median, the 90th percentile, the largest and the sum. So under that score only the number of jumps has
// a known exponent with the memory off.
#pragma once

#include "refine_test_core.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/model.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/reflect.hpp"
#include "car_following/settings.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace refine {

// ---------------------------------------------------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------------------------------------------------

struct control_switch {
    template <class V>
    using params = cf::w99_sumo::params<V>;
    static constexpr std::string_view name = "ControlSwitch";

    // The acceleration before the switch, in m/s^2, and the switch times at the two ends of cc4's box, in seconds.
    static constexpr float amplitude = 0.05f;
    static constexpr float first_time = 1.0f;
    static constexpr float last_time = 5.0f;

    // The place of cc4 among the parameters.
    static constexpr std::size_t time_param = 4;

    // The value stored at the last step before the switch, and the number of steps taken.
    struct state {
        float held;
        std::uint32_t steps;
    };

    [[nodiscard]] static auto initial_state([[maybe_unused]] const float a0) noexcept -> state
    {
        return {0.0f, 0};
    }

    // The switch time for a value x of cc4: linear in x, from first_time at the box's lower end to last_time at its
    // upper end.
    [[nodiscard]] static constexpr auto switch_time(const float x) noexcept -> float
    {
        constexpr auto box = cf::parameter_bounds<params>[time_param];
        constexpr auto rate = (last_time - first_time) / (box.upper - box.lower);
        return first_time + (x - box.lower) * rate;
    }

    template <cf::comparison_policy C>
    [[nodiscard]] static auto step([[maybe_unused]] const float gap, [[maybe_unused]] const float dv,
                                   [[maybe_unused]] const float speed, [[maybe_unused]] const float v_leader,
                                   [[maybe_unused]] const float a_leader, state& st, const params<float>& p,
                                   const cf::settings& s, const float step_dt) noexcept -> float
    {
        const auto t = static_cast<float>(st.steps) * step_dt;
        const auto sign = (st.steps % 2u == 0u) ? 1.0f : -1.0f;
        ++st.steps;
        if (C::lt(t, switch_time(p.cc4))) {
            st.held = sign * amplitude;
            return st.held;
        }
        return s.w99_sumo_memoryless ? 0.0f : st.held;
    }
};

static_assert(cf::stateful_model<control_switch> && !cf::stateless_model<control_switch>);
static_assert(cf::parameter_names<control_switch::params>[control_switch::time_param] == "cc4");
static_assert(control_switch::switch_time(cf::parameter_bounds<control_switch::params>[4].lower) == 1.0f);

// ---------------------------------------------------------------------------------------------------------------------
// The design and the known exponents
// ---------------------------------------------------------------------------------------------------------------------

// The controls of design D: cc4 in the main arm, with D's scores. Both arms name the control model, so that the arm
// indexes the list as in the other designs.
template <curve_design D>
struct control_design {
    static constexpr std::string_view name = "control";
    static constexpr std::array param_slots{std::size_t{1}};
    static constexpr std::array arms{Arm::main};
    static constexpr auto scores = D::scores;
    using models = model_list<control_switch, control_switch>;
};

static_assert(curve_design<control_design<refinement_design>>);
static_assert(curve_keys<control_design<refinement_design>>[0].param().name == "cc4");

// A statistic of the nonzero changes of a curve: their number, their median, their 90th percentile, their largest and
// their sum.
enum class Statistic : std::uint8_t { count, median, q90, largest, sum };

struct KnownExponent {
    Score score;
    Memory memory;
    Statistic statistic;
    double value;
};

inline constexpr std::array known_exponents{
    KnownExponent{Score::speed, Memory::off, Statistic::count, 1.0},
    KnownExponent{Score::speed, Memory::off, Statistic::median, -1.0},
    KnownExponent{Score::speed, Memory::off, Statistic::q90, -1.0},
    KnownExponent{Score::speed, Memory::off, Statistic::largest, -1.0},
    KnownExponent{Score::speed, Memory::off, Statistic::sum, 0.0},
    KnownExponent{Score::speed, Memory::on, Statistic::count, 1.0},
    KnownExponent{Score::speed, Memory::on, Statistic::median, 0.0},
    KnownExponent{Score::speed, Memory::on, Statistic::q90, 0.0},
    KnownExponent{Score::speed, Memory::on, Statistic::largest, 0.0},
    KnownExponent{Score::speed, Memory::on, Statistic::sum, 1.0},
    KnownExponent{Score::spacing, Memory::off, Statistic::count, 1.0},
    KnownExponent{Score::spacing, Memory::on, Statistic::count, 1.0},
    KnownExponent{Score::spacing, Memory::on, Statistic::median, 0.0},
    KnownExponent{Score::spacing, Memory::on, Statistic::q90, 0.0},
    KnownExponent{Score::spacing, Memory::on, Statistic::largest, 0.0},
    KnownExponent{Score::spacing, Memory::on, Statistic::sum, 1.0},
};

// The largest distance the self-test accepts between a control's fitted exponent and its known value. The known value
// holds at first order in the step, and this bound on the correction is a convention of the test.
inline constexpr double control_tolerance = 0.05;

// ---------------------------------------------------------------------------------------------------------------------
// The made-up episodes
// ---------------------------------------------------------------------------------------------------------------------

// A control episode: the leader drives at a constant speed, and the recorded follower speeds up from its starting
// speed at a constant rate, so the simulated follower, which stays near its starting speed, falls behind the record.
// The count of frames is that at 10 frames per second; at another rate the episode lasts as long, with
// (n - 1) r / 10 + 1 frames.
struct ControlSpec {
    std::int32_t id;
    std::int32_t n_frames;
    double ramp;  // the recorded follower's acceleration, in m/s^2
};

inline constexpr std::array control_specs{
    ControlSpec{0, 150, 0.05}, ControlSpec{1, 200, 0.10}, ControlSpec{2, 250, 0.15}, ControlSpec{3, 300, 0.08},
    ControlSpec{4, 180, 0.12}, ControlSpec{5, 220, 0.06}, ControlSpec{6, 280, 0.09}, ControlSpec{7, 360, 0.04},
};

inline constexpr double control_leader_speed = 15.0;
inline constexpr double control_follower_speed = 12.0;
inline constexpr double control_first_gap = 40.0;
inline constexpr double control_length = 4.5;

// The frame k of a control episode at a frame rate, with every value computed in double and recorded in float. At
// 10 frames per second the interval 1 / 10 in double is the double nearest 0.1, so the frames are those of 0.1 k.
[[nodiscard]] inline auto control_frame(const ControlSpec& c, const std::int32_t k, const std::int32_t rate) noexcept
    -> cf::FrameData
{
    const auto t = cf::frame_interval_at<double>(rate) * static_cast<double>(k);
    const auto x_leader = control_first_gap + control_length + control_leader_speed * t;
    const auto x_follower = control_follower_speed * t + 0.5 * c.ramp * t * t;
    const auto v_follower = control_follower_speed + c.ramp * t;
    return {k,
            static_cast<float>(x_leader),
            static_cast<float>(control_leader_speed),
            static_cast<float>(x_follower),
            static_cast<float>(v_follower),
            static_cast<float>(x_leader - x_follower - control_length),
            static_cast<float>(v_follower - control_leader_speed)};
}

[[nodiscard]] inline auto control_episode(const ControlSpec& c, const std::int32_t rate) -> Episode
{
    const auto n = (c.n_frames - 1) * (rate / scoring_rate) + 1;
    auto ep = Episode{};
    ep.header = cf::EpisodeHeader{.episode_id = c.id,
                                  .n_frames = n,
                                  .L_leader = static_cast<float>(control_length),
                                  .L_follower = static_cast<float>(control_length)};
    ep.frames = std::views::iota(std::int32_t{0}, n)
                | std::views::transform([&c, rate](const std::int32_t k) { return control_frame(c, k, rate); })
                | std::ranges::to<std::vector>();
    ep.frame_rate = rate;
    ep.format_version = (rate == cf::version_1_frame_rate) ? 1 : 2;
    return ep;
}

// The control episodes at a frame rate of the run.
[[nodiscard]] inline auto control_episodes(const std::int32_t rate) -> std::vector<Episode>
{
    return control_specs | std::views::transform([rate](const ControlSpec& c) { return control_episode(c, rate); })
           | std::ranges::to<std::vector>();
}

} // namespace refine
