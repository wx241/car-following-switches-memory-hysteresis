// The shared vocabulary of the test of equilibria and hysteresis: the carried types, the leader's samples, what a
// model's step receives and returns, the starting state of a model with memory, and orderings through the comparison
// policy.
//
// The loop is a template on the type it carries, float or double. It forms the gap and the speed difference in that
// type and passes them, the speed, the leader's speed and acceleration, and the sub-step to the library's kernels as
// single-precision values. The models written for this test compute in the carried type.
#pragma once

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/model.hpp"
#include "car_following/position.hpp"
#include "car_following/settings.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <source_location>
#include <string>
#include <utility>

namespace rate_test {

namespace cf = car_following;
namespace fs = std::filesystem;

using error = std::string;
template <class T>
using result = std::expected<T, error>;

template <class T>
concept carried = std::same_as<T, float> || std::same_as<T, double>;

// The test runs at 10 frames per second. A frame is 0.1 s, so k steps per frame is a step of 0.1 / k s. Every frame
// interval of the program comes from this rate, through the library's frame_interval_at.
inline constexpr std::int32_t frames_per_second = 10;
inline constexpr std::size_t max_substeps = 64;
inline constexpr double frame_seconds = cf::frame_interval_at<double>(frames_per_second);
inline constexpr float frame_seconds_float = cf::frame_interval_at<float>(frames_per_second);

// The step of the double instance, the frame interval over k in double, and of the float instance, the library's
// float frame interval over k. The sub-step passed to the kernels is the float one in both, since the double step
// rounded to float equals the float step for every k of the program, a power of two.
template <carried T>
[[nodiscard]] constexpr auto step_of(const std::size_t k) noexcept -> T
{
    if constexpr (std::same_as<T, double>) {
        return frame_seconds / static_cast<double>(k);
    } else {
        return frame_seconds_float / static_cast<float>(k);
    }
}

[[nodiscard]] constexpr auto kernel_step(const std::size_t k) noexcept -> float
{
    return frame_seconds_float / static_cast<float>(k);
}

static_assert([] consteval {
    for (std::size_t k = 1; k <= max_substeps; k *= 2) {
        if (static_cast<float>(step_of<double>(k)) != step_of<float>(k)) {
            return false;
        }
    }
    return true;
}());

// The number of steps in a span of whole seconds at k steps per frame.
[[nodiscard]] constexpr auto steps_in(const std::size_t seconds, const std::size_t k) noexcept -> std::size_t
{
    return seconds * static_cast<std::size_t>(frames_per_second) * k;
}

// The leader at one sample: time and speed in the carried type, position in the library's type for positions, which
// is double in both instances, and the acceleration the kernels read, which belongs to the step that starts at this
// sample.
template <carried T>
struct leader_sample {
    T t;
    cf::position x;
    T v;
    float a;
};

// What a model's step receives: the state at the start of the step, the step's two lengths, and the leader at the
// step's end, which a model that sets its own position reads.
template <carried T>
struct step_inputs {
    T gap;
    T dv;  // the follower's speed less the leader's
    T speed;
    T v_leader;
    float a_leader;
    float h;  // the sub-step the kernels receive
    T dt;     // the step the loop integrates with
    leader_sample<T> next;
};

// The regime a step took: a Wiedemann 99 regime, or none for a model without regimes.
using regime_code = std::uint8_t;
inline constexpr regime_code no_regime = 4;
inline constexpr regime_code emergency_regime = std::to_underlying(cf::w99_regime::emergency);

// How a model enters the loop: by an acceleration, by setting its speed, or by setting its position and speed.
enum class model_kind : std::uint8_t { acceleration, speed, position };

// What a step returns: the acceleration, or the new speed, and for a model that sets its position, the new position.
template <carried T>
struct step_result {
    T value;
    T position;
    regime_code regime;
};

// The starting state of a model with memory: none, the stored value at -cc7 or +cc7, or a given value, which the
// check of the build takes from the recorded follower's first acceleration.
struct memory_start {
    enum class kind : std::uint8_t { none, negative, positive, value };
    kind which = kind::none;
    float value = 0.0f;

    // -1, +1 or 0, as the output files write it.
    [[nodiscard]] constexpr auto sign() const noexcept -> int
    {
        if (which == kind::negative) {
            return -1;
        }
        if (which == kind::positive) {
            return 1;
        }
        return 0;
    }
};

// The stored value a start gives a model whose memory holds an acceleration: -cc7, +cc7 or the given value.
[[nodiscard]] constexpr auto stored_value(const memory_start& m, const float cc7) noexcept -> float
{
    if (m.which == memory_start::kind::value) {
        return m.value;
    }
    if (m.which == memory_start::kind::positive) {
        return cc7;
    }
    return -cc7;
}

// The larger and the smaller of two values by the rules of std::max and std::min, through the comparison policy.
template <cf::comparison_policy C, class T>
[[nodiscard]] constexpr auto larger(const T a, const T b,
                                    const std::source_location where = std::source_location::current()) noexcept -> T
{
    return C::lt(a, b, where) ? b : a;
}

template <cf::comparison_policy C, class T>
[[nodiscard]] constexpr auto smaller(const T a, const T b,
                                     const std::source_location where = std::source_location::current()) noexcept -> T
{
    return C::lt(b, a, where) ? b : a;
}

template <cf::comparison_policy C, class T>
[[nodiscard]] constexpr auto clamped(const T x, const T lo, const T hi,
                                     const std::source_location where = std::source_location::current()) noexcept -> T
{
    return smaller<C>(larger<C>(x, lo, where), hi, where);
}

} // namespace rate_test
