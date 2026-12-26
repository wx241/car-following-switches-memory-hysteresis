// The library of the experiment on rules that share one band of spacings: a shared library with a C interface through
// which Python simulates the rules of spacing_band.hpp, evaluates the objective of a calibration with its gradient, and
// measures the area of a hysteresis loop.
//
// A rule is given by its code, its place in the enumeration `rule`. A parameter vector holds four doubles, s0, T1, w and
// the fourth parameter of the rule. An episode is given by its place in the list that bl_load took.
//
// Errors. An exception never crosses the C boundary. Every entry except bl_last_error records a status:
//   0  the call succeeded;
//   1  an exception was caught;
//   2  the place of the episode or the code of the rule is outside its range;
//   3  a pointer argument is null, or a count, a period or a step is not positive;
//   4  bl_load met an episode that it cannot read, whose identifier is not the listed one, that has fewer than three
//      frames, or that is not sampled at 10 frames per second.
// On an error an entry that gives a double gives a value that is not a number, and one that gives an int gives -1. The
// state is global to the process and is used from one thread.
#include "band_replay.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace {

namespace cf = car_following;
namespace band = car_following::spacing_band;

enum class status : int { ok = 0, exception = 1, out_of_range = 2, bad_argument = 3, unreadable_episode = 4 };

template <class T>
using checked = std::expected<T, status>;

inline constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

std::vector<cf::Episode> g_episodes;
status g_status = status::ok;

// Runs f, which gives a checked value, at the C boundary: records its status, and gives its value or `failure`.
template <class R, class F>
auto at_boundary(const R failure, F&& f) noexcept -> R
{
    g_status = status::ok;
    try {
        const auto r = std::forward<F>(f)();
        g_status = r.error_or(status::ok);
        return r.value_or(failure);
    } catch (...) {
        g_status = status::exception;
        return failure;
    }
}

[[nodiscard]] auto require(const bool holds, const status otherwise) -> checked<void>
{
    if (!holds) {
        return std::unexpected(otherwise);
    }
    return {};
}

template <class... Ps>
[[nodiscard]] auto not_null(const Ps*... ps) -> checked<void>
{
    return require(((ps != nullptr) && ...), status::bad_argument);
}

[[nodiscard]] auto known_episode(const int i) -> checked<void>
{
    return require(i >= 0 && static_cast<std::size_t>(i) < g_episodes.size(), status::out_of_range);
}

[[nodiscard]] auto known_rule(const int code) -> checked<void>
{
    return require(code >= 0 && static_cast<std::size_t>(code) < band::rule_count, status::out_of_range);
}

[[nodiscard]] auto episode_at(const int i) -> const cf::Episode&
{
    return g_episodes[static_cast<std::size_t>(i)];
}

// Calls f with the rule of a known code as a template argument.
template <class F>
[[nodiscard]] auto with_rule(const int code, F&& f) -> double
{
    template for (constexpr auto r : band::rules) {
        constexpr auto R = [:r:];
        if (code == static_cast<int>(R)) {
            return f.template operator()<R>();
        }
    }
    return not_a_number;
}

[[nodiscard]] auto point_at(const double* p) -> band_rules::point
{
    auto out = band_rules::point{};
    std::ranges::copy(std::span{p, out.size()}, out.begin());
    return out;
}

[[nodiscard]] auto observed_at(const double* speeds, const cf::Episode& ep) -> std::span<const double>
{
    return {speeds, ep.frames.size()};
}

[[nodiscard]] auto read_listed(const std::filesystem::path& dir, const std::span<const int> ids)
    -> checked<std::vector<cf::Episode>>
{
    auto out = std::vector<cf::Episode>{};
    out.reserve(ids.size());
    for (const auto id : ids) {
        auto ep = cf::read_episode(dir / std::format("episode_{:04d}.bin", id));
        if (!ep || ep->header.episode_id != id || band_rules::scored_frames(ep->frames.size()) == 0
            || ep->frame_rate != cf::version_1_frame_rate) {
            return std::unexpected(status::unreadable_episode);
        }
        out.push_back(*std::move(ep));
    }
    return out;
}

} // namespace

extern "C" {

// Reads the listed episodes from the folder and returns their number.
__declspec(dllexport) int bl_load(const char* dir, const int* ids, int count) noexcept
{
    return at_boundary(-1, [&] {
        return not_null(dir, ids)
            .and_then([&] { return require(count > 0, status::bad_argument); })
            .and_then([&] {
                return read_listed(std::filesystem::path{dir}, std::span{ids, static_cast<std::size_t>(count)});
            })
            .transform([](std::vector<cf::Episode> episodes) {
                g_episodes = std::move(episodes);
                return static_cast<int>(g_episodes.size());
            });
    });
}

__declspec(dllexport) int bl_n_frames(int i) noexcept
{
    return at_boundary(-1, [&] {
        return known_episode(i).transform([&] { return static_cast<int>(episode_at(i).frames.size()); });
    });
}

// The recorded speed of the follower at the first frame.
__declspec(dllexport) double bl_start_speed(int i) noexcept
{
    return at_boundary(not_a_number, [&] {
        return known_episode(i).transform(
            [&] { return static_cast<double>(episode_at(i).frames.front().v_follower); });
    });
}

// The speed up to which the rules adapted from Newell have no jump at their edges.
__declspec(dllexport) double bl_speed_cap() noexcept
{
    g_status = status::ok;
    return static_cast<double>(band::speed_cap);
}

// Writes the bounds of the rule's four parameters. Returns 0.
__declspec(dllexport) double bl_bounds(int rule, double* lo, double* hi) noexcept
{
    return at_boundary(not_a_number, [&] {
        return known_rule(rule).and_then([&] { return not_null(lo, hi); }).transform([&] {
            return with_rule(rule, [&]<band::rule R>() {
                for (std::size_t i = 0; i < band::dimension; ++i) {
                    lo[i] = static_cast<double>(band::bounds<R>[i].lower);
                    hi[i] = static_cast<double>(band::bounds<R>[i].upper);
                }
                return 0.0;
            });
        });
    });
}

__declspec(dllexport) double bl_acceleration(int rule, double gap, double speed, const double* p) noexcept
{
    return at_boundary(not_a_number, [&] {
        return known_rule(rule).and_then([&] { return not_null(p); }).transform([&] {
            return with_rule(rule, [&]<band::rule R>() {
                return band::acceleration<R>(gap, speed, band::make_params<R>(point_at(p)));
            });
        });
    });
}

// Writes the simulated speed at every frame, and the numbers of frames beyond the far edge and below the near edge.
// Returns the smallest gap, or a value that is not a number if a speed or a gap is not finite.
__declspec(dllexport) double bl_simulate(int rule, int i, const double* p, double* speeds, int* beyond,
                                         int* below) noexcept
{
    return at_boundary(not_a_number, [&] {
        return known_rule(rule)
            .and_then([&] { return known_episode(i); })
            .and_then([&] { return not_null(p, speeds, beyond, below); })
            .transform([&] {
                return with_rule(rule, [&]<band::rule R>() {
                    const auto& ep = episode_at(i);
                    const auto s = band_rules::simulate<R>(ep, point_at(p), std::span{speeds, ep.frames.size()});
                    *beyond = static_cast<int>(s.frames_beyond);
                    *below = static_cast<int>(s.frames_below);
                    return s.finite ? s.smallest_gap : not_a_number;
                });
            });
    });
}

// The objective at p, for the speeds given at every frame of the episode.
__declspec(dllexport) double bl_value(int rule, int i, const double* observed, const double* p) noexcept
{
    return at_boundary(not_a_number, [&] {
        return known_rule(rule)
            .and_then([&] { return known_episode(i); })
            .and_then([&] { return not_null(observed, p); })
            .transform([&] {
                return with_rule(rule, [&]<band::rule R>() {
                    const auto& ep = episode_at(i);
                    return band_rules::objective<R>(ep, observed_at(observed, ep), point_at(p));
                });
            });
    });
}

// The same, and writes the four components of the gradient.
__declspec(dllexport) double bl_value_grad(int rule, int i, const double* observed, const double* p,
                                           double* grad) noexcept
{
    return at_boundary(not_a_number, [&] {
        return known_rule(rule)
            .and_then([&] { return known_episode(i); })
            .and_then([&] { return not_null(observed, p, grad); })
            .transform([&] {
                return with_rule(rule, [&]<band::rule R>() {
                    const auto& ep = episode_at(i);
                    const auto r = band_rules::objective_with_gradient<R>(ep, observed_at(observed, ep), point_at(p));
                    std::ranges::copy(r.gradient, grad);
                    return r.value;
                });
            });
    });
}

// The area of the loop behind a leader whose speed swings between two values with the given period, in seconds.
__declspec(dllexport) double bl_loop_area(int rule, const double* p, double slowest, double fastest, double period,
                                          double step) noexcept
{
    return at_boundary(not_a_number, [&] {
        return known_rule(rule)
            .and_then([&] { return not_null(p); })
            .and_then([&] { return require(step > 0.0 && period > step, status::bad_argument); })
            .transform([&] {
                return with_rule(rule, [&]<band::rule R>() {
                    return band_rules::loop_area<R>(point_at(p), {slowest, fastest, period, step});
                });
            });
    });
}

__declspec(dllexport) int bl_last_error() noexcept
{
    return static_cast<int>(g_status);
}

} // extern "C"
