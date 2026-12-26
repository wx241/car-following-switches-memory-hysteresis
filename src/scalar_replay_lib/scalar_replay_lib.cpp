// The scalar replay as a shared library with a C interface, through which Python evaluates the refinement test's
// objective on one episode.
//
// The objective is the likelihood of order two on the speed residual from the scalar replay of SUMO's formulation of
// Wiedemann 99, at one step per frame, with the residual scored at every frame and the memory on, exactly as the
// refinement test computes it. sr_load reads one episode file and keeps it; sr_value gives the objective of that
// episode at a point; sr_stride gives the scoring stride in frames. The library's state is global to its process, so
// each Python process loads its own copy and calls it from one thread.
//
// Errors. An exception never crosses the C boundary. sr_load and sr_value each record a status, which sr_last_error
// returns until the next of them is called: 0 if the call succeeded, otherwise one of these codes.
//   1  an exception was caught, for example memory that ran out;
//   2  sr_value was called with no episode loaded;
//   6  a pointer argument is null;
//   7  sr_load could not read the file, or it does not carry the identifier given, or it holds fewer than two frames,
//      or it is not sampled at 10 frames per second.
// On an error, sr_load returns 0 and holds no episode, and sr_value returns a value that is not a number. A value that
// is not a number and comes with status 0 is the objective's own value.

#include "refine_test/refine_test_core.hpp"
#include "refine_test/refine_test_data.hpp"

#include "car_following/episode.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace {

namespace cf = car_following;

// The status of the last call, which sr_last_error returns.
enum class status : int {
    ok = 0,
    exception = 1,
    no_episode = 2,
    null_argument = 6,
    unreadable_episode = 7,
};

template <class T>
using checked = std::expected<T, status>;

// The episode sr_load read last, or nothing if none was read or the last reading failed.
std::optional<cf::Episode> g_episode;
status g_status = status::ok;

// Runs f, which gives a checked value, at the C boundary: records its status, and gives its value or `failure`.
template <class R, class F>
auto value_at_boundary(const R failure, F&& f) noexcept -> R
{
    g_status = status::ok;
    try {
        auto r = std::forward<F>(f)();
        if (!r) {
            g_status = r.error();
            return failure;
        }
        return *std::move(r);
    } catch (...) {
        g_status = status::exception;
        return failure;
    }
}

template <class P>
[[nodiscard]] auto check_not_null(const P* const p) -> checked<const P*>
{
    if (p == nullptr) {
        return std::unexpected(status::null_argument);
    }
    return p;
}

// The point of the objective from the eleven values Python passes: the nine parameters of the SUMO formulation, then
// z1 and z2, each converted to single precision.
[[nodiscard]] auto point_from(const double* const x) noexcept -> refine::Point
{
    auto p = refine::Point{};
    std::ranges::transform(std::span{x, refine::point_size}, p.begin(),
                           [](const double v) { return static_cast<float>(v); });
    return p;
}

// The objective of the current episode at x.
[[nodiscard]] auto objective_at(const double* const x) -> checked<double>
{
    if (!g_episode) {
        return std::unexpected(status::no_episode);
    }
    return check_not_null(x).transform([](const double* const p) {
        return static_cast<double>(
            refine::objective<cf::w99_sumo>(*g_episode, point_from(p), 1,
                                            refine::run_settings(refine::Memory::on, refine::ten_hz_scale)));
    });
}

} // namespace

extern "C" {

// Reads one episode file, checks that its header carries the identifier given, that it is sampled at 10 frames per
// second, which the callers assume, and that it has two frames or more, and keeps it as the current episode. Returns
// its number of frames, or 0 if the file could not be read or is at another rate.
__declspec(dllexport) int sr_load(const char* path, int id) noexcept
{
    g_episode.reset();
    return value_at_boundary(0, [&] {
        return check_not_null(path).and_then([&](const char* const p) -> checked<int> {
            auto ep = refine::load_episode(std::filesystem::path{p}, id);
            if (!ep || ep->frame_rate != refine::ten_hz_scale.rate) {
                return std::unexpected(status::unreadable_episode);
            }
            g_episode = std::move(*ep);
            return g_episode->header.n_frames;
        });
    });
}

// The objective of the current episode at eleven values: the nine parameters of the SUMO formulation, then z1 and z2.
// Returns a value that is not a number on an error, which sr_last_error then names.
__declspec(dllexport) double sr_value(const double* x) noexcept
{
    return value_at_boundary(std::numeric_limits<double>::quiet_NaN(), [&] {
        return objective_at(x);
    });
}

// The status of the last call of sr_load or sr_value: 0 if it succeeded, otherwise the code listed at the top.
__declspec(dllexport) int sr_last_error() noexcept
{
    return static_cast<int>(g_status);
}

// The scoring stride of the objective, in frames: the number of frames between two scored residuals.
__declspec(dllexport) int sr_stride() noexcept
{
    return static_cast<int>(refine::run_settings(refine::Memory::on, refine::ten_hz_scale).ar_residual_stride);
}

} // extern "C"
