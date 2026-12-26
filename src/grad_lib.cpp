// The gradient library: a shared library with a C interface through which Python evaluates the calibration objective,
// its gradient, and the production value it must agree with, on a folder of episodes.
//
// Its entry points and C signatures are those the Python loader declares. gl_load reads the episodes and sorts them by
// identifier; gl_set chooses the model, the gates' width, the objective and the stride, which gl_stride reports;
// gl_value, gl_value_double, gl_value_grad and gl_value_grad_double give the objective in single precision, in double
// precision, with its gradient in single-precision dual numbers, and with its gradient in double-precision dual
// numbers; gl_reference gives the production value, the scalar replay's root mean
// squared spacing error or the vector replay's likelihood through one lane.
//
// Errors. An exception never crosses the C boundary. Every entry except gl_last_error records a status, which
// gl_last_error returns until the next entry is called: 0 if the call succeeded, otherwise one of these codes.
//   1  an exception was caught, for example a folder that does not exist or memory that ran out;
//   2  the episode index is outside 0 to gl_load's count minus one;
//   3  the configured model code is not 0, 1 or 2;
//   4  the configured objective code is not 0 or 1;
//   5  the configured stride is below 1, as a negative stride is;
//   6  a pointer argument is null;
//   7  gl_load met an episode file it cannot read;
//   8  gl_load met an episode sampled at a rate other than 10 frames per second, the only rate the objective takes.
// On an error, gl_load returns minus the code and holds no episode; gl_episode_id and gl_n_frames return -1; gl_dim
// and gl_stride return 0; gl_value, gl_value_double, gl_value_grad, gl_value_grad_double and gl_reference return a
// value that is not a number; gl_bounds, gl_value_grad and gl_value_grad_double write nothing. gl_set stores what it
// is given and records codes 3 to 5 if the configuration is invalid; the evaluating entries check the configuration
// again. A value that is not a number and comes with status 0 is the objective's own value. The state is global to the
// process and is used from one thread.
#include "car_following/episode.hpp"
#include "car_following/gof.hpp"
#include "car_following/gradient.hpp"
#include "car_following/models/idm.hpp"
#include "car_following/models/idm_step.hpp"
#include "car_following/models/w99_sumo_blend.hpp"
#include "car_following/replay_ar_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace {

namespace cf = car_following;
namespace cfg = car_following::gradient;

// The status of the last call, which gl_last_error returns.
enum class status : int {
    ok = 0,
    exception = 1,
    bad_episode_index = 2,
    bad_model = 3,
    bad_objective = 4,
    bad_stride = 5,
    null_argument = 6,
    unreadable_episode = 7,
    wrong_frame_rate = 8,
};

template <class T>
using checked = std::expected<T, status>;

inline constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

// The library's state, set by gl_load and gl_set and read by the other entries.
std::vector<cf::Episode> g_episodes;
cfg::configuration g_configuration;
status g_status = status::ok;

// The models of the library, in the order of their codes, so that a code indexes the pack.
template <class... Ms>
struct model_list {
    static constexpr std::size_t size = sizeof...(Ms);

    template <std::size_t I>
    using at = Ms...[I];
};

using library_models = model_list<cf::idm, cf::idm_step, cf::w99_sumo_blend>;

static_assert(static_cast<int>(cfg::model_code::idm) == 0 && static_cast<int>(cfg::model_code::idm_step) == 1
              && static_cast<int>(cfg::model_code::w99_sumo_blend) == 2);

// Calls f with the model type of the configured code.
template <class F>
auto with_model(cfg::model_code code, F&& f) -> double
{
    template for (constexpr std::size_t I : std::array<std::size_t, library_models::size>{0, 1, 2}) {
        if (static_cast<std::size_t>(code) == I) {
            return f.template operator()<library_models::at<I>>();
        }
    }
    return not_a_number;
}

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

// The same for an entry that gives no value.
template <class F>
void action_at_boundary(F&& f) noexcept
{
    static_cast<void>(value_at_boundary(false, [&] { return std::forward<F>(f)().transform([] { return true; }); }));
}

// The configuration, if its model, objective and stride are ones the library has.
[[nodiscard]] auto check_configuration(const cfg::configuration& c) -> checked<cfg::configuration>
{
    if (static_cast<std::size_t>(c.model) >= library_models::size) {
        return std::unexpected(status::bad_model);
    }
    if (c.objective != cfg::objective_code::rmse_spacing && c.objective != cfg::objective_code::ar2_speed) {
        return std::unexpected(status::bad_objective);
    }
    if (c.stride < 1 || c.stride > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::unexpected(status::bad_stride);
    }
    return c;
}

template <class... Ps>
[[nodiscard]] auto check_not_null(const Ps*... ps) -> checked<void>
{
    if (((ps == nullptr) || ...)) {
        return std::unexpected(status::null_argument);
    }
    return {};
}

[[nodiscard]] auto check_index(const int i) -> checked<std::reference_wrapper<const cf::Episode>>
{
    if (i < 0 || static_cast<std::size_t>(i) >= g_episodes.size()) {
        return std::unexpected(status::bad_episode_index);
    }
    return std::cref(g_episodes[static_cast<std::size_t>(i)]);
}

// The episode an evaluating entry works on, after its configuration, pointers and index are checked.
template <class... Ps>
[[nodiscard]] auto evaluation_input(const int i, const Ps*... ps) -> checked<std::reference_wrapper<const cf::Episode>>
{
    return check_configuration(g_configuration)
        .and_then([&](const cfg::configuration&) { return check_not_null(ps...); })
        .and_then([&] { return check_index(i); });
}

// The episodes of every file named *.bin in the folder, sorted by identifier. A file that cannot be read, or an
// episode at a frame rate other than the objective's, stops the reading with an error; an episode with no frame is
// left out.
[[nodiscard]] auto read_folder(const std::filesystem::path& dir) -> checked<std::vector<cf::Episode>>
{
    auto episodes = std::vector<cf::Episode>{};
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() != ".bin") {
            continue;
        }
        auto ep = cf::read_episode(entry.path());
        if (!ep) {
            return std::unexpected(status::unreadable_episode);
        }
        if (!cfg::check_frame_rate(*ep)) {
            return std::unexpected(status::wrong_frame_rate);
        }
        if (!ep->frames.empty()) {
            episodes.push_back(std::move(*ep));
        }
    }
    std::ranges::sort(episodes, {}, [](const cf::Episode& e) { return e.header.episode_id; });
    return episodes;
}

// The settings of the production value, from the configuration.
auto reference_settings() -> cf::settings
{
    return {.idm_step_width = g_configuration.width,
            .w99_blend_width = g_configuration.width,
            .ar_residual_stride = g_configuration.stride};
}

// The production value: the scalar replay's root mean squared spacing error.
template <class M>
auto reference_rmse(const cf::Episode& ep, const double* x) -> double
{
    auto values = std::array<float, cf::parameter_count<M::template params>>{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(x[i]);
    }
    auto e = cf::evaluator<M>{ep, reference_settings()};
    return e(cf::make_parameters<M::template params, float>(values));
}

// The production value: the likelihood of order two on the speed, through one lane of the vector replay.
template <class M>
auto reference_ar2(const cf::Episode& ep, const double* x) -> double
{
    using augmented = cf::ar_augmented<M, 2>;
    auto p = std::array<float, augmented::param_count>{};
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = static_cast<float>(x[i]);
    }
    const auto out = cf::ar_simd_evaluator<M, 2, cf::ar_observable::speed>::evaluate(
        ep, std::span<const std::array<float, augmented::param_count>>{&p, 1}, reference_settings());
    return out[0];
}

auto dimension() -> std::size_t
{
    return cfg::dimension(g_configuration.model, g_configuration.objective);
}

} // namespace

extern "C" {

__declspec(dllexport) int gl_load(const char* dir) noexcept
{
    g_episodes.clear();
    const auto count = value_at_boundary(-1, [&] {
        return check_not_null(dir)
            .and_then([&] { return read_folder(std::filesystem::path{dir}); })
            .transform([](std::vector<cf::Episode> episodes) {
                g_episodes = std::move(episodes);
                return static_cast<int>(g_episodes.size());
            });
    });
    return g_status == status::ok ? count : -static_cast<int>(g_status);
}

__declspec(dllexport) int gl_episode_id(int i) noexcept
{
    return value_at_boundary(-1, [&] {
        return check_index(i).transform([](const cf::Episode& ep) { return ep.header.episode_id; });
    });
}

__declspec(dllexport) int gl_n_frames(int i) noexcept
{
    return value_at_boundary(-1, [&] {
        return check_index(i).transform([](const cf::Episode& ep) { return ep.header.n_frames; });
    });
}

__declspec(dllexport) void gl_set(int model, float width, int objective_kind, int stride) noexcept
{
    g_configuration = {static_cast<cfg::model_code>(model), width, static_cast<cfg::objective_code>(objective_kind),
                       static_cast<std::size_t>(stride)};
    g_status = check_configuration(g_configuration).error_or(status::ok);
}

// The scoring stride of the configured objective, in frames, or 0 if the configuration is invalid.
__declspec(dllexport) int gl_stride() noexcept
{
    return value_at_boundary(0, [] {
        return check_configuration(g_configuration).transform([](const cfg::configuration& c) {
            return static_cast<int>(c.stride);
        });
    });
}

__declspec(dllexport) int gl_dim() noexcept
{
    return value_at_boundary(0, [] {
        return check_configuration(g_configuration).transform([](const cfg::configuration&) {
            return static_cast<int>(dimension());
        });
    });
}

__declspec(dllexport) void gl_bounds(double* lo, double* hi) noexcept
{
    action_at_boundary([&] {
        return check_configuration(g_configuration)
            .and_then([&](const cfg::configuration&) { return check_not_null(lo, hi); })
            .transform([&] {
                with_model(g_configuration.model, [&]<class M>() {
                    const auto& b = cf::parameter_bounds<M::template params>;
                    std::size_t i = 0;
                    for (; i < b.size(); ++i) {
                        lo[i] = b[i].lower;
                        hi[i] = b[i].upper;
                    }
                    if (g_configuration.objective == cfg::objective_code::ar2_speed) {
                        for (int k = 0; k < 2; ++k, ++i) {
                            lo[i] = -cf::ar_box_default_half_width;
                            hi[i] = cf::ar_box_default_half_width;
                        }
                    }
                    return 0.0;
                });
            });
    });
}

__declspec(dllexport) double gl_value_grad(int i, const double* x, double* grad) noexcept
{
    return value_at_boundary(not_a_number, [&] {
        return evaluation_input(i, x, grad).transform([&](const cf::Episode& ep) {
            return cfg::dispatch(dimension(), not_a_number, [&]<std::size_t D>() {
                return cfg::value_grad<D>(ep, x, grad, g_configuration);
            });
        });
    });
}

__declspec(dllexport) double gl_value_grad_double(int i, const double* x, double* grad) noexcept
{
    return value_at_boundary(not_a_number, [&] {
        return evaluation_input(i, x, grad).transform([&](const cf::Episode& ep) {
            return cfg::dispatch(dimension(), not_a_number, [&]<std::size_t D>() {
                return cfg::value_grad_double<D>(ep, x, grad, g_configuration);
            });
        });
    });
}

__declspec(dllexport) double gl_value(int i, const double* x) noexcept
{
    return value_at_boundary(not_a_number, [&] {
        return evaluation_input(i, x).transform([&](const cf::Episode& ep) {
            return cfg::dispatch(dimension(), not_a_number, [&]<std::size_t D>() {
                return cfg::value_float<D>(ep, x, g_configuration);
            });
        });
    });
}

__declspec(dllexport) double gl_value_double(int i, const double* x) noexcept
{
    return value_at_boundary(not_a_number, [&] {
        return evaluation_input(i, x).transform([&](const cf::Episode& ep) {
            return cfg::dispatch(dimension(), not_a_number, [&]<std::size_t D>() {
                return cfg::value_double<D>(ep, x, g_configuration);
            });
        });
    });
}

__declspec(dllexport) double gl_reference(int i, const double* x) noexcept
{
    return value_at_boundary(not_a_number, [&] {
        return evaluation_input(i, x).transform([&](const cf::Episode& ep) {
            return with_model(g_configuration.model, [&]<class M>() {
                if (g_configuration.objective == cfg::objective_code::rmse_spacing) {
                    return reference_rmse<M>(ep, x);
                }
                return reference_ar2<M>(ep, x);
            });
        });
    });
}

// The status of the last call of any other entry: 0 if it succeeded, otherwise the code listed at the top.
__declspec(dllexport) int gl_last_error() noexcept
{
    return static_cast<int>(g_status);
}

} // extern "C"
