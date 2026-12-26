// The scans for the figure: the constants that fix them, the counts of changes and distinct values, the reading of an
// episode, the rule that picks the episode, and the curves, each the objective along one parameter of one model.
//
// The objective is the negative log marginal likelihood of the follower's speed under an autoregressive error model of
// order 2 with both coefficients zero, scored at every frame, from the scalar replay at one or eight steps per frame.
#pragma once

#include "car_following/episode.hpp"
#include "car_following/episode_list.hpp"
#include "car_following/model.hpp"
#include "car_following/models/idm.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_ar_simd.hpp"
#include "car_following/replay_substep_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <meta>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace scan_figure {

namespace cf = car_following;
namespace fs = std::filesystem;
using cmp = cf::plain;

using Error = std::string;
template <class T>
using Result = std::expected<T, Error>;

// ---------------------------------------------------------------------------------------------------------------------
// The constants that fix the scans
// ---------------------------------------------------------------------------------------------------------------------

// The frame rate of every episode the scans read, in frames per second. The constants below that count frames, the
// scoring interval, the grid and the shortest episode, are those of this rate, and an episode at any other rate is
// refused.
inline constexpr std::int32_t frame_rate = cf::version_1_frame_rate;
static_assert(frame_rate == 10);

// The scoring interval of one frame, 0.1 s at the scans' frame rate.
inline constexpr std::size_t residual_stride = 1;
static_assert(residual_stride == 1);

// The order of the correlated error sequence. Its two parameters z1 and z2 are zero.
inline constexpr std::size_t ar_order = 2;

// 8,001 points per window, at 8,000 equal intervals.
inline constexpr std::size_t n_intervals = 8000;
inline constexpr std::size_t n_points = n_intervals + 1;

// The narrow window reaches a tenth of the box's range on each side of the centre.
inline constexpr double narrow_divisor = 10.0;

// The episode rule. The shortest episode is 300 frames, 30 s at the scans' frame rate.
inline constexpr std::int32_t min_frames = 300;
static_assert(min_frames == 30 * frame_rate);
inline constexpr float stop_speed = 1.0f;     // metres per second
inline constexpr float closing_speed = 1.0f;  // metres per second

// A file larger than this is refused before it is read. An episode holds a 32-byte header and 28 bytes per frame, so
// this allows about 600,000 frames, far more than any episode.
inline constexpr std::uintmax_t max_episode_bytes = 16u * 1024u * 1024u;

// The settings of every scan: the scoring interval, and SUMO's formulation with its memory unless a curve turns it off.
inline constexpr cf::settings scan_settings{.ar_residual_stride = residual_stride};

template <cf::model M>
inline constexpr std::size_t param_count = cf::parameter_count<M::template params>;

template <cf::model M>
inline constexpr std::size_t point_size = param_count<M> + ar_order;

// A parameter vector of the model followed by z1 and z2, the layout the scalar replay reads.
template <cf::model M>
using Point = std::array<float, point_size<M>>;

// The places 0 to N - 1, as a static array that `template for` can walk.
template <std::size_t N>
inline constexpr auto places = std::define_static_array(std::views::iota(std::size_t{0}, N));

// ---------------------------------------------------------------------------------------------------------------------
// Steps, distinct values and the number of scored residuals
// ---------------------------------------------------------------------------------------------------------------------

// Whether an objective value is a finite number other than the objective's failure value, the largest float. All
// others are drawn as gaps. The comparisons are false for a NaN, so a NaN is not scored.
[[nodiscard]] constexpr auto is_scored(const float y) noexcept -> bool
{
    constexpr auto largest = std::numeric_limits<float>::max();
    return cmp::ge(y, -largest) && cmp::lt(y, largest);
}

// A change between neighbouring points: two scored values that differ, or a scored value beside one that is not
// scored. Zero and negative zero are the same value. No size is a threshold.
[[nodiscard]] constexpr auto is_change(const float a, const float b) noexcept -> bool
{
    if (is_scored(a) != is_scored(b)) {
        return true;
    }
    return is_scored(a) && !cmp::eq(a, b);
}

[[nodiscard]] constexpr auto count_changes(std::span<const float> y) noexcept -> std::size_t
{
    return static_cast<std::size_t>(std::ranges::count_if(y | std::views::pairwise, [](const auto& pair) {
        const auto [a, b] = pair;
        return is_change(a, b);
    }));
}

// The sizes of the nonzero changes between neighbouring scored points, in double, which is exact for the difference of
// two floats of similar size, in their order along the curve.
[[nodiscard]] constexpr auto change_sizes(std::span<const float> y) -> std::vector<double>
{
    return y | std::views::pairwise | std::views::filter([](const auto& pair) {
               const auto [a, b] = pair;
               return is_scored(a) && is_scored(b) && !cmp::eq(a, b);
           })
           | std::views::transform([](const auto& pair) {
                 const auto [a, b] = pair;
                 const auto d = static_cast<double>(b) - static_cast<double>(a);
                 return cmp::lt(d, 0.0) ? -d : d;
             })
           | std::ranges::to<std::vector>();
}

// The median, the largest and the sum of the nonzero changes between scored points, or nothing when there is none.
struct ChangeSummary {
    std::size_t count{};
    double median{};
    double largest{};
    double sum{};
};

[[nodiscard]] constexpr auto summarize_changes(std::span<const float> y) -> std::optional<ChangeSummary>
{
    auto sizes = change_sizes(y);
    if (sizes.empty()) {
        return std::nullopt;
    }
    const auto sum = std::ranges::fold_left(sizes, 0.0, std::plus{});
    std::ranges::sort(sizes);
    const auto n = sizes.size();
    const auto median = (n % 2 == 1) ? sizes[n / 2] : (sizes[n / 2 - 1] + sizes[n / 2]) / 2.0;
    return ChangeSummary{n, median, sizes.back(), sum};
}

// The number of distinct values among the scored points, which states without a picture that the treads along cc4
// are flat. Zero and negative zero count as one value.
[[nodiscard]] constexpr auto count_distinct_scored(std::span<const float> y) -> std::size_t
{
    auto v = y | std::views::filter(is_scored) | std::ranges::to<std::vector>();
    std::ranges::sort(v);
    const auto tail = std::ranges::unique(v);
    return v.size() - tail.size();
}

[[nodiscard]] constexpr auto count_unscored(std::span<const float> y) noexcept -> std::size_t
{
    return static_cast<std::size_t>(std::ranges::count_if(y, [](const float x) { return !is_scored(x); }));
}

// The number of scored residuals m. The replay forms the residual of frames 1 to n - 1 and uses one only where the
// frame is a multiple of the stride s, at index frame / s, so the indices run from 1 to floor((n - 1) / s). Index 0
// would be frame 0, whose residual seeds the history and is never formed. A residual enters the sum only when its
// index is at least the order P, so the indices 1 to P - 1 serve as history only; with P = 2 that leaves out the one
// at frame s. So m = floor((n - 1) / s) - P + 1 when that is positive, and 0 otherwise, in which case the objective
// is its failure value.
[[nodiscard]] constexpr auto scored_residual_count(const std::size_t n_frames,
                                                   const std::size_t stride = residual_stride) noexcept -> std::size_t
{
    if (n_frames == 0) {
        return 0;
    }
    const auto last_index = (n_frames - 1) / stride;
    return (last_index >= ar_order) ? last_index - ar_order + 1 : 0;
}

static_assert(scored_residual_count(400) == 398 && scored_residual_count(300) == 298);
static_assert(scored_residual_count(4) == 2 && scored_residual_count(3) == 1 && scored_residual_count(2) == 0);
static_assert(scored_residual_count(400, 10) == 38 && scored_residual_count(21, 10) == 1);
static_assert(scored_residual_count(20, 10) == 0);

// ---------------------------------------------------------------------------------------------------------------------
// Reading an episode
// ---------------------------------------------------------------------------------------------------------------------

static_assert(std::is_trivially_copyable_v<cf::EpisodeHeader> && std::is_trivially_copyable_v<cf::FrameData>);
static_assert(sizeof(cf::EpisodeHeader) == 32 && sizeof(cf::FrameData) == 28);

[[nodiscard]] inline auto episode_path(const fs::path& dir, const std::int32_t id) -> fs::path
{
    auto path = dir / std::format("episode_{:04d}.bin", id);
    path.make_preferred();  // one kind of separator in the printed paths
    return path;
}

// Parses an episode of either version: the header, the extension of version 2, then n_frames frames, with no padding.
// The count of frames is checked against the bytes actually present, and two frames are needed, which the replay and
// the follower's first acceleration need.
[[nodiscard]] inline auto parse_episode(std::span<const std::byte> bytes) -> Result<cf::Episode>
{
    constexpr auto header_size = sizeof(cf::EpisodeHeader);
    if (bytes.size() < header_size) {
        return std::unexpected(Error{"the file is shorter than an episode header"});
    }
    auto header_only = cf::Episode{};
    std::memcpy(&header_only.header, bytes.data(), header_size);
    return cf::complete_header(std::move(header_only), bytes).and_then([&](cf::Episode ep) -> Result<cf::Episode> {
        constexpr auto frame_size = sizeof(cf::FrameData);
        const auto offset = cf::frames_offset(ep);
        const auto body = bytes.size() - offset;
        const auto n = ep.header.n_frames;
        if (n < 2 || body % frame_size != 0 || body / frame_size != static_cast<std::size_t>(n)) {
            return std::unexpected(
                std::format("the header gives {} frames, but the file holds {} bytes after the header", n, body));
        }
        ep.frames.resize(static_cast<std::size_t>(n));
        std::memcpy(ep.frames.data(), bytes.data() + offset, body);
        return ep;
    });
}

[[nodiscard]] inline auto read_file_bytes(const fs::path& path) -> Result<std::vector<std::byte>>
{
    auto ec = std::error_code{};
    const auto size = fs::file_size(path, ec);
    if (ec) {
        return std::unexpected(std::format("cannot read its size: {}", ec.message()));
    }
    if (size > max_episode_bytes) {
        return std::unexpected(std::format("it is {} bytes, more than an episode can be", size));
    }
    auto bytes = std::vector<std::byte>(static_cast<std::size_t>(size));
    auto in = std::ifstream(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes.size())) {
        return std::unexpected(Error{"cannot read all of its bytes"});
    }
    return bytes;
}

// Checks that an episode's header carries the identifier its name carries, and that it is sampled at the scans' frame
// rate.
[[nodiscard]] inline auto check_episode(cf::Episode ep, const std::int32_t id) -> Result<cf::Episode>
{
    if (ep.header.episode_id != id) {
        return std::unexpected(std::format("its header gives the identifier {}", ep.header.episode_id));
    }
    if (ep.frame_rate != frame_rate) {
        return std::unexpected(
            std::format("it is sampled at {} frames per second, and the scans run at {}", ep.frame_rate, frame_rate));
    }
    return ep;
}

// Reads one episode and checks that its header carries the identifier its name carries and that it is sampled at the
// scans' frame rate.
[[nodiscard]] inline auto load_episode(const fs::path& path, const std::int32_t id) -> Result<cf::Episode>
{
    return read_file_bytes(path)
        .and_then([](const std::vector<std::byte>& b) { return parse_episode(b); })
        .and_then([id](cf::Episode ep) { return check_episode(std::move(ep), id); })
        .transform_error([&](const Error& e) { return std::format("{}: {}", path.string(), e); });
}

// ---------------------------------------------------------------------------------------------------------------------
// The episode rule
// ---------------------------------------------------------------------------------------------------------------------

// The three conditions of the rule, measured on the observed data. The speed difference is the follower's speed less
// the leader's, formed in float as the replay forms it. Both conditions on speed are strict.
struct Criteria {
    std::int32_t id{};
    std::int32_t n_frames{};
    float lowest_follower_speed{};
    float largest_closing_speed{};

    [[nodiscard]] constexpr auto long_enough() const noexcept -> bool
    {
        return n_frames >= min_frames;
    }

    [[nodiscard]] constexpr auto stops() const noexcept -> bool
    {
        return cmp::lt(lowest_follower_speed, stop_speed);
    }

    [[nodiscard]] constexpr auto closes() const noexcept -> bool
    {
        return cmp::gt(largest_closing_speed, closing_speed);
    }

    [[nodiscard]] constexpr auto qualifies() const noexcept -> bool
    {
        return long_enough() && stops() && closes();
    }
};

[[nodiscard]] inline auto criteria_of(const cf::Episode& ep) -> Criteria
{
    const auto speeds = ep.frames | std::views::transform(&cf::FrameData::v_follower);
    const auto closing =
        ep.frames | std::views::transform([](const cf::FrameData& f) { return f.v_follower - f.v_leader; });
    return {ep.header.episode_id, ep.header.n_frames, std::ranges::min(speeds), std::ranges::max(closing)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The models, the curves and the windows
// ---------------------------------------------------------------------------------------------------------------------

enum class ModelKind { w99_sumo, idm };
enum class Memory { on, off, not_applicable };
enum class Window { full, narrow };

// The models a ModelKind names, in the order of its enumerators.
template <cf::model... Ms>
struct ModelList {};

using ScannedModels = ModelList<cf::w99_sumo, cf::idm>;
static_assert(std::meta::enumerators_of(^^ModelKind).size() == 2);

// One curve of the figure before its window is chosen: the model, whether SUMO's formulation stores its previous
// acceleration, the index of the parameter scanned, and the steps per frame.
struct CurveSpec {
    ModelKind model;
    Memory memory;
    std::size_t param;
    std::size_t n_sub;
};

inline constexpr std::size_t cc1 = 1;
inline constexpr std::size_t cc4 = 4;
inline constexpr std::size_t idm_T = 2;
static_assert(cf::parameter_names<cf::w99_sumo::params>[cc1] == "cc1");
static_assert(cf::parameter_names<cf::w99_sumo::params>[cc4] == "cc4");
static_assert(cf::parameter_names<cf::idm::params>[idm_T] == "T");

// The curves: cc1 and cc4 of SUMO's formulation with its memory, cc4 without it, and the intelligent driver model's
// time headway, each at one and at eight steps per frame except the last.
inline constexpr std::array curve_specs{
    CurveSpec{ModelKind::w99_sumo, Memory::on, cc1, 1},  CurveSpec{ModelKind::w99_sumo, Memory::on, cc1, 8},
    CurveSpec{ModelKind::w99_sumo, Memory::on, cc4, 1},  CurveSpec{ModelKind::w99_sumo, Memory::on, cc4, 8},
    CurveSpec{ModelKind::w99_sumo, Memory::off, cc4, 1}, CurveSpec{ModelKind::w99_sumo, Memory::off, cc4, 8},
    CurveSpec{ModelKind::idm, Memory::not_applicable, idm_T, 1},
};
inline constexpr std::array windows{Window::full, Window::narrow};


inline constexpr std::array<std::string_view, 3> memory_names{"on", "off", "na"};
inline constexpr std::array<std::string_view, 2> window_names{"full", "narrow"};

[[nodiscard]] constexpr auto memory_name(const Memory m) noexcept -> std::string_view
{
    return memory_names[static_cast<std::size_t>(std::to_underlying(m))];
}

[[nodiscard]] constexpr auto window_name(const Window w) noexcept -> std::string_view
{
    return window_names[static_cast<std::size_t>(std::to_underlying(w))];
}

// The settings of a curve: the scan's, with SUMO's memory turned off where the curve says so.
[[nodiscard]] constexpr auto settings_for(const Memory m) noexcept -> cf::settings
{
    auto s = scan_settings;
    s.w99_sumo_memoryless = m == Memory::off;
    return s;
}

// Calls f with std::type_identity of the model the kind names, so each curve is evaluated by the model's own type and
// no virtual call enters the replay.
template <class F, cf::model... Ms>
[[nodiscard]] auto visit_in(ModelList<Ms...> /*list*/, const ModelKind kind, const F& f)
    -> std::invoke_result_t<const F&, std::type_identity<Ms...[0]>>
{
    template for (constexpr auto i : places<sizeof...(Ms)>) {
        if (static_cast<std::size_t>(std::to_underlying(kind)) == i) {
            return f(std::type_identity<Ms...[i]>{});
        }
    }
    std::unreachable();
}

template <class F>
[[nodiscard]] auto visit_model(const ModelKind kind, const F& f) -> decltype(auto)
{
    return visit_in(ScannedModels{}, kind, f);
}

// An interval of a parameter, in double.
struct Axis {
    double lo;
    double hi;
};

[[nodiscard]] constexpr auto midpoint(const Axis a) noexcept -> double
{
    return (a.lo + a.hi) / 2.0;
}

// The box of parameter q, from the model's bounds.
template <cf::model M>
[[nodiscard]] constexpr auto box_axis(const std::size_t q) noexcept -> Axis
{
    const auto b = cf::parameter_bounds<M::template params>[q];
    return {static_cast<double>(b.lower), static_cast<double>(b.upper)};
}

// The centre: the midpoint of each parameter's range, computed in double and rounded once to float, followed by
// z1 = z2 = 0.
template <cf::model M>
[[nodiscard]] constexpr auto centre_point() noexcept -> Point<M>
{
    auto p = Point<M>{};
    std::ranges::transform(std::views::iota(std::size_t{0}, param_count<M>), p.begin(), [](const std::size_t q) {
        return static_cast<float>(midpoint(box_axis<M>(q)));
    });
    return p;
}

// The windows. The narrow one is centred on the midpoint in double, before rounding.
template <cf::model M>
[[nodiscard]] constexpr auto window_axis(const std::size_t q, const Window w) noexcept -> Axis
{
    const auto box = box_axis<M>(q);
    if (w == Window::full) {
        return box;
    }
    const auto half = (box.hi - box.lo) / narrow_divisor;
    return {midpoint(box) - half, midpoint(box) + half};
}

// The value at point i, computed in double as lo + i (hi - lo) / 8000 and rounded once to float.
[[nodiscard]] constexpr auto grid_value(const Axis a, const std::size_t i) noexcept -> float
{
    return static_cast<float>(a.lo + static_cast<double>(i) * (a.hi - a.lo) / static_cast<double>(n_intervals));
}

[[nodiscard]] inline auto grid_values(const Axis a) -> std::vector<float>
{
    return std::views::iota(std::size_t{0}, n_points)
           | std::views::transform([a](const std::size_t i) { return grid_value(a, i); })
           | std::ranges::to<std::vector>();
}

// The objective: the scalar replay's autoregressive likelihood of the speed residual.
template <cf::model M>
[[nodiscard]] auto objective(const cf::Episode& ep, const Point<M>& p, const std::size_t n_sub,
                             const cf::settings& set) -> float
{
    return cf::replay_episode_ar_substep_scalar<M, ar_order>(ep, std::span<const float, point_size<M>>{p}, n_sub, set);
}

template <cf::model M>
[[nodiscard]] auto scan_objectives(const cf::Episode& ep, const Point<M>& centre, const std::size_t q,
                                   std::span<const float> values, const std::size_t n_sub, const cf::settings& set)
    -> std::vector<float>
{
    return values | std::views::transform([&](const float x) {
               auto p = centre;
               p[q] = x;
               return objective<M>(ep, p, n_sub, set);
           })
           | std::ranges::to<std::vector>();
}

// ---------------------------------------------------------------------------------------------------------------------
// One curve
// ---------------------------------------------------------------------------------------------------------------------

struct Curve {
    std::int32_t episode_id{};
    std::size_t m{};
    CurveSpec spec{};
    Window window{};
    Axis axis{};
    std::string_view model_name;
    std::string_view param_name;
    std::vector<float> values;
    std::vector<float> objectives;
};

[[nodiscard]] inline auto run_curve(const cf::Episode& ep, const CurveSpec& spec, const Window window) -> Curve
{
    return visit_model(spec.model, [&]<class M>(std::type_identity<M>) {
        const auto axis = window_axis<M>(spec.param, window);
        auto values = grid_values(axis);
        auto objectives = scan_objectives<M>(ep, centre_point<M>(), spec.param, values, spec.n_sub,
                                             settings_for(spec.memory));
        return Curve{.episode_id = ep.header.episode_id,
                     .m = scored_residual_count(ep.frames.size()),
                     .spec = spec,
                     .window = window,
                     .axis = axis,
                     .model_name = M::name,
                     .param_name = cf::parameter_names<M::template params>[spec.param],
                     .values = std::move(values),
                     .objectives = std::move(objectives)};
    });
}

[[nodiscard]] inline auto curve_label(const Curve& c) -> std::string
{
    return std::format("episode {}, {}, memory {}, {}, window {}, {} steps per frame", c.episode_id, c.model_name,
                       memory_name(c.spec.memory), c.param_name, window_name(c.window), c.spec.n_sub);
}

} // namespace scan_figure
