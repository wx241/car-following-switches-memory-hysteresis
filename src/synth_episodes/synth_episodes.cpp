// The generator of the synthetic episodes of the recovery experiment, episodes whose follower is driven by SUMO's
// formulation of Wiedemann 99 at known parameters.
//
// Usage:
//   synth_episodes --episodes-dir <folder> --episode-ids <file> --out-dir <folder>
//   synth_episodes --scoring-stride
//
// For each recorded episode whose identifier the file given by --episode-ids lists, in the form that
// car_following/episode_list.hpp describes, the program draws five parameter vectors uniformly from the box of the
// SUMO formulation. For each vector it replays the model behind
// the recorded leader at one step per frame, with the scalar replay, which returns the speed at every frame. The
// synthetic episode keeps the recorded leader and the recorded follower's first two frames. From the third frame on,
// the follower's speed is the simulated speed plus Gaussian noise of standard deviation 0.2 m/s, with a negative speed
// set to zero. The follower's positions are integrated from those speeds.
//
// The program opens only the files episode_NNNN.bin of the listed identifiers, whose names it builds. It never lists
// the episodes folder. It writes into the output folder only: one file synthetic_<identifier>.bin for each synthetic
// episode, synthetic_truth.csv with the true parameters of each, episodes_read.txt with the paths of the recorded
// episodes it read, episode_ids_read.txt with their identifiers, and synthetic_ids.txt with the identifiers of the
// synthetic episodes, both in the form of the list. It refuses an output folder inside the episodes folder or one that
// already holds a file.
//
// The option --scoring-stride prints the line that reports the scoring stride of objective_at_truth, and stops.
//
// The last column of synthetic_truth.csv, objective_at_truth, is the objective of the synthetic episode at its true
// parameters, by the scalar replay at one step per frame, the function the scalar replay library gives Python.
//
// The identifier of a synthetic episode is ten times the recorded episode's identifier plus the number of the draw,
// 0 to 4, so identifiers are unique and the recorded episode can be read from them.
//
// Exit codes: 0 when every file was written, 2 for bad arguments, 3 when the list or an episode could not be read, 4
// when the output folder was refused, 5 when a replay gave a speed that is not finite or the program's own loop
// disagreed with the scalar replay, 6 when an output could not be written, and 70 when an exception stopped the
// program.

#include "refine_test/refine_test_core.hpp"
#include "refine_test/refine_test_data.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"
#include "car_following/episode_list.hpp"
#include "car_following/models/w99_sumo.hpp"
#include "car_following/observed_accel.hpp"
#include "car_following/program_main.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_substep_simd.hpp"
#include "car_following/settings.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <expected>
#include <filesystem>
#include <format>
#include <iterator>
#include <numbers>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace synth {
namespace {

namespace fs = std::filesystem;
namespace cf = car_following;
using cf::Episode;
using refine::Error;
using refine::Result;

// ---------------------------------------------------------------------------------------------------------------------
// The constants and the seeds
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::size_t draws_per_episode = 5;
inline constexpr float noise_sd = 0.2f;
// The number of leading frames whose recorded follower is kept. The replay starts from frame 0 and seeds its stored
// acceleration from frames 0 and 1.
inline constexpr std::size_t kept_frames = 2;
inline constexpr std::int32_t id_factor = 10;
static_assert(draws_per_episode <= static_cast<std::size_t>(id_factor));

// The two fixed seeds. Each synthetic episode has its own two generators, seeded by a seed below and its identifier,
// so that an episode's draws do not depend on which other episodes are made.
inline constexpr std::uint64_t parameter_seed = 2026111901u;
inline constexpr std::uint64_t noise_seed = 2026111902u;

inline constexpr std::string_view truth_file = "synthetic_truth.csv";
inline constexpr std::string_view read_file = "episodes_read.txt";
inline constexpr std::string_view ids_read_file = cf::episode_ids_read_file;
inline constexpr std::string_view synthetic_ids_file = "synthetic_ids.txt";

using Params = std::array<float, refine::model_param_count>;

// The settings of the replay: the refinement test's scoring interval at 10 frames per second, one frame, and the memory
// on. The speeds do not depend on the interval. The program reads episodes at 10 frames per second only, since the
// frames it keeps from the record, and the start of the memory over them, are those of that rate.
inline constexpr cf::settings replay_settings = refine::run_settings(refine::Memory::on, refine::ten_hz_scale);
inline constexpr std::int32_t episode_rate = refine::ten_hz_scale.rate;
static_assert(cf::initial_accel_frames(episode_rate) == kept_frames);

// An exit code and the message printed with it.
struct Failure {
    int code;
    Error message;
};

[[nodiscard]] constexpr auto synthetic_id(const std::int32_t real_id, const std::size_t draw) noexcept -> std::int32_t
{
    return real_id * id_factor + static_cast<std::int32_t>(draw);
}

static_assert(synthetic_id(1326, 4) == 13264);

[[nodiscard]] auto synthetic_path(const fs::path& dir, const std::int32_t id) -> fs::path
{
    return dir / std::format("synthetic_{:05d}.bin", id);
}

// ---------------------------------------------------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------------------------------------------------

// The engine is the standard 64-bit Mersenne Twister, whose output the standard fixes. The uniform and Gaussian values
// are computed from it here, because the standard leaves the distributions' algorithms to each library, and the draws
// must not depend on the library.
using Engine = std::mt19937_64;

[[nodiscard]] auto engine_for(const std::uint64_t seed, const std::int32_t id) -> Engine
{
    return Engine{seed * 1000003u + static_cast<std::uint64_t>(id)};
}

// A uniform value in [0, 1) with 53 random bits.
[[nodiscard]] auto uniform01(Engine& rng) -> double
{
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

// A standard Gaussian value by the Box-Muller method. The first uniform value is moved off zero so that its logarithm
// is finite.
[[nodiscard]] auto gaussian(Engine& rng) -> double
{
    const auto u1 = 1.0 - uniform01(rng);
    const auto u2 = uniform01(rng);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

// One parameter vector drawn uniformly from the box of the SUMO formulation, one draw per parameter in their order.
[[nodiscard]] auto draw_params(const std::int32_t id) -> Params
{
    auto rng = engine_for(parameter_seed, id);
    auto p = Params{};
    std::ranges::transform(cf::parameter_bounds<cf::w99_sumo::params>, p.begin(), [&](const cf::bound& b) {
        const auto lo = static_cast<double>(b.lower);
        const auto hi = static_cast<double>(b.upper);
        return static_cast<float>(lo + (hi - lo) * uniform01(rng));
    });
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------
// The replay
// ---------------------------------------------------------------------------------------------------------------------

struct Replay {
    std::vector<float> speeds;  // the simulated speed at every frame, without noise
    double following_share{};   // the share of the steps that the model spent in its regime of following
};

// The point of the scalar replay: the parameters, then z1 = z2 = 0.
[[nodiscard]] auto point_of(const Params& p) noexcept -> refine::Point
{
    auto point = refine::Point{};
    std::ranges::copy(p, point.begin());
    return point;
}

// The share of steps in the regime of following, from this program's own loop over the kernel. The loop repeats the
// scalar replay at one step per frame, and the caller checks that its speeds equal that replay's bit for bit.
[[nodiscard]] auto own_replay(const Episode& ep, const Params& params) -> Replay
{
    const auto n = ep.frames.size();
    const auto h = cf::frame_interval(ep);
    const auto p = cf::make_parameters<cf::w99_sumo::params, float>(params);
    auto out = Replay{.speeds = std::vector<float>(n, 0.0f)};
    auto x = cf::to_position(ep.frames[0].x_follower);
    auto v = ep.frames[0].v_follower;
    auto a_prev = cf::observed_initial_accel(ep);
    auto following = std::size_t{0};
    out.speeds[0] = v;
    for (std::size_t k = 0; k + 1 < n; ++k) {
        // In place: the follower and the model's memory, carried from frame to frame.
        const auto& f0 = ep.frames[k];
        const auto gap = cf::gap_between(cf::to_position(f0.x_leader), x, ep.header.L_leader);
        const auto r = cf::w99_sumo::classify_and_accelerate<cf::plain>(
            gap, v - f0.v_leader, v, f0.v_leader, cf::observed_leader_accel(ep, k), a_prev, p, replay_settings, h);
        following += (r.regime == cf::w99_regime::following) ? 1u : 0u;
        a_prev = r.acceleration;
        x = cf::advance_position(x, v, h);
        v = std::max(0.0f, v + r.acceleration * h);
        out.speeds[k + 1] = v;
    }
    out.following_share = (n > 1) ? static_cast<double>(following) / static_cast<double>(n - 1) : 0.0;
    return out;
}

// The speeds of the scalar replay at one step per frame, with z1 and z2 at zero, checked against this program's own
// loop.
[[nodiscard]] auto replay(const Episode& ep, const Params& p) -> Result<Replay>
{
    const auto point = point_of(p);
    const auto speeds = cf::replay_episode_ar_substep_scalar_speeds<cf::w99_sumo, refine::ar_order>(
                            ep, std::span<const float, refine::point_size>{point}, 1, replay_settings)
                            .speeds;
    auto own = own_replay(ep, p);
    if (!std::ranges::all_of(speeds, [](const float s) { return std::isfinite(s); })) {
        return std::unexpected(Error{"the replay gave a speed that is not finite"});
    }
    const auto same = std::ranges::equal(speeds, own.speeds, [](const float a, const float b) {
        return cf::plain::eq(std::bit_cast<std::uint32_t>(a), std::bit_cast<std::uint32_t>(b));
    });
    if (!same) {
        return std::unexpected(Error{"this program's loop and the scalar replay gave different speeds"});
    }
    return own;
}

// ---------------------------------------------------------------------------------------------------------------------
// The synthetic episode
// ---------------------------------------------------------------------------------------------------------------------

// The recorded episode with the follower replaced from the third frame on. The follower's position at a frame is its
// position at the frame before plus that frame's speed times the step, carried in the precision of position.hpp and
// recorded in float. The gap and the speed difference are recomputed from the positions and speeds. The objective
// reads none of the three.
[[nodiscard]] auto make_synthetic(const Episode& real, const std::span<const float> speeds, const std::int32_t id)
    -> Episode
{
    auto ep = real;
    auto rng = engine_for(noise_seed, id);
    ep.header.episode_id = id;
    ep.format_version = 1;
    auto x = cf::to_position(ep.frames[kept_frames - 1].x_follower);
    for (std::size_t k = kept_frames; k < ep.frames.size(); ++k) {
        // In place: each frame's follower is built from the frame before, already replaced.
        auto& f = ep.frames[k];
        const auto& before = ep.frames[k - 1];
        const auto noisy = static_cast<double>(speeds[k]) + static_cast<double>(noise_sd) * gaussian(rng);
        f.v_follower = static_cast<float>(std::max(0.0, noisy));
        x = cf::advance_position(x, before.v_follower, cf::frame_interval(ep));
        f.x_follower = static_cast<float>(x);
        f.s_obs = cf::gap_between(cf::to_position(f.x_leader), x, ep.header.L_leader);
        f.dv_obs = f.v_follower - f.v_leader;
    }
    return ep;
}

struct TruthRow {
    std::int32_t id{};
    std::int32_t real_id{};
    std::size_t draw{};
    Params params{};
    double following_share{};
    std::size_t n_frames{};
    float objective_at_truth{};
};

[[nodiscard]] auto truth_line(const TruthRow& r) -> std::string
{
    auto text = std::format("{},{},{}", r.id, r.real_id, r.draw);
    // Nine significant digits read back to the same single-precision number.
    for (const auto v : r.params) {
        std::format_to(std::back_inserter(text), ",{:.9g}", v);
    }
    // A value that is not finite is written as inf or nan, which the recovery experiment reads and leaves out.
    return text + std::format(",{:.6f},{},{:.9g}\n", r.following_share, r.n_frames, r.objective_at_truth);
}

[[nodiscard]] auto truth_text(const std::span<const TruthRow> rows) -> std::string
{
    constexpr auto header = std::string_view{
        "synthetic_id,real_id,draw,cc0,cc1,cc2,cc3,cc4,cc5,cc6,cc7,cc8,following_share,n_frames,objective_at_truth\n"};
    return std::string{header}
           + (rows | std::views::transform(truth_line) | std::views::join | std::ranges::to<std::string>());
}

// The objective of a synthetic episode at its true parameters, with z1 and z2 at zero, by the scalar replay at one
// step per frame.
[[nodiscard]] auto objective_at_truth(const Episode& synthetic, const Params& p) -> float
{
    return refine::objective<cf::w99_sumo>(synthetic, point_of(p), 1, replay_settings);
}

// Makes and writes one synthetic episode of a recorded episode, and returns its row of the truth.
[[nodiscard]] auto make_one(const Episode& real, const fs::path& out_dir, const std::size_t draw)
    -> std::expected<TruthRow, Failure>
{
    const auto id = synthetic_id(real.header.episode_id, draw);
    const auto params = draw_params(id);
    const auto sim = replay(real, params);
    if (!sim) {
        return std::unexpected(Failure{5, std::format("synthetic episode {}: {}", id, sim.error())});
    }
    const auto ep = make_synthetic(real, sim->speeds, id);
    const auto path = synthetic_path(out_dir, id);
    if (!cf::write_episode(path, ep)) {
        return std::unexpected(Failure{6, std::format("cannot write {}", path.string())});
    }
    return TruthRow{id,          real.header.episode_id, draw, params, sim->following_share, real.frames.size(),
                    objective_at_truth(ep, params)};
}

// Makes and writes every synthetic episode, in the order of the recorded episodes and then of the draws, and stops at
// the first failure.
[[nodiscard]] auto make_all(const std::span<const Episode> reals, const fs::path& out_dir)
    -> std::expected<std::vector<TruthRow>, Failure>
{
    auto rows = std::vector<TruthRow>{};
    const auto draws = std::views::iota(std::size_t{0}, draws_per_episode);
    for (const auto& [real, draw] : std::views::cartesian_product(reals, draws)) {
        // In place: the rows are collected in the order the files are written.
        auto row = make_one(real, out_dir, draw);
        if (!row) {
            return std::unexpected(std::move(row.error()));
        }
        rows.push_back(*row);
    }
    return rows;
}

// ---------------------------------------------------------------------------------------------------------------------
// The arguments and the output folder
// ---------------------------------------------------------------------------------------------------------------------

struct Args {
    fs::path episodes_dir;
    fs::path episode_ids_file;
    fs::path out_dir;
};

inline constexpr std::string_view usage =
    "usage: synth_episodes --episodes-dir <folder> --episode-ids <file> --out-dir <folder>\n"
    "       synth_episodes --scoring-stride";

// The arguments with one flag and its value taken in. A flag given twice keeps its last value.
[[nodiscard]] auto take_flag(Args args, const std::string_view flag, const std::string_view value) -> Result<Args>
{
    if (flag == "--episodes-dir") {
        args.episodes_dir = value;
    } else if (flag == "--out-dir") {
        args.out_dir = value;
    } else if (flag == "--episode-ids") {
        args.episode_ids_file = value;
    } else {
        return std::unexpected(Error{usage});
    }
    return args;
}

[[nodiscard]] auto parse_args(const std::span<const std::string_view> a) -> Result<Args>
{
    if (a.size() % 2 != 0) {
        return std::unexpected(Error{usage});
    }
    auto args = Result<Args>{Args{}};
    for (const auto pair : a | std::views::chunk(2)) {
        // In place: each flag refines the arguments taken so far.
        args = args.and_then([&](Args so_far) { return take_flag(std::move(so_far), pair[0], pair[1]); });
    }
    return args.and_then([](Args done) -> Result<Args> {
        if (done.episodes_dir.empty() || done.episode_ids_file.empty() || done.out_dir.empty()) {
            return std::unexpected(Error{usage});
        }
        return done;
    });
}

// Resolves and creates the output folder. It refuses a folder inside the episodes folder and a folder that already
// holds anything.
[[nodiscard]] auto prepare_out_dir(const fs::path& given, const fs::path& episodes_dir) -> Result<fs::path>
{
    const auto refuse = [&](const fs::path& dir, const fs::path& episodes) -> Result<fs::path> {
        auto ec = std::error_code{};
        if (refine::lies_within(dir, episodes)) {
            return std::unexpected(std::format("{} lies inside the episodes folder", dir.string()));
        }
        if (fs::exists(dir, ec) && !fs::is_empty(dir, ec)) {
            return std::unexpected(std::format("{} already holds files, and the episodes are made once", dir.string()));
        }
        return dir;
    };
    return refine::resolve_folder(episodes_dir).and_then([&](const fs::path& episodes) {
        return refine::resolve_folder(given)
            .and_then([&](const fs::path& dir) { return refuse(dir, episodes); })
            .and_then(refine::create_folder);
    });
}

// The identifiers of the recorded episodes read and of the synthetic episodes made, each in the form of the list.
[[nodiscard]] auto ids_texts(const std::span<const TruthRow> rows, const refine::LoadedSet& set)
    -> std::pair<std::string, std::string>
{
    const auto real = set.episodes | std::views::transform([](const Episode& e) { return e.header.episode_id; })
                      | std::ranges::to<std::vector>();
    const auto made = rows | std::views::transform(&TruthRow::id) | std::ranges::to<std::vector>();
    return {cf::episode_ids_text(real), cf::episode_ids_text(made)};
}

[[nodiscard]] auto write_records(const fs::path& out_dir, const std::span<const TruthRow> rows,
                                 const refine::LoadedSet& set) -> std::expected<void, Failure>
{
    const auto [real_ids, synthetic_ids] = ids_texts(rows, set);
    return refine::write_text(out_dir / truth_file, truth_text(rows))
        .and_then([&] { return refine::write_text(out_dir / read_file, refine::episodes_read_text(set.paths)); })
        .and_then([&] { return refine::write_text(out_dir / ids_read_file, real_ids); })
        .and_then([&] { return refine::write_text(out_dir / synthetic_ids_file, synthetic_ids); })
        .transform_error([](Error e) { return Failure{6, std::move(e)}; });
}

// The recorded episodes of the list, or the reason the list or an episode could not be read.
[[nodiscard]] auto load_listed(const fs::path& dir, const fs::path& ids_file)
    -> std::expected<refine::LoadedSet, Failure>
{
    return cf::read_episode_ids(ids_file)
        .transform_error([](Error e) { return Failure{3, std::move(e)}; })
        .and_then([&](const std::vector<std::int32_t>& ids) -> std::expected<refine::LoadedSet, Failure> {
            auto set = refine::load_episodes(dir, ids);
            if (set.error) {
                return std::unexpected(Failure{3, *set.error});
            }
            const auto other = std::ranges::find_if(set.episodes, [](const cf::Episode& e) {
                return e.frame_rate != episode_rate;
            });
            if (other != set.episodes.end()) {
                return std::unexpected(Failure{3, std::format("episode {} is sampled at {} frames per second, and "
                                                              "this program reads {}",
                                                              other->header.episode_id, other->frame_rate,
                                                              episode_rate)});
            }
            return set;
        });
}

// Reads the episodes, makes and writes every synthetic episode and the two records, and gives the line printed at the
// end.
[[nodiscard]] auto generate(const Args& args, const fs::path& out_dir) -> std::expected<std::string, Failure>
{
    return load_listed(args.episodes_dir, args.episode_ids_file).and_then([&](const refine::LoadedSet& set) {
        return make_all(set.episodes, out_dir).and_then([&](const std::vector<TruthRow>& rows) {
            return write_records(out_dir, rows, set).transform([&] {
                return std::format("Wrote {} synthetic episodes of {} real episodes into {}.", rows.size(),
                                   set.episodes.size(), out_dir.string());
            });
        });
    });
}

[[nodiscard]] auto run(const Args& args) -> int
{
    const auto made = prepare_out_dir(args.out_dir, args.episodes_dir)
                          .transform_error([](Error e) { return Failure{4, std::move(e)}; })
                          .and_then([&](const fs::path& out_dir) { return generate(args, out_dir); });
    if (!made) {
        std::println(stderr, "{}", made.error().message);
        return made.error().code;
    }
    std::println("{}", *made);
    return 0;
}

} // namespace
} // namespace synth

auto main(const int argc, char** argv) -> int
{
    return car_following::run_main([&] {
        const auto views = std::span(argv, static_cast<std::size_t>(argc)) | std::views::drop(1)
                           | std::views::transform([](const char* s) { return std::string_view{s}; })
                           | std::ranges::to<std::vector>();
        if (views.size() == 1 && views[0] == "--scoring-stride") {
            std::print("{}", car_following::scoring_stride_line(synth::replay_settings.ar_residual_stride));
            return 0;
        }
        const auto args = synth::parse_args(views);
        if (!args) {
            std::println(stderr, "{}", args.error());
            return 2;
        }
        return synth::run(*args);
    });
}
