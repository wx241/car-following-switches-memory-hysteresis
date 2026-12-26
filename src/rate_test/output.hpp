// The output files of each part.
//
// Every part writes a table of its jobs before the run, one row per job with the job's number and the place of its
// records, and the analysis checks its input against that table. The first and second parts write binary files of
// fixed records, and the replays write one record per frame, each job at the place the table gives it, as the job
// ends. The small tables of the fourth and fifth parts are comma-separated with a header row, written when every job is
// done. Numbers in text are printed by std::format's shortest form, which reads back exactly; a cell that does not
// apply is empty.
#pragma once

#include "io.hpp"
#include "jobs.hpp"
#include "part1.hpp"
#include "part2_run.hpp"
#include "part3.hpp"
#include "part4.hpp"
#include "part5.hpp"
#include "records.hpp"
#include "vectors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <generator>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <string>
#include <string_view>
#include <vector>

namespace rate_test {

// A job and its result, as the pool returns them.
template <class Job, class Result>
struct done {
    Job job;
    Result result;
};

inline constexpr std::string_view part1_jobs_file = "part1_jobs.csv";
inline constexpr std::string_view starts_file = "part1_starts.bin";
inline constexpr std::string_view part2_jobs_file = "part2_jobs.csv";
inline constexpr std::string_view loops_file = "part2_loops.bin";
inline constexpr std::string_view paths_index_file = "part2_paths.csv";
inline constexpr std::string_view paths_file = "part2_paths.bin";
inline constexpr std::string_view part3_jobs_file = "part3_jobs.csv";
inline constexpr std::string_view part3_replays_file = "part3_replays.bin";
inline constexpr std::string_view cars_file = "part4_cars.csv";
inline constexpr std::string_view edie_file = "part4_edie.csv";
inline constexpr std::string_view part5_file = "part5_replays.csv";
inline constexpr std::string_view part6_jobs_file = "part6_jobs.csv";
inline constexpr std::string_view part6_replays_file = "part6_replays.bin";
inline constexpr std::string_view checks_file = "check_build.csv";
inline constexpr std::string_view constants_file = "constants.csv";
inline constexpr std::string_view record_file_name = "rate_test_record.txt";

template <class T>
[[nodiscard]] auto cell(const std::optional<T>& x) -> std::string
{
    return x ? std::format("{}", *x) : std::string{};
}

[[nodiscard]] inline auto arm_cells(const std::size_t arm, const block b, const std::size_t slot) -> std::string
{
    return std::format("{},{},{}", arms::names[arm], block_name(b), slot);
}

// ---------------------------------------------------------------------------------------------------------------------
// The first part: one record per start and step
// ---------------------------------------------------------------------------------------------------------------------

struct part1_record {
    std::int32_t job;
    std::int32_t start;
    std::int32_t memory;
    std::int32_t k;
    double leader_speed;
    double start_speed;
    double start_spacing;
    double end_time;
    double collided;
    double steps;
    double stop_residues;
    double guards;
    double window_guards;
    double window_emergency;
    double window_closing;
    double window_following;
    double window_free;
    double window_none;
    double mean_speed;
    double mean_leader_speed;
    double gap_slope;
    double detrended_spacing_range;
    double speed_range;
    double dv_range;
    double final_spacing;
    double mean_spacing;
    double spacing_std;
    double slope_first_half;
    double slope_second_half;
    double spacing_low_first_half;
    double spacing_high_first_half;
    double spacing_low_second_half;
    double spacing_high_second_half;
    double crossings;
    double periods;
    double period;
};

[[nodiscard]] inline auto part1_record_of(const std::size_t job, const start_record& r, const step_record& s)
    -> part1_record
{
    const auto& w = s.window;
    const auto& h = s.halves;
    const auto& reg = s.window_regimes;
    const auto d = [](const std::size_t x) { return static_cast<double>(x); };
    return {static_cast<std::int32_t>(job), static_cast<std::int32_t>(r.spec.start), r.spec.memory.sign(),
            static_cast<std::int32_t>(s.k), r.spec.leader_speed, r.spec.speed, r.spec.spacing, s.end_time,
            s.counts.collided ? 1.0 : 0.0, d(s.counts.steps), d(s.counts.stop_residues),
            d(s.counts.guard_activations), d(s.window_guards), d(reg[0]), d(reg[1]),
            d(reg[2]), d(reg[3]), d(reg[4]), w.mean_v, w.mean_v_leader, w.slope, w.detrended_range, w.speed_range,
            w.dv_range, w.final_spacing, w.mean_spacing, w.spacing_std, h.slope_first, h.slope_second, h.low_first,
            h.high_first, h.low_second, h.high_second, d(s.oscillation.crossings), d(s.oscillation.periods),
            s.oscillation.period};
}

static_assert(regime_codes == 5, "the record names the four regimes of Wiedemann 99 and none");

[[nodiscard]] inline auto part1_records_of(const part1_job& j) -> std::uint64_t
{
    return part1_starts_of(j) * part1_steps.size();
}

[[nodiscard]] inline auto part1_job_rows(std::generator<part1_job> jobs) -> std::generator<std::string>
{
    co_yield std::string{"job,arm,block,slot,speed_index,speed,first_record,records\n"};
    auto first = std::uint64_t{0};
    auto number = std::size_t{0};
    for (const auto& j : jobs) {
        const auto n = part1_records_of(j);
        co_yield std::format("{},{},{},{},{},{}\n", number++, arm_cells(j.arm, j.vectors, j.slot), j.speed_index,
                             part1_speeds[j.speed_index], first, n);
        first += n;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The second part: one record per job, the fixed fields and then the arrays of the replicates and the pairs
// ---------------------------------------------------------------------------------------------------------------------

struct part2_record {
    std::int32_t job;
    std::int32_t replicates;
    std::int32_t replicates_kept;
    std::int32_t replicates_collided;
    double bins;
    double area;  // the mean of the pair areas of different kept replicates; not a number with fewer than two
    double mean_path_area;
    double raw_median_area;
    double raw_mean_area;
    double raw_cycles;
    double scatter_spacing;
    double scatter_speed;
    double own_std_spacing;
    double own_range_spacing;
    double kept_emergency;
    double kept_closing;
    double kept_following;
    double kept_free;
    double kept_none;
    double kept_guards;
    double gap_change_per_cycle;
    double own_period;
    double own_orbit_area;
    double own_periods;
};

// The bytes of a second part's record: the fixed fields, then four float64 arrays of one value per replicate (the own
// area, the sum of its pair areas with the other kept replicates, its empty bins and whether it collided; the first
// two not a number for a replicate that collided), then the float32 pair areas of the kept replicates (i, j), i < j,
// in row-major order, not a number after the last.
[[nodiscard]] constexpr auto part2_record_bytes(const replication& rep) noexcept -> std::uint64_t
{
    const auto bytes = sizeof(part2_record) + 4 * rep.replicates * sizeof(double) + rep.pairs() * sizeof(float);
    return (bytes + 7) / 8 * 8;
}

[[nodiscard]] inline auto part2_bytes_of(const std::size_t job, const loop_result& r, const replication& rep)
    -> std::vector<std::byte>
{
    const auto d = [](const std::size_t x) { return static_cast<double>(x); };
    const auto head = part2_record{static_cast<std::int32_t>(job), static_cast<std::int32_t>(rep.replicates),
                                   static_cast<std::int32_t>(r.replicates_kept),
                                   static_cast<std::int32_t>(r.replicates_collided), d(r.bins), r.pairs.area,
                                   r.mean_path_area, r.raw_median_area, r.raw_mean_area, d(r.raw_cycles),
                                   r.scatter_spacing, r.scatter_speed, r.own_std_spacing, r.own_range_spacing,
                                   r.regimes[0], r.regimes[1], r.regimes[2], r.regimes[3], r.regimes[4],
                                   r.guards, r.gap_change_per_cycle, r.own.period, r.own.orbit_area, d(r.own.periods)};
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    auto own = std::vector<double>(rep.replicates, nan);
    auto sums = std::vector<double>(rep.replicates, nan);
    auto kept = std::size_t{0};
    for (std::size_t i = 0; i < r.collided.size(); ++i) {
        if (r.collided[i] == 0.0) {
            own[i] = r.pairs.own[kept];
            sums[i] = r.pairs.sums[kept];
            ++kept;
        }
    }
    auto pairs = std::vector<float>(rep.pairs(), std::numeric_limits<float>::quiet_NaN());
    std::ranges::transform(r.pairs.pairs, pairs.begin(), [](const double x) { return static_cast<float>(x); });
    auto out = std::vector<std::byte>(part2_record_bytes(rep), std::byte{0});
    auto at = std::size_t{0};
    const auto put = [&](const std::span<const std::byte> b) {
        std::memcpy(out.data() + at, b.data(), b.size());
        at += b.size();
    };
    put(bytes_of(head));
    for (const auto* a : std::array<const std::vector<double>*, 4>{&own, &sums, &r.empty_bins, &r.collided}) {
        auto padded = *a;
        padded.resize(rep.replicates, nan);
        put(std::as_bytes(std::span{padded}));
    }
    put(std::as_bytes(std::span{pairs}));
    return out;
}

[[nodiscard]] inline auto part2_job_rows(std::generator<part2_job> jobs) -> std::generator<std::string>
{
    co_yield std::string{"job,arm,block,slot,kind,v_max,v_min,period_index,period,k,repeat,record\n"};
    auto number = std::size_t{0};
    for (const auto& j : jobs) {
        const auto& c = j.config;
        const auto kind = std::string_view{j.steady ? "steady" : "cosine"};
        co_yield std::format("{},{},{},{},{},{},{},{},{},{}\n", number, arm_cells(j.arm, j.vectors, j.slot), kind,
                             c.v_max, c.v_min, c.period_index, c.period, j.k, j.repeat, number);
        ++number;
    }
}

using part2_done = done<part2_job, part2_result>;

[[nodiscard]] inline auto path_rows(const std::span<const part2_done> results) -> std::generator<std::string>
{
    co_yield std::string{"arm,block,slot,v_max,v_min,period,offset,samples\n"};
    auto offset = std::size_t{0};
    for (const auto& d : results) {
        if (d.result.path.empty()) {
            continue;
        }
        const auto& c = d.job.config;
        co_yield std::format("{},{},{},{},{},{}\n", arm_cells(d.job.arm, d.job.vectors, d.job.slot), c.v_max, c.v_min,
                             c.period, offset, d.result.path.size());
        offset += d.result.path.size();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The replays: one record per frame
// ---------------------------------------------------------------------------------------------------------------------

struct replay_frame {
    float speed;
    float gap;
};

[[nodiscard]] inline auto replay_job_rows(std::generator<replay_job> jobs, const std::span<const cf::Episode> eps)
    -> std::generator<std::string>
{
    co_yield std::string{"job,episode,run,follower,leader,arm,block,slot,first_record,frames\n"};
    auto first = std::uint64_t{0};
    auto number = std::size_t{0};
    for (const auto& j : jobs) {
        const auto& h = eps[j.episode].header;
        const auto n = eps[j.episode].frames.size();
        co_yield std::format("{},{},{},{},{},{},{},{}\n", number++, h.episode_id, h.lane, h.follower_id, h.leader_id,
                             arm_cells(j.arm, j.vectors, j.slot), first, n);
        first += n;
    }
}

[[nodiscard]] inline auto replay_bytes(const recorded_replay& r) -> std::vector<std::byte>
{
    auto frames = std::vector<replay_frame>(r.speed.size());
    for (std::size_t f = 0; f < frames.size(); ++f) {
        frames[f] = {r.speed[f], r.gap[f]};
    }
    const auto b = std::as_bytes(std::span{frames});
    return {b.begin(), b.end()};
}

// The flags of each replay, written as a table when every job is done.
using replay_done = done<replay_job, recorded_replay>;

using replay_flags = std::pair<std::size_t, std::array<std::size_t, 4>>;

[[nodiscard]] inline auto replay_flag_rows(const std::span<const replay_flags> flags) -> std::generator<std::string>
{
    co_yield std::string{"job,collided,gap_exceeded,clamped_start,emergency_steps\n"};
    for (const auto& [job, f] : flags) {
        co_yield std::format("{},{},{},{},{}\n", job, f[0], f[1], f[2], f[3]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The fourth and fifth parts, and the check of the build
// ---------------------------------------------------------------------------------------------------------------------

using part4_done = done<part4_job, ring_result>;
using part5_done = done<part5_job, std::vector<start_replay>>;

[[nodiscard]] inline auto car_rows(const std::span<const part4_done> results, const std::span<const ring_spec> rings)
    -> std::generator<std::string>
{
    co_yield std::string{"run,arm,block,slot,car,length,mean_speed,speed_std,collided\n"};
    for (const auto& d : results) {
        const auto& ring = rings[d.job.ring];
        const auto collided = d.result.collided ? 1 : 0;
        for (std::size_t i = 0; i < ring.lengths.size(); ++i) {
            co_yield std::format("{},{},{},{},{},{},{}\n", ring.run, arm_cells(d.job.arm, d.job.vectors, d.job.slot),
                                 i, ring.lengths[i], d.result.mean_speed[i], d.result.speed_std[i], collided);
        }
    }
}

[[nodiscard]] inline auto edie_rows(const std::span<const part4_done> results, const std::span<const ring_spec> rings)
    -> std::generator<std::string>
{
    co_yield std::string{"run,arm,block,slot,t_start,x_start,flow,density,speed\n"};
    const auto area = edie_seconds * edie_metres;
    for (const auto& d : results) {
        for (std::size_t t = 0; t < edie_times; ++t) {
            for (std::size_t x = 0; x < edie_places; ++x) {
                const auto& c = d.result.cells[t][x];
                // A cell that no car entered has no speed, and its cell is empty.
                const auto speed = (c.time > 0.0) ? std::format("{}", c.distance / c.time) : std::string{};
                co_yield std::format("{},{},{},{},{},{},{}\n", rings[d.job.ring].run,
                                     arm_cells(d.job.arm, d.job.vectors, d.job.slot),
                                     static_cast<double>(ring_kept_from) + edie_seconds * static_cast<double>(t),
                                     edie_metres * static_cast<double>(x), c.distance / area, c.time / area, speed);
            }
        }
    }
}

[[nodiscard]] inline auto part5_rows(const std::span<const part5_done> results, const std::span<const run_group> groups,
                                     const std::span<const cf::Episode> eps) -> std::generator<std::string>
{
    co_yield std::string{"group,arm,block,slot,start_episode,leader_episode,start_gap,start_speed,leader_mean_speed,"
                         "final_gap,collided\n"};
    for (const auto& d : results) {
        for (const auto& r : d.result) {
            const auto leader = r.leader_run < 0 ? std::string{"steady"}
                                                 : std::format("{}", eps[static_cast<std::size_t>(r.leader_run)]
                                                                         .header.episode_id);
            const auto collided = r.collided ? 1 : 0;
            co_yield std::format("{},{},{},{},{},{},{},{},{}\n", groups[d.job.group].name,
                                 arm_cells(d.job.arm, d.job.vectors, d.job.slot), eps[r.start_run].header.episode_id,
                                 leader, r.start_gap, r.start_speed, r.leader_mean_speed, r.final_gap, collided);
        }
    }
}

[[nodiscard]] inline auto check_rows(const std::span<const check_row> rows) -> std::generator<std::string>
{
    co_yield std::string{"episode,path,slot,k,frames,mismatches,first_mismatch,emergency_steps,collided,"
                         "frames_compared\n"};
    for (const auto& r : rows) {
        co_yield std::format("{},{},{},{},{},{},{},{},{},{}\n", r.episode, r.path, r.slot, r.k, r.frames, r.mismatches,
                             cell(r.first_mismatch), r.emergency_steps, r.collided ? 1 : 0, r.compared);
    }
}

// Writes float32 records from each result's arrays, in the order of the index.
template <class Results, class Write>
[[nodiscard]] auto write_binary(const fs::path& path, const Results& results, const Write& write_one) -> result<void>
{
    auto out = std::ofstream(path, std::ios::binary);
    for (const auto& d : results) {
        write_one(out, d);
    }
    out.close();
    if (!out) {
        return std::unexpected(std::format("cannot write {}", path.string()));
    }
    return {};
}

} // namespace rate_test
