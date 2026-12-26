// The test of equilibria and hysteresis in car-following: each model behind a leader at a constant speed, its loop
// behind a slowly varying leader, its replays behind recorded leaders, its rings, and its starts behind the leaders of a
// group of runs.
//
// Usage:
//   rate_test --part 1|2 --out-dir <folder> [--vectors <file>] [--arms a,b,...] [--blocks b,...] [--threads N]
//             [--replicates N] [--kept-cycles N]
//   rate_test --part 3|4|6 --out-dir <folder> --episodes-dir <folder> --ids <file> [--vectors <file>] [--arms ...]
//             [--blocks ...] [--threads N]
//   rate_test --part 5 --out-dir <folder> --episodes-dir <folder> --ids <file> --groups <file> [...]
//   rate_test --check-build --vectors <file> --episodes-dir <folder> --ids <file> --out-dir <folder>
//   rate_test --constants --out-dir <folder>
//
// --arms names the arms to run, by the names of arms.hpp, and --blocks the blocks of the file of vectors; the default
// is every arm that takes part and every block it runs. The file of vectors is needed unless only the controls run.
// --ids names a file of episode identifiers, one per line, and the program reads the episodes of those identifiers
// and no other. --groups names the fifth part's groups. --replicates and --kept-cycles set the second part's
// replicates and kept cycles, 128 and 6 by default. --constants writes the constants of the controls, the grids and
// the boxes as a table. The program never lists a folder. It writes its tables, its binary files and
// rate_test_record.txt into the output folder and nothing anywhere else, and refuses a folder that holds any of them.
// It measures no time.
//
// Exit codes: 0 when every file was written, 2 for bad arguments, 3 when an input could not be read, 4 when the output
// folder was refused, 5 when a worker failed, 6 when an output could not be written, 7 when the check of the build
// found a difference, and 70 when an exception stopped the program.

#include "io.hpp"
#include "jobs.hpp"
#include "output.hpp"
#include "pool.hpp"
#include "record.hpp"
#include "records.hpp"
#include "vectors.hpp"

#include "car_following/models/idm.hpp"
#include "car_following/models/w99.hpp"
#include "car_following/program_main.hpp"
#include "car_following/reflect.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rate_test {
namespace {

constexpr std::string_view usage =
    "usage: rate_test --part 1|2|3|4|5|6 --out-dir <folder> [--vectors <file>] [--arms a,b,...] [--blocks b,...] "
    "[--episodes-dir <folder>] [--ids <file>] [--groups <file>] [--threads N] [--replicates N] [--kept-cycles N]\n"
    "       rate_test --check-build --vectors <file> --episodes-dir <folder> --ids <file> --out-dir <folder>\n"
    "       rate_test --constants --out-dir <folder>";

struct failure {
    int code;
    error message;
};

template <class T>
using checked = std::expected<T, failure>;

constexpr std::array<std::string_view, 11> flags{"--part",    "--out-dir", "--vectors",    "--arms",       "--blocks",
                                                 "--threads", "--ids",     "--episodes-dir", "--groups", "--replicates",
                                                 "--kept-cycles"};
constexpr std::array<std::string_view, 2> switches{"--check-build", "--constants"};

using flag_map = std::map<std::string_view, std::string_view>;

// The value after each flag. A flag given twice, an unknown flag or a flag with no value makes the arguments invalid.
[[nodiscard]] auto collect_flags(const std::span<const std::string_view> words) -> std::optional<flag_map>
{
    auto out = flag_map{};
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (std::ranges::contains(switches, words[i])) {
            if (!out.emplace(words[i], "").second) {
                return std::nullopt;
            }
            continue;
        }
        const auto known = std::ranges::contains(flags, words[i]) && i + 1 < words.size();
        if (!known || !out.emplace(words[i], words[i + 1]).second) {
            return std::nullopt;
        }
        ++i;
    }
    return out;
}

[[nodiscard]] auto value_of(const flag_map& f, const std::string_view key) -> std::optional<std::string_view>
{
    const auto it = f.find(key);
    return (it == f.end()) ? std::nullopt : std::optional{it->second};
}

[[nodiscard]] auto parse_arms(const std::optional<std::string_view> list) -> std::optional<std::vector<std::size_t>>
{
    if (!list) {
        return std::views::iota(std::size_t{0}, arms::size) | std::ranges::to<std::vector<std::size_t>>();
    }
    auto out = std::vector<std::size_t>{};
    for (const auto name : detail::split_commas(*list)) {
        const auto a = arm_index(name);
        if (!a || std::ranges::contains(out, *a)) {
            return std::nullopt;
        }
        out.push_back(*a);
    }
    return out;
}

// The blocks named, or every block when none is named; nothing when a name is unknown or repeated.
[[nodiscard]] auto parse_blocks(const std::optional<std::string_view> list)
    -> std::optional<std::optional<std::vector<block>>>
{
    if (!list) {
        return std::optional<std::vector<block>>{};
    }
    auto out = std::vector<block>{};
    for (const auto name : detail::split_commas(*list)) {
        const auto b = detail::block_named(name);
        if (!b || *b == block::control || std::ranges::contains(out, *b)) {
            return std::nullopt;
        }
        out.push_back(*b);
    }
    return std::optional{out};
}

[[nodiscard]] auto count_of(const flag_map& f, const std::string_view key, const std::size_t fallback,
                            const std::size_t lowest, const std::size_t highest) -> std::optional<std::size_t>
{
    const auto n = value_of(f, key)
                       .transform([](const std::string_view s) { return detail::parse_number<std::size_t>(s); })
                       .value_or(std::optional{fallback});
    return (n && *n >= lowest && *n <= highest) ? n : std::nullopt;
}

[[nodiscard]] auto mode_of(const flag_map& f) -> std::optional<std::string>
{
    const auto chosen = static_cast<int>(f.contains("--check-build")) + static_cast<int>(f.contains("--constants"))
                        + static_cast<int>(f.contains("--part"));
    if (chosen != 1) {
        return std::nullopt;
    }
    if (f.contains("--check-build")) {
        return "check";
    }
    if (f.contains("--constants")) {
        return "constants";
    }
    const auto p = std::string{*value_of(f, "--part")};
    constexpr auto parts = std::array<std::string_view, 6>{"1", "2", "3", "4", "5", "6"};
    return std::ranges::contains(parts, p) ? std::optional{"part" + p} : std::nullopt;
}

// Whether the inputs a mode needs were given.
[[nodiscard]] auto inputs_given(const run_request& r) -> bool
{
    const auto recorded = std::array<std::string_view, 5>{"part3", "part4", "part5", "part6", "check"};
    if (std::ranges::contains(recorded, r.mode) && (r.inputs_path.empty() || r.ids_path.empty())) {
        return false;
    }
    return !(r.mode == "part5" && r.groups_path.empty()) && !(r.mode == "check" && r.vectors_path.empty());
}

[[nodiscard]] auto parse_request(const std::span<const std::string_view> words) -> checked<run_request>
{
    const auto f = collect_flags(words);
    const auto bad = std::unexpected(failure{2, std::string{usage}});
    if (!f || !value_of(*f, "--out-dir")) {
        return bad;
    }
    const auto mode = mode_of(*f);
    const auto chosen = parse_arms(value_of(*f, "--arms"));
    const auto blocks = parse_blocks(value_of(*f, "--blocks"));
    const auto threads = count_of(*f, "--threads", default_threads, 1, max_threads);
    const auto replicates = count_of(*f, "--replicates", replication{}.replicates, 3, most_replicates);
    const auto kept = count_of(*f, "--kept-cycles", replication{}.kept_cycles, 1, 64);
    if (!mode || !chosen || !blocks || !threads || !replicates || !kept) {
        return bad;
    }
    const auto text = [&](const std::string_view key) { return std::string{value_of(*f, key).value_or("")}; };
    auto r = run_request{*mode,
                         run_plan{*chosen, *blocks, replication{*replicates, *kept}},
                         *threads,
                         text("--vectors"),
                         text("--episodes-dir"),
                         text("--ids"),
                         text("--groups"),
                         words | std::ranges::to<std::vector<std::string>>()};
    if (!inputs_given(r)) {
        return bad;
    }
    return r;
}

// The blocks of the file of vectors that a run needs: those its arms run in its part, and for the check of the build
// the blocks of its kernel paths.
[[nodiscard]] auto needed_blocks(const run_request& r) -> std::vector<block>
{
    if (r.mode == "check") {
        return {block::idm_10_20, block::w99_sumo, block::w99_chaudhari};
    }
    const auto modes = std::map<std::string, part>{{"part1", part::one},   {"part2", part::two},
                                                   {"part3", part::three}, {"part4", part::four},
                                                   {"part5", part::five},  {"part6", part::six}};
    if (!modes.contains(r.mode)) {
        return {};
    }
    const auto p = modes.at(r.mode);
    auto out = std::vector<block>{};
    for (const auto a : arms_in(r.plan, p)) {
        const auto f = arms::families[a];
        const auto found = (p == part::one)   ? blocks_of_family(f)
                           : (p == part::two) ? part2_blocks_of_family(f)
                                              : std::vector<block>{replay_block(f, p)};
        for (const auto b : found) {
            if (b != block::control && runs_block(r.plan, b)) {
                out.push_back(b);
            }
        }
    }
    return out;
}

// Refuses a store that lacks a block the run needs, since its arm would otherwise get no jobs and empty files.
[[nodiscard]] auto checked_blocks(vector_store store, const run_request& r) -> checked<vector_store>
{
    for (const auto b : needed_blocks(r)) {
        if (store.slots(b) == 0) {
            return std::unexpected(failure{3, std::format("the file of vectors lacks the block {}, which the run needs",
                                                          block_name(b))});
        }
    }
    return store;
}

// The vectors, read when a chosen arm needs them.
[[nodiscard]] auto load_vectors(const run_request& r) -> checked<vector_store>
{
    if (r.vectors_path.empty()) {
        return checked_blocks(vector_store{}, r).transform_error([](const failure& f) {
            return failure{2, f.message + "; give --vectors"};
        });
    }
    return read_vectors(r.vectors_path)
        .transform_error([](const error& e) { return failure{3, e}; })
        .and_then([&](vector_store s) { return checked_blocks(std::move(s), r); });
}

template <class Job, class Result, class Work>
[[nodiscard]] auto run_jobs(std::generator<Job> jobs, const run_request& r, const Work& work)
    -> checked<std::vector<done<Job, Result>>>
{
    const auto one = [&](const Job& j) {
        auto result = visit_arm(j.arm, [&]<class A>(std::type_identity<A>) {
            return work.template operator()<A>(j);
        });
        return done<Job, Result>{j, std::move(result)};
    };
    return run_pool<done<Job, Result>>(std::move(jobs), r.threads, one, true)
        .transform_error([](const error& e) { return failure{5, e}; });
}

// Every job's result handed to a sink as its job ends.
template <class Job, class Work, class Sink>
[[nodiscard]] auto run_jobs_into(std::generator<Job> jobs, const run_request& r, const Work& work, const Sink& sink)
    -> checked<void>
{
    const auto one = [&](const Job& j) {
        return visit_arm(j.arm, [&]<class A>(std::type_identity<A>) {
            return work.template operator()<A>(j);
        });
    };
    return run_pool_into(std::move(jobs), r.threads, one, sink, true).transform_error([](const error& e) {
        return failure{5, e};
    });
}

[[nodiscard]] auto written(const result<void>& w) -> checked<void>
{
    if (!w) {
        return std::unexpected(failure{6, w.error()});
    }
    return {};
}

[[nodiscard]] auto finish(const fs::path& dir, const run_request& r, const vector_store& store,
                          const std::string& counts) -> checked<void>
{
    return written(write_pieces(dir / record_file_name, [](std::string text) -> std::generator<std::string> {
        co_yield text;
    }(record_text(r, store, counts))));
}

// The number of records of each job, in order.
template <class Job, class Count>
[[nodiscard]] auto counts_of(std::generator<Job> jobs, const Count& count) -> std::vector<std::uint64_t>
{
    return std::move(jobs) | std::views::transform(count) | std::ranges::to<std::vector<std::uint64_t>>();
}

// Opens a file of records of type R with the given extra header lines.
template <class R>
[[nodiscard]] auto open_records(record_file& file, const fs::path& path, const std::string_view kind,
                                const std::uint64_t record_bytes, const std::uint64_t records,
                                const std::string& extra) -> checked<void>
{
    const auto header = header_text<R>(kind, record_bytes, records, extra);
    if (!header) {
        return std::unexpected(failure{6, header.error()});
    }
    return written(file.open(path, *header, record_bytes, records));
}

// ---------------------------------------------------------------------------------------------------------------------
// The first and second parts
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] auto run_part1(const fs::path& dir, const run_request& r, const vector_store& store) -> checked<void>
{
    const auto first = first_records(counts_of(part1_jobs(r.plan, store), part1_records_of));
    auto file = record_file{};
    const auto opened = written(write_pieces(dir / part1_jobs_file, part1_job_rows(part1_jobs(r.plan, store))))
                            .and_then([&] {
                                return open_records<part1_record>(file, dir / starts_file, "part1_starts",
                                                                  sizeof(part1_record), first.back(), "");
                            });
    if (!opened) {
        return opened;
    }
    const auto work = [&]<class A>(const part1_job& j) { return part1_work<A>(j, store); };
    const auto sink = [&](const std::size_t number, const part1_job& /*j*/,
                          const std::vector<start_record>& starts) -> result<void> {
        auto records = std::vector<part1_record>{};
        for (const auto& s : starts) {
            for (const auto& step : s.steps) {
                records.push_back(part1_record_of(number, s, step));
            }
        }
        return file.write_at(first[number], std::as_bytes(std::span{records}));
    };
    return run_jobs_into(part1_jobs(r.plan, store), r, work, sink)
        .and_then([&] { return written(file.close()); })
        .and_then([&] {
            return finish(dir, r, store, std::format("  {} jobs, {} records\n", first.size() - 1, first.back()));
        });
}

[[nodiscard]] auto write_paths(const fs::path& dir, std::vector<std::pair<std::size_t, part2_done>> kept)
    -> checked<void>
{
    std::ranges::sort(kept, {}, [](const auto& p) { return p.first; });
    const auto results = kept | std::views::values | std::ranges::to<std::vector>();
    return written(write_pieces(dir / paths_index_file, path_rows(results))).and_then([&] {
        return written(write_binary(dir / paths_file, results, [](std::ofstream& out, const part2_done& d) {
            out.write(reinterpret_cast<const char*>(d.result.path.data()),
                      static_cast<std::streamsize>(d.result.path.size() * sizeof(path_sample)));
        }));
    });
}

[[nodiscard]] auto run_part2(const fs::path& dir, const run_request& r, const vector_store& store) -> checked<void>
{
    const auto jobs = std::ranges::distance(part2_jobs(r.plan, store));
    const auto bytes = part2_record_bytes(r.plan.rep);
    auto file = record_file{};
    const auto extra = std::format("replicates {}\npairs {}\n", r.plan.rep.replicates, r.plan.rep.pairs());
    const auto opened = written(write_pieces(dir / part2_jobs_file, part2_job_rows(part2_jobs(r.plan, store))))
                            .and_then([&] {
                                return open_records<part2_record>(file, dir / loops_file, "part2_loops", bytes,
                                                                  static_cast<std::uint64_t>(jobs), extra);
                            });
    if (!opened) {
        return opened;
    }
    auto paths = std::vector<std::pair<std::size_t, part2_done>>{};
    auto paths_lock = std::mutex{};
    const auto work = [&]<class A>(const part2_job& j) { return part2_work<A>(j, store, r.plan.rep); };
    const auto sink = [&](const std::size_t number, const part2_job& j, part2_result res) -> result<void> {
        const auto w = file.write_at(number, part2_bytes_of(number, res.loop, r.plan.rep));
        if (!res.path.empty()) {
            const std::scoped_lock _(paths_lock);
            paths.emplace_back(number, part2_done{j, {loop_result{}, std::move(res.path)}});
        }
        return w;
    };
    return run_jobs_into(part2_jobs(r.plan, store), r, work, sink)
        .and_then([&] { return written(file.close()); })
        .and_then([&] { return write_paths(dir, std::move(paths)); })
        .and_then([&] { return finish(dir, r, store, std::format("  {} jobs\n", jobs)); });
}

// ---------------------------------------------------------------------------------------------------------------------
// The parts on recorded episodes
// ---------------------------------------------------------------------------------------------------------------------

using listed_episodes = std::pair<std::vector<std::int32_t>, std::vector<cf::Episode>>;

[[nodiscard]] auto read_listed(const run_request& r) -> checked<listed_episodes>
{
    return read_text(r.ids_path)
        .and_then([](const std::string& t) { return read_ids(data_lines(t, false)); })
        .and_then([&](std::vector<std::int32_t> ids) {
            return read_episodes(r.inputs_path, ids).transform([&](std::vector<cf::Episode> eps) {
                return std::pair{std::move(ids), std::move(eps)};
            });
        })
        .transform_error([](const error& e) { return failure{3, e}; });
}

[[nodiscard]] auto run_replays(const fs::path& dir, const run_request& r, const vector_store& store, const part p,
                               const std::span<const cf::Episode> eps) -> checked<void>
{
    const auto [jobs_name, frames_name] = (p == part::three) ? std::pair{part3_jobs_file, part3_replays_file}
                                                             : std::pair{part6_jobs_file, part6_replays_file};
    const auto first = first_records(counts_of(replay_jobs(r.plan, store, eps.size(), p), [&](const replay_job& j) {
        return static_cast<std::uint64_t>(eps[j.episode].frames.size());
    }));
    auto file = record_file{};
    auto table = replay_job_rows(replay_jobs(r.plan, store, eps.size(), p), eps);
    const auto opened = written(write_pieces(dir / jobs_name, std::move(table)))
                            .and_then([&] {
                                return open_records<replay_frame>(file, dir / frames_name, frames_name,
                                                                  sizeof(replay_frame), first.back(), "");
                            });
    if (!opened) {
        return opened;
    }
    auto flags_held = std::vector<replay_flags>{};
    auto lock = std::mutex{};
    const auto work = [&]<class A>(const replay_job& j) { return replay_work<A>(j, store, eps); };
    const auto sink = [&](const std::size_t number, const replay_job& /*j*/, const recorded_replay& rep) -> result<void> {
        {
            const std::scoped_lock _(lock);
            flags_held.push_back({number, {rep.collided ? 1U : 0U, rep.gap_exceeded ? 1U : 0U,
                                           rep.clamped_start ? 1U : 0U, rep.emergency_steps}});
        }
        return file.write_at(first[number], replay_bytes(rep));
    };
    const auto flags_name = (p == part::three) ? "part3_flags.csv" : "part6_flags.csv";
    return run_jobs_into(replay_jobs(r.plan, store, eps.size(), p), r, work, sink)
        .and_then([&] { return written(file.close()); })
        .and_then([&] {
            std::ranges::sort(flags_held, {}, [](const auto& x) { return x.first; });
            return written(write_pieces(dir / flags_name, replay_flag_rows(flags_held)));
        })
        .and_then([&] {
            return finish(dir, r, store, std::format("  {} episodes, {} replays\n", eps.size(), first.size() - 1));
        });
}

[[nodiscard]] auto run_part4(const fs::path& dir, const run_request& r, const vector_store& store,
                             const std::span<const cf::Episode> eps) -> checked<void>
{
    const auto rings = rings_from_headers(eps);
    if (!rings) {
        return std::unexpected(failure{3, rings.error()});
    }
    const auto work = [&]<class A>(const part4_job& j) { return part4_work<A>(j, store, *rings); };
    return run_jobs<part4_job, ring_result>(part4_jobs(r.plan, store, rings->size()), r, work)
        .and_then([&](const auto& results) {
            return written(write_pieces(dir / cars_file, car_rows(results, *rings)))
                .and_then([&] { return written(write_pieces(dir / edie_file, edie_rows(results, *rings))); })
                .and_then([&] {
                    return finish(dir, r, store, std::format("  {} rings, {} runs\n", rings->size(), results.size()));
                });
        });
}

[[nodiscard]] auto run_part5(const fs::path& dir, const run_request& r, const vector_store& store,
                             const std::span<const std::int32_t> ids, const std::span<const cf::Episode> eps)
    -> checked<void>
{
    const auto groups = read_text(r.groups_path).and_then([&](const std::string& t) { return parse_groups(t, ids); });
    if (!groups) {
        return std::unexpected(failure{3, groups.error()});
    }
    const auto work = [&]<class A>(const part5_job& j) { return part5_work<A>(j, store, eps, *groups); };
    return run_jobs<part5_job, std::vector<start_replay>>(part5_jobs(r.plan, store, groups->size()), r, work)
        .and_then([&](const auto& results) {
            return written(write_pieces(dir / part5_file, part5_rows(results, *groups, eps))).and_then([&] {
                return finish(dir, r, store, std::format("  {} groups, {} jobs\n", groups->size(), results.size()));
            });
        });
}

// The check of the build, on one thread, since it is small.
[[nodiscard]] auto run_check(const fs::path& dir, const run_request& r, const vector_store& store,
                             const std::span<const cf::Episode> eps) -> checked<void>
{
    const auto params_of = [&]<class A>(std::type_identity<A>, const std::size_t slot) {
        return parameters_at<A>(store, block_of(A::family, false), slot);
    };
    auto rows = std::vector<check_row>{};
    for (const auto& ep : eps) {
        std::ranges::move(check_episode(ep, params_of), std::back_inserter(rows));
    }
    const auto differing = std::ranges::count_if(rows, [](const check_row& c) { return c.mismatches > 0; });
    const auto collided = std::ranges::count_if(rows, [](const check_row& c) {
        return c.collided;
    });
    return written(write_pieces(dir / checks_file, check_rows(rows)))
        .and_then([&] {
            return finish(dir, r, store,
                          std::format("  {} episodes, {} comparisons, {} with a difference, {} whose loop collided and"
                                      " was compared up to its collision\n",
                                      eps.size(), rows.size(), differing, collided));
        })
        .and_then([&]() -> checked<void> {
            if (differing > 0) {
                return std::unexpected(failure{7, std::format("{} comparisons differ; see {}", differing, checks_file)});
            }
            return {};
        });
}

// ---------------------------------------------------------------------------------------------------------------------
// The constants
// ---------------------------------------------------------------------------------------------------------------------

template <template <class> class Params>
[[nodiscard]] auto box_rows(const std::string_view family) -> std::generator<std::string>
{
    constexpr auto& names = cf::parameter_names<Params>;
    constexpr auto& bounds = cf::parameter_bounds<Params>;
    for (std::size_t i = 0; i < names.size(); ++i) {
        co_yield std::format("box,{},{},lower,{}\n", family, names[i], bounds[i].lower);
        co_yield std::format("box,{},{},upper,{}\n", family, names[i], bounds[i].upper);
    }
}

// The constants of the controls, the grids and the boxes, one value per row.
[[nodiscard]] auto constant_rows() -> std::generator<std::string>
{
    co_yield std::string{"kind,owner,name,index,value\n"};
    for (std::size_t i = 0; i < period_count; ++i) {
        co_yield std::format("grid,part2,period,{},{}\n", i, period_at(i));
    }
    for (std::size_t i = 0; i < period_count; ++i) {
        for (const auto k : {std::size_t{1}, std::size_t{4}, std::size_t{16}, limit_step}) {
            co_yield std::format("grid,part2,bins,{}_{},{}\n", i, k, bins_for(period_at(i), k));
        }
    }
    for (std::size_t i = 0; i < size_sweep_v_min.size(); ++i) {
        co_yield std::format("grid,part2,size_v_min,{},{}\n", i, size_sweep_v_min[i]);
    }
    for (std::size_t i = 0; i < steady_speeds.size(); ++i) {
        co_yield std::format("grid,part2,steady_speed,{},{}\n", i, steady_speeds[i]);
    }
    for (std::size_t i = 0; i < part1_speeds.size(); ++i) {
        co_yield std::format("grid,part1,speed,{},{}\n", i, part1_speeds[i]);
    }
    co_yield std::format("grid,part2,warm_up,0,{}\ngrid,part2,warm_up_extra,0,{}\ngrid,part2,most_bins,0,{}\n",
                         warm_up_seconds, warm_up_extra, most_bins);
    for (const auto& row : box_rows<cf::w99_params>("w99")) {
        co_yield row;
    }
    for (const auto& row : box_rows<cf::idm_params>("idm")) {
        co_yield row;
    }
    for (const auto& row : box_rows<cf::ni_params>("ni")) {
        co_yield row;
    }
    co_yield std::format("arm,ni,leader_length,0,{}\narm,ni_double,leader_length,0,{}\n", ni_leader_length,
                         ni_leader_length);
}

[[nodiscard]] auto control_constant_rows() -> std::generator<std::string>
{
    for (std::size_t a = 0; a < arms::size; ++a) {
        auto rows = visit_arm(a, []<class A>(std::type_identity<A>) {
            auto out = std::string{};
            if constexpr (A::family == vector_family::control) {
                constexpr auto& names = cf::parameter_names<A::template params>;
                constexpr auto& values = cf::parameter_defaults<A::template params>;
                for (std::size_t i = 0; i < names.size(); ++i) {
                    out += std::format("control,{},{},0,{}\n", A::name, names[i], values[i]);
                }
            }
            return out;
        });
        co_yield rows;
    }
}

[[nodiscard]] auto run_constants(const fs::path& dir, const run_request& r) -> checked<void>
{
    return written(write_pieces(dir / constants_file, []() -> std::generator<std::string> {
               for (const auto& row : constant_rows()) {
                   co_yield row;
               }
               for (const auto& row : control_constant_rows()) {
                   co_yield row;
               }
           }()))
        .and_then([&] { return finish(dir, r, vector_store{}, "  the constants\n"); });
}

// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] auto files_of(const std::string& mode) -> std::vector<std::string_view>
{
    const auto table = std::map<std::string, std::vector<std::string_view>>{
        {"part1", {part1_jobs_file, starts_file, record_file_name}},
        {"part2", {part2_jobs_file, loops_file, paths_index_file, paths_file, record_file_name}},
        {"part3", {part3_jobs_file, part3_replays_file, "part3_flags.csv", record_file_name}},
        {"part4", {cars_file, edie_file, record_file_name}},
        {"part5", {part5_file, record_file_name}},
        {"part6", {part6_jobs_file, part6_replays_file, "part6_flags.csv", record_file_name}},
        {"check", {checks_file, record_file_name}},
        {"constants", {constants_file, record_file_name}}};
    return table.at(mode);
}

[[nodiscard]] auto dispatch_recorded(const fs::path& dir, const run_request& r, const vector_store& store)
    -> checked<void>
{
    return read_listed(r).and_then([&](const auto& listed) -> checked<void> {
        const auto& [ids, eps] = listed;
        if (r.mode == "part3") {
            return run_replays(dir, r, store, part::three, eps);
        }
        if (r.mode == "part6") {
            return run_replays(dir, r, store, part::six, eps);
        }
        if (r.mode == "part4") {
            return run_part4(dir, r, store, eps);
        }
        if (r.mode == "part5") {
            return run_part5(dir, r, store, ids, eps);
        }
        return run_check(dir, r, store, eps);
    });
}

[[nodiscard]] auto dispatch(const fs::path& dir, const run_request& r, const vector_store& store) -> checked<void>
{
    if (r.mode == "part1") {
        return run_part1(dir, r, store);
    }
    if (r.mode == "part2") {
        return run_part2(dir, r, store);
    }
    if (r.mode == "constants") {
        return run_constants(dir, r);
    }
    return dispatch_recorded(dir, r, store);
}

[[nodiscard]] auto run(const std::span<char*> argv) -> int
{
    const auto words = argv | std::views::drop(1)
                       | std::views::transform([](const char* w) { return std::string_view{w}; })
                       | std::ranges::to<std::vector>();
    const auto out = collect_flags(words).and_then([](const auto& f) { return value_of(f, "--out-dir"); });
    const auto outcome = parse_request(words).and_then([&](const run_request& r) {
        return load_vectors(r).and_then([&](const vector_store& store) {
            return prepare_out_dir(fs::path{*out}, files_of(r.mode))
                .transform_error([](const error& e) { return failure{4, e}; })
                .and_then([&](const fs::path& dir) { return dispatch(dir, r, store); });
        });
    });
    if (!outcome) {
        std::println(stderr, "{}", outcome.error().message);
        return outcome.error().code;
    }
    std::println("Done.");
    return 0;
}

} // namespace
} // namespace rate_test

int main(int argc, char** argv)
{
    return car_following::run_main([&] {
        return rate_test::run(std::span{argv, static_cast<std::size_t>(argc)});
    });
}
