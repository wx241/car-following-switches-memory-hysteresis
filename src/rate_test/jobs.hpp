// The jobs of each part, as lazy sequences over the arms, their vectors and the part's grid, and the work of a job.
//
// A job names an arm by its place in the list, the block and slot of its vector, and the part's own coordinates. Its
// work dispatches to the arm's own types once, so that the loop inside runs without a virtual call. An arm that does
// not take part in a part is never given one of its jobs. The jobs of a run are walked once before the run, to write
// the table of jobs and to fix the records each job owns, and again by the workers.
#pragma once

#include "arms.hpp"
#include "check.hpp"
#include "part1.hpp"
#include "part1_run.hpp"
#include "part2.hpp"
#include "part2_run.hpp"
#include "part3.hpp"
#include "part4.hpp"
#include "part5.hpp"
#include "vectors.hpp"

#include "car_following/episode.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <generator>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace rate_test {

// What a run takes: the arms by their places in the list, the blocks it is restricted to (none for every block), and
// the number of replicates and kept cycles of the second part.
struct run_plan {
    std::vector<std::size_t> arms;
    std::optional<std::vector<block>> blocks;
    replication rep;
};

// The arms of the plan that take part in p.
[[nodiscard]] inline auto arms_in(const run_plan& plan, const part p) -> std::generator<std::size_t>
{
    for (const auto a : plan.arms) {
        if (takes_part(arms::parts[a], p)) {
            co_yield a;
        }
    }
}

// Whether the plan runs a block; the controls' own block always runs.
[[nodiscard]] inline auto runs_block(const run_plan& plan, const block b) -> bool
{
    return b == block::control || !plan.blocks || std::ranges::contains(*plan.blocks, b);
}

// Every block of a family: for the intelligent driver model its three blocks of drawn vectors and idm_screened, and for
// Ni's model its published values and its drawn vectors.
[[nodiscard]] inline auto blocks_of_family(const vector_family f) -> std::vector<block>
{
    if (f == vector_family::idm) {
        return {block::idm_10_20, block::idm_2_8, block::idm_box, block::idm_screened};
    }
    if (f == vector_family::ni) {
        return {block::ni_published, block::ni_10_20};
    }
    return {block_of(f, false)};
}

// ---------------------------------------------------------------------------------------------------------------------
// The first part
// ---------------------------------------------------------------------------------------------------------------------

struct part1_job {
    std::size_t arm;
    block vectors;
    std::size_t slot;
    std::size_t speed_index;
};

[[nodiscard]] inline auto part1_jobs(const run_plan& plan, const vector_store& store) -> std::generator<part1_job>
{
    for (const auto a : arms_in(plan, part::one)) {
        for (const auto b : blocks_of_family(arms::families[a])) {
            if (!runs_block(plan, b)) {
                continue;
            }
            for (std::size_t slot = 0; slot < store.slots(b); ++slot) {
                for (std::size_t v = 0; v < speeds_of(a); ++v) {
                    co_yield part1_job{a, b, slot, v};
                }
            }
        }
    }
}

// The starts of a job: 120 for each starting state of the arm's memory.
[[nodiscard]] inline auto part1_starts_of(const part1_job& job) -> std::size_t
{
    return visit_arm(job.arm, []<class A>(std::type_identity<A>) { return memory_starts<A>().size(); })
           * starts_per_memory;
}

template <arm A>
[[nodiscard]] auto part1_work(const part1_job& job, const vector_store& store) -> std::vector<start_record>
{
    if constexpr (takes_part(A::parts, part::one)) {
        // Each job has its own ring, used by its starts in turn.
        auto workspace = part1_workspace{};
        const auto p = parameters_at<A>(store, job.vectors, job.slot);
        auto out = std::vector<start_record>{};
        for (const auto m : memory_starts<A>()) {
            for (const auto& spec : starts_at(job.speed_index, m)) {
                out.push_back(run_start<A>(p, spec, workspace));
            }
        }
        return out;
    } else {
        throw std::logic_error("an arm outside the first part was given its job");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The second part
// ---------------------------------------------------------------------------------------------------------------------

struct part2_job {
    std::size_t arm;
    block vectors;
    std::size_t slot;
    bool steady;
    leader_config config;      // the cosine leader, or the steady leader's period in config.period_index
    std::size_t steady_index;  // the steady leader's middle speed
    std::size_t repeat;        // 0 for the cosine leaders, 1 to 8 for the steady leader
    std::size_t k;
};

// The blocks an arm runs at behind a cosine leader whose top speed is v_top: the block of the range, for the
// intelligent driver model also idm_screened, and idm_box where the top speed is 20 m/s, and for Ni's model both its
// blocks where the top speed is 20 m/s and none below.
[[nodiscard]] inline auto part2_blocks(const vector_family f, const double v_top) -> std::vector<block>
{
    if (f == vector_family::ni) {
        return (v_top >= 10.0) ? blocks_of_family(f) : std::vector<block>{};
    }
    if (f != vector_family::idm) {
        return {block_of(f, false)};
    }
    auto out = std::vector<block>{block_of(f, v_top < 10.0), block::idm_screened};
    if (v_top >= 10.0) {
        out.push_back(block::idm_box);
    }
    return out;
}

// Whether an arm and block run the step of the limit: the arm without memory, and the two controls whose replicates
// are identical by construction, the optimal velocity model and the intelligent driver model at idm_screened.
[[nodiscard]] inline auto runs_limit_step(const std::size_t arm_index, const block b) -> bool
{
    const auto name = arms::names[arm_index];
    return name == "w99_sumo_memoryless" || name == "ovm" || (name == "idm" && b == block::idm_screened);
}

// The steps of an arm and block behind a cosine leader: the part's own, and k = 64 at the five longest periods for
// the arms that run the step of the limit.
[[nodiscard]] inline auto cosine_steps(const std::size_t arm_index, const block b, const leader_config& c)
    -> std::vector<std::size_t>
{
    auto out = std::vector<std::size_t>(part2_steps.begin(), part2_steps.end());
    if (runs_limit_step(arm_index, b) && is_longest(c.period_index)) {
        out.push_back(limit_step);
    }
    return out;
}

[[nodiscard]] inline auto cosine_jobs(const run_plan& plan, const vector_store& store) -> std::generator<part2_job>
{
    for (const auto a : arms_in(plan, part::two)) {
        for (const auto& c : part2_configs()) {
            for (const auto b : part2_blocks(arms::families[a], c.v_max)) {
                for (std::size_t slot = 0; runs_block(plan, b) && slot < store.slots(b); ++slot) {
                    for (const auto k : cosine_steps(a, b, c)) {
                        co_yield part2_job{a, b, slot, false, c, 0, 0, k};
                    }
                }
            }
        }
    }
}

// The blocks an arm runs at behind the steady leader at a middle speed: those of the cosine leaders of that range, and
// for Ni's model its published values alone, above 10 m/s.
[[nodiscard]] inline auto steady_blocks(const vector_family f, const double speed) -> std::vector<block>
{
    if (f == vector_family::ni) {
        return (speed >= 10.0) ? std::vector<block>{block::ni_published} : std::vector<block>{};
    }
    return part2_blocks(f, speed);
}

// Every block an arm of the family runs at in the second part, behind the cosine leaders and the steady leader.
[[nodiscard]] inline auto part2_blocks_of_family(const vector_family f) -> std::vector<block>
{
    auto out = std::vector<block>{};
    for (const auto& c : part2_configs()) {
        std::ranges::copy(part2_blocks(f, c.v_max), std::back_inserter(out));
    }
    for (const auto v : steady_speeds) {
        std::ranges::copy(steady_blocks(f, v), std::back_inserter(out));
    }
    std::ranges::sort(out);
    const auto [first, last] = std::ranges::unique(out);
    out.erase(first, last);
    return out;
}

[[nodiscard]] inline auto steady_jobs(const run_plan& plan, const vector_store& store) -> std::generator<part2_job>
{
    for (const auto a : arms_in(plan, part::two)) {
        for (std::size_t f = 0; f < steady_speeds.size(); ++f) {
            for (const auto b : steady_blocks(arms::families[a], steady_speeds[f])) {
                for (std::size_t slot = 0; runs_block(plan, b) && slot < store.slots(b); ++slot) {
                    for (const auto k : part2_steps) {
                        for (std::size_t repeat = 1; repeat <= steady_repeats; ++repeat) {
                            for (std::size_t i = period_count - longest_periods; i < period_count; ++i) {
                                const auto c = leader_config{0, steady_speeds[f], steady_speeds[f], i, period_at(i)};
                                co_yield part2_job{a, b, slot, true, c, f, repeat, k};
                            }
                        }
                    }
                }
            }
        }
    }
}

// The cosine jobs, then the steady leader's.
[[nodiscard]] inline auto part2_jobs(const run_plan& plan, const vector_store& store) -> std::generator<part2_job>
{
    for (const auto& j : cosine_jobs(plan, store)) {
        co_yield j;
    }
    for (const auto& j : steady_jobs(plan, store)) {
        co_yield j;
    }
}

struct part2_result {
    loop_result loop;
    std::vector<path_sample> path;
};

template <arm A>
[[nodiscard]] auto part2_work(const part2_job& job, const vector_store& store, const replication& rep) -> part2_result
{
    const auto p = parameters_at<A>(store, job.vectors, job.slot);
    auto out = part2_result{};
    if (job.steady) {
        out.loop = run_steady<A>(p, job.steady_index, job.config.period_index, job.k, job.repeat, rep);
        return out;
    }
    const auto keep = job.slot == 0 && job.k == 1;
    out.loop = run_cosine<A>(p, job.config, job.k, rep, keep ? &out.path : nullptr);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The replays: the third part on the Arizona episodes and the sixth on Jiang's
// ---------------------------------------------------------------------------------------------------------------------

struct replay_job {
    std::size_t arm;
    block vectors;
    std::size_t slot;
    std::size_t episode;
};

// The block of the intelligent driver model on each set of episodes: idm_2_8 on the Arizona rings, and idm_box on
// Jiang's episodes, whose leaders drive at speeds that neither screened range covers.
[[nodiscard]] constexpr auto replay_block(const vector_family f, const part p) noexcept -> block
{
    if (f == vector_family::idm) {
        return (p == part::three || p == part::four) ? block::idm_2_8 : block::idm_box;
    }
    return block_of(f, true);
}

[[nodiscard]] inline auto replay_jobs(const run_plan& plan, const vector_store& store, const std::size_t episodes,
                                      const part p) -> std::generator<replay_job>
{
    for (const auto a : arms_in(plan, p)) {
        const auto b = replay_block(arms::families[a], p);
        for (std::size_t slot = 0; runs_block(plan, b) && slot < store.slots(b); ++slot) {
            for (std::size_t e = 0; e < episodes; ++e) {
                co_yield replay_job{a, b, slot, e};
            }
        }
    }
}

template <arm A>
[[nodiscard]] auto replay_work(const replay_job& job, const vector_store& store, const std::span<const cf::Episode> eps)
    -> recorded_replay
{
    if constexpr (takes_part(A::parts, part::three) || takes_part(A::parts, part::six)) {
        return replay_recorded<A>(parameters_at<A>(store, job.vectors, job.slot), eps[job.episode]);
    } else {
        throw std::logic_error("an arm outside the replays was given their job");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The fourth part
// ---------------------------------------------------------------------------------------------------------------------

struct part4_job {
    std::size_t arm;
    block vectors;
    std::size_t slot;
    std::size_t ring;
};

[[nodiscard]] inline auto part4_jobs(const run_plan& plan, const vector_store& store, const std::size_t rings)
    -> std::generator<part4_job>
{
    for (const auto a : arms_in(plan, part::four)) {
        const auto b = replay_block(arms::families[a], part::four);
        for (std::size_t slot = 0; runs_block(plan, b) && slot < store.slots(b); ++slot) {
            for (std::size_t r = 0; r < rings; ++r) {
                co_yield part4_job{a, b, slot, r};
            }
        }
    }
}

template <arm A>
[[nodiscard]] auto part4_work(const part4_job& job, const vector_store& store, const std::span<const ring_spec> rings)
    -> ring_result
{
    if constexpr (takes_part(A::parts, part::four) && A::kind != model_kind::position) {
        return run_ring<A>(parameters_at<A>(store, job.vectors, job.slot), rings[job.ring]);
    } else {
        throw std::logic_error("an arm outside the fourth part was given its job");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The fifth part
// ---------------------------------------------------------------------------------------------------------------------

struct part5_job {
    std::size_t arm;
    block vectors;
    std::size_t slot;
    std::size_t group;
};

[[nodiscard]] inline auto part5_jobs(const run_plan& plan, const vector_store& store, const std::size_t groups)
    -> std::generator<part5_job>
{
    for (const auto a : arms_in(plan, part::five)) {
        const auto b = replay_block(arms::families[a], part::five);
        for (std::size_t slot = 0; runs_block(plan, b) && slot < store.slots(b); ++slot) {
            for (std::size_t g = 0; g < groups; ++g) {
                co_yield part5_job{a, b, slot, g};
            }
        }
    }
}

template <arm A>
[[nodiscard]] auto part5_work(const part5_job& job, const vector_store& store, const std::span<const cf::Episode> eps,
                              const std::span<const run_group> groups) -> std::vector<start_replay>
{
    if constexpr (takes_part(A::parts, part::five) && A::kind != model_kind::position) {
        return replay_group<A>(parameters_at<A>(store, job.vectors, job.slot), eps, groups[job.group]);
    } else {
        throw std::logic_error("an arm outside the fifth part was given its job");
    }
}

} // namespace rate_test
