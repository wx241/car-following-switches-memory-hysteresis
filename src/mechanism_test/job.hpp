// The job: for every episode and step count, the scan along cc4, its jumps, their classes and the restored replay,
// computed on several threads.
//
// A worker takes a whole episode at a time. Each episode's results go to its own slot, and the outputs are written from
// the slots in a fixed order, so they do not depend on which thread computed what. The settings are a constant, so the
// threads share nothing they write except the job's log.
#pragma once

#include "classify.hpp"
#include "scan.hpp"
#include "trace.hpp"

#include "car_following/compare.hpp"
#include "car_following/episode.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace mechanism_test {

// ---------------------------------------------------------------------------------------------------------------------
// The jumps of one curve
// ---------------------------------------------------------------------------------------------------------------------

// One jump: a nonzero change of the objective between the neighbouring grid points index - 1 and index, neither of
// which is a failure. The restored objective is that of the restored replay, for the jumps of the restoring set.
struct jump_row {
    std::uint32_t index;
    float value_lo;
    float value_hi;
    float objective_lo;
    float objective_hi;
    classification cls;
    std::optional<float> restored;
};

struct curve_result {
    std::vector<jump_row> rows;
    std::size_t failure_changes{};   // changes to or from a failure, which are not jumps
};

using episode_jumps = std::array<curve_result, step_counts.size()>;

// The working space of one worker: a trace for each side of a jump, a third for the restored replay, and the speeds.
struct workspace {
    trace lo;
    trace hi;
    trace restored;
    scratch work;
};

// The traced replay at one grid point, checked twice: against the library's replay, inside traced_replay, and against
// the value the scan computed at the same point, here.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto trace_point(const cf::Episode& ep, const point& p, const std::size_t k, const float scanned,
                               trace& out, scratch& work) -> checked<void>
{
    const auto done = traced_replay<C>(replay_inputs{ep, p, k}, out, work);
    if (!done) {
        return done;
    }
    if (!same_float(out.objective, scanned)) {
        return std::unexpected(failure{exit_replay_disagrees,
                                       std::format("the traced replay gives {} and the scan gave {}: episode {}, k {}, "
                                                   "cc4 {}",
                                                   out.objective, scanned, ep.header.episode_id, k, p[cc4_index])});
    }
    return {};
}

// The traces of both sides of the jump at index i. When the lower side was the upper side of the jump before, its
// trace is kept from that jump.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto trace_sides(const cf::Episode& ep, const std::span<const float> values,
                               const std::span<const float> y, const std::size_t i, const std::size_t k,
                               const bool reuse_lo, workspace& w) -> checked<void>
{
    if (reuse_lo) {
        std::swap(w.lo, w.hi);
    } else if (const auto done = trace_point<C>(ep, point_at(values[i - 1]), k, y[i - 1], w.lo, w.work); !done) {
        return done;
    }
    return trace_point<C>(ep, point_at(values[i]), k, y[i], w.hi, w.work);
}

// The restored replay for one jump: the side with the visit is replayed with the stored acceleration set, after the
// visit's one step, to the value it had before that step. The visit is at the first step at which the sides differ.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto restored_objective(const cf::Episode& ep, const point& visitor_point, const std::size_t k,
                                      const classification& c, const trace& visitor, workspace& w) -> checked<float>
{
    const auto d = *c.first_step;
    return restored_replay<C>(replay_inputs{ep, visitor_point, k}, restore{d, visitor.steps[d].a_prev}, w.restored,
                              w.work)
        .transform([&] { return w.restored.objective; });
}

// The row of the jump at index i, from the traces of its two sides, with the restored replay where it applies.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto jump_at(const cf::Episode& ep, const std::span<const float> values, const std::span<const float> y,
                           const std::size_t i, const std::size_t k, workspace& w) -> checked<jump_row>
{
    const auto cls = classify<C>(w.lo.steps, w.hi.steps, k, centre[cc7_index]);
    const auto row = jump_row{static_cast<std::uint32_t>(i), values[i - 1], values[i], y[i - 1], y[i], cls,
                              std::nullopt};
    if (!in_causal_set(cls, k)) {
        return row;
    }
    const auto visitor_is_lo = cls.found_visit->who == side::lo;
    return restored_objective<C>(ep, point_at(visitor_is_lo ? values[i - 1] : values[i]), k, cls,
                                 visitor_is_lo ? w.lo : w.hi, w)
        .transform([&](const float restored) {
            auto with = row;
            with.restored = restored;
            return with;
        });
}

// Every jump of one curve, with its class. The objective at every grid point comes from the scan; both sides of every
// jump are then replayed with the trace.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto find_curve_jumps(const cf::Episode& ep, const std::span<const float> values, const std::size_t k,
                                    workspace& w) -> checked<curve_result>
{
    const auto y = curve_objectives<C>(ep, values, k);
    auto out = curve_result{.rows = {}, .failure_changes = count_failure_changes<C>(y)};
    auto traced_hi = std::optional<std::size_t>{};
    for (std::size_t i = 1; i < y.size(); ++i) {
        // In place: the rows and the workspace's traces, reused from jump to jump.
        if (!is_jump<C>(y[i - 1], y[i])) {
            continue;
        }
        const auto row = trace_sides<C>(ep, values, y, i, k, traced_hi == i - 1, w).and_then([&] {
            return jump_at<C>(ep, values, y, i, k, w);
        });
        if (!row) {
            return std::unexpected(row.error());
        }
        traced_hi = i;
        out.rows.push_back(*row);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The job
// ---------------------------------------------------------------------------------------------------------------------

// The run uses eight threads unless told otherwise.
inline constexpr std::size_t default_threads = 8;
inline constexpr std::size_t max_threads = 64;

struct job_config {
    std::size_t base{base_intervals};
    std::size_t threads{default_threads};
    bool verbose{};
};

using grids = std::array<std::vector<float>, step_counts.size()>;

// The values of cc4 at each step count: 8,000 k + 1 points over the whole range for the run's base of 8,000.
[[nodiscard]] inline auto make_grids(const std::size_t base) -> grids
{
    return [base]<std::size_t... S>(std::index_sequence<S...>) {
        return grids{grid_values(box_axis(cc4_index), grid_intervals(base, step_counts[S]))...};
    }(std::make_index_sequence<step_counts.size()>{});
}

// What the workers share besides their inputs: the next episode to take, the first failure, and the console. The
// mutex guards the failure and the console only.
class job_log {
public:
    job_log(const std::size_t n_episodes, const bool verbose) noexcept
        : n_episodes_{n_episodes}, verbose_{verbose}
    {
    }

    [[nodiscard]] auto take() noexcept -> std::size_t
    {
        return next_.fetch_add(1);
    }

    [[nodiscard]] auto stopped() const noexcept -> bool
    {
        return stop_.load();
    }

    void fail(failure f)
    {
        const std::scoped_lock _(mutex_);
        if (!failure_) {
            failure_ = std::move(f);
        }
        stop_.store(true);
    }

    // Prints a progress line, flushed so that it shows while the run goes on when the console is a file.
    void done(const std::int32_t id)
    {
        const std::scoped_lock _(mutex_);
        ++finished_;
        if (!verbose_) {
            return;
        }
        std::println("episode {} done ({} of {})", id, finished_, n_episodes_);
        std::fflush(stdout);
    }

    [[nodiscard]] auto first_failure() const -> std::optional<failure>
    {
        const std::scoped_lock _(mutex_);
        return failure_;
    }

private:
    std::size_t n_episodes_;
    bool verbose_;
    std::atomic<std::size_t> next_{0};
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    std::optional<failure> failure_;
    std::size_t finished_{};
};

struct job_inputs {
    std::span<const cf::Episode> episodes;
    std::span<const std::size_t> order;   // the episodes' places, longest first
    const grids& values;
};

template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto jumps_of_episode(const cf::Episode& ep, const job_inputs& in, workspace& w, const job_log& log)
    -> checked<episode_jumps>
{
    auto out = episode_jumps{};
    for (std::size_t s = 0; s < step_counts.size() && !log.stopped(); ++s) {
        // In place: the episode's slots, one per step count.
        auto curve = find_curve_jumps<C>(ep, in.values[s], step_counts[s], w);
        if (!curve) {
            return std::unexpected(curve.error());
        }
        out[s] = std::move(*curve);
    }
    return out;
}

// One worker: takes whole episodes until none is left or a worker has failed. It catches every exception, since one
// escaping a thread would end the program without a record.
template <cf::comparison_policy C = cf::plain>
void work(const job_inputs& in, const std::span<episode_jumps> out, job_log& log) noexcept
{
    try {
        auto w = workspace{};
        for (auto i = log.take(); i < in.order.size() && !log.stopped(); i = log.take()) {
            const auto e = in.order[i];
            auto jumps = jumps_of_episode<C>(in.episodes[e], in, w, log);
            if (!jumps) {
                log.fail(jumps.error());
                return;
            }
            out[e] = std::move(*jumps);
            log.done(in.episodes[e].header.episode_id);
        }
    } catch (const std::exception& ex) {
        try {
            log.fail(failure{exit_worker_failed, std::format("a worker stopped: {}", ex.what())});
        } catch (...) {
            std::terminate();
        }
    }
}

// The episodes' places, longest first, so that the last episodes to start are short ones. The order changes only which
// thread computes which episode, not the output.
[[nodiscard]] inline auto longest_first(const std::span<const cf::Episode> eps) -> std::vector<std::size_t>
{
    auto order = std::views::iota(std::size_t{0}, eps.size()) | std::ranges::to<std::vector>();
    std::ranges::stable_sort(order, std::ranges::greater{}, [eps](const std::size_t e) { return eps[e].frames.size(); });
    return order;
}

// Every jump of every episode. The threads join when the inner block ends.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_job(const std::span<const cf::Episode> eps, const job_config& cfg)
    -> checked<std::vector<episode_jumps>>
{
    const auto values = make_grids(cfg.base);
    const auto order = longest_first(eps);
    const auto in = job_inputs{eps, order, values};
    auto out = std::vector<episode_jumps>(eps.size());
    auto log = job_log{eps.size(), cfg.verbose};
    {
        auto workers = std::vector<std::jthread>{};
        workers.reserve(cfg.threads);
        for (std::size_t t = 0; t < cfg.threads; ++t) {
            // In place: the threads, started one by one and joined together when the block ends.
            workers.emplace_back([&] { work<C>(in, out, log); });
        }
    }

    if (const auto f = log.first_failure()) {
        return std::unexpected(*f);
    }
    return out;
}

} // namespace mechanism_test
