// The two phases of the job and their worker threads.
//
// The first phase computes the curves of part one and every set with the memory switch off, the second the SUMO
// formulation without memory and the straddling pairs. Each phase starts its workers and joins them all before the
// next starts. The episodes are taken longest first.
#pragma once

#include "data.hpp"
#include "job.hpp"
#include "trace.hpp"

#include <algorithm>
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

namespace second_test {

struct JobInputs {
    std::span<const Episode> episodes;
    std::span<const StraddleEntry> straddle;
    std::span<const std::size_t> order;  // the episodes' places, longest first
    JobConfig cfg;
};

// The shared state of one phase: the next episode to take, whether a worker has failed, and the first failure.
class PhaseLog {
public:
    PhaseLog(const bool memoryless, const std::size_t n_episodes, const bool verbose) noexcept
        : memoryless_{memoryless}, n_episodes_{n_episodes}, verbose_{verbose}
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

    auto fail(Failure f) -> void
    {
        const auto lock = std::scoped_lock{mutex_};
        if (!failure_) {
            failure_ = std::move(f);
        }
        stop_.store(true);
    }

    auto done(const std::int32_t id) -> void
    {
        const auto lock = std::scoped_lock{mutex_};
        ++finished_;
        if (!verbose_) {
            return;
        }
        std::println("phase with w99_sumo_memoryless {}: episode {} done ({} of {})", memoryless_, id, finished_,
                     n_episodes_);
        // Standard output usually goes to a file, which the C library buffers fully.
        std::fflush(stdout);
    }

    [[nodiscard]] auto failure() const -> std::optional<Failure>
    {
        const auto lock = std::scoped_lock{mutex_};
        return failure_;
    }

private:
    bool memoryless_;
    std::size_t n_episodes_;
    bool verbose_;
    std::atomic<std::size_t> next_{0};
    std::atomic<bool> stop_{false};
    mutable std::mutex mutex_;
    std::optional<Failure> failure_;
    std::size_t finished_{};
};

[[nodiscard]] inline auto find_entry(const std::span<const StraddleEntry> list, const std::int32_t id)
    -> std::optional<StraddleEntry>
{
    const auto it = std::ranges::find(list, id, &StraddleEntry::episode);
    return (it == list.end()) ? std::nullopt : std::optional{*it};
}

// Everything of one episode that the phase computes, written into the episode's own slot.
[[nodiscard]] inline auto compute_episode(const JobInputs& in, const bool memoryless, const std::size_t e,
                                          EpisodeResult& out, Scratch& scratch) -> Checked<void>
{
    const auto& ep = in.episodes[e];
    if (!memoryless) {
        std::ranges::transform(curve_keys, out.curves.begin(), [&](const CurveKey& key) {
            return compute_curve(ep, key, in.cfg.base, settings_for(in.cfg, false));
        });
    }
    for (std::size_t s = 0; s < sets.size(); ++s) {
        // In place: the episode's slot of each set of this phase.
        if (needs_memoryless_switch(sets[s]) != memoryless) {
            continue;
        }
        auto r = compute_set(ep, sets[s], in.cfg, scratch);
        if (!r) {
            return std::unexpected(r.error());
        }
        out.sets[s] = std::move(*r);
    }
    const auto entry = find_entry(in.straddle, ep.header.episode_id);
    if (memoryless && entry) {
        auto r = compute_straddle(ep, *entry, in.cfg, scratch);
        if (!r) {
            return std::unexpected(r.error());
        }
        out.straddle = std::move(*r);
    }
    return {};
}

// One worker: takes whole episodes until none is left or another worker has failed. It catches every exception, since
// one escaping a thread would end the program without a record.
inline auto work(const JobInputs& in, const bool memoryless, const std::span<EpisodeResult> out, PhaseLog& log) noexcept
    -> void
{
    try {
        auto scratch = Scratch{};
        for (auto i = log.take(); i < in.order.size() && !log.stopped(); i = log.take()) {
            const auto e = in.order[i];
            if (const auto done = compute_episode(in, memoryless, e, out[e], scratch); !done) {
                log.fail(done.error());
                return;
            }
            log.done(in.episodes[e].header.episode_id);
        }
    } catch (const std::exception& ex) {
        try {
            log.fail({exit_worker_failed, std::format("a worker stopped: {}", ex.what())});
        } catch (...) {
            std::terminate();
        }
    }
}

[[nodiscard]] inline auto run_phase(const JobInputs& in, const bool memoryless, const std::span<EpisodeResult> out)
    -> std::optional<Failure>
{
    auto log = PhaseLog{memoryless, in.order.size(), in.cfg.verbose};
    {
        auto workers = std::vector<std::jthread>{};
        workers.reserve(in.cfg.threads);
        for (std::size_t t = 0; t < in.cfg.threads; ++t) {
            workers.emplace_back([&] { work(in, memoryless, out, log); });
        }
    }

    return log.failure();
}

[[nodiscard]] inline auto longest_first(const std::span<const Episode> eps) -> std::vector<std::size_t>
{
    auto order = std::views::iota(std::size_t{0}, eps.size()) | std::ranges::to<std::vector>();
    std::ranges::stable_sort(order, std::ranges::greater{}, [eps](const std::size_t e) { return eps[e].frames.size(); });
    return order;
}

// Every result of every episode: the phase with the memory switch off, then the phase with it on.
[[nodiscard]] inline auto run_job(const std::span<const Episode> eps, const std::span<const StraddleEntry> straddle,
                                  const JobConfig& cfg) -> Checked<std::vector<EpisodeResult>>
{
    const auto order = longest_first(eps);
    const auto in = JobInputs{eps, straddle, order, cfg};
    auto out = std::vector<EpisodeResult>(eps.size());
    for (const auto memoryless : {false, true}) {
        if (const auto f = run_phase(in, memoryless, out)) {
            return std::unexpected(*f);
        }
    }
    return out;
}

} // namespace second_test
