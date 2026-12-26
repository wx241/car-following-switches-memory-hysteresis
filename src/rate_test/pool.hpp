// The workers: a fixed number of threads that take jobs from a lazy sequence until it ends.
//
// The jobs are a std::generator, read under a lock by whichever worker is free, so that the sweep over arms, vectors
// and leaders is never held as a whole. Each job is numbered as it is taken. Either the results are put back in that
// order when every worker is done, or each result is handed with its number to a sink as its job ends, which writes
// it at a place fixed by the number, so that the outputs do not depend on which thread computed what. A worker catches
// every exception, since one escaping a thread would end the program without a record, and the first failure stops
// the others.
#pragma once

#include "core.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <format>
#include <generator>
#include <mutex>
#include <optional>
#include <print>
#include <ranges>
#include <thread>
#include <utility>
#include <vector>

namespace rate_test {

inline constexpr std::size_t default_threads = 8;
inline constexpr std::size_t max_threads = 64;

template <class Job>
class job_queue {
public:
    explicit job_queue(std::generator<Job> jobs) : jobs_{std::move(jobs)}, it_{jobs_.begin()}
    {
    }

    // The next job and its number, or nothing when the sequence has ended or a worker has failed.
    [[nodiscard]] auto take() -> std::optional<std::pair<std::size_t, Job>>
    {
        const std::scoped_lock _(mutex_);
        if (failed_ || it_ == jobs_.end()) {
            return std::nullopt;
        }
        auto job = Job{*it_};
        ++it_;
        return std::pair{taken_++, std::move(job)};
    }

    auto fail(error e) -> void
    {
        const std::scoped_lock _(mutex_);
        if (!failure_) {
            failure_ = std::move(e);
        }
        failed_ = true;
    }

    // A progress line every hundredth of the jobs taken so far, flushed so that it shows when the console is a file.
    auto done(const bool verbose) -> void
    {
        const std::scoped_lock _(mutex_);
        ++finished_;
        if (verbose && finished_ % 100 == 0) {
            std::println("{} jobs done", finished_);
            std::fflush(stdout);
        }
    }

    [[nodiscard]] auto failure() const -> std::optional<error>
    {
        const std::scoped_lock _(mutex_);
        return failure_;
    }

private:
    std::generator<Job> jobs_;
    std::ranges::iterator_t<std::generator<Job>> it_;
    mutable std::mutex mutex_;
    std::size_t taken_ = 0;
    std::size_t finished_ = 0;
    bool failed_ = false;
    std::optional<error> failure_;
};

// Every job's result handed to the sink with the job's number, in the worker that computed it.
template <class Job, class Work, class Sink>
auto work_into(job_queue<Job>& queue, const Work& work, const Sink& sink, const bool verbose) noexcept -> void
{
    try {
        for (auto job = queue.take(); job; job = queue.take()) {
            auto written = sink(job->first, job->second, work(job->second));
            if (!written) {
                queue.fail(std::move(written.error()));
                return;
            }
            queue.done(verbose);
        }
    } catch (const std::exception& e) {
        try {
            queue.fail(std::format("a worker stopped: {}", e.what()));
        } catch (...) {
            std::terminate();
        }
    } catch (...) {
        queue.fail("a worker stopped by an exception of an unknown type");
    }
}

template <class Job, class Work, class Sink>
[[nodiscard]] auto run_pool_into(std::generator<Job> jobs, const std::size_t threads, const Work& work,
                                 const Sink& sink, const bool verbose = false) -> result<void>
{
    auto queue = job_queue<Job>{std::move(jobs)};
    {
        auto workers = std::vector<std::jthread>{};
        workers.reserve(threads);
        for (std::size_t t = 0; t < threads; ++t) {
            // In place: the threads, started one by one and joined together when the block ends.
            workers.emplace_back([&] { work_into<Job>(queue, work, sink, verbose); });
        }
    }
    if (const auto f = queue.failure()) {
        return std::unexpected(*f);
    }
    return {};
}

template <class Job, class Result, class Work>
auto work_through(job_queue<Job>& queue, std::vector<std::pair<std::size_t, Result>>& out, const Work& work,
                  const bool verbose) noexcept -> void
{
    try {
        for (auto job = queue.take(); job; job = queue.take()) {
            // In place: this worker's own results, merged after every worker is done.
            out.emplace_back(job->first, work(job->second));
            queue.done(verbose);
        }
    } catch (const std::exception& e) {
        try {
            queue.fail(std::format("a worker stopped: {}", e.what()));
        } catch (...) {
            std::terminate();
        }
    } catch (...) {
        queue.fail("a worker stopped by an exception of an unknown type");
    }
}

// Every job's result, in the order the jobs were taken.
template <class Result, class Job, class Work>
[[nodiscard]] auto run_pool(std::generator<Job> jobs, const std::size_t threads, const Work& work,
                            const bool verbose = false) -> result<std::vector<Result>>
{
    auto queue = job_queue<Job>{std::move(jobs)};
    auto per_thread = std::vector<std::vector<std::pair<std::size_t, Result>>>(threads);
    {
        auto workers = std::vector<std::jthread>{};
        workers.reserve(threads);
        for (std::size_t t = 0; t < threads; ++t) {
            // In place: the threads, started one by one and joined together when the block ends.
            workers.emplace_back([&, t] { work_through<Job, Result>(queue, per_thread[t], work, verbose); });
        }
    }
    if (const auto f = queue.failure()) {
        return std::unexpected(*f);
    }
    auto all = per_thread | std::views::join | std::views::as_rvalue | std::ranges::to<std::vector>();
    std::ranges::sort(all, {}, [](const auto& p) { return p.first; });
    return all | std::views::transform([](auto& p) { return std::move(p.second); }) | std::ranges::to<std::vector>();
}

} // namespace rate_test
