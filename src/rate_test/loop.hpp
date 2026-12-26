// The loop: one follower behind one leader, stepped by an arm, a template on the type it carries.
//
// Each step goes from the leader's sample at its start to the sample at its end. The arm receives the gap and the
// speed difference formed in the carried type, and returns an acceleration, a new speed, or a new position and speed.
// The loop then updates the position with the old speed and then the speed, x <- x + v dt and v <- max(0, v + a dt),
// for a model that gives an acceleration; sets the speed after moving the position with the old speed for a model that
// sets its speed; and sets both for a model that sets its position.
//
// A run is resumable: it keeps its leader's sequence and its place in it, so that an extension continues the same run.
// After each step it checks the gap at the step's end; a gap at or below zero is a collision, and the run stops
// there. It counts the steps that end with a speed above zero and below 1e-6 m/s, the residue a stop leaves when the
// kernels' floor on speed works in single precision, and the steps taken in each regime of Wiedemann 99, with a code of
// its own for a model without regimes, and for an arm whose model has guards, the activations of the guards so far.
// After every step it passes the sample at the step's end to a sink.
#pragma once

#include "arms.hpp"
#include "core.hpp"
#include "leaders.hpp"

#include "car_following/compare.hpp"

#include <array>
#include <cstddef>
#include <generator>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <ranges>
#include <utility>

namespace rate_test {

// The follower and its leader at the end of a step.
template <carried T>
struct trajectory_sample {
    std::size_t step;  // the number of steps taken
    T t;
    T spacing;  // the gap net of the leader's length
    T v;
    T v_leader;
    cf::position x;
};

// How a run starts: at a spacing behind the leader's first sample, or at a recorded position.
template <carried T>
struct start_by_spacing {
    T spacing;
    T speed;
};

template <carried T>
struct start_at {
    cf::position x;
    T speed;
};

// The number of regime codes: the four regimes of Wiedemann 99 and none.
inline constexpr std::size_t regime_codes = no_regime + 1;

// The counts a run keeps. The steps in each regime are counted over the whole run; a window's counts are the
// difference of two copies.
struct run_counts {
    std::size_t steps = 0;
    std::size_t stop_residues = 0;
    std::size_t emergency_steps = 0;
    std::array<std::size_t, regime_codes> regimes{};
    std::size_t guard_activations = 0;
    bool collided = false;
    bool ended = false;  // the leader's sequence ended
};

inline constexpr double stop_residue_limit = 1e-6;

template <arm A, carried T, cf::comparison_policy C = cf::plain>
class follower_run {
public:
    using params = typename A::template params<float>;
    using state = typename A::template state<T>;

    follower_run(const params& p, const memory_start& m, std::generator<leader_block<T>> leader, const std::size_t k,
                 const T leader_length, const start_by_spacing<T> start)
        : follower_run(p, std::move(leader), k, leader_length)
    {
        begin_at(m, current_.x - start.spacing - length_, start.speed);
    }

    follower_run(const params& p, const memory_start& m, std::generator<leader_block<T>> leader, const std::size_t k,
                 const T leader_length, const start_at<T> start)
        : follower_run(p, std::move(leader), k, leader_length)
    {
        begin_at(m, start.x, start.speed);
    }

    // Takes up to n more steps, passing each step's end to the sink; stops early at a collision or at the end of the
    // leader's sequence.
    template <class Sink>
    auto advance(const std::size_t n, Sink&& sink) -> void
    {
        for (std::size_t i = 0; i < n && !counts_.collided && !counts_.ended; ++i) {
            // In place: the follower, the model's state and the counts, the inner loop of every part.
            const auto next = next_sample();
            if (!next) {
                counts_.ended = true;
                return;
            }
            step_to(*next);
            sink(sample());
        }
    }

    [[nodiscard]] auto sample() const noexcept -> trajectory_sample<T>
    {
        return {counts_.steps, current_.t, gap(), v_, current_.v, x_};
    }

    [[nodiscard]] auto counts() const noexcept -> const run_counts&
    {
        return counts_;
    }

    [[nodiscard]] auto model_state() const noexcept -> const state&
    {
        return state_;
    }

    [[nodiscard]] auto dt() const noexcept -> T
    {
        return dt_;
    }

private:
    follower_run(const params& p, std::generator<leader_block<T>> leader, const std::size_t k, const T leader_length)
        : p_{p},
          leader_{std::move(leader)},
          it_{leader_.begin()},
          dt_{step_of<T>(k)},
          h_{kernel_step(k)},
          length_{leader_length}
    {
        if (it_ == leader_.end() || (*it_).empty()) {
            throw std::invalid_argument("a leader whose first block is empty");
        }
        block_ = *it_;
        current_ = block_[0];
        pos_ = 1;
    }

    auto begin_at(const memory_start& m, const cf::position x, const T speed) -> void
    {
        x_ = x;
        v_ = speed;
        state_ = A::template initial<T>(p_, m, current_, dt_);
        counts_.collided = C::le(gap(), T{0});
    }

    // The leader's position less the follower's less the leader's length, formed in the type for positions and
    // rounded to the carried type once, as the library's gap_between forms it.
    [[nodiscard]] auto gap() const noexcept -> T
    {
        return static_cast<T>(current_.x - x_ - static_cast<cf::position>(length_));
    }

    // The next sample of the leader, taking the next block when this one is used up.
    [[nodiscard]] auto next_sample() -> std::optional<leader_sample<T>>
    {
        if (pos_ == block_.size()) {
            ++it_;
            if (it_ == leader_.end()) {
                return std::nullopt;
            }
            block_ = *it_;
            pos_ = 0;
        }
        return block_[pos_++];
    }

    auto step_to(const leader_sample<T>& next) noexcept -> void
    {
        const auto in = step_inputs<T>{.gap = gap(), .dv = v_ - current_.v, .speed = v_,
                                       .v_leader = current_.v, .a_leader = current_.a, .h = h_, .dt = dt_,
                                       .next = next};
        const auto r = A::template step<C, T>(in, state_, p_);
        if constexpr (counts_guards<A, T>) {
            counts_.guard_activations = A::template guard_activations<T>(state_);
        }
        if constexpr (A::kind == model_kind::acceleration) {
            x_ = x_ + static_cast<cf::position>(v_) * static_cast<cf::position>(dt_);
            v_ = larger<C>(T{0}, v_ + r.value * dt_);
        } else if constexpr (A::kind == model_kind::speed) {
            x_ = x_ + static_cast<cf::position>(v_) * static_cast<cf::position>(dt_);
            v_ = r.value;
        } else {
            x_ = r.position;
            v_ = r.value;
        }
        current_ = next;
        tally(r.regime);
    }

    auto tally(const regime_code regime) noexcept -> void
    {
        ++counts_.steps;
        ++counts_.regimes[regime];
        if (regime == emergency_regime) {
            ++counts_.emergency_steps;
        }
        if (C::gt(v_, T{0}) && C::lt(v_, static_cast<T>(stop_residue_limit))) {
            ++counts_.stop_residues;
        }
        counts_.collided = C::le(gap(), T{0});
    }

    params p_;
    std::generator<leader_block<T>> leader_;
    std::ranges::iterator_t<std::generator<leader_block<T>>> it_;
    leader_block<T> block_{};
    std::size_t pos_ = 0;
    leader_sample<T> current_{};
    T dt_;
    float h_;
    T length_;
    cf::position x_{};
    T v_{};
    state state_{};
    run_counts counts_{};
};

} // namespace rate_test
