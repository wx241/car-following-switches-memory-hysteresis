// The fourth part: each model on a ring of 260 m with the cars of a recorded run.
//
// Car i follows car i + 1, and the last car follows the first across the ring. The cars start at equal gaps at
// 3 m/s, with the first car moved 1 m forward, and are updated synchronously at k = 4 for 600 s: every car's step is
// computed from the state at the step's start, and then all move. A leader's acceleration is its change of speed over
// the previous step divided by the step, zero at the first step. Over the last 300 s the run keeps each car's mean and
// standard deviation of speed, and Edie's flow and density in windows of 20 s by 65 m of the ring: the distance the
// cars travel in a window over its area, and the time they spend in it over its area. A gap at or below zero stops the
// ring as a collision; its statistics then cover only the kept steps before the colliding one, and its rows carry the
// flag.
#pragma once

#include "arms.hpp"
#include "core.hpp"

#include "car_following/compare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

namespace rate_test {

inline constexpr double ring_length = 260.0;
inline constexpr double ring_start_speed = 3.0;
inline constexpr double ring_displacement = 1.0;
inline constexpr std::size_t ring_k = 4;
inline constexpr std::size_t ring_seconds = 600;
inline constexpr std::size_t ring_kept_from = 300;
inline constexpr double edie_seconds = 20.0;
inline constexpr double edie_metres = 65.0;
inline constexpr std::size_t edie_times = 15;
inline constexpr std::size_t edie_places = 4;

struct ring_spec {
    std::string run;  // the run's number, from the episodes' headers
    std::vector<float> lengths;  // in ring order
};

struct edie_cell {
    double distance = 0.0;
    double time = 0.0;
};

struct ring_result {
    std::vector<double> mean_speed;
    std::vector<double> speed_std;
    std::array<std::array<edie_cell, edie_places>, edie_times> cells{};
    bool collided = false;
};

// Adds one car's step, from ring position p over distance d in time dt, to the cells of time window w.
template <cf::comparison_policy C>
auto add_to_cells(std::array<edie_cell, edie_places>& row, const double p, const double d, const double dt) -> void
{
    auto window = std::min(static_cast<std::size_t>(p / edie_metres), edie_places - 1);
    if (!C::gt(d, 0.0)) {
        row[window].time += dt;
        return;
    }
    auto into = p - static_cast<double>(window) * edie_metres;
    auto left = d;
    while (C::gt(left, 0.0)) {
        // In place: the cells, and the part of the step not yet placed, window by window round the ring.
        const auto piece = smaller<C>(left, edie_metres - into);
        row[window].distance += piece;
        row[window].time += dt * piece / d;
        left -= piece;
        window = (window + 1) % edie_places;
        into = 0.0;
    }
}

template <arm A, cf::comparison_policy C>
struct ring_state {
    std::vector<double> x;
    std::vector<double> v;
    std::vector<double> v_before;
    std::vector<typename A::template state<double>> model;
};

// The cars at equal gaps, the first moved forward.
template <arm A, cf::comparison_policy C>
[[nodiscard]] auto ring_start(const typename A::template params<float>& p, const ring_spec& ring) -> ring_state<A, C>
{
    const auto n = ring.lengths.size();
    const auto total = std::accumulate(ring.lengths.begin(), ring.lengths.end(), 0.0);
    const auto gap = (ring_length - total) / static_cast<double>(n);
    auto st = ring_state<A, C>{std::vector<double>(n, 0.0), std::vector<double>(n, ring_start_speed),
                               std::vector<double>(n, ring_start_speed), {}};
    for (std::size_t i = 1; i < n; ++i) {
        st.x[i] = st.x[i - 1] + gap + ring.lengths[i];
    }
    st.x[0] += ring_displacement;
    for (std::size_t i = 0; i < n; ++i) {
        st.model.push_back(A::template initial<double>(p, later_parts_memory<A>(), leader_sample<double>{},
                                                       step_of<double>(ring_k)));
    }
    return st;
}

// The step inputs of car i, whose leader is car i + 1 across the ring.
template <arm A, cf::comparison_policy C>
[[nodiscard]] auto ring_inputs(const ring_state<A, C>& st, const ring_spec& ring, const std::size_t i,
                               const bool first_step) -> step_inputs<double>
{
    const auto n = st.x.size();
    const auto j = (i + 1) % n;
    const auto lead_x = st.x[j] + ((j == 0) ? ring_length : 0.0);
    const auto dt = step_of<double>(ring_k);
    const auto a = first_step ? 0.0f : static_cast<float>((st.v[j] - st.v_before[j]) / dt);
    return {lead_x - st.x[i] - ring.lengths[j], st.v[i] - st.v[j], st.v[i], st.v[j], a, kernel_step(ring_k), dt, {}};
}

// One synchronous step of every car; returns whether a gap reached zero.
template <arm A, cf::comparison_policy C>
auto ring_step(ring_state<A, C>& st, const typename A::template params<float>& p, const ring_spec& ring,
               const bool first_step) -> bool
{
    const auto n = st.x.size();
    const auto dt = step_of<double>(ring_k);
    auto x = st.x;
    auto v = st.v;
    for (std::size_t i = 0; i < n; ++i) {
        // In place: the cars' new states, applied together after every car's step is computed.
        const auto in = ring_inputs(st, ring, i, first_step);
        const auto r = A::template step<C, double>(in, st.model[i], p);
        x[i] = st.x[i] + st.v[i] * dt;
        v[i] = (A::kind == model_kind::acceleration) ? larger<C>(0.0, st.v[i] + r.value * dt) : r.value;
    }
    st.v_before = st.v;
    st.x = std::move(x);
    st.v = std::move(v);
    for (std::size_t i = 0; i < n; ++i) {
        if (C::le(ring_inputs(st, ring, i, false).gap, 0.0)) {
            return true;
        }
    }
    return false;
}

template <arm A, cf::comparison_policy C = cf::plain>
[[nodiscard]] auto run_ring(const typename A::template params<float>& p, const ring_spec& ring) -> ring_result
{
    static_assert(A::kind != model_kind::position, "a model that sets its position does not run on the ring");
    const auto n = ring.lengths.size();
    const auto dt = step_of<double>(ring_k);
    auto st = ring_start<A, C>(p, ring);
    auto out = ring_result{std::vector<double>(n, 0.0), std::vector<double>(n, 0.0)};
    const auto kept_from = steps_in(ring_kept_from, ring_k);
    const auto steps = steps_in(ring_seconds, ring_k);
    auto kept_steps = std::size_t{0};
    for (std::size_t s = 0; s < steps; ++s) {
        // In place: the ring's state and its statistics, the inner loop of the part.
        const auto before = st.x;
        out.collided = ring_step(st, p, ring, s == 0);
        if (out.collided) {
            // The colliding step enters no statistic, and the ring stops.
            break;
        }
        if (s < kept_from) {
            continue;
        }
        auto& row = out.cells[(s - kept_from) / steps_in(static_cast<std::size_t>(edie_seconds), ring_k)];
        for (std::size_t i = 0; i < n; ++i) {
            add_to_cells<C>(row, std::fmod(before[i], ring_length), st.x[i] - before[i], dt);
            out.mean_speed[i] += st.v[i];
            out.speed_std[i] += st.v[i] * st.v[i];
        }
        ++kept_steps;
    }
    // A ring that collided before 300 s keeps no step, and its statistics are not numbers.
    const auto kept = static_cast<double>(kept_steps);
    for (std::size_t i = 0; i < n; ++i) {
        const auto mean = out.mean_speed[i] / kept;
        out.speed_std[i] = std::sqrt(larger<C>(0.0, out.speed_std[i] / kept - mean * mean));
        out.mean_speed[i] = mean;
    }
    return out;
}

} // namespace rate_test
