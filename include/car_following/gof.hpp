// The goodness of fit of a replay: the root mean squared errors of the spacing and of the speed.
//
// Both sums run over every frame in order, in single precision, and are divided by the number of frames before the
// square root.
#pragma once

#include "episode.hpp"
#include "model.hpp"
#include "replay.hpp"
#include "settings.hpp"

#include <cmath>
#include <cstddef>

namespace car_following {

struct gof_result {
    float rmse_s;  // the root mean squared error of the spacing, the primary measure
    float rmse_v;  // that of the speed
};

[[nodiscard]] inline auto compute_gof(const replay_result& sim, const Episode& episode) noexcept -> gof_result
{
    const auto n = episode.frames.size();
    auto sum_sq_s = 0.0f;
    auto sum_sq_v = 0.0f;
    for (std::size_t k = 0; k < n; ++k) {
        // Running sums, in frame order, which decides their rounding.
        const auto ds = sim.s_sim[k] - episode.frames[k].s_obs;
        const auto dv = sim.v_sim[k] - episode.frames[k].v_follower;
        sum_sq_s += ds * ds;
        sum_sq_v += dv * dv;
    }
    const auto n_f = static_cast<float>(n);
    return {.rmse_s = std::sqrt(sum_sq_s / n_f), .rmse_v = std::sqrt(sum_sq_v / n_f)};
}

// Evaluates a model on one episode, reusing its buffers from call to call.
template <model M>
class evaluator {
public:
    explicit evaluator(const Episode& episode, const settings& s = {})
        : episode_{&episode}
        , settings_{s}
    {
        const auto n = episode.frames.size();
        buffer_.x_sim.resize(n);
        buffer_.v_sim.resize(n);
        buffer_.s_sim.resize(n);
    }

    // The spacing's root mean squared error at the given parameters.
    [[nodiscard]] auto operator()(const typename M::template params<float>& p) noexcept -> float
    {
        return evaluate_full(p).rmse_s;
    }

    [[nodiscard]] auto evaluate_full(const typename M::template params<float>& p) noexcept -> gof_result
    {
        replay_episode_into<M>(*episode_, p, settings_, buffer_);
        return compute_gof(buffer_, *episode_);
    }

private:
    const Episode* episode_;
    settings settings_;
    replay_result buffer_;
};

} // namespace car_following
