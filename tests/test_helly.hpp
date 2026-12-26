// Tests of Helly's model in the delayed replay: with beta3 = 0 against its exact solution by the method of steps, its
// equilibrium and settling, against a recursion at whole and fractional delays with beta3 zero and not, and the
// refusals, among them where beta3 is not zero and tau is below one step; and, at compile time, that a model whose
// `check_run` has the wrong form is not a model with a delay.
#pragma once

#include "delayed_recursion.hpp"
#include "runner.hpp"
#include "synthetic.hpp"

#include "car_following/compare.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/gazis_herman_rothery.hpp"
#include "car_following/models/helly.hpp"
#include "car_following/reflect.hpp"
#include "car_following/replay_delayed.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace car_following::testing {

namespace detail {

[[nodiscard]] inline auto helly_defaults() -> helly_params<float>
{
    return make_parameters<helly_params, float>(parameter_defaults<helly_params>);
}

// A polynomial in the time since the start of its piece, by its coefficients from the constant term up.
using polynomial = std::vector<double>;

[[nodiscard]] inline auto evaluate(const polynomial& c, const double x) -> double
{
    auto sum = 0.0;
    for (auto i = c.size(); i > 0; --i) {
        sum = sum * x + c[i - 1];
    }
    return sum;
}

// The integral from 0 to x, plus a constant.
[[nodiscard]] inline auto integrate(const polynomial& c, const double constant) -> polynomial
{
    auto out = polynomial(c.size() + 1, 0.0);
    out[0] = constant;
    for (std::size_t i = 0; i < c.size(); ++i) {
        out[i + 1] = c[i] / static_cast<double>(i + 1);
    }
    return out;
}

// a p + b q.
[[nodiscard]] inline auto combine(const double a, const polynomial& p, const double b, const polynomial& q)
    -> polynomial
{
    auto out = polynomial(std::max(p.size(), q.size()), 0.0);
    for (std::size_t i = 0; i < p.size(); ++i) {
        out[i] += a * p[i];
    }
    for (std::size_t i = 0; i < q.size(); ++i) {
        out[i] += b * q[i];
    }
    return out;
}

// The follower's speed less the leader's, u, for Helly's model with beta3 = 0 behind a leader at constant speed, by
// the method of steps. With z = s - beta1 - beta2 v_leader, the model is u'(t) = -(alpha1 + alpha2 beta2) u(t - tau)
// + alpha2 z(t - tau) and z'(t) = -u(t), with u = u0 and z = z0 held for t <= 0. On each interval of length tau both
// are polynomials, integrated exactly from the interval before.
class helly_method_of_steps {
public:
    helly_method_of_steps(const helly_params<float>& p, const double u0, const double z0, const std::size_t pieces)
        : tau_{p.tau}
    {
        const double c = static_cast<double>(p.alpha1) + static_cast<double>(p.alpha2) * p.beta2;
        auto u = polynomial{u0};
        auto z = polynomial{z0};
        for (std::size_t k = 0; k < pieces; ++k) {
            const auto u_next = integrate(combine(-c, u, p.alpha2, z), evaluate(u, k == 0 ? 0.0 : tau_));
            const auto z_next = integrate(combine(-1.0, u_next, 0.0, {}), evaluate(z, k == 0 ? 0.0 : tau_));
            u_pieces_.push_back(u_next);
            u = u_next;
            z = z_next;
        }
    }

    [[nodiscard]] auto u(const double t) const -> double
    {
        const auto k = std::min(static_cast<std::size_t>(t / tau_), u_pieces_.size() - 1);
        return evaluate(u_pieces_[k], t - static_cast<double>(k) * tau_);
    }

private:
    double tau_;
    std::vector<polynomial> u_pieces_;
};

} // namespace detail

struct test_helly_method_of_steps {
    static constexpr std::string_view name = "Helly: beta3 = 0 against the method of steps, k = 1 to 64";

    static auto run(checker& c) -> void
    {
        const auto p = detail::helly_defaults();
        constexpr auto v_leader = 15.0f;
        constexpr auto v0 = 10.0f;
        constexpr auto gap0 = 30.0f;
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(gap0), v_leader}, 201, v0);
        const auto z0 = static_cast<double>(gap0) + test_leader_length - p.beta1 - p.beta2 * v_leader;
        const auto exact = detail::helly_method_of_steps(p, v0 - v_leader, z0, 25);
        auto errors = std::vector<double>{};
        for (const auto k : {1uz, 4uz, 16uz, 64uz}) {
            const auto run = replay_delayed<helly>(episode, p, k);
            if (!c.expect(run.has_value(), std::format("the replay runs at k = {}", k))) {
                return;
            }
            auto worst = 0.0;
            for (std::size_t f = 0; f < run->frames.v_sim.size(); ++f) {
                const auto want = v_leader + exact.u(0.1 * static_cast<double>(f));
                worst = nan_max(worst, std::abs(run->frames.v_sim[f] - want));
            }
            c.expect(run->replay_guards[replay_guard::speed_floor] == 0, "the speed's floor never binds");
            errors.push_back(worst);
        }
        for (std::size_t i = 0; i + 1 < errors.size(); ++i) {
            const auto order = std::log(errors[i] / errors[i + 1]) / std::log(4.0);
            c.note(std::format("k = {}: error {:.3e}, observed order to the next {:.3f}", 1u << (2 * i), errors[i],
                               order));
            c.expect(order > 0.85 && order < 1.15, "first order, as forward Euler");
        }
        c.expect(errors.back() < 0.01, std::format("the error at k = 64 is {}", errors.back()));
    }
};

struct test_helly_equilibrium {
    static constexpr std::string_view name = "Helly: the equilibrium s = beta1 + beta2 v, and settling behind a leader";

    static auto run(checker& c) -> void
    {
        const auto p = detail::helly_defaults();
        for (const auto v : {0.0f, 5.0f, 15.0f, 25.0f}) {
            const auto s = static_cast<double>(p.beta1) + static_cast<double>(p.beta2) * v;
            c.expect_near(helly::equilibrium_spacing(v, p), s, 1e-5, std::format("the formula at {} m/s", v));
            const auto gap = helly::equilibrium_spacing(v, p) - test_leader_length;
            const auto leader = constant_speed_leader{.x0 = leader_start_for_gap(gap), .v = v};
            auto st = helly::initial_state(synthetic_episode(leader, 2, v), 0.0f);
            auto counts = guard_counts<helly::guard_kind>{};
            const auto a = helly::step<plain>(gap, 0.0f, v, st, p, test_frame_interval, counts);
            c.expect_near(a, 0.0, 1e-5, std::format("no acceleration in equilibrium at {} m/s", v));
            if (v > 0.0f) {
                check_settling(c, p, v, static_cast<float>(gap));
            }
        }
    }

    // From 8 m beyond the equilibrium gap, behind a leader at v.
    static auto check_settling(checker& c, const helly_params<float>& p, const float v, const float gap) -> void
    {
        const auto leader = constant_speed_leader{.x0 = leader_start_for_gap(gap + 8.0f), .v = v};
        const auto run = replay_delayed<helly>(synthetic_episode(leader, 3001, v), p, 4);
        if (c.expect(run.has_value(), "the replay runs")) {
            c.note(std::format("at {} m/s the final gap is {:.4f} m, the equilibrium's {:.4f} m", v,
                               run->frames.s_sim.back(), gap));
            c.expect_near(run->frames.s_sim.back(), gap, 0.01, std::format("settles at the gap of {} m/s", v));
            c.expect_near(run->frames.v_sim.back(), v, 0.01, std::format("at {} m/s", v));
        }
    }
};

namespace detail {

// Helly's model as a recursion: the stimulus is the spacing, the leader's speed less the follower's, the follower's
// speed and its acceleration, kept in the last element.
[[nodiscard]] inline auto helly_by_recursion(const Episode& episode, const helly_params<float>& p)
    -> std::vector<float>
{
    const auto L = episode.header.L_leader;
    const auto stimulus = [L](const float gap, const float v, const float v_leader) {
        return std::array<float, 4>{gap + L, v_leader - v, v, 0.0f};
    };
    const auto response = [&p](const std::array<float, 4>& s) {
        return p.alpha1 * s[1] + p.alpha2 * (s[0] - (p.beta1 + p.beta2 * s[2] + p.beta3 * s[3]));
    };
    return delayed_recursion<4, true>(episode, p.tau, stimulus, response);
}

// The same model with a `check_run` of the wrong form, which is therefore not a model with a delay; and a model that
// inherits Helly's `check_run`, which is.
struct helly_with_wrong_check : helly {
    template <comparison_policy C>
    [[nodiscard]] static auto check_run(const params<float>& /*p*/, const float /*h*/)
        -> std::expected<void, std::string>
    {
        return {};
    }
};

struct helly_inherited : helly {};

static_assert(!delayed_model<helly_with_wrong_check>, "a check_run of the wrong form is not skipped");
static_assert(delayed_model<helly_inherited> && checks_its_run<helly_inherited>, "an inherited check_run is found");
static_assert(!checks_its_run<gazis_herman_rothery>, "a model without check_run is not checked");

} // namespace detail

struct test_helly_recursion {
    static constexpr std::string_view name
        = "Helly: against a recursion at whole and fractional delays, beta3 0 and not";

    static auto run(checker& c) -> void
    {
        const auto leader = oscillating_leader{.x0 = leader_start_for_gap(25.0f), .v_mean = 14.0f, .amplitude = 3.0f,
                                               .omega = 0.4f};
        const auto episode = synthetic_episode(leader, 400, 12.0f);
        auto p = detail::helly_defaults();
        auto finals = std::vector<float>{};
        for (const auto beta3 : {0.0f, 0.5f}) {
            for (const auto tau : {0.5f, 0.53f, 1.17f}) {
                p.beta3 = beta3;
                p.tau = tau;
                const auto run = replay_delayed<helly>(episode, p, 1);
                const auto want = detail::helly_by_recursion(episode, p);
                if (!c.expect(run.has_value(), std::format("the replay runs, beta3 = {}, tau = {}", beta3, tau))) {
                    return;
                }
                auto worst = 0.0f;
                for (std::size_t f = 0; f < want.size(); ++f) {
                    worst = nan_max(worst, std::abs(run->frames.v_sim[f] - want[f]));
                }
                c.note(std::format("beta3 = {}, tau = {} s: largest difference from the recursion {:.2e} m/s", beta3,
                                   tau, worst));
                c.expect(worst < 1e-4f, std::format("the replay is the recursion, beta3 = {}, tau = {}", beta3, tau));
                finals.push_back(run->frames.v_sim.back());
            }
        }
        std::ranges::sort(finals);
        c.expect(std::ranges::adjacent_find(finals) == finals.end(), "each beta3 and tau gives a different run");
    }
};

struct test_helly_refusals {
    static constexpr std::string_view name = "Helly: the replay refuses tau below a step with beta3, and the usual";

    static auto run(checker& c) -> void
    {
        const auto episode = synthetic_episode(constant_speed_leader{leader_start_for_gap(25.0f), 14.0f}, 100, 12.0f);
        auto p = detail::helly_defaults();
        p.beta3 = 0.5f;
        p.tau = 0.05f;
        const auto refused = replay_delayed<helly>(episode, p, 1);
        c.expect(!refused && refused.error().contains("below one integration step"),
                 "beta3 not zero and tau below one step is refused");
        c.expect(replay_delayed<helly>(episode, p, 2).has_value(), "the same tau at two sub-steps, one step, runs");
        p.tau = 0.0f;
        c.expect(!replay_delayed<helly>(episode, p, 64).has_value(), "tau = 0 with beta3 not zero is refused");
        p.beta3 = 0.0f;
        c.expect(replay_delayed<helly>(episode, p, 1).has_value(), "tau = 0 with beta3 = 0 runs");
        p.tau = 0.05f;
        c.expect(replay_delayed<helly>(episode, p, 1).has_value(), "tau below a step with beta3 = 0 runs");
        p.alpha1 = 2.5f;
        c.expect(!replay_delayed<helly>(episode, p, 1).has_value(), "alpha1 above its bound is refused");
        p = detail::helly_defaults();
        p.tau = 2.5f;
        c.expect(!replay_delayed<helly>(episode, p, 1).has_value(), "a delay above its bound is refused");
        c.expect(!replay_delayed<helly>(Episode{}, detail::helly_defaults(), 1).has_value(), "an empty episode");
        auto not_finite = episode;
        not_finite.frames[9].v_leader = std::numeric_limits<float>::quiet_NaN();
        c.expect(!replay_delayed<helly>(not_finite, detail::helly_defaults(), 1).has_value(), "an episode with NaN");
    }
};

} // namespace car_following::testing
