// Tests of each new model's reflected parameters: count, names, defaults, bounds, the delay's mark and the guards'
// names.
#pragma once

#include "runner.hpp"

#include "car_following/delay_buffer.hpp"
#include "car_following/guard.hpp"
#include "car_following/models/gazis_herman_rothery.hpp"
#include "car_following/models/gipps.hpp"
#include "car_following/models/helly.hpp"
#include "car_following/models/idm.hpp"
#include "car_following/models/newell.hpp"
#include "car_following/models/ni.hpp"
#include "car_following/models/optimal_velocity.hpp"
#include "car_following/reflect.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <ranges>
#include <string_view>

namespace car_following::testing {

namespace detail {

// The reflected names, defaults and bounds of Params against the expected ones.
template <template <class> class Params, std::size_t N>
auto check_parameters(checker& c, const std::string_view model, const std::array<std::string_view, N>& names,
                      const std::array<float, N>& defaults, const std::array<bound, N>& bounds) -> void
{
    c.expect(parameter_count<Params> == N, std::format("{}: parameter count", model));
    c.expect(std::ranges::equal(parameter_names<Params>, names), std::format("{}: names", model));
    c.expect(std::ranges::equal(parameter_defaults<Params>, defaults), std::format("{}: defaults", model));
    const auto same_bound = [](const bound& a, const bound& b) {
        return a.lower == b.lower && a.upper == b.upper;
    };
    c.expect(std::ranges::equal(parameter_bounds<Params>, bounds, same_bound), std::format("{}: bounds", model));
    for (std::size_t i = 0; i < N; ++i) {
        const auto& b = parameter_bounds<Params>[i];
        const auto v = parameter_defaults<Params>[i];
        c.expect(b.lower <= v && v <= b.upper, std::format("{}: default of {} within its bounds", model, names[i]));
    }
}

} // namespace detail

struct test_reflected_parameters {
    static constexpr std::string_view name = "reflected parameters of Gipps, GHR and OVM";

    static auto run(checker& c) -> void
    {
        detail::check_parameters<gipps_params, 6>(
            c, "Gipps", {"a", "b", "m", "V", "b_hat", "tau"}, {1.7f, -3.4f, 1.5f, 20.0f, -3.2f, 0.6666667f},
            {bound{0.5f, 4.0f}, {-8.0f, -1.0f}, {0.0f, 4.0f}, {10.0f, 40.0f}, {-8.0f, -1.0f}, {0.3f, 1.5f}});
        detail::check_parameters<gazis_herman_rothery_params, 4>(
            c, "GHR", {"lambda", "m", "l", "T"}, {20.0f, 1.0f, 2.0f, 1.0f},
            {bound{0.0f, 100.0f}, {0.0f, 2.0f}, {0.0f, 4.0f}, {0.0f, 2.0f}});
        detail::check_parameters<optimal_velocity_params, 5>(
            c, "OVM", {"kappa", "V1", "V2", "C1", "C2"}, {0.85f, 6.75f, 7.91f, 0.13f, 1.57f},
            {bound{0.1f, 5.0f}, {0.0f, 20.0f}, {0.5f, 20.0f}, {0.01f, 1.0f}, {0.0f, 5.0f}});
        c.expect(delay_parameter_count<gazis_herman_rothery_params> == 1, "GHR has one delay");
        c.expect(delay_parameter_index<gazis_herman_rothery_params> == 3, "GHR's delay is T");
        c.expect(delay_parameter_count<gipps_params> == 0, "Gipps has no delay parameter");
        c.expect(delay_parameter_count<optimal_velocity_params> == 0, "OVM has no delay parameter");
        c.expect(delay_parameter_count<idm_params> == 0, "an existing model has no delay parameter");
        c.expect(std::ranges::equal(guard_kind_names<gipps::guard_kind>,
                                    std::array<std::string_view, 3>{"negative_speed", "safe_root", "speed_floor"}),
                 "Gipps' guard names");
        c.expect(std::ranges::equal(guard_kind_names<gazis_herman_rothery::guard_kind>,
                                    std::array<std::string_view, 2>{"negative_speed", "spacing_floor"}),
                 "GHR's guard names");
        c.expect(delay_capacity<gazis_herman_rothery_params> == 3843,
                 "GHR's history: 2 s at 64 sub-steps per frame at 30 frames per second, and 3");
    }
};

struct test_reflected_parameters_newell_helly_ni {
    static constexpr std::string_view name = "reflected parameters of Newell, Helly and Ni";

    static auto run(checker& c) -> void
    {
        detail::check_parameters<newell_params, 3>(c, "Newell", {"tau", "gap_at_rest", "V"}, {1.0f, 2.0f, 30.0f},
                                                   {bound{0.0f, 3.0f}, {0.0f, 10.0f}, {10.0f, 45.0f}});
        detail::check_parameters<helly_params, 6>(
            c, "Helly", {"alpha1", "alpha2", "beta1", "beta2", "beta3", "tau"},
            {0.5f, 0.125f, 6.096f, 1.0f, 0.0f, 1.0f},
            {bound{0.0f, 2.0f}, {0.0f, 1.0f}, {0.0f, 20.0f}, {0.0f, 3.0f}, {0.0f, 1.0f}, {0.0f, 2.0f}});
        detail::check_parameters<ni_params, 6>(
            c, "Ni", {"A", "V", "b", "B", "tau", "m"}, {4.0f, 30.0f, 9.0f, 6.0f, 1.0f, 2.5f},
            {bound{0.5f, 6.0f}, {10.0f, 45.0f}, {1.0f, 12.0f}, {1.0f, 12.0f}, {0.0f, 2.0f}, {0.0f, 5.0f}});
        c.expect(delay_parameter_count<newell_params> == 1 && delay_parameter_index<newell_params> == 0,
                 "Newell's delay is tau");
        c.expect(delay_parameter_count<helly_params> == 1 && delay_parameter_index<helly_params> == 5,
                 "Helly's delay is tau");
        c.expect(delay_parameter_count<ni_params> == 1 && delay_parameter_index<ni_params> == 4, "Ni's delay is tau");
        c.expect(std::ranges::equal(guard_kind_names<newell::guard_kind>,
                                    std::array<std::string_view, 2>{"desired_speed", "position_floor"}),
                 "Newell's guard names");
        c.expect(guard_kind_count<helly::guard_kind> == 0, "Helly has no guard of its own");
        c.expect(std::ranges::equal(guard_kind_names<ni::guard_kind>,
                                    std::array<std::string_view, 1>{"desired_spacing_floor"}),
                 "Ni's guard names");
        c.expect(delay_capacity<helly_params> == 3843 && delay_capacity<ni_params> == 3843,
                 "Helly's and Ni's histories: 2 s at 64 sub-steps per frame at 30 frames per second, and 3");
        c.expect(helly::name == "Helly" && ni::name == "LCM" && newell::name == "Newell", "the models' names");
    }
};

} // namespace car_following::testing
