// Parameter spaces: the box of reflected bounds, and the box intersected with a condition.
//
// `within_bounds<Params, C>(p)` says whether every parameter lies within its reflected bounds, both ends included; a
// value that is not a number lies outside. Every replay of the new kinds of model refuses a vector outside the box.
//
// A model whose parameter space is smaller than its box provides one predicate, `admissible<C>(p)`, which holds
// exactly on the box intersected with the model's condition, and `violation(p)`, by how much a vector exceeds the
// condition, positive where the condition fails. The predicate alone decides membership: a vector is drawn from the
// space by rejection from the box, an optimizer is kept inside it by a penalty that is zero exactly where the predicate
// holds, and the model's replay refuses a vector for which it fails.
//
// Every comparison here goes through the comparison policy.
#pragma once

#include "compare.hpp"
#include "model.hpp"
#include "reflect.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <format>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>

namespace car_following {

// The name of the first parameter outside its bounds, if any.
template <template <class> class Params, comparison_policy C = plain>
[[nodiscard]] constexpr auto first_out_of_bounds(const Params<float>& p) noexcept -> std::optional<std::string_view>
{
    constexpr auto members = parameter_members<Params>;
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0}, members.size()))) {
        constexpr auto b = parameter_bounds<Params>[i];
        const auto value = p.[:members[i]:];
        if (!(C::ge(value, b.lower) && C::le(value, b.upper))) {
            return parameter_names<Params>[i];
        }
    }
    return std::nullopt;
}

// Whether every parameter lies within its bounds.
template <template <class> class Params, comparison_policy C = plain>
[[nodiscard]] constexpr auto within_bounds(const Params<float>& p) noexcept -> bool
{
    return !first_out_of_bounds<Params, C>(p).has_value();
}

template <class M>
concept constrained_model = model_description<M> && requires(const typename M::template params<float>& p) {
    { M::template admissible<plain>(p) } noexcept -> std::same_as<bool>;
    { M::violation(p) } noexcept -> std::same_as<float>;
};

// A source of numbers uniform on [0, 1).
template <class U>
concept uniform_source = std::invocable<U&> && std::same_as<std::invoke_result_t<U&>, float>;

// A vector drawn uniformly from the box of bounds, its parameters drawn in member order.
template <model_description M, uniform_source U>
[[nodiscard]] auto draw_in_box(U& uniform) -> typename M::template params<float>
{
    constexpr auto& bounds = parameter_bounds<M::template params>;
    auto values = std::array<float, bounds.size()>{};
    std::ranges::transform(bounds, values.begin(), [&](const bound& b) {
        return b.lower + (b.upper - b.lower) * uniform();
    });
    return make_parameters<M::template params, float>(values);
}

// A vector drawn uniformly from the parameter space, by rejection from the box, within max_draws draws.
template <constrained_model M, comparison_policy C = plain, uniform_source U>
[[nodiscard]] auto draw_admissible(U& uniform, const std::size_t max_draws)
    -> std::expected<typename M::template params<float>, std::string>
{
    for (std::size_t i = 0; C::lt(i, max_draws); ++i) {
        const auto p = draw_in_box<M>(uniform);
        if (M::template admissible<C>(p)) {
            return p;
        }
    }
    return std::unexpected(std::format("no admissible vector of {} in {} draws", M::name, max_draws));
}

// Zero inside the parameter space; outside, weight times one plus the violation of the condition where it is
// positive. A vector outside the box but within the condition, or one whose violation is not a number, gets weight.
template <constrained_model M, comparison_policy C = plain>
[[nodiscard]] constexpr auto admissibility_penalty(const typename M::template params<float>& p,
                                                   const float weight) noexcept -> float
{
    if (M::template admissible<C>(p)) {
        return 0.0f;
    }
    const auto excess = M::violation(p);
    return weight * (1.0f + (C::gt(excess, 0.0f) ? excess : 0.0f));
}

} // namespace car_following
