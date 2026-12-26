// Compile-time description of a model's parameters, read by static reflection.
//
// A model's parameters are an aggregate class template over the value type, so that one definition serves the scalar
// kernel at float, the vector kernel at eight lanes and the gradient at dual numbers. Each member carries its bounds
// and its default as annotations:
//
//     template <class T> struct IdmParams {
//         [[=bound{21.7f, 30.7f}, =initial{33.3f}]] T v0;
//         ...
//     };
//
// A parameter that is a delay also carries `[[=delay{}]]`; `find_annotation` reads an annotation a member may lack.
//
// Everything else about the parameters, the count, the names, the defaults and the bounds, is generated here
// from those annotations, and so are the columns of output files and the layout of files of vectors.
#pragma once

#include <array>
#include <cstddef>
#include <meta>
#include <optional>
#include <ranges>
#include <string_view>
#include <vector>

namespace car_following {

// The calibration bounds of one parameter.
struct bound {
    float lower;
    float upper;
};

// The default value of one parameter.
struct initial {
    float value;
};

// Marks the parameter that is a delay, a time by which a model looks back. Its upper bound sizes the model's history.
struct delay {};

namespace detail {

consteval auto members_of(std::meta::info type) -> std::vector<std::meta::info>
{
    return std::meta::nonstatic_data_members_of(type, std::meta::access_context::unchecked());
}

// The annotation of type A on member m, if it carries one.
template <class A>
consteval auto find_annotation(std::meta::info member) -> std::optional<A>
{
    for (const auto a : std::meta::annotations_of(member)) {
        if (std::meta::remove_cvref(std::meta::type_of(a)) == ^^A) {
            return std::meta::extract<A>(a);
        }
    }
    return std::nullopt;
}

// The one annotation of type A on member m. A member without it is a compile-time error.
template <class A>
consteval auto annotation_of(std::meta::info member) -> A
{
    const auto found = find_annotation<A>(member);
    if (!found) {
        throw "every parameter must carry this annotation";
    }
    return *found;
}

} // namespace detail

// The reflected members of a parameter aggregate, as a static array usable by `template for`.
template <template <class> class Params>
inline constexpr auto parameter_members = std::define_static_array(detail::members_of(^^Params<float>));

template <template <class> class Params>
inline constexpr std::size_t parameter_count = parameter_members<Params>.size();

template <template <class> class Params>
inline constexpr auto parameter_names = [] consteval {
    auto names = std::array<std::string_view, parameter_count<Params>>{};
    for (std::size_t i = 0; i < names.size(); ++i) {
        names[i] = std::meta::identifier_of(parameter_members<Params>[i]);
    }
    return names;
}();

template <template <class> class Params>
inline constexpr auto parameter_bounds = [] consteval {
    auto bounds = std::array<bound, parameter_count<Params>>{};
    for (std::size_t i = 0; i < bounds.size(); ++i) {
        bounds[i] = detail::annotation_of<bound>(parameter_members<Params>[i]);
    }
    return bounds;
}();

template <template <class> class Params>
inline constexpr auto parameter_defaults = [] consteval {
    auto values = std::array<float, parameter_count<Params>>{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = detail::annotation_of<initial>(parameter_members<Params>[i]).value;
    }
    return values;
}();

// The number of parameters marked as a delay.
template <template <class> class Params>
inline constexpr std::size_t delay_parameter_count = [] consteval {
    auto count = std::size_t{0};
    for (const auto m : parameter_members<Params>) {
        if (detail::find_annotation<delay>(m)) {
            ++count;
        }
    }
    return count;
}();

// The position of the one parameter marked as a delay, in member order. A model with no delay, or with more than
// one, is a compile-time error.
template <template <class> class Params>
    requires(delay_parameter_count<Params> == 1)
inline constexpr std::size_t delay_parameter_index = [] consteval {
    for (std::size_t i = 0; i < parameter_count<Params>; ++i) {
        if (detail::find_annotation<delay>(parameter_members<Params>[i])) {
            return i;
        }
    }
    throw "no parameter is marked as a delay";
}();

// Builds Params<T> from a flat array of values in member order, converting each value with T's constructor from
// float. This is how a vector of parameters read from a file, or proposed by an optimizer, becomes the aggregate.
template <template <class> class Params, class T, class Source>
constexpr auto make_parameters(const Source& values) -> Params<T>
{
    auto out = Params<T>{};
    constexpr auto members = std::define_static_array(detail::members_of(^^Params<T>));
    template for (constexpr auto i : std::define_static_array(std::views::iota(std::size_t{0}, members.size()))) {
        out.[:members[i]:] = T(values[i]);
    }
    return out;
}

} // namespace car_following
