// Forward-mode dual numbers.
//
// A Dual<T, N> carries a value of type T, float or double, and its derivatives with respect to N inputs.
//
// The structure of every operation is fixed, since it decides the last bit of the derivatives. An operation with a
// plain number goes through a constant dual whose derivatives are zero, except multiplication by a number, which scales
// the derivatives directly, so that `-0.0f + 0.0f` in a derivative gives `+0.0f`. Literals are float, widened to T.
// Comparisons, min and max act on the value, so the branch the value takes is the branch whose derivative is
// propagated.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <utility>

namespace car_following {

template <class T>
concept real_value = std::same_as<T, float> || std::same_as<T, double>;

template <real_value T, std::size_t N>
struct Dual {
    T v{};
    std::array<T, N> g{};

    constexpr Dual() = default;

    // A constant converts implicitly.
    constexpr Dual(T value)
        : v{value}
    {
    }

    [[nodiscard]] static constexpr auto input(T value, std::size_t i) -> Dual
    {
        auto d = Dual{value};
        d.g[i] = T(1.0f);
        return d;
    }
};

namespace detail {

// The array of derivatives whose element i is f(i). The elements are independent, so the order does not matter.
template <std::size_t N, class F>
[[nodiscard]] constexpr auto derivatives(F&& f)
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{f(I)...};
    }(std::make_index_sequence<N>{});
}

} // namespace detail

template <class T, std::size_t N>
constexpr auto operator+(const Dual<T, N>& a, const Dual<T, N>& b) -> Dual<T, N>
{
    auto r = Dual<T, N>{a.v + b.v};
    r.g = detail::derivatives<N>([&](std::size_t i) { return a.g[i] + b.g[i]; });
    return r;
}

template <class T, std::size_t N>
constexpr auto operator-(const Dual<T, N>& a, const Dual<T, N>& b) -> Dual<T, N>
{
    auto r = Dual<T, N>{a.v - b.v};
    r.g = detail::derivatives<N>([&](std::size_t i) { return a.g[i] - b.g[i]; });
    return r;
}

template <class T, std::size_t N>
constexpr auto operator-(const Dual<T, N>& a) -> Dual<T, N>
{
    auto r = Dual<T, N>{-a.v};
    r.g = detail::derivatives<N>([&](std::size_t i) { return -a.g[i]; });
    return r;
}

template <class T, std::size_t N>
constexpr auto operator*(const Dual<T, N>& a, const Dual<T, N>& b) -> Dual<T, N>
{
    auto r = Dual<T, N>{a.v * b.v};
    r.g = detail::derivatives<N>([&](std::size_t i) { return a.g[i] * b.v + a.v * b.g[i]; });
    return r;
}

template <class T, std::size_t N>
constexpr auto operator/(const Dual<T, N>& a, const Dual<T, N>& b) -> Dual<T, N>
{
    auto r = Dual<T, N>{a.v / b.v};
    const auto inv = T(1.0f) / b.v;
    r.g = detail::derivatives<N>([&](std::size_t i) { return (a.g[i] - r.v * b.g[i]) * inv; });
    return r;
}

// Operations with a plain number, a float widened to T.
template <class T, std::size_t N>
constexpr auto operator+(const Dual<T, N>& a, float b) -> Dual<T, N>
{
    return a + Dual<T, N>{T(b)};
}

template <class T, std::size_t N>
constexpr auto operator+(float a, const Dual<T, N>& b) -> Dual<T, N>
{
    return Dual<T, N>{T(a)} + b;
}

template <class T, std::size_t N>
constexpr auto operator-(const Dual<T, N>& a, float b) -> Dual<T, N>
{
    return a - Dual<T, N>{T(b)};
}

template <class T, std::size_t N>
constexpr auto operator-(float a, const Dual<T, N>& b) -> Dual<T, N>
{
    return Dual<T, N>{T(a)} - b;
}

template <class T, std::size_t N>
constexpr auto operator/(const Dual<T, N>& a, float b) -> Dual<T, N>
{
    return a / Dual<T, N>{T(b)};
}

template <class T, std::size_t N>
constexpr auto operator/(float a, const Dual<T, N>& b) -> Dual<T, N>
{
    return Dual<T, N>{T(a)} / b;
}

// Multiplication by a number scales the derivatives directly.
template <class T, std::size_t N>
constexpr auto operator*(const Dual<T, N>& a, float b) -> Dual<T, N>
{
    const auto s = T(b);
    auto r = Dual<T, N>{a.v * s};
    r.g = detail::derivatives<N>([&](std::size_t i) { return a.g[i] * s; });
    return r;
}

template <class T, std::size_t N>
constexpr auto operator*(float a, const Dual<T, N>& b) -> Dual<T, N>
{
    return b * a;
}

// Comparisons act on the value, for these pairs of operands: two duals, a dual and a number, and,
// for < and >, a number and a dual.
template <class T, std::size_t N>
constexpr auto operator<(const Dual<T, N>& a, const Dual<T, N>& b) -> bool
{
    return a.v < b.v;
}

template <class T, std::size_t N>
constexpr auto operator<=(const Dual<T, N>& a, const Dual<T, N>& b) -> bool
{
    return a.v <= b.v;
}

template <class T, std::size_t N>
constexpr auto operator>(const Dual<T, N>& a, const Dual<T, N>& b) -> bool
{
    return a.v > b.v;
}

template <class T, std::size_t N>
constexpr auto operator>=(const Dual<T, N>& a, const Dual<T, N>& b) -> bool
{
    return a.v >= b.v;
}

template <class T, std::size_t N>
constexpr auto operator<(const Dual<T, N>& a, float b) -> bool
{
    return a.v < T(b);
}

template <class T, std::size_t N>
constexpr auto operator<=(const Dual<T, N>& a, float b) -> bool
{
    return a.v <= T(b);
}

template <class T, std::size_t N>
constexpr auto operator>(const Dual<T, N>& a, float b) -> bool
{
    return a.v > T(b);
}

template <class T, std::size_t N>
constexpr auto operator>=(const Dual<T, N>& a, float b) -> bool
{
    return a.v >= T(b);
}

template <class T, std::size_t N>
constexpr auto operator<(float a, const Dual<T, N>& b) -> bool
{
    return T(a) < b.v;
}

template <class T, std::size_t N>
constexpr auto operator>(float a, const Dual<T, N>& b) -> bool
{
    return T(a) > b.v;
}

// The value of a number or a dual.
template <real_value T>
constexpr auto value_of(T x) -> T
{
    return x;
}

template <class T, std::size_t N>
constexpr auto value_of(const Dual<T, N>& x) -> T
{
    return x.v;
}

// min and max as std::min and std::max define them: min(a, b) returns a unless b < a, and max(a, b) returns a unless
// a < b. The order of the arguments is part of the result when the two are equal or one is not a number.
template <real_value T>
constexpr auto tmin(T a, T b) -> T
{
    return std::min(a, b);
}

template <real_value T>
constexpr auto tmax(T a, T b) -> T
{
    return std::max(a, b);
}

template <class T, std::size_t N>
constexpr auto tmin(const Dual<T, N>& a, const Dual<T, N>& b) -> Dual<T, N>
{
    return (b < a) ? b : a;
}

template <class T, std::size_t N>
constexpr auto tmax(const Dual<T, N>& a, const Dual<T, N>& b) -> Dual<T, N>
{
    return (a < b) ? b : a;
}

template <class T, std::size_t N>
constexpr auto tmin(const Dual<T, N>& a, float b) -> Dual<T, N>
{
    return tmin(a, Dual<T, N>{T(b)});
}

template <class T, std::size_t N>
constexpr auto tmin(float a, const Dual<T, N>& b) -> Dual<T, N>
{
    return tmin(Dual<T, N>{T(a)}, b);
}

template <class T, std::size_t N>
constexpr auto tmax(const Dual<T, N>& a, float b) -> Dual<T, N>
{
    return tmax(a, Dual<T, N>{T(b)});
}

template <class T, std::size_t N>
constexpr auto tmax(float a, const Dual<T, N>& b) -> Dual<T, N>
{
    return tmax(Dual<T, N>{T(a)}, b);
}

// Functions of a number, which call the C runtime.
template <real_value T>
inline auto tsqrt(T x) -> T
{
    return std::sqrt(x);
}

template <real_value T>
inline auto texp(T x) -> T
{
    return std::exp(x);
}

template <real_value T>
inline auto ttanh(T x) -> T
{
    return std::tanh(x);
}

// The logistic gate of the blended Wiedemann 99 models, clamped at plus and minus 30.
template <real_value T>
inline auto tgate(T x) -> T
{
    const auto z = std::clamp(x, T(-30.0f), T(30.0f));
    return T(1.0f) / (T(1.0f) + std::exp(-z));
}

// The same functions of a dual. The derivative of the square root at zero is unbounded; a stopped vehicle has speed
// exactly zero, and the models take the root only inside a bound a stopped vehicle does not reach with a finite slope,
// so the derivative is zero there.
template <class T, std::size_t N>
inline auto tsqrt(const Dual<T, N>& x) -> Dual<T, N>
{
    auto r = Dual<T, N>{std::sqrt(x.v)};
    const auto k = (r.v > T(0.0f)) ? T(0.5f) / r.v : T(0.0f);
    r.g = detail::derivatives<N>([&](std::size_t i) { return k * x.g[i]; });
    return r;
}

template <class T, std::size_t N>
inline auto texp(const Dual<T, N>& x) -> Dual<T, N>
{
    auto r = Dual<T, N>{std::exp(x.v)};
    r.g = detail::derivatives<N>([&](std::size_t i) { return r.v * x.g[i]; });
    return r;
}

template <class T, std::size_t N>
inline auto ttanh(const Dual<T, N>& x) -> Dual<T, N>
{
    auto r = Dual<T, N>{std::tanh(x.v)};
    const auto k = T(1.0f) - r.v * r.v;
    r.g = detail::derivatives<N>([&](std::size_t i) { return k * x.g[i]; });
    return r;
}

template <class T, std::size_t N>
inline auto tgate(const Dual<T, N>& x) -> Dual<T, N>
{
    const auto z = tmax(tmin(x, 30.0f), -30.0f);
    return 1.0f / (1.0f + texp(-z));
}

} // namespace car_following
