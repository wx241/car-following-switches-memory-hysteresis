// The 8-lane float vector of the vector replays: float on AVX2 only.
//
// Derived from xsimd, https://github.com/xtensor-stack/xsimd. The file NOTICE gives its licence and those of the
// sources of the functions exp, log, cos and tanh.
//
// It provides the tag `avx2_tag` and `native_isa`; `Mask` with `&`, `|`, `~`, `!`, the test that all lanes are set, and
// `any` and `all`; `Vec` with construction, `load`, `load_aligned`, `store`, `store_aligned`, lane access, `+ - * /`,
// negation, the six comparisons and `& | ^ ~` on the bits; `select`, `fma`, `sqrt`, `min` and `max`; and `exp`,
// `log`, `cos` and `tanh`, with the helpers they call.
//
// Each operation is one AVX2 intrinsic, or a fixed sequence of them, so its bits are fully determined. Constants are
// held as bit patterns, and a static_assert ties each to its decimal value. What matters for the last bit:
// - min and max are `_mm256_min_ps(a, b)` and `_mm256_max_ps(a, b)`, which return b when either operand is not a
//   number and when both are zeros. So `tanh` of a value that is not a number is plus or minus 1.
// - The comparisons are ordered and quiet, including `!=` (`_CMP_NEQ_OQ`), which is false when an operand is not a
//   number, unlike the scalar `!=`.
// - Negation flips the sign bit and changes nothing else.
// - `cos` reduces its argument by one of three methods, chosen by the largest lane, so a lane's result depends on the
//   other lanes of its vector.
#pragma once

#include <immintrin.h>

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace car_following::simd {

// The instruction set: 256-bit registers, aligned to 32 bytes. It is the native one under -mavx2.
struct avx2_tag {
    static constexpr std::size_t alignment = 32;
};
using native_isa = avx2_tag;

// The one case that is supported.
template <class T, class A>
concept supported_case = std::same_as<T, float> && std::same_as<A, avx2_tag>;

namespace detail {

// Every bit set, made from the integer -1 in each lane.
[[nodiscard]] inline auto all_ones() noexcept -> __m256
{
    return _mm256_castsi256_ps(_mm256_set1_epi32(-1));
}

} // namespace detail

// A lane mask. A set lane has all its bits set.
template <class T, class A>
    requires supported_case<T, A>
struct Mask {
    using scalar = T;
    using isa = A;
    using storage = __m256;
    static constexpr std::size_t lanes = A::alignment / sizeof(T);

    storage raw;

    Mask() noexcept = default;  // uninitialized

    Mask(const storage r) noexcept  // NOLINT: implicit
        : raw{r}
    {
    }

    // The complement: exclusive or with all ones.
    [[nodiscard]] auto operator~() const noexcept -> Mask
    {
        return _mm256_xor_ps(raw, detail::all_ones());
    }

    [[nodiscard]] auto operator!() const noexcept -> Mask
    {
        return ~*this;
    }

    [[nodiscard]] auto operator&(const Mask o) const noexcept -> Mask
    {
        return _mm256_and_ps(raw, o.raw);
    }

    [[nodiscard]] auto operator|(const Mask o) const noexcept -> Mask
    {
        return _mm256_or_ps(raw, o.raw);
    }

    // True when every lane's sign bit is set.
    explicit operator bool() const noexcept
    {
        return _mm256_movemask_ps(raw) == (1 << lanes) - 1;
    }
};

// The vector.
template <class T, class A>
    requires supported_case<T, A>
struct Vec {
    using scalar = T;
    using isa = A;
    using storage = __m256;
    using mask_type = Mask<T, A>;
    static constexpr std::size_t lanes = A::alignment / sizeof(T);

    storage raw;

    Vec() noexcept = default;  // uninitialized

    Vec(const storage r) noexcept  // NOLINT: implicit
        : raw{r}
    {
    }

    // v in every lane.
    explicit Vec(const T v) noexcept
        : raw{_mm256_set1_ps(v)}
    {
    }

    // Memory: load and store unaligned or aligned to 32 bytes.
    [[nodiscard]] static auto load(const T* const p) noexcept -> Vec
    {
        return _mm256_loadu_ps(p);
    }

    [[nodiscard]] static auto load_aligned(const T* const p) noexcept -> Vec
    {
        return _mm256_load_ps(p);
    }

    void store(T* const p) const noexcept
    {
        _mm256_storeu_ps(p, raw);
    }

    void store_aligned(T* const p) const noexcept
    {
        _mm256_store_ps(p, raw);
    }

    // One lane, through memory. Slow; for tests and output.
    [[nodiscard]] auto operator[](const std::size_t i) const noexcept -> T
        pre(i < lanes)
    {
        alignas(A::alignment) std::array<T, lanes> buf;
        store_aligned(buf.data());
        return buf[i];
    }

    // Arithmetic, each operation rounded once.
    [[nodiscard]] auto operator+(const Vec o) const noexcept -> Vec
    {
        return _mm256_add_ps(raw, o.raw);
    }

    [[nodiscard]] auto operator-(const Vec o) const noexcept -> Vec
    {
        return _mm256_sub_ps(raw, o.raw);
    }

    [[nodiscard]] auto operator*(const Vec o) const noexcept -> Vec
    {
        return _mm256_mul_ps(raw, o.raw);
    }

    [[nodiscard]] auto operator/(const Vec o) const noexcept -> Vec
    {
        return _mm256_div_ps(raw, o.raw);
    }

    // Negation: exclusive or with -0.0f, which flips the sign bit only.
    [[nodiscard]] auto operator-() const noexcept -> Vec
    {
        return _mm256_xor_ps(raw, _mm256_set1_ps(-0.0f));
    }

    // Operations on the bits.
    [[nodiscard]] auto operator&(const Vec o) const noexcept -> Vec
    {
        return _mm256_and_ps(raw, o.raw);
    }

    [[nodiscard]] auto operator|(const Vec o) const noexcept -> Vec
    {
        return _mm256_or_ps(raw, o.raw);
    }

    [[nodiscard]] auto operator^(const Vec o) const noexcept -> Vec
    {
        return _mm256_xor_ps(raw, o.raw);
    }

    [[nodiscard]] auto operator~() const noexcept -> Vec
    {
        return _mm256_xor_ps(raw, detail::all_ones());
    }

    // Comparisons, ordered and quiet: each is false in a lane where an operand is not a number, `!=` included.
    [[nodiscard]] auto operator==(const Vec o) const noexcept -> mask_type
    {
        return compare<_CMP_EQ_OQ>(o);
    }

    [[nodiscard]] auto operator!=(const Vec o) const noexcept -> mask_type
    {
        return compare<_CMP_NEQ_OQ>(o);
    }

    [[nodiscard]] auto operator<(const Vec o) const noexcept -> mask_type
    {
        return compare<_CMP_LT_OQ>(o);
    }

    [[nodiscard]] auto operator<=(const Vec o) const noexcept -> mask_type
    {
        return compare<_CMP_LE_OQ>(o);
    }

    [[nodiscard]] auto operator>(const Vec o) const noexcept -> mask_type
    {
        return compare<_CMP_GT_OQ>(o);
    }

    [[nodiscard]] auto operator>=(const Vec o) const noexcept -> mask_type
    {
        return compare<_CMP_GE_OQ>(o);
    }

private:
    // The one comparison intrinsic, with the predicate as a compile-time constant.
    template <int Predicate>
    [[nodiscard]] auto compare(const Vec o) const noexcept -> mask_type
    {
        return _mm256_cmp_ps(raw, o.raw, Predicate);
    }
};

using f32x8 = Vec<float, avx2_tag>;
using m32x8 = Mask<float, avx2_tag>;

// select(mask, if_true, if_false): a blend on each lane's mask sign bit.
[[nodiscard]] inline auto select(const m32x8& m, const f32x8& t, const f32x8& f) noexcept -> f32x8
{
    return _mm256_blendv_ps(f.raw, t.raw, m.raw);
}

// a * b + c, rounded once.
[[nodiscard]] inline auto fma(const f32x8& a, const f32x8& b, const f32x8& c) noexcept -> f32x8
{
    return _mm256_fmadd_ps(a.raw, b.raw, c.raw);
}

[[nodiscard]] inline auto sqrt(const f32x8& x) noexcept -> f32x8
{
    return _mm256_sqrt_ps(x.raw);
}

// _mm256_min_ps(a, b): returns b if either is not a number or both are zeros.
[[nodiscard]] inline auto min(const f32x8& a, const f32x8& b) noexcept -> f32x8
{
    return _mm256_min_ps(a.raw, b.raw);
}

// _mm256_max_ps(a, b): returns b if either is not a number or both are zeros.
[[nodiscard]] inline auto max(const f32x8& a, const f32x8& b) noexcept -> f32x8
{
    return _mm256_max_ps(a.raw, b.raw);
}

// Whether any lane is set, from the lanes' sign bits.
[[nodiscard]] inline auto any(const m32x8& m) noexcept -> bool
{
    return _mm256_movemask_ps(m.raw) != 0;
}

// Whether every lane is set, from the lanes' sign bits.
[[nodiscard]] inline auto all(const m32x8& m) noexcept -> bool
{
    return static_cast<bool>(m);
}

namespace detail {

// The constants as bit patterns. Each is checked against its decimal value, converted to float from the long double,
// double or float expression that defines it.
namespace bits {

[[nodiscard]] consteval auto of(const float f) -> std::uint32_t
{
    return std::bit_cast<std::uint32_t>(f);
}

inline constexpr std::uint32_t zero = 0x00000000u;
inline constexpr std::uint32_t half = 0x3F000000u;
inline constexpr std::uint32_t one = 0x3F800000u;
inline constexpr std::uint32_t two = 0x40000000u;
inline constexpr std::uint32_t three = 0x40400000u;
inline constexpr std::uint32_t nine = 0x41100000u;             // where tanh is 1 to float precision
inline constexpr std::uint32_t minus_half = 0xBF000000u;
inline constexpr std::uint32_t sign = 0x80000000u;             // the sign bit alone
inline constexpr std::uint32_t inf = 0x7F800000u;
inline constexpr std::uint32_t neg_inf = 0xFF800000u;
inline constexpr std::uint32_t nan = 0x7FC00000u;              // the default quiet NaN
inline constexpr std::uint32_t log2e = 0x3FB8AA3Bu;            // 1/ln 2, rounded to float
inline constexpr std::uint32_t pio4 = 0x3F490FDBu;             // pi/4, rounded to float
inline constexpr std::uint32_t two_o_pi = 0x3F22F983u;         // 2/pi, rounded to float
inline constexpr std::uint32_t twenty_pi = 0x427B53D1u;        // 20 pi, rounded to float
inline constexpr std::uint32_t pio2_hi = 0x3FC90F80u;          // pi/2 in three parts, for Cody and Waite
inline constexpr std::uint32_t pio2_mid = 0x37354000u;
inline constexpr std::uint32_t pio2_lo = 0x2E85A300u;
inline constexpr std::uint32_t ln2_hi = 0x3F317200u;           // ln 2 in two parts
inline constexpr std::uint32_t ln2_lo = 0x35BFBE8Eu;
inline constexpr std::uint32_t exp_hi = 0x42B0C0A5u;           // exp gives infinity at or above this
inline constexpr std::uint32_t exp_lo = 0xC2B0C0A5u;           // and zero at or below this
inline constexpr std::uint32_t inv_720 = 0x3AB60B61u;          // 1/6!, 1/5!, 1/4! and 1/3!, rounded to float
inline constexpr std::uint32_t inv_120 = 0x3C088889u;
inline constexpr std::uint32_t inv_24 = 0x3D2AAAABu;
inline constexpr std::uint32_t inv_6 = 0x3E2AAAABu;
inline constexpr std::uint32_t scalar_two_o_pi = 0x3F22F983u;  // 2/pi and pi/2 of cos's scalar reduction
inline constexpr std::uint32_t scalar_pio2 = 0x3FC90FDBu;

static_assert(of(0.0f) == zero && of(0.5f) == half && of(1.0f) == one && of(2.0f) == two && of(3.0f) == three);
static_assert(of(9.0f) == nine && of(-0.5f) == minus_half && of(-0.0f) == sign);
static_assert(of(std::numeric_limits<float>::infinity()) == inf && of(-std::numeric_limits<float>::infinity()) == neg_inf);
static_assert(of(std::numeric_limits<float>::quiet_NaN()) == nan);
static_assert(of(static_cast<float>(1.4426950408889634073599246810018921L)) == log2e);
static_assert(of(static_cast<float>(0.7853981633974483096156608458198757L)) == pio4);
static_assert(of(static_cast<float>(0.6366197723675813430755350534900574L)) == two_o_pi);
static_assert(of(static_cast<float>(62.83185307179586476925286766559L)) == twenty_pi);
static_assert(of(88.3762626647949f) == exp_hi && of(-88.3762626647949f) == exp_lo);
static_assert(of(1.f / 720.f) == inv_720 && of(1.f / 120.f) == inv_120 && of(1.f / 24.f) == inv_24);
static_assert(of(1.f / 6.f) == inv_6);
static_assert(of(static_cast<float>(0.6366197723675813)) == scalar_two_o_pi);
static_assert(of(static_cast<float>(1.5707963267948966)) == scalar_pio2);

} // namespace bits

// A constant in every lane, from its bit pattern.
template <std::uint32_t Bits>
[[nodiscard]] inline auto splat() noexcept -> f32x8
{
    return f32x8{std::bit_cast<float>(Bits)};
}

// -(a * b) + c, rounded once.
[[nodiscard]] inline auto fnma(const f32x8& a, const f32x8& b, const f32x8& c) noexcept -> f32x8
{
    return _mm256_fnmadd_ps(a.raw, b.raw, c.raw);
}

// Rounding to the nearest integer, ties to even.
[[nodiscard]] inline auto nearbyint(const f32x8& x) noexcept -> f32x8
{
    return _mm256_round_ps(x.raw, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

// Rounding toward zero.
[[nodiscard]] inline auto trunc(const f32x8& x) noexcept -> f32x8
{
    return _mm256_round_ps(x.raw, _MM_FROUND_TRUNC);
}

// x - trunc(x / y) * y, the product fused.
[[nodiscard]] inline auto fmod(const f32x8& x, const f32x8& y) noexcept -> f32x8
{
    return fnma(trunc(x / y), y, x);
}

// The magnitude: the sign bit cleared.
[[nodiscard]] inline auto abs(const f32x8& x) noexcept -> f32x8
{
    return x & ~splat<bits::sign>();
}

// The sign bit alone.
[[nodiscard]] inline auto bitofsign(const f32x8& x) noexcept -> f32x8
{
    return x & splat<bits::sign>();
}

// Conversion to int, truncating toward zero; INT_MIN for a value out of range or not a number.
[[nodiscard]] inline auto to_int(const f32x8& x) noexcept -> __m256i
{
    return _mm256_cvttps_epi32(x.raw);
}

[[nodiscard]] inline auto to_float(const __m256i i) noexcept -> f32x8
{
    return _mm256_cvtepi32_ps(i);
}

// The same bits seen as integers.
[[nodiscard]] inline auto as_int(const f32x8& x) noexcept -> __m256i
{
    return _mm256_castps_si256(x.raw);
}

// The same bits seen as floats.
[[nodiscard]] inline auto as_float(const __m256i i) noexcept -> f32x8
{
    return _mm256_castsi256_ps(i);
}

[[nodiscard]] inline auto int_lanes(const std::int32_t v) noexcept -> __m256i
{
    return _mm256_set1_epi32(v);
}

[[nodiscard]] inline auto add_32(const __m256i a, const __m256i b) noexcept -> __m256i
{
    return _mm256_add_epi32(a, b);
}

[[nodiscard]] inline auto sub_32(const __m256i a, const __m256i b) noexcept -> __m256i
{
    return _mm256_sub_epi32(a, b);
}

[[nodiscard]] inline auto and_32(const __m256i a, const __m256i b) noexcept -> __m256i
{
    return _mm256_and_si256(a, b);
}

// Shift left by a constant.
template <int N>
[[nodiscard]] inline auto sll_32(const __m256i a) noexcept -> __m256i
{
    return _mm256_slli_epi32(a, N);
}

// Shift right by a constant, arithmetic.
template <int N>
[[nodiscard]] inline auto sra_32(const __m256i a) noexcept -> __m256i
{
    return _mm256_srai_epi32(a, N);
}

// x * 2^e, with 2^e built in the exponent field. Below e = -126 the factor is zero, or minus infinity at e = -128.
[[nodiscard]] inline auto ldexp(const f32x8& x, const __m256i e) noexcept -> f32x8
{
    return x * as_float(sll_32<23>(add_32(e, int_lanes(127))));
}

// acc = fma(acc, x, c) for each coefficient c in turn, the highest degree first.
template <std::uint32_t... C>
[[nodiscard]] inline auto fma_chain(f32x8 acc, const f32x8& x) noexcept -> f32x8
{
    ((acc = fma(acc, x, splat<C>())), ...);  // in place: Horner's recurrence in the inner arithmetic
    return acc;
}

// horner<c0, c1, ..., cn>(x) = c0 + x * (c1 + x * (... + x * cn)), each step one fma(inner, x, c).
template <std::uint32_t... C>
    requires(sizeof...(C) >= 2)
[[nodiscard]] inline auto horner(const f32x8& x) noexcept -> f32x8
{
    constexpr auto n = sizeof...(C);
    return [&]<std::size_t... I>(std::index_sequence<I...>) noexcept
    {
        return fma_chain<C...[n - 2 - I]...>(splat<C...[n - 1]>(), x);
    }(std::make_index_sequence<n - 1>{});
}

} // namespace detail

// e^x by Cephes' method: x = k ln 2 + r with ln 2 in two parts, a Taylor polynomial of degree 6 in r, and k put into
// the exponent field. Zero at or below exp_lo and infinity at or above exp_hi. Where k is below -126 the scale factor
// 2^k is zero, so results there are zero rather than subnormal.
[[nodiscard]] inline auto exp(const f32x8& self) noexcept -> f32x8
{
    using namespace detail;
    const auto k = nearbyint(splat<bits::log2e>() * self);
    const auto x = fnma(k, splat<bits::ln2_lo>(), fnma(k, splat<bits::ln2_hi>(), self));
    const auto y = fma_chain<bits::inv_24, bits::inv_6, bits::half, bits::one, bits::one>(
        fma(x, splat<bits::inv_720>(), splat<bits::inv_120>()), x);
    const auto bounded = select(self <= splat<bits::exp_lo>(), splat<bits::zero>(), ldexp(y, to_int(k)));
    return select(self >= splat<bits::exp_hi>(), splat<bits::inf>(), bounded);
}

namespace detail {

// The argument of log split into a mantissa in [sqrt(2)/2, sqrt(2)) and an exponent k, by integer arithmetic on the
// bits. The mantissa is moved by 1 - sqrt(2)/2 before the exponent is read, so that k rounds to the nearest power.
struct log_split {
    f32x8 x;
    __m256i k;
};

[[nodiscard]] inline auto split_for_log(const f32x8& self) noexcept -> log_split
{
    const auto ix = add_32(as_int(self), int_lanes(0x3f800000 - 0x3f3504f3));
    const auto k = add_32(int_lanes(0), sub_32(sra_32<23>(ix), int_lanes(0x7f)));
    const auto mantissa = add_32(and_32(ix, int_lanes(0x007fffff)), int_lanes(0x3f3504f3));
    return {as_float(mantissa), k};
}

} // namespace detail

// The natural logarithm by FDLIBM's method: log(1 + f) = f - f^2/2 + s (f^2/2 + R(s^2)) with s = f / (2 + f), and
// k ln 2 added in two parts. Minus infinity at zero, infinity at infinity, and the quiet NaN 0x7FC00000 below zero and
// for every value that is not a number.
[[nodiscard]] inline auto log(const f32x8& self) noexcept -> f32x8
{
    using namespace detail;
    const auto nz = self != splat<bits::zero>();
    const auto [x, k] = split_for_log(self);
    const auto f = x - splat<bits::one>();
    const auto s = f / (splat<bits::two>() + f);
    const auto z = s * s;
    const auto w = z * z;
    const auto t1 = w * horner<0x3eccce13u, 0x3e789e26u>(w);
    const auto t2 = z * horner<0x3f2aaaaau, 0x3e91e9eeu>(w);
    const auto big_r = t2 + t1;
    const auto hfsq = splat<bits::half>() * f * f;
    const auto dk = to_float(k);
    const auto r = fma(dk, splat<bits::ln2_hi>(), fma(s, hfsq + big_r, dk * splat<bits::ln2_lo>()) - hfsq + f);
    const auto inf = splat<bits::inf>();
    const auto zz = select(nz, select(self == inf, inf, r), splat<bits::neg_inf>());
    return select(!(self >= splat<bits::zero>()), splat<bits::nan>(), zz);
}

// tanh(x) = (e^2|x| - 1) / (e^2|x| + 1) with |x| clamped at 9, and the sign of x put back. The clamp is a min whose
// second operand is 9, so a value that is not a number gives plus or minus 1, by its sign bit.
[[nodiscard]] inline auto tanh(const f32x8& x) noexcept -> f32x8
{
    using namespace detail;
    const auto ax = abs(x);
    const auto clamped = min(ax, splat<bits::nine>());
    const auto e2 = exp(splat<bits::two>() * clamped);
    const auto result = (e2 - splat<bits::one>()) / (e2 + splat<bits::one>());
    return result ^ bitofsign(x);
}

namespace detail {

// A reduced argument xr in about [-pi/4, pi/4] and its quadrant n, 0 to 3, as a float.
struct quadrant_reduced {
    f32x8 n;
    f32x8 xr;
};

// Every lane at most 20 pi: Cody and Waite's reduction, subtracting n pi/2 in three parts.
[[nodiscard]] inline auto reduce_medium(const f32x8& x) noexcept -> quadrant_reduced
{
    const auto n = nearbyint(x * splat<bits::two_o_pi>());
    const auto xr = fnma(n, splat<bits::pio2_hi>(), x)
                    - n * splat<bits::pio2_mid>()
                    - n * splat<bits::pio2_lo>();
    return {to_float(and_32(to_int(n), int_lanes(3))), xr};
}

// Some lane above 20 pi: one subtraction of n pi/2 per lane, in scalar float, so precision is lost for large
// arguments. n is converted to int by the intrinsic of cvttss2si, so a value out of the range of int is defined and
// gives INT_MIN.
[[nodiscard]] inline auto reduce_large(const f32x8& x) noexcept -> quadrant_reduced
{
    constexpr auto c_two_o_pi = std::bit_cast<float>(bits::scalar_two_o_pi);
    constexpr auto c_pio2 = std::bit_cast<float>(bits::scalar_pio2);
    alignas(avx2_tag::alignment) std::array<float, f32x8::lanes> buf;
    alignas(avx2_tag::alignment) std::array<float, f32x8::lanes> xr_buf;
    alignas(avx2_tag::alignment) std::array<float, f32x8::lanes> q_buf;
    x.store_aligned(buf.data());
    for (std::size_t i = 0; i < f32x8::lanes; ++i) {  // in place: a scalar loop, lane by lane
        const float val = buf[i];
        const float n = std::nearbyint(val * c_two_o_pi);
        xr_buf[i] = val - n * c_pio2;
        q_buf[i] = static_cast<float>(_mm_cvttss_si32(_mm_set_ss(n)) & 3);
    }

    return {f32x8::load_aligned(q_buf.data()), f32x8::load_aligned(xr_buf.data())};
}

// The three methods, chosen for the whole vector: none when every lane is at most pi/4, Cody and Waite's when every
// lane is at most 20 pi, and the scalar one otherwise. A lane that is not a number sends the vector to the scalar one.
[[nodiscard]] inline auto trig_reduce(const f32x8& x) noexcept -> quadrant_reduced
{
    if (all(x <= splat<bits::pio4>())) {
        return {splat<bits::zero>(), x};
    }
    if (all(x <= splat<bits::twenty_pi>())) {
        return reduce_medium(x);
    }
    return reduce_large(x);
}

// sin(x) = x + x^3 P(x^2) for |x| <= pi/4, Cephes' minimax coefficients.
[[nodiscard]] inline auto sin_poly(const f32x8& z, const f32x8& x) noexcept -> f32x8
{
    const auto y = horner<0xbe2aaaa2u, 0x3c08839du, 0xb94ca1f9u>(z);
    return fma(y * z, x, x);
}

// cos(x) = 1 - x^2 / 2 + x^4 P(x^2) for |x| <= pi/4, Cephes' minimax coefficients.
[[nodiscard]] inline auto cos_poly(const f32x8& z) noexcept -> f32x8
{
    const auto y = horner<0x3d2aaaa5u, 0xbab60619u, 0x37ccf5ceu>(z);
    return splat<bits::one>() + fma(z, splat<bits::minus_half>(), y * z * z);
}

} // namespace detail

// The cosine. Quadrants 1 and 3 take the sine polynomial, and quadrants 1 and 2 are negated.
[[nodiscard]] inline auto cos(const f32x8& self) noexcept -> f32x8
{
    using namespace detail;
    const auto [n, xr] = trig_reduce(abs(self));
    const auto use_sin = nearbyint(fmod(n, splat<bits::two>())) != splat<bits::zero>();
    const auto negate = (n >= splat<bits::one>()) & (n < splat<bits::three>());
    const auto z = xr * xr;
    const auto result = select(use_sin, sin_poly(z, xr), cos_poly(z));
    return select(negate, -result, result);
}

// ---------------------------------------------------------------------------------------------------------------------
// Eight lanes of double, for positions
// ---------------------------------------------------------------------------------------------------------------------

// Eight doubles held as two 256-bit registers, lanes 0 to 3 in lo and 4 to 7 in hi, in the order of an f32x8. It has
// only what positions need: a value in every lane, conversion from and to f32x8, and + - *, each one AVX intrinsic per
// half, rounded once.
struct f64x8 {
    __m256d lo;
    __m256d hi;

    // v in every lane.
    explicit f64x8(const double v) noexcept
        : lo{_mm256_set1_pd(v)}
        , hi{_mm256_set1_pd(v)}
    {
    }

    f64x8(const __m256d l, const __m256d h) noexcept
        : lo{l}
        , hi{h}
    {
    }

    // Each lane of v converted to double, which is exact.
    [[nodiscard]] static auto from(const f32x8& v) noexcept -> f64x8
    {
        return {_mm256_cvtps_pd(_mm256_castps256_ps128(v.raw)), _mm256_cvtps_pd(_mm256_extractf128_ps(v.raw, 1))};
    }

    // Each lane rounded to float, to nearest.
    [[nodiscard]] auto to_f32x8() const noexcept -> f32x8
    {
        return _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo));
    }

    [[nodiscard]] auto operator+(const f64x8& o) const noexcept -> f64x8
    {
        return {_mm256_add_pd(lo, o.lo), _mm256_add_pd(hi, o.hi)};
    }

    [[nodiscard]] auto operator-(const f64x8& o) const noexcept -> f64x8
    {
        return {_mm256_sub_pd(lo, o.lo), _mm256_sub_pd(hi, o.hi)};
    }

    [[nodiscard]] auto operator*(const f64x8& o) const noexcept -> f64x8
    {
        return {_mm256_mul_pd(lo, o.lo), _mm256_mul_pd(hi, o.hi)};
    }
};

} // namespace car_following::simd
