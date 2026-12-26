// The classes of a jump of the objective, read from the traces of the two replays on its two sides.
//
// A jump is classified by the first sub-step at which the two replays take different regimes. It is a visit when one
// replay leaves a stay in following for at most one frame and returns while the other stays; a re-timing when the
// first step of a stay in following, or the step after its last, moves; and "other" otherwise, with the reason. A visit
// takes precedence over a re-timing. Nothing here calls a model: the functions read two spans of sub-steps, so that the
// self-test can give them traces built by hand.
#pragma once

#include "trace.hpp"

#include "car_following/compare.hpp"
#include "car_following/model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace mechanism_test {

using cf::w99_regime;

// ---------------------------------------------------------------------------------------------------------------------
// The hold of the regime of following
// ---------------------------------------------------------------------------------------------------------------------

// The value the regime of following returns for a stored acceleration a with the memory on: min(a, -cc7) when a is
// zero or less, and max(a, cc7) otherwise. Zero counts as negative. The self-test checks it against the kernel.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto latch(const float a, const float cc7) noexcept -> float
{
    return C::le(a, 0.0f) ? std::min(a, -cc7) : std::max(a, cc7);
}

// The sign of a value by the hold's convention: positive only when the value is above zero.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] constexpr auto positive(const float a) noexcept -> bool
{
    return C::gt(a, 0.0f);
}

// ---------------------------------------------------------------------------------------------------------------------
// The classes
// ---------------------------------------------------------------------------------------------------------------------

enum class jump_class : std::uint8_t { visit, retiming, other };

// Why a jump is in the class "other", or none for a visit and a re-timing.
//   no_difference  the two replays take the same regime at every sub-step.
//   no_following   at the first difference neither replay is in the regime of following.
//   shape          one replay is in following at the first difference, but the difference is neither a visit nor a
//                  stay whose first or last step simply moves.
//   sign           a moved stay whose departing regime's output changes sign over the compared steps.
//   frame          a moved stay whose departing regime reads the leader's acceleration, which is emergency braking,
//                  closing or free driving, and whose compared steps lie in different frames.
enum class reason : std::uint8_t { none, no_difference, no_following, shape, sign, frame };

enum class side : std::uint8_t { lo, hi };
enum class retiming_kind : std::uint8_t { entry, exit };

inline constexpr std::array<std::string_view, 3> class_names{"visit", "retiming", "other"};
inline constexpr std::array<std::string_view, 6> reason_names{"", "no_difference", "no_following", "shape", "sign",
                                                              "frame"};
inline constexpr std::array<std::string_view, 2> side_names{"lo", "hi"};
inline constexpr std::array<std::string_view, 2> kind_names{"entry", "exit"};
inline constexpr std::array<std::string_view, 4> regime_names{"emergency", "closing", "following", "free"};

// The name of an enumerator, from the array of names in the order of the enumeration.
template <class E, std::size_t N>
    requires std::is_enum_v<E>
[[nodiscard]] constexpr auto name_of(const std::array<std::string_view, N>& names, const E e) noexcept
    -> std::string_view
{
    return names[std::to_underlying(e)];
}

// A visit: one replay leaves a stay in following for at most one frame and returns, while the other stays in
// following throughout those steps.
struct visit {
    side who;                     // the replay that makes the visit
    std::size_t steps;            // the length of the visit in sub-steps, from 1 to k
    float held_before;            // h: the hold of the output stored at the step before the visit
    float stored;                 // b: the output stored at the last step of the visit
    float held_after;             // latch(b): what following returns at the first step after the visit
    double held_change;           // |latch(b) - h|, in double
    bool reset;                   // the change of the held value is at least cc7
    bool opposite_sign;           // b and h differ in sign, zero counting as negative
    std::size_t remaining_steps;  // from the first step after the visit to the earlier end of the two stays
    bool floor_binds;             // the speed floor binds at some remaining step, on either replay
};

// A re-timing: the first step of a stay in following, or the step after its last, moves.
struct retiming {
    retiming_kind kind;
    std::size_t moved_steps;
    w99_regime departing;   // the regime other than following at the moved steps
};

struct classification {
    jump_class cls{jump_class::other};
    reason why{reason::no_difference};
    std::optional<std::size_t> first_step{}; // the first sub-step at which the two replays differ in regime
    std::optional<visit> found_visit{};
    std::optional<retiming> found_retiming{};
};

using steps_view = std::span<const step>;

[[nodiscard]] constexpr auto following(const step& s) noexcept -> bool
{
    return s.regime == w99_regime::following;
}

[[nodiscard]] constexpr auto not_following(const step& s) noexcept -> bool
{
    return !following(s);
}

// The first sub-step at or after from at which pred holds, or the number of sub-steps if there is none. A start at or
// beyond the end is returned as it is.
template <class Pred>
[[nodiscard]] constexpr auto first_from(const steps_view s, const std::size_t from, const Pred pred) -> std::size_t
{
    if (from >= s.size()) {
        return from;
    }
    const auto rest = s.subspan(from);
    return from + static_cast<std::size_t>(std::ranges::find_if(rest, pred) - rest.begin());
}

[[nodiscard]] inline auto first_difference(const steps_view lo, const steps_view hi) -> std::optional<std::size_t>
{
    const auto n = std::min(lo.size(), hi.size());
    const auto a = lo.first(n);
    const auto at = std::ranges::mismatch(a, hi.first(n), {}, &step::regime, &step::regime);
    if (at.in1 == a.end()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(at.in1 - a.begin());
}

// ---------------------------------------------------------------------------------------------------------------------
// A visit
// ---------------------------------------------------------------------------------------------------------------------

// The remaining time of a visit that ends at step e: from e to the earlier of the two stays' ends.
[[nodiscard]] inline auto remaining_end(const steps_view stay, const steps_view visitor, const std::size_t e)
    -> std::size_t
{
    return std::min(first_from(stay, e, not_following), first_from(visitor, e, not_following));
}

// The visit at the first difference d, where the replay stay is in following and the replay visitor is not, or
// nothing if there is none. The visitor must be in following at step d - 1, so that it leaves a stay, and back in
// following at a step e with e - d at most k, one frame. The other replay must be in following at every step from d to
// e - 1. h is the hold of the output of step d - 1, which that step stored and which the stay would have gone on
// reading; b is the output at step e - 1, which step e reads.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto find_visit(const steps_view stay, const steps_view visitor, const side visitor_side,
                              const std::size_t d, const std::size_t k, const float cc7) -> std::optional<visit>
{
    if (d == 0 || !following(visitor[d - 1])) {
        return std::nullopt;
    }
    const auto e = first_from(visitor, d, following);
    if (e >= visitor.size() || e - d > k || first_from(stay, d, not_following) < e) {
        return std::nullopt;
    }
    const auto end = remaining_end(stay, visitor, e);
    const auto h = latch<C>(visitor[d - 1].output, cc7);
    const auto b = visitor[e - 1].output;
    const auto after = latch<C>(b, cc7);
    const auto change = std::abs(static_cast<double>(after) - static_cast<double>(h));
    const auto binds = [&](const steps_view s) { return std::ranges::any_of(s.subspan(e, end - e), &step::floor); };
    return visit{.who = visitor_side,
                 .steps = e - d,
                 .held_before = h,
                 .stored = b,
                 .held_after = after,
                 .held_change = change,
                 .reset = C::ge(change, static_cast<double>(cc7)),
                 .opposite_sign = positive<C>(b) != positive<C>(h),
                 .remaining_steps = end - e,
                 .floor_binds = binds(stay) || binds(visitor)};
}

// ---------------------------------------------------------------------------------------------------------------------
// A re-timing
// ---------------------------------------------------------------------------------------------------------------------

// The result of looking for a re-timing: the re-timing, or the reason the jump is "other".
struct retiming_result {
    std::optional<retiming> found;
    reason why{reason::none};
};

// Whether a departing regime's output reads the leader's acceleration, which the replay holds over a frame. Emergency
// braking reads it directly; closing and free driving read the threshold sdxc, which depends on whether the leader's
// acceleration is below 1 m/s2. Following reads the stored acceleration only.
[[nodiscard]] constexpr auto reads_leader_acceleration(const w99_regime r) noexcept -> bool
{
    return r == w99_regime::emergency || r == w99_regime::closing || r == w99_regime::free;
}

// Whether the values a stay latches have one sign, by the hold's convention: first, and the outputs of late at the
// steps from begin to end, exclusive.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto one_sign(const float first, const steps_view late, const std::size_t begin, const std::size_t end)
    -> bool
{
    return std::ranges::all_of(late.subspan(begin, end - begin),
                               [first](const step& s) { return positive<C>(s.output) == positive<C>(first); });
}

// A moved entry. At the first difference d the replay early is in following and the replay late is not, and neither
// was in following at step d - 1, or d is the first step. late stays in one regime r from d to g - 1, the regime both
// were in at step d - 1, and enters following at g; early stays in following from d to g. Anything else is "shape".
// The compared steps are d - 1 to g - 1: the moved steps and the step before them. The value early latches is its
// stored acceleration at step d, the output of step d - 1, or the initial value when d is 0.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto find_entry(const steps_view early, const steps_view late, const std::size_t d, const std::size_t k)
    -> retiming_result
{
    const auto r = late[d].regime;
    if (d > 0 && late[d - 1].regime != r) {
        return {std::nullopt, reason::shape};
    }
    const auto g = first_from(late, d, [r](const step& s) { return s.regime != r; });
    if (g >= late.size() || !following(late[g]) || first_from(early, d, not_following) <= g) {
        return {std::nullopt, reason::shape};
    }
    if (!one_sign<C>(early[d].a_prev, late, d, g)) {
        return {std::nullopt, reason::sign};
    }
    const auto first_compared = (d > 0) ? d - 1 : d;
    if (reads_leader_acceleration(r) && first_compared / k != (g - 1) / k) {
        return {std::nullopt, reason::frame};
    }
    return {retiming{retiming_kind::entry, g - d, r}, reason::none};
}

// A moved exit. Both replays are in following at step d - 1. At the first difference d the replay early has left
// following and the replay late has not, and it is not a visit. early stays in one regime r from d to g, and late stays
// in following to g - 1 and is in r at g. Anything else is "shape". The compared steps are the moved steps alone:
// r's outputs on early from d to g - 1 must have one sign, and when r reads the leader's acceleration they must lie in
// one frame.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto find_exit(const steps_view early, const steps_view late, const std::size_t d, const std::size_t k)
    -> retiming_result
{
    const auto r = early[d].regime;
    const auto g = first_from(late, d, not_following);
    if (g >= late.size() || late[g].regime != r) {
        return {std::nullopt, reason::shape};
    }
    if (first_from(early, d, [r](const step& s) { return s.regime != r; }) <= g) {
        return {std::nullopt, reason::shape};
    }
    if (!one_sign<C>(early[d].output, early, d, g)) {
        return {std::nullopt, reason::sign};
    }
    if (reads_leader_acceleration(r) && d / k != (g - 1) / k) {
        return {std::nullopt, reason::frame};
    }
    return {retiming{retiming_kind::exit, g - d, r}, reason::none};
}

// ---------------------------------------------------------------------------------------------------------------------
// The class of a jump
// ---------------------------------------------------------------------------------------------------------------------

// The class of the jump between the replay at the lower value, lo, and the replay at the upper value, hi, at k steps
// per frame. Exactly one replay is in following at the first difference unless neither is, since the regimes differ.
template <cf::comparison_policy C = cf::plain>
[[nodiscard]] auto classify(const steps_view lo, const steps_view hi, const std::size_t k, const float cc7)
    -> classification
{
    const auto first = first_difference(lo, hi);
    if (!first) {
        return classification{};
    }
    const auto d = *first;
    if (!following(lo[d]) && !following(hi[d])) {
        return classification{.why = reason::no_following, .first_step = d};
    }
    const auto lo_follows = following(lo[d]);
    const auto in = lo_follows ? lo : hi;
    const auto out = lo_follows ? hi : lo;
    const auto was_following = d > 0 && following(out[d - 1]);
    const auto v = was_following ? find_visit<C>(in, out, lo_follows ? side::hi : side::lo, d, k, cc7) : std::nullopt;
    if (v) {
        return classification{.cls = jump_class::visit, .why = reason::none, .first_step = d, .found_visit = v};
    }
    const auto found = was_following ? find_exit<C>(out, in, d, k) : find_entry<C>(in, out, d, k);
    return classification{.cls = found.found ? jump_class::retiming : jump_class::other,
                          .why = found.why,
                          .first_step = d,
                          .found_visit = std::nullopt,
                          .found_retiming = found.found};
}

// ---------------------------------------------------------------------------------------------------------------------
// The reset set and the restoring set
// ---------------------------------------------------------------------------------------------------------------------

// The remaining time of the reset set, 1 s, is 10 frames, so 10 k sub-steps at k steps per frame.
inline constexpr std::size_t remaining_frames = 10;
static_assert(remaining_frames == static_cast<std::size_t>(frame_rate));

// The step count of the restoring set.
inline constexpr std::size_t causal_k = 16;
static_assert(step_counts.back() == causal_k);

// Whether a jump is in the reset set: a visit with a reset, at least 1 s of remaining time, and no step in the
// remaining time at which the speed floor binds.
[[nodiscard]] inline auto in_reset_set(const classification& c, const std::size_t k) noexcept -> bool
{
    return c.found_visit && c.found_visit->reset && c.found_visit->remaining_steps >= remaining_frames * k
           && !c.found_visit->floor_binds;
}

// Whether a jump is in the restoring set, which is replayed again: in the reset set, at 16 steps per frame, with a
// visit of exactly one step.
[[nodiscard]] inline auto in_causal_set(const classification& c, const std::size_t k) noexcept -> bool
{
    return k == causal_k && in_reset_set(c, k) && c.found_visit->steps == 1;
}

} // namespace mechanism_test
