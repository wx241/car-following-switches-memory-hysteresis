// The self-test's cases of the classes of a jump, on traces built by hand.
#pragma once

#include "classify.hpp"
#include "trace.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mechanism_test {

// ---------------------------------------------------------------------------------------------------------------------
// Traces built by hand
// ---------------------------------------------------------------------------------------------------------------------

// The value of cc7 at the midpoint of the box, 0.55, which the cases use.
inline constexpr float test_cc7 = 0.55f;

[[nodiscard]] constexpr auto regime_of(const char c) noexcept -> w99_regime
{
    switch (c) {
    case 'E':
        return w99_regime::emergency;
    case 'C':
        return w99_regime::closing;
    case 'F':
        return w99_regime::following;
    default:
        return w99_regime::free;
    }
}

// A trace from a string of regimes, one letter per sub-step: E for emergency braking, C for closing, F for following
// and R for free driving. Every output, and the first stored acceleration, is value.
[[nodiscard]] inline auto steps_of(const std::string_view regimes, const float value) -> std::vector<step>
{
    return regimes | std::views::transform([value](const char c) { return step{value, value, regime_of(c), false}; })
           | std::ranges::to<std::vector>();
}

// The trace with the output of sub-step i set, and the stored acceleration the next sub-step reads.
[[nodiscard]] inline auto with_output(std::vector<step> s, const std::size_t i, const float output) -> std::vector<step>
{
    s[i].output = output;
    if (i + 1 < s.size()) {
        s[i + 1].a_prev = output;
    }
    return s;
}

// The trace with one field of sub-step i set.
template <auto Field, class T>
[[nodiscard]] auto with(std::vector<step> s, const std::size_t i, const T value) -> std::vector<step>
{
    s[i].*Field = value;
    return s;
}

[[nodiscard]] inline auto repeat(const char c, const std::size_t n) -> std::string
{
    return std::string(n, c);
}

[[nodiscard]] inline auto describe(const classification& c) -> std::string
{
    auto out = std::format("{}", name_of(class_names, c.cls));
    if (c.why != reason::none) {
        out += std::format(" ({})", name_of(reason_names, c.why));
    }
    if (const auto& v = c.found_visit) {
        out += std::format(" side {} steps {} h {} b {} after {} change {} reset {} opposite {} remaining {} floor {}",
                           name_of(side_names, v->who), v->steps, v->held_before, v->stored, v->held_after,
                           v->held_change, v->reset, v->opposite_sign, v->remaining_steps, v->floor_binds);
    }
    if (const auto& r = c.found_retiming) {
        out += std::format(" {} moved {} departing {}", name_of(kind_names, r->kind), r->moved_steps,
                           name_of(regime_names, r->departing));
    }
    return out;
}

// What a case expects of a visit.
struct visit_want {
    side who;
    std::size_t steps;
    float after;
    double change;
    bool reset;
    bool opposite;
    std::size_t remaining;
    bool floor;
};

[[nodiscard]] inline auto visit_is(const classification& c, const visit_want& w) -> bool
{
    if (c.cls != jump_class::visit || !c.found_visit || c.found_retiming || c.why != reason::none) {
        return false;
    }
    const auto& v = *c.found_visit;
    return v.who == w.who && v.steps == w.steps && v.held_after == w.after && std::abs(v.held_change - w.change) < 1e-6
           && v.reset == w.reset && v.opposite_sign == w.opposite && v.remaining_steps == w.remaining
           && v.floor_binds == w.floor;
}

[[nodiscard]] inline auto retiming_is(const classification& c, const retiming_kind kind, const std::size_t moved,
                                      const w99_regime departing) -> bool
{
    return c.cls == jump_class::retiming && c.found_retiming && !c.found_visit && c.why == reason::none
           && c.found_retiming->kind == kind && c.found_retiming->moved_steps == moved
           && c.found_retiming->departing == departing;
}

[[nodiscard]] inline auto other_is(const classification& c, const reason why) -> bool
{
    return c.cls == jump_class::other && !c.found_visit && !c.found_retiming && c.why == why;
}

struct test_case {
    std::string name;
    bool pass;
    std::string got;
};

[[nodiscard]] inline auto make_case(std::string name, const classification& c, const bool pass) -> test_case
{
    return {std::move(name), pass, describe(c)};
}

// The cases of several groups, in order.
template <class... Groups>
[[nodiscard]] auto all_cases(Groups&&... groups) -> std::vector<test_case>
{
    return std::array{std::forward<Groups>(groups)...} | std::views::join | std::ranges::to<std::vector>();
}

// ---------------------------------------------------------------------------------------------------------------------
// A visit, at four steps per frame
// ---------------------------------------------------------------------------------------------------------------------

inline constexpr std::size_t case_k = 4;

// A stay of 60 sub-steps in following that returns held, and the same with a visit to closing of the given length from
// sub-step 5, whose last step stores b.
struct visit_pair {
    std::vector<step> stay;
    std::vector<step> visitor;
};

[[nodiscard]] inline auto make_visit_pair(const float held, const float b, const std::size_t length = 1) -> visit_pair
{
    return {steps_of(repeat('F', 60), held),
            with_output(steps_of(repeat('F', 5) + repeat('C', length) + repeat('F', 55 - length), held), 4 + length, b)};
}

[[nodiscard]] inline auto visit_of(const float held, const float b, const std::size_t length = 1) -> classification
{
    const auto p = make_visit_pair(held, b, length);
    return classify(p.stay, p.visitor, case_k, test_cc7);
}

[[nodiscard]] inline auto visit_sign_cases() -> std::vector<test_case>
{
    const auto p = make_visit_pair(-1.0f, 0.3f);
    const auto c = classify(p.stay, p.visitor, case_k, test_cc7);
    const auto swapped = classify(p.visitor, p.stay, case_k, test_cc7);
    const auto note = visit_of(-1.0f, -0.1f);
    const auto same = visit_of(-2.0f, -0.1f);
    const auto again = visit_of(-1.0f, -1.0f);
    const auto zero = visit_of(0.55f, 0.0f);
    return {
        make_case("a visit of one step that stores a value of the opposite sign is a visit with a reset", c,
                  visit_is(c, {side::hi, 1, 0.55f, 1.55, true, true, 54, false}) && in_reset_set(c, case_k)
                      && !in_causal_set(c, case_k)),
        make_case("the same with the sides exchanged names the lower side", swapped,
                  visit_is(swapped, {side::lo, 1, 0.55f, 1.55, true, true, 54, false})),
        make_case("the example with h of -1.0 and b of -0.1 changes the held value by 0.45, below cc7, so "
                  "it has no reset",
                  note, visit_is(note, {side::hi, 1, -0.55f, 0.45, false, false, 54, false}) && !in_reset_set(note, case_k)),
        make_case("a visit that stores a value of the same sign can have a reset", same,
                  visit_is(same, {side::hi, 1, -0.55f, 1.45, true, false, 54, false})),
        make_case("a visit that stores the held value again has no reset", again,
                  visit_is(again, {side::hi, 1, -1.0f, 0.0, false, false, 54, false})),
        make_case("a stored zero counts as negative, so against a positive held value it is of the opposite sign", zero,
                  visit_is(zero, {side::hi, 1, -0.55f, 1.1, true, true, 54, false})),
    };
}

// The held value before a visit. The step before the visit read a stored -1.0 and returned -0.8, as it does when a
// bound cuts the hold: the held value is the output, -0.8. A stored -0.1 whose step returned the hold, -0.55, is held at
// -0.55, and a visit that stores -0.6 then changes the held value by 0.05; read as the stored value it would be 0.5.
[[nodiscard]] inline auto visit_held_cases() -> std::vector<test_case>
{
    const auto p = make_visit_pair(-1.0f, 0.3f);
    const auto bounded = with_output(p.visitor, 4, -0.8f);
    const auto c = classify(p.stay, bounded, case_k, test_cc7);
    const auto q = make_visit_pair(-0.55f, -0.6f);
    const auto read = with<&step::a_prev>(q.visitor, 4, -0.1f);
    const auto c2 = classify(q.stay, read, case_k, test_cc7);
    return {
        make_case("the held value before a visit is the output stored at the step before it, after the bounds", c,
                  visit_is(c, {side::hi, 1, 0.55f, 1.35, true, true, 54, false}) && c.found_visit->held_before == -0.8f),
        make_case("the held value before a visit is not the stored acceleration that the step before it read", c2,
                  visit_is(c2, {side::hi, 1, -0.6f, 0.05, false, false, 54, false})
                      && c2.found_visit->held_before == -0.55f),
    };
}

[[nodiscard]] inline auto visit_length_cases() -> std::vector<test_case>
{
    const auto c = visit_of(-1.0f, 0.3f, case_k);
    const auto c2 = visit_of(-1.0f, 0.3f, case_k + 1);
    const auto p = make_visit_pair(-1.0f, 0.3f, 3);
    const auto c3 = classify(with<&step::regime>(p.stay, 6, w99_regime::closing), p.visitor, case_k, test_cc7);
    return {
        make_case("a visit of one frame is a visit", c,
                  visit_is(c, {side::hi, case_k, 0.55f, 1.55, true, true, 51, false})),
        make_case("an absence of more than one frame is not a visit", c2, other_is(c2, reason::shape)),
        make_case("it is not a visit when the other side leaves following during it", c3, c3.cls != jump_class::visit),
    };
}

// The remaining time ends where the first of the two stays ends, at sub-step 20, and a floor counts only inside it.
[[nodiscard]] inline auto visit_floor_cases() -> std::vector<test_case>
{
    const auto p = make_visit_pair(-1.0f, 0.3f);
    const auto stay = with<&step::floor>(with<&step::regime>(p.stay, 20, w99_regime::free), 3, true);
    const auto c = classify(stay, p.visitor, case_k, test_cc7);
    const auto c2 = classify(stay, with<&step::floor>(p.visitor, 10, true), case_k, test_cc7);
    const auto c3 = classify(with<&step::floor>(stay, 25, true), p.visitor, case_k, test_cc7);
    return {
        make_case("the remaining time ends at the earlier end of the two stays, and a floor before the visit does not "
                  "count",
                  c, visit_is(c, {side::hi, 1, 0.55f, 1.55, true, true, 14, false}) && !in_reset_set(c, case_k)),
        make_case("a floor that binds in the remaining time on either side is recorded", c2,
                  visit_is(c2, {side::hi, 1, 0.55f, 1.55, true, true, 14, true})),
        make_case("a floor after the remaining time does not count", c3,
                  visit_is(c3, {side::hi, 1, 0.55f, 1.55, true, true, 14, false})),
    };
}

[[nodiscard]] inline auto visit_cases() -> std::vector<test_case>
{
    return all_cases(visit_sign_cases(), visit_held_cases(), visit_length_cases(), visit_floor_cases());
}

// ---------------------------------------------------------------------------------------------------------------------
// The reset set and the restoring set, at sixteen steps per frame
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto set_pair(const std::size_t after, const std::size_t length) -> visit_pair
{
    return {steps_of(repeat('F', 5 + length + after), -1.0f),
            with_output(steps_of(repeat('F', 5) + repeat('C', length) + repeat('F', after), -1.0f), 4 + length, 0.3f)};
}

[[nodiscard]] inline auto set_case(std::string name, const visit_pair& p, const bool reset_set, const bool causal_set)
    -> test_case
{
    const auto c = classify(p.stay, p.visitor, causal_k, test_cc7);
    return make_case(std::move(name), c, in_reset_set(c, causal_k) == reset_set && in_causal_set(c, causal_k) == causal_set);
}

[[nodiscard]] inline auto set_cases() -> std::vector<test_case>
{
    const auto floored = set_pair(160, 1);
    return {
        set_case("160 remaining steps at k 16 are 1 s, so the visit is in the reset set and the restoring set",
                 set_pair(160, 1), true, true),
        set_case("159 remaining steps are less than 1 s", set_pair(159, 1), false, false),
        set_case("a visit of two steps is in the reset set and not in the restoring set", set_pair(160, 2), true,
                 false),
        set_case("a visit with a floor in the remaining time is in neither set",
                 {with<&step::floor>(floored.stay, 100, true), floored.visitor}, false, false),
    };
}

// ---------------------------------------------------------------------------------------------------------------------
// A moved entry, at four steps per frame
// ---------------------------------------------------------------------------------------------------------------------

// Both sides are in the regime named by the letter, with the given output, and one enters following at sub-step at and
// the other at sub-step at + moved.
struct entry_pair {
    std::vector<step> early;
    std::vector<step> late;
};

[[nodiscard]] inline auto make_entry_pair(const char regime, const float output, const std::size_t at,
                                          const std::size_t moved) -> entry_pair
{
    return {steps_of(repeat(regime, at) + repeat('F', 12), output),
            steps_of(repeat(regime, at + moved) + repeat('F', 12 - moved), output)};
}

[[nodiscard]] inline auto entry_of(const char regime, const float output, const std::size_t at,
                                   const std::size_t moved, const std::size_t k = case_k) -> classification
{
    const auto p = make_entry_pair(regime, output, at, moved);
    return classify(p.early, p.late, k, test_cc7);
}

[[nodiscard]] inline auto entry_sign_cases() -> std::vector<test_case>
{
    const auto p = make_entry_pair('C', -0.3f, 5, 1);
    const auto c = classify(p.early, p.late, case_k, test_cc7);
    const auto swapped = classify(p.late, p.early, case_k, test_cc7);
    const auto flipped = classify(p.early, with_output(p.late, 5, 0.2f), case_k, test_cc7);
    const auto zero = classify(p.early, with_output(p.late, 5, 0.0f), case_k, test_cc7);
    const auto r = make_entry_pair('R', 0.3f, 4, 1);
    const auto zero_free = classify(r.early, with_output(r.late, 4, 0.0f), case_k, test_cc7);
    const auto two = make_entry_pair('C', -0.3f, 5, 2);
    const auto c2 = classify(two.early, two.late, case_k, test_cc7);
    const auto c3 = classify(two.early, with_output(two.late, 6, 0.2f), case_k, test_cc7);
    return {
        make_case("an entry from closing that moves by one step, within one frame, is a re-timing", c,
                  retiming_is(c, retiming_kind::entry, 1, w99_regime::closing)),
        make_case("the same with the sides exchanged", swapped,
                  retiming_is(swapped, retiming_kind::entry, 1, w99_regime::closing)),
        make_case("an entry whose departing output changes sign at the moved step is not a re-timing", flipped,
                  other_is(flipped, reason::sign)),
        make_case("a zero output counts as negative, so beside a negative output it is no change of sign", zero,
                  retiming_is(zero, retiming_kind::entry, 1, w99_regime::closing)),
        make_case("a zero output beside a positive output is a change of sign", zero_free,
                  other_is(zero_free, reason::sign)),
        make_case("an entry that moves by two steps within one frame is a re-timing", c2,
                  retiming_is(c2, retiming_kind::entry, 2, w99_regime::closing)),
        make_case("the sign is judged over every moved step", c3, other_is(c3, reason::sign)),
    };
}

// The frame exception. The compared steps of an entry at sub-step 4 are 3 and 4, in two frames at four steps per
// frame; those of an entry at sub-step 5 are 4 and 5, in one frame.
[[nodiscard]] inline auto entry_emergency_cases() -> std::vector<test_case>
{
    const auto c = entry_of('E', -0.6f, 4, 1);
    const auto c2 = entry_of('E', -0.6f, 5, 1);
    const auto c3 = entry_of('E', -0.6f, 5, 1, 1);
    return {
        make_case("an entry from emergency braking whose compared steps lie in two frames is not a re-timing", c,
                  other_is(c, reason::frame)),
        make_case("an entry from emergency braking whose compared steps lie in one frame is a re-timing", c2,
                  retiming_is(c2, retiming_kind::entry, 1, w99_regime::emergency)),
        make_case("at one step per frame every entry from emergency braking is excluded", c3, other_is(c3, reason::frame)),
    };
}

[[nodiscard]] inline auto entry_frame_cases() -> std::vector<test_case>
{
    const auto c = entry_of('C', -0.3f, 4, 1);
    const auto c2 = entry_of('R', 0.3f, 4, 1);
    const auto c3 = entry_of('R', 0.3f, 5, 1);
    const auto c4 = entry_of('C', -0.3f, 6, 3);
    const auto c5 = entry_of('C', -0.3f, 5, 1, 1);
    return {
        make_case("an entry from closing whose compared steps lie in two frames is not a re-timing", c,
                  other_is(c, reason::frame)),
        make_case("an entry from free driving whose compared steps lie in two frames is not a re-timing", c2,
                  other_is(c2, reason::frame)),
        make_case("an entry from free driving whose compared steps lie in one frame is a re-timing", c3,
                  retiming_is(c3, retiming_kind::entry, 1, w99_regime::free)),
        make_case("an entry from closing whose last moved step lies in the next frame is not a re-timing", c4,
                  other_is(c4, reason::frame)),
        make_case("at one step per frame an entry from closing is excluded too", c5, other_is(c5, reason::frame)),
    };
}

[[nodiscard]] inline auto entry_shape_cases() -> std::vector<test_case>
{
    const auto c = entry_of('R', 0.3f, 0, 1);
    const auto p = make_entry_pair('C', -0.3f, 4, 1);
    const auto c2 = classify(p.early, with<&step::regime>(p.late, 4, w99_regime::free), case_k, test_cc7);
    const auto q = make_entry_pair('C', -0.3f, 4, 2);
    const auto c3 = classify(with<&step::regime>(q.early, 5, w99_regime::closing), q.late, case_k, test_cc7);
    const auto c4 = classify(steps_of("CCCCFFFF", -0.3f), steps_of("CCCCCCCC", -0.3f), case_k, test_cc7);
    return {
        make_case("an entry at the first step, which moves by one step, is a re-timing", c,
                  retiming_is(c, retiming_kind::entry, 1, w99_regime::free) && c.first_step == std::size_t{0}),
        make_case("an entry from another regime on the late side is other", c2, other_is(c2, reason::shape)),
        make_case("an entry whose early side leaves following before the late side enters is other", c3,
                  other_is(c3, reason::shape)),
        make_case("an entry that the other side never makes is other", c4, other_is(c4, reason::shape)),
    };
}

[[nodiscard]] inline auto entry_cases() -> std::vector<test_case>
{
    return all_cases(entry_sign_cases(), entry_emergency_cases(), entry_frame_cases(), entry_shape_cases());
}

// ---------------------------------------------------------------------------------------------------------------------
// A moved exit, at four steps per frame
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto exit_of(const std::string_view early, const std::string_view late, const float output,
                                  const std::size_t k = case_k) -> classification
{
    return classify(steps_of(early, output), steps_of(late, output), k, test_cc7);
}

[[nodiscard]] inline auto exit_move_cases() -> std::vector<test_case>
{
    const auto c = exit_of("FFFFCCCC", "FFFFFCCC", -0.3f);
    const auto c2 = exit_of("FFFFCCCC", "FFFFFFCC", -0.3f);
    const auto c3 = classify(with_output(steps_of("FFFFCCCC", -0.3f), 5, 0.2f), steps_of("FFFFFFCC", -0.3f), case_k,
                             test_cc7);
    const auto c4 = exit_of("FFFEEEEE", "FFFFEEEE", -0.6f);
    const auto c5 = exit_of("FFFEEEEE", "FFFFFEEE", -0.6f);
    return {
        make_case("an exit to closing that moves by one step is a re-timing", c,
                  retiming_is(c, retiming_kind::exit, 1, w99_regime::closing)),
        make_case("an exit that moves by two steps is a re-timing", c2,
                  retiming_is(c2, retiming_kind::exit, 2, w99_regime::closing)),
        make_case("an exit whose departing output changes sign over the moved steps is not a re-timing", c3,
                  other_is(c3, reason::sign)),
        make_case("an exit to emergency braking whose moved step lies in one frame is a re-timing", c4,
                  retiming_is(c4, retiming_kind::exit, 1, w99_regime::emergency)),
        make_case("an exit to emergency braking whose moved steps lie in two frames is not a re-timing", c5,
                  other_is(c5, reason::frame)),
    };
}

// The frame exception for closing and for free driving. The moved steps 3 and 4 lie in two frames at four steps per
// frame.
[[nodiscard]] inline auto exit_frame_cases() -> std::vector<test_case>
{
    const auto closing = exit_of("FFFCCCCC", "FFFFFCCC", -0.3f);
    const auto free_two = exit_of("FFFRRRRR", "FFFFFRRR", 0.3f);
    const auto free_one = exit_of("FFFFRRRR", "FFFFFFRR", 0.3f);
    const auto at_one = exit_of("FFFCCCCC", "FFFFCCCC", -0.3f, 1);
    const auto other_regime = exit_of("FFFFCCCC", "FFFFFRRR", -0.3f);
    const auto never = exit_of("FFFFCCCC", "FFFFFFFF", -0.3f);
    return {
        make_case("an exit to closing whose moved steps lie in two frames is not a re-timing", closing,
                  other_is(closing, reason::frame)),
        make_case("an exit to free driving whose moved steps lie in two frames is not a re-timing", free_two,
                  other_is(free_two, reason::frame)),
        make_case("an exit to free driving whose moved steps lie in one frame is a re-timing", free_one,
                  retiming_is(free_one, retiming_kind::exit, 2, w99_regime::free)),
        make_case("at one step per frame an exit that moves by one step is a re-timing", at_one,
                  retiming_is(at_one, retiming_kind::exit, 1, w99_regime::closing)),
        make_case("an exit to another regime on the late side is other", other_regime,
                  other_is(other_regime, reason::shape)),
        make_case("an exit that the other side never makes is other", never, other_is(never, reason::shape)),
    };
}

[[nodiscard]] inline auto exit_cases() -> std::vector<test_case>
{
    return all_cases(exit_move_cases(), exit_frame_cases());
}

// ---------------------------------------------------------------------------------------------------------------------
// The class other
// ---------------------------------------------------------------------------------------------------------------------

[[nodiscard]] inline auto other_cases() -> std::vector<test_case>
{
    const auto a = steps_of("CCFFRR", -0.3f);
    const auto same = classify(a, a, case_k, test_cc7);
    const auto neither = exit_of("CCRRFF", "CCCRFF", -0.3f);
    return {
        make_case("two sides with the same regimes are other", same,
                  other_is(same, reason::no_difference) && !same.first_step),
        make_case("a first difference with neither side in following is other", neither,
                  other_is(neither, reason::no_following) && neither.first_step == std::size_t{2}),
    };
}

} // namespace mechanism_test
