// The file of parameter vectors, and the vectors an arm runs at.
//
// The file is written once by a script with numpy's PCG64, so that the draws do not depend on a compiler's
// distributions. It is a comma-separated file with the header `block,slot,index,name,value` and one row per parameter.
// A block is a family of vectors: `w99_sumo` (nine parameters), `w99_chaudhari` (ten), `idm_10_20` and `idm_2_8`
// (five each, drawn vectors that pass the screen for 10 to 20 m/s or for 2 to 8 m/s), `idm_box` (five, drawn from the
// whole box with no screen), `idm_screened`, `ni_published` (six, Ni and colleagues' published values as the only
// slot) and `ni_10_20` (six, drawn vectors that pass the screen of Ni's model for 10 to 20 m/s). In all blocks but
// `idm_screened` and `ni_published`, slot 0 is the midpoint of the box and the other slots are the drawn vectors.
// `idm_screened` holds the vector of the intelligent driver model found by a fixed grid search that passes the screen
// in both ranges. Each value is a single-precision number printed so that it reads back
// exactly. The reader checks every row's name against the parameter that reflection gives at its index, and that each
// slot is complete and the slots of a block run from 0 without a gap.
//
// An arm of the controls runs at its own values, as its only slot.
#pragma once

#include "arms.hpp"
#include "core.hpp"

#include "car_following/reflect.hpp"

#include <array>
#include <charconv>
#include <cstddef>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace rate_test {

// The blocks of the file, and the block an arm reads in a given context.
enum class block : std::uint8_t {
    control,
    w99_sumo,
    w99_chaudhari,
    idm_10_20,
    idm_2_8,
    idm_screened,
    idm_box,
    ni_published,
    ni_10_20
};

inline constexpr std::array<std::string_view, 9> block_names{
    "control", "w99_sumo", "w99_chaudhari", "idm_10_20", "idm_2_8", "idm_screened", "idm_box", "ni_published",
    "ni_10_20"};

static_assert(std::to_underlying(block::ni_10_20) + 1 == block_names.size());

[[nodiscard]] constexpr auto block_name(const block b) noexcept -> std::string_view
{
    return block_names[std::to_underlying(b)];
}

// The block of an arm: its control values, the formulation's block, the intelligent driver model's set for the range
// of speeds the run uses, 10 to 20 m/s unless the low range is asked for, or Ni's drawn vectors, which have one range.
[[nodiscard]] constexpr auto block_of(const vector_family f, const bool low_range) noexcept -> block
{
    switch (f) {
    case vector_family::control:
        return block::control;
    case vector_family::w99_sumo:
        return block::w99_sumo;
    case vector_family::w99_chaudhari:
        return block::w99_chaudhari;
    case vector_family::idm:
        return low_range ? block::idm_2_8 : block::idm_10_20;
    case vector_family::ni:
        return block::ni_10_20;
    }
    return block::control;
}

// The vectors of each block, as values in member order.
struct vector_store {
    std::map<block, std::vector<std::vector<float>>> blocks;

    [[nodiscard]] auto slots(const block b) const noexcept -> std::size_t
    {
        if (b == block::control) {
            return 1;
        }
        const auto found = blocks.find(b);
        return (found == blocks.end()) ? 0 : found->second.size();
    }
};

// The parameters of arm A at a slot of a block; the control values for an arm of the controls.
template <arm A>
[[nodiscard]] auto parameters_at(const vector_store& store, const block b, const std::size_t slot)
    -> typename A::template params<float>
{
    if constexpr (A::family == vector_family::control) {
        return control_values<A::template params>();
    } else {
        return cf::make_parameters<A::template params, float>(store.blocks.at(b).at(slot));
    }
}

namespace detail {

struct vector_row {
    block which;
    std::size_t slot;
    std::size_t index;
    std::string name;
    float value;
};

[[nodiscard]] inline auto split_commas(const std::string_view line) -> std::vector<std::string_view>
{
    return line | std::views::split(',')
           | std::views::transform([](const auto r) { return std::string_view{r.begin(), r.end()}; })
           | std::ranges::to<std::vector>();
}

template <class N>
[[nodiscard]] auto parse_number(const std::string_view s) -> std::optional<N>
{
    auto n = N{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size()) {
        return std::nullopt;
    }
    return n;
}

[[nodiscard]] inline auto block_named(const std::string_view s) -> std::optional<block>
{
    for (std::size_t i = 1; i < block_names.size(); ++i) {
        if (block_names[i] == s) {
            return static_cast<block>(i);
        }
    }
    return std::nullopt;
}

[[nodiscard]] inline auto parse_row(const std::string_view line) -> result<vector_row>
{
    const auto cells = split_commas(line);
    if (cells.size() != 5) {
        return std::unexpected(std::format("a row of {} cells: {}", cells.size(), line));
    }
    const auto b = block_named(cells[0]);
    const auto slot = parse_number<std::size_t>(cells[1]);
    const auto index = parse_number<std::size_t>(cells[2]);
    const auto value = parse_number<float>(cells[4]);
    if (!b || !slot || !index || !value) {
        return std::unexpected(std::format("a row that does not parse: {}", line));
    }
    return vector_row{*b, *slot, *index, std::string{cells[3]}, *value};
}

// The reflected names of the parameters of a block.
[[nodiscard]] inline auto names_of(const block b) -> std::span<const std::string_view>
{
    switch (b) {
    case block::w99_sumo:
        return cf::parameter_names<cf::w99_params_without_cc9>;
    case block::w99_chaudhari:
        return cf::parameter_names<cf::w99_params>;
    case block::idm_10_20:
    case block::idm_2_8:
    case block::idm_screened:
    case block::idm_box:
        return cf::parameter_names<cf::idm_params>;
    case block::ni_published:
    case block::ni_10_20:
        return cf::parameter_names<cf::ni_params>;
    case block::control:
        break;
    }
    return {};
}

} // namespace detail

// Adds one row to the store, checking that it continues its block in order.
[[nodiscard]] inline auto add_row(vector_store store, const detail::vector_row& r) -> result<vector_store>
{
    const auto names = detail::names_of(r.which);
    auto& slots = store.blocks[r.which];
    if (r.index >= names.size() || names[r.index] != r.name) {
        return std::unexpected(std::format("block {} slot {}: parameter {} is not {}", block_name(r.which), r.slot,
                                           r.index, r.name));
    }
    if (r.index == 0 && r.slot == slots.size()) {
        slots.emplace_back();
    }
    if (r.slot + 1 != slots.size() || slots.back().size() != r.index) {
        return std::unexpected(std::format("block {}: slot {} parameter {} is out of order", block_name(r.which),
                                           r.slot, r.index));
    }
    slots.back().push_back(r.value);
    return store;
}

// Every slot of every block complete.
[[nodiscard]] inline auto checked_complete(vector_store store) -> result<vector_store>
{
    for (const auto& [b, slots] : store.blocks) {
        for (std::size_t s = 0; s < slots.size(); ++s) {
            if (slots[s].size() != detail::names_of(b).size()) {
                return std::unexpected(std::format("block {} slot {} is incomplete", block_name(b), s));
            }
        }
    }
    return store;
}

// Reads the vectors from the text of the file.
[[nodiscard]] inline auto parse_vectors(const std::string_view text) -> result<vector_store>
{
    auto lines = text | std::views::split('\n')
                 | std::views::transform([](const auto r) { return std::string_view{r.begin(), r.end()}; });
    auto store = vector_store{};
    auto first = true;
    for (auto line : lines) {
        // In place: the store grows by one row at a time.
        if (line.ends_with('\r')) {
            line.remove_suffix(1);
        }
        if (first) {
            if (line != "block,slot,index,name,value") {
                return std::unexpected(std::string{"the file of vectors lacks its header"});
            }
            first = false;
            continue;
        }
        if (line.empty()) {
            continue;
        }
        auto next = detail::parse_row(line).and_then([&](const detail::vector_row& r) {
            return add_row(std::move(store), r);
        });
        if (!next) {
            return std::unexpected(next.error());
        }
        store = std::move(*next);
    }
    return checked_complete(std::move(store));
}

[[nodiscard]] inline auto read_vectors(const fs::path& path) -> result<vector_store>
{
    auto in = std::ifstream(path, std::ios::binary);
    if (!in) {
        return std::unexpected(std::format("cannot open {}", path.string()));
    }
    const auto text = std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>{});
    return parse_vectors(text).transform_error([&](const error& e) { return std::format("{}: {}", path.string(), e); });
}

} // namespace rate_test
