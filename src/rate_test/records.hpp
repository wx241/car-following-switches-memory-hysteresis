// The binary files of fixed records, written at offsets computed from the number of each job.
//
// A file begins with a text header of header_bytes bytes, padded with spaces and ended by a newline, that names the
// file's kind, the size of a record, the number of records and, one line each, every field as name, type, offset and
// size in bytes, taken from the record's type by reflection. The records follow. Every job owns a fixed range of
// records, computed before the run from the list of jobs, so that a job writes its records at their place as it ends
// and the file is the same whatever the threads do. Numbers are stored in the machine's order, little-endian on the
// machines of the test. The header names each field's type, int32, float32 or float64; the pair areas of the second
// part follow its fixed fields as float64 arrays of one value per replicate and a float32 array of the pairs.
#pragma once

#include "core.hpp"

#include "car_following/reflect.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <meta>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

namespace rate_test {

inline constexpr std::size_t header_bytes = 8192;

// The type of a field as the header names it.
template <class F>
[[nodiscard]] consteval auto field_type() -> std::string_view
{
    if constexpr (std::same_as<F, std::int32_t>) {
        return "int32";
    } else if constexpr (std::same_as<F, double>) {
        return "float64";
    } else if constexpr (std::same_as<F, float>) {
        return "float32";
    } else {
        static_assert(false, "a record holds int32, float32 and float64 fields only");
    }
}

// The lines of the header that name every field of a record type.
template <class R>
[[nodiscard]] auto layout_lines() -> std::string
{
    static_assert(std::is_trivially_copyable_v<R> && std::is_standard_layout_v<R>);
    auto out = std::string{};
    constexpr auto context = std::meta::access_context::unchecked();
    template for (constexpr auto m : std::define_static_array(std::meta::nonstatic_data_members_of(^^R, context))) {
        using F = typename [:std::meta::type_of(m):];
        out += std::format("field {} {} {} {}\n", std::meta::identifier_of(m), field_type<F>(),
                           std::meta::offset_of(m).bytes, sizeof(F));
    }
    return out;
}

// The header of a file: its kind, the size of a record, the number of records, extra lines and the fields.
template <class R>
[[nodiscard]] auto header_text(const std::string_view kind, const std::size_t record_bytes, const std::size_t records,
                               const std::string& extra) -> result<std::string>
{
    auto text = std::format("rate_test records\nkind {}\nheader_bytes {}\nrecord_bytes {}\nrecords {}\n{}{}", kind,
                            header_bytes, record_bytes, records, extra, layout_lines<R>());
    if (text.size() >= header_bytes) {
        return std::unexpected(std::format("the header of {} needs {} bytes", kind, text.size()));
    }
    text.resize(header_bytes - 1, ' ');
    return text + "\n";
}

// A file of fixed records, opened once, sized to its records, and written under a lock at given offsets.
class record_file {
public:
    record_file() = default;
    record_file(const record_file&) = delete;
    auto operator=(const record_file&) -> record_file& = delete;

    ~record_file()
    {
        if (file_ != nullptr) {
            std::fclose(file_);
        }
    }

    [[nodiscard]] auto open(const fs::path& path, const std::string& header, const std::uint64_t record_bytes,
                            const std::uint64_t records) -> result<void>
    {
        file_ = std::fopen(path.string().c_str(), "wb");
        if (file_ == nullptr || std::fwrite(header.data(), 1, header.size(), file_) != header.size()
            || std::fflush(file_) != 0) {
            return std::unexpected(std::format("cannot write {}", path.string()));
        }
        auto ec = std::error_code{};
        fs::resize_file(path, header.size() + record_bytes * records, ec);
        if (ec) {
            return std::unexpected(std::format("cannot size {}: {}", path.string(), ec.message()));
        }
        record_bytes_ = record_bytes;
        return {};
    }

    // Writes bytes at the place of a record.
    [[nodiscard]] auto write_at(const std::uint64_t record, const std::span<const std::byte> bytes) -> result<void>
    {
        const std::scoped_lock _(mutex_);
        const auto offset = static_cast<std::int64_t>(header_bytes + record * record_bytes_);
        const auto placed = _fseeki64(file_, offset, SEEK_SET) == 0;
        if (!placed || std::fwrite(bytes.data(), 1, bytes.size(), file_) != bytes.size()) {
            return std::unexpected(std::format("cannot write record {}", record));
        }
        return {};
    }

    [[nodiscard]] auto close() -> result<void>
    {
        const auto failed = std::fclose(file_) != 0;
        file_ = nullptr;
        if (failed) {
            return std::unexpected(std::string{"cannot close a file of records"});
        }
        return {};
    }

private:
    std::FILE* file_ = nullptr;
    std::uint64_t record_bytes_ = 0;
    std::mutex mutex_;
};

// The bytes of a trivially copyable value.
template <class T>
[[nodiscard]] auto bytes_of(const T& x) noexcept -> std::span<const std::byte>
{
    return std::as_bytes(std::span{&x, 1});
}

// The first record of each job, from the number of records of each job in order, and the total at the end.
[[nodiscard]] inline auto first_records(const std::span<const std::uint64_t> counts) -> std::vector<std::uint64_t>
{
    auto out = std::vector<std::uint64_t>{};
    out.reserve(counts.size() + 1);
    auto total = std::uint64_t{0};
    for (const auto c : counts) {
        out.push_back(total);
        total += c;
    }
    out.push_back(total);
    return out;
}

} // namespace rate_test
