// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Scattering-center table files: grid indexing, basis changes, validation, and the
// one-pass reader and atomic writer for the layout in scatterer_table.hpp.

#include "scatterer_table.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <curf_internal/sha256.hpp>
#include <fstream>
#include <limits>
#include <numbers>
#include <system_error>
#include <utility>

namespace curf::scatterer_table {
  static_assert(std::endian::native == std::endian::little,
                "scatterer tables are read and written as raw little-endian arrays");
  static_assert(sizeof(std::array<float, 3>) == 12 && sizeof(Scattering) == 24);

  namespace {
    using internal::JsonValue;

    constexpr const char* kFormat = "curf.scatterer_table";
    constexpr const char* kPolarization = "monostatic_symmetric";
    constexpr const char* kBasis = "phi_theta";
    constexpr const char* kGridType = "azel_rows";
    // Angles within this many degrees of a grid edge count as on it.
    constexpr double kEdgeDeg = 1e-9;
    constexpr int kMaxJsonDepth = 64;
    constexpr double kDegToRad = std::numbers::pi / 180.0;

    // Byte offsets of the header fields.
    constexpr std::size_t kMajorAt = 8;
    constexpr std::size_t kMinorAt = 12;
    constexpr std::size_t kMetadataOffsetAt = 16;
    constexpr std::size_t kMetadataSizeAt = 24;
    constexpr std::size_t kBinCountAt = 32;
    constexpr std::size_t kCenterCountAt = 40;
    constexpr std::size_t kBinOffsetsAt = 48;
    constexpr std::size_t kPositionsAt = 56;
    constexpr std::size_t kScatteringAt = 64;
    constexpr std::size_t kAlphaAt = 72;
    constexpr std::size_t kBounceAt = 80;
    constexpr std::size_t kFileSizeAt = 88;
    constexpr std::size_t kDigestAt = 96;

    bool finite(double value) noexcept { return std::isfinite(value); }

    std::uint64_t align8(std::uint64_t value) noexcept { return (value + 7) & ~std::uint64_t{7}; }

    template <class T>
    void put(std::array<std::uint8_t, kHeaderBytes>& header, std::size_t at, T value) noexcept {
      std::memcpy(header.data() + at, &value, sizeof(T));
    }

    template <class T>
    T get(const std::array<std::uint8_t, kHeaderBytes>& header, std::size_t at) noexcept {
      T value{};
      std::memcpy(&value, header.data() + at, sizeof(T));
      return value;
    }

    // a + b, false on overflow.
    bool add(std::uint64_t a, std::uint64_t b, std::uint64_t& sum) noexcept {
      if (a > std::numeric_limits<std::uint64_t>::max() - b) return false;
      sum = a + b;
      return true;
    }

    // count * size, false on overflow.
    bool multiply(std::uint64_t count, std::uint64_t size, std::uint64_t& product) noexcept {
      if (size != 0 && count > std::numeric_limits<std::uint64_t>::max() / size) return false;
      product = count * size;
      return true;
    }

    // One section of the canonical layout: where it starts and how many bytes it holds.
    struct Section {
      std::uint64_t offset = 0, bytes = 0;
    };

    // The canonical offsets of every section after the header, in file order. The
    // metadata size and counts come from the header or the table. False on overflow.
    struct Layout {
      Section metadata, bin_offsets, positions, scattering, alpha, bounce;
      std::uint64_t file_size = 0;
    };

    bool layout_of(std::uint64_t metadata_bytes,
                   std::uint64_t bin_count,
                   std::uint64_t center_count,
                   bool has_alpha,
                   Layout& layout) noexcept {
      std::uint64_t at = kHeaderBytes;
      // Place one section at the next 8-byte boundary.
      auto place = [&at](Section& section, std::uint64_t bytes) noexcept {
        section.offset = align8(at);
        section.bytes = bytes;
        return section.offset >= at && add(section.offset, bytes, at);
      };
      std::uint64_t offsets_bytes = 0, positions_bytes = 0, scattering_bytes = 0;
      std::uint64_t alpha_bytes = 0;
      if (bin_count == std::numeric_limits<std::uint64_t>::max() ||
          !multiply(bin_count + 1, sizeof(std::uint64_t), offsets_bytes) ||
          !multiply(center_count, sizeof(std::array<float, 3>), positions_bytes) ||
          !multiply(center_count, sizeof(Scattering), scattering_bytes) ||
          !multiply(center_count, sizeof(float), alpha_bytes))
        return false;
      if (!place(layout.metadata, metadata_bytes) || !place(layout.bin_offsets, offsets_bytes) ||
          !place(layout.positions, positions_bytes) || !place(layout.scattering, scattering_bytes))
        return false;
      if (has_alpha) {
        if (!place(layout.alpha, alpha_bytes)) return false;
      } else {
        layout.alpha = {};
      }
      if (!place(layout.bounce, center_count)) return false;
      layout.file_size = at;
      return true;
    }

    // ---------------------------------------------------------------- metadata JSON

    JsonValue metadata_json(const Metadata& metadata) {
      JsonValue producer = JsonValue::object();
      producer.add("name", JsonValue::of_string(metadata.producer_name));
      producer.add("version", JsonValue::of_string(metadata.producer_version));

      const Grid& grid = metadata.grid;
      JsonValue counts = JsonValue::array();
      for (const std::uint32_t count : grid.azimuth_counts) counts.push(JsonValue::of_u64(count));
      JsonValue grid_json = JsonValue::object();
      grid_json.add("type", JsonValue::of_string(kGridType));
      grid_json.add("azimuth_min_deg", JsonValue::of_double(grid.azimuth_min_deg));
      grid_json.add("azimuth_span_deg", JsonValue::of_double(grid.azimuth_span_deg));
      grid_json.add("elevation_min_deg", JsonValue::of_double(grid.elevation_min_deg));
      grid_json.add("elevation_max_deg", JsonValue::of_double(grid.elevation_max_deg));
      grid_json.add("azimuth_counts", std::move(counts));

      JsonValue root = JsonValue::object();
      root.add("format", JsonValue::of_string(kFormat));
      root.add("producer", std::move(producer));
      root.add("frequency_hz", JsonValue::of_double(metadata.frequency_hz));
      root.add("max_bandwidth_hz", JsonValue::of_double(metadata.max_bandwidth_hz));
      root.add("polarization", JsonValue::of_string(kPolarization));
      root.add("basis", JsonValue::of_string(kBasis));
      root.add("grid", std::move(grid_json));
      root.add("alpha", JsonValue::of_string(metadata.has_alpha ? "power_law" : "none"));
      root.add("provenance", metadata.provenance);
      return root;
    }

    bool read_string(const JsonValue& object,
                     const char* key,
                     std::string& value,
                     std::string& error) {
      const JsonValue* field = object.find(key);
      if (field == nullptr || !field->is(JsonValue::Kind::string)) {
        error = std::string("metadata \"") + key + "\" must be a string";
        return false;
      }
      value = field->text;
      return true;
    }

    bool read_number(const JsonValue& object, const char* key, double& value, std::string& error) {
      const JsonValue* field = object.find(key);
      if (field == nullptr || !field->is(JsonValue::Kind::number)) {
        error = std::string("metadata \"") + key + "\" must be a number";
        return false;
      }
      value = field->number;
      return true;
    }

    // A required string key whose value must be `expected`.
    bool expect_string(const JsonValue& object,
                       const char* key,
                       const char* expected,
                       std::string& error) {
      std::string value;
      if (!read_string(object, key, value, error)) return false;
      if (value != expected) {
        error = std::string("metadata \"") + key + "\" is \"" + value + "\"; only \"" + expected +
                "\" is supported";
        return false;
      }
      return true;
    }

    bool parse_metadata(const JsonValue& root, Metadata& metadata, std::string& error) {
      if (!root.is(JsonValue::Kind::object)) {
        error = "metadata must be a JSON object";
        return false;
      }
      if (!expect_string(root, "format", kFormat, error) ||
          !expect_string(root, "polarization", kPolarization, error) ||
          !expect_string(root, "basis", kBasis, error))
        return false;

      const JsonValue* producer = root.find("producer");
      if (producer == nullptr || !producer->is(JsonValue::Kind::object)) {
        error = "metadata \"producer\" must be an object";
        return false;
      }
      if (!read_string(*producer, "name", metadata.producer_name, error) ||
          !read_string(*producer, "version", metadata.producer_version, error) ||
          !read_number(root, "frequency_hz", metadata.frequency_hz, error) ||
          !read_number(root, "max_bandwidth_hz", metadata.max_bandwidth_hz, error))
        return false;

      std::string alpha;
      if (!read_string(root, "alpha", alpha, error)) return false;
      if (alpha != "none" && alpha != "power_law") {
        error = R"(metadata "alpha" is ")" + alpha + R"("; expected "none" or "power_law")";
        return false;
      }
      metadata.has_alpha = alpha == "power_law";

      const JsonValue* grid = root.find("grid");
      if (grid == nullptr || !grid->is(JsonValue::Kind::object)) {
        error = "metadata \"grid\" must be an object";
        return false;
      }
      Grid& out = metadata.grid;
      if (!expect_string(*grid, "type", kGridType, error) ||
          !read_number(*grid, "azimuth_min_deg", out.azimuth_min_deg, error) ||
          !read_number(*grid, "azimuth_span_deg", out.azimuth_span_deg, error) ||
          !read_number(*grid, "elevation_min_deg", out.elevation_min_deg, error) ||
          !read_number(*grid, "elevation_max_deg", out.elevation_max_deg, error))
        return false;
      const JsonValue* counts = grid->find("azimuth_counts");
      if (counts == nullptr || !counts->is(JsonValue::Kind::array)) {
        error = "metadata \"grid.azimuth_counts\" must be an array";
        return false;
      }
      out.azimuth_counts.clear();
      out.azimuth_counts.reserve(counts->items.size());
      for (const JsonValue& item : counts->items) {
        std::uint64_t count = 0;
        if (!item.as_u64(count) || count > std::numeric_limits<std::uint32_t>::max()) {
          error = "metadata \"grid.azimuth_counts\" entries must be unsigned 32-bit integers";
          return false;
        }
        out.azimuth_counts.push_back(static_cast<std::uint32_t>(count));
      }

      const JsonValue* provenance = root.find("provenance");
      if (provenance == nullptr || !provenance->is(JsonValue::Kind::object)) {
        error = "metadata \"provenance\" must be an object";
        return false;
      }
      metadata.provenance = *provenance;
      return true;
    }

    // ---------------------------------------------------------------- file reading

    // Reads the canonical sections in order, hashing every byte after the header.
    class SectionReader {
     public:
      SectionReader(std::ifstream& in, std::uint64_t at) : in_(in), at_(at) {}

      // Skip to `offset` (zero padding only) and read `bytes` into `out`.
      bool read(const Section& section, void* out, std::string& error) {
        if (section.offset < at_ || section.offset - at_ >= 8) {
          error = "section is not at the next 8-byte boundary";
          return false;
        }
        std::array<char, 8> pad{};
        const auto pad_bytes = static_cast<std::streamsize>(section.offset - at_);
        if (pad_bytes > 0) {
          if (!in_.read(pad.data(), pad_bytes)) return truncated(error);
          for (std::streamsize i = 0; i < pad_bytes; ++i)
            if (pad[static_cast<std::size_t>(i)] != 0) {
              error = "padding bytes are not zero";
              return false;
            }
          digest_.add(pad.data(), static_cast<std::size_t>(pad_bytes));
        }
        auto* bytes = static_cast<char*>(out);
        std::uint64_t left = section.bytes;
        constexpr std::uint64_t kChunk = std::uint64_t{1} << 24;
        while (left > 0) {
          const std::uint64_t size = std::min(left, kChunk);
          if (!in_.read(bytes, static_cast<std::streamsize>(size))) return truncated(error);
          digest_.add(bytes, static_cast<std::size_t>(size));
          bytes += size;
          left -= size;
        }
        at_ = section.offset + section.bytes;
        return true;
      }

      // True when the stream ends exactly here.
      bool at_end() { return in_.peek() == std::ifstream::traits_type::eof(); }

      void digest(std::array<std::uint8_t, 32>& out) noexcept { digest_.digest(out); }

     private:
      static bool truncated(std::string& error) {
        error = "file is truncated";
        return false;
      }

      std::ifstream& in_;
      std::uint64_t at_;
      internal::Sha256 digest_;
    };

    bool fail(const std::filesystem::path& path, const std::string& reason, std::string& error) {
      error = "scatterer table " + path.string() + ": " + reason;
      return false;
    }

    // Write `bytes` and add them to the digest.
    bool emit(std::ofstream& out, internal::Sha256& digest, const void* data, std::uint64_t bytes) {
      if (bytes == 0) return true;
      digest.add(data, static_cast<std::size_t>(bytes));
      return static_cast<bool>(
          out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)));
    }
  }  // namespace

  // ------------------------------------------------------------------ grid

  std::uint64_t Grid::bin_count() const noexcept {
    std::uint64_t total = 0;
    for (const std::uint32_t count : azimuth_counts) total += count;
    return total;
  }

  Grid make_grid(double azimuth_min_deg,
                 double azimuth_span_deg,
                 double elevation_min_deg,
                 double elevation_max_deg,
                 double step_deg) {
    Grid grid;
    grid.azimuth_min_deg = azimuth_min_deg;
    grid.azimuth_span_deg = azimuth_span_deg;
    grid.elevation_min_deg = elevation_min_deg;
    grid.elevation_max_deg = elevation_max_deg;
    const double height = elevation_max_deg - elevation_min_deg;
    const auto rows = static_cast<std::uint32_t>(std::max(1.0, std::round(height / step_deg)));
    const double row_height = height / rows;
    grid.azimuth_counts.reserve(rows);
    for (std::uint32_t row = 0; row < rows; ++row) {
      const double center = elevation_min_deg + (row + 0.5) * row_height;
      const double width = azimuth_span_deg * std::cos(center * kDegToRad);
      grid.azimuth_counts.push_back(
          static_cast<std::uint32_t>(std::max(1.0, std::round(width / step_deg))));
    }
    return grid;
  }

  bool aspect_of(double x, double y, double z, Aspect& aspect) noexcept {
    const double horizontal = std::hypot(x, y);
    if (!finite(x) || !finite(y) || !finite(z) || (horizontal == 0 && z == 0)) return false;
    double azimuth = std::atan2(y, x) / kDegToRad;
    if (azimuth <= -180) azimuth += 360;
    aspect = {azimuth, std::atan2(z, horizontal) / kDegToRad};
    return true;
  }

  bool locate(const Grid& grid, const Aspect& aspect, std::uint64_t& bin) noexcept {
    const std::size_t rows = grid.azimuth_counts.size();
    if (rows == 0 || !finite(aspect.azimuth_deg) || !finite(aspect.elevation_deg)) return false;
    const double elevation = aspect.elevation_deg;
    if (elevation < grid.elevation_min_deg - kEdgeDeg ||
        elevation > grid.elevation_max_deg + kEdgeDeg)
      return false;
    const double row_height =
        (grid.elevation_max_deg - grid.elevation_min_deg) / static_cast<double>(rows);
    const double row_position = std::floor((elevation - grid.elevation_min_deg) / row_height);
    const auto row =
        static_cast<std::size_t>(std::clamp(row_position, 0.0, static_cast<double>(rows - 1)));

    // Azimuth past the start of the span, in [0, 360).
    double offset = std::fmod(aspect.azimuth_deg - grid.azimuth_min_deg, 360.0);
    if (offset < 0) offset += 360;
    if (offset >= 360 - kEdgeDeg) offset = 0;
    if (!grid.wraps() && offset > grid.azimuth_span_deg + kEdgeDeg) return false;
    const std::uint32_t count = grid.azimuth_counts[row];
    const double column_position = std::floor(offset / (grid.azimuth_span_deg / count));
    const auto column = static_cast<std::uint64_t>(
        std::clamp(column_position, 0.0, static_cast<double>(count - 1)));

    std::uint64_t start = 0;
    for (std::size_t r = 0; r < row; ++r) start += grid.azimuth_counts[r];
    bin = start + column;
    return true;
  }

  Aspect bin_center(const Grid& grid, std::uint64_t bin) noexcept {
    const std::size_t rows = grid.azimuth_counts.size();
    const double row_height =
        (grid.elevation_max_deg - grid.elevation_min_deg) / static_cast<double>(rows);
    std::size_t row = 0;
    while (row + 1 < rows && bin >= grid.azimuth_counts[row]) bin -= grid.azimuth_counts[row++];
    const double width = grid.azimuth_span_deg / grid.azimuth_counts[row];
    double azimuth = grid.azimuth_min_deg + (static_cast<double>(bin) + 0.5) * width;
    azimuth = std::fmod(azimuth, 360.0);
    if (azimuth > 180) azimuth -= 360;
    if (azimuth <= -180) azimuth += 360;
    return {azimuth, grid.elevation_min_deg + (static_cast<double>(row) + 0.5) * row_height};
  }

  // ------------------------------------------------------------------ polarization

  Basis basis_of(const Aspect& aspect) noexcept {
    const double azimuth = aspect.azimuth_deg * kDegToRad;
    const double elevation = aspect.elevation_deg * kDegToRad;
    const double ca = std::cos(azimuth), sa = std::sin(azimuth);
    const double ce = std::cos(elevation), se = std::sin(elevation);
    return {{-sa, ca, 0.0}, {se * ca, se * sa, -ce}};
  }

  Scattering change_basis(const Scattering& s, const Basis& from, const Basis& to) noexcept {
    auto dot = [](const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    // m[i][j] = from_i . to_j with index 0 = h, 1 = v.
    const std::array<std::array<double, 2>, 2> m{
        {{dot(from.h, to.h), dot(from.h, to.v)}, {dot(from.v, to.h), dot(from.v, to.v)}}};
    const std::complex<double> hh = s[0], hv = s[1], vv = s[2];
    const std::array<std::array<std::complex<double>, 2>, 2> in{{{hh, hv}, {hv, vv}}};
    // out = m^T in m, symmetric because in is.
    auto element = [&](std::size_t i, std::size_t j) {
      std::complex<double> sum = 0;
      for (std::size_t a = 0; a < 2; ++a)
        for (std::size_t b = 0; b < 2; ++b) sum += m[a][i] * in[a][b] * m[b][j];
      return std::complex<float>(sum);
    };
    return {element(0, 0), element(0, 1), element(1, 1)};
  }

  // ------------------------------------------------------------------ validation

  bool validate(const Table& table, std::string& error) {
    const Metadata& metadata = table.metadata;
    if (metadata.producer_name.empty()) {
      error = "producer name is empty";
      return false;
    }
    if (!finite(metadata.frequency_hz) || metadata.frequency_hz <= 0) {
      error = "frequency_hz must be positive and finite";
      return false;
    }
    if (!finite(metadata.max_bandwidth_hz) || metadata.max_bandwidth_hz <= 0) {
      error = "max_bandwidth_hz must be positive and finite";
      return false;
    }
    if (!metadata.provenance.is(JsonValue::Kind::object)) {
      error = "provenance must be a JSON object";
      return false;
    }
    const Grid& grid = metadata.grid;
    if (!finite(grid.azimuth_min_deg) || !finite(grid.azimuth_span_deg) ||
        grid.azimuth_span_deg <= 0 || grid.azimuth_span_deg > 360) {
      error = "grid azimuth_min_deg must be finite and azimuth_span_deg in (0, 360]";
      return false;
    }
    if (!finite(grid.elevation_min_deg) || !finite(grid.elevation_max_deg) ||
        grid.elevation_min_deg < -90 || grid.elevation_max_deg > 90 ||
        grid.elevation_min_deg >= grid.elevation_max_deg) {
      error = "grid elevations must satisfy -90 <= elevation_min_deg < elevation_max_deg <= 90";
      return false;
    }
    if (grid.azimuth_counts.empty() ||
        std::ranges::any_of(grid.azimuth_counts, [](std::uint32_t n) { return n == 0; })) {
      error = "grid needs at least one row and at least one bin per row";
      return false;
    }

    const std::uint64_t bins = grid.bin_count();
    const std::uint64_t centers = table.center_count();
    if (table.bin_offsets.size() != bins + 1) {
      error = "bin_offsets has " + std::to_string(table.bin_offsets.size()) +
              " entries; the grid needs " + std::to_string(bins + 1);
      return false;
    }
    if (table.bin_offsets.front() != 0 || table.bin_offsets.back() != centers ||
        !std::ranges::is_sorted(table.bin_offsets)) {
      error = "bin_offsets must start at 0, never decrease and end at the center count";
      return false;
    }
    if (table.scattering.size() != centers || table.bounce_order.size() != centers ||
        table.alpha.size() != (metadata.has_alpha ? centers : 0)) {
      error = "center arrays have different lengths";
      return false;
    }
    for (std::uint64_t i = 0; i < centers; ++i) {
      const std::array<float, 3>& p = table.positions[i];
      const Scattering& s = table.scattering[i];
      bool ok = finite(p[0]) && finite(p[1]) && finite(p[2]);
      for (const std::complex<float>& value : s)
        ok = ok && finite(value.real()) && finite(value.imag());
      if (metadata.has_alpha) ok = ok && finite(table.alpha[i]);
      if (!ok) {
        error = "center " + std::to_string(i) + " has a non-finite value";
        return false;
      }
    }
    return true;
  }

  // ------------------------------------------------------------------ writing

  bool write_table(const std::filesystem::path& path, const Table& table, std::string& error) {
    std::string reason;
    if (!validate(table, reason)) return fail(path, reason, error);

    const std::string metadata = internal::write_json(metadata_json(table.metadata));
    const std::uint64_t bins = table.metadata.grid.bin_count();
    const std::uint64_t centers = table.center_count();
    Layout layout;
    if (!layout_of(metadata.size(), bins, centers, table.metadata.has_alpha, layout))
      return fail(path, "table is too large to address", error);

    std::filesystem::path partial = path;
    partial += ".partial";
    {
      std::ofstream out(partial, std::ios::binary | std::ios::trunc);
      if (!out) return fail(path, "cannot create " + partial.string(), error);

      std::array<std::uint8_t, kHeaderBytes> header{};
      // Reserve the header; it is rewritten once the digest is known.
      out.write(reinterpret_cast<const char*>(header.data()), kHeaderBytes);

      internal::Sha256 digest;
      std::uint64_t at = kHeaderBytes;
      const std::array<char, 8> zeros{};
      bool ok = static_cast<bool>(out);
      auto section = [&](const Section& place, const void* data) {
        if (!ok) return;
        ok = emit(out, digest, zeros.data(), place.offset - at) &&
             emit(out, digest, data, place.bytes);
        at = place.offset + place.bytes;
      };
      section(layout.metadata, metadata.data());
      section(layout.bin_offsets, table.bin_offsets.data());
      section(layout.positions, table.positions.data());
      section(layout.scattering, table.scattering.data());
      if (table.metadata.has_alpha) section(layout.alpha, table.alpha.data());
      section(layout.bounce, table.bounce_order.data());

      std::memcpy(header.data(), kMagic.data(), kMagic.size());
      put<std::uint32_t>(header, kMajorAt, kMajorVersion);
      put<std::uint32_t>(header, kMinorAt, kMinorVersion);
      put<std::uint64_t>(header, kMetadataOffsetAt, layout.metadata.offset);
      put<std::uint64_t>(header, kMetadataSizeAt, layout.metadata.bytes);
      put<std::uint64_t>(header, kBinCountAt, bins);
      put<std::uint64_t>(header, kCenterCountAt, centers);
      put<std::uint64_t>(header, kBinOffsetsAt, layout.bin_offsets.offset);
      put<std::uint64_t>(header, kPositionsAt, layout.positions.offset);
      put<std::uint64_t>(header, kScatteringAt, layout.scattering.offset);
      put<std::uint64_t>(header, kAlphaAt, table.metadata.has_alpha ? layout.alpha.offset : 0);
      put<std::uint64_t>(header, kBounceAt, layout.bounce.offset);
      put<std::uint64_t>(header, kFileSizeAt, layout.file_size);
      std::array<std::uint8_t, 32> hash{};
      digest.digest(hash);
      std::memcpy(header.data() + kDigestAt, hash.data(), hash.size());
      if (ok) {
        out.seekp(0);
        out.write(reinterpret_cast<const char*>(header.data()), kHeaderBytes);
        out.flush();
        ok = static_cast<bool>(out);
      }
      if (!ok) {
        out.close();
        std::error_code ignored;
        std::filesystem::remove(partial, ignored);
        return fail(path, "write failed", error);
      }
    }
    std::error_code status;
    std::filesystem::rename(partial, path, status);
    if (status) {
      std::error_code ignored;
      std::filesystem::remove(partial, ignored);
      return fail(path, "cannot replace the file: " + status.message(), error);
    }
    return true;
  }

  // ------------------------------------------------------------------ reading

  bool read_table(const std::filesystem::path& path, Table& table, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(path, "cannot open the file", error);
    std::array<std::uint8_t, kHeaderBytes> header{};
    if (!in.read(reinterpret_cast<char*>(header.data()), kHeaderBytes))
      return fail(path, "file is shorter than the 128-byte header", error);
    if (std::memcmp(header.data(), kMagic.data(), kMagic.size()) != 0)
      return fail(path, "not a scatterer table (bad magic number)", error);
    const auto major = get<std::uint32_t>(header, kMajorAt);
    if (major != kMajorVersion)
      return fail(path,
                  "format major version " + std::to_string(major) +
                      " is not supported (this "
                      "reader supports " +
                      std::to_string(kMajorVersion) + ")",
                  error);

    const auto bins = get<std::uint64_t>(header, kBinCountAt);
    const auto centers = get<std::uint64_t>(header, kCenterCountAt);
    const auto alpha_offset = get<std::uint64_t>(header, kAlphaAt);
    Layout layout;
    if (!layout_of(get<std::uint64_t>(header, kMetadataSizeAt),
                   bins,
                   centers,
                   alpha_offset != 0,
                   layout))
      return fail(path, "header counts are too large to address", error);
    if (get<std::uint64_t>(header, kMetadataOffsetAt) != layout.metadata.offset ||
        get<std::uint64_t>(header, kBinOffsetsAt) != layout.bin_offsets.offset ||
        get<std::uint64_t>(header, kPositionsAt) != layout.positions.offset ||
        get<std::uint64_t>(header, kScatteringAt) != layout.scattering.offset ||
        alpha_offset != layout.alpha.offset ||
        get<std::uint64_t>(header, kBounceAt) != layout.bounce.offset ||
        get<std::uint64_t>(header, kFileSizeAt) != layout.file_size)
      return fail(path, "section offsets do not follow the canonical layout", error);

    std::error_code size_status;
    const std::uintmax_t actual_size = std::filesystem::file_size(path, size_status);
    if (size_status || actual_size != layout.file_size)
      return fail(path,
                  "file size " + std::to_string(actual_size) + " does not match the header's " +
                      std::to_string(layout.file_size),
                  error);

    std::string metadata(layout.metadata.bytes, '\0');
    table.bin_offsets.assign(bins + 1, 0);
    table.positions.assign(centers, {});
    table.scattering.assign(centers, {});
    table.alpha.assign(alpha_offset != 0 ? centers : 0, 0.0F);
    table.bounce_order.assign(centers, 0);

    SectionReader reader(in, kHeaderBytes);
    std::string reason;
    if (!reader.read(layout.metadata, metadata.data(), reason) ||
        !reader.read(layout.bin_offsets, table.bin_offsets.data(), reason) ||
        !reader.read(layout.positions, table.positions.data(), reason) ||
        !reader.read(layout.scattering, table.scattering.data(), reason) ||
        (alpha_offset != 0 && !reader.read(layout.alpha, table.alpha.data(), reason)) ||
        !reader.read(layout.bounce, table.bounce_order.data(), reason))
      return fail(path, reason, error);
    if (!reader.at_end()) return fail(path, "file has bytes after the last section", error);

    std::array<std::uint8_t, 32> hash{};
    reader.digest(hash);
    if (std::memcmp(hash.data(), header.data() + kDigestAt, hash.size()) != 0)
      return fail(path, "payload SHA-256 does not match the header (file is corrupt)", error);

    JsonValue root;
    if (!internal::parse_json(metadata, root, reason, kMaxJsonDepth))
      return fail(path, "metadata is not valid JSON: " + reason, error);
    if (!parse_metadata(root, table.metadata, reason)) return fail(path, reason, error);
    if (table.metadata.has_alpha != (alpha_offset != 0))
      return fail(path, "metadata \"alpha\" disagrees with the header's alpha section", error);
    if (table.metadata.grid.bin_count() != bins)
      return fail(path,
                  "grid has " + std::to_string(table.metadata.grid.bin_count()) +
                      " bins; the header has " + std::to_string(bins),
                  error);
    if (!validate(table, reason)) return fail(path, reason, error);
    return true;
  }
}  // namespace curf::scatterer_table
