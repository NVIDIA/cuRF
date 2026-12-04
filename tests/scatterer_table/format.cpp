// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Scattering-center table files: grid construction and lookup (row edges, poles, azimuth wrap,
// partial coverage), aspects and look-direction bases, scattering-matrix basis changes, exact
// round trips, and refusal of malformed files with messages that name the file.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf_internal/sha256.hpp>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <string>
#include <vector>

#include "scatterer_table/scatterer_table.hpp"

namespace {
  namespace st = curf::scatterer_table;
  namespace fs = std::filesystem;

  void check(bool condition, const std::string& message) {
    if (!condition) {
      std::fprintf(stderr, "FAIL: %s\n", message.c_str());
      std::exit(1);
    }
  }

  bool near(double a, double b, double tolerance = 1e-9) { return std::fabs(a - b) <= tolerance; }

  bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
  }

  std::uint64_t locate_or_fail(const st::Grid& grid, double azimuth, double elevation) {
    std::uint64_t bin = 0;
    check(st::locate(grid, {azimuth, elevation}, bin),
          "aspect (" + std::to_string(azimuth) + ", " + std::to_string(elevation) +
              ") is inside the grid");
    return bin;
  }

  bool outside(const st::Grid& grid, double azimuth, double elevation) {
    std::uint64_t bin = 0;
    return !st::locate(grid, {azimuth, elevation}, bin);
  }

  void grid_construction() {
    const st::Grid sphere = st::make_grid(0, 360, -90, 90, 10);
    check(sphere.azimuth_counts.size() == 18, "a 10-degree sphere has 18 rows");
    check(sphere.azimuth_counts[8] == 36 && sphere.azimuth_counts[9] == 36,
          "rows next to the equator hold about 360 cos(5 deg) / 10 = 36 bins");
    check(sphere.azimuth_counts[0] == 3 && sphere.azimuth_counts[17] == 3,
          "polar rows hold about 360 cos(85 deg) / 10 = 3 bins");
    std::uint64_t total = 0;
    for (const std::uint32_t count : sphere.azimuth_counts) total += count;
    check(sphere.bin_count() == total, "bin_count sums the rows");

    // A tiny span still gets one bin per row.
    const st::Grid sliver = st::make_grid(10, 0.5, 80, 90, 5);
    for (const std::uint32_t count : sliver.azimuth_counts)
      check(count == 1, "at least one bin per row");
  }

  void grid_lookup() {
    const st::Grid sphere = st::make_grid(0, 360, -90, 90, 10);

    // Every bin centre locates its own bin.
    for (std::uint64_t bin = 0; bin < sphere.bin_count(); ++bin) {
      const st::Aspect center = st::bin_center(sphere, bin);
      check(locate_or_fail(sphere, center.azimuth_deg, center.elevation_deg) == bin,
            "bin " + std::to_string(bin) + " centre maps back to it");
    }

    // Poles are inside and belong to the first and last rows.
    check(locate_or_fail(sphere, 0, -90) < sphere.azimuth_counts[0], "south pole is row 0");
    check(locate_or_fail(sphere, 123, 90) >= sphere.bin_count() - sphere.azimuth_counts[17],
          "north pole is the last row");
    check(outside(sphere, 0, 90.001), "elevation past 90 is outside");

    // Row edge: elevation 0 is the lower edge of row 9, so it belongs to row 9.
    const std::uint64_t row9_start = [&] {
      std::uint64_t start = 0;
      for (int r = 0; r < 9; ++r) start += sphere.azimuth_counts[r];
      return start;
    }();
    check(locate_or_fail(sphere, 5, 0) == row9_start,
          "an elevation on a row edge takes the upper row");
    check(locate_or_fail(sphere, 5, -1e-6) == row9_start - sphere.azimuth_counts[8],
          "just below the edge is the lower row");

    // Azimuth wrap: 360 - epsilon, -epsilon and 0 behave as one circle.
    const std::uint64_t last = row9_start + sphere.azimuth_counts[9] - 1;
    check(locate_or_fail(sphere, -1e-6, 5) == last, "azimuth just below 0 is the last bin");
    check(locate_or_fail(sphere, 359.999999, 5) == last, "azimuth just below 360 is the last bin");
    check(locate_or_fail(sphere, 0, 5) == row9_start, "azimuth 0 is the first bin");
    check(locate_or_fail(sphere, -1e-12, 5) == row9_start,
          "azimuth within the edge tolerance of 0 is the first bin");
    check(locate_or_fail(sphere, 180, 5) == locate_or_fail(sphere, -180, 5),
          "azimuth 180 and -180 are the same bin");

    // Partial coverage: azimuth [-30, 30], elevation [0, 20].
    const st::Grid wedge = st::make_grid(-30, 60, 0, 20, 5);
    check(!wedge.wraps(), "a 60-degree span does not wrap");
    locate_or_fail(wedge, -30, 0);
    locate_or_fail(wedge, 30, 20);
    locate_or_fail(wedge, 0, 10);
    check(outside(wedge, 30.01, 10), "azimuth past the span is outside");
    check(outside(wedge, -30.01, 10), "azimuth before the span is outside");
    check(outside(wedge, 180, 10), "the back of the target is outside");
    check(outside(wedge, 0, -0.01), "elevation below the grid is outside");
    check(outside(wedge, 0, 20.01), "elevation above the grid is outside");
    check(locate_or_fail(wedge, 30, 10) == locate_or_fail(wedge, 29.99, 10),
          "the far azimuth edge belongs to the last bin");

    // A span that crosses 180 degrees.
    const st::Grid rear = st::make_grid(170, 20, -5, 5, 5);
    locate_or_fail(rear, 175, 0);
    locate_or_fail(rear, -175, 0);
    check(outside(rear, 0, 0), "the front is outside a rear-only grid");

    check(outside(sphere, NAN, 0) && outside(sphere, 0, INFINITY),
          "non-finite aspects are outside");
  }

  void aspects_and_bases() {
    st::Aspect aspect{};
    check(st::aspect_of(1, 0, 0, aspect) && near(aspect.azimuth_deg, 0) &&
              near(aspect.elevation_deg, 0),
          "+x is nose-on");
    check(st::aspect_of(0, 2, 0, aspect) && near(aspect.azimuth_deg, 90), "+y is azimuth 90");
    check(st::aspect_of(0, 0, 3, aspect) && near(aspect.elevation_deg, 90), "+z is elevation 90");
    check(st::aspect_of(-1, -0.0, 0, aspect) && near(aspect.azimuth_deg, 180),
          "-x is azimuth 180, never -180");
    check(st::aspect_of(1, 1, std::numbers::sqrt2, aspect) && near(aspect.azimuth_deg, 45) &&
              near(aspect.elevation_deg, 45),
          "a diagonal direction");
    check(!st::aspect_of(0, 0, 0, aspect), "the zero vector has no aspect");
    check(!st::aspect_of(NAN, 0, 0, aspect), "a non-finite vector has no aspect");

    auto dot = [](const st::Vec3& a, const st::Vec3& b) {
      return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    for (const double azimuth : {-170.0, -45.0, 0.0, 30.0, 135.0, 180.0})
      for (const double elevation : {-90.0, -60.0, 0.0, 15.0, 89.0, 90.0}) {
        const st::Basis basis = st::basis_of({azimuth, elevation});
        const double a = azimuth * std::numbers::pi / 180, e = elevation * std::numbers::pi / 180;
        const st::Vec3 look{std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)};
        check(near(dot(basis.h, basis.h), 1) && near(dot(basis.v, basis.v), 1) &&
                  near(dot(basis.h, basis.v), 0) && near(dot(basis.h, look), 0) &&
                  near(dot(basis.v, look), 0),
              "h and v are orthonormal and transverse at (" + std::to_string(azimuth) + ", " +
                  std::to_string(elevation) + ")");
      }
    const st::Basis level = st::basis_of({0, 0});
    check(near(level.h[1], 1) && near(level.v[2], -1), "nose-on: h is +y and v is theta-hat (-z)");
  }

  void basis_changes() {
    using C = std::complex<float>;
    const st::Basis from = st::basis_of({20, 10});
    const st::Scattering s{C(1, 2), C(-0.5F, 0.25F), C(3, -1)};
    auto same = [](const st::Scattering& a, const st::Scattering& b) {
      for (int i = 0; i < 3; ++i)
        if (std::abs(a[i] - b[i]) > 1e-6F) return false;
      return true;
    };

    check(same(st::change_basis(s, from, from), s), "the same basis leaves S unchanged");
    check(same(st::change_basis(s, from, {from.v, from.h}), {s[2], s[1], s[0]}),
          "swapping h and v swaps S_hh and S_vv");
    const st::Vec3 minus_v{-from.v[0], -from.v[1], -from.v[2]};
    check(same(st::change_basis(s, from, {from.h, minus_v}), {s[0], -s[1], s[2]}),
          "reversing v negates S_hv only");

    // A dihedral diag(1, -1) seen in a basis rotated by 45 degrees is purely cross-polar.
    const double r = std::sqrt(0.5);
    const st::Basis rotated{
        {r * (from.h[0] + from.v[0]), r * (from.h[1] + from.v[1]), r * (from.h[2] + from.v[2])},
        {r * (from.v[0] - from.h[0]), r * (from.v[1] - from.h[1]), r * (from.v[2] - from.h[2])}};
    check(same(st::change_basis({C(1), C(0), C(-1)}, from, rotated), {C(0), C(-1), C(0)}),
          "a 45-degree rotation turns diag(1, -1) into a pure S_hv");
    // Changing back recovers S.
    check(same(st::change_basis(st::change_basis(s, from, rotated), rotated, from), s),
          "a basis change and its inverse round-trip");
  }

  // A table on a partial grid with empty bins, nested provenance and, optionally, alpha.
  st::Table sample(bool with_alpha) {
    st::Table table;
    st::Metadata& m = table.metadata;
    m.producer_name = "format-test";
    m.producer_version = "1";
    m.frequency_hz = 9.6e9;
    m.max_bandwidth_hz = 5e7;
    m.grid = st::make_grid(-30, 60, 0, 20, 5);
    m.has_alpha = with_alpha;
    m.provenance.add("obj_sha256", curf::internal::JsonValue::of_string("ab12"));
    curf::internal::JsonValue nested = curf::internal::JsonValue::object();
    nested.add("max_bounces", curf::internal::JsonValue::of_u64(5));
    m.provenance.add("baker", std::move(nested));

    const std::uint64_t bins = m.grid.bin_count();
    table.bin_offsets.push_back(0);
    for (std::uint64_t bin = 0; bin < bins; ++bin) {
      const std::uint64_t count = bin % 3 == 1 ? 0 : (bin % 5) + 1;  // some bins are empty
      for (std::uint64_t i = 0; i < count; ++i) {
        const auto n = static_cast<float>(table.positions.size());
        table.positions.push_back({n * 0.25F, -n, 1.0F / (n + 1)});
        table.scattering.push_back({std::complex<float>(n, 1),
                                    std::complex<float>(0, -n),
                                    std::complex<float>(1.0F / (n + 3), n)});
        table.bounce_order.push_back(static_cast<std::uint8_t>(1 + table.positions.size() % 4));
        if (with_alpha)
          table.alpha.push_back(0.5F * static_cast<float>(table.positions.size() % 3));
      }
      table.bin_offsets.push_back(table.positions.size());
    }
    return table;
  }

  template <class T>
  bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
  }

  void round_trip(const fs::path& directory, bool with_alpha) {
    const fs::path path = directory / (with_alpha ? "alpha.curfsct" : "plain.curfsct");
    const st::Table written = sample(with_alpha);
    std::string error;
    check(st::write_table(path, written, error), "write: " + error);
    check(!fs::exists(fs::path(path.string() + ".partial")), "no partial file is left behind");

    st::Table read;
    check(st::read_table(path, read, error), "read: " + error);
    const st::Metadata& a = written.metadata;
    const st::Metadata& b = read.metadata;
    check(a.producer_name == b.producer_name && a.producer_version == b.producer_version,
          "producer round-trips");
    check(a.frequency_hz == b.frequency_hz && a.max_bandwidth_hz == b.max_bandwidth_hz,
          "frequency and bandwidth round-trip exactly");
    check(a.grid.azimuth_min_deg == b.grid.azimuth_min_deg &&
              a.grid.azimuth_span_deg == b.grid.azimuth_span_deg &&
              a.grid.elevation_min_deg == b.grid.elevation_min_deg &&
              a.grid.elevation_max_deg == b.grid.elevation_max_deg &&
              a.grid.azimuth_counts == b.grid.azimuth_counts,
          "grid round-trips exactly");
    check(a.has_alpha == b.has_alpha, "alpha flag round-trips");
    check(curf::internal::write_json(a.provenance) == curf::internal::write_json(b.provenance),
          "provenance round-trips");
    check(written.bin_offsets == read.bin_offsets, "bin offsets round-trip");
    check(same_bytes(written.positions, read.positions), "positions round-trip bit for bit");
    check(same_bytes(written.scattering, read.scattering), "S round-trips bit for bit");
    check(same_bytes(written.alpha, read.alpha), "alpha round-trips bit for bit");
    check(written.bounce_order == read.bounce_order, "bounce orders round-trip");
  }

  std::vector<char> load(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  }

  void save(const fs::path& path, const std::vector<char>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }

  // Recompute the header digest after an edit, so a check other than the hash must refuse it.
  void resign(std::vector<char>& bytes) {
    curf::internal::Sha256 digest;
    digest.add(bytes.data() + st::kHeaderBytes, bytes.size() - st::kHeaderBytes);
    std::array<std::uint8_t, 32> hash{};
    digest.digest(hash);
    std::memcpy(bytes.data() + 96, hash.data(), hash.size());
  }

  template <class T>
  T field(const std::vector<char>& bytes, std::size_t at) {
    T value{};
    std::memcpy(&value, bytes.data() + at, sizeof(T));
    return value;
  }

  template <class T>
  void set_field(std::vector<char>& bytes, std::size_t at, T value) {
    std::memcpy(bytes.data() + at, &value, sizeof(T));
  }

  // Edit a copy of a good file and expect read_table to refuse it with `expected`.
  template <class Edit>
  void refused(const fs::path& good,
               const std::string& name,
               const std::string& expected,
               Edit edit) {
    std::vector<char> bytes = load(good);
    edit(bytes);
    const fs::path path = good.parent_path() / (name + ".curfsct");
    save(path, bytes);
    st::Table table;
    std::string error;
    check(!st::read_table(path, table, error), name + ": the reader refuses it");
    check(contains(error, expected),
          name + ": message \"" + error + "\" mentions \"" + expected + "\"");
    check(contains(error, path.string()), name + ": message names the file");
  }

  void malformed_files(const fs::path& directory) {
    const fs::path good = directory / "good.curfsct";
    std::string error;
    check(st::write_table(good, sample(true), error), "write: " + error);
    const std::vector<char> original = load(good);
    const auto metadata_size = field<std::uint64_t>(original, 24);
    const auto offsets_at = field<std::uint64_t>(original, 48);
    const auto bounce_at = field<std::uint64_t>(original, 80);

    refused(good, "bad-magic", "bad magic", [](std::vector<char>& b) { b[0] = 'X'; });
    refused(good, "major-2", "major version 2", [](std::vector<char>& b) {
      set_field<std::uint32_t>(b, 8, 2);
    });
    refused(good, "corrupt-payload", "SHA-256", [&](std::vector<char>& b) { b[bounce_at] ^= 1; });
    refused(good, "truncated", "file size", [](std::vector<char>& b) { b.pop_back(); });
    refused(good, "trailing-bytes", "file size", [](std::vector<char>& b) { b.push_back(0); });
    refused(good, "short-header", "shorter than the 128-byte header", [](std::vector<char>& b) {
      b.resize(40);
    });
    refused(good, "moved-section", "canonical layout", [&](std::vector<char>& b) {
      set_field<std::uint64_t>(b, 56, field<std::uint64_t>(b, 56) + 8);
    });
    refused(good, "huge-count", "too large", [](std::vector<char>& b) {
      set_field<std::uint64_t>(b, 40, std::uint64_t{1} << 62);
    });
    refused(good, "alpha-dropped", "canonical layout", [](std::vector<char>& b) {
      set_field<std::uint64_t>(b, 72, 0);
    });
    refused(good, "decreasing-offsets", "bin_offsets", [&](std::vector<char>& b) {
      set_field<std::uint64_t>(b, offsets_at + 8, std::uint64_t{1000});
      resign(b);
    });
    refused(good, "wrong-format", "only \"curf.scatterer_table\"", [](std::vector<char>& b) {
      const std::string from = "curf.scatterer_table", to = "curf.scatterer_tablf";
      auto at = std::search(b.begin(), b.end(), from.begin(), from.end());
      check(at != b.end(), "format string present in metadata");
      std::copy(to.begin(), to.end(), at);
      resign(b);
    });
    refused(good, "bad-json", "not valid JSON", [](std::vector<char>& b) {
      b[st::kHeaderBytes] = '[';
      resign(b);
    });
    if (metadata_size % 8 != 0)
      refused(good, "dirty-padding", "padding", [&](std::vector<char>& b) {
        b[st::kHeaderBytes + metadata_size] = 1;
        resign(b);
      });

    // The writer validates before creating anything.
    st::Table bad = sample(false);
    bad.metadata.frequency_hz = 0;
    const fs::path refused_path = directory / "never-written.curfsct";
    check(!st::write_table(refused_path, bad, error) && contains(error, "frequency_hz") &&
              contains(error, refused_path.string()),
          "the writer refuses a zero frequency and names the file");
    check(!fs::exists(refused_path), "a refused table creates no file");

    bad = sample(false);
    bad.bin_offsets.pop_back();
    check(!st::write_table(refused_path, bad, error) && contains(error, "bin_offsets"),
          "the writer refuses offsets that do not match the grid");
    bad = sample(false);
    bad.metadata.grid.azimuth_counts[0] = 0;
    check(!st::write_table(refused_path, bad, error) && contains(error, "at least one bin"),
          "the writer refuses an empty row");
    bad = sample(true);
    bad.alpha.pop_back();
    check(!st::write_table(refused_path, bad, error) && contains(error, "different lengths"),
          "the writer refuses mismatched arrays");
    bad = sample(false);
    bad.positions[0][1] = NAN;
    check(!st::write_table(refused_path, bad, error) && contains(error, "non-finite"),
          "the writer refuses non-finite centers");
    check(!st::read_table(directory / "missing.curfsct", bad, error) &&
              contains(error, "cannot open"),
          "a missing file is refused");
  }
}  // namespace

int main(int argc, char** argv) {
  check(argc == 2, "usage: format <scratch directory>");
  const fs::path directory = argv[1];
  fs::remove_all(directory);
  fs::create_directories(directory);

  grid_construction();
  grid_lookup();
  aspects_and_bases();
  basis_changes();
  round_trip(directory, false);
  round_trip(directory, true);
  malformed_files(directory);
  std::printf("scatterer_table.format: ok\n");
  return 0;
}
