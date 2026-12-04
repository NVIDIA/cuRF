// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scattering-center tables: a mesh target's scattering centers for a grid of
 * monostatic look directions, read and written as one little-endian file.
 *
 * A producer (curf-bake-scatterers, or an importer for another tool's data) writes a
 * Table; the simulator reads it, finds the bin for a look direction and turns that
 * bin's centers into point carriers. The format does not depend on the producer.
 *
 * File layout, all little-endian:
 *
 *   offset  size  field
 *   0       8     magic "CURFSCT\0"
 *   8       4     u32 major version (readers refuse another major version)
 *   12      4     u32 minor version (additions readers may ignore)
 *   16      8     u64 metadata offset      24  8  u64 metadata size (UTF-8 JSON)
 *   32      8     u64 bin count            40  8  u64 center count
 *   48      8     u64 bin offsets offset   (u64[bin count + 1])
 *   56      8     u64 positions offset     (f32[center count][3], body frame, m)
 *   64      8     u64 scattering offset    (c64[center count][3]: S_hh, S_hv, S_vv)
 *   72      8     u64 alpha offset         (f32[center count]; 0 when absent)
 *   80      8     u64 bounce offset        (u8[center count])
 *   88      8     u64 file size
 *   96      32    SHA-256 of bytes [128, file size)
 *
 * The sections follow the header in the order listed (alpha only when present). Each
 * starts at the first 8-byte boundary after the previous one ends, padding bytes are
 * zero, and the file ends where the bounce section ends. Readers refuse any other
 * layout, so a file can be read and hashed in one pass. Centers of bin b are rows
 * [offsets[b], offsets[b + 1]).
 *
 * Metadata keys: "format" ("curf.scatterer_table"), "producer" {"name", "version"},
 * "frequency_hz", "max_bandwidth_hz", "polarization" ("monostatic_symmetric"),
 * "basis" ("phi_theta"), "grid" {"type": "azel_rows", "azimuth_min_deg",
 * "azimuth_span_deg", "elevation_min_deg", "elevation_max_deg", "azimuth_counts"},
 * "alpha" ("none" or "power_law") and "provenance" (any object). Readers ignore
 * other keys.
 *
 * Conventions:
 * - Body frame: the frame a `meshes` OBJ is authored in. A look direction is the unit
 *   vector from the body origin toward the radar. Azimuth is measured from body +x
 *   toward +y; elevation up from the body x-y plane. Metadata angles are in degrees.
 * - S is the monostatic scattering matrix in sqrt(m^2), BSA convention, expressed in
 *   the bin's look-direction basis: h = phi-hat = (-sin az, cos az, 0) and
 *   v = theta-hat = (sin el cos az, sin el sin az, -cos el), evaluated at the bin
 *   centre. Monostatic reciprocity gives S_vh = S_hv.
 * - Grid "azel_rows": rows of equal elevation height between elevation_min_deg and
 *   elevation_max_deg; row r holds azimuth_counts[r] bins of equal width across the
 *   azimuth span. Bins are numbered row by row from the lowest elevation, and within a
 *   row from azimuth_min_deg. A 360-degree span wraps.
 */
#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <curf_internal/json.hpp>
#include <filesystem>
#include <string>
#include <vector>

namespace curf::scatterer_table {
  inline constexpr std::array<char, 8> kMagic{'C', 'U', 'R', 'F', 'S', 'C', 'T', '\0'};
  inline constexpr std::uint32_t kMajorVersion = 1;
  inline constexpr std::uint32_t kMinorVersion = 0;
  inline constexpr std::size_t kHeaderBytes = 128;

  /** The "azel_rows" grid. Angles in degrees. */
  struct Grid {
    double azimuth_min_deg = 0;
    double azimuth_span_deg = 360;  ///< (0, 360]; 360 wraps
    double elevation_min_deg = -90;
    double elevation_max_deg = 90;              ///< > elevation_min_deg, both within [-90, 90]
    std::vector<std::uint32_t> azimuth_counts;  ///< one per row, each >= 1

    std::uint64_t bin_count() const noexcept;
    bool wraps() const noexcept { return azimuth_span_deg >= 360; }
  };

  /**
   * A grid whose rows are about `step_deg` high and whose bins are about `step_deg`
   * wide at each row's centre elevation (at least one per row), so bins have roughly
   * equal solid angle. The span and elevation limits must already be valid.
   */
  Grid make_grid(double azimuth_min_deg,
                 double azimuth_span_deg,
                 double elevation_min_deg,
                 double elevation_max_deg,
                 double step_deg);

  /** Azimuth and elevation of a direction, in degrees. */
  struct Aspect {
    double azimuth_deg;
    double elevation_deg;
  };

  /**
   * Aspect of the body-frame vector (x, y, z) toward the radar. Azimuth is in
   * (-180, 180]. False for a zero or non-finite vector.
   */
  bool aspect_of(double x, double y, double z, Aspect& aspect) noexcept;

  /**
   * The bin containing `aspect`. False when the aspect lies outside the grid's
   * coverage. Elevation limits are inclusive; on a shared edge the higher row or later
   * azimuth bin wins, except at the top and far edges, which belong to the last row or
   * bin.
   */
  bool locate(const Grid& grid, const Aspect& aspect, std::uint64_t& bin) noexcept;

  /** Centre of `bin`, which must be below grid.bin_count(). */
  Aspect bin_center(const Grid& grid, std::uint64_t bin) noexcept;

  using Vec3 = std::array<double, 3>;

  /** The look-direction basis of an aspect: h = phi-hat, v = theta-hat (see the file comment). */
  struct Basis {
    Vec3 h, v;
  };
  Basis basis_of(const Aspect& aspect) noexcept;

  /** Monostatic symmetric scattering matrix: S_hh, S_hv (= S_vh), S_vv. */
  using Scattering = std::array<std::complex<float>, 3>;

  /**
   * S re-expressed in another basis spanning the same transverse plane:
   * S' = M^T S M with M_ij = from_i . to_j. Both bases must be orthonormal and
   * perpendicular to the same look direction; a handedness flip changes signs only.
   */
  Scattering change_basis(const Scattering& s, const Basis& from, const Basis& to) noexcept;

  /** Table-wide description, stored as the JSON metadata block. */
  struct Metadata {
    std::string producer_name;     ///< e.g. "curf-bake-scatterers"
    std::string producer_version;  ///< free text
    /** Producer-specific record (source hashes, baker parameters); any JSON object. */
    internal::JsonValue provenance = internal::JsonValue::object();
    double frequency_hz = 0;      ///< centre frequency of the data, > 0
    double max_bandwidth_hz = 0;  ///< widest radar bandwidth the data supports, > 0
    Grid grid;
    /** True when each center carries a power-law exponent alpha, S(f) = S (f / frequency_hz)^alpha.
     */
    bool has_alpha = false;
  };

  /** One table in memory, structure of arrays over all centers. */
  struct Table {
    Metadata metadata;
    std::vector<std::uint64_t> bin_offsets;       ///< bin count + 1 entries, from 0
    std::vector<std::array<float, 3>> positions;  ///< body frame, m
    std::vector<Scattering> scattering;           ///< bin basis, sqrt(m^2)
    std::vector<float> alpha;                     ///< empty unless metadata.has_alpha
    std::vector<std::uint8_t> bounce_order;       ///< 0 when unknown

    std::uint64_t center_count() const noexcept { return positions.size(); }
  };

  /** Check a table's metadata and arrays for consistency. False with a reason in `error`. */
  bool validate(const Table& table, std::string& error);

  /**
   * Validate and write `table` to `path`, replacing it atomically (a temporary file
   * next to it is renamed into place). False with a reason naming the file in `error`.
   */
  bool write_table(const std::filesystem::path& path, const Table& table, std::string& error);

  /**
   * Read and check a table. Refuses a bad magic number, another major version, a
   * truncated file, sections that are misaligned, overlap or leave the file, a payload
   * hash mismatch, malformed metadata and inconsistent arrays. False with a reason
   * naming the file in `error`; `table` is unspecified then.
   */
  bool read_table(const std::filesystem::path& path, Table& table, std::string& error);
}  // namespace curf::scatterer_table
