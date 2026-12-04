// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The baker on the GPU against closed forms, summing each bin's centers coherently at the bin
// centre as synthesis would:
// - plate: a 0.3 m PEC square facing +x, PO only, over +/-10 deg azimuth and +/-1 deg
//   elevation; sigma = 4 pi (A cos theta)^2 / lambda^2 sinc^2(k a u_y) sinc^2(k a u_z), within
//   0.5 dB where it is within 20 dB of the peak; S_hh = S_vv and S_hv = 0;
// - trihedral: a 0.3 m square PEC trihedral at boresight; the order-3 centers give
//   12 pi a^4 / lambda^2 within 0.5 dB with S_hh = S_vv;
// - the baked table writes, reads back and records its baker provenance;
// - plate continuity: the complex field of the plate's table along the diagonal azimuth =
//   elevation from 0 to 4 deg, through bin centres, bin corners and the first null, with the bin
//   chosen as the runtime chooses it, against the analytic PO field; the absolute error
//   relative to the peak, the phase error where the field is at least 10 % of the peak, and the
//   jump where the bin changes; for a 50 MHz table at the bake frequency, and for a 2 GHz table
//   (bandwidth-limited voxels) at the centre and both edges of its band, there with the
//   amplitudes scaled by f / f_bake (no alpha is baked; the unscaled error is reported).
#include "bake.hpp"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numbers>
#include <string>
#include <vector>

#include "mesh/procedural.hpp"

namespace {
  namespace bk = curf::bake;
  namespace cs = curf::complex_scene;
  namespace st = curf::scatterer_table;
  using C = std::complex<double>;

  constexpr double kFrequencyHz = 10e9;
  constexpr double kSpeedOfLight = 299792458.0;
  constexpr double kFarFieldM = 1e4;
  constexpr double kToleranceDb = 0.5;
  constexpr double kDegToRad = std::numbers::pi / 180;
  const double kWaveNumber = 2 * std::numbers::pi * kFrequencyHz / kSpeedOfLight;
  const double kWavelength = kSpeedOfLight / kFrequencyHz;

  int failures = 0;

  void check(bool condition, const std::string& message) {
    if (!condition) {
      std::fprintf(stderr, "FAIL: %s\n", message.c_str());
      ++failures;
    }
  }

  double db(double ratio) { return 10 * std::log10(ratio); }

  cs::Vec3 look(const st::Aspect& aspect) {
    const double a = aspect.azimuth_deg * kDegToRad, e = aspect.elevation_deg * kDegToRad;
    return {std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)};
  }

  // Coherent return of a bin's centers at the bin-centre radar, kFarFieldM from `center_m` (the
  // mesh centre, where the baker puts its radar's origin), component 0 (S_hh) or 2 (S_vv),
  // keeping only centers of `order` when it is positive.
  C bin_return(const st::Table& table,
               std::uint64_t bin,
               int component,
               int order = 0,
               const cs::Vec3& center_m = {0.0, 0.0, 0.0}) {
    const cs::Vec3 radar =
        cs::sum(center_m, cs::scaled(look(st::bin_center(table.metadata.grid, bin)), kFarFieldM));
    C sum = 0;
    for (std::uint64_t i = table.bin_offsets[bin]; i < table.bin_offsets[bin + 1]; ++i) {
      if (order > 0 && table.bounce_order[i] != order) continue;
      const cs::Vec3 p{table.positions[i][0], table.positions[i][1], table.positions[i][2]};
      const double range = cs::norm(cs::difference(radar, p));
      sum += C(table.scattering[i][component]) *
             std::polar(1.0, -2 * kWaveNumber * (range - kFarFieldM));
    }
    return sum;
  }

  double sinc(double x) { return x == 0 ? 1.0 : std::sin(x) / x; }

  // A plate of side a in the plane x = 0, normal +x: make_plate's z = 0 plate turned about y.
  cs::TriangleMesh plate_facing_x(double side_m) {
    cs::TriangleMesh mesh = cs::make_plate(side_m, side_m, 1);
    for (cs::Vec3& v : mesh.vertices_m) v = {v[2], v[1], -v[0]};
    return mesh;
  }

  std::vector<cs::Material> pec(const cs::TriangleMesh& mesh) {
    std::vector<cs::Material> materials;
    materials.reserve(mesh.material_names.size());
    for (const std::string& name : mesh.material_names) materials.push_back({name, true, {1, 0}});
    return materials;
  }

  // The plate centred on the body origin, or offset from it (positions stored in f32 far from
  // the origin, and the merge rounding before its phase correction).
  void plate(const std::filesystem::path& directory, const cs::Vec3& offset_m) {
    constexpr double kSide = 0.3;
    cs::TriangleMesh mesh = plate_facing_x(kSide);
    for (cs::Vec3& v : mesh.vertices_m) v = cs::sum(v, offset_m);
    const std::string label = offset_m[0] == 0 && offset_m[1] == 0 && offset_m[2] == 0
                                  ? std::string("plate")
                                  : std::string("offset plate");
    bk::Options options;
    options.frequency_hz = kFrequencyHz;
    options.max_bandwidth_hz = 50e6;
    options.grid = st::make_grid(-10, 20, -1, 1, 1);
    options.max_bounces = 1;
    options.prune_floor_db = -200;
    options.far_field_distance_m = kFarFieldM;
    st::Table table;
    std::string error;
    if (!bk::bake(mesh, pec(mesh), options, table, error)) {
      check(false, label + " bake: " + error);
      return;
    }
    check(table.center_count() > table.metadata.grid.bin_count(),
          label + ": tiled into several centers per bin");

    const double area = kSide * kSide;
    const double peak = 4 * std::numbers::pi * area * area / (kWavelength * kWavelength);
    for (std::uint64_t bin = 0; bin < table.metadata.grid.bin_count(); ++bin) {
      const cs::Vec3 u = look(st::bin_center(table.metadata.grid, bin));
      const double pattern = sinc(kWaveNumber * kSide * u[1]) * sinc(kWaveNumber * kSide * u[2]);
      const double expected = peak * u[0] * u[0] * pattern * pattern;
      if (expected < peak / 100) continue;
      const C hh = bin_return(table, bin, 0, 0, offset_m),
              vv = bin_return(table, bin, 2, 0, offset_m);
      check(std::fabs(db(std::norm(hh) / expected)) <= kToleranceDb,
            label + " bin " + std::to_string(bin) + ": sigma_hh " +
                std::to_string(db(std::norm(hh) / expected)) + " dB re closed form");
      check(std::abs(hh - vv) <= 1e-3 * std::abs(hh),
            label + " bin " + std::to_string(bin) + ": S_hh = S_vv");
    }
    for (const st::Scattering& s : table.scattering)
      check(s[1] == std::complex<float>(0), "S_hv is 0");

    const curf::internal::JsonValue* limits =
        table.metadata.provenance.find("baker") != nullptr
            ? table.metadata.provenance.find("baker")->find("voxel_limits")
            : nullptr;
    check(limits != nullptr && limits->find("exceeds_bandwidth") != nullptr &&
              !limits->find("exceeds_bandwidth")->boolean,
          label + ": provenance records the voxel limits, met by the default voxel");
    const std::filesystem::path path =
        directory / (label == "plate" ? "plate.curfsct" : "offset.curfsct");
    check(st::write_table(path, table, error), "plate write: " + error);
    st::Table read;
    check(st::read_table(path, read, error), "plate read: " + error);
    const curf::internal::JsonValue* baker = read.metadata.provenance.find("baker");
    check(baker != nullptr && baker->find("cross_polarization") != nullptr &&
              baker->find("cross_polarization")->text == "not_modeled",
          "provenance records the baker and that cross-polarization is not modeled");
    check(read.metadata.producer_name == "curf-bake-scatterers", "producer name");
  }

  // The analytic PO field of the 0.3 m PEC plate facing +x, centred on the origin, at aspect u
  // and frequency f: sqrt(4 pi) (A / lambda) u_x sinc(k a u_y) sinc(k a u_z), phase referenced to
  // the plate centre (real; its sign flips across the sidelobes).
  C plate_reference(double side_m, const st::Aspect& aspect, double frequency_hz) {
    const cs::Vec3 u = look(aspect);
    const double k = 2 * std::numbers::pi * frequency_hz / kSpeedOfLight;
    const double scale =
        std::sqrt(4 * std::numbers::pi) * side_m * side_m * frequency_hz / kSpeedOfLight;
    return {scale * u[0] * sinc(k * side_m * u[1]) * sinc(k * side_m * u[2]), 0.0};
  }

  // The field a table returns at aspect u and frequency f from bin `bin`: its centers summed
  // with the two-way phase from a radar kFarFieldM from the origin, as synthesis forms it.
  C table_field(const st::Table& table,
                std::uint64_t bin,
                const st::Aspect& aspect,
                double frequency_hz) {
    const double k = 2 * std::numbers::pi * frequency_hz / kSpeedOfLight;
    const cs::Vec3 radar = cs::scaled(look(aspect), kFarFieldM);
    C sum = 0;
    for (std::uint64_t i = table.bin_offsets[bin]; i < table.bin_offsets[bin + 1]; ++i) {
      const cs::Vec3 p{table.positions[i][0], table.positions[i][1], table.positions[i][2]};
      sum += C(table.scattering[i][0]) *
             std::polar(1.0, -2 * k * (cs::norm(cs::difference(radar, p)) - kFarFieldM));
    }
    return sum;
  }

  struct WalkResult {
    double field_error = 0;         // the table's own field against the reference
    double scaled_field_error = 0;  // with the table's amplitudes scaled by f / f_bake
    double phase_error = 0, jump = 0;
  };

  // Walk the diagonal azimuth = elevation at frequency f through a table: print each sample and
  // return the largest field error and phase error (relative to the peak) and boundary jump.
  WalkResult walk_diagonal(const st::Table& table,
                           double side_m,
                           double frequency_hz,
                           const std::string& label) {
    const double peak =
        std::sqrt(4 * std::numbers::pi) * side_m * side_m * frequency_hz / kSpeedOfLight;
    WalkResult result;
    // PO amplitudes scale with f, and the table holds them at the bake frequency (no alpha), so
    // away from it the merge is judged on the amplitudes scaled by f / f_bake; the error of the
    // stored amplitudes is reported beside it.
    const double scale = frequency_hz / table.metadata.frequency_hz;
    std::printf(
        "%s at %.4g GHz: az=el (deg)  bin  |ref|/peak  |table|/peak  error/peak  "
        "scaled error/peak  phase(rad)\n",
        label.c_str(),
        frequency_hz * 1e-9);
    for (int step = 1; step <= 80; ++step) {
      const double angle = 0.05 * step;
      const st::Aspect aspect{angle, angle};
      std::uint64_t bin = 0;
      if (!st::locate(table.metadata.grid, aspect, bin)) {
        check(false, label + ": aspect outside the grid");
        return result;
      }
      const C reference = plate_reference(side_m, aspect, frequency_hz);
      const C field = table_field(table, bin, aspect, frequency_hz);
      const double error = std::abs(field - reference) / peak;
      const double scaled_error = std::abs(scale * field - reference) / peak;
      double phase = std::nan("");
      if (std::abs(reference) >= 0.1 * peak) {
        phase = std::abs(std::arg(field / reference));
        result.phase_error = std::max(result.phase_error, phase);
      }
      result.field_error = std::max(result.field_error, error);
      result.scaled_field_error = std::max(result.scaled_field_error, scaled_error);
      std::printf("  %5.2f  %4llu  %8.4f  %8.4f  %8.4f  %8.4f  %s\n",
                  angle,
                  static_cast<unsigned long long>(bin),
                  std::abs(reference) / peak,
                  std::abs(field) / peak,
                  error,
                  scaled_error,
                  std::isnan(phase) ? "   -" : std::to_string(phase).substr(0, 6).c_str());
    }
    // At each bin corner on the path, the same aspect seen through the bin below and the bin above.
    for (int corner = 1; corner <= 3; ++corner) {
      const auto c = static_cast<double>(corner);
      std::uint64_t below = 0, above = 0;
      const bool found = st::locate(table.metadata.grid, {c - 1e-6, c - 1e-6}, below) &&
                         st::locate(table.metadata.grid, {c + 1e-6, c + 1e-6}, above);
      check(found && below != above, label + ": the corner separates two bins");
      if (!found) continue;
      const double jump = scale *
                          std::abs(table_field(table, above, {c, c}, frequency_hz) -
                                   table_field(table, below, {c, c}, frequency_hz)) /
                          peak;
      std::printf("  corner %d deg: jump/peak %.4f\n", corner, jump);
      result.jump = std::max(result.jump, jump);
    }
    std::printf(
        "  largest: scaled error/peak %.4f (stored amplitudes, no alpha: %.4f), phase %.4f rad, "
        "jump/peak %.4f\n",
        result.scaled_field_error,
        result.field_error,
        result.phase_error,
        result.jump);
    return result;
  }

  // Starting tolerances: -20 dB of the peak, 0.2 rad.
  // Starting tolerances: the field within -20 dB of the peak in every bin, so two neighbouring
  // bins may differ by twice that where they meet; 0.2 rad of phase. Away from the bake
  // frequency the field is judged with the amplitudes scaled by f / f_bake: without a baked
  // alpha the stored amplitudes miss PO's linear growth with f (about 10 % at the edges of a
  // 2 GHz band at 10 GHz), which is reported, not checked.
  constexpr double kFieldTolerance = 0.1;
  constexpr double kJumpTolerance = 2 * kFieldTolerance;
  constexpr double kPhaseTolerance = 0.2;

  void check_walk(const WalkResult& walk, const std::string& label) {
    check(walk.scaled_field_error <= kFieldTolerance,
          label + ": field error " + std::to_string(walk.scaled_field_error) + " of the peak");
    check(walk.phase_error <= kPhaseTolerance,
          label + ": phase error " + std::to_string(walk.phase_error) + " rad");
    check(walk.jump <= kJumpTolerance,
          label + ": jump at a bin boundary " + std::to_string(walk.jump) + " of the peak");
  }

  void plate_continuity() {
    constexpr double kSide = 0.3;
    const cs::TriangleMesh mesh = plate_facing_x(kSide);
    for (const double bandwidth_hz : {50e6, 2e9}) {
      bk::Options options;
      options.frequency_hz = kFrequencyHz;
      options.max_bandwidth_hz = bandwidth_hz;
      options.grid = st::make_grid(-10, 20, -5, 5, 1);
      options.max_bounces = 1;
      options.prune_floor_db = -200;
      options.far_field_distance_m = kFarFieldM;
      st::Table table;
      std::string error;
      const std::string label =
          "plate continuity, " + std::to_string(bandwidth_hz * 1e-6).substr(0, 4) + " MHz table";
      if (!bk::bake(mesh, pec(mesh), options, table, error)) {
        check(false, std::string(label).append(" bake: ").append(error));
        continue;
      }
      const bk::VoxelLimits limits = bk::voxel_limits(kFrequencyHz, bandwidth_hz, options.grid);
      std::printf("%s: voxel %.4f m (angular %.4f, bandwidth %.4f), %llu centers\n",
                  label.c_str(),
                  std::min(limits.angular_m, limits.bandwidth_m),
                  limits.angular_m,
                  limits.bandwidth_m,
                  static_cast<unsigned long long>(table.center_count()));
      if (bandwidth_hz < 1e9) {
        check_walk(walk_diagonal(table, kSide, kFrequencyHz, label), label);
      } else {
        for (const double frequency_hz :
             {kFrequencyHz - 0.5 * bandwidth_hz, kFrequencyHz, kFrequencyHz + 0.5 * bandwidth_hz})
          check_walk(walk_diagonal(table, kSide, frequency_hz, label),
                     label + " at " + std::to_string(frequency_hz * 1e-9).substr(0, 5) + " GHz");
      }
    }
  }

  void trihedral() {
    constexpr double kEdge = 0.3;
    const cs::TriangleMesh mesh = cs::make_trihedral(kEdge, 2);
    // One bin centred on the boresight (1, 1, 1) / sqrt(3). make_trihedral puts the corner at
    // the origin, so its bounding-box centre (the bake's radar origin) is (a/2, a/2, a/2): the
    // boresight from there passes through the corner, so the bin direction is the boresight.
    const double elevation = std::asin(std::numbers::inv_sqrt3) / kDegToRad;
    bk::Options options;
    options.frequency_hz = kFrequencyHz;
    options.max_bandwidth_hz = 50e6;
    options.grid = st::make_grid(44.5, 1, elevation - 0.5, elevation + 0.5, 1);
    options.max_bounces = 3;
    options.voxel_size_m = 0.01;  // keep the bounce orders in separate voxels
    options.prune_floor_db = -200;
    options.launch_nodes = std::size_t{1} << 20;
    options.far_field_distance_m = kFarFieldM;
    check(options.grid.bin_count() == 1, "the trihedral grid is one bin");
    st::Table table;
    std::string error;
    if (!bk::bake(mesh, pec(mesh), options, table, error)) {
      check(false, "trihedral bake: " + error);
      return;
    }
    // The radar sits at the mesh centre + R u; bin_return measures from the origin, which
    // shifts every center's phase equally and leaves |S| unchanged.
    const double expected =
        12 * std::numbers::pi * std::pow(kEdge, 4) / (kWavelength * kWavelength);
    const C hh = bin_return(table, 0, 0, 3), vv = bin_return(table, 0, 2, 3);
    check(std::fabs(db(std::norm(hh) / expected)) <= kToleranceDb,
          "trihedral order-3 sigma_hh " + std::to_string(db(std::norm(hh) / expected)) +
              " dB re 12 pi a^4 / lambda^2");
    check(std::fabs(db(std::norm(vv) / std::norm(hh))) <= kToleranceDb,
          "trihedral order-3 |S_vv / S_hh| within 0.5 dB");
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: bake <scratch directory>\n");
    return 2;
  }
  const std::filesystem::path directory = argv[1];
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  plate(directory, {0.0, 0.0, 0.0});
  plate(directory, {300.0, -200.0, 50.0});
  trihedral();
  plate_continuity();
  if (failures != 0) {
    std::fprintf(stderr, "scatterer_table.bake: %d failed checks\n", failures);
    return 1;
  }
  std::printf("scatterer_table.bake: ok\n");
  return 0;
}
