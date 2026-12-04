// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The baker's voxel merge on the host: the coherent return at the bin centre is preserved,
// separate voxels stay separate, the strongest member names the bounce order, weak and zero
// centers are pruned, centers come out strongest first with S_hv = 0, and the default voxel
// size keeps a pi/4 phase error across the widest bin.
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <vector>

#include "bake.hpp"

namespace {
  namespace bk = curf::bake;
  namespace st = curf::scatterer_table;
  using Vec3 = curf::complex_scene::Vec3;
  using C = std::complex<double>;

  void check(bool condition, const std::string& message) {
    if (!condition) {
      std::fprintf(stderr, "FAIL: %s\n", message.c_str());
      std::exit(1);
    }
  }

  constexpr double kFrequencyHz = 10e9;
  const double kWaveNumber = 2 * std::numbers::pi * kFrequencyHz / 299792458.0;
  const Vec3 kRadar{1e4, 0.0, 0.0};

  double range(const Vec3& p) {
    const double dx = kRadar[0] - p[0], dy = kRadar[1] - p[1], dz = kRadar[2] - p[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }

  double range_from(const Vec3& radar, const Vec3& p) {
    const double dx = radar[0] - p[0], dy = radar[1] - p[1], dz = radar[2] - p[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }

  // Coherent monostatic return of point carriers at `radar` and wave number k, as synthesis
  // forms it (phase relative to the range `reference_m`).
  C coherent_at(const std::vector<Vec3>& points,
                const std::vector<C>& amplitudes,
                const Vec3& radar,
                double k,
                double reference_m) {
    C sum = 0;
    for (std::size_t i = 0; i < points.size(); ++i)
      sum += amplitudes[i] * std::polar(1.0, -2 * k * (range_from(radar, points[i]) - reference_m));
    return sum;
  }

  // The same at the default bake radar and frequency.
  C coherent(const std::vector<Vec3>& points, const std::vector<C>& amplitudes) {
    return coherent_at(points, amplitudes, kRadar, kWaveNumber, 1e4);
  }

  Vec3 stored(const bk::Center& c) { return {c.position_m[0], c.position_m[1], c.position_m[2]}; }

  void coherent_sum_is_preserved() {
    const std::vector<bk::Contribution> in{{{0.01, 0.02, 0.0}, C(1, 0.5), C(0.8, 0), 1},
                                           {{0.03, 0.01, 0.04}, C(-0.3, 2), C(0.1, -1), 3},
                                           {{0.07, 0.09, 0.02}, C(0.5, 0), C(0.5, 0.5), 2}};
    const std::vector<bk::Center> out = bk::merge_bin(in, kRadar, kWaveNumber, 0.1, -200);
    check(out.size() == 1, "three contributions in one 0.1 m voxel become one center");
    const bk::Center& c = out[0];
    std::vector<Vec3> points;
    std::vector<C> hh, vv;
    for (const bk::Contribution& x : in) {
      points.push_back(x.position_m);
      hh.push_back(x.hh);
      vv.push_back(x.vv);
    }
    const Vec3 merged{c.position_m[0], c.position_m[1], c.position_m[2]};
    const C merged_hh = coherent({merged}, {C(c.s[0])});
    const C merged_vv = coherent({merged}, {C(c.s[2])});
    check(std::abs(merged_hh - coherent(points, hh)) < 1e-4 * std::abs(coherent(points, hh)),
          "S_hh: the merged center returns the same field at the bin centre");
    check(std::abs(merged_vv - coherent(points, vv)) < 1e-4 * std::abs(coherent(points, vv)),
          "S_vv: the merged center returns the same field at the bin centre");
    check(c.s[1] == std::complex<float>(0), "S_hv is 0 (co-polarized solvers)");
    check(c.bounce_order == 3, "the strongest member names the bounce order");
  }

  void voxels_prune_and_order() {
    const std::vector<bk::Contribution> in{
        {{0.05, 0.0, 0.0}, C(0.1, 0), C(0.1, 0), 1},   // weak
        {{1.05, 0.0, 0.0}, C(10, 0), C(5, 0), 2},      // strongest
        {{2.05, 0.0, 0.0}, C(0, 3), C(0, 0), 1},       // middle, H only
        {{3.05, 0.0, 0.0}, C(0, 0), C(0, 0), 1},       // zero
        {{-0.95, 0.0, 0.0}, C(1e-4, 0), C(0, 0), 1}};  // -100 dB
    std::vector<bk::Center> out = bk::merge_bin(in, kRadar, kWaveNumber, 0.5, -60);
    check(out.size() == 3, "separate voxels stay separate; zero and -100 dB centers are pruned");
    check(std::abs(out[0].position_m[0] - 1.05F) < 1e-6F &&
              std::abs(out[1].position_m[0] - 2.05F) < 1e-6F &&
              std::abs(out[2].position_m[0] - 0.05F) < 1e-6F,
          "centers are sorted by decreasing power");
    check(out[0].bounce_order == 2, "bounce order is kept");
    out = bk::merge_bin(in, kRadar, kWaveNumber, 0.5, -30);
    check(out.size() == 2, "a -30 dB floor also drops the -40 dB center");
    check(bk::merge_bin({}, kRadar, kWaveNumber, 0.5, -60).empty(), "no contributions, no centers");
  }

  void default_voxel_size() {
    const st::Grid grid = st::make_grid(-180, 360, -90, 90, 1);
    // A narrow band: the angular limit decides. Widest bin about 1 deg, so
    // d = (pi/4) / (2 k * 0.5 deg).
    const double d = bk::default_voxel_size_m(kFrequencyHz, 20e6, grid);
    const double expected =
        (std::numbers::pi / 4) / (2 * kWaveNumber * 0.5 * std::numbers::pi / 180);
    check(d > 0.9 * expected && d <= 1.01 * expected,
          "1-degree grid at 10 GHz, 20 MHz: voxel " + std::to_string(d) + " m, about " +
              std::to_string(expected));
    const st::Grid coarse = st::make_grid(-180, 360, -90, 90, 5);
    check(bk::default_voxel_size_m(kFrequencyHz, 20e6, coarse) < d / 4,
          "a 5-degree grid needs voxels about five times smaller");

    // A wide band: the bandwidth limit c / (8 sqrt(3) B) decides.
    const double wide_hz = 2e9;
    const double bandwidth_m = 299792458.0 / (8 * std::numbers::sqrt3 * wide_hz);
    const bk::VoxelLimits limits = bk::voxel_limits(kFrequencyHz, wide_hz, grid);
    check(std::fabs(limits.bandwidth_m - bandwidth_m) < 1e-12, "the bandwidth limit");
    check(
        bk::default_voxel_size_m(kFrequencyHz, wide_hz, grid) == bandwidth_m,
        "2 GHz at 10 GHz: the voxel is the bandwidth limit " + std::to_string(bandwidth_m) + " m");
    check(limits.angular_m < expected, "the angular limit uses the top of the band");
  }

  // Two centers 0.19 m apart in range add at 10 GHz and cancel at the edge of a 789 MHz band.
  // With the angular limit alone (0.21 m voxels) they merge and the table returns 2 at the band
  // edge; the default voxel for that band keeps them apart, so the table stays exact there.
  void bandwidth_keeps_centers_apart() {
    constexpr double kBandHz = 789e6;
    const double edge_k = 2 * std::numbers::pi * (kFrequencyHz + 0.5 * kBandHz) / 299792458.0;
    // Range spacing for a pi change of relative two-way phase between f and the band edge:
    // 2 (2 pi (B/2) / c) dr = pi, dr = c / (2 B).
    const double spacing_m = 299792458.0 / (2 * kBandHz);
    // Choose the second center so that both are in phase at f (an integer number of
    // half-wavelengths apart in range).
    const double half_wave_m = std::numbers::pi / kWaveNumber;
    const double second_m = std::round(spacing_m / half_wave_m) * half_wave_m;
    const std::vector<bk::Contribution> in{{{-0.001, 0.0, 0.0}, C(1, 0), C(1, 0), 1},
                                           {{-0.001 - second_m, 0.0, 0.0}, C(1, 0), C(1, 0), 1}};
    const std::vector<Vec3> points{in[0].position_m, in[1].position_m};
    const C truth_edge = coherent_at(points, {C(1), C(1)}, kRadar, edge_k, 1e4);
    check(std::abs(coherent(points, {C(1), C(1)})) > 1.99, "the two centers add at f");
    check(std::abs(truth_edge) < 0.2, "the two centers nearly cancel at the band edge");

    const st::Grid grid = st::make_grid(-180, 360, -90, 90, 1);
    const double angular_only = bk::voxel_limits(kFrequencyHz, 1.0, grid).angular_m;
    const std::vector<bk::Center> coarse =
        bk::merge_bin(in, kRadar, kWaveNumber, angular_only, -200);
    check(coarse.size() == 1, "with the angular limit alone the two centers merge");
    check(
        std::abs(coherent_at({stored(coarse[0])}, {C(coarse[0].s[0])}, kRadar, edge_k, 1e4)) > 1.9,
        "and the merged center returns 2 at the band edge (the defect)");

    const double voxel_m = bk::default_voxel_size_m(kFrequencyHz, kBandHz, grid);
    const std::vector<bk::Center> kept = bk::merge_bin(in, kRadar, kWaveNumber, voxel_m, -200);
    check(kept.size() == 2, "the bandwidth-limited voxel keeps the centers apart");
    const C table_edge = coherent_at({stored(kept[0]), stored(kept[1])},
                                     {C(kept[0].s[0]), C(kept[1].s[0])},
                                     kRadar,
                                     edge_k,
                                     1e4);
    check(std::abs(table_edge - truth_edge) < 1e-3,
          "the table returns the true field at the band edge");
  }

  // A center far from the body origin: its stored f32 position differs from the double one by
  // up to half an f32 ulp (30 um at 1000 m). The merge rounds first, so the stored center
  // returns the original field exactly at the bake radar, here at 77 GHz.
  void rounding_before_the_phase() {
    constexpr double kAutoHz = 77e9;
    const double k = 2 * std::numbers::pi * kAutoHz / 299792458.0;
    const Vec3 radar{2e4, 300.0, 50.0};
    const double reference_m = range_from(radar, {1000.0, 0.0, 0.0});
    const std::vector<bk::Contribution> single{{{1000.123456, 0.0, 0.0}, C(1, 0), C(1, 0), 1}};
    const std::vector<bk::Center> out = bk::merge_bin(single, radar, k, 0.01, -200);
    check(out.size() == 1, "one center");
    const C truth = coherent_at({single[0].position_m}, {C(1)}, radar, k, reference_m);
    const C table = coherent_at({stored(out[0])}, {C(out[0].s[0])}, radar, k, reference_m);
    check(std::abs(table - truth) < 1e-4,
          "a center at x = 1000.123456 m keeps its 77 GHz phase after f32 storage (error " +
              std::to_string(std::abs(std::arg(table / truth))) + " rad)");

    // And a merged pair far from the origin.
    const std::vector<bk::Contribution> pair{{{1000.1201, 2.003, -1.5}, C(0.7, 0.2), C(0.5, 0), 2},
                                             {{1000.1234, 2.001, -1.5}, C(-0.3, 0.9), C(0, 1), 2}};
    const std::vector<bk::Center> merged = bk::merge_bin(pair, radar, k, 0.01, -200);
    check(merged.size() == 1, "the pair merges");
    const C pair_truth = coherent_at({pair[0].position_m, pair[1].position_m},
                                     {pair[0].hh, pair[1].hh},
                                     radar,
                                     k,
                                     reference_m);
    const C pair_table =
        coherent_at({stored(merged[0])}, {C(merged[0].s[0])}, radar, k, reference_m);
    check(std::abs(pair_table - pair_truth) < 1e-4 * std::abs(pair_truth),
          "a merged pair far from the origin keeps its 77 GHz return after f32 storage");
  }
}  // namespace

int main() {
  coherent_sum_is_preserved();
  voxels_prune_and_order();
  default_voxel_size();
  bandwidth_keeps_centers_apart();
  rounding_before_the_phase();
  std::printf("scatterer_table.bake_merge: ok\n");
  return 0;
}
