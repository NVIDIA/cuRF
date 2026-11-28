// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR checks: candidates discovered once at anchors and evaluated at every pulse
 *        on the GPU.
 *
 * Usage: curf_complex_scene_sbr_discovery_test <check>
 *   thin_strip_sweep     a plate and a 0.19 m strip over 64 pulses: no dropouts
 *   reference_agreement  GPU evaluation vs the host reference
 *   candidate_set        sorting, reversal, use_candidates and control validation
 *   kept_cells_by_depth  the evaluation's warp walk of kept phase cells on the GPU,
 *                        counted and listed, against a host depth-first walk
 *   pass_split_identity  the same paths, bit for bit, from passes of 2^18 and of 32 cells
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/core/constants.hpp>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "mesh/procedural.hpp"
#include "reference/sbr_host_reference.hpp"
#include "sbr/evaluate.hpp"
#include "sbr/sbr.hpp"
#include "sbr_walk_binding.hpp"
#include "test_support.hpp"
#include "trace/tracer.hpp"

namespace {
  namespace cs = curf::complex_scene;
  namespace support = complex_scene_test;
  using complex_scene_test::CheckLog;
  using complex_scene_test::Triangle;
  using complex_scene_test::Vec3;
  using Complex = std::complex<double>;
  using Key = std::array<std::int32_t, cs::kMaxBounces>;

  constexpr double kFrequencyHz = 10e9;

  // Thin strip: a 20 m x 20 m plate (faces 0, 1, normal +z) and a
  // 0.19 m x 10 m strip standing on it (faces 2, 3, normal -y); 64 pulses of
  // azimuth about -y at 3 km and 30 deg grazing, spaced as the container-ship collection
  // (2.2 deg over 680 pulses); a sparse launch grid of 4096 nodes.
  constexpr int kSweepPulses = 64;
  constexpr double kSweepRangeM = 3000.0;
  constexpr double kSweepGrazingDeg = 30.0;
  constexpr double kSweepSpanDeg = 2.2 * (kSweepPulses - 1) / 679.0;
  constexpr std::size_t kSparseLaunchNodes = 4096;

  // Tolerances. A pulse-to-pulse step of a path's complex
  // amplitude, relative to its peak over the sweep: the strip's azimuth pattern bounds it
  // near 0.06 (k L / 2 times the pulse spacing); a dropout makes it 1.
  constexpr double kMaximumRelativeStep = 0.1;
  constexpr double kAgreementRelative = 1e-9;
  // |a|^2 relative to the row's brightest: paths found by one evaluation and not the other
  // count above -60 dB; values are compared within 30 dB of the brightest, below which
  // device and host libm rounding, amplified by cancellation, reaches 2.5e-8.
  constexpr double kPresenceFloor = 1e-6;
  constexpr double kAgreementFloor = 1e-3;

  Key key_of(const cs::FaceSequence& sequence) {
    Key key;
    std::copy(std::begin(sequence.faces), std::end(sequence.faces), key.begin());
    return key;
  }

  Key key_of(const std::array<std::int64_t, cs::kMaxBounces>& triangles) {
    Key key;
    for (int face = 0; face < cs::kMaxBounces; ++face)
      key[face] = static_cast<std::int32_t>(triangles[face]);
    return key;
  }

  std::string text(const Key& key) {
    std::string out = "(";
    for (int face = 0; face < cs::kMaxBounces && key[face] >= 0; ++face)
      out += (face ? "," : "") + std::to_string(key[face]);
    return out + ")";
  }

  cs::Material pec_material() {
    cs::Material material;
    material.name = "pec";
    material.perfect_conductor = true;
    return material;
  }

  struct Scene {
    cs::TriangleMesh mesh;
    std::vector<cs::Material> materials;
  };

  Scene from_triangles(const std::vector<Triangle>& triangles,
                       const std::vector<std::uint32_t>& material_ids,
                       std::vector<cs::Material> materials) {
    Scene scene;
    for (std::size_t index = 0; index < triangles.size(); ++index) {
      const std::uint32_t first = static_cast<std::uint32_t>(scene.mesh.vertices_m.size());
      for (const Vec3& vertex : triangles[index]) scene.mesh.vertices_m.push_back(vertex);
      scene.mesh.triangles.push_back({first, first + 1, first + 2});
      scene.mesh.material_ids.push_back(material_ids[index]);
    }
    for (const cs::Material& material : materials)
      scene.mesh.material_names.push_back(material.name);
    scene.materials = std::move(materials);
    return scene;
  }

  Scene thin_strip_scene() {
    return from_triangles({Triangle{Vec3{-10, -10, 0}, Vec3{10, -10, 0}, Vec3{10, 10, 0}},
                           Triangle{Vec3{-10, -10, 0}, Vec3{10, 10, 0}, Vec3{-10, 10, 0}},
                           Triangle{Vec3{-5, 0, 0}, Vec3{5, 0, 0}, Vec3{5, 0, 0.19}},
                           Triangle{Vec3{-5, 0, 0}, Vec3{5, 0, 0.19}, Vec3{-5, 0, 0.19}}},
                          {0, 0, 0, 0},
                          {pec_material()});
  }

  // Pulse p of the sweep: azimuth from -span / 2 to +span / 2 about -y.
  cs::SbrGeometry sweep_geometry(int pulse) {
    const double azimuth =
        (-0.5 * kSweepSpanDeg + kSweepSpanDeg * pulse / (kSweepPulses - 1)) * curf::kPi / 180.0;
    const double grazing = kSweepGrazingDeg * curf::kPi / 180.0;
    const Vec3 radar_m{kSweepRangeM * std::cos(grazing) * std::sin(azimuth),
                       -kSweepRangeM * std::cos(grazing) * std::cos(azimuth),
                       kSweepRangeM * std::sin(grazing)};
    return {radar_m, radar_m, kFrequencyHz};
  }

  // The stage's anchor rule: anchors evenly spaced by index, first and last included.
  std::vector<cs::SbrGeometry> anchors_of(const std::vector<cs::SbrGeometry>& rows, int count) {
    std::vector<cs::SbrGeometry> anchors;
    for (int anchor = 0; anchor < count; ++anchor)
      anchors.push_back(rows[static_cast<std::size_t>(
          std::llround(double(anchor) * double(rows.size() - 1) / double(count - 1)))]);
    return anchors;
  }

  cs::SbrDiscoveryControls sparse_discovery(int max_bounces) {
    cs::SbrDiscoveryControls discovery;
    discovery.max_bounces = max_bounces;
    discovery.launch_nodes = kSparseLaunchNodes;
    discovery.refinement_levels = 0;
    discovery.facet_seed_rays = 1;
    discovery.from_receiver = true;
    return discovery;
  }

  // The host reference evaluation of the candidates at one geometry, by sequence.
  bool reference_paths(CheckLog& log,
                       const std::string& label,
                       const Scene& scene,
                       cs::Tracer& tracer,
                       const cs::SbrGeometry& geometry,
                       cs::Polarization polarization,
                       const std::vector<cs::FaceSequence>& candidates,
                       std::map<Key, cs::reference::ReferencePath>& out) {
    std::vector<cs::reference::FaceSequence> sequences;
    for (const cs::FaceSequence& candidate : candidates) sequences.push_back(key_of(candidate));
    std::vector<cs::reference::ReferencePath> paths;
    const cs::reference::ReferenceRequest request{geometry.tx_m,
                                                  geometry.frequency_hz,
                                                  geometry.up_direction};
    if (!log.status_ok(label + " reference evaluate_sequences",
                       cs::reference::evaluate_sequences(scene.mesh,
                                                         scene.materials,
                                                         request,
                                                         polarization,
                                                         sequences,
                                                         tracer,
                                                         paths)))
      return false;
    out.clear();
    for (const cs::reference::ReferencePath& path : paths) out[key_of(path.triangles)] = path;
    return true;
  }

  // GPU paths of every row against the reference: the same sequences carry a path (above
  // the -60 dB floor), and their amplitudes, lengths and equivalent points agree.
  void check_agreement(CheckLog& log,
                       const std::string& label,
                       const Scene& scene,
                       cs::Tracer& tracer,
                       const std::vector<cs::SbrGeometry>& rows,
                       cs::Polarization polarization,
                       const std::vector<cs::FaceSequence>& candidates,
                       const std::vector<std::vector<cs::SbrPath>>& gpu) {
    std::int64_t missing = 0, extra = 0, compared = 0;
    double worst_amplitude = 0.0, worst_length = 0.0, worst_point = 0.0;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      std::map<Key, cs::reference::ReferencePath> reference;
      if (!reference_paths(log,
                           label + " row " + std::to_string(row),
                           scene,
                           tracer,
                           rows[row],
                           polarization,
                           candidates,
                           reference))
        return;
      double brightest = 0.0;
      for (const auto& [key, path] : reference)
        brightest = std::max(brightest, std::norm(path.amplitude));
      std::map<Key, const cs::SbrPath*> found;
      for (const cs::SbrPath& path : gpu[row]) {
        found[key_of(path.triangles)] = &path;
        brightest = std::max(brightest, std::norm(path.amplitude));
      }
      const double presence_floor = kPresenceFloor * brightest;
      const double floor = kAgreementFloor * brightest;
      for (const auto& [key, path] : reference) {
        const auto match = found.find(key);
        if (match == found.end()) {
          missing += std::norm(path.amplitude) > presence_floor ? 1 : 0;
          continue;
        }
        const cs::SbrPath& other = *match->second;
        if (std::norm(path.amplitude) <= presence_floor &&
            std::norm(other.amplitude) <= presence_floor)
          continue;
        ++compared;
        // Only the amplitude bound is limited to 30 dB; lengths and points use no libm.
        if (std::norm(path.amplitude) > floor || std::norm(other.amplitude) > floor)
          worst_amplitude =
              std::max(worst_amplitude,
                       std::abs(other.amplitude - path.amplitude) / std::abs(path.amplitude));
        worst_length =
            std::max(worst_length,
                     std::abs(other.path_length_m - path.path_length_m) / path.path_length_m);
        worst_point = std::max(
            worst_point,
            support::length(support::subtract(other.equivalent_point_m, path.equivalent_point_m)) /
                path.path_length_m);
      }
      for (const auto& [key, path] : found)
        if (!reference.count(key) && std::norm(path->amplitude) > presence_floor) ++extra;
    }
    log.note(label + ": " + std::to_string(compared) + " (row, path) pairs compared");
    log.equal(label + " reference paths the GPU misses (above -60 dB)", missing, 0);
    log.equal(label + " GPU paths the reference lacks (above -60 dB)", extra, 0);
    log.at_least(label + " paths compared", double(compared), 1.0);
    log.at_most(label + " worst relative amplitude difference",
                worst_amplitude,
                kAgreementRelative);
    log.at_most(label + " worst relative path-length difference", worst_length, kAgreementRelative);
    log.at_most(label + " worst equivalent-point difference / L", worst_point, kAgreementRelative);
  }

  // ---- thin_strip_sweep ----

  int thin_strip_sweep() {
    CheckLog log("complex_scene.sbr_discovery.thin_strip_sweep");
    const Scene scene = thin_strip_scene();
    cs::Tracer tracer;
    if (!log.status_ok("tracer build", tracer.build(scene.mesh))) return log.finish();
    std::vector<cs::SbrGeometry> rows;
    for (int pulse = 0; pulse < kSweepPulses; ++pulse) rows.push_back(sweep_geometry(pulse));
    const cs::SbrEvaluationControls evaluation{};

    // The failure case: per-pulse discovery on the sparse grid alone.
    std::set<Key> strip_pairs;
    for (const int strip : {2, 3})
      for (const int plate : {0, 1}) {
        strip_pairs.insert(Key{strip, plate, -1, -1, -1, -1, -1, -1});
        strip_pairs.insert(Key{plate, strip, -1, -1, -1, -1, -1, -1});
      }
    std::int64_t per_pulse_dropouts = 0;
    for (const cs::SbrGeometry& row : rows) {
      cs::SbrDiscoveryControls grid_only = sparse_discovery(2);
      grid_only.facet_seed_rays = 0;
      grid_only.from_receiver = false;
      std::vector<cs::SbrPath> paths;
      if (!log.status_ok("per-pulse grid-only sbr_paths",
                         cs::sbr_paths(scene.mesh,
                                       scene.materials,
                                       false,
                                       row,
                                       grid_only,
                                       evaluation,
                                       tracer,
                                       paths)))
        return log.finish();
      std::set<Key> present;
      for (const cs::SbrPath& path : paths) present.insert(key_of(path.triangles));
      for (const Key& pair : strip_pairs) per_pulse_dropouts += present.count(pair) ? 0 : 1;
    }
    log.note("per-pulse grid-only discovery misses " + std::to_string(per_pulse_dropouts) +
             " (pulse, strip pair) entries of " +
             std::to_string(kSweepPulses * strip_pairs.size()));
    log.at_least("per-pulse grid-only dropouts (per-pulse discovery alone drops the strip)",
                 double(per_pulse_dropouts),
                 1.0);

    // Discover at 3 anchors, evaluate every pulse. Four seed rays per facet: the
    // centroid ray of strip face 3 reflects onto plate face 1, so the (0, 3) pairs need a
    // barycentric seed; the default is 1.
    cs::SbrSolver solver;
    cs::SbrDiscoveryReport report;
    cs::SbrDiscoveryControls discovery = sparse_discovery(2);
    discovery.facet_seed_rays = 4;
    if (!log.status_ok("solver start", solver.start(scene.mesh, scene.materials, false, tracer)) ||
        !log.status_ok("discover at 3 anchors",
                       solver.discover(anchors_of(rows, 3), discovery, report)))
      return log.finish();
    std::vector<cs::FaceSequence> candidates;
    std::vector<std::vector<cs::SbrPath>> gpu;
    if (!log.status_ok("candidates", solver.candidates(candidates)) ||
        !log.status_ok("evaluate 64 pulses", solver.paths(rows, evaluation, gpu)))
      return log.finish();
    log.note("candidates " + std::to_string(report.candidates) + ": grid only " +
             std::to_string(report.transmitter_grid_only) + ", seeds only " +
             std::to_string(report.transmitter_seeds_only) + ", both " +
             std::to_string(report.transmitter_grid_and_seeds) + ", receiver only " +
             std::to_string(report.receiver_only));

    // Each strip pair is present at every pulse and continuous from pulse to pulse.
    for (const Key& pair : strip_pairs) {
      std::vector<Complex> amplitudes;
      for (const std::vector<cs::SbrPath>& row : gpu)
        for (const cs::SbrPath& path : row)
          if (key_of(path.triangles) == pair) amplitudes.push_back(path.amplitude);
      log.equal(text(pair) + " pulses with a path", std::int64_t(amplitudes.size()), kSweepPulses);
      if (amplitudes.size() != std::size_t(kSweepPulses)) continue;
      double peak = 0.0, largest_step = 0.0;
      for (std::size_t pulse = 0; pulse < amplitudes.size(); ++pulse) {
        peak = std::max(peak, std::abs(amplitudes[pulse]));
        if (pulse > 0)
          largest_step =
              std::max(largest_step, std::abs(amplitudes[pulse] - amplitudes[pulse - 1]));
      }
      log.at_most(text(pair) + " largest pulse-to-pulse step / peak |amplitude|",
                  largest_step / peak,
                  kMaximumRelativeStep);
    }
    // Presence and values match the exact host evaluation of the same candidates.
    check_agreement(log, "thin strip", scene, tracer, rows, cs::Polarization::hh, candidates, gpu);
    return log.finish();
  }

  // ---- reference_agreement ----

  int reference_agreement() {
    CheckLog log("complex_scene.sbr_discovery.reference_agreement");
    struct Case {
      std::string label;
      Scene scene;
      Vec3 look;
      double range_m;
      int max_bounces;
    };
    std::vector<Case> cases;
    cases.push_back({"dihedral",
                     {cs::make_dihedral(0.36, 0.30, 2), {pec_material()}},
                     {0.2, 1.0, 1.0},
                     1e4,
                     2});
    cases.push_back(
        {"trihedral", {cs::make_trihedral(0.30, 2), {pec_material()}}, {1.0, 2.0, 3.0}, 1e4, 3});
    {
      cs::Material glass;
      glass.name = "glass";
      glass.relative_permittivity = {6.27, -0.13};
      cases.push_back(
          {"dielectric dihedral",
           from_triangles(
               {Triangle{Vec3{0.0, -3.0, 0.0}, Vec3{0.0, 3.0, 0.0}, Vec3{0.0, 0.0, 3.0}},
                Triangle{Vec3{0.0, -3.0, 0.0}, Vec3{3.0, -3.0, 0.0}, Vec3{1.5, 3.0, 0.0}}},
               {0, 0},
               {glass}),
           {1.0, 0.1, 1.0},
           2e3,
           2});
    }
    cases.push_back({"thin strip", thin_strip_scene(), {0.0, -0.866, 0.5}, 3000.0, 2});
    for (const Case& item : cases) {
      cs::Tracer tracer;
      if (!log.status_ok(item.label + " tracer build", tracer.build(item.scene.mesh))) continue;
      // Three looks 0.5 deg apart about z; discovery at the first and last.
      std::vector<cs::SbrGeometry> rows;
      for (const double turn_deg : {-0.5, 0.0, 0.5}) {
        const double turn = turn_deg * curf::kPi / 180.0;
        const Vec3 look = support::unit(item.look);
        const Vec3 turned{look[0] * std::cos(turn) - look[1] * std::sin(turn),
                          look[0] * std::sin(turn) + look[1] * std::cos(turn),
                          look[2]};
        const Vec3 radar_m = support::scale(turned, item.range_m);
        rows.push_back({radar_m, radar_m, kFrequencyHz});
      }
      for (const cs::Polarization polarization : {cs::Polarization::hh, cs::Polarization::vv}) {
        const std::string label =
            item.label + (polarization == cs::Polarization::hh ? " hh" : " vv");
        cs::SbrSolver solver;
        cs::SbrDiscoveryReport report;
        cs::SbrDiscoveryControls discovery = sparse_discovery(item.max_bounces);
        discovery.launch_nodes = std::size_t{1} << 20;
        discovery.refinement_levels = 2;
        cs::SbrEvaluationControls evaluation;
        evaluation.polarization = polarization;
        evaluation.cells_per_pass = 1000;  // several passes: entries split across them
        std::vector<cs::FaceSequence> candidates;
        std::vector<std::vector<cs::SbrPath>> gpu;
        if (!log.status_ok(label + " start",
                           solver.start(item.scene.mesh, item.scene.materials, false, tracer)) ||
            !log.status_ok(label + " discover",
                           solver.discover({rows.front(), rows.back()}, discovery, report)) ||
            !log.status_ok(label + " candidates", solver.candidates(candidates)) ||
            !log.status_ok(label + " evaluate", solver.paths(rows, evaluation, gpu)))
          continue;
        check_agreement(log, label, item.scene, tracer, rows, polarization, candidates, gpu);
      }
    }
    return log.finish();
  }

  // ---- kept_cells_by_depth ----

  // The host reference of an entry's kept cells: calls keep(index) in ascending index order
  // for each phase cell of triangle_m at `level` not wholly outside one half-space by
  // margin_m (outside_one), depth first, skipping a split cell's whole subtree (none when
  // the triangle itself is outside one).
  void for_each_kept_cell(const cs::sbr_math::V3 (&triangle_m)[3],
                          int level,
                          const cs::sbr_math::HalfSpace* half_spaces,
                          int count,
                          double margin_m,
                          const std::function<void(std::uint32_t)>& keep) {
    namespace math = cs::sbr_math;
    const std::function<void(const math::V3(&)[3], std::uint32_t, int)> descend =
        [&](const math::V3(&cell_m)[3], std::uint32_t index, int depth) {
          if (math::outside_one(cell_m, half_spaces, count, margin_m)) return;
          if (depth == level) {
            keep(index);
            return;
          }
          for (std::uint32_t child = 0; child < 4; ++child) {
            math::V3 child_m[3] = {cell_m[0], cell_m[1], cell_m[2]};
            math::split_phase_cell(child, child_m);
            descend(child_m, (index << 2) | child, depth + 1);
          }
        };
    descend(triangle_m, 0u, 0);
  }

  // The evaluation walks the kept phase cells of an entry above level 0 by its warp, up to
  // kSlots entries at a time, depth by depth (walk_entries in sbr/walk.cuh). Run on the GPU
  // as count_kernel and select_kernel run it, for each largest order the evaluation is
  // instantiated for (kSlots 8, 8 and 2), with entries not admitted, at level 0 and at
  // levels 1 to 6: each entry's count, and the cells listed in windows of 37 positions
  // (entries split across windows) and in one window, must be exactly those of the host
  // depth-first walk, in its order.
  int kept_cells_by_depth() {
    CheckLog log("complex_scene.sbr_discovery.kept_cells_by_depth");
    namespace math = cs::sbr_math;
    std::mt19937_64 random(20261108);
    std::uniform_real_distribution<double> coordinate(-1.0, 1.0);
    std::uniform_real_distribution<double> weight(0.0, 1.0);
    constexpr int kEntries = 600;
    for (const int max_order : {2, 3, cs::kMaxBounces}) {
      const std::string order = "max order " + std::to_string(max_order);
      const int max_half_spaces = math::kHalfSpacesPerFace * (max_order - 1);
      const double margin_m = 0.01 * weight(random);
      std::vector<support::WalkEntry> entries(kEntries);
      std::vector<std::uint32_t> expected_entries, expected_indices;
      std::vector<std::uint64_t> expected_counts(kEntries, 0);
      std::int64_t partial = 0, walked = 0;
      for (int index = 0; index < kEntries; ++index) {
        support::WalkEntry& entry = entries[std::size_t(index)];
        for (math::V3& corner : entry.exit_m)
          corner = {coordinate(random), coordinate(random), coordinate(random)};
        // Planes through points of the triangle, so they cut it and cull some cells: up to
        // 10, which keep some cells of most entries, and every third entry up to the most
        // the order stages.
        entry.half_space_count =
            1 + index % (index % 3 == 0 ? max_half_spaces : std::min(max_half_spaces, 10));
        for (int plane = 0; plane < entry.half_space_count; ++plane) {
          const double a = weight(random), b = weight(random) * (1.0 - a);
          const math::V3 edge_1 = curf::subtract(entry.exit_m[1], entry.exit_m[0]);
          const math::V3 edge_2 = curf::subtract(entry.exit_m[2], entry.exit_m[0]);
          entry.half_spaces[plane].origin_m = {entry.exit_m[0].x + a * edge_1.x + b * edge_2.x,
                                               entry.exit_m[0].y + a * edge_1.y + b * edge_2.y,
                                               entry.exit_m[0].z + a * edge_1.z + b * edge_2.z};
          entry.half_spaces[plane].normal = {coordinate(random),
                                             coordinate(random),
                                             coordinate(random)};
        }
        // Levels -1 (not admitted), 0 and 1..6; count_kernel admits no triangle wholly
        // outside one half-space.
        entry.level = index % 8 - 1;
        if (math::outside_one(entry.exit_m, entry.half_spaces, entry.half_space_count, margin_m))
          entry.level = -1;
        if (entry.level < 0) continue;
        std::uint64_t kept = 0;
        for_each_kept_cell(entry.exit_m,
                           entry.level,
                           entry.half_spaces,
                           entry.half_space_count,
                           margin_m,
                           [&](std::uint32_t cell) {
                             expected_entries.push_back(std::uint32_t(index));
                             expected_indices.push_back(cell);
                             ++kept;
                           });
        expected_counts[std::size_t(index)] = kept;
        if (entry.level > 0) ++walked;
        if (entry.level > 0 && kept > 0 && kept < (std::uint64_t{1} << (2 * entry.level)))
          ++partial;
      }
      for (const std::uint64_t window : {std::uint64_t{37}, std::uint64_t{1} << 24}) {
        const std::string label = order + ", windows of " + std::to_string(window);
        std::vector<std::uint64_t> counts;
        std::vector<std::uint32_t> cell_entries, cell_indices;
        if (!log.status_ok(label + " walk",
                           support::walk_on_device(entries,
                                                   max_order,
                                                   margin_m,
                                                   window,
                                                   counts,
                                                   cell_entries,
                                                   cell_indices)))
          continue;
        std::int64_t miscounted = 0;
        for (int index = 0; index < kEntries; ++index)
          miscounted += counts[std::size_t(index)] != expected_counts[std::size_t(index)];
        log.equal(label + ": entries counted unlike the host walk", miscounted, 0);
        log.equal(label + ": cells listed",
                  std::int64_t(cell_entries.size()),
                  std::int64_t(expected_entries.size()));
        log.is_true(label + ": cells listed as the host walk, in its order",
                    cell_entries == expected_entries && cell_indices == expected_indices);
      }
      log.note(order + ": " + std::to_string(expected_entries.size()) + " cells of " +
               std::to_string(walked) + " walked entries");
      log.is_true(order + ": walked entries with some but not all cells kept",
                  partial >= walked / 4,
                  std::to_string(partial) + " of " + std::to_string(walked));
    }
    return log.finish();
  }

  // ---- pass_split_identity ----

  // The kept phase cells of candidate `sequence` seen from radar_m, as count_kernel counts
  // them for a scene without a sea (no reversal): none when the exit triangle is wholly
  // outside one clip half-space by the cull margin or clips to nothing, with the solver's
  // tolerances for the mesh's diagonal.
  std::uint64_t kept_cells(const Scene& scene,
                           const cs::FaceSequence& sequence,
                           const Vec3& radar_m) {
    namespace math = cs::sbr_math;
    std::vector<double> vertices_m;
    for (const Vec3& vertex : scene.mesh.vertices_m)
      vertices_m.insert(vertices_m.end(), vertex.begin(), vertex.end());
    std::vector<std::uint32_t> indices;
    for (const auto& triangle : scene.mesh.triangles)
      indices.insert(indices.end(), triangle.begin(), triangle.end());
    const math::MeshFaces faces{vertices_m.data(), indices.data()};
    const math::V3 radar{radar_m[0], radar_m[1], radar_m[2]};
    const math::Tolerances tolerances =
        cs::sbr_detail::sbr_tolerances(cs::mesh_bounds(scene.mesh).diagonal_m());
    const double margin_m = 2.0 * tolerances.clip_m;
    math::SequenceGeometry<cs::kMaxBounces> geometry;
    int level = -1;
    if (!math::make_sequence_geometry(faces, sequence, radar, geometry) ||
        !math::phase_cell_level(geometry,
                                radar,
                                2.0 * curf::kPi * kFrequencyHz / curf::kSpeedOfLight,
                                level) ||
        level < 0)
      return 0;
    math::HalfSpace half_spaces[math::kMaxHalfSpaces<cs::kMaxBounces>];
    int count = 0;
    if (!math::sequence_half_spaces(geometry, tolerances.clip_m, half_spaces, count)) return 0;
    const math::V3(&exit_m)[3] = geometry.triangles_m[geometry.order - 1];
    if (math::outside_one(exit_m, half_spaces, count, margin_m)) return 0;
    math::Polygon<cs::kMaxBounces> whole;
    whole.count = 3;
    for (int corner = 0; corner < 3; ++corner) whole.points_m[corner] = exit_m[corner];
    math::clip_to_half_spaces(whole, half_spaces, count, tolerances.clip_m);
    if (whole.count == 0) return 0;
    std::uint64_t kept = 0;
    for_each_kept_cell(exit_m, level, half_spaces, count, margin_m, [&](std::uint32_t) { ++kept; });
    return kept;
  }

  // An entry's summed cells are added in index order across passes, by one thread for a
  // short run of its cells in a pass and by a whole warp for a long one (accumulate_kernel),
  // and a pass's cells take their weighted sums after the occlusion call (weigh_kernel).
  // Passes of 32 cells keep every run short; passes of 2^18 cells hold whole entries, some
  // of hundreds of cells. Both must give the same paths, bit for bit.
  int pass_split_identity() {
    CheckLog log("complex_scene.sbr_discovery.pass_split_identity");
    const Scene scene = thin_strip_scene();
    cs::Tracer tracer;
    if (!log.status_ok("tracer build", tracer.build(scene.mesh))) return log.finish();
    std::vector<cs::SbrGeometry> rows;
    for (int pulse = 0; pulse < kSweepPulses; pulse += 8) rows.push_back(sweep_geometry(pulse));
    cs::SbrSolver solver;
    cs::SbrDiscoveryReport report;
    cs::SbrDiscoveryControls discovery = sparse_discovery(2);
    discovery.facet_seed_rays = 4;
    std::vector<cs::FaceSequence> candidates;
    if (!log.status_ok("solver start", solver.start(scene.mesh, scene.materials, false, tracer)) ||
        !log.status_ok("discover", solver.discover(anchors_of(rows, 2), discovery, report)) ||
        !log.status_ok("candidates", solver.candidates(candidates)))
      return log.finish();
    std::uint64_t largest = 0;
    for (const cs::FaceSequence& candidate : candidates)
      largest = std::max(largest, kept_cells(scene, candidate, rows.front().tx_m));
    log.at_least("largest entry's kept cells (a run summed by its warp)", double(largest), 64.0);

    std::vector<std::vector<cs::SbrPath>> whole, split;
    cs::SbrEvaluationControls evaluation;
    evaluation.cells_per_pass = std::size_t{1} << 18;
    if (!log.status_ok("evaluate in passes of 2^18 cells", solver.paths(rows, evaluation, whole)))
      return log.finish();
    evaluation.cells_per_pass = 32;
    if (!log.status_ok("evaluate in passes of 32 cells", solver.paths(rows, evaluation, split)))
      return log.finish();
    std::int64_t paths = 0, differing = 0;
    const auto same = [](const auto& first, const auto& second) {
      return std::memcmp(&first, &second, sizeof(first)) == 0;
    };
    for (std::size_t row = 0; row < rows.size(); ++row) {
      if (whole[row].size() != split[row].size()) {
        ++differing;
        continue;
      }
      for (std::size_t path = 0; path < whole[row].size(); ++path) {
        const cs::SbrPath& first = whole[row][path];
        const cs::SbrPath& second = split[row][path];
        ++paths;
        if (first.candidate != second.candidate || !same(first.amplitude, second.amplitude) ||
            !same(first.path_length_m, second.path_length_m) ||
            !same(first.exit_point_m, second.exit_point_m) ||
            !same(first.equivalent_point_m, second.equivalent_point_m) ||
            !same(first.hit_points_m, second.hit_points_m))
          ++differing;
      }
    }
    log.note(std::to_string(candidates.size()) + " candidates, " + std::to_string(paths) +
             " (row, path) pairs");
    log.at_least("paths compared", double(paths), 1.0);
    log.equal("rows or paths that differ", differing, 0);
    return log.finish();
  }

  // ---- candidate_set ----

  int candidate_set() {
    CheckLog log("complex_scene.sbr_discovery.candidate_set");
    const Scene scene{cs::make_trihedral(0.30, 2), {pec_material()}};
    cs::Tracer tracer;
    if (!log.status_ok("tracer build", tracer.build(scene.mesh))) return log.finish();
    const Vec3 radar_m = support::scale(support::unit({1.0, 2.0, 3.0}), 1e4);
    const cs::SbrGeometry geometry{radar_m, radar_m, kFrequencyHz};

    cs::SbrSolver solver;
    cs::SbrDiscoveryReport report;
    std::vector<cs::FaceSequence> candidates;
    if (!log.status_ok("start", solver.start(scene.mesh, scene.materials, false, tracer)) ||
        !log.status_ok("discover", solver.discover({geometry}, sparse_discovery(3), report)) ||
        !log.status_ok("candidates", solver.candidates(candidates)))
      return log.finish();
    log.equal("report candidates equal the set",
              std::int64_t(report.candidates),
              std::int64_t(candidates.size()));
    std::int64_t unsorted = 0, short_order = 0;
    std::set<Key> keys;
    for (std::size_t index = 0; index < candidates.size(); ++index) {
      if (index > 0 && !cs::sbr_math::SequenceLess{}(candidates[index - 1], candidates[index]))
        ++unsorted;
      if (cs::sbr_math::sequence_order(candidates[index]) < 2) ++short_order;
      keys.insert(key_of(candidates[index]));
    }
    log.equal("candidates out of order or repeated", unsorted, 0);
    log.equal("candidates of order below 2", short_order, 0);
    // Monostatic with from_receiver: every candidate's reversal is a candidate.
    std::int64_t missing_reversal = 0;
    for (const Key& key : keys) {
      const int order =
          int(std::count_if(key.begin(), key.end(), [](std::int32_t face) { return face >= 0; }));
      Key reversed = key;
      std::reverse(reversed.begin(), reversed.begin() + order);
      missing_reversal += keys.count(reversed) ? 0 : 1;
    }
    log.equal("candidates whose reversal is missing", missing_reversal, 0);

    // A given list evaluates as the same candidates found by discovery.
    std::vector<std::vector<cs::SbrPath>> discovered, given;
    cs::SbrSolver fixed;
    std::vector<cs::FaceSequence> shuffled(candidates.rbegin(), candidates.rend());
    shuffled.push_back(candidates.front());
    std::vector<cs::FaceSequence> fixed_candidates;
    if (log.status_ok("discovered paths", solver.paths({geometry}, {}, discovered)) &&
        log.status_ok("fixed start", fixed.start(scene.mesh, scene.materials, false, tracer)) &&
        log.status_ok("use_candidates (reversed, one repeat)", fixed.use_candidates(shuffled)) &&
        log.status_ok("fixed candidates", fixed.candidates(fixed_candidates)) &&
        log.status_ok("fixed paths", fixed.paths({geometry}, {}, given))) {
      log.equal("use_candidates sorts and de-duplicates",
                std::int64_t(fixed_candidates.size()),
                std::int64_t(candidates.size()));
      std::int64_t differing = 0;
      for (std::size_t path = 0; path < std::min(discovered[0].size(), given[0].size()); ++path)
        differing += discovered[0][path].amplitude == given[0][path].amplitude ? 0 : 1;
      log.equal("paths from the given list",
                std::int64_t(given[0].size()),
                std::int64_t(discovered[0].size()));
      log.equal("paths whose amplitude differs between the two", differing, 0);
    }

    // Controls are validated.
    const auto refused = [&](const std::string& what, cs::SbrDiscoveryControls controls) {
      cs::SbrDiscoveryReport unused;
      const curf::Status status = solver.discover({geometry}, controls, unused);
      log.equal(what + " refused (invalid_argument)",
                std::int64_t(status.code),
                std::int64_t(curf::StatusCode::invalid_argument));
    };
    cs::SbrDiscoveryControls controls = sparse_discovery(3);
    controls.facet_seed_rays = 2;
    refused("facet_seed_rays 2", controls);
    controls = sparse_discovery(3);
    controls.launch_nodes = 0;
    controls.facet_seed_rays = 0;
    refused("no grid and no seeds", controls);
    controls = sparse_discovery(3);
    controls.launch_nodes = 0;
    controls.refinement_levels = 1;
    refused("refinement without the grid", controls);
    controls = sparse_discovery(3);
    controls.launch_nodes = 32;
    refused("launch_nodes 32", controls);
    controls = sparse_discovery(9);
    refused("max_bounces 9", controls);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"thin_strip_sweep", thin_strip_sweep},
      {"reference_agreement", reference_agreement},
      {"candidate_set", candidate_set},
      {"kept_cells_by_depth", kept_cells_by_depth},
      {"pass_split_identity", pass_split_identity},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_sbr_discovery_test <check>\n";
    return 2;
  }
  return found->second();
}
