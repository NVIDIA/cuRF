// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared pieces of the curf.terrain.clutter mechanism checks (mechanism_*_test.cpp): the FP64
// sigma0 and canopy terms, the per-check output directories, the chunked runs and common gates,
// the crafted scenes used by more than one check, the transmissivity comparison against the
// exact crown chord, and the check declarations for the dispatcher (mechanism_test.cpp).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "mechanism_support.hpp"
#include "sigma0_reference.hpp"

namespace terrain_test::mechanism_checks {

  using namespace terrain_test;
  using namespace terrain_test::mechanism;
  namespace s0 = terrain_test::sigma0;

  inline constexpr double kC = mref::kSpeedOfLight;

  inline const s0::DeltaTable& delta_table() {
    static const s0::DeltaTable table;
    return table;
  }
  inline const s0::Handbook& handbook() {
    static const s0::Handbook book;
    return book;
  }

  inline s0::Band band_of(double carrier_hz) {
    return carrier_hz < 8e9 ? s0::Band::c : s0::Band::x;
  }
  inline s0::Pol pol_of(int pol) { return pol == 0 ? s0::Pol::hh : s0::Pol::vv; }

  // Class sigma0 (with the frozen Delta) at a local incidence; water at the default wind.
  inline double class_sigma0(int land_class,
                             double carrier_hz,
                             int pol,
                             double theta_l,
                             float moisture = kNominalMoisture,
                             float rms = kNominalRms) {
    return s0::class_sigma0(delta_table(),
                            static_cast<s0::LandClass>(land_class),
                            band_of(carrier_hz),
                            pol_of(pol),
                            theta_l,
                            moisture,
                            rms,
                            4.0);
  }
  inline s0::CanopyTerms canopy_terms(int template_id, double carrier_hz, int pol) {
    return s0::canopy_terms(handbook(),
                            static_cast<s0::Template>(template_id),
                            band_of(carrier_hz),
                            pol_of(pol));
  }
  inline double kappa_of(int template_id, double carrier_hz) {
    return canopy_terms(template_id, carrier_hz, 0).kappa_np_per_m;
  }

  inline std::filesystem::path directory(const std::string& check, const std::string& name) {
    return std::filesystem::current_path() / "terrain_test_output" / check / name;
  }

  inline bool begin(CheckLog& log,
                    Runtime& runtime,
                    PluginModels& plugin,
                    const std::string& check) {
    std::filesystem::remove_all(std::filesystem::current_path() / "terrain_test_output" / check);
    return runtime.create(log) && plugin.load(log);
  }

  inline int finish(CheckLog& log, const std::string& check) {
    remove_if_passed(log, std::filesystem::current_path() / "terrain_test_output" / check);
    return log.finish();
  }

  inline std::vector<std::vector<Row>> chunks(const std::vector<Row>& rows, std::size_t size) {
    std::vector<std::vector<Row>> out;
    for (std::size_t r = 0; r < rows.size(); r += size) {
      out.emplace_back(rows.begin() + static_cast<std::ptrdiff_t>(r),
                       rows.begin() + static_cast<std::ptrdiff_t>(std::min(rows.size(), r + size)));
    }
    return out;
  }

  inline bool run_chunks(CheckLog& log,
                         Run& run,
                         const std::vector<Row>& rows,
                         std::size_t size,
                         Series& series) {
    std::size_t row0 = 0;
    std::int64_t block = 0;
    for (const auto& part : chunks(rows, size)) {
      if (!run.run(log, part, block++, row0, series)) return false;
      row0 += part.size();
    }
    return true;
  }

  // The FP32 value of a layer cell (the plug-in samples the stored f32 layers).
  inline double cell_value(const std::vector<float>& layer,
                           const CraftedScene& scene,
                           double x,
                           double y) {
    const auto [i, j] = nearest_cell(scene.grid, x, y);
    return layer[scene.index(i, j)];
  }

  inline int land_at(const CraftedScene& scene, double x, double y) {
    const auto [i, j] = nearest_cell(scene.grid, x, y);
    return scene.land_cover[scene.index(i, j)];
  }

  inline bool common_gates(CheckLog& log, const Series& series, const std::string& what) {
    return log.equal(what + ": labels repeated within a block", series.duplicates, 0) &&
           log.equal(what + ": nonfinite amplitudes or positions", series.nonfinite, 0);
  }

  // ---- Scenes ----

  // layout, tiles, determinism, graph_capture: a tilted plane (z = 0.1 x + 0.05 y + 2), grass
  // and broadleaf forest, a canopy slab, two broadleaf trees inside it, a conifer with a
  // cylinder crown, a shrub, and a tree outside the region.
  inline CraftedScene layout_scene() {
    CraftedScene s(-16.0, -8.0, 0.5, 64, 32);
    s.set_elevation([](double x, double y) { return 0.1 * x + 0.05 * y + 2.0; });
    s.set_class(kForestBroadleaf, [](double x, double) { return x >= 0.0; });
    s.set_canopy(kBroadleaf, 6.0F, 14.0F, [](double x, double) { return x >= 0.0 && x < 12.0; });
    s.add_cylinder_crown(-10.0, 0.0, 2.0, kConifer, 5.0F, 15.0F);
    s.add_cylinder_crown(14.0, 6.0, 1.5, kBroadleaf, 6.0F, 14.0F);
    s.add_tree(2, 4.0, -3.0, kBroadleaf, 14.0F, 6.0F, 0.25F, 2.0F);
    s.add_tree(3, 8.0, 3.0, kBroadleaf, 14.0F, 6.0F, 0.25F, 2.0F);
    s.add_tree(4, -10.0, 0.0, kConifer, 15.0F, 5.0F, 0.3F, 2.0F);
    s.add_shrub(5, -4.0, 4.0);
    s.add_tree(6, 14.0, 6.0, kBroadleaf, 14.0F, 6.0F, 0.25F, 1.5F);
    return s;
  }

  inline MechanismConfig layout_config() {
    MechanismConfig c;
    c.origin_m = {-14.0, -6.0};
    c.extent_m = {26.0, 12.0};
    c.patch_spacing_m = 0.25;
    return c;
  }

  // ground_power, static_speckle: a plane z = a x + b y, eight class stripes along y.
  inline CraftedScene plane_scene(double origin, double spacing, int cells, double a, double b) {
    CraftedScene s(origin, origin, spacing, cells, cells);
    const double stripe = cells * spacing / 8.0;
    s.set_elevation([&](double x, double y) { return a * x + b * y; });
    for (int c = 0; c < 8; ++c) {
      s.set_class(static_cast<std::uint8_t>(c), [&, c](double, double y) {
        return y >= origin + c * stripe && y < origin + (c + 1) * stripe;
      });
    }
    s.add_shrub(1, origin + 0.1, origin + 0.1);
    return s;
  }
  inline int stripe_class(double origin, double extent, double y) {
    return std::clamp(static_cast<int>(std::floor((y - origin) / (extent / 8.0))), 0, 7);
  }

  // canopy_transmissivity, layover: flat ground, a broadleaf slab (base 8, top 20) over
  // 8 <= x < 40.
  inline CraftedScene slab_scene() {
    CraftedScene s(-16.0, -8.0, 0.25, 256, 64);
    s.set_class(kForestBroadleaf, [](double x, double) { return x >= 8.0 && x < 40.0; });
    s.set_canopy(kBroadleaf, 8.0F, 20.0F, [](double x, double) { return x >= 8.0 && x < 40.0; });
    s.add_shrub(1, -15.9, -7.9);
    return s;
  }

  // Transmissivity against the exact crown chord, for every carrier of a component set.
  struct ChordStats {
    double worst = 0.0;  // max error / tolerance
    std::int64_t checked = 0;
    std::int64_t clear_not_one = 0;  // chord 0 but power changed
    std::int64_t above_one = 0;
  };

  inline ChordStats chord_check(const Series& on,
                                const Series& off,
                                const std::vector<std::pair<mref::CrownCells, double>>& crowns,
                                const Vec3& tx,
                                double z_stop,
                                double layer_spacing,
                                int component_mask,
                                const std::function<bool(const Carrier&)>& select = nullptr,
                                const std::function<Vec3(const Carrier&)>& point = nullptr) {
    ChordStats stats;
    const double delta_s = 0.5 * layer_spacing;
    for (const Carrier& c : on.carriers) {
      if (((1 << c.label.component()) & component_mask) == 0) continue;
      if (select && !select(c)) continue;
      const Carrier* o = off.find({c.label.class_id, c.label.instance_id});
      if (o == nullptr || !(o->power(0, 0) > 0.0)) continue;
      const Vec3 p = point ? point(c) : c.position;
      const mref::Ray ray = mref::ray_to(p, tx);
      double optical = 0.0, bound = 0.0;
      for (const auto& [cells, kappa] : crowns) {
        const mref::Chord chord = mref::crown_chord(cells, ray, z_stop);
        optical += kappa * chord.path_m;
        bound += kappa * mref::march_error_bound_m(chord, delta_s, ray.path_factor());
      }
      const double tr = transmissivity(c, *o, 0);
      ++stats.checked;
      if (optical == 0.0) {
        stats.clear_not_one += c.power(0, 0) != o->power(0, 0);
        continue;
      }
      stats.above_one += tr > 1.0 + 1e-6;
      const double error = std::abs(-0.5 * std::log(tr) - optical);
      stats.worst = std::max(stats.worst, error / (bound + 2e-5));
    }
    return stats;
  }

  // Checks, one per ctest entry terrain.mechanism.<check>.
  // mechanism_layout_test.cpp
  int layout();
  int patch_spacing();
  int error_paths();
  // mechanism_power_test.cpp
  int ground_power();
  int canopy_transmissivity();
  int canopy_gain();
  int closed_canopy();
  int static_speckle();
  int vegetation_doppler();
  int motion_reference();
  // mechanism_geometry_test.cpp
  int tree_shadow();
  int ridge_shadow();
  int layover();
  int trunk_ground();
  int visibility_knots();
  // mechanism_execution_test.cpp
  int culling();
  int tiles();
  int determinism();
  int graph_capture();

}  // namespace terrain_test::mechanism_checks
