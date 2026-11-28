// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Unit checks of scene_sbr's generic surface:
// - plan_bits: the generic patch plan (surface/surface_plan.hpp) with h = 0, s = 4 sigma_eta
//   and g = 2 s_rms against the sea-patch arithmetic transcribed here, bit for bit over 10^4
//   random inputs (heights, slopes, radars, footprints, spacings, caps);
// - row_vertices: the vertex kernel with a velocity column against the transcribed sea-patch
//   kernel (surface_test_binding.cu), bit for bit; without one, every velocity is +0.0f and
//   each elevation is the interpolated sample minus the reference height;
// - material_lookup: PosedRowFrame::surface, face id -> lattice cell -> table entry, over
//   random lattices; a null index gives the default material (entry 0), a mesh face its own;
// - static_reference: the static patch extent kernel (lowest and highest elevation, slope
//   bound, nonfinite count) on crafted grids against an FP64 host reference.
// The static plan:
// - plane_fit: the extent kernel's least-squares plane and residuals against FP64;
// - static_plan: the plane rule contains every mirror specular point, the flat branch is
//   surface_patch_rectangle bit for bit, a radar below the plane is refused;
// - union_clamp: the merge and clamp of unite_and_clamp;
// - horizon: the device horizon search against an FP64 host reference;
// - material_dedupe: the device material table and covered cells, bit for bit.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf_internal/device_buffer.hpp>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "sbr/evaluate.hpp"
#include "surface/surface_materials.hpp"
#include "surface/surface_plan.hpp"
#include "surface/surface_sampling.hpp"
#include "surface_test_binding.hpp"
#include "test_support.hpp"

namespace {

  namespace cs = curf::complex_scene;
  using complex_scene_test::CheckLog;
  using complex_scene_test::SeededGenerator;
  using curf::internal::DeviceBuffer;

  // ---------------------------------------------------------------------------------------
  // plan_bits
  // ---------------------------------------------------------------------------------------

  // The sea-patch rectangle and per-cluster plan, transcribed.
  struct OldRectangle {
    double x0 = std::numeric_limits<double>::infinity();
    double y0 = std::numeric_limits<double>::infinity();
    double x1 = -std::numeric_limits<double>::infinity();
    double y1 = -std::numeric_limits<double>::infinity();

    void add(double x, double y) {
      x0 = std::min(x0, x);
      y0 = std::min(y0, y);
      x1 = std::max(x1, x);
      y1 = std::max(y1, y);
    }
    OldRectangle grown(double dx, double dy) const { return {x0 - dx, y0 - dy, x1 + dx, y1 + dy}; }
    OldRectangle swept(double dx, double dy) const {
      OldRectangle out = *this;
      out.add(x0 + dx, y0 + dy);
      out.add(x1 + dx, y1 + dy);
      return out;
    }
  };

  constexpr double kSeaPatchGrazingFloorFraction = 0.25;
  constexpr double kSeaPatchSlopeSigmas = 2.0;

  curf::StatusCode sea_patch_reference(const OldRectangle& footprint,
                                       double z_top_m,
                                       double sigma_eta_m_,
                                       double slope_rms_,
                                       const std::vector<std::array<double, 3>>& platform_m,
                                       double spacing_m,
                                       double max_extent_m,
                                       OldRectangle& patch) {
    const double margin_m = 2.0 * spacing_m + 4.0 * sigma_eta_m_;
    const double center_x = 0.5 * (footprint.x0 + footprint.x1);
    const double center_y = 0.5 * (footprint.y0 + footprint.y1);
    double grazing_rad = std::numeric_limits<double>::infinity();
    double toward_x = 0.0, toward_y = 0.0;
    for (std::size_t look = 0; look < platform_m.size(); ++look) {
      const std::array<double, 3>& radar_m = platform_m[look];
      const double dx = radar_m[0] - center_x, dy = radar_m[1] - center_y;
      const double horizontal_m = std::hypot(dx, dy);
      const double grazing = std::atan2(radar_m[2], horizontal_m);
      if (grazing < grazing_rad && horizontal_m > 0.0) {
        grazing_rad = grazing;
        toward_x = dx / horizontal_m;
        toward_y = dy / horizontal_m;
      }
    }
    if (!(grazing_rad > 0.0) || !std::isfinite(grazing_rad))
      return curf::StatusCode::invalid_argument;
    const double top_m = std::max(z_top_m, 0.0);
    const double rise_m = top_m + 4.0 * sigma_eta_m_;
    const double lateral_m = 2.0 * kSeaPatchSlopeSigmas * slope_rms_ * rise_m;
    const double grow_x_m = lateral_m * std::abs(toward_y) + margin_m;
    const double grow_y_m = lateral_m * std::abs(toward_x) + margin_m;
    const double calm_reach_m = top_m / std::tan(grazing_rad);
    const OldRectangle calm =
        footprint.swept(calm_reach_m * toward_x, calm_reach_m * toward_y).grown(grow_x_m, grow_y_m);
    if (calm.x1 - calm.x0 > max_extent_m || calm.y1 - calm.y0 > max_extent_m)
      return curf::StatusCode::work_limit;
    const double effective_rad = std::max(grazing_rad - kSeaPatchSlopeSigmas * 2.0 * slope_rms_,
                                          kSeaPatchGrazingFloorFraction * grazing_rad);
    const double reach_m = rise_m / std::tan(effective_rad);
    patch = footprint.swept(reach_m * toward_x, reach_m * toward_y).grown(grow_x_m, grow_y_m);
    if (patch.x1 - patch.x0 > max_extent_m) {
      if (toward_x < 0.0)
        patch.x0 = patch.x1 - max_extent_m;
      else
        patch.x1 = patch.x0 + max_extent_m;
    }
    if (patch.y1 - patch.y0 > max_extent_m) {
      if (toward_y < 0.0)
        patch.y0 = patch.y1 - max_extent_m;
      else
        patch.y1 = patch.y0 + max_extent_m;
    }
    return curf::StatusCode::ok;
  }

  bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

  int plan_bits() {
    CheckLog log("plan_bits");
    SeededGenerator random(20261109);
    constexpr int kCases = 10000;
    int mismatches = 0, refused = 0, capped = 0, cut = 0, compared = 0;
    for (int index = 0; index < kCases; ++index) {
      OldRectangle footprint;
      const double x0 = random.uniform(-200.0, 200.0), y0 = random.uniform(-200.0, 200.0);
      footprint.add(x0, y0);
      footprint.add(x0 + random.uniform(0.0, 120.0), y0 + random.uniform(0.0, 120.0));
      const double z_top_m = random.uniform(-8.0, 60.0);
      // A quarter of the cases each: a calm sea, no resolved slope.
      const double sigma_eta_m = random.uniform() < 0.25 ? 0.0 : random.uniform(0.0, 3.0);
      const double slope_rms = random.uniform() < 0.25 ? 0.0 : random.uniform(0.0, 0.3);
      const int looks = 1 + int(random.uniform() * 4.0);
      std::vector<std::array<double, 3>> platform_m;
      for (int look = 0; look < looks; ++look) {
        const double range_m = random.uniform(500.0, 30000.0);
        const double azimuth_rad = random.uniform(0.0, 2.0 * complex_scene_test::kPi);
        // 5 % of the looks below the horizon, to cover the refusal.
        const double grazing_rad =
            random.uniform() < 0.05 ? random.uniform(-0.2, 0.0) : random.uniform(0.005, 1.4);
        platform_m.push_back({range_m * std::cos(grazing_rad) * std::cos(azimuth_rad),
                              range_m * std::cos(grazing_rad) * std::sin(azimuth_rad),
                              range_m * std::sin(grazing_rad)});
      }
      const double spacings[] = {0.25, 0.5, 1.0, random.uniform(0.05, 3.0)};
      const double spacing_m = spacings[int(random.uniform() * 4.0)];
      const double max_extent_m =
          random.uniform() < 0.3 ? random.uniform(5.0, 400.0) : random.uniform(400.0, 4000.0);

      OldRectangle expected;
      const curf::StatusCode expected_code = sea_patch_reference(footprint,
                                                                 z_top_m,
                                                                 sigma_eta_m,
                                                                 slope_rms,
                                                                 platform_m,
                                                                 spacing_m,
                                                                 max_extent_m,
                                                                 expected);
      cs::MeshSpan span;
      span.footprint = {footprint.x0, footprint.y0, footprint.x1, footprint.y1};
      span.z_top_m = z_top_m;
      cs::PatchHeights heights{};
      heights.reference_m = 0.0;
      heights.span_m = 4.0 * sigma_eta_m;
      heights.slope = kSeaPatchSlopeSigmas * slope_rms;
      cs::Rectangle got;
      const curf::Status status = cs::surface_patch_rectangle(span,
                                                              heights,
                                                              platform_m.data(),
                                                              0,
                                                              platform_m.size(),
                                                              spacing_m,
                                                              max_extent_m,
                                                              got);
      if (status.code != expected_code) {
        ++mismatches;
        continue;
      }
      if (expected_code == curf::StatusCode::invalid_argument) ++refused;
      if (expected_code == curf::StatusCode::work_limit) ++capped;
      if (expected_code != curf::StatusCode::ok) continue;
      ++compared;
      if (expected.x1 - expected.x0 >= max_extent_m || expected.y1 - expected.y0 >= max_extent_m)
        ++cut;
      if (!same_bits(got.x0, expected.x0) || !same_bits(got.y0, expected.y0) ||
          !same_bits(got.x1, expected.x1) || !same_bits(got.y1, expected.y1))
        ++mismatches;
    }
    log.note("cases " + std::to_string(kCases) + ", rectangles compared " +
             std::to_string(compared) + " (cut " + std::to_string(cut) + "), refused " +
             std::to_string(refused) + ", over the cap " + std::to_string(capped));
    log.equal("cases whose status or rectangle bits differ", mismatches, 0);
    log.is_true("every path covered", compared > 1000 && refused > 0 && capped > 0 && cut > 0);
    return log.finish();
  }

  // ---------------------------------------------------------------------------------------
  // row_vertices
  // ---------------------------------------------------------------------------------------

  template <class T>
  bool upload(const std::vector<T>& host, DeviceBuffer& device) {
    return curf::is_ok(device.reserve(host.size() * sizeof(T))) &&
           cudaMemcpy(device.data(),
                      host.data(),
                      host.size() * sizeof(T),
                      cudaMemcpyHostToDevice) == cudaSuccess;
  }

  template <class T>
  bool download(const DeviceBuffer& device, std::vector<T>& host) {
    return cudaMemcpy(host.data(),
                      device.data(),
                      host.size() * sizeof(T),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
  }

  int row_vertices() {
    CheckLog log("row_vertices");
    SeededGenerator random(20261110);
    const cs::PatchLattice patch{-7, 3, 13, 9, -1, 7, 0.5};
    const std::size_t vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
    const std::uint32_t keys = 3;
    const double weights[] = {0.0, 0.37109375, 0.8125, 1.0, random.uniform()};

    // Spectral: the old kernel's columns, with and without displacement.
    for (const bool displaced : {false, true}) {
      const std::uint32_t width = displaced ? 6 : 4;
      std::vector<float> samples(vertex_count * keys * width);
      for (float& value : samples) value = static_cast<float>(random.uniform(-3.0, 3.0));
      DeviceBuffer device_samples, old_vertices, old_velocities, new_vertices, new_velocities;
      bool ok = upload(samples, device_samples) &&
                curf::is_ok(old_vertices.reserve(3 * vertex_count * sizeof(double))) &&
                curf::is_ok(new_vertices.reserve(3 * vertex_count * sizeof(double))) &&
                curf::is_ok(old_velocities.reserve(3 * vertex_count * sizeof(float))) &&
                curf::is_ok(new_velocities.reserve(3 * vertex_count * sizeof(float)));
      std::size_t differing = 0;
      for (const double weight : weights)
        for (std::uint32_t first = 0; first < keys && ok; ++first) {
          const std::uint32_t second = (first + 1) % keys;
          ok = curf::is_ok(complex_scene_test::launch_sea_patch_row_vertices(
                   patch,
                   static_cast<const float*>(device_samples.data()),
                   {width, displaced ? 4 : -1},
                   first,
                   second,
                   weight,
                   static_cast<double*>(old_vertices.data()),
                   static_cast<float*>(old_velocities.data()),
                   nullptr)) &&
               curf::is_ok(
                   cs::launch_surface_row_vertices(patch,
                                                   static_cast<const float*>(device_samples.data()),
                                                   {width, 1, displaced ? 4 : -1},
                                                   first,
                                                   second,
                                                   weight,
                                                   static_cast<double*>(new_vertices.data()),
                                                   static_cast<float*>(new_velocities.data()),
                                                   nullptr)) &&
               cudaDeviceSynchronize() == cudaSuccess;
          std::vector<double> old_v(3 * vertex_count), new_v(3 * vertex_count);
          std::vector<float> old_u(3 * vertex_count), new_u(3 * vertex_count);
          ok = ok && download(old_vertices, old_v) && download(new_vertices, new_v) &&
               download(old_velocities, old_u) && download(new_velocities, new_u);
          if (ok)
            differing +=
                (std::memcmp(old_v.data(), new_v.data(), old_v.size() * sizeof(double)) != 0) +
                (std::memcmp(old_u.data(), new_u.data(), old_u.size() * sizeof(float)) != 0);
        }
      log.is_true(std::string("spectral kernels ran") + (displaced ? " (displacement)" : ""), ok);
      log.equal(
          std::string("spectral calls whose bits differ") + (displaced ? " (displacement)" : ""),
          static_cast<std::int64_t>(differing),
          0);
    }

    // Static: no velocity column; elevations relative to the reference height.
    for (const bool displaced : {false, true}) {
      const std::uint32_t width = displaced ? 3 : 1;
      std::vector<float> samples(vertex_count * width);
      for (float& value : samples) value = static_cast<float>(random.uniform(30.0, 45.0));
      cs::PatchLattice lifted = patch;
      lifted.reference_m = 37.25;
      DeviceBuffer device_samples, vertices, velocities;
      std::vector<float> filled(3 * vertex_count, -1.0f);
      bool ok = upload(samples, device_samples) &&
                curf::is_ok(vertices.reserve(3 * vertex_count * sizeof(double))) &&
                upload(filled, velocities) &&
                curf::is_ok(cs::launch_surface_row_vertices(
                    lifted,
                    static_cast<const float*>(device_samples.data()),
                    {width, -1, displaced ? 1 : -1},
                    0,
                    0,
                    0.0,
                    static_cast<double*>(vertices.data()),
                    static_cast<float*>(velocities.data()),
                    nullptr)) &&
                cudaDeviceSynchronize() == cudaSuccess;
      std::vector<double> got(3 * vertex_count);
      std::vector<float> speeds(3 * vertex_count);
      ok = ok && download(vertices, got) && download(velocities, speeds);
      std::size_t nonzero = 0, wrong = 0;
      for (std::size_t vertex = 0; ok && vertex < vertex_count; ++vertex) {
        for (int axis = 0; axis < 3; ++axis) {
          std::uint32_t bits = 0;
          std::memcpy(&bits, &speeds[3 * vertex + axis], sizeof(bits));
          nonzero += bits != 0u;
        }
        const std::size_t a = vertex % (patch.nx + 1ull), b = vertex / (patch.nx + 1ull);
        const float* sample = samples.data() + vertex * width;
        double x_m = double(patch.i0 + std::int32_t(a) - patch.center_i) * patch.spacing_m;
        double y_m = double(patch.j0 + std::int32_t(b) - patch.center_j) * patch.spacing_m;
        if (displaced) {
          x_m += (1.0 - 0.0) * double(sample[1]) + 0.0 * double(sample[1]);
          y_m += (1.0 - 0.0) * double(sample[2]) + 0.0 * double(sample[2]);
        }
        const double z_m = ((1.0 - 0.0) * double(sample[0]) + 0.0 * double(sample[0])) - 37.25;
        wrong += !same_bits(got[3 * vertex], x_m) || !same_bits(got[3 * vertex + 1], y_m) ||
                 !same_bits(got[3 * vertex + 2], z_m);
      }
      log.is_true(std::string("static kernel ran") + (displaced ? " (displacement)" : ""), ok);
      log.equal("static velocity components that are not +0.0f", std::int64_t(nonzero), 0);
      log.equal("static vertices that differ from the sample minus the reference",
                std::int64_t(wrong),
                0);
    }
    return log.finish();
  }

  // ---------------------------------------------------------------------------------------
  // material_lookup
  // ---------------------------------------------------------------------------------------

  curf::complex_scene::PoSurface material(double real, double imaginary, double sigma_h_m) {
    curf::complex_scene::PoSurface surface{};
    surface.relative_permittivity = {real, imaginary};
    surface.specular_scale = 1.0;
    surface.roughness_sigma_h_m = sigma_h_m;
    surface.magnetic_current = true;
    return surface;
  }

  int material_lookup() {
    CheckLog log("material_lookup");
    SeededGenerator random(20261111);
    std::size_t wrong = 0, checked = 0;
    for (int lattice_index = 0; lattice_index < 50; ++lattice_index) {
      const std::int32_t meshes = 1 + int(random.uniform() * 500.0);
      const cs::SurfaceLattice lattice{meshes,
                                       int(random.uniform(-300.0, 300.0)),
                                       int(random.uniform(-300.0, 300.0)),
                                       1u + std::uint32_t(random.uniform() * 40.0),
                                       1u + std::uint32_t(random.uniform() * 40.0)};
      std::vector<cs::PoSurface> surfaces(std::size_t(meshes), material(1.0, -1e12, 0.0));
      std::vector<cs::PoSurface> table;
      for (int entry = 0; entry < 5; ++entry)
        table.push_back(material(5.0 + entry, -1.0 - entry, 0.001 * entry));
      std::vector<std::uint32_t> index(std::size_t(lattice.nx) * lattice.ny);
      for (std::uint32_t& value : index) value = std::uint32_t(random.uniform() * 5.0);
      const cs::PoSurface fallback = material(70.0, -40.0, 0.002);
      cs::sbr_detail::PosedRowFrame frame{nullptr,
                                          nullptr,
                                          nullptr,
                                          nullptr,
                                          0,
                                          nullptr,
                                          nullptr,
                                          0,
                                          lattice,
                                          fallback,
                                          table.data(),
                                          index.data()};
      cs::sbr_detail::PosedRowFrame no_index = frame;
      no_index.surface_materials = nullptr;
      no_index.cell_materials = nullptr;
      const std::int32_t faces = meshes + std::int32_t(2 * lattice.nx * lattice.ny);
      for (int sample = 0; sample < 200; ++sample) {
        const std::int32_t face = std::int32_t(random.uniform() * faces);
        ++checked;
        if (face < meshes) {
          wrong += &frame.surface(surfaces.data(), face) != &surfaces[std::size_t(face)];
          wrong += &no_index.surface(surfaces.data(), face) != &surfaces[std::size_t(face)];
          continue;
        }
        // The face's lattice cell (i, j) as SurfaceLattice defines it, then its entry.
        const std::uint32_t local = std::uint32_t(face - meshes);
        const std::int32_t i = lattice.i0 + std::int32_t((local / 2) % lattice.nx);
        const std::int32_t j = lattice.j0 + std::int32_t((local / 2) / lattice.nx);
        const std::size_t cell =
            std::size_t(j - lattice.j0) * lattice.nx + std::size_t(i - lattice.i0);
        wrong += &frame.surface(surfaces.data(), face) != &table[index[cell]];
        wrong += &no_index.surface(surfaces.data(), face) != &no_index.surface_default;
      }
    }
    log.note("faces checked " + std::to_string(checked));
    log.equal("faces given another material", std::int64_t(wrong), 0);
    return log.finish();
  }

  // ---------------------------------------------------------------------------------------
  // static_reference
  // ---------------------------------------------------------------------------------------

  struct HostExtent {
    double lowest_m = std::numeric_limits<double>::infinity();
    double highest_m = -std::numeric_limits<double>::infinity();
    double slope = 0.0;
    double nonfinite = 0.0;
  };

  // The plane z = a x + b y + c through three points, solved by Cramer's rule: |(a, b)|.
  double host_slope(const std::array<double, 3>& p0,
                    const std::array<double, 3>& p1,
                    const std::array<double, 3>& p2) {
    const double x1 = p1[0] - p0[0], y1 = p1[1] - p0[1], z1 = p1[2] - p0[2];
    const double x2 = p2[0] - p0[0], y2 = p2[1] - p0[1], z2 = p2[2] - p0[2];
    const double det = x1 * y2 - x2 * y1;
    const double a = (z1 * y2 - z2 * y1) / det;
    const double b = (x1 * z2 - x2 * z1) / det;
    return std::hypot(a, b);
  }

  HostExtent host_extent(const cs::PatchLattice& patch,
                         const std::vector<float>& samples,
                         std::uint32_t width,
                         int displacement) {
    const std::size_t row = patch.nx + 1ull;
    auto vertex = [&](std::size_t a, std::size_t b) {
      const float* sample = samples.data() + (b * row + a) * width;
      std::array<double, 3> point{
          double(patch.i0 + std::int64_t(a) - patch.center_i) * patch.spacing_m,
          double(patch.j0 + std::int64_t(b) - patch.center_j) * patch.spacing_m,
          double(sample[0])};
      if (displacement >= 0) {
        point[0] += double(sample[displacement]);
        point[1] += double(sample[displacement + 1]);
      }
      return point;
    };
    HostExtent extent;
    for (std::size_t b = 0; b <= patch.ny; ++b)
      for (std::size_t a = 0; a <= patch.nx; ++a) {
        const std::array<double, 3> point = vertex(a, b);
        if (!std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(point[2])) {
          extent.nonfinite += 1.0;
          continue;
        }
        extent.lowest_m = std::min(extent.lowest_m, point[2]);
        extent.highest_m = std::max(extent.highest_m, point[2]);
      }
    // Triangles (v00, v10, v11) and (v00, v11, v01) of every cell (trace/surface_grid.hpp).
    for (std::size_t j = 0; j < patch.ny; ++j)
      for (std::size_t i = 0; i < patch.nx; ++i) {
        const auto v00 = vertex(i, j), v10 = vertex(i + 1, j), v11 = vertex(i + 1, j + 1),
                   v01 = vertex(i, j + 1);
        for (const double slope : {host_slope(v00, v10, v11), host_slope(v00, v11, v01)})
          if (std::isfinite(slope)) extent.slope = std::max(extent.slope, slope);
      }
    return extent;
  }

  int static_reference() {
    CheckLog log("static_reference");
    SeededGenerator random(20261112);
    const cs::PatchLattice patch{-9, -4, 17, 11, -1, 1, 0.5};
    const std::size_t vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
    struct Grid {
      std::string name;
      std::uint32_t width;
      int displacement;
      std::function<void(std::size_t, double, double, float*)> fill;
    };
    const std::vector<Grid> grids = {
        {"flat at 0", 1, -1, [](std::size_t, double, double, float* s) { s[0] = 0.0f; }},
        {"flat at 37.5", 1, -1, [](std::size_t, double, double, float* s) { s[0] = 37.5f; }},
        {"plane (0.08, 0.05) at 2 m",
         1,
         -1,
         [](std::size_t, double x, double y, float* s) {
           s[0] = static_cast<float>(2.0 + 0.08 * x + 0.05 * y);
         }},
        {"plane (-0.08, -0.05) at 2 m",
         1,
         -1,
         [](std::size_t, double x, double y, float* s) {
           s[0] = static_cast<float>(2.0 - 0.08 * x - 0.05 * y);
         }},
        {"random heights",
         1,
         -1,
         [&random](std::size_t, double, double, float* s) {
           s[0] = static_cast<float>(random.uniform(10.0, 12.0));
         }},
        {"random heights with displacement",
         3,
         1,
         [&random](std::size_t, double, double, float* s) {
           s[0] = static_cast<float>(random.uniform(-1.0, 1.0));
           s[1] = static_cast<float>(random.uniform(-0.05, 0.05));
           s[2] = static_cast<float>(random.uniform(-0.05, 0.05));
         }},
        {"a NaN elevation and an infinite displacement",
         3,
         1,
         [](std::size_t vertex, double x, double y, float* s) {
           s[0] = vertex == 17 ? std::numeric_limits<float>::quiet_NaN()
                               : static_cast<float>(1.0 + 0.01 * x - 0.02 * y);
           s[1] = vertex == 40 ? std::numeric_limits<float>::infinity() : 0.0f;
           s[2] = 0.0f;
         }},
    };
    for (const Grid& grid : grids) {
      std::vector<float> samples(vertex_count * grid.width);
      for (std::size_t vertex = 0; vertex < vertex_count; ++vertex) {
        const std::size_t a = vertex % (patch.nx + 1ull), b = vertex / (patch.nx + 1ull);
        const double x_m = double(patch.i0 + std::int64_t(a)) * patch.spacing_m;
        const double y_m = double(patch.j0 + std::int64_t(b)) * patch.spacing_m;
        grid.fill(vertex, x_m, y_m, samples.data() + vertex * grid.width);
      }
      const HostExtent expected = host_extent(patch, samples, grid.width, grid.displacement);
      DeviceBuffer device_samples, device_extent;
      cs::PatchExtent got{};
      const bool ok = upload(samples, device_samples) &&
                      curf::is_ok(device_extent.reserve(sizeof(cs::PatchExtent))) &&
                      curf::is_ok(cs::launch_surface_patch_extent(
                          patch,
                          static_cast<const float*>(device_samples.data()),
                          {grid.width, -1, grid.displacement},
                          static_cast<cs::PatchExtent*>(device_extent.data()),
                          nullptr)) &&
                      cudaMemcpy(&got, device_extent.data(), sizeof(got), cudaMemcpyDeviceToHost) ==
                          cudaSuccess;
      log.is_true(grid.name + ": kernel ran", ok);
      log.equal(grid.name + ": nonfinite vertices",
                std::int64_t(got.nonfinite),
                std::int64_t(expected.nonfinite));
      log.is_true(grid.name + ": lowest elevation, exactly",
                  same_bits(got.lowest_m, expected.lowest_m));
      log.is_true(grid.name + ": highest elevation, exactly",
                  same_bits(got.highest_m, expected.highest_m));
      // A patch with a nonfinite vertex is refused, so its slope bound is not used.
      if (expected.nonfinite > 0.0) continue;
      if (expected.slope == 0.0)
        log.is_true(grid.name + ": slope bound exactly 0", got.slope == 0.0);
      else
        log.near_rel(grid.name + ": slope bound", got.slope, expected.slope, 1e-12);
    }
    return log.finish();
  }

  // ---------------------------------------------------------------------------------------
  // The static plan
  // ---------------------------------------------------------------------------------------

  // plane_fit: the extent kernel's least-squares plane and residuals against FP64 on the same
  // f32 samples (no displacement), and bitwise across launches.
  struct HostPlane {
    double mean = 0.0, a = 0.0, b = 0.0, residual = 0.0, residual_slope = 0.0;
  };

  HostPlane host_plane(const cs::PatchLattice& patch, const std::vector<float>& samples) {
    const std::size_t row = patch.nx + 1ull;
    const auto dx = [&](std::size_t a) { return (double(a) - 0.5 * patch.nx) * patch.spacing_m; };
    const auto dy = [&](std::size_t b) { return (double(b) - 0.5 * patch.ny) * patch.spacing_m; };
    double sz = 0.0, sxz = 0.0, syz = 0.0, sxx = 0.0, syy = 0.0;
    for (std::size_t b = 0; b <= patch.ny; ++b)
      for (std::size_t a = 0; a <= patch.nx; ++a) {
        const double z = samples[b * row + a];
        sz += z;
        sxz += dx(a) * z;
        syz += dy(b) * z;
        sxx += dx(a) * dx(a);
        syy += dy(b) * dy(b);
      }
    HostPlane plane;
    plane.mean = sz / double(row * (patch.ny + 1ull));
    plane.a = sxz / sxx;
    plane.b = syz / syy;
    for (std::size_t b = 0; b <= patch.ny; ++b)
      for (std::size_t a = 0; a <= patch.nx; ++a)
        plane.residual = std::max(plane.residual,
                                  std::abs(double(samples[b * row + a]) -
                                           (plane.mean + plane.a * dx(a) + plane.b * dy(b))));
    const auto vertex = [&](std::size_t a, std::size_t b) {
      return std::array<double, 3>{dx(a), dy(b), double(samples[b * row + a])};
    };
    const auto gradient_distance = [&](const std::array<double, 3>& p0,
                                       const std::array<double, 3>& p1,
                                       const std::array<double, 3>& p2) {
      const double x1 = p1[0] - p0[0], y1 = p1[1] - p0[1], z1 = p1[2] - p0[2];
      const double x2 = p2[0] - p0[0], y2 = p2[1] - p0[1], z2 = p2[2] - p0[2];
      const double det = x1 * y2 - x2 * y1;
      return std::hypot((z1 * y2 - z2 * y1) / det - plane.a, (x1 * z2 - x2 * z1) / det - plane.b);
    };
    for (std::size_t j = 0; j < patch.ny; ++j)
      for (std::size_t i = 0; i < patch.nx; ++i) {
        const auto v00 = vertex(i, j), v10 = vertex(i + 1, j), v11 = vertex(i + 1, j + 1),
                   v01 = vertex(i, j + 1);
        plane.residual_slope = std::max({plane.residual_slope,
                                         gradient_distance(v00, v10, v11),
                                         gradient_distance(v00, v11, v01)});
      }
    return plane;
  }

  int plane_fit() {
    CheckLog log("plane_fit");
    SeededGenerator random(20261113);
    const cs::PatchLattice patch{-21, 6, 23, 17, -9, 14, 0.5};
    const std::size_t vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
    struct Grid {
      std::string name;
      std::function<double(double, double)> z;
    };
    std::vector<Grid> grids;
    for (int k = 0; k < 6; ++k) {
      const double a = random.uniform(-0.5, 0.5), b = random.uniform(-0.5, 0.5);
      const double c = random.uniform(-40.0, 40.0);
      grids.push_back({"plane " + std::to_string(k),
                       [a, b, c](double x, double y) { return c + a * x + b * y; }});
    }
    grids.push_back({"plane + bump", [](double x, double y) {
                       return 3.0 + 0.2 * x - 0.1 * y +
                              1.5 *
                                  std::exp(-((x + 3.0) * (x + 3.0) + (y - 9.0) * (y - 9.0)) / 8.0);
                     }});
    grids.push_back({"ridge", [](double, double y) {
                       return 12.0 + 4.0 * std::max(0.0, 1.0 - std::abs(y - 7.5) / 3.0);
                     }});
    for (const Grid& grid : grids) {
      std::vector<float> samples(vertex_count);
      for (std::size_t vertex = 0; vertex < vertex_count; ++vertex) {
        const std::size_t a = vertex % (patch.nx + 1ull), b = vertex / (patch.nx + 1ull);
        samples[vertex] =
            static_cast<float>(grid.z(double(patch.i0 + std::int64_t(a)) * patch.spacing_m,
                                      double(patch.j0 + std::int64_t(b)) * patch.spacing_m));
      }
      const HostPlane expected = host_plane(patch, samples);
      DeviceBuffer device_samples, device_extent;
      std::array<cs::PatchExtent, 3> got{};
      bool ok = upload(samples, device_samples) &&
                curf::is_ok(device_extent.reserve(sizeof(cs::PatchExtent)));
      for (cs::PatchExtent& extent : got)
        ok = ok &&
             curf::is_ok(cs::launch_surface_patch_extent(
                 patch,
                 static_cast<const float*>(device_samples.data()),
                 {1, -1, -1},
                 static_cast<cs::PatchExtent*>(device_extent.data()),
                 nullptr)) &&
             cudaMemcpy(&extent, device_extent.data(), sizeof(extent), cudaMemcpyDeviceToHost) ==
                 cudaSuccess;
      log.is_true(grid.name + ": kernel ran", ok);
      const cs::PatchExtent& extent = got[0];
      const auto relative = [](double value) { return 1e-12 * std::max(1.0, std::abs(value)); };
      log.near_abs(grid.name + ": mean", extent.mean_m, expected.mean, relative(expected.mean));
      log.near_abs(grid.name + ": a", extent.a, expected.a, relative(expected.a));
      log.near_abs(grid.name + ": b", extent.b, expected.b, relative(expected.b));
      log.near_abs(grid.name + ": residual (m)", extent.residual_m, expected.residual, 1e-12);
      log.near_abs(grid.name + ": residual slope",
                   extent.residual_slope,
                   expected.residual_slope,
                   1e-12);
      log.is_true(grid.name + ": bitwise across 3 launches",
                  std::memcmp(&got[0], &got[1], sizeof(got[0])) == 0 &&
                      std::memcmp(&got[0], &got[2], sizeof(got[0])) == 0);
    }
    return log.finish();
  }

  // static_plan: the plane rule contains every specular point of the 8 box corners (mirror
  // construction, FP64), the flat branch is surface_patch_rectangle bit for bit, and a radar
  // below the plane is refused.
  std::array<double, 3> mirror_specular(const std::array<double, 3>& q,
                                        const std::array<double, 3>& radar,
                                        double c,
                                        double a,
                                        double b) {
    // The plane a x + b y - z + c = 0.
    const std::array<double, 3> normal{a, b, -1.0};
    const auto dot = [](const std::array<double, 3>& u, const std::array<double, 3>& v) {
      return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    };
    const double distance = (dot(normal, q) + c) / dot(normal, normal);
    const std::array<double, 3> image{q[0] - 2.0 * distance * normal[0],
                                      q[1] - 2.0 * distance * normal[1],
                                      q[2] - 2.0 * distance * normal[2]};
    const std::array<double, 3> step{image[0] - radar[0], image[1] - radar[1], image[2] - radar[2]};
    const double t = -(dot(normal, radar) + c) / dot(normal, step);
    return {radar[0] + t * step[0], radar[1] + t * step[1], radar[2] + t * step[2]};
  }

  int static_plan() {
    CheckLog log("static_plan");
    SeededGenerator random(20261114);
    constexpr int kCases = 10000;
    constexpr double kSpacing = 0.5;
    int planned = 0, outside = 0, refused_wrongly = 0, specular_points = 0, resampled = 0;
    for (int index = 0; index < kCases; ++index) {
      const double a = random.uniform(-0.3, 0.3), b = random.uniform(-0.3, 0.3);
      const double c = random.uniform(-30.0, 30.0);
      const double x0 = random.uniform(-100.0, 100.0), y0 = random.uniform(-100.0, 100.0);
      cs::MeshSpan span;
      span.footprint.add(x0, y0);
      span.footprint.add(x0 + random.uniform(0.5, 20.0), y0 + random.uniform(0.5, 20.0));
      const double cx = 0.5 * (span.footprint.x0 + span.footprint.x1);
      const double cy = 0.5 * (span.footprint.y0 + span.footprint.y1);
      const double surface_m = c + a * cx + b * cy;
      span.z_low_m = surface_m + random.uniform(-1.0, 0.5);
      span.z_top_m = span.z_low_m + random.uniform(0.2, 10.0);
      // One look at 5..30 km, horizontal grazing 3..70 deg (an interval's looks share their
      // direction; the plan sweeps toward its lowest-grazing look), resampled until the grazing
      // over the plane is at least 2 deg.
      std::vector<std::array<double, 3>> radars;
      const int looks = 1;
      for (int look = 0; look < looks; ++look) {
        for (;;) {
          const double range = random.uniform(5000.0, 30000.0);
          const double azimuth = random.uniform(0.0, 2.0 * complex_scene_test::kPi);
          const double grazing = random.uniform(3.0, 70.0) * complex_scene_test::kPi / 180.0;
          const std::array<double, 3> radar{cx + range * std::cos(grazing) * std::cos(azimuth),
                                            cy + range * std::cos(grazing) * std::sin(azimuth),
                                            surface_m + range * std::sin(grazing)};
          const double norm = std::sqrt(1.0 + a * a + b * b);
          const double w[3] = {radar[0] - cx, radar[1] - cy, radar[2] - surface_m};
          const double length = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
          const double sine = (-a * w[0] - b * w[1] + w[2]) / (norm * length);
          if (std::asin(sine) >= 2.0 * complex_scene_test::kPi / 180.0) {
            radars.push_back(radar);
            break;
          }
          ++resampled;
        }
      }
      cs::PatchHeights heights{};
      heights.lowest_m = surface_m - 1.0;
      heights.highest_m = surface_m + 1.0;
      heights.reference_m = surface_m;
      heights.span_m = 1.0;
      heights.slope = std::hypot(a, b);
      heights.plane_x_m = cx;
      heights.plane_y_m = cy;
      heights.plane_z_m = surface_m;
      heights.plane_a = a;
      heights.plane_b = b;
      const double ground_m =
          surface_m + 0.5 * (std::abs(a) * (span.footprint.x1 - span.footprint.x0) +
                             std::abs(b) * (span.footprint.y1 - span.footprint.y0));
      double horizon_rad = 0.0, horizon_x = 0.0, horizon_y = 0.0;
      cs::Rectangle patch;
      cs::PatchPlanLook look{};
      curf::Status status = cs::horizon_look(span,
                                             radars.data(),
                                             0,
                                             radars.size(),
                                             ground_m,
                                             horizon_rad,
                                             horizon_x,
                                             horizon_y);
      if (curf::is_ok(status))
        status = cs::static_patch_rectangle(span,
                                            heights,
                                            radars.data(),
                                            0,
                                            radars.size(),
                                            kSpacing,
                                            1.0e7,
                                            ground_m,
                                            horizon_rad,
                                            horizon_x,
                                            horizon_y,
                                            patch,
                                            look);
      if (!curf::is_ok(status)) {
        ++refused_wrongly;
        continue;
      }
      ++planned;
      for (const std::array<double, 3>& radar : radars)
        for (int corner = 0; corner < 8; ++corner) {
          const std::array<double, 3> q{(corner & 1) ? span.footprint.x1 : span.footprint.x0,
                                        (corner & 2) ? span.footprint.y1 : span.footprint.y0,
                                        (corner & 4) ? span.z_top_m : span.z_low_m};
          if (q[2] <= c + a * q[0] + b * q[1]) continue;
          ++specular_points;
          const std::array<double, 3> s = mirror_specular(q, radar, c, a, b);
          const bool inside = s[0] >= patch.x0 - 1e-9 && s[0] <= patch.x1 + 1e-9 &&
                              s[1] >= patch.y0 - 1e-9 && s[1] <= patch.y1 + 1e-9;
          if (!inside && outside < 3)
            log.note("outside: case " + std::to_string(index) + " corner (" + std::to_string(q[0]) +
                     ", " + std::to_string(q[1]) + ", " + std::to_string(q[2]) + ") specular (" +
                     std::to_string(s[0]) + ", " + std::to_string(s[1]) + ") patch x [" +
                     std::to_string(patch.x0) + ", " + std::to_string(patch.x1) + "] y [" +
                     std::to_string(patch.y0) + ", " + std::to_string(patch.y1) + "] a " +
                     std::to_string(a) + " b " + std::to_string(b) + " radar (" +
                     std::to_string(radar[0]) + ", " + std::to_string(radar[1]) + ", " +
                     std::to_string(radar[2]) + ")");
          outside += inside ? 0 : 1;
        }
    }
    log.note("cases " + std::to_string(kCases) + ", planned " + std::to_string(planned) +
             ", specular points " + std::to_string(specular_points) + ", looks resampled " +
             std::to_string(resampled));
    log.equal("cases refused", refused_wrongly, 0);
    log.equal("specular points outside the rectangle (1e-9 m)", outside, 0);

    // The flat branch (a = b = 0, lo == hi) is surface_patch_rectangle bit for bit.
    int flat_mismatches = 0, flat_cases = 0;
    for (int index = 0; index < 2000; ++index) {
      cs::MeshSpan span;
      const double x0 = random.uniform(-100.0, 100.0), y0 = random.uniform(-100.0, 100.0);
      span.footprint.add(x0, y0);
      span.footprint.add(x0 + random.uniform(0.5, 20.0), y0 + random.uniform(0.5, 20.0));
      const double h = random.uniform(-10.0, 40.0);
      span.z_low_m = h + random.uniform(-1.0, 0.5);
      span.z_top_m = span.z_low_m + random.uniform(0.2, 10.0);
      const double range = random.uniform(500.0, 30000.0), azimuth = random.uniform(0.0, 6.28);
      const double grazing = random.uniform(0.05, 1.3);
      const std::array<double, 3> radar{range * std::cos(grazing) * std::cos(azimuth),
                                        range * std::cos(grazing) * std::sin(azimuth),
                                        h + range * std::sin(grazing)};
      cs::PatchHeights heights{};
      heights.lowest_m = heights.highest_m = heights.reference_m = heights.plane_z_m = h;
      double horizon_rad = 0.0, horizon_x = 0.0, horizon_y = 0.0;
      cs::Rectangle got, expected;
      cs::PatchPlanLook look{};
      const curf::Status looked =
          cs::horizon_look(span, &radar, 0, 1, h, horizon_rad, horizon_x, horizon_y);
      const curf::Status planned_status = cs::static_patch_rectangle(span,
                                                                     heights,
                                                                     &radar,
                                                                     0,
                                                                     1,
                                                                     kSpacing,
                                                                     2000.0,
                                                                     h,
                                                                     horizon_rad,
                                                                     horizon_x,
                                                                     horizon_y,
                                                                     got,
                                                                     look);
      const curf::Status reference =
          cs::surface_patch_rectangle(span, heights, &radar, 0, 1, kSpacing, 2000.0, expected, h);
      ++flat_cases;
      if (looked.code != curf::StatusCode::ok || planned_status.code != reference.code ||
          (curf::is_ok(reference) &&
           (!same_bits(got.x0, expected.x0) || !same_bits(got.y0, expected.y0) ||
            !same_bits(got.x1, expected.x1) || !same_bits(got.y1, expected.y1))))
        ++flat_mismatches;
    }
    log.equal("flat cases (of " + std::to_string(flat_cases) +
                  ") whose bits differ from surface_patch_rectangle",
              flat_mismatches,
              0);

    // A radar below the plane is refused.
    {
      cs::MeshSpan span;
      span.footprint = {-1.0, -1.0, 1.0, 1.0};
      span.z_low_m = 0.0;
      span.z_top_m = 2.0;
      cs::PatchHeights heights{};
      heights.lowest_m = -1.0;
      heights.highest_m = 1.0;
      heights.plane_a = 0.3;
      const std::array<double, 3> radar{5000.0, 0.0, 100.0};  // under the plane rising along +x
      cs::Rectangle patch;
      cs::PatchPlanLook look{};
      const curf::Status status = cs::static_patch_rectangle(span,
                                                             heights,
                                                             &radar,
                                                             0,
                                                             1,
                                                             kSpacing,
                                                             2000.0,
                                                             0.0,
                                                             0.1,
                                                             -1.0,
                                                             0.0,
                                                             patch,
                                                             look);
      log.is_true("psi_p <= 0 refused invalid_argument",
                  status.code == curf::StatusCode::invalid_argument);
    }
    return log.finish();
  }

  // union_clamp: the merge and clamp of unite_and_clamp on crafted boxes.
  int union_clamp() {
    CheckLog log("union_clamp");
    const auto shares = [](const std::vector<cs::LatticeBox>& boxes) {
      for (std::size_t p = 0; p < boxes.size(); ++p)
        for (std::size_t q = p + 1; q < boxes.size(); ++q)
          if (boxes[p].shares_cell(boxes[q])) return true;
      return false;
    };
    {  // Three boxes, two sharing a cell after snapping, one touching only along an edge.
      std::vector<cs::LatticeBox> boxes{{0, 0, 10, 10}, {9, 9, 20, 15}, {20, 0, 30, 5}};
      std::vector<std::size_t> of{0, 1, 2};
      const std::vector<cs::ClusterBox> clusters{{{2, 2, 8, 8}, 0.0, -1.0, 0.5},
                                                 {{12, 10, 18, 14}, 0.0, -1.0, 0.4},
                                                 {{22, 1, 28, 4}, 0.0, -1.0, 0.6}};
      const curf::Status status = cs::unite_and_clamp(boxes, of, clusters, 100);
      log.status_ok("merge", status);
      log.equal("boxes after the merge", std::int64_t(boxes.size()), 2);
      log.is_true("no two boxes share a cell", !shares(boxes));
      log.is_true("the clusters follow their boxes", of == std::vector<std::size_t>{0, 0, 1});
      log.is_true("the merged box is the union", boxes[0] == cs::LatticeBox{0, 0, 20, 15});
    }
    {  // Merges that cascade: A-B share, then the union shares with C.
      std::vector<cs::LatticeBox> boxes{{0, 0, 4, 4}, {3, 3, 8, 8}, {7, 0, 9, 2}, {20, 20, 21, 21}};
      std::vector<std::size_t> of{0, 1, 2, 3};
      const std::vector<cs::ClusterBox> clusters(4, {{0, 0, 0, 0}, 1.0, 0.0, 0.5});
      std::vector<cs::ClusterBox> calm = clusters;
      calm[0].calm = {1, 1, 2, 2};
      calm[1].calm = {4, 4, 6, 6};
      calm[2].calm = {7, 0, 8, 1};
      calm[3].calm = {20, 20, 21, 21};
      log.status_ok("cascade", cs::unite_and_clamp(boxes, of, calm, 100));
      log.equal("boxes after the cascade", std::int64_t(boxes.size()), 2);
      log.is_true("no two boxes share a cell", !shares(boxes));
      log.is_true("the cascade's union", boxes[0] == cs::LatticeBox{0, 0, 9, 8});
    }
    {  // Clamp: sides longer than n_max cut on the radar side, keeping the far side.
      for (const double toward_y : {-1.0, 1.0}) {
        std::vector<cs::LatticeBox> boxes{{-3, -500, 3, 7}};
        std::vector<std::size_t> of{0};
        const std::vector<cs::ClusterBox> clusters{{{-2, 0, 2, 6}, 0.0, toward_y, 0.3}};
        const curf::Status status = cs::unite_and_clamp(boxes, of, clusters, 40);
        if (toward_y < 0.0) {
          log.status_ok("clamp toward -y", status);
          log.is_true("cut to 40 cells keeping the far side (+y)",
                      boxes[0] == cs::LatticeBox{-3, -33, 3, 7});
          log.is_true("every side at most n_max",
                      boxes[0].i1 - boxes[0].i0 <= 40 && boxes[0].j1 - boxes[0].j0 <= 40);
          log.is_true("the calm box stays inside", boxes[0].contains(clusters[0].calm));
        } else {
          // The radar on the +y side: the cut keeps y [-500, -460), which removes the calm box.
          log.is_true("a cut through a calm box refuses work_limit",
                      status.code == curf::StatusCode::work_limit);
        }
      }
    }
    {  // The lowest-grazing member sets the direction of a merged box.
      std::vector<cs::LatticeBox> boxes{{0, -100, 4, 4}, {2, 0, 6, 4}};
      std::vector<std::size_t> of{0, 1};
      const std::vector<cs::ClusterBox> clusters{{{0, 0, 4, 4}, -1.0, -1.0, 0.2},
                                                 {{2, 0, 6, 4}, 1.0, 1.0, 0.5}};
      log.status_ok("merge then clamp", cs::unite_and_clamp(boxes, of, clusters, 50));
      log.is_true("cut by the lowest-grazing member (toward -y)",
                  boxes.size() == 1 && boxes[0].j0 == -46 && boxes[0].j1 == 4);
    }
    return log.finish();
  }

  // horizon: the device search's largest blocking step on crafted elevation rows against the
  // FP64 rule: a step at distance d blocks when its elevation is above the ground and at
  // least z_low + d tan(grazing) - step_rise.
  int horizon() {
    CheckLog log("horizon");
    cs::HorizonLine line{};
    line.x0 = -2.0;
    line.y0 = -1.0;
    line.x1 = 2.0;
    line.y1 = 1.0;
    line.edge_points_x = 9;
    line.edge_points_y = 5;
    line.steps = 4000;
    line.toward_x = 0.0;
    line.toward_y = -1.0;
    line.spacing_m = 0.5;
    line.ground_m = 0.0;
    line.z_low_m = 0.0;
    const double grazing = 40.0 * complex_scene_test::kPi / 180.0;
    line.tan_grazing = std::tan(grazing);
    line.step_rise_m = line.spacing_m * line.tan_grazing;
    const std::size_t starts = 2 * (line.edge_points_x + line.edge_points_y);
    const std::size_t count = starts * line.steps;
    struct Row {
      std::string name;
      std::function<float(std::size_t start, double d)> z;
      bool zero;  // H must be 0
    };
    const std::vector<Row> rows = {
        {"flat", [](std::size_t, double) { return 0.0F; }, true},
        {"descending", [](std::size_t, double d) { return static_cast<float>(-0.2 * d); }, true},
        {"a ramp steeper than the look",
         [](std::size_t, double d) { return static_cast<float>(0.9 * d + 0.01); },
         false},
        {"a crest at 19 m",
         [](std::size_t, double d) {
           return static_cast<float>(21.0 * std::max(0.0, 1.0 - std::abs(d - 19.0) / 10.0));
         },
         false},
        {"a crest at 19 m, NaN beyond 40 m",
         [](std::size_t start, double d) {
           return d > 40.0 ? std::numeric_limits<float>::quiet_NaN()
                           : static_cast<float>((17.0 + 0.1 * double(start % 3)) *
                                                std::max(0.0, 1.0 - std::abs(d - 19.0) / 10.0));
         },
         false},
        {"a wall beyond the NaN band",
         [](std::size_t, double d) {
           return d > 40.0 && d < 60.0 ? std::numeric_limits<float>::quiet_NaN()
                                       : (d >= 60.0 ? 1000.0F : 0.0F);
         },
         false},
    };
    for (const Row& row : rows) {
      std::vector<float> samples(count);
      std::uint32_t expected = 0;
      for (std::size_t start = 0; start < starts; ++start)
        for (std::uint32_t m = 1; m <= line.steps; ++m) {
          const double d = double(m) * line.spacing_m;
          const float z = row.z(start, d);
          samples[start * line.steps + (m - 1)] = z;
          const double zd = double(z);
          if (zd > line.ground_m && zd >= line.z_low_m + d * line.tan_grazing - line.step_rise_m)
            expected = std::max(expected, m);
        }
      DeviceBuffer device_samples, largest;
      std::uint32_t got = 0;
      const bool ok =
          upload(samples, device_samples) && curf::is_ok(largest.reserve(sizeof(std::uint32_t))) &&
          curf::is_ok(
              cs::launch_surface_horizon_reach(line,
                                               static_cast<const float*>(device_samples.data()),
                                               1,
                                               static_cast<std::uint32_t*>(largest.data()),
                                               nullptr)) &&
          cudaMemcpy(&got, largest.data(), sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess;
      log.is_true(row.name + ": kernel ran", ok);
      const double h = cs::horizon_reach_m(got, line.spacing_m, 2000.0);
      const double h_expected = cs::horizon_reach_m(expected, line.spacing_m, 2000.0);
      log.equal(row.name + ": largest blocking step", got, expected);
      log.is_true(row.name + ": H exactly (" + std::to_string(h) + " m)", same_bits(h, h_expected));
      if (row.zero) log.is_true(row.name + ": H = 0", h == 0.0);
    }
    // The search's points: the edges' starts and their steps.
    {
      cs::HorizonLine small = line;
      small.steps = 3;
      const std::size_t n = 2 * (small.edge_points_x + small.edge_points_y) * small.steps;
      DeviceBuffer points, times;
      std::vector<float> host(3 * n);
      std::vector<std::uint32_t> index(n);
      const bool ok =
          curf::is_ok(points.reserve(host.size() * sizeof(float))) &&
          curf::is_ok(times.reserve(n * sizeof(std::uint32_t))) &&
          curf::is_ok(cs::launch_surface_horizon_points(small,
                                                        static_cast<float*>(points.data()),
                                                        static_cast<std::uint32_t*>(times.data()),
                                                        nullptr)) &&
          download(points, host) && download(times, index);
      log.is_true("points: kernel ran", ok);
      int wrong = 0;
      for (std::size_t k = 0; k < n; ++k) {
        const std::size_t start = k / small.steps;
        const double d = double(k % small.steps + 1) * small.spacing_m;
        double x = 0.0, y = 0.0;
        if (start < 2 * small.edge_points_x) {
          x = small.x0 + (small.x1 - small.x0) * (double(start % small.edge_points_x) /
                                                  double(small.edge_points_x - 1));
          y = start < small.edge_points_x ? small.y0 : small.y1;
        } else {
          const std::size_t e = start - 2 * small.edge_points_x;
          x = e < small.edge_points_y ? small.x0 : small.x1;
          y = small.y0 + (small.y1 - small.y0) *
                             (double(e % small.edge_points_y) / double(small.edge_points_y - 1));
        }
        wrong += host[3 * k] == static_cast<float>(x + d * small.toward_x) &&
                         host[3 * k + 1] == static_cast<float>(y + d * small.toward_y) &&
                         host[3 * k + 2] == 0.0F && index[k] == 0
                     ? 0
                     : 1;
      }
      log.equal("points off the edges' starts and steps", wrong, 0);
    }
    return log.finish();
  }

  // material_dedupe: the device table and index against the rows, bit for bit.
  int material_dedupe() {
    CheckLog log("material_dedupe");
    SeededGenerator random(20261115);
    constexpr std::uint32_t kRows = 1000000;
    constexpr std::uint32_t kPatterns = kRows / 20;
    // Distinct patterns: +0.0 and -0.0 apart, subnormals, ordinary values.
    std::vector<std::array<double, 3>> patterns;
    patterns.push_back({0.0, -0.0, 0.0});
    patterns.push_back({-0.0, -0.0, 0.0});
    patterns.push_back({5.0, 0.0, 0.0});
    patterns.push_back({5.0, -0.0, 0.0});
    patterns.push_back({4.9e-324, -4.9e-324, 2.2e-308});
    patterns.push_back({4.9e-324, -1.0e-310, 0.0});
    while (patterns.size() < kPatterns)
      patterns.push_back(
          {random.uniform(1.0, 80.0), -random.uniform(0.0, 40.0), random.uniform(0.0, 0.03)});
    std::vector<double> rows(3 * std::size_t(kRows));
    for (std::uint32_t k = 0; k < kRows; ++k) {
      const std::array<double, 3>& p =
          k < kPatterns ? patterns[k]
                        : patterns[std::size_t(random.uniform() * kPatterns) % kPatterns];
      std::memcpy(&rows[3 * std::size_t(k)], p.data(), sizeof(p));
    }
    // Every pattern appears (the first kPatterns rows are the patterns), so the count is known.
    std::set<std::array<std::uint64_t, 3>> distinct;
    for (std::uint32_t k = 0; k < kRows; ++k) {
      std::array<std::uint64_t, 3> bits{};
      std::memcpy(bits.data(), &rows[3 * std::size_t(k)], sizeof(bits));
      distinct.insert(bits);
    }
    std::vector<std::uint32_t> cells(kRows);
    for (std::uint32_t k = 0; k < kRows; ++k) cells[k] = kRows - 1 - k;  // a permutation of the box
    cs::PoSurface prototype{};
    prototype.specular_scale = 1.0;
    prototype.magnetic_current = true;
    const std::size_t scratch_bytes = cs::surface_material_scratch_bytes(kRows, kRows);
    DeviceBuffer device_rows, device_cells, index, table, summary, scratch;
    bool ok = upload(rows, device_rows) && upload(cells, device_cells) &&
              curf::is_ok(index.reserve(kRows * sizeof(std::uint32_t))) &&
              curf::is_ok(table.reserve(kRows * sizeof(cs::PoSurface))) &&
              curf::is_ok(summary.reserve(sizeof(cs::SurfaceMaterialSummary))) &&
              curf::is_ok(scratch.reserve(scratch_bytes));
    std::vector<std::vector<cs::PoSurface>> tables;
    std::vector<std::uint32_t> host_index(kRows);
    cs::SurfaceMaterialSummary result{};
    for (int run = 0; run < 3 && ok; ++run) {
      ok = curf::is_ok(cs::launch_surface_material_table(
               static_cast<const double*>(device_rows.data()),
               kRows,
               static_cast<const std::uint32_t*>(device_cells.data()),
               prototype,
               static_cast<std::uint32_t*>(index.data()),
               static_cast<cs::PoSurface*>(table.data()),
               static_cast<cs::SurfaceMaterialSummary*>(summary.data()),
               scratch.data(),
               scratch_bytes,
               nullptr)) &&
           cudaMemcpy(&result, summary.data(), sizeof(result), cudaMemcpyDeviceToHost) ==
               cudaSuccess;
      std::vector<cs::PoSurface> host_table(result.entries);
      ok = ok && download(table, host_table) && download(index, host_index);
      tables.push_back(host_table);
    }
    log.is_true("kernels ran", ok);
    if (!ok) return log.finish();
    log.equal("entries", result.entries, std::int64_t(distinct.size()));
    log.equal("refused rows (none expected)", result.first_refused == cs::kNoRefusedRow ? 0 : 1, 0);
    std::int64_t wrong = 0;
    for (std::uint32_t k = 0; k < kRows; ++k) {
      const std::uint32_t entry = host_index[cells[k]];
      if (entry >= result.entries) {
        ++wrong;
        continue;
      }
      const cs::PoSurface& material = tables[0][entry];
      const double got[3] = {material.relative_permittivity.real(),
                             material.relative_permittivity.imag(),
                             material.roughness_sigma_h_m};
      wrong += std::memcmp(got, &rows[3 * std::size_t(k)], sizeof(got)) == 0 ? 0 : 1;
    }
    log.equal("cells whose material differs from their row (bits)", wrong, 0);
    bool identical = tables.size() == 3;
    for (const auto& t : tables)
      identical = identical && t.size() == tables[0].size() &&
                  std::memcmp(t.data(), tables[0].data(), t.size() * sizeof(cs::PoSurface)) == 0;
    log.is_true("identical tables across 3 runs", identical);

    // The covered cells of overlapping patches, and a refused row.
    {
      const std::vector<cs::BoxPatch> patches{{1, 2, 5, 3}, {4, 3, 6, 4}, {0, 0, 1, 1}};
      constexpr std::uint32_t kBoxNx = 12, kBoxNy = 9;
      std::set<std::uint32_t> expected;
      for (const cs::BoxPatch& p : patches)
        for (std::uint32_t b = 0; b < p.ny; ++b)
          for (std::uint32_t a = 0; a < p.nx; ++a) expected.insert((p.j0 + b) * kBoxNx + p.i0 + a);
      DeviceBuffer marks, covered, count;
      std::uint32_t got_count = 0;
      std::vector<std::uint32_t> got(expected.size());
      const std::size_t bytes =
          cs::surface_material_scratch_bytes(kBoxNx * kBoxNy, expected.size());
      const bool covered_ok =
          curf::is_ok(marks.reserve(kBoxNx * kBoxNy * sizeof(std::uint32_t))) &&
          curf::is_ok(covered.reserve(kBoxNx * kBoxNy * sizeof(std::uint32_t))) &&
          curf::is_ok(count.reserve(sizeof(std::uint32_t))) &&
          curf::is_ok(scratch.reserve(bytes)) &&
          curf::is_ok(cs::launch_surface_covered_cells(patches,
                                                       kBoxNx,
                                                       kBoxNx * kBoxNy,
                                                       static_cast<std::uint32_t*>(marks.data()),
                                                       static_cast<std::uint32_t*>(covered.data()),
                                                       static_cast<std::uint32_t*>(count.data()),
                                                       scratch.data(),
                                                       bytes,
                                                       nullptr)) &&
          cudaMemcpy(&got_count, count.data(), sizeof(got_count), cudaMemcpyDeviceToHost) ==
              cudaSuccess &&
          download(covered, got);
      log.is_true("covered cells: kernels ran", covered_ok);
      log.equal("covered cells", got_count, std::int64_t(expected.size()));
      log.is_true("covered cells ascending and exact",
                  std::vector<std::uint32_t>(expected.begin(), expected.end()) == got);
    }
    {
      std::vector<double> bad = {5.0, -1.0, 0.01, 5.0, 0.5, 0.01, 5.0, -1.0, -0.01};
      std::vector<std::uint32_t> bad_cells{0, 1, 2};
      DeviceBuffer bad_rows, bad_index;
      cs::SurfaceMaterialSummary bad_result{};
      const bool bad_ok =
          upload(bad, bad_rows) && upload(bad_cells, bad_index) &&
          curf::is_ok(cs::launch_surface_material_table(
              static_cast<const double*>(bad_rows.data()),
              3,
              static_cast<const std::uint32_t*>(bad_index.data()),
              prototype,
              static_cast<std::uint32_t*>(index.data()),
              static_cast<cs::PoSurface*>(table.data()),
              static_cast<cs::SurfaceMaterialSummary*>(summary.data()),
              scratch.data(),
              scratch_bytes,
              nullptr)) &&
          cudaMemcpy(&bad_result, summary.data(), sizeof(bad_result), cudaMemcpyDeviceToHost) ==
              cudaSuccess;
      log.is_true("refusals: kernels ran", bad_ok);
      log.equal("first refused row (an active medium at row 1)", bad_result.first_refused, 1);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"plan_bits", plan_bits},
      {"row_vertices", row_vertices},
      {"material_lookup", material_lookup},
      {"static_reference", static_reference},
      {"plane_fit", plane_fit},
      {"static_plan", static_plan},
      {"union_clamp", union_clamp},
      {"horizon", horizon},
      {"material_dedupe", material_dedupe},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_surface_test <check>\n";
    return 2;
  }
  return found->second();
}
