// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The terrain as a scene_sbr surface and environment source:
// - reflectivity: curf.terrain.surface as ISurfaceReflectivity on crafted layers against
//   the FP64 closed forms (mesh_occlusion_reference.hpp), nearest-cell semantics, the contract;
// - placement_source: curf.terrain.placement as IEnvironmentSource.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "mesh_occlusion_checks.hpp"

namespace terrain_test::mesh_occlusion_checks {

  namespace {

    // ---- Small device and tensor helpers ----

    template <typename T>
    struct Device {
      T* data = nullptr;
      std::size_t count = 0;
      Device() = default;
      Device(const Device&) = delete;
      Device& operator=(const Device&) = delete;
      ~Device() {
        if (data != nullptr) cudaFree(data);
      }
      bool allocate(CheckLog& log, std::size_t n) {
        count = n;
        return cuda_ok(
            log,
            "allocate device memory",
            cudaMalloc(reinterpret_cast<void**>(&data), std::max<std::size_t>(n, 1) * sizeof(T)));
      }
      // The copy is complete before the mechanism reads it on its non-blocking stream.
      bool upload(CheckLog& log, const std::vector<T>& host) {
        return allocate(log, host.size()) &&
               cuda_ok(log,
                       "upload",
                       cudaMemcpy(data,
                                  host.data(),
                                  host.size() * sizeof(T),
                                  cudaMemcpyHostToDevice)) &&
               cuda_ok(log, "synchronize the upload", cudaDeviceSynchronize());
      }
      bool download(CheckLog& log, std::vector<T>& host) const {
        host.resize(count);
        return cuda_ok(log,
                       "download",
                       cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
      }
    };

    curf::TensorView view(void* data, curf::DType dtype, std::int64_t rows, std::int64_t width) {
      curf::TensorView v{};
      v.data = data;
      v.dtype = dtype;
      v.device = curf::Device::cuda;
      v.device_id = 0;
      v.rank = width < 0 ? 1 : 2;
      v.shape[0] = rows;
      if (width >= 0) v.shape[1] = width;
      return v;
    }

    bool same_double(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

    constexpr std::array<std::uint8_t, 8> kColumnClasses{kBareSoil,
                                                         kGrass,
                                                         kCrop,
                                                         kShrub,
                                                         kForestBroadleaf,
                                                         kForestConifer,
                                                         kWater,
                                                         kRoad};
    constexpr std::array<float, 5> kMoistures{0.09F, 0.15F, 0.20F, 0.25F, 0.31F};
    constexpr std::array<float, 4> kRmsHeights{0.005F, 0.0081F, 0.0132F, 0.02F};

    mech::CraftedScene materials_scene() {
      mech::CraftedScene scene(-140.0, 60.0, kSpacing, 64, 8);
      scene.for_cells([&](int i, int j, std::size_t c, double, double) {
        const std::uint8_t land = kColumnClasses[static_cast<std::size_t>(i / 8)];
        scene.land_cover[c] = land;
        scene.rows[c] = land == kCrop ? 0.5F : std::numeric_limits<float>::quiet_NaN();
        if (land == kWater) {  // the generator's placeholders: upper moisture, lower rms
          scene.soil_moisture[c] = 0.31F;
          scene.soil_rms[c] = 0.0025F;
        } else if (land == kRoad) {
          scene.soil_moisture[c] = kRoadMoisture;
          scene.soil_rms[c] = kRoadRms;
        } else {
          scene.soil_moisture[c] = kMoistures[static_cast<std::size_t>(j) % kMoistures.size()];
          scene.soil_rms[c] = kRmsHeights[static_cast<std::size_t>(j) % kRmsHeights.size()];
        }
      });
      return scene;
    }

    // The expected row of a layer cell at frequency_hz.
    std::array<double, 3> expected_material(const mech::CraftedScene& scene,
                                            std::size_t cell,
                                            double frequency_hz) {
      const std::uint8_t land = scene.land_cover[cell];
      if (land == kWater) {
        const std::complex<double> eps = mesh_occlusion::fresh_water(frequency_hz);
        return {eps.real(), eps.imag(), mesh_occlusion::kWaterRmsHeight_m};
      }
      const double rms = static_cast<double>(scene.soil_rms[cell]);
      if (land == kRoad) {
        const std::complex<double> eps = mesh_occlusion::asphalt(frequency_hz);
        return {eps.real(), eps.imag(), rms};
      }
      const std::complex<double> eps =
          mesh_occlusion::soil(static_cast<double>(scene.soil_moisture[cell]), frequency_hz);
      return {eps.real(), eps.imag(), rms};
    }

  }  // namespace

  // ======================================================================================
  // reflectivity
  // ======================================================================================

  int reflectivity() {
    CheckLog log("terrain.mesh_occlusion.reflectivity");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    mech::Scene snapshot;
    if (!runtime.create(log) || !plugin.load(log)) return log.finish();

    // The materials table, host only: Dobson at the exact moistures, asphalt, water and concrete,
    // to their 10 printed digits.
    for (const mesh_occlusion::TableRow& row : mesh_occlusion::kTable) {
      for (std::size_t f = 0; f < mesh_occlusion::kTableFrequencies_hz.size(); ++f) {
        const double hz = mesh_occlusion::kTableFrequencies_hz[f];
        const std::string name = std::string(row.name) == "asphalt"       ? "asphalt"
                                 : std::string(row.name) == "fresh water" ? "water"
                                 : std::string(row.name) == "concrete"    ? "concrete"
                                                                          : "soil";
        const std::complex<double> eps = name == "asphalt" ? mesh_occlusion::asphalt(hz)
                                         : name == "water" ? mesh_occlusion::fresh_water(hz)
                                         : name == "concrete"
                                             ? mesh_occlusion::concrete(hz)
                                             : mesh_occlusion::soil(row.moisture, hz);
        const std::string at =
            std::string("materials table ") + row.name + " at " + format(hz * 1e-9) + " GHz";
        log.near_rel(at + ", Re", eps.real(), row.eps[f].real(), 1e-9);
        log.near_rel(at + ", Im", eps.imag(), row.eps[f].imag(), 1e-9);
      }
    }
    // The run carrier matters: 10 GHz against the 9.65 GHz table frequency for soil 0.20.
    log.note(
        "soil 0.20: eps' at 10 GHz / 9.65 GHz - 1 = " +
        format(mesh_occlusion::soil(0.20, 10e9).real() / mesh_occlusion::soil(0.20, 9.65e9).real() -
                   1.0,
               4));

    // preferred_spacing_m: the layer cell, before prepare too.
    {
      TerrainScene quarter;
      quarter.origin_m = {0.0, 0.0};
      quarter.extent_m = {16.0, 16.0};
      quarter.spacing_m = 0.25;
      CreatedModel model;
      const CreateOutcome made = plugin.create(mech::kSurfaceName, scene_yaml(quarter), model);
      auto* mixin =
          made.created() ? dynamic_cast<curf::ISurfaceReflectivity*>(model.handle.object) : nullptr;
      if (log.is_true("a 0.25 m surface is an ISurfaceReflectivity",
                      mixin != nullptr,
                      made.detail()))
        log.near_abs("preferred_spacing_m of a 0.25 m layer (not prepared)",
                     mixin->preferred_spacing_m(),
                     0.25,
                     0.0);
    }

    mech::CraftedScene scene = materials_scene();
    const auto dir = fresh_directory("mesh_occlusion_reflectivity");
    if (!mech::write_scene(log, dir, scene)) return log.finish();
    CreatedModel model;
    const CreateOutcome made =
        plugin.create(mech::kSurfaceName, mech::surface_yaml(scene, dir), model);
    if (!log.is_true("create the crafted surface", made.created(), made.detail()))
      return log.finish();
    auto* mixin = dynamic_cast<curf::ISurfaceReflectivity*>(model.handle.object);
    if (!log.is_true("curf.terrain.surface is an ISurfaceReflectivity", mixin != nullptr))
      return log.finish();
    log.near_abs("preferred_spacing_m before prepare", mixin->preferred_spacing_m(), 0.5, 0.0);
    const curf::ExecCtx ctx = runtime.context();
    log.status_code("reserve_reflectivity before prepare",
                    mixin->reserve_reflectivity(1, ctx),
                    curf::StatusCode::invalid_argument);
    if (!log.status_ok("prepare",
                       model.handle.object->prepare(runtime.run_context(&snapshot.snapshot))) ||
        !cuda_ok(log, "synchronize after prepare", cudaStreamSynchronize(runtime.stream())))
      return log.finish();
    log.near_abs("preferred_spacing_m after prepare", mixin->preferred_spacing_m(), 0.5, 0.0);

    // Points: every cell center and four points 0.49 cell from it (x and y, toward the
    // neighboring columns and rows), relative to a nonzero anchor; then one outside the
    // rectangle and one NaN point.
    const std::array<double, 3> anchor{-128.25, 64.5, 17.0};
    std::vector<float> points;
    std::vector<std::size_t> cell_of;  // the expected cell, or SIZE_MAX for an all-NaN row
    scene.for_cells([&](int, int, std::size_t c, double x, double y) {
      const double d = 0.49 * kSpacing;
      for (const auto& [dx, dy] : std::array<std::array<double, 2>, 5>{
               {{0.0, 0.0}, {d, 0.0}, {-d, 0.0}, {0.0, d}, {0.0, -d}}}) {
        points.push_back(static_cast<float>(x + dx - anchor[0]));
        points.push_back(static_cast<float>(y + dy - anchor[1]));
        points.push_back(3.5F);  // z is ignored
        cell_of.push_back(c);
      }
    });
    const std::size_t outside = cell_of.size();
    points.insert(points.end(), {static_cast<float>(scene.x1() + 1.0 - anchor[0]), 0.0F, 0.0F});
    cell_of.push_back(SIZE_MAX);
    points.insert(points.end(), {std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F});
    cell_of.push_back(SIZE_MAX);
    const std::int64_t n = static_cast<std::int64_t>(cell_of.size());
    log.note("points " + std::to_string(n) + " (outside row " + std::to_string(outside) + ")");

    Device<float> device_points;
    Device<double> device_anchor, nan_anchor;
    Device<double> out;
    if (!device_points.upload(log, points) ||
        !device_anchor.upload(log, {anchor[0], anchor[1], anchor[2]}) ||
        !nan_anchor.upload(log, {anchor[0], std::numeric_limits<double>::quiet_NaN(), anchor[2]}) ||
        !out.allocate(log, 3 * static_cast<std::size_t>(n)))
      return log.finish();
    const curf::TensorView points_view = view(device_points.data, curf::DType::f32, n, 3);
    const curf::TensorView anchor_view = view(device_anchor.data, curf::DType::f64, 3, -1);
    const curf::TensorView out_view = view(out.data, curf::DType::f64, n, 3);

    // A call before reserve_reflectivity.
    log.status_code("reflectivity before reserve_reflectivity",
                    mixin->reflectivity(9.65e9, points_view, anchor_view, out_view, ctx),
                    curf::StatusCode::invalid_argument);
    if (!log.status_ok("reserve_reflectivity(N)", mixin->reserve_reflectivity(n, ctx)))
      return log.finish();

    for (const double hz : mesh_occlusion::kTableFrequencies_hz) {
      const std::string at = " at " + format(hz * 1e-9) + " GHz";
      std::vector<double> rows;
      if (!log.status_ok("reflectivity" + at,
                         mixin->reflectivity(hz, points_view, anchor_view, out_view, ctx)) ||
          !cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream())) ||
          !out.download(log, rows))
        return log.finish();
      std::int64_t wrong = 0, sigma_wrong = 0, nan_wrong = 0;
      double worst = 0.0;
      for (std::size_t k = 0; k < cell_of.size(); ++k) {
        const double* row = rows.data() + 3 * k;
        if (cell_of[k] == SIZE_MAX) {
          nan_wrong += (std::isnan(row[0]) && std::isnan(row[1]) && std::isnan(row[2])) ? 0 : 1;
          continue;
        }
        const std::array<double, 3> e = expected_material(scene, cell_of[k], hz);
        const double magnitude = std::hypot(e[0], e[1]);
        const double error = std::max(std::abs(row[0] - e[0]), std::abs(row[1] - e[1])) / magnitude;
        worst = std::max(worst, error);
        wrong += error <= 1e-12 && row[1] <= 0.0 ? 0 : 1;
        sigma_wrong += same_double(row[2], e[2]) ? 0 : 1;
      }
      log.equal("rows off the closed form by more than 1e-12 |eps|" + at, wrong, 0);
      log.note("largest relative error" + at + ": " + format(worst, 3));
      log.equal("rows whose sigma_h is not the expected value exactly" + at, sigma_wrong, 0);
      log.equal("outside and NaN points not all-NaN" + at, nan_wrong, 0);
    }

    // A NaN anchor part: every row NaN.
    {
      std::vector<double> rows;
      if (log.status_ok("reflectivity with a NaN anchor part",
                        mixin->reflectivity(9.65e9,
                                            points_view,
                                            view(nan_anchor.data, curf::DType::f64, 3, -1),
                                            out_view,
                                            ctx)) &&
          cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream())) &&
          out.download(log, rows)) {
        std::int64_t finite = 0;
        for (const double value : rows) finite += std::isnan(value) ? 0 : 1;
        log.equal("finite values with a NaN anchor part", finite, 0);
      }
    }

    // The contract: every refusal leaves out intact (sentinel bits).
    const double sentinel = -1234.5678;
    std::vector<double> filled(3 * static_cast<std::size_t>(n), sentinel);
    if (!cuda_ok(log,
                 "fill out",
                 cudaMemcpyAsync(out.data,
                                 filled.data(),
                                 filled.size() * sizeof(double),
                                 cudaMemcpyHostToDevice,
                                 runtime.stream())))
      return log.finish();
    const auto refused = [&](const std::string& what,
                             double hz,
                             const curf::TensorView& p,
                             const curf::TensorView& a,
                             const curf::TensorView& o,
                             curf::StatusCode code) {
      log.status_code(what, mixin->reflectivity(hz, p, a, o, ctx), code);
    };
    for (const double hz : {0.0,
                            -1.0,
                            std::numeric_limits<double>::quiet_NaN(),
                            std::numeric_limits<double>::infinity()})
      refused("frequency " + format(hz),
              hz,
              points_view,
              anchor_view,
              out_view,
              curf::StatusCode::invalid_argument);
    curf::TensorView bad = points_view;
    bad.dtype = curf::DType::f64;
    refused("points f64", 9.65e9, bad, anchor_view, out_view, curf::StatusCode::invalid_argument);
    bad = points_view;
    bad.rank = 1;
    refused("points of rank 1",
            9.65e9,
            bad,
            anchor_view,
            out_view,
            curf::StatusCode::invalid_argument);
    bad = points_view;
    bad.shape[1] = 2;
    refused("points [N, 2]",
            9.65e9,
            bad,
            anchor_view,
            out_view,
            curf::StatusCode::invalid_argument);
    bad = points_view;
    bad.device_id = 1;
    refused("points on device 1",
            9.65e9,
            bad,
            anchor_view,
            out_view,
            curf::StatusCode::invalid_argument);
    bad = points_view;
    bad.device = curf::Device::host;
    refused("points on the host",
            9.65e9,
            bad,
            anchor_view,
            out_view,
            curf::StatusCode::invalid_argument);
    bad = anchor_view;
    bad.shape[0] = 2;
    refused("anchor [2]", 9.65e9, points_view, bad, out_view, curf::StatusCode::invalid_argument);
    bad = out_view;
    bad.dtype = curf::DType::f32;
    refused("out f32", 9.65e9, points_view, anchor_view, bad, curf::StatusCode::invalid_argument);
    bad = out_view;
    bad.shape[0] = n - 1;
    refused("out [N - 1, 3]",
            9.65e9,
            points_view,
            anchor_view,
            bad,
            curf::StatusCode::invalid_argument);
    bad = out_view;
    bad.shape[1] = 2;
    refused("out [N, 2]",
            9.65e9,
            points_view,
            anchor_view,
            bad,
            curf::StatusCode::invalid_argument);
    refused("1.0 GHz", 1.0e9, points_view, anchor_view, out_view, curf::StatusCode::not_supported);
    refused("20 GHz", 20.0e9, points_view, anchor_view, out_view, curf::StatusCode::not_supported);
    {
      Device<float> more;
      Device<double> more_out;
      if (more.allocate(log, 3 * static_cast<std::size_t>(n + 1)) &&
          more_out.allocate(log, 3 * static_cast<std::size_t>(n + 1)))
        refused("N + 1 points (above the reserved count)",
                9.65e9,
                view(more.data, curf::DType::f32, n + 1, 3),
                anchor_view,
                view(more_out.data, curf::DType::f64, n + 1, 3),
                curf::StatusCode::work_limit);
    }
    log.status_ok("N = 0",
                  mixin->reflectivity(9.65e9,
                                      view(device_points.data, curf::DType::f32, 0, 3),
                                      anchor_view,
                                      view(out.data, curf::DType::f64, 0, 3),
                                      ctx));
    std::vector<double> after;
    if (cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream())) &&
        out.download(log, after))
      same_bits(log, "out after the refusals and the empty call (sentinel)", after, filled);
    for (const double hz : {1.4e9, 18.0e9})
      log.status_ok("reflectivity at " + format(hz * 1e-9) + " GHz (the range's ends)",
                    mixin->reflectivity(hz, points_view, anchor_view, out_view, ctx));
    cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream()));
    remove_if_passed(log, dir);
    return log.finish();
  }

  // ======================================================================================
  // placement_source
  // ======================================================================================

  int placement_source() {
    CheckLog log("terrain.mesh_occlusion.placement_source");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!runtime.create(log) || !plugin.load(log)) return log.finish();
    mech::CraftedScene scene(-16.0, -16.0, kSpacing, 64, 64);
    const auto dir = fresh_directory("mesh_occlusion_placement_source");
    ob::ObjectsRun run;
    if (!run.make_surface(log, runtime, plugin, dir, scene)) return log.finish();
    pl::Placement placement;
    pl::PlacementSpec spec;
    spec.x = 1.0;
    spec.y = -2.0;
    const CreateOutcome made = placement.create(plugin, pl::placement_yaml(spec));
    if (!log.is_true("create a placement", made.created(), made.detail())) return log.finish();
    const auto* source = dynamic_cast<const curf::IEnvironmentSource*>(placement.model());
    if (!log.is_true("curf.terrain.placement is an IEnvironmentSource", source != nullptr))
      return log.finish();
    log.is_true("environment() is null before bind", source->environment() == nullptr);
    if (!log.status_ok("bind the placement", placement.bind({run.surface()}))) return log.finish();
    const auto* surface = dynamic_cast<const curf::IEnvironmentModel*>(run.surface());
    log.is_true("environment() is the bound terrain's IEnvironmentModel after bind",
                surface != nullptr && source->environment() == surface);
    remove_if_passed(log, dir);
    return log.finish();
  }

}  // namespace terrain_test::mesh_occlusion_checks
