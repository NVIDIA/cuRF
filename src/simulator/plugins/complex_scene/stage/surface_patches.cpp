// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The surface of scene_sbr: settings, statistics, patch planning, materials and
 *        per-request vertices (see surface_patches.hpp).
 */
#include "stage/surface_patches.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/simulation/environment/sea_surface/effective_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/sea_water_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <curf_internal/json.hpp>
#include <limits>
#include <new>
#include <numbers>
#include <string_view>

#include "carriers/equivalent_points.hpp"
#include "po/triangle_po.hpp"
#include "sbr/scene_sbr.hpp"
#include "stage/stage_support.hpp"
#include "surface/surface_materials.hpp"
#include "trace/scene_tracer.hpp"

namespace curf::complex_scene {
  namespace {
    using internal::json_number;

    // The horizon search samples at most this many points per sample() call: 20 MiB of
    // prepare-time scratch.
    constexpr std::uint64_t kHorizonChunk = std::uint64_t{1} << 20;
    // The sub-grid band of sigma_h: [k_max, kSubgridBandRatio k_max).
    constexpr double kSubgridBandRatio = 1000.0;
    // spectral_moments: elevation variance and the two slope variances.
    constexpr int kElevationMoment = 5;
    constexpr int kSlopeAlongMoment = 0;
    constexpr int kSlopeAcrossMoment = 1;
    // k_top: the waves at and above it hold at most this share of the resolved
    // elevation variance; bisection steps resolve it to 2^-kTopSteps k_max.
    constexpr double kPresentVarianceFraction = 1.0e-12;
    constexpr int kTopSteps = 20;
    // Sample keys a TX row may add (its two update keys), and the bytes the surface model
    // holds per sample point (both ocean models keep an FP64 x, y).
    constexpr std::size_t kSampleKeysPerRow = 2;
    constexpr std::size_t kSurfaceModelPointBytes = 2 * sizeof(double);
    // Per covered cell with ISurfaceReflectivity, the prepare-time scratch besides the
    // deduplication's (surface_material_scratch_bytes): its box index (u32), its f32 point and
    // its f64 material row.
    constexpr std::size_t kMaterialScratchBytes =
        sizeof(std::uint32_t) + 3 * sizeof(float) + 3 * sizeof(double);
    // The wake's fields scene_sbr reads (surface/sea_film.hpp), each one column wide.
    constexpr std::uint32_t kFilmFields =
        kEnvFilmElasticity | kEnvBubbleFraction | kEnvFoamCoverage;
    // Per vertex: the film modulus, the bubble void fraction and the foam coverage.
    constexpr std::size_t kFilmValuesPerVertex = 3;

    const Params* present(const Params& object, std::string_view key) {
      const Params* value = find(object, key);
      return value != nullptr && value->kind != ParamKind::null ? value : nullptr;
    }

    double positive(const Params& object,
                    std::string_view key,
                    double fallback,
                    const char* message) {
      const Params* value = present(object, key);
      if (value == nullptr) return fallback;
      const double number_value = number(*value);
      require(number_value > 0.0, message);
      return number_value;
    }

    double within(const Params& object,
                  std::string_view key,
                  double fallback,
                  double lowest,
                  double highest,
                  const char* message) {
      const Params* value = present(object, key);
      if (value == nullptr) return fallback;
      const double number_value = number(*value);
      require(number_value >= lowest && number_value <= highest, message);
      return number_value;
    }

    // Device bytes one TX row holds for a patch: its surface GAS
    // (SceneTracer::kSurfaceBytesPerTriangle per triangle covers the float vertices and
    // indices, the output and the build scratch), its double vertices, float velocities and,
    // with the wake's fields, float films, and per sample key the surface's columns, sample()'s
    // inputs (a float point and a u32 time index) and the surface model's own per-point bytes.
    std::size_t patch_row_bytes(const PatchLattice& patch, std::uint32_t sample_width, bool films) {
      const std::size_t vertices = (patch.nx + 1ull) * (patch.ny + 1ull);
      const std::size_t triangles = 2ull * patch.nx * patch.ny;
      const std::size_t key_bytes = sample_width * sizeof(float) + 3 * sizeof(float) +
                                    sizeof(std::uint32_t) + kSurfaceModelPointBytes;
      const std::size_t film_bytes = films ? kFilmValuesPerVertex * sizeof(float) : 0;
      return triangles * SceneTracer::kSurfaceBytesPerTriangle +
             vertices * (3 * sizeof(double) + 3 * sizeof(float) + film_bytes +
                         kSampleKeysPerRow * key_bytes);
    }

    TensorView device_view(void* data,
                           DType dtype,
                           std::int32_t device,
                           std::int64_t rows,
                           std::int64_t width) {
      TensorView view{};
      view.data = data;
      view.dtype = dtype;
      view.device = Device::cuda;
      view.device_id = device;
      view.rank = width < 0 ? 1 : 2;
      view.shape[0] = rows;
      if (width >= 0) view.shape[1] = width;
      return view;
    }

    // The patch of a lattice box: its frame's origin is the box's middle lattice point.
    PatchLattice lattice_of(const LatticeBox& box, double spacing_m) {
      return {static_cast<std::int32_t>(box.i0),
              static_cast<std::int32_t>(box.j0),
              static_cast<std::uint32_t>(box.i1 - box.i0),
              static_cast<std::uint32_t>(box.j1 - box.j0),
              static_cast<std::int32_t>((box.i0 + box.i1) / 2),
              static_cast<std::int32_t>((box.j0 + box.j1) / 2),
              spacing_m};
    }

    // The lattice cells a rectangle touches; invalid_argument when empty or beyond
    // +-2^30 cells.
    Status snapped(const Rectangle& rectangle, double spacing_m, LatticeBox& box) {
      box = {static_cast<std::int64_t>(std::floor(rectangle.x0 / spacing_m)),
             static_cast<std::int64_t>(std::floor(rectangle.y0 / spacing_m)),
             static_cast<std::int64_t>(std::ceil(rectangle.x1 / spacing_m)),
             static_cast<std::int64_t>(std::ceil(rectangle.y1 / spacing_m))};
      if (box.i1 - box.i0 < 1 || box.j1 - box.j0 < 1 || box.i0 < -(std::int64_t(1) << 30) ||
          box.i1 > (std::int64_t(1) << 30) || box.j0 < -(std::int64_t(1) << 30) ||
          box.j1 > (std::int64_t(1) << 30))
        return invalid("complex scene scene_sbr: a surface patch is empty or too far out");
      return success();
    }

    // Overlapping rectangles merge into their union; members[k] lists the inputs of
    // output k.
    void merge(std::vector<Rectangle>& rectangles, std::vector<std::vector<std::size_t>>& members) {
      members.assign(rectangles.size(), {});
      for (std::size_t index = 0; index < rectangles.size(); ++index) members[index] = {index};
      for (bool merged = true; merged;) {
        merged = false;
        for (std::size_t first = 0; first < rectangles.size() && !merged; ++first)
          for (std::size_t second = first + 1; second < rectangles.size() && !merged; ++second)
            if (rectangles[first].overlaps(rectangles[second])) {
              rectangles[first].add(rectangles[second]);
              rectangles.erase(rectangles.begin() + std::ptrdiff_t(second));
              members[first].insert(members[first].end(),
                                    members[second].begin(),
                                    members[second].end());
              members.erase(members.begin() + std::ptrdiff_t(second));
              merged = true;
            }
      }
    }

  }  // namespace

  SurfacePatchSettings::SurfacePatchSettings(const Params& params) {
    const Params* block = present(params, "surface_patch");
    if (block == nullptr) return;
    given = true;
    spacing_given = present(*block, "spacing_m") != nullptr;
    sea_water_given = present(*block, "sea_temperature_c") != nullptr ||
                      present(*block, "salinity_psu") != nullptr;
    spacing_m = positive(*block,
                         "spacing_m",
                         spacing_m,
                         "complex scene surface_patch.spacing_m must be > 0");
    max_extent_m = positive(*block,
                            "max_extent_m",
                            max_extent_m,
                            "complex scene surface_patch.max_extent_m must be > 0");
    update_s =
        positive(*block, "update_s", update_s, "complex scene surface_patch.update_s must be > 0");
    temperature_c = within(*block,
                           "sea_temperature_c",
                           temperature_c,
                           -2.0,
                           29.0,
                           "complex scene surface_patch.sea_temperature_c must be in [-2, 29] "
                           "(the Meissner-Wentz model's validity)");
    salinity_psu = within(*block,
                          "salinity_psu",
                          salinity_psu,
                          0.0,
                          40.0,
                          "complex scene surface_patch.salinity_psu must be in [0, 40] (the "
                          "Meissner-Wentz model's validity)");
    if (const Params* roughness = present(*block, "roughness")) {
      const ParamString model = text(*roughness);
      require(equal(model, "miller_brown") || equal(model, "ament"),
              "complex scene surface_patch.roughness must be miller_brown or ament");
      ament = equal(model, "ament");
    }
    if (const Params* every = present(*block, "sample_every_pulse")) {
      require(every->kind == ParamKind::boolean,
              "complex scene surface_patch.sample_every_pulse must be true or false");
      sample_every_pulse = every->value.boolean;
    }
    if (const Params* foam = present(*block, "foam_void_fraction")) {
      foam_void_fraction = number(*foam);
      require(foam_void_fraction > 0.0 && foam_void_fraction < 1.0,
              "complex scene surface_patch.foam_void_fraction must be in (0, 1)");
    }
  }

  Status SurfacePatches::bind(IEnvironmentModel* surface) noexcept {
    surface_ = surface;
    reflectivity_ = nullptr;
    if (surface == nullptr)
      return settings_.given ? invalid(
                                   "complex scene scene_sbr's surface_patch block needs the "
                                   "surface slot bound")
                             : success();
    const std::uint32_t provided = surface->fields();
    if ((provided & kEnvElevation) == 0)
      return invalid("complex scene scene_sbr needs a surface with elevation");
    // Columns in ascending field bits: elevation, orbital velocity, displacement.
    fields_ = kEnvElevation;
    columns_ = {1, -1, -1};
    if ((provided & kEnvOrbitalVelocity) != 0) {
      fields_ |= kEnvOrbitalVelocity;
      columns_ = {4, 1, -1};
    }
    if ((provided & kEnvDisplacement) != 0) {
      fields_ |= kEnvDisplacement;
      columns_.displacement = static_cast<std::int32_t>(columns_.width);
      columns_.width += 2;
    }
    // The wake's film, bubble and foam columns follow, in bit order, when provided.
    film_fields_ = provided & kFilmFields;
    wind_field_ = (provided & kEnvWindVelocity) != 0;
    if ((film_fields_ & kEnvFilmElasticity) != 0 && !wind_field_)
      log(LogLevel::warning,
          "complex scene scene_sbr: the surface provides a surface film but no wind field, so "
          "the film does not damp the surface faces' roughness");
    if ((film_fields_ & kEnvFoamCoverage) != 0 && settings_.foam_void_fraction == 0.0)
      return invalid(
          "complex scene scene_sbr: surface_patch.foam_void_fraction (in (0, 1)) is required "
          "with a surface that provides foam coverage");
    fields_ |= film_fields_;
    for (const std::uint32_t field : {kEnvFilmElasticity, kEnvBubbleFraction, kEnvFoamCoverage}) {
      if ((film_fields_ & field) == 0) continue;
      const auto column = static_cast<std::int32_t>(columns_.width++);
      if (field == kEnvFilmElasticity) columns_.elasticity = column;
      if (field == kEnvBubbleFraction) columns_.bubble_fraction = column;
      if (field == kEnvFoamCoverage) columns_.foam_coverage = column;
    }
    // A model's materials, and its preferred spacing unless surface_patch.spacing_m is set.
    reflectivity_ = dynamic_cast<ISurfaceReflectivity*>(surface);
    if (reflectivity_ != nullptr && !settings_.spacing_given) {
      const double preferred_m = reflectivity_->preferred_spacing_m();
      if (!(preferred_m >= 0.0) || !std::isfinite(preferred_m))
        return invalid("complex scene scene_sbr: the surface's preferred spacing is not finite");
      if (preferred_m > 0.0) settings_.spacing_m = preferred_m;
    }
    return success();
  }

  double SurfacePatches::k_max_rad_m() const noexcept {
    return std::numbers::pi / settings_.spacing_m;
  }

  double SurfacePatches::shortest_period_s() const noexcept {
    return moving() ? 2.0 * std::numbers::pi / std::sqrt(curf::kStandardGravity * k_top_rad_m_)
                    : std::numeric_limits<double>::infinity();
  }

  double SurfacePatches::default_anchor_max_s() const noexcept {
    return moving() ? shortest_period_s() / 40.0 : 0.0;
  }

  PoSurface SurfacePatches::surface() const noexcept {
    PoSurface surface{};
    surface.relative_permittivity = {permittivity_.real(), permittivity_.imag()};
    surface.perfect_conductor = false;
    surface.specular_scale = 1.0;
    surface.roughness_sigma_h_m = sigma_h_m_;
    surface.ament_roughness = settings_.ament;
    surface.magnetic_current = true;
    return surface;
  }

  SeaFilmView SurfacePatches::film_view() const noexcept {
    SeaFilmView view{};
    view.water_permittivity = {permittivity_.real(), permittivity_.imag()};
    view.foam_permittivity = {foam_permittivity_.real(), foam_permittivity_.imag()};
    view.sigma_h_m = sigma_h_m_;
    if (film_fields_ == 0) return view;
    const auto* table = static_cast<const double*>(film_table_.data());
    view.elasticity_count = film_table_nodes_;
    view.elasticity_nodes_n_m = table;
    view.sigma_h_nodes_m = table + film_table_nodes_;
    return view;
  }

  Status SurfacePatches::band_moments(const ExecCtx& context,
                                      double k_lo_rad_m,
                                      double k_hi_rad_m,
                                      std::array<double, kMomentCount>& out) noexcept {
    Status status = moments_.reserve(sizeof(out));
    if (is_ok(status))
      status = surface_->spectral_moments(
          {k_lo_rad_m, k_hi_rad_m},
          device_view(moments_.data(), DType::f64, context.device, kMomentCount, -1),
          context);
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(out.data(),
                                           moments_.data(),
                                           sizeof(out),
                                           cudaMemcpyDeviceToHost,
                                           context.stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(context.stream));
    return status;
  }

  Status SurfacePatches::prepare(const RunContext& run,
                                 double carrier_hz,
                                 cudaStream_t stream) noexcept {
    if (surface_ == nullptr) return success();
    device_ = run.device;
    carrier_hz_ = carrier_hz;
    const ExecCtx context{stream, run.device, run.alloc, TensorView{}, RngKey{}, nullptr};
    const double k_max = k_max_rad_m();
    const bool velocity = (fields_ & kEnvOrbitalVelocity) != 0;
    std::array<double, kMomentCount> subgrid{}, resolved{};
    Status status = band_moments(context, k_max, kSubgridBandRatio * k_max, subgrid);
    // The kind: no spectrum and no orbital velocity is a static surface; the mixed
    // kinds are refused.
    static_ = status.code == StatusCode::not_supported;
    if (static_) {
      if (velocity)
        return invalid(
            "complex scene scene_sbr: the surface has orbital velocity but no spectral moments "
            "(not_supported); a moving surface needs its spectrum and a static one has no "
            "orbital velocity");
      if (settings_.update_s > 0.0)
        return invalid(
            "complex scene scene_sbr: surface_patch.update_s applies to a moving surface; this "
            "surface is static");
      if (settings_.sample_every_pulse)
        return invalid(
            "complex scene scene_sbr: surface_patch.sample_every_pulse applies to a moving "
            "surface; this surface is static");
      sigma_h_m_ = 0.0;
      sigma_eta_m_ = 0.0;
      slope_rms_ = 0.0;
      k_top_rad_m_ = 0.0;
    } else {
      if (is_ok(status)) status = band_moments(context, 0.0, k_max, resolved);
      if (!is_ok(status)) return status;
      if (!velocity)
        return invalid(
            "complex scene scene_sbr: the surface has spectral moments but no orbital velocity; "
            "a moving surface needs its orbital velocity");
      if (reflectivity_ != nullptr)
        return invalid(
            "complex scene scene_sbr: a spectral (moving) surface with ISurfaceReflectivity is "
            "not supported; its materials apply to a static surface");
      sigma_h_m_ = std::sqrt(subgrid[kElevationMoment]);
      sigma_eta_m_ = std::sqrt(resolved[kElevationMoment]);
      slope_rms_ = std::sqrt(resolved[kSlopeAlongMoment] + resolved[kSlopeAcrossMoment]);
      if (!std::isfinite(sigma_h_m_) || !std::isfinite(sigma_eta_m_) || !std::isfinite(slope_rms_))
        return invalid("complex scene scene_sbr: the surface's spectral moments are not finite");

      // The highest resolved wavenumber present, by bisection on the elevation
      // variance of [k, k_max); 0 for a still resolved sea (calm, or sub-grid waves only).
      k_top_rad_m_ = 0.0;
      const double resolved_variance_m2 = resolved[kElevationMoment];
      if (resolved_variance_m2 > 0.0) {
        double low = 0.0, high = k_max;
        for (int step = 0; step < kTopSteps && is_ok(status); ++step) {
          const double middle = 0.5 * (low + high);
          std::array<double, kMomentCount> above{};
          status = band_moments(context, middle, k_max, above);
          if (above[kElevationMoment] > kPresentVarianceFraction * resolved_variance_m2)
            low = middle;
          else
            high = middle;
        }
        if (!is_ok(status)) return status;
        k_top_rad_m_ = high;
      }
    }

    // The default material serves every face without ISurfaceReflectivity, whose own
    // materials make the sea-water settings meaningless.
    if (reflectivity_ != nullptr) {
      if (settings_.sea_water_given)
        return invalid(
            "complex scene scene_sbr: surface_patch.sea_temperature_c and salinity_psu set the "
            "default material, which a surface with ISurfaceReflectivity does not use");
    } else {
      permittivity_ = sea_surface::sea_water_permittivity(carrier_hz,
                                                          settings_.temperature_c,
                                                          settings_.salinity_psu);
      if (!std::isfinite(permittivity_.real()) || !std::isfinite(permittivity_.imag()))
        return invalid("complex scene scene_sbr: the sea-water permittivity is not finite");
    }
    if ((film_fields_ & kEnvFoamCoverage) != 0) {
      const c128 foam = sea_surface::foam_permittivity({permittivity_.real(), permittivity_.imag()},
                                                       settings_.foam_void_fraction);
      foam_permittivity_ = {foam.real(), foam.imag()};
    }
    if (settings_.update_s > 0.0)
      update_s_ = settings_.update_s;
    else
      update_s_ = moving() ? shortest_period_s() / 50.0 : 0.0;
    return success();
  }

  Status SurfacePatches::static_heights(const PatchLattice& patch,
                                        PatchHeights& heights,
                                        cudaStream_t stream) noexcept {
    const std::size_t vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
    EnvSampleCapacity capacity{};
    capacity.max_points = static_cast<std::int64_t>(vertex_count);
    capacity.max_times = 1;
    capacity.fields = fields_;
    const ExecCtx context{stream, device_, nullptr, TensorView{}, RngKey{}, nullptr};
    PatchExtent extent{};
    Status status = surface_->reserve_samples(capacity, context);
    if (is_ok(status)) status = samples_.reserve(vertex_count * columns_.width * sizeof(float));
    if (is_ok(status))
      status = sample(patch, {first_time_s_}, static_cast<float*>(samples_.data()), stream);
    if (is_ok(status)) status = moments_.reserve(std::max(sizeof(PatchExtent), 6 * sizeof(double)));
    if (is_ok(status))
      status = launch_surface_patch_extent(patch,
                                           static_cast<const float*>(samples_.data()),
                                           columns_,
                                           static_cast<PatchExtent*>(moments_.data()),
                                           stream);
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(&extent,
                                           moments_.data(),
                                           sizeof(extent),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status)) return status;
    if (extent.nonfinite > 0.0 || !std::isfinite(extent.lowest_m) ||
        !std::isfinite(extent.highest_m)) {
      log(LogLevel::error,
          "complex scene scene_sbr: the surface patch x [" +
              json_number(patch.i0 * patch.spacing_m) + ", " +
              json_number(static_cast<double>(patch.i0 + std::int64_t(patch.nx)) *
                          patch.spacing_m) +
              "] m, y [" + json_number(patch.j0 * patch.spacing_m) + ", " +
              json_number(static_cast<double>(patch.j0 + std::int64_t(patch.ny)) *
                          patch.spacing_m) +
              "] m has " + json_number(extent.nonfinite) + " samples that are not finite");
      return invalid(
          "complex scene scene_sbr: a surface patch reaches outside the surface's area (its "
          "samples are NaN or not finite)");
    }
    if (!std::isfinite(extent.slope))
      return invalid("complex scene scene_sbr: a static surface patch has a vertical triangle");
    heights.lowest_m = extent.lowest_m;
    heights.highest_m = extent.highest_m;
    // + 0.0 turns a -0.0 middle into +0.0, so a flat surface at 0 has the sea's origin.
    heights.reference_m = 0.5 * (extent.lowest_m + extent.highest_m) + 0.0;
    heights.span_m = 0.5 * (extent.highest_m - extent.lowest_m);
    heights.slope = extent.slope;
    heights.plane_z_m = extent.mean_m;
    heights.plane_a = extent.a;
    heights.plane_b = extent.b;
    heights.plane_x_m = double(2 * std::int64_t(patch.i0) + patch.nx) * (0.5 * patch.spacing_m);
    heights.plane_y_m = double(2 * std::int64_t(patch.j0) + patch.ny) * (0.5 * patch.spacing_m);
    heights.residual_m = extent.residual_m;
    heights.residual_slope = extent.residual_slope;
    if (!std::isfinite(extent.a) || !std::isfinite(extent.b) || !std::isfinite(extent.residual_m) ||
        !std::isfinite(extent.residual_slope))
      return invalid("complex scene scene_sbr: a static surface patch has a vertical triangle");
    return success();
  }

  Status SurfacePatches::horizon(const MeshSpan& span,
                                 double ground_m,
                                 double grazing_rad,
                                 double toward_x,
                                 double toward_y,
                                 double& horizon_m,
                                 Rectangle& area,
                                 cudaStream_t stream) noexcept {
    horizon_m = 0.0;
    constexpr double kUnbounded = std::numeric_limits<double>::infinity();
    area = {-kUnbounded, -kUnbounded, kUnbounded, kUnbounded};
    const Rectangle& footprint = span.footprint;
    const HorizonSearch search =
        horizon_search(footprint, settings_.spacing_m, settings_.max_extent_m);
    const std::uint64_t total = search.points();
    if (total == 0) return success();
    // The prepare-time scratch (points, time index, elevation: 20 B a point) holds at most
    // one chunk, so the search needs no memory-plan row.
    const std::uint64_t count = std::min<std::uint64_t>(total, kHorizonChunk);
    try {
      const double center_x = 0.5 * (footprint.x0 + footprint.x1);
      const double center_y = 0.5 * (footprint.y0 + footprint.y1);
      const double tan_grazing = std::tan(grazing_rad);
      const HorizonLine line{footprint.x0 - center_x,
                             footprint.y0 - center_y,
                             footprint.x1 - center_x,
                             footprint.y1 - center_y,
                             search.edge_points_x,
                             search.edge_points_y,
                             search.steps,
                             toward_x,
                             toward_y,
                             settings_.spacing_m,
                             ground_m,
                             span.z_low_m,
                             tan_grazing,
                             settings_.spacing_m * tan_grazing};
      // The anchor (the footprint's center, z = 0) and the one time, t0.
      const std::vector<double> inputs = {center_x, center_y, 0.0, first_time_s_};
      EnvSampleCapacity capacity{};
      capacity.max_points = static_cast<std::int64_t>(count);
      capacity.max_times = 1;
      capacity.fields = kEnvElevation;
      const ExecCtx context{stream, device_, nullptr, TensorView{}, RngKey{}, nullptr};
      // Prepare-time scratch of one chunk, released on return.
      internal::DeviceBuffer points, time_index, elevations, device_inputs, results;
      std::uint32_t largest = 0;
      Rectangle finite;
      bool nonfinite = false;
      Status status = surface_->reserve_samples(capacity, context);
      if (is_ok(status)) status = points.reserve(3 * count * sizeof(float));
      if (is_ok(status)) status = time_index.reserve(count * sizeof(std::uint32_t));
      if (is_ok(status)) status = elevations.reserve(count * sizeof(float));
      if (is_ok(status)) status = results.reserve(sizeof(HorizonBounds) + sizeof(std::uint32_t));
      if (is_ok(status)) status = queue_upload(inputs, device_inputs, stream);
      auto* bounds = static_cast<HorizonBounds*>(results.data());
      auto* chunk_largest = reinterpret_cast<std::uint32_t*>(static_cast<char*>(results.data()) +
                                                             sizeof(HorizonBounds));
      EnvSampleOptions options{};
      options.k_max_rad_m = k_max_rad_m();
      for (std::uint64_t first = 0; is_ok(status) && first < total; first += count) {
        HorizonLine chunk = line;
        chunk.first = first;
        chunk.count = std::min<std::uint64_t>(count, total - first);
        const auto points_in_chunk = static_cast<std::int64_t>(chunk.count);
        status = launch_surface_horizon_points(chunk,
                                               static_cast<float*>(points.data()),
                                               static_cast<std::uint32_t*>(time_index.data()),
                                               stream);
        if (is_ok(status))
          status = surface_->sample(
              kEnvElevation,
              epoch_,
              device_view(points.data(), DType::f32, device_, points_in_chunk, 3),
              device_view(device_inputs.data(), DType::f64, device_, 3, -1),
              device_view(static_cast<double*>(device_inputs.data()) + 3,
                          DType::f64,
                          device_,
                          1,
                          -1),
              device_view(time_index.data(), DType::u32, device_, points_in_chunk, -1),
              options,
              device_view(elevations.data(), DType::f32, device_, points_in_chunk, 1),
              context);
        if (is_ok(status))
          status = launch_surface_horizon_reach(chunk,
                                                static_cast<const float*>(elevations.data()),
                                                1,
                                                chunk_largest,
                                                stream);
        if (is_ok(status))
          status = launch_surface_horizon_bounds(chunk,
                                                 static_cast<const float*>(points.data()),
                                                 static_cast<const float*>(elevations.data()),
                                                 1,
                                                 bounds,
                                                 stream);
        HorizonBounds host_bounds{};
        std::uint32_t host_largest = 0;
        if (is_ok(status))
          status = cuda_status(cudaMemcpyAsync(&host_bounds,
                                               bounds,
                                               sizeof(host_bounds),
                                               cudaMemcpyDeviceToHost,
                                               stream));
        if (is_ok(status))
          status = cuda_status(cudaMemcpyAsync(&host_largest,
                                               chunk_largest,
                                               sizeof(host_largest),
                                               cudaMemcpyDeviceToHost,
                                               stream));
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        if (!is_ok(status)) break;
        largest = std::max(largest, host_largest);
        nonfinite = nonfinite || host_bounds.nonfinite != 0;
        if (host_bounds.x0 <= host_bounds.x1) {
          finite.add(center_x + double(host_bounds.x0), center_y + double(host_bounds.y0));
          finite.add(center_x + double(host_bounds.x1), center_y + double(host_bounds.y1));
        }
      }
      if (!is_ok(status)) return status;
      horizon_m = horizon_reach_m(largest, settings_.spacing_m, settings_.max_extent_m);
      if (nonfinite) area = finite;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene horizon search allocation failed");
    }
  }

  Status SurfacePatches::plan(const CollectionLooks& looks,
                              const std::vector<std::int64_t>& anchors,
                              const std::vector<const MeshModel*>& meshes,
                              std::int32_t first_face,
                              cudaStream_t stream) noexcept {
    if (surface_ == nullptr) return success();
    try {
      epoch_ = looks.epoch;
      first_time_s_ = looks.times_s.front();
      anchors_ = anchors;
      const std::size_t look_count = looks.times_s.size();
      const std::size_t mesh_count = meshes.size();
      const double spacing_m = settings_.spacing_m;

      // Every mesh's bounding-box corners posed at every look.
      std::vector<std::vector<MeshRowPose>> poses(mesh_count);
      std::vector<std::array<Vec3, 8>> corners(mesh_count);
      for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
        const MeshBounds bounds = mesh_bounds(meshes[mesh]->mesh());
        for (int corner = 0; corner < 8; ++corner)
          corners[mesh][corner] = {(corner & 1) ? bounds.highest_m[0] : bounds.lowest_m[0],
                                   (corner & 2) ? bounds.highest_m[1] : bounds.lowest_m[1],
                                   (corner & 4) ? bounds.highest_m[2] : bounds.lowest_m[2]};
        poses[mesh].assign(look_count, MeshRowPose{});
        PoseScratch scratch(look_count);
        const Status status = meshes[mesh]->row_poses(looks.epoch,
                                                      looks.times_s.data(),
                                                      look_count,
                                                      poses[mesh].data(),
                                                      scratch);
        if (!is_ok(status)) return status;
      }

      // A spectral surface's heights, the same for every patch.
      PatchHeights spectral{};
      spectral.reference_m = 0.0;
      spectral.span_m = 4.0 * sigma_eta_m_;
      spectral.slope = kSlopeSigmas * slope_rms_;
      placements_.assign(anchors.size(), {});
      heights_.assign(anchors.size(), {});
      horizons_m_.assign(anchors.size(), {});
      Rectangle run_box;
      for (std::size_t anchor = 0; anchor < anchors.size(); ++anchor) {
        const auto first_look = static_cast<std::size_t>(anchors[anchor]);
        const std::size_t end_look = anchor + 1 < anchors.size()
                                         ? static_cast<std::size_t>(anchors[anchor + 1])
                                         : look_count;

        // Each mesh's footprint and top over the interval, and its interval sphere.
        std::vector<MeshSpan> spans(mesh_count);
        std::vector<Vec3> centers_m(mesh_count);
        std::vector<double> radii_m(mesh_count);
        for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
          for (std::size_t look = first_look; look < end_look; ++look)
            for (const Vec3& corner_m : corners[mesh]) {
              const ScenePoint point_m =
                  mesh_point_in_scene(poses[mesh][look], {corner_m[0], corner_m[1], corner_m[2]});
              spans[mesh].footprint.add(point_m.x_m, point_m.y_m);
              spans[mesh].z_low_m = std::min(spans[mesh].z_low_m, point_m.z_m);
              spans[mesh].z_top_m = std::max(spans[mesh].z_top_m, point_m.z_m);
            }
          const Rectangle& box = spans[mesh].footprint;
          centers_m[mesh] = {0.5 * (box.x0 + box.x1),
                             0.5 * (box.y0 + box.y1),
                             0.5 * (spans[mesh].z_low_m + spans[mesh].z_top_m)};
          radii_m[mesh] = 0.5 *
                          std::hypot(box.x1 - box.x0,
                                     box.y1 - box.y0,
                                     spans[mesh].z_top_m - spans[mesh].z_low_m) *
                          (1.0 + kClusterMarginFraction);
        }
        const std::vector<std::size_t> cluster_of_mesh = sphere_clusters(centers_m, radii_m);

        // Each cluster's footprint and top.
        std::vector<MeshSpan> clusters;
        for (std::size_t cluster = 0;; ++cluster) {
          MeshSpan span;
          bool any = false;
          for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
            if (cluster_of_mesh[mesh] != cluster) continue;
            any = true;
            span.footprint.add(spans[mesh].footprint);
            span.z_low_m = std::min(span.z_low_m, spans[mesh].z_low_m);
            span.z_top_m = std::max(span.z_top_m, spans[mesh].z_top_m);
          }
          if (!any) break;
          clusters.push_back(span);
        }

        std::vector<LatticeBox> boxes;
        std::vector<PatchHeights> box_heights;
        std::vector<double> box_horizons_m;
        if (!static_) {
          // One pass: each cluster's patch, merged and snapped.
          std::vector<Rectangle> rectangles(clusters.size());
          for (std::size_t cluster = 0; cluster < clusters.size(); ++cluster) {
            const Status status = surface_patch_rectangle(clusters[cluster],
                                                          spectral,
                                                          looks.platform_m.data(),
                                                          first_look,
                                                          end_look,
                                                          spacing_m,
                                                          settings_.max_extent_m,
                                                          rectangles[cluster]);
            if (!is_ok(status)) return status;
          }
          std::vector<std::vector<std::size_t>> members;
          merge(rectangles, members);
          for (const Rectangle& rectangle : rectangles) {
            LatticeBox box{};
            const Status status = snapped(rectangle, spacing_m, box);
            if (!is_ok(status)) return status;
            boxes.push_back(box);
            box_heights.push_back(spectral);
          }
        } else {
          const Status status = plan_static(looks,
                                            first_look,
                                            end_look,
                                            clusters,
                                            boxes,
                                            box_heights,
                                            box_horizons_m,
                                            stream);
          if (!is_ok(status)) return status;
        }

        for (std::size_t index = 0; index < boxes.size(); ++index) {
          const LatticeBox& box = boxes[index];
          PatchLattice placed = lattice_of(box, spacing_m);
          placed.reference_m = box_heights[index].reference_m;
          placements_[anchor].push_back(placed);
          heights_[anchor].push_back(box_heights[index]);
          horizons_m_[anchor].push_back(static_ ? box_horizons_m[index] : 0.0);
          run_box.add(double(box.i0), double(box.j0));
          run_box.add(double(box.i1), double(box.j1));
        }
        patches_per_anchor_ =
            std::max<std::uint32_t>(patches_per_anchor_,
                                    static_cast<std::uint32_t>(placements_[anchor].size()));
      }

      const auto lattice_nx = static_cast<std::uint64_t>(run_box.x1 - run_box.x0);
      const auto lattice_ny = static_cast<std::uint64_t>(run_box.y1 - run_box.y0);
      if (std::uint64_t(first_face) + 2 * lattice_nx * lattice_ny >
          std::uint64_t(std::numeric_limits<std::int32_t>::max()))
        return failure(StatusCode::work_limit,
                       "complex scene scene_sbr: the run's surface patches need more than 2^31 "
                       "faces; raise surface_patch.spacing_m");
      lattice_ = {first_face,
                  static_cast<std::int32_t>(run_box.x0),
                  static_cast<std::int32_t>(run_box.y0),
                  static_cast<std::uint32_t>(lattice_nx),
                  static_cast<std::uint32_t>(lattice_ny)};
      plan_memory();
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene surface patch planning failed");
    }
  }

  Status SurfacePatches::plan_static(const CollectionLooks& looks,
                                     std::size_t first_look,
                                     std::size_t end_look,
                                     const std::vector<MeshSpan>& clusters,
                                     std::vector<LatticeBox>& boxes,
                                     std::vector<PatchHeights>& box_heights,
                                     std::vector<double>& box_horizons_m,
                                     cudaStream_t stream) noexcept {
    try {
      const double spacing_m = settings_.spacing_m;
      const std::size_t cluster_count = clusters.size();
      // Start from each cluster's snapped footprint: its heights and its ground (the highest
      // surface elevation there, which bounds how far below the surface its meshes reach),
      // then its horizon reach along the horizontal look over that ground, once.
      std::vector<PatchHeights> cluster_heights(cluster_count);
      std::vector<double> ground_m(cluster_count), horizon_rad(cluster_count),
          horizon_x(cluster_count), horizon_y(cluster_count), horizon_m(cluster_count);
      std::vector<Rectangle> horizon_area(cluster_count);
      std::vector<LatticeBox> footprint_boxes(cluster_count);
      for (std::size_t cluster = 0; cluster < cluster_count; ++cluster) {
        // At least one cell, for a footprint without width.
        Rectangle footprint = clusters[cluster].footprint;
        footprint.add(footprint.x0 + 0.5 * spacing_m, footprint.y0 + 0.5 * spacing_m);
        LatticeBox& box = footprint_boxes[cluster];
        Status status = snapped(footprint, spacing_m, box);
        if (is_ok(status))
          status = static_heights(lattice_of(box, spacing_m), cluster_heights[cluster], stream);
        if (!is_ok(status)) return status;
        ground_m[cluster] = cluster_heights[cluster].highest_m;
        status = horizon_look(clusters[cluster],
                              looks.platform_m.data(),
                              first_look,
                              end_look,
                              ground_m[cluster],
                              horizon_rad[cluster],
                              horizon_x[cluster],
                              horizon_y[cluster]);
        if (is_ok(status))
          status = horizon(clusters[cluster],
                           ground_m[cluster],
                           horizon_rad[cluster],
                           horizon_x[cluster],
                           horizon_y[cluster],
                           horizon_m[cluster],
                           horizon_area[cluster],
                           stream);
        if (!is_ok(status)) return status;
      }

      // The specular boxes: plan each cluster from the heights of the patch that holds it,
      // merge, snap, unite each patch with the patches its clusters had, merge boxes that
      // share a cell and cut each side to max_cells on the radar side, until no patch
      // changes. The horizon reach is not part of them.
      const std::int64_t max_cells =
          static_cast<std::int64_t>(std::ceil(settings_.max_extent_m / spacing_m)) + 1;
      std::vector<std::size_t> box_of_cluster(cluster_count, 0);
      std::vector<ClusterBox> cluster_boxes(cluster_count);
      bool settled = false;
      for (int pass = 0; pass < kStaticPlanPasses && !settled; ++pass) {
        std::vector<Rectangle> rectangles(cluster_count);
        for (std::size_t cluster = 0; cluster < cluster_count; ++cluster) {
          PatchPlanLook look{};
          Status status = static_patch_rectangle(clusters[cluster],
                                                 cluster_heights[cluster],
                                                 looks.platform_m.data(),
                                                 first_look,
                                                 end_look,
                                                 spacing_m,
                                                 settings_.max_extent_m,
                                                 ground_m[cluster],
                                                 horizon_rad[cluster],
                                                 horizon_x[cluster],
                                                 horizon_y[cluster],
                                                 rectangles[cluster],
                                                 look);
          // A plane-rule refusal names the fitted plane the radar must look down on; a flat
          // patch's refusal names its height.
          if (status.message == kLookDown) {
            const PatchHeights& fitted = cluster_heights[cluster];
            if (fitted.lowest_m != fitted.highest_m)
              log(LogLevel::error,
                  "complex scene scene_sbr: the radar does not look down on the fitted plane "
                  "z = " +
                      json_number(fitted.plane_z_m) + " + " + json_number(fitted.plane_a) +
                      " (x - " + json_number(fitted.plane_x_m) + ") + " +
                      json_number(fitted.plane_b) + " (y - " + json_number(fitted.plane_y_m) +
                      ") m of a static patch");
            else
              log(LogLevel::error,
                  "complex scene scene_sbr: the radar does not look down on the flat static "
                  "patch at z = " +
                      json_number(fitted.reference_m) + " m");
          }
          LatticeBox calm{};
          if (is_ok(status)) status = snapped(look.calm, spacing_m, calm);
          if (!is_ok(status)) return status;
          cluster_boxes[cluster] = {calm, look.toward_x, look.toward_y, look.grazing_rad};
        }
        std::vector<std::vector<std::size_t>> members;
        merge(rectangles, members);
        std::vector<LatticeBox> next(rectangles.size());
        std::vector<std::size_t> next_of_cluster(cluster_count, 0);
        for (std::size_t index = 0; index < rectangles.size(); ++index) {
          const Status status = snapped(rectangles[index], spacing_m, next[index]);
          if (!is_ok(status)) return status;
          for (const std::size_t cluster : members[index]) {
            if (pass > 0) next[index].add(boxes[box_of_cluster[cluster]]);
            next_of_cluster[cluster] = index;
          }
        }
        const Status status = unite_and_clamp(next, next_of_cluster, cluster_boxes, max_cells);
        if (!is_ok(status)) return status;
        settled = pass > 0 && next == boxes && next_of_cluster == box_of_cluster;
        if (settled) break;
        boxes = std::move(next);
        box_of_cluster = std::move(next_of_cluster);
        box_heights.assign(boxes.size(), PatchHeights{});
        for (std::size_t index = 0; index < boxes.size(); ++index) {
          const Status heights_status =
              static_heights(lattice_of(boxes[index], spacing_m), box_heights[index], stream);
          if (!is_ok(heights_status)) return heights_status;
        }
        for (std::size_t cluster = 0; cluster < cluster_count; ++cluster)
          cluster_heights[cluster] = box_heights[box_of_cluster[cluster]];
      }
      if (!settled)
        return failure(StatusCode::work_limit,
                       "complex scene scene_sbr: the static surface's patch plan does not "
                       "settle; raise surface_patch.spacing_m or lower max_extent_m");

      // The horizon reach as occluder geometry: each cluster's footprint swept by H
      // toward the radar, grown by its box's margin, united into its box once, then the
      // merge and clamp (unite_and_clamp). It never feeds a fit: a box it changes keeps the
      // plan's plane and residuals, and only its vertex range (which places the vertices) is
      // resampled. Where
      // the search left the surface's area, the sweep keeps the lattice vertices inside the
      // finite samples' rectangle or the footprint's own box. Precondition: the
      // surface's finite area is an axis-aligned rectangle without NaN holes (the terrain's
      // layer rectangle, the test planes), so every vertex inside the finite samples'
      // rectangle is finite. A clipped sweep also loses its lateral growth (the margin
      // across the sweep); that costs occluder coverage only, never a specular point, which
      // the specular boxes above hold.
      const std::vector<LatticeBox> specular = boxes;
      const std::vector<PatchHeights> specular_heights = box_heights;
      const std::vector<std::size_t> specular_of_cluster = box_of_cluster;
      bool swept = false;
      for (std::size_t cluster = 0; cluster < cluster_count; ++cluster) {
        const PatchHeights& heights = box_heights[box_of_cluster[cluster]];
        const double margin_m =
            2.0 * spacing_m +
            (heights.lowest_m == heights.highest_m ? heights.span_m : heights.residual_m);
        const Rectangle sweep = horizon_sweep(clusters[cluster].footprint,
                                              horizon_m[cluster],
                                              horizon_x[cluster],
                                              horizon_y[cluster],
                                              margin_m);
        if (!(horizon_m[cluster] > 0.0)) continue;
        LatticeBox box{};
        const Status status = snapped(sweep, spacing_m, box);
        if (!is_ok(status)) return status;
        const Rectangle& area = horizon_area[cluster];
        const bool unbounded = std::isinf(area.x0) && area.x0 < 0.0;
        if (!unbounded) {
          // The cells whose vertices lie in the finite samples' rectangle, with the
          // footprint's own box (its heights were finite).
          LatticeBox inside = footprint_boxes[cluster];
          if (area.x0 <= area.x1 && area.y0 <= area.y1)
            inside.add({static_cast<std::int64_t>(std::ceil(area.x0 / spacing_m)),
                        static_cast<std::int64_t>(std::ceil(area.y0 / spacing_m)),
                        static_cast<std::int64_t>(std::floor(area.x1 / spacing_m)),
                        static_cast<std::int64_t>(std::floor(area.y1 / spacing_m))});
          box = {std::max(box.i0, inside.i0),
                 std::max(box.j0, inside.j0),
                 std::min(box.i1, inside.i1),
                 std::min(box.j1, inside.j1)};
          if (box.i1 <= box.i0 || box.j1 <= box.j0) continue;
        }
        boxes[box_of_cluster[cluster]].add(box);
        swept = true;
      }
      if (swept) {
        const Status status = unite_and_clamp(boxes, box_of_cluster, cluster_boxes, max_cells);
        if (!is_ok(status)) return status;
        box_heights.assign(boxes.size(), PatchHeights{});
        for (std::size_t index = 0; index < boxes.size(); ++index) {
          // The plan's heights of the box's first cluster.
          std::size_t first = 0;
          while (box_of_cluster[first] != index) ++first;
          const PatchHeights& planned = specular_heights[specular_of_cluster[first]];
          if (boxes[index] == specular[specular_of_cluster[first]]) {
            box_heights[index] = planned;
            continue;
          }
          const Status heights_status =
              static_heights(lattice_of(boxes[index], spacing_m), box_heights[index], stream);
          if (!is_ok(heights_status)) return heights_status;
          PatchHeights& placed = box_heights[index];
          placed.plane_z_m = planned.plane_z_m;
          placed.plane_a = planned.plane_a;
          placed.plane_b = planned.plane_b;
          placed.plane_x_m = planned.plane_x_m;
          placed.plane_y_m = planned.plane_y_m;
          placed.residual_m = planned.residual_m;
          placed.residual_slope = planned.residual_slope;
        }
      }

      // Each box's horizon reach: the largest of its clusters'.
      box_horizons_m.assign(boxes.size(), 0.0);
      for (std::size_t cluster = 0; cluster < cluster_count; ++cluster)
        box_horizons_m[box_of_cluster[cluster]] =
            std::max(box_horizons_m[box_of_cluster[cluster]], horizon_m[cluster]);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene surface patch planning failed");
    }
  }

  void SurfacePatches::plan_memory() {
    // A frame's surface slot keeps its largest GAS and the row buffers grow to their
    // largest block, so a row is charged each slot's largest patch over the anchors.
    std::vector<std::size_t> slot_bytes(patches_per_anchor_, 0);
    std::uint32_t widest_nx = 0, widest_ny = 0;
    double span_m = 0.0;
    largest_patch_vertices_ = 0;
    discovery_device_bytes_ = 0;
    discovery_host_bytes_ = 0;
    for (std::size_t anchor_index = 0; anchor_index < placements_.size(); ++anchor_index) {
      const std::vector<PatchLattice>& anchor = placements_[anchor_index];
      std::size_t anchor_vertices = 0, anchor_triangles = 0;
      for (std::size_t slot = 0; slot < anchor.size(); ++slot) {
        const PatchLattice& patch = anchor[slot];
        const std::size_t vertices = (patch.nx + 1ull) * (patch.ny + 1ull);
        slot_bytes[slot] =
            std::max(slot_bytes[slot], patch_row_bytes(patch, columns_.width, film_fields_ != 0));
        largest_patch_vertices_ = std::max(largest_patch_vertices_, vertices);
        widest_nx = std::max(widest_nx, patch.nx);
        widest_ny = std::max(widest_ny, patch.ny);
        span_m = std::max(span_m, heights_[anchor_index][slot].span_m);
        anchor_vertices += vertices;
        anchor_triangles += 2ull * patch.nx * patch.ny;
      }
      discovery_device_bytes_ =
          std::max(discovery_device_bytes_,
                   SceneSbrSolver::discovery_geometry_bytes(anchor_vertices, anchor_triangles));
      discovery_host_bytes_ =
          std::max(discovery_host_bytes_,
                   SceneSbrSolver::surface_discovery_host_bytes(anchor_vertices, anchor_triangles));
    }
    row_device_bytes_ = 0;
    for (const std::size_t bytes : slot_bytes) row_device_bytes_ += bytes;

    // The leg offset: a patch's float GAS spans its half sides and its elevations about its
    // reference height (+-4 sigma_eta for a spectral surface).
    const double half_x_m = 0.5 * widest_nx * settings_.spacing_m;
    const double half_y_m = 0.5 * widest_ny * settings_.spacing_m;
    TriangleMesh box;
    box.vertices_m = {{-half_x_m, -half_y_m, -span_m}, {half_x_m, half_y_m, span_m}};
    patch_offset_m_ = shadow_ray_offset_m(box);

    // With ISurfaceReflectivity, the materials' fixed bytes (F): an index per cell of the
    // lattice box, at most one table entry per covered cell, and the prepare-time scratch
    // (per covered cell and the deduplication's), the covered cells bounded by
    // min(box cells, the patches' cells). The host holds two counts it reads back.
    material_device_bytes_ = 0;
    material_host_bytes_ = 0;
    covered_bound_ = 0;
    if (reflectivity_ != nullptr) {
      const std::size_t box_cells = std::size_t(lattice_.nx) * lattice_.ny;
      std::size_t patch_cells = 0;
      for (const std::vector<PatchLattice>& anchor : placements_)
        for (const PatchLattice& patch : anchor) patch_cells += std::size_t(patch.nx) * patch.ny;
      covered_bound_ = std::min(box_cells, patch_cells);
      material_device_bytes_ = box_cells * sizeof(std::uint32_t) +
                               covered_bound_ * (sizeof(PoSurface) + kMaterialScratchBytes) +
                               surface_material_scratch_bytes(box_cells, covered_bound_) +
                               3 * sizeof(double) + sizeof(SurfaceMaterialSummary) +
                               sizeof(std::uint32_t);
      material_host_bytes_ = sizeof(SurfaceMaterialSummary) + sizeof(std::uint32_t);
    }
  }

  Status SurfacePatches::reserve(std::int32_t maximum_rows, cudaStream_t stream) noexcept {
    if (surface_ == nullptr) return success();
    // One sample() call holds one patch at every key of a block (two per row, or one per
    // row with sample_every_pulse), or at the keys of one anchor.
    const std::int64_t keys = std::int64_t(kSampleKeysPerRow) * std::max(maximum_rows, 1);
    EnvSampleCapacity capacity{};
    capacity.max_points = std::int64_t(largest_patch_vertices_) * keys;
    capacity.max_times = static_cast<std::int32_t>(keys);
    capacity.fields = fields_;
    // The run's lattice box holds every patch's label points, grown by 4 sigma_eta, the
    // displacement bound of the patch rule (a linear sea's horizontal displacement has the
    // elevation's variance). The film's wind sample at the scene origin reads the uniform wind.
    const double spacing_m = settings_.spacing_m;
    const double margin_m = 4.0 * sigma_eta_m_;
    capacity.region_min_m[0] = lattice_.i0 * spacing_m - margin_m;
    capacity.region_min_m[1] = lattice_.j0 * spacing_m - margin_m;
    capacity.region_max_m[0] =
        static_cast<double>(lattice_.i0 + std::int64_t(lattice_.nx)) * spacing_m + margin_m;
    capacity.region_max_m[1] =
        static_cast<double>(lattice_.j0 + std::int64_t(lattice_.ny)) * spacing_m + margin_m;
    if ((film_fields_ & kEnvFilmElasticity) != 0 && wind_field_)
      capacity.fields |= kEnvWindVelocity;
    // A request between two update keys reads the later one, up to update_s after it (compute());
    // with sample_every_pulse, or a surface sampled once, only its own time.
    capacity.time_after_s = settings_.sample_every_pulse ? 0.0 : update_s_;
    const ExecCtx context{stream, device_, nullptr, TensorView{}, RngKey{}, nullptr};
    const Status status = surface_->reserve_samples(capacity, context);
    return is_ok(status) && film_fields_ != 0 ? build_film_table(stream) : status;
  }

  Status SurfacePatches::wind_speed(cudaStream_t stream, double& speed_mps) noexcept {
    // One query in one device block: point [1, 3], anchor [3], time [1], index [1], wind [1, 2].
    struct WindQuery {
      float point_m[3] = {0.0f, 0.0f, 0.0f};
      double anchor_m[3] = {};
      double time_s{};
      std::uint32_t time_index = 0;
      float wind_mps[2] = {0.0f, 0.0f};
    };
    WindQuery query;
    query.time_s = first_time_s_;
    Status status = wind_query_.reserve(sizeof(WindQuery));
    auto* device_query = static_cast<WindQuery*>(wind_query_.data());
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(device_query, &query, sizeof(WindQuery), cudaMemcpyHostToDevice, stream));
    const ExecCtx context{stream, device_, nullptr, TensorView{}, RngKey{}, nullptr};
    EnvSampleOptions options{};
    options.k_max_rad_m = k_max_rad_m();
    if (is_ok(status))
      status = surface_->sample(kEnvWindVelocity,
                                epoch_,
                                device_view(device_query->point_m, DType::f32, device_, 1, 3),
                                device_view(device_query->anchor_m, DType::f64, device_, 3, -1),
                                device_view(&device_query->time_s, DType::f64, device_, 1, -1),
                                device_view(&device_query->time_index, DType::u32, device_, 1, -1),
                                options,
                                device_view(device_query->wind_mps, DType::f32, device_, 1, 2),
                                context);
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(&query, device_query, sizeof(WindQuery), cudaMemcpyDeviceToHost, stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    speed_mps = std::hypot(double(query.wind_mps[0]), double(query.wind_mps[1]));
    return status;
  }

  Status SurfacePatches::build_film_table(cudaStream_t stream) noexcept {
    film_wind_mps_ = 0.0;
    if ((film_fields_ & kEnvFilmElasticity) != 0 && wind_field_) {
      const Status status = wind_speed(stream, film_wind_mps_);
      if (!is_ok(status)) return status;
      if (!std::isfinite(film_wind_mps_))
        return invalid("complex scene scene_sbr: the surface's wind is not finite");
    }

    // Without a film, or without wind (no short waves to damp: r = 1 where the clean spectrum
    // is 0), every face keeps sigma_h(0): one node, E = 0.
    if ((film_fields_ & kEnvFilmElasticity) == 0 || film_wind_mps_ == 0.0) {
      film_table_nodes_ = 1;
      const double table[2] = {0.0, sigma_h_m_};
      Status status = film_table_.reserve(sizeof(table));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(film_table_.data(),
                                             table,
                                             sizeof(table),
                                             cudaMemcpyHostToDevice,
                                             stream));
      return is_ok(status) ? cuda_status(cudaStreamSynchronize(stream)) : status;
    }

    // The sub-grid bands (their elevation moments from the sea, one band per call), the KHCC
    // transition table and breaking source, then the adaptive table on the device.
    try {
      const double k_max = k_max_rad_m();
      std::vector<SeaFilmBand> bands(kSeaFilmBandCount);
      Status status = success();
      for (int band = 0; band < kSeaFilmBandCount && is_ok(status); ++band) {
        const double low_k = k_max * std::pow(10.0, double(band) / kSeaFilmBandsPerDecade);
        const double high_k = k_max * std::pow(10.0, double(band + 1) / kSeaFilmBandsPerDecade);
        std::array<double, kMomentCount> moments{};
        status = band_moments(ExecCtx{stream, device_, nullptr, TensorView{}, RngKey{}, nullptr},
                              low_k,
                              high_k,
                              moments);
        bands[band] = {std::sqrt(low_k * high_k), moments[kElevationMoment]};
      }
      if (is_ok(status)) status = film_bands_.reserve(bands.size() * sizeof(SeaFilmBand));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(film_bands_.data(),
                                             bands.data(),
                                             bands.size() * sizeof(SeaFilmBand),
                                             cudaMemcpyHostToDevice,
                                             stream));
      constexpr std::size_t kTransitionEntries = sea_surface::kKhccTransitionPanels + 1;
      std::vector<double> transition(2 * kTransitionEntries);
      sea_surface::build_khcc_transition_table(transition.data(),
                                               transition.data() + kTransitionEntries);
      if (is_ok(status)) status = film_transition_.reserve(transition.size() * sizeof(double));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(film_transition_.data(),
                                             transition.data(),
                                             transition.size() * sizeof(double),
                                             cudaMemcpyHostToDevice,
                                             stream));
      // The clean wind's breaking source J, which the damped spectra share (the film acts on
      // the viscous term only).
      std::vector<double> breaking_source(sea_surface::kKhccSourceNodeCount);
      sea_surface::build_khcc_breaking_source_table(
          sea_surface::khcc_wind(film_wind_mps_),
          {transition.data(), transition.data() + kTransitionEntries},
          breaking_source.data());
      if (is_ok(status))
        status = film_breaking_source_.reserve(breaking_source.size() * sizeof(double));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(film_breaking_source_.data(),
                                             breaking_source.data(),
                                             breaking_source.size() * sizeof(double),
                                             cudaMemcpyHostToDevice,
                                             stream));
      const auto* device_transition = static_cast<const double*>(film_transition_.data());
      std::vector<double> nodes_n_m, ratios;
      if (is_ok(status))
        status = build_sea_film_table(
            SeaFilmRatios(film_wind_mps_,
                          {device_transition, device_transition + kTransitionEntries},
                          {static_cast<const double*>(film_breaking_source_.data())},
                          static_cast<const SeaFilmBand*>(film_bands_.data()),
                          kSeaFilmBandCount,
                          stream),
            nodes_n_m,
            ratios,
            film_table_converged_);
      if (!is_ok(status)) return status;

      // The table on the device: the moduli, then sigma_h(0) times each ratio.
      film_table_nodes_ = static_cast<std::int32_t>(nodes_n_m.size());
      std::vector<double> table(nodes_n_m);
      for (const double ratio : ratios) table.push_back(sigma_h_m_ * ratio);
      status = film_table_.reserve(table.size() * sizeof(double));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(film_table_.data(),
                                             table.data(),
                                             table.size() * sizeof(double),
                                             cudaMemcpyHostToDevice,
                                             stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene sea film table allocation failed");
    }
  }

  Status SurfacePatches::prepare_materials(cudaStream_t stream) noexcept {
    material_count_ = 1;
    if (surface_ == nullptr || reflectivity_ == nullptr) return success();
    try {
      // The covered cells of the lattice box, ascending, marked and compacted on the device
      // (the dense index holds the marks until the table fills it).
      const std::size_t box_cells = std::size_t(lattice_.nx) * lattice_.ny;
      std::vector<BoxPatch> patches;
      for (const std::vector<PatchLattice>& anchor : placements_)
        for (const PatchLattice& patch : anchor)
          patches.push_back({static_cast<std::uint32_t>(patch.i0 - lattice_.i0),
                             static_cast<std::uint32_t>(patch.j0 - lattice_.j0),
                             patch.nx,
                             patch.ny});
      const std::size_t scratch_bytes = surface_material_scratch_bytes(box_cells, covered_bound_);
      internal::DeviceBuffer device_cells, points, rows, device_anchor, scratch, counts;
      std::uint32_t covered = 0;
      Status status = cell_materials_.reserve(box_cells * sizeof(std::uint32_t));
      if (is_ok(status)) status = device_cells.reserve(covered_bound_ * sizeof(std::uint32_t));
      if (is_ok(status)) status = scratch.reserve(scratch_bytes);
      if (is_ok(status))
        status = counts.reserve(sizeof(SurfaceMaterialSummary) + sizeof(std::uint32_t));
      auto* covered_count = static_cast<std::uint32_t*>(counts.data());
      auto* summary =
          reinterpret_cast<SurfaceMaterialSummary*>(static_cast<std::uint32_t*>(counts.data()) + 1);
      if (is_ok(status))
        status = launch_surface_covered_cells(patches,
                                              lattice_.nx,
                                              box_cells,
                                              static_cast<std::uint32_t*>(cell_materials_.data()),
                                              static_cast<std::uint32_t*>(device_cells.data()),
                                              covered_count,
                                              scratch.data(),
                                              scratch_bytes,
                                              stream);
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(&covered,
                                             covered_count,
                                             sizeof(covered),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      if (!is_ok(status)) return status;
      if (covered > covered_bound_)
        return failure(StatusCode::internal,
                       "complex scene scene_sbr: more covered surface cells than planned");
      const std::size_t count = covered;
      const auto* cells = static_cast<const std::uint32_t*>(device_cells.data());

      // One call at the run's carrier, points relative to the box's center lattice point.
      const std::int32_t center_i = lattice_.i0 + static_cast<std::int32_t>(lattice_.nx / 2);
      const std::int32_t center_j = lattice_.j0 + static_cast<std::int32_t>(lattice_.ny / 2);
      const std::vector<double> anchor = {(center_i * settings_.spacing_m),
                                          (center_j * settings_.spacing_m),
                                          0.0};
      const ExecCtx context{stream, device_, nullptr, TensorView{}, RngKey{}, nullptr};
      status = reflectivity_->reserve_reflectivity(std::int64_t(count), context);
      if (is_ok(status)) status = queue_upload(anchor, device_anchor, stream);
      if (is_ok(status)) status = points.reserve(3 * count * sizeof(float));
      if (is_ok(status)) status = rows.reserve(3 * count * sizeof(double));
      if (is_ok(status))
        status = launch_surface_cell_points(cells,
                                            static_cast<std::uint32_t>(count),
                                            lattice_.i0,
                                            lattice_.j0,
                                            lattice_.nx,
                                            center_i,
                                            center_j,
                                            settings_.spacing_m,
                                            static_cast<float*>(points.data()),
                                            stream);
      if (is_ok(status))
        status = reflectivity_->reflectivity(
            carrier_hz_,
            device_view(points.data(), DType::f32, device_, std::int64_t(count), 3),
            device_view(device_anchor.data(), DType::f64, device_, 3, -1),
            device_view(rows.data(), DType::f64, device_, std::int64_t(count), 3),
            context);

      // One table entry per distinct (Re eps, Im eps, sigma_h) bit pattern; every covered
      // cell's material is exactly its returned row.
      PoSurface prototype{};
      prototype.perfect_conductor = false;
      prototype.specular_scale = 1.0;
      prototype.ament_roughness = settings_.ament;
      prototype.magnetic_current = true;
      SurfaceMaterialSummary result{};
      if (is_ok(status))
        status = material_table_.reserve(std::max<std::size_t>(count, 1) * sizeof(PoSurface));
      if (is_ok(status))
        status = launch_surface_material_table(static_cast<const double*>(rows.data()),
                                               static_cast<std::uint32_t>(count),
                                               cells,
                                               prototype,
                                               static_cast<std::uint32_t*>(cell_materials_.data()),
                                               static_cast<PoSurface*>(material_table_.data()),
                                               summary,
                                               scratch.data(),
                                               scratch_bytes,
                                               stream);
      if (is_ok(status))
        status = cuda_status(
            cudaMemcpyAsync(&result, summary, sizeof(result), cudaMemcpyDeviceToHost, stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      if (!is_ok(status)) return status;

      if (result.first_refused != kNoRefusedRow) {
        // The refused row and its cell, for the log.
        double row[3] = {0.0, 0.0, 0.0};
        std::uint32_t cell = 0;
        status = cuda_status(cudaMemcpyAsync(
            row,
            static_cast<const double*>(rows.data()) + 3 * std::size_t(result.first_refused),
            sizeof(row),
            cudaMemcpyDeviceToHost,
            stream));
        if (is_ok(status))
          status = cuda_status(cudaMemcpyAsync(&cell,
                                               cells + result.first_refused,
                                               sizeof(cell),
                                               cudaMemcpyDeviceToHost,
                                               stream));
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        if (!is_ok(status)) return status;
        const char* refusal =
            "complex scene scene_sbr: the surface's material has a negative rms height "
            "sigma_h at a covered lattice cell";
        if (!std::isfinite(row[0]) || !std::isfinite(row[1]) || !std::isfinite(row[2]))
          refusal =
              "complex scene scene_sbr: the surface's material (ISurfaceReflectivity) is not "
              "finite at a covered lattice cell, outside the materials' area";
        else if (row[1] > 0.0)
          refusal =
              "complex scene scene_sbr: the surface's permittivity has a positive imaginary "
              "part at a covered lattice cell (an active medium; a passive one has Im eps <= 0)";
        const std::int64_t i = lattice_.i0 + std::int64_t(cell % lattice_.nx);
        const std::int64_t j = lattice_.j0 + std::int64_t(cell / lattice_.nx);
        log(LogLevel::error,
            "complex scene scene_sbr: the surface's material at the cell centered at x " +
                json_number((double(i) + 0.5) * settings_.spacing_m) + " m, y " +
                json_number((double(j) + 0.5) * settings_.spacing_m) + " m is (" +
                json_number(row[0]) + ", " + json_number(row[1]) + ", " + json_number(row[2]) +
                ")");
        return invalid(refusal);
      }
      // No covered cell: one default entry, which no face reads.
      if (count == 0) {
        status = queue_upload(std::vector<PoSurface>{surface()}, material_table_, stream);
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        if (!is_ok(status)) return status;
      }
      material_count_ = std::max<std::size_t>(result.entries, 1);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene surface material allocation failed");
    }
  }

  const PoSurface* SurfacePatches::material_table() const noexcept {
    return reflectivity_ != nullptr ? static_cast<const PoSurface*>(material_table_.data())
                                    : nullptr;
  }

  const std::uint32_t* SurfacePatches::cell_materials() const noexcept {
    return reflectivity_ != nullptr ? static_cast<const std::uint32_t*>(cell_materials_.data())
                                    : nullptr;
  }

  std::size_t SurfacePatches::anchor_of(std::int64_t look) const noexcept {
    const auto after = std::upper_bound(anchors_.begin(), anchors_.end(), look);
    return after == anchors_.begin() ? 0 : std::size_t(after - anchors_.begin()) - 1;
  }

  curf::Vec3 SurfacePatches::patch_origin_m(const PatchLattice& patch) noexcept {
    return {patch.center_i * patch.spacing_m, patch.center_j * patch.spacing_m, patch.reference_m};
  }

  Status SurfacePatches::sample(const PatchLattice& patch,
                                const std::vector<double>& times_s,
                                float* out,
                                cudaStream_t stream) noexcept {
    try {
      const std::size_t vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
      const std::size_t point_count = vertex_count * times_s.size();
      // The anchor is the patch's origin at z = 0: the reference height only places
      // the vertices, so plan and compute sample alike (+0.0 for the sea).
      const curf::Vec3 origin_m = patch_origin_m(patch);
      std::vector<double> times(times_s.size());
      for (std::size_t key = 0; key < times_s.size(); ++key) times[key] = times_s[key];
      const std::vector<double> anchor = {origin_m.x, origin_m.y, 0.0};
      Status status = points_.reserve(point_count * 3 * sizeof(float));
      if (is_ok(status)) status = time_index_.reserve(point_count * sizeof(std::uint32_t));
      if (is_ok(status)) status = times_.reserve((times.size() + 3) * sizeof(double));
      // A pageable source is staged before cudaMemcpyAsync returns; the stream orders the
      // next call's copies after this call's sample().
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(times_.data(),
                                             anchor.data(),
                                             3 * sizeof(double),
                                             cudaMemcpyHostToDevice,
                                             stream));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(static_cast<double*>(times_.data()) + 3,
                                             times.data(),
                                             times.size() * sizeof(double),
                                             cudaMemcpyHostToDevice,
                                             stream));
      if (is_ok(status))
        status = launch_surface_sample_points(patch,
                                              static_cast<std::uint32_t>(times_s.size()),
                                              static_cast<float*>(points_.data()),
                                              static_cast<std::uint32_t*>(time_index_.data()),
                                              stream);
      const ExecCtx context{stream, device_, nullptr, TensorView{}, RngKey{}, nullptr};
      EnvSampleOptions options{};
      options.k_max_rad_m = k_max_rad_m();
      if (is_ok(status))
        status = surface_->sample(
            fields_,
            epoch_,
            device_view(points_.data(), DType::f32, device_, std::int64_t(point_count), 3),
            device_view(times_.data(), DType::f64, device_, 3, -1),
            device_view(static_cast<double*>(times_.data()) + 3,
                        DType::f64,
                        device_,
                        std::int64_t(times.size()),
                        -1),
            device_view(time_index_.data(), DType::u32, device_, std::int64_t(point_count), -1),
            options,
            device_view(out, DType::f32, device_, std::int64_t(point_count), columns_.width),
            context);
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene surface sampling allocation failed");
    }
  }

  Status SurfacePatches::compute(const std::vector<SurfaceRequest>& requests,
                                 cudaStream_t stream) noexcept {
    rows_.clear();
    if (surface_ == nullptr || requests.empty()) return success();
    try {
      // Each request's two keys (first, second) and weight, by key time; with
      // sample_every_pulse one key, its own time; for a still resolved sea or a static
      // surface one key, t0.
      struct Interpolation {
        double first_s, second_s, weight;
      };
      std::vector<Interpolation> interpolations;
      for (const SurfaceRequest& request : requests) {
        if (settings_.sample_every_pulse) {
          interpolations.push_back({request.time_s, request.time_s, 0.0});
          continue;
        }
        if (update_s_ == 0.0) {
          interpolations.push_back({first_time_s_, first_time_s_, 0.0});
          continue;
        }
        const double key = std::floor((request.time_s - first_time_s_) / update_s_);
        const double first_s = first_time_s_ + key * update_s_;
        const double second_s = first_time_s_ + (key + 1.0) * update_s_;
        interpolations.push_back({first_s, second_s, (request.time_s - first_s) / update_s_});
      }

      // Per anchor the sorted distinct key times its requests need.
      std::vector<std::vector<double>> anchor_keys(placements_.size());
      for (std::size_t index = 0; index < requests.size(); ++index) {
        std::vector<double>& keys = anchor_keys[requests[index].anchor];
        keys.push_back(interpolations[index].first_s);
        keys.push_back(interpolations[index].second_s);
      }
      std::size_t sample_floats = 0;
      std::vector<std::vector<std::size_t>> sample_offsets(placements_.size());
      for (std::size_t anchor = 0; anchor < placements_.size(); ++anchor) {
        std::vector<double>& keys = anchor_keys[anchor];
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (const PatchLattice& patch : placements_[anchor]) {
          sample_offsets[anchor].push_back(sample_floats);
          if (!keys.empty())
            sample_floats += (patch.nx + 1ull) * (patch.ny + 1ull) * keys.size() * columns_.width;
        }
      }
      std::size_t vertex_total = 0;
      for (const SurfaceRequest& request : requests)
        for (const PatchLattice& patch : placements_[request.anchor])
          vertex_total += (patch.nx + 1ull) * (patch.ny + 1ull);
      Status status = samples_.reserve(sample_floats * sizeof(float));
      if (is_ok(status)) status = vertices_.reserve(3 * vertex_total * sizeof(double));
      if (is_ok(status)) status = velocities_.reserve(3 * vertex_total * sizeof(float));
      if (is_ok(status) && film_fields_ != 0)
        status = films_.reserve(kFilmValuesPerVertex * vertex_total * sizeof(float));
      auto* samples = static_cast<float*>(samples_.data());
      for (std::size_t anchor = 0; anchor < placements_.size() && is_ok(status); ++anchor) {
        if (anchor_keys[anchor].empty()) continue;
        for (std::size_t slot = 0; slot < placements_[anchor].size() && is_ok(status); ++slot)
          status = sample(placements_[anchor][slot],
                          anchor_keys[anchor],
                          samples + sample_offsets[anchor][slot],
                          stream);
      }

      // Every request's patches from its keys.
      rows_.assign(requests.size() * patches_per_anchor_,
                   SurfacePatchRow{nullptr, nullptr, nullptr, 0, 0, 0, 0, {}});
      std::size_t vertex_offset = 0;
      for (std::size_t index = 0; index < requests.size() && is_ok(status); ++index) {
        const std::size_t anchor = requests[index].anchor;
        const std::vector<double>& keys = anchor_keys[anchor];
        const Interpolation& interpolation = interpolations[index];
        const std::uint32_t first_key = static_cast<std::uint32_t>(
            std::lower_bound(keys.begin(), keys.end(), interpolation.first_s) - keys.begin());
        const std::uint32_t second_key = static_cast<std::uint32_t>(
            std::lower_bound(keys.begin(), keys.end(), interpolation.second_s) - keys.begin());
        for (std::size_t slot = 0; slot < placements_[anchor].size() && is_ok(status); ++slot) {
          const PatchLattice& patch = placements_[anchor][slot];
          double* vertices_m = static_cast<double*>(vertices_.data()) + 3 * vertex_offset;
          float* velocities_m_s = static_cast<float*>(velocities_.data()) + 3 * vertex_offset;
          float* films = film_fields_ == 0 ? nullptr
                                           : static_cast<float*>(films_.data()) +
                                                 kFilmValuesPerVertex * vertex_offset;
          status = launch_surface_row_vertices(patch,
                                               samples + sample_offsets[anchor][slot],
                                               columns_,
                                               first_key,
                                               second_key,
                                               interpolation.weight,
                                               vertices_m,
                                               velocities_m_s,
                                               films,
                                               stream);
          rows_[index * patches_per_anchor_ + slot] = SurfacePatchRow{vertices_m,
                                                                      velocities_m_s,
                                                                      films,
                                                                      patch.i0,
                                                                      patch.j0,
                                                                      patch.nx,
                                                                      patch.ny,
                                                                      patch_origin_m(patch)};
          vertex_offset += (patch.nx + 1ull) * (patch.ny + 1ull);
        }
      }
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene surface row allocation failed");
    }
  }

  std::string SurfacePatches::diagnostics_json(const std::vector<std::int64_t>& anchors) const {
    std::string patches;
    for (std::size_t anchor = 0; anchor < placements_.size(); ++anchor)
      for (std::size_t slot = 0; slot < placements_[anchor].size(); ++slot) {
        const PatchLattice& patch = placements_[anchor][slot];
        const double spacing_m = patch.spacing_m;
        patches += (patches.empty() ? "" : ",");
        patches += "{\"anchor\":" + std::to_string(anchors[anchor]) + ",\"x_m\":[" +
                   json_number(patch.i0 * spacing_m) + "," +
                   json_number(static_cast<double>(patch.i0 + std::int64_t(patch.nx)) * spacing_m) +
                   "],\"y_m\":[" + json_number(patch.j0 * spacing_m) + "," +
                   json_number(static_cast<double>(patch.j0 + std::int64_t(patch.ny)) * spacing_m) +
                   "]";
        if (static_) {
          const PatchHeights& heights = heights_[anchor][slot];
          patches += ",\"z_m\":[" + json_number(heights.lowest_m) + "," +
                     json_number(heights.highest_m) +
                     "],\"slope_bound\":" + json_number(heights.slope) + ",\"plane\":[" +
                     json_number(heights.plane_z_m) + "," + json_number(heights.plane_a) + "," +
                     json_number(heights.plane_b) + "],\"plane_center_m\":[" +
                     json_number(heights.plane_x_m) + "," + json_number(heights.plane_y_m) +
                     "],\"residual_m\":" + json_number(heights.residual_m) +
                     ",\"residual_slope\":" + json_number(heights.residual_slope) +
                     ",\"horizon_m\":" + json_number(horizons_m_[anchor][slot]);
        }
        patches += "}";
      }
    std::string fields;
    // The default material, when it serves the faces.
    if (reflectivity_ == nullptr)
      fields += "\"surface_permittivity\":[" + json_number(permittivity_.real()) + "," +
                json_number(permittivity_.imag()) +
                "],\"surface_sigma_h_m\":" + json_number(sigma_h_m_) + ",";
    fields += "\"surface_k_max_rad_m\":" + json_number(k_max_rad_m()) +
              ",\"surface_update_s\":" + json_number(update_s_);
    if (!static_)
      fields += ",\"surface_sigma_eta_m\":" + json_number(sigma_eta_m_) +
                ",\"surface_slope_rms\":" + json_number(slope_rms_);
    // The wake's fields only when the surface provides them.
    if ((film_fields_ & kEnvFilmElasticity) != 0)
      fields += ",\"surface_film_wind_mps\":" + json_number(film_wind_mps_) +
                ",\"surface_film_nodes\":" + std::to_string(film_table_nodes_) +
                ",\"surface_film_converged\":" + (film_table_converged_ ? "true" : "false");
    if ((film_fields_ & kEnvBubbleFraction) != 0) fields += ",\"surface_bubbles\":true";
    if ((film_fields_ & kEnvFoamCoverage) != 0)
      fields += ",\"surface_foam_permittivity\":[" + json_number(foam_permittivity_.real()) + "," +
                json_number(foam_permittivity_.imag()) + "]";
    fields += std::string(",\"surface_static\":") + (static_ ? "true" : "false") +
              ",\"surface_material_count\":" + std::to_string(material_count_) +
              ",\"surface_patches\":[" + patches + "]";
    return fields;
  }

}  // namespace curf::complex_scene
