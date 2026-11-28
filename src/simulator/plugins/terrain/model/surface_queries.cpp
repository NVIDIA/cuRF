// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The queries of curf.terrain.surface: reserve_samples, sample(), grid(),
 * spectral_moments(), reserve_reflectivity and reflectivity(). Each call checks every
 * argument's metadata before it writes anything; the kernels are in model/surface_sampling.cu
 * and model/surface_reflectivity.cu.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf_internal/device_scope.hpp>

#include "model/surface_model.hpp"
#include "model/surface_sampling.hpp"

namespace curf::terrain {
  namespace {
    // The frequencies reflectivity() supports (Dobson's fitted range).
    constexpr double kReflectivityLowest_hz = 1.4e9;
    constexpr double kReflectivityHighest_hz = 18.0e9;

    // A nonzero mask of provided fields.
    bool provided_mask(std::uint32_t fields) noexcept {
      return fields != 0 && (fields & ~kTerrainFields) == 0;
    }

    // A CUDA tensor on `device` with this dtype and rank; null data only when allowed.
    bool device_tensor(const TensorView& view,
                       DType dtype,
                       int rank,
                       std::int32_t device,
                       bool allow_null = false) noexcept {
      return (allow_null || view.data != nullptr) && view.device == Device::cuda &&
             view.device_id == device && view.dtype == dtype && view.rank == rank;
    }
  }  // namespace

  Status TerrainSurfaceModel::check_context(const ExecCtx& context) const noexcept {
    if (device_ < 0) return invalid("terrain surface model is not prepared");
    if (context.device != device_)
      return invalid("terrain surface call device differs from the prepared device");
    return success();
  }

  Status TerrainSurfaceModel::reserve_samples(const EnvSampleCapacity& capacity,
                                              const ExecCtx& context) noexcept {
    const Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (capacity.max_points < 0 || capacity.max_times < 0)
      return invalid("terrain reserve_samples max_points and max_times must be >= 0");
    if (!provided_mask(capacity.fields))
      return invalid("terrain reserve_samples fields must be a nonzero mask of provided fields");

    // A later reservation keeps what the earlier ones allowed.
    if (reserved_) {
      capacity_.max_points = std::max(capacity_.max_points, capacity.max_points);
      capacity_.max_times = std::max(capacity_.max_times, capacity.max_times);
      capacity_.fields |= capacity.fields;
    } else {
      capacity_ = capacity;
      reserved_ = true;
    }
    return success();
  }

  Status TerrainSurfaceModel::sample(std::uint32_t fields,
                                     Epoch /*epoch: the terrain is static*/,
                                     const TensorView& points,
                                     const TensorView& anchor,
                                     const TensorView& times,
                                     const TensorView& time_index,
                                     const EnvSampleOptions& options,
                                     TensorView out,
                                     const ExecCtx& context) const noexcept {
    if (!provided_mask(fields))
      return invalid("terrain sample fields must be a nonzero mask of provided fields");
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (!reserved_) return invalid("terrain sample needs reserve_samples first");

    // Metadata only: with N = 0 the per-point views and the anchor may be null.
    const std::int32_t device = context.device;
    const bool empty = points.rank == 2 && points.shape[0] == 0;
    if (!device_tensor(points, DType::f32, 2, device, empty) || points.shape[0] < 0 ||
        points.shape[1] != 3)
      return invalid("terrain sample points must be CUDA f32 [N, 3] on the call device");
    const std::int64_t point_count = points.shape[0];
    if (!device_tensor(anchor, DType::f64, 1, device, empty) || anchor.shape[0] != 3)
      return invalid("terrain sample anchor must be CUDA f64 [3] on the call device");
    if (!device_tensor(times, DType::f64, 1, device, empty) || times.shape[0] < 0 ||
        (point_count > 0 && times.shape[0] == 0))
      return invalid(
          "terrain sample times must be CUDA f64 [M] on the call device, M > 0 when N > 0");
    const std::int64_t time_count = times.shape[0];
    if (!device_tensor(time_index, DType::u32, 1, device, empty) ||
        time_index.shape[0] != point_count)
      return invalid("terrain sample time_index must be CUDA u32 [N] on the call device");
    if (!device_tensor(out, DType::f32, 2, device, empty) || out.shape[0] != point_count ||
        out.shape[1] != column_count(fields))
      return invalid("terrain sample out must be CUDA f32 [N, K] on the call device");
    // The terrain has no wave components, so the band limit never changes a value.
    if (!(options.k_max_rad_m > 0.0)) return invalid("terrain sample k_max must be > 0");
    if ((fields & ~capacity_.fields) != 0) return invalid("terrain sample field was not reserved");
    if (point_count > capacity_.max_points || time_count > capacity_.max_times)
      return failure(StatusCode::work_limit,
                     "terrain sample has more points or times than reserved");
    if (point_count == 0) return success();

    internal::DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    const SampleInputs inputs{static_cast<const float*>(points.data),
                              static_cast<const double*>(anchor.data),
                              static_cast<const double*>(times.data),
                              static_cast<const std::uint32_t*>(time_index.data),
                              point_count,
                              time_count};
    return launch_sample(layers_->views(device_),
                         inputs,
                         fields,
                         static_cast<float*>(out.data),
                         context.stream);
  }

  Status TerrainSurfaceModel::grid(EnvField field,
                                   const GridSpec& grid_spec,
                                   Epoch /*epoch: the terrain is static*/,
                                   double t_s,
                                   TensorView out,
                                   const ExecCtx& context) const noexcept {
    const int components = field_components(static_cast<std::uint32_t>(field));
    if (components == 0)
      return invalid(
          "terrain grid field must be exactly one of elevation, slope, wetness, land cover, "
          "canopy, soil roughness or row direction");
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (grid_spec.nx <= 0 || grid_spec.ny <= 0)
      return invalid("terrain grid nx and ny must be > 0");
    if (!std::isfinite(grid_spec.origin[0]) || !std::isfinite(grid_spec.origin[1]) ||
        !std::isfinite(grid_spec.spacing[0]) || !std::isfinite(grid_spec.spacing[1]))
      return invalid("terrain grid origin and spacing must be finite");
    if (!device_tensor(out, DType::f32, 3, context.device) || out.shape[0] != grid_spec.ny ||
        out.shape[1] != grid_spec.nx || out.shape[2] != components)
      return invalid("terrain grid out must be CUDA f32 [ny, nx, k] on the call device");
    if (!std::isfinite(t_s)) return invalid("terrain grid time is nonfinite");

    internal::DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    return launch_grid(layers_->views(device_),
                       grid_spec,
                       static_cast<std::uint32_t>(field),
                       static_cast<float*>(out.data),
                       context.stream);
  }

  Status TerrainSurfaceModel::reserve_reflectivity(std::int64_t max_points,
                                                   const ExecCtx& context) noexcept {
    const Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (max_points < 0) return invalid("terrain reserve_reflectivity max_points must be >= 0");
    reflectivity_capacity_ =
        reflectivity_reserved_ ? std::max(reflectivity_capacity_, max_points) : max_points;
    reflectivity_reserved_ = true;
    return success();
  }

  Status TerrainSurfaceModel::reflectivity(double frequency_hz,
                                           const TensorView& points,
                                           const TensorView& anchor,
                                           TensorView out,
                                           const ExecCtx& context) const noexcept {
    if (!std::isfinite(frequency_hz) || !(frequency_hz > 0.0))
      return invalid("terrain reflectivity frequency must be finite and > 0");
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (!reflectivity_reserved_)
      return invalid("terrain reflectivity needs reserve_reflectivity first");

    // Metadata only: with N = 0 the views may be null.
    const std::int32_t device = context.device;
    const bool empty = points.rank == 2 && points.shape[0] == 0;
    if (!device_tensor(points, DType::f32, 2, device, empty) || points.shape[0] < 0 ||
        points.shape[1] != 3)
      return invalid("terrain reflectivity points must be CUDA f32 [N, 3] on the call device");
    const std::int64_t point_count = points.shape[0];
    if (!device_tensor(anchor, DType::f64, 1, device, empty) || anchor.shape[0] != 3)
      return invalid("terrain reflectivity anchor must be CUDA f64 [3] on the call device");
    if (!device_tensor(out, DType::f64, 2, device, empty) || out.shape[0] != point_count ||
        out.shape[1] != 3)
      return invalid("terrain reflectivity out must be CUDA f64 [N, 3] on the call device");
    if (point_count > reflectivity_capacity_)
      return failure(StatusCode::work_limit, "terrain reflectivity has more points than reserved");
    // Dobson et al. (1985) is fitted over 1.4 to 18 GHz.
    if (frequency_hz < kReflectivityLowest_hz || frequency_hz > kReflectivityHighest_hz)
      return failure(StatusCode::not_supported,
                     "terrain reflectivity supports 1.4 to 18 GHz (the Dobson soil model's range)");
    try {
      char line[128];
      std::snprintf(line,
                    sizeof(line),
                    "curf.terrain.surface reflectivity: %lld points at %.17g Hz",
                    static_cast<long long>(point_count),
                    frequency_hz);
      log(LogLevel::info, line);
    } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
    }
    if (point_count == 0) return success();

    internal::DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    return launch_reflectivity(layers_->views(device_),
                               static_cast<const float*>(points.data),
                               static_cast<const double*>(anchor.data),
                               point_count,
                               frequency_hz,
                               static_cast<double*>(out.data),
                               context.stream);
  }

  Status TerrainSurfaceModel::spectral_moments(const SpectralBand& /*band*/,
                                               TensorView /*out*/,
                                               const ExecCtx& /*context*/) const noexcept {
    return failure(StatusCode::not_supported,
                   "terrain surface has no wave spectrum; spectral_moments is not supported");
  }
}  // namespace curf::terrain
