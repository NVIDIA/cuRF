// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host helpers shared by the plugin's environment models (curf.ocean_surface.sea
 * and curf.ocean_surface.components): device buffers, the call's device, the epoch offset and
 * the metadata checks of sample() and spectral_moments().
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf_internal/device_buffer.hpp>
#include <curf_internal/device_scope.hpp>
#include <curf_internal/epoch.hpp>

#include "spectrum/spectral_moments.hpp"

namespace curf::ocean_surface {
  using internal::DeviceBuffer;
  using internal::DeviceScope;

  // A CUDA tensor on `device` with this dtype and rank; null data only when allowed.
  inline bool device_tensor(const TensorView& view,
                            DType dtype,
                            int rank,
                            std::int32_t device,
                            bool allow_null = false) noexcept {
    return (allow_null || view.data != nullptr) && view.device == Device::cuda &&
           view.device_id == device && view.dtype == dtype && view.rank == rank;
  }

  // Seconds from a model's epoch_gps_ns to a call epoch, integer nanoseconds subtracted
  // first so small differences stay exact at a large absolute epoch.
  inline Status epoch_offset_seconds(std::int64_t model_epoch_ns,
                                     Epoch epoch,
                                     double& offset_s) noexcept {
    std::int64_t difference_ns = 0;
    if (!internal::subtract_epoch_ns(epoch.gps_ns, model_epoch_ns, difference_ns))
      return invalid("ocean surface relative epoch overflows");
    offset_s = static_cast<double>(difference_ns) * 1e-9;
    return success();
  }

  // The shape of one sample() call that passed check_sample_views.
  struct SampleShape {
    std::int64_t point_count = 0;  // N
    std::int64_t time_count = 0;   // M
  };

  // The host-visible metadata of one sample() call: points f32 [N, 3], anchor f64 [3],
  // times f64 [M], time_index u32 [N] and out f32 [N, columns], all CUDA tensors on `device`;
  // with N = 0 the per-point views and the anchor may be null. invalid_argument for a bad
  // view, a k_max that is NaN or <= 0, or a field outside the reserved ones; work_limit for N
  // or M above the reserved capacity.
  inline Status check_sample_views(std::uint32_t fields,
                                   const TensorView& points,
                                   const TensorView& anchor,
                                   const TensorView& times,
                                   const TensorView& time_index,
                                   const EnvSampleOptions& options,
                                   const TensorView& out,
                                   int columns,
                                   const EnvSampleCapacity& reserved,
                                   std::int32_t device,
                                   SampleShape& shape) noexcept {
    const bool empty = points.rank == 2 && points.shape[0] == 0;
    if (!device_tensor(points, DType::f32, 2, device, empty) || points.shape[0] < 0 ||
        points.shape[1] != 3)
      return invalid("ocean surface sample points must be CUDA f32 [N, 3] on the call device");
    const std::int64_t point_count = points.shape[0];
    if (!device_tensor(anchor, DType::f64, 1, device, empty) || anchor.shape[0] != 3)
      return invalid("ocean surface sample anchor must be CUDA f64 [3] on the call device");
    if (!device_tensor(times, DType::f64, 1, device, empty) || times.shape[0] < 0 ||
        (point_count > 0 && times.shape[0] == 0))
      return invalid(
          "ocean surface sample times must be CUDA f64 [M] on the call device, "
          "M > 0 when N > 0");
    const std::int64_t time_count = times.shape[0];
    if (!device_tensor(time_index, DType::u32, 1, device, empty) ||
        time_index.shape[0] != point_count)
      return invalid("ocean surface sample time_index must be CUDA u32 [N] on the call device");
    if (!device_tensor(out, DType::f32, 2, device, empty) || out.shape[0] != point_count ||
        out.shape[1] != columns)
      return invalid("ocean surface sample out must be CUDA f32 [N, K] on the call device");
    if (!(options.k_max_rad_m > 0.0)) return invalid("ocean surface sample k_max must be > 0");
    if ((fields & ~reserved.fields) != 0)
      return invalid("ocean surface sample field was not reserved");
    if (point_count > reserved.max_points || time_count > reserved.max_times)
      return failure(StatusCode::work_limit,
                     "ocean surface sample has more points or times than reserved");
    shape = {point_count, time_count};
    return success();
  }

  // invalid_argument unless the band is finite with 0 <= k_lo <= k_hi and out is a CUDA
  // f64 [6] tensor with data on the call device.
  inline Status check_moment_arguments(const SpectralBand& band,
                                       const TensorView& out,
                                       std::int32_t device) noexcept {
    if (!std::isfinite(band.k_lo_rad_m) || !std::isfinite(band.k_hi_rad_m))
      return invalid("ocean surface spectral_moments band edges must be finite");
    if (!(band.k_lo_rad_m >= 0.0) || !(band.k_hi_rad_m >= band.k_lo_rad_m))
      return invalid("ocean surface spectral_moments band needs 0 <= k_lo <= k_hi");
    if (device < 0 || !device_tensor(out, DType::f64, 1, device) ||
        out.shape[0] != kSpectralMomentCount)
      return invalid("ocean surface spectral_moments out must be CUDA f64 [6] on the call device");
    return success();
  }

  // invalid_argument for a NaN edge, k_lo < 0 or k_hi < k_lo (IWaveComponents).
  inline Status check_component_band(const SpectralBand& band) noexcept {
    if (!(band.k_lo_rad_m >= 0.0) || !(band.k_hi_rad_m >= band.k_lo_rad_m) ||
        std::isinf(band.k_lo_rad_m))
      return invalid("ocean surface wave_components band needs 0 <= k_lo <= k_hi, k_lo finite");
    return success();
  }
}  // namespace curf::ocean_surface
