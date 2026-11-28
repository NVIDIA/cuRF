// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <cstdint>
#include <cuda/std/array>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/matx_guard.hpp"
#include "common/processing/matx_views.hpp"
#include "coordinates/processing/wgs84.hpp"
#include "curf/coordinates/lattice.h"
#include "curf/error.hpp"

namespace {
  /** @brief Stateless MatX generator; geometry is node-owned and payload/status remain borrowed. */
  struct SurfacePoints {
    curf_wgs84_surface surface;
    std::uint32_t* status;

    __device__ double operator()(cuda::std::array<matx::index_t, 3> index, auto) const {
      double p[3];
      const double residual = curf::detail::wgs84::point(surface, index[0], index[1], p);
      const bool valid = ::isfinite(residual) && residual <= 1e-6 && ::isfinite(p[0]) &&
                         ::isfinite(p[1]) && ::isfinite(p[2]);
      if (!valid && index[2] == 0) atomicOr(status, 1U);
      return valid ? p[index[2]] : 0;
    }
  };
}  // namespace

extern "C" curf_status curf_generate_wgs84_surface_points(const curf_wgs84_surface* surface,
                                                          const DLTensor* output,
                                                          const DLTensor* numerical_status,
                                                          cudaStream_t stream,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_generate_wgs84_surface_points", error, [=] {
    namespace detail = curf::detail;
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto valid = curf_wgs84_surface_validate(surface, &diagnostic);
    if (valid != CURF_SUCCESS) throw curf::Error(valid, diagnostic);
    const auto target = detail::device_layout(output, kDLFloat, 64);
    const auto flag = detail::device_layout(numerical_status, kDLUInt, 32);
    if (target.rank != 3 || target.shape[0] != surface->rows ||
        target.shape[1] != surface->columns || target.shape[2] != 3 ||
        !((flag.rank == 0) || (flag.rank == 1 && flag.shape[0] == 1)))
      throw std::invalid_argument(
          "Surface output must be float64 [H,W,3] with uint32 scalar status");
    detail::require_disjoint_metadata(target.region, flag.region);
    const auto metadata = detail::metadata_region_for(std::span(surface, 1));
    detail::require_disjoint_metadata(target.region, metadata);
    detail::require_disjoint_metadata(flag.region, metadata);
    detail::check_stream_context(stream);
    detail::invoke_matx([&] {
      auto* status = static_cast<std::uint32_t*>(flag.data);
      auto scalar = matx::make_tensor<std::uint32_t>(status, {});
      (scalar = 0U).run(stream);
      auto points = detail::matx_view<double, 3>(target);
      (points = matx::apply_idx(
           SurfacePoints{*surface, status},
           matx::zeros<int>(
               cuda::std::array<matx::index_t, 3>{surface->rows, surface->columns, 3})))
          .run(stream);
    });
    detail::cuda_check(cudaGetLastError());
  });
}
