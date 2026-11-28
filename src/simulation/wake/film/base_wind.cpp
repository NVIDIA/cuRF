// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The base sea's wind speed at reservation (base_wind.hpp): one sample() of
 * kEnvWindVelocity at one point.
 */
#include "film/base_wind.hpp"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace curf::wake::film {
  namespace {
    // The query in one device block: point [1, 3], anchor [3], time [1], index [1], wind [1, 2].
    struct WindQuery {
      float point_m[3] = {0.0F, 0.0F, 0.0F};
      double anchor_m[3] = {};
      double time_s{};
      std::uint32_t time_index = 0;
      float wind_mps[2] = {0.0F, 0.0F};
    };

    TensorView device_view(void* data,
                           DType dtype,
                           std::int32_t device,
                           std::int64_t rows,
                           std::int64_t width) {
      TensorView view{data,
                      dtype,
                      Device::cuda,
                      static_cast<std::uint8_t>(width != 0 ? 2 : 1),
                      0,
                      device,
                      {rows}};
      if (width != 0) view.shape[1] = width;
      return view;
    }
  }  // namespace

  Status base_wind_speed(const IEnvironmentModel& base,
                         Epoch epoch,
                         double time_s,
                         const double (&point_m)[2],
                         const ExecCtx& context,
                         double& speed_mps) noexcept {
    speed_mps = std::numeric_limits<double>::quiet_NaN();
    if ((base.fields() & kEnvWindVelocity) == 0) return success();

    // The point is the anchor itself, so it keeps its double precision.
    WindQuery query;
    query.anchor_m[0] = point_m[0];
    query.anchor_m[1] = point_m[1];
    query.anchor_m[2] = 0.0;
    query.time_s = time_s;
    WindQuery* device_query = nullptr;
    Status status =
        cuda_status(cudaMalloc(reinterpret_cast<void**>(&device_query), sizeof(WindQuery)));
    if (!is_ok(status)) return status;
    status = cuda_status(cudaMemcpyAsync(device_query,
                                         &query,
                                         sizeof(WindQuery),
                                         cudaMemcpyHostToDevice,
                                         context.stream));
    if (is_ok(status))
      status = base.sample(kEnvWindVelocity,
                           epoch,
                           device_view(device_query->point_m, DType::f32, context.device, 1, 3),
                           device_view(device_query->anchor_m, DType::f64, context.device, 3, 0),
                           device_view(&device_query->time_s, DType::f64, context.device, 1, 0),
                           device_view(&device_query->time_index, DType::u32, context.device, 1, 0),
                           EnvSampleOptions{},
                           device_view(device_query->wind_mps, DType::f32, context.device, 1, 2),
                           context);
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(&query,
                                           device_query,
                                           sizeof(WindQuery),
                                           cudaMemcpyDeviceToHost,
                                           context.stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(context.stream));
    cudaFree(device_query);
    if (!is_ok(status)) return status;
    speed_mps =
        std::hypot(static_cast<double>(query.wind_mps[0]), static_cast<double>(query.wind_mps[1]));
    return success();
  }

}  // namespace curf::wake::film
