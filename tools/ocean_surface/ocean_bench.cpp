// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief OS-6b SAR-like timing: SeaSurface::evaluate_points (the path the model's sample()
 * wraps) for many distinct times, a fixed number of random points per time.
 *
 * usage: ocean_bench SEA_STATE EXTENT_M SPACING_M SECOND_ORDER(on|off) RANK POINTS_PER_TIME
 *                    TIMES TIMES_PER_CALL
 * Prints one line: create seconds, device bytes, and the median and mean milliseconds per
 * time over the calls after one warm-up call. RANK is ignored by builds without
 * second_order.rank (define OCEAN_BENCH_NO_RANK).
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "sampling/sea_surface.hpp"
#include "spectrum/sea_inputs.hpp"

namespace {

  using namespace curf;
  using namespace curf::ocean_surface;

  void check(Status status, const char* what) {
    if (is_ok(status)) return;
    std::fprintf(stderr, "ocean_bench: %s failed: %s\n", what, status.message);
    std::exit(1);
  }

  void check_cuda(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "ocean_bench: %s failed: %s\n", what, cudaGetErrorString(error));
    std::exit(1);
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc != 9) {
    std::fprintf(stderr,
                 "usage: ocean_bench SEA_STATE EXTENT_M SPACING_M on|off RANK POINTS_PER_TIME "
                 "TIMES TIMES_PER_CALL\n");
    return 2;
  }
  const int sea_state = std::atoi(argv[1]);
  const double extent_m = std::atof(argv[2]);
  const double spacing_m = std::atof(argv[3]);
  const bool second_order = std::string(argv[4]) == "on";
  const int rank = std::atoi(argv[5]);
  const std::int64_t points_per_time = std::atoll(argv[6]);
  const int times = std::atoi(argv[7]);
  const int times_per_call = std::atoi(argv[8]);
  (void)rank;

  SeaInputs inputs{};
  inputs.seed = 1;
  inputs.sea_state = sea_state;
  inputs.direction_deg = 30.0;
  inputs.region.extent_m[0] = extent_m;
  inputs.region.extent_m[1] = extent_m;
  inputs.region.spacing_m = spacing_m;
  inputs.second_order.enabled = second_order;
#ifndef OCEAN_BENCH_NO_RANK
  inputs.second_order.rank = rank;
#endif
  SeaParameters parameters{};
  check(resolve_sea_parameters(inputs, parameters), "resolve_sea_parameters");

  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
  SeaSurface surface;
  const auto create_start = std::chrono::steady_clock::now();
  check(surface.create(parameters, stream), "SeaSurface::create");
  const double create_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - create_start).count();

  // Points of one call: times_per_call times, points_per_time random positions each, times
  // 1 ms apart (a pulse interval), positions uniform over the region.
  const std::int64_t call_points = points_per_time * times_per_call;
  std::mt19937_64 generator(7);
  std::uniform_real_distribution<double> position(-0.5 * extent_m, 0.5 * extent_m);
  std::vector<double> host_xy(static_cast<std::size_t>(2 * call_points));
  for (double& value : host_xy) value = position(generator);
  double* device_xy = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_xy), host_xy.size() * sizeof(double)),
             "cudaMalloc points");
  check_cuda(cudaMemcpy(device_xy,
                        host_xy.data(),
                        host_xy.size() * sizeof(double),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy points");
  const SurfaceField fields[] = {SurfaceField::elevation,
                                 SurfaceField::slope_x,
                                 SurfaceField::slope_y,
                                 SurfaceField::velocity_u,
                                 SurfaceField::velocity_v,
                                 SurfaceField::velocity_w};
  float* outputs[kSurfaceFieldCount] = {};
  std::uint32_t mask = 0;
  for (SurfaceField field : fields) {
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&outputs[static_cast<int>(field)]),
                          call_points * sizeof(float)),
               "cudaMalloc output");
    mask |= 1u << static_cast<int>(field);
  }

  // Each call's time table on the device, and the time index of every point (fixed).
  std::vector<std::uint32_t> host_index(static_cast<std::size_t>(call_points));
  for (int slot = 0; slot < times_per_call; ++slot)
    std::fill(host_index.begin() + slot * points_per_time,
              host_index.begin() + (slot + 1) * points_per_time,
              static_cast<std::uint32_t>(slot));
  double* device_times = nullptr;
  std::uint32_t* device_index = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_times), times_per_call * sizeof(double)),
             "cudaMalloc times");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_index),
                        host_index.size() * sizeof(std::uint32_t)),
             "cudaMalloc time index");
  check_cuda(cudaMemcpy(device_index,
                        host_index.data(),
                        host_index.size() * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy time index");
  check(surface.reserve_points(call_points, times_per_call, mask, stream),
        "SeaSurface::reserve_points");

  std::vector<double> host_times(static_cast<std::size_t>(times_per_call));
  std::vector<double> per_time_ms;
  const int calls = times / times_per_call;
  for (int call = 0; call <= calls; ++call) {  // call 0 is the warm-up
    for (int slot = 0; slot < times_per_call; ++slot)
      host_times[static_cast<std::size_t>(slot)] = 0.001 * (call * times_per_call + slot);
    check_cuda(cudaMemcpy(device_times,
                          host_times.data(),
                          host_times.size() * sizeof(double),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy times");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    const auto start = std::chrono::steady_clock::now();
    check(surface.evaluate_points(device_xy,
                                  call_points,
                                  device_times,
                                  times_per_call,
                                  device_index,
                                  kUnlimitedBand_rad_m,
                                  mask,
                                  outputs,
                                  nullptr,
                                  stream),
          "SeaSurface::evaluate_points");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (call > 0) per_time_ms.push_back(elapsed_ms / times_per_call);
  }
  std::vector<double> sorted = per_time_ms;
  std::sort(sorted.begin(), sorted.end());
  double mean = 0.0;
  for (double value : per_time_ms) mean += value;
  mean /= static_cast<double>(per_time_ms.size());
  std::printf(
      "ocean_bench: sea_state %d extent %g spacing %g second_order %s rank %d points_per_time "
      "%lld times %d times_per_call %d create_s %.3f device_mib %.1f median_ms_per_time %.3f "
      "mean_ms_per_time %.3f\n",
      sea_state,
      extent_m,
      spacing_m,
      second_order ? "on" : "off",
      rank,
      static_cast<long long>(points_per_time),
      calls * times_per_call,
      times_per_call,
      create_s,
      static_cast<double>(surface.device_bytes()) / (1024.0 * 1024.0),
      sorted[sorted.size() / 2],
      mean);
  for (float* output : outputs) cudaFree(output);
  cudaFree(device_index);
  cudaFree(device_times);
  cudaFree(device_xy);
  cudaStreamDestroy(stream);
  return 0;
}
