// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <type_traits>

#include "curf/curf.hpp"

static_assert(CURF_PRECISION_FLOAT32 == 32 && CURF_PRECISION_FLOAT64 == 64);

namespace {
  struct AngleData {
    float power, direction[3], angle[2];
    std::int64_t written;
    std::uint8_t overflow;
    std::uint32_t status;
  };

  bool run_selection(int ordinal) {
    AngleData* data = nullptr;
    if (cudaMallocManaged(&data, sizeof(AngleData)) != cudaSuccess) return false;
    *data = {1.f, {1.f, 0.f, 0.f}, {}, 0, 0, 0};
    const DLDevice device{kDLCUDAManaged, ordinal};
    const auto scalar = [&](auto* value, DLDataType type) {
      return DLTensor{value, device, 0, type, nullptr, nullptr, 0};
    };
    std::int64_t one[]{1}, directions_shape[]{1, 3}, angle_shape[]{1, 2};
    const DLTensor power{&data->power, device, 1, {kDLFloat, 32, 1}, one, nullptr, 0};
    const DLTensor
        directions{data->direction, device, 2, {kDLFloat, 32, 1}, directions_shape, nullptr, 0};
    const DLTensor angles{data->angle, device, 2, {kDLFloat, 32, 1}, angle_shape, nullptr, 0};
    const auto status = scalar(&data->status, {kDLUInt, 32, 1});
    const auto overflow = scalar(&data->overflow, {kDLUInt, 8, 1});
    const auto written = scalar(&data->written, {kDLInt, 64, 1});
    try {
      curf::signal::select_list_angles<float>(power,
                                              directions,
                                              1,
                                              angles,
                                              written,
                                              overflow,
                                              status);
    } catch (const curf::Error&) {
      static_cast<void>(cudaFree(data));
      return false;
    }
    const auto finished = cudaStreamSynchronize(cudaStreamPerThread);
    const bool valid = finished == cudaSuccess && data->status == CURF_ANGLE_SELECTION_SUCCESS &&
                       data->written == 1 && !data->overflow && data->angle[0] == 0.f &&
                       data->angle[1] == 0.f;
    return cudaFree(data) == cudaSuccess && valid;
  }

  __global__ void write_value(int* value) { *value = 42; }
}  // namespace

static_assert(std::is_same_v<std::underlying_type_t<curf::coordinates::CoordinateFrameType>,
                             curf_coordinate_frame_type>);
static_assert(std::is_same_v<std::underlying_type_t<curf::coordinates::Ellipsoid>, curf_ellipsoid>);
static_assert(sizeof(curf::coordinates::CoordinateFrameType) == 4 &&
              sizeof(curf::coordinates::Ellipsoid) == 4);
static_assert(!std::is_convertible_v<curf::coordinates::CoordinateFrameType, std::uint32_t> &&
              !std::is_convertible_v<curf::coordinates::Ellipsoid, std::uint32_t>);
static_assert(static_cast<std::uint32_t>(curf::coordinates::CoordinateFrameType::ecef) == 1 &&
              static_cast<std::uint32_t>(curf::coordinates::CoordinateFrameType::enu) == 2 &&
              static_cast<std::uint32_t>(curf::coordinates::CoordinateFrameType::ned) == 3 &&
              static_cast<std::uint32_t>(curf::coordinates::CoordinateFrameType::scene_local) ==
                  4 &&
              static_cast<std::uint32_t>(curf::coordinates::Ellipsoid::wgs84) == 1);

static_assert(std::is_same_v<curf::coordinates::GeodeticAnchor, curf_geodetic_anchor>);
static_assert(std::is_standard_layout_v<curf_geodetic_anchor> &&
              std::is_trivially_copyable_v<curf_geodetic_anchor> &&
              std::is_aggregate_v<curf_geodetic_anchor>);

static_assert(std::is_same_v<curf::coordinates::FrameEpoch, curf_frame_epoch>);
static_assert(std::is_standard_layout_v<curf_frame_epoch> &&
              std::is_trivially_copyable_v<curf_frame_epoch>);

static_assert(CURF_TIME_SCALE_UTC == 1 && CURF_TIME_SCALE_TAI == 2);

int main() {
  try {
    curf::check_contract();
  } catch (const std::runtime_error& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  // Named anchor metadata only; the enclosing frame/operation states the ellipsoid.
  const curf::coordinates::GeodeticAnchor anchor{.latitude_deg = 37.25,
                                                 .longitude_deg = -122.5,
                                                 .ellipsoid_height_m = -12.5};
  auto copied_anchor = anchor;
  copied_anchor.ellipsoid_height_m = 100.25;
  if (anchor.latitude_deg != 37.25 || anchor.longitude_deg != -122.5 ||
      anchor.ellipsoid_height_m != -12.5 || copied_anchor.latitude_deg != 37.25 ||
      copied_anchor.longitude_deg != -122.5 || copied_anchor.ellipsoid_height_m != 100.25) {
    return 1;
  }
  // Raw metadata only: constructing this alias performs no time conversion or validation.
  const curf::coordinates::FrameEpoch
      epoch{CURF_TIME_SCALE_TAI, 1958, 1, 1, 0, 0, 0, 0.125, 0x1p-40};
  auto copied_epoch = epoch;
  copied_epoch.elapsed_seconds = 2.0;
  if (epoch.elapsed_seconds != 0x1p-40 || epoch.reference_fractional_second != 0.125 ||
      copied_epoch.reference_year != 1958 || copied_epoch.elapsed_seconds != 2.0) {
    return 1;
  }
  try {
    curf::coordinates::validate_anchor(anchor);
    // Structural success does not verify leap-second history or convert the instant.
    curf::coordinates::validate_epoch(epoch);
  } catch (const curf::Error& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
  // Host metadata value only; this does not execute a requirements query.
  const curf::TensorRequirements requirements{{kDLFloat, 32, 1}, {3, 4}, 4, 48};
  auto copied_requirements = requirements;
  copied_requirements.shape[0] = 2;
  if (requirements.shape[0] != 3 || copied_requirements.shape[0] != 2 ||
      requirements.storage_bytes != 48) {
    return 1;
  }
  const curf_error diagnostic = CURF_ERROR_INIT;
  const curf::Error owned_error(CURF_ERROR_NOT_SUPPORTED, diagnostic);
  if (owned_error.status() != CURF_ERROR_NOT_SUPPORTED || owned_error.what()[0] == '\0') {
    return 1;
  }
  int* device_value = nullptr;
  if (cudaMalloc(&device_value, sizeof(int)) != cudaSuccess) {
    return 1;
  }
  int ordinal = 0;
  std::int64_t shape[]{1};
  std::int64_t strides[1]{};
  DLTensor compact;
  DLTensor explicit_view;
  if (cudaGetDevice(&ordinal) != cudaSuccess ||
      curf_tensor_init_compact(device_value,
                               1,
                               shape,
                               {kDLInt, 32, 1},
                               {kDLCUDA, ordinal},
                               0,
                               &compact,
                               strides,
                               1,
                               nullptr) != CURF_SUCCESS ||
      curf_tensor_init(device_value,
                       1,
                       shape,
                       strides,
                       {kDLInt, 32, 1},
                       {kDLCUDA, ordinal},
                       0,
                       &explicit_view,
                       nullptr) != CURF_SUCCESS ||
      compact.data != device_value || explicit_view.strides != strides || strides[0] != 1) {
    static_cast<void>(cudaFree(device_value));
    return 1;
  }
  try {
    const auto typed =
        curf::make_tensor_descriptor(device_value, shape, DLDevice{kDLCUDA, ordinal});
    const auto strided =
        curf::make_tensor_descriptor(device_value, shape, strides, DLDevice{kDLCUDA, ordinal});
    if (typed.dl_tensor().data != device_value || typed.dl_tensor().shape == shape ||
        strided.dl_tensor().dtype.code != kDLInt || strided.dl_tensor().strides[0] != 1) {
      static_cast<void>(cudaFree(device_value));
      return 1;
    }
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    static_cast<void>(cudaFree(device_value));
    return 1;
  }
  // clang-format off
  write_value<<<1, 1, 0, cudaStreamPerThread>>>(device_value);
  // clang-format on
  const auto launch = cudaGetLastError();
  const auto completion = cudaStreamSynchronize(cudaStreamPerThread);
  if (launch != cudaSuccess || completion != cudaSuccess) {
    // Process exit retains unresolved storage rather than releasing pending uses.
    return 1;
  }
  int value = 0;
  const auto transfer = cudaMemcpy(&value, device_value, sizeof(int), cudaMemcpyDeviceToHost);
  const auto release = cudaFree(device_value);
  return transfer == cudaSuccess && release == cudaSuccess && value == 42 && run_selection(ordinal)
             ? 0
             : 1;
}
