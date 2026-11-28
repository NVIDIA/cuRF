// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <type_traits>

#include "curf/curf.hpp"

static_assert(std::is_standard_layout_v<curf_error>);

static_assert(CURF_PRECISION_FLOAT32 == 32 && CURF_PRECISION_FLOAT64 == 64);
static_assert(std::is_trivially_copyable_v<curf_error>);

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
  const curf_error error = CURF_ERROR_INIT;
  if (error.domain != 0 || error.flags != 0 || error.native_code != 0 ||
      error.operation[0] != '\0' || error.message[0] != '\0') {
    return 1;
  }
  const curf::Error owned_error(CURF_ERROR_NOT_SUPPORTED, error);
  if (owned_error.status() != CURF_ERROR_NOT_SUPPORTED || owned_error.what()[0] == '\0') {
    return 1;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    std::cerr << "A CUDA-capable GPU is required\n";
    return 1;
  }
  float payload[12]{};
  std::int64_t shape[]{3, 4};
  std::int64_t strides[2]{};
  DLTensor compact;
  DLTensor explicit_view;
  if (curf_tensor_init_compact(payload,
                               2,
                               shape,
                               {kDLFloat, 32, 1},
                               {kDLCPU, 0},
                               0,
                               &compact,
                               strides,
                               2,
                               nullptr) != CURF_SUCCESS ||
      curf_tensor_init(payload,
                       2,
                       shape,
                       strides,
                       {kDLFloat, 32, 1},
                       {kDLCPU, 0},
                       0,
                       &explicit_view,
                       nullptr) != CURF_SUCCESS ||
      compact.shape != shape || explicit_view.strides != strides || strides[0] != 4) {
    return 1;
  }
  try {
    const auto typed = curf::make_tensor_descriptor(payload, shape, DLDevice{kDLCPU, 0});
    const auto strided = curf::make_tensor_descriptor(payload, shape, strides, DLDevice{kDLCPU, 0});
    const auto copied = typed;
    if (typed.dl_tensor().data != payload || typed.dl_tensor().shape == shape ||
        copied.dl_tensor().shape == typed.dl_tensor().shape ||
        strided.dl_tensor().strides[0] != strides[0]) {
      return 1;
    }
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
  std::cout << "cuRF " << CURF_VERSION_STRING << ": matching C++20 contract\n";
  return 0;
}
