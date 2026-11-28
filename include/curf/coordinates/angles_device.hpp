// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_ANGLES_DEVICE_HPP_
#define CURF_COORDINATES_ANGLES_DEVICE_HPP_

#include "curf/coordinates/angles_device.h"
#include "curf/coordinates/array_geometry.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::coordinates {
  namespace angle_detail {
    template <typename T, auto Convert>
    void convert(const TensorInput& input,
                 const TensorOutput& output,
                 const TensorOutput& validity,
                 coordinates::AngleConvention convention,
                 cudaStream_t stream) {
      detail::check_real_type<T>(input.tensor());
      detail::check_real_type<T>(output.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return Convert(&input.tensor(),
                       &output.tensor(),
                       &validity.tensor(),
                       convention.c_record(),
                       stream,
                       error);
      });
    }
  }  // namespace angle_detail

  template <typename T>
  void angles_to_directions(const TensorInput& angles,
                            const TensorOutput& directions,
                            const TensorOutput& validity,
                            coordinates::AngleConvention convention = coordinates::radar_boresight,
                            cudaStream_t stream = cudaStreamPerThread) {
    angle_detail::convert<T, curf_angles_to_directions>(angles,
                                                        directions,
                                                        validity,
                                                        convention,
                                                        stream);
  }

  template <typename T>
  void directions_to_angles(const TensorInput& directions,
                            const TensorOutput& angles,
                            const TensorOutput& validity,
                            coordinates::AngleConvention convention = coordinates::radar_boresight,
                            cudaStream_t stream = cudaStreamPerThread) {
    angle_detail::convert<T, curf_directions_to_angles>(directions,
                                                        angles,
                                                        validity,
                                                        convention,
                                                        stream);
  }
}  // namespace curf::coordinates
#endif
