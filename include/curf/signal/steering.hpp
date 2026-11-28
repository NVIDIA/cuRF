// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_STEERING_HPP_
#define CURF_SIGNAL_STEERING_HPP_

#include "curf/coordinates/array_geometry.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/steering.h"
#include "curf/signal/window.hpp"

namespace curf::signal {
  struct SteeringRequirements {
    TensorRequirements steering, validity;
  };

  namespace steering_detail {
    template <typename T>
    SteeringRequirements requirements(const coordinates::ArrayGeometry& array,
                                      const TensorInput& directions,
                                      const DLTensor* taper,
                                      const curf_window_spec* window) {
      detail::check_real_type<T>(directions.tensor());
      if (taper) detail::check_real_type<T>(*taper);
      curf_steering_requirements result{};
      std::array<std::int64_t, 3> shape{};
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_steering_vectors_requirements(coordinates::array_view(array),
                                                  &directions.tensor(),
                                                  taper,
                                                  window,
                                                  &result,
                                                  shape.data(),
                                                  shape.size(),
                                                  error);
      });
      return {{result.steering.dtype,
               {shape[0], shape[1]},
               result.steering.minimum_alignment,
               result.steering.storage_bytes},
              {result.validity.dtype,
               {shape[2]},
               result.validity.minimum_alignment,
               result.validity.storage_bytes}};
    }

    template <typename T>
    void execute(const coordinates::ArrayGeometry& array,
                 const TensorInput& directions,
                 const DLTensor* taper,
                 const TensorOutput& steering,
                 const TensorOutput& validity,
                 const curf_window_spec* window,
                 cudaStream_t stream) {
      detail::check_real_type<T>(directions.tensor());
      if (taper) detail::check_real_type<T>(*taper);
      detail::check_complex_type<T>(steering.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_steering_vectors(coordinates::array_view(array),
                                     &directions.tensor(),
                                     taper,
                                     &steering.tensor(),
                                     &validity.tensor(),
                                     window,
                                     stream,
                                     error);
      });
    }

  }  // namespace steering_detail

  template <typename T>
  SteeringRequirements steering_vectors_requirements(const coordinates::ArrayGeometry& array,
                                                     const TensorInput& directions) {
    return steering_detail::requirements<T>(array, directions, nullptr, nullptr);
  }

  template <typename T>
  SteeringRequirements steering_vectors_requirements(const coordinates::ArrayGeometry& array,
                                                     const TensorInput& directions,
                                                     const TensorInput& taper) {
    return steering_detail::requirements<T>(array, directions, &taper.tensor(), nullptr);
  }

  template <typename T>
  SteeringRequirements steering_vectors_requirements(const coordinates::ArrayGeometry& array,
                                                     const TensorInput& directions,
                                                     const WindowSpec& window) {
    const auto spec = window.c_record();
    return steering_detail::requirements<T>(array, directions, nullptr, &spec);
  }

  template <typename T>
  void steering_vectors(const coordinates::ArrayGeometry& array,
                        const TensorInput& directions,
                        const TensorOutput& steering,
                        const TensorOutput& validity,
                        cudaStream_t stream = cudaStreamPerThread) {
    steering_detail::execute<T>(array, directions, nullptr, steering, validity, nullptr, stream);
  }

  template <typename T>
  void steering_vectors(const coordinates::ArrayGeometry& array,
                        const TensorInput& directions,
                        const TensorInput& taper,
                        const TensorOutput& steering,
                        const TensorOutput& validity,
                        cudaStream_t stream = cudaStreamPerThread) {
    steering_detail::execute<T>(array,
                                directions,
                                &taper.tensor(),
                                steering,
                                validity,
                                nullptr,
                                stream);
  }

  template <typename T>
  void steering_vectors(const coordinates::ArrayGeometry& array,
                        const TensorInput& directions,
                        const TensorOutput& steering,
                        const TensorOutput& validity,
                        const WindowSpec& window,
                        cudaStream_t stream = cudaStreamPerThread) {
    const auto spec = window.c_record();
    steering_detail::execute<T>(array, directions, nullptr, steering, validity, &spec, stream);
  }

}  // namespace curf::signal
#endif
