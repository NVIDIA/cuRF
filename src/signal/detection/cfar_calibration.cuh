// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_DETECTION_CFAR_CALIBRATION_CUH_
#define CURF_SIGNAL_DETECTION_CFAR_CALIBRATION_CUH_

#include <cuda.h>

#include <vector>

#include "curf/signal/cfar.h"

namespace curf::detail::detection {
  inline constexpr int max_os_references = 512;

  struct Stencil {
    curf_cfar_stencil spec{};
    int patterns[2]{1, 1};
    int maximum_references = 0;

    __host__ __device__ int half(int axis) const {
      return static_cast<int>(spec.guard[axis] + spec.training[axis]);
    }

    __host__ __device__ int pattern_position(int axis, int position) const {
      const int right = static_cast<int>(spec.extent[axis]) - 1 - position;
      if (spec.boundary == CURF_CFAR_CIRCULAR) return 0;
      if (position <= half(axis)) return position;
      if (right < half(axis)) return patterns[axis] - 1 - right;
      return half(axis);
    }

    __host__ __device__ int coordinate(int axis, int pattern) const {
      const int center = half(axis);
      if (pattern <= center) return pattern;
      return static_cast<int>(spec.extent[axis]) - (patterns[axis] - pattern);
    }

    __host__ __device__ int index(int y, int x, int references) const {
      if (spec.method == CURF_CFAR_CA || spec.method == CURF_CFAR_OS) return references;
      const int first = pattern_position(0, y);
      return spec.dimensions == 1 ? first : first * patterns[1] + pattern_position(1, x);
    }
  };

  template <typename T>
  __device__ T goso_statistic(const T* means, const int* counts, bool greatest) {
    T result = 0;
    bool present = false;
    for (int side = 0; side < 4; ++side) {
      if (!counts[side]) continue;
      const T mean = means[side];
      if (!present || (greatest ? mean > result : mean < result)) result = mean;
      present = true;
    }
    return result;
  }

  template <typename T>
  __device__ T order_statistic(T* values, int count, int rank) {
    // Bounded in-place selection with a three-way partition for repeated powers.
    int left = 0;
    int right = count - 1;
    while (left < right) {
      const T pivot = values[left + (right - left) / 2];
      int low = left;
      int high = right;
      int next = left;
      while (next <= high) {
        if (values[next] < pivot) {
          const T value = values[low];
          values[low++] = values[next];
          values[next++] = value;
        } else if (values[next] > pivot) {
          const T value = values[high];
          values[high--] = values[next];
          values[next] = value;
        } else {
          ++next;
        }
      }
      if (rank < low)
        right = low - 1;
      else if (rank > high)
        left = high + 1;
      else
        return pivot;
    }
    return values[rank];
  }
}  // namespace curf::detail::detection

struct curf_cfar_calibration {
  curf::detail::detection::Stencil stencil;
  curf_cfar_calibration_info info;
  std::vector<double> host_coefficients;
  const double* device_coefficients = nullptr;
  CUcontext context = nullptr;
};

#endif
