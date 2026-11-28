// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_DETECTION_CFAR_TRAINING_CUH_
#define CURF_SIGNAL_DETECTION_CFAR_TRAINING_CUH_

#include <cuda_runtime.h>

#include <cstdint>

namespace curf::detail::detection {
  struct TrainingAxis {
    int center, extent, guard, first, last;
    bool circular;
  };

  __device__ inline TrainingAxis training_axis(int center,
                                               int extent,
                                               int guard,
                                               int radius,
                                               bool circular = false) {
    return {center,
            extent,
            guard,
            circular ? -radius : max(-radius, -center),
            circular ? radius : min(radius, extent - 1 - center),
            circular};
  }

  __device__ inline int training_coordinate(const TrainingAxis& axis, int offset) {
    if (axis.circular) {
      if (offset < -axis.center) return (axis.extent + offset) + axis.center;
      if (offset >= axis.extent - axis.center) return offset - (axis.extent - axis.center);
    }
    return axis.center + offset;
  }

  struct TrainingRing {
    TrainingAxis row, column;

    __device__ std::int64_t count() const {
      const auto width = [](const TrainingAxis& axis) -> std::int64_t {
        return axis.last - axis.first + 1;
      };
      const auto guard_width = [](const TrainingAxis& axis) -> std::int64_t {
        return min(axis.last, axis.guard) - max(axis.first, -axis.guard) + 1;
      };
      return width(row) * width(column) - guard_width(row) * guard_width(column);
    }
  };

  // Visit real samples only. The reverse order preserves the simulator's
  // accumulation when the old convolution would swap the two operands.
  template <bool Reverse = false, typename Visit>
  __device__ bool visit_training(const TrainingRing& ring, Visit visit) {
    const int rows = ring.row.last - ring.row.first + 1;
    const int columns = ring.column.last - ring.column.first + 1;
    for (int r = 0; r < rows; ++r) {
      const int dy = Reverse ? ring.row.last - r : ring.row.first + r;
      const int row = training_coordinate(ring.row, dy);
      const bool guard_row = abs(dy) <= ring.row.guard;
      for (int c = 0; c < columns; ++c) {
        const int dx = Reverse ? ring.column.last - c : ring.column.first + c;
        if (guard_row && abs(dx) <= ring.column.guard) continue;
        if (!visit(row, training_coordinate(ring.column, dx), dy, dx)) return false;
      }
    }
    return true;
  }

  __device__ inline void update_mean(double value, double& mean, int& count) {
    mean += (value - mean) / ++count;
  }

  struct CaTraining {
    double power = 0;
    int count = 0;
    bool valid = true;
  };

  // The checked detector needs an overflow-resistant finite mean. Simulator
  // frames expose a rounded raw sum and propagate nonfinite training power.
  template <bool Mean, bool Reverse = false, typename Read>
  __device__ CaTraining ca_training(const TrainingRing& ring, Read read) {
    CaTraining result;
    result.valid = visit_training<Reverse>(ring, [&](int row, int column, int, int) {
      const double value = read(row, column);
      if constexpr (Mean) {
        if (!isfinite(value) || value < 0) return false;
        update_mean(value, result.power, result.count);
      } else {
        result.power += value;
      }
      return true;
    });
    return result;
  }
}  // namespace curf::detail::detection

#endif
