// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/coordinates/phase.hpp>
#include <curf_internal/dsp_export.hpp>
#include <variant>

#include "block.hpp"

namespace curf::scene::detail::backprojection {
  // The simulator supplies rebased geometry; the checked caller uses the affine origin.
  struct FormationGrid {
    DVec x_direction, y_direction, origin;
    double dx_m, dy_m;
    int nx, ny, bins, pulses;
    double frequency_hz, samples_per_second;

    __device__ DVec point(int x, int y) const {
      return {x_direction.x * (x * dx_m) + y_direction.x * (y * dy_m),
              x_direction.y * (x * dx_m) + y_direction.y * (y * dy_m),
              x_direction.z * (x * dx_m) + y_direction.z * (y * dy_m)};
    }
  };

  template <typename T>
  struct StridedMatrix {
    T* data;
    std::int64_t row_stride, column_stride;

    __device__ T& operator()(int row, int column) const {
      return data[row * row_stride + column * column_stride];
    }
  };

  struct ExplicitPoints {
    const double* data = nullptr;
    std::int64_t row_stride = 0, column_stride = 0, axis_stride = 0;
  };

  enum class CheckedKernel { Direct, Anchored };
  enum class CheckedOutput { Overwrite, Add, Subtract };

  template <typename T>
  struct CheckedProfiles {
    using Complex = cuda::std::complex<T>;

    StridedMatrix<const Complex> profiles;
    StridedMatrix<const double> transmitters, receivers, references;
    StridedMatrix<const T> weights;
    StridedMatrix<Complex> image;
    double spacing, origin_m;
    CheckedKernel kernel;
    CheckedOutput output;
    ExplicitPoints points{};
  };

  struct SimulatorProfiles {
    const c64* profiles;
    const double *transmitters, *receivers, *references;
    c128* accumulator;
    c64* image;
    int first_pulse;
    double scale;
  };

  using PreparedProfiles =
      std::variant<CheckedProfiles<float>, CheckedProfiles<double>, SimulatorProfiles>;

  // Callers validate shapes, sampling and geometry before submission and keep
  // the borrowed device buffers live until the stream completes.
  CURF_DSP_EXPORT cudaError_t submit_prepared(cudaStream_t stream,
                                              FormationGrid grid,
                                              const PreparedProfiles& profiles) noexcept;

  // Compiled with the checked path's contraction settings.
  void launch_checked(cudaStream_t, FormationGrid, const CheckedProfiles<float>&) noexcept;
  void launch_checked(cudaStream_t, FormationGrid, const CheckedProfiles<double>&) noexcept;

}  // namespace curf::scene::detail::backprojection
