// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "formation.cuh"

namespace curf::scene::detail::backprojection {
  namespace {
    template <typename T>
    struct CheckedRows {
      using Complex = cuda::std::complex<T>;

      StridedMatrix<const Complex> profiles;
      StridedMatrix<const double> transmitters, receivers, references;
      StridedMatrix<const T> weights;
      StridedMatrix<Complex> image;
      double spacing, origin_m;
      CheckedOutput output;

      __device__ static Vec3 position(StridedMatrix<const double> rows, int row, Vec3 origin) {
        return subtract({rows(row, 0), rows(row, 1), rows(row, 2)}, origin);
      }

      __device__ Vec3 tx(int row, Vec3 origin) const { return position(transmitters, row, origin); }
      __device__ Vec3 rx(int row, Vec3 origin) const { return position(receivers, row, origin); }
      __device__ Vec3 reference(int row, Vec3 origin) const {
        return position(references, row, origin);
      }

      __device__ double anchor_bin(double path_m, FormationGrid) const {
        return (0.5 * path_m - origin_m) / spacing;
      }

      __device__ c128 interpolate(int row, double sample) const {
        const auto bin = static_cast<int>(sample);
        const double fraction = sample - bin;
        const Complex low = profiles(row, bin), high = profiles(row, bin + 1);
        const double weight = weights.data ? weights(row, 0) : 1.0;
        const double real = (1 - fraction) * low.real() + fraction * high.real();
        const double imag = (1 - fraction) * low.imag() + fraction * high.imag();
        return {weight * real, weight * imag};
      }

      __device__ void write(int x, int y, int, c128 value) const {
        auto& pixel = image(y, x);
        if (output != CheckedOutput::Overwrite) {
          const c128 previous{pixel.real(), pixel.imag()};
          value = output == CheckedOutput::Add ? previous + value : previous - value;
        }
        pixel = {static_cast<T>(value.real()), static_cast<T>(value.imag())};
      }
    };

    template <bool Explicit, typename T>
    __global__ void direct_kernel(CheckedRows<T> rows, FormationGrid grid, ExplicitPoints points) {
      const std::int64_t pixels = static_cast<std::int64_t>(grid.nx) * grid.ny;
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < pixels;
           index += gridDim.x * blockDim.x) {
        const auto x = static_cast<int>(index % grid.nx);
        const auto y = static_cast<int>(index / grid.nx);
        Vec3 origin = grid.origin;
        Vec3 point{};
        if constexpr (Explicit) {
          // Rebase at the pixel so ECEF leg differences use local double-precision vectors.
          const double* xyz = points.data + y * points.row_stride + x * points.column_stride;
          origin = {xyz[0], xyz[points.axis_stride], xyz[2 * points.axis_stride]};
        } else {
          point = grid.point(x, y);
        }
        double real = 0, imag = 0, real_correction = 0, imag_correction = 0;
        for (int pulse = 0; pulse < grid.pulses; ++pulse) {
          const double path_m = differential_path(rows.tx(pulse, origin),
                                                  rows.rx(pulse, origin),
                                                  point,
                                                  rows.reference(pulse, origin));
          const double sample = rows.anchor_bin(path_m, grid);
          if (!has_interpolation_pair(sample, grid.bins)) continue;
          const c128 value = rows.interpolate(pulse, sample);
          const c128 phase =
              phase_value(reduced_product(grid.frequency_hz, path_m / kSpeedOfLight));
          compensated(value.real() * phase.real() - value.imag() * phase.imag(),
                      real,
                      real_correction);
          compensated(value.real() * phase.imag() + value.imag() * phase.real(),
                      imag,
                      imag_correction);
        }
        rows.write(x, y, grid.nx, {real, imag});
      }
    }

    template <typename T>
    void launch_checked_rows(cudaStream_t stream,
                             FormationGrid grid,
                             const CheckedProfiles<T>& profiles) noexcept {
      const CheckedRows<T> rows{profiles.profiles,
                                profiles.transmitters,
                                profiles.receivers,
                                profiles.references,
                                profiles.weights,
                                profiles.image,
                                profiles.spacing,
                                profiles.origin_m,
                                profiles.output};
      if (profiles.kernel == CheckedKernel::Anchored) {
        launch_anchored(stream, rows, grid);
      } else {
        constexpr int threads = 128;
        const std::int64_t pixels = static_cast<std::int64_t>(grid.nx) * grid.ny;
        const auto blocks =
            static_cast<unsigned>(std::min<std::int64_t>((pixels + threads - 1) / threads, 65535));
        if (profiles.points.data)
          direct_kernel<true><<<blocks, threads, 0, stream>>>(rows, grid, profiles.points);
        else
          direct_kernel<false><<<blocks, threads, 0, stream>>>(rows, grid, {});
      }
    }
  }  // namespace

  void launch_checked(cudaStream_t stream,
                      FormationGrid grid,
                      const CheckedProfiles<float>& profiles) noexcept {
    launch_checked_rows(stream, grid, profiles);
  }

  void launch_checked(cudaStream_t stream,
                      FormationGrid grid,
                      const CheckedProfiles<double>& profiles) noexcept {
    launch_checked_rows(stream, grid, profiles);
  }

}  // namespace curf::scene::detail::backprojection
