// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <curf/coordinates/relationships.hpp>

#include "prepared.hpp"

namespace curf::scene::detail::backprojection {
  __device__ inline double differential_path(DVec tx, DVec rx, DVec point, DVec reference) {
    using radio::propagation::length_difference;
    return length_difference(tx, point, reference) + length_difference(rx, point, reference);
  }

  __device__ inline bool has_interpolation_pair(double sample, int bins) {
    return sample >= 0 && sample < bins - 1;
  }

  // Range change |anchor + delta - sensor| - |anchor - sensor| to third order
  // in delta, from the unit vector u and 1/R of the anchor leg:
  // a + q/(2R) - a q/(2R^2), a = u.delta, q = |delta|^2 - a^2. For
  // |delta| <= R/4 the remainder is bounded by |delta|^4/R^3.
  __device__ inline double leg_change(DVec unit, double inverse_range, DVec delta, double delta2) {
    const double along = unit.x * delta.x + unit.y * delta.y + unit.z * delta.z;
    const double across = delta2 - along * along;
    const double half = 0.5 * across * inverse_range;
    return along + half - along * half * inverse_range;
  }

  template <typename Rows>
  __global__ void __launch_bounds__(kBlockPixels)
      backproject_anchored_kernel(Rows rows, FormationGrid grid) {
    __shared__ double anchor_cycles[kBlockPixels], anchor_sample[kBlockPixels];
    __shared__ double tx_unit[3][kBlockPixels], rx_unit[3][kBlockPixels];
    __shared__ double tx_inverse[kBlockPixels], rx_inverse[kBlockPixels];

    const int thread = threadIdx.y * kBlockSide + threadIdx.x;
    const int ix = blockIdx.x * kBlockSide + threadIdx.x;
    const int iy = blockIdx.y * kBlockSide + threadIdx.y;
    const bool in_image = ix < grid.nx && iy < grid.ny;
    const int anchor_x =
        min(static_cast<int>(blockIdx.x) * kBlockSide + kBlockSide / 2, grid.nx - 1);
    const int anchor_y =
        min(static_cast<int>(blockIdx.y) * kBlockSide + kBlockSide / 2, grid.ny - 1);
    const DVec anchor = grid.point(anchor_x, anchor_y);
    const DVec delta = grid.point(ix - anchor_x, iy - anchor_y);
    const double delta2 = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
    const double cycles_per_meter = grid.frequency_hz / kSpeedOfLight;
    const double samples_per_meter = grid.samples_per_second / kSpeedOfLight;

    double sum_real = 0, sum_imag = 0;
    for (int chunk = 0; chunk < grid.pulses;) {
      const int chunk_size = min(grid.pulses - chunk, kBlockPixels);
      // Each thread forms one pulse's anchor terms.
      if (thread < chunk_size) {
        const int row = chunk + thread;
        const DVec transmitter = rows.tx(row, grid.origin), receiver = rows.rx(row, grid.origin),
                   reference = rows.reference(row, grid.origin);
        const double path_m = differential_path(transmitter, receiver, anchor, reference);
        anchor_cycles[thread] = reduced_product(grid.frequency_hz, path_m / kSpeedOfLight);
        anchor_sample[thread] = rows.anchor_bin(path_m, grid);
        const DVec to_tx{anchor.x - transmitter.x,
                         anchor.y - transmitter.y,
                         anchor.z - transmitter.z};
        const DVec to_rx{anchor.x - receiver.x, anchor.y - receiver.y, anchor.z - receiver.z};
        const double tx_range = sqrt(to_tx.x * to_tx.x + to_tx.y * to_tx.y + to_tx.z * to_tx.z);
        const double rx_range = sqrt(to_rx.x * to_rx.x + to_rx.y * to_rx.y + to_rx.z * to_rx.z);
        tx_inverse[thread] = 1 / tx_range;
        rx_inverse[thread] = 1 / rx_range;
        tx_unit[0][thread] = to_tx.x / tx_range;
        tx_unit[1][thread] = to_tx.y / tx_range;
        tx_unit[2][thread] = to_tx.z / tx_range;
        rx_unit[0][thread] = to_rx.x / rx_range;
        rx_unit[1][thread] = to_rx.y / rx_range;
        rx_unit[2][thread] = to_rx.z / rx_range;
      }
      __syncthreads();

      if (in_image)
        for (int j = 0; j < chunk_size; ++j) {
          const double change_m = leg_change({tx_unit[0][j], tx_unit[1][j], tx_unit[2][j]},
                                             tx_inverse[j],
                                             delta,
                                             delta2) +
                                  leg_change({rx_unit[0][j], rx_unit[1][j], rx_unit[2][j]},
                                             rx_inverse[j],
                                             delta,
                                             delta2);
          const double sample = anchor_sample[j] + change_m * samples_per_meter;
          if (!has_interpolation_pair(sample, grid.bins)) continue;
          const c128 value = rows.interpolate(chunk + j, sample);
          const c128 phase = phase_value(anchor_cycles[j] + change_m * cycles_per_meter);
          sum_real += value.real() * phase.real() - value.imag() * phase.imag();
          sum_imag += value.real() * phase.imag() + value.imag() * phase.real();
        }
      __syncthreads();
      chunk += chunk_size;
    }

    if (in_image) rows.write(ix, iy, grid.nx, {sum_real, sum_imag});
  }

  inline dim3 anchored_blocks(int columns, int rows) {
    return dim3((columns - 1) / kBlockSide + 1, (rows - 1) / kBlockSide + 1);
  }

  template <typename Rows>
  void launch_anchored(cudaStream_t stream, Rows rows, FormationGrid grid) {
    backproject_anchored_kernel<<<anchored_blocks(grid.nx, grid.ny),
                                  dim3(kBlockSide, kBlockSide),
                                  0,
                                  stream>>>(rows, grid);
  }
}  // namespace curf::scene::detail::backprojection
