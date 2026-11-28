// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "radio/device_math.cuh"
namespace curf::scene::detail {
  namespace {
    // One host-built launch argument. The TX and RX parts can describe
    // different instants; write_row's flags select which part is written.
    struct Row {
      double anchor[3], tx_pos[3], rx_pos[3], tx_vel[3], rx_vel[3], tx_att[4], rx_att[4], srp[3];
      double tx_time, rx_time, carrier_hz, axis0, axis_step, code_phase_cycles;
      std::int64_t id;
      std::int32_t nominal;
      std::uint32_t tx_phase, rx_phase, waveform, beam, pattern;
      float power;
    };

    // Array offsets are sent in tiles to bound the kernel argument size. A
    // tile holds global element indices and scene-frame displacements in m.
    constexpr int kArrayTileElements = 32;

    struct ArrayOffsets {
      int first_element = 0, count = 0;
      double values[kArrayTileElements][3]{};
    };

    static_assert(sizeof(PulseBlockDevice) + sizeof(ArrayOffsets) + sizeof(int) <= 4096);

    // One thread writes one tile element of one receive window into
    // f32 rx_phase_center[element, window, xyz]. A negative window is the
    // warm-up launch and returns before touching any pointer.
    __global__ void cache_array(PulseBlockDevice device, ArrayOffsets offsets, int window) {
      if (window < 0) return;
      const int local = static_cast<int>(threadIdx.x);
      if (blockIdx.x || offsets.count < 1 || offsets.count > kArrayTileElements ||
          offsets.first_element < 0 || window >= device.rx_phase_center.shape[1] ||
          offsets.first_element > device.rx_phase_center.shape[0] - offsets.count ||
          local >= offsets.count)
        return;

      const int element = offsets.first_element + local;
      const std::int64_t row = element * device.rx_phase_center.shape[1] + window;
      for (int j = 0; j < 3; ++j)
        device_pointer<float>(device.rx_phase_center)[3 * row + j] =
            static_cast<float>(offsets.values[local][j]);
    }

    // Rows per cache_rows launch, chosen so the kernel arguments fit CUDA's
    // 32764-byte limit; the host covers a block's rows in tiles of this size.
    constexpr int kRowTileSize = 64;

    struct RowTile {
      Row rows[kRowTileSize];
      int first = 0, count = 0;
    };

    static_assert(sizeof(PulseBlockDevice) + sizeof(RowTile) + 4 * sizeof(int) <= 32764);

    // Write one source and/or receive row. Positions are scene meters relative
    // to the anchor and times are seconds from the block epoch, both as f64;
    // velocity and attitude are f32. Row zero also writes the anchor.
    __device__ void write_row(const PulseBlockDevice& device,
                              const Row& row,
                              int index,
                              bool sar,
                              bool tx,
                              bool rx) {
      if (index == 0)
        for (int j = 0; j < 3; ++j) device_pointer<double>(device.anchor)[j] = row.anchor[j];
      if (tx) {
        device_pointer<std::int64_t>(device.transmission_id)[index] = row.id;
        device_pointer<double>(device.tx_time)[index] = row.tx_time;
      }
      if (rx) device_pointer<double>(device.rcv_time)[index] = row.rx_time;

      for (int j = 0; j < 3; ++j) {
        if (tx) {
          device_pointer<double>(device.tx_pos)[3 * index + j] = row.tx_pos[j] - row.anchor[j];
          device_pointer<float>(device.tx_vel)[3 * index + j] = static_cast<float>(row.tx_vel[j]);
        }
        if (rx) {
          device_pointer<double>(device.rcv_pos)[3 * index + j] = row.rx_pos[j] - row.anchor[j];
          device_pointer<float>(device.rcv_vel)[3 * index + j] = static_cast<float>(row.rx_vel[j]);
        }
        if (sar) device_pointer<double>(device.srp)[3 * index + j] = row.srp[j] - row.anchor[j];
      }
      for (int j = 0; j < 4; ++j) {
        if (tx)
          device_pointer<float>(device.tx_att)[4 * index + j] = static_cast<float>(row.tx_att[j]);
        if (rx)
          device_pointer<float>(device.rcv_att)[4 * index + j] = static_cast<float>(row.rx_att[j]);
      }

      if (tx) {
        device_pointer<double>(device.carrier_hz)[index] = row.carrier_hz;
        device_pointer<float>(device.peak_power_w)[index] = row.power;
        device_pointer<std::uint32_t>(device.waveform_id)[index] = row.waveform;
        device_pointer<std::uint32_t>(device.beam_cmd_id)[index] = row.beam;
        device_pointer<std::uint32_t>(device.tx_pattern_id)[index] = row.pattern;
        device_pointer<std::uint32_t>(device.tx_phase_ref_id)[index] = row.tx_phase;
        if (device.code_phase_cycles.rank)
          device_pointer<double>(device.code_phase_cycles)[index] = row.code_phase_cycles;
      }
      if (rx) {
        device_pointer<std::int32_t>(device.nominal_tx)[index] = row.nominal;
        device_pointer<std::uint32_t>(device.rx_phase_ref_id)[index] = row.rx_phase;
        device_pointer<double>(device.sc0)[index] = row.axis0;
        device_pointer<double>(device.scss)[index] = row.axis_step;
      }
    }

    // One thread per row of one tile: row tile.first + threadIdx.x, which is
    // a source row below tx_count and a receive row below window_count. An
    // empty tile is the warm-up launch and returns before any pointer access.
    __global__ void cache_rows(PulseBlockDevice device,
                               const __grid_constant__ RowTile tile,
                               bool sar,
                               int tx_count,
                               int window_count) {
      const int local = static_cast<int>(threadIdx.x);
      if (blockIdx.x || local >= tile.count || local >= kRowTileSize) return;
      const int index = tile.first + local;
      write_row(device, tile.rows[local], index, sar, index < tx_count, index < window_count);
    }

  }  // namespace
}  // namespace curf::scene::detail
