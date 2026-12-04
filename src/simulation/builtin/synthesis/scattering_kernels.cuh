// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cfloat>
#include <curf/simulation/scene/forward_scatter.hpp>

#include "radio/device_math.cuh"
#include "synthesis/kernel_parameters.hpp"
#include "synthesis/rcs_geometry.hpp"
#include "synthesis/receiver_sphere.hpp"
#include "synthesis/synthesis_pulse.hpp"

namespace curf::scene::detail {
  namespace {
    // Bounded launch value: scene position m, velocity m/s, realized RCS m^2
    // and dimensionless complex field coefficient. No owning pointers.
    struct DevicePoint {
      double position[3], velocity[3], rcs_m2, coefficient_re, coefficient_im;
      std::int64_t id;
    };

    // Targets per truth launch, chosen so the kernel arguments fit CUDA's
    // 32764-byte limit. Host loops cover every target in tiles of this size.
    constexpr std::size_t kPointTileSize = 64;

    struct DevicePoints {
      DevicePoint values[kPointTileSize];
      std::size_t begin = 0, size = 0;
    };

    // Kernel argument size with CUDA alignment, for the static checks below.
    template <class... Args>
    constexpr std::size_t launch_argument_bytes() noexcept {
      std::size_t bytes = 0;
      ((bytes = (bytes + alignof(Args) - 1) / alignof(Args) * alignof(Args) + sizeof(Args)), ...);
      return bytes;
    }
    static_assert(sizeof(DevicePoint) <= 96);
    static_assert(sizeof(DevicePoints) <= 6144 + 2 * sizeof(std::size_t));
    static_assert(launch_argument_bytes<SynthesisPulse,
                                        CarrierBatch,
                                        TruthRecord,
                                        DevicePoints,
                                        int,
                                        int,
                                        DVec,
                                        DVec,
                                        DVec,
                                        DVec,
                                        double,
                                        double,
                                        double>() <= 32764);

    // Launch rows for one tile of host targets and their realized RCS;
    // `begin` is the tile's first point within its sub-batch.
    void device_points(std::span<const PointTarget> targets,
                       std::span<const double> rcs_sqm,
                       std::size_t begin,
                       DevicePoints& out) noexcept {
      out = {};
      out.begin = begin;
      out.size = targets.size();
      for (std::size_t i = 0; i < targets.size(); ++i) {
        const PointTarget& target = targets[i];
        DevicePoint& row = out.values[i];
        std::copy(target.state.position_m.begin(), target.state.position_m.end(), row.position);
        std::copy(target.state.velocity_m_per_s.begin(),
                  target.state.velocity_m_per_s.end(),
                  row.velocity);
        row.rcs_m2 = rcs_sqm[i];
        row.coefficient_re = target.state.coefficient[0];
        row.coefficient_im = target.state.coefficient[1];
        row.id = static_cast<std::int64_t>(target.target_id);
      }
    }

    // One block per point tile and nominal receive window, one thread per
    // point; output row = window * points + point. Range = (Rt + Rr) / 2 m and
    // Doppler = -fc/c * d(Rt + Rr)/dt Hz (negative received-phase convention),
    // with the leg ranges Rt and Rr and the bistatic angle between the
    // target-to-TX and target-to-RX directions, atan2(|a x b|, a . b), which is
    // exactly 0 when the legs coincide. Look angles are scene-frame radians
    // along RX to target. rcs_sqm is the realized RCS of the source echo (the
    // host sample of the bound RCS model). Signal power is
    // the single-target received peak power in W at the receiver input,
    // before any receiver effect or processing gain, from the projected
    // carrier (antennas and propagation applied). The warm-up launch (no
    // points) returns before touching memory.
    __global__ void truth_kernel(SynthesisPulse pulse,
                                 CarrierBatch batch,
                                 TruthRecord truth,
                                 const __grid_constant__ DevicePoints points,
                                 int tx,
                                 int window,
                                 DVec transmitter,
                                 DVec receiver,
                                 DVec tx_velocity,
                                 DVec rx_velocity,
                                 double carrier_hz,
                                 double power,
                                 double tx_loss) {
      if (threadIdx.x >= points.size) return;
      const std::size_t point = points.begin + threadIdx.x;
      const std::size_t row = static_cast<std::size_t>(window) * batch.header.n_carriers + point;
      const std::size_t source_row = static_cast<std::size_t>(tx) * batch.header.n_carriers + point;

      // Two-leg geometry: TX-to-target and RX-to-target vectors and ranges.
      const DevicePoint& target = points.values[threadIdx.x];
      const DVec position{target.position[0], target.position[1], target.position[2]};
      const DVec tx_leg = subtract(position, transmitter), rx_leg = subtract(position, receiver);
      const double tx_range = sqrt(dot(tx_leg, tx_leg)), rx_range = sqrt(dot(rx_leg, rx_leg));
      const DVec tx_relative_velocity{target.velocity[0] - tx_velocity.x,
                                      target.velocity[1] - tx_velocity.y,
                                      target.velocity[2] - tx_velocity.z},
          rx_relative_velocity{target.velocity[0] - rx_velocity.x,
                               target.velocity[1] - rx_velocity.y,
                               target.velocity[2] - rx_velocity.z};
      device_pointer<std::int64_t>(truth.point_targets.instance_id)[row] = target.id;
      device_pointer<std::int64_t>(truth.point_targets.window_index)[row] =
          pulse.header.window_begin + window;
      device_pointer<double>(truth.point_targets.range_m)[row] = (tx_range + rx_range) / 2;
      device_pointer<double>(truth.point_targets.doppler_hz)[row] =
          -carrier_hz / kSpeedOfLight *
          (dot(tx_leg, tx_relative_velocity) / tx_range +
           dot(rx_leg, rx_relative_velocity) / rx_range);
      device_pointer<double>(truth.point_targets.azimuth_rad)[row] = atan2(rx_leg.y, rx_leg.x);
      device_pointer<double>(truth.point_targets.elevation_rad)[row] =
          atan2(rx_leg.z, hypot(rx_leg.x, rx_leg.y));
      device_pointer<double>(truth.point_targets.tx_range_m)[row] = tx_range;
      device_pointer<double>(truth.point_targets.rx_range_m)[row] = rx_range;
      const double tx_axes[3] = {tx_leg.x, tx_leg.y, tx_leg.z},
                   rx_axes[3] = {rx_leg.x, rx_leg.y, rx_leg.z};
      device_pointer<double>(truth.point_targets.bistatic_angle_rad)[row] =
          scene::bistatic_angle(tx_axes, rx_axes);
      device_pointer<double>(truth.point_targets.rcs_sqm)[row] = target.rcs_m2;

      // Received voltage scale for this source's projected coefficient.
      const c64 coefficient = device_pointer<c64>(batch.arrays.amplitude)[source_row];
      const double scale = receive_scale(batch.header.applied, power, tx_range, rx_range, tx_loss);
      const double amplitude =
          hypot(static_cast<double>(coefficient.real()), static_cast<double>(coefficient.imag())) *
          scale;
      device_pointer<double>(truth.point_targets.signal_power_w)[row] = amplitude * amplitude;
    }

    // Keep the truth kernel out of the window that does not load on Ampere.
    static_assert(LoadableKernel<decltype(truth_kernel)>::value);
  }  // namespace
  namespace {
    // Fault bits of point_carriers_kernel, reported by Points::device_fault in
    // this priority order.
    constexpr unsigned kNonfinite = 1u, kUnrepresentable = 2u, kLeg = 4u, kRcs = 8u;

    // The mapped fault record. `bits` collects every fault; the first faulting
    // thread to claim the record also writes its target ID, its TX time (s
    // after the run's first block epoch) and its own bits, then sets
    // `recorded` after a system fence, so the host reads them only once whole.
    struct PointFaultRecord {
      unsigned bits, claimed, recorded, own_bits;
      unsigned long long target_id;
      double time_s;
    };

    // One chunk of TX rows: states f64 [rows, count, 6] and RCS f64 [rows,
    // count] from the scene and RCS models, the targets' coefficients f64
    // [count, 2] and the block's TX positions f64 [tx, 3], all on the device.
    struct CarrierChunk {
      const double *state, *rcs_sqm, *coefficient, *tx_position, *tx_time_s;
      const unsigned long long* target_id;
      std::size_t first_row, rows, count;
      double anchor[3];
      double sphere_center[3], sphere_radius, sphere_extent;
      int windows, channels;
      PointFaultRecord* fault;
    };

    // Receive element `channel` of `window` relative to the block anchor, as
    // the synthesis forms it from the device caches.
    __device__ DVec chunk_receiver(const PulseBlockDevice& device, int window, int channel) {
      DVec receiver = vector(device.rcv_pos, window);
      if (device.rx_phase_center.rank) {
        const float* offset = device_pointer<float>(device.rx_phase_center) +
                              3 * (static_cast<std::size_t>(channel) *
                                       static_cast<std::size_t>(device.rx_phase_center.shape[1]) +
                                   static_cast<std::size_t>(window));
        receiver = {receiver.x + offset[0], receiver.y + offset[1], receiver.z + offset[2]};
      }
      return receiver;
    }

    // One thread per (row, target) of the chunk. The checks are the host
    // reference's: finite state, f32-representable anchor-relative position
    // and velocity, positive finite TX leg and, for a target not clear of the
    // receivers' bounding sphere, a positive finite leg to every receive
    // element; and a finite realized RCS. A failure sets its bit in the mapped
    // fault word; nothing is read back. The carrier is written either way.
    __global__ void point_carriers_kernel(const __grid_constant__ PulseBlockDevice device,
                                          CarrierArrays arrays,
                                          const __grid_constant__ CarrierChunk chunk) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= chunk.rows * chunk.count) return;
      const std::size_t row = chunk.first_row + index / chunk.count;
      const std::size_t out = row * chunk.count + index % chunk.count;
      const double* state = chunk.state + 6 * index;
      const double* tx = chunk.tx_position + 3 * row;
      const double* coefficient = chunk.coefficient + 2 * (index % chunk.count);
      unsigned fault = 0;
      double relative[3], tx_squared = 0;
      std::array<double, 3> position{};
      for (int j = 0; j < 3; ++j) {
        position[j] = state[j];
        if (!isfinite(state[j]) || !isfinite(state[3 + j])) fault |= kNonfinite;
        relative[j] = state[j] - chunk.anchor[j];
        if (!isfinite(relative[j]) || fabs(relative[j]) > FLT_MAX || fabs(state[3 + j]) > FLT_MAX)
          fault |= kUnrepresentable;
        const double delta = state[j] - tx[j];
        tx_squared += delta * delta;
      }
      if (!isfinite(tx_squared) || tx_squared <= 0) fault |= kLeg;
      ReceiverSphere sphere{};
      for (int j = 0; j < 3; ++j) sphere.center[j] = chunk.sphere_center[j];
      sphere.radius = chunk.sphere_radius;
      sphere.extent = chunk.sphere_extent;
      if (!(fault & kNonfinite) && !clear_of_receivers(position, sphere))
        for (int window = 0; window < chunk.windows; ++window)
          for (int channel = 0; channel < chunk.channels; ++channel) {
            const DVec receiver = chunk_receiver(device, window, channel);
            const double dx = relative[0] - receiver.x, dy = relative[1] - receiver.y,
                         dz = relative[2] - receiver.z;
            const double squared = dx * dx + dy * dy + dz * dz;
            if (!isfinite(squared) || squared <= 0) fault |= kLeg;
          }
      const double rcs_sqm = chunk.rcs_sqm[index];
      if (!isfinite(rcs_sqm)) fault |= kRcs;
      if (fault) {
        atomicOr(&chunk.fault->bits, fault);
        if (atomicCAS(&chunk.fault->claimed, 0u, 1u) == 0u) {
          chunk.fault->target_id = chunk.target_id[index % chunk.count];
          chunk.fault->time_s = chunk.tx_time_s[row];
          chunk.fault->own_bits = fault;
          __threadfence_system();
          atomicExch(&chunk.fault->recorded, 1u);
        }
      }

      for (int j = 0; j < 3; ++j) {
        // Store the f64 position directly, with no f32 rounding.
        device_pointer<double>(arrays.entry_pos)[3 * out + j] = relative[j];
        device_pointer<float>(arrays.velocity)[3 * out + j] = static_cast<float>(state[3 + j]);
      }
      // Scalar scattering field = coefficient * sqrt(realized RCS).
      const double amplitude = sqrt(rcs_sqm);
      device_pointer<c64>(arrays.amplitude)[out] = {static_cast<float>(coefficient[0] * amplitude),
                                                    static_cast<float>(coefficient[1] * amplitude)};
    }
  }  // namespace
}  // namespace curf::scene::detail
