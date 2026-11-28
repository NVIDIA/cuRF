// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/core/rng.hpp>
#include <curf/simulation/radio/receive_control.hpp>
#include <curf/simulation/radio/receiver_effect.hpp>

#include "radio/device_math.cuh"

namespace curf::scene::detail {
  namespace {
    // Per-window values passed to a kernel by value.
    struct WindowIds {
      std::int64_t ids[radio::kMaximumEffectWindows]{};
    };
    struct WindowPhasors {
      c64 phasors[radio::kMaximumEffectWindows]{};
    };

    // Sample geometry of one call: samples per window, windows and channels.
    struct Grid {
      std::size_t samples = 0, windows = 0, channels = 0;
      __host__ __device__ std::size_t count() const noexcept {
        return samples * windows * channels;
      }
    };

    __device__ inline bool sample_index(const Grid& grid, std::size_t& i) noexcept {
      i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      return grid.samples && i < grid.count();
    }

    // A closed gate zeroes the incident sample.
    __global__ void gate_kernel(const c64* input,
                                c64* output,
                                Grid grid,
                                double axis0,
                                double axis_step,
                                radio::ReceiveControlValues controls) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      const double time_s = radio::receive_sample_time(axis0, axis_step, i % grid.samples);
      output[i] = radio::receive_gate_open(controls, time_s) ? input[i] : c64{0, 0};
    }

    // Loss on the incident sample, then noise. Noise enters after the loss, so
    // the loss does not attenuate it: its variance is the receiver's k T F B
    // at this after-loss plane, and the SNR falls by L once.
    __global__ void thermal_kernel(const c64* input,
                                   c64* output,
                                   Grid grid,
                                   const __grid_constant__ WindowIds rows,
                                   float loss_scale,
                                   float noise_scale,
                                   RngKey key) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      const std::size_t row = (i / grid.samples) % grid.windows, sample = i % grid.samples;
      const std::uint32_t channel = static_cast<std::uint32_t>(i / (grid.samples * grid.windows));
      float re = input[i].real(), im = input[i].imag();
      if (loss_scale != 1) {
        re *= loss_scale;
        im *= loss_scale;
      }
      if (noise_scale != 0) {
        float noise_i = 0, noise_q = 0;
        rng::normal_pair(key, {rows.ids[row], channel, 2 * sample}, noise_i, noise_q);
        re += noise_scale * noise_i;
        im += noise_scale * noise_q;
      }
      output[i] = {re, im};
    }

    __global__ void phase_kernel(const c64* input,
                                 c64* output,
                                 Grid grid,
                                 const __grid_constant__ WindowPhasors rows) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      const c64 phase = rows.phasors[(i / grid.samples) % grid.windows];
      float re = input[i].real(), im = input[i].imag();
      if (phase.real() != 1 || phase.imag() != 0) {
        const float previous_re = re;
        re = previous_re * phase.real() - im * phase.imag();
        im = previous_re * phase.imag() + im * phase.real();
      }
      output[i] = {re, im};
    }

    __global__ void gain_kernel(const c64* input, c64* output, Grid grid, float gain) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      float re = input[i].real(), im = input[i].imag();
      if (gain != 1) {
        re *= gain;
        im *= gain;
      }
      output[i] = {re, im};
    }

    // Lower-triangular IQ map: Q's leakage term uses I before scaling.
    __global__ void iq_kernel(const c64* input,
                              c64* output,
                              Grid grid,
                              float m00,
                              float m10,
                              float m11) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      float re = input[i].real(), im = input[i].imag();
      const float original_i = re;
      if (m00 != 1) re *= m00;
      if (m10 != 0)
        im = m11 * im + m10 * original_i;
      else if (m11 != 1)
        im *= m11;
      output[i] = {re, im};
    }

    __global__ void dc_kernel(const c64* input, c64* output, Grid grid, float dc_i, float dc_q) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      float re = input[i].real(), im = input[i].imag();
      if (dc_i != 0) re += dc_i;
      if (dc_q != 0) im += dc_q;
      output[i] = {re, im};
    }

    __global__ void correction_kernel(const c64* input,
                                      c64* output,
                                      Grid grid,
                                      float c_re,
                                      float c_im) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      float re = input[i].real(), im = input[i].imag();
      if (c_im != 0) {
        const float previous_re = re;
        re = c_re * previous_re - c_im * im;
        im = c_re * im + c_im * previous_re;
      } else if (c_re != 1) {
        re *= c_re;
        im *= c_re;
      }
      output[i] = {re, im};
    }

    // A hard blank zeroes the final sample: signal, noise and DC.
    __global__ void blank_kernel(const c64* input,
                                 c64* output,
                                 Grid grid,
                                 double axis0,
                                 double axis_step,
                                 radio::ReceiveControlValues controls) {
      std::size_t i = 0;
      if (!sample_index(grid, i)) return;
      const double time_s = radio::receive_sample_time(axis0, axis_step, i % grid.samples);
      output[i] = radio::receive_hard_blanked(controls, time_s) ? c64{0, 0} : input[i];
    }

    Grid grid(const SignalBlock& signal) noexcept {
      return {static_cast<std::size_t>(signal.header.n_samp),
              static_cast<std::size_t>(signal.header.n_win),
              static_cast<std::size_t>(signal.header.n_ch)};
    }

    // Blocks for a launch over the call's samples; zero for an empty signal.
    Status blocks_for(const SignalBlock& signal, unsigned& blocks) noexcept {
      blocks = 0;
      const std::size_t count = grid(signal).count();
      return count ? sample_grid(count, blocks) : success();
    }

    // Sample times of a gated or blanked call must stay finite.
    Status sample_times(const SignalBlock& signal) noexcept {
      const SignalBlockHeader& header = signal.header;
      return header.n_samp >= 1 && std::isfinite(radio::receive_sample_time(
                                       header.axis0,
                                       header.axis_step,
                                       static_cast<std::uint64_t>(header.n_samp - 1)))
                 ? success()
                 : invalid("receiver control sample time overflows");
    }

    const c64* input_data(const SignalBlock& signal) noexcept {
      return static_cast<const c64*>(signal.data.data);
    }
    c64* output_data(const SignalBlock& signal) noexcept {
      return static_cast<c64*>(signal.data.data);
    }
  }  // namespace
}  // namespace curf::scene::detail
