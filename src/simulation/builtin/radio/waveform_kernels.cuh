// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulation/radio/fmcw_phase.cuh>

#include "radio/device_math.cuh"
#include "radio/waveform_spectrum.cuh"

namespace curf::scene::detail {
  namespace {
    // Baseband samples at sample_origin_s + i / sample_rate_hz.
    __global__ void sample_kernel(const __grid_constant__ WaveformForm form,
                                  double sample_rate_hz,
                                  c64* out,
                                  std::size_t count) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;

      c128 value{};
      if (form.family == WaveformFamily::stepped_fm &&
          sample_rate_hz == form.stepped_fm.sample_rate_hz) {
        // At its authoring rate, index steps by integer sample so every phase
        // reset lands exactly on the authored grid.
        value = stepped_fm_sample(form.stepped_fm, static_cast<std::int64_t>(i));
      } else {
        value = envelope(form, form.sample_origin_s + static_cast<double>(i) / sample_rate_hz);
      }

      if (form.family == WaveformFamily::phase_code) {
        // Snap a sample within a few ULPs of a chip boundary onto it; computing
        // i / rate and j * chip duration separately can otherwise place an
        // exact boundary sample in the previous chip.
        const WaveformForm::PhaseCode& code = form.phase_code;
        double chip = static_cast<double>(i) / (sample_rate_hz * code.chip_duration_s);
        const double nearest = nearbyint(chip);
        if (fabs(chip - nearest) <= 8 * DBL_EPSILON * fmax(1.0, fabs(chip))) chip = nearest;
        value = chip >= 0 && chip < code.count ? code.chips[static_cast<int>(chip)] : c128{0, 0};
      }
      out[i] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }

    // Fourier transform of the pulse at arbitrary baseband frequencies (Hz).
    __global__ void spectrum_kernel(const __grid_constant__ WaveformForm form,
                                    const double* frequencies,
                                    c64* out,
                                    std::size_t count) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const double frequency_hz = frequencies[i];
      const c128 value = continuous_spectrum(form, frequency_hz, 1);
      out[i] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }

    // W(rf0 + i df - carrier) / scale_s on a uniform RF grid.
    __global__ void uniform_spectrum_kernel(const __grid_constant__ WaveformForm form,
                                            double rf0_hz,
                                            double df_hz,
                                            double carrier_hz,
                                            double scale_s,
                                            std::int64_t panels,
                                            c64* out,
                                            std::size_t count) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const double baseband_hz = (rf0_hz + static_cast<double>(i) * df_hz) - carrier_hz;
      const c128 value = continuous_spectrum(form, baseband_hz, panels) / scale_s;
      out[i] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }

    // Baseband frequencies rf0 + i df - carrier of a uniform RF grid, as f64.
    __global__ void grid_frequency_kernel(double rf0_hz,
                                          double df_hz,
                                          double carrier_hz,
                                          double* out,
                                          std::size_t count) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      out[i] = (rf0_hz + static_cast<double>(i) * df_hz) - carrier_hz;
    }

    // Divide a spectrum by scale_s in place.
    __global__ void scale_kernel(double scale_s, c64* values, std::size_t count) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const c64 value = values[i];
      values[i] = {static_cast<float>(static_cast<double>(value.real()) / scale_s),
                   static_cast<float>(static_cast<double>(value.imag()) / scale_s)};
    }

    // FMCW local modulation phase in cycles at each ramp-local time.
    __global__ void fmcw_phase_kernel(WaveformForm::Fmcw law,
                                      const double* times,
                                      double* cycles,
                                      std::size_t count) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      cycles[i] = radio::fmcw_modulation_phase_fraction(law, times[i]);
    }
  }  // namespace
}  // namespace curf::scene::detail
