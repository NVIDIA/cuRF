// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device helpers shared by the waveform, scattering and synthesis kernels.
 *
 * Geometry, received amplitude, waveform envelope and oscillator phase
 * calculations. Rotation and propagation math come from the radio
 * library so PD, FMCW and SAR use one law. Callers pass validated tensors and
 * finite values; nothing here allocates or launches.
 */
#pragma once
#include <curf/coordinates/math.hpp>
#include <curf/coordinates/phase.hpp>
#include <curf/simulation/conventions.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/radio/propagation_math.cuh>
#include <curf/simulation/radio/scalar_antenna_math.cuh>
#include <limits>

namespace curf::scene::detail {
  // ---------------------------------------------------------------------------
  // Geometry
  // ---------------------------------------------------------------------------

  template <class T>
  __device__ T* device_pointer(TensorView view) {
    return static_cast<T*>(view.data);
  }

  using DVec = Vec3;
  using DQuat = radio::scalar::Quat;
  using radio::propagation::distance;
  using radio::propagation::length_difference;
  using radio::propagation::with_aperture;
  using radio::scalar::compose;
  using radio::scalar::rotate;

  // Row `row` of a dense f64[N,3] tensor.
  __device__ inline DVec vector(const TensorView& tensor, std::size_t row) {
    const double* values = device_pointer<double>(tensor) + 3 * row;
    return {values[0], values[1], values[2]};
  }

  // A receive position of window `window` moved back to transmission `tx`'s
  // transmit instant by the window's cached receive velocity: the intra-pulse
  // velocity model starts every position at the transmit instant.
  __device__ inline DVec receiver_at_transmit(const PulseBlockDevice& device,
                                              DVec receiver,
                                              std::size_t tx,
                                              std::size_t window) {
    const double elapsed_s = device_pointer<double>(device.rcv_time)[window] -
                             device_pointer<double>(device.tx_time)[tx];
    if (elapsed_s == 0) return receiver;
    const float* velocity = device_pointer<float>(device.rcv_vel) + 3 * window;
    return {receiver.x - static_cast<double>(velocity[0]) * elapsed_s,
            receiver.y - static_cast<double>(velocity[1]) * elapsed_s,
            receiver.z - static_cast<double>(velocity[2]) * elapsed_s};
  }

  // ---------------------------------------------------------------------------
  // Received amplitude
  // ---------------------------------------------------------------------------

  // Radar-equation voltage scale synthesis applies to a projected carrier:
  // sqrt(Pt / L_tx) / (4 pi R_t R_r). The antenna fields, receive aperture,
  // propagation loss, RCS and target coefficient are already in the carrier
  // amplitude; spreading is skipped when the carrier has it applied.
  __device__ inline double receive_scale(std::uint32_t applied,
                                         double peak_power_w,
                                         double tx_range_m,
                                         double rx_range_m,
                                         double tx_loss) {
    double scale = sqrt(peak_power_w / tx_loss);
    if (!(applied & kAppliedSpreading)) scale /= 4 * kPi * tx_range_m * rx_range_m;
    return scale;
  }

  // ---------------------------------------------------------------------------
  // Waveform envelope
  // ---------------------------------------------------------------------------

  // One stepped-FM tone exp(i 2 pi f t) at time t since its step began. The
  // angle is formed as (2 pi f) t to match the reference implementation.
  __device__ inline c128 stepped_fm_value(double frequency_hz, double local_time_s) {
    const double angle = ((2 * kPi) * frequency_hz) * local_time_s;
    double sine = 0, cosine = 0;
    sincos(angle, &sine, &cosine);
    return {cosine, sine};
  }

  // Stepped-FM sample by integer index on its authoring grid: step
  // index / samples_per_step, local sample index % samples_per_step. Integer
  // arithmetic keeps a sample exactly at a step boundary in the right step.
  // Zero outside the pulse.
  __device__ inline c128 stepped_fm_sample(const WaveformForm::SteppedFm& stepped,
                                           std::int64_t sample_index) {
    if (sample_index < 0 || sample_index >= stepped.total_samples) return {0, 0};
    const std::int64_t step = sample_index / stepped.samples_per_step;
    const std::int64_t local_index = sample_index % stepped.samples_per_step;
    return stepped_fm_value(stepped.frequencies_hz[step],
                            static_cast<double>(local_index) / stepped.sample_rate_hz);
  }

  // Index of the interval [edges[i], edges[i+1]) containing t, for t inside
  // [edges[0], edges[count]). An exact edge belongs to the following interval.
  template <class Index>
  __device__ inline Index interval_index(const double* edges, Index count, double t) {
    Index left = 0, right = count;
    while (left + 1 < right) {
      const Index middle = left + (right - left) / 2;
      if (t < edges[middle])
        right = middle;
      else
        left = middle;
    }
    return left;
  }

  // Cubic (Catmull-Rom) interpolation of a sampled table at time t. With
  // x = (t - origin_s) * rate_hz = m + u, 0 <= u < 1, the value is
  //   w0 s[m-1] + w1 s[m] + w2 s[m+1] + w3 s[m+2],
  //   w0 = u (-1/2 + u (1 - u/2)),   w1 = 1 + u^2 (-5/2 + 3u/2),
  //   w2 = u (1/2 + u (2 - 3u/2)),   w3 = u^2 (-1/2 + u/2).
  // It passes through every sample and reproduces quadratics exactly; for a
  // smooth pulse the leading error is h^3 s'''(t) u (1-u) (1-2u) / 6 with
  // h = 1 / rate_hz. Support: samples outside [0, count) are zero, so a
  // stencil that reaches past either end of the table tapers toward zero;
  // envelope() gates t to the form's support first.
  __device__ inline c128 sampled_value(const WaveformForm::Sampled& table, double t) {
    const double position = (t - table.origin_s) * table.rate_hz;
    if (!(position > -2) || !(position < static_cast<double>(table.count) + 1)) return {0, 0};
    const double left = floor(position);
    const double u = position - left;
    const double weights[4] = {u * (-0.5 + u * (1 - 0.5 * u)),
                               1 + u * u * (-2.5 + 1.5 * u),
                               u * (0.5 + u * (2 - 1.5 * u)),
                               u * u * (-0.5 + 0.5 * u)};
    const std::int64_t first = static_cast<std::int64_t>(left) - 1;
    c128 sum{0, 0};
    for (int k = 0; k < 4; ++k) {
      const std::int64_t index = first + k;
      if (index < 0 || index >= table.count) continue;
      const c64 sample = table.samples[index];
      sum += weights[k] * c128(sample.real(), sample.imag());
    }
    return sum;
  }

  // Baseband pulse value at transmit-local time t (seconds). The support is
  // half open, except the Gaussian's symmetric cutoff. Ideal FD is 1. Every
  // family but `sampled` is evaluated exactly.
  __device__ inline c128 envelope(const WaveformForm& form, double t) {
    if (form.family == WaveformFamily::ideal_fd) return {1, 0};
    if (form.family == WaveformFamily::gaussian) {
      if (fabs(t) > form.support_end_s) return {0, 0};
      const double x = t / form.gaussian.sigma_s;
      return {exp(-0.5 * x * x), 0};
    }
    if (t < form.sample_origin_s || t >= form.support_end_s) return {0, 0};
    if (form.family == WaveformFamily::rectangular) return {1, 0};
    if (form.family == WaveformFamily::phase_code) {
      const WaveformForm::PhaseCode& code = form.phase_code;
      return code.chips[interval_index(code.edges_s, code.count, t)];
    }
    if (form.family == WaveformFamily::stepped_fm) {
      // The phase restarts at each step edge.
      const WaveformForm::SteppedFm& stepped = form.stepped_fm;
      const std::int64_t step = interval_index(stepped.edges_s, stepped.step_count, t);
      return stepped_fm_value(stepped.frequencies_hz[step], t - stepped.edges_s[step]);
    }
    if (form.family == WaveformFamily::sampled) return sampled_value(form.sampled, t);
    // LFM: 0.5 slope t^2 - 0.5 B t cycles.
    return phase_value(0.5 * form.lfm.slope_hz_per_s * t * t - 0.5 * form.lfm.bandwidth_hz * t);
  }

  // Envelope of an echo: receive time `sample_time_s` (relative to the
  // transmission) minus propagation delay `delay_s`. With `hold`, the receive
  // time is rounded to the nearest sample (ties to even) and the delay down to
  // a whole sample, like an integer-sample delay line. A stepped-FM pulse
  // received on its own authoring grid is then indexed by integer sample using
  // its authored rate, since 1 / axis_step can differ from it by one ULP.
  __device__ inline c128 delayed_envelope(const WaveformForm& form,
                                          bool hold,
                                          double sample_time_s,
                                          double delay_s,
                                          double axis_step) {
    if (hold && form.family == WaveformFamily::stepped_fm &&
        axis_step == 1 / form.stepped_fm.sample_rate_hz) {
      const double sample_rate_hz = form.stepped_fm.sample_rate_hz;
      const double index =
          nearbyint(sample_time_s * sample_rate_hz) - floor(delay_s * sample_rate_hz);
      return index >= 0 && index < 0x1p63
                 ? stepped_fm_sample(form.stepped_fm, static_cast<std::int64_t>(index))
                 : c128{0, 0};
    }

    double time_s = sample_time_s - delay_s;
    if (hold) {
      const double sample_rate_hz = 1 / axis_step;
      time_s = (nearbyint(sample_time_s * sample_rate_hz) - floor(delay_s * sample_rate_hz)) /
               sample_rate_hz;
    }
    return envelope(form, time_s);
  }

  // ---------------------------------------------------------------------------
  // Launch helpers
  // ---------------------------------------------------------------------------

  // Model kernels run on the caller's explicit stream on logical device zero.
  inline Status gpu_context(const ExecCtx& ctx) noexcept {
    return ctx.stream && ctx.device == 0
               ? success()
               : invalid("point CUDA call requires an explicit stream on device zero");
  }

  // Number of 128-thread blocks covering `elements`, within the int32 grid limit.
  inline Status sample_grid(std::size_t elements, unsigned& blocks) noexcept {
    const std::size_t count = elements / 128 + (elements % 128 != 0);
    if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return unsupported("sample tensor exceeds the CUDA launch grid representation");
    blocks = static_cast<unsigned>(count);
    return success();
  }

  // ---------------------------------------------------------------------------
  // Oscillator phase
  // ---------------------------------------------------------------------------

}  // namespace curf::scene::detail
