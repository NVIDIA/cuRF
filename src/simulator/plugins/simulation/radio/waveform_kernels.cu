// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA evaluation of waveform samples and spectra.
 *
 * The pulsed Waveform model's samples() and spectrum(), the FMCW waveform's
 * phase(), and the RF-grid spectrum of any WaveformForm that FD synthesis and
 * the FD SAR reference use.
 *
 * Each kernel uses one thread per output element and returns early past the
 * end, so the zero-count warm-up launches read nothing. All launches go on the
 * caller's stream; callers keep inputs, outputs and the model's prepared
 * uploads alive until that stream completes.
 */
#include <cfloat>
#include <curf/simulation/radio/fmcw_phase.cuh>

#include "common/models.hpp"
#include "radio/device_math.cuh"
#include "radio/waveform_kernels.cuh"
#include "radio/waveform_spectrum.cuh"

namespace curf::scene::detail {

  // Launch every kernel once with zero elements so the first real block does
  // not pay for module loading. The caller synchronizes the stream.
  Status warm_waveform_kernels(cudaStream_t stream) noexcept {
    sample_kernel<<<1, 1, 0, stream>>>(WaveformForm{}, 1, nullptr, 0);
    Status status = launch_status();
    if (!is_ok(status)) return status;
    spectrum_kernel<<<1, 1, 0, stream>>>(WaveformForm{}, nullptr, nullptr, 0);
    status = launch_status();
    if (!is_ok(status)) return status;
    fmcw_phase_kernel<<<1, 1, 0, stream>>>(WaveformForm::Fmcw{}, nullptr, nullptr, 0);
    return launch_status();
  }

  // Phase of one ramp law at f64[N] CUDA times into f64[N] CUDA cycles.
  Status FmcwWaveform::phase(std::uint32_t id,
                             const TensorView& t_s,
                             TensorView out_cycles,
                             const ExecCtx& ctx) const noexcept {
    if (id >= static_cast<std::uint32_t>(chirp.law_count) || t_s.rank != 1)
      return invalid("FMCW phase request differs");
    Status status = gpu_context(ctx);
    if (!is_ok(status)) return status;
    const std::int64_t count = t_s.shape[0];
    TensorView times = t_s;
    status = view(times, DType::f64, Device::cuda, {&count, 1});
    if (is_ok(status)) status = view(out_cycles, DType::f64, Device::cuda, {&count, 1});
    if (is_ok(status)) status = disjoint_views(out_cycles, times);
    unsigned blocks = 0;
    if (is_ok(status)) status = sample_grid(static_cast<std::size_t>(count), blocks);
    if (!is_ok(status) || !count) return status;
    fmcw_phase_kernel<<<blocks, 128, 0, ctx.stream>>>(chirp.laws[id],
                                                      static_cast<const double*>(times.data),
                                                      static_cast<double*>(out_cycles.data),
                                                      static_cast<std::size_t>(count));
    return launch_status();
  }

  // Write the dense CUDA c64 pulse samples for waveform zero.
  Status Waveform::samples(std::uint32_t id,
                           double sample_rate_hz,
                           TensorView out,
                           const ExecCtx& ctx) const noexcept {
    if (!prepared || id || !std::isfinite(sample_rate_hz) || sample_rate_hz <= 0 || out.rank != 1 ||
        law.family == WaveformFamily::ideal_fd)
      return unsupported("raw waveform sample request is unsupported");
    Status status = gpu_context(ctx);
    if (!is_ok(status)) return status;
    status = validate_dense_view(out);
    if (!is_ok(status)) return status;
    if (out.dtype != DType::c64 || out.device != Device::cuda || out.device_id != ctx.device)
      return invalid("waveform sample tensor differs");

    const auto count = static_cast<std::size_t>(out.shape[0]);
    unsigned blocks = 0;
    status = sample_grid(count, blocks);
    if (!is_ok(status)) return status;
    if (count)
      sample_kernel<<<blocks, 128, 0, ctx.stream>>>(law,
                                                    sample_rate_hz,
                                                    static_cast<c64*>(out.data),
                                                    count);
    return launch_status();
  }

  // Spectrum at caller frequencies for ideal-FD, rectangular, coded and
  // stepped-FM pulses. LFM and Gaussian need a known grid and are refused.
  Status Waveform::spectrum(std::uint32_t id,
                            const TensorView& frequency,
                            TensorView out,
                            const ExecCtx& ctx) const noexcept {
    if (!prepared || id || frequency.rank != 1) return invalid("waveform spectrum request differs");
    if (law.family != WaveformFamily::ideal_fd && law.family != WaveformFamily::rectangular &&
        law.family != WaveformFamily::phase_code && law.family != WaveformFamily::stepped_fm)
      return unsupported("this waveform spectrum is not supported");

    Status status = gpu_context(ctx);
    if (!is_ok(status)) return status;
    const std::int64_t count = frequency.shape[0];
    TensorView frequency_view = frequency;
    status = view(frequency_view, DType::f64, Device::cuda, {&count, 1});
    if (!is_ok(status)) return status;
    status = view(out, DType::c64, Device::cuda, {&count, 1});
    if (!is_ok(status)) return status;
    status = disjoint_views(out, frequency_view);
    if (!is_ok(status)) return status;

    // Work is one term per chip or step for each frequency.
    const std::int64_t terms = law.family == WaveformFamily::phase_code ? law.phase_code.count
                               : law.family == WaveformFamily::stepped_fm
                                   ? law.stepped_fm.step_count
                                   : 1;
    if (terms < 1 || (count && terms > INT64_MAX / count) || count > INT64_MAX / sizeof(c64))
      return invalid("waveform spectrum work exceeds int64 representation");
    if (ctx.limits) {
      status = check_work_limits(*ctx.limits, 0, terms * count, count * sizeof(c64));
      if (!is_ok(status)) return status;
    }

    unsigned blocks = 0;
    status = sample_grid(static_cast<std::size_t>(count), blocks);
    if (!is_ok(status)) return status;
    if (count)
      spectrum_kernel<<<blocks, 128, 0, ctx.stream>>>(law,
                                                      static_cast<const double*>(frequency.data),
                                                      static_cast<c64*>(out.data),
                                                      static_cast<std::size_t>(count));
    return launch_status();
  }

  Status Waveform::phase(std::uint32_t,
                         const TensorView&,
                         TensorView,
                         const ExecCtx&) const noexcept {
    return unsupported("FMCW phase evaluation is outside the pulsed subset");
  }

  // The caller (synthesis or the SAR reference) has already admitted the
  // grid, scale and LFM panel work; this checks the launch arguments only.
  Status form_grid_spectrum(const IWaveform& waveform,
                            const WaveformForm& form,
                            double rf0_hz,
                            double df_hz,
                            double carrier_hz,
                            double scale_s,
                            std::int64_t panels,
                            TensorView frequencies,
                            TensorView out,
                            const ExecCtx& ctx) noexcept {
    if (out.rank != 1 || form.family == WaveformFamily::gaussian || !std::isfinite(rf0_hz) ||
        !std::isfinite(df_hz) || df_hz <= 0 || !std::isfinite(carrier_hz) ||
        !std::isfinite(scale_s) || scale_s <= 0 || panels < 1)
      return invalid("uniform waveform spectrum parameters differ");

    Status status = check_form(form, true);
    if (is_ok(status)) status = gpu_context(ctx);
    const std::int64_t count = out.shape[0];
    if (is_ok(status)) status = view(out, DType::c64, Device::cuda, {&count, 1});
    unsigned blocks = 0;
    if (is_ok(status)) status = sample_grid(static_cast<std::size_t>(count), blocks);
    if (!is_ok(status) || !count) return status;

    if (form.family != WaveformFamily::sampled) {
      uniform_spectrum_kernel<<<blocks, 128, 0, ctx.stream>>>(form,
                                                              rf0_hz,
                                                              df_hz,
                                                              carrier_hz,
                                                              scale_s,
                                                              panels,
                                                              static_cast<c64*>(out.data),
                                                              static_cast<std::size_t>(count));
      return launch_status();
    }

    // A sampled form has no closed-form transform: ask the model.
    status = view(frequencies, DType::f64, Device::cuda, {&count, 1});
    if (is_ok(status)) status = disjoint_views(out, frequencies);
    if (!is_ok(status)) return status;
    grid_frequency_kernel<<<blocks, 128, 0, ctx.stream>>>(rf0_hz,
                                                          df_hz,
                                                          carrier_hz,
                                                          static_cast<double*>(frequencies.data),
                                                          static_cast<std::size_t>(count));
    status = launch_status();
    if (is_ok(status)) status = waveform.spectrum(0, frequencies, out, ctx);
    if (!is_ok(status)) return status;
    scale_kernel<<<blocks, 128, 0, ctx.stream>>>(scale_s,
                                                 static_cast<c64*>(out.data),
                                                 static_cast<std::size_t>(count));
    return launch_status();
  }
}  // namespace curf::scene::detail
