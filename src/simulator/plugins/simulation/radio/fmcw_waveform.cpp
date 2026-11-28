// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.simulation.waveform.fmcw: the ramp law of an FMCW sweep.
 *
 * Resolves an up or down sawtooth, or a sampled triangle, into exact local
 * phase laws (radio::prepare_fmcw_chirp) and exposes each as a
 * WaveformForm::fmcw. The dechirped timeline schedules the ramps; dechirped
 * synthesis evaluates the laws. Times are ramp-local seconds.
 */
#include "radio/radio_models.hpp"

namespace curf::scene::detail {
  FmcwWaveform::FmcwWaveform(const Params& params) {
    const ParamString sweep = text(get(params, "sweep"));
    radio::FmcwChirpSpec spec{};
    spec.slope_hz_per_s = number(get(params, "slope_hz_per_s"));
    spec.nominal_ramp_duration_s = number(get(params, "ramp_duration_s"));
    spec.triangle = equal(sweep, "triangle");
    spec.author_sample_rate_hz = real(params, "author_sample_rate_hz", 0);
    require((equal(sweep, "up") && spec.slope_hz_per_s > 0) ||
                (equal(sweep, "down") && spec.slope_hz_per_s < 0) ||
                (spec.triangle && spec.slope_hz_per_s > 0),
            "FMCW sweep direction differs from the signed slope");
    require(is_ok(radio::prepare_fmcw_chirp(spec, chirp)), "invalid FMCW ramp law");
  }

  ModelInfo FmcwWaveform::info() const noexcept {
    return model_info("curf.simulation.waveform.fmcw", "IWaveform", ReusePolicy::immutable_model);
  }

  // There is nothing to upload: the forms are plain host values.
  Status FmcwWaveform::prepare(const RunContext& run) noexcept {
    return prepare_once(prepared, run);
  }

  WaveformInfo FmcwWaveform::describe(std::uint32_t id) const noexcept {
    if (id >= static_cast<std::uint32_t>(chirp.law_count)) return {};
    WaveformInfo value{};
    value.kind = WaveformKind::fmcw_chirp;
    value.phase_policy = WaveformPhasePolicy::reset;
    value.duration_s = chirp.ramp_duration_s;
    value.bandwidth_hz = std::abs(chirp.spec.slope_hz_per_s * chirp.spec.nominal_ramp_duration_s);
    value.chirp_slope_hz_per_s = chirp.laws[id].slope_hz_per_s;
    return value;
  }

  // Unit amplitude on [0, L): energy L. The bandwidth is |slope| * T.
  Status FmcwWaveform::form(std::uint32_t id, WaveformForm& out) const noexcept {
    if (id >= static_cast<std::uint32_t>(chirp.law_count))
      return invalid("FMCW waveform ID exceeds its ramp laws");
    WaveformForm value{};
    value.family = WaveformFamily::fmcw;
    value.sample_origin_s = 0;
    value.support_end_s = chirp.ramp_duration_s;
    value.energy_s = chirp.ramp_duration_s;
    value.bandwidth_hz = std::abs(chirp.spec.slope_hz_per_s * chirp.spec.nominal_ramp_duration_s);
    value.fmcw = chirp.laws[id];
    out = value;
    return success();
  }

  Status FmcwWaveform::samples(std::uint32_t /*id*/,
                               double /*fs_hz*/,
                               TensorView /*out*/,
                               const ExecCtx& /*ctx*/) const noexcept {
    return unsupported("FMCW waveform samples are not provided; synthesis evaluates the ramp law");
  }

  Status FmcwWaveform::spectrum(std::uint32_t /*id*/,
                                const TensorView& /*frequency_hz*/,
                                TensorView /*out*/,
                                const ExecCtx& /*ctx*/) const noexcept {
    return unsupported("FMCW waveform spectra are not provided");
  }
}  // namespace curf::scene::detail
