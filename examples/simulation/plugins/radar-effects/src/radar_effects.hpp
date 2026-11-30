// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration hooks of the example radar-effects plugin.
 *
 * Each model lives in its own source file and registers itself with one call.
 * Only public cuRF SDK headers are used.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace example::radar_effects {
  // example.receiver.adc: uniform mid-rise IQ quantizer (IReceiverEffect).
  curf::Status register_adc_quantizer(curf::Registry&) noexcept;

  // example.antenna.cos_power: scalar cos^n power pattern (IAntennaPattern).
  curf::Status register_cos_power_antenna(curf::Registry&) noexcept;

  // example.propagation.range_loss: dB-per-km loss on both legs (IPropagation).
  curf::Status register_range_loss(curf::Registry&) noexcept;

  // example.scattering.static_points: fixed points emitted as carriers
  // (IScatteringMechanism).
  curf::Status register_static_points(curf::Registry&) noexcept;

  // example.rcs.scaled: factor times the nominal RCS (IRcsModel).
  curf::Status register_scaled_rcs(curf::Registry&) noexcept;

  // example.waveform.nlfm: tangent-FM pulse delivered as a sampled form (IWaveform).
  curf::Status register_nlfm_waveform(curf::Registry&) noexcept;

  // example.waveform.sampled_code: real phase code delivered as a sampled form
  // (IWaveform); the smallest sampled waveform, used by the physics tests.
  curf::Status register_sampled_code(curf::Registry&) noexcept;

  // example.timeline.staggered: fast-time pulses on a repeating PRI pattern
  // (ITimeline), built on the public interfaces only.
  curf::Status register_staggered_timeline(curf::Registry&) noexcept;

  // Every model of the plugin.
  curf::Status register_types(curf::Registry&) noexcept;
}  // namespace example::radar_effects
