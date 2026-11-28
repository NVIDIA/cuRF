// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Sensitivity time control: parameters, description and the per-sample gain kernel.
 *
 * Each sample's time since its window's nominal transmission is formed on the
 * device from the pulse block's caches (window reference time, transmit time
 * and nominal transmission row), as synthesis forms its delays, so apply
 * neither waits nor depends on the window count.
 */
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/simulation/radio/receive_control.hpp>
#include <limits>

#include "src/stc.hpp"
#include "src/stc_kernels.cuh"

namespace curf::receiver_hw {

  Stc::Stc(const Params& params) {
    range_m_ = number(get(params, "range_m"));
    exponent_ = real(params, "exponent", 4);
    max_attenuation_db_ = real(params, "max_attenuation_db", 60);
    require(std::isfinite(range_m_) && range_m_ > 0, "stc: range_m must be positive");
    require(std::isfinite(exponent_) && exponent_ > 0, "stc: exponent must be positive");
    require(std::isfinite(max_attenuation_db_) && max_attenuation_db_ >= 0,
            "stc: max_attenuation_db must be nonnegative");
    floor_amplitude_ = std::pow(10.0, -max_attenuation_db_ / 20);
    require(floor_amplitude_ >= static_cast<double>(std::numeric_limits<float>::min()),
            "stc: max_attenuation_db leaves no normal f32 gain");
  }

  // The output description is the input's: STC acts before any noise.
  Status Stc::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    // The geometry first: no placement makes a monostatic gain law right for range sums.
    if (in.geometry == LinkGeometry::bistatic)
      return unsupported(
          "stc: its gain follows the monostatic range c (t - t_tx) / 2; bistatic geometry does "
          "not support stc yet");
    const Status status =
        check_input(in,
                    {"stc: stepped FD has no fast-time sample axis; stc needs fast time",
                     "stc: the input is already quantized; place it before the ADC"});
    if (!is_ok(status)) return status;
    if (in.domain == Domain::dechirped)
      return unsupported(
          "stc: dechirped samples are beat frequencies, not echo delays; stc "
          "needs fast time");
    if (in.noise_power > 0)
      return invalid("stc: acts on the incident signal only; place it before receiver noise");
    out = in;
    return success();
  }

  Status Stc::warm(cudaStream_t stream) noexcept {
    stc_kernel<<<1, 256, 0, stream>>>(nullptr, nullptr, 0, 0, 0, 0, 0, {}, {});
    return launch_status();
  }

  Status Stc::apply(const PulseBlock& pulse,
                    const SignalBlock& in,
                    SignalBlock& out,
                    const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("stc is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = radio::check_effect_call(pulse,
                                             in,
                                             out,
                                             ctx,
                                             kFastTimeDomain,
                                             run_id_,
                                             kAnyWindowCount,
                                             checked,
                                             alias);
    if (!is_ok(status)) return status;
    const SignalBlockHeader& header = in.header;
    const std::size_t samples = static_cast<std::size_t>(header.n_samp),
                      windows = static_cast<std::size_t>(header.n_win),
                      channels = static_cast<std::size_t>(header.n_ch);
    unsigned blocks = 0;
    status = grid_for(samples * windows * channels, blocks);
    if (!is_ok(status) || !blocks) {
      if (is_ok(status)) out = checked;
      return status;
    }
    // The validated pulse block always carries these caches.
    const WindowTimes times{static_cast<const std::int32_t*>(pulse.device.nominal_tx.data),
                            static_cast<const double*>(pulse.device.rcv_time.data),
                            static_cast<const double*>(pulse.device.tx_time.data)};
    const StcGain gain{kSpeedOfLight / 2, 1 / range_m_, exponent_ / 2, floor_amplitude_};
    stc_kernel<<<blocks, 256, 0, ctx.stream>>>(static_cast<const c64*>(in.data.data),
                                               static_cast<c64*>(checked.data.data),
                                               samples,
                                               windows,
                                               channels,
                                               header.axis0,
                                               header.axis_step,
                                               times,
                                               gain);
    status = launch_status();
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }
}  // namespace curf::receiver_hw
