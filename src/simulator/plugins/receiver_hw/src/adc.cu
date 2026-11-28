// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief ADC: parameters, step resolution, description and the quantizer kernel.
 */
#include <cmath>
#include <limits>

#include "src/adc.hpp"
#include "src/adc_kernels.cuh"

namespace curf::receiver_hw {

  Adc::Adc(const Params& params) {
    const std::int64_t bits = integer(params, "bits", 14);
    require(bits >= 2 && bits <= 24, "adc: bits must be 2 to 24");
    bits_ = static_cast<int>(bits);
    const Params* noise_lsb = find(params, "noise_lsb");
    const Params* headroom = find(params, "headroom_db");
    const Params* full_scale = find(params, "full_scale_sqrt_w");
    require((noise_lsb != nullptr) + (headroom != nullptr) + (full_scale != nullptr) <= 1,
            "adc: set at most one of noise_lsb, headroom_db and full_scale_sqrt_w");
    if (headroom) {
      range_ = AdcRange::headroom_db;
      value_ = number(*headroom);
    } else if (full_scale) {
      range_ = AdcRange::full_scale;
      value_ = number(*full_scale);
    } else {
      range_ = AdcRange::noise_lsb;
      value_ = noise_lsb ? number(*noise_lsb) : 4;
    }
    require(std::isfinite(value_) && value_ > 0,
            "adc: noise_lsb, headroom_db and full_scale_sqrt_w must be positive");
  }

  Status Adc::describe(const SignalDescription& in, SignalDescription& out) const noexcept {
    Status status =
        check_input(in,
                    {"adc: stepped FD samples are not ADC samples; adc needs the time domains",
                     "adc: the input is already quantized; a chain has one ADC"});
    if (!is_ok(status)) return status;
    double step = 0;
    status = adc_step(bits_, range_, value_, in.noise_power, step);
    if (!is_ok(status)) return status;
    if (described_ && step != step_)
      return invalid("adc: applied to two streams that resolve different steps");

    SignalDescription result = in;
    result.quantization_step = step;
    result.noise_power = in.noise_power + step * step / 6;
    if (!std::isfinite(result.noise_power)) return invalid("adc: output noise power overflows");
    out = result;
    described_ = true;
    step_ = step;
    return success();
  }

  Status Adc::warm(cudaStream_t stream) noexcept {
    adc_kernel<<<1, 256, 0, stream>>>(nullptr, nullptr, 0, 1, 0, 0);
    return launch_status();
  }

  Status Adc::apply(const PulseBlock& pulse,
                    const SignalBlock& in,
                    SignalBlock& out,
                    const ExecCtx& ctx) const noexcept {
    if (!prepared_ || !described_) return invalid("adc is not described and prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = radio::check_effect_call(pulse,
                                             in,
                                             out,
                                             ctx,
                                             kTimeDomains,
                                             run_id_,
                                             kAnyWindowCount,
                                             checked,
                                             alias);
    if (!is_ok(status)) return status;
    const SignalBlockHeader& header = in.header;
    const std::size_t components = 2 * static_cast<std::size_t>(header.n_ch) *
                                   static_cast<std::size_t>(header.n_win) *
                                   static_cast<std::size_t>(header.n_samp);
    unsigned blocks = 0;
    status = grid_for(components, blocks);
    if (!is_ok(status)) return status;
    if (blocks) {
      const double half_range = std::ldexp(1.0, bits_ - 1);
      adc_kernel<<<blocks, 256, 0, ctx.stream>>>(static_cast<const float*>(in.data.data),
                                                 static_cast<float*>(checked.data.data),
                                                 components,
                                                 step_,
                                                 -half_range,
                                                 half_range - 1);
      status = launch_status();
      if (!is_ok(status)) return status;
    }
    out = checked;
    return success();
  }
}  // namespace curf::receiver_hw
