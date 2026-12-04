// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.receiver_hw.adc: two baseband ADCs (I and Q) with quantization and clipping.
 */
#pragma once

#include <cstdint>

#include "src/adc_math.hpp"
#include "src/common.hpp"

namespace curf::receiver_hw {
  inline constexpr const char* kAdcType = "curf.receiver_hw.adc";

  // Each quadrature is quantized separately by a two's-complement mid-tread
  // quantizer: q = clamp(rint(x / step), -2^(bits-1), 2^(bits-1) - 1), with
  // x / step the FP64 quotient rounded to nearest, ties to even, and the
  // output is q * step rounded to f32. A clipped component sits exactly on a
  // rail code. The step is resolved by describe() from the noise at the ADC
  // input, so gains and filters before it are included; the description
  // gains quantization_step = step and the quantization noise step^2 / 6 of
  // both quadratures. One ADC per chain, in the time domains.
  class Adc final : public radio::ReceiverEffectBase,
                    public CollectionIndependent,
                    public IParamUpdateModel {
   public:
    explicit Adc(const Params&);
    ModelInfo info() const noexcept override {
      return effect_info(kAdcType, ReusePolicy::immutable_model);
    }
    std::uint32_t domains() const noexcept override { return kReceiveDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

    int bits() const noexcept { return bits_; }
    // The step resolved by describe(); zero before.
    double step() const noexcept { return step_; }

   private:
    Status warm(cudaStream_t) noexcept override;

    int bits_ = 14;
    AdcRange range_ = AdcRange::noise_lsb;
    double value_ = 4;
    // Set by describe(); a second stream must resolve the same step.
    mutable bool described_ = false;
    mutable double step_ = 0;
  };
}  // namespace curf::receiver_hw
