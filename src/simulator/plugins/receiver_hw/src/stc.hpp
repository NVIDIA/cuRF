// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.receiver_hw.stc: sensitivity time control on the incident signal.
 */
#pragma once

#include "src/common.hpp"

namespace curf::receiver_hw {
  inline constexpr const char* kStcType = "curf.receiver_hw.stc";

  // Power gain G = max(min(1, (R / range_m)^exponent), 10^(-max_attenuation_db / 10))
  // at range R = c (t - t_tx) / 2, where t - t_tx is the time of a sample on its
  // window's axis since the window's nominal transmission (the most recent
  // transmit the receiver saw) and c the speed of light; R <= 0 takes the
  // cap. The times come from the pulse block's device caches (window
  // reference and transmit times, nominal transmission rows). Each sample is
  // scaled by sqrt(G) in f32, the gain evaluated in FP64. An echo of an
  // earlier transmission takes the gain of its window time, as a real STC
  // does. A receive-only window (no nominal transmission) has no STC trigger
  // and passes with unit gain. It acts on the incident signal only, so it
  // refuses input with noise or quantization, fast time only, and a bistatic
  // stream (SignalDescription::geometry), whose delays are range sums.
  class Stc final : public radio::ReceiverEffectBase,
                    public CollectionIndependent,
                    public IParamUpdateModel {
   public:
    explicit Stc(const Params&);
    ModelInfo info() const noexcept override {
      return effect_info(kStcType, ReusePolicy::immutable_model);
    }
    std::uint32_t domains() const noexcept override { return kReceiveDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

    double range_m() const noexcept { return range_m_; }
    double exponent() const noexcept { return exponent_; }
    double max_attenuation_db() const noexcept { return max_attenuation_db_; }

   private:
    Status warm(cudaStream_t) noexcept override;

    double range_m_ = 0, exponent_ = 4, max_attenuation_db_ = 60;
    // sqrt of the smallest power gain, 10^(-max_attenuation_db / 20).
    double floor_amplitude_ = 1e-3;
  };
}  // namespace curf::receiver_hw
