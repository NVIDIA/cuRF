// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the built-in receiver effects and their shared helpers.
 *
 * Each effect is one IReceiverEffect model with its own kernel; the receive
 * stage applies a configured list of them in order. The f32 operations and
 * their identity-skipping branches are part of the numerical contract, and
 * effect_kernels.cu is built without FMA contraction. Listed in the order a
 * receive chain applies them:
 *
 *   gate, thermal_noise, phase_error, gain, iq_imbalance, dc_offset,
 *   correction, blank
 *
 * thermal_noise applies the system loss to the signal and then adds noise,
 * so phase_error after it rotates the (circular) noise too; that leaves the
 * noise statistics unchanged. Amplitudes are sqrt(W).
 */
#pragma once

#include <bit>
#include <curf/simulation/radio/receiver_effect.hpp>
#include <vector>

#include "common/model_support.hpp"

namespace curf::scene::detail {
  // Domain masks, description and call checks, nominal-row lookup and the
  // prepare lifecycle are shared with other receiver effects
  // (curf/simulation/radio/receiver_effect.hpp).
  using radio::check_description;
  using radio::check_noise_power;
  using radio::copy_signal;
  using radio::domain_bit;
  using radio::kReceiveDomains;
  using radio::kTimeDomains;
  using radio::nominal_rows;
  using radio::NominalRows;

  // Round a coefficient to f32. A nonzero result must be normal and within one
  // f32 rounding (2^-23 relative) of the double value. Throws ParamError.
  float effect_float(double value);

  // radio::check_effect_call within the built-in effects' per-window table bound.
  inline Status check_effect_call(const PulseBlock& pulse,
                                  const SignalBlock& in,
                                  const SignalBlock& out,
                                  const ExecCtx& ctx,
                                  std::uint32_t domains,
                                  std::uint64_t run_id,
                                  SignalBlock& checked,
                                  bool& alias) noexcept {
    return radio::check_effect_call(pulse,
                                    in,
                                    out,
                                    ctx,
                                    domains,
                                    run_id,
                                    kMaximumWindows,
                                    checked,
                                    alias);
  }

  // Zero the incident signal outside [begin_s, end_s) on the sample axis. It
  // acts on the incident signal only, so it comes before any noise or DC.
  class ReceiveGate final : public radio::ReceiverEffectBase,
                            public CollectionIndependent,
                            public IParamUpdateModel {
   public:
    explicit ReceiveGate(const Params&);
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kTimeDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    TimeInterval gate_{};
  };

  // System loss and receiver noise. The signal is scaled by 1/sqrt(L), then
  // complex Gaussian noise of variance N0 B (hardware: N0 = k T F, B the
  // receiver bandwidth in the time domains, by default the sample rate, or
  // the stream's FD noise bandwidth) or rms^2 is added. In the time domains
  // the output description records the bandwidth used. Draws are keyed by (nominal transmission
  // ID, channel, 2 * sample) under the execution RNG key, so block splits
  // never change them. describe() records the resolved coefficient for apply.
  class ThermalNoise final : public radio::ReceiverEffectBase,
                             public CollectionIndependent,
                             public IParamUpdateModel {
   public:
    enum class Mode : std::uint8_t { off, hardware, rms };
    explicit ThermalNoise(const Params&);
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kReceiveDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    // Requested variance for an input description and, in hardware mode, the
    // bandwidth it uses; fails when either is not defined.
    Status variance(const SignalDescription&, double&, double&) const noexcept;

    Mode mode_ = Mode::off;
    // Kelvin, linear noise factor and loss, Hz (zero: from the stream), sqrt(W).
    double temperature_k_ = 290, noise_factor_ = 1, system_loss_ = 1, bandwidth_hz_ = 0,
           rms_sqrt_w_ = 0;
    float loss_scale_ = 1;
    // Set by describe(): the domain and the f32 per-quadrature noise scale.
    mutable bool described_ = false;
    mutable Domain domain_ = Domain::fast_time;
    mutable float noise_scale_ = 0;
  };

  // Residual phase per nominal transmission: a quadratic and cubic
  // polynomial across the complete collection, or a table. The phasor
  // exp(+i phase) is rounded to f32. Its table is keyed by the configured
  // transmission IDs. A collection start (re-arm or restage) moves every key
  // by the collection's transmission_id_shift, so each phase stays with the
  // same transmission of the collection, as in a pipeline configured with the
  // IDs moved by that amount; a timeline that does not report the shift is
  // refused.
  class PhaseError final : public radio::ReceiverEffectBase,
                           public ICollectionStart,
                           public IParamUpdateModel {
   public:
    explicit PhaseError(const Params&);
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kReceiveDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;
    // A known shift that keeps every key representable (positive outside dechirped FMCW).
    Status check_collection_start(const CollectionStart& start) const noexcept override;
    Status apply_collection_start(const CollectionStart& start) noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    // Collection-order transmission IDs as configured and their phasors; fixed after
    // construction.
    std::vector<std::int64_t> ids_;
    std::vector<c64> phasors_;
    // The current collection's key of ids_[i] is ids_[i] + shift_; host state only.
    std::int64_t shift_ = 0;
  };

  // Real voltage gain error applied to signal, noise and DC. A re-arm can
  // replace the gain in place (IParamUpdate); the receive stage then describes
  // the chain again, so the noise power after it follows.
  class GainError final : public radio::ReceiverEffectBase,
                          public IParamUpdate,
                          public CollectionIndependent,
                          public IParamUpdateModel {
   public:
    explicit GainError(const Params&);
    // Any gain the constructor accepts.
    Status check_params(const Params& params) const noexcept override;
    Status replace_params(const Params& params) noexcept override;
    // The gain's bits: a restored gain gives its earlier value.
    std::uint64_t params_revision() const noexcept override {
      return std::bit_cast<std::uint32_t>(gain_);
    }
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kReceiveDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    float gain_ = 1;
  };

  // Lower-triangular IQ map I' = gain_i I, Q' = gain_q (sin(e) I + cos(e) Q).
  // Needs time-domain samples and, with noise present, circular input noise.
  class IqImbalance final : public radio::ReceiverEffectBase,
                            public CollectionIndependent,
                            public IParamUpdateModel {
   public:
    explicit IqImbalance(const Params&);
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kTimeDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    float m00_ = 1, m10_ = 0, m11_ = 1;
  };

  // Additive DC offset [I, Q] in sqrt(W); time-domain samples only.
  class DcOffset final : public radio::ReceiverEffectBase,
                         public CollectionIndependent,
                         public IParamUpdateModel {
   public:
    explicit DcOffset(const Params&);
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kTimeDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    float dc_i_ = 0, dc_q_ = 0;
  };

  // Final complex correction coefficient multiplying every sample.
  class Correction final : public radio::ReceiverEffectBase,
                           public CollectionIndependent,
                           public IParamUpdateModel {
   public:
    explicit Correction(const Params&);
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kReceiveDomains; }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    float c_re_ = 1, c_im_ = 0;
  };

  // Hard blanking: samples inside sorted, disjoint intervals become exact
  // zero (signal, noise and DC). The intervals are uploaded to runtime-owned
  // persistent device storage at prepare.
  class ReceiveBlank final : public radio::ReceiverEffectBase,
                             public CollectionIndependent,
                             public IParamUpdateModel {
   public:
    explicit ReceiveBlank(const Params&);
    ModelInfo info() const noexcept override;
    std::uint32_t domains() const noexcept override { return kTimeDomains; }
    WorkspaceRequirements workspace_requirements(std::int32_t) const noexcept override {
      return {0, 0, intervals_.size() * sizeof(TimeInterval), ScratchPolicy::shared_serialized};
    }
    Status describe(const SignalDescription&, SignalDescription&) const noexcept override;
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 SignalBlock&,
                 const ExecCtx&) const noexcept override;

   private:
    Status warm(cudaStream_t) noexcept override;
    Status prepare_storage(const RunContext&, cudaStream_t) noexcept override;
    // Host list, fixed after construction, and its device copy after prepare.
    std::vector<TimeInterval> intervals_;
    TensorView device_intervals_{};
  };
}  // namespace curf::scene::detail
