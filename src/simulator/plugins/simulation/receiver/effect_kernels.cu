// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Applies the built-in receiver effects to signal IQ.
 *
 * Every apply() checks the c64 [channel, window, sample] storage first, then
 * launches one thread per sample on the caller's stream. The f32 expression
 * order and the identity-skipping branches are the numerical contract; this
 * file is built without FMA contraction so every sample domain shares it.
 */
#include <curf/simulation/radio/receive_control.hpp>

#include "common/models.hpp"
#include "radio/device_math.cuh"
#include "receiver/effect_kernels.cuh"
#include "receiver/effects.hpp"

namespace curf::scene::detail {

  // ---------------------------------------------------------------------------
  // Warm-up launches: no samples, so every kernel returns at once.
  // ---------------------------------------------------------------------------

  Status ReceiveGate::warm(cudaStream_t stream) noexcept {
    gate_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, 0, 0, {});
    return launch_status();
  }
  Status ThermalNoise::warm(cudaStream_t stream) noexcept {
    thermal_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, WindowIds{}, 1, 0, RngKey{});
    return launch_status();
  }
  Status PhaseError::warm(cudaStream_t stream) noexcept {
    phase_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, WindowPhasors{});
    return launch_status();
  }
  Status GainError::warm(cudaStream_t stream) noexcept {
    gain_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, 1);
    return launch_status();
  }
  Status IqImbalance::warm(cudaStream_t stream) noexcept {
    iq_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, 1, 0, 1);
    return launch_status();
  }
  Status DcOffset::warm(cudaStream_t stream) noexcept {
    dc_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, 0, 0);
    return launch_status();
  }
  Status Correction::warm(cudaStream_t stream) noexcept {
    correction_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, 1, 0);
    return launch_status();
  }
  Status ReceiveBlank::warm(cudaStream_t stream) noexcept {
    blank_kernel<<<1, 128, 0, stream>>>(nullptr, nullptr, {}, 0, 0, {});
    return launch_status();
  }

  // ---------------------------------------------------------------------------
  // apply(): check, then launch, or copy/skip when the effect is the identity.
  // ---------------------------------------------------------------------------

  Status ReceiveGate::apply(const PulseBlock& pulse,
                            const SignalBlock& in,
                            SignalBlock& out,
                            const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("receive gate is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    if (is_ok(status)) status = sample_times(in);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;
    if (blocks) {
      gate_kernel<<<blocks, 128, 0, ctx.stream>>>(input_data(in),
                                                  output_data(checked),
                                                  grid(in),
                                                  in.header.axis0,
                                                  in.header.axis_step,
                                                  {true, gate_, nullptr, 0});
      status = launch_status();
      if (!is_ok(status)) return status;
    }
    out = checked;
    return success();
  }

  Status ThermalNoise::apply(const PulseBlock& pulse,
                             const SignalBlock& in,
                             SignalBlock& out,
                             const ExecCtx& ctx) const noexcept {
    if (!prepared_ || !described_) return invalid("thermal noise is not described and prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    if (is_ok(status) && in.header.domain != domain_)
      status = invalid("thermal noise was described for another sample domain");
    NominalRows rows{};
    if (is_ok(status)) status = nominal_rows(pulse, in.header.domain, rows);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;

    if (loss_scale_ == 1 && noise_scale_ == 0) {
      if (!alias) status = copy_signal(in, checked, ctx);
    } else if (blocks) {
      WindowIds ids{};
      std::copy_n(rows.ids, rows.count, ids.ids);
      thermal_kernel<<<blocks, 128, 0, ctx.stream>>>(input_data(in),
                                                     output_data(checked),
                                                     grid(in),
                                                     ids,
                                                     loss_scale_,
                                                     noise_scale_,
                                                     ctx.rng);
      status = launch_status();
    }
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }

  // Each window takes the phasor of its nominal transmission ID.
  Status PhaseError::apply(const PulseBlock& pulse,
                           const SignalBlock& in,
                           SignalBlock& out,
                           const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("phase error is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    NominalRows rows{};
    if (is_ok(status)) status = nominal_rows(pulse, in.header.domain, rows);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;

    WindowPhasors phasors{};
    bool identity = true;
    // Consecutive IDs (the generated map, and a listed one that counts up by one) sit at their
    // distance from the first, so each is found at once, in any block. Otherwise the search
    // starts after the previous match and wraps: IDs in the map's order cost one comparison
    // each after the block's first, and any order is found within one pass.
    const std::size_t size = ids_.size();
    std::size_t next = 0;
    for (std::size_t i = 0; i < rows.count; ++i) {
      std::size_t tried = 0;
      std::size_t index = next < size ? next : 0;
      if (size != 0 && rows.ids[i] - shift_ >= ids_[0] &&
          static_cast<std::uint64_t>(rows.ids[i] - shift_ - ids_[0]) < size)
        index = static_cast<std::size_t>(rows.ids[i] - shift_ - ids_[0]);
      while (tried < size && ids_[index] + shift_ != rows.ids[i]) {
        index = index + 1 < size ? index + 1 : 0;
        ++tried;
      }
      if (tried == size) return invalid("receiver nominal ID is absent from phase map");
      next = index + 1;
      phasors.phasors[i] = phasors_[index];
      identity &= phasors_[index].real() == 1 && phasors_[index].imag() == 0;
    }
    if (identity) {
      if (!alias) status = copy_signal(in, checked, ctx);
    } else if (blocks) {
      phase_kernel<<<blocks, 128, 0, ctx.stream>>>(input_data(in),
                                                   output_data(checked),
                                                   grid(in),
                                                   phasors);
      status = launch_status();
    }
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }

  Status GainError::apply(const PulseBlock& pulse,
                          const SignalBlock& in,
                          SignalBlock& out,
                          const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("gain error is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;
    if (gain_ == 1) {
      if (!alias) status = copy_signal(in, checked, ctx);
    } else if (blocks) {
      gain_kernel<<<blocks, 128, 0, ctx.stream>>>(input_data(in),
                                                  output_data(checked),
                                                  grid(in),
                                                  gain_);
      status = launch_status();
    }
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }

  Status IqImbalance::apply(const PulseBlock& pulse,
                            const SignalBlock& in,
                            SignalBlock& out,
                            const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("IQ imbalance is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;
    if (m00_ == 1 && m10_ == 0 && m11_ == 1) {
      if (!alias) status = copy_signal(in, checked, ctx);
    } else if (blocks) {
      iq_kernel<<<blocks, 128, 0, ctx.stream>>>(input_data(in),
                                                output_data(checked),
                                                grid(in),
                                                m00_,
                                                m10_,
                                                m11_);
      status = launch_status();
    }
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }

  Status DcOffset::apply(const PulseBlock& pulse,
                         const SignalBlock& in,
                         SignalBlock& out,
                         const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("DC offset is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;
    if (dc_i_ == 0 && dc_q_ == 0) {
      if (!alias) status = copy_signal(in, checked, ctx);
    } else if (blocks) {
      dc_kernel<<<blocks, 128, 0, ctx.stream>>>(input_data(in),
                                                output_data(checked),
                                                grid(in),
                                                dc_i_,
                                                dc_q_);
      status = launch_status();
    }
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }

  Status Correction::apply(const PulseBlock& pulse,
                           const SignalBlock& in,
                           SignalBlock& out,
                           const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("receiver correction is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;
    if (c_re_ == 1 && c_im_ == 0) {
      if (!alias) status = copy_signal(in, checked, ctx);
    } else if (blocks) {
      correction_kernel<<<blocks, 128, 0, ctx.stream>>>(input_data(in),
                                                        output_data(checked),
                                                        grid(in),
                                                        c_re_,
                                                        c_im_);
      status = launch_status();
    }
    if (!is_ok(status)) return status;
    out = checked;
    return success();
  }

  // The output must not overlap the host or device interval lists.
  Status ReceiveBlank::apply(const PulseBlock& pulse,
                             const SignalBlock& in,
                             SignalBlock& out,
                             const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("receive blanking is not prepared");
    SignalBlock checked{};
    bool alias = false;
    Status status = check_effect_call(pulse, in, out, ctx, domains(), run_id_, checked, alias);
    if (is_ok(status))
      status = radio::disjoint_bytes(checked.data,
                                     intervals_.data(),
                                     intervals_.size() * sizeof(TimeInterval));
    if (is_ok(status)) status = disjoint_views(checked.data, device_intervals_);
    if (is_ok(status)) status = sample_times(in);
    unsigned blocks = 0;
    if (is_ok(status)) status = blocks_for(in, blocks);
    if (!is_ok(status)) return status;
    if (blocks) {
      blank_kernel<<<blocks, 128, 0, ctx.stream>>>(
          input_data(in),
          output_data(checked),
          grid(in),
          in.header.axis0,
          in.header.axis_step,
          {false, {}, static_cast<const TimeInterval*>(device_intervals_.data), intervals_.size()});
      status = launch_status();
      if (!is_ok(status)) return status;
    }
    out = checked;
    return success();
  }
}  // namespace curf::scene::detail
