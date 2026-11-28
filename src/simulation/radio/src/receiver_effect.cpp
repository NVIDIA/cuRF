// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Description, storage and call checks shared by receiver effects.
 */
#include <cuda_runtime_api.h>

#include <curf/core/tensor.hpp>
#include <curf/simulation/radio/receiver_effect.hpp>
#include <limits>

namespace curf::radio {
  namespace {
    // Active byte range of a dense view; empty for an absent one.
    Status active_range(const TensorView& value,
                        std::uintptr_t& begin,
                        std::uintptr_t& end) noexcept {
      begin = end = reinterpret_cast<std::uintptr_t>(value.data);
      if (!value.rank && !value.data) return success();
      if (value.rank > kMaxTensorRank) return invalid("point overlap tensor rank is invalid");

      TensorLayout layout{};
      const Status status = dense_layout(value.dtype, {value.shape, value.rank}, layout);
      if (!is_ok(status)) return status;
      if (layout.bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
        return invalid("point active byte range overflows");
      end += layout.bytes;
      return success();
    }

    // The output must not overlap the PulseBlock record, its device caches or
    // any host descriptor the call still reads.
    Status pulse_overlap(const TensorView& output, const PulseBlock& pulse) noexcept {
      Status status = disjoint_bytes(output, &pulse, sizeof(pulse));
      for_each_view(pulse, [&](const TensorView& view) {
        if (is_ok(status)) status = disjoint_views(output, view);
      });
      return status;
    }

    std::size_t sample_count(const SignalBlockHeader& header) noexcept {
      return static_cast<std::size_t>(header.n_samp) * static_cast<std::size_t>(header.n_win) *
             static_cast<std::size_t>(header.n_ch);
    }
  }  // namespace

  Status check_noise_power(double power) noexcept {
    if (!std::isfinite(power) || power < 0) return invalid("receiver noise power is not finite");
    const double deviation = std::sqrt(power / 2);
    if (power > 0 && !(deviation >= std::numeric_limits<float>::min()))
      return invalid("receiver noise deviation is subnormal");
    if (8 * deviation > std::numeric_limits<float>::max() / 16.0)
      return invalid("receiver noise envelope exceeds finite f32 range");
    return success();
  }

  Status check_description(const SignalDescription& in, std::uint32_t domains) noexcept {
    if (in.dtype != DType::c64 || in.unit != SampleUnit::sqrt_w)
      return unsupported("built-in receiver effects need c64 sqrt(W) input");
    if (!(domains & domain_bit(in.domain)))
      return unsupported("receiver effect does not accept this sample domain");
    const Status status = check_noise_power(in.noise_power);
    return is_ok(status) ? validate(in) : status;
  }

  // Source rows may include earlier fill or history transmissions; they add
  // no rows. -1 marks a receive-only window, which effects do not support.
  Status nominal_rows(const PulseBlock& pulse, Domain domain, NominalRows& rows) noexcept {
    const std::int32_t tx_count = pulse.header.tx_count;
    const std::int32_t window_count = pulse.header.window_count;
    if (tx_count > static_cast<std::int32_t>(2 * kMaximumEffectWindows) ||
        window_count > static_cast<std::int32_t>(kMaximumEffectWindows))
      return unsupported("receiver sampling bound differs");
    const auto* tx_ids = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
    const auto* nominal_ids = static_cast<const std::int64_t*>(pulse.windows.NominalTx.data);
    const std::int64_t first_id = domain == Domain::dechirped ? 0 : 1;
    for (int i = 0; i < tx_count; ++i) {
      if (tx_ids[i] < first_id) return invalid("receiver original TX ID is invalid");
      for (int j = 0; j < i; ++j)
        if (tx_ids[i] == tx_ids[j]) return invalid("receiver original TX ID repeats");
    }

    // One receive-chain event per ramp, including when several TXs emit.
    const std::int64_t tx_per_ramp = transmitters_per_ramp(pulse);
    bool receive_only = false;
    for (int i = 0; i < window_count; ++i) {
      if (nominal_ids[i] < first_id && nominal_ids[i] != -1)
        return invalid("receiver nominal TX ID is invalid");
      if (nominal_ids[i] == -1) {
        receive_only = true;
        continue;
      }
      bool found = false;
      for (int j = 0; j < tx_count; ++j) found |= tx_ids[j] == nominal_ids[i];
      if (!found) return invalid("receiver nominal ID is absent from source TX slice");
      if (nominal_ids[i] % tx_per_ramp != 0)
        return invalid("receiver nominal DDM emission must be TX zero");
      rows.ids[i] = nominal_ids[i] / tx_per_ramp;
    }
    rows.count = static_cast<std::size_t>(window_count);

    if (tx_count == window_count && !receive_only)
      for (int i = 0; i < window_count; ++i)
        if (tx_ids[i] != nominal_ids[i])
          return invalid("receiver source/nominal paired ID differs");
    if (receive_only || (domain == Domain::fd_stepped && tx_count != window_count))
      return unsupported("receiver requires an explicit nominal TX per window");
    return success();
  }

  Status disjoint_views(const TensorView& output, const TensorView& input) noexcept {
    std::uintptr_t out_begin = 0, out_end = 0, in_begin = 0, in_end = 0;
    Status status = active_range(output, out_begin, out_end);
    if (is_ok(status)) status = active_range(input, in_begin, in_end);
    if (!is_ok(status)) return status;
    if (out_begin != out_end && in_begin != in_end && out_begin < in_end && in_begin < out_end)
      return invalid("point output overlaps an active input range");
    return success();
  }

  Status disjoint_bytes(const TensorView& output, const void* input, std::size_t bytes) noexcept {
    TensorView raw{};
    raw.data = const_cast<void*>(input);
    raw.dtype = DType::u8;
    raw.rank = 1;
    raw.shape[0] = static_cast<std::int64_t>(bytes);
    return disjoint_views(output, raw);
  }

  // Everything is checked before any data write: run and block identity, the
  // input and output storage, aliasing and the work budget.
  Status check_effect_call(const PulseBlock& pulse,
                           const SignalBlock& in,
                           const SignalBlock& out,
                           const ExecCtx& ctx,
                           std::uint32_t domains,
                           std::uint64_t run_id,
                           std::size_t maximum_windows,
                           SignalBlock& checked,
                           bool& alias) noexcept {
    const SignalBlock source = in;
    Status status = ctx.stream && ctx.device == 0
                        ? success()
                        : invalid("point CUDA call requires an explicit stream on device zero");
    if (std::fegetround() != FE_TONEAREST)
      return invalid("receiver effect requires round-to-nearest");
    if (is_ok(status) && (ctx.stream == cudaStreamLegacy || ctx.stream == cudaStreamPerThread))
      return invalid("receiver effect requires an explicit nondefault stream");
    if (is_ok(status)) status = validate(pulse);
    if (is_ok(status)) status = validate(source);
    if (!is_ok(status)) return status;

    // Each spatial element is its own noise channel; at most 64 channels.
    const SignalBlockHeader& header = source.header;
    const bool dechirped = header.domain == Domain::dechirped;
    if (pulse.header.run_id != run_id || header.n_ch < 1 || header.n_ch > 64 ||
        header.n_ch != pulse.channels.shape[0] ||
        (header.n_ch != 1 && !pulse.device.rx_phase_center.rank) ||
        header.n_win != pulse.header.window_count || header.dtype != DType::c64 ||
        header.unit != SampleUnit::sqrt_w ||
        header.window_order != (dechirped ? WindowOrder::fmcw_loop_major : WindowOrder::physical) ||
        source.data.device != Device::cuda || source.data.device_id != ctx.device ||
        header.receiver_id != pulse.header.receiver_id ||
        header.block_index != static_cast<std::uint64_t>(pulse.header.block_index))
      return invalid("receiver effect signal identity/storage differs");
    if (!(domains & domain_bit(header.domain)) ||
        static_cast<std::size_t>(header.n_win) > maximum_windows)
      return unsupported("receiver effect domain or sampling bound differs");

    // Narrow the output descriptor to the input's shape after checking it
    // against its prepared shape.
    SignalBlock candidate = out;
    candidate.header = header;
    const std::int64_t dims[] = {header.n_ch, header.n_win, header.n_samp};
    TensorView& data = candidate.data;
    if (data.device == Device::cuda && reinterpret_cast<std::uintptr_t>(data.data) % 256 != 0)
      return invalid("receiver output data must be 256-byte aligned");
    if (data.dtype != DType::c64 || data.device != Device::cuda || data.rank != 3)
      return invalid("point tensor type/rank differs");
    for (std::size_t i = 0; i < 3; ++i)
      if (dims[i] < 0 || data.shape[i] < dims[i])
        return invalid("point tensor exceeds prepared shape");
    for (std::size_t i = 0; i < 3; ++i) data.shape[i] = dims[i];
    status = validate_dense_view(data);
    if (is_ok(status)) status = validate(candidate);
    if (!is_ok(status)) return status;
    if (data.device_id != ctx.device) return invalid("receiver output device differs");

    // The output may equal the input exactly but must not overlap the input
    // or the pulse metadata in any other way.
    const bool same = data.data == source.data.data;
    if (!same) status = disjoint_views(data, source.data);
    if (is_ok(status)) status = pulse_overlap(data, pulse);
    if (is_ok(status) && ctx.limits)
      status = check_work_limits(*ctx.limits,
                                 0,
                                 0,
                                 static_cast<std::int64_t>(header.n_ch) * header.n_win *
                                     header.n_samp * static_cast<std::int64_t>(sizeof(c64)));
    if (!is_ok(status)) return status;
    checked = candidate;
    alias = same;
    return success();
  }

  Status copy_signal(const SignalBlock& in, const SignalBlock& out, const ExecCtx& ctx) noexcept {
    const std::size_t bytes = sample_count(in.header) * sizeof(c64);
    return bytes ? cuda_status(cudaMemcpyAsync(out.data.data,
                                               in.data.data,
                                               bytes,
                                               cudaMemcpyDeviceToDevice,
                                               ctx.stream))
                 : success();
  }
}  // namespace curf::radio
