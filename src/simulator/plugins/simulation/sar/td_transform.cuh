// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Sampled zero-order-hold transform of native TD IQ for SAR imaging.
 *
 * SarTdAdapter packs fast-time IQ rows, runs a prepared range FFT and maps the
 * result to the [row, K] frequency history the matched SAR imager consumes.
 * A one-row instance also samples the waveform once to build the reference.
 */
#pragma once
#include "sar/collection.hpp"

namespace curf::scene::detail {
  struct PhaseClock;

  // Owns one fixed range FFT plan, its pool leases and its stream. The
  // reference and acquisition instances have independent storage. Callers
  // keep the waveform, input and output tensors alive until queued work ends.
  class SarTdAdapter {
    struct State;
    State* state_ = nullptr;

   public:
    SarTdAdapter() noexcept = default;
    ~SarTdAdapter() noexcept;
    SarTdAdapter(const SarTdAdapter&) = delete;
    SarTdAdapter& operator=(const SarTdAdapter&) = delete;

    // Reserve storage and an FFT plan for batch rows of sample_count packed
    // samples, zero-padded to fft_length. setup_limits, when given, is charged
    // with the setup work plus the additional paths and bytes.
    Status prepare(const RunContext&,
                   const Stream&,
                   std::int64_t sample_count,
                   std::int64_t fft_length,
                   std::int64_t batch,
                   const WorkLimits* setup_limits = nullptr,
                   std::int64_t additional_paths = 0,
                   std::int64_t additional_bytes = 0) noexcept;

    // Setup only: sample the waveform, measure its sampled energy, fill the
    // profile's energy and Fourier scale, and write the K reference
    // coefficients to the device and pinned weights. Waits on the stream.
    Status reference(const IWaveform&,
                     SarTdTransformProfile&,
                     TensorView device_weights,
                     TensorView pinned_weights,
                     const ExecCtx&) noexcept;

    // Enqueue one admitted block into history rows starting at
    // collection_offset. Start time and SRP delay come from the nominal TX
    // and the RX phase centers; earlier echoes stay mixed in the native IQ.
    Status apply(const PulseBlock&,
                 const SignalBlock&,
                 const SarTdTransformProfile&,
                 std::int64_t collection_offset,
                 PhaseClock,
                 TensorView history,
                 const ExecCtx&) noexcept;

    // Wait for queued work; for setup and finish only.
    Status synchronize() noexcept;

    std::size_t workspace_bytes() const noexcept;

    // Borrow the one-row instance's pinned c64[M] sample readback. Valid only
    // after reference() succeeded.
    Status sampled_reference(TensorView&) const noexcept;
  };
}  // namespace curf::scene::detail
