// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pulse compression (PC) and pulse-axis range-Doppler (RD) cores.
 *
 * The cores operate on caller-provided c64 tensors, not on a scene or radar
 * mode. PC filters [channel,pulse,sample] with an FFT matched filter built from
 * a supplied TX reference, optionally tapered; RD windows [batch,pulse,range]
 * with an unnormalized window (Hamming by default) and transforms the pulse
 * axis. Physical axes and receiver calibration belong to the stage adapters.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/tensor.hpp>
#include <curf/signal/data.hpp>
#include <curf/signal/taper.hpp>
#include <detail/curf_internal/dsp_export.hpp>
#include <span>

namespace curf::dsp {
  // Callers serialize calls on one object and keep other streams out of global
  // capture while it runs. Callers also order input producers before apply and
  // register consumers of the returned views.

  /** Distinguishes a created empty-batch handle from a fully planned transform. */
  enum class PcRdPlanDisposition : std::uint8_t {
    not_created = 0,
    planned = 1,
    created_unplanned = 2
  };

  /** c64 input [channel,pulse,sample] counts, the c64 TX reference length and
   * the taper on the TX reference samples (none by default). Counts are
   * processing sizes, not physical range or time units.
   */
  struct PcConfig {
    std::int64_t channels = 0, pulses = 0, samples = 0;
    std::int64_t waveform_length = 0;
    radio::Taper taper{};
  };
  /** c64 input [batch,pulse,range] counts and the pulse-axis window (Hamming
   * by default).
   */
  struct RdConfig {
    std::int64_t batches = 0, pulses = 0, ranges = 0;
    radio::Taper window{TaperFamily::hamming};
  };

  /** PC layouts, all c64. F = next_pow2(max(TX length, samples)). The result
   * is the slice [TX length - 1 : samples] of the F-point inverse, clamped to
   * [0, F). This is circular FFT filtering, not a full linear convolution.
   * result is a strided view of full_output and shares its lease.
   */
  struct PcShape {
    PcConfig config{};
    /** fft_length is F; fft_batch is channels * pulses, the row transforms per apply. */
    std::int64_t fft_length = 0, fft_batch = 0;
    /** First kept sample of the F-point inverse and the number of kept samples. */
    std::int64_t crop_begin = 0, crop_count = 0;
    /** The filter and its spectrum, both [F]. */
    TensorLayout filter_time{}, matched_spectrum{};
    /**
     * rx_pad, rx_fft and full_output are dense [channel,pulse,F]; result is
     * [channel,pulse,crop_count] with full_output's strides.
     */
    TensorLayout rx_pad{}, rx_fft{}, full_output{}, result{};
    std::size_t result_byte_offset = 0;  ///< Offset of result in full_output: crop_begin * 8.
  };
  /** RD layouts: an f32 window and c64 transforms. Pulse FFT length
   * F = next_pow2(pulses); transforms run on dense [batch,range,F] and the
   * fftshifted result lands in [batch,F,range]. result is the centered
   * pulses-row crop of that backing, with its strides.
   */
  struct RdShape {
    RdConfig config{};
    /**
     * fft_length is F; fft_batch is batches * ranges, the pulse transforms per apply;
     * crop_begin = (F - pulses) / 2 is the first kept row of full_output.
     */
    std::int64_t fft_length = 0, fft_batch = 0, crop_begin = 0;
    /** window is f32 [pulse]; windowed_permuted and fft_permuted are dense [batch,range,F]. */
    TensorLayout window{}, windowed_permuted{}, fft_permuted{};
    /** full_output is dense [batch,F,range]; result is [batch,pulse,range] with its strides. */
    TensorLayout full_output{}, result{};
    /** Offset of result in full_output: crop_begin * ranges * 8. */
    std::size_t result_byte_offset = 0;
  };
  /** Vendor plan state and work-area bytes. */
  struct PcRdPlanWorkspace {
    PcRdPlanDisposition disposition = PcRdPlanDisposition::not_created;
    std::size_t workspace_bytes = 0;
  };
  /** PC layouts plus the larger work area, shared serially by both plans,
   * and the taper's record over the TX reference length.
   */
  struct PcRequirements {
    PcShape shape{};
    /** filter_plan: the single F-point filter transform; row_plan: the batched row transforms. */
    PcRdPlanWorkspace filter_plan{}, row_plan{};
    std::size_t workspace_bytes = 0;  ///< Larger of the two plans' work areas; 0 needs none.
    TaperRecord taper{};
  };
  /** RD layouts, the pulse FFT's work-area requirement and the window's
   * record over the pulses.
   */
  struct RdRequirements {
    RdShape shape{};
    PcRdPlanWorkspace doppler_plan{};
    std::size_t workspace_bytes = 0;  ///< The pulse plan's work area; 0 needs none.
    TaperRecord window{};
  };
  /** Caller-owned CUDA or managed tensors with the exact dense layouts from
   * PcShape. Roles must not overlap.
   */
  struct PcStorage {
    Tensor filter_time{}, matched_spectrum{};
    /** workspace: dense rank-1 u8 of at least workspace_bytes, or empty when that is 0. */
    Tensor rx_pad{}, rx_fft{}, workspace{};
  };
  /** Caller-owned window, packed and FFT tensors and u8 work area. */
  struct RdStorage {
    /**
     * Dense layouts from RdShape; workspace is dense rank-1 u8 of at least workspace_bytes, or
     * empty when that is 0.
     */
    Tensor window{}, windowed_permuted{}, fft_permuted{}, workspace{};
  };

  /** Host-only shape check without CUDA or vendor setup; output is unchanged
   * on failure. Invalid counts return invalid_argument; an empty batch or a
   * transform length or batch beyond cuFFT's signed-int limit returns not_supported.
   */
  CURF_DSP_EXPORT Status describe_pc(const PcConfig& config, PcShape& output) noexcept;
  /** Host-only RD shape check; output is unchanged on failure. The cuFFT axis limits above apply.
   */
  CURF_DSP_EXPORT Status describe_rd(const RdConfig& config, RdShape& output) noexcept;
  class PulseCompression;
  class RangeDoppler;
  /**
   * Deferred release of one model's storage after its consumers finish. Bind
   * one unused model before plan, then bind copies of the pools that back its
   * fixed roles and TX before prepare. The SDK cannot verify which pool backs
   * which Tensor, so the caller must pass the right ones (at most ten). A bound
   * finish only completes the producer. After every consumer completes, call
   * drain before the caller collects or drains those pools. Keep this object
   * and its code loaded until then. A destroyed record that was not drained, or
   * that faulted, keeps its resources alive and reports it on stderr.
   * Binding twice, a second model or a pool list outside one to ten returns
   * invalid_argument.
   */
  class CURF_DSP_EXPORT PcRdRetirement {
   public:
    /** Empty object; bind allocates the shared retirement record. */
    PcRdRetirement() noexcept;
    /** CPU-only release; an undrained or faulted record is kept and reported. */
    ~PcRdRetirement() noexcept;
    PcRdRetirement(const PcRdRetirement&) = delete;
    PcRdRetirement& operator=(const PcRdRetirement&) = delete;
    PcRdRetirement(PcRdRetirement&&) = delete;
    PcRdRetirement& operator=(PcRdRetirement&&) = delete;
    /** Bind one unused PC model before it is planned. */
    Status bind(PulseCompression& model) noexcept;
    /** Bind one unused RD model instead; a record never owns both. */
    Status bind(RangeDoppler& model) noexcept;
    /** Keep the pools that back the model's roles; call once, before prepare. */
    Status bind_pools(std::span<const MemoryPool> pools) noexcept;
    /** Close and release the model after all consumers finish. The first fault
     * stops cleanup. This does not order caller content or consumers.
     */
    Status drain() noexcept;
    /** First recorded status, ok for an unbound record; CPU only. */
    Status last_status() const noexcept;

   private:
    struct State;
    State* state_ = nullptr;
    friend class PulseCompression;
    friend class RangeDoppler;
  };

  /** One pair of FFT plans over caller-provided storage. A second concurrent
   * call fails fast instead of blocking; callers still serialize lifetime and
   * capture. On a CUDA or vendor failure the object keeps every resource it
   * holds and reports the first error from then on. Bad arguments and call
   * order return invalid_argument; unsupported layouts or an active capture
   * return not_supported; storage that is too small returns work_limit.
   */
  class CURF_DSP_EXPORT PulseCompression {
   public:
    /** No CUDA state exists until plan. */
    PulseCompression() noexcept;
    /** Finish when possible; resources are leaked rather than freed unsafely. */
    ~PulseCompression() noexcept;
    PulseCompression(const PulseCompression&) = delete;
    PulseCompression& operator=(const PulseCompression&) = delete;
    PulseCompression(PulseCompression&&) = delete;
    PulseCompression& operator=(PulseCompression&&) = delete;
    /** Check the shape, keep this owning nondefault stream, compute the
     * taper's weights on the host and create plans with vendor
     * auto-allocation disabled. output is written on success.
     */
    Status plan(const PcConfig& config, const Stream& stream, PcRequirements& output) noexcept;
    /** Keep the storage and the rank-one c64 TX, build the conjugate-reversed
     * filter from the tapered TX, FFT it and warm the row transforms. The
     * stream is synchronized on success.
     */
    Status prepare(const Tensor& tx, const PcStorage& storage) noexcept;
    /** Rebuild the filter exactly as prepare does, from the TX tensor's
     * current content (rewritten on this stream, or completed), on the
     * stream and without a wait. For a new phase code at a re-arm.
     */
    Status rebuild_filter() noexcept;
    /** Pack the input, FFT, multiply by the filter, inverse FFT and scale by
     * 1/F and the fixed compression scale into the provided full_output.
     * result_view must start invalid and lease-free; success sets it to the
     * cropped view. All roles are checked and registered before work; success
     * does not mean the GPU has finished.
     */
    Status apply(const Tensor& input,
                 Tensor& full_output,
                 Tensor& result_view,
                 const Stream& stream) noexcept;
    /** Complete the producer. With a bound retirement record, plans and
     * tensors are released by its drain; otherwise they are released here
     * after synchronization. Capture or device refusals can be retried.
     */
    Status finish() noexcept;

   private:
    struct State;
    State* state_ = nullptr;
    PcRdRetirement::State* retirement_ = nullptr;
    bool finished_ = false;
    friend class PcRdRetirement;
  };

  /** Unnormalized window-weighted forward pulse FFT with fftshift and center
   * crop. Storage, fault and retirement rules match PulseCompression.
   */
  class CURF_DSP_EXPORT RangeDoppler {
   public:
    /** No CUDA state exists until plan. */
    RangeDoppler() noexcept;
    /** Finish when possible; resources are leaked rather than freed unsafely. */
    ~RangeDoppler() noexcept;
    RangeDoppler(const RangeDoppler&) = delete;
    RangeDoppler& operator=(const RangeDoppler&) = delete;
    RangeDoppler(RangeDoppler&&) = delete;
    RangeDoppler& operator=(RangeDoppler&&) = delete;
    /** Compute the window's weights on the host and create the pulse-axis
     * plan; output gets the layouts, work bytes and window record.
     */
    Status plan(const RdConfig& config, const Stream& stream, RdRequirements& output) noexcept;
    /** Keep the storage, fill the f32 window and run one warm-up transform;
     * the stream is synchronized on success.
     */
    Status prepare(const RdStorage& storage) noexcept;
    /** Window and pack [batch,pulse,range], forward FFT, then fftshift and
     * transpose into the provided [batch,F,range]. Success sets result_view
     * to the cropped view. Input, output and private roles must not overlap.
     */
    Status apply(const Tensor& input,
                 Tensor& full_output,
                 Tensor& result_view,
                 const Stream& stream) noexcept;
    /** Same retirement rules as PulseCompression::finish. */
    Status finish() noexcept;

   private:
    struct State;
    State* state_ = nullptr;
    PcRdRetirement::State* retirement_ = nullptr;
    bool finished_ = false;
    friend class PcRdRetirement;
  };
}  // namespace curf::dsp
