// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FMCW range and Doppler FFT on caller-provided CUDA tensors.
 *
 * The FMCW processing stages use this core. It windows the
 * input, runs a cuFFT C2C transform with orthonormal scaling and, for
 * Doppler, applies fftshift. The caller allocates all storage.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <curf/core/tensor.hpp>
#include <detail/curf_internal/dsp_export.hpp>
#include <span>

namespace curf::dsp {
  /**
   * A typed, strided view of a CUDA Tensor. It holds a copy of the Tensor,
   * so it keeps the allocation alive. A default view is invalid; metadata
   * is fixed once a factory succeeds.
   */
  class CURF_DSP_EXPORT FmcwFftView {
   public:
    FmcwFftView() noexcept = default;

    /**
     * View the Tensor with its own shape and strides. Accepts f16, f32, c64,
     * boolean, i8, i16, u8 or u16 at rank 1-5 with positive axes. output must
     * be invalid and is changed only on success. Host storage returns
     * not_supported.
     */
    static Status from_tensor(const Tensor& backing, FmcwFftView& output) noexcept;

    /**
     * Strides and origin are signed element counts relative to
     * backing.data(); zero and negative strides are allowed. Every addressed
     * element must lie inside the backing lease's requested bytes and be
     * naturally aligned. output must be invalid and changes only on success;
     * mismatched ranks, an unsupported dtype or an out-of-bounds element
     * returns invalid_argument.
     */
    static Status create(const Tensor& backing,
                         std::span<const std::int64_t> shape,
                         std::span<const std::int64_t> strides,
                         std::int64_t origin_elements,
                         FmcwFftView& output) noexcept;

    /** True once a factory succeeded. */
    bool valid() const noexcept { return backing_.valid(); }
    /** The viewed Tensor, which this view keeps alive. */
    const Tensor& backing() const noexcept { return backing_; }
    /** Element strides may be zero or negative. */
    const TensorLayout& layout() const noexcept { return layout_; }
    /** Offset of logical element zero from backing.data(), in elements. */
    std::int64_t origin_elements() const noexcept { return origin_elements_; }
    /** Element type of the backing Tensor. */
    DType dtype() const noexcept { return backing_.dtype(); }

   private:
    Tensor backing_{};
    TensorLayout layout_{};
    std::int64_t origin_elements_ = 0;
  };

  /** Range transforms fast-time samples; Doppler transforms chirps. */
  enum class FmcwFftMode : std::uint8_t { range = 0, doppler = 1 };

  /**
   * default_hamming writes Hamming coefficients into the window; supplied
   * uses the caller's f32 coefficients. Both use shared coherent-gain normalization.
   * supplied_as_given uses the caller's f32 coefficients unchanged.
   */
  enum class FmcwWindowMode : std::uint8_t {
    default_hamming = 0,
    supplied = 1,
    supplied_as_given = 2
  };

  /**
   * Plan counts plus the actual input shape. FFT lengths are used as given
   * (no rounding to a power of two).
   */
  struct FmcwFftConfig {
    FmcwFftMode mode = FmcwFftMode::range;
    DType input_dtype = DType::c64;  ///< f16/f32/c64/boolean/i8/i16/u8/u16; output is c64.
    std::uint8_t input_rank = 0;     ///< Used axes of input_shape: 1-5 for Range, 3 for Doppler.
    std::array<std::int64_t, kMaxTensorRank> input_shape{};  ///< Unused axes are zero.
    std::int64_t num_rx_channels = 0, total_chirps = 0;
    /**
     * Range: adc_samples_per_chirp and nfft_range positive, nfft_doppler 0.
     * Doppler: nfft_range and nfft_doppler positive, adc_samples_per_chirp 0.
     */
    std::int64_t adc_samples_per_chirp = 0, nfft_range = 0, nfft_doppler = 0;
    FmcwWindowMode window_mode = FmcwWindowMode::default_hamming;
    /**
     * Coefficient count W. default_hamming needs W equal to the source length
     * (ADC samples or chirps); a supplied window may also broadcast (W or
     * the source length is 1).
     */
    std::int64_t window_length = 0;
  };

  /**
   * Layouts derived from a config. windowed describes the windowed input
   * (f32, or c64 for c64 input) but is never allocated. The legacy f32[1]
   * mean slot now stores private uint32 normalization flags;
   * packed is the c64 FFT input with the transformed axis last. fft (Doppler
   * only) has the packed shape. physical_output is the dense c64 output and
   * result the layout returned to the caller.
   */
  struct FmcwFftShape {
    FmcwFftConfig config{};  ///< The described config.
    /**
     * source_length: input samples per transform before crop or zero-pad (ADC samples for
     * Range, chirps for Doppler). fft_length: F, the transform length. fft_batch: transforms per
     * apply, RX * chirps (Range) or RX * nfft_range (Doppler).
     */
    std::int64_t source_length = 0, fft_length = 0, fft_batch = 0;
    /** input: the configured input; window: f32 [W]. */
    TensorLayout input{}, window{}, windowed{};
    TensorLayout mean{}, packed{}, fft{}, physical_output{}, result{};
  };

  /** How far cuFFT plan creation got; a created plan must still be destroyed. */
  enum class FmcwFftPlanDisposition : std::uint8_t {
    not_created = 0,
    planned = 1,
    created_unplanned = 2
  };

  /** cuFFT's estimated workspace and the final planned workspace, in bytes. */
  struct FmcwFftPlanWorkspace {
    FmcwFftPlanDisposition disposition = FmcwFftPlanDisposition::not_created;
    bool has_estimate = false;  ///< True once estimate_bytes holds cuFFT's estimate.
    std::size_t estimate_bytes = 0, workspace_bytes = 0;
  };

  /** Planned layouts, cuFFT workspace and the storage the caller allocates. */
  struct FmcwFftRequirements {
    FmcwFftShape shape{};
    FmcwFftPlanWorkspace fft_plan{};  ///< cuFFT plan progress and workspace sizes.
    /**
     * fixed_storage_bytes: mean + packed + fft. The window, input and output are
     * separate caller tensors and are not counted. workspace_bytes: the planned cuFFT
     * workspace, the minimum size of FmcwFftStorage::workspace.
     */
    std::size_t fixed_storage_bytes = 0, workspace_bytes = 0;
  };

  /**
   * Caller-allocated storage; prepare keeps copies of these Tensors. Each
   * used role must exactly match its planned dense dtype and shape. fft must
   * be empty for Range. workspace is dense rank-1 u8 with at least the
   * planned bytes, or empty when none are needed.
   */
  struct FmcwFftStorage {
    Tensor mean{}, packed{}, fft{}, workspace{};
  };

  /**
   * Compute the layouts for a config on the CPU (no allocation or CUDA).
   * Range accepts rank 1-5: ranks 1-2 are left-padded to rank 3 and leading
   * axes are kept. Doppler accepts rank 3 [channel, chirp, range] and moves
   * chirps last. The last axis broadcasts against the [1, 1, W] window; the
   * product of the other axes must equal RX * chirps (Range) or
   * RX * nfft_range (Doppler). A source longer than the FFT is cropped and a
   * shorter one zero-padded. Range output is dense [..., F]. Doppler output
   * is dense [a, q, D] and result is its [a, D, q] view with element strides
   * [q * D, 1, D]. A config outside these rules returns invalid_argument;
   * output changes only on success.
   */
  CURF_DSP_EXPORT Status describe_fmcw_fft(const FmcwFftConfig& config,
                                           FmcwFftShape& output) noexcept;

  /**
   * FMCW range/Doppler FFT on caller storage. Call plan, prepare, then apply
   * any number of times, then finish.
   *
   * Status codes:
   *   invalid_argument: bad config, view, storage, alias, stream or call order.
   *   not_supported: host storage or an actively capturing stream (retryable).
   *   work_limit: workspace too small, or another thread holds the model.
   *   out_of_memory: a host allocation failed, or cuFFT reported CUFFT_ALLOC_FAILED.
   *   cuda_error: any other CUDA or cuFFT failure.
   *   internal: a broken internal invariant.
   * A CUDA or cuFFT fault is sticky: every later call returns it, and the
   * model keeps all its tensors and stream alive and makes no more CUDA
   * calls. Stream capture is not supported. Callers serialize use of one model.
   */
  class CURF_DSP_EXPORT FmcwFft {
   public:
    /**
     * Allocates host state only; no CUDA work. An allocation failure surfaces
     * as out_of_memory from every call.
     */
    FmcwFft() noexcept;
    /**
     * Calls finish. If finish fails, the state is leaked so in-flight work
     * keeps its owners.
     */
    ~FmcwFft() noexcept;
    FmcwFft(const FmcwFft&) = delete;
    FmcwFft& operator=(const FmcwFft&) = delete;
    FmcwFft(FmcwFft&&) = delete;
    FmcwFft& operator=(FmcwFft&&) = delete;

    /**
     * Create the cuFFT plan on this owned, non-default stream, with cuFFT
     * auto-allocation off. output reports the storage and workspace the
     * caller must allocate. Planning twice is invalid_argument.
     */
    Status plan(const FmcwFftConfig& config,
                const Stream& stream,
                FmcwFftRequirements& output) noexcept;

    /**
     * Bind storage and the window, then enqueue window initialization:
     * default_hamming writes the coefficients, and it and supplied divide the
     * window in place using a double-precision reduction (no epsilon). Zero/nonfinite
     * denominators or unrepresentable normalized coefficients mark the entire window
     * NaN, so later transforms propagate an invalid spectrum instead of valid zeros.
     * Status success reports submission, not finite numerical output. The existing
     * mean slot stores private normalization flags. supplied_as_given leaves the window as it is.
     * The window must be rank-1 f32 with W elements; for default_hamming with W > 1 its stride must
     * be nonzero. The window is kept, not copied, and is written despite the const descriptor. All
     * spans must be disjoint. Asynchronous; preparing twice is invalid_argument.
     */
    Status prepare(const FmcwFftView& writable_window, const FmcwFftStorage& storage) noexcept;

    /**
     * Enqueue one transform. input must match the planned dtype and shape;
     * its strides may change per call. The window's current contents are
     * read each time. Steps: window, crop or zero-pad to F, forward FFT,
     * divide by sqrt(F); Doppler then applies fftshift (roll by D/2).
     * Real inputs are converted to f32 before the window multiply; boolean
     * bytes read as 0 or 1 (any nonzero byte is true). physical_output must
     * be the planned dense Tensor; result_view must be empty and is set to
     * the output's result layout on success. Writes may not overlap the
     * input or window. stream must be the planned stream on the current
     * device. The caller orders producers and consumers on that stream.
     */
    Status apply(const FmcwFftView& input,
                 Tensor& physical_output,
                 Tensor& result_view,
                 const Stream& stream) noexcept;

    /**
     * Record a failure from outside this object (for example a failed copy) as its first
     * fault and return the recorded fault. Makes no CUDA call and keeps the prepared storage
     * alive. An ok status records nothing and is returned unchanged.
     */
    Status record_external_failure(Status status) noexcept;

    /**
     * Synchronize the stream, destroy the plan and release the stored
     * tensors and stream. Repeating it after success is a no-op. Output
     * tensors stay with the caller.
     */
    Status finish() noexcept;

    /**
     * The sticky fault, if any; out_of_memory when construction could not
     * allocate the host state. This does not wait for GPU work.
     */
    Status last_status() const noexcept;

   private:
    struct State;
    State* state_ = nullptr;
  };
}  // namespace curf::dsp
