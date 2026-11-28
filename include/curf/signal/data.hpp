// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <curf/block_header.hpp>
#include <curf/coordinates/axes.hpp>
#include <curf/core/types.hpp>
#include <iterator>
#include <limits>
#include <string_view>
#include <type_traits>

namespace curf {
  /**
   * Amplitude window (taper) families. unreported means no stage described a
   * window; none is the absent range taper, which weighs every sample by one;
   * custom is a window given by its coefficients.
   */
  enum class TaperFamily : std::uint8_t {
    unreported = 0,
    none,
    rectangular,
    hann,
    hamming,
    blackman_harris,
    taylor,
    chebyshev,
    kaiser,
    blackman,
    custom
  };

  /** The configuration name of a family; empty for unreported or unknown. */
  constexpr std::string_view taper_family_name(TaperFamily family) noexcept {
    constexpr std::string_view names[] = {"",
                                          "none",
                                          "rectangular",
                                          "hann",
                                          "hamming",
                                          "blackman_harris",
                                          "taylor",
                                          "chebyshev",
                                          "kaiser",
                                          "blackman",
                                          "custom"};
    const auto index = static_cast<std::size_t>(family);
    return index < std::size(names) ? names[index] : std::string_view{};
  }

  /**
   * A window a stage applied while forming the data: its family, the
   * parameters that family takes (nbar and sidelobe_db for taylor,
   * sidelobe_db for chebyshev, beta for kaiser; zero otherwise, custom
   * included) and its gains over the N weights w it applied. coherent_gain is
   * sum(w) / N and enbw_bins the noise-equivalent bandwidth
   * N sum(w^2) / sum(w)^2, which is NaN when sum(w) is zero. The weights
   * themselves are not normalized. An unreported record is all zero; reserved
   * is always zero.
   */
  struct TaperRecord {
    TaperFamily family;
    std::uint8_t reserved[3];
    std::int32_t nbar;
    double sidelobe_db, beta, coherent_gain, enbw_bins;
  };
  static_assert(std::is_standard_layout_v<TaperRecord>);
  static_assert(std::is_trivially_copyable_v<TaperRecord>);
  static_assert(sizeof(TaperRecord) == 40);

  /**
   * Dense [channel, pulse, range] processing data. No IQ unit or physical
   * sample axis is implied. The payload is device memory or a host export and
   * is owned by the enclosing runtime message. range_taper is the window
   * applied along the range axis when the range bins were formed (the matched
   * filter's taper for pulse compression, the range FFT's window for FMCW),
   * carried unchanged by stages that keep them; it is unreported otherwise.
   * reserved is zero.
   */
  struct alignas(64) PulseArrayBlock {
    BlockHeader header;
    /** [channel, pulse, range] with header.window_count pulses; f32, f64, c64 or c128. */
    TensorView data;
    TaperRecord range_taper;
    std::uint8_t reserved[32];
  };
  static_assert(std::is_standard_layout_v<PulseArrayBlock>);
  static_assert(std::is_trivially_copyable_v<PulseArrayBlock>);
  static_assert(sizeof(PulseArrayBlock) == 256);
  static_assert(alignof(PulseArrayBlock) == 64);
  static_assert(offsetof(PulseArrayBlock, data) == 128);
  static_assert(offsetof(PulseArrayBlock, range_taper) == 184);

  /** BlockHeader::presence bit of a DetectionMapBlock that holds all four maps. */
  enum DetectionMapPresence : std::uint32_t { kDetectionMapsPresent = 1u << 0 };
  /**
   * Threshold arithmetic of a DetectionMapBlock's maps. CFAR publishes strict;
   * an input envelope (presence zero) must be inclusive.
   */
  enum class DetectionMapPolicy : std::uint8_t { inclusive = 0, strict = 1 };

  /**
   * Complete-CPI detection maps in [batch, Doppler, range] order. With presence
   * zero the block is an input envelope holding only rdmap; with
   * kDetectionMapsPresent it holds all four maps. power, noise_estimate and
   * rdmap_detects use the real precision that matches rdmap, and policy selects
   * their threshold arithmetic. tnow is opaque caller clock data.
   *
   * A CPI that spans several blocks yields one map, published on the block
   * that ends it. That map's header is the last block's (block_index,
   * window_begin and window_count describe that block alone), and tnow comes
   * from that block's epoch, while the maps hold all of the CPI's Doppler rows.
   *
   * doppler_window is the pulse-axis window the Doppler stage applied, and
   * range_taper the range-axis window from its input (see PulseArrayBlock);
   * either is unreported when no stage described it. CFAR passes both through.
   * reserved is zero.
   */
  struct alignas(64) DetectionMapBlock {
    BlockHeader header;
    /// @{
    /**
     * [B, D, R] maps. rdmap: the range-Doppler map, f32, f64, c64 or c128. power:
     * cell power. noise_estimate: the CFAR noise estimate (training-cell power
     * sum). rdmap_detects: the CFAR ratio power / (noise_estimate * alpha) where
     * it exceeds 1, else 0, so the detections are the cells above zero.
     */
    TensorView rdmap, power, noise_estimate, rdmap_detects;
    /// @}
    double tnow;  ///< opaque caller clock value, s; copied unchanged downstream
    DetectionMapPolicy policy;
    std::uint8_t reserved[7];
    TaperRecord doppler_window, range_taper;
  };
  static_assert(std::is_standard_layout_v<DetectionMapBlock>);
  static_assert(std::is_trivially_copyable_v<DetectionMapBlock>);
  static_assert(sizeof(DetectionMapBlock) == 448);
  static_assert(alignof(DetectionMapBlock) == 64);
  static_assert(offsetof(DetectionMapBlock, rdmap) == 128);
  static_assert(offsetof(DetectionMapBlock, power) == 184);
  static_assert(offsetof(DetectionMapBlock, noise_estimate) == 240);
  static_assert(offsetof(DetectionMapBlock, rdmap_detects) == 296);
  static_assert(offsetof(DetectionMapBlock, tnow) == 352);
  static_assert(offsetof(DetectionMapBlock, policy) == 360);
  static_assert(offsetof(DetectionMapBlock, doppler_window) == 368);
  static_assert(offsetof(DetectionMapBlock, range_taper) == 408);

  /**
   * Host detection rows in [batch, Doppler, range] index order. Rows with the
   * same nonnegative label form one cluster; label -1 is DBSCAN noise.
   * physical_coordinates rows are [range_m, doppler_hz, radial_velocity_mps]
   * on `axes`, the source map's axes; with bistatic axes the first and last
   * columns are the range sum and the range-rate sum.
   * All views, including empty ones, borrow the enclosing runtime message's
   * host tensors; retain that message to keep a view past the consumer call.
   * reserved is zero.
   */
  struct alignas(64) DetectionClustersBlock {
    BlockHeader header;
    /// @{
    /**
     * One row per detected cell. samples: i64 [rows, 3] bin indices. labels: i64
     * [rows]. weights: f32 [rows], power / noise_estimate of the cell.
     * noise_estimate: f32 [rows], the map's CFAR noise estimate. phase: f32
     * [rows], atan2 of the rdmap cell, rad. core_indices: i64 [cores], the rows
     * that are DBSCAN core points. physical_coordinates: f64 [rows, 3].
     */
    TensorView samples, labels, weights, noise_estimate, phase, core_indices, physical_coordinates;
    /// @}
    double tnow;                   ///< copied from the source map
    std::int64_t source_shape[3];  ///< [batch, Doppler, range] shape of the source map
    std::int64_t cluster_count;
    MapAxes axes;
    DetectionMapPolicy policy;  ///< the source map's policy
    std::uint8_t reserved[31];
  };
  static_assert(std::is_standard_layout_v<DetectionClustersBlock>);
  static_assert(std::is_trivially_copyable_v<DetectionClustersBlock>);
  static_assert(sizeof(DetectionClustersBlock) == 640);
  static_assert(alignof(DetectionClustersBlock) == 64);
  static_assert(offsetof(DetectionClustersBlock, samples) == 128);
  /** The sample axis of a signal or timeline (see TimelineDescription). */
  enum class Domain : std::uint8_t { fd_stepped, fast_time, dechirped, one_way };
  /** normalized also covers internal dimensionless dechirped FMCW samples. */
  enum class SampleUnit : std::uint8_t { sqrt_w, counts, volts, normalized };
  /**
   * Window order of a signal: physical, or FMCW loop-major for dechirped
   * samples with chirps_per_loop * loops windows.
   */
  enum class WindowOrder : std::uint8_t { physical, fmcw_loop_major };

  /**
   * Received-sample metadata. axis0 and axis_step describe the fast-time or
   * frequency coordinate, not processed range or Doppler bins. noise_power is
   * the declared sample variance in unit^2; it excludes deterministic DC and is
   * not a blanking mask. Physical synthesis uses a negative propagation phase
   * (phase_sgn = -1). reserved0 is zero.
   */
  struct alignas(64) SignalBlockHeader {  // host POD, 128 bytes
    ContractId contract;
    std::uint64_t block_index;
    std::uint32_t receiver_id;
    Domain domain;
    SampleUnit unit;
    DType dtype;               ///< c64 or ci16 (c128 only for reference solvers)
    WindowOrder window_order;  ///< fmcw_loop_major needs dechirped samples and both loop fields
    /// @{
    /** Data shape [Ch, W, S]. */
    std::int32_t n_ch, n_win, n_samp;
    /// @}
    std::uint32_t reserved1;  ///< explicit padding before the doubles
    double axis0;             ///< FD: first frequency, Hz; TD: first sample, s after window start
    double axis_step;         ///< FD: Δf, Hz; TD: 1 / fs, s
    double noise_power;       ///< per sample, in unit^2
    double nesz_m2;           ///< FD_STEPPED; NaN otherwise
    double cal_constant;      ///< radiometric constant, written to CPHD
    std::int8_t phase_sgn;    ///< always -1
    std::uint8_t reserved0[3];
    std::uint32_t chirps_per_loop;  ///< FMCW window layout; 0 otherwise
    std::uint32_t loops;            ///< FMCW loops, chirps_per_loop * loops = n_win; 0 otherwise
    std::uint8_t reserved[36];      ///< explicit padding to 128 bytes
  };

  /**
   * Dense complex receive data [channel, window, sample] and its units.
   * Processing stages preserve or explicitly transform the header; fast-time
   * and dechirped samples are not calibrated range bins.
   */
  struct SignalBlock {
    SignalBlockHeader header;
    TensorView data;  ///< [Ch, W, S], dense row-major, 256-byte aligned
  };

  /** Half-open time interval [begin_s, end_s) in seconds on a receive window's sample axis. */
  struct TimeInterval {
    double begin_s = 0, end_s = 0;
  };

  /**
   * Composition-time statistics of one received signal stream, the same for
   * every block. Synthesis describes its noise-free output; each receiver
   * effect transforms the description of its input (IReceiverEffect::describe),
   * and downstream stages read it from their input port instead of binding the
   * receiver models.
   */
  struct SignalDescription {
    /// @{
    /** Sample axis, unit and dtype, as in the stream's SignalBlockHeader. */
    Domain domain = Domain::fast_time;
    SampleUnit unit = SampleUnit::sqrt_w;
    DType dtype = DType::c64;
    /// @}
    /**
     * Complex noise variance of one unblanked sample, unit^2, DC excluded. A
     * closed receive gate keeps its noise. Equals SignalBlockHeader::noise_power.
     */
    double noise_power = 0;
    /**
     * Bandwidth, Hz, that turns a white noise density N0 into the sample
     * variance N0 * noise_bandwidth_hz. Set by FD synthesis (sample count over
     * waveform energy). In the time domains synthesis leaves it zero and a
     * thermal-noise effect records the bandwidth it used (the sample rate for
     * RMS noise, which is white per sample); a receiver filter replaces it
     * with its equivalent noise bandwidth.
     */
    double noise_bandwidth_hz = 0;
    /**
     * Sample rate, Hz, of the window's sample axis (1 / axis step). Set by
     * synthesis in the fast-time and dechirped domains; zero in stepped FD.
     * Receiver effects pass it through unchanged. Finite and nonnegative.
     */
    double sample_rate_hz = 0;
    /**
     * Quantization step (LSB) of every sample, per quadrature, in the
     * stream's unit; zero for continuous samples. Set only by an ADC effect.
     * Finite and nonnegative.
     */
    double quantization_step = 0;
    /// @{
    /**
     * Physical stepped-FD synthesis (a waveform with a spectrum) stores
     * A * W(f_RF - fc) / Tref in sqrt(W): fd_fourier_scale_s is Tref =
     * sqrt(E / (N * df)) and fd_noise_interval_s the orthogonal noise
     * interval 1 / df. Both are zero in the time domains and for ideal FD.
     */
    double fd_fourier_scale_s = 0, fd_noise_interval_s = 0;
    /// @}
    /** The noise is circular: I and Q have equal variance and no correlation. */
    bool proper_noise = true;
    /**
     * Every linear map applied so far is complex-linear (a gain or phase), so
     * I and Q stay balanced and in quadrature. IQ imbalance clears it.
     */
    bool complex_linear = true;
    /** No deterministic DC offset has been added. */
    bool dc_free = true;
    /// @{
    /**
     * Receive gate: when gate_enabled, incident signal outside gate_s was
     * zeroed before any noise was added. Seconds from the receive-window
     * reference (receive time, or the LO start for dechirped samples).
     */
    bool gate_enabled = false;
    TimeInterval gate_s{};
    /// @}
    /// @{
    /**
     * blank_count sorted, disjoint hard-blank intervals whose samples are
     * exactly zero. Borrowed from the effect model, which the pipeline keeps
     * alive.
     */
    const TimeInterval* blanks_s = nullptr;
    std::size_t blank_count = 0;
    /// @}
    /**
     * The collection's transmit and receive geometry (the timeline's). Set by
     * synthesis; receiver effects pass it through, and an effect that models
     * a monostatic delay law (STC) refuses bistatic streams.
     */
    LinkGeometry geometry = LinkGeometry::monostatic;
  };

  /**
   * Processed products have their own contract. The raw SignalBlock metadata
   * stays in source_signal; an image is not raw IQ.
   */
  enum class RasterKind : std::uint8_t { sar_image };
  /** Unit of raster sample values. */
  enum class RasterValueUnit : std::uint8_t { sqrt_w, counts, volts, normalized, sqrt_m2 };
  /** Phase reference of raster values: each pixel is refocused to its own position. */
  enum class RasterPhaseReference : std::uint8_t { pixel_refocused };
  /** Window along a raster axis: rectangular or explicit weights. */
  enum class RasterWindow : std::uint8_t { rectangular, explicit_weights };

  /**
   * Windows, FFT lengths and scales already used to form the image. This
   * records how the product was made; consumers must not apply these scales
   * again. Explicit window arrays live in the enclosing ComplexRasterBlock.
   * The X window precedes the image transform; the Y window spans the
   * complete planned pulse collection. reserved is zero.
   */
  struct RasterProcessing {
    /// @{
    /**
     * Source transform lengths along X and Y, independent of the image grid
     * size; 0 when no FFT was applied along that axis.
     */
    std::int32_t fft_length_x, fft_length_y;
    /// @}
    /// @{
    /**
     * Source input lengths. For physical TD SAR, X is the native sample count
     * Ns with a rectangular window, fft_length_x >= Ns and fft_scale_x = 1;
     * the SAR reference's RF/matched weights are not this window.
     */
    std::int32_t window_length_x, window_length_y;
    /// @}
    /// @{
    /** X and Y window forms; explicit weights are in ComplexRasterBlock::window_x and window_y. */
    RasterWindow window_x, window_y;
    /// @}
    std::uint8_t reserved[6];
    /// @{
    /**
     * Positive scale factors already applied: to the X and Y FFTs (1 when that
     * FFT length is 0) and to the sum over the collection's windows.
     */
    double fft_scale_x, fft_scale_y, sum_scale;
    /// @}
    char normalization_id[64];  ///< bounded identifier from the frozen configuration
  };

  /**
   * One complex SAR image [channel, Y, X] with its physical axes and full
   * collection provenance. X and Y are image-plane scene axes in meters.
   * source_signal keeps the raw input
   * convention only. complete = 1 means every planned collection window
   * contributed. Tensor and pinned metadata owners must outlive all downstream
   * use, GPU work included. The reserved bytes are zero.
   */
  struct alignas(64) ComplexRasterBlock {
    BlockHeader header;
    SignalBlockHeader source_signal;
    std::uint64_t collection_id;
    Epoch collection_epoch;  ///< time origin of source_time_s
    std::int64_t collection_first_window;
    /// @{
    /** Planned windows of the collection, and how many of them have contributed so far. */
    std::int32_t collection_windows, contributing_windows;
    /// @}
    /// @{
    /** Shape [Ch, Y, X] of data; all > 0. */
    std::int32_t n_ch, n_y, n_x;
    /// @}
    RasterKind kind;                       ///< product kind
    RasterValueUnit unit;                  ///< unit of the data values
    RasterPhaseReference phase_reference;  ///< phase convention of the data values
    DType dtype;                           ///< c64
    std::uint8_t complete;  ///< only 0/1; 1 requires every planned window to have contributed
    std::uint8_t reserved0[7];
    SceneFrameInfo frame;
    /// @{
    /** Run-level transmit and receive phase reference IDs (PhaseReference::id). */
    std::uint32_t tx_phase_ref_id, rx_phase_ref_id;
    /// @}
    double grid_origin_scene[3];  ///< m; image-plane origin, scene frame
    /// @{
    /** Orthonormal image-plane X and Y directions, scene frame. */
    double grid_x_direction[3], grid_y_direction[3];
    /// @}
    /// @{
    /** Physical X and Y axes, with n_x and n_y values. */
    RasterAxis axis_x, axis_y;
    /// @}
    RasterProcessing processing;
    double noise_power;  ///< noise variance of every pixel, in the value unit squared; finite, >= 0
    TensorView data;     ///< c64 [Ch,Y,X], CUDA internally; pinned for host export
    TensorView source_window_index;     ///< i64 [collection_windows], host_pinned
    TensorView source_transmission_id;  ///< i64 [collection_windows], host_pinned
    TensorView source_time_s;           ///< f64 [collection_windows], relative to collection_epoch
    TensorView source_srp;              ///< f64 [collection_windows,3]
    /// @{
    /**
     * f64 [processing.window_length_x] and [processing.window_length_y], host_pinned;
     * present only when processing.window_x or window_y is explicit_weights.
     */
    TensorView window_x, window_y;
    /// @}
    std::uint8_t reserved1[32];
  };
  static_assert(std::is_standard_layout_v<ComplexRasterBlock>);
  static_assert(std::is_trivially_copyable_v<ComplexRasterBlock>);
}  // namespace curf
