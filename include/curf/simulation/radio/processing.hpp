// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host helpers that combine public model interfaces for simulation and processing.
 *
 * Everything here reads models only through ITimeline, IWaveform and
 * IArrayGeometry, so it works for any implementation, including one from
 * another plug-in. Results are value copies owned by the caller; nothing
 * borrows model storage. Setup code: these calls allocate and do no CUDA work.
 */
#pragma once
#include <curf/coordinates/array.hpp>
#include <curf/simulation/radio/definitions.hpp>

namespace curf::radio {
  /**
   * Read and check a timeline description: a known domain and link geometry,
   * positive sample count, axis step and carrier, finite axes, tx_loss >= 1,
   * nonnegative look-back and first window, a positive pri_s when uniform_pri,
   * and bounded/planned_windows consistent with total_windows(). Returns the
   * describe() error unchanged and invalid for an inconsistent description;
   * `out` is written only on success.
   */
  CURF_RADIO_EXPORT Status checked_description(const ITimeline& timeline,
                                               TimelineDescription& out) noexcept;

  /**
   * A bounded timeline's description plus its nominal window rows, indexed by
   * window - first_window: the nominal receive time (seconds from
   * collection_epoch), the nominal transmission ID and, for fd_stepped, the
   * scene reference point (flat [planned_windows, 3], scene meters).
   */
  struct TimelineRows : TimelineDescription {
    std::vector<double> pulse_times_s;
    std::vector<std::int64_t> transmission_ids;
    std::vector<double> srp_scene_m;
  };

  /**
   * Copy the rows through describe() and windows(). An unbounded timeline, or
   * one without windows or with more than INT32_MAX, returns not_supported;
   * allocation failure returns out_of_memory. `out` is written only on success.
   */
  CURF_RADIO_EXPORT Status timeline_rows(const ITimeline& timeline, TimelineRows& out) noexcept;

  /**
   * Host storage for transmit_history rows without poses. slice() views the
   * first `capacity` rows of every non-pose field; its count is the capacity,
   * ready to pass to ITimeline::transmit_history. Each field is the
   * TransmitSlice column of the same name; `time_s` is TxTime (s since
   * BlockHeader.epoch) and `kind` holds TxKind values.
   */
  struct TransmitRows {
    std::vector<std::int64_t> transmission_id;
    std::vector<std::uint32_t> transmitter_id, tx_config_id, waveform_id, beam_cmd_id,
        tx_pattern_id, tx_phase_ref_id;
    std::vector<std::uint8_t> kind;
    std::vector<double> time_s, carrier_hz;
    std::vector<float> peak_power_w;

    /**
     * Resize every field to `capacity` rows. A negative capacity returns
     * invalid; allocation failure returns out_of_memory instead of throwing.
     */
    CURF_RADIO_EXPORT Status reserve(std::int32_t capacity) noexcept;
    /** Host views of every field; valid until the next reserve() or destruction. */
    CURF_RADIO_EXPORT TransmitSlice slice() noexcept;
  };

  /**
   * The largest transmit_history row count of any block of `windows`
   * consecutive windows (or of the whole collection when it is shorter).
   * Without look-back that is `windows`; otherwise every block position of a
   * bounded timeline is queried, and positions whose look-back the timeline
   * cannot cover are skipped (a block there fails when it runs). row_limit
   * bounds each query. Nonpositive counts return invalid; look-back on an
   * unbounded timeline returns not_supported; when no position succeeds the
   * last query's error is returned.
   */
  CURF_RADIO_EXPORT Status maximum_history(const ITimeline& timeline,
                                           std::int32_t windows,
                                           std::int32_t row_limit,
                                           std::int32_t& out) noexcept;

  /**
   * The carrier of the first window's nominal transmission (TransmitSlice
   * carrier_hz), which narrowband receive steering uses: the timeline carrier,
   * or a dechirped ramp's RF frequency at the middle ADC sample. Returns
   * invalid when that transmission is absent from the window's history or its
   * carrier is not finite and positive; `hz` is written only on success.
   */
  CURF_RADIO_EXPORT Status nominal_carrier(const ITimeline& timeline, double& hz) noexcept;

  /**
   * Sizes and physical axes for one complete PD CPI. Compressed size is
   * receive samples minus waveform samples plus one, and range spacing is
   * c*dt/2. Doppler axes need uniform_pri and constant_carrier: the FFT size
   * is the next power of two, cropped to the declared zero bin, and velocity
   * spacing is -c/(2*carrier) times Doppler spacing for the
   * exp(-i*2*pi*f*delay) convention. Without them `doppler` is false and the
   * Doppler fields are zero. With a bistatic timeline (timeline.geometry) the
   * range fields are range sums, c*dt per bin, and the velocity spacing is the
   * range-rate sum, -c/carrier times the Doppler spacing.
   */
  struct PdProcessingAxes {
    TimelineDescription timeline{};  ///< The checked description the axes come from.
    /** waveform_samples: matched-filter length in receive samples. */
    std::int64_t waveform_samples = 0, compressed_samples = 0;
    /** doppler_zero_bin: index of zero Doppler on the cropped axis of planned_windows bins. */
    std::int64_t doppler_fft_samples = 0, doppler_zero_bin = 0;
    double sample_rate_hz = 0, prf_hz = 0;
    /** range_origin_m: range of compressed bin 0, measured from the waveform's sample origin. */
    double range_origin_m = 0, range_bin_spacing_m = 0;
    double doppler_bin_spacing_hz = 0, velocity_bin_spacing_mps = 0;
    bool doppler = false;
  };

  /**
   * Derive compression and, when the timeline allows it, Doppler metadata
   * from a bounded fast-time timeline of at least two windows and any pulsed
   * waveform (IWaveform::form ID zero). The whole waveform must fit the
   * receive window. An unbounded timeline returns not_supported; another
   * domain, fewer windows, a non-pulsed waveform or a waveform longer than the
   * window returns invalid. On failure output is unchanged.
   */
  CURF_RADIO_EXPORT Status pd_processing_axes(const ITimeline& timeline,
                                              const IWaveform& waveform,
                                              PdProcessingAxes& output) noexcept;

  /**
   * Read an array's body-frame RX element offsets and TX antenna offsets in
   * meters. maximum_elements bounds the RX count and the TX antenna count;
   * pattern IDs must be zero and beam-0 channel weights the identity. A TX
   * offset that is not finite or exceeds the float range returns invalid.
   * Both outputs stay unchanged on failure.
   */
  CURF_RADIO_EXPORT Status
  array_geometry(const IArrayGeometry& model,
                 std::int32_t maximum_elements,
                 std::vector<std::array<double, 3>>& receive_offsets_body_m,
                 std::vector<std::array<double, 3>>& transmit_offsets_body_m) noexcept;

}  // namespace curf::radio
