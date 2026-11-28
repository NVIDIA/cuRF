// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Timeline rows, transmit-history sizing, PD axes and array geometry through interfaces.
 *
 * Processing stages call these during composition so their sizes and axes
 * agree with the simulated signal for any timeline, waveform and array
 * implementation. Host code; results are copies.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <curf/core/constants.hpp>
#include <curf/simulation/radio/processing.hpp>
#include <limits>
#include <new>

namespace curf::radio {
  namespace {
    // A dense rank-1 (width 0) or rank-2 host view of caller storage.
    template <class T>
    TensorView host_view(T* data, DType dtype, std::int64_t rows, std::int64_t width = 0) noexcept {
      return {data,
              dtype,
              Device::host,
              static_cast<std::uint8_t>(width ? 2 : 1),
              0,
              -1,
              {rows, width, 0, 0, 0}};
    }

    // Window rows are copied in chunks of at most this many windows.
    constexpr std::int32_t kWindowChunk = 512;
  }  // namespace

  Status checked_description(const ITimeline& timeline, TimelineDescription& out) noexcept {
    TimelineDescription value{};
    const Status status = timeline.describe(value);
    if (!is_ok(status)) return status;
    const bool known_domain = value.domain == Domain::fast_time ||
                              value.domain == Domain::fd_stepped ||
                              value.domain == Domain::dechirped;
    if (!known_domain || value.sample_count < 1 || !std::isfinite(value.axis0) ||
        !std::isfinite(value.axis_step) || value.axis_step <= 0 ||
        !std::isfinite(value.carrier_hz) || value.carrier_hz <= 0 || value.first_window < 0 ||
        value.bounded != (value.planned_windows >= 0) ||
        value.planned_windows != timeline.total_windows() ||
        (value.bounded && value.first_window > INT64_MAX - value.planned_windows) ||
        !std::isfinite(value.lookback_s) || value.lookback_s < 0 || !std::isfinite(value.tx_loss) ||
        value.tx_loss < 1 || value.ddm_transmitters < 0 || value.ddm_transmitters > 64 ||
        value.ddm_history_ramps < 0 || (!value.ddm_transmitters && value.ddm_history_ramps != 0) ||
        (value.ddm_transmitters && (value.domain != Domain::dechirped || !value.bounded)) ||
        (value.uniform_pri && (!std::isfinite(value.pri_s) || value.pri_s <= 0)) ||
        (value.geometry != LinkGeometry::monostatic && value.geometry != LinkGeometry::bistatic))
      return invalid("timeline description is invalid or inconsistent");
    out = value;
    return success();
  }

  Status timeline_rows(const ITimeline& timeline, TimelineRows& out) noexcept {
    TimelineDescription description{};
    Status status = checked_description(timeline, description);
    if (!is_ok(status)) return status;
    if (!description.bounded || description.planned_windows < 1 ||
        description.planned_windows > std::numeric_limits<std::int32_t>::max())
      return failure(StatusCode::not_supported,
                     "timeline rows need a bounded timeline (bounded) with a window");

    const bool stepped_fd = description.domain == Domain::fd_stepped;
    const auto planned = static_cast<std::size_t>(description.planned_windows);
    TimelineRows value{};
    static_cast<TimelineDescription&>(value) = description;
    try {
      value.pulse_times_s.resize(planned);
      value.transmission_ids.resize(planned);
      if (stepped_fd) value.srp_scene_m.resize(3 * planned);

      // Scratch for one chunk of window rows.
      std::vector<double> times(kWindowChunk), sc0(kWindowChunk), scss(kWindowChunk),
          srp(stepped_fd ? 3 * kWindowChunk : 0), afdop(kWindowChunk), afrr1(kWindowChunk),
          afrr2(kWindowChunk), toa1(kWindowChunk), toa2(kWindowChunk), tropo(kWindowChunk);
      std::vector<std::int64_t> nominal(kWindowChunk);
      std::vector<std::uint32_t> beam(kWindowChunk), phase(kWindowChunk);
      for (std::size_t first = 0; first < planned; first += kWindowChunk) {
        const auto count =
            static_cast<std::int32_t>(std::min<std::size_t>(kWindowChunk, planned - first));
        Windows windows{};
        windows.NominalTx = host_view(nominal.data(), DType::i64, count);
        windows.RcvTime = host_view(times.data(), DType::f64, count);
        windows.SC0 = host_view(sc0.data(), DType::f64, count);
        windows.SCSS = host_view(scss.data(), DType::f64, count);
        windows.RxBeamId = host_view(beam.data(), DType::u32, count);
        windows.RxPhaseRefId = host_view(phase.data(), DType::u32, count);
        WindowSar sar{};
        if (stepped_fd) {
          sar.SRPPos = host_view(srp.data(), DType::f64, count, 3);
          sar.aFDOP = host_view(afdop.data(), DType::f64, count);
          sar.aFRR1 = host_view(afrr1.data(), DType::f64, count);
          sar.aFRR2 = host_view(afrr2.data(), DType::f64, count);
          sar.TOA1 = host_view(toa1.data(), DType::f64, count);
          sar.TOA2 = host_view(toa2.data(), DType::f64, count);
          sar.TDTropoSRP = host_view(tropo.data(), DType::f64, count);
        }
        status = timeline.windows(description.first_window + static_cast<std::int64_t>(first),
                                  count,
                                  description.collection_epoch,
                                  windows,
                                  sar);
        if (!is_ok(status)) return status;
        const auto offset = static_cast<std::ptrdiff_t>(first);
        std::copy_n(times.begin(), count, value.pulse_times_s.begin() + offset);
        std::copy_n(nominal.begin(), count, value.transmission_ids.begin() + offset);
        if (stepped_fd) std::copy_n(srp.begin(), 3 * count, value.srp_scene_m.begin() + 3 * offset);
      }
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "timeline row allocation failed");
    }
    out = std::move(value);
    return success();
  }

  Status TransmitRows::reserve(std::int32_t capacity) noexcept {
    if (capacity < 0) return invalid("transmit row capacity is negative");
    const auto rows = static_cast<std::size_t>(capacity);
    try {
      transmission_id.resize(rows);
      for (std::vector<std::uint32_t>* field : {&transmitter_id,
                                                &tx_config_id,
                                                &waveform_id,
                                                &beam_cmd_id,
                                                &tx_pattern_id,
                                                &tx_phase_ref_id})
        field->resize(rows);
      kind.resize(rows);
      time_s.resize(rows);
      carrier_hz.resize(rows);
      peak_power_w.resize(rows);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "transmit row allocation failed");
    }
    return success();
  }

  TransmitSlice TransmitRows::slice() noexcept {
    const auto rows = static_cast<std::int64_t>(transmission_id.size());
    TransmitSlice value{};
    value.count = static_cast<std::int32_t>(rows);
    value.transmission_id = host_view(transmission_id.data(), DType::i64, rows);
    value.transmitter_id = host_view(transmitter_id.data(), DType::u32, rows);
    value.kind = host_view(kind.data(), DType::u8, rows);
    value.TxTime = host_view(time_s.data(), DType::f64, rows);
    value.tx_config_id = host_view(tx_config_id.data(), DType::u32, rows);
    value.waveform_id = host_view(waveform_id.data(), DType::u32, rows);
    value.beam_cmd_id = host_view(beam_cmd_id.data(), DType::u32, rows);
    value.tx_pattern_id = host_view(tx_pattern_id.data(), DType::u32, rows);
    value.tx_phase_ref_id = host_view(tx_phase_ref_id.data(), DType::u32, rows);
    value.carrier_hz = host_view(carrier_hz.data(), DType::f64, rows);
    value.peak_power_w = host_view(peak_power_w.data(), DType::f32, rows);
    return value;
  }

  Status maximum_history(const ITimeline& timeline,
                         std::int32_t windows,
                         std::int32_t row_limit,
                         std::int32_t& out) noexcept {
    TimelineDescription description{};
    Status status = checked_description(timeline, description);
    if (!is_ok(status)) return status;
    if (windows < 1 || row_limit < 1) return invalid("history sizing needs positive counts");
    if (description.ddm_transmitters) {
      const auto block =
          static_cast<std::int32_t>(std::min<std::int64_t>(windows, description.planned_windows));
      if (block < 1) return invalid("DDM history sizing needs at least one window");
      // The last full block has the largest contiguous ramp look-back.
      const std::int64_t first = description.first_window + description.planned_windows - block;
      std::int32_t count = 0;
      status = timeline.transmit_count(first, block, count);
      if (!is_ok(status)) return status;
      if (count > row_limit) return work_limit("DDM block exceeds the transmit-row limit");
      out = count;
      return success();
    }
    if (description.lookback_s == 0) {
      out = windows;
      return success();
    }
    if (!description.bounded || description.planned_windows < 1)
      return failure(StatusCode::not_supported,
                     "look-back sizing needs a bounded timeline (bounded) with a window");

    TransmitRows rows;
    status = rows.reserve(row_limit);
    if (!is_ok(status)) return status;
    const std::int64_t block = std::min<std::int64_t>(windows, description.planned_windows);
    const std::int64_t last_first = description.first_window + description.planned_windows - block;
    std::int32_t largest = -1;
    status = invalid("timeline history has no receive window");
    for (std::int64_t first = description.first_window; first <= last_first; ++first) {
      TransmitSlice slice = rows.slice();
      status = timeline.transmit_history(first,
                                         static_cast<std::int32_t>(block),
                                         description.collection_epoch,
                                         slice);
      if (is_ok(status)) largest = std::max(largest, slice.count);
    }
    if (largest < 0) return status;
    out = largest;
    return success();
  }

  Status nominal_carrier(const ITimeline& timeline, double& hz) noexcept {
    TimelineDescription description{};
    Status status = checked_description(timeline, description);
    if (!is_ok(status)) return status;

    std::int64_t nominal = 0;
    double time_s = 0, sc0 = 0, scss = 0;
    std::uint32_t beam = 0, phase = 0;
    Windows windows{};
    windows.NominalTx = host_view(&nominal, DType::i64, 1);
    windows.RcvTime = host_view(&time_s, DType::f64, 1);
    windows.SC0 = host_view(&sc0, DType::f64, 1);
    windows.SCSS = host_view(&scss, DType::f64, 1);
    windows.RxBeamId = host_view(&beam, DType::u32, 1);
    windows.RxPhaseRefId = host_view(&phase, DType::u32, 1);
    // A stepped-FD window also reports its SAR rows.
    double srp[3]{}, sar_values[6]{};
    WindowSar sar{};
    if (description.domain == Domain::fd_stepped) {
      sar.SRPPos = host_view(srp, DType::f64, 1, 3);
      double* value = sar_values;
      for (TensorView* field :
           {&sar.aFDOP, &sar.aFRR1, &sar.aFRR2, &sar.TOA1, &sar.TOA2, &sar.TDTropoSRP})
        *field = host_view(value++, DType::f64, 1);
    }
    status =
        timeline.windows(description.first_window, 1, description.collection_epoch, windows, sar);
    if (!is_ok(status)) return status;

    std::int32_t capacity = 0;
    status = maximum_history(timeline, 1, 1 << 16, capacity);
    TransmitRows rows;
    if (is_ok(status)) status = rows.reserve(capacity);
    TransmitSlice slice = rows.slice();
    if (is_ok(status))
      status = timeline.transmit_history(description.first_window,
                                         1,
                                         description.collection_epoch,
                                         slice);
    if (!is_ok(status)) return status;
    for (std::int32_t row = 0; row < slice.count; ++row)
      if (rows.transmission_id[row] == nominal) {
        const double carrier = rows.carrier_hz[row];
        if (!std::isfinite(carrier) || carrier <= 0)
          return invalid("nominal transmission carrier is invalid");
        hz = carrier;
        return success();
      }
    return invalid("the first window's nominal transmission is absent from its history");
  }

  // Requires a bounded fast-time timeline with at least two windows and a
  // pulsed (not ideal-FD or FMCW) waveform. Output is written only on success.
  Status pd_processing_axes(const ITimeline& timeline,
                            const IWaveform& waveform,
                            PdProcessingAxes& output) noexcept {
    PdProcessingAxes value{};
    WaveformForm pulse{};
    Status status = checked_description(timeline, value.timeline);
    if (is_ok(status)) status = waveform.form(0, pulse);
    if (!is_ok(status)) return status;

    const TimelineDescription& timing = value.timeline;
    if (!timing.bounded)
      return failure(StatusCode::not_supported,
                     "PD processing needs a bounded timeline (bounded) for its CPI");
    if (timing.domain != Domain::fast_time || timing.planned_windows < 2 ||
        timing.planned_windows > std::numeric_limits<std::int32_t>::max() ||
        pulse.family == WaveformFamily::ideal_fd || pulse.family >= WaveformFamily::fmcw ||
        !std::isfinite(pulse.sample_origin_s) || !std::isfinite(pulse.support_end_s))
      return invalid("PD processing requires a pulsed waveform and at least two FAST_TIME pulses");

    // Matched filter length in receive samples. A stepped-FM pulse sampled at
    // its own authoring rate already knows its exact sample count; deriving it
    // again from duration / step could round up to one extra tap.
    const WaveformForm::SteppedFm& stepped = pulse.stepped_fm;
    const bool authoring_grid = pulse.family == WaveformFamily::stepped_fm &&
                                timing.axis_step == 1 / stepped.sample_rate_hz;

    if (authoring_grid) {
      if (stepped.total_samples < 1 ||
          stepped.total_samples > std::numeric_limits<std::int32_t>::max())
        return invalid("PD waveform support exceeds the sample-count representation");
      value.waveform_samples = stepped.total_samples;
    } else {
      // Snap a support length within a few ULPs of an integer onto it, so
      // rounding noise does not add a tap.
      const double support = (pulse.support_end_s - pulse.sample_origin_s) / timing.axis_step;
      if (!std::isfinite(support) || support <= 0 ||
          support > std::numeric_limits<std::int32_t>::max())
        return invalid("PD waveform support exceeds the sample-count representation");
      const double nearest = std::round(support);
      const double tolerance = 8 * std::numeric_limits<double>::epsilon() * std::max(1.0, support);
      const double snapped = std::abs(support - nearest) <= tolerance ? nearest : support;
      value.waveform_samples = static_cast<std::int64_t>(std::ceil(snapped));

      // A Gaussian pulse includes both support endpoints.
      if (pulse.family == WaveformFamily::gaussian) {
        if (std::abs(support - nearest) > tolerance)
          return invalid("PD Gaussian support endpoints must lie on the sample grid");
        ++value.waveform_samples;
      }
    }
    if (value.waveform_samples < 1 || value.waveform_samples > timing.sample_count)
      return invalid("PD receive window must contain a complete waveform");
    value.compressed_samples = timing.sample_count - value.waveform_samples + 1;
    value.sample_rate_hz = authoring_grid ? stepped.sample_rate_hz : 1 / timing.axis_step;

    // Monostatic range is c * delay / 2, measured from the waveform's origin;
    // a bistatic delay is the range sum R_t + R_r = c * delay.
    const bool bistatic = timing.geometry == LinkGeometry::bistatic;
    const double range_per_delay = bistatic ? kSpeedOfLight : kSpeedOfLight / 2;
    value.range_origin_m = (timing.axis0 - pulse.sample_origin_s) * range_per_delay;
    value.range_bin_spacing_m = timing.axis_step * range_per_delay;

    // Doppler processing needs a uniform pulse interval and one carrier.
    value.doppler = timing.uniform_pri && timing.constant_carrier;
    if (value.doppler) {
      value.prf_hz = 1 / timing.pri_s;

      // The Doppler FFT pads the pulse count to a power of two, shifts zero
      // Doppler to the center and crops back to the pulse count.
      value.doppler_fft_samples = 1;
      while (value.doppler_fft_samples < timing.planned_windows) value.doppler_fft_samples *= 2;
      value.doppler_zero_bin =
          value.doppler_fft_samples / 2 - (value.doppler_fft_samples - timing.planned_windows) / 2;
      value.doppler_bin_spacing_hz = value.prf_hz / static_cast<double>(value.doppler_fft_samples);
      // The pulsed signal carries exp(-i*2*pi*fc*delay), so a receding target
      // (growing delay) has negative Doppler. Monostatic: radial velocity
      // -lambda * f_D / 2; bistatic: range-rate sum -lambda * f_D.
      value.velocity_bin_spacing_mps =
          -kSpeedOfLight / ((bistatic ? 1 : 2) * timing.carrier_hz) * value.doppler_bin_spacing_hz;
    }

    for (const double axis_value : {value.sample_rate_hz,
                                    value.prf_hz,
                                    value.range_origin_m,
                                    value.range_bin_spacing_m,
                                    value.doppler_bin_spacing_hz,
                                    value.velocity_bin_spacing_mps})
      if (!std::isfinite(axis_value)) return invalid("PD processing axes are nonfinite");

    output = value;
    return success();
  }

  // The provider fills private storage; outputs change only on success.
  Status array_geometry(const IArrayGeometry& model,
                        std::int32_t maximum_elements,
                        std::vector<std::array<double, 3>>& receive,
                        std::vector<std::array<double, 3>>& transmit) noexcept {
    std::vector<std::array<double, 3>> offsets;
    Status status = receive_element_offsets(model, maximum_elements, offsets);
    if (!is_ok(status)) return status;
    const std::int32_t antennas = model.transmit_antennas();
    if (antennas < 1) return invalid("array transmit antenna count must be positive");
    if (antennas > maximum_elements)
      return failure(StatusCode::not_supported,
                     "array transmit antenna count exceeds this adapter's limit");
    std::vector<std::array<double, 3>> tx;
    try {
      tx.resize(static_cast<std::size_t>(antennas));
    } catch (...) {
      return failure(StatusCode::out_of_memory, "array setup storage allocation failed");
    }
    status = model.transmit_layout({tx.data(), DType::f64, Device::host, 2, 0, -1, {antennas, 3}});
    if (!is_ok(status)) return status;
    // Offsets must fit in float because downstream caches store them as float.
    for (const std::array<double, 3>& offset : tx)
      for (double value : offset)
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
          return invalid("TX offset must be finite and representable");
    receive = std::move(offsets);
    transmit = std::move(tx);
    return success();
  }
}  // namespace curf::radio
