// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Describes what a simulated TD or FD signal block contains.
 *
 * A SignalReferenceProfile combines timeline, waveform form and oscillator metadata
 * at setup. signal_reference_view then checks that a runtime pulse/signal pair
 * matches that profile exactly, so a consumer such as the SAR reference can
 * trust the block's sampling, transmissions and times. Host metadata only.
 */
#include "radio/signal_reference.hpp"

#include <cmath>
#include <curf/contracts/validation.hpp>
#include <curf/core/status.hpp>

#include "common/models.hpp"

namespace curf::scene {
  namespace {
    // Read one element of a validated pinned-host tensor.
    template <class T>
    T host(const TensorView& view, std::size_t row) noexcept {
      return static_cast<const T*>(view.data)[row];
    }

    // Time of `local_s` (seconds from the collection epoch) relative to the
    // block epoch, rebased the same way the timeline does: subtract the integer
    // nanosecond epochs in long double, then round once to double.
    double rebased_time(Epoch origin, Epoch block_epoch, double local_s) noexcept {
      return static_cast<double>(
          (static_cast<long double>(origin.gps_ns) - static_cast<long double>(block_epoch.gps_ns)) *
              1e-9L +
          local_s);
    }

    // The signal product a timeline/waveform pair produces.
    SignalProduct product_of(bool time_domain, bool physical_fd) noexcept {
      return time_domain   ? SignalProduct::received_td_iq
             : physical_fd ? SignalProduct::normalized_waveform_fd_response
                           : SignalProduct::ideal_fd_response;
    }

    // Reject a profile whose fields disagree with each other before any of its
    // borrowed arrays are read.
    Status checked_profile(const SignalReferenceProfile& profile) noexcept {
      if (!profile.timeline) return invalid("signal reference profile has no timeline rows");
      const radio::TimelineRows& timing = *profile.timeline;
      const WaveformFamily family = profile.waveform.family;
      const bool time_domain = timing.domain == Domain::fast_time;
      const bool frequency_domain = timing.domain == Domain::fd_stepped;
      const bool physical_fd = frequency_domain && family != WaveformFamily::ideal_fd;

      if ((!time_domain && !frequency_domain) || timing.sample_count < 1 ||
          timing.first_window < 0 || timing.planned_windows < 1 ||
          timing.pulse_times_s.size() != static_cast<std::size_t>(timing.planned_windows) ||
          timing.transmission_ids.size() != timing.pulse_times_s.size() ||
          !timing.constant_carrier || !std::isfinite(timing.carrier_hz) || timing.carrier_hz <= 0 ||
          !std::isfinite(timing.axis0) || !std::isfinite(timing.axis_step) ||
          timing.axis_step <= 0 ||
          (frequency_domain &&
           (timing.srp_scene_m.size() != 3 * timing.pulse_times_s.size() || timing.axis0 <= 0)) ||
          (time_domain && family == WaveformFamily::ideal_fd) ||
          (physical_fd && family == WaveformFamily::gaussian) ||
          profile.product != product_of(time_domain, physical_fd) ||
          profile.delay_reference != (time_domain ? SignalDelayReference::absolute
                                                  : SignalDelayReference::scene_reference_point) ||
          profile.transmitter_clock.id != timing.tx_phase_ref_id ||
          profile.receiver_clock.id != timing.rx_phase_ref_id ||
          !std::isfinite(profile.transmitter_clock.phase_cycles) ||
          !std::isfinite(profile.receiver_clock.phase_cycles))
        return invalid("signal reference profile is inconsistent");

      // The FD Fourier scale must be exactly what the waveform energy and grid
      // give; TD and ideal FD carry zeros.
      double scale_s = 0, interval_s = 0;
      if (physical_fd) {
        const Status status =
            detail::fd_scales(timing, profile.waveform.energy_s, scale_s, interval_s);
        if (!is_ok(status)) return status;
      }
      if (profile.fd_fourier_scale_s != scale_s || profile.fd_noise_interval_s != interval_s)
        return invalid("signal reference Fourier normalization differs");
      return success();
    }
  }  // namespace

  Status signal_reference_profile(const ITimeline& timeline,
                                  const IWaveform& waveform,
                                  const PhaseReferenceStore& phases,
                                  SignalReferenceProfile& out) noexcept {
    SignalReferenceProfile value{};
    std::shared_ptr<radio::TimelineRows> rows;
    try {
      rows = std::make_shared<radio::TimelineRows>();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "signal reference rows allocation failed");
    }
    Status status = radio::timeline_rows(timeline, *rows);
    if (is_ok(status)) status = detail::waveform_form(waveform, false, value.waveform);
    if (is_ok(status)) status = validate(phases);
    if (!is_ok(status)) return status;
    value.timeline = rows;
    const radio::TimelineRows& timing = *rows;
    if (!timing.constant_carrier)
      return failure(StatusCode::not_supported,
                     "a signal reference needs one carrier for every transmission "
                     "(constant_carrier)");

    const WaveformFamily family = value.waveform.family;
    const bool time_domain = timing.domain == Domain::fast_time;
    const bool frequency_domain = timing.domain == Domain::fd_stepped;
    const bool physical_fd = frequency_domain && family != WaveformFamily::ideal_fd;
    if ((!time_domain && !frequency_domain) ||
        (time_domain && family == WaveformFamily::ideal_fd) ||
        (physical_fd && family == WaveformFamily::gaussian))
      return failure(StatusCode::not_supported, "signal reference waveform/domain is unsupported");

    // Copy the transmit and receive oscillator records out of the store.
    const PhaseReference* transmitter = nullptr;
    const PhaseReference* receiver = nullptr;
    for (std::int32_t i = 0; i < phases.phase_count; ++i) {
      if (phases.phases[i].id == timing.tx_phase_ref_id) transmitter = &phases.phases[i];
      if (phases.phases[i].id == timing.rx_phase_ref_id) receiver = &phases.phases[i];
    }
    if (!transmitter || !receiver) return invalid("signal reference oscillator ID is absent");
    value.transmitter_clock = *transmitter;
    value.receiver_clock = *receiver;

    value.product = product_of(time_domain, physical_fd);
    value.delay_reference =
        time_domain ? SignalDelayReference::absolute : SignalDelayReference::scene_reference_point;
    if (physical_fd)
      status = detail::fd_scales(timing,
                                 value.waveform.energy_s,
                                 value.fd_fourier_scale_s,
                                 value.fd_noise_interval_s);
    if (is_ok(status)) status = checked_profile(value);
    if (is_ok(status)) out = value;
    return status;
  }

  // Every compared value is copied producer metadata, so comparisons are
  // exact: a tolerance could accept a block from a different acquisition.
  Status signal_reference_view(const SignalReferenceProfile& profile,
                               const PulseBlock& pulse,
                               const SignalBlock& signal,
                               SignalReferenceView& out) noexcept {
    Status status = checked_profile(profile);
    if (is_ok(status)) status = validate(pulse);
    if (is_ok(status)) status = validate(signal);
    if (!is_ok(status)) return status;

    const radio::TimelineRows& timing = *profile.timeline;
    const BlockHeader& pulse_header = pulse.header;
    const SignalBlockHeader& signal_header = signal.header;

    // Block placement and sampling.
    if (pulse_header.window_begin < timing.first_window)
      return invalid("signal reference window precedes its timeline");
    const std::int64_t window_offset = pulse_header.window_begin - timing.first_window;
    if (window_offset > timing.planned_windows ||
        pulse_header.window_count > timing.planned_windows - window_offset ||
        pulse_header.receiver_id != timing.receiver_id ||
        signal_header.receiver_id != timing.receiver_id ||
        signal_header.block_index != static_cast<std::uint64_t>(pulse_header.block_index) ||
        signal_header.domain != timing.domain || signal_header.n_win != pulse_header.window_count ||
        signal_header.n_samp != timing.sample_count ||
        signal_header.n_ch != pulse.channels.shape[0] || signal_header.dtype != DType::c64 ||
        signal_header.unit != SampleUnit::sqrt_w ||
        signal_header.window_order != WindowOrder::physical ||
        signal_header.axis0 != timing.axis0 || signal_header.axis_step != timing.axis_step)
      return invalid("signal reference block identity or sampling differs");

    const bool frequency_domain = timing.domain == Domain::fd_stepped;
    if (frequency_domain && !(pulse_header.presence & kHasSarGroup))
      return invalid("direct FD reference requires original SRP geometry");

    // Every transmission row, including earlier-history rows, must come from
    // this radio with a unique ID.
    for (std::int32_t row = 0; row < pulse_header.tx_count; ++row) {
      const auto id = host<std::int64_t>(pulse.tx.transmission_id, row);
      if (id < 0 || host<std::uint32_t>(pulse.tx.transmitter_id, row) != timing.transmitter_id ||
          host<std::uint32_t>(pulse.tx.tx_phase_ref_id, row) != timing.tx_phase_ref_id ||
          host<std::uint32_t>(pulse.tx.waveform_id, row) != 0 ||
          host<double>(pulse.tx.carrier_hz, row) != timing.carrier_hz ||
          !std::isfinite(host<double>(pulse.tx.TxTime, row)))
        return invalid("signal reference original TX identity or carrier differs");
      for (std::int32_t earlier = 0; earlier < row; ++earlier)
        if (host<std::int64_t>(pulse.tx.transmission_id, earlier) == id)
          return invalid("signal reference original TX ID repeats");
    }

    // Each receive window must match its timeline row: nominal transmission,
    // oscillator, sampling, time and (for FD) scene reference point.
    for (std::int32_t window = 0; window < pulse_header.window_count; ++window) {
      const auto timeline_row = static_cast<std::size_t>(window_offset + window);
      const auto nominal_id = host<std::int64_t>(pulse.windows.NominalTx, window);
      if (nominal_id != timing.transmission_ids[timeline_row] ||
          host<std::uint32_t>(pulse.windows.RxPhaseRefId, window) != timing.rx_phase_ref_id ||
          host<double>(pulse.windows.SC0, window) != timing.axis0 ||
          host<double>(pulse.windows.SCSS, window) != timing.axis_step)
        return invalid("signal reference original window identity or sampling differs");

      std::int32_t source = -1;
      for (std::int32_t row = 0; row < pulse_header.tx_count; ++row)
        if (host<std::int64_t>(pulse.tx.transmission_id, row) == nominal_id) source = row;
      if (source < 0) return invalid("signal reference nominal TX source is absent");

      // The nominal transmission and the window's receive reference share one
      // instant. A delayed TD sampling start is in axis0, not in this time.
      const double expected_s = rebased_time(timing.collection_epoch,
                                             pulse_header.epoch,
                                             timing.pulse_times_s[timeline_row]);
      if (!std::isfinite(expected_s) || host<double>(pulse.tx.TxTime, source) != expected_s ||
          host<double>(pulse.windows.RcvTime, window) != expected_s)
        return invalid("signal reference physical nominal time differs");

      if (frequency_domain)
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const auto srp =
              host<double>(pulse.sar.SRPPos, static_cast<std::size_t>(window) * 3 + axis);
          if (!std::isfinite(srp) || srp != timing.srp_scene_m[timeline_row * 3 + axis])
            return invalid("signal reference original SRP differs");
        }
    }

    out = {profile, &pulse, &signal};
    return success();
  }
}  // namespace curf::scene
