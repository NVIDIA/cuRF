// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Synthesizes coherent point-target returns into CUDA signal blocks.
 *
 * Each output sample sums every projected carrier over the source
 * transmissions that can reach it, using each source's own geometry, time and
 * ID. The carriers already hold both antenna fields, the receive aperture and
 * the propagation loss; synthesis adds spreading, sqrt(P_t / L_tx), delay,
 * Doppler and the waveform. Output is c64[channel,window,sample]
 * receiver-input sqrt(W), before receiver effects. One kernel serves three
 * domains (fast-time pulses, stepped-frequency FD with scene-reference path
 * phase, dechirped FMCW) through a response type. An array launch handles one
 * RX element; otherwise one launch sums up to four polarization channels. The
 * optional TX-to-RX direct path is added once, after every other input. Host
 * preflight checks run before any output write.
 */
#include <algorithm>
#include <cmath>
#include <cub/device/device_radix_sort.cuh>
#include <curf/core/tensor.hpp>
#include <curf/simulation/radio/direct_path_math.cuh>
#include <curf/simulation/radio/fmcw_phase.cuh>
#include <type_traits>

#include "common/models.hpp"
#include "radio/device_math.cuh"
#include "synthesis/synthesis_kernels.cuh"
#include "synthesis/synthesizer.hpp"

namespace curf::scene::detail {
  namespace {
    Dechirped dechirped_response(const Synthesizer& solver) noexcept {
      return {solver.timing.carrier_hz,
              solver.ramp_duration_s,
              {solver.ramp_laws[0], solver.ramp_laws[1]},
              solver.timing.ddm_transmitters ? solver.timing.ddm_history_ramps : -1};
    }

    Status phase_clock(const Synthesizer& solver,
                       const PulseBlock& pulse,
                       PhaseClock& out) noexcept {
      if (pulse.header.tx_count == 0 || pulse.header.window_count == 0) return success();

      const std::uint32_t tx_reference =
                              static_cast<const std::uint32_t*>(pulse.tx.tx_phase_ref_id.data)[0],
                          rx_reference =
                              static_cast<const std::uint32_t*>(pulse.windows.RxPhaseRefId.data)[0];
      for (int i = 0; i < pulse.header.tx_count; ++i)
        if (static_cast<const std::uint32_t*>(pulse.tx.tx_phase_ref_id.data)[i] != tx_reference)
          return unsupported("point block needs one TX phase reference");
      for (int i = 0; i < pulse.header.window_count; ++i)
        if (static_cast<const std::uint32_t*>(pulse.windows.RxPhaseRefId.data)[i] != rx_reference)
          return unsupported("point block needs one RX phase reference");

      const PhaseReference* tx_phase = nullptr;
      const PhaseReference* rx_phase = nullptr;
      for (std::size_t i = 0; i < solver.phase_count; ++i) {
        if (solver.phases[i].id == tx_reference) tx_phase = &solver.phases[i];
        if (solver.phases[i].id == rx_reference) rx_phase = &solver.phases[i];
      }
      if (!tx_phase || !rx_phase) return invalid("point oscillator reference is absent");

      // Split whole seconds and nanoseconds before any floating conversion.
      const std::int64_t tx_seconds = tx_phase->origin.gps_ns / 1000000000LL,
                         rx_seconds = rx_phase->origin.gps_ns / 1000000000LL;
      const std::int64_t tx_nanos = tx_phase->origin.gps_ns % 1000000000LL,
                         rx_nanos = rx_phase->origin.gps_ns % 1000000000LL;
      out = {rx_seconds - tx_seconds,
             static_cast<std::int32_t>(rx_nanos - tx_nanos),
             tx_phase->phase_cycles - rx_phase->phase_cycles};
      return success();
    }

    Status direct_geometry(const Synthesizer& solver,
                           const PulseBlock& pulse,
                           const SignalBlockHeader& output,
                           PhaseClock clock) noexcept {
      if (std::fegetround() != FE_TONEAREST)
        return invalid("direct PD cache validation requires round-to-nearest");
      const bool spatial = pulse.device.rx_phase_center.rank != 0;
      if (pulse.pol_channels.shape[0] != 1 || (!spatial && output.n_ch != 1))
        return unsupported("direct PD requires one scalar polarization");

      const bool history = solver.receive_history();
      const double* tx_times = static_cast<const double*>(pulse.tx.TxTime.data);
      for (int window = 0; window < pulse.header.window_count; ++window) {
        const radio::scalar::Vec receiver =
            cached_position(pulse.windows.RcvPos, window, solver.cache_anchor);
        const double receive_time_s =
            static_cast<const double*>(pulse.windows.RcvTime.data)[window];
        if (!std::isfinite(receive_time_s))
          return invalid("direct PD cached receive time is invalid");

        int first = nominal_row(pulse, window);
        int last = first + std::max(1, solver.timing.ddm_transmitters);
        if (solver.timing.ddm_transmitters) {
          const std::int64_t halo =
              std::int64_t{solver.timing.ddm_history_ramps} * solver.timing.ddm_transmitters;
          first = static_cast<int>(std::max<std::int64_t>(0, first - halo));
        } else if (history) {
          // Same look-back selection as the kernel. It may include sources
          // the waveform support later skips.
          first = 0;
          last = pulse.header.tx_count;
          while (first < last && tx_times[first] < receive_time_s - solver.timing.lookback_s)
            ++first;
        }

        for (int ch = 0; ch < output.n_ch; ++ch) {
          radio::scalar::Vec element = receiver;
          if (spatial) {
            ChannelInfo channel{};
            std::memcpy(&channel,
                        static_cast<const std::byte*>(pulse.channels.data) +
                            static_cast<std::size_t>(ch) * sizeof(channel),
                        sizeof(channel));
            const std::array<double, 3> offset = radio::rotate_array_offset(
                static_cast<const double*>(pulse.windows.RcvAtt.data) + 4 * window,
                channel.phase_center_body);
            // cache_array stores the rotated offset as f32; CUDA adds it to
            // the f64 position.
            element = {element.x + static_cast<float>(offset[0]),
                       element.y + static_cast<float>(offset[1]),
                       element.z + static_cast<float>(offset[2])};
          }

          for (int tx_row = first; tx_row < last; ++tx_row) {
            const radio::scalar::Vec transmitter =
                cached_position(pulse.tx.TxPos, tx_row, solver.cache_anchor);
            // With intra-pulse velocity the kernel moves an earlier source's
            // receiver back to that source's transmit instant by the cached
            // f32 receive velocity (receiver_at_source).
            radio::scalar::Vec source_element = element;
            const double elapsed_s = receive_time_s - tx_times[tx_row];
            if (solver.intra_pulse_velocity && elapsed_s != 0) {
              const double* velocity = static_cast<const double*>(pulse.windows.RcvVel.data) +
                                       3 * static_cast<std::size_t>(window);
              source_element = {
                  source_element.x -
                      static_cast<double>(static_cast<float>(velocity[0])) * elapsed_s,
                  source_element.y -
                      static_cast<double>(static_cast<float>(velocity[1])) * elapsed_s,
                  source_element.z -
                      static_cast<double>(static_cast<float>(velocity[2])) * elapsed_s};
            }
            const radio::scalar::Vec leg = radio::scalar::subtract(source_element, transmitter);
            const double range = std::sqrt(radio::scalar::dot(leg, leg));
            if (!std::isfinite(range) || !(range > 0))
              return invalid("direct PD cached TX-to-element distance must be positive and finite");

            const double carrier_hz = static_cast<const double*>(pulse.tx.carrier_hz.data)[tx_row];
            const float power = static_cast<const float*>(pulse.tx.peak_power_w.data)[tx_row];
            const double tx_time_s = tx_times[tx_row];
            if (!std::isfinite(carrier_hz) || !(carrier_hz > 0) || !std::isfinite(power) ||
                power < 0 || !std::isfinite(tx_time_s))
              return invalid("direct PD cached source carrier/power/time is invalid");

            const double delay_s = range / kSpeedOfLight;
            const double scale =
                radio::direct::field_voltage(power, solver.tx_loss, carrier_hz, range, 1);
            const double cycles =
                reference_cycles(clock, carrier_hz) - reduced_product(carrier_hz, delay_s);
            if (!std::isfinite(delay_s) || !std::isfinite(scale) || !std::isfinite(cycles))
              return invalid("direct PD derived delay/voltage/phase is nonfinite");

            // Sample time is affine in the sample index, so checking the first
            // and last samples (and their hold indices) covers all of them.
            for (const std::int32_t sample : {std::int32_t{0}, output.n_samp - 1}) {
              const double time_s = receive_time_s - tx_time_s + output.axis0 +
                                    static_cast<double>(sample) * output.axis_step;
              if (!std::isfinite(time_s) || !std::isfinite(time_s - delay_s))
                return invalid("direct PD source-local sample time is nonfinite");
              if (solver.integer_sample_hold) {
                const WaveformForm& form = solver.form;
                const double sample_rate_hz =
                    form.family == WaveformFamily::stepped_fm &&
                            output.axis_step == 1 / form.stepped_fm.sample_rate_hz
                        ? form.stepped_fm.sample_rate_hz
                        : 1 / output.axis_step;
                if (!std::isfinite(time_s * sample_rate_hz) ||
                    !std::isfinite(delay_s * sample_rate_hz))
                  return invalid("direct PD held sample index is nonfinite");
              }
            }
          }
        }
      }
      return success();
    }
  }  // namespace

  // Check every pulse device cache, including the optional ones.
  Status disjoint_views(const TensorView& output, const PulseBlock& pulse) noexcept {
    Status status = success();
    for_each_view(pulse.device, [&](const TensorView& input) {
      if (is_ok(status)) status = disjoint_views(output, input);
    });
    return status;
  }

  // Check every carrier field.
  Status disjoint_views(const TensorView& output, const CarrierBatch& batch) noexcept {
    Status status = success();
    for_each_view(batch.arrays, [&](const TensorView& input) {
      if (is_ok(status)) status = disjoint_views(output, input);
    });
    return status;
  }

  // Load every kernel with warm-up launches that touch no memory. The caller
  // completes the stream before running blocks.
  Status warm_synthesis_kernels(cudaStream_t stream) noexcept {
    history_bound_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{}, 0, HistoryWindows{}, nullptr);
    Status warmed = launch_status();
    if (!is_ok(warmed)) return warmed;
    history_check_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                              CarrierBatch{},
                                              0,
                                              0,
                                              HistoryWindows{},
                                              0,
                                              nullptr,
                                              nullptr);
    warmed = launch_status();
    if (!is_ok(warmed)) return warmed;
    sum_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                    CarrierBatch{},
                                    SignalBlock{},
                                    Link{},
                                    FastTime{},
                                    0,
                                    -1);
    Status status = launch_status();
    if (!is_ok(status)) return status;
    sum_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                    CarrierBatch{},
                                    SignalBlock{},
                                    Link{},
                                    SteppedFd{},
                                    0,
                                    -1);
    status = launch_status();
    if (!is_ok(status)) return status;
    sum_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                    CarrierBatch{},
                                    SignalBlock{},
                                    Link{},
                                    Dechirped{},
                                    0,
                                    -1);
    status = launch_status();
    if (!is_ok(status)) return status;
    sum_kernel<FastTime, true><<<1, 1, 0, stream>>>(SynthesisPulse{},
                                                    CarrierBatch{},
                                                    SignalBlock{},
                                                    Link{},
                                                    FastTime{},
                                                    0,
                                                    -1);
    status = launch_status();
    if (!is_ok(status)) return status;
    sum_kernel<SteppedFd, true><<<1, 1, 0, stream>>>(SynthesisPulse{},
                                                     CarrierBatch{},
                                                     SignalBlock{},
                                                     Link{},
                                                     SteppedFd{},
                                                     0,
                                                     -1);
    status = launch_status();
    if (!is_ok(status)) return status;
    sum_kernel<Dechirped, true><<<1, 1, 0, stream>>>(SynthesisPulse{},
                                                     CarrierBatch{},
                                                     SignalBlock{},
                                                     Link{},
                                                     Dechirped{},
                                                     0,
                                                     -1);
    status = launch_status();
    if (!is_ok(status)) return status;
    // The carrier-row kernels: no windows, carriers or samples, so every
    // thread returns before touching memory.
    const auto warm_rows = [&](auto response) {
      using Response = decltype(response);
      prepare_carriers<Response><<<1, 1, 0, stream>>>(SynthesisPulse{},
                                                      CarrierBatch{},
                                                      SignalBlock{},
                                                      Link{},
                                                      response,
                                                      0,
                                                      -1,
                                                      CarrierRows{nullptr, nullptr, 1},
                                                      SourcePass{-1, 0});
      Status warmed = launch_status();
      if (is_ok(warmed) && !std::is_same_v<Response, SteppedFd>) {
        sum_rows<Response><<<1, 1, 0, stream>>>(SynthesisPulse{},
                                                CarrierBatch{},
                                                SignalBlock{},
                                                Link{},
                                                response,
                                                -1,
                                                CarrierRows{nullptr, nullptr, 1});
        warmed = launch_status();
      }
      return warmed;
    };
    status = warm_rows(FastTime{});
    if (is_ok(status)) status = warm_rows(SteppedFd{});
    if (is_ok(status)) status = warm_rows(Dechirped{});
    if (!is_ok(status)) return status;
    fd_recurrence<<<1, 1, 0, stream>>>(SignalBlockHeader{},
                                       0,
                                       CarrierRows{nullptr, nullptr, 1},
                                       nullptr);
    status = launch_status();
    if (!is_ok(status)) return status;
    fd_finish<<<1, 1, 0, stream>>>(SignalBlock{}, nullptr, 1, -1, SteppedFd{}, PhaseClock{});
    status = launch_status();
    if (!is_ok(status)) return status;
    for (const bool coded : {false, true}) {
      (coded ? td_recurrence<true> : td_recurrence<false>)<<<1, 1, 0, stream>>>(
          SynthesisPulse{},
          SampleAxis{},
          0,
          CarrierRows{nullptr, nullptr, 1},
          PulseLaw{},
          CarrierBins{},
          SourcePass{-1, 0},
          1,
          nullptr);
      status = launch_status();
      if (!is_ok(status)) return status;
    }
    td_bin_keys<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                     SampleAxis{},
                                     0,
                                     CarrierRows{nullptr, nullptr, 1},
                                     PulseLaw{},
                                     0,
                                     SourcePass{-1, 0},
                                     nullptr,
                                     nullptr);
    status = launch_status();
    if (!is_ok(status)) return status;
    td_bin_offsets<<<1, 1, 0, stream>>>(nullptr, 0, 0, nullptr);
    status = launch_status();
    if (!is_ok(status)) return status;
    td_finish<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                   SampleAxis{},
                                   nullptr,
                                   nullptr,
                                   1,
                                   -1,
                                   PhaseClock{},
                                   SourcePass{-1, 0},
                                   1,
                                   nullptr,
                                   false);
    status = launch_status();
    if (!is_ok(status)) return status;
    add_kernel<<<1, 1, 0, stream>>>(nullptr, nullptr, 0);
    const Status added = launch_status();
    if (!is_ok(added)) return added;
    direct_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                       SignalBlock{},
                                       FastTime{},
                                       Link{1, PhaseClock{}, false, false, 0},
                                       nullptr);
    status = launch_status();
    if (!is_ok(status)) return status;
    direct_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                       SignalBlock{},
                                       Dechirped{},
                                       Link{1, PhaseClock{}, false, false, 0},
                                       nullptr);
    return launch_status();
  }

  // Once the weights are queued, only their own stream may use them, because
  // nothing orders that fill against another stream. Before that, check the
  // fill's work against the limits.
  Status Synthesizer::fd_weight_work(const ExecCtx& ctx) const noexcept {
    if (fd_scale_s == 0) return success();
    if (!is_ok(fd_fault)) return fd_fault;
    if (fd_weights_queued)
      return ctx.stream == fd_weight_stream
                 ? success()
                 : unsupported("physical FD weights require the prepared execution stream");
    // A sampled form also writes its f64 spectrum frequencies.
    const std::size_t bytes_per_sample =
        form.family == WaveformFamily::sampled ? sizeof(c64) + sizeof(double) : sizeof(c64);
    const std::int64_t bytes = static_cast<std::int64_t>(timing.sample_count * bytes_per_sample);
    return ctx.limits ? check_work_limits(*ctx.limits, 0, fd_work, bytes) : success();
  }

  // On first use, queue the fill of W(f_RF - fc) / Tref into the prepared
  // weights on this stream; later kernels follow it in stream order. Exact
  // forms use their closed-form transforms, a sampled form the waveform's own
  // spectrum(). A failed fill is latched in fd_fault and never retried over
  // possibly queued work.
  Status Synthesizer::prepare_fd_weights(const ExecCtx& ctx) const noexcept {
    Status status = fd_weight_work(ctx);
    if (!is_ok(status) || fd_scale_s == 0 || fd_weights_queued) return status;

    WaveformForm device{};
    status = device_form(device);
    if (is_ok(status))
      status = form_grid_spectrum(*waveform,
                                  device,
                                  timing.axis0,
                                  timing.axis_step,
                                  timing.carrier_hz,
                                  fd_scale_s,
                                  fd_panel_count,
                                  fd_frequencies,
                                  fd_weights,
                                  ctx);
    if (!is_ok(status)) {
      fd_fault = status;
      return status;
    }
    fd_weight_stream = ctx.stream;
    fd_weights_queued = true;
    return success();
  }

  // Check the block's geometry, timing and history against the bound models
  // and build the output header. History rows must match the timeline's
  // transmit history (IDs and times) exactly, and waveform IDs the bound
  // waveform. The sample axis is seconds (PD) or Hz (FD).
  // Nothing is written or queued; `header` is set only on success.
  Status Synthesizer::preflight_block(const PulseBlock& pulse,
                                      std::int32_t samples,
                                      const ExecCtx& ctx,
                                      SignalBlockHeader& header) const noexcept {
    if (!prepared || !timeline) return invalid("point synthesizer is not prepared or bound");
    if (!is_ok(fd_fault)) return fd_fault;
    if (pulse.header.window_count > static_cast<std::int32_t>(kMaximumWindows) ||
        pulse.header.tx_count > static_cast<std::int32_t>(kMaximumHistory))
      return failure(StatusCode::work_limit, "point synthesis window capacity exceeded");
    const bool spatial = pulse.device.rx_phase_center.rank != 0;
    if (pulse.channels.shape[0] > (spatial ? 64 : 4) || pulse.pol_channels.shape[0] > 4)
      return unsupported("point synthesis channel or polarization capacity exceeded");
    Status status = validate(pulse);
    if (!is_ok(status)) return status;
    status = gpu_context(ctx);
    if (!is_ok(status)) return status;
    status = disjoint_views(TensorView{}, pulse);
    if (!is_ok(status)) return status;
    if (domain != Domain::fast_time && domain != Domain::fd_stepped && domain != Domain::dechirped)
      return unsupported("point synthesis domain is unsupported");
    if (samples < 1 || (fd_scale_s > 0 && samples != timing.sample_count))
      return failure(StatusCode::work_limit, "point synthesis sample capacity exceeded");
    status = fd_weight_work(ctx);
    if (!is_ok(status)) return status;
    if (pulse.device.anchor.device_id != 0)
      return invalid("point pulse cache must use CUDA device zero");
    if (pulse.header.presence & (kHasBlanking | kHasAmpSF))
      return unsupported("point synthesis does not support blanking or AmpSF");
    // Arrays are synthesized in fast time or dechirped only.
    if (spatial && domain == Domain::fd_stepped)
      return unsupported("arrays require fast-time or dechirped synthesis");
    std::uint32_t mapping = 0;
    status = channels(pulse, mapping);
    if (!is_ok(status)) return status;
    if (domain == Domain::fd_stepped && !(pulse.header.presence & kHasSarGroup))
      return invalid("FD synthesis requires explicit SRP");

    const bool history = receive_history();
    const int tx_per_ramp = std::max(1, timing.ddm_transmitters);
    if ((timing.ddm_transmitters != 0) != (pulse.tx.code_phase_cycles.rank != 0) ||
        (tx_per_ramp > 1 && (!pulse.tx_antennas.rank || pulse.tx_antennas.shape[0] != tx_per_ramp)))
      return invalid("point DDM rows differ from the bound timeline");
    if (!history && pulse.header.tx_count != pulse.header.window_count * tx_per_ramp)
      return unsupported("point synthesis source count differs from the nominal window groups");
    for (int i = 0; i < pulse.header.window_count; ++i) {
      const int source = nominal_row(pulse, i);
      if (source < 0 || source > pulse.header.tx_count - tx_per_ramp ||
          (!history && source != i * tx_per_ramp))
        return unsupported("point nominal TX pairing differs");
    }
    // Pulsed synthesis evaluates waveform zero; dechirped ramps pick a law.
    const std::uint32_t waveform_ids =
        domain == Domain::dechirped ? static_cast<std::uint32_t>(ramp_law_count) : 1;
    for (int row = 0; row < pulse.header.tx_count; ++row)
      if (static_cast<const std::uint32_t*>(pulse.tx.waveform_id.data)[row] >= waveform_ids)
        return unsupported("point synthesis transmission uses an unbound waveform ID");
    if (history || timing.ddm_transmitters) {
      if (history && ((!spatial && pulse.channels.shape[0] != 1) || form.sample_origin_s < 0))
        return unsupported("PD history requires a causal waveform and supported RX geometry");
      TransmitSlice expected = history_rows.slice();
      status = timeline->transmit_history(pulse.header.window_begin,
                                          pulse.header.window_count,
                                          pulse.header.epoch,
                                          expected);
      if (!is_ok(status)) return status;
      if (expected.count != pulse.header.tx_count)
        return invalid("PD source slice count differs from receive-window history");
      const std::int64_t* ids = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
      const double* tx_times = static_cast<const double*>(pulse.tx.TxTime.data);
      for (int row = 0; row < pulse.header.tx_count; ++row)
        if (ids[row] != history_rows.transmission_id[row] ||
            tx_times[row] != history_rows.time_s[row])
          return invalid("PD source slice IDs/times differ from immutable history");
    }

    PhaseClock clock{};
    status = phase_clock(*this, pulse, clock);
    if (!is_ok(status)) return status;

    SignalBlockHeader candidate{};
    candidate.contract = kSignalBlockId;
    candidate.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
    candidate.receiver_id = pulse.header.receiver_id;
    candidate.domain = domain;
    candidate.unit = SampleUnit::sqrt_w;
    candidate.dtype = DType::c64;
    // Dechirped output keeps the FMCW [element,chirp,ADC] loop-major layout.
    const bool fmcw = domain == Domain::dechirped;
    candidate.window_order = fmcw ? WindowOrder::fmcw_loop_major : WindowOrder::physical;
    candidate.n_ch = static_cast<std::int32_t>(pulse.channels.shape[0]);
    candidate.n_win = pulse.header.window_count;
    candidate.n_samp = samples;
    candidate.phase_sgn = -1;
    candidate.noise_power = 0;
    candidate.nesz_m2 = std::numeric_limits<double>::quiet_NaN();
    candidate.cal_constant = 1;
    candidate.axis0 = timing.axis0;
    candidate.axis_step = timing.axis_step;
    candidate.loops = fmcw ? 1 : 0;
    candidate.chirps_per_loop = fmcw ? static_cast<std::uint32_t>(pulse.header.window_count) : 0;
    if (candidate.n_win) {
      candidate.axis0 = static_cast<const double*>(pulse.windows.SC0.data)[0];
      candidate.axis_step = static_cast<const double*>(pulse.windows.SCSS.data)[0];
      for (int i = 0; i < candidate.n_win; ++i)
        if (static_cast<const double*>(pulse.windows.SC0.data)[i] != candidate.axis0 ||
            static_cast<const double*>(pulse.windows.SCSS.data)[i] != candidate.axis_step)
          return unsupported("point signal requires a common sample axis");
    }
    if (!std::isfinite(candidate.axis0) || !std::isfinite(candidate.axis_step) ||
        candidate.axis_step <= 0)
      return invalid("point signal sample axis is invalid");

    if (direct_path) {
      std::int64_t sources = 0, paths = 0, bytes = 0;
      status = direct_work(pulse, samples, sources, paths, bytes);
      if (is_ok(status) && ctx.limits)
        status = check_work_limits(*ctx.limits, sources, paths, bytes);
      if (is_ok(status)) status = direct_geometry(*this, pulse, candidate, clock);
      if (!is_ok(status)) return status;
    }

    header = candidate;
    return success();
  }

  // For every heard carrier and every receive phase center of the windows that read its
  // source (sum_kernel's history rule): the two-way delay plus the waveform's support
  // end, measured from the first sample (and half a sample for integer hold), must fit
  // in the look-back. Queued on `stream` as two kernels with no readback; a violation
  // stores 1 in the mapped pinned word scratch.fault (see synthesizer.hpp).
  Status Synthesizer::check_history(const PulseBlock& pulse,
                                    const CarrierBatch& batch,
                                    HistoryCheckScratch scratch,
                                    cudaStream_t stream) const noexcept {
    if (domain != Domain::fast_time || form.sample_origin_s < 0 || form.support_end_s <= 0 ||
        (pulse.channels.shape[0] != 1 && !pulse.device.rx_phase_center.rank))
      return unsupported("PD history requires supported RX geometry and a finite causal waveform");
    if (!scratch.bound || !scratch.fault || pulse.header.tx_count > scratch.source_capacity)
      return failure(StatusCode::internal, "synthesis history check storage differs");
    const std::int64_t carriers = batch.header.n_carriers;
    const std::int64_t rows = batch.header.layout == CarrierLayout::static_c
                                  ? carriers
                                  : carriers * pulse.header.tx_count;
    std::int64_t elements = 1;
    for (int k = 0; k < batch.arrays.amplitude.rank; ++k)
      elements *= batch.arrays.amplitude.shape[k];
    if (batch.header.layout == CarrierLayout::per_tx_channel ||
        batch.arrays.amplitude.dtype != DType::c64 || (rows && elements % rows))
      return unsupported("PD history check needs per_tx or static c64 carrier amplitudes");
    const std::int64_t threads = carriers * pulse.header.tx_count;
    if (threads == 0 || pulse.header.window_count == 0) return success();
    const int channels = static_cast<int>(pulse.channels.shape[0]);
    const double hold_s = integer_sample_hold ? 0.5 * timing.axis_step : 0;
    const double limit_m =
        (timing.lookback_s - form.support_end_s + timing.axis0 - hold_s) * kSpeedOfLight;
    const HistoryWindows rule{
        timing.lookback_s,
        timing.axis0 + static_cast<double>(timing.sample_count - 1) * timing.axis_step + hold_s,
        form.sample_origin_s};
    constexpr unsigned threads_per_block = 256;
    const std::int64_t sources = pulse.header.tx_count;
    history_bound_kernel<<<static_cast<unsigned>((sources + threads_per_block - 1) /
                                                 threads_per_block),
                           threads_per_block,
                           0,
                           stream>>>(synthesis_pulse(pulse), channels, rule, scratch.bound);
    Status status = launch_status();
    if (!is_ok(status)) return status;
    history_check_kernel<<<static_cast<unsigned>((threads + threads_per_block - 1) /
                                                 threads_per_block),
                           threads_per_block,
                           0,
                           stream>>>(synthesis_pulse(pulse),
                                     batch,
                                     rows ? elements / rows : 0,
                                     channels,
                                     rule,
                                     limit_m,
                                     scratch.bound,
                                     scratch.fault);
    return launch_status();
  }

  // On the block's host clocks (s since its epoch), for every window, the
  // sources transmitted within the interval it hears, widened by the slack;
  // sources are in time order, so two binary searches per window.
  bool Synthesizer::history_fits(const PulseBlock& pulse) const noexcept {
    const int passes = history_passes();
    const TensorView &tx_time = pulse.tx.TxTime, &rcv_time = pulse.windows.RcvTime;
    const std::int64_t sources = pulse.header.tx_count, windows = pulse.header.window_count;
    if (passes < 1 || tx_time.dtype != DType::f64 || rcv_time.dtype != DType::f64 ||
        tx_time.device == Device::cuda || rcv_time.device == Device::cuda || !tx_time.data ||
        !rcv_time.data || tx_time.rank != 1 || rcv_time.rank != 1 || tx_time.shape[0] < sources ||
        rcv_time.shape[0] < windows)
      return false;
    const double* tx = static_cast<const double*>(tx_time.data);
    const double* rcv = static_cast<const double*>(rcv_time.data);
    for (std::int64_t w = 0; w < windows; ++w) {
      const double earliest = rcv[w] - timing.lookback_s, latest = rcv[w] + history_after_s();
      const double slack = kHistorySlack * (std::abs(earliest) + std::abs(latest) + timing.pri_s);
      const double* begin = std::lower_bound(tx, tx + sources, earliest - slack);
      const double* end = std::upper_bound(begin, tx + sources, latest + slack);
      if (end - begin > passes) return false;
    }
    return true;
  }

  // With history every source is counted against every window, an upper
  // bound on the later look-back selection. Bytes count each element sample
  // once; they are a work allowance, not an allocation.
  Status Synthesizer::direct_work(const PulseBlock& pulse,
                                  std::int32_t samples,
                                  std::int64_t& sources,
                                  std::int64_t& paths,
                                  std::int64_t& bytes) const noexcept {
    if (!direct_path) {
      sources = paths = bytes = 0;
      return success();
    }
    if (!timeline || samples < 1 || pulse.header.window_count < 0 || pulse.header.tx_count < 0 ||
        pulse.channels.shape[0] < 1)
      return invalid("direct PD work dimensions are invalid");
    const auto multiply = [](std::int64_t& value, std::int64_t factor) noexcept {
      if (factor && value > INT64_MAX / factor) return false;
      value *= factor;
      return true;
    };
    std::int64_t pairs = pulse.header.window_count;
    if (!multiply(pairs,
                  receive_history() ? pulse.header.tx_count : std::max(1, timing.ddm_transmitters)))
      return failure(StatusCode::work_limit, "direct PD source work overflows int64");
    std::int64_t legs = pairs;
    if (!multiply(legs, pulse.channels.shape[0]))
      return failure(StatusCode::work_limit, "direct PD path work overflows int64");
    std::int64_t contributions = legs;
    if (!multiply(contributions, samples) ||
        !multiply(contributions, static_cast<std::int64_t>(sizeof(c64))))
      return failure(StatusCode::work_limit, "direct PD sample work overflows int64");
    sources = pairs;
    paths = legs;
    bytes = contributions;
    return success();
  }

  std::size_t SynthesisScratch::sort_temp_bytes(std::size_t items) noexcept {
    if (items == 0 || items > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return 0;
    std::size_t bytes = 0;
    cub::DoubleBuffer<std::uint32_t> keys(nullptr, nullptr), values(nullptr, nullptr);
    return cub::DeviceRadixSort::SortPairs(nullptr,
                                           bytes,
                                           keys,
                                           values,
                                           static_cast<int>(items),
                                           0,
                                           32) == cudaSuccess
               ? bytes
               : 0;
  }

  // Check the output and its aliasing, fill the FD weights if needed, publish
  // the output descriptor and queue one zero fill, so an empty scene still
  // yields a cleared signal.
  Status Synthesizer::begin_block(const PulseBlock& pulse,
                                  SignalBlock& out,
                                  const ExecCtx& ctx) const noexcept {
    SignalBlock candidate = out;
    Status status = preflight_block(pulse, out.header.n_samp, ctx, candidate.header);
    if (!is_ok(status)) return status;
    const std::int64_t dims[]{candidate.header.n_ch,
                              candidate.header.n_win,
                              candidate.header.n_samp};
    status = view(candidate.data, DType::c64, Device::cuda, dims);
    if (is_ok(status)) status = checked_signal(candidate, candidate.header);
    if (is_ok(status)) status = disjoint_views(candidate.data, pulse);
    if (is_ok(status) && fd_scale_s > 0) status = disjoint_views(candidate.data, fd_weights);
    if (!is_ok(status)) return status;

    status = prepare_fd_weights(ctx);
    if (!is_ok(status)) return status;

    const std::size_t bytes = static_cast<std::size_t>(candidate.header.n_ch) *
                              candidate.header.n_win * candidate.header.n_samp * sizeof(c64);
    out = candidate;
    return bytes ? cuda_status(cudaMemsetAsync(out.data.data, 0, bytes, ctx.stream)) : success();
  }

  // Validate all inputs and the output, resolve the phase clock and channel
  // map, then queue the coherent sums on ctx.stream (one launch per array
  // element). Zero samples or carriers leave the output unchanged.
  Status Synthesizer::accumulate(const PulseBlock& pulse,
                                 const CarrierBatch& batch,
                                 SignalBlock& out,
                                 const ExecCtx& ctx,
                                 const SynthesisScratch& scratch) const noexcept {
    if (fd_scale_s > 0 && !fd_weights_queued)
      return invalid("physical FD accumulation requires begin_block first");
    SignalBlockHeader expected{};
    Status status = preflight_block(pulse, out.header.n_samp, ctx, expected);
    if (is_ok(status)) status = checked_signal(out, expected);
    if (is_ok(status)) status = preflight_carrier(pulse, batch, expected, ctx);
    if (is_ok(status)) status = disjoint_views(out.data, pulse);
    if (is_ok(status)) status = disjoint_views(out.data, batch);
    if (is_ok(status) && fd_scale_s > 0) status = disjoint_views(out.data, fd_weights);
    if (!is_ok(status)) return status;

    PhaseClock clock{};
    status = phase_clock(*this, pulse, clock);
    if (!is_ok(status)) return status;
    std::uint32_t mapping = 0;
    status = channels(pulse, mapping);
    if (!is_ok(status)) return status;
    const std::size_t count = static_cast<std::size_t>(out.header.n_win) * out.header.n_samp;
    unsigned blocks = 0;
    status = sample_grid(count, blocks);
    if (!is_ok(status)) return status;

    const bool spatial = pulse.device.rx_phase_center.rank != 0;
    const std::int32_t channels_count = spatial ? out.header.n_ch : 1;
    // The kernels borrow the waveform form's device tables.
    WaveformForm waveform_form{};
    if (domain == Domain::fast_time) {
      status = device_form(waveform_form);
      if (!is_ok(status)) return status;
    }
    const Link link{tx_loss, clock, intra_pulse_velocity, receive_history(), timing.lookback_s};
    // Large batches give each sample a thread block; small ones keep one
    // thread per sample.
    const bool split = batch.header.n_carriers >= kSplitCarriers;
    if (split && count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return unsupported("sample tensor exceeds the CUDA launch grid representation");
    // With the stage's scratch and no echo history (each window then has
    // only its nominal source), a batch that forms_rows forms its carrier
    // terms once: fast time with an LFM, rectangular or phase-coded pulse then
    // sums by sample recurrence from kTdRecurrenceCarriers, and from
    // kLargeBatchCarriers stepped FD sums by frequency recurrence and the
    // others by sum_rows. With echo history, a fast-time batch that sums by
    // recurrence does so once per look-back source (history_passes); the
    // others keep the direct sum.
    const int passes = !link.history ? 1 : history_fits(pulse) ? history_passes() : 0;
    const std::size_t windows = static_cast<std::size_t>(out.header.n_win),
                      carriers = static_cast<std::size_t>(batch.header.n_carriers),
                      samples = static_cast<std::size_t>(out.header.n_samp);
    const int slots = spatial ? 1 : out.header.n_ch;
    const auto elements = [](const TensorView& view) noexcept {
      std::size_t value = 1;
      for (std::uint8_t axis = 0; axis < view.rank; ++axis)
        value *= static_cast<std::size_t>(view.shape[axis]);
      return value;
    };
    // Windows the scratch holds at once: all of the block's without history
    // (the planner sized it for the block); with history a chunk, which the
    // stage bounds by a share of the device budget. The stage sizes every
    // buffer for its largest batch, and a smaller batch needs less of each
    // per window, by a different ratio for each (the partials scale with the
    // batch's carrier groups, the rows and bins with its carriers), so the
    // chunk is the fewest windows any buffer holds. It is also kept within the
    // recurrence's launch grid and 32-bit sort.
    const std::size_t row_words = SynthesisScratch::row_words(carriers, slots);
    // Partial sums per window: fast time keeps the groups the batch can fill.
    const std::size_t groups = recurrence_groups(carriers);
    const std::size_t partial_values = SynthesisScratch::partial_values(samples, slots, groups);
    const std::size_t tile = domain == Domain::fd_stepped ? kRecurrenceTile : kTdTile;
    const unsigned tiles = static_cast<unsigned>((samples + tile - 1) / tile);
    std::size_t chunk = windows;
    if (link.history) {
      const std::size_t per_window =
          partial_values + SynthesisScratch::history_values(samples, slots);
      const std::size_t bin_words =
          domain == Domain::fast_time ? SynthesisScratch::bin_words(carriers, samples) : 0;
      const auto holds = [&](const TensorView& view, std::size_t words) {
        return view.data && words ? elements(view) / words : 0;
      };
      chunk = std::min(
          {windows,
           holds(scratch.partials, per_window),
           holds(scratch.rows, row_words),
           bin_words ? holds(scratch.bins, bin_words) : windows,
           std::size_t{65535} / static_cast<std::size_t>(slots),
           carriers ? static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) / carriers
                    : 0});
      // The sort's storage grows with its items; the rows bound keeps them
      // within the stage's, so this rarely shortens the chunk.
      if (bin_words)
        while (chunk > 0 && SynthesisScratch::sort_temp_bytes(chunk * carriers) >
                                (scratch.sort_temp.data ? elements(scratch.sort_temp) : 0))
          --chunk;
      if (tiles > kMaximumRecurrenceTiles) chunk = 0;
    }
    // The recurrence's grid has the sample tiles on y and the chunk's windows
    // times slots on z, each at most 65,535; a batch whose grid does not fit
    // keeps the direct sum (with history the chunk is already 0).
    const bool grid_fits =
        tiles <= kMaximumRecurrenceTiles && chunk * static_cast<std::size_t>(slots) <= 65535;
    const bool use_rows = !timing.ddm_transmitters &&
                          forms_rows(static_cast<std::int64_t>(carriers)) && scratch.rows.data &&
                          passes > 0 && chunk > 0 && (grid_fits || !sums_by_recurrence());
    const bool recurrence = use_rows && sums_by_recurrence();
    CarrierRows rows{};
    c128* partials = nullptr;
    c128* history_sums = nullptr;  // the chunk's c128[window, slot, sample] with history
    unsigned row_blocks = 0, finish_blocks = 0, offset_blocks = 0;
    std::size_t bin_items = 0, sort_bytes = 0;
    if (use_rows) {
      if (scratch.rows.dtype != DType::f64 || elements(scratch.rows) < chunk * row_words)
        return invalid("synthesis carrier rows are smaller than the batch");
      rows = {static_cast<c128*>(scratch.rows.data),
              static_cast<double*>(scratch.rows.data) + chunk * 2 * slots * carriers,
              slots};
      status = sample_grid(chunk * carriers, row_blocks);
      if (!is_ok(status)) return status;
      if (recurrence) {
        if (scratch.partials.dtype != DType::c128 ||
            elements(scratch.partials) <
                chunk * (partial_values +
                         (link.history ? SynthesisScratch::history_values(samples, slots) : 0)))
          return invalid("synthesis partial sums are smaller than the block");
        if (tiles > 65535 || chunk * slots > 65535)
          return unsupported("synthesis recurrence grid exceeds the CUDA launch grid");
        partials = static_cast<c128*>(scratch.partials.data);
        if (link.history) history_sums = partials + chunk * partial_values;
        if (domain == Domain::fast_time) {
          // The carrier bins: four u32 arrays of chunk * carriers, then the
          // offsets, and the sort's temporary storage.
          bin_items = chunk * carriers;
          if (bin_items > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
            return unsupported("fast-time recurrence batch exceeds 2^31 (window, carrier) pairs");
          if (scratch.bins.dtype != DType::u32 ||
              elements(scratch.bins) < chunk * SynthesisScratch::bin_words(carriers, samples))
            return invalid("synthesis carrier bins are smaller than the batch");
          sort_bytes = SynthesisScratch::sort_temp_bytes(bin_items);
          if (sort_bytes == 0 || scratch.sort_temp.dtype != DType::u8 ||
              elements(scratch.sort_temp) < sort_bytes)
            return invalid("synthesis carrier sort storage is smaller than the batch");
          status = sample_grid(chunk * (tiles + 1), offset_blocks);
          if (!is_ok(status)) return status;
        }
        status = sample_grid(chunk * slots * samples, finish_blocks);
        if (!is_ok(status)) return status;
      }
    }
    const bool chirp = waveform_form.family == WaveformFamily::lfm,
               coded = waveform_form.family == WaveformFamily::phase_code;
    const PulseLaw law{chirp ? waveform_form.lfm.slope_hz_per_s : 0,
                       chirp ? waveform_form.lfm.bandwidth_hz : 0,
                       waveform_form.sample_origin_s,
                       waveform_form.support_end_s,
                       coded ? waveform_form.phase_code.chips : nullptr,
                       coded ? waveform_form.phase_code.edges_s : nullptr,
                       coded ? waveform_form.phase_code.count : 0};
    // Tiles a carrier binned at b can reach beyond b: its pulse's tiles plus
    // the bin's one-tile lead and a tile for rounding on each side.
    const std::int32_t span = static_cast<std::int32_t>(
        std::ceil((law.end_s - law.origin_s) / (kTdTile * out.header.axis_step)) + 3);
    cudaError_t sort_status = cudaSuccess;
    const auto launch = [&](auto response, int receive_channel) {
      using Response = decltype(response);
      const auto prepare = [&](SourcePass pass) {
        prepare_carriers<Response><<<row_blocks, 128, 0, ctx.stream>>>(synthesis_pulse(pulse),
                                                                       batch,
                                                                       out,
                                                                       link,
                                                                       response,
                                                                       mapping,
                                                                       receive_channel,
                                                                       rows,
                                                                       pass);
      };
      if (use_rows) {
        if constexpr (std::is_same_v<Response, SteppedFd>) {
          prepare(SourcePass{-1, 0, 0, static_cast<std::int32_t>(windows)});
          fd_recurrence<<<dim3(kCarrierGroups, tiles, static_cast<unsigned>(windows * slots)),
                          kRecurrenceThreads,
                          0,
                          ctx.stream>>>(out.header, carriers, rows, partials);
          fd_finish<<<finish_blocks, 128, 0, ctx.stream>>>(out,
                                                           partials,
                                                           slots,
                                                           receive_channel,
                                                           response,
                                                           link.clock);
        } else if (std::is_same_v<Response, FastTime> && recurrence) {
          // Bin the carriers by the first tile they reach, then sum each
          // tile over its bins only; with history, once per source pass.
          auto* words = static_cast<std::uint32_t*>(scratch.bins.data);
          cub::DoubleBuffer<std::uint32_t> keys(words, words + bin_items),
              values(words + 2 * bin_items, words + 3 * bin_items);
          std::uint32_t* offsets = words + 4 * bin_items;
          int end_bit = 1;
          while ((std::size_t{1} << end_bit) < chunk * (tiles + 1)) ++end_bit;
          const auto kernel = coded ? td_recurrence<true> : td_recurrence<false>;
          const SampleAxis axis = sample_axis(out.header);
          auto* const output = static_cast<c64*>(out.data.data);
          for (std::size_t first = 0; first < windows; first += chunk) {
            const std::size_t chunk_windows = std::min(chunk, windows - first);
            const std::size_t items = chunk_windows * carriers,
                              bin_count = chunk_windows * (tiles + 1);
            for (int k = 0; k < passes; ++k) {
              const SourcePass pass{
                  link.history ? k : -1,
                  link.lookback_s,
                  static_cast<std::int32_t>(first),
                  static_cast<std::int32_t>(chunk_windows),
                  out.header.axis0,
                  static_cast<double>(out.header.n_samp - 1) * out.header.axis_step,
                  law.origin_s};
              prepare(pass);
              td_bin_keys<<<row_blocks, 128, 0, ctx.stream>>>(synthesis_pulse(pulse),
                                                              axis,
                                                              carriers,
                                                              rows,
                                                              law,
                                                              static_cast<std::int32_t>(tiles),
                                                              pass,
                                                              keys.Current(),
                                                              values.Current());
              std::size_t temp_bytes = sort_bytes;
              const cudaError_t sorted = cub::DeviceRadixSort::SortPairs(scratch.sort_temp.data,
                                                                         temp_bytes,
                                                                         keys,
                                                                         values,
                                                                         static_cast<int>(items),
                                                                         0,
                                                                         end_bit,
                                                                         ctx.stream);
              if (sort_status == cudaSuccess) sort_status = sorted;
              td_bin_offsets<<<offset_blocks, 128, 0, ctx.stream>>>(keys.Current(),
                                                                    items,
                                                                    bin_count,
                                                                    offsets);
              const CarrierBins bins{values.Current(),
                                     offsets,
                                     static_cast<std::int32_t>(tiles),
                                     span};
              kernel<<<dim3(static_cast<unsigned>((groups + kTdGroupsPerBlock - 1) /
                                                  kTdGroupsPerBlock),
                            tiles,
                            static_cast<unsigned>(chunk_windows * slots)),
                       kRecurrenceThreads,
                       0,
                       ctx.stream>>>(synthesis_pulse(pulse),
                                     axis,
                                     carriers,
                                     rows,
                                     law,
                                     bins,
                                     pass,
                                     static_cast<unsigned>(groups),
                                     partials);
              td_finish<<<finish_blocks, 128, 0, ctx.stream>>>(synthesis_pulse(pulse),
                                                               axis,
                                                               output,
                                                               partials,
                                                               slots,
                                                               receive_channel,
                                                               link.clock,
                                                               pass,
                                                               static_cast<int>(groups),
                                                               history_sums,
                                                               k + 1 == passes);
            }
          }
        } else {
          prepare(SourcePass{-1, 0, 0, static_cast<std::int32_t>(windows)});
          sum_rows<Response><<<static_cast<unsigned>(count), kSplitThreads, 0, ctx.stream>>>(
              synthesis_pulse(pulse),
              batch,
              out,
              link,
              response,
              receive_channel,
              rows);
        }
      } else if (split)
        sum_kernel<Response, true>
            <<<static_cast<unsigned>(count), kSplitThreads, 0, ctx.stream>>>(synthesis_pulse(pulse),
                                                                             batch,
                                                                             out,
                                                                             link,
                                                                             response,
                                                                             mapping,
                                                                             receive_channel);
      else
        sum_kernel<Response><<<blocks, 128, 0, ctx.stream>>>(synthesis_pulse(pulse),
                                                             batch,
                                                             out,
                                                             link,
                                                             response,
                                                             mapping,
                                                             receive_channel);
    };
    for (int ch = 0; count && batch.header.n_carriers && ch < channels_count; ++ch) {
      const int receive_channel = spatial ? ch : -1;
      if (domain == Domain::dechirped)
        launch(dechirped_response(*this), receive_channel);
      else if (domain == Domain::fd_stepped)
        launch(SteppedFd{fd_scale_s > 0 ? static_cast<const c64*>(fd_weights.data) : nullptr},
               receive_channel);
      else
        launch(FastTime{waveform_form, integer_sample_hold}, receive_channel);
      status = sort_status == cudaSuccess ? launch_status() : cuda_status(sort_status);
      if (!is_ok(status)) return status;
    }
    return count && batch.header.n_carriers ? launch_status() : success();
  }

  // Host-only checks of a carrier batch: identity, layout, applied factors,
  // velocity and work limits. Carriers must come from a scatter stage's
  // per-carrier step: projected, with both antennas and the propagation applied.
  Status Synthesizer::preflight_carrier(const PulseBlock& pulse,
                                        const CarrierBatch& batch,
                                        const SignalBlockHeader& output,
                                        const ExecCtx& ctx) const noexcept {
    SignalBlockHeader expected{};
    Status status = preflight_block(pulse, output.n_samp, ctx, expected);
    if (is_ok(status)) status = validate(batch);
    if (is_ok(status)) status = disjoint_views(TensorView{}, batch);
    if (!is_ok(status)) return status;
    constexpr std::uint32_t link = kAppliedTxGain | kAppliedRxGain | kAppliedAtmosphere;
    if ((batch.header.presence & kHasPathCorrection) && expected.domain != Domain::fd_stepped)
      return unsupported("carrier path correction requires stepped-frequency synthesis");
    if (batch.header.amp_form != AmpForm::projected || (batch.header.applied & link) != link)
      return unsupported(
          "synthesis needs projected carriers with both antennas and the propagation applied; "
          "connect it to a scatter stage's carrier output");
    if (intra_pulse_velocity && batch.header.n_carriers && !(batch.header.presence & kHasVelocity))
      return unsupported("intra-pulse velocity synthesis requires carrier velocities");
    const bool spatial = pulse.device.rx_phase_center.rank != 0;

    if (batch.header.block_index != expected.block_index ||
        batch.header.n_tx != pulse.header.tx_count || batch.header.n_ch != 1 ||
        batch.header.n_pol != (spatial ? 1 : expected.n_ch) || batch.arrays.anchor.device_id != 0)
      return invalid("point carrier block/TX/channel/device identity differs");
    if (batch.header.freq_dep != FreqDep::none || batch.spectra || batch.header.n_terms != 1 ||
        batch.arrays.entry_pos.dtype != DType::f64 ||
        batch.header.layout == CarrierLayout::per_tx_channel ||
        batch.header.presence & (kHasExitPos | kHasInternalPath | kHasFreqTableId | kHasTec |
                                 kHasSourceEmission | kHasSpectralCurves))
      return unsupported("point carrier payload is unsupported");

    if (ctx.limits) {
      const std::int64_t paths =
          static_cast<std::int64_t>(batch.header.n_carriers) * pulse.header.window_count *
          (receive_history() ? pulse.header.tx_count : std::max(1, timing.ddm_transmitters)) *
          (spatial ? output.n_ch : 1);
      status = check_work_limits(*ctx.limits,
                                 paths,
                                 paths,
                                 paths * expected.n_ch * static_cast<std::int64_t>(sizeof(c64)));
      if (!is_ok(status)) return status;
    }
    return success();
  }

  // Require an optional input signal to match this block's output metadata.
  Status Synthesizer::preflight_signal(const PulseBlock& pulse,
                                       const SignalBlock& signal,
                                       const SignalBlockHeader& output,
                                       const ExecCtx& ctx) const noexcept {
    SignalBlockHeader expected{};
    const Status status = preflight_block(pulse, output.n_samp, ctx, expected);
    return is_ok(status) ? checked_signal(signal, expected) : status;
  }

  // Add an already synthesized signal sample by sample. Any overlap between
  // input and output is refused.
  Status Synthesizer::add_signal(const PulseBlock& pulse,
                                 const SignalBlock& in,
                                 SignalBlock& out,
                                 const ExecCtx& ctx) const noexcept {
    if (fd_scale_s > 0)
      return unsupported("physical FD cannot aggregate unreferenced signal inputs");
    SignalBlockHeader expected{};
    Status status = preflight_block(pulse, out.header.n_samp, ctx, expected);
    if (is_ok(status)) status = checked_signal(in, expected);
    if (is_ok(status)) status = checked_signal(out, expected);
    if (is_ok(status)) status = disjoint_views(out.data, in.data);
    if (is_ok(status)) status = disjoint_views(out.data, pulse);
    if (!is_ok(status)) return status;

    const std::size_t count =
        static_cast<std::size_t>(out.header.n_ch) * out.header.n_win * out.header.n_samp;
    unsigned blocks = 0;
    status = sample_grid(count, blocks);
    if (!is_ok(status)) return status;
    if (count)
      add_kernel<<<blocks, 128, 0, ctx.stream>>>(static_cast<const c64*>(in.data.data),
                                                 static_cast<c64*>(out.data.data),
                                                 count);
    return count ? launch_status() : success();
  }

  // Check the finished output. Nothing is synchronized here.
  Status Synthesizer::end_block(const PulseBlock& pulse,
                                SignalBlock& out,
                                const ExecCtx& ctx) const noexcept {
    SignalBlockHeader expected{};
    const Status status = preflight_block(pulse, out.header.n_samp, ctx, expected);
    return is_ok(status) ? checked_signal(out, expected) : status;
  }

  // Add the direct path once, after every carrier and signal input. The gain
  // table holds one TX x RX antenna voltage product per source row and channel.
  Status Synthesizer::add_direct(const PulseBlock& pulse,
                                 const TensorView& gain,
                                 SignalBlock& out,
                                 const ExecCtx& ctx) const noexcept {
    if (!direct_path) return invalid("synthesizer has no direct path");
    SignalBlockHeader expected{};
    Status status = preflight_block(pulse, out.header.n_samp, ctx, expected);
    if (is_ok(status)) status = checked_signal(out, expected);
    if (is_ok(status)) status = disjoint_views(out.data, pulse);
    if (is_ok(status)) status = disjoint_views(out.data, gain);
    if (!is_ok(status)) return status;
    const std::int64_t gain_dims[] = {pulse.header.tx_count, out.header.n_ch};
    if (gain.dtype != DType::c64 || gain.device != Device::cuda || gain.rank != 2 ||
        gain.shape[0] != gain_dims[0] || gain.shape[1] != gain_dims[1])
      return invalid("direct-path antenna gain table differs");
    status = validate_dense_view(gain);
    if (!is_ok(status)) return status;

    PhaseClock clock{};
    status = phase_clock(*this, pulse, clock);
    if (!is_ok(status)) return status;
    const std::size_t count =
        static_cast<std::size_t>(out.header.n_ch) * out.header.n_win * out.header.n_samp;
    unsigned blocks = 0;
    status = sample_grid(count, blocks);
    if (!is_ok(status) || !count) return status;

    const auto* gains = static_cast<const c64*>(gain.data);
    const Link link{tx_loss, clock, intra_pulse_velocity, receive_history(), timing.lookback_s};
    if (domain == Domain::dechirped) {
      direct_kernel<<<blocks, 128, 0, ctx.stream>>>(synthesis_pulse(pulse),
                                                    out,
                                                    dechirped_response(*this),
                                                    link,
                                                    gains);
      return launch_status();
    }
    WaveformForm waveform_form{};
    status = device_form(waveform_form);
    if (!is_ok(status)) return status;
    direct_kernel<<<blocks, 128, 0, ctx.stream>>>(synthesis_pulse(pulse),
                                                  out,
                                                  FastTime{waveform_form, integer_sample_hold},
                                                  link,
                                                  gains);
    return launch_status();
  }
}  // namespace curf::scene::detail
