// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/contracts/validation.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulation/radio/direct_path_math.cuh>
#include <curf/simulation/radio/fmcw_phase.cuh>
#include <curf/simulation/radio/receiver_effect.hpp>
#include <type_traits>

#include "radio/device_math.cuh"
#include "synthesis/kernel_parameters.hpp"
#include "synthesis/synthesis_pulse.hpp"

namespace curf::scene::detail {
  using radio::disjoint_views;
  namespace {
    // One source -> scatterer -> receiver path: source/window/sample indices,
    // scene positions, both leg lengths (m), the two-way delay and the
    // source-relative sample time (s), and the source carrier (Hz).
    struct Path {
      std::size_t tx, window, sample;
      DVec transmitter, receiver, point;
      double tx_range, rx_range, delay_s, carrier_hz, sample_time_s;
      double path_correction_m = 0;
    };

    __device__ double path_correction(const CarrierBatch& batch, std::size_t row) {
      return batch.header.presence & kHasPathCorrection
                 ? device_pointer<float>(batch.arrays.internal_path)[row]
                 : 0;
    }

    // Target motion within one transmission (zero with stop-and-hop motion):
    // the narrowband Doppler phase at the source carrier, in cycles, and the
    // two-way delay rate (s/s) so a ramp can evaluate its delay sample by sample.
    struct Motion {
      double cycles, delay_rate;
    };

    // Complex envelope and carrier phase of one path. The kernel multiplies
    // coefficient * scale * shape * phase in that order.
    struct Response {
      c128 shape, phase;
    };

    // TX loss, oscillator clock and source selection shared by domains.
    struct Link {
      double tx_loss;
      PhaseClock clock;
      bool intra_pulse_velocity, history;
      double lookback_s;
    };

    // Fast-time pulsed return: the delayed transmitted envelope at the
    // source-relative sample time, times exp(-i*2*pi*fc*delay). The waveform
    // form's device tables borrow the bound waveform model.
    struct FastTime {
      WaveformForm waveform;
      bool hold;

      // Sources are in time order, so once a source's waveform starts after
      // this sample no later source can reach it either. Integer hold allows
      // half a sample for its ties-to-even receive rounding.
      __device__ bool after_sample(double sample_time_s, double step_s) const {
        return sample_time_s + (hold ? 0.5 * step_s : 0) < waveform.sample_origin_s;
      }

      __device__ c128 coefficient(c128 value) const { return value; }

      // Integer hold rounds receive time and floors propagation delay. Outside
      // the pulse the shape is zero and the carrier phase is not evaluated.
      __device__ Response evaluate(const SynthesisPulse&,
                                   const SignalBlockHeader& header,
                                   const Path& path,
                                   PhaseClock clock,
                                   Motion motion) const {
        const c128 shape =
            delayed_envelope(waveform, hold, path.sample_time_s, path.delay_s, header.axis_step);
        if (shape == c128{0, 0}) return {shape, {1, 0}};
        return {shape,
                phase_value(reference_cycles(clock, path.carrier_hz) -
                            reduced_product(path.carrier_hz, path.delay_s) - motion.cycles)};
      }
    };

    // Stepped-frequency return at RF sample frequency f: the prepared
    // normalized waveform spectrum times exp(-i*2*pi*f*tau), with tau the
    // two-way path difference relative to the window's scene reference point.
    struct SteppedFd {
      const c64* weights;

      __device__ bool after_sample(double, double) const { return false; }

      __device__ c128 coefficient(c128 value) const { return value; }

      __device__ static double delay(const Path& path, DVec srp) {
        const double length = length_difference(path.transmitter, path.point, srp) +
                              length_difference(path.receiver, path.point, srp);
        return (path.path_correction_m == 0 ? length : length + path.path_correction_m) /
               kSpeedOfLight;
      }

      __device__ Response evaluate(const SynthesisPulse& pulse,
                                   const SignalBlockHeader& header,
                                   const Path& path,
                                   PhaseClock clock,
                                   Motion motion) const {
        const DVec srp = vector(pulse.device.srp, path.window);
        const double delay_s = delay(path, srp);
        const double frequency_hz =
            header.axis0 + static_cast<double>(path.sample) * header.axis_step;
        c128 shape{1, 0};
        if (weights)
          shape = {static_cast<double>(weights[path.sample].real()),
                   static_cast<double>(weights[path.sample].imag())};
        return {shape,
                phase_value(reference_cycles(clock, frequency_hz) -
                            reduced_product(frequency_hz, delay_s) - motion.cycles)};
      }
    };

    // Dechirped FMCW return LO * conj(RX) of one ramp, in cycles: f0*tau, the
    // RX-minus-TX oscillator origin, the LO law at LO-local time u and minus
    // the source law at the delayed source-local time v = t - tau. Each source
    // ramp is gated to its own half-open support [0, L). The received-field
    // coefficient enters conjugated. Ramp laws come from the waveform, chosen
    // by each transmission's waveform ID; the LO is the window's nominal
    // transmission. f0 is the timeline's RF start frequency. With in-ramp
    // motion the delay grows as tau + delay_rate * t over the ramp, which gives
    // the beat its Doppler shift and its small range drift.
    struct Dechirped {
      double start_hz, duration_s;
      WaveformForm::Fmcw laws[2];
      int ddm_history_ramps = -1;

      // A source ramp that starts after this sample cannot reach it.
      __device__ bool after_sample(double sample_time_s, double) const { return sample_time_s < 0; }

      __device__ c128 coefficient(c128 value) const { return cuda::std::conj(value); }

      __device__ Response evaluate(const SynthesisPulse& pulse,
                                   const SignalBlockHeader& header,
                                   const Path& path,
                                   PhaseClock clock,
                                   Motion motion) const {
        const std::uint32_t* waveform_ids = device_pointer<std::uint32_t>(pulse.device.waveform_id);
        const std::int32_t lo_row =
            device_pointer<std::int32_t>(pulse.device.nominal_tx)[path.window];
        const WaveformForm::Fmcw& source = laws[waveform_ids[path.tx]];
        const WaveformForm::Fmcw& lo = laws[waveform_ids[lo_row]];
        const double delay_s = path.delay_s + motion.delay_rate * path.sample_time_s;
        const double v = path.sample_time_s - delay_s;
        if (v < 0 || v >= duration_s) return {{0, 0}, {1, 0}};
        const double u = header.axis0 + static_cast<double>(path.sample) * header.axis_step;
        const double code_phase =
            pulse.device.code_phase_cycles.rank
                ? device_pointer<double>(pulse.device.code_phase_cycles)[path.tx]
                : 0;
        // Dechirped IQ is LO times conjugate(received). Only the RF emission is coded.
        return {{1, 0},
                phase_value(reduced_product(start_hz, delay_s) - reference_cycles(clock, start_hz) -
                            code_phase + radio::fmcw_modulation_phase_fraction(lo, u) -
                            radio::fmcw_modulation_phase_fraction(source, v))};
      }
    };

    // Carriers per row from which a launch splits each sample's carriers across
    // a thread block; smaller batches keep one thread per sample and skip the
    // block reduction.
    inline constexpr int kSplitCarriers = kLargeBatchCarriers;
    // Threads of a split thread block: a power of two for the fixed-order tree.
    inline constexpr unsigned kSplitThreads = 128;
    // Resident split blocks per SM requested from the compiler. The split kernel
    // is latency bound; 8 (64 registers, spills held in L1) was fastest on H100
    // for a 284k-carrier batch: 68 ms against 103 ms unbounded at 144 registers.
    inline constexpr int kSplitBlocksPerSm = 8;

    // Combine two compensated partial sums: add the other's sum, then remove its
    // correction (its value is sum - correction).
    __device__ void combine(double& sum,
                            double& correction,
                            double other_sum,
                            double other_correction) {
      compensated(other_sum, sum, correction);
      compensated(-other_correction, sum, correction);
    }

    // With PD receive history, the first source a window at receive_time_s
    // hears: the first whose transmission lies within lookback_s of it.
    // Sources are in time order, so a binary search over the cached clocks.
    __device__ std::size_t first_history_source(const SynthesisPulse& pulse,
                                                double receive_time_s,
                                                double lookback_s) {
      std::size_t left = 0, right = pulse.header.tx_count;
      while (left < right) {
        const std::size_t middle = left + (right - left) / 2;
        if (device_pointer<double>(pulse.device.tx_time)[middle] < receive_time_s - lookback_s)
          left = middle + 1;
        else
          right = middle;
      }
      return left;
    }

    // Choose a contiguous range of source rows. DDM groups are ramp-major,
    // so both ramps of a triangle still have their own source rows.
    template <class Evaluator>
    __device__ void source_bounds(const SynthesisPulse& pulse,
                                  const Evaluator& response,
                                  std::size_t nominal,
                                  bool history,
                                  double receive_time_s,
                                  double lookback_s,
                                  std::size_t& first,
                                  std::size_t& last) {
      if constexpr (std::is_same_v<Evaluator, Dechirped>) {
        if (response.ddm_history_ramps >= 0) {
          const auto tx = static_cast<std::size_t>(transmitters_per_ramp(pulse));
          const std::size_t earlier = static_cast<std::size_t>(response.ddm_history_ramps) * tx;
          first = earlier < nominal ? nominal - earlier : 0;
          last = nominal + tx;
          return;
        }
      }
      first = history ? first_history_source(pulse, receive_time_s, lookback_s) : nominal;
      last = history ? pulse.header.tx_count : nominal + 1;
    }

    // Receiver-input amplitude scale of one path. Coefficients already
    // contain sqrt(RCS), the target phase, both antenna fields, the receive
    // aperture and the propagation loss; this adds sqrt(P / tx_loss) and the
    // 1/(4*pi*Rt*Rr) spreading, giving receiver-input sqrt(W).
    __device__ double path_scale(const CarrierBatch& batch,
                                 const Link& link,
                                 const Path& path,
                                 double power) {
      return receive_scale(batch.header.applied, power, path.tx_range, path.rx_range, link.tx_loss);
    }

    // Two-way range rate of a carrier over its transmission, as the Doppler
    // at the source carrier (Hz) and the delay rate (s/s). Each leg's rate is
    // the carrier's velocity relative to that leg's endpoint: the source
    // transmitter's velocity on the transmit leg, the window receiver's on the
    // receive leg (array elements share it). Transmission-to-transmission
    // motion is already in the geometry; positions and legs stay fixed within it.
    __device__ void motion_rates(const SynthesisPulse& pulse,
                                 const CarrierBatch& batch,
                                 std::size_t row,
                                 const Path& path,
                                 double& doppler_hz,
                                 double& delay_rate) {
      const TensorView& velocity = batch.arrays.velocity;
      DVec target_velocity{};
      if (velocity.dtype == DType::f64)
        target_velocity = vector(velocity, row);
      else {
        const float* words = device_pointer<float>(velocity) + 3 * row;
        target_velocity = {words[0], words[1], words[2]};
      }
      const float* tx_words = device_pointer<float>(pulse.device.tx_vel) + 3 * path.tx;
      const float* rx_words = device_pointer<float>(pulse.device.rcv_vel) + 3 * path.window;
      const DVec tx_relative{target_velocity.x - tx_words[0],
                             target_velocity.y - tx_words[1],
                             target_velocity.z - tx_words[2]},
          rx_relative{target_velocity.x - rx_words[0],
                      target_velocity.y - rx_words[1],
                      target_velocity.z - rx_words[2]};
      const double range_rate_mps =
          dot(tx_relative, subtract(path.point, path.transmitter)) / path.tx_range +
          dot(rx_relative, subtract(path.point, path.receiver)) / path.rx_range;
      doppler_hz = path.carrier_hz / kSpeedOfLight * range_rate_mps;
      delay_rate = range_rate_mps / kSpeedOfLight;
    }

    // The receive phase center for a path from source tx with intra-pulse
    // velocity: every position then starts at the source's transmit instant
    // and moves linearly from it, so the window's receiver (posed at its
    // receive time) is moved back by its velocity times the receive-minus-
    // transmit time. Without receive history that time is zero; with it, an
    // earlier source's echo would otherwise count the receiver's motion twice
    // (once in the pose, once in motion_rates).
    __device__ DVec receiver_at_source(const SynthesisPulse& pulse,
                                       const Link& link,
                                       DVec receiver,
                                       std::size_t tx,
                                       std::size_t window) {
      return link.intra_pulse_velocity ? receiver_at_transmit(pulse.device, receiver, tx, window)
                                       : receiver;
    }

    // Combine a split block's compensated per-thread sums in a fixed tree
    // order over pairs (t, t + width). Returns true for thread 0, which then
    // holds the block's sums.
    __device__ bool reduce_split(double (&real_sum)[4],
                                 double (&imag_sum)[4],
                                 const double (&real_correction)[4],
                                 const double (&imag_correction)[4],
                                 int first_channel,
                                 int last_channel,
                                 int receive_channel) {
      __shared__ double partial[4][4][kSplitThreads];
      const unsigned thread = threadIdx.x;
      for (int channel = first_channel; channel < last_channel; ++channel) {
        const int local = receive_channel >= 0 ? 0 : channel;
        partial[local][0][thread] = real_sum[local];
        partial[local][1][thread] = real_correction[local];
        partial[local][2][thread] = imag_sum[local];
        partial[local][3][thread] = imag_correction[local];
      }
      __syncthreads();
      for (unsigned width = kSplitThreads / 2; width > 0; width /= 2) {
        if (thread < width)
          for (int channel = first_channel; channel < last_channel; ++channel) {
            const int local = receive_channel >= 0 ? 0 : channel;
            combine(partial[local][0][thread],
                    partial[local][1][thread],
                    partial[local][0][thread + width],
                    partial[local][1][thread + width]);
            combine(partial[local][2][thread],
                    partial[local][3][thread],
                    partial[local][2][thread + width],
                    partial[local][3][thread + width]);
          }
        __syncthreads();
      }
      if (thread != 0) return false;
      for (int channel = first_channel; channel < last_channel; ++channel) {
        const int local = receive_channel >= 0 ? 0 : channel;
        real_sum[local] = partial[local][0][0];
        imag_sum[local] = partial[local][2][0];
      }
      return true;
    }

    // Add a sample's sums to the physical channel's output plane; an array
    // launch keeps its sum in local slot zero.
    __device__ void write_sums(const SignalBlock& output,
                               std::size_t index,
                               const double (&real_sum)[4],
                               const double (&imag_sum)[4],
                               int first_channel,
                               int last_channel,
                               int receive_channel) {
      const std::size_t plane = static_cast<std::size_t>(output.header.n_win) *
                                static_cast<std::size_t>(output.header.n_samp);
      for (int channel = first_channel; channel < last_channel; ++channel) {
        const int local = receive_channel >= 0 ? 0 : channel;
        c64& destination = device_pointer<c64>(output.data)[channel * plane + index];
        destination = {
            static_cast<float>(static_cast<double>(destination.real()) + real_sum[local]),
            static_cast<float>(static_cast<double>(destination.imag()) + imag_sum[local])};
      }
    }

    // One thread owns one [window, sample]; with Split, one thread block owns it
    // and thread t sums carriers t, t + kSplitThreads, ..., after which the block
    // combines the threads' compensated sums in a fixed tree order, so the result
    // is deterministic. An array launch selects one RX element (receive_channel
    // >= 0); otherwise a sample sums up to four polarization channels. Output
    // order is [channel, window, sample]. Launches run in order on one stream and
    // write disjoint samples, so no atomics are needed. The response supplies the
    // domain's envelope and phase; geometry, link scaling, source selection and
    // compensated sums are shared. The warm-up launch (zero samples) returns
    // before any pointer read.
    template <class Evaluator, bool Split = false>
    __global__ void __launch_bounds__(128, Split ? kSplitBlocksPerSm : 1)
        sum_kernel(SynthesisPulse pulse,
                   CarrierBatch batch,
                   SignalBlock output,
                   Link link,
                   const __grid_constant__ Evaluator response,
                   std::uint32_t channel_map,
                   int receive_channel) {
      const std::size_t index =
          Split ? std::size_t(blockIdx.x) : std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const std::size_t samples = static_cast<std::size_t>(output.header.n_samp),
                        windows = static_cast<std::size_t>(output.header.n_win);
      if (index >= samples * windows) return;

      const std::size_t window = index / samples, sample = index % samples;
      const std::size_t nominal =
          static_cast<std::size_t>(device_pointer<std::int32_t>(pulse.device.nominal_tx)[window]);
      DVec receiver = vector(pulse.device.rcv_pos, window);
      if (receive_channel >= 0) {
        // The cache holds rotated scene-frame displacements (m) from the RX
        // reference pose, not absolute element positions.
        const float* offset = device_pointer<float>(pulse.device.rx_phase_center) +
                              3 * (receive_channel * windows + window);
        receiver = {receiver.x + offset[0], receiver.y + offset[1], receiver.z + offset[2]};
      }
      const int first_channel = receive_channel >= 0 ? receive_channel : 0;
      const int last_channel = receive_channel >= 0 ? receive_channel + 1 : output.header.n_ch;
      const double receive_time_s = device_pointer<double>(pulse.device.rcv_time)[window];
      const DVec block_anchor = vector(pulse.device.anchor, 0);

      // Up to four polarization sums; an array launch uses slot zero only.
      double real_sum[4]{}, imag_sum[4]{}, real_correction[4]{}, imag_correction[4]{};
      std::size_t first, last;
      source_bounds(pulse,
                    response,
                    nominal,
                    link.history,
                    receive_time_s,
                    link.lookback_s,
                    first,
                    last);

      for (std::size_t tx = first; tx < last; ++tx) {
        // Carriers are indexed by source TX row, even when the echo lands in
        // another receive window. Bring the carrier anchor into the block
        // anchor frame before computing the two legs.
        const DVec transmitter = vector(pulse.device.tx_pos, tx);
        const DVec source_receiver = receiver_at_source(pulse, link, receiver, tx, window);
        const DVec carrier_anchor =
            vector(batch.arrays.anchor, batch.arrays.anchor.rank == 1 ? 0 : tx);
        const DVec anchor_delta = subtract(carrier_anchor, block_anchor);
        const double carrier_hz = device_pointer<double>(pulse.device.carrier_hz)[tx];
        const double power =
            static_cast<double>(device_pointer<float>(pulse.device.peak_power_w)[tx]);
        // Time from this source's transmission to the receive sample; earlier
        // echoes keep their own source clock.
        const double sample_time_s =
            receive_time_s - device_pointer<double>(pulse.device.tx_time)[tx] +
            output.header.axis0 + static_cast<double>(sample) * output.header.axis_step;
        if (link.history && response.after_sample(sample_time_s, output.header.axis_step)) break;

        for (int point = Split ? static_cast<int>(threadIdx.x) : 0; point < batch.header.n_carriers;
             point += Split ? static_cast<int>(kSplitThreads) : 1) {
          const std::size_t row =
              batch.header.layout == CarrierLayout::static_c
                  ? static_cast<std::size_t>(point)
                  : tx * static_cast<std::size_t>(batch.header.n_carriers) + point;
          DVec target = vector(batch.arrays.entry_pos, row);
          target = {target.x + anchor_delta.x,
                    target.y + anchor_delta.y,
                    target.z + anchor_delta.z};
          const double tx_range = distance(transmitter, target),
                       rx_range = distance(source_receiver, target);
          const Path path{tx,
                          window,
                          sample,
                          transmitter,
                          source_receiver,
                          target,
                          tx_range,
                          rx_range,
                          (tx_range + rx_range) / kSpeedOfLight,
                          carrier_hz,
                          sample_time_s,
                          std::is_same_v<Evaluator, SteppedFd> ? path_correction(batch, row) : 0};

          const double scale = path_scale(batch, link, path, power);

          Motion motion{0, 0};
          if (link.intra_pulse_velocity) {
            double doppler_hz = 0;
            motion_rates(pulse, batch, row, path, doppler_hz, motion.delay_rate);
            if (doppler_hz != 0) motion.cycles = reduced_product(doppler_hz, sample_time_s);
          }

          const Response value = response.evaluate(pulse, output.header, path, link.clock, motion);
          for (int channel = first_channel; channel < last_channel; ++channel) {
            // Array elements all use polarization zero; never index the
            // packed polarization map with an element number.
            const int local = receive_channel >= 0 ? 0 : channel;
            const std::uint32_t pol =
                receive_channel >= 0 ? 0u : (channel_map >> (2 * channel)) & 3u;
            const c64 coefficient =
                device_pointer<c64>(batch.arrays.amplitude)[row * batch.header.n_pol + pol];
            const c128 contribution =
                response.coefficient(c128(static_cast<double>(coefficient.real()),
                                          static_cast<double>(coefficient.imag()))) *
                scale * value.shape * value.phase;
            compensated(contribution.real(), real_sum[local], real_correction[local]);
            compensated(contribution.imag(), imag_sum[local], imag_correction[local]);
          }
        }
      }

      if constexpr (Split)
        if (!reduce_split(real_sum,
                          imag_sum,
                          real_correction,
                          imag_correction,
                          first_channel,
                          last_channel,
                          receive_channel))
          return;
      write_sums(output, index, real_sum, imag_sum, first_channel, last_channel, receive_channel);
    }

    // Rows of sample-independent carrier terms (SynthesisScratch::rows) for
    // one launch: amplitude is c128[window, slot, carrier], the leading
    // response.coefficient(coefficient) * scale factor of every contribution;
    // aux is f64[window, 3, carrier]. Fast time and dechirped keep the two-way
    // delay, the in-pulse Doppler and the delay rate there; stepped FD keeps
    // the SRP-referenced delay tau and the per-step phasor exp(-i2pi df tau).
    struct CarrierRows {
      c128* amplitude;
      double* aux;
      int slots;
    };

    // The windows and the source each window's carrier rows are formed for.
    // Without receive history (pass < 0) a window has only its nominal source.
    // With history the fast-time recurrence runs one pass per look-back
    // source: pass k gives each window its k-th source from
    // first_history_source, so its rows, bins and sums are those of that one
    // source. Rows, bins, partials and pass sums hold windows window_first ..
    // window_first + window_count - 1 (a chunk; all of the block's windows
    // without history), indexed from the chunk's first.
    struct SourcePass {
      std::int32_t pass;
      double lookback_s;
      std::int32_t window_first, window_count;
      // With history: axis0 and (samples - 1) step of the window, and the
      // pulse origin; a source whose last sample time is before the origin
      // reaches no sample (td_bin_keys's own test at zero delay) and is skipped.
      double axis0, last_offset_s, origin_s;
    };

    // The source a window reads in `pass`, or -1 when the window has fewer
    // look-back sources in this block or that source reaches none of its
    // samples.
    __device__ std::int64_t pass_source(const SynthesisPulse& pulse,
                                        std::size_t window,
                                        SourcePass pass) {
      if (pass.pass < 0) return device_pointer<std::int32_t>(pulse.device.nominal_tx)[window];
      const double receive_time_s = device_pointer<double>(pulse.device.rcv_time)[window];
      const std::size_t source = first_history_source(pulse, receive_time_s, pass.lookback_s) +
                                 static_cast<std::size_t>(pass.pass);
      if (source >= static_cast<std::size_t>(pulse.header.tx_count)) return -1;
      // window_offset_s's arithmetic, then the last sample.
      const double offset_s =
          receive_time_s - device_pointer<double>(pulse.device.tx_time)[source] + pass.axis0;
      return offset_s + pass.last_offset_s < pass.origin_s ? -1 : static_cast<std::int64_t>(source);
    }

    // One thread per (window, carrier) of a batch without echo history (each
    // window then has its nominal source only): the geometry, scale and delay
    // terms sum_kernel would form for every sample, formed once with the same
    // helpers and the same arithmetic. The warm-up launch has no windows.
    template <class Evaluator>
    __global__ void prepare_carriers(SynthesisPulse pulse,
                                     CarrierBatch batch,
                                     SignalBlock output,
                                     Link link,
                                     const __grid_constant__ Evaluator response,
                                     std::uint32_t channel_map,
                                     int receive_channel,
                                     CarrierRows rows,
                                     SourcePass pass) {
      const std::size_t carriers = static_cast<std::size_t>(batch.header.n_carriers),
                        windows = static_cast<std::size_t>(pass.window_count);
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= carriers * windows) return;
      // `row_window` indexes the chunk's rows; `window` is the block's window.
      const std::size_t row_window = index / carriers, point = index % carriers;
      const std::size_t window = static_cast<std::size_t>(pass.window_first) + row_window;
      const std::int64_t source = pass_source(pulse, window, pass);
      double* aux = rows.aux + row_window * 3 * carriers;
      if (source < 0) {
        // No source in this pass: zero rows, which the bins and sums skip.
        for (int local = 0; local < rows.slots; ++local)
          rows.amplitude[(row_window * rows.slots + local) * carriers + point] = {};
        for (int k = 0; k < 3; ++k) aux[k * carriers + point] = 0;
        return;
      }
      const std::size_t tx = static_cast<std::size_t>(source);
      DVec receiver = vector(pulse.device.rcv_pos, window);
      if (receive_channel >= 0) {
        const float* offset =
            device_pointer<float>(pulse.device.rx_phase_center) +
            3 * (receive_channel * static_cast<std::size_t>(output.header.n_win) + window);
        receiver = {receiver.x + offset[0], receiver.y + offset[1], receiver.z + offset[2]};
      }
      const DVec transmitter = vector(pulse.device.tx_pos, tx);
      receiver = receiver_at_source(pulse, link, receiver, tx, window);
      const DVec carrier_anchor =
          vector(batch.arrays.anchor, batch.arrays.anchor.rank == 1 ? 0 : tx);
      const DVec anchor_delta = subtract(carrier_anchor, vector(pulse.device.anchor, 0));
      const double carrier_hz = device_pointer<double>(pulse.device.carrier_hz)[tx];
      const double power =
          static_cast<double>(device_pointer<float>(pulse.device.peak_power_w)[tx]);
      const std::size_t row =
          batch.header.layout == CarrierLayout::static_c ? point : tx * carriers + point;
      DVec target = vector(batch.arrays.entry_pos, row);
      target = {target.x + anchor_delta.x, target.y + anchor_delta.y, target.z + anchor_delta.z};
      const double tx_range = distance(transmitter, target), rx_range = distance(receiver, target);
      const Path path{tx,
                      window,
                      0,
                      transmitter,
                      receiver,
                      target,
                      tx_range,
                      rx_range,
                      (tx_range + rx_range) / kSpeedOfLight,
                      carrier_hz,
                      0,
                      std::is_same_v<Evaluator, SteppedFd> ? path_correction(batch, row) : 0};
      const double scale = path_scale(batch, link, path, power);

      const int first_channel = receive_channel >= 0 ? receive_channel : 0;
      const int last_channel = receive_channel >= 0 ? receive_channel + 1 : output.header.n_ch;
      for (int channel = first_channel; channel < last_channel; ++channel) {
        const int local = receive_channel >= 0 ? 0 : channel;
        const std::uint32_t pol = receive_channel >= 0 ? 0u : (channel_map >> (2 * channel)) & 3u;
        const c64 coefficient =
            device_pointer<c64>(batch.arrays.amplitude)[row * batch.header.n_pol + pol];
        rows.amplitude[(row_window * rows.slots + local) * carriers + point] =
            response.coefficient(c128(static_cast<double>(coefficient.real()),
                                      static_cast<double>(coefficient.imag()))) *
            scale;
      }

      if constexpr (std::is_same_v<Evaluator, SteppedFd>) {
        const DVec srp = vector(pulse.device.srp, window);
        const double delay_s = SteppedFd::delay(path, srp);
        const c128 step = phase_value(-reduced_product(output.header.axis_step, delay_s));
        aux[point] = delay_s;
        aux[carriers + point] = step.real();
        aux[2 * carriers + point] = step.imag();
      } else {
        double doppler_hz = 0, delay_rate = 0;
        if (link.intra_pulse_velocity)
          motion_rates(pulse, batch, row, path, doppler_hz, delay_rate);
        aux[point] = path.delay_s;
        aux[carriers + point] = doppler_hz;
        aux[2 * carriers + point] = delay_rate;
      }
    }

    // sum_kernel's split sum for a batch whose carrier terms are in rows: one
    // thread block owns one [window, sample] and its threads stride over the
    // carriers. Each contribution is (amplitude * shape) * phase, the same
    // products in the same order as sum_kernel, and the block reduction is
    // the same fixed tree.
    template <class Evaluator>
    __global__ void __launch_bounds__(kSplitThreads, kSplitBlocksPerSm)
        sum_rows(SynthesisPulse pulse,
                 CarrierBatch batch,
                 SignalBlock output,
                 Link link,
                 const __grid_constant__ Evaluator response,
                 int receive_channel,
                 CarrierRows rows) {
      const std::size_t index = blockIdx.x;
      const std::size_t samples = static_cast<std::size_t>(output.header.n_samp),
                        windows = static_cast<std::size_t>(output.header.n_win),
                        carriers = static_cast<std::size_t>(batch.header.n_carriers);
      if (index >= samples * windows) return;
      const std::size_t window = index / samples, sample = index % samples;
      const std::size_t tx =
          static_cast<std::size_t>(device_pointer<std::int32_t>(pulse.device.nominal_tx)[window]);
      const double receive_time_s = device_pointer<double>(pulse.device.rcv_time)[window];
      const double carrier_hz = device_pointer<double>(pulse.device.carrier_hz)[tx];
      const double sample_time_s =
          receive_time_s - device_pointer<double>(pulse.device.tx_time)[tx] + output.header.axis0 +
          static_cast<double>(sample) * output.header.axis_step;
      const int first_channel = receive_channel >= 0 ? receive_channel : 0;
      const int last_channel = receive_channel >= 0 ? receive_channel + 1 : output.header.n_ch;
      const double* aux = rows.aux + window * 3 * carriers;

      double real_sum[4]{}, imag_sum[4]{}, real_correction[4]{}, imag_correction[4]{};
      for (std::size_t point = threadIdx.x; point < carriers; point += kSplitThreads) {
        // Unused or unlit carriers have zero amplitude in every slot, and a
        // sample outside the pulse has zero shape; neither is summed.
        bool lit = false;
        for (int local = 0; local < last_channel - first_channel; ++local)
          lit = lit || rows.amplitude[(window * rows.slots + local) * carriers + point] != c128{};
        if (!lit) continue;
        const Path
            path{tx, window, sample, {}, {}, {}, 0, 0, aux[point], carrier_hz, sample_time_s};
        Motion motion{0, aux[2 * carriers + point]};
        const double doppler_hz = aux[carriers + point];
        if (doppler_hz != 0) motion.cycles = reduced_product(doppler_hz, sample_time_s);
        const Response value = response.evaluate(pulse, output.header, path, link.clock, motion);
        if (value.shape == c128{}) continue;
        for (int channel = first_channel; channel < last_channel; ++channel) {
          const int local = receive_channel >= 0 ? 0 : channel;
          const c128 contribution =
              rows.amplitude[(window * rows.slots + local) * carriers + point] * value.shape *
              value.phase;
          compensated(contribution.real(), real_sum[local], real_correction[local]);
          compensated(contribution.imag(), imag_sum[local], imag_correction[local]);
        }
      }
      if (!reduce_split(real_sum,
                        imag_sum,
                        real_correction,
                        imag_correction,
                        first_channel,
                        last_channel,
                        receive_channel))
        return;
      write_sums(output, index, real_sum, imag_sum, first_channel, last_channel, receive_channel);
    }

    // Stepped FD: sum_j A_j exp(-i2pi f_k tau_j) over a block's carrier group
    // for kRecurrenceTile consecutive samples. Grid (kCarrierGroups, sample
    // tiles, windows * slots). Each thread starts a carrier at the tile's first
    // frequency with the exact cycle reduction sum_kernel uses, then steps by
    // the stored exp(-i2pi df tau), so its drift over a tile is a few ulps.
    // The block's threads are combined in a fixed tree into partials
    // c128[window, slot, group, sample]. The warm-up launch has no carriers.
    __global__ void __launch_bounds__(kRecurrenceThreads) fd_recurrence(SignalBlockHeader header,
                                                                        std::size_t carriers,
                                                                        CarrierRows rows,
                                                                        c128* partials) {
      __shared__ double tree[2][kRecurrenceTile][kRecurrenceThreads];
      const std::size_t plane = blockIdx.z, window = plane / rows.slots;
      const std::size_t samples = static_cast<std::size_t>(header.n_samp);
      const std::size_t first = std::size_t(blockIdx.y) * kRecurrenceTile;
      const unsigned thread = threadIdx.x;
      const double frequency_hz = header.axis0 + static_cast<double>(first) * header.axis_step;
      const c128* amplitude = rows.amplitude + plane * carriers;
      const double* aux = rows.aux + window * 3 * carriers;

      double real_sum[kRecurrenceTile]{}, imag_sum[kRecurrenceTile]{};
      for (std::size_t point = std::size_t(blockIdx.x) * kRecurrenceThreads + thread;
           point < carriers;
           point += std::size_t(kCarrierGroups) * kRecurrenceThreads) {
        const c128 step{aux[carriers + point], aux[2 * carriers + point]};
        c128 term = amplitude[point] * phase_value(-reduced_product(frequency_hz, aux[point]));
#pragma unroll
        for (int i = 0; i < kRecurrenceTile; ++i) {
          real_sum[i] += term.real();
          imag_sum[i] += term.imag();
          term *= step;
        }
      }
      for (int i = 0; i < kRecurrenceTile; ++i) {
        tree[0][i][thread] = real_sum[i];
        tree[1][i][thread] = imag_sum[i];
      }
      __syncthreads();
      for (unsigned width = kRecurrenceThreads / 2; width > 0; width /= 2) {
        if (thread < width)
          for (int i = 0; i < kRecurrenceTile; ++i) {
            tree[0][i][thread] += tree[0][i][thread + width];
            tree[1][i][thread] += tree[1][i][thread + width];
          }
        __syncthreads();
      }
      if (thread < kRecurrenceTile && first + thread < samples)
        partials[(plane * kCarrierGroups + blockIdx.x) * samples + first + thread] = {
            tree[0][thread][0],
            tree[1][thread][0]};
    }

    // Stepped FD: one thread per [window, slot, sample] adds the groups'
    // partials in a fixed compensated order, applies the sample's spectral
    // weight and oscillator phase and adds the result to the output channel
    // (the array element of an array launch). The warm-up launch has no
    // samples.
    __global__ void fd_finish(SignalBlock output,
                              const c128* partials,
                              int slots,
                              int receive_channel,
                              SteppedFd response,
                              PhaseClock clock) {
      const std::size_t samples = static_cast<std::size_t>(output.header.n_samp),
                        windows = static_cast<std::size_t>(output.header.n_win);
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= windows * slots * samples) return;
      const std::size_t plane = index / samples, sample = index % samples;
      const std::size_t window = plane / slots;
      const std::size_t channel =
          receive_channel >= 0 ? static_cast<std::size_t>(receive_channel) : plane % slots;
      double real_sum = 0, imag_sum = 0, real_correction = 0, imag_correction = 0;
      for (int group = 0; group < kCarrierGroups; ++group) {
        const c128 value = partials[(plane * kCarrierGroups + group) * samples + sample];
        compensated(value.real(), real_sum, real_correction);
        compensated(value.imag(), imag_sum, imag_correction);
      }
      c128 shape{1, 0};
      if (response.weights)
        shape = {static_cast<double>(response.weights[sample].real()),
                 static_cast<double>(response.weights[sample].imag())};
      const double frequency_hz =
          output.header.axis0 + static_cast<double>(sample) * output.header.axis_step;
      const c128 value =
          c128(real_sum, imag_sum) * shape * phase_value(reference_cycles(clock, frequency_hz));
      c64& destination =
          device_pointer<c64>(output.data)[(channel * windows + window) * samples + sample];
      destination = {static_cast<float>(static_cast<double>(destination.real()) + value.real()),
                     static_cast<float>(static_cast<double>(destination.imag()) + value.imag())};
    }

    // Fast-time recurrence: samples per thread, and resident blocks per SM
    // requested from the compiler. The running sums live in the 32 KiB
    // reduction tree, so six blocks fit in shared memory at 80 registers. On
    // an H100 with a ship scene (2.9M carriers, 4,096 samples, 68 windows) one
    // launch took 0.72 s; 5 blocks took 0.80 s, sums in registers 1.03-1.16 s
    // (spilled), and a tile of 8 1.29-1.79 s (the per-tile base phase).
    inline constexpr int kTdBlocksPerSm = 6;

    // Carrier groups one fast-time recurrence block runs in turn. A grid of one block
    // per group (128 x tiles x windows) spent most of its time scheduling blocks whose
    // group is empty: with 100k land-clutter patches, 64 windows and 2,048 samples
    // (about 1M blocks, 85 % empty) the launch took 3.9 ms.
    inline constexpr int kTdGroupsPerBlock = 8;
    static_assert(kCarrierGroups % kTdGroupsPerBlock == 0);

    // Pulse law of the fast-time recurrence on [origin_s, end_s), as
    // envelope() evaluates it: the LFM baseband phase 0.5 slope t^2 -
    // 0.5 bandwidth t cycles (zero slope and bandwidth for a rectangular pulse
    // or a phase code), and for a phase code its chips[j] on
    // [edges_s[j], edges_s[j+1]), j < count (the form's device tables).
    struct PulseLaw {
      double slope_hz_per_s, bandwidth_hz, origin_s, end_s;
      const c128* chips;
      const double* edges_s;
      std::int32_t count;
    };

    // Carrier bins of the fast-time recurrence. Each (window, carrier) gets
    // the key window * (tiles + 1) + bin: bin is one less than the tile of
    // its echo's first sample (clamped to [0, tiles - 1]), or `tiles` when
    // it can reach no sample (zero amplitude in every slot, or an echo wholly
    // outside the window). After a stable radix sort, `order` lists carrier
    // indices by key and offsets[window * (tiles + 1) + b] is the first
    // sorted position with bin >= b. A carrier binned at b reaches tiles b
    // to b + span at most, so tile t reads bins t - span to t.
    struct CarrierBins {
      const std::uint32_t* order;
      const std::uint32_t* offsets;
      std::int32_t tiles, span;
    };

    // The output's sample axis and shape, the header fields the fast-time
    // recurrence kernels read. They take this instead of the 128-byte,
    // 64-byte-aligned SignalBlockHeader to keep their parameters clear of the
    // window that does not load on Ampere (kParamLayoutLimit).
    struct SampleAxis {
      double axis0, axis_step;
      std::int32_t n_win, n_samp;
    };

    inline SampleAxis sample_axis(const SignalBlockHeader& header) noexcept {
      return {header.axis0, header.axis_step, header.n_win, header.n_samp};
    }

    // Sample time n from source `tx` as sum_rows and sum_kernel form it:
    // (receive - transmit + axis0) + n dt.
    __device__ inline double window_offset_s(const SynthesisPulse& pulse,
                                             const SampleAxis& axis,
                                             std::size_t window,
                                             std::size_t tx) {
      return device_pointer<double>(pulse.device.rcv_time)[window] -
             device_pointer<double>(pulse.device.tx_time)[tx] + axis.axis0;
    }

    // One thread per (window, carrier): its sort key and index. The warm-up
    // launch has no carriers.
    __global__ void td_bin_keys(SynthesisPulse pulse,
                                SampleAxis axis,
                                std::size_t carriers,
                                CarrierRows rows,
                                PulseLaw law,
                                std::int32_t tiles,
                                SourcePass pass,
                                std::uint32_t* keys,
                                std::uint32_t* values) {
      const std::size_t windows = static_cast<std::size_t>(pass.window_count);
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= carriers * windows) return;
      // Keys and rows are the chunk's; `window` is the block's window.
      const std::size_t row_window = index / carriers, point = index % carriers;
      const std::size_t window = static_cast<std::size_t>(pass.window_first) + row_window;
      const std::int64_t source = pass_source(pulse, window, pass);
      if (source < 0) {
        keys[index] = static_cast<std::uint32_t>(row_window * (tiles + 1) + tiles);
        values[index] = static_cast<std::uint32_t>(point);
        return;
      }
      const double offset_s = window_offset_s(pulse, axis, window, std::size_t(source));
      const double step_s = axis.axis_step;
      const double delay_s = rows.aux[row_window * 3 * carriers + point];
      bool lit = false;
      for (int slot = 0; slot < rows.slots; ++slot)
        lit = lit || rows.amplitude[(row_window * rows.slots + slot) * carriers + point] != c128{};
      const double last_s = offset_s + static_cast<double>(axis.n_samp - 1) * step_s;
      std::int64_t bin = tiles;
      if (lit && last_s - delay_s >= law.origin_s && offset_s - delay_s < law.end_s) {
        const double tile = floor((delay_s + law.origin_s - offset_s) / (kTdTile * step_s));
        bin = tile < 1 ? 0 : tile > tiles ? tiles - 1 : static_cast<std::int64_t>(tile) - 1;
      }
      keys[index] = static_cast<std::uint32_t>(row_window * (tiles + 1) + bin);
      values[index] = static_cast<std::uint32_t>(point);
    }

    // One thread per (window, bin): the first sorted position whose key is at
    // least window * (tiles + 1) + bin. The warm-up launch has no bins.
    __global__ void td_bin_offsets(const std::uint32_t* keys,
                                   std::size_t items,
                                   std::size_t bins,
                                   std::uint32_t* offsets) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= bins) return;
      std::size_t left = 0, right = items;
      while (left < right) {
        const std::size_t middle = left + (right - left) / 2;
        if (keys[middle] < index)
          left = middle + 1;
        else
          right = middle;
      }
      offsets[index] = static_cast<std::uint32_t>(left);
    }

    // Complex product without the Annex G infinity recovery; recurrence
    // phasors are finite.
    __device__ inline c128 times(c128 a, c128 b) {
      return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
    }

    // Fast time, LFM, rectangular or phase-coded pulse: sum_j A_j s(t_n - tau_j)
    // exp(-i2pi (f_c tau_j + f_D,j t_n)) over a block's carrier group for
    // kTdTile consecutive samples t_n, without the oscillator phase. Grid
    // (kCarrierGroups, sample tiles, windows * slots). A carrier's total phase
    // is quadratic in the sample index with the same second difference
    // slope * dt^2 for every carrier, so each thread starts it at the tile's
    // first sample with the exact cycle reduction sum_rows uses, then steps
    // the term by a ratio and the ratio by exp(i2pi slope dt^2); its drift
    // over a tile is a few hundred ulps. A phase code (Coded) multiplies each
    // sample by its chip: a binary search finds the chip of the tile's first
    // sample, then the index walks forward over the edges as the echo time
    // grows, which gives interval_index's chip at every sample. Carriers
    // whose pulse misses the tile or whose amplitude is zero are skipped:
    // the block reads only the binned carriers that can reach its tile
    // (CarrierBins), a warp queues those that do, so its lanes add full
    // batches, and each sample keeps the exact support test. Partials are c128[window, slot,
    // group, sample] in a fixed tree order, as for stepped FD, for the first
    // `groups` = td_recurrence_groups(carriers) groups only: a tile reads at
    // most `carriers` sorted carriers, so the later groups would be empty, and
    // td_finish adds them as +0 without storage. The warm-up launch has no
    // carriers.
    template <bool Coded>
    __global__ void __launch_bounds__(kRecurrenceThreads, kTdBlocksPerSm)
        td_recurrence(SynthesisPulse pulse,
                      SampleAxis axis,
                      std::size_t carriers,
                      CarrierRows rows,
                      PulseLaw law,
                      CarrierBins bins,
                      SourcePass pass,
                      unsigned groups,
                      c128* partials) {
      __shared__ double tree[2][kTdTile][kRecurrenceThreads];
      // The plane is the chunk's [window, slot]; `window` is the block's window.
      const std::size_t plane = blockIdx.z, row_window = plane / rows.slots;
      const std::size_t window = static_cast<std::size_t>(pass.window_first) + row_window;
      const std::size_t samples = static_cast<std::size_t>(axis.n_samp);
      const std::size_t first = std::size_t(blockIdx.y) * kTdTile;
      // Block-uniform, so no thread waits at the tree's barriers. A window
      // without a source in this pass has no partials; td_finish skips it.
      if (carriers == 0 || first >= samples) return;
      const std::int64_t source = pass_source(pulse, window, pass);
      if (source < 0) return;
      const std::size_t count = std::min<std::size_t>(kTdTile, samples - first);
      const unsigned thread = threadIdx.x;
      const std::size_t tx = static_cast<std::size_t>(source);
      const double carrier_hz = device_pointer<double>(pulse.device.carrier_hz)[tx];
      const double offset_s = window_offset_s(pulse, axis, window, tx);
      const double step_s = axis.axis_step;
      const auto sample_time = [&](std::size_t sample) {
        return offset_s + static_cast<double>(sample) * step_s;
      };
      const double first_time_s = sample_time(first), last_time_s = sample_time(first + count - 1);
      // The sorted carriers that can reach this tile: bins tile - span to tile.
      const std::size_t tile = blockIdx.y, bin_row = row_window * (std::size_t(bins.tiles) + 1);
      const std::size_t lowest = tile > std::size_t(bins.span) ? tile - bins.span : 0;
      const std::size_t begin = bins.offsets[bin_row + lowest],
                        end = bins.offsets[bin_row + tile + 1];
      // Each block runs carrier groups blockIdx.x, blockIdx.x + gridDim.x, ...;
      // each group's sums and partials are those of a block per group.
      for (unsigned group = blockIdx.x; group < groups; group += gridDim.x) {
        // A group whose first carrier is past the range adds nothing: its tree
        // would sum zeros to +0, so write that directly and skip the tree. With
        // many groups and few carriers per tile (land clutter) most blocks are
        // empty. Block-uniform, so no thread waits at a barrier.
        if (begin + std::size_t(group) * kRecurrenceThreads >= end) {
          if (thread < count) partials[(plane * groups + group) * samples + first + thread] = {};
          continue;
        }
        const c128 curvature = phase_value(law.slope_hz_per_s * step_s * step_s);
        const c128* amplitude = rows.amplitude + plane * carriers;
        const double* aux = rows.aux + row_window * 3 * carriers;

        // The echo time t_n - tau grows with n, so the tile's ends bound it.
        const auto reaches = [&](double delay_s) {
          return last_time_s - delay_s >= law.origin_s && first_time_s - delay_s < law.end_s;
        };
        // Each thread sums into its own column of the reduction tree, which
        // keeps the 2 * kTdTile running sums out of registers.
        // The previous group's partials are read from column 0 of the tree.
        __syncthreads();
        for (int i = 0; i < kTdTile; ++i) tree[0][i][thread] = tree[1][i][thread] = 0;
        const auto add = [&](std::size_t point) {
          const double delay_s = aux[point];
          const bool whole =
              first_time_s - delay_s >= law.origin_s && last_time_s - delay_s < law.end_s;
          const double doppler_hz = aux[carriers + point];
          const double echo_s = first_time_s - delay_s;
          const double envelope_cycles =
              0.5 * law.slope_hz_per_s * echo_s * echo_s - 0.5 * law.bandwidth_hz * echo_s;
          const double motion_cycles =
              doppler_hz != 0 ? reduced_product(doppler_hz, first_time_s) : 0;
          c128 term = times(
              amplitude[point],
              phase_value(envelope_cycles - reduced_product(carrier_hz, delay_s) - motion_cycles));
          // Phase step from the first sample to the second.
          c128 ratio = phase_value(
              (law.slope_hz_per_s * echo_s - 0.5 * law.bandwidth_hz - doppler_hz) * step_s +
              0.5 * law.slope_hz_per_s * step_s * step_s);
          std::int32_t chip = 0;
          if constexpr (Coded) chip = interval_index(law.edges_s, law.count, echo_s);
#pragma unroll
          for (int i = 0; i < kTdTile; ++i) {
            const double echo_i = sample_time(first + i) - delay_s;
            if (whole || (echo_i >= law.origin_s && echo_i < law.end_s)) {
              c128 value = term;
              if constexpr (Coded) {
                while (chip + 1 < law.count && echo_i >= law.edges_s[chip + 1]) ++chip;
                value = times(law.chips[chip], term);
              }
              tree[0][i][thread] += value.real();
              tree[1][i][thread] += value.imag();
            }
            term = times(term, ratio);
            ratio = times(ratio, curvature);
          }
        };
        // Each warp scans 32 consecutive sorted carriers per step and queues
        // those that reach the tile with nonzero amplitude, in lane order; once
        // 32 are queued (and at the end), each lane adds one. The scan keeps
        // many loads in flight and the additions run without idle lanes. The
        // queue order depends only on the data, so the sums stay deterministic.
        __shared__ std::uint32_t queue[kRecurrenceThreads / 32][64];
        const unsigned lane = thread % 32, warp = thread / 32;
        unsigned queued = 0;  // Warp-uniform.
        for (std::size_t base = begin + std::size_t(group) * kRecurrenceThreads + 32 * warp;;
             base += std::size_t(kCarrierGroups) * kRecurrenceThreads) {
          const bool more = base < end;
          if (more) {
            const std::size_t position = base + lane;
            const std::size_t point = position < end ? bins.order[position] : 0;
            const bool live = position < end && reaches(aux[point]) && amplitude[point] != c128{};
            const unsigned mask = __ballot_sync(0xffffffffu, live);
            if (live) queue[warp][queued + __popc(mask & ((1u << lane) - 1))] = point;
            queued += __popc(mask);
            __syncwarp();
          }
          if (queued >= 32 || (!more && queued > 0)) {
            const unsigned take = queued < 32 ? queued : 32;
            if (lane < take) add(queue[warp][queued - take + lane]);
            queued -= take;
            __syncwarp();
          }
          if (!more) break;
        }
        __syncthreads();
        for (unsigned width = kRecurrenceThreads / 2; width > 0; width /= 2) {
          if (thread < width)
            for (int i = 0; i < kTdTile; ++i) {
              tree[0][i][thread] += tree[0][i][thread + width];
              tree[1][i][thread] += tree[1][i][thread + width];
            }
          __syncthreads();
        }
        if (thread < count)
          partials[(plane * groups + group) * samples + first + thread] = {tree[0][thread][0],
                                                                           tree[1][thread][0]};
      }
    }

    // Fast-time recurrence: one thread per [window, slot, sample] adds the
    // groups' partials in a fixed compensated order and applies the oscillator
    // phase at the pass's source carrier. Groups from `groups` on did not run
    // and are added as +0 without a read, so the sum is the one over all
    // kCarrierGroups (a +0 can still apply the pending correction). Without
    // history it adds the result to the output channel (the array element of
    // an array launch). With history, each pass adds it to the FP64 sums
    // [window, slot, sample] (pass 0 starts them), and the last pass adds the
    // sums to the output, so the output is rounded once. The warm-up launch
    // has no samples.
    __global__ void td_finish(SynthesisPulse pulse,
                              SampleAxis axis,
                              c64* output,
                              const c128* partials,
                              int slots,
                              int receive_channel,
                              PhaseClock clock,
                              SourcePass pass,
                              int groups,
                              c128* history_sums,
                              bool last_pass) {
      const std::size_t samples = static_cast<std::size_t>(axis.n_samp),
                        windows = static_cast<std::size_t>(axis.n_win);
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= static_cast<std::size_t>(pass.window_count) * slots * samples) return;
      // Partials and sums are the chunk's [window, slot, sample]; `window` is
      // the block's window.
      const std::size_t plane = index / samples, sample = index % samples;
      const std::size_t window = static_cast<std::size_t>(pass.window_first) + plane / slots;
      const std::size_t channel =
          receive_channel >= 0 ? static_cast<std::size_t>(receive_channel) : plane % slots;
      const std::int64_t source = pass_source(pulse, window, pass);
      c128 value{};
      if (source >= 0) {
        double real_sum = 0, imag_sum = 0, real_correction = 0, imag_correction = 0;
        for (int group = 0; group < kCarrierGroups; ++group) {
          const c128 partial =
              group < groups ? partials[(plane * groups + group) * samples + sample] : c128{};
          compensated(partial.real(), real_sum, real_correction);
          compensated(partial.imag(), imag_sum, imag_correction);
        }
        const double carrier_hz = device_pointer<double>(pulse.device.carrier_hz)[source];
        value = c128(real_sum, imag_sum) * phase_value(reference_cycles(clock, carrier_hz));
      }
      if (history_sums) {
        c128& sum = history_sums[index];
        sum = pass.pass == 0 ? value : sum + value;
        if (!last_pass) return;
        value = sum;
      }
      c64& destination = output[(channel * windows + window) * samples + sample];
      destination = {static_cast<float>(static_cast<double>(destination.real()) + value.real()),
                     static_cast<float>(static_cast<double>(destination.imag()) + value.imag())};
    }

    // One thread adds one complex sample. The warm-up launch has count zero.
    __global__ void add_kernel(const c64* input, c64* output, std::size_t count) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i < count) output[i] += input[i];
    }

    // One thread owns one [element, window, sample] and adds the free-space
    // TX-to-element field from every source that can reach it, in time order.
    // There is no target or RCS; gain[source, element] is the TX x RX antenna
    // voltage product. With intra-pulse velocity the baseline's range rate
    // gives the in-pulse Doppler, as for a target echo whose scatterer is the
    // receiver. The output already holds the target and signal sums; the
    // warm-up launch returns before any read.
    template <class Evaluator>
    __global__ void direct_kernel(SynthesisPulse pulse,
                                  SignalBlock output,
                                  const __grid_constant__ Evaluator response,
                                  Link link,
                                  const c64* gain) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const std::size_t samples = static_cast<std::size_t>(output.header.n_samp),
                        windows = static_cast<std::size_t>(output.header.n_win);
      if (index >= samples * windows * static_cast<std::size_t>(output.header.n_ch)) return;

      const std::size_t channel = index / (samples * windows), window = index / samples % windows,
                        sample = index % samples;
      DVec receiver = vector(pulse.device.rcv_pos, window);
      // The cached element offsets are already rotated into the scene frame
      // and rounded to f32; do not rotate them again.
      if (pulse.device.rx_phase_center.rank) {
        const float* offset =
            device_pointer<float>(pulse.device.rx_phase_center) + 3 * (channel * windows + window);
        receiver = {receiver.x + offset[0], receiver.y + offset[1], receiver.z + offset[2]};
      }
      const double receive_time_s = device_pointer<double>(pulse.device.rcv_time)[window];

      const auto nominal =
          static_cast<std::size_t>(device_pointer<std::int32_t>(pulse.device.nominal_tx)[window]);
      std::size_t first, last;
      source_bounds(pulse,
                    response,
                    nominal,
                    link.history,
                    receive_time_s,
                    link.lookback_s,
                    first,
                    last);

      double real_sum = 0, imag_sum = 0, real_correction = 0, imag_correction = 0;
      for (std::size_t tx = first; tx < last; ++tx) {
        const double sample_time_s =
            receive_time_s - device_pointer<double>(pulse.device.tx_time)[tx] +
            output.header.axis0 + static_cast<double>(sample) * output.header.axis_step;
        if (link.history && response.after_sample(sample_time_s, output.header.axis_step)) break;

        // One leg of length R and delay R/c. Host preflight has already
        // refused zero distance for every source and element.
        const DVec transmitter = vector(pulse.device.tx_pos, tx);
        const DVec source_receiver = receiver_at_source(pulse, link, receiver, tx, window);
        const radio::scalar::Vec leg{source_receiver.x - transmitter.x,
                                     source_receiver.y - transmitter.y,
                                     source_receiver.z - transmitter.z};
        const double range = sqrt(radio::scalar::dot(leg, leg)), delay_s = range / kSpeedOfLight;
        const double carrier_hz = device_pointer<double>(pulse.device.carrier_hz)[tx];

        // Baseline range rate: the receiver's velocity relative to the
        // source transmitter's, along the TX-to-RX direction.
        Motion motion{0, 0};
        if (link.intra_pulse_velocity) {
          const float* tx_velocity = device_pointer<float>(pulse.device.tx_vel) + 3 * tx;
          const float* rx_velocity = device_pointer<float>(pulse.device.rcv_vel) + 3 * window;
          const double range_rate_mps =
              ((static_cast<double>(rx_velocity[0]) - tx_velocity[0]) * leg.x +
               (static_cast<double>(rx_velocity[1]) - tx_velocity[1]) * leg.y +
               (static_cast<double>(rx_velocity[2]) - tx_velocity[2]) * leg.z) /
              range;
          const double doppler_hz = carrier_hz / kSpeedOfLight * range_rate_mps;
          motion.delay_rate = range_rate_mps / kSpeedOfLight;
          if (doppler_hz != 0) motion.cycles = reduced_product(doppler_hz, sample_time_s);
        }
        // With no scatterer, the path's point is the receiver and both leg
        // lengths are the single range.
        const Response value = response.evaluate(pulse,
                                                 output.header,
                                                 {tx,
                                                  window,
                                                  sample,
                                                  transmitter,
                                                  source_receiver,
                                                  source_receiver,
                                                  range,
                                                  range,
                                                  delay_s,
                                                  carrier_hz,
                                                  sample_time_s},
                                                 link.clock,
                                                 motion);
        if (value.shape.real() == 0 && value.shape.imag() == 0) continue;

        const double power =
            static_cast<double>(device_pointer<float>(pulse.device.peak_power_w)[tx]);
        const c64 antenna = gain[tx * output.header.n_ch + channel];
        const double scale =
            radio::direct::field_voltage(power, link.tx_loss, carrier_hz, range, 1);
        const c128 contribution =
            scale * c128{antenna.real(), antenna.imag()} * value.shape * value.phase;
        compensated(contribution.real(), real_sum, real_correction);
        compensated(contribution.imag(), imag_sum, imag_correction);
      }

      // Add the compensated binary64 direct sum to the existing c64 output
      // and round once.
      c64& destination = device_pointer<c64>(output.data)[index];
      destination = {static_cast<float>(static_cast<double>(destination.real()) + real_sum),
                     static_cast<float>(static_cast<double>(destination.imag()) + imag_sum)};
    }

    // Require a fresh synthesis signal: metadata and CUDA c64 storage must
    // match `expected` exactly, with no noise or calibration applied yet.
    Status checked_signal(const SignalBlock& signal, const SignalBlockHeader& expected) noexcept {
      const Status status = validate(signal);
      if (!is_ok(status)) return status;

      const SignalBlockHeader& header = signal.header;
      if (header.domain != expected.domain || header.n_ch != expected.n_ch ||
          header.n_win != expected.n_win || header.n_samp != expected.n_samp ||
          header.dtype != DType::c64 || header.unit != SampleUnit::sqrt_w ||
          signal.data.device != Device::cuda || signal.data.device_id != 0 ||
          header.block_index != expected.block_index ||
          header.receiver_id != expected.receiver_id || header.axis0 != expected.axis0 ||
          header.axis_step != expected.axis_step || header.window_order != expected.window_order ||
          header.phase_sgn != -1 || header.noise_power != 0 || header.cal_constant != 1 ||
          !std::isnan(header.nesz_m2) || header.loops != expected.loops ||
          header.chirps_per_loop != expected.chirps_per_loop)
        return invalid("point signal identity/axis/channel/calibration/storage differs");
      return disjoint_views(TensorView{}, signal.data);
    }

    // Validate up to 64 array elements or four polarization channels and
    // build the packed two-bit channel -> polarization map. Array elements
    // all use polarization zero and leave the map at zero.
    Status channels(const PulseBlock& pulse, std::uint32_t& mapping) noexcept {
      const std::int64_t count = pulse.channels.shape[0];
      const bool spatial = pulse.device.rx_phase_center.rank != 0;
      if (count < 1 || count > (spatial ? 64 : 4) ||
          pulse.pol_channels.shape[0] != (spatial ? 1 : count))
        return unsupported("point synthesis channel or polarization count differs");

      std::uint32_t seen = 0;
      mapping = 0;
      for (std::int64_t ch = 0; ch < count; ++ch) {
        ChannelInfo value{};
        std::memcpy(&value,
                    static_cast<const unsigned char*>(pulse.channels.data) + ch * sizeof(value),
                    sizeof(value));
        for (const double center : value.phase_center_body) {
          if (!std::isfinite(center)) return invalid("point channel phase center is nonfinite");
          if (center != 0 && !spatial)
            return unsupported("point channels require coincident phase centers");
        }
        if (!std::isfinite(value.window_offset_s) || !std::isfinite(value.gain.real()) ||
            !std::isfinite(value.gain.imag()))
          return invalid("point channel offset/gain is nonfinite");
        if (value.window_offset_s != 0 || value.gain.real() != 1 || value.gain.imag() != 0)
          return unsupported("point channels require zero offset and identity gain");
        if ((spatial && value.pol_channel != 0) ||
            (!spatial && (value.pol_channel >= static_cast<std::uint64_t>(count) ||
                          (seen & (1u << value.pol_channel)))))
          return invalid("point channel polarization mapping is not a bijection");
        if (!spatial) {
          seen |= 1u << value.pol_channel;
          mapping |= value.pol_channel << (2 * ch);
        }

        PolChannelInfo pol{};
        std::memcpy(&pol,
                    static_cast<const unsigned char*>(pulse.pol_channels.data) +
                        (spatial ? 0 : ch) * sizeof(pol),
                    sizeof(pol));
        if (pol.reserved) return invalid("point polarization reserved field is nonzero");
        for (const c64 jones : pol.nominal_jones)
          if (!std::isfinite(jones.real()) || !std::isfinite(jones.imag()))
            return invalid("point polarization metadata is nonfinite");
      }
      return success();
    }

    // Resolve the block's single TX and RX phase reference into a PhaseClock.
    // The clock depends only on the fixed oscillator origins, not the block
    // epoch. Empty blocks need no clock; on failure `out` is unchanged.

    // A host position exactly as cache_row stores it: f64 scene meters
    // minus the anchor. The result stays anchor-relative,
    // because adding the large anchor back would erase small separations.
    radio::scalar::Vec cached_position(const TensorView& host,
                                       int row,
                                       const std::array<double, 3>& anchor) noexcept {
      const double* position = static_cast<const double*>(host.data) + 3 * row;
      return {position[0] - anchor[0], position[1] - anchor[1], position[2] - anchor[2]};
    }

    // Check the direct-path geometry the kernel will see, by rebuilding the
    // schedule's f64/f32 cache values from the host rows. Every selected
    // source/element pair is checked, even ones whose contribution will be
    // zero, before any output is cleared. A nonzero host separation that
    // rounds to a cached distance of zero is refused.

  }  // namespace
  namespace {
    // Receive phase center `channel` of `window`, relative to the block anchor: the
    // reference pose plus the cached rotated element offset when the cache exists (as
    // receive_position() on the host and sum_kernel on the device).
    __device__ DVec history_receiver(const SynthesisPulse& pulse, int window, int channel) {
      DVec receiver = vector(pulse.device.rcv_pos, window);
      if (pulse.device.rx_phase_center.rank) {
        const float* offset =
            device_pointer<float>(pulse.device.rx_phase_center) +
            3 * (static_cast<std::size_t>(channel) * pulse.header.window_count + window);
        receiver = {receiver.x + offset[0], receiver.y + offset[1], receiver.z + offset[2]};
      }
      return receiver;
    }

    // The windows sum_kernel reads a source from (its history rule): the source is not
    // older than the look-back, t_s >= t_w - lookback, and the window's last sample is not
    // before the source's waveform starts (after_sample). Times as sum_kernel decodes them.
    struct HistoryWindows {
      double lookback_s, last_sample_s, origin_s;
      __device__ bool reads(const SynthesisPulse& pulse, std::int64_t source, int window) const {
        const double tx_time = device_pointer<double>(pulse.device.tx_time)[source];
        const double receive_time = device_pointer<double>(pulse.device.rcv_time)[window];
        return !(tx_time < receive_time - lookback_s) &&
               !(receive_time - tx_time + last_sample_s < origin_s);
      }
    };

    // One thread per source: the bounding sphere of the receive phase centers of the
    // windows that read it (center relative to the block anchor, radius) into
    // bound[4 * source ..]. A source no window reads gets a negative radius.
    __global__ void history_bound_kernel(SynthesisPulse pulse,
                                         int channels,
                                         HistoryWindows rule,
                                         double* bound) {
      const std::int64_t source = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (source >= pulse.header.tx_count) return;
      bool found = false, finite = true;
      DVec center{};
      double radius = 0;
      for (int window = 0; window < pulse.header.window_count; ++window) {
        if (!rule.reads(pulse, source, window)) continue;
        for (int channel = 0; channel < channels; ++channel) {
          const DVec receiver = history_receiver(pulse, window, channel);
          if (!found) {
            center = receiver;
            found = true;
          }
          const double spread = distance(center, receiver);
          finite = finite && isfinite(spread);
          radius = fmax(radius, spread);
        }
      }
      double* out = bound + 4 * source;
      out[0] = center.x;
      out[1] = center.y;
      out[2] = center.z;
      // A relative slack for the rounding of the distances; a non-finite receiver makes
      // the radius NaN, so every carrier of the source takes the exact test.
      const double scale =
          radius + sqrt(center.x * center.x + center.y * center.y + center.z * center.z);
      out[3] = !found ? -1.0 : finite ? radius + 1e-12 * scale : nan("");
    }

    // One thread per (source, carrier). A non-finite position is a fault whatever the
    // amplitude. A carrier whose amplitudes are all zero (for example clutter culled outside
    // its receive span) is never heard and skips the range test. Otherwise every receive
    // phase center of every window that reads the source must see the echo end within the
    // look-back: R_tx + R_rx <= limit_m. The source's sphere settles most carriers; the rest
    // are checked exactly. A violation stores 1 in the mapped fault word; nothing is read
    // back and nothing waits.
    __global__ void history_check_kernel(SynthesisPulse pulse,
                                         CarrierBatch batch,
                                         std::int64_t amplitudes_per_row,
                                         int channels,
                                         HistoryWindows rule,
                                         double limit_m,
                                         const double* bound,
                                         unsigned* fault) {
      const std::int64_t carriers = batch.header.n_carriers;
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= carriers * pulse.header.tx_count) return;
      const std::int64_t source = index / carriers, carrier = index % carriers;
      const std::int64_t row = batch.header.layout == CarrierLayout::static_c ? carrier : index;

      const DVec block_anchor = vector(pulse.device.anchor, 0);
      const DVec carrier_anchor =
          vector(batch.arrays.anchor, batch.arrays.anchor.rank == 1 ? 0 : source);
      DVec target = vector(batch.arrays.entry_pos, row);
      target = {target.x + carrier_anchor.x - block_anchor.x,
                target.y + carrier_anchor.y - block_anchor.y,
                target.z + carrier_anchor.z - block_anchor.z};
      const double tx_range = distance(vector(pulse.device.tx_pos, source), target);
      if (!isfinite(tx_range)) {
        *static_cast<volatile unsigned*>(fault) = 1u;
        return;
      }

      const c64* amplitude = device_pointer<c64>(batch.arrays.amplitude) + row * amplitudes_per_row;
      bool heard = false;
      for (std::int64_t k = 0; k < amplitudes_per_row && !heard; ++k)
        heard = amplitude[k].real() != 0.0f || amplitude[k].imag() != 0.0f;
      if (!heard) return;

      const double* sphere = bound + 4 * source;
      if (sphere[3] < 0) return;  // no window reads this source
      const DVec center{sphere[0], sphere[1], sphere[2]};
      if (tx_range + distance(center, target) + sphere[3] <= limit_m) return;
      for (int window = 0; window < pulse.header.window_count; ++window) {
        if (!rule.reads(pulse, source, window)) continue;
        for (int channel = 0; channel < channels; ++channel)
          if (!(tx_range + distance(history_receiver(pulse, window, channel), target) <= limit_m)) {
            *static_cast<volatile unsigned*>(fault) = 1u;
            return;
          }
      }
    }

    // The fast-time recurrence kernels once passed a whole PulseBlock and sat in
    // the window that does not load on Ampere (kParamLayoutLimit). Keep every
    // kernel that takes a SynthesisPulse out of it, for every response.
    template <class Evaluator>
    inline constexpr bool kLoadableEvaluatorKernels =
        LoadableKernel<std::remove_reference_t<decltype(sum_kernel<Evaluator, false>)>>::value &&
        LoadableKernel<std::remove_reference_t<decltype(sum_kernel<Evaluator, true>)>>::value &&
        LoadableKernel<std::remove_reference_t<decltype(prepare_carriers<Evaluator>)>>::value &&
        LoadableKernel<std::remove_reference_t<decltype(sum_rows<Evaluator>)>>::value &&
        LoadableKernel<std::remove_reference_t<decltype(direct_kernel<Evaluator>)>>::value;
    static_assert(kLoadableEvaluatorKernels<FastTime>);
    static_assert(kLoadableEvaluatorKernels<SteppedFd>);
    static_assert(kLoadableEvaluatorKernels<Dechirped>);
    static_assert(LoadableKernel<decltype(td_bin_keys)>::value);
    static_assert(LoadableKernel<decltype(td_recurrence<false>)>::value);
    static_assert(LoadableKernel<decltype(td_recurrence<true>)>::value);
    static_assert(LoadableKernel<decltype(td_finish)>::value);
    static_assert(LoadableKernel<decltype(history_bound_kernel)>::value);
    static_assert(LoadableKernel<decltype(history_check_kernel)>::value);
  }  // namespace
}  // namespace curf::scene::detail
