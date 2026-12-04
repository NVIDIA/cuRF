// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the synthesize stage's private synthesis engine.
 *
 * Synthesizer turns projected carriers into receiver-input samples in the
 * fast-time, stepped-FD or dechirped domain. Only the synthesize stage
 * includes this header; no other stage binds or sees the engine.
 */
#pragma once

#include <cmath>

#include "radio/radio_models.hpp"
#include "synthesis/kernel_parameters.hpp"

namespace curf::scene::detail {
  // Device scratch the synthesize stage lends to batches that form rows
  // (Synthesizer::forms_rows). rows holds f64 words for c128[window, channel,
  // carrier] amplitudes followed by f64[window, 3, carrier] delay terms;
  // partials holds the recurrence's c128[window, channel, group, sample] sums
  // over kCarrierGroups groups for stepped FD, and over
  // td_recurrence_groups(carriers) for fast-time LFM, rectangular and phase
  // codes. A null rows view keeps the direct sums.
  struct SynthesisScratch {
    TensorView rows, partials;
    // Fast-time recurrence bins, u32 per window: sort keys and carrier
    // indices (each double-buffered), then the first sorted position of every
    // (window, tile); and the radix sort's temporary storage (u8).
    TensorView bins, sort_temp;

    // f64 words of rows per window for `carriers` carriers and `channels`
    // channels, and c128 partials per window for `samples` samples in
    // `groups` carrier groups.
    static std::size_t row_words(std::size_t carriers, std::size_t channels) noexcept {
      return carriers * (2 * channels + 3);
    }
    static std::size_t partial_values(std::size_t samples,
                                      std::size_t channels,
                                      std::size_t groups) noexcept {
      return channels * groups * samples;
    }
    // c128 per window after the partials, with receive history: the FP64 sum
    // of the source passes, c128[window, channel, sample].
    static std::size_t history_values(std::size_t samples, std::size_t channels) noexcept {
      return channels * samples;
    }
    static std::size_t bin_words(std::size_t carriers, std::size_t samples) noexcept {
      return 4 * carriers + (samples + kTdTile - 1) / kTdTile + 1;
    }
    // Radix-sort temporary bytes for `items` (window, carrier) keys; zero if
    // the query fails.
    static std::size_t sort_temp_bytes(std::size_t items) noexcept;
  };

  // The synthesize stage's fixed engine; it is not a model, and no other
  // stage binds or sees it. Converts projected carriers to
  // c64[channel,window,sample] receiver-input sqrt(W): spreading,
  // sqrt(P_t / L_tx), delay, Doppler, the waveform and the coherent sum.
  // Antennas and propagation are already in the carriers. The stage picks the
  // domain from its timeline and passes its own params. Model pointers borrow
  // Pipeline models. The timeline is read only through ITimeline (L_tx is
  // TimelineDescription::tx_loss) and the waveform only through IWaveform:
  // its form (evaluated exactly, or interpolated when sampled; dechirped
  // synthesis evaluates each waveform ID's FMCW ramp law) and, for a sampled
  // form in FD, its spectrum(). begin_block clears the output; accumulate,
  // add_signal and add_direct then run in order on one stream. Physical FD
  // also fills spectral weights that the engine allocates at prepare
  // (fd_table_bytes, planned by the stage) on the first block's stream.
  // Storage of the PD history check: per source row, four device doubles (the
  // bounding sphere of the receive phase centers of the windows that read it),
  // and the fault word, a mapped pinned host word (its device address here) set
  // to 1 on a violation, so the check is kernels only and graph-capturable.
  struct HistoryCheckScratch {
    double* bound;
    unsigned* fault;
    std::int64_t source_capacity;  // source rows `bound` holds
    static constexpr std::size_t kBytesPerSource = 4 * sizeof(double);
  };

  class Synthesizer {
   public:
    // Reads the synthesize stage params for `mode`; throws ParamError.
    Synthesizer(const Params& params, Domain mode);
    // Device bytes of the physical-FD tables, after both bindings: the
    // c64[N] weights and, for a sampled form, the f64[N] spectrum frequencies
    // its spectrum() reads. Zero for a table that is not used.
    std::array<std::size_t, 2> fd_table_bytes() const noexcept;
    // Checks the bindings and domain, allocates the FD tables through
    // run.alloc and copies the oscillator references.
    Status prepare(const RunContext&) noexcept;
    Status begin_block(const PulseBlock&, SignalBlock&, const ExecCtx&) const noexcept;
    // Projected carriers with kAppliedTxGain | kAppliedRxGain |
    // kAppliedAtmosphere set; anything else is refused. `scratch` is the
    // stage's large-batch scratch; empty views keep the direct sums.
    Status accumulate(const PulseBlock&,
                      const CarrierBatch&,
                      SignalBlock&,
                      const ExecCtx&,
                      const SynthesisScratch& scratch = {}) const noexcept;
    Status add_signal(const PulseBlock&,
                      const SignalBlock&,
                      SignalBlock&,
                      const ExecCtx&) const noexcept;
    // Add the free-space TX-to-RX path once, after every other input. `gain`
    // is the c64 [T, Ch] TX x RX antenna voltage product of each source row
    // and receive channel (DirectLink computes it from the bound antennas).
    Status add_direct(const PulseBlock&,
                      const TensorView& gain,
                      SignalBlock&,
                      const ExecCtx&) const noexcept;
    Status end_block(const PulseBlock&, SignalBlock&, const ExecCtx&) const noexcept;
    // Register this block's use of the FD tables on `stream`, so their
    // storage outlives the queued work.
    Status record_table_use(cudaStream_t stream) const noexcept;
    // Host-only checks that never touch signal or carrier payloads.
    // preflight_block writes `header` only on success.
    Status preflight_block(const PulseBlock&,
                           std::int32_t samples,
                           const ExecCtx&,
                           SignalBlockHeader& header) const noexcept;
    Status preflight_carrier(const PulseBlock&,
                             const CarrierBatch&,
                             const SignalBlockHeader& output,
                             const ExecCtx&) const noexcept;
    Status preflight_signal(const PulseBlock&,
                            const SignalBlock&,
                            const SignalBlockHeader& output,
                            const ExecCtx&) const noexcept;
    // PD history: the look-back must cover every heard echo's two-way delay
    // plus the full pulse, for every source, every carrier with a nonzero
    // amplitude and every receive phase center. Queued on `stream` with no
    // host readback or wait; a violation sets the device word scratch.fault,
    // which the stage reports at a later block boundary or at finish.
    Status check_history(const PulseBlock&,
                         const CarrierBatch&,
                         HistoryCheckScratch scratch,
                         cudaStream_t stream) const noexcept;
    // Direct-path work: source/window pairs, element paths and c64 sample
    // bytes, counted without regard to waveform support. Returns zeros when
    // the direct path is disabled; on failure the outputs are unchanged.
    Status direct_work(const PulseBlock&,
                       std::int32_t samples,
                       std::int64_t& sources,
                       std::int64_t& paths,
                       std::int64_t& bytes) const noexcept;
    // Fill the FD weights once on the admitted stream. A failed submission is
    // latched in fd_fault so a retry cannot race possibly queued work.
    Status prepare_fd_weights(const ExecCtx&) const noexcept;
    // Check the first fill's work against limits. Once queued, the weights
    // may be used only from the stream that filled them.
    Status fd_weight_work(const ExecCtx&) const noexcept;

    // Bind the waveform before prepare; keeps its checked form (scalars
    // only) or, for dechirped synthesis, every waveform ID's FMCW ramp law.
    // A collection start takes the form again (next_form, then `form`).
    Status bind_waveform(const IWaveform&) noexcept;
    // The bound waveform's form at a collection start, after a re-arm may
    // have replaced its parameters, checked against what composition and
    // prepare derived from the bound one: the same family; outside fast time
    // the same form (prepare derives the FD tables, the noise bandwidth, the
    // quadrature panels and the spectrum work from it); with receive history,
    // a support origin that changed must stay causal. `out` is set on success.
    Status next_form(WaveformForm& out) const noexcept;
    // Bind the timeline before prepare; keeps its description (with the TX
    // loss) and sizes the history check's host rows.
    Status bind_timeline(const ITimeline&) noexcept;
    // The bound form with its device tables, checked; on failure `out` is unchanged.
    Status device_form(WaveformForm& out) const noexcept;
    // Echoes from earlier transmissions reach later windows.
    bool receive_history() const noexcept { return timing.lookback_s > 0; }
    // A batch with scratch rows sums by recurrence over the samples, into
    // SynthesisScratch::partials: stepped FD, and fast time with an LFM,
    // rectangular or phase-coded pulse without integer hold (with receive
    // history only fast time, see history_passes). Valid after bind_waveform.
    bool sums_by_recurrence() const noexcept {
      return domain == Domain::fd_stepped || sums_by_sample_recurrence();
    }
    // Fast time that sums by recurrence (td_recurrence). Valid after bind_waveform.
    bool sums_by_sample_recurrence() const noexcept {
      return domain == Domain::fast_time && !integer_sample_hold &&
             (form.family == WaveformFamily::lfm || form.family == WaveformFamily::rectangular ||
              form.family == WaveformFamily::phase_code);
    }
    // Whether a batch of `carriers` forms its carrier terms once into the
    // stage's scratch rows when the stage has them: a fast-time batch that sums
    // by recurrence from kTdRecurrenceCarriers (the direct sum costs carriers x
    // samples per window, the recurrence about carriers x its tile plus the
    // binning), the others from kLargeBatchCarriers. Valid after bind_waveform.
    // A form that sums by recurrence forms rows only when its sample tiles fit
    // the launch grid (recurrence_tiles_fit); a longer window keeps the direct
    // sum.
    bool forms_rows(std::int64_t carriers) const noexcept {
      if (sums_by_recurrence() && !recurrence_tiles_fit()) return false;
      return carriers >= kLargeBatchCarriers ||
             (carriers >= kTdRecurrenceCarriers && sums_by_sample_recurrence());
    }
    // Whether the recurrence's sample tiles (kTdTile samples in fast time,
    // kRecurrenceTile in stepped FD) fit its launch grid: at most
    // kMaximumRecurrenceTiles, about 1.05M fast-time samples per window.
    // Valid after bind_timeline.
    bool recurrence_tiles_fit() const noexcept {
      const long long tile = domain == Domain::fd_stepped ? kRecurrenceTile : kTdTile;
      return (static_cast<long long>(timing.sample_count) + tile - 1) / tile <=
             kMaximumRecurrenceTiles;
    }
    // Carrier groups of the recurrence's partial sums for a batch of
    // `carriers`: all kCarrierGroups for stepped FD, the ones the batch can
    // fill for fast time. Valid after bind_timeline.
    std::size_t recurrence_groups(std::size_t carriers) const noexcept {
      return domain == Domain::fast_time ? td_recurrence_groups(carriers)
                                         : static_cast<std::size_t>(kCarrierGroups);
    }
    // With receive history, a large fast-time batch that sums by recurrence
    // runs one recurrence pass per look-back source a window can hear; this
    // is that count, fixed for the run (so a block's launches do not change
    // with its clocks), or 0 to keep the direct sum. A window hears the
    // sources transmitted in [receive - lookback, receive + history_after_s()]
    // (a later one reaches no sample), so with nominal transmissions pri_s
    // apart at most floor(L / pri_s) + 1 of them. Needs uniform_pri. Valid
    // after bind_waveform.
    int history_passes() const noexcept { return history_passes(form, timing); }
    // history_passes() for the waveform form `value` (its support origin) and
    // the timeline description `when` (look-back, PRI and receive axis).
    int history_passes(const WaveformForm& value, const TimelineDescription& when) const noexcept {
      if (!(when.lookback_s > 0) || domain != Domain::fast_time || !sums_by_recurrence() ||
          !when.uniform_pri || !(when.pri_s > 0))
        return 0;
      const double span_s = when.lookback_s + history_after_s(value, when);
      const double count = std::floor(span_s / when.pri_s * (1 + kHistorySlack)) + 1;
      return count >= 1 && count <= kMaximumHistoryPasses ? static_cast<int>(count) : 0;
    }
    // The last sample a window can hear a source at, as its offset after the
    // window's receive time: axis0 + (samples - 1) step - pulse origin.
    double history_after_s() const noexcept { return history_after_s(form, timing); }
    static double history_after_s(const WaveformForm& value,
                                  const TimelineDescription& when) noexcept {
      return when.axis0 + static_cast<double>(when.sample_count - 1) * when.axis_step -
             value.sample_origin_s;
    }
    // Whether no window of the block hears more than history_passes()
    // sources, on its host clocks; the count assumes nominal transmissions
    // only, so a block that fails keeps the direct sum.
    bool history_fits(const PulseBlock& pulse) const noexcept;
    // uniform_pri holds to 64 ulp; this relative slack keeps a transmission on
    // the interval's edge inside the count.
    static constexpr double kHistorySlack = 1e-9;
    // Passes beyond this keep the direct sum: each pass reruns the binning.
    static constexpr int kMaximumHistoryPasses = 32;

    const IWaveform* waveform = nullptr;
    WaveformForm form{};
    // Dechirped: the ramp laws by waveform ID and their common support L.
    std::array<WaveformForm::Fmcw, 2> ramp_laws{};
    std::int32_t ramp_law_count = 0;
    double ramp_duration_s = 0;
    const ITimeline* timeline = nullptr;
    TimelineDescription timing{};
    // Host rows of the timeline's transmit history, re-read to check blocks.
    mutable radio::TransmitRows history_rows;
    Domain domain;
    // The timeline's L_tx, copied at bind_timeline and at each collection start.
    double tx_loss = 1;
    bool integer_sample_hold = false, prepared = false, intra_pulse_velocity = false,
         direct_path = false;
    // Scene anchor the schedule subtracts before f64 conversion; the host uses
    // it to reproduce the cached direct-path geometry exactly.
    std::array<double, 3> cache_anchor{};
    std::array<PhaseReference, 8> phases{};
    std::size_t phase_count = 0;
    Tensor fd_weight_storage, fd_frequency_storage;  // Owned FD tables.
    TensorView fd_weights{};      // c64[N] in fd_weight_storage, normalized by fd_scale_s
    TensorView fd_frequencies{};  // f64[N] in fd_frequency_storage; sampled forms only
    double fd_scale_s = 0, fd_observation_s = 0;
    std::int64_t fd_panel_count = 1, fd_work = 0;
    // Queued means submitted, not completed. GPU-complete reuse of the stage
    // and the table leases protect readers; this is not a cross-stream event
    // or a lock.
    mutable bool fd_weights_queued = false;
    mutable cudaStream_t fd_weight_stream = nullptr;
    mutable Status fd_fault = success();
  };
}  // namespace curf::scene::detail
