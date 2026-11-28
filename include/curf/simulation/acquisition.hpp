// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Metadata describing TD IQ and direct FD returns for downstream processing.
 *
 * Joins the waveform form, the timeline rows (read through ITimeline),
 * oscillator references and the PulseBlock/SignalBlock descriptors of a
 * producer. Nothing here synthesizes or
 * converts samples; a direct ideal FD response is not the Fourier transform
 * of a finite received pulse.
 */
#pragma once

#include <curf/simulation/conventions.hpp>
#include <curf/simulation/export.hpp>
#include <curf/simulation/radio/processing.hpp>
#include <memory>

namespace curf::scene {
  /**
   * Physical signal products emitted by synthesis.
   * All use sqrt(W) samples with negative propagation phase. Received IQ may
   * be taken before or after receiver effects; the tag does not say which.
   * ideal_fd_response has a unit waveform spectral factor,
   * without finite-pulse/window support. normalized_waveform_fd_response uses
   * the authored baseband spectrum W(fRF-fc)/Tref, with the copied Fourier
   * scale defined below. None of these tags denotes matched-filtered data.
   */
  enum class SignalProduct : std::uint8_t {
    received_td_iq,
    ideal_fd_response,
    normalized_waveform_fd_response
  };

  /**
   * Delay in the propagation exponential: full path or path minus SRP path.
   * TD uses exp(-i*2*pi*fc*tau), FD exp(-i*2*pi*fRF*(tau-tau_SRP)).
   * Source and receiver oscillator origins add their separate phase factor.
   */
  enum class SignalDelayReference : std::uint8_t { absolute, scene_reference_point };

  /**
   * Acquisition and reference description returned by the profile query.
   *
   * timeline holds a shared copy of the timeline's description and nominal
   * rows; copying the profile shares it. waveform is the IWaveform's form for
   * ID zero; its device tables
   * borrow that model. Both phase records are value copies. Phase origins keep
   * integer GPS ns and residual phase cycles:
   * Phi(f)=f*(origin_rx-origin_tx)+phase_tx-phase_rx. Evaluate Phi at fc for
   * TD and each physical RF sample for direct FD, preserving integer epochs.
   *
   * TD sample n is at RcvTime + axis0 + n*axis_step, in block-local seconds.
   * RcvTime is the nominal receive reference time, not necessarily the first
   * sampled instant: a nonzero axis0 shifts the receive sampling grid. The RF
   * carrier is timeline.carrier_hz. FD axis0/axis_step are physical RF Hz,
   * not offsets.
   * The physical waveform spectrum uses nu=fRF-fc and carries its Fourier
   * scaling in seconds explicitly. Callers must not modify this profile or
   * its borrowed arrays.
   */
  struct SignalReferenceProfile {
    std::shared_ptr<const radio::TimelineRows> timeline;
    WaveformForm waveform{};
    SignalProduct product{};
    SignalDelayReference delay_reference{};
    PhaseReference transmitter_clock{}, receiver_clock{};
    // normalized_waveform_fd_response stores A*W(fRF-fc)/Tref in sqrt(W), with
    // Tref = sqrt(E/(N*df)) from waveform energy E and the RF grid. Multiply
    // by Tref to recover sqrt(W)*s continuous Fourier coefficients. Zero for
    // other products.
    double fd_fourier_scale_s = 0;
    // Tobs = 1/df, the orthogonal noise and reference interval; it is not
    // necessarily a finite receive window. Hardware noise requires full echo
    // support in clock-corrected SRP time, where the interval starts at
    // TOA1 + waveform support origin; noiseless and RMS spectra need no
    // clipping. Raw data keeps exp(+i*2*pi*fRF*(origin_rx-origin_tx)), so its
    // inverse Fourier support is shifted by the negative clock-origin difference.
    double fd_noise_interval_s = 0;
  };

  /**
   * Validated metadata plus the producer's block descriptors.
   *
   * pulse holds the source IDs, times and poses, receive windows and SRP;
   * signal holds dense [channel,window,sample] samples. Nothing is copied:
   * keep the descriptors, their storage and the timeline alive through every
   * use. Producer-ready events and stream and lease rules still apply; a
   * successful query does not wait for or inspect CUDA data.
   */
  struct SignalReferenceView {
    SignalReferenceProfile reference{};
    const PulseBlock* pulse = nullptr;
    const SignalBlock* signal = nullptr;
  };

  /**
   * Read the source law and oscillator metadata, without GPU work.
   *
   * Accepts FAST_TIME with any pulsed waveform form, or FD_STEPPED with
   * ideal_fd or a physical waveform with a spectrum (normalized FD product;
   * not gaussian). phases must be the
   * store used to prepare the producer; that cannot be checked here. The
   * selected phase records are copied, so the profile does not borrow the
   * store. Unsupported model/domain combinations and missing phase IDs fail
   * without changing out.
   */
  CURF_SIMULATION_EXPORT Status signal_reference_profile(const ITimeline&,
                                                         const IWaveform&,
                                                         const PhaseReferenceStore& phases,
                                                         SignalReferenceProfile& out) noexcept;

  /**
   * Join an unmodified profile to the producer's block descriptors.
   *
   * Checks structural contracts, block identity, RF and time axes, source and
   * clock IDs, nominal times and applicable SRP rows. Source TX rows may
   * include history (T need not equal W); NominalTx is an ID, never a row
   * index. Empty window blocks are accepted. Host metadata is read
   * synchronously; CUDA data is not read. Matching metadata cannot prove the
   * tensors came from the stated producer. Failure leaves out unchanged.
   */
  CURF_SIMULATION_EXPORT Status signal_reference_view(const SignalReferenceProfile&,
                                                      const PulseBlock&,
                                                      const SignalBlock&,
                                                      SignalReferenceView& out) noexcept;
}  // namespace curf::scene
