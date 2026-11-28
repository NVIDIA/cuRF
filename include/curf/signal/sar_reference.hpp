// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Prepared matched-filter reference for FD and TD SAR imaging.
 *
 * The registered SAR reference model owns the coefficient buffers; the image
 * stage and writer bind the same model. Image preparation fills and seals the
 * reference before execution, and this profile exposes its host metadata.
 */
#pragma once

#include <curf/simulation/acquisition.hpp>

namespace curf::scene {
  /** The signal representation the matched image operator was built for. */
  enum class SarReferenceInputLaw : std::uint8_t { direct_physical_fd = 0, td_sampled_zoh = 1 };

  /**
   * Finite transform used only for td_sampled_zoh.
   *
   * Ns=input_samples native time samples have spacing sample_interval_s (dt).
   * fft_length=F is explicit, F>=Ns, and frequency_count=K consecutive signed
   * bins start at first_bin. Their RF grid is fc+q/(F*dt). Thus the FFT period
   * is F*dt and the observed interval is Ns*dt; neither is an FD noise interval.
   * The sampled reference has reference_samples c64 words at
   * reference_origin_s and reference_sample_rate_hz. reference_uses_author_grid
   * means the authored stepped-FM rate and count are used rather than 1/dt.
   * sampled_energy_s=dt*sum|s_ref|^2 and fourier_scale_s=sqrt(E_zoh/(K*df)).
   * The waveform profile records the continuous energy separately.
   * For signed q and nu=q/(F*dt), the finite map is
   * dt*sinc(pi*nu*dt)*exp(-i*pi*nu*dt)*exp(-i*2pi*nu*t0)
   * times sum_n y[n]*exp(-i*2pi*q*n/F), with sinc(x)=sin(x)/x.
   * The acquisition divides by Tref and applies SRP/carrier/clock corrections;
   * the sampled reference uses its own support origin without acquisition phase.
   *
   * The pinned f64 tensors hold the RF coordinates [K], transformed receiver
   * noise variances [K] and scene-frame processing SRPs [P,3]; they are
   * immutable after sealing. proper_noise_qualified allows nonzero variance
   * only for proper white native noise with F==Ns and no hard blank. A clipped
   * TD waveform or a noisy zero-padded FFT is not equivalent to direct FD
   * synthesis. All fields are zero for direct_physical_fd.
   */
  struct SarTdTransformProfile {
    std::int64_t input_samples = 0, fft_length = 0, first_bin = 0, frequency_count = 0;
    std::int64_t reference_samples = 0;
    double sample_interval_s = 0, reference_origin_s = 0, reference_sample_rate_hz = 0;
    double sampled_energy_s = 0, fourier_scale_s = 0;
    double frequency0_hz = 0, frequency_step_hz = 0;
    bool reference_uses_author_grid = false, proper_noise_qualified = false;
    TensorView rf_frequencies_hz{}, frequency_noise_power_w{}, processing_srp_scene_m{};
    TensorView sampled_reference{};  // host_pinned c64[M] words
  };

  /**
   * One sealed image reference and its acquisition description.
   *
   * waveform_weights is c64 [frequency] containing W(fRF-fc)/Tref, exactly as
   * used by the imager. frequency_weights and pulse_weights are real f64
   * nonnegative windows of lengths N and P respectively. All three tensors are
   * host_pinned and complete. For direct_physical_fd W is the continuous
   * negative-sign Fourier transform in seconds, Tref=sqrt(E/(N*df)), and the
   * signal's FD-only scale/interval apply. For td_sampled_zoh W is the exact
   * finite left-ZOH transform of td.sampled_reference, N means private K, and
   * td.fourier_scale_s uses sampled E_zoh; the native signal remains fast_time
   * with zero FD-only scale/interval. In either law w=W/Tref
   * is dimensionless and the resulting image retains its input sqrt(W) units.
   * denominator=(sum pulse_weights)*sum(frequency_weights*abs(w)^2);
   * sum_scale is its applied reciprocal, with no RCS calibration or fitted gain.
   * frequency_noise_energy=sum(frequency_weights^2*abs(w)^2) propagates the
   * admitted independent proper FD receiver noise. For TD that field instead
   * includes the actual nonuniform variances: sum(b^2*|w|^2*v[k]), in watts.
   * output_noise_power_w is the rounded receiver variance before this
   * processing (per FD bin or native TD sample, as selected by input_law).
   * A pulse prefix uses the same full-P denominator and only its own pulse
   * weights in the image-noise sum. normalization_id names this law.
   *
   * Keep the reference, timeline, waveform, source and receiver models alive
   * through every read; copying this record acquires no owner. Source
   * geometry stays in the pulse records, and the image carries its grid and
   * collection identities separately.
   */
  struct SarImageReferenceProfile {
    SignalReferenceProfile signal{};
    SarReferenceInputLaw input_law = SarReferenceInputLaw::direct_physical_fd;
    SarTdTransformProfile td{};
    std::uint64_t run_id = 0;
    TensorView waveform_weights{}, frequency_weights{}, pulse_weights{};
    double denominator = 0, sum_scale = 0, frequency_noise_energy = 0;
    double output_noise_power_w = 0;
    char normalization_id[64]{};
  };

}  // namespace curf::scene

namespace curf::scene::detail {
  // Pinned TD views of one block for the raw writer: history is c64[W, K] and
  // both scene-frame phase-center tensors are f64[W, 3], for this block's rows
  // only. The views stay valid until the TD image stage retires the block.
  struct SarTdSnapshot {
    TensorView history{}, tx_phase_centers{}, rx_phase_centers{};
  };

}  // namespace curf::scene::detail
namespace curf::scene {
  /**
   * Query the reference model after image preparation succeeded. No
   * allocation, CUDA work or synchronization occurs. Foreign, unsealed or
   * faulted models fail without changing out; success borrows host storage.
   */
  CURF_SIMULATION_EXPORT Status sar_image_reference_profile(const IModel&,
                                                            SarImageReferenceProfile& out) noexcept;
}  // namespace curf::scene
