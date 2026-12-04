<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Validation

This page lists what the SDK's tests check, against which reference, and with
what result, one table per subsystem. Every number is copied from the page
that owns the subsystem; follow the link under each heading for conditions,
equations and the full test list. The last section lists every check that no
test makes.

See the [example qualification record](example-qualification.md) for the
candidate revision, run profiles, and results for the shipped examples.

Columns:

- **Reference**: what the SDK output is compared with. *Closed form* is an
  analytic formula; *published model* is a model or measurement from the
  literature; *host reference* is an independent FP64 host implementation in
  the test sources (or SciPy or NumPy); *another code path* is a second SDK
  path that must give the same answer (a different block split, method or
  form).
- **Result**: the number or outcome as the owning page states it.
- **Kind**: *asserted* means the value is the tolerance the test asserts in
  its source, so a pass shows the error is inside that bound; *measured* means
  the value is one the test measures and prints;
  *measured (asserted)* means a measured value with the asserted tolerance
  given in parentheses beside it; *pass* means the test asserts an exact or
  qualitative outcome and no number is quoted.

## Running a named test

Tests are registered with CTest in a build configured with
`-DCURF_BUILD_TESTS=ON` ([getting started](../how-to/install/build-and-install.md#configure-build-and-install)):

```bash
ctest --test-dir <build-dir> -N                                  # list every test name
ctest --test-dir <build-dir> -R '^ocean_surface.spectrum.normalization$' --output-on-failure
```

`-R` takes a regular expression; anchor it with `^...$` to run one test. A name
ending in `.*` on this page stands for every test with that prefix. Every test
also carries its component (the first segment of its name), `host` or `gpu`, and
`slow` when a run takes more than about two minutes, for `-L`
([labels](../../tests/README.md#labels)).

Printed values:

- CTest shows a test's output only when it fails (`--output-on-failure`) or in
  verbose mode (`-V`); the output of every test of the last run is also in
  `<build-dir>/Testing/Temporary/LastTest.log`.
- The `physics.pipeline.*` tests run Python files under
  `tests/physics_pipeline/` with pytest's output capture on. To see what
  they print, run the file directly with `python -m pytest -s` and
  `CURF_SDK=<install-prefix>` in the environment
  ([SAR imaging](../explanation/simulation/physics/sar-imaging.md#validated-range-and-results)).
  `test_waveform.py` also needs `CURF_EXAMPLE_PLUGINS` set to the directory
  of the built `libradar_effects_plugin.so`
  ([waveforms and processing](../explanation/simulation/physics/waveforms-and-processing.md#validated-range-and-results)).
- Many tests run `curf-run` from the installed SDK and need the fixture
  `physics_sdk`, whose setup test `physics.pipeline.install` installs the build
  first; add `-FS physics_sdk` to skip that setup when the install is current
  ([build reference](../../CONTRIBUTING.md#developer-targets)).
- GPU access. Two tests must not use one GPU at the same time. The GPU tests
  share `RESOURCE_LOCK curf_gpu`, so CTest runs them one at a time
  ([GPU use and locking](../../tests/README.md#gpu-use-and-locking)).
- `custom_cfar.build` and `custom_cfar.runs` need the SDK that the
  `physics.pipeline.install` fixture installs; `ctest -L custom_cfar` pulls the
  fixture in ([stage author guide](../how-to/simulation/plugins/write-a-stage.md#testing-a-stage)).

## Signal synthesis

Owner: [signal synthesis](../explanation/simulation/physics/signal-synthesis.md#validated-range-and-results).

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Raw PD echo magnitude equals the radar-equation voltage times the Barker chip, per pulse | closed form | `physics.pipeline.pd` (`test_raw_echo_matches_radar_equation`) | within relative 1e-5 | asserted |
| In-pulse Doppler phase ramp equals $2\pi(-2v/\lambda)\Delta t$ per sample | closed form | `physics.pipeline.pd` (`test_intra_pulse_doppler_phase_ramp`) | within relative 2e-3, absolute 1e-6 rad | asserted |
| In-pulse Doppler of two moving sites: each leg's rate relative to its endpoint, every echo sample | closed form | `physics.pipeline.bistatic` (`test_two_leg_intra_pulse_doppler`) | magnitude within relative 1e-5, phase within 1e-4 rad; target-only rate misses by > 1e-2 rad | asserted |
| Receiver noise variance equals $k_BTFB$ | closed form | `physics.pipeline.pd` (`test_receiver_noise_variance_is_ktfb`) | mean power within relative $5/\sqrt n$, I and Q variances within relative $5\sqrt{2/n}$ ($n$ = 4096 samples) | asserted |
| System loss divides echo power by $L_{sys}$ once | closed form | `physics.pipeline.pd` (`test_system_loss_scales_echo_once`) | pass | pass |
| Dechirped phase equals $2\pi(f_0\tau + S\tau u - S\tau^2/2)$ at every sample | closed form | `physics.pipeline.fmcw` (`test_dechirped_phase_follows_lo_times_conj_rx`) | within 3e-7 rad | asserted |
| Dechirped amplitude equals the radar equation with $\lambda$ at the middle ADC sample | closed form | `physics.pipeline.fmcw` (`test_amplitude_matches_radar_equation`) | within relative 3e-7 | asserted |
| Beat frequency equals $S\tau$ | closed form | `physics.pipeline.fmcw` (`test_beat_frequency_is_slope_times_delay`) | within 0.01 Hz | asserted |
| 1100-carrier split sum equals the sum of two 550-carrier direct sums | another code path | `physics.pipeline.fmcw` (`test_split_carrier_sum_matches_sum_of_unsplit_batches`) | pass | pass |
| FMCW with time-division transmit antennas: between the chirps of two antennas the dechirped phase moves by $2\pi\,\Delta\tau\,(f_0 + Su - S\bar\tau)$, $\Delta\tau$ the transmit path difference over $c$; every sample has the phase of its own antenna's delay | closed form | `physics.pipeline.fmcw` (`test_tdm_phase_between_antennas_is_the_path_difference`) | within 6e-7 rad (difference), 3e-7 rad (absolute) | asserted |
| The written `tx_config_id` and `TxPos` follow `fmcw.tx_sequence` for a cyclic (`[0, 1]`, `[0, 1, 2]`) and a non-cyclic (`[0, 2, 1, 2]`) order, with unchanged ramp times; chirps stay in transmission order for a moving target; the pulse sidecar lists the antenna offsets | closed form | `physics.pipeline.fmcw` (`test_tdm_written_tx_config_follows_the_sequence`, `test_tdm_chirps_keep_physical_order`) | exact rows; chirp-to-chirp phase within 6e-7 rad | asserted |
| With `history_ramps: 1` the echo heard one ramp late has the phase of delay $\tau - T$ from the antenna of the earlier ramp | closed form | `physics.pipeline.fmcw` (`test_tdm_history_ramp_echo_uses_the_earlier_antenna`) | within 3e-7 rad | asserted |
| The FMCW TDM-MIMO example equals the sum of its three targets' closed-form echoes up to one common factor | closed form | `physics.pipeline.fmcw` (`test_tdm_example_matches_closed_form_echoes`) | within relative 2e-6 | asserted |
| Refused: a `tx_sequence` index the array lacks, an antenna that never transmits, a ramp count that is not a whole number of repetitions, several transmit antennas on a fast-time timeline, and `processing.beam`, `doppler` or `cfar` in a scenario with several transmit antennas | refusal | `physics.pipeline.fmcw` (`test_tdm_refusals`, `test_tdm_scenario_refuses_processing_that_is_not_tdm_aware`), `schedule_antennas.refusals`, `scenario.expansion` | pass | pass |
| The schedule stage's `TxPos` of every transmission, history rows included, is the platform position at its time plus the attitude-rotated offset of its own antenna | closed form | `schedule_antennas.offsets` | within 1e-12 m | asserted |
| With a static platform and scene, every ramp of a time-division run equals the same ramp of a single-antenna run whose transmit offset is that ramp's antenna: land clutter (scenario) and mesh physical optics (`curf.complex_scene.po`, no history ramps) | another code path | `physics.pipeline.land_clutter` (`test_fmcw_tdm_ramps_match_single_antenna_runs`), `physics.pipeline.complex_scene` (`test_fmcw_tdm_mesh.py`) | bitwise equal | asserted |
| 1100-carrier stepped-FD recurrence equals the sum of two direct batches | another code path | `physics.pipeline.sar` (`test_large_fd_batch_matches_sum_of_direct_batches`) | max error 0.4755 of the bound (three c64 roundings plus $10^{-12}\sum_j A_j$) | measured (the bound is asserted) |
| 1100-carrier fast-time recurrence (LFM, Barker-13, 101-chip P4; at rest and moving) equals the sum of two direct batches | another code path | `physics.pipeline.sar` (`test_large_td_batch_matches_sum_of_direct_batches`) | max error 0.4751 to 0.6832 of the same bound | measured (the bound is asserted) |
| 200-carrier fast-time recurrence (LFM, Barker-13, 101-chip P4) equals the direct sum of the same batch run without a memory plan | another code path | `physics.pipeline.sar` (`test_small_td_batch_recurrence_matches_direct`) | within one c64 rounding plus $10^{-12}\sum_j A_j$ | asserted |
| Staggered-PRI echoes start at $\lceil 2R(t_p)/c/\Delta t\rceil$ with the radar-equation voltage, and their phase follows the actual pulse times | closed form | `physics.pipeline.timeline` | pass | pass |
| Two-leg echo samples under linear and turning platforms, and the direct path at delay $D/c$ | closed form | `physics.pipeline.bistatic` | magnitude within relative 1e-5, phase within 1e-4 rad | asserted |
| A sampled Barker-13 form gives the exact form's raw IQ | another code path | `physics.pipeline.waveform` (`test_pd_sampled_barker_matches_exact_code`) | relative L2 0.000e+00 | measured |

Other tests on the page: `physics.pipeline.scatter`, `physics.pipeline.receiver`,
`point_legs.far_targets_clear`, `point_legs.never_accepts_a_rejected_target`.

## Waveforms and processing

Owner: [waveforms and processing](../explanation/simulation/physics/waveforms-and-processing.md#validated-range-and-results).

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| PD map peak at the range bin of $2R/c$; axis origin and spacing | closed form | `physics.pipeline.pd` (`test_range_peak_at_round_trip_delay`) | axis start within 1e-12 m, step within relative 1e-12 | asserted |
| PD map peak at $f_D = -2v_r/\lambda$ on the shifted, cropped axis | closed form | `physics.pipeline.pd` (`test_doppler_peak_at_two_v_over_lambda`) | velocity within relative 1e-9 | asserted |
| PD map peak $= 0.8739\sum\lvert c_m\rvert^2 \sum_p v_p A_p$ | closed form | `physics.pipeline.pd` (`test_processed_peak_matches_processing_gains`) | within relative 1e-5 | asserted |
| Four-element beam peaks at the target azimuth; coherent gain $\sqrt E$; every steered peak matches the array factor | closed form | `physics.pipeline.pd` (`test_array_*`) | gain within relative 2e-4 | asserted |
| FMCW range FFT peak at $f_b N \Delta t$; chirp-to-chirp phase $2\pi\cdot 2vT/\lambda$; Doppler bin $M/2 + f_d M T$ | closed form | `physics.pipeline.fmcw` | axis within relative 1e-12; phase rate within relative 1e-7; velocity within relative 2e-5 | asserted |
| FMCW triangle: range from $(f_{up}-f_{down})/2$, Doppler from the beat mean and from the pair-period phase | closed form | `physics.pipeline.fmcw` (`test_triangle_*`) | beat half-difference and mean within 0.01 Hz of the exact phase model; beat mean within relative 1e-3 of $2vf_0/c$; pair-period Doppler within relative 1e-7 | asserted |
| FMCW beam peak equals the array response; matched gain $\sqrt{ENM}\,g_N g_M$ with the Hamming coherent gains of both windows | closed form | `physics.pipeline.fmcw` (`test_steering_at_target_maximizes_beam_with_coherent_gain`) | within relative 1e-4 | asserted |
| Range-Doppler refuses a staggered timeline, naming `uniform_pri` | refusal | `physics.pipeline.timeline` | pass | pass |
| A CPI split into blocks gives byte-identical maps and CFAR outputs to one block (64 to 512 pulses, array and look-back cases) | another code path | `cpi_blocks.equivalence` | pass | pass |
| CPIs of 1000 to 4096 pulses match an FP64 reference built from the raw IQ | host reference | `cpi_blocks.reference` | relative L2 ≤ 1e-5 | asserted |
| Out-of-order, skipped, repeated and incomplete CPIs and an oversize CPI are refused | refusal | `cpi_blocks.errors` | pass | pass |
| Doppler windows and range tapers of every family (`custom` with seeded coefficients) match SciPy's FP64 windows | host reference (SciPy) | `cpi_windows.weights` | within 1e-6 absolute | asserted |
| Blackman weights against the closed form, nonnegative, coherent gain $0.42(N-1)/N$; `custom` applied as given; their records | closed form | `cpi_windows.records` | weights within 1e-15, gain within 1e-14 | asserted |
| Taylor Doppler window and Hann range taper, and Blackman and `custom` on either axis, end to end against an FP64 reference | host reference | `cpi_windows.endtoend` | relative L2 ≤ 1e-5 | asserted |
| FMCW range and Doppler FFTs with every window family except `none` against an FP64 windowed FFT using the PD cores' weights; written `range_taper` and `doppler_window` records | host reference | `cpi_windows.fmcw` | map relative L2 ≤ 1e-5; records equal the PD cores'; gains within relative 1e-9 of SciPy | asserted |
| Window parameter refusals (PD and FMCW, including `custom` of the wrong length, all-zero coefficients and the unknown key `window_coefficients`) | refusal | `cpi_windows.errors`, `cpi_windows.fmcw`, `cpi_windows.records` | pass | pass |
| A tangent-FM pulse from a plug-in as a `sampled` form: PD peak and radar equation | closed form | `physics.pipeline.waveform` (`test_pd_nlfm_peak_and_radar_equation`) | measured 1.1467007e-02 against 1.1467004e-02 (relative 2.72e-07, tolerance 2.07e-04) | measured (asserted) |
| A sampled Barker-13 matches the exact form's raw IQ | another code path | `physics.pipeline.waveform` | relative L2 0.000e+00 | measured |
| Map axes of bistatic maps (range sum, range-rate sum) through clustering | closed form | `map_axes.cluster_bistatic` | pass | pass |

Other tests on the page: `map_axes.forward`, `map_axes.compose`.

## SAR imaging

Owner: [SAR imaging](../explanation/simulation/physics/sar-imaging.md#validated-range-and-results). All
rows come from `physics.pipeline.sar` on the spotlight example with the test's
overrides (platform at 5000 m/s along +x, one target at (7, 1003, 0) m, a
61 × 61 grid of 0.05 m pixels; FD uses 33 steps of 5 MHz). Each row gives the
measured value against the expected value; the tolerance is asserted.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Peak pixel at the target (FD and TD) | closed form (geometry) | `physics.pipeline.sar` | pixel (25, 25) against (25, 25), exact | measured (asserted: exact) |
| Range −3 dB width, rectangular | closed form | `physics.pipeline.sar` | 0.8088 m against 0.8051 m (relative 0.01) | measured (asserted) |
| Range −3 dB width, Hamming | closed form | `physics.pipeline.sar` | 1.2094 m against 1.2076 m (relative 0.01) | measured (asserted) |
| Range −3 dB width, Taylor | closed form | `physics.pipeline.sar` | 1.0783 m against 1.0759 m (relative 0.01) | measured (asserted) |
| Range −3 dB width, Kaiser | closed form | `physics.pipeline.sar` | 1.3110 m against 1.3111 m (relative 0.01) | measured (asserted) |
| Cross-range −3 dB width, rectangular | closed form | `physics.pipeline.sar` | 1.0058 m against 1.0057 m (relative 0.003) | measured (asserted) |
| Cross-range −3 dB width, Hamming | closed form | `physics.pipeline.sar` | 1.5980 m against 1.5980 m (relative 0.003) | measured (asserted) |
| Cross-range −3 dB width, Taylor | closed form | `physics.pipeline.sar` | 1.3383 m against 1.3381 m (relative 0.003) | measured (asserted) |
| Cross-range −3 dB width, Kaiser | closed form | `physics.pipeline.sar` | 1.8033 m against 1.8033 m (relative 0.003) | measured (asserted) |
| FD peak, RCS 1 m² (mean radar-equation amplitude) | closed form (radar equation) | `physics.pipeline.sar` | 6.6895539e-10 sqrt(W) against 6.6895539e-10 sqrt(W) (relative 1e-6) | measured (asserted) |
| FD peak, RCS 4 m² | closed form (radar equation) | `physics.pipeline.sar` | 1.3379108e-09 sqrt(W) against 1.3379108e-09 sqrt(W) (relative 1e-6) | measured (asserted) |
| TD peak (radar equation times the finite sampling gain 0.997578) | closed form (radar equation) | `physics.pipeline.sar` | 6.6733530e-10 sqrt(W) against 6.6733531e-10 sqrt(W) (relative 1e-6) | measured (asserted) |
| TD / FD peak ratio | another code path | `physics.pipeline.sar` | 0.9975782 against 0.9975782 (relative 1e-6) | measured (asserted) |
| Back-projection against exact, FD, oversample 4 | another code path (exact method) | `physics.pipeline.sar` | error 5.335e-03 of the peak; bound 1.941e-02 (interpolation bound plus 6e-6, times 1.01) | measured (asserted bound) |
| Back-projection against exact, FD, oversample 16 | another code path (exact method) | `physics.pipeline.sar` | 2.943e-04; bound 1.223e-03 | measured (asserted bound) |
| Back-projection against exact, TD, oversample 4 | another code path (exact method) | `physics.pipeline.sar` | 3.706e-03; bound 1.941e-02 | measured (asserted bound) |
| Back-projection against exact, TD, oversample 16 | another code path (exact method) | `physics.pipeline.sar` | 2.144e-04; bound 1.223e-03 | measured (asserted bound) |
| Back-projected range widths match the exact discrete window responses (rectangular and Hamming) | closed form | `physics.pipeline.sar` | pass | pass |
| Blocks of one pulse give the same image as blocks of two (exact and back-projection) | another code path | `physics.pipeline.sar` | pass | pass |
| Method settings refused when missing, present without `backprojection` or not a power of two | refusal | `physics.pipeline.sar` | pass | pass |
| A TD image of a plug-in `sampled` tangent-FM pulse peaks at the target pixel | closed form (geometry) | `physics.pipeline.waveform` | pass | pass |
| A staggered-PRI TD collection focuses with the radar-equation peak times the TD sampling gain | closed form | `physics.pipeline.timeline` | pass | pass |

Other tests on the page: `physics.pipeline.antenna_loss`, `physics.pipeline.scatter`.

## Bistatic

Owner: [bistatic](../explanation/simulation/physics/bistatic.md#validated-range-and-results). Every
tolerance below is asserted by `physics.pipeline.bistatic`.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| A receiver platform with the transmitter's pose gives bitwise the monostatic raw IQ, maps, power, noise and detections | another code path (monostatic) | `physics.pipeline.bistatic` | bitwise | asserted |
| Bistatic map axes are the monostatic ones times two (range sum $c\Delta t$, range-rate sum $-\lambda\Delta f_D$) | closed form | `physics.pipeline.bistatic` | relative 1e-15 | asserted |
| Monostatic truth has equal legs and a zero bistatic angle | closed form | `physics.pipeline.bistatic` | exact | asserted |
| Every echo sample of two moving Swerling-0 targets at bistatic angles of 146° and 72°, Gaussian TX and RX patterns, turned and moving transmitter and receiver, equals the FP64 two-leg radar equation | host reference (FP64 two-leg radar equation) | `physics.pipeline.bistatic` | magnitude rtol 1e-5, phase 1e-4 rad | asserted |
| The same under non-linear motion (`curf.simulation.platform.track` transmitter at constant turn rate, `curf.simulation.platform.sampled` receiver on a climbing arc) | host reference | `physics.pipeline.bistatic` | as above; TX poses to 1e-12, RX poses bitwise | asserted |
| Truth leg ranges, bistatic angle, range, Doppler and signal power | closed form | `physics.pipeline.bistatic` | ranges rtol 1e-12, angles 1e-12 rad, Doppler rtol 1e-9, power rtol 1e-5 | asserted |
| Direct path at delay $D/c$ with $\sqrt{P_t/L}\,\lambda/(4\pi D)\,H_tH_r$ | closed form | `physics.pipeline.bistatic` | magnitude rtol 1e-5, phase 1e-4 rad | asserted |
| A four-element array on a receiver turned 90°: phase centers rotated by the receive attitude, beam peak at the target's body azimuth at its range-sum bin | closed form | `physics.pipeline.bistatic` | pass | pass |
| Each example target's map peak at its range-sum and Doppler bins, detection within one bin | closed form | `physics.pipeline.bistatic` | pass | pass |
| Forward-scatter truth RCS equals the closed form at each pulse's geometry (β near 179°, 175°, 150°), and every echo sample uses that RCS; a Swerling-2 target near 178° fluctuates | closed form | `physics.pipeline.bistatic` | rtol 1e-9 (RCS), 1e-5 (samples and power); the Swerling-2 target is checked for fluctuation only | asserted |
| Forward scatter on a monostatic scene equals the closed form at β = 0; other targets unchanged bitwise | closed form | `physics.pipeline.bistatic` | rtol 1e-9 | asserted |
| Forward scatter with receive history uses each source's TxPos and its window's RcvPos | closed form | `physics.pipeline.bistatic` | rtol 1e-9 | asserted |
| Refusals: mismatched receiver/geometry, non-point mechanism, non-fast-time bistatic timeline, malformed forward-scatter targets, missing `base` | refusal | `physics.pipeline.bistatic` | pass | pass |
| Forward-scatter law | host reference (independent evaluation) | `point_legs.forward_scatter_law` | pass | pass |
| Forward-scatter model on the host, device draws against the host, parameters | host reference | `point_legs.forward_scatter_model_host`, `point_legs.forward_scatter_model_device`, `point_legs.forward_scatter_params` | pass | pass |
| Clustering reports range-sum and range-rate-sum coordinates | closed form | `map_axes.cluster_bistatic` | pass | pass |

Other tests on the page: `map_axes.forward`, `map_axes.compose`.

## Antenna and propagation

Owner: [antennas, propagation, target RCS and receiver noise](../explanation/simulation/physics/antenna-and-propagation.md#validated-range-and-results).

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Two-leg radar equation per raw sample (PD, isotropic antennas, vacuum, Swerling 0, noise off) | closed form | `physics.pipeline.pd` (`test_raw_echo_matches_radar_equation`) | every echo sample magnitude within $10^{-5}$ relative of $\sqrt{P_t G_t G_r \lambda^2\sigma/((4\pi)^3R^4L_{tx})}$; outside the echo below $10^{-6}$ of its peak | asserted |
| System loss acts once on the signal ($L_{sys} = 3$, noise off) | closed form | `physics.pipeline.pd` (`test_system_loss_scales_echo_once`) | echo amplitude $1/\sqrt 3$ of the radar-equation value within $10^{-5}$ relative | asserted |
| Thermal noise power ($T = 290$ K, $F = 2$, $B = 73$ MHz, $L_{sys} = 3$; and $T = 400$ K, $F = 4$, $B = 100$ MHz; 4096 complex samples) | closed form | `physics.pipeline.pd` (`test_receiver_noise_variance_is_ktfb`) | mean $\lvert n\rvert^2$ within $5/\sqrt{4096}$ relative of $kTFB$; I and Q variances each within $5\sqrt{2/4096}$ relative of $kTFB/2$; mean within 5 standard errors of zero; header `noise_power` within $10^{-6}$ relative | asserted |
| Noise bandwidth default and record | closed form | `receiver_hw.thermal_noise_bandwidth` | exact equality: $B$ = sample rate and recorded; authored $B$ used and recorded; `rms` records the sample rate; FD keeps the stream's bandwidth; no sample rate and no $B$ is refused | asserted |
| Gaussian analytic antennas on moving, turning platforms (bistatic PD, $G_t = 100$, $G_r = 50$, 1.6 rad beamwidths) | host reference (FP64 two-leg evaluation) | `physics.pipeline.bistatic` | every echo sample within $10^{-5}$ relative magnitude and $10^{-4}$ rad phase | asserted |
| Direct path | closed form | `physics.pipeline.bistatic` (`test_direct_path_between_platforms`) | every direct-path sample within $10^{-5}$ relative magnitude and $10^{-4}$ rad phase of $\sqrt{P_t/L_{tx}}\,\lambda/(4\pi R)\,F^{tx}_H F^{rx}_H$ | asserted |
| Polarization projection $\mathbf{r}^T S\mathbf{t}$ for H/H, V/V, H/V, slant 45°/45°, 45°/135°, RHC/RHC (diagonal form) and slant 45°/45°, RHC/RHC, RHC/LHC (scalar form) | closed form | `physics.pipeline.diagonal_carriers` | each raw sample equals the closed-form factor times the H/H reference within $2\times10^{-6}\max(1, \lvert S_{hh}\rvert, \lvert S_{vv}\rvert)$ of the echo voltage (same-sense circular scalar: factor 0; opposite sense: 1); matrix forms with scalar antennas refused | asserted |
| Projection at a vertical look: a diagonal carrier straight below the radar and 1 mm off that line, TX/RX H/H, slant 45°/135° and RHC/RHC | closed form | `physics.pipeline.diagonal_carriers` (`test_vertical_look`) | raw IQ finite; each sample equals the closed-form factor times the H/H reference on $+x$ at the same range within $2\times10^{-6}\max(1, \lvert S_{hh}\rvert, \lvert S_{vv}\rvert)$ of the echo voltage | asserted |
| Antenna and propagation from another plug-in (out-of-tree cos^n antenna and range-loss propagation in PD and SAR TD) | closed form | `physics.pipeline.antenna_loss` | echo amplitudes and ratios within $10^{-5}$ relative | asserted |
| Swerling device draws, models 0 to 4 | host reference | `point_legs.swerling_matches_host`, `point_legs.swerling_split_matches` | device factor within 2 ulp of the host law; key/draw split bitwise equal to the one-call law | asserted |
| Swerling coherence over 3 dwells | closed form (fluctuation rule) | `session_rearm.ids` | Swerling 0 constant; Swerling 1 constant within a dwell and different between dwells; Swerling 2 varies pulse to pulse | pass |

## Receiver hardware

Owner: [receiver hardware](../explanation/simulation/physics/receiver-hardware.md#validated-range-and-results).
The references are FP64 host references in `tests/receiver_hw/reference.hpp`
or closed forms. Only the filter response row has a measured value.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| STC gain per sample ($R_0 = 3$ km, $\alpha = 3.5$, $A = 40$ dB) | host reference | `receiver_hw.stc_gain` | within $2\times10^{-6}$ relative of the FP64 law; description unchanged | asserted |
| STC order and domain rules | refusal | `receiver_hw.stc_order` | refused with the effect's message; gate passes through | pass |
| STC receive-only window | closed form | `receiver_hw.stc_receive_only` | unit gain on that window, others attenuated | pass |
| Filter prototypes against tabulated `scipy.signal` responses and DC group delays | host reference (SciPy) | `receiver_hw.filter_scipy` | analog response within $10^{-9}\max(\lvert H\rvert, 10^{-3})$ and $\tau_0$ within $10^{-9}$ relative | asserted |
| Filter response, every family at orders 1, 5, 10, $M = 1025$, 62 977 off-grid frequencies up to $0.48 f_s$ | closed form (analog prototype) | `receiver_hw.filter_response` | magnitude within $10^{-4}$ relative and phase within $10^{-4}$ rad. Measured worst: magnitude $6.3\times10^{-5}$ (Butterworth order 10), phase $6.4\times10^{-5}$ rad (Chebyshev I order 5) | measured (asserted) |
| Linear convolution (several segments, both transform lengths, chunked rows) | host reference (FP64 convolution) | `receiver_hw.filter_convolution`, `receiver_hw.filter_chunks` | within $10^{-6}$ of the window peak; a work limit below one transform batch is refused | asserted |
| Delay compensation | closed form | `receiver_hw.filter_delay` | centroid moves less than 0.02 samples with compensation and by $\tau_0 f_s$ within 0.02 samples without | asserted |
| Filter noise ($10^6$ samples) | closed form | `receiver_hw.filter_noise` | output variance within 1 % of $P\sum g^2$; described power and ENBW within $10^{-12}$ | asserted |
| Filter input rules and DC | refusal; closed form | `receiver_hw.filter_bandwidth_check`, `receiver_hw.filter_refusals`, `receiver_hw.filter_dc` | refused; constant passes within $10^{-5}$ absolute, one grid length $M$ away from the window edges | asserted |
| ADC codes (2, 8, 14 and 24 bits; ties at $\pm0.5$, $\pm1.5$, $\pm2.5$ LSB; clipping) | host reference | `receiver_hw.adc_codes` | $\operatorname{rint}(y/\Delta)$ equals the reference code for every output component (ties to even) | asserted |
| ADC error statistics (Gaussian input, $s_q = 4\Delta$, $10^6$ samples per quadrature) | closed form | `receiver_hw.adc_error` | error variance within 1 % of $\Delta^2/12$; mean within $0.01\Delta$ | asserted |
| ADC SQNR (full-scale tone, 10, 12 and 14 bits) | closed form | `receiver_hw.adc_sqnr` | within 0.3 dB of $6.02\,b + 1.76$ dB | asserted |
| ADC clipping (`headroom_db: 6`) | closed form; host recount | `receiver_hw.adc_clipping` | clipped fraction per quadrature within 5 binomial standard deviations of the Gaussian tail; rail counts equal a host recount | asserted |
| ADC ranging and refusals | closed form | `receiver_hw.adc_ranging`, `receiver_hw.adc_refusals` | $\Delta$ within $10^{-12}$ of the formulas; description $+\Delta^2/6$; refusals as listed | asserted |
| Chain rules, determinism, CUDA-graph capture, call checks | another code path | `receiver_hw.order_rules`, `receiver_hw.determinism`, `receiver_hw.no_host_sync`, `receiver_hw.call_checks` | the three misorders refused and the scenario order composes; output bitwise identical; the captured graph reproduces the direct output; bad calls refused | pass |
| End to end: PD with noise, filter and default ADC; STC, noise, filter and ADC in one block and in 8-pulse blocks | closed form | `physics.pipeline.receiver_hw` | recorded noise power minus $\Delta^2/6$ equals $kT$ times the recorded ENBW within $10^{-6}$ relative, and step $= s_q/4$ of that filtered noise within $10^{-12}$; every output component a code in $[-8192, 8191]$; bitwise identical across runs and splits; missing plug-in named; STC refused on dechirped | asserted |
| ADC from another plug-in after thermal noise (PD and SAR TD, 8 bits) | closed form | `physics.pipeline.receiver` | output power $\sigma^2 + \Delta^2/6$ and error power $\Delta^2/6$ within 5 standard deviations; a polynomial phase error over `first_transmission_id`/`transmission_count` writes the same bytes as over the listed 32 IDs and differs from zero phase | asserted |
| Scenario keys `radar.receiver.stc`, `.filter`, `.adc` expand to the receiver-hardware model types | another code path | `scenario.expansion` | only the keys given appear | pass |

## Ocean surface

Owner: [ocean surface](../explanation/simulation/physics/ocean-surface.md#validated-range-and-results).
Values are measured; numbers in parentheses marked "tolerance" or "bound" are
asserted.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Automatic cascade plan for sea states 0, 1, 3, 5, 7 and 9 on 2 km at 0.25 m, 2 km at 0.5 m, 10 km at 0.5 m and 20 km at 1 m | plan rules | `ocean_surface.cascade.auto_sea_state_*` | every case used two tiles; sea state 0 at 20 km needed the 4096-point coarsest tile | measured |
| $A_\gamma$ against independent quadrature, $\gamma$ = 1 to 10 | host reference (quadrature) | `ocean_surface.spectrum.normalization` | error ≤ 2.5e-16 (tolerance 1e-9); $A_{3.3}$ = 0.65576 | measured (asserted) |
| $\int S\,d\omega = H_s^2/16$, $H_s$ 0.1 to 16 m, $\gamma$ 1, 3.3, 7 | closed form | `ocean_surface.spectrum.integral_equals_m0` | absolute error ≤ 2.2e-16 m² (relative ≤ 2.8e-13) | measured |
| $\int D\,d\theta = 1$ and $E[\cos(\theta-\theta_0)] = s/(s+1)$, $s_{max}$ 10 and 100 | closed form | `ocean_surface.spectrum.spreading_normalized` | error ≤ 9.3e-14 | measured |
| $\int\Phi\,d^2k = H_s^2/16$ | closed form | `ocean_surface.spectrum.wavenumber_density_integral` | absolute error ≤ 5.4e-15 m² (relative ≤ 8.6e-12) | measured |
| Fraction of $m_0$ below $k_{min}$ | closed form | `ocean_surface.spectrum.band_limits` | 2.0e-9 | measured |
| $\langle\lvert h_0\rvert^2\rangle / (\Phi\,\Delta k^2)$ over 130260 bins | closed form | `ocean_surface.realization.power_normalization` | 0.500 (expected 0.5); $\chi^2$ p = 0.90 | measured |
| Measured $\Omega$ against $\sqrt{g k} + \mathbf k\cdot\mathbf U$ at t = 100 s, $10^6$ s and $10^9$ s, with and without current | closed form | `ocean_surface.evolution.phase_speed`, `ocean_surface.evolution.phase_speed_current` | relative error ≤ 2.1e-6 (tolerance 1e-4) | measured (asserted) |
| 64-seed ensemble: elevation variance, slope variance against the captured spectrum | closed form | `ocean_surface.evolution.ensemble_variance` | 0.18787 against 0.18798 m² (0.06 %); 0.0049739 against 0.0049735 (0.008 %) | measured |
| Ensemble spectrum in 12 radial shells | closed form | `ocean_surface.evolution.ensemble_spectrum` | observed/expected 0.989 to 1.006, $\lvert z\rvert$ ≤ 2.2 | measured |
| Single wave: $\nabla\cdot\mathbf D = -kA$ at the crest; realized sea: mean $J$ 0.906 where $\eta >$ RMS, 1.095 where $\eta < -$RMS | closed form | `ocean_surface.evolution.crest_sharpening` | crests compressed, troughs stretched | measured |
| FP32 cuFFT against the FP64 host reference, L 200 m, N 1024, every field | host reference | `ocean_surface.evolution.gpu_matches_host_large` | max error ≤ 1.6e-6 of the RMS of the field pair sharing one transform | measured |
| Historical Newton residual after 5 steps (before the six-step correction), 2 km at 0.25 m: sea state 4 at $c$ = 0.5 and 1; sea state 9 at $c$ = 1 | closed form (residual) | `ocean_surface.surface.inversion` | 1.1e-11 m; 1.2e-9 m; 3.0e-5 m (bound 1 mm) | measured (asserted) |
| Sea state 9, $s_{max}$ 100, $c$ = 1, seed 9, 16.8 M points, corrected six-step inversion | closed form | `ocean_surface.surface.fold_over` | folded fraction 0; max residual below the unchanged 1 mm bound for this fixed realization | measured (asserted) |
| Historical five-step inversion of the same steep sea | closed form | historical diagnostic | max residual 1.43 mm at the test seed, 0.11 mm to 79 mm over seeds 1 to 32; not a qualification sweep of the six-step solver | historical |
| Spline read against the exact modal sum | another code path (exact modal sum) | `ocean_surface.surface.interpolation_accuracy` | relative RMS error 0.17 % (elevation), 0.62 to 0.68 % (slopes), 0.35 % ($u$) and 0.39 % ($w$) | measured |
| GPU choppy surface ($c$ = 0.5) against the FP64 spline and inversion reference, all 13 fields | host reference | `ocean_surface.surface.choppy_matches_reference` | max error ≤ 1.3e-6 of scale (tolerance 3e-5) | measured (asserted) |
| Mean-level drop from choppiness, $c$ = 1 | closed form | `ocean_surface.surface.moments` | 0.02867 m against $\mu_1 = \sum\lvert k\rvert\Phi\Delta k^2$ = 0.02882 m (tolerance 0.0045) | measured (asserted) |
| Two-tile cascade against the exact sum of both tiles | another code path (exact sum) | `ocean_surface.cascade_surface.matches_exact_sum` | max error ≤ 9.9e-7 of the tiles' RMS | measured |
| Continuity across tile period boundaries | closed form | `ocean_surface.cascade_surface.seams` | jump ≤ 9.9e-7 of scale (tolerance 6e-5) | measured (asserted) |
| Repetition, sea state 4, 2 km at 0.25 m: slope correlation at the 614.4 m finest-tile period | closed form (linear prediction) | `ocean_surface.cascade_surface.repetition` | 0.381 along x and 0.373 along y at $c$ = 0 (linear predictions 0.380 and 0.373), 0.077 and 0.067 at $c$ = 1 | measured |
| Model `sample()` against the exact modal sum, $c$ = 0 and 1 | another code path (exact modal sum) | `ocean_surface.model.exact_sum`, `ocean_surface.model.exact_sum_choppy` | RMS elevation error 0.17 % and 0.17 % of the elevation RMS (bound 1 %) | measured (asserted) |
| Rank-64 expansion against the exact FP64 pair sum | host reference | `ocean_surface.low_rank.oracle` | truncation RMS 0.11 to 0.15 % of RMS $\eta_c$ | measured |
| Error at rank 4 and 8 against the predicted truncation (sea state 5) | closed form (predicted truncation) | `ocean_surface.low_rank.truncation` | 0.497 mm against 0.520 mm; 0.234 mm against 0.255 mm | measured |
| 16-seed ensemble skewness, sea state 5 | closed form (exact second order) | `ocean_surface.low_rank.skewness` | 0.1174 ($c$ = 0) and 0.1173 ($c$ = 1) against exact second order 0.1165 | measured |
| Same, sampled band-limited at about $3k_p$ | closed form (exact second order) | `ocean_surface.sampling.band_limit_skewness` | 0.1174 and 0.1173 against 0.1165 | measured |
| Ensemble period mean of the elevation less its predicted second-order terms, $c$ = 0.5 and 1 | closed form | `ocean_surface.low_rank.mean_level` | 1.1e-6 m and 3.4e-6 m (tolerances 7.0e-6 m and 1.7e-5 m) | measured (asserted) |
| Band-limited mean level, $c$ = 0 | closed form | `ocean_surface.sampling.band_limit_mean_level` | −4.7e-7 m (standard error 6.0e-7 m) | measured |
| Cost: sea state 4, $c$ = 1, one instant, a 2048² window with all 12 surface fields, for 2 km at 0.25 m, 10 km at 0.5 m and 20 km at 1 m | none (timing) | `ocean_surface.cascade_surface.performance` | 12.5 to 12.8 ms, about 1.1 GiB of device memory after create and about 1.4 GiB held after evaluating; create takes 1.8 to 1.9 s (timings depend on the GPU and its load) | measured |

## Sea clutter

Owner: [sea clutter](../explanation/simulation/physics/sea-clutter.md#validated-range-and-results).
Values are measured; numbers in parentheses marked "tolerance" or "bound" are
asserted. Mechanism rows use C band 5.405 GHz, 35°, 2 m patches and a sea
state 3 modal sea unless stated.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Total mean-square slope at 5 / 10 / 15 m/s | published model (KHCC, Fig. 2) | `sea_clutter.sigma0_reference.khcc_published_report` | 0.0279 / 0.0599 / 0.0913 against 0.0285 / 0.0599 / 0.0886 (Fig. 2, ± 0.003) | measured |
| VV $\sigma^0$ at 45°, 5 / 10 / 15 m/s | published model (KHCC, Fig. 12) | `sea_clutter.sigma0_reference.khcc_published_report` | −21.4 / −16.9 / −14.5 dB against −22.5 / −16.6 / −13.4 dB | measured |
| HH $\sigma^0$ at 45°, 5 / 10 / 15 m/s | published model (KHCC, Fig. 12) | `sea_clutter.sigma0_reference.khcc_published_report` | −28.5 / −22.8 / −19.4 dB against −28.2 / −21.7 / −18.2 dB | measured |
| Pure Bragg VV/HH at 20 / 30 / 40 / 50° | published model (KHCC, Fig. 14) | `sea_clutter.sigma0_reference.khcc_published_report` | 1.83 / 3.94 / 6.70 / 10.12 against 1.87 / 3.96 / 6.61 / 10.18 | measured |
| Specular term on the wind axes | published model (KHCC eq. (8)) | `sea_clutter.sigma0_reference.specular_term` | equal to rounding | measured |
| Local-frame Bragg sections against eq. (7) plus the derived higher-order term, along and across the wind | published model (KHCC eq. (7)) | `sea_clutter.sigma0_reference.local_frame` | at most 0.22 % of the tilt effect at slope variance $10^{-4}$ and 0.88 % at $4\times10^{-4}$ (tolerance 10 %) | measured (asserted) |
| Calibrated mean inside each validity box | published model (CMOD5.N, CMOD5.N/PR, XMOD2, Mouche ratio) | `sea_clutter.sigma0_reference.empirical_mean` | ≤ 4.4e-16 relative; calibrated C-band VV/HH equals the Mouche ratio to the same precision | measured |
| Mean non-polarized share of seven Hansen et al. (2016) C-band cases | published model (measured polarization ratio) | `sea_clutter.sigma0_reference.clean_polarization` | 0.378 of VV against 0.338 (bound 0.132); 0.578 of HH against 0.581 | measured (asserted) |
| Breaking level $K$ (C band, carried to X) and resulting $q$ | host reference | `sea_clutter.sigma0_reference.breaking_level`, `sea_clutter.sigma0_tables.match_reference` | $K$ 18.35 at ≤ 4 m/s, 10.89 at 5 m/s, 3.68 at 8 m/s, 1.92 at 12 m/s, 0.768 at ≥ 16 m/s; $q$: C 0.014 / 0.021 / 0.036 at 5 / 8 / 12 m/s; X 0.030 / 0.055 / 0.055 at 5 / 10 / 15 m/s, 0.109 at 20 m/s; C 0.028 / 0.029 at 10 / 15 m/s (reference values of `sea_clutter.sigma0_tables.match_reference`) | measured |
| Fallback nodes out of the 1080 reference nodes per case | host reference | `sea_clutter.sigma0_reference.calibration_fallback_report` | C 278 at 5 m/s, 224 at 10 m/s, 948 at 1.5 m/s; X 208 at 5 m/s, 0 at ≥ 15 m/s | measured |
| X VV against XMOD2 at every node of its box; Bragg HH/VV ratio at decomposed nodes | published model (XMOD2) | `sea_clutter.clean_sea_x.carried_split` | ≤ 5.6e-16 relative; ≤ 1.8e-14 in its logarithm | measured |
| $K_X = K_C(U_C)$ with $U_C$ = $U_{10}$ clamped to 4 to 16 m/s | closed form | `sea_clutter.clean_sea_x.carried_level` | exactly | measured |
| Predicted X HH − VV against two TerraSAR-X clean-sea readings | published model (measurements) | `sea_clutter.clean_sea_x.tsx_polarization` | −2.31 dB against −2.00 dB and −0.29 dB against −1.50 dB; two-case mean −1.30 dB against −1.75 dB (tolerance 1.09 dB) | measured (asserted) |
| The 2014-08-31 TerraSAR-X reading alone (host reference) | published model (measurement) | `sea_clutter.sigma0_reference.clean_polarization` | −2.31 dB against −2.00 dB (tolerance 1.41 dB) | measured (asserted) |
| Table resolution at X at the 0.1° and 3° offsets | host reference | `sea_clutter.clean_sea_x.x_resolution` | calibrated VV and predicted HH within 0.0025 relative (bound 0.0035, 0.015 dB) | measured (asserted) |
| GPU tables against the FP64 reference, C 1.5 to 15 m/s and X 5 to 22 m/s, spacings 0.5 to 4 m | host reference | `sea_clutter.sigma0_tables.match_reference` | worst calibrated $\sigma^0$ error 1.05e-3 relative (C VV, 1.5 m/s; 4.6e-4 at X); calibrated mean against CMOD5.N, XMOD2 and VV/PR at most 3.2e-4 (bound 3.5e-3, 0.015 dB); $q$ within 2.6e-5 relative; relaxation rate, forcing and modulation transfer function errors at most 2.9 % of their bounds | measured (asserted) |
| Mean patch power over 4 seeds, modulation off, against the calibrated mean $T$ | host reference (calibrated mean) | `sea_clutter.mechanism.mean_power` | HH 0.994, VV 0.996 upwind; HH 0.993, VV 0.996 crosswind (nested-mean prediction 1.001) | measured |
| Component shares of $T$, upwind VV | host reference | `sea_clutter.mechanism.mean_power` | Bragg toward 0.575, away 0.013, specular ≈ 0, breaking 0.408 (predicted 0.575, 0.013, 0.413) | measured |
| Nested resolved-tilt mean against $T$ (host) | host reference | `sea_clutter.mechanism_reference.nested_mean` | within 0.08 to 0.42 % (C SS3, X SS4; tolerance 4.7 %) | measured (asserted) |
| Calm sea: per-component mean powers against the tables; breaking fraction | host reference (tables) | `sea_clutter.mechanism.calm_sea_power` | relative errors ≤ 0.30 % for Bragg and specular and 1.02 % for breaking (speckle on), ≤ 0.0014 % and 1.79 % (speckle off); $q$ 0.03007 against 0.02954 | measured |
| Co-polarized coherence (calm sea) | closed form | `sea_clutter.mechanism.calm_sea_power` | 0.968, phase ≤ 1e-7 rad | measured |
| Speckle autocorrelation against $e^{-\Delta t/\tau_c}$ ($\tau_c$ 25.5 ms); Bragg line phase | closed form | `sea_clutter.mechanism.speckle_decorrelation` | within 0.29 of the allowed error; within 0.14 | measured |
| One-wave sea: particle position and velocity, carrier Doppler from the phase history | closed form | `sea_clutter.mechanism.single_wave_kinematics` | within tolerance; velocity transfer residual ≤ 2.8e-4 m/s | measured |
| One-wave sea: tilt modulation transfer (VV toward, downwind) | closed form (linear theory) | `sea_clutter.mechanism.single_wave_tilt` | 9.10i against linear theory 9.25i | measured |
| One-wave sea: relaxation state against the exact recursion | closed form | `sea_clutter.mechanism.single_wave_hydrodynamic` | ≤ 3.7e-4 of the 2 % bound | measured (asserted) |
| Breakers: none on back faces; set fixed within a 1 s slot; overflow count exact | closed form | `sea_clutter.mechanism.breaker_slots` | 0, 0, 968 = 968 | measured |
| Doppler RMS width of the footprint against the reference Doppler model | host reference | `sea_clutter.mechanism.doppler_spectrum` | 28.76 against 28.47 Hz upwind, 28.93 against 28.79 Hz crosswind (tolerance 10 %); L1 0.031 and 0.014 (≤ 0.092) | measured (asserted) |
| Cell coherence time against the reference Doppler model | host reference | `sea_clutter.mechanism.doppler_spectrum` | 52.8 against 53.2 ms upwind, 24.9 against 25.0 ms crosswind | measured |
| Time-decimated sampling (50 ms) against exact sampling, X sea states 3 and 5 | another code path (exact sampling) | `sea_clutter.mechanism.sea_time_step` | line-of-sight error 59 µm (bound $\lambda/100$ = 311 µm); block power within 2.6e-6; carrier phase ≤ 0.017 rad | measured (asserted) |
| Doppler centroid of the reference Doppler model against CDOP (Mouche et al. 2012, Fig. 1), C band 5.405 GHz VV, sea state 3, $U_{10}$ 7 m/s | published model (CDOP) | `sea_clutter.mechanism_reference.doppler_model` | reference model against CDOP, m/s: 20° upwind 0.384 against 0.745; 20° downwind 0.042 against −0.567; 40° upwind 0.307 against 0.587; 40° downwind −0.147 against −0.334 | measured (report only; not checked) |
| RMS footprint width of the semi-analytic Doppler model the mechanism was designed from | another code path | `sea_clutter.mechanism.doppler_spectrum` | 18.4 Hz, against the mechanism's 28.76 Hz upwind and 28.93 Hz crosswind | measured (report only; not checked) |

The wake-modified clutter (`sea_clutter.wake_film.*`, `sea_clutter.wake_film.mechanism.*`,
`sea_clutter.ambient_slope.mechanism.*`) and the pipelines `physics.pipeline.sea_clutter`,
`wake.one_sea.sea_clutter` and `wake.kelvin_consumers.sea_clutter` are listed
on the owner page with no quoted result.

## Wake

Owner: [ship wakes](../explanation/simulation/physics/wake.md#validated-range-and-results). Every value is
measured; bounds in parentheses are asserted. Kelvin rows use a Wigley hull
L = 100 m, B = 10 m, T = 6.25 m and amplitude scale 1 unless stated.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Transverse wavelength against 2πU²/g at U = 9.39 m/s | closed form | `wake.kelvin.geometry` | 56.540 m against 56.549 m (relative error 1.5 × 10⁻⁴) | measured |
| Envelope-maximum angle at r = 10 L, GPU against FP64 far field | host reference | `wake.kelvin.geometry` | 17.1377° against 17.1369° | measured |
| Cusp half-angle fit (band 2k₀) against FP64 far field | host reference; closed form | `wake.kelvin.cusp_point` | 19.380° against 19.379° (closed form 19.471° unbanded) | measured |
| Michell wave resistance, band 4π, Fn 0.2–0.5 | host reference | `wake.kelvin.wave_resistance` | within 1.2 × 10⁻⁴ relative of the FP64 reference at each Fn | measured |
| Wave-resistance coefficient C_w against Kang (1982) | published model | `wake.kelvin.wave_resistance` | Fn 0.2: 0.000887 against 0.00087; Fn 0.3: 0.00214 against 0.0021; Fn 0.4: 0.00273 against 0.00269 | measured (report only) |
| Unsteady field against the steady Michell field, four cuts | another code path (steady field) | `wake.kelvin.steady` | relative L2 0.0015–0.0069 after 960 s of straight run (0.273 after 60 s) | measured |
| Impulsive start against the FP64 transient, two probes | host reference; closed form | `wake.kelvin.transient` | relative L2 6.6 × 10⁻⁴ and 2.8 × 10⁻³; transient frequency 0.4901 and 0.4891 rad/s against g/(4U) = 0.4903 rad/s | measured |
| Turning ship: free-wave energy 20 s to 80 s after a stop | closed form (conservation) | `wake.kelvin.turning` | conserved to 2.1 × 10⁻⁵ relative | measured |
| Two ships against the FP64 sum, all ten field columns | host reference | `wake.kelvin.superposition` | relative L2 ≤ 8.0 × 10⁻³ | measured |
| Uniform current (−0.5, 1.0) m/s against FP64 | host reference | `wake.kelvin.current` | relative L2 ≤ 0.018 | measured |
| `frozen` on a serpentine against the epoch's field moved rigidly | another code path | `wake.kelvin.frozen` | relative L2 ≤ 2.6 × 10⁻⁶ | measured |
| Transom (truncated Wigley) resistance with closure, Fn_wl 0.2–0.5 | host reference | `wake.kelvin.transom` | within 1.2 × 10⁻⁴ relative of the FP64 reference | measured |
| Band limit: f_drop at k = 4π … π/16 rad/m | host reference | `wake.kelvin.band_limit` | 0.231, 0.354, 0.486, 0.628, 0.757, 0.843, 0.919, each within 3.1 × 10⁻⁵ of the reference | measured |
| History horizon, turning truncated Wigley 8.14 m/s | closed form | `wake.kelvin.horizon_wigley` | T_K 170.25 s, T_H 340.5 s; truncated tail ≤ 0.0016 of the region energy | measured |
| Amplitude scale: fields at scale 1/2 and 1/4 | closed form (linearity) | `wake.calibration.linearity` | exactly 1/2 and 1/4 of scale 1; the default equals an explicit 0.407 | measured |
| Block coefficient of meshes | closed form | `wake.calibration.block_coefficient` | box 1, prisms 0.8 and 0.7 exactly; 512 × 64 Wigley mesh 0.44442 against 4/9 | measured |
| The tug's mesh | frozen values of the mesh | `wake.calibration.real_hulls`, `wake.kelvin.real_hulls` | C_B 0.62 (bound 0.60 to 0.64), no transom (A_T/A_M < 0.05), rms slope 0.305 and bluff share 0.777 (0.005 relative); warned Fn < 0.2 at 3 m/s only | asserted |
| Dark-wake FWHM against the width law, x = L to 50 L | closed form | `wake.film.width_law` | relative error ≤ 0.0042; against 2.5B(x/L)^{1/5}, \|ln ratio\| ≤ 0.128 | measured |
| Point source and slender wakes against the exact age integral | closed form | `wake.film.point_source`, `wake.film.slender` | error metric ≤ 0.0039 (bound 0.01) | measured (asserted) |
| Film and bubble totals over a box (serpentine with current, a stopped ship) | closed form | `wake.film.conservation` | within 1.6 × 10⁻⁵ relative of the analytic content | measured |
| Curved track (radius 151 m) against the emission-time integral | closed form | `wake.film.curved_track` | metric 0.0023 | measured |
| Stern foam: cross-track FWHM; coverage one capped lifetime aft at 1 m/s | closed form | `wake.film.foam` | 18.599 m against B = 18.6 m; 0.36788 against e⁻¹ | measured |
| Ship combination rules (film, void fraction cap, foam) | closed form | `wake.film.combine` | errors ≤ 5.5 × 10⁻⁸ | measured |
| Fade age T_D, a 147.2 m × 18.6 m vessel at 8 m/s (particulars only, no mesh) | closed form | `wake.film.fade_horizon` | 4515 s at U10 3 m/s, 2242 s at 7 m/s, 1421 s at 15 m/s | measured |
| Fade age T_D, an 81.2 m × 15.68 m vessel at 4 m/s and a 350 m × 48.2 m vessel at 8 m/s, at U10 7 m/s (particulars only) | closed form | `wake.film.fade_horizon` | 2277 s and 2558 s | measured |
| Bubble window | closed form | `wake.film.kelvin_horizon`, `wake.film.light_wind` | τ_b ln 10⁶ = 2072.3 s | measured |
| Equation of state, damping ratio (limits and peak), Maxwell Garnett and reflectivity forms, damped spectrum at E = 0, host and device builds | host reference | `wake.shared_physics.reference.*`, `wake.shared_physics.core.*` | pass | pass |
| With every component off the wake is byte-identical to its base sea | another code path | `wake.model.pass_through_plain`, `pass_through_band_limited`, `pass_through_multi_time` | byte-identical | pass |

The Kelvin amplitude scale α = 0.407 is a fit on three benchmark hulls, not a
validation; see the gaps below.

## Ship motion and ship-sea

Owner: [ship motion and ships on the sea](../explanation/simulation/physics/ship-motion-and-ship-sea.md#validated-range-and-results).
The pass criteria are asserted bounds read from the test sources; the tests
print no measured error except the Monte Carlo summary. "Budget" is a per-time
tolerance the test derives from the case, with no single number.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Track and oscillation laws: stationary, constant velocity, turn, turn limit, serpentine; oscillation identity, roll and pitch signs, heave, combined; slerp angular velocity of pose tables | closed form | `kinematics.*` | closed forms | asserted |
| Rigid carriers: every carrier moves with v + ω × r; point targets ride their body; a rolling mesh matches equivalent moving points | closed form; another code path | `physics.pipeline.ship_motion` | closed forms | asserted |
| Rolling mast in SAR: a point and a trihedral on a rolling hull shift in azimuth and smear at the roll extreme | closed form | `physics.pipeline.ship_motion` | closed forms | asserted |
| Wave follower against a stored host reference (Wigley hull and the container feeder, sea states 3 and 5, head and beam seas, the moored feeder in swell) | host reference | `ship_sea.seakeeping.parity` | budget | asserted |
| Regular wave: steady response at the encounter frequency at five relative headings with forward speed, moored and under way | closed form | `ship_sea.seakeeping.regular` | budget | asserted |
| Coarse table, `step_s` 0.2 s | closed form | `ship_sea.seakeeping.interpolation` | budget including the interpolation bound h²/8 | asserted |
| RAO method: six DOFs, the speed axis and both time conventions at table nodes | closed form | `ship_sea.seakeeping.rao` | budget; the RAO sum within 10⁻⁶ of the absolute modal sum, plus storage rounding | asserted |
| Wigley model, Fn 0.3, head seas; measured RAOs against the Gerritsma experiment | closed form; published model (report only, no pass criterion) | `ship_sea.seakeeping.wigley` | budget | asserted |
| Flat sea: no components give the base pose | closed form | `ship_sea.seakeeping.flat` | position 10⁻⁹ m, attitude 10⁻¹² rad, angular velocity exactly 0 | asserted |
| Ship–ship shadowing | another code path (separate runs) | `ship_sea.scene_sbr.shadow` | raw IQ within 10⁻⁵ of the reference run's peak | asserted |
| Hull–sea on a calm sea: wall, stepped hull and vertical-fold corner, H and V, at 30° and 10° grazing | closed form (image theory with Meissner–Wentz Fresnel) | `ship_sea.sea.calm` | field 10⁻² relative; carrier range 10⁻⁴ m | asserted |
| Sea water permittivity | published model (Meissner–Wentz) | `ship_sea.sea.seawater` | 10⁻¹² relative | asserted |
| Sub-patch roughness: rough over calm per carrier | closed form (Miller–Brown, Ament) | `ship_sea.sea.roughness` | grazing spread of the sea points + 2 × 10⁻⁶; σ_h 10⁻¹² relative | asserted |
| Resolved-sea ensemble: mean over 32 seeds × 32 times of the wall–sea dihedral's coherent field | closed form (Ament factor) | `ship_sea.sea.montecarlo` | 4 standard errors + 0.01 | asserted |
| Ownership: a box under a steep wave gives no lit carrier; the sea adds no PO columns | closed form | `ship_sea.sea.ownership` | exact | asserted |
| Refusals: an open hull with a sea, specular points beyond `max_extent_m`, two different seas | refusal | `ship_sea.sea.refusals` | refusal | pass |
| Path Doppler of two independently moving meshes and of an oscillating dihedral | closed form (exact path-length rate) | `ship_sea.scene_sbr.doppler` | 2 × 10⁻³ m/s | asserted |
| Rotation center: a mesh whose `body.rotation_center_m` differs from the center of gravity is refused | refusal | `ship_sea.seakeeping.rotation_center` | refusal | pass |
| Clutter masking and shadowing: patches inside and behind hulls are zero; clear patches bitwise unchanged; masks follow a moving hull | closed form; another code path | `ship_sea.clutter.masking`, `ship_sea.clutter.shadowing`, `ship_sea.clutter.moving` | exact | asserted |
| One sea with a wake: seakeeping refuses a wake as its sea | refusal | `wake.seakeeping.refuses_wake` | refusal | pass |
| Monte Carlo coherent factor ρ, x = 0.5, X, HH | closed form (Ament; Miller–Brown) | `ship_sea.sea.montecarlo` | measured 0.595; Ament 0.607; Miller–Brown 0.645; tolerance 0.068 | measured (asserted) |
| Monte Carlo ρ, x = 1.0, C, VV | closed form | `ship_sea.sea.montecarlo` | measured 0.136; Ament 0.135; Miller–Brown 0.309; tolerance 0.098 | measured (asserted) |

## Terrain

Owner: [terrain](../explanation/simulation/physics/terrain.md#validated-range-and-results). Values are
measured; tolerances in parentheses are asserted.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Bare-soil X-band class means with the calibration correction (HH 20° to 60°, VV 20° to 50°) | published model (handbook values) | `terrain.physics_reference.class_means_reference` | within 0.10 dB (tolerance 1.75 to 1.9 dB); grass X HH, which has no correction, within 1.54 dB (largest at 20°; tolerance 2.0 dB) | measured (asserted) |
| GPU class means against the FP64 host means | host reference | `terrain.physics.class_means` | within 0.0014 dB (tolerance about 0.006 dB) | measured (asserted) |
| Closed broadleaf canopy against the handbook "trees" curve at X band; at C band against the Amazon reference | published model | `terrain.physics_reference.closed_canopy_reference` | HH within 0.59 dB, VV within 1.21 dB (both largest at 20°); C band within 0.03 dB | measured |
| Canopy terms | host reference | `terrain.physics_reference.canopy_terms_reference` | $\gamma_{ref}$ at X −10.017 dB (HH) and −10.292 dB (VV); $\sigma_v$ broadleaf and conifer 0.03931 m²/m³ (X HH), 0.03690 m²/m³ (X VV), 0.07547 m²/m³ (C); shrub and hedgerow 0.05906, 0.06228 and 0.02946 m²/m³, with $\kappa$ = 0.898 dB/m | measured |
| Stogryn's static permittivity of water at 20 °C; Dobson soil at X band | published model (Malmberg and Maryott) | `terrain.physics_reference.dielectric` | 80.089 against 80.103 (tolerance 0.03); Dobson soil $\varepsilon$ = 5.49 − j0.72 at $m_v$ = 0.09 and 15.52 − j4.93 at $m_v$ = 0.31 (the test prints the loss terms $\varepsilon''$ = 0.72 and 4.93 as positive numbers) | measured (asserted) |
| The test's own copy of XMOD2 against nine points read from the model's published figure | published model | `terrain.physics_reference.water_reference` | within 0.07 dB (tolerance 0.15 dB) | measured (asserted) |
| Mean $\lvert S\rvert^2/(\sigma^0 A)$ (flat, bare soil, X HH); speckle second moment; HH–VV phase | closed form | `terrain.mechanism.ground_power` | 0.9955 to 1.0110 over the classes (tolerance 0.028); $E[X^2]/E[X]^2$ = 1.9996 against 2 (tolerance 0.0156); $\lvert\arg(S_{hh}S_{vv}^*)\rvert \le$ 1.4e-7 rad (tolerance 1e-5 rad) | measured (asserted) |
| Trunk power against $4kah_b^2\sin\theta\,\Gamma_p$ at X and C band, 30° and 50° | closed form | `terrain.mechanism.trunk_ground` | within 1.0e-6 relative (tolerance 0.01002) | measured (asserted) |
| Far edge of a crown's shadow | closed form ($h\tan\theta + R$) | `terrain.mechanism.tree_shadow` | cylinder 19.625 m against 19.825 m (tolerance 0.48 m); spheroid 17.625 m against 17.640 m (tolerance 1 m) | measured (asserted) |
| Transmissivity through a crown | closed form (Beer–Lambert) | `terrain.mechanism.canopy_transmissivity` | within the march discretization bound | asserted |
| Carriers behind a ridge | closed form | `terrain.mechanism.ridge_shadow` | of 8064 carriers clearly behind a ridge, none has power; of 19,456 clearly visible carriers, none changed | measured |
| Box shadow length (10 × 10 × 12 m box) | closed form | `terrain.objects.shadow_length` | 14 m against 14.42 m (tolerance 1.25 m); carriers outside the shadow bitwise equal to the run without the box | measured (asserted) |
| Closed broadleaf canopy at X band, 25° | published model (handbook "trees" curve) | `terrain.mechanism.closed_canopy` | −9.90 dB (HH) against −9.99 dB (tolerance 2.8 dB) | measured (asserted) |
| Crop autocorrelation at 4 m/s and 9.65 GHz ($\beta$ = 6.98323 s/m, $r$ = 1.05581) | published model (Billingsley) | `terrain.mechanism.vegetation_doppler` | over lags 1 to 64 within 0.34 of the allowed 5 standard errors + 0.002; mean power with motion over without 1.0001 | measured (asserted) |
| `motion_reference_epoch_gps_ns`: absent and set to the collection epoch give the same carriers; a reference D = 0.25 s later with every row D later gives the default run's carriers; the rows D later without it give other vegetated carriers (a static transmitter) | another code path (the default clock) | `terrain.mechanism.motion_reference` | 0 of 14,336 carriers differ in either equality; 10,240 of 10,240 vegetated carriers differ in the control (required at least 90 %) | measured (asserted) |
| Billingsley $\beta$ and $r$ | published model (Billingsley) | `terrain.mechanism_reference.billingsley` | $\beta$ = 23.009368, 6.744882 and 4.351405 s/m at 1, 10 and 60 mph; $r$ = 0.9415329 at 10 mph, 9.2 GHz | measured |
| Rolling elevation (16 seeds, 2000 × 2000 cells at 1 m) | closed form (style targets) | `terrain.elevation.rolling` | elevation range exactly 45 m; mean rms slope 0.0768 against 0.0770; mean relief per km 35.37 m against 34.91 m (tolerance 2.04 m) | measured (asserted) |
| Land-cover class fractions (seed 201); soil layers | closed form (targets, prior) | `terrain.generator.land_cover` | class fractions within 0.0010 of their targets; soil layers inside the prior on every soil cell | measured |
| SAR scenarios refuse `curf.land_clutter.clutter` | refusal | `terrain.scenario.sar` | pass | pass |

## Land clutter

Owner: [land clutter](../explanation/simulation/physics/land-clutter.md#validated-range-and-results).
Values are measured; limits in parentheses are asserted. The
`physics.pipeline.land_clutter` row gives asserted tolerances only.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Host $\sigma^0$ over every preset and band | host reference (FP64) | `land_clutter.preset_curves` | largest relative error 4.1e-15 (limit 1e-12) | measured (asserted) |
| Worked example (`agricultural_low_relief` at X band) | published model (worked values) | `land_clutter.worked_example` | $\gamma$ against −15.181061 dB, error 1.4e-7 dB; $\sigma^0(5°)$ against −25.778101 dB, error 2.2e-7 dB (limit 1e-6 dB each) | measured (asserted) |
| Band selection | published model (band edges) | `land_clutter.band_selection` | 30 MHz and 299.999999 MHz select VHF; 300 MHz UHF; 1 GHz L; 2 GHz and 4 GHz S; 5.6568 GHz S; 5.6569 GHz X; 8 GHz and 12 GHz X | measured |
| Device $\sigma^0$ over 42 tables at 10,001 grazing angles | host reference (FP64) | `land_clutter.device_reflectivity` | largest relative error 4.1e-15 (limit 1e-13) | measured (asserted) |
| $\beta$(10 mph) and $r$(10 mph, 1.23 GHz) | published model (Billingsley formulas) | `land_clutter.internal_motion_formulas` | $\beta$ against 6.744882 s/m, error 1.2e-7; $r$ against 10.745672, error 3.9e-7 (limit 5e-7 each) | measured (asserted) |
| Typical $\beta$ of each wind class (12, 8, 5.7 and 4.3 s/m) inside the eq. (27) range; $r$(10 mph, 0.17 GHz) | published model (Billingsley, Table 2) | `land_clutter.internal_motion_published` | at most 5.3 % margin (limit 6 %); against 118, relative error 1.6e-3 (limit 5e-3) | measured (asserted) |
| Autocorrelation at 10 mph and 9.2 GHz ($r$ = 0.941533), lags 1 to 200; second case at 5 mph and 1.23 GHz ($r$ = 31.465170) | closed form ($R(\tau)$) | `land_clutter.motion_autocorrelation` | within 5 standard errors plus 1e-4 (largest deviation 4.0e-3 at lag 32, limit 1.1e-2); second case passed | measured (asserted) |
| Periodogram against the windowed Laplace spectrum; rows without wind | closed form | `land_clutter.motion_spectrum`, `land_clutter.motion_off` | passed; rows bitwise constant without wind | pass |
| $\lvert a_T\rvert^2/\lvert a_0\rvert^2$ against $\sigma^0_T/\sin\psi$, 65,536 patches at 300 m, every preset and band, $\gamma$ = −12 dB and a table | closed form | `land_clutter.sigma0_per_terrain` | largest relative error 2.3e-7 (limit 2e-6) | measured (asserted) |
| Mean $\lvert a\rvert^2/(\sigma^0 A)$ over 2²² Rayleigh patches | closed form | `land_clutter.mean_power` | 1.000174 (limit $\lvert q - 1\rvert \le$ 2.4e-3) | measured (asserted) |
| Kolmogorov–Smirnov distance of power and phase, 1,048,576 patches per case: Rayleigh, K ($\nu$ = 0.5, 1, 4), Weibull ($k$ = 0.8, 2, 3.5), log-normal ($\sigma$ = 0.5, 2) | closed form (distributions) | `land_clutter.distribution_fit` | below 2.2e-3; largest power distance 1.4e-3 (log-normal 0.5) | measured (asserted) |
| Patch counts of eight shapes | another code path (brute-force lattice count) | `land_clutter.grid_counts` | exact | pass |
| Culling, block distance bounds, row grouping | another code path | `land_clutter.receive_span`, `land_clutter.block_bounds`, `land_clutter.determinism` | culling never removes an echo that is heard; bounds hold; results do not depend on row grouping | pass |
| Surveillance PD at 9.5 GHz, platform 20 m high, K clutter ($\nu$ = 1), $\gamma$ = −20 dB, wind 10 m/s: received clutter power over 779 lit samples × 128 pulses against the radar-equation integral over 27,892 patches | closed form (radar equation) | `physics.pipeline.ground_clutter_examples` | 0.9776 (−0.098 dB; limit ±0.5 dB) | measured (asserted) |
| Same scenario: two-pulse and three-pulse MTI attenuation | published model (Billingsley spectrum) | `physics.pipeline.ground_clutter_examples` | 14.559 dB against 14.725 dB; 20.947 dB against 20.933 dB (limit 0.5 dB) | measured (asserted) |
| Airborne look-down PD at 9.5 GHz, 3000 m, 150 m/s, Weibull: clutter ridge slope, mainlobe peak, clutter beyond the ridge edge | closed form ($2v/\lambda$) | `physics.pipeline.ground_clutter_examples` | 9612.8 Hz against 9506.6 Hz (ratio 1.0112, limit 3 %); mainlobe peak at 0 Hz; 39.2 dB below the sidelobe clutter (limit 25 dB) | measured (asserted) |
| Points plus clutter equal the separate runs; pulse 0 clutter power; 8-window block against two 4-window blocks; culling under PD look-back with a moving platform; receive history by recurrence against the direct sum, in chunks sized by every scratch buffer; a window longer than the recurrence grid keeps the direct sum; composition refusals | closed form; another code path | `physics.pipeline.land_clutter` (24 test cases) | sum of separate runs; within 5 standard deviations of the radar-equation expectation (the test prints no ratio); bitwise equal; nothing heard is removed; equal; refused | asserted |

## Complex-scene scattering

Owner: [complex-scene scattering](../explanation/simulation/physics/complex-scene-scattering.md#validated-range-and-results).
Values are measured; tolerances in parentheses are asserted. Multi-bounce rows
use 10 GHz, dihedral plates $a$ = 0.36 m, $b$ = 0.30 m, and a trihedral of edge $a$ = 0.30 m.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| PEC plate at 3, 8, 10 and 16 GHz | closed form ($4\pi A^2/\lambda^2$) | `complex_scene.po.plate_normal_incidence` | within 7e-15 dB of 0 dB, $\arg S$ within 9.2e-9 rad of 0 (tolerances 0.01 dB and 1e-6 rad) | measured (asserted) |
| Plate pattern at 8, 10 and 12 GHz; first null at 10 GHz | closed form ($\operatorname{sinc}^2$) | `complex_scene.po.plate_pattern_angle` | within 2.5e-10 dB above −20 dB of the peak (tolerance 0.1 dB); first null at 1.7189° against 1.7179° (tolerance 0.5°) | measured (asserted) |
| PEC sphere at $ka$ = 20.96, refinement 6 (81,920 triangles) | closed form (smooth-sphere PO) | `complex_scene.po.sphere_convergence` | $\sigma/(\pi a^2)$ = 0.18189 dB against 0.18565 dB (tolerance 0.5 dB against $\pi a^2$) | measured (asserted) |
| Closed-form amplitude of 66 PEC triangles: random looks, broadside, near broadside, across an edge | the PO integral by composite Gauss-Legendre quadrature | `complex_scene.po.triangle_quadrature` | largest difference 1.6e-13 of the specular amplitude (tolerance 1e-11) | measured (asserted) |
| Brewster angle and Fresnel factors for $\varepsilon$ = 4 | closed form | `complex_scene.po.fresnel_brewster` | VV null at 63.45° against $\arctan 2$ = 63.435° (tolerance 0.1°); HH and VV within 2.3e-16 (tolerance 1e-9) | measured (asserted) |
| Icosphere area deficit | closed form | `complex_scene.mesh.sphere_area_convergence` | 0.238 at refinement 0 to 7.5e-5 at refinement 6 | measured |
| Order-2 return of a PEC right dihedral | closed form ($8\pi(ab)^2/\lambda^2$ = 25.13 dBsm) | `complex_scene.sbr.dihedral_bisector` | −0.00018 dB (tolerance 0.5 dB) | measured (asserted) |
| Dihedral rotated up to ±20° about the fold | closed form ($16\pi(ab)^2\sin^2(45° - \lvert\alpha\rvert)/\lambda^2$) | `complex_scene.sbr.dihedral_rotation` | within 0.00026 dB (tolerance 0.5 dB) | measured (asserted) |
| Dihedral HH/VV ratio and signs | closed form | `complex_scene.sbr.dihedral_hh_vv_sign` | $\lvert S_{hh}/S_{vv}\rvert$ within 0.0002 dB of 0 dB (tolerance 0.05 dB); $\arg(S_{hh}/S_{vv})$ within 3e-9 rad of π (tolerance 0.01 rad); $\arg S_{vv}$ within 0.0007 rad of 0 (tolerance 0.05 rad) | measured (asserted) |
| Order-3 return of a square trihedral | closed form ($12\pi a^4/\lambda^2$ = 25.31 dBsm) | `complex_scene.sbr.trihedral_boresight` | −0.00024 dB (tolerance 0.5 dB), $\arg S$ within 0.0006 rad of π (tolerance 0.05 rad) | measured (asserted) |
| One plate half covered | closed form ($\sigma_0/4$, $\sigma_0/16$) | `complex_scene.sbr.partial_occlusion` | order-2 return within 0.0006 dB of $\sigma_0/4$; each blocked-leg group within 0.0007 dB of $\sigma_0/16$ (tolerance 0.05 dB) | measured (asserted) |
| Dielectric corner phase | closed form (vector Fresnel) | `complex_scene.sbr.corner_fresnel_phase` | within 3.2e-6 rad (tolerance 1e-3 rad) | measured (asserted) |
| Dielectric exit face at normal incidence, $\varepsilon$ = 4, 1.21 and 4 − 1j | closed form ($(\sqrt{\varepsilon} - 1)/(\sqrt{\varepsilon} + 1)$ times the PEC value) | `complex_scene.sbr.dielectric_plate_exit_face` | tolerance 1e-9, HH and VV | asserted |
| Dielectric right dihedral at 0° and 10°, $\varepsilon$ = 4 and 4 − 1j | closed form (product of the two Fresnel coefficients times the PEC return) | `complex_scene.sbr.dielectric_dihedral` | tolerances 0.05 dB and 0.01 rad, HH and VV | asserted |
| 0.19 m strip over a plate, 64 pulses | host reference | `complex_scene.sbr_discovery.thin_strip_sweep` | found in all 64 pulses for every strip–plate pair; largest pulse-to-pulse step 0.039 of the peak (tolerance 0.1); GPU amplitudes within 2.0e-13 relative of the host reference (tolerance 1e-9) | measured (asserted) |
| Dihedral, trihedral, dielectric dihedral and thin-strip paths, GPU against host | host reference | `complex_scene.sbr_discovery.reference_agreement` | within 9.5e-12 relative (tolerance 1e-9) | measured (asserted) |
| $\int f_s\,d\Omega$ = 1 for every pattern and angle | closed form | `complex_scene.diffuse.pattern_normalization` | within 1.2e-15 (tolerance 1e-9) | measured (asserted) |
| Specular plus diffuse power equals $\lvert\Gamma\rvert^2$ for every pattern | closed form | `complex_scene.diffuse.energy_split` | within 1.2e-16 (tolerance 1e-9) | measured (asserted) |
| Point targets through `curf.complex_scene.points`; plate and sphere SAR and PD peaks; FD against TD; dihedral and trihedral peaks; point reflectors in a mixed mesh scene; diffuse $\sigma^0$, speckle and shadow; example configs match their generators | another code path; closed form (radar equation) | `physics.pipeline.complex_scene` | within 1e-6 relative of the point-target path; within 0.2 dB of the radar equation; FD against TD within 0.1 dB; within 0.5 dB with single-bounce PO at least 20 dB lower; within 0.2 dB; diffuse $\sigma^0$ within 0.3 dB, speckle coefficient of variation within 0.05 of 1, shadowed half at most −40 dB of the lit half | asserted |

## Runtime, contracts and scenarios

Owners: [architecture](../explanation/simulation/architecture.md), [contracts](../reference/simulation/contracts.md),
[pipeline from code](../how-to/simulation/pipeline-from-code.md), the plug-in pages
named in each row.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| No stage source casts a model binding to a concrete model class | source scan | `source_rules.model_casts` | pass | pass |
| A producer that publishes a map only on odd blocks: CFAR and the detection writer through `curf-run` write files and manifest rows only for published blocks, one block at a time and with `--overlap`; the bright cell is detected on each | another code path | `absent_outputs.cfar_writer_run` ([dsp_cfar](../reference/simulation/plugins/dsp_cfar.md#tests), [signal_io](../reference/simulation/plugins/signal_io.md#tests)) | pass | pass |
| CFAR and MTI forward their input's `MapAxes` unchanged, or none | closed form | `map_axes.forward` ([dsp_cfar](../reference/simulation/plugins/dsp_cfar.md#tests), [dsp_mti](../reference/simulation/plugins/dsp_mti.md#tests)) | pass | pass |
| The FMCW example composes; a detection writer whose input lacks the range or the Doppler axis is refused at `$.stages.<name>.capacity` | refusal | `map_axes.compose` ([dsp_fmcw_fft](../reference/simulation/plugins/dsp_fmcw_fft.md#tests), [signal_io](../reference/simulation/plugins/signal_io.md#tests)) | pass | pass |
| Closed-loop dwells through one re-armed session equal fresh single-dwell runs (raw IQ, map, CFAR outputs, `frames.jsonl`); later dwells in `collection-<id>` directories; authored `reference_epoch_gps_ns` gives the epoch offset as `tnow` | another code path (fresh runs) | `session_rearm.equivalence`, `session_rearm.ids` ([dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests), [signal_io](../reference/simulation/plugins/signal_io.md#tests)) | byte for byte | pass |
| A phase code replaced at re-arm takes effect on the next dwell (with and without a Hann range taper) | another code path (fresh run) | `session_rearm.codes`, `session_rearm.codes_taper` ([dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests), [radio](../reference/simulation/radio-library.md#tests)) | matches a fresh run | pass |
| Scenario expansion of `radar.array` and `processing.beam` (PD and FMCW) | another code path | `scenario.expansion` ([dsp_beamforming](../reference/simulation/plugins/dsp_beamforming.md#tests)) | with `radar.array`, `beam` inserted between compression and range-Doppler (PD) or between the range FFT and Doppler (FMCW) with broadside `unit_noise` defaults; `processing.beam` overrides its params; no `beam` without `radar.array`; `processing.beam` without `radar.array` refused | pass |
| Scenario expansion: a relative `output.dir`, authored or overridden, resolved against the working directory and normalized, an absolute one normalized; an analytic family as antenna `type` refused at its key with the correct form; a failed override reported at `$.overrides[<i>]["<path>"]` | another code path; refusal | `scenario.expansion` ([scenario reference](../reference/simulation/scenario.md#output)) | pass | pass |
| Exclusive schema bounds: interior and smallest positive value accepted, the bound values refused with `value must be greater than the minimum` and `value must be less than the maximum`, an empty or non-real exclusive range refused, `exclusiveMinimum` and `exclusiveMaximum` in the JSON Schema | closed form | `config.validation` ([CLI reference](../reference/simulation/cli.md#--describe-type)) | pass | pass |
| Simulation schemas refuse at the key path what their constructors refuse (zero where a positive value is required, a waveform ID other than 0, bistatic geometry outside fast time, a Swerling model above 4, a negative target capacity) and accept the boundary value | refusal | `schema_bounds.simulation` ([simulation](../reference/simulation/plugins/simulation.md#tests)) | pass | pass |
| `curf-run` diagnostics: a stage without a planning contract (`curf.dsp_mti.mti` in `pd.yaml`) refused at composition by name and type; `memory_plan.halo_transmissions` refused as an unknown key; a missing plug-in path; a run with simulation stages needing no run-context file (the run context is derived from the config); model slots with `optional` and `repeated` in `--describe`; the block writer creating missing parents; a model needing planned persistent memory naming itself and `execution.memory_plan`; `--memory-plan` without `execution.memory_plan` naming the key | refusal; fixture | `curf_run.planning_contract`, `curf_run.memory_plan_unknown_key`, `curf_run.missing_plugin`, `curf_run.derived_run_context`, `curf_run.describe_slots`, `curf_run.block_writer_parents`, `curf_run.unplanned_persistent`, `curf_run.memory_plan_flag` ([CLI reference](../reference/simulation/cli.md)) | pass | pass |
| `--validate` runs every stage's `configure` on the host: a relative writer `output_dir` (with and without `--overlap`), a scatter stage without a mechanism and the example CFAR's `fa_prob=1.5` are refused by stage name and type (exit 2) and no directory is created; with no CUDA device visible a planned large-batch PD config validates | refusal; another code path | `curf_run.validate_configure`, `curf_run.validate_custom_cfar`, `curf_run.validate_no_cuda` ([CLI reference](../reference/simulation/cli.md#--validate)) | pass | pass |
| Every pipeline config and expanded scenario under `examples/` satisfies the `--json-schema` requirements of each stage and model entry; a stage that derives its capacities accepts no authored `capacity.outputs` | another code path (JSON Schema) | `curf_run.schema_conformance` ([CLI reference](../reference/simulation/cli.md#--json-schema)) | pass | pass |
| A stage registration whose `derives_capacity` disagrees with whether the stage implements `IStageCapacity` is refused naming the type; an agreeing one is accepted | refusal | `composer.capacity_declaration` ([stage author guide](../how-to/simulation/plugins/write-a-stage.md#registration)) | pass | pass |
| `Composition::stop` and `Session::stop`: refused before prepare, idempotent; the next block fails with `StatusCode::stopped`; close succeeds; each `IRunFaultObserver` is told once, with `stopped`, before finish; a run without stop tells no observer | closed form | `session.stop` ([Common library API](../reference/simulation/common-api.md)) | pass | pass |
| SIGINT on a paced `--overlap` PD run and SIGTERM on `sar-fd.yaml`: exit 130, `after interrupt: ` on stderr, writers leave `manifest.partial` with `"complete":false` and no `manifest.json` | closed form | `curf_run.interrupt` ([CLI reference](../reference/simulation/cli.md#signals)) | pass | pass |
| The memory plan's latency bound lowers the plan's maximum block size like `maximum_windows`: a 16-window bound selects 16-window blocks; a 12-window bound that a stage which cannot be repartitioned does not allow fails, and the log names the stage | closed form; refusal | `curf_run.memory_plan_latency`, `executor.model_planning` ([scenario reference](../reference/simulation/scenario.md#memory_plan)) | `"windows":16`; refused with the stage named | pass |
| Planned PD runs of 3, 8 and 32 windows per block with 2048 targets declare the synthesis carrier sort storage for the largest block | another code path | `curf_run.memory_plan_sort_storage` | runs complete | pass |
| A timeline's `nominal_rx_jones` (fast time, stepped FD, dechirped) is normalized and reported as authored; without it H, not authored; a zero or one-component reference is refused | closed form; refusal | `timeline_ids.nominal_jones` ([antennas](../explanation/simulation/physics/antenna-and-propagation.md#validated-range-and-results)) | exact | pass |
| Scenario receive reference (PD and FMCW): H for a pitched or rolled analytic antenna, none for yaw-only or isotropic, the receive polarization of a polarized antenna, `radar.nominal_rx_jones` over either; a table antenna without the key and the key with scalar antennas refused; the resulting pipelines validate | another code path; refusal | `scenario.expansion`, `scenario.compose` ([antennas](../explanation/simulation/physics/antenna-and-propagation.md#validated-range-and-results)) | pass | pass |
| Scenario `execution`: the nine pass-through options, `memory_plan` merged into the derived plan, refused keys (`memory_plan.pulses_per_block`, `maximum_windows`, `halo_transmissions`, `memory_plan` with PD history, derived pipeline keys), `rng` words as integers or hex text; `--overlap` from a scenario with `host_memory_budget` validates | another code path; refusal | `scenario.expansion`, `scenario.compose` ([scenario reference](../reference/simulation/scenario.md#execution-scenario)) | pass | pass |
| FMCW scenario with polarized H antennas against its scalar antennas | another code path | `physics.pipeline.fmcw` (`test_polarized_h_antennas_match_scalar_detections`) ([antennas](../explanation/simulation/physics/antenna-and-propagation.md#validated-range-and-results)) | same detected cells; maps within 1e-5 of the scalar peak | asserted |
| Attitude quaternion helper: a unit quaternion used as given, one with norm within 1e-3 of 1 scaled to unit norm, norm 0.99 refused, absent gives identity | closed form; refusal | `config.validation` ([conventions](../reference/simulation/conventions.md)) | scaled norm and ratios within 1e-15 | asserted |
| An out-of-tree stage replaces the shipped CFAR; nine checks of seven runs against the scene geometry (detections within one bin, false-alarm fraction, gate, override and planned runs equal the swap run, signal-to-noise band, split run) | closed form (scene geometry, radar equation); another code path | `custom_cfar.build`, `custom_cfar.runs` ([examples](../../examples/simulation/plugins/custom-cfar/README.md)) | all nine checks `pass` | pass |
| Generated PD timing with fill pulses, look-back and jitter redrawn per dwell equals fresh runs; a re-arm whose redrawn jitter changes a window's history is refused twice with nothing changed | another code path (fresh runs) | `session_rearm.generated` | equal; refused | pass |
| Every re-arm refusal exercised by the test leaves the outputs unchanged; an LFM waveform refuses chips; a writer refuses a restage after the timeline has staged it, with the outputs unchanged; a writer that cannot create its directory fails in apply and the fault is latched; a sea-clutter pipeline is refused up front; a phase-error pipeline re-arms, each dwell equal to a fresh run with the effect's IDs moved as the timeline's | refusal; another code path | `session_rearm.refusals` | pass | pass |
| A timeline with `first_transmission_id` answers every query exactly as one with the same IDs listed, before and after one re-arm | another code path | `timeline_ids.equivalence` | exact | pass |
| Knots replaced at re-arm (`DwellUpdate::motions`) for a sampled platform and sampled target bodies equal fresh runs configured with those knots; each motion refusal (unknown model, timeline, linear body, repeated model, too many knots, decreasing times, quaternion off unit norm, null array) changes no output | another code path (fresh runs); refusal | `session_rearm.motions` | byte for byte | pass |
| A timeline with `collection_id + k` and `transmission_id_offset` k max(T) equals one re-armed k times (raw IQ and detections, with noise and fluctuating targets; with fills; with jitter); an offset of 100 equals the IDs moved explicitly and re-arms by max(T) | another code path (fresh runs) | `session_rearm.id_offset`, `timeline_ids.id_offset` | byte for byte; exact | pass |
| `replace_knots` leaves the sampled model posing as one constructed from the new knots, with and without velocities and attitudes, at and between knots; every refusal with its code and message changes nothing; the default capacity is the authored count | another code path (fresh model); refusal | `kinematics.knots_replace`, `kinematics.knots_refusals` | bit for bit | pass |
| Point-scene body poses from one pose() call per body over all times equal one-time calls and the host snapshot (track, oscillation, sampled); a failing call reports the first failing time, as one-time calls do | another code path; refusal | `point_legs.scene_batching` | bit for bit | pass |
| Point-scene trajectory targets: device states equal the host snapshot at and between knots (authored and derived velocities); the trajectory kernel equals its host arithmetic | another code path | `point_legs.scene_trajectory`, `point_legs.trajectory_states_match_host` ([simulation](../reference/simulation/plugins/simulation.md#curfsimulationscenepoints)) | bit for bit | pass |
| Trajectory targets against the same knots as one `curf.simulation.platform.sampled` body per target (target at the body origin): states, and raw IQ of a PD pipeline run by `curf-run` | another code path | `point_legs.scene_trajectory`, `session_rearm.trajectories` | states: 7980 values, byte-identical; raw IQ: 32768 samples, byte-identical. Asserted byte for byte on x86-64; elsewhere the states within 1e-12 max(1, \|value\|) and the raw IQ within 1e-6 of the peak \|IQ\|. The tolerance comparison also runs on x86-64, in `point_legs.scene_trajectory_tolerance` and `session_rearm.trajectories_tolerance` | measured (asserted) |
| The states of the sampled-body comparison above under the tolerance comparison (1e-12 max(1, \|value\|)), selected on any architecture by building the test with `CURF_TEST_TOLERANCE_COMPARISON`; negative control: one route state moved by 1e-10 max(1, \|value\|) must be reported, one moved by 2.5e-13 max(1, \|value\|) accepted | another code path; negative control | `point_legs.scene_trajectory_tolerance` | 7980 values, byte-identical; the moved state reported (relative 1e-10), the state within accepted (2.5e-13); the comparison used is printed and must be the tolerance | pass |
| The raw IQ of the sampled-body comparison above under the tolerance comparison (1e-6 of the peak \|IQ\|), selected on any architecture by `check_rearm.py --tolerance-comparison`; negative control: one sample moved by 2e-6 of the peak must be reported, one moved by 0.5e-6 accepted | another code path; negative control | `session_rearm.trajectories_tolerance` | 32768 samples, byte-identical; the moved sample reported (2e-6), the sample within accepted (5e-7); the comparison used is printed and must be the tolerance | pass |
| Constant-velocity knots (authored or derived velocities) against a constant-velocity scene-frame target | closed form | `point_legs.scene_trajectory` | max difference 2.27e-13 (m or m/s), max relative 5.8e-16 (tolerance 1e-12 max(1, \|value\|)) | measured (asserted) |
| One re-arm carrying a trajectory, platform knots and chips together (dwells 1 and 2; dwell 3 keeps them) equals fresh runs configured with all three; a re-arm with exactly one of the three invalid (too few chips, decreasing trajectory times, decreasing platform knot times) is refused with that part's message and none of the three applies | another code path (fresh runs); refusal | `session_rearm.combined` | byte for byte (raw IQ and detections); outputs unchanged by the refusals | pass |
| A `knot_capacity` of 2^31 − 1 (trajectory scene, sampled body) configures without allocating for it and is refused at prepare with `work_limit`; the interpolation bound refuses knots at configuration and in `check_trajectories` with one message, and knots just inside it give finite states; `knot_capacity` equal to the knot count; a single-knot replacement; `target_capacity: 0` with a trajectory | closed form; refusal | `point_legs.scene_trajectory_limits` ([simulation](../reference/simulation/plugins/simulation.md#curfsimulationscenepoints)) | refused; finite states; pass | pass |
| Targets sharing an ID (two explicit IDs, an explicit ID equal to an omitted ID's list index, trajectory targets) are accepted with one warning naming the first repeat; distinct IDs do not warn; a scene with distinct IDs warns at its first replacement that shares one (plain and trajectory) and not after; a scenario with shared IDs and its expansion as a pipeline config each warn once under `--validate` | warning | `point_legs.scene_shared_ids`, `scenario.compose` ([simulation](../reference/simulation/plugins/simulation.md#curfsimulationscenepoints)) | one warning per configuration | pass |
| Trajectories replaced at re-arm (`DwellTargets::trajectory`), with target counts up, down, to zero and back, equal fresh runs configured with them; each trajectory refusal (too many targets or knots, decreasing or repeated times, non-finite knots, wrong array sizes, null array, plain targets for a trajectory scene, a trajectory for a plain scene) changes no output; a time outside the knots fails the block | another code path (fresh runs); refusal | `session_rearm.trajectories`, `point_legs.scene_trajectory` ([collection and re-arm](../how-to/simulation/plugins/support-rearm.md#replaceable-trajectory-targets)) | byte for byte | pass |
| Out-of-tree models (ADC, antenna, propagation, mechanism, RCS, waveforms, timeline) built against the installed SDK | fixture | `physics.pipeline.radar_effects_plugin` ([model author guide](../how-to/simulation/plugins/write-a-model.md#testing-a-model)) | builds the example out of tree | pass |
| `config::copy_params`: every kind and field order kept, the copy of a `parse_yaml_tree` root equal to that root, each refusal with its code and path, depth, node and string limits, output untouched on failure; `normalize_params` and `normalize_authored_params` agree on plain values; `yaml_use_count` moves only for the YAML entry points | another code path (`parse_yaml_tree`); refusal | `config.copy_params` ([pipeline from code](../how-to/simulation/pipeline-from-code.md)) | pass | pass |
| `ParamTree`: the kind of each constructor, conversions that must not compile, `set`, `push`, `find`, deep copies and moves, views read by `copy_params`, `validate_params` and `normalize_params`, `from_params` | closed form | `config.param_tree` ([pipeline from code](../how-to/simulation/pipeline-from-code.md)) | pass | pass |
| `Composition::configure`: a fixture pipeline from YAML text, from its parsed tree and from a `ParamTree` released before `prepare`; refusals (quantities, range, unknown keys, nonfinite reals, schema, duplicate key, node limit, factory, plug-in) with code, path and origin, none reaching a factory; one configuration per owner; no YAML call | another code path (YAML text); refusal | `composer.tree` ([pipeline from code](../how-to/simulation/pipeline-from-code.md)) | identical block headers and output bytes | pass |
| `Session::configure`: the `session.public` pipelines from YAML text, parsed tree and built tree; a built tree from `configure` to the run context's `drain` without a YAML call; one configuration per owner; a failed `configure` closes the Session | another code path (YAML text); refusal | `session.tree` ([pipeline from code](../how-to/simulation/pipeline-from-code.md)) | identical headers, publication patterns and payloads | pass |
| A five-target pulse-Doppler simulation configured in code with `ParamTree` and built-in registration, through a Session over two dwells and through a Composition, against the same pipeline as YAML text; a moved target changes the bytes; quantities in model params refused at their path; `RunContextOwner::from_params` against `from_yaml`, with refusals, limits and an unchanged output on failure | another code path (YAML text); refusal | `session.tree_pd` ([pipeline from code](../how-to/simulation/pipeline-from-code.md)) | identical receive IQ bytes and block headers; no YAML call | pass |
| `Session::rearm` and `Session::restage` with parameter entries (`DwellUpdate::params`): a steered mounting for both analytic antennas (tilting them) and a new receiver gain, together and each alone, against pipelines configured with them, a later re-arm without entries keeping them; refused for an unknown model, a model without replaceable parameters, a model named twice, another beamwidth, a gain the schema refuses, an unknown key, valid entries in a restage refused after the models took them, and a gain that would change a description another stage consumes, with nothing changed | another code path (YAML configured with the parameters); refusal | `session.params.applied`, `session.params.refusals` ([collection and re-arm](../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)) | byte for byte (samples, pulse times, noise power, start) | pass |
| Parameter entries (a timeline carrier, an antenna mounting, a gain, a peak power) on a pipeline with processing and writer stages are refused with `not_supported`, naming the first stage without `IParamUpdateStage`, and the dwells after them equal a run without those calls; with only the simulation stages, land clutter refuses a new carrier, a new range gate start and a waveform of another support, and re-arms without entries, with a new peak power and with a new mounting and gain run | refusal | `session_rearm.params` ([collection and re-arm](../how-to/simulation/plugins/support-rearm.md#stages-and-parameter-replacement)) | byte for byte (raw IQ and detections); outputs unchanged by the refusals | pass |
| A timeline entry with a new carrier, peak power and transmit loss, in a re-arm and a restage, together and each alone, against pipelines configured with them; the entry's identity fields ignored; entries changing the samples, history pulses or domain refused (`not_supported`) and a negative carrier (`invalid_argument`), with nothing changed | another code path (YAML configured with the values); refusal | `session.params.timeline`, `session.params.timeline_refusals` | byte for byte (samples, pulse times, noise power, start, block headers) | pass |
| A timeline entry with a new PRF, staggered PRI, jitter bound and seed, range gate start (`axis0`) or several of them, in a re-arm (two dwells) and a restage (and its re-arm), and a PRF with a receiver phase error, against pipelines configured for each dwell | another code path (YAML configured for the dwell) | `session.timing.timing` | byte for byte (samples, pulse times, noise power, start, block headers, transmission IDs) | pass |
| The pulse count changed in re-arms (64, 48, 96, 160, 64, 1) and in a restage (32): the blocks follow as blocks of the prepared shape, each dwell against a pipeline configured for it (its own partition) and one configured with the same partition; listed IDs of other counts and maxima across dwells with the running offset; no ID repeats; a count change with a phase error refused | another code path (YAML configured for the dwell); closed form (ID rule); refusal | `session.timing.count`, `session.timing.shift` | byte for byte (and block headers with the same partition) | pass |
| Timeline entries that stay refused (sample count and step, history pulses, a look-back, domain), a count change on authored blocks, a count beyond the plan's block bound, a count other than a declared `natural_unit_windows`, and a new layout refused after the timeline took it (twice, and after an accepted count change) change nothing | refusal; another code path (the run without the refused calls) | `session.timing.refusals`, `session.timing.restores` | byte for byte | pass |
| A waveform entry for each family (LFM bandwidth and duration, Gaussian sigma and support, rectangular duration and origin, barker13 chip duration, a phase code's chip duration and origin, Barker 7 to 13 chips, Frank 16 to P4 25, a Zadoff-Chu root, stepped-FM frequency step and step duration) in a re-arm and a restage; phase codes of 20, 7 and 32 chips within `chip_capacity` 32; `DwellChips` against the same chips as an entry; a waveform entry with timeline, antenna and gain entries, against pipelines configured for each dwell (without `chip_capacity`) | another code path (YAML configured for the dwell) | `session.waveform.families`, `session.waveform.codes`, `session.waveform.combined` | byte for byte (samples, pulse times, noise power, start, block headers, transmission IDs) | pass |
| Waveform entries that stay refused (a family switch, another `chip_capacity`, a stepped-FM step count, a code over `chip_capacity`, an entry whose own `chip_capacity` is below its code, a chip off unit magnitude, chips and an entry for one waveform), and entries refused after the model took them (twice, after an accepted code and after `DwellChips`), change nothing | refusal; another code path (the run without the refused calls) | `session.waveform.refusals`, `session.waveform.restores` | byte for byte | pass |
| Look-back pipelines: a non-causal pulse re-arms without entries as composed (the causal check runs only for a changed support origin); a support origin moved before 0 is refused and one moved after 0 equals its configured pipeline; with a large carrier capacity and no recurrence scratch, an origin that gives a pass count above 0 is refused; a pass count that drops to 0 is accepted and equals its configured pipeline | refusal; another code path (YAML configured for the dwell) | `session.waveform.history` | byte for byte; refusals change nothing | pass |
| Re-arms refused after the models took their parameters, once and twice in a row, leave the parameters of the last accepted re-arm (mounting and gain; timeline values); antenna fields other than the mounting (power gain, polarization, a table's outside field, grid value or node counts) refused and a table antenna steered; an ADC scaled to the noise refuses a gain and the next re-arm runs as before; a gain re-armed with CUDA graphs | another code path (YAML configured with the last accepted parameters); refusal | `session.params.restores` | byte for byte | pass |
| A receiver phase error (polynomial, polynomial with jitter, a table on custom unsorted IDs) re-armed twice and restaged at a later epoch | another code path (YAML configured for the dwell, with the effect's IDs moved by k max(T)) | `session.params.phase_error` | byte for byte | pass |
| An effect that refuses a second `describe()`: re-arms without parameters, or with parameters of models outside the receive chain or of an effect after it, do not describe it again; a new gain before it is refused with nothing changed; an effect whose second `describe()` faults fails the re-arm with the fault's code | another code path (the pipeline without the effect); refusal | `session.params.described_once` | byte for byte | pass |
| A model that follows a collection start without `IParamUpdateModel`: a restage and re-arms with a gain or an antenna mounting are refused with `not_supported`, naming the model, with nothing changed; re-arms without parameters run | another code path (the pipeline without the model); refusal | `session.params.unmarked_model` | byte for byte | pass |
| `Session::restage` on a freshly prepared Session (nothing pushed): at another start (later and earlier) with new trajectory targets, platform knots and chips, twice in a row, and without a start, against pipelines configured for that dwell, and a re-arm after it against theirs; refused before prepare, after close, after a push, after a re-arm, for an unknown model, with wrong chips and, after the timeline has staged it, for block epochs beyond the `Epoch` range, with nothing changed; a pipeline with a receive effect without `ICollectionStart` refused | another code path (YAML configured for the dwell); refusal | `session.restage.equivalence`, `session.restage.refusals` ([collection and re-arm](../how-to/simulation/plugins/support-rearm.md#restaging-the-configured-dwell)) | byte for byte (samples, pulse times, noise power, start, block headers) | pass |
| Positional aggregate initializers of the re-arm types (`DwellTargets`, `DwellUpdate` with three members each, `TrajectoryKnots` and `MotionKnots` without their optional fields, `DwellMotion`) compile under `-Werror=missing-field-initializers`, and the omitted members are empty | compile-time check | `session.aggregates` | compiles warning-free; members empty | pass |

## Simulator

See the [embedded dwell contracts](../reference/simulation/embedded-dwells.md). The reference of the
`simulator.dwell.*` tests is `tests/simulator/reference_pd.yaml` run through
`Session::configure_yaml` with the dwell's epoch, collection ID and transmission IDs.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| The first dwell of a phase-coded radar with three trajectory targets and a sampled platform: samples, pulse times, noise power, dwell start and block identity; a changed RCS changes the bytes | another code path (YAML) | `simulator.dwell.first` | byte for byte | pass |
| 1024 pulses in two planned blocks of 512 and in 16-pulse blocks, each against the same partition, and the two partitions (and one 64-pulse block against four of 16) against each other; a four-element receive array; `first_window` 5 with three channels, each block at its window offset in every channel | another code path (YAML) | `simulator.dwell.blocks`, `simulator.dwell.channels`, `simulator.dwell.gather` | byte for byte | pass |
| Later dwells: new trajectories and a new phase code; chips against the reference's own `Session::rearm`; an explicit start; a PRF and pulse-count change (in place); no targets; jitter, a staggered PRI with transmit loss, history pulses (each first dwell a restage of the pipeline `setup()` built); `update_platform` in place and `update_receiver` rebuilt; forward-scatter lobes | another code path (YAML, fresh and re-armed) | `simulator.dwell.second`, `simulator.dwell.rearm`, `simulator.dwell.slow`, `simulator.dwell.zero_targets`, `simulator.dwell.jitter`, `simulator.dwell.updates` | byte for byte | pass |
| Forty-two scripted dwells (beam changes, receiver gains, a gain with another receiver field, the carrier, peak power and transmit loss, a receiver phase error, PRF, PRI pattern, jitter, range gate, pulse count and transmission-ID changes within and beyond `capacity.max_pulses`, a chip duration and codes of other lengths within and beyond `capacity.max_chips`, a waveform family switch, and antenna updates with a receive array among them) each take the expected route (prepared, in place, rebuilt) and equal the same dwells with every dwell rebuilt; collection ID 1 + k; the dwells with targets carry their signal (mean power above 10 times the declared noise power, also in `simulator.dwell.second` and `simulator.dwell.slow`) | another code path (forced rebuilds) | `simulator.dwell.equivalence` | byte for byte; routes as expected | pass |
| The scripted sequence of `simulator.dwell.equivalence` on the route of a pipeline that cannot be re-armed (test hook): the first dwell runs the prepared pipeline, every later one is rebuilt for that reason, each with the normal route's collection ID, ID offset and transmission IDs, noise included; the same with an `execute()` refused for uncovered knots and one refused at the rebuild's prepare before dwell 2 (`work_limit` at `$.execution`, asserted) | another code path (the normal route) | `simulator.dwell.rebuild_route` | byte for byte; routes and identities as expected | pass |
| Update paths, each dwell with its expected route: the first dwell with targets pending (in place), `collection_id` alone after the first dwell (in place, ignored), platform knots without and with velocities and attitudes (in place), the platform losing its trajectory (rebuilt), chips with the carrier (in place), a refused re-arm falling back to a rebuild (test hook) | another code path (YAML configured for each dwell) | `simulator.dwell.paths` | byte for byte; routes as expected | pass |
| Updates pending at the first dwell (targets, platform knots, same-count chips, no target) and `execute(start)` before and after `config.epoch` run in place by a restage of the pipeline `setup()` built, the next dwell in place after it; a refused restage (test hook) falls back to a rebuild; a pending `collection_id` rebuilds with that collection ID | another code path (YAML configured for each dwell) | `simulator.dwell.first_updates` | byte for byte; routes, reasons and collection IDs as expected | pass |
| Rebuilt dwells take their targets as arrays after prepare: targets, moved targets, no target and forward-scatter targets equal the same dwells in place and their references; a target load refused after prepare (test hook) is returned as a refusal with the last dwell kept, and the next dwell rebuilds | another code path (in place; YAML configured for each dwell); refusal | `simulator.dwell.rebuilt_targets` | byte for byte; routes as expected | pass |
| The first dwell from targets and beams in the configuration (`SimulatorConfig::targets`, `beam`) runs the pipeline `setup()` prepared (route asserted) and equals the same dwell from `setup()` without them followed by the update calls (a restage of the prepared pipeline, or a rebuild where the pipeline cannot restage or the updates raise a capacity): pulse-Doppler with trajectory targets, with plain targets on every kind of motion model, SAR in both domains (the frequency domain declaring the real delay support), FMCW, bistatic with separate transmit and receive beams, the sea with a buoy and steered beams; later dwells after a configuration start; no targets, an empty list and an empty update alike | the same Simulator through the update calls, and another code path (YAML reference, scenario or example) | `simulator.dwell.initial`, `simulator.motion.initial`, `simulator.sar.initial`, `simulator.sar_fd.initial`, `simulator.fmcw.initial`, `simulator.bistatic.initial`, `simulator.sea.initial` | byte for byte (FMCW under the example rule against the example); routes as expected | pass |
| Every refusal targets and beams in the configuration add to `setup()`, at the path and code `execute()` or the update calls use: target values, knots that do not cover the first dwell, a target on a phase center, the motion bounds, a non-finite beam, a frequency-domain target outside the delay support, the bistatic tilted beam; the Simulator sets up and runs after each | the refusal rules of `execute()` and the update calls | `simulator.motion.initial_refusals`, `simulator.sar_fd.initial`, `simulator.bistatic.initial` | each refused at its path and code | pass |
| No transmission ID is used by two dwells across timing changes with and without fill pulses; no noise window repeats; offsets are the running sum of max(T) | closed form (ID rule) | `simulator.dwell.noise` | pass | pass |
| Dwells 1 and 2 re-armed in place with history pulses, jitter and a staggered PRI | another code path (YAML re-armed twice, and fresh) | `simulator.dwell.identity` | byte for byte | pass |
| A receiver phase error (polynomial, table, polynomial with jitter) on dwells 0 and 1, both in place (a restage, then a re-arm); custom non-contiguous, unsorted transmission IDs (table and polynomial) and history pulses (polynomial) | another code path (YAML with that dwell's offset IDs in the effect) | `simulator.dwell.phase_error` | byte for byte | pass |
| With a phase error, targets, a beam, a gain and a carrier changed in place; a phase-error parameter change rebuilds | another code path (forced rebuilds) | `simulator.dwell.phase_changes` | byte for byte; routes as expected | pass |
| A carrier, a peak power and a transmit loss in place, alone and together, and pending before the first dwell; with a receive array, history pulses, jitter, the direct path, polarized antennas, and with targets, knots, a beam and a gain in one dwell | another code path (YAML configured for the dwell; forced rebuilds) | `simulator.dwell.transmit` | byte for byte (noise power included); routes as expected | pass |
| A target moving radially at 5 m/s: the pulse-to-pulse echo phase at 9.5 GHz, and its ratio at 11.4 GHz after an in-place carrier change | closed form (−4π f v PRI / c; ratio of the carriers) | `simulator.dwell.transmit` | 1e-3 relative | pass |
| In the bistatic pulse-Doppler geometry (a transmitter and a receiver 400 m apart on knots, wide analytic Gaussian antennas) and in SAR's time domain (a platform passing at 100 m/s): a transmit beam, a receive beam, a carrier, a PRF and a receiver gain (in SAR also a bandwidth with the carrier), each in place and changing the dwell; in SAR `collection()` reports each dwell's carrier, bandwidth and pulse spacing | another code path (the same dwells with every dwell rebuilt, test hook) | `simulator.dwell.route_bistatic`, `simulator.dwell.route_sar` | byte for byte, noise included; routes as expected | pass |
| Land clutter in pulse-Doppler (an annulus of K-distributed clutter, two targets, wide analytic Gaussian antennas): a peak power, a PRF, a beam and a receiver gain in place and changing the dwell; a carrier, a range gate start and a bandwidth each rebuilt with "waveform.carrier_hz changed with land clutter", "timing.sample_delay_s changed with land clutter" and "the waveform changed with land clutter"; the next dwell in place | another code path (the same dwells with every dwell rebuilt, test hook) | `simulator.dwell.route_clutter` | byte for byte, noise included; routes and reasons as expected | pass |
| Capacities grow to the larger of the need and twice the old value: targets beyond both capacities at the first dwell; after a dwell, targets in a scene without slots, target knots and platform knots beyond `max_knots`, each rebuilt with the reason "a scene capacity was raised" (test record); 300 targets, rebuilt the same way; every dwell carries the targets' signal | another code path (YAML with that capacity) | `simulator.capacity.growth` | byte for byte; routes and reasons as expected; 300 targets: mean power above 10 times the noise power | pass |
| Knots that do not cover the dwell are refused with nothing changed; knots at the instants of `next_dwell()` accepted, 1 ns short at either end refused (PRF 3000 Hz, history pulses, jitter, a staggered PRI with jitter); jitter with history pulses refused naming both fields; unsupported requests, ranges, calls before `setup()` and rules between parts refused with code and path (the direct path without a receive array or with a receive element on the transmit offset among them; with the elements apart it runs), the object usable afterwards | refusal | `simulator.refusal.coverage`, `simulator.refusal.unsupported` | pass | pass |
| `mode` and `domain`: pulse-Doppler in the time domain is the default; FMCW without a ramp refused with `invalid_argument` at `ramp.duration_s`, SAR in the frequency domain with `not_supported` at `domain`, the frequency domain outside SAR with `invalid_argument` at `domain`, unknown enumerators with `invalid_argument`, the FMCW waveform family with `not_supported` and a message pointing to `mode`; the object usable afterwards; the dwell rules refuse a mode and domain they do not implement (SAR in the frequency domain) | refusal | `simulator.refusal.mode` | pass | pass |
| `collection_id` 2^63 − 1 refused at `setup()`; the dwell after 2^63 − 2 refused at `execute()` with the last dwell kept; the interpolation bound (targets and platform), a non-finite slerp rate and forward-scatter targets sharing an ID refused by the update calls with their paths; plain targets sharing an ID run, with one shared-ID warning at the dwell that applies them and none at the next | refusal | `simulator.refusal.identity`, `simulator.refusal.updates` | pass | pass |
| `capacity.max_pulses` and `capacity.max_chips` resolve 0 to the configured pulse count and code length (0 without chips, whatever is given); values below them or beyond the timeline's and the family's bounds are refused by `setup()` at their path with nothing changed, the bounds accepted; with both set, the dwells are those without them and the pipeline tree differs only by the waveform's `chip_capacity` | refusal; another code path (YAML; the same configuration without a capacity) | `simulator.refusal.capacity` | byte for byte; identical trees | pass |
| `last_dwell()` before setup, before the first dwell, as prepared, in place (a range gate start, a beam, a receiver gain, a carrier with power and loss, a chip duration and a shorter code, a phase error kept among them) and with each rebuild reason a test can reach, against the test record; a refused `execute()` leaves the report, a failure is returned and `setup()` clears it | another code path (test record) | `simulator.dwell.routes` | routes and reasons as expected | pass |
| Timing changes in place between dwells (a PRF, a staggered PRI, jitter, a range gate start, 48 and 96 pulses within `capacity.max_pulses`, listed IDs, fewer listed IDs), each alone and pending before the first dwell; a sequence combining them with targets, knots, a beam, a gain and the carrier; pulse counts within and beyond `capacity.max_pulses` (one rebuild, then in place), the output shape and library buffers, too-small caller storage refused, listed IDs with count changes; 1100 targets (large-batch path) at counts the prepared blocks do not match | another code path (YAML configured for the dwell; forced rebuilds) | `simulator.timing.alone`, `simulator.timing.combined`, `simulator.timing.capacity`, `simulator.timing.large` | byte for byte; routes as expected; no repeated ID or receive window | pass |
| Each timing rebuild reason (samples, sample rate, history pulses added, a PRF, range gate and pulse count with history pulses, the first window, `capacity.max_pulses` exceeded, a pulse count and listed IDs with a phase error); a PRF with a phase error in place; `next_dwell()` with pending timing; knots that do not cover pending timing refused | another code path (YAML; forced rebuild); refusal | `simulator.timing.routes` | routes and reasons as expected; byte for byte | pass |
| A target moving radially: the pulse-to-pulse phase at 10 kHz and its doubling at 5 kHz after an in-place PRF change; a range gate start 1 µs later moves the echo 20 samples earlier | closed form (−4π f v PRI / c; Δt × sample rate) | `simulator.timing.physics` | 1e-3 relative; 2e-3 on the ratio; shifted samples within 1e-5 of the peak | pass |
| A `capacity.max_pulses` whose output buffer cannot be allocated (2^31−2 pulses of 1024 samples): the dwells run (one longer within the capacity, in place) with their pinned host copies; `advanced.pulses_per_block` 32 with a later 16-pulse dwell (in place, and rebuilt with history pulses) | another code path (the same dwells without the capacity; forced rebuilds; 16 pulses per block) | `simulator.timing.reserve`, `simulator.timing.blocks` | byte for byte | pass |
| Each waveform field of every family alone, in place and pending before the first dwell; codes of other lengths within and beyond `capacity.max_chips` (one rebuild, then in place), every Barker length, Frank, P1 to P4 and Zadoff-Chu codes; `max_chips` 4096 against none; a waveform change with timing, transmit, targets, knots, beam and gain in one dwell, with history pulses, the direct path, a receive array and 1100 targets; a family switch, a stepped-FM step count and an unaffordable `max_chips`; a Barker family's chip capacity lowered to 13; a raised chip capacity the device budget cannot hold falling back to the code's length | another code path (YAML configured for the dwell, without `chip_capacity`; forced rebuilds; a Simulator set up with the code); refusal | `simulator.waveform.alone`, `simulator.waveform.codes`, `simulator.waveform.combined` | byte for byte; routes and reasons as expected; `work_limit` at `setup()` | pass |
| `update_antenna`: each kind of change alone (pattern type, family, shape, gain, mounting, polarization, `nominal_rx_jones` set, changed and cleared, tables of other values and sizes, a table to an analytic pattern and back; then each field the pipeline reads alone: beamwidths, nulls, exponents, slant angle, Jones vector, a table's reference frequency, outside values, axes and each field), a receive array added, changed and removed (1, 4, 2 and 1 channels, output shape following), equal values (unread fields, a table re-sent from other storage), every antenna refusal of `setup()` and the rules between parts refused by `execute()`, interactions with every other update, two updates with the same new table (the second sharing the pending storage), the beam set while isotropic, and a 1024 by 1024 table replaced six times | another code path (a Simulator set up with the antenna at the same dwell identity; YAML configured for the dwell for isotropic and analytic patterns; forced rebuilds); refusal; resource use (weak pointers, resident memory) | `simulator.antenna.patterns`, `simulator.antenna.array`, `simulator.antenna.unchanged`, `simulator.antenna.refusals`, `simulator.antenna.interaction`, `simulator.antenna.memory` | byte for byte; routes, reasons, codes and paths as expected; replaced storage released, resident memory growing by less than one grid | pass |
| One static target without noise: the LFM chirp rate from the echo phase, the echo energy against the pulse length and the chip count, and the echo's correlation with the code sent | closed form (B / T; energy proportional to duration and to N T_c) | `simulator.waveform.physics` | 1e-3 relative on the rate; 2e-3 on the energy ratios; correlation above 0.9 and twice another code's | pass |
| A change only to fields the pipeline does not read (each waveform family, noise mode and phase-error mode; the jitter seed without jitter; -0.0 jitter bound and beam; the beam with isotropic antennas) gives the dwell without the change, in place (with a phase error too); a change to a waveform field it reads is in place and one to a receiver field rebuilds (and changes the phase-error dwell), a jitter bound and a seed under one are in place and move the pulse times, and a turned beam with analytic antennas is in place and changes the dwell; a filter's `ripple_db` outside `chebyshev1` is still refused | another code path (the dwell without the change) | `simulator.dwell.unread` | byte for byte; routes as expected | pass |
| Plausibility at `setup()` only: a 10 Hz carrier, a window past the PRI (fixed and staggered) and a plain target outside the window warn once each, naming typed fields; the reference configuration, a gated window and an in-window target do not; a plain target moving with its platform is refused at `targets.plain[0]`; an update applied by `execute()` does not warn | refusal | `simulator.refusal.plausibility` | pass | pass |
| Library, caller device, pageable, pinned and managed storage give the same dwells; one host copy per dwell; misaligned, wrong-kind and too-small (device and host) storage refused; a larger dwell grows the library buffer | another code path (library storage); refusal | `simulator.output.storage` | byte for byte | pass |
| A failure while running breaks the object until `setup()`, a failure in the second block exposes no part of the dwell, a budget the plan does not fit is refused at `setup()` and at `execute()` (again while the update is pending), a refused `setup()` keeps the object's state, a valid one recovers a broken object | refusal; fault injection | `simulator.state.broken`, `simulator.state.midway`, `simulator.state.prepare`, `simulator.state.setup` | pass | pass |
| A non-sticky CUDA error the caller left pending does not turn a budget refusal at `setup()` or `execute()` into a runtime failure, and `set_output_storage()` leaves it pending; after a failed dwell nothing writes into caller storage once `execute()` returned | refusal; fault injection | `simulator.state.pending_error`, `simulator.state.late_writes` | pass; storage intact | pass |
| Overlapping calls return `work_limit` (reading and mutating, at least one of each per dwell, `update_antenna()` among the mutating and `last_dwell()` among the reading ones) and change nothing; two Simulators on two threads give the dwells each gives alone; the caller's CUDA device is restored (with one visible device only that device 0 stays current); moves, also of broken objects | another code path (single runs) | `simulator.state.reentrancy`, `simulator.state.concurrent`, `simulator.state.device`, `simulator.state.move`, `simulator.state.move_broken` | byte for byte | pass |
| `setup`, updates, `execute` and the outputs make no YAML call | closed form (`yaml_use_count`) | `simulator.yaml.none` | no call | pass |
| The generated pipeline for every antenna type and family, polarization, array, Jones vector, propagation, synthesis option, waveform family, receiver effect, history pulses, forward scatter and radar ID equals the expansion of a hand-written scenario (the direct-path case with a receive array whose transmit offset is apart; with an analytic antenna the generated timeline also has the receive reference H, which the scenario authors only for a tilted pattern); a SAR configuration equals the expansion with `mode: sar` and the pulse-Doppler pipeline of the same values; each is unchanged by another value in every field the waveform family, noise mode and phase-error mode do not read, by the beam with isotropic antennas, a -0.0 jitter bound and a capacity (apart from the waveform's `chip_capacity` when `max_chips` is above the code's length); without the receiver hardware effects their cases are skipped (a `SKIPPED` line names them) and a minimum count of compared configurations is still required | another code path (scenario expansion) | `simulator.mapping.trees` | equal after schema normalization | pass |
| FMCW: up and down sawtooth, triangle (pairs every 2 / `prf_hz`), positive and negative `origin_s`, a history ramp, TDM-MIMO and a phase error with a first window and collection ID equal the expansion of the same scenario with `mode: fmcw`; a later dwell equals the scenario with its epoch, collection ID and `first_window` F + O; another offset is seen | another code path (scenario expansion); negative control | `simulator.mapping.fmcw_trees` | equal after schema normalization | pass |
| A receive chain (STC, noise, filter, gain, ADC with the receiver hardware effects; else noise, gain, IQ, DC); analytic antennas unsteered and steered by `update_beam`; a scenario file run through `scenario::expand` | another code path (YAML, scenario file) | `simulator.mapping.receive_chain`, `simulator.mapping.analytic`, `simulator.mapping.scenario` | byte for byte (the scenario file off x86-64: within 1e-6 of the peak IQ magnitude) | pass |
| The scenario file's dwell under the tolerance comparison (shape, start, pulse times and noise power exact; IQ within 1e-6 of the peak magnitude), selected on any architecture by building the test with `CURF_TEST_TOLERANCE_COMPARISON`; negative control: one IQ value moved by 2e-6 of the peak and a noise power one ulp away must be reported, one IQ value moved by 0.5e-6 of the peak accepted | another code path (scenario file); negative control | `simulator.mapping.scenario_tolerance` | within the tolerance; both perturbations reported, the one within accepted; the comparison used is printed and must be the tolerance | pass |
| A table antenna whose grid goes to the model as arrays (`load_antenna_table`): the typed dwell against the same grid inline through `Session::configure_yaml`, and against a Session given the grids; a 600 by 400 table against a 2 by 2 table of the same bilinear field; the refusals of the load and of prepare without a grid | another code path (inline grid); closed form (bilinear interpolation is exact for a bilinear field) | `simulator.mapping.antenna_table` | byte for byte; mean power within 1e-5 | pass |
| A narrow Gaussian beam steered at a static target gives the largest echo, steering off by δ lowers it by exp(−8 ln 2 (δ / beamwidth)²); polarized and table patterns steered with a non-identity mounting | closed form; another code path (scenario expansion) | `simulator.mapping.beam` | within 1% | asserted |
| `update_beam` in place for analytic, polarized and table patterns, with and without a mounting (before the first dwell, in azimuth and elevation, back to zero), against the same dwells rebuilt, a Simulator configured with the steered mounting and (analytic and polarized) the YAML reference with it; with the direct path a tilting steer is refused and the next dwell equals a rebuilt one | another code path (forced rebuild, YAML); refusal | `simulator.mapping.steering` | byte for byte | pass |
| A new receiver gain in place for chains of noise and gain, of noise, gain, IQ and DC, and (receiver hardware) of STC, noise, filter, gain and a full-scale ADC, against the dwell rebuilt and the YAML reference with that gain; an ADC scaled to the noise rebuilds; a gain with another receiver field rebuilds | another code path (forced rebuild, YAML) | `simulator.mapping.gain` | byte for byte, noise power included | pass |
| `examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml` expanded and reduced to its simulation stages, run through a Session, against the Simulator configured for the same radar (its constant-velocity targets on two knots each); negative controls: one IQ value moved by 2e-6 of the peak, a noise power one ulp away, a dwell start 1 ns later, one pulse time one ulp away and another shape of the same size reported, one IQ value moved by 0.5e-6 of the peak accepted under the tolerance. The harness's pipeline-file route on `tests/simulator/reference_pd.yaml` | another code path (repository example, pipeline file); negative control | `simulator.example.pd_ideal`, `simulator.example.pipeline_file` | `ideal.yaml`: shape, start, pulse times and noise power exact, IQ within 1e-6 of the peak magnitude (largest difference 2.9e-11 against a peak of 2.5e-3; not byte for byte, since the targets move on knots there and on the constant-velocity law in the example); the pipeline file byte for byte | pass |
| `examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml` expanded and reduced to its simulation stages (imaging stage, writer and matched reference left out) against the Simulator in `Mode::sar` with the platform on one knot per pulse time; the same with the platform at 5000 m/s and the target at (7, 1003, 0) m | another code path (repository example) | `simulator.sar.example` | both byte for byte, which the test requires (peak \|IQ\| 6.7e-10) | pass |
| The 5000 m/s dwell imaged with the processing library's C API (`curf_derive_sar_range_sampling`, `curf_sar_range_compress`, `curf_backproject`) from the output and `collection()` alone, 61 by 61 pixels of 0.05 m; negative controls: motion compensation with the wrong sign and a static platform's positions | closed form (geometry); negative control | `simulator.sar.image` | peak within one pixel of the target's (measured: on it); controls below half the peak (measured: 0.011 and 0.19) | pass |
| SAR refusals (a receive array, history pulses and the direct path at `setup()`, history pulses pending at `execute()`, a time-domain sample rate in the frequency domain), `collection()` refused before `setup()`, before a dwell and in pulse-Doppler; the description against the accessors and the knots, kept by a refused `execute()`, refreshed by the next dwell; a staggered PRI with jitter and receiver effects accepted | refusal; another code path (knots, accessors) | `simulator.sar.refusals` | pass; positions bit for bit; jittered positions within 1e-9 m of the straight line (measured: 1.4e-17 m) | pass |
| Two SAR dwells with receiver noise: the second re-armed in place after a target and platform update, each against the example's pipeline configured for that dwell; no complex sample value of the second occurs anywhere in the first | another code path (repository example configured per dwell) | `simulator.sar.dwells` | byte for byte, which the test requires; no repeated sample value | pass |
| `examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml` reduced to its simulation stages against the Simulator in the frequency domain with a typed linear platform and with the platform on one knot per pulse time; the same at 5000 m/s with the target at (7, 1003, 0) m and 5 MHz steps; the hand-written `sar-fd.yaml` (run identity set to the Simulator's) | another code path (repository example and pipeline file) | `simulator.sar_fd.example` | byte for byte (required) | pass |
| The 5000 m/s frequency-domain dwell imaged with the processing library's C API from the output and `collection()` alone (the conjugate LFM spectrum on the host, 61 by 61 pixels of 0.05 m); negative controls: a reference point displaced by 20 m, a static platform's positions | closed form (geometry); negative control | `simulator.sar_fd.image` | peak on pixel (25, 25) (required within one pixel); controls 0.116 and 0.125 of the peak (required below 0.5) | pass |
| Three frequency-domain dwells with noise (rebuilt, reason asserted), each against the scenario configured for it (epoch, collection ID, IDs T + O_k, platform position); `pulse_info()` IDs; no repeated ID or sample value; the same with a typed linear platform | another code path (repository example configured per dwell) | `simulator.sar_fd.dwells` | byte for byte (required); about 9 to 10 ms per rebuilt dwell, printed | pass |
| A curved platform path on knots: each SRP Doppler the Simulator writes inside the certified interval of `fd_sar_support.hpp`; the dwell against the expanded scenario with the same sampled platform and Doppler values | interval certification; another code path (edited expansion) | `simulator.sar_fd.curved` | certified; byte for byte (required) | pass |
| The same curved pass on knots every 1 ms, so that five of the eight pulses fall between knots (the cubic Hermite branch): each SRP Doppler inside the certified interval of `fd_sar::doppler` at the Simulator's pose; the dwell against the expanded scenario with the same sampled platform and Doppler values | interval certification; another code path (edited expansion) | `simulator.sar_fd.hermite` | certified; byte for byte (required) | pass |
| `ideal_fd` without and with receiver noise against the scenario with that waveform | another code path (scenario expansion) | `simulator.sar_fd.ideal` | byte for byte | pass |
| A target-free dwell reports the support [0, 0]; a target outside the support and a pulse on the scene reference point refused at `execute()` with the object usable; a reference point at the origin with the platform on knots elsewhere runs; knots that begin after the first pulse, the first on that reference point, set up and are refused at the coverage; explicit uniform times equal the generated ones; 32 setup refusals and the update refusals with code and path | refusal; another code path (Simulator, generated times) | `simulator.sar_fd.support`, `simulator.sar_fd.explicit`, `simulator.sar_fd.refusals` | pass; explicit times byte for byte | pass |
| The generated frequency-domain pipeline (static and typed linear platforms, a delay support, a phase error with listed IDs, `ideal_fd`) equals the expansion of the same scenario; a later dwell equals the scenario with IDs T + O as its list (the phase error's IDs moved once); another offset is seen; a platform on knots is the sampled model with the Simulator's SRP Doppler | another code path (scenario expansion) | `simulator.mapping.sar_fd_trees` | equal trees | pass |
| `examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml` and `examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml` reduced to their simulation stages against the Simulator in `Mode::fmcw` (targets on two knots, the platform on one knot per ramp start); `pulse_info()` against the schedule's transmit rows | another code path (repository examples) | `simulator.fmcw.example` | plug-in point target: shape, start, ramp times, noise power and transmit rows exact, IQ within 1e-6 of the peak (largest difference 4.6e-13 against a peak of 1.0e-5; the targets' knots and the constant-velocity law round differently); TDM-MIMO byte for byte | pass |
| The point-target example with a down sawtooth, a triangle (pairs every 2 / `prf_hz`), `origin_s` +25 µs and −10 µs (sawtooth and triangle), a history ramp (sawtooth and triangle) and a sample delay of −2 µs, each against the scenario with the same keys; ramp starts and sweep laws | another code path (scenario expansion); closed form (ramp starts) | `simulator.fmcw.sweeps` | six byte for byte, three within 1e-6 of the peak (largest 4.6e-13 against 1e-5); ramp starts bit for bit | pass |
| Four dwells each of a sawtooth, a triangle, a TDM-MIMO radar, a sawtooth whose `first_window` changes (100, 93, 1, 5), a sawtooth with `origin_s` −200 µs and a triangle with −150 µs, and three dwells each of 600 ramps in blocks of 512 and 88, 8 ramps in blocks of 3, a phase-error table and TDM-MIMO with `tx_sequence` [1, 0, 2], with receiver noise and Swerling 0 to 4 targets, each against the scenario with its epoch, collection ID and first window F + O; the identity computed independently; each dwell's ramps after the previous dwell's; no transmission ID and no sample value of one dwell in another; one static target over two dwells per Swerling model | another code path (scenario configured per dwell); closed form (ID rule, Swerling draw rules) | `simulator.fmcw.dwells`, `simulator.fmcw.swerling` | byte for byte, which the test requires; no repeat; Swerling 0 equal bytes, 1 and 3 one ratio per dwell (1.53, 1.51), 2 and 4 varying per ramp | pass |
| `next_dwell()` for sawtooth and triangle ramps with `origin_s` 0, +25 and −10 µs, and with a pending timing whose ramps all start before the dwell; knots at the queried instants accepted and 1 ns short refused; platform knots from the first ramp's start run with the coverage check left to the pipeline; every update call in FMCW (rebuilt, against a fresh Simulator for that dwell) and rule-breaking updates refused at `execute()` with nothing changed; the FMCW refusals with code and path; the ID bound; `pulse_info()` and one transmit row in pulse-Doppler | closed form (ramp schedule); another code path (fresh Simulator); refusal | `simulator.fmcw.timing`, `simulator.fmcw.updates`, `simulator.fmcw.refusals`, `simulator.fmcw.pulse_doppler` | bit for bit; byte for byte; pass | pass |
| The bistatic examples (`examples/simulation/scenarios/pulse-doppler/bistatic`: static receiver, moving receiver, moving receiver with the direct path, forward scatter, and forward-scatter-off derived as `bistatic.py` derives it) reduced to their simulation stages against the Simulator with two platforms (a static platform on two equal knots, a moving receiver and the targets on one knot per pulse time with their velocities); the script's run context checked by the harness's guard | another code path (repository examples) | `simulator.bistatic.example` | all five byte for byte, which the test requires (largest difference 0; peaks 2.7e-5 to 3.7e-2) | pass |
| Five bistatic dwells with noise: the first with its targets pending (a restage, in place), receiver and target knots updated in place, the transmitter moved as well (two motion entries in one re-arm), the receiver losing its trajectory (rebuilt), the transmit beam steered (in place: the isotropic antennas ignore it), each against the scenario configured for that dwell; negative control: the transmitter's move is seen; the same dwells with every dwell rebuilt; no repeated sample value | another code path (scenario per dwell; forced rebuilds); negative control | `simulator.bistatic.dwells` | byte for byte, which the test requires; routes and reasons as expected; no repeat | pass |
| `update_beam(side, ...)` against a Simulator set up with that side's mounting steered (bistatic and monostatic), the one-argument call against both sides; `update_platform(entity_id, ...)` against the one-argument call (monostatic); the tilt rule at `setup()` and `execute()`; the per-platform knot coverage 1 ns short refused and exact accepted with the platforms in either order; the bistatic refusals with code and path (the direct path with both platforms on one moving motion model or two equal linear models included), the Simulator still running | another code path (setup-steered mounting, one-argument call); refusal | `simulator.bistatic.updates`, `simulator.bistatic.coverage`, `simulator.bistatic.refusals` | byte for byte; pass | pass |
| Bistatic configurations (static platforms in either order with other entity IDs, per-side beams, an array with the direct path, history pulses and forward scatter with the receiver on knots, both platforms on knots) equal the expansion of the same scenario with `platforms`, `radar.transmitter` and `radar.receivers`; the two sides' beams swapped are seen | another code path (scenario expansion); negative control | `simulator.mapping.bistatic_trees` | equal after schema normalization | pass |
| A bistatic dwell with jitter and one with a staggered PRI against the scenario with its timeline edited as the Simulator edits it; a receive array under a yawed receiver against the scenario with that attitude; a receiver update adding attitudes and velocities, in place against every dwell rebuilt | another code path (scenario, forced rebuilds) | `simulator.bistatic.variants` | jitter and staggered PRI within 1e-6 of the peak (largest differences 5.1e-13 and 9.1e-13 of peaks 2.7e-5); array byte for byte; in place byte for byte | asserted |
| The ground-clutter examples (`examples/simulation/scenarios/land-clutter/pulse-doppler`: surveillance, 27,892 patches without targets; airborne, 40,282 patches, a moving platform, an eight-element array and a history pulse; `examples/simulation/scenarios/land-clutter/fmcw`, 7,540 patches with four targets) reduced to their simulation stages against the Simulator with `SimulatorConfig::clutter` (the platform and the FMCW targets on one knot per transmit time) | another code path (scenario) | `simulator.clutter.example_surveillance`, `simulator.clutter.example_airborne`, `simulator.clutter.example_fmcw` | byte for byte (required) | pass |
| Land clutter with wind over several dwells: six pulse-Doppler dwells (`execute(start)` off `config.epoch`, in place, new targets, new platform knots, a beam change in place (the isotropic antennas ignore it), in place) and three FMCW dwells, each against the scenario configured for it with `motion_reference_epoch_gps_ns` at the first dwell's start; the pulse-Doppler dwells against every dwell rebuilt; negative controls without the motion reference | another code path (scenario, forced rebuilds) | `simulator.clutter.dwells_pd`, `simulator.clutter.dwells_fmcw` | byte for byte (required); the negative controls disagree | pass |
| The clutter's draws repeat across dwells (wind off, no noise: equal bytes), the noise's and a Swerling 1 target's do not | closed form (draw keys) | `simulator.clutter.draws` | pass | pass |
| Land clutter refusals: SAR and bistatic, 25 values the model refuses, a preset and wind at 77 GHz, an automatic spacing without bandwidth, a patch total above `max_patches` (at `setup()` and through `update_waveform`), the geometry pre-check (a platform standing still, one turning in place without and with a transmit offset, checked at its transmit phase centers at every pulse (a mast 8 m up with a 1 m lever arm runs, 7.4 m up is refused), the verdict after `update_platform` over the region and away again, a still linear model and a stationary track, two TDM-MIMO transmit antennas), a 64 MiB budget for the airborne example (`work_limit` at `$.execution`); each with its code and path, the Simulator running afterwards; a moving transmitter over its region fails its dwell at run time | refusal | `simulator.clutter.refusals` | pass | pass |
| The generated pipeline with land clutter (shapes, terrain kinds, families, wind, spacing, several regions, an array with history pulses, FMCW with a history ramp, and with a receive array and the direct path) equals the expansion of the same scenario with its `clutter` section; the Simulator's work limits are at least the expansion's; without targets the clutter model is equal and the mechanisms are `[points, clutter]` against `[clutter]`; the motion reference pinned only off the motion origin | another code path (scenario expansion) | `simulator.mapping.clutter_trees` | pass | pass |
| The rural-scene SAR example at test size (`tests/simulator/terrain_rural_64m.yaml`, derived with the example's `sar_case.py`: flat farmland, X VV 45°, a 64 m region on a 128 m surface, six canopy layers, 80 pulses of 153 steps, terrain only) reduced to its simulation stages against the Simulator with `SimulatorConfig::terrain` and a typed linear platform; the scatter stage binds `[terrain_clutter]` alone, as the scenario does; `collection()` reports the declared delay support | another code path (scenario derived from the example) | `simulator.terrain.example` | byte for byte (required) | pass |
| Terrain variants against their scenarios: C band, H polarization, hilly forest; blocks of 2 and 8 pulses and the planner's choice capped at `max_block_rows`; footprint culling; each component switched off; two terrain objects shading the clutter without meshes (every build; they change the dwell); a point target at the scene reference point (`[points, terrain_clutter]`); `layers_import` of the layers the reference pipeline exported; the time domain (`[1, 80, 320]`) | another code path (scenario) | `simulator.terrain.variants`, `simulator.terrain.time_domain` | byte for byte (required); the block sizes and the components all on written in the scenario give the reference's bytes, every other variant other bytes | pass |
| Three terrain dwells in each domain with noise and vegetation motion, the platform standing still on knots per dwell: every dwell rebuilt with the reason asserted (dwell 0 with its knots pending) (the stepped-FD timeline; the terrain models in the time domain); each against the scenario configured for it with `motion_reference_epoch_gps_ns` at the first dwell's start; negative control without it; no noisy sample value repeats; with motion and noise off the three dwells are equal | another code path (scenario configured per dwell); closed form (draw keys) | `simulator.terrain.dwells` | byte for byte (required); the controls disagree | pass |
| Terrain refusals: pulse-Doppler and FMCW (`invalid_argument`) and bistatic (`not_supported`) at `terrain`; 28 values the models refuse at the field their message names; at configure a region off the layer grid and outside the surface, a patch spacing that does not divide the layer spacing, an automatic spacing with `ideal_fd`, at the field; the band (3 and 12.5 GHz, and through `update_waveform` at `execute()`), scalar antennas, 32 pulses per block with `max_block_rows` 16, footprint culling in the time domain (`not_supported`); a layer directory without its manifest and one with a listed file removed (at `execute()` and `setup()`); a layer file and the manifest rewritten between dwells (refused until restored; a new `setup()` takes the change); `max_trunks` 0 refused at prepare (`$.execution`); a rolled analytic antenna accepted; platform knots that do not cover the first dwell, at `setup()` with the automatic spacing and interval and at `execute()` with both given (`platform.times`); the Simulator running afterwards | refusal | `simulator.terrain.refusals` | pass | pass |
| The generated pipeline with terrain (the rural scene with every optional field absent; two objects shading the clutter without meshes, in every build; every optional field set, in the frequency and the time domain) equals the expansion of the same scenario with its `terrain` section; mechanisms `[terrain_clutter]`; the memory plan capped at `max_block_rows`; the work limits at least the expansion's; another clutter seed is seen; the motion reference pinned only off the motion origin; with a target and without, `[points, terrain_clutter]` and `[terrain_clutter]` with the configuration's declared delay support | another code path (scenario expansion) | `simulator.mapping.terrain_trees` | pass | pass |
| A first terrain dwell started by `execute(start)` half a second after `config.epoch` against the scenario at that epoch; a target added and removed again, the description reporting the configuration's delay support in each state | another code path (scenario) | `simulator.terrain.sequence` | byte for byte (required) | pass |
| The sea-clutter SAR example at test size (`tests/simulator/sea_x_ss3_32m.yaml`, written by `tests/scenario/sea_example_case.py` with the example's `sar_case.py` steps: case `x-ss3-upwind-vv` with a 32 m region, 1,024 patches, 64 pulses of 281 steps) reduced to its simulation stages against the Simulator with `SimulatorConfig::sea` and a typed linear platform; `sea_scatter` binds `[ocean]` (the scenario has no stage `scatter`) | another code path (scenario) | `simulator.sea.example` | byte for byte (required); largest difference 0 | pass |
| The example's own pipeline of that case and of the case at its documented size (512 m, 262,144 patches, 1008 pulses of 1087 steps; its expanded point target dropped), run under the Simulator's run identity, against the Simulator configured from its `case.json` | another code path (the example's script) | `simulator.sea.example_script`, `simulator.sea.full_size` | byte for byte at both sizes (measured; the test requires the rule of equality with YAML); largest difference 0 | pass |
| The sea scenario's expansion against the example's own pipeline: equal except the work limits and the matched reference's setup limits (the stages and flows equal: `sea_scatter` feeding synthesis, no stage `scatter` and no carrier input to the block writer); the committed test scenario equals the script's output | another code path (the example's script) | `scenario.sea_example`, `scenario.sea_example_full` | pass | pass |
| An FD SAR scenario with no authored work limits runs end to end through the installed `curf-run`: the sea-clutter SAR example's 32 m case (its matched FD reference needs about 1.3e8 setup paths, under the expander's default 2^34), with no carrier records and `scene_contents` naming the sea clutter | configured dimensions and complex64 sample size | `scenario.sea_sar_run` | exit 0 with four 16 × 281 complex64 IQ blocks (143,872 bytes total) | pass |
| The `meshes`, `mesh_scene`, `terrain.objects` and `sea.hulls` sections: their models, slots and stages (`mesh_scatter` feeding the synthesis port after `scatter`'s and `sea_scatter`'s beside another mechanism, `scatter` otherwise), derived keys, block size, work limits and every refusal at its path; each complex-scene example pipeline (the diffuse yard on and off, the four boat pipelines) against the expansion of the scenario of the same case, equal but for the listed differences, none reaching the raw IQ; no repository scenario has meshes | another code path (example pipelines) | `scenario.expansion` | equal but for the listed differences | pass |
| Sea variants against their scenarios: blocks of 4 and the default 16; all components on written; specular and speckle off; a point target (`[points]` in `scatter`, `[ocean]` in `sea_scatter`); SAR's time domain; pulse-Doppler from a mast without and with a target and in several blocks. The other sea parameters are compared as trees without a GPU (`simulator.mapping.sea_trees`) | another code path (scenario) | `simulator.sea.variants`, `simulator.sea.time_domain`, `simulator.sea.pd` | byte for byte (required); the block sizes and the components all on written give the reference's bytes | pass |
| Three sea dwells in pulse-Doppler (the first by `execute(start)`) and in the frequency domain with noise: rebuilt with the reason asserted, each against the scenario configured for it with `sea.surface.epoch_gps_ns` at the first dwell's start; negative control without it; no noisy value repeats; without Bragg, modulation and speckle dwell 1 equals the second half of a 64-pulse collection, with them it does not | another code path (scenario configured per dwell) | `simulator.sea.dwells` | byte for byte (required); continuation: difference 0 without the recursions, 1.2 times the peak with them; rebuilt dwells 5.4 s (pulse-Doppler) and 5.8 to 5.9 s (frequency domain) | pass |
| Sea refusals: FMCW, land clutter, terrain (`invalid_argument`) and bistatic (`not_supported`) at `sea`; 24 values the models refuse, at the field the message names; history pulses, the band, a carrier 7% from the clutter's frequency, scalar antennas; carrier and history updates refused at `execute()`; a sea above its `max_device_bytes` refused at prepare (`work_limit`); the Simulator running afterwards | refusal | `simulator.sea.refusals` | pass | pass |
| The generated pipeline with the sea (the 32 m case; every optional field absent and set, both SAR domains; pulse-Doppler) equals the scenario expansion; `[ocean]` in `sea_scatter`, and `[points]` in `scatter` with a target; blocks of the clutter's 16 rows; work limits at least the expansion's; the sea's epoch pinned only off the motion origin; a schema refusal at the sea and terrain clutter named at the typed part and the rest of the path | another code path (scenario expansion) | `simulator.mapping.sea_trees` | pass | pass |
| Land clutter sequences: an FMCW first dwell at `execute(start)` and the next one with the clock at that start; a new `setup()` restarting the clock at its first dwell; a rebuild refused at configure and retried with another waveform, the clock kept; an FMCW dwell with a history ramp and clutter (negative controls: the clock at `config.epoch`, the earlier setup's clock) | another code path (scenario configured for each dwell) | `simulator.clutter.sequences` | byte for byte | pass |
| Typed linear platforms: the SAR spotlight example (plain target) and the bistatic moving-receiver example (both platforms on linear models, plain targets); a yawed linear platform, a constant-turn-rate track and an oscillation over it (the scenario's `platform.kinematics`) | another code path (scenario expansion) | `simulator.motion.platform` | byte for byte | pass |
| Plain targets on every motion model kind (linear, four track kinds, two oscillations, sampled with attitudes; a body-frame offset and velocity), a mixed scene (trajectory targets as sampled bodies), `scenario_pd.yaml` with typed sampled models, and `ideal.yaml` with plain constant-velocity targets; one knot target in the trajectory form against the same target on its sampled body in the plain form | another code path (scenario expansion) | `simulator.motion.bodies`, `simulator.motion.plain` | byte for byte | pass |
| The generated scene, platform and body models equal the scenario expansion; the trajectory form binds no body; explicit times written as the timeline's list | another code path (scenario expansion) | `simulator.motion.trees` | equal trees | pass |
| Several dwells with motion models (four pulse-Doppler, in place and rebuilt; three FMCW, rebuilt), each against its scenario with every motion reference at the first dwell's start; negative control with the references at the dwell's epoch; `update_platform` with and without knots on a model platform, `update_platform(entity_id, knots)` on a bistatic transmitter that moves by a linear model, plain-scene target updates (routes and reasons asserted) | another code path (scenario configured for each dwell) | `simulator.motion.dwells`, `simulator.motion.updates` | byte for byte | pass |
| Explicit pulse times: `pd.yaml`, `pd-array.yaml`, `pd-scenario.yaml` (generated times given explicitly), non-uniform times, the generated times given explicitly in SAR's time domain and in bistatic pulse-Doppler (against the generated dwell), three dwells in place and rebuilt against `pd.yaml` at each dwell's epoch, collection ID and offset; the duration rule; coverage; eleven refusals | another code path (pipeline files); refusal | `simulator.motion.explicit` | byte for byte; durations and paths as expected | pass |
| Motion model refusals at `setup()`, `update_targets()` and `execute()` (each invalid value, a sampled platform motion, a cycle, a track platform in the frequency domain, the bounds on model and plain-target velocities and positions, an oscillation's speed bound and a body-borne target's composed velocity, uncovered sampled knots) with code and path; the object usable afterwards | refusal | `simulator.motion.refusals` | pass | pass |
| The bounds on knot inputs (a target knot velocity above the speed of light, a target faster than light between knots, target and platform knots beyond half the largest single-precision value, a platform knot velocity, a sampled model's knots) and a plain target at 1e39 m/s refused at their field; a plain target whose composed bound on a body overflows to infinity (a track turning at 1e300 rad/s, an oscillation of period 6e-300 s) refused at execute() with no dwell run; a target without a body at (2.5e8, 2.5e8, 0) m/s accepted (the rule is per component); a static plain target and a static knot target at the static platform's phase center refused at execute(); the object usable afterwards | refusal | `simulator.motion.bounds` | pass | pass |
| Wall time of `setup()` and of dwells with land clutter in place and rebuilt, next to the same configurations without it | measurement | `simulator.clutter.cost` | timing printed by the validation case | measured |
| Wall time of FMCW dwells (rebuilt every dwell) next to pulse-Doppler dwells re-armed in place, on a GPU shared with another session | measurement | `simulator.fmcw.cost` | timing printed by the validation case | measured |
| The shipped library's output: a program built out of tree against a copy of the installed SDK without `lib/curf/plugins`, linking `cuRF::simulator` only, run with `LD_LIBRARY_PATH` unset; `host_output()` equals `device_output()` copied to the host in every dwell; without noise a one-target dwell has signal energy, two Simulators set up and updated alike give byte-identical dwells before and after an in-place target update, and the update changes the dwell; a land clutter dwell (the model linked into the library) has energy and repeats byte for byte; a terrain dwell (a 32 m region in the frequency domain, the terrain models linked into the library) has energy and the rebuilt second dwell repeats it byte for byte; a pulse-Doppler sea dwell (a 10 m region of sea clutter, the sea models linked into the library) has energy and the rebuilt second dwell differs (its speckle draws follow the IDs); a wake without vessels over that sea (the wake model linked into the library) gives the plain sea's bytes; in a build with OptiX a pulse-Doppler dwell of a procedural PO plate (the complex-scene models linked into the library) has energy and the rebuilt second dwell repeats it byte for byte, and a non-scattering box's wake changes the sea's dwell; without OptiX (the build's state passed to the program, which requires the matching outcome) the mesh is refused with `not_supported`; no YAML call | fixture; another code path (a second Simulator) | `simulator.installed.consumer` | byte for byte; energy above 0; `yaml_use_count` unchanged | pass |
| `examples/simulation/embedded/closed-loop` built the same way (linking `cuRF::simulator` alone) runs its eight dwells and checks each: the shape the timing asks for, mean power above 1.5 times the noise power, a matched-filter peak within two range bins (30 m) of each aircraft's true range | fixture; closed form (geometry) | `simulator.installed.example` | checks pass, exit 0 | pass |
| The ten scenario programs of `examples/simulation/embedded` built the same way each check their own dwells against closed-form physics: SAR (both domains) reflectors focused within 0.5 m and 15 dB above their surroundings in an image backprojected from `collection()`; FMCW TDM-MIMO range, beat, radial velocity and azimuth within a bin (3° in azimuth); bistatic range sum within 60 m and Doppler within a bin; land clutter Doppler centroid within 150 Hz of 2v cos(az) cos(dep) / λ; every motion model's target at its own evaluated range within 30 m; terrain and sea patches at least 10 dB above the ranges outside them; a buoy 15 dB above sea clutter; a PO plate's RCS within 1 dB and a traced trihedral's within 2 dB of theory; a vessel's wake darkening the sea by at least 1 dB against the same sea without it; a reflector on a seakeeping ship within 6 m of its tracks' range, its radial velocity moved by the waves | fixture; closed form | `simulator.installed.example.<program>` | checks pass, exit 0 (without OptiX the meshes and vessel-wake programs print their skip line) | pass |
| The shipped library exports only member functions of `curf::Simulator` among symbols that mention cuRF (no typeinfo, vtable, data or nested-type symbol) | source scan (`nm -D`) | `simulator.exports` | pass | pass |
| The shipped library's needed libraries: no `libcuda` (the linked OptiX tracer links the driver library, which nothing calls directly), no `libnvoptix`, no plug-in or other cuRF content library; the SDK libraries it is documented to need (`libcurf_config` among them, which the linked wake model calls), the CUDA runtime and cuFFT present; the toolchain's libraries not checked | inspection (`readelf -d`) | `simulator.needed_libraries` | pass | pass |
| The diffuse-yard example's own pipelines (216 pulses of 383 steps, SBR, diffuse scattering on and off) under the Simulator's run identity against the Simulator with `SimulatorConfig::meshes` (the yard's OBJ with materials and material map, a typed linear platform) | another code path (example pipeline) | `simulator.meshes.example_yard`, `simulator.meshes.example_yard_off` | byte for byte | pass |
| The diffuse yard as a scenario at test size (`tests/simulator/mesh_yard_16.yaml`: 16 pulses of 65 steps) through the harness against the Simulator | another code path (scenario expansion) | `simulator.meshes.reference` | byte for byte | pass |
| The complex-scene point-parity pipelines (`sar-td-points.yaml`, `sar-fd-points.yaml`) against the Simulator's point target | another code path (example pipeline) | `simulator.meshes.example_points` | byte for byte | pass |
| The four boat-and-reflectors pipelines (PO and SBR, both domains; reflectors in `scatter`, the boat in a second stage feeding `carrier_1`) against the Simulator; the boat is the tug | another code path (example pipeline) | `simulator.meshes.example_boat` | byte for byte | pass |
| Procedural mesh variants against their scenarios: PO plate, SBR trihedral, both in the frequency domain, a body transform, a moving plate, a plate on a track model, targets with two meshes (`mesh_scatter`), a `mesh_scene` of two meshes, a sphere and a box, a dihedral with every discovery control; pulse-Doppler with and without a target; FMCW | another code path (scenario expansion) | `simulator.meshes.variants` | byte for byte | pass |
| Terrain objects and a PO building mesh on an object, with and without mesh shadows, on the 64 m rural case; a procedural closed-box sea hull, not scattering and scattering, on the 32 m sea case; each against its scenario | another code path (scenario expansion) | `simulator.meshes.terrain`, `simulator.meshes.sea` | byte for byte; the shadow and the hull change the dwell | pass |
| Three pulse-Doppler mesh dwells with noise (a moving plate, the still diffuse yard): rebuilt with the reason asserted, each against the scenario configured for it with the plate's motion referenced to the first dwell's start; negative control without it; no noisy value repeats; a still yard repeats byte for byte; a changed, restored and removed file | another code path (scenario expansion) | `simulator.meshes.dwells` | byte for byte | pass |
| Mesh refusals: 42 typed refusals at their path and code (values, files, placements, scene, bistatic, history, block size, device budget, the tile pre-checks, hulls, objects); without OptiX the `not_supported` refusals and a running terrain-object dwell | another code path (typed checks) | `simulator.meshes.refusals` | each refused; the Simulator runs after each | pass |
| Meshes with land clutter in pulse-Doppler, a receive array, SBR in FMCW and TDM-MIMO, each against its scenario | another code path (scenario expansion) | `simulator.meshes.combinations` | byte for byte; the clutter changes the dwell | pass |
| What the meshes' models query, foreseen by the typed checks: a mesh's uncovering sampled body and faster-than-light oscillation, uncovered platform knots at `setup()` with SBR and a mesh scene, a platform passing within a plate's reach mid-dwell (pulse-Doppler, FMCW, SAR time domain, explicit times), a short pinned budget kept at `$.execution` and a short device budget named, a bistatic bad mesh `not_supported`, a control on a scene mesh | refusal | `simulator.meshes.checks` | each refused at its field; the Simulator runs after each | pass |
| A wake without vessels against the plain sea, in SAR's frequency domain and pulse-Doppler, through the scenario and through the Simulator | another code path (scenario; the plain sea) | `simulator.wakes.none` | byte for byte (required); largest difference 0 | pass |
| The procedural-box wake references (`tests/simulator/wake_box_32m.yaml`, Kelvin off; `wake_kelvin_32m.yaml`, every component, Kelvin history 30 s, band π/8 rad/m) through the harness against the Simulator | another code path (scenario expansion) | `simulator.wakes.box`, `simulator.wakes.kelvin` | byte for byte (required); largest difference 0; each differs from the plain sea | pass |
| Wake variants against their scenarios: a scattering vessel mesh, the mesh's linear keys, SAR's time domain, a point target, pulse-Doppler with Kelvin off and on. The other wake parameters are compared as trees without a GPU (`simulator.mapping.wake_trees`) | another code path (scenario expansion) | `simulator.wakes.variants` | byte for byte (required); largest difference 0 | pass |
| Wake dwells in pulse-Doppler (Kelvin on: three per pulse, two frozen; the first by `execute(start)`) and two in the frequency domain: rebuilt with the reason asserted, each against the scenario configured for it with the sea's time origin and the track's reference at the first dwell's start; negative control without them; continuation of a 64-pulse collection with the clutter's recursions off | another code path (scenario configured per dwell) | `simulator.wakes.dwells` | byte for byte (required); continuation: difference 0 without vessels, with every component off and with the box's film, bubbles and foam; 0.22 of the peak with every component (the Kelvin waves restart at each pipeline) | pass |
| Wake refusals: no sea, FMCW, bistatic, ten values, the vessels' meshes and overrides, a vessel's uncovering knots at `setup()`, and a track shorter than `max_age_s` at its knots, refusals at prepare (a frozen epoch an hour away, a track shorter than the measured history without `max_age_s`) after which the Simulator runs; platform knots not yet covering at `setup()` with vessels; without OptiX a vessel `not_supported` | refusal | `simulator.wakes.refusals` | each refused at its field and code | pass |
| The generated wake pipelines (no vessels; both references; every optional field with two vessels; a mesh scene tracing the wake) against the scenario expansion; a later dwell's wake unchanged; the typed parts of the wake's params | another code path (scenario expansion) | `simulator.mapping.wake_trees` | equal after schema normalization | pass |
| The wake scenario of the wake-sar example's case `fdr7-u7-xvv30` (written by `tests/scenario/wake_example_case.py` with the example's `w5.py`) against the example's own pipeline, at its size and with a 96 m region | another code path (the example's script) | `scenario.wake_example.*` | equal but for the listed differences | pass |
| The wake-sar example's own pipeline of `fdr7-u7-xvv30` with a 96 m region (2000 pulses of 1965 steps, the feeder's OBJ) under the Simulator's run identity against the Simulator | another code path (the example's script) | `simulator.wakes.example` | byte for byte (measured; the test requires the rule of equality with YAML); largest difference 0 | pass |
| The seakeeping reference `tests/simulator/seakeeping_pd.yaml` (a 30 m tug, the ship-sea example's earlier ship, on a 4 m/s track over a sea without clutter, four body targets, pulse-Doppler) through the harness against the Simulator; unlike the targets on the track alone | another code path (scenario expansion) | `simulator.seakeeping.targets` | byte for byte (required); largest difference 0 | pass |
| A shipborne radar (the platform on the seakeeping model, a target on the ship and three in the scene) against its scenario; one seakeeping model in the scenario's pipeline, the platform's | another code path (scenario expansion) | `simulator.seakeeping.platform` | byte for byte (required); largest difference 0 | pass |
| The RAO method with an RAO file the test writes, against its scenario; unlike the wave follower | another code path (scenario expansion) | `simulator.seakeeping.rao` | byte for byte (required); largest difference 0 | pass |
| Three seakeeping dwells, rebuilt with the reason asserted, each against the scenario configured for it with the sea's time origin and the track's reference at the first dwell's start; negative control without them; dwell 1 against the second half of one 128-pulse collection without noise | another code path (scenario expansion); continuation | `simulator.seakeeping.dwells` | byte for byte (required); continuation below 1e-5 of the peak (measured 2.4e-6) | pass |
| Seakeeping refusals: no sea, FMCW, bistatic, SAR's frequency domain, a reference, its own base, a cycle, eleven values read by the model's factory (the RAO file among them), a sea without clutter that nothing reads, a sampled base that does not cover the spin-up (at `execute()`, and at `setup()` with a shipborne radar), explicit pulse times after the table's lead with a plain target, a base ending within the table's last step, a seakeeping base with a shorter spin-up (at prepare), bistatic SAR with a bad sea value (at `mode`), wakes and hulls over a sea without clutter, a changed RAO file; the Simulator running after each | refusal | `simulator.seakeeping.refusals` | each refused at its field and code | pass |
| Explicit pulse times and the response table's lead: a shipborne radar without plain targets with its first pulse at 200 s runs; with a plain target refused at `timing.pulse_times_s`; just inside the lead runs; a mesh on the ship with late times runs | refusal and run | `simulator.seakeeping.explicit` | as stated | pass |
| A procedural hull on the seakeeping model that is a sea hull, a PO scatterer and a wake vessel at once, over a sea with its clutter, against its scenario (its rotation center the hull's center of gravity by default) | another code path (scenario expansion) | `simulator.seakeeping.meshes` (OptiX) | byte for byte (required); largest difference 0 | pass |
| The ship-sea example's pose run `p-ss3-30-up` (written by `tests/scenario/ship_sea_case.py` with the example's `ss5.py`) with a 20 s record, and at its documented 1800 s record (18,432 pulses, a response table of 38,957 rows over 4.7 million waves), under the Simulator's run identity against the Simulator with explicit pulse times | another code path (the example's script) | `simulator.seakeeping.pose`, `simulator.seakeeping.pose_full` | byte for byte (required); largest difference 0 | pass |
| The ship-sea SAR run `c-ss3-30-up-rest` (sea clutter with the container feeder's hull at rest on its track) with a 128 m patch region: the example's own pipeline against its scenario through the harness and against the Simulator | another code path (the example's script; scenario expansion) | `simulator.seakeeping.example` | byte for byte (measured; the test requires the rule of equality with YAML); largest difference 0 | pass |
| The generated seakeeping pipelines (targets on the ship, a shipborne radar, the metacentric heights with an ellipse) against the scenario expansion; one seakeeping model bound to the sea and the timeline, without a reference epoch | another code path (scenario expansion) | `simulator.mapping.seakeeping_trees` | equal after schema normalization | pass |
| The generated pipeline with meshes (the yard, targets with two meshes, a mesh scene, terrain objects with meshes, a sea hull) equals the scenario expansion; a later dwell's mesh motion reference; the meshes' typed paths | another code path (scenario expansion) | `simulator.mapping.mesh_trees` | equal trees | pass |
| A pulse-Doppler sea with a receive array (three channels), with a staggered PRI and with explicit pulse times (against the scenario with its timeline edited as the Simulator edits it), and a carrier update by `update_waveform` against the scenario at the new carrier | another code path (scenario expansion) | `simulator.sea.pd`, `simulator.sea.updates` | byte for byte | pass |

## Common library

Owner: [Common library API](../../CONTRIBUTING.md#tests). The printed values are measured.

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| Philox known answers, index and counter rules, namespace registry, statistics over 262144 draws | closed form; published known answers | `rng.host` | uniform mean error ≤ 0.003 and variance error ≤ 0.002, normal mean ≤ 0.015 and variance error ≤ 0.025, cross correlations ≤ 0.015; printed uniform mean 0.500605, variance 0.0833139; normal mean −0.00227658, variance 1.00021 | measured (asserted) |
| Raw and uniform draws on the GPU against the host | another code path (host) | `rng.device` | bit for bit; normals within 0.00001 | asserted |
| ABI type sizes and offsets (`TensorView` 56 bytes, `Status` 16) | closed form | `core.public_type_layout` | pass | pass |
| Tensor layout checks, views, public view validation, raw allocator adapter; pool, lease, stream and event lifetime; MatX bridge; quarantine on a failed consumer registration | closed form | `core.checked_tensor`, `core.cuda_lifetime`, `core.matx_lease_bridge`, `core.registration_failure` | pass | pass |
| Registry allocation failure; MatX generator; build metadata; a CUDA plug-in built with `curf_add_plugin` loads | closed form | `rng.registry_failure`, `rng.matx`, `sdk.build_metadata`, `sdk.plugin_build_load_cuda` | pass | pass |

## DSP stages and writers

Owners: the `dsp_*` and `signal_io` plug-in pages. The closed-form checks of
the PD and FMCW chains are under [Waveforms and processing](#waveforms-and-processing).

| What is checked | Reference | Test | Result | Kind |
|---|---|---|---|---|
| One multi-block CPI through the PD chain: the map and the CFAR result are published once, on the last block; CFAR noise estimate and detections | host reference (NumPy CA-CFAR) | `physics.pipeline.cpi_end_to_end` ([dsp_cfar](../reference/simulation/plugins/dsp_cfar.md#tests), [dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests)) | same detections and NaN count | pass |
| CPIs of 1024 and 4096 pulses in blocks of 64 and 512, 1000 pulses in blocks of 64 and 1200 pulses in blocks of 512 | host reference (FP64 NumPy from the raw IQ) | `cpi_blocks.reference` ([dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests)) | relative L2 at most 1e-5, targets in their expected bins | asserted |
| CPIs of 64, 256 and 512 pulses, a four-element array CPI and a CPI with look-back, as one block and as several | another code path | `cpi_blocks.equivalence` ([dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests), [dsp_beamforming](../reference/simulation/plugins/dsp_beamforming.md#tests), [dsp_cfar](../reference/simulation/plugins/dsp_cfar.md#tests)) | byte-identical maps and CFAR outputs | pass |
| Range-Doppler refuses repeated, skipped, reversed and past-the-end blocks and a run that stops early; an oversize CPI fails at planning naming its length and bytes | refusal | `cpi_blocks.errors` ([dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests)) | pass | pass |
| Window and taper weights of every family, recorded coherent gain and noise-equivalent bandwidth | host reference (SciPy FP64) | `cpi_windows.weights` ([dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests)) | within 1e-6 absolute | asserted |
| Taylor Doppler window and Hann range taper, and Blackman and `custom` on either axis, through `curf-run`; explicit defaults | host reference (FP64 pipeline); another code path | `cpi_windows.endtoend` ([dsp_pc_rd](../reference/simulation/plugins/dsp_pc_rd.md#tests)) | match; explicit defaults byte-identical | pass |
| FMCW windows of every family through `curf-run`; `range_taper` and `doppler_window` records | host reference (FP64 pipeline) | `cpi_windows.fmcw` ([dsp_fmcw_fft](../reference/simulation/plugins/dsp_fmcw_fft.md#tests)) | map relative L2 ≤ 1e-5 | asserted |
| `curf.dsp_fmcw_fft.rx_combine` under `execution.memory_plan` against the same pipeline without it | another code path | `physics.pipeline.fmcw` (`test_rx_combine_under_memory_plan_matches_unplanned`) ([dsp_fmcw_fft](../reference/simulation/plugins/dsp_fmcw_fft.md#tests)) | `rdmap`, `power`, `noise`, `detections` and axes equal; map real, nonnegative, peak on the target's range bin | pass |
| Steered four-element PD beam: peak at the target azimuth, gain $\sqrt{E}$ for `unit_noise`, array factor | closed form | `physics.pipeline.pd` ([dsp_beamforming](../reference/simulation/plugins/dsp_beamforming.md#tests)) | gain within relative 2e-4 | asserted |
| FMCW beam output equals the array response times the windows' coherent gains; matched steering gives the largest output | closed form | `physics.pipeline.fmcw` ([dsp_beamforming](../reference/simulation/plugins/dsp_beamforming.md#tests)) | within relative 1e-4 | asserted |
| FMCW range FFT at the beat bin, Doppler from chirp phase, Doppler peak bin and sign, down ramp, velocity axis follows `chirp_stride` | closed form | `physics.pipeline.fmcw` ([dsp_fmcw_fft](../reference/simulation/plugins/dsp_fmcw_fft.md#tests)) | as under Waveforms and processing | asserted |
| Clustering of a bistatic CFAR output: axes unchanged, bright cell at its physical coordinates | closed form | `map_axes.cluster_bistatic` ([dsp_cluster](../reference/simulation/plugins/dsp_cluster.md#tests)) | pass | pass |
| PD CPI of 32 pulses cut into two blocks of 16: no clusters on block 0, and on block 1 the same clusters as the single-block run; the same CPI under `execution.memory_plan: {}` publishes clusters once, equal to the single-block run's | another code path (single-block run) | `detection_cluster.multi_block` ([dsp_cluster](../reference/simulation/plugins/dsp_cluster.md#tests)) | every row of all seven tensors bit for bit | pass |
| CFAR `fa_prob` outside (0, 1) refused by the schema at its key; `fa_prob_bits` encoding 0, 1, Inf, NaN or a value outside (0, 1) refused at the capacity step; values just inside accepted | refusal | `cfar.pfa_range` ([dsp_cfar](../reference/simulation/plugins/dsp_cfar.md#tests)) | pass | pass |
| CFAR with a training window larger than the map (operands swapped) and one +Inf cell: noise map against the host sum over nonzero mask entries with zero padding | host reference | `cfar.swapped_window` ([dsp_cfar](../reference/simulation/plugins/dsp_cfar.md#tests)) | +Inf where the Inf cell lies under a training cell, the exact sum elsewhere, never NaN | pass |
| The signal writer's `frames.jsonl` records sample rate, filter noise bandwidth, ADC step and noise power | another code path | `physics.pipeline.receiver_hw` ([signal_io](../reference/simulation/plugins/signal_io.md#tests)) | pass | pass |
| A clean PD run leaves `manifest.json` (`"complete":true`) in both writer directories and no `manifest.partial` | closed form | `physics.pipeline.pd` (`test_writers_mark_a_clean_run_complete`) ([signal_io](../reference/simulation/plugins/signal_io.md#tests)) | exactly two `manifest.json` files | pass |

## Not covered by any test

Each item is a gap that the linked page states.

- **Installed raster and run-context consumers.** No test builds an outside
  project against the installed SDK that exercises the complex raster contract
  or the run-context interface. `custom_cfar.build` builds the custom-CFAR
  example plug-in against the installed SDK.
- **Installed library consumers.** No test builds an outside project against
  the installed `cuRF::common` (C++ and CUDA consumers of the keyed RNG,
  the MatX generator among them), `cuRF::config` or `cuRF::validation`
  targets, and none runs `curf-run` or a plug-in from an
  installed SDK moved to another directory. The `rng.*`, `config.*`,
  `oracle_harness.*` and `composer.public` tests run the same code from the
  build tree ([tests README](../../tests/README.md#files-that-ctest-does-not-run)).
- **Executor across plug-in libraries.** No test runs a producer and a
  consumer stage from two separately built plug-ins through the executor, and
  none checks how the executor handles a CUDA error status that a model or
  stage returns at each point of a block (prepare, device and host execute,
  input and output readiness and use, publish, finish), next to a logical
  error status. `executor.*`
  covers the executor with stages built in one test.
- **Plug-in loader refusals.** No test loads plug-ins built with faulty
  manifest or registration entry points, with a private dependency reached
  through an absolute or a relative `RUNPATH` or through no `RUNPATH`, with an
  entry dependency, or with real and virtual CUDA architecture lists; none
  checks loader allocation failures or compiles the plug-in header as C.
  `curf_run.missing_plugin` covers a plug-in path that does not exist.
- **Reuse policies of built-in types.** No test checks the `ReusePolicy` that
  a built-in model or stage declares.
- **Antennas.** No ctest checks the `sinc` or `cos_n` built-in families, a
  table antenna's V field and outside value or a non-identity `pattern_to_body` against a
  closed form, and none checks the Swerling factor's distribution
  ([antennas](../explanation/simulation/physics/antenna-and-propagation.md#validated-range-and-results)).
- **Phase codes.** Frank and P1 through P3 lack direct radio phase-code tests.
  Zadoff–Chu has an independent modular oracle and checked SDK parity test
  ([radio](../reference/simulation/radio-library.md#tests)).
- **Receiver filter.** The filter's response is checked only up to
  $0.48 f_s$ ([receiver hardware](../explanation/simulation/physics/receiver-hardware.md#limits)).
- **FMCW stages.** `max_workspace_bytes` and the per-block chirp-selection
  refusals ([dsp_fmcw_fft](../reference/simulation/plugins/dsp_fmcw_fft.md#tests)).
- **Writers.** The manifest keys of either writer as a format,
  `manifest.json` after a re-arm, the `output_dir` path rules other than a
  relative path, the existing-directory refusal,
  `max_frame_bytes`, `max_metadata_bytes`, the detection writer's 16 KiB row
  bound and the refusal of a `presence` 0 map
  ([signal_io](../reference/simulation/plugins/signal_io.md#tests)).
- **Plug-in meshes.** No test binds a non-shipped mesh in the `hulls` or
  terrain `meshes` slots; the `wake.model.*` tests bind a test-only mesh to
  the `vessels` slot
  ([model author guide](../reference/simulation/plugins/model-slots.md)).
- **Sea-clutter Doppler centroid.** `sea_clutter.mechanism.doppler_centroid_cdop`
  checks the mechanism's C VV centroid against the reference Doppler model and
  prints the CDOP comparison without checking it; no measured mechanism
  centroid is quoted.
  `sea_clutter.mechanism_reference.doppler_model` and the semi-analytic width
  in `sea_clutter.mechanism.doppler_spectrum` are reported only, and the Bragg
  component looking at waves against the wind is reported only
  (`sea_clutter.sigma0_reference.local_frame`)
  ([sea clutter](../explanation/simulation/physics/sea-clutter.md#validated-range-and-results)).
- **Kelvin amplitude.** α = 0.407 is a fit on three benchmark hulls at one
  Froude number each (0.26–0.32); no hull outside the fit was held out, and no
  test checks the calibrated amplitude against measured wave cuts
  ([wake](../explanation/simulation/physics/wake.md#validated-range-and-results)).
- **Dark-wake depth.** No test compares the simulated dark-wake depth with
  measured SAR contrasts ([wake](../explanation/simulation/physics/wake.md#limits)).
- **Ship motion.** The Wigley RAOs against the Gerritsma experiment are a
  report with no pass criterion, and the ship-sea tests print no measured error
  except the Monte Carlo summary
  ([ship motion](../explanation/simulation/physics/ship-motion-and-ship-sea.md#validated-range-and-results)).
- **Re-arm refusals.** `session_rearm.refusals` does not exercise the refusals
  for a missing or second timeline, a stepped-FD or dechirped timeline, a
  changed pulse interval, an invalid target, a repeated scene, an incomplete
  range-Doppler CPI, invalid `DwellTargets` or `DwellChips` entries, the epoch
  range of a re-arm (a restage's is exercised) and the ID ranges, the
  pulse-compression device and capture checks, and a concurrent Session call.
  No test exercises a restage with a timeline that does not implement
  `ICollectionRestage` (the built-in timeline implements it), an invalid
  parameter entry, a failed restore of a model's parameters (the shipped models'
  restore fails only when host memory runs out), a stage that cannot be
  repartitioned, a final block whose model workspace does not fit, the scatter
  stage's polarization refusals after a steer, or the synthesize stage's
  refusals of another waveform family and of a form change outside fast time
  ([collection and re-arm](../how-to/simulation/plugins/support-rearm.md#refusals)).
- **Simulator rebuild reasons.** No test asserts the `last_dwell()` reasons
  "the first dwell starts away from setup()'s epoch with motion clocks pinned
  there", "the timing changed with explicit pulse times", "the transmitter
  platform gained or lost its trajectory" or "out of memory comparing the
  forward-scatter targets". `simulator.clutter.dwells_pd` checks that a first
  dwell started away from `config.epoch` with land clutter rebuilds, without its
  reason, and no test changes the timing of a configuration with explicit pulse
  times ([in place or rebuilt](../reference/simulation/embedded-dwells.md#in-place-or-rebuilt)).
- **Runner deadlines.** The 5-minute block and Session polling deadlines of
  `curf-run` are not exercised by a test ([CLI reference](../reference/simulation/cli.md#signals)).


## OptiX 9.0 native Spark compatibility

Qualification on November 17, 2026 used DGX Spark (aarch64, GB10 / sm_121), Ubuntu 24.04.4,
GCC 13.3, CUDA 13.0.88, driver 580.173.02, CMake 3.30.4, MatX 1.0.0, and CCCL 3.3.4.
The source baseline was the main branch of that date plus the OptiX 9.0 compatibility change. Dependencies were
installed in a private prefix; the driver and system packages were not changed. Native Python
tests used ARM wheels at the versions in the container lock; that lock's x86-64 wheel hashes
were not used as ARM qualification evidence and remain unchanged.

| Check | Result |
| --- | --- |
| Complete Release SDK and test build, architecture 121; SDK install | Passed |
| Existing `complex_scene.*` suite | 101 passed, including 68 GPU tests |
| Updated host and CUDA dependency smoke tests, run natively | 2 passed; OptiX initialization and device context exercised |
| Installed SDK metadata and CUDA plug-in smoke tests | 2 passed |
| External model (`radar-effects`) and stage (`custom-cfar`) builds against installed SDK | Both passed; install fixture passed |
| Installed PD, FMCW, bistatic, receiver-hardware, and custom-CFAR pipeline groups | All 5 passed |
| Existing SAR pipeline group | 13 cases passed; 20 FD-dependent cases failed with `FD geometry cannot be certified` |
| Existing terrain mesh-occlusion cases, using installed plug-in paths | 11 passed; `other_terrain`, `ridge`, and `materials_chain` failed on FD composition execution |
| Repository-wide `curf-format-check`; shell syntax check | Passed |
| clang-tidy 18 on the three changed production C++ files | Passed |
| Syntax compilation of the three changed tracing C++ files with OptiX 9.1 headers | Passed; this does not qualify execution on an R590 driver |

The tracing suite compares intersections with an independent double-precision reference and
checks PO/SBR against analytic and numerical references. No scientific assertion or tolerance
was changed. The 9.1-only pipeline fields are guarded; traversal depth is still supplied to
`optixPipelineSetStackSize` on 9.0. Both production OptiX IR programs were built with CUDA 13
and exercised on the R580 driver.

The FD restriction predates this change: compiling and running the unmodified
`src/common/include/curf/simulation/sar/fd_sar_support.hpp` from that baseline on ARM returns the same
`invalid_argument` / `FD geometry cannot be certified` result from `environment()`. That
function requires x86-64/SSE2; this compatibility change does not relax its checks. Full native
FD SAR and the affected integrated scene/terrain paths still require separate ARM scientific
qualification. A source build and passing ray-tracing tests do not establish full ARM profile
support.

To reproduce the principal checks with dependencies and test Python on the configured paths:

```bash
cmake -S <repo> -B <build> -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCURF_CUDA_ARCHITECTURES=121 -DCURF_BUILD_TESTS=ON \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PREFIX_PATH=<deps-prefix> \
  -DCURF_OPTIX_INCLUDE_DIR=<optix-9.0>/include -DCMAKE_INSTALL_PREFIX=<install-prefix>
cmake --build <build> --parallel 4
ctest --test-dir <build> -R '^complex_scene\.' --output-on-failure
ctest --test-dir <build> -R '^(sdk\.|custom_cfar\.|physics\.pipeline\.(pd|fmcw|sar|receiver_hw|bistatic)$)' --output-on-failure
cmake --build <build> --target curf-format-check
```

An installed plug-in path must not traverse `/tmp` or any other world-writable directory. Terrain checks in this qualification used the existing
test executables and cases with installed `.so` paths substituted for their build-tree paths;
the build directory was under `/tmp` and the installed SDK was under the trusted checkout.

The complete suite (794 entries at the time; 996 as the repository now stands), x86-64
execution, an x86-64 container rebuild, the ship and boat cases (which then read meshes outside
the repository), and a same-host 9.1-to-9.0 output comparison were not qualified in this run. The R580
driver rejects OptiX 9.1's ABI, so no 9.1 execution baseline is claimed.


## ARM64 SAR compatibility

This qualification precedes the Stage 1 architecture refactor. It starts from
the main branch with OptiX 9.0 support merged, retaining the native
layout, scientific formulas and supported profiles. Authoring-rounding and
test-fixture corrections are described below. The OptiX 9.0 section above records the earlier x86-only FD guard; this section
supersedes that platform restriction.

### Environment and implementation

Native ARM64 DGX Spark GB10, NVIDIA driver 580.173.02, CUDA 13.0.88,
GCC 13.3, Release, sm_121, MatX 1.0.0, CCCL 3.3.4 and OptiX 9.0. Tests and
receiver hardware are enabled. Dependencies remain isolated; no driver or
system package upgrade was performed for this qualification. The SDK metadata
revision label is `arm-sar-qualification`.

`fd_sar::environment()` retains the GCC 13/strict IEEE binary64 checks and the
existing x86 MXCSR checks. ARM64 now reads FPCR and rejects non-nearest rounding,
flush-to-zero input/output modes, and alternative handling. It changes no
floating-point controls. See the
[Arm FPCR register reference](https://support.arm.com/documentation/102807/0001/AArch64-System-registers/AArch64-Generic-System-Control-registers-summary/FPCR--Floating-point-Control-Register)
and [GCC 13 AArch64 arithmetic options](https://gcc.gnu.org/onlinedocs/gcc-13.1.0/gcc/AArch64-Options.html).
No interval expression, geometry law, kernel or numerical threshold changes.
Rebuild the native SDK and SAR plug-ins from source: the environment guard is
inline in a public header, so an older ARM binary retains its old refusal.
There is no public type-layout or plug-in ABI change in this compatibility fix.

### Independent checks

- `core.fd_sar_environment`: the qualified host rejects six hardware control
  modes and all three non-nearest `fenv` modes, preserves the controls and
  preserves output arguments after refusal. Older ARM cores with RES0 optional
  FPCR fields test every implemented mode, including the mandatory rounding/FZ
  controls. The test restores both the C floating-point environment and the
  hardware control register (including x87 state when run on x86).
- `core.fd_sar_intervals`: 15,031 cases. Python exact rational arithmetic checks
  interval extrema for add/subtract/multiply/divide/square and verifies square
  roots by squaring their bounds. Inputs include subnormals, signed zero,
  cancellation, exponent gaps, invalid intervals, nonfinite values and overflow.
  A separate 160-digit Decimal reference checks 480 monostatic/bistatic Doppler
  and residual-delay cases, including large coordinate origins and points at
  the SRP. Its delay reference subtracts high-precision ranges directly, rather
  than reusing the implementation's difference-of-squares algorithm.
- The unchanged SAR physics suite passes all 33 cases: radar-equation peak
  amplitudes, focusing/resolution, FD/TD agreement, interpolation error bounds,
  block invariance and large-batch/direct-sum agreement. The existing ship-motion
  pipeline group passes.

### Mesh asset policy and portable coverage

At the time of this qualification the ship and boat cases read meshes that were outside the
repository and are not distributed; they were not required for core ARM qualification, and
their cases were skipped. Those cases now read the tug or the container feeder
(`examples/simulation/assets/boat/`, `examples/simulation/assets/feeder/`), which are in the repository, so no case skips for a
missing mesh; they have not been run on ARM. Repository-owned procedural
boxes, plates, spheres and corner reflectors already exercise OBJ ingest,
OptiX tracing, PO/SBR evaluation and installed SAR pipelines. The generated
container-yard OBJ also exercises material assignments and the installed SBR
pipeline. See [portable mesh coverage](../../tests/README.md#skipped-tests) for the
test groups and their assertions.

The 76 cases that were skipped in this run for a missing mesh are not qualified by it. The
cases on meshes of more than 100,000 triangles among them have since been removed with the
meshes; the others run on the tug or the feeder. Portable large-mesh coverage should use deterministic
subdivided geometry and independent expectations. No new scale or composite fixture
is claimed by this documentation update.

### Comparison with the source baseline

The source baseline is the main branch with OptiX 9.0 support merged.
Its native Spark run completed 340 of 794 CTest entries before
being interrupted to free the GPU for this compatibility qualification. It was
not a complete passing baseline: FD-dependent paths refused the x86-only
geometry guard and native test portability failures were recorded separately.

Compare the saved stationary and moving point-target time-domain SAR collections
from that baseline with the corresponding compatibility-run collections:
**424 scientific tensor files, 125,264 bytes, all byte-identical**, including
signal/carrier data, waveform/history/reference tensors and complex image data.
FD simulation cannot provide a successful pre-change ARM output comparison
because its environment guard refused execution; the independent interval
oracle and existing SAR physics checks provide its qualification evidence.

### Test portability corrections

Native qualification exposed four test portability assumptions. Production
physics, scientific test tolerances and the committed mesh geometry remain
unchanged:

- Model planning now expects the reported limiting shared-DRAM budget on an
  integrated GPU and the device budget on a discrete GPU. It additionally checks
  that device demand exceeds its allowance and that the exact byte shortfall
  matches the reported requirements.
- The forward-scatter reference uses the analytic small-argument Airy series
  near zero. At 180 degrees ARM's extended-precision pi can leave a tiny
  residual argument; dividing a quadrature cancellation residual by that
  argument spoiled the reference. The omitted amplitude term is below
  `1.1e-52` for the selected interval. The production law and tolerances remain
  unchanged.
- The clean-sea X-band host reference now uses the production strict-math
  target's separate multiply/add rounding. Its exact factor-identity assertions
  otherwise varied with FMA contraction in repeated inline evaluations on ARM.

- The diffuse-yard asset freshness test used byte equality for regenerated
  floating-point vertices. NumPy matrix multiplication may use different BLAS
  reductions/FMA on ARM and x86. Among 2,520 vertices, 66 coordinate words
  differed by at most `3.552713678800501e-15 m`. The test now compares vertex
  coordinates with a bound of eight binary64 ulps at the 25 m scene scale
  (`2.842170943040401e-14 m`), accounting for rotation/translation rounding.
  Vertex counts/order, faces, material labels and all other lines remain exact;
  material JSON remains byte-exact. No committed asset is regenerated or
  changed. All three asset checks pass. See
  [NumPy matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)
  for its use of optimized BLAS implementations.

### Scenario/runtime rounding agreement

The rural scene-SBR no-bounce control exposed a production authoring mismatch:
GCC's default ARM FMA contraction evaluated `position + velocity * time` in the
scenario expander differently from the simulator's strict platform evaluation.
Thirteen of 352 near-broadside pulse declarations fell outside the certified
Doppler interval for the actual platform poses. The same declarations all fit
intervals computed from fused poses, confirming the cause. Compile
`src/simulator/scenario/src/radar.cpp` with `-ffp-contract=off` to match the simulator. This
changes generated declarations to describe the existing simulation geometry;
no physical law, interval bound or runtime platform arithmetic changes.

The public scenario-expansion regression exercises all 352 pulses of that
trajectory. It fails at those 13 pulses before the fix and passes afterward.
The test itself uses the production strict-math compile requirements.

The rural ground-bounce smoke fixture also had an undersized terrain domain:
its required surface patch reached x=-390 m outside the raster's x=-256 m edge,
producing 131,784 nonfinite samples. Expand that fixture's terrain to 1024 m
centered at the origin, retaining its 320 m clutter region, resolution and
objects. The finite-domain rejection remains unchanged. This fixture correction
changes its procedural terrain realization; no prior passing image comparison
is claimed for that invalid configuration.

### CUDA graph compatibility

The unchanged baseline also fails generated-timing session re-arm and
independent-conformance graph capture on this Spark environment. A CUDA-call
trace identifies `cudaStreamGetDevice` returning capture-unsupported (900),
which invalidates the graph (901). A standalone probe reproduces this for both
the runtime query and `cuStreamGetDevice`, while querying the stream's context
and its device succeeds under both global and thread-local capture.

An accepted fix on the main branch addresses this.
It checks capture status before asking for a stream's device. During capture,
callers must supply the correct device, as documented by the upstream SDK;
the stream's actual device is checked outside capture. The ARM64 compatibility
change retains that implementation and its public contract unchanged, without an additional core
CUDA-driver dependency or a competing device-query implementation.

`core.stream_capture` adds qualification of raw lease-use registration and
borrowing during capture, explicit refusal of capture-time allocation,
out-of-range declared-device rejection, caller-context preservation and the
bytes written by a real graph replay. Fresh multi-GPU execution is not claimed.
The upstream lifetime test also covers raw-handle capture with device and pinned
storage. After rebuilding and installing the merged-main SDK, all 31 affected entries
pass, including the corrected foam fixture. This qualifies the merged sources plus the
fixture patch recorded below; the earlier 30-entry pass predates upstream.

The unchanged baseline also reproduces the ocean-surface fold-over residual
`0.00142949557620481 m` against the existing `0.001 m` limit. This is recorded as
a pre-existing numerical failure; it is not explained away as an ARM tolerance
change. An isolated diagnostic locates the worst five-step point at (-66, 219.5) m;
the independent host reference reproduces its exact residual and converges to
`7.6933274698146552e-7 m` after six steps. A diagnostic-only six-step build passes
the full 16,777,216-point stress case with maximum residual
`3.89951956531577e-6 m`, and passes the existing independent inversion checks.
Production then remained at five steps; it has since moved to six Newton steps, which bring
that point's residual below the gate; the 1 mm accuracy requirement is unchanged.

### Regression qualification

The repository `curf-format-check` and full `curf-tidy-check` targets pass.
Ruff passes for the new oracle and changed asset test. Targeted clang-tidy checks
of the changed existing tests report existing style/narrowing warnings; no
claim of a warning-free test tree is made.

The installed `curf-run` and all shared libraries/plug-ins pass `ldd -r`:
34 unique executables/libraries, no missing dependencies or unresolved symbols,
using the isolated dependency environment recorded above. Out-of-tree
radar-effects model and custom-CFAR stage plug-ins build against the installed
SDK; their applicable runtime groups are included in the full suite.

The initial 796-entry run completed 553 entries before interruption to prioritize
failure diagnosis: 544 passed, seven failed, one timed out and one external-asset
entry skipped. The in-flight Doppler-spectrum entry was interrupted and is not
qualified. A new core capture regression brings the suite to 797 entries.
The subsequent remaining-entry batch completed 244 entries: 227 passed, seven
failed and ten skipped. That batch used frozen pre-merge binaries;
its results must not be represented as a complete run of the newer
merged source. The seven failures comprise three timeouts (wake-film axis,
clean-sea C-band identity and Kelvin upstream), the foam fixture, two entries
reporting the same reflectivity host/device mismatch, and ground-clutter power.
The reflectivity discrepancy is `4.04355146016705e-14` against `1e-14`; the
clutter power discrepancy is `-0.9847697190217009 dB` against the existing
`+/-0.5 dB` gate. Neither threshold has been relaxed. The ground-clutter discrepancy was since traced to the
example reference's echo support and fixed; the original seed now gives +0.021 dB.

After rebuilding and installing the merged sources plus the foam fixture patch, all 31
affected entries pass. This includes the core capture and upstream lifetime
checks, all ten conformance entries, six session re-arm modes, scenario
expansion, SAR, ship motion, generated complex scenes and rural scene SBR.
The original foam test also fails on unchanged baseline binaries: its flat
surface declares positive resolved-slope variance, enabling slope weighting
with zero local slope, although its count expectation assumes uniform ambient
probability. The corrected fixture excludes resolved spectral energy at its
patch cutoff while retaining unresolved energy and positive ambient breaker
probability. It preserves the combined ambient/foam formula, all production
code and the four-standard-error criterion, and adds a zero-foam control.
The corrected test passes.

Two Doppler cases and the three timeouts are queued with larger wall-clock
budgets, retaining the same executables, input data, sample counts and scientific
assertions. Results are pending; no successful full ARM suite is claimed.
A CI pipeline qualifies the pushed revision for lint, build and quick
checks; it does not qualify the later local fixture or ARM CI-selection commits.

### Subsequent ARM follow-up

The pending status above is historical: the ARM64 compatibility work and Stage 1
were later merged. A later ARM follow-up on top of the DSP integration was
qualified separately. Its five long
cases pass with their original environments and assertions; dedicated fixes
address parity-test arithmetic flags, installed plug-in build-tool assumptions,
clutter-reference echo support and measured ARM outer timeouts. Ocean inversion
accuracy was a separate failure, since resolved by six Newton steps.
