<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# radio

## Purpose

`radio` is a shared library, not a plug-in. It holds the radio-side code
that several plug-ins and any extension share: array geometry reading, named
phase-code generation, stepped-FM and FMCW ramp laws and schedules, helpers that
read a timeline, waveform or array only through the public model interfaces, the
amplitude windows (tapers), the checks and prepare lifecycle that every receiver
effect uses, receive gate and blank intervals, JSON serialization of block
headers, and the device-callable antenna, propagation and ramp-phase math. It
registers no stage or model and has no CUDA kernels of its own.

The library is `<install-prefix>/lib/libcurf_radio.so`, with headers in
`<install-prefix>/include/curf/radio/` and the CMake target
`cuRF::radio`. It depends on `cuRF::contracts` and
`cuRF::runtime`. The physics that uses these functions is on
[physics/antenna-and-propagation.md](../../explanation/simulation/physics/antenna-and-propagation.md)
(patterns, propagation, direct path),
[physics/waveforms-and-processing.md](../../explanation/simulation/physics/waveforms-and-processing.md)
(steering phase, with [dsp_beamforming](plugins/dsp_beamforming.md)) and
[physics/receiver-hardware.md](../../explanation/simulation/physics/receiver-hardware.md) (receive gate,
blank, receiver-effect lifecycle). This page lists the public API.

## What it registers

None. The library has no plug-in entry point. `curf-run --list --plugin
<install-prefix>/lib/libcurf_radio.so.0.1.0` fails with
`$.plugins: plug-in manifest entry point is missing`; the unversioned
`libcurf_radio.so` is a symbolic link, which the plug-in loader
refuses. Plug-ins that link it: [simulation](plugins/simulation.md),
[dsp_pc_rd](plugins/dsp_pc_rd.md), [dsp_fmcw_fft](plugins/dsp_fmcw_fft.md),
[dsp_beamforming](plugins/dsp_beamforming.md), [signal_io](plugins/signal_io.md) and
[receiver_hw](plugins/receiver_hw.md). The private source-build library `curf_dsp` links the separate `taper` library instead.

## Inputs and outputs

None: there are no ports. The API is host C++ (namespace `curf::radio`) plus
header-only host/device inline functions. All functions return `Status`; on
failure their outputs are left unchanged unless stated.

### Public API

All declarations below are in `<install-prefix>/include/curf/radio/`; the
sources are in `src/simulation/radio/src/`.

| Header | Declarations | Behavior |
| --- | --- | --- |
| `definitions.hpp` | `ScalarPatternFamily` {isotropic, gaussian, sinc, cos_n}; `receive_element_offsets` | `receive_element_offsets` reads the body-frame receive element offsets (m) of an `IArrayGeometry` on the host. It requires 1 to `maximum_elements` elements, pattern id 0 for every element, identity beam-0 channel weights `[E, E]`, and offsets that are finite and fit `f32`; it returns `not_supported` for a larger count, a nonzero pattern id or non-identity weights, so a provider's element patterns or combining are never silently dropped. |
| `phase_codes.hpp` | `PhaseCodeFamily` {barker, frank, p1, p2, p3, p4, zadoff_chu}; `generate_phase_code_chips` | Generates `chip_count` complex chips (`c128`, dimensionless) in transmit order. Barker accepts 2, 3, 4, 5, 7, 11, 13. Frank, P1 and P2 need a square count and P2 an even square side. Zadoff-Chu needs gcd(\|sequence_index\|, chip_count) = 1. `maximum_output_bytes` bounds the payload (`work_limit` beyond it). Non-Barker chips are $\cos\varphi + j\sin\varphi$, with no normalization. Zadoff–Chu reduces the integer phase numerator modulo twice the chip count before computing the sine and cosine. |
| `stepped_fm.hpp` | `SteppedFmDefinition`; `prepare_stepped_fm` | Resolves a time-domain stepped-FM law on the host: step frequencies $f_j = (f_0 + j\,\Delta f) + f_{\text{offset}}$ (Hz, each within $\pm f_s/2$), step edges $e_j = j n / f_s$ with $n$ = `round(step_duration * sample_rate)` samples per step (ties to even), and the total sample count. Phase resets at every step. Requires round-to-nearest. |
| `fmcw_timeline.hpp` | `FmcwChirpSpec`, `FmcwChirp`, `prepare_fmcw_chirp`; `FmcwScheduleSpec`, `FmcwSchedule`, `prepare_fmcw_schedule`, `fmcw_ramp_start`, `fmcw_ramp_gap` | Resolves an up, down or sampled-triangle sweep into one or two ramp phase laws and the ramp support, and places declared ramp ids in time: sawtooth ramps every interval, or up/down pairs whose down ramp starts one support after its up ramp. `fmcw_ramp_gap` returns the LO start minus the source start from the integer lag and pair parity. |
| `fmcw_phase.cuh` | host/device inline functions | Evaluate the FMCW local modulation frequency and phase laws (for example `fmcw_modulation_frequency_hz`), keeping fractional cycles exact in large products. The RF carrier is not included. |
| `processing.hpp` | `checked_description`; `TimelineRows`, `timeline_rows`; `TransmitRows`; `maximum_history`; `nominal_carrier`; `PdProcessingAxes`, `pd_processing_axes`; `array_geometry`; `rotate_array_offset` | Helpers over `ITimeline`, `IWaveform` and `IArrayGeometry` that work for any implementation, including one from another plug-in. `checked_description` validates a timeline description. `timeline_rows` copies the nominal receive times and transmission ids of a bounded timeline. `maximum_history` is the largest `transmit_history` row count of any block of the given size. `nominal_carrier` is the carrier of the first window's nominal transmission. `pd_processing_axes` derives the matched-filter length, compressed shape and range, Doppler and velocity axes for a PD CPI (the formulas are on [dsp_pc_rd](plugins/dsp_pc_rd.md)). `array_geometry` reads the receive element offsets and the transmit antenna offsets. `rotate_array_offset` rotates a body offset into scene axes with a unit quaternion `[w, x, y, z]`. |
| `taper.hpp` | `Taper`, `check_taper`, `taper_family`, `taper_weights`, `check_taper_length`, `kMaxTaperNbar` (1000), `kMaxTaperBeta` (700) | FP64 window weights from the imported processing generator, following `scipy.signal.windows` with `sym=True` for `none`, `rectangular`, `hann`, `hamming`, `blackman` (imported floating-point endpoints retained), `blackman_harris`, `taylor` (nbar, sidelobe_db), `chebyshev` (sidelobe_db) and `kaiser` (beta), and `custom` coefficients (finite, not all zero, one per sample) applied as given, with the record of family, parameters, coherent gain $\sum w/N$ and noise-equivalent bandwidth $N\sum w^2/(\sum w)^2$ (NaN when $\sum w = 0$). Weights are not gain-normalized. `check_taper_length` refuses a `custom` taper whose coefficient count differs from the length a stage applies it over, with the message `<context>: the custom window has C coefficients; it needs N`. The PD stages, the FMCW FFT stages and the SAR image stage take their windows from `taper_weights`. Chebyshev costs $O(N^2)$ host time, Taylor $O(\text{nbar}^2 + N\,\text{nbar})$. |
| `taper_schema.hpp` | `taper_schema`, `read_taper` | Header-only configuration schema of a taper (a tagged object on `family`, each family admitting only its own keys; `taper_schema(description, with_none)` includes or leaves out `none`) and its reader, with the defaults taylor `nbar` 4 and `sidelobe_db` 35 (greater than 0), chebyshev `sidelobe_db` 60 (greater than 0), kaiser `beta` 6 (0 to 700), and `custom` `coefficients` required (at least one number). Stages include it in their own parameter schema. |
| `receiver_effect.hpp` | domain masks (`kTimeDomains`, `kReceiveDomains`), `check_noise_power`, `check_description`, `nominal_rows`, `disjoint_views`, `disjoint_bytes`, `check_effect_call`, `copy_signal`, `check_run_context`, `ReceiverEffectBase` | The checks and lifecycle shared by receiver effects (`IReceiverEffect`): domain masks, description and call checks (stream, run, identities, `c64` `[channel, window, sample]` CUDA storage, aliasing), the nominal transmission id of each window (up to 512 windows), and a prepare lifecycle that checks the run context, runs the effect's storage setup and kernel warm-up on the runtime's setup stream and waits for it. The `receiver_hw` effects derive from `ReceiverEffectBase`. |
| `receive_control.hpp` | `ReceiveControlValues`, `receive_sample_time`, `receive_gate_open`, `receive_hard_blanked` | Receive gate (closed gate removes incident signal only) and hard-blank intervals as host/device functions. Intervals are half-open $[t_{\text{begin}}, t_{\text{end}})$ in seconds from the receive-window reference; the blank list must be sorted and disjoint; sample time is `axis0 + sample * axis_step` as a separate multiply and add. |
| `record_json.hpp` | `JsonBuffer`, `block_header_json`, `signal_header_json`, `signal_description_json`, `receive_controls_json`, `contract_json` | Bounded JSON builder over a caller buffer and the serializers the writers share, so signal, detection and block writers record headers with one field order (declaration order, reserved bytes included). Doubles use 17 significant digits. An overflow clears `valid`. |
| `scalar_antenna_math.cuh` | namespace `radio::scalar`: `Quat`, `compose`, `rotate`, `polarization_basis`, `sinc_pi`, `voltage` | Quaternion composition and rotation, the H/V polarization basis for a direction, and the signed scalar voltage pattern of the built-in antenna (isotropic, Gaussian with full half-power widths, sinc with first-null widths, `cos_n` with voltage exponents; zero for local $x \le 0$ except isotropic). A negative sidelobe is a phase reversal. |
| `propagation_math.cuh` | namespace `radio::propagation`: `distance`, `length_difference`, `with_aperture`, `steering_cycles` | Distance, path difference as a difference-of-squares quotient, receive aperture $\lambda/\sqrt{4\pi}$ applied to a voltage, and plane-wave steering phase in cycles, $f_c/c_0\,\mathbf{u}\cdot\mathbf{r}$. |
| `direct_path_math.cuh` | namespace `radio::direct`: `field_voltage` | Free-space direct-path (transmitter to receiver) voltage from Friis: $\sqrt{P_t/L}\,\lambda/(4\pi R)$ times the signed antenna voltage product. |

## Parameters

None.

## How to enable

Link the target from an extension's CMake after the SDK is installed:

```cmake
find_package(cuRF CONFIG REQUIRED)
add_executable(radio_check main.cpp)
target_link_libraries(radio_check PRIVATE cuRF::radio)
```

Configure with `-DCMAKE_PREFIX_PATH="<dependencies-prefix>;<install-prefix>"`.
A program that includes `curf/simulation/radio/phase_codes.hpp` and
`curf/signal/taper.hpp` and calls `radio::generate_phase_code_chips` and
`radio::taper_weights` was configured, built and run with this snippet against
the installed SDK; both calls returned success. A plug-in links it the same way
(`curf_add_plugin(... LINK_LIBRARIES cuRF::radio)`, see
[Package a plugin](../../how-to/simulation/plugins/package-a-plugin.md)). No configuration key loads it: there is
nothing to enable in a pipeline file.

## Cost and memory

The functions run on the host during setup and allocate with `std::vector`
(returning `out_of_memory` instead of throwing). Nothing here launches kernels
or waits for the GPU, except `ReceiverEffectBase::prepare`, which waits for its
own setup stream. The header-only math is inlined into the including kernels.

## Limits

- The array reader supports at most the caller's `maximum_elements` (the
  beamformer passes 64), requires pattern id 0 and identity channel weights,
  and holds offsets as `f32`.
- Named phase codes are limited to the families and counts listed above.
- `pd_processing_axes` accepts only a bounded fast-time timeline with at least
  two windows and a pulsed waveform (not ideal frequency-domain or FMCW) whose
  whole support fits the receive window.
- Tapers are the ten families above; `nbar` is at most 1000 and `beta` at most
  700 so setup stays finite and bounded.
- Receiver effects must act on `c64` signals in sqrt(W) units with at most 512
  windows per block (`kMaximumEffectWindows`) for the per-window tables they pass
  to kernels by value.
- The stepped-FM and triangle laws require the round-to-nearest floating-point
  mode; they check it and do not set it. The library is built without fast math
  and without FMA contraction so the phase laws round as specified.
- The library's soname is `libcurf_radio.so.1`. The `.cuh` math
  headers are meant for device code compiled with CUDA.

## Tests

`cpi_windows.records` tests the taper functions directly. The other tests
below reach the library's functions through the plug-ins that call them (call
sites in `src/simulator/plugins/simulation`, `src/signal/pulse_doppler`, `src/simulator/plugins/dsp_pc_rd`,
`src/simulator/plugins/dsp_beamforming`, `src/simulator/plugins/dsp_fmcw_fft` and `src/simulator/plugins/receiver_hw`). Not reached by any
registered test: the Frank, P1, P2 and P3 phase-code families.

| Test | Functions exercised |
| --- | --- |
| `cpi_windows.records` | `taper_weights`, `check_taper`, `taper_family`, `check_taper_length` and the contract's record validation, on the host: `blackman` weights within 1e-15 of $0.42 - 0.5\cos\theta + 0.08\cos 2\theta$ and endpoints no smaller than -1e-15 for N = 4, 5, 13, 64 and 1000, coherent gain $0.42(N-1)/N$ within 1e-14, one sample $[1]$; `custom` weights equal to the coefficients, exact gains, a zero-sum list giving coherent gain 0 and NaN noise-equivalent bandwidth (accepted by the contract); refusals of missing, empty, nonfinite, all-zero and wrong-length coefficients, coefficients on a named family, another family's parameter on `custom`, and a family past `custom`. |
| `cpi_windows.weights` | `taper_weights` and its record for every family, through the pulse-compression and range-Doppler cores, against SciPy FP64 values. |
| `cpi_windows.fmcw` | `taper_weights` through the FMCW FFT stages: written records equal the PD cores' records for the same family and length. |
| `cpi_windows.errors` | The taper schema refusals (unknown family, keys of another family, out-of-range parameters) and `check_taper_length` for both PD stages. |
| `session_rearm.codes`, `session_rearm.codes_taper` | `generate_phase_code_chips` for the named Barker-13 code and the named P4 polyphase base code, through the simulation waveform model; the codes replaced at re-arm are given as explicit chips and do not pass through it. `codes_taper` adds `taper_weights` for a Hann range taper. |
| `receiver_hw.*` (23 checks, see [receiver_hw](plugins/receiver_hw.md)) | `ReceiverEffectBase` lifecycle, `check_description` and `check_effect_call` through the three receiver-hardware effects. |
| `dsp_unification.zadoff_chu` | Odd and even lengths, extreme signed roots, a modular phase oracle and bitwise parity with the checked SDK. |
| `physics.pipeline.pd`, `physics.pipeline.fmcw` | `pd_processing_axes`, `array_geometry`, the FMCW ramp laws and the antenna and propagation math through the simulation and processing plug-ins. |
