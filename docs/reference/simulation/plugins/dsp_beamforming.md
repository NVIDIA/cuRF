<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_beamforming

## Purpose

`dsp_beamforming` registers one stage, `curf.dsp_beamforming.beamforming`. It combines
the receive channels of a pulse-by-range array into one beam by applying a
fixed phase-steering vector. The look direction is set in the platform body
frame. It runs on the GPU, and the same stage serves pulse-Doppler and FMCW
chains.

The plug-in file is `<install-prefix>/lib/curf/plugins/libcurf_dsp_beamforming_plugin.so`.
The stage uses the installed [checked beamforming API](../../core/beamforming.md).

## Algorithm

The input is `X[c, p, s]`: receive element $c$ ($E$ elements), pulse or chirp
$p$ ($P$ per block), range sample $s$. The stage forms one beam:

```math
Y[p,s] = \sum_{c=0}^{E-1} \overline{W_c}\, X[c,p,s]
```

with the weights computed once at configuration:

```math
W_c = g\; e^{\,\sigma\, j\, 2\pi\, \frac{f_c}{c_0}\, (\mathbf{u}\cdot\mathbf{r}_c)}, \qquad
\mathbf{u} = (\cos\theta_e\cos\theta_a,\; \cos\theta_e\sin\theta_a,\; \sin\theta_e), \qquad
g = \begin{cases} 1/\sqrt{E} & \text{unit\_noise} \\ 1 & \text{none} \end{cases}
```

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $X[c,p,s]$ | complex input sample | sqrt(W) |
| $W_c$ | unconjugated steering weight of element $c$ | dimensionless |
| $\mathbf{r}_c$ | receive element offset from the array model, body frame (x forward, y lateral, z up) | m |
| $\mathbf{u}$ | unit look direction, body frame | dimensionless |
| $\theta_a$ | `azimuth_rad`, from +x toward +y | rad |
| $\theta_e$ | `elevation_rad`, above the x-y plane | rad |
| $f_c$ | steering carrier of the timeline (see below) | Hz |
| $c_0$ | speed of light | m/s |
| $\sigma$ | $+1$ for a pulsed (fast-time) timeline, $-1$ for a dechirped (FMCW) timeline | none |
| $g$ | weight gain from `normalization` | none |

The sign $\sigma$ matches the phase the array sees from direction $\mathbf{u}$: a received pulsed plane wave has phase
$e^{+j2\pi (f_c/c_0)\,\mathbf{u}\cdot\mathbf{r}_c}$ and a dechirped beat has the
opposite sign. A far-field return from exactly $\mathbf{u}$ adds in phase.

Noise and gain. With `unit_noise`, independent noise of power $\sigma_n^2$ per
channel gives the same power $\sigma_n^2$ in the beam, and an equal, perfectly
aligned return on all $E$ channels gains amplitude $\sqrt{E}$ (power $E$). With
`none` the amplitude gain is $E$ and independent noise power grows by $E$.

Steering carrier $f_c$ is `radio::nominal_carrier` (`radio`)
applied to the bound timeline: it returns the `carrier_hz` that the timeline
reports for the first window's nominal transmission. The shipped timeline
(`Timeline::carrier` in `src/simulator/plugins/simulation/radio/timeline.cpp`) reports the
timeline carrier for a pulsed timeline, and the RF frequency of that ramp at the
middle ADC sample for a dechirped one. One carrier is used for every pulse or chirp. This is
narrowband phase steering: it does not apply a time delay, so it does not
remove the beam squint of a wideband signal or any chirp-dependent delay.

Implementation: the weights are built in `Stage::describe` in
`src/simulator/plugins/dsp_beamforming/src/stage_beamforming.cu`, rounded to `f32`
and uploaded once in `prepare`. The stage calls `curf_beamform` directly on
the runtime block views. The single-beam CUDA kernel sums in fixed channel
order for every pulse and range sample. The result, including the residue at
deep spatial nulls, is bit-identical across pulse partitions.

## What it registers

| Type name | Kind | Interface |
| --- | --- | --- |
| `curf.dsp_beamforming.beamforming` | stage | stage (`IStage`, with `IStagePlanning` and `IStageCapacity`) |

Models bound to the stage (both required):

| Slot | Interface | Version | Use |
| --- | --- | --- | --- |
| `array` | `IArrayGeometry` | 1.0 | receive element offsets $\mathbf{r}_c$ |
| `timeline` | `ITimeline` | 1.0 | domain, carrier, pulse axis |

The stage's reuse policy is `gpu_complete`.

## Inputs and outputs

| Port | Direction | Contract | Required |
| --- | --- | --- | --- |
| `array_in` | input | `PulseArrayBlock` (id 9, version 1.0) | yes |
| `array_out` | output | `PulseArrayBlock` (id 9, version 1.0) | yes |

Input data is `c64` `[E, P, S]` on the GPU, with `E` equal to the number of
receive elements of the array model. Output data is `c64` `[1, P, S]`. The map
axes (`MapAxes`) of the input port and the `range_taper` record of the block
are passed through, because one beam keeps the pulse and range bins. The input
block header must equal the execution context's header (apart from the contract
field), or the stage fails with `Beamforming Stage full input/context identity
differs`.

A block may have fewer pulses than the pulse axis (a shorter last block). The
stage processes and publishes that block's pulses directly.

## Parameters

From `curf-run --describe curf.dsp_beamforming.beamforming`. Defaults and checks come
from `src/simulator/plugins/dsp_beamforming/src/stage_beamforming.cu` (`describe`).
All keys are optional and no other keys are accepted.

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `azimuth_rad` | number | rad | 0 | finite | Look azimuth in the body frame, measured from +x toward +y. |
| `elevation_rad` | number | rad | 0 | finite, magnitude at most $\pi/2$ (1.5707963267948966) | Look elevation above the body x-y plane. |
| `normalization` | string | none | `unit_noise` | `unit_noise`, `none` | `unit_noise` scales each weight by $1/\sqrt{E}$; `none` leaves unit-magnitude weights. |

Composition-time requirements on the bound models (checked in `describe`):

- The array must have 1 to 64 receive elements, every element offset finite and
  representable in `f32`, pattern id 0, and identity beam-0 channel weights
  (`radio::array_geometry`, `src/simulation/radio/src/processing.cpp`).
- The timeline domain must be `fast_time` or `dechirped`, bounded, with one
  carrier for every pulse (`constant_carrier`).
- The input capacity's first axis must equal $E$, its dtype must be `c64`, and
  its window count must not exceed $\min(\text{planned windows}, 512)$.
- All axes must be nonzero and fit a signed 32-bit index.

## How to enable

Bind an array model to the schedule stage, put the beamformer between pulse
compression (or the FMCW range FFT) and the Doppler stage, and bind the same
array and timeline models to it. The pipeline
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array.yaml` does this for
four receive elements; the relevant parts are:

```yaml
models:
  array:
    type: curf.simulation.scene.array
    params:
      rx_offsets_body_m:
      - [0, 0.0, 0]
      - [0, 0.0019467042727272727, 0]
      - [0, 0.0038934085454545454, 0]
      - [0, 0.005840112818181818, 0]
stages:
  pd_schedule:
    type: curf.simulation.stage.schedule
    models: {timeline: pd_timing, platform: platform, array: array}
  beamform:
    type: curf.dsp_beamforming.beamforming
    models: {array: array, timeline: pd_timing}
    params: {azimuth_rad: 0.5235987755982988, elevation_rad: 0, normalization: unit_noise}
flows:
- [compress.array_out, beamform.array_in]
- [beamform.array_out, doppler.array_in]
```

Validate:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_beamforming_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

The output is `{"valid":true}`. The FMCW example
`examples/simulation/scenarios/fmcw/point-target/pipeline-rdm.yaml` places the same
stage between `curf.dsp_fmcw_fft.range_fft` and `curf.dsp_fmcw_fft.doppler_fft` (the
plug-in set there is simulation, `dsp_fmcw_fft`, `dsp_beamforming`, `dsp_cfar`
and `signal_io`; it also validates). The PD range-Doppler stage is configured for a single-channel
`[1, P, R]` input (`rd_config_` in `src/simulator/plugins/dsp_pc_rd/src/stage_pc_rd.cu`),
so a multichannel PD chain needs this stage (or an equivalent) before it.

Scenario files add the stage the same way in PD (`src/simulator/scenario/src/pd.cpp`)
and FMCW (`src/simulator/scenario/src/fmcw.cpp`): when `radar.array` is set, the
generated pipeline contains the stage (in FMCW only with one transmit antenna: with
several, the scenario writes the raw signal and stops at the range FFT, and refuses
`processing.beam`), named `beam`, between pulse
compression and range-Doppler (PD) or between the range FFT and the Doppler FFT
(FMCW), with `azimuth_rad: 0`, `elevation_rad: 0` and
`normalization: unit_noise`; `processing.beam` overrides those keys.
`processing.beam` without `radar.array` is refused with
`beamforming requires radar.array`.

## Cost and memory

The only private device allocation is the steering vector of $E$ `c64`
elements, which the stage reports to the memory planner. The runtime owns
the input and output blocks. Each block costs $O(E P S)$ operations for $P$
pulses and $S$ range samples, and the stage accepts any block of 1 to $P$
windows.

## Limits

- One beam per stage instance. For several look directions, use several
  instances, each with its own array and timeline bindings.
- Narrowband phase steering at one carrier only (see Algorithm). There is no
  time-delay beamforming, near-field focusing, amplitude taper, element
  calibration or adaptive weighting.
- At most 64 receive elements. The stage's internal pulse axis is
  $\min(\text{planned windows}, 512)$ whatever the block size, so a block holds
  at most 512 pulses (or chirps); a longer collection is processed in several
  blocks.
- Timelines with a changing carrier (`constant_carrier` false), unbounded
  timelines and the stepped-frequency domain are refused.
- The antenna patterns of the array elements are not used: the array model must
  carry pattern id 0 and identity channel weights.
- The product uses `f32` weights and `c64` data; there is no `c128` path in the
  stage.
- It does not support CUDA stream capture.

## Tests

| Test | What it covers for this plug-in |
| --- | --- |
| `physics.pipeline.pd` | The four-element PD array of `pd-array.yaml`, steered over a scan of azimuths: the steered beam peaks when pointed at the target at the target's range and zero Doppler (`test_array_beam_peaks_at_target_azimuth`), on-target gain is $\sqrt{E}$ times one element for `unit_noise` (`test_array_coherent_gain_over_one_element`), and every steered peak matches the closed-form array factor (`test_array_beam_pattern`). |
| `physics.pipeline.fmcw` | FMCW array: the beam peak equals the closed-form array response at each steering angle (`test_beam_output_matches_array_factor`) and matched steering gives the largest output with coherent gain (`test_steering_at_target_maximizes_beam_with_coherent_gain`). |
| `cpi_blocks.equivalence` | A four-element array CPI of 256 pulses through the beamformer in blocks of 48 and of 64 gives byte-identical maps and CFAR outputs. |
| `scenario.expansion` | PD: `radar.array` inserts the `beam` stage between compression and range-Doppler with `unit_noise`, `processing.beam` overrides its params, a scenario without `radar.array` has no `beam` stage, and `processing.beam` without `radar.array` is refused. FMCW: `radar.array` alone inserts a broadside `unit_noise` `beam` stage between the range FFT and Doppler, and `processing.beam` overrides its params. |
