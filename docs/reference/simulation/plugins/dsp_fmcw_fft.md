<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_fmcw_fft

## Purpose

`dsp_fmcw_fft` registers three FMCW processing stages. `curf.dsp_fmcw_fft.range_fft`
turns dechirped ADC samples into range bins, `curf.dsp_fmcw_fft.doppler_fft` turns
the chirp-by-range array into a range-Doppler map, and `curf.dsp_fmcw_fft.rx_combine`
sums the receive channels of a map noncoherently. All three run on the GPU.
Bound to the source's timeline and FMCW waveform, the two FFT stages also
publish the physical range and Doppler axes of their output.

The plug-in file is `<install-prefix>/lib/curf/plugins/libcurf_dsp_fmcw_fft_plugin.so`.
The FFT core is also part of the private source-build library `curf_dsp` as `curf::dsp::FmcwFft`
(`src/signal/fmcw/fmcw_fft.hpp`). This is a private in-tree interface; it is not installed in
the SDK. Beamforming across receive channels is a separate stage,
[dsp_beamforming](dsp_beamforming.md).

## Algorithm

Notation: $C$ receive channels, $A$ ADC samples per chirp, $M$ selected chirps,
$N$ = range `fft_size`, $F$ = Doppler `fft_size`, $R = N$ range bins entering
the Doppler stage.

**Window.** Each FFT stage multiplies its input by a real window $w$ of
$L = A$ coefficients (range) or $L = M$ coefficients (Doppler). The weights
come from the shared taper function `radio::taper_weights`
(`src/signal/window/taper.cpp`), the same code the PD stages use
([dsp_pc_rd](dsp_pc_rd.md)): computed in FP64, converted to `f32`, uploaded
once in `prepare` and applied as given. The window is not normalized. The
default is Hamming,

```math
w[n] = 0.54 - 0.46\cos\!\left(\frac{2\pi n}{L-1}\right), \qquad n = 0 \ldots L-1
```

$L$: window length (samples or chirps). The `window` key selects any family
of the shared set except `none`: `rectangular`, `hann`, `hamming`, `blackman`,
`blackman_harris`, `taylor`, `chebyshev`, `kaiser` (SciPy symmetric
definitions, listed in [dsp_pc_rd](dsp_pc_rd.md#taper-and-window-families-range_taper-doppler_window)),
or `custom`, whose `coefficients` are applied as given and must number exactly
$L$. A named window of one point is $[1]$.

Because the window is not normalized, a map's amplitude includes the coherent
gain $g = \frac{1}{L}\sum_n w[n]$ of each window: an on-bin tone of amplitude
$a$ gives a range-FFT peak of $a\sqrt{N}\,g_A$ and a Doppler-FFT peak of
$a\sqrt{N}\,g_A\sqrt{F}\,g_M$ when $N = A$ and $F = M$. For Hamming,
$g = 0.54 - 0.46/L$ (`hamming_coherent_gain` in
`tests/physics_pipeline/test_fmcw.py`).

**Range FFT** (`range_fft`). For channel $c$, chirp $m$, range bin
$k = 0 \ldots N-1$:

```math
X[c,m,k] = \frac{1}{\sqrt{N}} \sum_{n=0}^{\min(A,N)-1} w[n]\; x[c,m,n]\; e^{-j 2\pi k n / N}
```

The input is cropped to $N$ samples when $N < A$ and zero-padded when $N > A$;
$N$ need not be a power of two. The window has $A$ coefficients and is applied
before the crop. There is no FFT shift: bin $k$ holds beat frequency
$k f_s/N$ and negative beat frequencies are in the upper bins.

A down ramp's beat is negative ($-S\tau$ for slope magnitude $S$), so its
target peak lands at bin $(-k) \bmod N$. With models bound, `range_fft` puts
every chirp whose nominal transmission is a down ramp in range order: output
bin $k$ is read from bin $(-k) \bmod N$ (bin 0 stays bin 0), without
conjugating. The output then agrees with the published range axis for up,
down and triangle ramps, chirp by chirp. Without models the bins stay in FFT
order and no range axis is published.

**Doppler FFT** (`doppler_fft`). Selected chirp row $i = 0 \ldots M-1$ is input
row $m_i = \text{first\_chirp} + i \cdot \text{chirp\_stride}$. With
`reverse_range_bins` the range bin $k$ is read from bin $(-k) \bmod R$
(bin 0 stays bin 0); otherwise $k' = k$. Set it only for down ramps from a
`range_fft` without models, whose bins are still in FFT order; an input with
a range axis is already in range order. For Doppler output bin
$d = 0 \ldots F-1$:

```math
Y[c,d,k] = \frac{1}{\sqrt{F}} \sum_{i=0}^{\min(M,F)-1} w[i]\; X[c,m_i,k']\; e^{-j 2\pi q\, i / F},
\qquad q = \left(d + \left\lceil F/2 \right\rceil\right) \bmod F
```

so bin $d = \lfloor F/2 \rfloor$ is zero Doppler (an FFT shift along Doppler).
The output is `[C, F, R]`.

**Receive combining** (`rx_combine`). For Doppler bin $d$ and range bin $k$,

```math
Z[0,d,k] = \sqrt{\sum_{c=0}^{C-1} \lvert Y[c,d,k] \rvert^2}
```

stored as a `c64` with zero imaginary part; phase is discarded. The magnitude is
computed with `hypotf`, squared, summed over channels in `f32` (a fixed pairwise
order for four channels) and square-rooted.

**Axes.** Published only when both `timeline` and `waveform` are bound (and the
timeline is dechirped with a valid ADC axis, and the waveform is FMCW with the
ADC samples inside the ramp support). With $S$ the ramp slope magnitude in
Hz/s (all ramps must share one $|S|$), $f_s = 1/\text{axis\_step}$:

```math
\Delta r = \frac{c_0}{2\,S\,N/f_s}, \qquad
\Delta f_D = \frac{1}{F \cdot \text{chirp\_stride}\cdot T_{\mathrm{PRI}}}, \qquad
\Delta v = \frac{1}{2}\,\frac{c_0}{f_{\mathrm{eff}}}\,\Delta f_D
```

Range bin $k$ is at $k\,\Delta r$ (origin 0). Doppler bin $d$ is at
$(d - \lfloor F/2 \rfloor)\,\Delta f_D$ and velocity $(d - \lfloor F/2 \rfloor)\,\Delta v$;
an opening range has positive Doppler and positive velocity. The Doppler axis
needs uniformly spaced selected chirps (every chirp under `uniform_pri`, or every
`chirp_stride`-th one, such as one direction of a triangle with idle time between pairs); $\text{chirp\_stride}\cdot T_{\mathrm{PRI}}$ in $\Delta f_D$ stands for their start-to-start interval.

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $x[c,m,n]$ | dechirped ADC sample | sqrt(W) |
| $X$, $Y$ | range-FFT and Doppler-FFT output | sqrt(W) |
| $w$ | window weight, not gain-normalized | none |
| $g$, $g_A$, $g_M$ | coherent gain of a window, of the range window, of the Doppler window | none |
| $a$ | amplitude of an on-bin tone | sqrt(W) |
| $N$, $F$ | `fft_size` of the range and Doppler stage | bins |
| $A$, $M$ | ADC samples per chirp, selected chirps | samples, chirps |
| $S$ | ramp slope magnitude | Hz/s |
| $f_s$ | ADC sample rate | Hz |
| $T_{\mathrm{PRI}}$ | chirp repetition interval of the timeline (`pri_s`) | s |
| $f_{\mathrm{eff}}$ | timeline carrier plus the ramp's modulation frequency at the center of the capture window | Hz |
| $\Delta r$, $\Delta f_D$, $\Delta v$ | bin spacings | m, Hz, m/s |

The stage configures window weights and publishes physical axes. The FMCW
adapters use `spectrum_pack.cuh` to pack rows, `finalize_fft` with
`spectrum_output.cuh` to scale and order the results, and `receive_power.cuh`
for noncoherent channel combining. The transforms are cuFFT C2C in single
precision, with a separate orthonormal output scaling pass.

## What it registers

| Type name | Kind | Interface |
| --- | --- | --- |
| `curf.dsp_fmcw_fft.range_fft` | stage | stage (`IStage`, with `IStagePlanning` and `IStageCapacity`) |
| `curf.dsp_fmcw_fft.doppler_fft` | stage | stage (`IStage`, with `IStagePlanning` and `IStageCapacity`) |
| `curf.dsp_fmcw_fft.rx_combine` | stage | stage (`IStage`, with `IStagePlanning` and `IStageCapacity`) |

`range_fft` and `doppler_fft` take two optional model slots that must be bound
together or not at all:

| Slot | Interface | Version | Use |
| --- | --- | --- | --- |
| `timeline` | `ITimeline` | 1.0 | published axes; per-block check of the chirp selection |
| `waveform` | `IWaveform` | 1.0 | ramp laws (slope, direction, support) |

`rx_combine` binds no models. The slots are optional in the registration;
`curf-run --describe` prints them with `"optional":true` and
`"repeated":false`. All three stages use reuse policy `block_retired`.

## Inputs and outputs

| Stage | Port | Direction | Contract | Required |
| --- | --- | --- | --- | --- |
| `range_fft` | `signal` | input | `SignalBlock` (id 3, version 1.0) | yes |
| `range_fft` | `array` | output | `PulseArrayBlock` (id 9, version 1.0) | yes |
| `doppler_fft` | `array` | input | `PulseArrayBlock` (id 9, version 1.0) | yes |
| `doppler_fft` | `rdmap` | output | `DetectionMapBlock` (id 10, version 1.0) | yes |
| `rx_combine` | `rdmap` | input | `DetectionMapBlock` (id 10, version 1.0) | yes |
| `rx_combine` | `rdmap` | output | `DetectionMapBlock` (id 10, version 1.0) | yes |

Shapes (all `c64`, on the GPU, derived from the input port at composition, so
no `capacity:` block is needed):

| Stage | Input | Output |
| --- | --- | --- |
| `range_fft` | `[C, chirps, A]` | `[C, chirps, N]` |
| `doppler_fft` | `[C, chirps, R]` | `[C, F, R]` |
| `rx_combine` | `[C, D, R]` | `[1, D, R]` |

`range_fft` requires a `SignalBlock` whose domain is dechirped. It publishes
its window's record (family, parameters, coherent gain and noise-equivalent
bandwidth) as the `PulseArrayBlock`'s `range_taper`;
[dsp_beamforming](dsp_beamforming.md) carries it through. `doppler_fft`
publishes a `DetectionMapBlock` with `presence` 0 (`rdmap` only), with the
block's header, `tnow` set as below, its own window's record as
`doppler_window`, and the input's `range_taper`. The detection writer records
both ([signal_io](signal_io.md)). `rx_combine` requires `presence` 0 and copies `tnow` and
the window records through. [dsp_cfar](dsp_cfar.md) accepts only `presence`
0 maps and publishes `presence` 1; clustering needs `presence` 1, so a
`doppler_fft` or `rx_combine` output goes to CFAR before clustering.
`rx_combine` forwards the input port's axes unchanged.

Blocks hold at most 512 windows and may split a collection. `range_fft`
transforms each block's chirps, a shorter last block included. With its
source models bound and a bounded timeline longer than one block,
`doppler_fft` treats the timeline's planned windows as one coherent interval
(CPI): it takes the blocks in order (`FMCW Doppler block does not continue its
CPI in order` otherwise), places each block's rows at their offset in a CPI
buffer, and on the block that completes the CPI selects the chirps
(`first_chirp`, `chirp_stride` and `chirps` count from the CPI's first ramp),
transforms them and publishes one map with that block's header. Earlier blocks
publish nothing; CFAR and the writers run on the last block only. A run that
stops part way through the CPI fails at finish (`FMCW Doppler CPI ended after
N of M ramps`), and a CPI over the device budget is refused at planning. With
an identity selection the blocks fill the FFT input directly; any other
selection adds a CPI buffer of receive channels x ramps x range bins c64,
which the memory plan counts even when the planned block holds the whole
collection. A short `range_fft` block is transformed at the stage's full
window capacity (min(collection, 512) rows), so many small blocks cost more
range-FFT work than a few large ones. Without the bound models every block must
be one whole acquisition (`FMCW FFT frame length differs` otherwise) and the
Doppler FFT runs once per block.

Without the bound models, `range_fft` publishes no axes and `doppler_fft`
passes on only its input's axes. A detection writer after it is then refused at
composition (`detection writer input has no range axis` or `... no Doppler axis`).

## Parameters

From `curf-run --describe` of each type. Defaults and extra checks come from
`src/simulator/plugins/dsp_fmcw_fft/src/stage_fmcw.cpp` (`fft_shape`, `FftStage::configure`).
No other keys are accepted.

### `curf.dsp_fmcw_fft.range_fft`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `fft_size` | integer | bins | required | 1 to 2147483647 | $N$: output length per chirp. Shorter than $A$ crops the windowed input; longer zero-pads. |
| `window` | object | none | `{family: hamming}` | a family of the shared set except `none` (see below) | Window over the $A$ ADC samples, applied as given (not normalized). A `custom` window needs exactly $A$ coefficients. |
| `max_workspace_bytes` | integer | bytes | 67108864 (64 MiB) | 1 to 2147483647 | Upper bound on the cuFFT workspace; exceeding it fails planning with a work-limit error. Does not limit the other private tensors. |

### `curf.dsp_fmcw_fft.doppler_fft`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `fft_size` | integer | bins | required | 1 to 2147483647 | $F$: Doppler output length. Shorter than $M$ crops, longer zero-pads. |
| `chirps` | integer | chirps | all selectable rows | 1 to 2147483647, at most $\lfloor (\text{input chirps} - 1 - \text{first\_chirp})/\text{chirp\_stride} \rfloor + 1$ | $M$: number of selected rows. |
| `first_chirp` | integer | chirp index | 0 | 0 to 9223372036854775807, less than the input chirp count | First selected input row. |
| `chirp_stride` | integer | chirps | 1 | 1 to 9223372036854775807 | Distance between selected rows. Sets $\Delta f_D$. |
| `reverse_range_bins` | boolean | none | false | true, false | Read range bin $k$ from $(-k) \bmod R$. Use it only for down ramps whose range FFT had no models (an input without a range axis). With bound models it must be false when the input has a range axis, and otherwise equal "the selected ramp's slope is negative", or the block fails. |
| `window` | object | none | `{family: hamming}` | a family of the shared set except `none` (see below) | Window over the $M$ selected chirps, applied as given (not normalized). A `custom` window needs exactly $M$ coefficients. |
| `max_workspace_bytes` | integer | bytes | 67108864 (64 MiB) | 1 to 2147483647 | As for `range_fft`. |
| `reference_epoch_gps_ns` | integer | ns (GPS) | 0 | int64 | Epoch that `tnow` is measured from. |
| `time_origin_s` | number | s | 0 | finite | `tnow` of the reference epoch. |

`window` (both stages) is an object tagged by `family`; each family admits
only its own keys. The family set, its parameters and their defaults are the
shared taper's ([dsp_pc_rd](dsp_pc_rd.md#taper-and-window-families-range_taper-doppler_window)):
`rectangular`, `hann`, `hamming`, `blackman`, `blackman_harris`; `taylor`
(`nbar` 1 to 1000, default 4; `sidelobe_db` > 0, default 35); `chebyshev`
(`sidelobe_db` > 0, default 60); `kaiser` (`beta` 0 to 700, default 6);
`custom` (`coefficients`, required: a list of finite numbers, not all zero).
`none` is refused (`window.family: unknown union tag`). A `custom` list of the
wrong length is refused at composition with
`FMCW range FFT window (one coefficient per ADC sample): the custom window has C coefficients; it needs A`
or `FMCW Doppler FFT window (one coefficient per selected chirp): the custom window has C coefficients; it needs M`.
A string value (`window: hamming`) and the key `window_coefficients` are
refused.

`tnow` of the published map is
$\text{time\_origin\_s} + (\text{block epoch} - \text{reference\_epoch\_gps\_ns}) \cdot 10^{-9}$
seconds, computed from the block's header epoch. Overflow of the nanosecond
difference or a nonfinite result fails the block.

### `curf.dsp_fmcw_fft.rx_combine`

None. `--describe` lists no keys; the shape comes from the input port.

## How to enable

The pipeline `examples/simulation/scenarios/fmcw/point-target/pipeline-rdm.yaml` uses the
two FFT stages, a beamformer and CFAR. The FFT stages in it:

```yaml
stages:
  range:
    type: curf.dsp_fmcw_fft.range_fft
    params: {fft_size: 64, window: {family: hamming}}
    models: {timeline: timeline, waveform: waveform}
  doppler:
    type: curf.dsp_fmcw_fft.doppler_fft
    params:
      fft_size: 8
      window: {family: hamming}
      reference_epoch_gps_ns: 1400000000000000000
      time_origin_s: 0.0
    models: {timeline: timeline, waveform: waveform}
flows:
- [range.array, beam.array_in]
- [beam.array_out, doppler.array]
- [doppler.rdmap, cfar.array_in]
- [receive.signal, range.signal]
```

Validate:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/fmcw/point-target/pipeline-rdm.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_fmcw_fft_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_beamforming_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

The output is `{"valid":true}`. To run it, add
`--set` for the three writer directories (`stages.raw`, `stages.detections`,
`stages.incident`, each `params.output_dir`). FMCW scenario files
(`curf: {scenario: 1}`, `mode: fmcw`) generate `range_fft` and
`doppler_fft`; when the scenario sets `radar.array`, the generated pipeline
also places `curf.dsp_beamforming.beamforming` between them (`src/simulator/scenario/src/fmcw.cpp`).
The generated stages get `window: {family: hamming}`; the scenario's
`processing.range` and `processing.doppler` maps are merged into their params,
so `--set "processing.range={window: {family: hann}}"` on
`examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml` validates. A
`custom` window of the wrong length is refused at
`$.stages.range.capacity` (or `$.stages.doppler.capacity`) with the message
given under Parameters.

`rx_combine` goes between the Doppler FFT and CFAR. To combine the receive
elements of `pipeline-rdm.yaml` instead of beamforming them, delete the `beam`
stage, add

```yaml
stages:
  combine:
    type: curf.dsp_fmcw_fft.rx_combine
    params: {}
```

replace the flows `[range.array, beam.array_in]`,
`[beam.array_out, doppler.array]` and `[doppler.rdmap, cfar.array_in]` with

```yaml
flows:
- [range.array, doppler.array]
- [doppler.rdmap, combine.rdmap]
- [combine.rdmap, cfar.array_in]
```

and remove `beam.array_out` from `execution.outputs`. The result keeps the
example's `execution.memory_plan` and `--validate` prints `{"valid":true}`.
`rx_combine` implements stage planning, so it runs with or without
`execution.memory_plan`. Without the plan, the example's receiver-effect models
fail preparation with
`model <type> needs runtime-planned persistent memory; it requires execution.memory_plan`
(`src/simulator/runtime/executor/planning.cpp`); the test
`test_rx_combine_under_memory_plan_matches_unplanned` in `physics.pipeline.fmcw`
replaces them with a thermal-noise model whose noise is off to run the same
pipeline both ways.

## Cost and memory

Private device allocations of an FFT stage (reported to the memory planner):
a copy of the stage input (`c64`, $C \cdot \text{chirps} \cdot A$ for range, the
selected-row shape for Doppler), the window (`f32`, $L$ elements), the
physical output (`c64`), the window mean (`f32`, 1 element), the packed FFT
input (`c64`), for Doppler an additional FFT buffer (`c64`) used for the
fftshift, and the cuFFT workspace (limited by `max_workspace_bytes`). The output
block is runtime-owned. `rx_combine` writes the result directly using the shared compact receive
reduction and needs no private scratch arrays.

The plan is created at discovery so the workspace is exact before budgets are
chosen. `execute` submits work without waiting for the GPU. Cost is one
cuFFT batch per stage per block plus element-wise passes.

## Limits

- Fixed set. There are three stages and no variant for a different transform
  (no CZT, no zoom FFT, no non-uniform chirp spacing). A different transform
  replaces the whole stage; see [Write a stage](../../../how-to/simulation/plugins/write-a-stage.md).
- Only `c64` input is accepted at the stage level, rank 3, on the GPU. The core
  class accepts more input types.
- Windows are limited to the shared taper families (`none` excluded) and a
  `custom` coefficient list of exactly the window length. The weights are not
  gain-normalized, so map amplitudes include each window's coherent gain.
- Each block must be one whole acquisition, and for a memory-planned pipeline
  (`execution.memory_plan`) at most 512 chirps: all three stages implement
  stage planning and accept only planned blocks of 1 to 512 windows with one
  transmission per window; the FFT stages also require one window per chirp
  of the acquisition. A CPI that spans several blocks
  is not supported.
- There is no per-transmitter Doppler transform, no virtual-array forming and
  no Doppler phase compensation between transmit antennas. TDM-MIMO chirps
  (a timeline with `fmcw.tx_sequence`) are transformed as one chirp sequence;
  to process the chirps of one transmit antenna of a cyclic sequence, select
  them with `first_chirp` and `chirp_stride`. The scenario front end leaves
  the Doppler FFT out when the array has several transmit antennas.
- With models bound, `doppler_fft` checks every block: the selected rows must
  share one ramp law (one direction of a triangle), start at uniform intervals
  (each step within $64\,\epsilon$ times the largest of the two start times
  and the first interval, $\epsilon$ the FP64 machine epsilon), keep every ADC
  sample inside the ramp support and out of a
  changed-slope triangle bridge, and `reverse_range_bins` must be false for
  an input with a range axis and otherwise match the slope sign. A violation
  fails the block. With models, `range_fft` fails a block whose chirp has no
  nominal transmission with a bound ramp law. Without models none of this is
  checked and no axes are published.
- The range axis needs one slope magnitude across all ramps; the Doppler axis
  is computed from the ramp law of the first selected chirp and needs
  uniformly spaced selected chirps (see Axes).
- A stage fault stops all later blocks; stream capture is not supported.

## Tests

| Test | What it covers for this plug-in |
| --- | --- |
| `physics.pipeline.fmcw` | The FMCW chain against closed-form physics: the range-FFT peak is at the beat bin (`test_range_fft_peak_is_beat_bin`), chirp-to-chirp phase gives Doppler (`test_chirp_to_chirp_phase_gives_doppler`), the Doppler FFT peak bin and sign (`test_doppler_fft_peak_bin_and_sign`), the beamformed peak equals $\sqrt{E N M}\,g_N g_M$ times the single-element amplitude with the Hamming coherent gains, within 1e-4 relative (`test_steering_at_target_maximizes_beam_with_coherent_gain`), triangle and down-ramp cases (`test_pipeline_down_ramp_velocity_axis`), the velocity axis follows `chirp_stride` (`test_pipeline_detection_velocity_follows_chirp_stride`, `test_scenario_detection_velocity_follows_chirp_stride`), and `rx_combine` under `execution.memory_plan` writes the same `rdmap`, `power`, `noise` and `detections` arrays and axes as without it, with a real, nonnegative map peaked on the target's range bin (`test_rx_combine_under_memory_plan_matches_unplanned`). |
| `cpi_windows.fmcw` | For every family except `none` (Taylor, Chebyshev and Kaiser with non-default parameters, `custom` with seeded coefficients), an 8-chirp, 64-sample FMCW scenario through the installed `curf-run`: the map matches an FP64 windowed range and Doppler FFT using the PD cores' `f32` weights within relative L2 1e-5; the written `range_taper` and `doppler_window` records equal the PD cores' records and their gains match SciPy within 1e-9 relative. Refusals with their messages: a `custom` window of the wrong length on either stage, all-zero coefficients, `family: none` on the Doppler stage and the string form, each before a detection directory exists; and the key `window_coefficients`. |
| `cpi_windows.records` | Host checks of the shared `blackman` (weights within 1e-15 of the formula, nonnegative, coherent gain $0.42(N-1)/N$) and `custom` (applied as given; missing, nonfinite, all-zero and wrong-length coefficients refused) tapers and their contract records. |
| `map_axes.compose` | The FMCW example composes; with the range FFT's models unbound the detection writer is refused for a missing range axis, and with the Doppler FFT's models unbound for a missing Doppler axis. |

Not covered by any registered test: `max_workspace_bytes` and the per-block
chirp-selection refusals.
