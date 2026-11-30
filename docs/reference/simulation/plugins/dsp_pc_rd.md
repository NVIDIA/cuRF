<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_pc_rd

## Purpose

`dsp_pc_rd` registers the two pulse-Doppler processing stages.
`curf.dsp_pc_rd.pulse_compression` filters each received pulse with the matched
filter of the transmitted waveform and keeps the fully overlapped samples, which
gives range bins. `curf.dsp_pc_rd.range_doppler` collects the compressed pulses of
one CPI and Fourier-transforms them across pulses, which gives the
range-Doppler map. Both run on the GPU. Both publish the physical axes of their
output, derived from the bound waveform and timeline.

The plug-in file is `<install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so`. The
two cores are also part of the private source-build library `curf_dsp` as `curf::dsp::PulseCompression` and
`curf::dsp::RangeDoppler` (`src/signal/pulse_doppler/pc_rd.hpp`). These are private in-tree
interfaces; they are not installed in the SDK.

## Algorithm

Notation: $C$ channels, $P$ pulses of the CPI, $N$ receive samples per pulse
(`sample_count` of the timeline), $L$ waveform samples at the receive rate,
$R = N - L + 1$ range bins.

**Matched filter inputs.** $s[n]$, $n = 0 \ldots L-1$, are the samples of
waveform id 0 at the receive sample rate, taken by `IWaveform::samples` at
prepare. $L$ is the waveform support length divided by the receive axis step,
rounded up. A quotient within $8\,\epsilon\,\max(1, \text{quotient})$ of an
integer ($\epsilon$ the FP64 machine epsilon) is snapped to that integer first.
A Gaussian pulse adds one sample (both support endpoints) and is refused unless
its support quotient is an integer within that tolerance. A stepped-FM pulse
whose authoring sample interval equals the receive axis step exactly uses its
own sample count. $L \le N$ is required
(`radio::pd_processing_axes`, `src/simulation/radio/src/processing.cpp`). $w[n]$ is the range taper
(all ones for `none`).

**Pulse compression** (`pulse_compression`). For channel $c$, pulse $p$ and
range bin $m = 0 \ldots R-1$:

```math
y[c,p,m] = \kappa \sum_{n=0}^{L-1} \overline{w[n]\,s[n]}\; x[c,p,m+n],
\qquad \kappa = 0.8739
```

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $x[c,p,k]$ | received sample (`SignalBlock` data) | sqrt(W) |
| $s[n]$ | transmit waveform sample | waveform units |
| $w[n]$ | range-taper weight, real, not gain-normalized | none |
| $\kappa$ | fixed compression scale | none |
| $y$ | compressed sample | sqrt(W) times waveform units |

It is computed with FFTs of length $F_c = \text{next\_pow2}(\max(L, N))$:
the filter $h[i] = \overline{w[L-1-i]\,s[L-1-i]}$ for $i < L$ (zero for
$L \le i < F_c$) is transformed once, each zero-padded receive row is
transformed, multiplied by the filter spectrum, inverse transformed, divided by
$F_c$, multiplied by $\kappa$, and samples $L-1 \ldots N-1$ are kept. Because
$F_c \ge \max(L,N)$, the kept samples equal the direct sum above (no circular
wrap). Samples whose window would extend past the receive window are not
produced, so the output has $R = N - L + 1$ bins. The scale $\kappa$ is a fixed
constant (`kCompressionScale` in `src/signal/pulse_doppler/pc.cu`); it is not
derived from the waveform or the filter energy. The simulator uses the shared reversed-reference packer and correlation
submission in `src/signal/pulse_doppler/correlation.cuh`.

**Range-Doppler** (`range_doppler`). The stage receives one channel
`[1, P, R]` per block and stores the compressed pulses of the CPI in a
`[1, P, R]` buffer. On the CPI's last block it forms, for Doppler output row
$d = 0 \ldots P-1$ and range bin $r$:

```math
Y[d,r] = \sum_{p=0}^{P-1} \hat w[p]\; y[p,r]\; e^{-j 2\pi k_d\, p / F},
\qquad F = \text{next\_pow2}(P), \qquad
k_d = \left(\left\lfloor \tfrac{F-P}{2} \right\rfloor + d + \left\lceil \tfrac{F}{2} \right\rceil\right) \bmod F
```

$\hat w$ is the Doppler window (Hamming by default, SciPy symmetric
definition, not gain-normalized) and the transform is unnormalized. The $P$
pulses are zero-padded to $F$, transformed, shifted so zero Doppler is
at the center, and the central $P$ of the $F$ rows are kept. The simulator uploads the generated window and uses the shared spectral
packing and output kernels in `spectrum_pack.cuh` and `spectrum_output.cuh`.

**Axes** (`radio::pd_processing_axes`, `src/simulation/radio/src/processing.cpp`),
with receive axis origin $t_0$ (`axis0`), axis step $\Delta t$, waveform
sample origin $t_s$ and carrier $f_c$:

```math
r_0 = \frac{c_0}{2}\,(t_0 - t_s), \qquad
\Delta r = \frac{c_0}{2}\,\Delta t, \qquad
\Delta f_D = \frac{\mathrm{PRF}}{F}, \qquad
\Delta v = -\frac{c_0}{2 f_c}\,\Delta f_D
```

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $r_0$ | range of bin 0 (`range_origin_m`) | m |
| $\Delta r$ | range bin spacing | m |
| $\Delta f_D$ | Doppler bin spacing | Hz |
| $\Delta v$ | radial velocity bin spacing, signed | m/s |
| PRF | $1/T_{\mathrm{PRI}}$ of the timeline | Hz |
| $c_0$ | speed of light | m/s |

Range bin $r$ is at $r_0 + r\,\Delta r$. Doppler row $d$ is at
$(d - d_0)\,\Delta f_D$ and velocity $(d - d_0)\,\Delta v$, with zero-Doppler row
$d_0 = F/2 - \lfloor (F-P)/2 \rfloor$. The pulsed signal carries
$e^{-j2\pi f_c\,\mathrm{delay}}$, so a receding target has negative Doppler and
positive range-rate. For a bistatic timeline the range axis is the range sum
($c_0$ replaces $c_0/2$) and the velocity axis is the range-rate sum
($c_0/f_c$ replaces $c_0/(2f_c)$); the axes record `geometry: bistatic`.

**Windows.** The range taper weights $w$ and the Doppler window $\hat w$
follow the SciPy definitions with `sym=True`, computed in FP64 on the host at
setup (`taper_weights`, `src/signal/window/taper.cpp`, delegating to the imported
processing window generator with normalization NONE) and applied in
`f32` on the GPU: `rectangular` and `none` are ones;
`hann` is `scipy.signal.windows.hann`; `hamming` is `scipy.signal.windows.hamming`
($0.54 - 0.46\cos\theta$, $\theta = 2\pi n/(L-1)$);
`blackman` is `scipy.signal.windows.blackman`
($0.42 - 0.5\cos\theta + 0.08\cos 2\theta$, retaining the imported
generator's floating-point endpoint residuals); `blackman_harris` is `scipy.signal.windows.blackmanharris`;
`taylor` is `scipy.signal.windows.taylor` with `norm=True`; `chebyshev` is
`scipy.signal.windows.chebwin`; `kaiser` is `scipy.signal.windows.kaiser`;
`custom` is its `coefficients`, applied as given. Every Doppler family, including
Hamming, uses the same imported host-generated table as its record. A window
of one sample is $[1]$ for every named family. Each window's coherent gain
$\sum w / L$ and noise-equivalent bandwidth $L \sum w^2 / (\sum w)^2$ (bins) are
recorded in the blocks (below).

## What it registers

| Type name | Kind | Interface |
| --- | --- | --- |
| `curf.dsp_pc_rd.pulse_compression` | stage | stage (`IStage`, with `IStagePlanning`, `IStageCapacity` and `ICollectionStart`) |
| `curf.dsp_pc_rd.range_doppler` | stage | stage (`IStage`, with `IStagePlanning`, `IStageCapacity` and `ICollectionStart`); flag `kStatefulAcrossBlocks` |

Both stages bind the same two required models:

| Slot | Interface | Version | Use |
| --- | --- | --- | --- |
| `waveform` | `IWaveform` | 1.0 | matched filter samples, support, origin |
| `timeline` | `ITimeline` | 1.0 | receive axis, pulse count, PRF, carrier, geometry |

Bind the same waveform and timeline model objects that synthesis uses. Both
stages use reuse policy `gpu_complete`. A re-arm of a session
(`ICollectionStart`) is supported: compression rebuilds its matched filter from
the waveform's new samples (for example a replaced phase code); range-Doppler
resets its CPI order and moves a default time reference to the new collection's
epoch (an authored `reference_epoch_gps_ns` stays fixed), and needs the CPI to
be complete or not begun.

## Inputs and outputs

| Stage | Port | Direction | Contract | Required |
| --- | --- | --- | --- | --- |
| `pulse_compression` | `signal` | input | `SignalBlock` (id 3, version 1.0) | yes |
| `pulse_compression` | `array_out` | output | `PulseArrayBlock` (id 9, version 1.0) | yes |
| `range_doppler` | `array_in` | input | `PulseArrayBlock` (id 9, version 1.0) | yes |
| `range_doppler` | `frame_out` | output | `DetectionMapBlock` (id 10, version 1.0) | yes |

Shapes (all `c64`, on the GPU):

| Stage | Input | Output |
| --- | --- | --- |
| `pulse_compression` | `[C, W, N]` | `[C, W, R]` |
| `range_doppler` | `[1, W, R]` per block | `[1, P, R]` once per CPI |

where $W$ is the block's window (pulse) count and $C$ is 1 to 64, read from the
input port's capacity. The `SignalBlock` must be in the fast-time domain, with
`n_samp`, `axis0` and `axis_step` equal to the timeline's. `pulse_compression`
publishes the range axis on its output port. `range_doppler` adds the Doppler
and velocity axes and the zero-Doppler row.

`pulse_compression` also records its taper (`range_taper` of the
`PulseArrayBlock`). `range_doppler` publishes a `DetectionMapBlock` with
`presence` 0 (`rdmap` only) and `policy` `inclusive`; its `doppler_window`
record holds the window's family, parameters, coherent gain and noise-equivalent
bandwidth, and its `range_taper` record is taken from the input block. The map's
header, `block_index`, `window_begin` and `window_count` are those of the
CPI's last block. `tnow` is
$\text{time\_origin\_s} + (\text{block epoch} - \text{reference epoch})\cdot 10^{-9}$ s.
Use [dsp_cfar](dsp_cfar.md) to turn the map into detections.

The CPI is the whole timeline (its planned windows, at least 2), cut into
blocks of at most 512 windows, in order, starting at the timeline's first
window. Compression runs on every block. Range-Doppler copies each block into
the CPI buffer and publishes nothing until the block that completes the CPI. A
block that repeats, skips or reverses windows, or lies outside the CPI, is
refused. A run that stops before the CPI is complete fails at finish with
`PD range-Doppler CPI ended after N of P windows`.

## Parameters

From `curf-run --describe` of each type. Defaults come from
`src/simulator/plugins/dsp_pc_rd/src/stage_pc_rd.cu` and
`include/curf/simulator/config/taper_schema.hpp`.

### `curf.dsp_pc_rd.pulse_compression`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `range_taper` | object | none | `{family: none}` | see the family table | Amplitude taper on the matched filter's $L$ reference samples, one weight per sample in time order. A `custom` taper needs exactly $L$ coefficients. |

The receive channel count is not a parameter; it comes from the input port.

### `curf.dsp_pc_rd.range_doppler`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `doppler_window` | object | none | `{family: hamming}` | see the family table (no `none`) | Window over the CPI's $P$ pulses before the Doppler FFT. A `custom` window needs exactly $P$ coefficients. |
| `reference_epoch_gps_ns` | integer | ns (GPS) | the timeline's collection epoch | int64 | Epoch that `tnow` is measured from. |
| `time_origin_s` | number | s | 0 | finite | `tnow` of the reference epoch. |

### Taper and window families (`range_taper`, `doppler_window`)

The object has a required `family` key and only the keys of that family; a key
of another family, an unknown family and a value outside its range are refused
at composition. The same family set, with the same keys and defaults, is the
`window` of the FMCW FFT stages ([dsp_fmcw_fft](dsp_fmcw_fft.md)) and, without
`none`, the SAR image stage's windows ([simulation](simulation.md)).

| `family` | Extra keys | Unit | Default | Valid range |
| --- | --- | --- | --- | --- |
| `none` (`range_taper` only; its default) | none | | | |
| `rectangular` | none | | | |
| `hann` | none | | | |
| `hamming` (`doppler_window` default) | none | | | |
| `blackman` | none | | | |
| `blackman_harris` | none | | | |
| `taylor` | `nbar` | none | 4 | integer, 1 to 1000 |
| `taylor` | `sidelobe_db` | dB below the main lobe | 35 | greater than 0, finite |
| `chebyshev` | `sidelobe_db` | dB below the main lobe | 60 | greater than 0, finite |
| `kaiser` | `beta` | none | 6 | 0 to 700 |
| `custom` | `coefficients` (required) | none | | list of at least one finite number, not all zero; length equal to the window's ($L$ for `range_taper`, $P$ for `doppler_window`) |

A `custom` list of the wrong length is refused at composition with
`PD compression range_taper (one coefficient per waveform sample): the custom window has C coefficients; it needs L`
or `PD range-Doppler doppler_window (one coefficient per CPI pulse): the custom window has C coefficients; it needs P`.
`sidelobe_db` of 0 is refused with `value must be greater than the minimum`.

## How to enable

Load the plug-in and bind a pulsed waveform and a bounded fast-time timeline
with uniform pulse spacing and one carrier. The pipeline
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml` does this:

```yaml
stages:
  compress:
    type: curf.dsp_pc_rd.pulse_compression
    models: {waveform: pd_waveform, timeline: pd_timing}
    params: {}
  doppler:
    type: curf.dsp_pc_rd.range_doppler
    models: {waveform: pd_waveform, timeline: pd_timing}
    params: {}
flows:
- [pd_receive.signal, compress.signal]
- [compress.array_out, doppler.array_in]
- [doppler.frame_out, cfar.array_in]
```

Validate:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

The output is `{"valid":true}`. The file keeps placeholder output paths
(`/REPLACE_WITH_FRESH_PD_OUTPUT_PATH/...`); override them with `--set` before a
run.
To set a taper or window, give the object in `params`, for example
`params: {range_taper: {family: taylor, nbar: 4, sidelobe_db: 35}}` on
`compress` and `params: {doppler_window: {family: chebyshev, sidelobe_db: 70}}`
on `doppler`. PD scenario files (`mode: pd`, `domain: td`) generate both stages;
their `processing.range_taper` and `processing.doppler_window` set these keys.

## Cost and memory

Private device allocations (reported to the memory planner), all `c64` unless
noted:

| Stage | Allocation | Elements |
| --- | --- | --- |
| compression | input copy | $C \cdot W_{\max} \cdot N$ |
| compression | filter (time and spectrum) | $2 F_c$ |
| compression | padded input, transformed input, full output | $3\, C \cdot W_{\max} \cdot F_c$ |
| compression | transmit samples | $L$ |
| compression | cuFFT workspace | reported by the plan |
| range-Doppler | CPI buffer | $P \cdot R$ |
| range-Doppler | window (`f32`) | $P$ |
| range-Doppler | permuted windowed input, permuted transform | $2\,R \cdot F$ |
| range-Doppler | full transform output | $F \cdot R$ |
| range-Doppler | cuFFT workspace | reported by the plan |

$W_{\max}$ is the longest block (at most 512 windows and at most $P$). The
range-Doppler map `[1, P, R]` is runtime-owned. A CPI whose buffer, transform
and map do not fit the device budget fails planning with
`PD range-Doppler: a CPI of P pulses needs B device bytes for its buffer,
Doppler FFT and map, more than the device budget`.

Compression cost per block is a forward and an inverse FFT of length $F_c$ per
pulse and channel, plus the elementwise product. Range-Doppler cost is one
FFT of length $F$ per range bin. The cuFFT plans are created at discovery, so
their workspace is exact before the planner chooses budgets. The Chebyshev
taper costs $O(L^2)$ host time at setup and the Taylor taper $O(\text{nbar}^2 + L\,\text{nbar})$.

## Limits

- One waveform per pipeline: the matched filter and the axes use waveform id 0
  (`IWaveform::samples(0, ...)` and `form(0, ...)`). The stages do not read the
  per-pulse waveform ids of the timeline.
- The waveform must be pulsed (not ideal frequency-domain or FMCW), the
  timeline bounded, fast-time, with at least 2 windows, and the whole waveform
  must fit the receive window ($L \le N$). `range_doppler` also needs
  `uniform_pri` and `constant_carrier`; composition fails at `$.stages.<name>`
  naming the missing capability.
- Compression accepts 1 to 64 channels. Range-Doppler takes a single channel
  `[1, W, R]`; with several channels put [dsp_beamforming](dsp_beamforming.md)
  between them. Composition (and so `--validate`) refuses a range-Doppler input
  with more channels at `$.stages.<name>.capacity` (`PD range-Doppler forms one
  beam, but its input array_in has 4 channels: ...`).
- Only fully overlapped samples are produced: range bins start at
  $(t_0 - t_s)\,c_0/2$ and the matched filter's partial-overlap edge is
  not output. Range is apparent range within the receive window; there is no
  range-ambiguity resolution.
- The Doppler FFT length is a power of two. When $P$ is not a power of two, the
  $F - P$ outermost Doppler rows are cropped, so the map covers $P$ of the
  $F$ bins of $\mathrm{PRF}$.
- The compression scale 0.8739 is fixed. Window gains are not normalized. Peak
  amplitude therefore depends on the waveform energy and on the window sums.
- Blocks of 1 to 512 windows tile the CPI; a CPI of any length is supported if
  the device budget allows. A non-final block publishes no map.
- Both stages implement stage planning and accept `execution.memory_plan`;
  compression accepts blocks of 1 to its longest block, range-Doppler any block
  that tiles the CPI up to 512 windows, with look-back transmissions allowed.
- Neither stage supports CUDA stream capture.
- The taper and window families are the list above. Any other real window is
  given as `custom` coefficients of exactly the window length; a window that
  depends on the data needs a replacement stage; see
  [Write a stage](../../../how-to/simulation/plugins/write-a-stage.md).

## Tests

| Test | What it covers for this plug-in |
| --- | --- |
| `dsp_unification.pc_rd` | Independent host oracles cover tapered and untapered compression, circular wrap, filter rebuild, windowed multi-batch Doppler and prepared FFT state validation. |
| `physics.pipeline.pd` | PD chain against closed-form physics: range peak at the round-trip delay (`test_range_peak_at_round_trip_delay`), Doppler peak at $2v/\lambda$ (`test_doppler_peak_at_two_v_over_lambda`), processed peak equals the compression scale times the waveform and window sums (`test_processed_peak_matches_processing_gains`), the four-element array through compression and the beamformer. |
| `physics.pipeline.cpi_end_to_end` | One 2048-pulse CPI in blocks of 64 through compression, range-Doppler, CFAR and the detection writer: the map is published once, on the last block. |
| `cpi_blocks.equivalence` | CPIs of 64, 256 and 512 pulses run as one block and as several give byte-identical maps; also a four-element array CPI and a CPI with look-back. |
| `cpi_blocks.reference` | CPIs of 1024 and 4096 pulses in blocks of 64 and 512, 1000 pulses in blocks of 64 and 1200 pulses in blocks of 512 match an FP64 NumPy reference built from the raw IQ (relative L2 at most 1e-5), with the targets in their expected bins. |
| `cpi_blocks.errors` | Range-Doppler refuses a block that repeats, skips or reverses windows, a block past the CPI's end and a run that stops before the CPI ends; a CPI that does not fit the budget fails at planning, naming its length and bytes. |
| `cpi_windows.weights` | Window and taper weights of every family (`custom` with seeded coefficients) from both cores against SciPy FP64 values within 1e-6 absolute, and the recorded coherent gain and noise-equivalent bandwidth within 1e-9 relative. |
| `cpi_windows.endtoend` | A Taylor Doppler window, a Hann range taper, and `blackman` and `custom` on each axis (a `blackman` Doppler window with a `custom` range taper and the reverse) through the installed `curf-run` match an FP64 reference pipeline within relative L2 1e-5, with matching records; explicit defaults give byte-identical output. |
| `cpi_windows.errors` | Unknown family, keys of another family, out-of-range `sidelobe_db`, `nbar` and `beta`, `custom` coefficients that are missing, empty, all zero or of the wrong length, and `coefficients` on a named family are refused for both stages before any detection output exists. |
| `cpi_windows.records` | Host checks of the shared `blackman` and `custom` tapers and their contract records (see [radio](../radio-library.md#tests)). |
| `session_rearm.equivalence`, `session_rearm.ids` | Closed-loop dwells through one prepared session equal fresh single-dwell runs byte for byte (the default Doppler reference epoch follows each collection, so `tnow` is 0 in both); with an authored `reference_epoch_gps_ns` the map's `tnow` is the epoch offset. |
| `session_rearm.codes`, `session_rearm.codes_taper` | A phase code replaced at re-arm takes effect on the next dwell: compression rebuilds its filter (with its taper) and matches a fresh run. |
| `simulator.installed.example.pulse_doppler` | The installed C++ example borrows raw simulator samples, composes checked pulse compression and Doppler, and checks range and signed velocity against target truth. |

The `session_rearm.*` tests pass. They do not exercise the range-Doppler refusal of a re-arm part way through a CPI or
the pulse-compression device and capture checks at re-arm.
