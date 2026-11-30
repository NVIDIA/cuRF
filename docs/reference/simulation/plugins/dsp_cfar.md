<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_cfar

## Purpose

`dsp_cfar` registers one stage, `curf.dsp_cfar.cfar`. It takes the complete
range-Doppler map of one CPI, estimates the noise around every cell by
averaging a rectangular training window, and writes the map back with three
derived maps: power, training-cell power sum, and a detection ratio that is
nonzero only where the cell exceeds its threshold. It is a cell-averaging
constant false-alarm-rate (CA-CFAR) detector. It runs on the GPU.

The plug-in file is `<install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so`.
The stage calls the shared CA detector in the signal library. The checked
SDK and simulator paths use the same training-ring traversal and CA
accumulation core. The simulator path keeps the frame's raw training sum and
thresholded ratio. See the [checked detection guide](../../core/detection.md).

## Algorithm

The map has shape `[B, D, R]` (batch, Doppler bins, range bins). Each of the
`B` planes is processed independently. Notation: $T_d$, $G_d$, $T_r$, $G_r$
are `doppler_train`, `doppler_guard`, `range_train`, `range_guard`; $P_f$ is
the false-alarm probability.

**Training mask.** The training ring is equivalent to a binary mask $m[u,v]$ of
$(2(T_d+G_d)+1) \times (2(T_r+G_r)+1)$ entries, centered on the cell under
test. The rectangle of $(2G_d+1) \times (2G_r+1)$ entries around the center,
including the center, is zero. Every other entry is one.

**Training count.** The clipped training count for cell $(d,r)$ equals the
zero-padded same-size convolution of an all-ones plane with the mask, where
$\mathbf{1}[\cdot]$ is 1 when the neighbor lies inside the map and 0 otherwise:

```math
N(d,r) = \sum_{u,v} m[u,v]\; \mathbf{1}\big[0 \le d + u - (T_d+G_d) < D,\;
0 \le r + v - (T_r+G_r) < R\big]
```

Cells outside the map are not counted, so $N$ is smaller at the edges. In the
interior $N = (2(T_d+G_d)+1)(2(T_r+G_r)+1) - (2G_d+1)(2G_r+1)$. At a corner of a map
with $D > T_d+G_d$ and $R > T_r+G_r$,
$N = (T_d+G_d+1)(T_r+G_r+1) - (G_d+1)(G_r+1)$. Edge cells use their own
smaller $N$ and their own $\alpha$; the map is not padded with copies, with
zeros as training samples, or with wrapped samples.

**Scale factor.**

```math
\alpha(d,r) = P_f^{-1/N(d,r)} - 1
```

**Power, training sum, ratio.** For input cell value $x$ (real or complex):

```math
P(d,r) = |x(d,r)|^2, \qquad
S(d,r) = \sum_{u,v} m[u,v]\; P\big(d+u-(T_d+G_d),\; r+v-(T_r+G_r)\big), \qquad
\rho(d,r) = \frac{P(d,r)}{S(d,r)\,\alpha(d,r)}
```

with $P = 0$ outside the map. The detection map keeps the ratio only where it
exceeds one:

```math
\text{metric}(d,r) = \begin{cases} \rho(d,r) & \rho(d,r) > 1 \\ 0 & \text{otherwise} \end{cases}
```

A cell is detected when $P > \alpha S$. Equivalently, the threshold is
$\alpha S$ and the metric is the ratio of the cell power to that threshold.

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $x$ | complex range-Doppler cell | input amplitude units |
| $P$ | cell power, `power` output | input units squared |
| $S$ | sum of training-cell power, `noise_estimate` output (a sum, not a mean) | input units squared |
| $N$ | training cells inside the map | cells |
| $\alpha$ | threshold scale applied to the sum $S$ | dimensionless |
| $P_f$ | `fa_prob` | dimensionless probability |
| $\rho$ | ratio of power to threshold | dimensionless |

For training cells that are $N$ independent exponentially distributed powers
(complex Gaussian noise) and a noise-only cell under test,
$\Pr(P > \alpha S) = (1+\alpha)^{-N} = P_f$. The stage does not test whether
the training cells meet that assumption; targets in the training window raise
$S$ and lower the metric of neighboring cells (target masking).

The implementation prepares a compact coefficient table indexed by the clipped training count in
`prepare_stage`. During execution the detector forms component-width power
and visits each in-bounds training cell through `cfar_training.cuh`.
`CfarStage::execute` handles the frame, CUDA stream and buffer lifetimes.

Arithmetic details that affect results:

- For `c64` input the power is `powf(hypotf(re, im), 2)` in `f32`; for `c128`
  it is the same in `f64`. The three computed maps use the input's real
  component type (`f32` for `c64`, `f64` for `c128`).
- Training powers are summed in `f64` over the in-bounds ring. The traversal
  preserves the old convolution's summation order, including reversed order
  when the training mask is larger than the plane. Cells outside the ring
  are skipped. Inf and NaN powers affect only the windows that sample them.
- $S$ is rounded to the output type before the ratio is formed, the ratio
  is formed in `f64` and rounded to the output type, and the comparison with
  one is made on the rounded ratio.
- $P_f$ lies in the open interval $(0,1)$ (see Parameters), so $\alpha > 0$
  for $N \ge 1$. A cell with $P = 0$ and $S = 0$ (for
  example an empty scene with receiver noise off) gives $0/0$ = NaN in the
  metric. A cell with $P > 0$ and $S = 0$ gives $+\infty$, a detection. A
  cell with no training cells ($N = 0$) has $\alpha = P_f^{-\infty} - 1 = +\infty$
  and $S = 0$, so its denominator is $0 \cdot \infty$ = NaN and
  its metric is NaN whatever $P$ is. NaN is
  kept by the threshold (it is not `<= 1`) and written unchanged by the
  detection writer. A downstream test of `metric > 0` treats NaN as no
  detection.

## What it registers

| Type name | Kind | Interface |
| --- | --- | --- |
| `curf.dsp_cfar.cfar` | stage | stage (`IStage`, with `IStagePlanning` and `IStageCapacity`) |

The stage binds no models. Its reuse policy is `gpu_complete`: its inputs may
be reused after the GPU work completes. It is collection-independent: it keeps
no state between blocks or collections.

## Inputs and outputs

| Port | Direction | Contract | Required | Notes |
| --- | --- | --- | --- | --- |
| `array_in` | input | `DetectionMapBlock` (id 10, version 1.0) | no | Must carry `presence` 0 (rdmap only), as the PD range-Doppler stage and the FMCW Doppler FFT and receive-combine stages publish it. |
| `frame_out` | output | `DetectionMapBlock` (id 10, version 1.0) | yes | `presence` 1: `rdmap`, `power`, `noise_estimate`, `rdmap_detects` all present. |

The input is optional per block. A block for which the producer published no
map gets no GPU work and no output. A CPI that spans several blocks yields one
map on its last block, so CFAR runs once per CPI.

Output fields (each `[B, D, R]`, device memory):

| Field | Type | Content |
| --- | --- | --- |
| `rdmap` | input dtype | device copy of the input map |
| `power` | real type of the input | $P$ |
| `noise_estimate` | real type of the input | $S$, the training-cell power sum (not divided by $N$) |
| `rdmap_detects` | real type of the input | metric: $\rho$ where $\rho>1$, else 0 |

The output header is the block's header with `presence` set to 1; `tnow`, the
Doppler window record and the range taper record are copied from the input;
`policy` is set to `strict`; the map axes (`MapAxes`) of the input port are
forwarded unchanged to the output port. CFAR neither crops nor decimates.

The stage accepts `rdmap` capacities of dtype `f32`, `f64`, `c64` or `c128`
with shape rank 3. The shipped PD and FMCW stages publish `c64`.

## Parameters

From `curf-run --describe curf.dsp_cfar.cfar`; no other keys are accepted
(`additionalProperties: false`). Defaults and the rule for the false-alarm
probability come from `src/simulator/plugins/dsp_cfar/src/stage_cfar.cpp`
(`pfa`, `describe`) and `src/signal/detection/cfar.cu` (`geometry`,
`stage_configuration`).

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `doppler_train` | integer | Doppler bins per side | required | 0 to 4294967295 | Training cells on each side of the guard rectangle along Doppler. |
| `doppler_guard` | integer | Doppler bins per side | required | 0 to 4294967295 | Guard cells on each side of the cell under test along Doppler. |
| `range_train` | integer | range bins per side | required | 0 to 4294967295 | Training cells on each side along range. |
| `range_guard` | integer | range bins per side | required | 0 to 4294967295 | Guard cells on each side along range. |
| `fa_prob` | number | none (probability) | none; exactly one of `fa_prob` and `fa_prob_bits` is required | (0, 1), both ends excluded | $P_f$ in $\alpha = P_f^{-1/N}-1$. |
| `fa_prob_bits` | string | none | none; see `fa_prob` | exactly 16 lowercase hex characters encoding a value in (0, 1) | The IEEE-754 binary64 bit pattern of $P_f$, first character most significant. Gives an exact bit pattern. |

Give exactly one of `fa_prob` and `fa_prob_bits`; both descriptions in
`--describe` say so, but the schema marks neither key required. Giving both,
or neither, fails composition with `exactly one CFAR Pfa field is required` at
`$.stages.<name>.capacity`. A `fa_prob` of 0, 1 or outside them is refused by
the schema at `$.stages.<name>.params.fa_prob` (`value must be greater than the
minimum`, `value must be less than the maximum`, `value below minimum` or
`value above maximum`), so `--validate` reports it. A `fa_prob_bits` pattern
that decodes to a value outside $(0,1)$, including 0, 1, an infinity or NaN,
is refused when the stage derives its output capacity, with
`CFAR fa_prob_bits must encode a value in (0, 1)` at
`$.stages.<name>.capacity` (`pfa` in `stage_cfar.cpp`).

At composition, the mask extents, mask element count, `D`, `R`, and map
element count must each fit in a signed 32-bit index. Both map axes must be
positive. With `doppler_train: 0` and `range_train: 0` the mask has no training
cells, so $N = 0$ everywhere and the metric is NaN. A train or guard count larger than the map is accepted; edge
cells then have fewer or no training cells, and a cell with none gets a NaN
metric.

## How to enable

Load the plug-in and place the stage after a stage that publishes a
`DetectionMapBlock` (here PD range-Doppler). The pipeline
`examples/simulation/plugins/custom-cfar/config/baseline.yaml` contains this stage; the
relevant part is:

```yaml
stages:
  cfar:
    type: curf.dsp_cfar.cfar
    params:
      doppler_train: 2
      doppler_guard: 1
      range_train: 4
      range_guard: 1
      fa_prob: 0.0001
flows:
- [doppler.frame_out, cfar.array_in]
- [cfar.frame_out, clusters.frame]
- [cfar.frame_out, detections.frame]
```

Validate it:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/plugins/custom-cfar/config/baseline.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

The output is `{"valid":true}`. To run it, add
`--set` for the two writer directories, as the example README describes. The
FMCW example `examples/simulation/scenarios/fmcw/point-target/pipeline-rdm.yaml` places
the same stage after `curf.dsp_fmcw_fft.doppler_fft`. Pipelines generated from a
PD or FMCW scenario file contain this stage with the defaults
`doppler_train: 2`, `doppler_guard: 1`, `range_train: 4`, `range_guard: 1`
and `fa_prob: 1.0e-4` (`src/simulator/scenario/src/pd.cpp`, `cfar_params`), which
`processing.cfar` in the scenario overrides key by key. When
`processing.cfar` gives `fa_prob_bits`, the default `fa_prob` is left out.

## Cost and memory

The stage reports the private coefficient table to the memory planner at
configure time. It stores one `f64` value per possible training count up to
the clipped outer-window area. If the table would be as large as the configured
plane, the stage evaluates coefficients on demand and reports no allocation.

The four output maps are runtime-owned and charged separately: for `c64`
input, one `c64` map plus three `f32` maps of `B * D * R` elements, 20 bytes
per cell. The `rdmap` copy is a device-to-device copy of the whole input map
on every block that has a map.

Compute cost grows with the number of in-bounds training cells. When a table fits, `prepare` fills it and synchronizes its stream. Execution
submits work without waiting for the GPU.

## Limits

- Cell averaging only. There is no ordered-statistic, smallest-of, greatest-of
  or censored variant, and the training window is a fixed rectangle. A
  different detector replaces the whole stage; see the stage author guide in
  [Write a stage](../../../how-to/simulation/plugins/write-a-stage.md).
- The threshold is applied per cell with a single $P_f$; there is no
  range-dependent or clutter-map threshold.
- The stage works on complete CPI maps only. It has no streaming or
  partial-map mode.
- It does not cluster, merge or localize detections; use
  [dsp_cluster](dsp_cluster.md) for that.
- `execute` rejects an input whose header differs from the block's in run,
  scenario, receiver, block, window, transmission count, epoch, scene version
  or provenance, whose `presence` is not 0, or whose shape or dtype differs
  from the capacity learned at composition.
- It does not support CUDA stream capture.
- A pipeline that contains the stage and sets `execution.memory_plan` is
  supported: the stage implements stage planning, accepts blocks of 1 to 512
  windows with one transmission per window, and reports its private
  allocations to the planner.
- Cells whose $S$ and $P$ are both zero give NaN metrics (see Algorithm).

## Tests

From `ctest -N` on the registered build.

| Test | What it covers for this plug-in |
| --- | --- |
| `absent_outputs.cfar_writer_run` | CFAR and the detection writer through `curf-run` when the producer publishes a map only on odd blocks: output only for published blocks, the bright cell detected on each. |
| `map_axes.forward` | CFAR forwards its input's `MapAxes` unchanged to its output port, or none when the input has none. |
| `map_axes.cluster_bistatic` | CFAR output with bistatic axes feeds clustering and the axes keep their geometry. |
| `physics.pipeline.cpi_end_to_end` | One multi-block CPI through the PD chain: the map and the CFAR result are published once, on the last block, and the CFAR noise estimate and detections match a NumPy CA-CFAR over the same map (same detections and NaN count). |
| `physics.pipeline.fmcw` | FMCW chain: the detection frame carries the axes, CFAR detects the targets, and the example maps match the independent clipped-ring reference. |
| `cpi_blocks.equivalence` | A CPI split into several blocks gives byte-identical CFAR outputs to the same CPI in one block. |
| `cfar.pfa_range` | `fa_prob` outside $(0,1)$ is refused by the schema at its key; `fa_prob_bits` encoding 0, 1, Inf or NaN is refused at the capacity step; values just inside the interval are accepted. |
| `cfar.swapped_window` | A map smaller than its training window with one +Inf cell: the noise map equals the unswapped zero-padded sum, +Inf where the Inf cell is under a training cell and exact elsewhere, never NaN. |
| `custom_cfar.build`, `custom_cfar.runs` | A replacement CFAR stage built out of tree runs in place of this one; `baseline.yaml` uses this stage as the reference. |
