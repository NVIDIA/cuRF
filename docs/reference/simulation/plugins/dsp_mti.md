<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_mti

## Purpose

`dsp_mti` registers one stage, `curf.dsp_mti.mti`. It applies a three-pulse
moving-target-indication (MTI) canceller along the pulse axis of a
pulse-by-range array. A return that is the same from pulse to pulse, such as
stationary clutter, is removed; a return that changes from pulse to pulse is
kept. It runs on the GPU.

The plug-in file is `<install-prefix>/lib/curf/plugins/libcurf_dsp_mti_plugin.so`. The
plug-in uses the checked `curf_suppress_clutter` API with
`CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH`.

## Algorithm

The input is an array `x[c, p, s]` (channel, pulse, range sample) with $P \ge 2$
pulses. Each `(c, s)` column is filtered independently along $p$ with the
fixed coefficients $[1, -2, 1]$:

```math
y[p] = \begin{cases}
x[1] - x[0] & p = 0 \\
x[p-1] - 2\,x[p] + x[p+1] & 0 < p < P-1 \\
x[P-1] - x[P-2] & p = P-1
\end{cases}
```

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $x[p]$ | input sample of one channel and range bin at pulse $p$ | input units |
| $y[p]$ | output sample | input units |
| $P$ | number of pulses in the block | pulses |

The first and last pulse use a one-sided first difference because the
second difference needs both neighbors. For $P = 2$ both outputs equal
$x[1]-x[0]$. For complex inputs the constant 2 is complex, so real and
imaginary parts are filtered alike. There is no scaling or normalization.

For samples a pulse repetition interval $T$ apart, the interior response is
$H(f) = e^{j2\pi fT} - 2 + e^{-j2\pi fT}$, with $|H(f)| = 4\sin^2(\pi f T)$:
zero gain at Doppler 0 and at every multiple of the PRF, gain 4 at half the
PRF. A target whose Doppler is near a multiple of the PRF is cancelled with
the clutter (blind speed).

The stage calls checked clutter suppression with
`CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH`. A single CUDA kernel handles
interior and endpoint samples.

## What it registers

| Type name | Kind | Interface |
| --- | --- | --- |
| `curf.dsp_mti.mti` | stage | stage (`IStage` with `IStageCapacity`) |

The stage binds no models. Its reuse policy is `gpu_complete`. It is
collection-independent.

## Inputs and outputs

| Port | Direction | Contract | Required |
| --- | --- | --- | --- |
| `array_in` | input | `PulseArrayBlock` (id 9, version 1.0) | yes |
| `array_out` | output | `PulseArrayBlock` (id 9, version 1.0) | yes |

The data tensor is `[channel, pulse, sample]` on the GPU. The output has the
input's dtype and shape. Accepted dtypes: `f32`, `f64`, `c64`, `c128`. The map
axes (`MapAxes`) of the input port and the matched-filter taper record
(`range_taper`) of the input block are passed to the output unchanged: MTI
keeps the range bins. The output header is the block's header with `presence`
0.

## Parameters

None. `curf-run --describe curf.dsp_mti.mti` lists no keys; its description
states the filter and that each block is filtered on its own. The dtype and
shape come from the input port at composition. The only accepted `params` value
is an empty map.

Limits checked at composition and per block (`describe` in
`src/simulator/plugins/dsp_mti/src/stage_mti.cpp`): rank 3, at least 2 pulses, at most
$2^{31}-1$ elements and each shape and stride at most $2^{31}-1$.

## How to enable

Place the stage between a stage that publishes a pulse array and the Doppler
stage. Starting from `examples/simulation/plugins/custom-cfar/config/baseline.yaml`, add
the stage and change two flows:

```yaml
stages:
  mti:
    type: curf.dsp_mti.mti
    params: {}
flows:
- [compress.array_out, mti.array_in]
- [mti.array_out, doppler.array_in]
```

in place of `- [compress.array_out, doppler.array_in]`. Validate the edited
pipeline with:

```bash
<install-prefix>/bin/curf-run <edited-pipeline>.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_mti_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

The output is `{"valid":true}`. No shipped scenario generator inserts this
stage; it is used by editing a pipeline config.

## Cost and memory

The runtime owns the output array and stream. The stage uses no private
device storage. One kernel per block performs $O(C \cdot P \cdot S)$ element
operations, and `execute` returns after submission.

## Limits

- **Stage planning is not implemented.** The stage class implements `IStage`
  and `IStageCapacity` only; it does not implement `IStagePlanning`
  (`src/simulator/plugins/dsp_mti/src/stage_mti.cpp`, class `MtiStage`). A pipeline with
  `execution.memory_plan` cannot contain it. Composition refuses such a
  pipeline at `$.stages.<name>` with `stage <name> (curf.dsp_mti.mti) has no
  memory planning contract and cannot be used with execution.memory_plan`, so
  `curf-run --validate` reports it (exit status 2). Verified with the
  pipeline above plus `execution.memory_plan: {pulses_per_block: 32}`. Without
  `memory_plan` the same pipeline validates and runs.
- The filter keeps no state between blocks. When a CPI spans several blocks,
  each block is filtered on its own and its first and last pulse take the
  one-sided form. Use it where one block holds the whole CPI. A 32-pulse CPI cut
  into two blocks of 16 runs to completion with this stage.
- A block whose pulse count differs from the capacity learned at composition
  (for example a shorter last block) is refused: `MTI input identity, shape or
  device differs`.
- The coefficients are fixed at $[1,-2,1]$. There is no variable-order canceller,
  no staggered-PRF compensation and no clutter-notch width control.
- It cancels along the pulse axis only. It does not remove clutter that moves
  (platform motion, sea or land clutter with Doppler spread) and it removes a
  target at zero Doppler.
- Input may be a CUDA or CUDA-managed tensor on the stream's device. Output
  must be a disjoint, dense CUDA tensor on that device. The stream must have
  a nondefault handle.

## Tests

| Test | What it covers for this plug-in |
| --- | --- |
| `map_axes.forward` | The stage forwards its input's `MapAxes` unchanged to its output port, or none when the input has none. This test calls `output_capacities` only; it does not execute the filter. |
| `curf_run.planning_contract` | `examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml` with this stage, named `mti`, between pulse compression and range-Doppler and `execution.memory_plan: {pulses_per_block: 32}` fails `--validate` (exit 2) with `$.stages.mti: stage mti (curf.dsp_mti.mti) has no memory planning contract and cannot be used with execution.memory_plan`. |
| `mti.execute` | Runs the stage on all four supported dtypes with edge and interior impulses, DC rejection, independent split-block endpoints, short pulse counts, and unchanged block identity and range taper. |
