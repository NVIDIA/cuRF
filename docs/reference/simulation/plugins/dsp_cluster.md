<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_cluster

## Purpose

`dsp_cluster` registers one stage, `curf.dsp_cluster.detection_cluster`. It takes the
complete CFAR output of one CPI, selects the cells CFAR marked as detections,
groups neighboring detections with DBSCAN, and publishes the detections with
their cluster labels, weights, noise estimates, phases, core-point indices and
physical coordinates (range, Doppler, radial velocity). It clusters on the GPU.

The plug-in file is `<install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so`. The
stage calls cuRF's checked sparse compaction and DBSCAN operations. The
dense maps stay on the GPU. The sparse results are published in pinned host
memory.

## Algorithm

**Detection rows.** The stage reads the four maps of a `DetectionMapBlock`
(`rdmap`, `power`, `noise_estimate`, `rdmap_detects`), each `[B, D, R]`. In
row-major cell order (batch slowest, range fastest) it keeps every cell with
`rdmap_detects > 0` as one row. NaN metrics fail the test and are not rows.
For row $i$ at cell $(b_i, d_i, r_i)$:

```math
\mathbf{s}_i = (b_i, d_i, r_i), \qquad
w_i = \frac{P_i}{S_i}, \qquad
n_i = S_i, \qquad
\varphi_i = \operatorname{atan2}\big(\operatorname{Im} x_i,\; \operatorname{Re} x_i\big)
```

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $\mathbf{s}_i$ | bin indices of the detection (`samples`) | bins |
| $P_i$ | `power` at the cell | input units squared |
| $S_i$ | `noise_estimate` at the cell: the CFAR training-cell power sum, not a mean | input units squared |
| $w_i$ | `weights` | dimensionless |
| $x_i$ | `rdmap` value | input amplitude units |
| $\varphi_i$ | `phase` | rad |

The stage gathers these attributes from the selected GPU rows.

**Connectivity rule.** Let $e = (e_b, e_d, e_r)$ be `cluster_extents`. A
negative extent is replaced by $+\infty$, so that axis contributes zero
distance. Rows $i$ and $j$ are neighbors when their normalized distance is at
most one:

```math
\text{Euclidean:}\quad \sum_{k\in\{b,d,r\}} \left(\frac{s_{ik}-s_{jk}}{e_k}\right)^2 \le 1,
\qquad
\text{Manhattan:}\quad \sum_{k\in\{b,d,r\}} \frac{|s_{ik}-s_{jk}|}{e_k} \le 1
```

With the Euclidean metric the left side is
the squared normalized distance, so the condition is a distance of at most one
in the normalized space. Every row is its own neighbor, so a row's neighbor
count includes itself. A row is a **core** row when its neighbor count is at
least `min_samples`.

**Cluster growth.** The shared solver connects core neighbors, orders
components by their smallest core row, and assigns ambiguous border points to
the component with the smallest core row. Isolated detections that cannot
join a component receive label −1. The stage normalizes each bin coordinate
in binary64 before computing distance.

**Physical coordinates** (`Stage::execute` in
`src/simulator/plugins/dsp_cluster/src/stage_cluster.cu`). With the map axes the input
port carries (`MapAxes`: range origin $r_0$ and spacing $\Delta r$, Doppler
spacing $\Delta f$, velocity spacing $\Delta v$, zero-Doppler bin $d_0$):

```math
\text{range}_i = r_0 + r_i\,\Delta r, \qquad
f_i = (d_i - d_0)\,\Delta f, \qquad
v_i = (d_i - d_0)\,\Delta v
```

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $r_0$ | `range_origin_m` | m |
| $\Delta r$ | `range_bin_spacing_m` | m per bin |
| $\Delta f$ | `doppler_bin_spacing_hz` | Hz per bin |
| $\Delta v$ | `velocity_bin_spacing_mps`, signed | m/s per bin |
| $d_0$ | `doppler_zero_bin` | bin index |

With bistatic axes (`geometry: bistatic`) the same three columns are the range
sum $R_t+R_r$ in m, the Doppler shift in Hz and the range-rate sum in m/s. The
published `axes` record which.

## What it registers

| Type name | Kind | Interface |
| --- | --- | --- |
| `curf.dsp_cluster.detection_cluster` | stage | GPU stage with host publication |

The stage binds no models. Its reuse policy is `block_retired`. It is
collection-independent.

## Inputs and outputs

| Port | Direction | Contract | Required |
| --- | --- | --- | --- |
| `frame` | input | `DetectionMapBlock` (id 10, version 1.0) | no |
| `clusters` | output | `DetectionClustersBlock` (id 11, version 1.0) | yes |

The input must have `presence` 1, as CFAR publishes it (all four maps), and
`rdmap` must be `c64` with rank 3. The stage consumes the runtime GPU maps directly.

The input is optional per block. A block for which the producer published no
map gets no work and no `clusters` output. A CPI that spans several blocks
yields one map on its last block, so the stage clusters once per CPI, on that
block. The port must still be connected: composition fails at
`$.stages.<name>.capacity` with `clustering input frame is not connected`
otherwise.

The input port must carry both a range axis and a Doppler axis. Composition
fails at `$.stages.<name>.capacity` when the producing chain does not publish
them: PD pulse compression publishes the range axis and PD range-Doppler adds
the Doppler axis; the FMCW range FFT and Doppler FFT publish them only when
their `timeline` and `waveform` models are bound (the Doppler axis also needs a
timeline whose selected chirps are uniformly spaced). CFAR forwards both.

Output tensors (host memory; capacity is `max_detections` = $M_{\max}$ rows,
the published views are cut to the actual row count $M$):

| Field | Type | Shape | Content |
| --- | --- | --- | --- |
| `samples` | i64 | `[M, 3]` | `[batch, Doppler, range]` bin indices |
| `labels` | i64 | `[M]` | cluster label, $-1$ for noise |
| `weights` | f32 | `[M]` | $P/S$ |
| `noise_estimate` | f32 | `[M]` | $S$ |
| `phase` | f32 | `[M]` | rad |
| `core_indices` | i64 | `[K]` | row indices of core rows, $K \le M$ |
| `physical_coordinates` | f64 | `[M, 3]` | range in m, Doppler in Hz, radial velocity in m/s (bistatic: range sum, Doppler, range-rate sum) |

Record fields besides the tensors: `header` is the input's header with
contract id 11 and `presence` 0; `tnow` and `policy` are copied from the input;
`source_shape` is the input map shape `[B, D, R]`; `cluster_count` is the number
of clusters (noise is not counted); `axes` is the input port's `MapAxes`.

Every cluster is kept whole: rows with equal nonnegative label are the members.
The stage does not reduce clusters to centroids or extrema. The checked group-reduction API provides those operations. An empty frame gives zero rows and zero clusters, also
after a nonempty frame. Keep the output lease while using the views; they
borrow the runtime's message storage.

## Parameters

From `curf-run --describe curf.dsp_cluster.detection_cluster`; no other keys are
accepted. Defaults and extra checks come from
`src/simulator/plugins/dsp_cluster/src/stage_cluster.cu` (`describe`).

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `max_detections` | integer | detections | required | 1 to 16,384, and at most the number of cells in the input map (`B * D * R`) | Row capacity of the outputs and of the solver storage. A frame with more detection rows fails the run with `clustering detection capacity exceeded` (status `work_limit`). |
| `cluster_extents` | array of 3 numbers | bins | required | exactly 3 finite numbers `[batch, Doppler, range]`; none may be 0 or NaN | Neighborhood size per axis. A positive value scales that axis in the distance; a negative value removes the axis from the distance. |
| `min_samples` | integer | detections (counting the row itself) | 1 | 1 to 2147483647 | Neighbor count at which a row becomes a core row. |
| `metric` | string | none | `euclidean` | `euclidean`, `manhattan` | Distance in the neighbor rule. |
| `n_jobs` | integer | none | absent | 1 | Accepted for existing scenarios. It has no effect on GPU execution. |

Composition also rejects a Doppler zero bin outside the map, a nonfinite range
origin, nonpositive or nonfinite range or Doppler spacing, and a zero or
nonfinite velocity spacing.

## How to enable

Place the stage after CFAR. The pipeline
`examples/simulation/plugins/custom-cfar/config/baseline.yaml` contains it:

```yaml
stages:
  clusters:
    type: curf.dsp_cluster.detection_cluster
    params: {max_detections: 512, cluster_extents: [-1, 2, 2]}
flows:
- [cfar.frame_out, clusters.frame]
```

`cluster_extents: [-1, 2, 2]` ignores the batch axis and links detections
within two Doppler bins and two range bins (Euclidean, normalized). Validate:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/plugins/custom-cfar/config/baseline.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

The output is `{"valid":true}`. No shipped writer stage consumes the
`clusters` port; the output is available to a program that uses the runtime's
`Session` API or to a stage you write (see
[Write a stage](../../../how-to/simulation/plugins/write-a-stage.md)).

## Cost and memory

The stage plans fixed device storage for the dense selection mask, sparse
rows, and status values, and pinned storage for publication. Discovery sizes
scan and sort scratch on the execution GPU. The planner charges one CUDA
workspace sized for the larger operation. Compaction and DBSCAN reuse it in
stream order. Dense neighborhoods can still require quadratic work. The stage
waits for the sparse results before publishing, once per complete CPI.

## Limits

- The input `rdmap` must be `c64`; `f64` and `c128` maps are refused at
  composition.
- GPU DBSCAN sorts by a sweep coordinate and checks the full distance for
  candidate neighbors. Dense neighborhoods can still require $O(M^2)$ work.
- Distances use bin indices scaled by `cluster_extents`, not physical units; a
  neighborhood is the same number of bins at every range and Doppler.
- A cluster is a connected set under the rule above. Border rows belong to the
  component with the lowest label among their core neighbors. Component
  labels follow the first core row in the source scan order.
- The output is host memory only. There is no device-side cluster output.

## Tests

| Test | What it covers for this plug-in |
| --- | --- |
| `map_axes.cluster_bistatic` | CFAR output with bistatic axes through this stage: the published block carries the input axes unchanged (geometry included), and the bright cell's physical coordinates are `[origin + r * spacing, (d - zero) * Doppler step, (d - zero) * range-rate step]`. |
| `detection_cluster.multi_block` | `examples/simulation/plugins/custom-cfar/config/baseline.yaml` with its 32-window CPI run as one block, as two blocks of 16, and with `execution.memory_plan: {}`: the split run publishes no clusters on block 0 and, on block 1, the same clusters as the single-block run; the planned run publishes clusters once, equal to the single-block run's (counts, source map shape, axes and every row of all seven tensors, bit for bit). |
| `custom_cfar.build`, `custom_cfar.runs` | Pipelines that include this stage after a replacement CFAR run to completion; the tests make no assertion on the stage's outputs. |
| `detection_cluster.stage_frames` | Checks all seven tensors against an independent reference across empty, mixed, ambiguous-border and dense frames. Verifies both metrics and the capacity error. |
