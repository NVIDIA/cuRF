<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Detection, sparse access, and grouping

Link to `cuRF::signal` or `cuRF::processing` for the checked C11 and
C++20 interfaces. See `curf/signal/cfar.{h,hpp}`,
`curf/signal/sparse.{h,hpp}`, and `curf/signal/grouping.{h,hpp}`.
Device payloads use caller-owned DLPack tensors or the shared optional MatX
adapters. All operations take explicit CUDA streams. Sizing uses metadata only.
Execution accepts separated positive strides and aligned byte offsets. Distinct
input and output roles must have disjoint address ranges.

## CFAR

Form finite nonnegative linear power, then select CA, GO, SO, or OS. A 1D
call selects a logical axis. Negative axes count back from the trailing axis. A 2D call tests
the trailing Doppler and range axes. Other dimensions are independent.
CA and OS use the clipped rectangular training ring in 2D. GO and SO use the
same ring and average cells separately for negative and positive offsets of
each axis. A diagonal cell contributes to both applicable axis means.
GO takes the largest available mean and SO the smallest. A sole available
axis supplies the statistic. OS uses an ascending zero-based rank, clamped to
the available training count minus one. Circular 1D windows must fit without
revisiting any cell. The 2D boundary is clipped. In C++, use `make_cfar_stencil_1d` or
`make_cfar_stencil_2d` to specify the dimensionality explicitly. The
`CfarOutputs` overloads of `cfar` and `cfar_calibrated` accept named dense
and sparse roles. `CfarOptions` controls the 1D axis, peak radii, ordering
and partial-result policy. For 2D or trailing-axis 1D, omit the axis option.

The threshold is the calibrated multiplier times the local statistic, rounded
to the power tensor's precision. A detection requires strictly greater power.
A positive CUT passes a valid zero threshold and has infinite margin. A test
with no references, invalid power, or an unrepresentable threshold has NaN
diagnostics and an explicit status bit. Sparse collection status combines the
numerical outcomes of the evaluated cells. The sparse-only path allocates a
candidate mask internally. Dense threshold and noise maps are caller-selected
outputs. Sparse diagnostics gather corresponding dense results if supplied.
For any remaining diagnostics, CFAR evaluates the stencil at retained coordinates.

The range–Doppler cascade uses two compatible 1D calibrations. The Doppler
pass runs on range candidates, drawing its training powers from the original
map. The sparse prefix contains cells passing both passes, with optional
candidate-only peak suppression before selection. Separate range and Doppler
diagnostics preserve each pass's threshold and statistic. C++ callers can
use `CfarCascadeOutputs` and `CfarCascadeOptions` for either prepared or one-shot
execution. For sizing, call `cfar_requirements<T>(power, 2, -1, capacity)`
or the C requirements query with the same dimensions, axis, and capacity.
The returned `diagnostic` requirements apply to each of the four optional
range and Doppler diagnostic tensors. Per-pass margins can be derived from the original power at the
reported coordinate and the corresponding threshold. One-shot cascade
preparation uses the supplied seed for range and XORs it with
`CURF_CFAR_DOPPLER_SEED_XOR` for Doppler.

### Supplied power thresholds

Use `cfar_with_threshold<T>` in C++ or `curf_cfar_with_threshold` in C
to compare linear power with a caller-supplied threshold without preparing a
calibration. Supply either a scalar or a CUDA tensor matching the power tensor's
full logical shape and dtype. A strided map is allowed. In C, pass a null
`threshold_map` to use the scalar. For example, for a 2D Doppler–range grid:

```cpp
using curf::signal::cfar_with_threshold;

cfar_with_threshold<float>(power, 12.0, 2, outputs);
cfar_with_threshold<float>(power, threshold_map, 2, outputs);
```

Use the same requirements query and axis, peak, ordering, and capacity options as
calibrated CFAR. Both calls use strict `power > threshold` and can return dense
or sparse thresholds, margins, and status. Omit the noise outputs because the
comparison does no training. Bad scalar thresholds are rejected before
submission. Negative or nonfinite map values invalidate only their cells and
set `CURF_CFAR_INVALID_THRESHOLD` in requested cell and collection status.
The operation is asynchronous and the map can be updated between CUDA Graph
replays using the same storage.

### Calibration

C++ planning and preparation take the same `CfarFitOptions` as one-shot
execution. For example, set `{.trials = 1000000, .seed = 23}` to override
the trial budget and seed. `CfarCalibration::import` takes a
`CfarTableFormat` and defaults to `CfarTableFormat::native`.

`plan_cfar_calibration` is host-only. It describes actual geometry coverage,
the sampling budget, and the retained upper-tail rank before any device work.
Prepare reusable coefficients with `CfarCalibration::prepare` or
`curf_cfar_prepare`. Preparation waits for coefficient creation and
upload. Keep the immutable calibration on its original CUDA context until all
queued calls and graphs that borrow it have retired. Functional calls prepare
coefficients and wait for execution before releasing them. Prepare once and
reuse the artifact for repeated frames.

**Automatic Monte Carlo budgets can make one-shot calls expensive.** At low
Pfa, sampled calibration can run billions of trials and synchronize after
each batch. Inspect `total_trials` with `plan_cfar_calibration` before submitting,
especially for 2D GO/SO. Use explicit preparation when the fit is expensive
and reuse the resulting coefficients.

Set the positive integer number of equal-scale independent power looks per
cell. The model assumes an independent CUT and independent training cells
before any sharing of a training cell between GO/SO side means. CA uses
Gamma-tail inversion. Single-look OS uses its exponential order-statistic
formula. GO, SO and multiple-look OS estimate a ratio quantile using seeded
Philox in batches of up to 1,048,576. For small tails, each device batch is sorted and
only its relevant upper tail is copied. The host selects the final quantile.
Reflected GO/SO windows share one generated coefficient when their signed
training regions have the same distribution. Imports keep their supplied values.

The automatic sampling budget defaults to a relative Pfa band of ±10% at
95% order-statistic coverage per pattern. A positive override uses exactly
the supplied trials per pattern. Preparation emits a stderr warning if
calculated coverage falls short or the budget expects fewer than 100 tail
events. Both outcomes are recorded in calibration metadata. The default seed
is `CURF_CFAR_DEFAULT_SEED`. Supported limits are 1,024 looks, 16,384 cells
in the largest reachable outer window, 512 OS references, 10^12 trials per
geometry and 2^24 retained ratios. Analytic methods validate the trial limit
and ignore an in-range override. OS device scratch uses 32-, 128-, or
512-reference tiers selected from the reachable stencil. The budget query
helps choose offline preparation or a supplied coefficient table for
expensive cases.

Native CA and OS tables index the available training count. For GO/SO with a
clipped axis, represent each clipped position at either edge and one full
interior position if present. The axis has `min(extent, 2*half_width+1)`
positions, ordered from its low to high edge. In 2D the table indexes the
Cartesian product in Doppler-major order. A circular 1D table has one entry.
`CURF_CFAR_HOLOSCAN_TABLE` imports the compact Holoscan Radar 1.0 2D GO/SO
table. Its index takes the smaller nonzero side count per axis and repeats
that operation across axes. The conversion publishes native-order
coefficients and retains source provenance. Select
`CURF_CFAR_HOLOSCAN_LEGACY_TABLE` for tables fitted with the older
empty-axis rule. Legacy SO imports require both axes at every reachable test.
Declared coefficient coverage and finite positive values are verified on
import. Imported Pfa is unknown.

## Sparse access and grouping

Standalone clipped peak suppression uses explicit logical axes and radii.
Negative axes count back from the trailing axis.
With a candidate mask, only candidates compete; equal powers favor the
lower row-major coordinate. Compact masks into caller-sized coordinate
tensors using logical scan order or global descending power with the same
tie rule. Each collection publishes the number written and a separate overflow
flag. With require-complete, overflow additionally marks incomplete status.

C++ expansion uses `ExpandDetectionOutputs` for the result buffers and
`ExpandDetectionOptions` for the counts and upstream metadata. Pass device
counts to lookup, expansion and group operations to guard active
prefixes before reading indices, points, labels or attributes. Lookup fills
inactive and invalid rows with NaN. Expansion flattens actual child counts in
parent/slot order and writes both provenance indices. Propagate the upstream
status and overflow when composing stages. A segmented scan checks child-count
sums and parallel scatter writes the retained parent and slot indices. Attribute
gather preserves trailing dimensions such as azimuth/elevation pairs and accepts
float and integer payloads. Omit child slots to gather complete parent or
representative rows. In C++, leave `GatherDetectionOptions::child_slots`
empty and pass `false` to `gather_detection_requirements`. In C, use
`curf_gather_parent_requirements` to size that form. Inactive entries are NaN for floats and zero for
integers. Callers choose their own feature columns, units and scale.

DBSCAN uses normalized Euclidean distance, including the point itself in
`min_points`. A scalar radius broadcasts and a zero column radius ignores
that column. The smallest core row identifies a connected component and
determines the assignment of an ambiguous border point. Cluster IDs follow
component order or descending size with component-order ties. Optional size
capacity affects only the size output. Active noise is `-1` and
inactive/invalid rows are `-2`. The implementation supports up to 16,384
rows per collection and 64 features. Each collection chooses the positive-radius
feature with the largest range divided by its radius, using eligible rows only.
It checks the full metric for candidates during core detection, connectivity
and border assignment. Atomic path halving shortens parent chains while
preserving the lowest core root. Dense candidate neighborhoods can still
require quadratic work.
Root numbering uses stable
device sorting and parallel scatter. Size outputs and size ranking use a
device histogram.

The C API exposes explicit workspace management. Query the required bytes with
`curf_compact_detections_scan_workspace_size` and `curf_dbscan_workspace_size`.
Their explicit workspace entry points take a disjoint, 256-byte aligned CUDA
byte vector. The same allocation can serve both operations in stream order.
Set the DBSCAN histogram argument when requesting cluster sizes or size-based
ordering.

The C `curf_dbscan` call requires a positive radius on at least one feature.
`curf_dbscan_ex` and the C++ `dbscan` overload accept either Euclidean or
Manhattan distance and can write a byte `core_mask` identifying eligible core
rows. A zero radius ignores that feature. When every radius is zero, all
eligible rows are neighbors. C++ DBSCAN takes `DbscanOutputs` and optional
`DbscanOptions`. Each group
reduction takes `GroupOutputs` and optional `GroupOptions` or
`GroupCentroidOptions`, depending on whether it accepts weights.

Group reductions take compact IDs and an explicit host or device group
count. Point-based reductions accept up to 64 features. The caller's output
capacity bounds IDs. Both noise and excluded DBSCAN
rows are skipped while their upstream status is preserved. Active members are
stably grouped once so reductions visit only each group's own rows. First and
argmax choose actual rows. Centroids use optional finite nonnegative weights with positive
group total. Nearest-member selection can reuse supplied centers or return
centers computed during the same call. Exact selection ties favor the lowest
input row. The chosen row remains an index into the caller's feature matrix.
Reductions assign one thread per group, so a small number of large groups
limits GPU parallelism.

## Packed I/Q

The independent `curf/io/packed_iq.{h,hpp}` decoder is part of
`cuRF::processing`. It accepts CUDA byte vectors and emits caller-owned
complex float or double vectors. Supply independent I and Q widths of 1 to
32 bits, starting positions, sample and row strides, source and code bit
order, and byte order. Per-component placement describes both interleaved and
planar storage. The final row can be short. Supported mappings are unsigned,
two's complement, offset binary and device code-level lookup, then scale and
bias. The decoder reads only the bytes intersecting each field. Sizing returns
the minimum required logical source bytes. In C++, pass named fields to
`make_packed_iq_component` through `PackedIqComponentSpec`, including the
stream and code bit orders. This codec acts on explicit packed
bytes. CPHD CI2 and CI4 are format-specific byte-aligned complex integer
profiles, and native integer-input FFT conversion operates on already
interpreted samples. The generic decoder has no format dependencies.
The qualified profile uses CUDA tensors with one logical output axis.
CPU decoding and multidimensional output descriptors are outside that profile.

## Qualification

The F4 tests exercise checked C and C++ APIs, independent stencils for every
method, top-C and cascade diagnostic order, deterministic DBSCAN, real-member
selection, and independent packed bytes. The statistical test fits separate
coefficients and independently estimates false-alarm probabilities using
fixed numbers of host-generated training samples. The oracle conditions on
normalized training powers and integrates the common training total and CUT. The
measured matrix uses Pfa targets of 10⁻³ and 10⁻⁴, one and two independent
looks, guarded and unguarded clipped 1D stencils, circular 1D stencils, and
clipped 2D corners, edges and interior. At 10⁻⁴ the matrix also exercises
guarded and single-axis 2D GO/SO with two looks and rank-clamped 2D OS with
one and two looks. The test reports held-out uncertainty
and fitted order-statistic coverage separately. Its acceptance bound combines
holdout variance with the fitted Beta order-statistic variance for sampled
entries. A separate two-direction case models the common CUT explicitly
and executes the cascade against a CPU oracle. Correlated application noise
requires its own calibration and qualification.

The warmed fixed-capacity replay profile covers prepared CFAR and ranked selection,
count-aware lookup, DBSCAN, group reduction, expansion, attribute gather and
packed I/Q with changing payloads, zero detections and overflow. Keep tensor
addresses and the prepared owner live through graph retirement. Calibration
preparation is eager, and repeated one-shot execution recalibrates each time.
CFAR walks each stencil per cell using strided indexing and overflow-resistant
running means. Standalone peak suppression uses per-thread neighborhood
state sized for the supported general-rank traversal.
CFAR uses a one-byte candidate mask per
cell, with an additional mask when NMS is requested. Scan-order compaction
uses one 64-bit prefix value per cell plus CUB temporary storage. Ranked
selection stably sorts per-cell power/index pairs independently in each
collection, using input and output arrays plus CUB temporary storage.
When segmented sorting is required, ranked selection, DBSCAN and group
reductions support up to `INT32_MAX` entries across the whole batch and up to
`INT32_MAX` segments. Output capacity bounds writes. Ranked selection sorts
the full grid, so scratch scales with searched cells even when detections
are sparse.

On a GB10 (sm_121, CUDA 13.0.88, driver 580.173.02), scan-order sparse CA
on a 128 × 256 float map took 0.26 ms per frame for a clipped 2D ring and
0.12 ms for the directional cascade. Both used guard 1, training 3,
a capacity of 1,024, and a nominal Pfa of 0.01 per test. The Doppler
cascade pass used circular edges. The same seeded exponential-power
map produced 334 rectangular and 75 cascade detections. Each result is the median of three
CUDA-event runs of 60 frames after five warm-up frames, using prepared
coefficients. The two stencils have different detection statistics
and false-alarm behavior.

On the same device, DBSCAN over 4,096 float32 rows and two unit-radius
features took 0.34 ms in either feature order and produced the same labels
for 512 eight-point clusters. The original first-feature sweep took 0.26 ms
with the separating feature first and 210 ms with the constant feature first.
All runs used a minimum of four points and component ordering. Each timing
is the median of three CUDA-event runs of 60 calls after five warm-up calls.
