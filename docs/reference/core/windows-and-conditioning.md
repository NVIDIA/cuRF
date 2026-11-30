<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Windows and sample conditioning

These operations are part of `cuRF::core`. The C++ wrappers and
corresponding C headers specify accepted layouts and aliasing.

| Task | Interface |
| --- | --- |
| Generate window coefficients | [window.hpp](../../../include/curf/signal/window.hpp) defines `WindowSpec` and `generate_window`. Choose the coefficient family and normalization; select CPU storage with the explicit `host_execution` overload. |
| Normalize and apply coefficients | [conditioning.hpp](../../../include/curf/signal/conditioning.hpp) defines `normalize_window` and `apply_window`. Select the tensor axis explicitly and check any documented device status. |
| Shape complex samples | The same header provides `apply_phase`, `conjugate`, `dechirp`, `apply_channel_gains`, and `power`. Dechirp multiplies the received sample by the conjugated reference. |
| Suppress clutter or a velocity band | Use the documented `suppress_clutter` methods, or the [velocity notch](velocity-notch.md) when the band is specified in physical velocity. |

See the [tensor contract](tensors.md) for alignment and lifetime, and the
[spectral reference](spectral.md) for windowing combined with a transform.

## Execution contracts

- [window.h](../../../include/curf/signal/window.h) generates a rank-one float32
  or float64 coefficient vector. Choose `curf_generate_window_host` for
  synchronous CPU storage or `curf_generate_window` for CUDA or managed storage.
  Closed-form GPU windows can be captured. Chebyshev and Taylor preparation
  uses host work and rejects capture.
- [conditioning.h](../../../include/curf/signal/conditioning.h) separates GPU
  coefficient normalization, application to a chosen axis, phase and conjugation,
  dechirp, gains, power, and clutter suppression. Match coefficient precision
  to the sample component precision where required and use the
  [separated stride rules](tensors.md#checked-separated-stride-rule).
- Aliasing is operation-specific. Use disjoint storage by default. Exact
  input/output aliasing is available for documented elementwise paths.
  Optional device status reports numerical failures such as a bad normalization
  denominator independently of submission status. Keep caller-owned storage
  live until work completes on the supplied stream.

## Entry points and aliasing

C names use the `curf_` prefix. The checked C++ names below omit it.
Supply disjoint storage for secondary inputs and writable status in every
case. Exact primary aliasing means the input and output describe the same
view. Partial overlap is refused.

| C++ operation | Layout and exact primary aliasing |
| --- | --- |
| `apply_window`, `apply_phase` | Rank 1–8, positive injective strides and a matched real coefficient vector along the selected axis. Exact primary aliasing is supported. |
| `normalize_window`, `normalize_window_requirements` | A positive-length real vector. Exact primary aliasing is supported. Status is an optional uint32 scalar or length-one view. |
| `conjugate`, `dechirp`, `apply_channel_gains`, counted `apply_channel_gains` (`curf_apply_channel_gains_counted` in C) | Arbitrary-rank separated positive strides. Exact primary aliasing is supported. Counted gains use int64 counts and uint32 status on the prefix before the row axis. |
| `power`, `power_requirements` | Arbitrary-rank separated positive strides, complex input and real output. Input and output must be disjoint, including without integration. |
| `suppress_clutter`, `suppress_clutter_requirements` | Arbitrary-rank separated positive strides. Exact aliasing is supported only for `CURF_CLUTTER_NONE`. Filtering requires disjoint output. Weighted mean requires separate uint32 scalar status. |

Validate a C window specification with `curf_window_spec_validate`. C++ uses
`WindowSpec` and the checked `generate_window` overloads. Device normalization
reports `CURF_WINDOW_STATUS_SUCCESS`, `CURF_WINDOW_STATUS_NONFINITE_DENOMINATOR`,
`CURF_WINDOW_STATUS_ZERO_DENOMINATOR`, or `CURF_WINDOW_STATUS_OUTPUT_OVERFLOW`.
Weighted clutter projection uses the denominator flags. Counted gains
reports `CURF_ROW_COUNT_STATUS_SUCCESS` or `CURF_ROW_COUNT_STATUS_INVALID_COUNT`.
Discard invalid results before using them.

CUDA execution supports capture for the documented device paths. Normalization
reduction scratch is graph-owned. Keep payloads and CUDA context alive through
graph retirement. Host generation and device window families that require
host preparation stay outside capture.

## Count-aware channel correction

The full `apply_channel_gains<T>` overload takes int64 `valid_rows`, an output
and a uint32 count-status tensor, then channel/row axes. The channel axis follows
the row axis. Count and status shapes are exactly the input prefix before the
row axis; unbatched count/status may be scalar or length one. Gain vectors match
the channel extent and contain correction multipliers, not errors to invert.

Every call refreshes per-item count status. Counts outside [0,row capacity] set
`CURF_ROW_COUNT_STATUS_INVALID_COUNT` and zero the entire affected collection
without reading its samples. Inactive rows are zeroed without reading samples or
gains. Zero-capacity collections still validate counts and initialize status.
Status zero marks valid counts; it is not a broader scientific validity claim.
There is no compaction, new output count or CPU count readback. Callers retain and
forward the original valid-row count. A nonzero flag invalidates that collection.

Arbitrary-rank separated-positive-stride views and exact primary alias are supported.
Writable storage must be disjoint from gains/counts; count-status storage must be
disjoint from numerical roles. Metadata errors are rejected before submission.
Two stream-ordered kernels validate counts and apply guarded correction; runtime
metadata is copied into launch arguments. Fixed-signature replay supports changing
counts and coefficients, with no internal scratch allocation.

## Power and explicit integration

`power<T>(input, output, stream)` computes squared magnitude with unchanged
logical shape and real component precision. Its full overload accepts an explicit
span of distinct axes, sums over those axes and removes them from the output.
Negative axes normalize against input rank. Selecting every axis produces a
rank-zero scalar; an empty reduction produces zero. There is no averaging,
window compensation, independent-look inference or nonfinite-value repair.
Complex input and real output must be disjoint, including exact address alias.

The same-stem requirements query validates metadata and axes without CUDA or
payload reads, including scalar output and transactional shape publication.
Arbitrary-rank separated-positive-stride input/output views are supported. With no
selected axes, one direct strided kernel applies MatX's scalar squared-magnitude
operation; it allocates no temporary tensor or reduction workspace. Explicit
reductions pack retained/reduced coordinates into compact rows, then use MatX
squared magnitude and sums. Reduction scratch includes packed complex input,
reduced real output and backend workspace.

Captured calls use graph-owned asynchronous temporaries. The independent power
suite covers all subsets of three significant axes at ranks 3 and 17, all-axis
scalar output, empty reductions, overlap rejection and nonfinite preservation.
Changing-input replay is checked after larger eager reductions execute while the
original graph remains live. Strict C11 exercises both elementwise and scalar
integrated power. The [qualification summary](../../explanation/core/spectral-and-conditioning-qualification.md)
describes the qualified coverage and limits.

## Explicit clutter suppression

`suppress_clutter<T>` selects an explicit axis and method. NONE copies unchanged;
mean subtraction preserves length; single delay computes x[k+1]-x[k] and loses one
sample; double delay computes x[k]-2*x[k+1]+x[k+2] and loses two.
`CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH` uses the second difference at
interior samples and first differences `x[1] - x[0]` and `x[L-1] - x[L-2]` at
the endpoints. It requires at least two samples. For complex interiors, it
uses complex multiplication by `(2, 0)`, preserving the nonfinite cross terms
of the simulator. The length-reducing method scales each component independently.
The other delay methods require at least two or three samples as appropriate. Arbitrary-rank
separated-positive-stride real/complex float/double views are supported. Only NONE permits
exact input/output alias; partial overlap and reduction/delay alias are rejected.

The full form takes optional real weights and optional uint32 status. Weighted
mean computes x-sum(w*x)/sum(w) without multiplying the output by the weights.
There is no hidden taper, scale correction or dechirping. Non-mean methods do not
read supplied weight payloads, though supplied metadata must match the input axis.
Numerators and denominator are reduced in double precision with MatX, and the
final result is converted to component precision. Samples are packed into compact
rows for mean reduction; this scratch and backend reduction workspace are private.

A supplied weighted projection requires one uint32 status scalar per call,
rank-zero or length one. It is shared across all sequences because the weight
vector and denominator are shared. WindowStatus bits 1/2 report nonfinite/zero
denominators. A flagged denominator produces whole-output zero placeholders; the
result is invalid. Uniform mean needs no status; any supplied status is refreshed
for every method and for empty independent batches. Status reports denominator
validity, not finite sample/output guarantees. CUDA completion remains separate.

Requirements return the shortened primary shape and a scalar status requirement
only for supplied weighted mean. Queries are metadata-only and preserve caller
storage on failure. Output must be disjoint from weights, and status must be
disjoint from numerical roles. Device weights/status can change during fixed-
signature replay; graph-owned asynchronous temporaries preserve scratch lifetime.
The clutter suite independently tests all methods, precision/type pairs, axes,
rank-17 permutations, signed/nonunit coefficients, invalid denominators and
invalid-to-valid replay after larger eager reductions execute with a live graph.

Layout acceptance follows the exact [checked spectral and conditioning stride rule](tensors.md#checked-separated-stride-rule),
which is sufficient for injectivity and deliberately conservative.
