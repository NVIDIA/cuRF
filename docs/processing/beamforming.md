<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Beamforming, Bartlett power, and MVDR

Use `curf/signal/beamforming.h` from C11 and `curf/signal/beamforming.hpp`
from C++20 or CUDA host code. C++ calls select float or double explicitly and
borrow DLPack descriptors or registered tensor producers, including MatX.

## Beamforming and Bartlett

Beamforming computes `wᴴx` and replaces the selected channel axis with the beam
axis. The caller supplies unconjugated weights. The simulator stage uses the same
operation for its single beam. Independent
items may use one shared `(Q,C)` weight matrix or exact item-specific
`(P...,Q,C)` matrices. Leading shape matches are exact and trailing sample
axes are preserved.

Bartlett power is the mean of `|aᴴx|²` over the supplied usable looks.
A common-look uint8/boolean snapshot mask skips the masked sample loads
and requires writable int64 look counts. Zero usable looks write zero
power and zero count. The supplied covariance form returns
`Re(aᴴRa)` in the same units when the covariance uses the same normalization.
Shared or item-specific uint8 direction validity may zero individual
directions. Neither projection nor power applies a scale to the weights.

Compact, eager, uncounted multi-beam projection can use a cuBLASLt
heuristic with no matmul workspace and a stream-ordered weight transpose.
Single-beam, strided, counted, and captured
projection uses a fixed-channel-order CUDA kernel. Outputs require distinct
storage. Graph replay can use changing device values and counts with the
captured layout.

## MVDR

MVDR requires finite positive-definite Hermitian covariance. It factors
`R = L Lᴴ`, solves `L y = a`, and reports Capon power `1 / (yᴴy)`.
Weights additionally solve `Lᴴb = y` and return `b / (yᴴy)`.
A combined call uses the same forward solve for both results. The spectrum
path omits the backward solve and weight stores. The implementation uses
a private CUDA Cholesky kernel and avoids an explicit inverse or
eigendecomposition. Smoothing or loading can be applied explicitly with
the covariance and conditioning APIs before a supplied-covariance call.
The snapshot route forms the sample covariance without implicit conditioning
and reports invalid covariance if fewer than `C` looks remain. An item with
zero usable looks reports the distinct no-looks status.

Each direction status distinguishes success, inactive rows, no usable
looks, invalid covariance, and unusable directions. A nonzero outcome
writes zero in requested outputs. The factorization checks both triangles
for finite Hermitian pairs with a relative tolerance of 64 component
epsilons. A pivot must be finite and greater than `64 * epsilon * R[c,c]`,
where `epsilon` is for the real component type and `R[c,c]` is the real
original diagonal entry. Solve results require
a positive finite denominator and finite requested coefficients.

The functional paths allocate stream-ordered factor storage and solve scratch.
The solve launches at most 512 blocks and budgets 64 MiB of scratch, with a
minimum of one block. Each lane reuses its scratch vector across directions. `PreparedMvdr<T>` retains the factors of a fixed, fully populated
covariance batch. Preparation is asynchronous. Invalid covariance is
reported in the direction status when evaluated. Subsequent calls use changing steering and allocate
only solve scratch. Keep the source payload live through preparation.
Recreate the handle for a new covariance, even at the same address.
Calls on a handle publish events and serialize across streams in the owning
CUDA context. Serialize explicit close with submissions. Close waits for
outstanding work and surfaces retirement failures. MVDR execution and
preparation require eager streams.

## Row collections, sizing, and angle access

Counted operations accept `valid_rows` for the last independent item axis.
Counts are validated without host readback and require a separate collection
status output. Inactive rows and invalid collections never read aligned
payloads. They write safe padding and report invalid collection counts even
at zero row capacity. Requirements queries use host metadata and publish
compact allocation guidance for the requested roles.

The `estimate_bartlett_*` and `estimate_mvdr_*` calls compose these spectra
with shared bounded selection. Prepared MVDR offers `estimate_angles` and
`estimate_grid_angles`. Callers supply steering and either a canonical direction
list `(Q,3)` or host azimuth and elevation axes. Axis order is azimuth-major
with elevation varying fastest. Directions, steering, and validity must use
the same scan order. The optional spectrum and optional MVDR direction
status stay flattened as `(P...,Q)` for either scan type. Standalone
`select_grid_angles` instead takes the spectrum with shape
`(P...,num_az,num_el)` and expects validity with the same two scan axes,
with or without the item prefix. A caller composing the two APIs must
reshape the scan axis in azimuth-major order.

The short C++ overloads take either a scalar or device request count and
write angles, written count, overflow, and item status. Use the full forms
for masks, counted rows, explicit validity, or scan diagnostics.

An optional uint8 validity tensor may be shared `(Q)` or item-specific
`(P...,Q)`, independently of steering layout. Disabled or failed directions
cannot rank or contribute to grid neighbor comparisons and refinement. Lists
rank positive finite scores with lower scan index breaking exact ties and
apply spherical separation. Grids take the global maximum first, then strict
local maxima. Opt-in bounded parabolic refinement requires increasing uniform
axes of at least three points each.

The selection request is an int32 scalar or an int32 tensor over the exact
item prefix. Its range is zero through Q. Invalid scalar controls fail host
validation and invalid device requests have their own item outcome. Capacity
comes from the angle destination `(P...,A,2)`. True overflow signals that
capacity blocked another eligible requested candidate, including at A=0.
A shortage of candidates can be incomplete without overflow. By default
incomplete results are cleared. `top_results` retains the available prefix.
Unused slots are NaN and int64 written count and uint8 overflow are per item.

MVDR uses every direction outcome even when the caller omits the optional
direction status. An isolated failure excludes that
direction and leaves successful directions selectable. A factorization failure
produces `INVALID_DATA` for a positive request. Snapshot no-look outcomes
propagate as `NO_VALID_LOOKS`, including masked Bartlett, whose int64 look
count remains required. Zero power with usable looks yields no angle candidate.
Inactive rows and item-wide failures return zero written count and no overflow.

The combined calls are eager-only. Omitting spectrum needs stream-ordered
scratch of `product(P...) × Q × sizeof(T)`. Omitting MVDR direction status
needs another `product(P...) × Q × sizeof(uint32_t)` bytes. The selectors read
validity and outcomes without packing them into another buffer. Grid direction
records are generated and uploaded before spectrum computation. Staging may
wait on prior caller-stream work for the host copy. Host axes are consumed
during the call.

Prepared evaluation serializes factor reads in the owning context and
publishes completion after the solve. Selection runs on the caller stream
outside that scope. Explicit close retires the retained factor work. Synchronize
the caller stream before consuming angle outputs or releasing any device
payload that selection reads or writes.
Requirements queries report compact caller allocation sizes from host metadata
and grid axes, without reading device counts or running a solve.

## F3 validation evidence

The angle tests exercise the checked spectra, retained MVDR factorization,
and shared list and grid selectors together.

| Route | Independent evidence |
| --- | --- |
| Bartlett snapshots and supplied covariance | A three-element planar aperture with independently generated signed direction cosines and responses. The masked snapshot and supplied-covariance paths recover the exact scan bin in each precision. The reference peak power is 12. |
| MVDR snapshots, supplied covariance and prepared | The same aperture uses analytically constructed positive-definite covariance and corresponding snapshots. The reference Capon power is 4/3. Prepared and fresh scans agree while disabled and failed directions are excluded. |
| Selection and layout | Exact count, padding, truncation and overflow checks at zero and positive capacity. Both scalar and device requests exercise short C++ forms. Omitted MVDR outcomes preserve covariance failures. Nonzero separation, combined refinement, mismatched axes, omitted masked look counts, and capture refusal are checked. An asymmetric grid tests flattening order. A separate two-item grid checks refinement against a scalar parabolic calculation and shows that a disabled neighbor cannot block or shift a peak. |
| Counted rows and failures | Separate row, look, direction and angle outcomes. Fixtures cover empty and invalid collections, uninitialized inactive tails, invalid device requests, zero usable looks, bad covariance, positive strides, byte offsets and overlapping output rejection. |
| Prepared lifetime | Cross-stream evaluation, factor reuse and foreign-context refusal. A list call is queued before close and the stream is synchronized before reading its outputs. Existing spectrum tests cover weights, distortionless response, factor immutability, preparation reuse and solve scratch. |

The on-grid tests require the expected scan bin and use absolute error budgets
of 3e-5 for float and 1e-12 for double in the tested angle and power values.
The double interpolation fixture uses 1e-12 rad. Outcomes, counts and overflow
are checked exactly.

Local validation used a Release build on NVIDIA GB10 (aarch64, SM 121),
driver 580.173.02, CUDA 13.0.88, GCC 13.3.0, MatX 1.1.0 with 64-bit indices,
and CCCL 3.3.4. The beamforming, subspace and MatX suites passed memcheck,
racecheck, initcheck and synccheck. The source C11, C++20 and CUDA-host
consumers and the separate CUDA context test passed. The relocated SDK verifier
also passed all 48 consumer tests, mixed MatX execution, ABI and header checks,
and private dependency isolation.

## Local performance measurements

`curf_beamforming_tests --benchmark` checks every output and reports warm
end-to-end time over 20 complex-float calls, including host submission and
stream work. These measurements come from a single run of the F3 follow-up
Release build on GB10 with CUDA 13.0.88 and driver 580.173.02. They include
the packing or fallback cost for each layout.

Projection compares compact weights eligible for cuBLASLt with equivalent
padded weights that force the fixed-order kernel.

| Channels | Beams | Samples per channel | Compact (µs) | Strided (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 256 | 8.64 | 10.30 |
| 64 | 16 | 4096 | 14.63 | 30.69 |
| 128 | 64 | 4096 | 28.73 | 143.61 |

The MVDR sweep uses one covariance item. The measured prepared calls exclude
the initial preparation. Both routes validate tensor metadata and perform
the forward solve for each new direction.

| Channels | Directions | Functional (µs) | Prepared (µs) |
| ---: | ---: | ---: | ---: |
| 32 | 257 | 145.45 | 63.75 |
| 64 | 4609 | 513.81 | 235.07 |
| 128 | 1024 | 2458.16 | 1369.86 |
| 256 | 1024 | 11782.15 | 5717.23 |
