<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Independent spectral stages

The checked C API in `curf/signal/spectral.h` and C++ API in
`curf/signal/spectral.hpp` implement the F1 spectrum, range and Doppler stages.
They share one private numerical path with simulator FFT output math.
The [F1 qualification record](f1-qualification.md) describes validated platform
profiles and resource costs. Conditioning, physical axes and notch
have their own documented profiles and qualification limits.

## Operations and defaults

| Operation | Processing axis | Default output and controls |
| --- | --- | --- |
| `windowed_spectrum<T>` | Explicit, including negative indices | Natural length, no window, backward normalization, uncentered |
| `range_fft<T>` | Last; rank-one input is supported | Same defaults; no dechirping, conditioning or physical labels |
| `doppler_fft<T>` | Second-last in short forms; explicit in full forms | Complex input, centered output, otherwise same defaults |

Float and double are component precision. Complex input produces N complex bins;
real input produces floor(N/2)+1 bins. Centered real half spectra are rejected.
FFT length zero selects the input axis extent; positive lengths must not truncate.
Forward DFT uses exp(-i*2*pi*k*n/N). Backward leaves forward output unscaled,
forward divides by N, and ortho divides by sqrt(N). Centering is fftshift,
including its odd-length ordering. Real spectra have no implicit factor of two.

Generated-window and supplied-tap overloads are distinct. Taps match the unpadded
extent, multiply before zero padding, and retain their supplied scale. Generated
windows use the shared window family/normalization controls. The C full form
rejects simultaneous supplied taps and a non-NONE generated window.

Each stage has a metadata-only requirements query. It returns compact allocation
guidance using the existing two-pass caller-shape protocol; it does not allocate
primary outputs, inspect device values or call CUDA. Query failure preserves
caller records and shape storage. Supplied dtype, shape and strides are validated.

## Layout and execution

New spectral stages accept arbitrary logical rank, separated positive strides,
offsets and independent batch dimensions. Singleton dimensions are retained in
the public shape. Runtime indexing elides them only for addressing. Negative
strides and overlapping writable views are not supported. Input/output and
coefficient/output overlap are rejected. Processing axes are nonempty; empty
independent batches produce empty output. FFT length and flattened batch each
must fit INT_MAX; logical counts and byte spans use checked 64-bit arithmetic.

Execution packs windowed/padded rows into compact storage, applies the existing
compact cuFFT plan, then scatters scaled/ordered complex output into the
caller view. Scratch includes packed input, complex output, alignment padding and
the backend-reported FFT workspace. This path currently packs even compact input;
no zero-copy or allocation-free steady-state promise is made. Caller storage and
streams remain borrowed through queued use. MatX remains a private dependency
for ordinary C/C++ consumers.

## Relationship to SAR workloads

Spectral stages reuse the shared window generation/normalization, context-scoped
resource cache and compact cuFFT planner used by SAR. The FFT plan
key includes transform type, length and batch count. C2C/Z2Z execution direction
is selected per call; real-half R2C/D2Z signatures remain distinct. Existing
completion events and graph-retained lanes govern cross-stream reuse.

The operations retain separate signal conventions. FMCW stages perform the
forward DFT with the explicit normalization and ordinary FFT ordering above.
Checked SAR range compression performs an inverse transform centered at MatX's
geometric sample coordinate `(N-1)/2`, including its even-length half-bin phase.
The simulator's private SAR preparation retains its integer-bin axis. Sharing
windows/planning does not transfer those SAR phase ramps into FMCW output.
F1's arbitrary-rank layouts also leave the existing SAR rank limits intact.

Backprojection remains in the SAR architecture: standard midpoint routes use
upstream MatX, and checked/simulator explicit Tx/Rx routes share the prepared
submission boundary in `libcurf_sar`. F1 adds no formation route or public
backprojection resource owner. Driver lookups use the common lazy runtime
interface so processing libraries retain host-without-driver loading support.

`curf.spectral` independently checks float/double forward and SAR inverse
DFTs together, including odd/even padded lengths, matching plan signatures on
different streams, changed borrowed taps, and both eager/captured execution.

## MatX provenance and custom implementation decisions

F1 adds no copied, patched or vendored MatX CUDA kernel. It does not change the
SAR formation/range-compression implementation. MatX 1.1.0 remains
the pinned dependency; F1 does not modify its source. Existing cuRF adapters
and custom CUDA code must be distinguished from upstream implementations:

| Path | Upstream use | Custom decision / review flag |
| --- | --- | --- |
| FFT planning/execution | Derives compact dimensions and batch distances directly for cuFFT | Extends the existing compact planner to R2C/D2Z. It does not use MatX's full FFT executor/cache. Existing SAR/native handle, workspace and graph-lifetime ownership is retained. This is an adapter extension, not a copied FFT kernel. |
| Conjugate, dechirp and dense gains | Shared cuRF runtime indexing and scalar complex arithmetic | One direct pointwise kernel handles compact and validated strided layouts across supported ranks. |
| Spectral packing and output | Shared compact cuFFT plans between input/output passes | **Custom packing, padding, scaling, shift and scatter kernels.** They fuse runtime-layout adaptation. MatX padding/permutation/shift/arithmetic compositions are alternatives; the measured native two-pass/fused comparison is not a comparison against upstream MatX. |
| Count-aware gains | Shared descriptor validation | **Custom count-validation and guarded application kernels.** Replacements must preserve device status, exact alias rules and zero inactive rows without reading invalid/inactive samples or gains. No claim is made that upstream composition cannot express this. |
| Clutter | MatX double-precision numerator/denominator reductions | **Custom difference, packing and guarded subtraction/publication kernels.** MatX slice/arithmetic compositions overlap this work and require comparison before claiming the custom route is preferable. |
| Power | MatX abs2/sum reductions; elementwise path calls MatX's private scalar abs2 helper | **Custom pack/scatter and direct elementwise execution kernels.** The elementwise path removes the previous cuRF packing/reduction scratch, but has not been benchmarked against an allocation-free upstream MatX expression. |
| Velocity notch | One stream-ordered CUDA pool allocation for scalars and gains | **Custom numerical implementation**, including axis admission, nearest-bin selection, cyclic distance, raised-cosine gains and status/application kernels. Upstream-composition alternatives must satisfy these complete semantics; numerical qualification alone does not establish implementation preference. |
| Native invalid normalization | Shared MatX-backed checked normalization | **Custom status-policy adapter kernel** converts invalid native normalized windows to NaNs. The reduction is shared, not reimplemented. An upstream conditional-assignment alternative must preserve the same status and propagation behavior. |
| Reference chirp and physical axes | Shared tensor/requirements and CUDA transfer infrastructure | **Custom host analytic preparation plus upload.** This is a selected eager-only profile, not proof that MatX device expressions are unsuitable. Alternatives must preserve precision, validation and failure-publication contracts. |

The shared spectrum-output helper also relocates an existing **CuPy 13.6.0-derived
complex quotient**, with its attribution/license retained. That is third-party
adapted arithmetic, not MatX code; it preserves the native route's complex-division
rounding and nonfinite behavior. Public spectral stages use multiplication scaling.

Prefer upstream public MatX operations where they satisfy the complete contract.
Custom implementation decisions above are explicit review exceptions, not an
assertion that all are necessary or faster. Retaining one requires a demonstrated
contract/resource gap or a relevant comparison against the upstream alternative.
The current fixtures qualify correctness, layouts, statuses, ownership and capture;
they do not establish all such comparisons. In particular, the complex
pointwise, clutter, packing/output and elementwise-power paths remain candidates
for greater upstream reuse. Private `matx::detail` scalar dependencies
also require compatibility review when updating the pinned MatX version.

## Capture and current evidence

Warm and complete the exact compact FFT signature on the same stream before
capture. Fixed metadata, scalar controls and addresses are captured; samples and
supplied taps can change through ordered writes. Generate windows before capture
and supply their device tensors. Plans use the existing graph-retained resource
lanes; captured scratch uses graph allocation/free nodes. At most sixteen live
FFT plan lanes are admitted by the existing resource profile. Generated-window
capture and unprepared FFT signatures are rejected. Graph cloning is outside this
spectral qualification because this path captures allocation nodes.

`curf.spectral` compares real/complex float/double output with independent
long-double DFTs, testing windows, padding, normalization, ordering, offset and
permuted batches, rank-128 input, query failures and stage shorthand. Replay tests
compose spectral output with conjugation, change samples/taps at fixed addresses,
and grow the eager FFT cache while the captured plan remains live. C11 has a
separate sizing/execution smoke test. These checks currently run on GB10/aarch64,
GCC 13, CUDA 13.0.88, MatX 1.1.0 and CCCL 3.3.4. The
[qualification record](f1-qualification.md) adds the H100/x86 CI profile,
installed/relocated consumers and measured resource/performance results.

The spectral suite also passes Compute Sanitizer memory, initialization, race
and synchronization checks locally. This is changed-path evidence, not a claim
of exhaustive sanitizer coverage of every backend or layout.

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
integrated power. See the [qualification record](f1-qualification.md) for measured
resource costs and installed/platform evidence.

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

Layout acceptance follows the exact [checked F1 stride rule](tensors.md#checked-f1-stride-rule),
which is sufficient for injectivity and deliberately conservative.
