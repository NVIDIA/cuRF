<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Backprojection models and numerical profiles

Use effective-centre formation when each pulse can be represented by one
antenna position. Use explicit Tx/Rx formation when the transmitted and received
legs must be evaluated separately. The choice of path model precedes the choice
of numerical profile.

## Select a formation route

| Propagation model | Backend or simulator method | Use and constraints |
| --- | --- | --- |
| Effective centre | `direct_fp64` | Start here for tight error budgets, ECEF, or a reference image. |
| Effective centre | `direct_fp64_phase_lut` | Use Double with a phase table when its error fits the budget. Benchmark against direct Double on the target GPU. |
| Effective centre | `direct_mixed`, `direct_mixed_phase_lut` | Use on compact local geometry when float accumulation meets the budget. Check coordinate narrowing before using ECEF. |
| Effective centre | `direct_fp32`, `direct_fp32_phase_lut` | Use on compact local geometry with a relaxed error budget. |
| Effective centre | `direct_compensated_phase_lut` | Use MatX FloatFloat for compensated range arithmetic. Pixel narrowing and float accumulation still apply. |
| Effective centre | `block_taylor_fast` | Use TaylorFast when the antenna is well separated from each output tile. Compare against Double as standoff or tile size changes. |
| Effective centre | Experimental NVRadar selectors | Opt in for eager fresh-image formation and check against Double on the intended geometry. |
| Explicit Tx/Rx | `direct_fp64` | Use for phase-sensitive or near-field scenes and for explicit points. |
| Explicit Tx/Rx | `block_taylor_two_leg_fp64` | Use on affine grids that meet the per-leg Taylor admission bound. Retained formation uses the creation grid. |
| Simulator Tx/Rx | `method: backprojection` | Use FFT-based formation when geometry and interpolation error meet the workload budget. |
| Simulator Tx/Rx | `method: exact` | Use direct frequency summation to avoid range interpolation, including for reference images and small regions of interest. |

Use the [input and execution matrix](#inputs-and-execution) to check retained
updates, replay, and explicit-point support before choosing a route.

### Measured accuracy and cost

An earlier matched Release run with CUDA 13.0.88, GCC 13.3 and MatX 1.1.0
compared NVIDIA GB10 with NVIDIA H100 NVL. Far-local formation used a
512 × 512 grid, 1,024 pulses, 1,025 bins, a 9.6 GHz carrier and 0.25 m pixel
and bin spacing. Times are median CUDA-event milliseconds over 21 warmed
trials and include the checked adapter. They cover formation from already
compressed profiles.

| Far-local effective-centre route | GB10, ms | H100 NVL, ms | H100 NVL image NRMSE vs. MatX Double |
| --- | ---: | ---: | ---: |
| `direct_fp64` | 73.49 | 1.840 | `2.20e-9` |
| `direct_mixed` | 60.54 | 1.786 | `2.18e-6` |
| `block_taylor_fast` | 1.310 | 0.750 | `1.13e-5` |

On this fixture, Double cost about 56 times as much as TaylorFast on the
reduced-FP64 GB10 and about 2.5 times as much on H100 NVL. On the near-local
fixture, TaylorFast took about 0.045 ms on either GPU, and the smaller standoff
increased its approximation error. The earlier GB10 sweep also measured
`direct_fp64_phase_lut` at 9.683 ms and `direct_fp64` at 9.070 ms for a
1,024 × 1,024 image with 32 pulses. A phase LUT changes both phase accuracy
and execution cost. Measure the complete call for the target GPU and image.

## Effective phase centre

cuRF launches the stock MatX v1.1.0 backprojection and phase-table kernels.
The checked cuRF APIs own tensor validation, the physical sampling contract,
image accumulation, CUDA workspace, and graph retirement. [MatX v1.1.0 SAR implementation](https://github.com/NVIDIA/MatX/tree/v1.1.0/include/matx)

Use independent midpoint controls for third-order TaylorFast and fixed or zero
pixel height. Third order can reduce error for shorter standoffs, and every
TaylorFast variant requires distance from the antenna to the output pixels.
Compare against Double whenever the approximation domain changes. The [independent near-field checks](#independent-midpoint-limits)
identify the fixture where third-order TaylorFast has a near-field regression bound. Use
Double if the measured error exceeds the collection budget. Height is
the Cartesian pixel `z` coordinate in the processing frame. Use variable height
for terrain-following or tilted grids.

The presets use variable height and standard Taylor order. FloatFloat and
TaylorFast require the phase LUT. Third order applies only to TaylorFast.
The C options entry points accept `curf_midpoint_options`. C++ offers the
same controls through `curf::signal::MidpointOptions`. A zero-initialized
options record selects Double. For example, to select third-order TaylorFast:

```c
const curf_midpoint_options options = {
    CURF_MIDPOINT_TAYLOR_FAST, CURF_MIDPOINT_PHASE_LUT,
    CURF_MIDPOINT_TAYLOR_THIRD_ORDER, CURF_MIDPOINT_HEIGHT_VARIABLE};
curf_status status = curf_backproject_with_midpoint_options(
    profiles, positions, references, weights, grid, image,
    spacing, origin, carrier_hz, &options, stream, &error);
```

MatX places zero differential range at bin `(K−1)/2`. Checked range compression
uses this convention for both odd and even lengths, so its profiles need no
origin adjustment. For legacy even-length profiles, cropped profiles, and
other origins, the cuRF adapter shifts the reference slant range and
corrects the resulting carrier phase. Rounding in that shift can skip the first bin
or admit the final bin for nonbinary spacing. For affine-grid workloads where endpoint
membership matters, select checked explicit Tx/Rx. Upstream physical-origin
support and the endpoint regressions remain open. Accuracy at shifted-origin
interpolation endpoints is unqualified. Centered profiles from the checked
compressor avoid this reference shift.

### Experimental NVRadar backends

Configure with `-DCURF_BUILD_EXPERIMENTAL_BACKPROJECTION=ON` to include
these NVRadar kernels. Callers select a backend explicitly through the existing
C or C++ selector. The CPHD example accepts its ID through `--backend`.

| Experimental backend ID | Suggested use |
| --- | --- |
| `block_taylor_expanded_fused` | Large, coherent images where the measured error of MatX TaylorFast exceeds the workload budget. |
| `block_taylor_expanded_fused_phase_lut_vectorized` | Evaluate the packed phase-LUT route on the intended CPHD workload. |

Both kernels support eager fresh-image formation on affine grids and explicit
points, including weighted and strided inputs and arbitrary bin origins.
Disabled builds, capture, and retained calls return `CURF_ERROR_NOT_SUPPORTED`.
Installed SDK metadata lists compiled routes under
`experimental_backprojection_backends`.

### Archived midpoint implementations

The earlier direct MatX backends used a kernel copied from MatX revision `968ca84c137d`.
Their IDs now select upstream MatX v1.1.0 modes.
`block_taylor_fast` already launched upstream TaylorFast before the cutover.

## Explicit Tx/Rx

Checked compressed-profile formation and simulator FFT-based formation submit
through the same internal entry point in `libcurf_sar`. Both checked kernels
compile with CUDA contraction enabled. The simulator compiles
its anchored kernel with contraction disabled and continues an FP64 image
across batches before publishing the scaled complex64 result. The simulator's
direct frequency sum remains an independent reference.

### Midpoint suitability at setup

Call `curf_assess_affine_backprojection` once with host Tx, Rx and reference
positions, the affine image grid, the upper RF frequency, and the compressed
profile spacing. The assessment covers all pulses and the entire grid in one
pass over geometry. It reports midpoint phase and range-bin bounds and an
advisory for the selected model. The C++ `assess_affine_backprojection` wrapper
writes the advisory to a caller-supplied stream, defaulting to the diagnostic
stream. The default C++ phase limit is 0.02 radians.

When the midpoint bound exceeds the limit or the geometry cannot be enclosed,
the midpoint advisory suggests the slower explicit Tx/Rx model. When midpoint
meets the limit and explicit Tx/Rx is selected, the advisory suggests the
faster midpoint model. Range bins describe the compressed-profile sampling
error. The advisory leaves backend selection to the caller.

The curved CPHD image example explains a setup refusal when the midpoint
contribution alone exceeds its phase limit. The message points to explicit
Tx/Rx through the affine-grid processing API. CPHD setup continues to assess
its common-frequency-axis approximation and autofocus constraints separately.

### Simulator-origin backprojection

These approaches trace to cuRF's initial simulation work. They evaluate
separate transmit and receive paths. The `direct_fp64` ID is shared with MatX effective-centre formation. The explicit Tx/Rx model selects the
simulator-derived path and phase arithmetic.

| Approach | Provenance | When to use |
| --- | --- | --- |
| Checked `direct_fp64` | Uses cuRF's simulator-origin reference-subtracted distance and phase helpers with a checked compressed-profile interpolator and compensated double sum. | Use for phase-sensitive scenes, near-field geometry, or as the reference for anchored geometry. |
| Checked `block_taylor_two_leg_fp64` | Uses the shared 16×16 third-order two-leg kernel template. The checked adapter supplies borrowed strides, optional weights, cropped origins and fresh-image publication. | Use with an admitted distance bound when per-pulse anchor sharing benefits the target workload. |
| Simulator `method: exact` | Native scaled direct frequency sum with matched-reference/clock correction and compensated double accumulation. | Use within the simulator as the direct-frequency reference, including geometries outside its Taylor admission limits. |
| Simulator `method: backprojection` | Native inverse FFT, complex64 centered profiles and the shared anchored kernel template, with per-batch double image continuation and collection scaling. | Use within the simulator for admitted geometries. Choose oversampling to control interpolation error. |

The [simulator image stage](../../src/simulator/plugins/simulation/sar/image_stage.cu)
owns matched-reference and clock preparation, its FFT workspace, its geometry
admission and collection scale. The [native formation implementation](../../src/signal/sar/two_leg/image.cu)
uses these controls at each submission. Checked callers supply already prepared
profiles and optional pulse weights and receive the weighted sum. The checked
complex64 path evaluates interpolation in double before the final output conversion.
The simulator preserves its original complex64 endpoint difference and scaled
publication across pulse batches. Its FFT planner and the SDK compressor
already use the common compact FFT planning helper. The simulator keeps its
frequency weighting, matched-reference and clock correction, integer-bin
profile centering, and batch workspace in the image stage. The shared formation
template is instantiated with each path's CUDA contraction and output policy.

The simulator logs an advisory at startup when `method: exact` is selected.
Its direct frequency sum is useful for reference images, small regions of
interest, and workloads that need to avoid range interpolation. For routine
formation, consider `method: backprojection` when it accepts the geometry and
its interpolation error meets the image budget. The choice is explicit.

### Path and sampling

For pulse `p` with transmitter `T`, receiver `R` and reference point `s`, the full
differential path to pixel `x` is
`ΔL = (|x−T|−|s−T|) + (|x−R|−|s−R|)`. The delay is `ΔL/c` and the profile
coordinate in one-way-equivalent metres is `Δr = ΔL/2`. The effective-centre
expression is `Δr = |x−M|−|s−M|` for phase centre `M`. Both match for coincident
legs at `M`. For separated legs the reference subtraction still leaves
pixel-dependent phase error if a midpoint is used.

Sample the complex profile at `(Δr − origin)/spacing` and restore carrier phase
with `exp(+i 2π f_ref ΔL/c)`. For frequency increment `df` and FFT length `K`,
the checked compression convention gives `spacing = c/(2 K df)`,
`origin = −((K−1)/2)*spacing` and `f_ref = f₀ + floor(N/2)*df`.
Use the actual origin for cropped and previously generated profiles. Both checked Tx/Rx
backends interpolate on `[0,K−1)`. Empty apertures and K=1 overwrite with zeros.

Negative-phase input requires the positive inverse-transform and carrier signs.
Apply any conjugate matched reference and inverse acquisition clock phase during
preparation. Apply frequency taps during compression and count the pulse weights
once, during either preparation or formation. Simulator normalization uses its
collection denominator and unnormalized inverse FFT. To reproduce that scale
with checked calls, select forward FFT normalization and apply the same collection
scale separately. Direct frequency evaluation includes the entire frequency sum
at each delay. Profile interpolation approximates that sum between samples. For
uncropped centered simulator profiles it contributes at most
`1 − cos(π floor(N/2)/K)` times the absolute sum of prepared coefficients, apart
from rounding. Keep evaluated bins inside the profile when applying that bound.

Supply Tx at transmission and Rx at the modeled reception event for that pulse,
with reference compensation for the same pair. The inputs are fixed per pulse.
Target-dependent receive motion, atmospheric path corrections and bistatic PGA
are outside this formation profile.

### Checked Tx/Rx admission

Both backends support affine grids. Direct FP64 also supports explicit `[H,W,3]` points via `curf_backproject_points_configured` or the configured C++ overload. Both use float64 Tx/Rx/reference positions in the
same local Cartesian or ECEF frame, complex64 or complex128 samples and image,
and optional real sample-precision weights. Borrowed CUDA/managed tensors support
checked injective positive strides and byte offsets. Output must be disjoint
from the inputs. Both routes use the shared add and subtract APIs. Retained Direct FP64 supports grid replacement and affine row scrolling. Anchored Taylor uses its creation grid. The standard midpoint and checked Tx/Rx routes support qualified graph replay. Unsupported model/backend pairs return
`CURF_ERROR_NOT_SUPPORTED`.

The grid and geometry coordinates lie within ±10⁹ m per component. Grid bounds
are checked on the host. Finite device coordinates and finite sample/weight
arithmetic are caller preconditions. Spacing is in [10⁻⁹, 10⁹] m, the absolute
origin is at most 10¹⁰ m, and frequency is positive and at most 10¹² Hz. These
are finite-arithmetic admission limits. Evaluate scene-specific error at the
intended coordinates, bin spacing and carrier. Rows are limited to 16×65535
and columns to INT32_MAX−16. Pulse and bin counts fit positive int32 indices
(with zero pulses admitted).

The direct route uses a difference-of-squares quotient per leg and double
reduced-cycle phase. The Taylor route expands each leg independently about the
center pixel of its block. With anchor range `R`, offset `δ`, projection `a = u·δ`
and `q = |δ|²−a²`, the change is `a + q/(2R) − a q/(2R²)`.
The caller provides `minimum_leg_range_m`, a lower bound for **either** leg over
all pixels and pulses. A scene-enclosing sphere gives one conservative bound
by subtracting its radius from the smallest sensor-to-center distance. The host
uses the sum of the step norms times the maximum per-axis pixel offsets to
bound `|δ| ≤ D`, including skew grids. It requires `D ≤ R_min/4`. Taylor's
fourth-derivative bound then gives a per-leg remainder below `D⁴/R_min³`.
Admission limits the resulting two-leg carrier error to 10⁻⁵ cycles and the
one-way bin error to 10⁻³ bins. These limits bound the geometric approximation
in real arithmetic. Check interpolation and rounding for the collection,
especially when contributions fall near profile endpoints.

Both checked paths run one kernel on the supplied stream, using the borrowed
strides directly. They allocate no FFT plan, device scratch or packed trajectory
and perform no completion wait. The anchored launch uses CUDA block shared memory.
The caller owns stream completion, payload lifetime and downstream publication.

### Independent checks

The checked Tx/Rx routes have independent long-double tests for local and
ECEF geometry, including separated and coincident legs. For midpoint
formation, see the [independent error checks](#independent-midpoint-limits).
See [SAR validation](validation.md) for retained, replay, and workflow coverage.

### Migration

Existing regular-grid `curf_backproject` calls and the C++ overloads select the
same effective-centre model as before. Use the existing
`curf_backproject_requirements` or C++ `backproject_requirements` for the
configured call's output. This C example submits direct Tx/Rx formation.

```c
const curf_backprojection_config config = {
    CURF_BACKPROJECTION_EXPLICIT_TX_RX, CURF_BACKPROJECTION_DIRECT_FP64, 0};
curf_status status = curf_backproject_configured(
    profiles, tx, rx, references, weights, grid, image,
    spacing, origin, carrier_hz, &config, stream, &error);
```

The C++ overload uses the shared tensor arguments, including optional MatX producers:

```cpp
using curf::signal::BackprojectionBackend;
using curf::signal::BackprojectionModel;
curf::signal::backproject<float>(
    profiles, tx, rx, references, grid, image, spacing, origin, carrier_hz,
    {BackprojectionModel::explicit_tx_rx, BackprojectionBackend::direct_fp64},
    nullptr, stream);
```

For the anchored route, select `block_taylor_two_leg_fp64` and supply the
distance bound. For effective-centre formation through the configured call,
select `effective_center`, pass the centre trajectory in the Tx role and pass
null for Rx. See [SAR contracts and resource limits](sar.md).

## Numerical features

| Implementation | Double | Mixed | Float | FloatFloat | Phase LUT | Taylor 2 | Taylor 3 | Zero or fixed z | Exact frequency sum |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_fp64` | ✓ | | | | | | | ✓ | |
| `direct_fp64_phase_lut` | ✓ | | | | ✓ | | | ✓ | |
| `direct_mixed` | | ✓ | | | | | | ✓ | |
| `direct_mixed_phase_lut` | | ✓ | | | ✓ | | | ✓ | |
| `direct_fp32` | | | ✓ | | | | | ✓ | |
| `direct_fp32_phase_lut` | | | ✓ | | ✓ | | | ✓ | |
| `direct_compensated_phase_lut` | | | | ✓ | ✓ | | | ✓ | |
| `block_taylor_fast` | | | | | ✓ | ✓ | | ✓ | |
| MatX TaylorFast, third-order options | | | | | ✓ | | ✓ | ✓ | |
| Experimental `block_taylor_expanded_fused` | | | | | | ✓ | | | |
| Experimental `block_taylor_expanded_fused_phase_lut_vectorized` | | | | | ✓ | ✓ | | | |
| Checked Tx/Rx `direct_fp64` | ✓ | | | | | | | | |
| Checked Tx/Rx `block_taylor_two_leg_fp64` | ✓ | | | | | | ✓ | | |
| Native simulator `exact` | ✓ | | | | | | | | ✓ |
| Native simulator `backprojection` | ✓ | | | | | | ✓ | | |

Height specialization requires selection through the midpoint options. The
third-order column for anchored Tx/Rx describes its two-leg expansion.

MatX Double keeps double precision through range and phase evaluation,
interpolation, and accumulation. Mixed uses double range and phase arithmetic
with float interpolation and accumulation, and can narrow pixel geometry.
Float and FloatFloat also accumulate in float. FloatFloat compensates range
arithmetic but cannot recover pixel detail lost to coordinate narrowing. The
TaylorFast variants use float accumulation and approximate range within each
tile. A phase LUT adds sampled phase evaluation, even when the selected mode
uses double precision. The two experimental kernels accumulate in float,
including when the output storage is complex128.

For released accuracy claims, use a domain with independent evidence for the
selected route and error budget. For example, float storage or float64 geometry
inputs do not qualify an ECEF workload if the route narrows its pixel
coordinates. Likewise, a successful TaylorFast submission does not establish
accuracy at a shorter standoff or on a wider tile.

The installed build metadata lists standard midpoint presets under
`backprojection_backends`, checked explicit Tx/Rx selectors under
`explicit_tx_rx_backprojection_backends`, and compiled experimental routes
under `experimental_backprojection_backends`.

## Inputs and execution

| Implementation | Affine grid | Explicit points | Compressed profiles | Arbitrary bin origin | Pulse weights | Frequency history | Checked retained API | Checked graph replay |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| cuRF midpoint with upstream MatX | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ |
| Experimental NVRadar midpoint | ✓ | ✓ | ✓ | ✓ | ✓ | | | |
| Checked direct Tx/Rx | ✓ | ✓ | ✓ | ✓ | ✓ | | ✓ | ✓ |
| Checked anchored Tx/Rx | ✓ | | ✓ | ✓ | ✓ | | ✓ | ✓ |
| Native simulator `exact` | ✓ | | | | ✓ | ✓ | | |
| Native simulator `backprojection` | ✓ | | | | ✓ | ✓ | | |

Fresh borrowed points with specialized height require an eager validation check.
Retained owners validate their points on creation and replacement and can replay
with the verified geometry. With a centered origin, midpoint updates continue
the existing image in the selected compute mode. With a shifted origin, each
update first forms a temporary image, applies its carrier phase correction, and
then adds it to the stored image. The rounding points therefore depend on
chunking and origin. Complex128 output storage does not increase the internal
accumulation precision of Mixed, Float, FloatFloat, or TaylorFast. Midpoint affine owners also support replacement
and row scrolling. See [fixed-grid accumulation](sar.md#fixed-grid-accumulation)
for the supported Tx/Rx operations and lifetime rules.

## Independent midpoint limits

The independent physical-grid sweep compares every pixel against a long-double
distance, interpolation, and carrier-phase sum. Error is normalized by the
sum of contribution magnitudes, floored at one. Phase is checked at coherent
pixels where the reference magnitude is at least one quarter of that sum.

| Fixture domain | Routes with regression bounds | Maximum complex error | Maximum amplitude error | Maximum phase error, rad |
| --- | --- | ---: | ---: | ---: |
| Local X-band far field, centred or cropped grids, nonplanar points, or cropped weighted retained updates | Double, Double + LUT, Mixed | `1e-5` | `1e-5` | `5e-5` |
| Same local X-band far-field fixtures | Mixed + LUT, FloatFloat + LUT, TaylorFast second order and, for fresh images, third order | `1e-4` | `2e-5` | `5e-4` |
| Same local X-band far-field fixtures | Float and Float + LUT | `0.125` | `0.05` | `0.5` |
| ECEF centred or cropped, float64 geometry | Double, Double + LUT | `1e-5` | `1e-5` | `5e-5` |
| ECEF centred or cropped, float64 geometry | TaylorFast second and third order | `1e-4` | `2e-5` | `5e-4` |
| Local near-field X-band and S-band | Double, Double + LUT, Mixed | `1e-5` | `1e-5` | `5e-5` |
| Local near-field X-band and S-band | Mixed + LUT and FloatFloat + LUT | `1e-4` | `2e-5` | `5e-4` |
| Local X-band, shorter standoff and compact tile | Third-order TaylorFast | `8e-4` | `2e-4` | `0.004` |
| Far-field affine local and ECEF grids, including cropped origins, and local nonplanar points | Both experimental routes, float64 geometry | `1e-4` | `2e-5` | `5e-4` |

On the retained fixture, all standard presets also enforce a contribution-
normalized bound of `2e-6` for reversing three weighted chunks and for the
residual after subtracting the full weighted aperture. The 31-pulse, 9.6 GHz
fixture uses complex64 samples, float64 geometry and an origin shifted by
3.5 bins. The nonplanar test verifies explicit rejection of zero-height mode.

These bounds apply to the test fixtures. The far-range Float budget allows
millimetre-scale range quantization. The near Taylor budget allows remaining
range approximation error on the compact-tile fixture. Wide near-field
TaylorFast and ECEF modes that narrow pixel geometry remain characterization
cases. The experimental kernels reached about 0.19 normalized complex error
on the 50 m X-band fixture with 0.75 m pixel spacing. Use direct Double for
that accuracy domain. Float32 geometry loses sub-float-spacing ECEF coordinates
before formation. Use double geometry for ECEF workloads that need that detail.

The shifted-origin endpoint fixture uses one antenna 10 m from a coincident
reference point and pixel. Checked direct Tx/Rx includes the first bin and
excludes the last for the tested nonbinary spacings. Midpoint Double reproduced
both endpoint failures from the MatX reference shift. The test also checks
the nearby interior and exterior bins.
