<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Core SDK qualification

The sections below describe tested capabilities, configurations, and limits.
Platform, hardware, and dependency versions apply to the measurements where
they are recorded.

## CPHD slant-plane formation qualification

`curf.cphd_slant_plane` runs the standalone example on independently generated
negative-sign FX histories. It covers right and left looks, odd and even image sizes,
scene-centre, edge, corner and off-plane targets, invalid FX sample masking, and fixed-SRP
refusal. It compares complex image samples to a double-precision DFT and two-leg
interpolation oracle, and compares midpoint direct and Taylor images against direct Tx/Rx.
The relocated CPHD SDK test builds and runs both public example targets, including the
SICD output path when enabled. `curf.sar_numerics` also checks the FX mask and
carrier centring APIs on strided complex64 and complex128 tensors, including
capture and repeated CUDA Graph replay. The slant-plane fixture exercises a
short high-PRF window, a full-aperture receive extent beyond TxTime2, a late
quadratic ARP fit evaluated from published collection-start coefficients, and
rectangular output with explicit overwrite. The relocated SDK also builds a
strict C11 consumer that reads the spotlight aperture, resolves setup and
authors the SICD metadata. The host-only C test and the relocated C11 and
C++20 consumers exercise a namespace-prefixed fixture with classification split
across an XML comment. The relocated C++20 test composes CPHD, processing and
SICD authoring with MatX discovery disabled. The sanitizer tests use one small
32 × 32 SICD scene with 64 pulses.

Set `CURF_SICD_INTEROP_PYTHON` to a Python with SARkit 1.12.1 and SarPy 2.1.1
to enable `curf.cphd_slant_plane_interop`. It adds SICD 1.3.0 XSD and
required SARkit consistency checks, SarPy pixel readback, independent corner projection,
subpixel target locations and spatial spectrum checks. Add `--real-cphd PATH` to
`qualify_slant_plane.py` to reproduce the check with the Kourou collection used in
the example guide. The real-data case uses the centre 512 pulses, 128 × 128 pixels,
0.2 m range spacing and 10 m cross-range spacing.

## SICD/NITF qualification

The bounded profile has three paths for complex-float32, single-segment NITF 2.1.

| Product | Independent read and write |
| --- | --- |
| SICD 1.3.0 monostatic | SARkit 1.12.1, SarPy 2.1.1 and the pinned 1.3.0 XSD |
| SICD 1.4.0 monostatic | SARkit 1.12.1 and the pinned 1.4.0 XSD |
| SICD 1.4.0 bistatic | SARkit 1.12.1 and the pinned 1.4.0 XSD with distinct transmit and receive trajectories |

The [reproduction instructions](../../../tools/sicd/README.md) record fixture
provenance and checksums. Tests compare all native complex pixels in bounded
windows and verify selected metadata, nonzero crops, malformed input statuses,
strides, overlap and incomplete finalize recovery. The CUDA consumer qualifies
ordered reads, synchronous writes, narrowing refusal, close completion and
capture refusal. The MatX consumer binds a tensor directly through the same
public API. CUDA memcheck, racecheck, initcheck and synccheck reported zero errors. Additional container probes cover sparse 9,000- and 10,000-column
single-block inputs, including the zero block-size sentinel.

Local qualification uses NVIDIA GB10, aarch64, CUDA 13.0.88 and GCC 13.3.
Relocated Core-only, CPHD-only, SICD-only and combined package probes
check discovery, header presence and matching contract fingerprints. The
SICD-only install was also used for native C11, C++20, CUDA and MatX consumers.
This is source-profile evidence for the listed configurations.


## SAR graph replay qualification

The capture suites exercise the [SAR replay profile](../../reference/core/sar.md#sar-replay-support)
on DGX Spark GB10 (aarch64, SM 121), with NVIDIA driver 580.173.02,
CUDA 13.0.88 and GCC 13.3.0. Complete compression, phase application and finite formation agree
with eager results across repeated launches with new payload values. The
fixtures cover odd lengths, strided even lengths and compact power-of-two
lengths with changing supplied taps, plus third-order midpoint TaylorFast. The
independent DFT check uses both leg distances for explicit Tx/Rx. In this
fixture the two-leg absolute complex error limits are `3e-6` for complex64 direct,
`5e-8` for complex128 direct and `2e-4` for anchored Taylor. The separate
eager-to-replay absolute complex error limit is `1e-6`.

Retained tests cover reset, subtraction with original weights, repeated
compression and addition, snapshots, copied XYZ ownership, and serialized
launches across streams. The continuous-strip workflow exercises replay after
eager scroll. Retirement tests exercise idle FFT cache growth, competing owner
capture, kernel-only clones, scope unwinding, outstanding launches and close
after acknowledgement. CUDA-host, C11 and C++20 SDK checks reuse the capture
fixtures. The optional MatX test also records repeated retained Tx/Rx add and
snapshot using borrowed MatX tensors.

```sh
ctest --test-dir build/processing --output-on-failure -R \
  '^(curf\.(capture.*|accumulator_retirement|resource_recovery|matx_interop|installed_sdk)|sar_workflow_continuous.*)$' \
  -LE sanitizer
ctest --test-dir build/processing --output-on-failure -L '^sanitizer$' -R \
  '^curf\.(capture_(memcheck|racecheck|initcheck|ordering_initcheck|synccheck)|accumulator_retirement_memcheck)$'
```

## SAR product geometry and transitions

### Cartesian frame pairs

The existing `curf.transform` and `curf.transform_device` tests qualify the
Cartesian families independently of SAR setup, propagation, retention and PGA.
Each cell identifies a source-to-destination pair in the host and device inventory.
The device tests also cover strided, mixed-precision and captured transforms.
See the [coordinate contract](../../reference/core/coordinates.md).

| Source / destination | ECEF | ENU | NED | Scene-local |
| --- | --- | --- | --- | --- |
| ECEF | ✓ | ✓ | ✓ | ✓ |
| ENU | ✓ | ✓ | ✓ | ✓ |
| NED | ✓ | ✓ | ✓ | ✓ |
| Scene-local | ✓ | ✓ | ✓ | ✓ |

### Retained transition support

| Model and backend | Creation geometry | Sample / geometry precision | Replace with affine | Replace with XYZ | Scroll affine rows |
| --- | --- | --- | :---: | :---: | :---: |
| Effective centre / qualified retained MatX profiles | Affine or XYZ | complex64 / float32 or float64, complex128 / float64 | ✓ | ✓ | ✓ |
| Explicit Tx/Rx / `direct_fp64` | Affine or XYZ | complex64 or complex128 / float64 | ✓ | ✓ | ✓ |
| Explicit Tx/Rx / `block_taylor_two_leg_fp64` | Affine | complex64 or complex128 / float64 | — | — | — |

Scroll requires an affine current grid and blocks subtraction until reset or replacement.
Replacement clears the image on success. The two-leg consumer tests that refused
transitions preserve non-empty images and their prior grid, and that mutating a caller's
point buffer after the queued copy completes leaves the retained geometry intact.
Replacement temporarily holds both allocations. Same-shape memory reuse remains
larger-image qualification work.

### Workflow evidence

| SDK workflow | Effective centre | Direct Tx/Rx | Anchored Tx/Rx | Assertion |
| --- | :---: | :---: | :---: | --- |
| `spotlight` | ✓ | ✓ | ✓ | Finite image matches the analytic point-target sum. |
| `independent` | ✓ | ✓ | ✓ | Independent snapshots match fresh formation. Anchored reuses the fixed grid via reset. |
| `video` | ✓ | ✓ | ✓ | Original-batch removal and new pulses match the fresh sliding aperture. |
| `tiled` | ✓ | ✓ | ✓ | `tile_offset` places separate images on a caller-owned canvas. |
| `continuous` | ✓ | ✓ | — | Overlap retains its values and new rows contain subsequent pulses. |
| `autofocus` | ✓ | — | — | Product formation uses the recovered midpoint PGA phase. |

Product setup tests cover bounded drift, zero tolerance, phase-budget refusal,
unenclosed distance domains, overrides and transactional publication. The CPHD test
checks a curved wide-baseline product and a bounded-drift fixture against a DFT plus
independent two-leg distances. The relocated CPHD SDK builds both examples and
qualifies autofocus with one selected backend applied to both passes.

On the 512-pulse Umbra Kourou selection beginning at vector 11431, both models
formed a 256×256 product. Direct Tx/Rx reported a common-axis phase bound of
`9.15e-5` rad against the default `0.02` rad budget.

Use the [standalone Release build](../../reference/core/sar.md#build-and-package-targets) on GB10
(aarch64, SM 121) with CPHD, image formation and processing tests enabled.
Run from the repository root.

```sh
ctest --test-dir build/processing --output-on-failure -R \
  '^(curf\.(transform(_device)?|sar_setup(_c)?|surface|placement|image_formation|installed_sdk|cphd_installed_sdk)|sar_two_leg_consumer|sar_workflow_.*)$'
for tool in memcheck racecheck initcheck synccheck; do
  compute-sanitizer --tool "$tool" --show-backtrace device --error-exitcode 86 \
    build/processing/processing-sdk-consumers/curf_sar_two_leg
done
```

## Fixed-grid accumulation

Tested on GB10 (aarch64,
SM 121, driver 580.173.02), CUDA 13.0.88, GCC 13.3.0, MatX 1.1.0 and CCCL
3.3.4. The [SAR guide](../../reference/core/sar.md#fixed-grid-accumulation) records the supported
configurations.

The retained C++ consumer uses 259 pulses and a skew 17×19 affine grid. It
runs direct FP64 with separated near-local legs, both two-leg routes at
10 km in ECEF with complex64 storage, and both at 10 km in local coordinates
with complex128 storage. It splits the weighted aperture across two
streams, evicts the original leading batch, compares the tail with fresh
formation, then removes the remainder. Other checks exercise unweighted
updates, empty batches, one-bin profiles, strided snapshots and reset.
The C11 consumer checks an independent analytic zero-delay contribution,
creation-bound propagation metadata through the shared info query, and removal. The optional MatX consumer exercises
borrowed MatX arrays. Resource recovery tests inject a completion-record
failure and verify that reset allows the same owner to be reused. Admission
checks cover foreign-context preflight and geometry transition refusals.
Captured updates, snapshots and unscrolled reset are qualified in the replay
suite. After a scroll, capture refuses subtraction and reset. Grid and point
replacement and scrolling are eager transitions. Anchored Taylor refuses
grid and point replacement and scrolling. The metadata checks include
midpoint presets, custom midpoint controls and both Tx/Rx backends.

Maximum normalized complex errors from the fixture are below. Each pixel
uses the larger of one and its full-aperture absolute contribution mass
as the denominator. The same-backend comparison and cancellation gates
allow 32 times the stored component type's machine epsilon. The
independent DFT/two-leg comparison uses the eager SAR fixture budgets and reports
the error including the anchored Taylor approximation, separately from
the error introduced by retaining and rounding between batches.

| Backend / samples | Chunked vs fresh | After leading batch removal vs fresh tail | After removing all pulses | Independent DFT and two-leg reference |
| --- | ---: | ---: | ---: | ---: |
| `direct_fp64` / complex64 | 5.35e-8 | 3.52e-8 | 3.74e-8 | 6.45e-8 |
| `block_taylor_two_leg_fp64` / complex64 | 5.31e-8 | 3.52e-8 | 3.61e-8 | 6.45e-8 |
| `direct_fp64` / complex128 | 1.18e-16 | 6.63e-17 | 6.63e-17 | 7.56e-15 |
| `block_taylor_two_leg_fp64` / complex128 | 7.52e-16 | 6.45e-17 | 6.45e-17 | 1.00e-9 |

Use the [standalone build](../../reference/core/sar.md#build-and-package-targets). Run from the
repository root.

```sh
ctest --test-dir build/processing --output-on-failure -R \
  '^(curf\.(accumulator(_c|_retirement)?|resource_recovery|capture(_c)?|matx(_io)?_interop|sar_numerics|sar_qualification|backprojection_backends|installed_sdk|cphd_installed_sdk)|sar_two_leg_consumer|sar_workflow_video)$'
for tool in memcheck racecheck initcheck synccheck; do
  CUDA_MODULE_LOADING=EAGER compute-sanitizer --tool "$tool" --show-backtrace no \
    --error-exitcode 86 build/processing/processing-sdk-consumers/curf_sar_two_leg
done
```

## Eager SAR qualification

The standalone SAR Release build used
GB10 (aarch64, SM 121), driver 580.173.02, CUDA 13.0.88, GCC 13.3.0,
MatX 1.1.0 with 64-bit indices, and CCCL 3.3.4. The resulting recommendation
is the [checked eager path](../../reference/core/sar.md#recommended-eager-tensor-to-image-path).

| Evidence | Qualified inputs and reference |
| --- | --- |
| `curf.sar_numerics` | Direct long-double DFT of complex values, including unit, odd and even lengths, middle padding, all three normalization modes, supplied strided taps and generated windows. The affine two-target fixture compares complex pixels against the DFT followed by independent interpolation and carrier restoration. Both bin boundaries are exercised separately. The numerical tests also check layouts, offsets, unsupported dtypes, and aliases. |
| `curf.sar_qualification` | Independent physical frequency sum at the focused off-grid peak for rectangular and Hann apertures, plus resolution and sidelobe gates. Both TaylorFast and Double run this check. Checks explicit stream, layout and admission behavior. |
| `sar_two_leg_consumer` | Full checked compression, sampling, and formation on a weighted skew affine grid. The oracle uses a long-double DFT of the stored history, then independent Tx and Rx distance differences and the documented half-open interpolation interval. Tests FFT lengths of 51 and 52 cropped to 48 bins and a full 48-bin history, with local separated legs at 20 m, ECEF separated legs at 10 km, and local coincident legs at 10 km. The C entry point also checks that unsupported combinations, invalid geometry inputs and unsupported capture preserve the entire output allocation. |
| `dsp_unification.sar` | Separately checks checked and simulator compression axes against independent DFTs and preserves the two-leg comparison against a direct frequency-domain physical reference. |
| Installed SDK verifier | Rebuilds and runs standalone C11, C++20 and CUDA-host consumers from the relocated SDK and runs the independent numerical suite from installed headers/libraries. The ordinary consumers link without finding MatX. The separate `curf.matx_interop` check covers the opt-in MatX path. |

The midpoint direct affine fixture caps absolute complex pixel error at
`1.5e-3` for float32 local geometry, `2e-6` for complex64 with float64 geometry,
and `1e-11` local or `2e-8` ECEF for complex128 with float64 geometry. It also
checks a conservative bound using range roundoff, the maximum neighbouring-bin
gradient, carrier sensitivity and FFT roundoff. A separate X-band phase test
with float64 geometry gates complex64 at `1e-6` rad and complex128 at `2e-8` rad
for the tested local standoffs from 150 m to 50 km. Rectangular and Hann peak
phase and relative complex error must stay below `0.02` rad and `2%` respectively.
The latter compares against the full frequency sum and includes interpolation
error. The X-band phase test holds the stored geometry fixed so its error
excludes coordinate quantization.

TaylorFast aperture checks ran on GB10 using complex64 samples and float64
geometry. At 10 km standoff, the two backends peaked at the same pixel in
both windows and passed the same resolution and sidelobe gates.

| Window | TaylorFast peak phase error (rad) | TaylorFast peak relative complex error | Double peak phase error (rad) | Double peak relative complex error |
| --- | ---: | ---: | ---: | ---: |
| Rectangular | 1.50e-5 | 1.52e-4 | 4.81e-6 | 1.51e-4 |
| Hann | 1.18e-5 | 4.67e-5 | 9.88e-7 | 4.52e-5 |

The Tx/Rx full-chain error is the maximum over pixels of absolute complex
error divided by the larger of one and the sum of absolute interpolated
weighted contributions. That denominator stays stable when pulses cancel.
The direct fixture gates complex64 at `3e-7` to allow complex64 FFT, packing
and output rounding. Its complex128 gate is `5e-8` and includes geometry
and phase error. The anchored fixture gates at `7e-5` for the tested grid
and range, including interpolation displacement from the Taylor remainder.
The largest observed normalized errors were `5.61e-8` for direct and
`5.61e-8` for anchored formation. These fixture comparisons are separate from
the [host Taylor admission bound](../../reference/core/backprojection.md#checked-txrx-admission).

Use the [standalone CMake configuration](../../reference/core/sar.md#build-and-package-targets) and run
the following from the repository root. Set `CURF_BUILD_EXPERIMENTAL_BACKPROJECTION=ON`
to reproduce the broader backend regression sweep from the same configuration.
The recommended routes are standard backends.

```sh
cmake --build build/processing
ctest --test-dir build/processing -V \
  -R '^(curf\.(sar_numerics|sar_qualification|backprojection_accuracy|backprojection_backends|sar_setup(_c)?|matx_interop)|sar_(c|cpp|cuda|two_leg)_consumer|dsp_unification\.sar)$'
ctest --test-dir build/processing --output-on-failure -R '^curf\.installed_sdk$'
compute-sanitizer --tool memcheck --show-backtrace no --error-exitcode 86 \
  build/processing/processing-sdk-consumers/curf_sar_two_leg
compute-sanitizer --tool synccheck --show-backtrace no --error-exitcode 86 \
  build/processing/processing-sdk-consumers/curf_sar_two_leg
```

On this ARM/CUDA build, host backtrace collection inside Compute Sanitizer
crashes in the system unwinder. Disabling backtraces allowed both device checks
to complete with zero errors.

The fixture budgets qualify these numerical examples. End-to-end product
calibration, geolocation and DEM correction require separate evidence.
Midpoint endpoint rounding for arbitrary origins remains open.
Retained state, general CUDA capture and the wider backend accuracy and
performance survey are not yet qualified.

## Midpoint backend qualification

The expanded independent midpoint sweep ran in an x86_64 Release build
with NVIDIA H100 NVL (SM90), driver 610.57.04, CUDA 13.0.88, GCC 13.3.0,
CMake 3.30.4, MatX 1.1.0, CCCL 3.3.4 and DLPack 1.3. The build enabled
`CURF_BUILD_CORE_TESTS` and `CURF_BUILD_EXPERIMENTAL_BACKPROJECTION`.
The [backprojection guide](../../reference/core/backprojection.md#independent-midpoint-limits) lists
the error budgets, characterized limits and the shifted-origin endpoint
failures reproduced with MatX.

The earlier matched GB10 and H100 NVL build showed a largest absolute
difference of `3.06e-14` across the 76 independent midpoint rows. It also
reproduced both shifted-origin endpoint failures. The added retained, nonplanar
and experimental fixture results in this section are from H100 NVL.
Compute Sanitizer 2025.3.1 reported zero errors and leaks for the expanded
accuracy sweep in memcheck. The direct Double, TaylorFast
float-sample/float-geometry, and experimental vectorized presets also passed
their focused racecheck registrations.

```sh
cmake --build build/processing --target curf_backprojection_accuracy
ctest --test-dir build/processing -V -R '^curf\.backprojection_accuracy$'
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 86 \
  build/processing/curf_backprojection_accuracy
```

## Backprojection accuracy and cost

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

## Detection and clustering

The detection and clustering tests exercise checked C and C++ APIs, independent stencils for every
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

## Pulse compression and Doppler

The local eager checks use Linux aarch64, NVIDIA GB10, CUDA 13.0.88, GCC 13, MatX 1.1.0,
and CCCL 3.3.4. Small deterministic correlation fixtures use absolute error budgets of
`2e-5` for float32 and `1e-12` for float64. The installed example requires its range and signed
velocity peaks to match target truth within one bin. Independent DFT checks exercise the retained
pulse count and phase after single and double delay cancellation. The installed C11, C++20,
CUDA-host, and mixed MatX consumers use the same functional path. Compute Sanitizer checks memory,
races, initialization, and synchronization on the independent fixtures. The simulator's existing
CPI, window, and re-arm tests cover its published crop, gain, axes, and reference replacement.

First use of a new FFT shape can incur substantial cuFFT planning latency. Repeated calls also
transform the supplied reference each time. The
[diagnostic benchmark](../../../tests/processing/benchmarks/README.md#conventional-pulse-compression)
reports setup-sensitive and warm measurements for several burst sizes. Measurements on GB10 are
local diagnostics. The benchmark compares functional and prepared calls on the same workload.
Cross-platform timing remains open.

## CPHD format qualification

The standalone CPHD Release builds used GB10 (aarch64, SM 121), driver 580.173.02,
CUDA 13.0.88, GCC 13.3.0, MatX 1.1.0 with 64-bit indices, and CCCL 3.3.4.
The enabled build passed the 14 selected CTest entries, including the relocated
CPHD SDK and both independent suites using SARkit 1.12.0, NumPy 2.2.4 and
lxml 6.1.3. The disabled build passed the relocated processing SDK check and
refused the `cphd` CMake component. CUDA memcheck and synccheck reported zero
errors on the device decode suite with `--show-backtrace no`.

### Reproduce

Use the [standalone CMake configuration](../../reference/core/sar.md#build-and-package-targets), set
`CURF_BUILD_CPHD=ON` and point `CURF_CPHD_INTEROP_PYTHON` at a Python
environment with SARkit, NumPy and lxml. Build and run from the repository root.

```sh
cmake --build build/processing
ctest --test-dir build/processing --output-on-failure \
  -R '^curf\.cphd_(c$|cpp$|device(_c)?$|profiles$|metadata$|authoring(_host|_c)?$|compatibility$|interoperability$|installed_sdk$)'
```

For the disabled check, configure a separate standalone processing test build with
`CURF_BUILD_CPHD=OFF` and `CURF_BUILD_IMAGE_FORMATION=OFF`, build it, and
run `ctest --test-dir <disabled-build> --output-on-failure -R '^curf\.installed_sdk$'`.
The verifier checks the relocated package and explicitly requests the unavailable
`cphd` component.

## CPHD image formation evidence

The standalone GB10
(aarch64, SM 121, driver 580.173.02) validation used CUDA 13.0.88, GCC 13.3.0,
MatX 1.1.0 and CCCL 3.3.4. The independent fixture writes a noncoincident
nine-vector scene with an off-centre point target and nonunit pulse amplitudes.
The reference independently decodes the stored signal and PVPs, applies
AmpSF, evaluates a direct DFT and interpolates using the two independent
reference-subtracted path lengths. The checked C and C++ output arrays agreed
for every pixel.

| Explicit Tx/Rx backend | Selection and FFT | Max absolute complex error | Max error if midpoint were substituted |
| --- | --- | ---: | ---: |
| `direct_fp64` | 9 vectors, 63 bins | 7.81e-8 | 7.11 |
| `block_taylor_two_leg_fp64` | 7 vectors from index 1, 64 bins | 1.29e-7 | 5.60 |

The acceptance bounds multiply `max(1, sum(abs(decoded history)) / FFT length)`
by `3e-7` for direct and `7e-5` for anchored. The direct bound allows
complex64 decode, FFT and output rounding. The larger anchored bound also
allows the admitted geometry approximation. The interpolated DFT is the
reference, so these gates isolate execution error from linear interpolation's
difference from a direct physical frequency sum.

The relocated SDK exercises both explicit routes, midpoint Double and
TaylorFast, and the public CLI with omitted and explicit backend selection.
CUDA memcheck and synccheck passed for the explicit direct C consumer,
explicit anchored C++ consumer, and default TaylorFast CLI. The GB10 runs
used `--show-backtrace no` to avoid a host unwinder crash under instrumentation.
Use the same standalone build as above with image formation enabled.

```sh
ctest --test-dir build/processing -V -R '^curf\.(cphd_image.*|image_formation|cphd_installed_sdk)$'
```

With TaylorFast in both stages, the 127- and 128-pulse injected-error
fixtures recovered phase to at most `0.02391` rad RMS after removing the
affine phase term. The final images retained at least `99.996%` of the
clean-image focus metric. With Double auxiliary formation the maximum
phase error was `0.02373` rad. The relocated CLI and CUDA memcheck and
synccheck passed with the new auxiliary backend.

The documented Umbra Kourou collection, SHA-256
`022f59d30a37768e6b00186a476fdd812503edaf155bdbc01f94b71d18124887`, also
ran through the current CLI with 512 vectors starting at 11431 and a 256×256
image. Default TaylorFast and explicit direct FP64 differed by
`2.85e-4` full-image complex NRMSE. The combined midpoint/common-axis phase
bound was `0.00558` rad and PGA accepted zero corrections in both runs.
Switching the auxiliary stage to TaylorFast left both final images bitwise
identical to their respective Double-auxiliary runs.
The real-data comparison measures backend agreement on this selection. The current
examples cover [curved product formation with either model](../../../examples/core/sar/README.md#form-one-image)
and [midpoint autofocus using one backend for both passes](../../../examples/core/sar/README.md#apply-phase-gradient-autofocus).
