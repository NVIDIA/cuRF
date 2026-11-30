<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spatial statistics and angle estimation qualification

The spatial processing interfaces compose array geometry, complex steering and projection,
covariance and conditioning, Hermitian decomposition, EFT source counting,
and bounded direction estimates. The public [API catalog](../../reference/api/callable-domains.md)
links the checked C11, C++20, and CUDA-host interfaces and the optional MatX adapter.

## Evidence by route

| Family and access | Independent reference and tested limits |
| --- | --- |
| [Geometry and steering](../../reference/core/steering.md) | Host ULA, rectangular and sparse aperture selection and scheduled TDM virtual geometry use explicit coordinates and ordered channel maps. GPU steering tests compare analytic phases, supplied/generated taper amplitude, angle conversion, masks and positive strides in float and double. Inline geometry and generated coefficients are captured through 256 channels. Replay observes changed device directions and tapers. Staged geometry rejects capture. |
| [Covariance and conditioning](../../reference/core/covariance.md) | Scalar complex products provide entry and normalization truth for compact, strided and masked snapshots. Explicit subarray sums validate smoothing, reduced channel order, mirror averaging and loading. A scheduled TDM snapshot gather feeds masked covariance in the same graph. Its two-channel oracle checks nonzero imaginary cross-terms, stride gaps and usable looks as one collection replays counts 1 → 2 → 0 → 3. A second collection stays active. |
| [Hermitian decomposition](../../reference/core/eigensystem.md) | Values-only and eigenpair modes check ascending values, residuals and orthogonality in both precisions, including repeated, clustered and zero modes. Invalid or inactive input is distinguished from solver failure. A finite Hermitian matrix with an unrepresentable eigenvalue exercises the real backend item check and zeroed payloads. Injected handle creation, stream binding and SYEVD submission failures verify native diagnostics and fresh retry outputs on the same stream. The test observes stream synchronization and release of the failed solve’s device workspace. A call-level error invalidates the call's outputs. |
| [EFT](../../reference/core/eigensystem.md) | Independent Wishart training and holdout spectra qualify the stated white-noise regimes in both precisions. Scalar and device look inputs exercise zero-source success, missing looks, invalid spectra, inactive rows, positive scaling and additive loading. Untabulated profiles and transformed statistics have no calibrated false-alarm claim. |
| [Beamforming, Bartlett and MVDR](../../reference/core/beamforming.md) | Explicit sums distinguish complex projection, normalized Bartlett power and MVDR distortionless gain. The simulator's historical direct weight product uses conjugated caller weights at the checked projection boundary, preserving the signed phase convention. Independent pulse-Doppler, FMCW and bistatic array fixtures check signed peaks, patterns or coherent gain. Functional and prepared MVDR exercise changed inputs and separate item and direction failures. List and grid access checks independent peaks, refinement and bounded outputs. |
| [MUSIC, Root-MUSIC and ESPRIT](../../reference/core/subspace.md) | Analytic steering and covariance cover snapshots, supplied covariance and external eigenpairs. Repeated eigenspace rotations preserve MUSIC off-peak power. A half-wavelength ULA with source projections separated by 0.12 resolves two sources before coherence, refuses the collapsed coherent model, and resolves after smoothing three translated subarrays. Distinct in-plane and out-of-plane unit directions on the same ULA cone produce equal power within eight component epsilons relative to peak power. Filled ULA/URA tests cover Root-MUSIC and automatic, single-explicit and dual-explicit ESPRIT, collapsed projected rank, invalid shifts, and paired planar projections. |
| [Selection and rank-one residual](../../reference/core/subspace.md#rank-one-residual-and-execution) | Tests cover exact score ties, angular separation, grid refinement, zero capacity, overflow and NaN padding. ESPRIT's native rotation criterion and Bartlett response power produce different orders in an analytic damped-mode fixture. Equal aligned and orthogonal energies give a residual of one half. Invalid denominators and missing looks have separate outcomes. |

## Capture and installed consumers

C11, C++20 and CUDA-host use the same relocated `spatial_*_consumer`
fixture, with the existing `beamforming_*_consumer` fixture for projection and
MVDR. The MatX column records calls in the separately relocated native MatX
consumer. These are representative calls. The numerical suites above exercise
both precisions, more access forms and larger geometry.

| Route | Precision | Capture and evidence | C11 / C++20 / CUDA-host | MatX |
| --- | --- | --- | --- | --- |
| Host ULA and uniform subarray selection | Float64 coordinates | Host-only | ULA and automatic selection | ULA setup |
| Device angle conversion and steering | Float32/64, complex64/128 steering | Device conversion supports capture. Steering supports capture through 256 channels. Steering replays changed device directions and tapers. Staged steering refuses. | Angle conversion and steering | Steering |
| Covariance | Complex64/128 | Capture uses the CUDA kernel. Replay covers dense input and scheduled TDM gather with masks and device row counts. | Snapshots to covariance | Counted and masked |
| Smoothing, forward/backward averaging and loading | Complex64/128 | Arithmetic geometry and inline maps support capture. Large staged maps refuse, as checked with mirror averaging. | All four operations | All four operations |
| Hermitian decomposition | Complex64/128 | Eager, with a tested capture refusal | Eigenpairs | Values only |
| EFT | Float32/64 eigenvalues | Capture supports device look/row counts and replays changed counts. | Device look count | Device look count and source counts fed into MUSIC |
| Projection and standalone Bartlett spectra | Complex64/128 | Fixed-order CUDA capture path for projection, with changed values on replay. The standalone Bartlett spectra support capture. The snapshot route is exercised in a counted graph. | Projection and covariance Bartlett | Projection and snapshot Bartlett |
| Combined Bartlett angles, functional and prepared MVDR spectra/angles | Complex64/128 | Eager. Tests check refusal for combined Bartlett and MVDR. | Combined covariance Bartlett, functional and prepared MVDR angles | Prepared MVDR spectrum and grid angles |
| MUSIC spectrum, supplied eigenpairs | Complex64/128 | Capture replay guards inactive and invalid models with uninitialized eigenpairs. | Supplied eigenpairs | Supplied eigenpairs with scalar and device models |
| MUSIC angles, supplied eigenpairs | Complex64/128 | Capture with caller-owned spectrum. Angle-only execution refuses before submitting work. | — | — |
| MUSIC spectrum and angles, covariance or snapshots | Complex64/128 | Eager. Both spectrum producers refuse before submitting work. Combined calls use the same producers or eager scratch for angle-only results. | Covariance angles | — |
| Root-MUSIC and ESPRIT, including explicit shifts | Complex64/128 | Eager through the shared gridless path. Covariance calls refuse before submitting work. | Automatic covariance calls | Automatic covariance calls |
| Standalone list selection | Float32/64 | Capture replay changes device scores through exact and near ties. | List selection | List selection |
| Standalone grid selection | Float32/64 | Eager host-axis staging. Capture refusal is tested. | Grid selection | Grid selection |
| Rank-one residual | Complex64/128 | Supplied responses replay changed masks and response payloads. Angle-derived responses stage geometry and refuse capture. | Both forms | Supplied response |

The installed SDK verifier exercises relocation, C11/C++20/CUDA-host execution,
mixed MatX and DLPack arguments and private dependency isolation. The MatX
fixture checks that const elements are accepted for input and refused for
writable results, including an ESPRIT count output.

## Validation profiles

### Local GB10

The Release profile used NVIDIA GB10 (aarch64, SM 121), driver 580.173.02,
GCC 13.3.0, CMake 3.30.4, CUDA 13.0.88, cuBLAS 13.1.1.3, cuSOLVER 12.0.4.66 and
Compute Sanitizer 2025.3.1.0. Tensor dependencies were MatX 1.1.0 with 64-bit
indices, CCCL 3.3.4 and DLPack 1.3.

The GB10 qualification passed the numerical suites, EFT holdout, cuSOLVER recovery,
native MatX test and three source-build spatial consumers. The relocated
SDK run passed all 48 CTest consumer cases, including the new C11, C++20
and CUDA-host spatial consumers, and executed the relocated MatX fixture.
All 28 checks in the sanitizer selection below passed. Each of steering, covariance, eigensystem,
beamforming, subspace, MIMO and MatX arguments passed memcheck, racecheck,
initcheck and synccheck. The MatX sanitizer target ran without CPHD fixtures.

Use an explicit numeric CUDA architecture. The example targets GB10 (121).
Use 90 for H100. The simulator fixtures install into the configured prefix.
Install NumPy, SciPy, pytest and PyYAML into the configured Python environment and
ensure Compute Sanitizer is on `PATH` at configure time.

```sh
cmake -S . -B build/spatial -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/spatial/install" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCURF_CUDA_ARCHITECTURES=121 \
  -DCURF_BUILD_CORE_TESTS=ON -DCURF_BUILD_TESTS=ON \
  -DCURF_BUILD_SIMULATOR=ON
cmake --build build/spatial --parallel
cmake --build build/spatial --target curf-auto-check
ctest --test-dir build/spatial --output-on-failure --no-tests=error -R \
  '^(curf\.(steering|covariance(_context)?|eigensystem(_recovery)?|eft_calibration|beamforming|subspace|mimo(_preflight)?|matx_interop|resource_recovery|installed_sdk)|spatial_(c|cpp|cuda)_consumer|physics\.pipeline\.(pd|fmcw|sar)|simulator\.fmcw\.channel_processing)$'
ctest --test-dir build/spatial --output-on-failure --no-tests=error -R \
  '^curf\.(steering|covariance|eigensystem|beamforming|subspace|mimo|matx_arguments)_(memcheck|racecheck|initcheck|synccheck)$'
```

### x86-64 CI

The initial spatial processing qualification ran in Release for SM 90 on
NVIDIA H100 NVL with driver 610.57.04, GCC 13.3.0 and CUDA 13.0.88. The CI image
uses CMake 3.30.4, MatX 1.1.0 and CCCL 3.3.4. Processing passed 149 cases,
including its relocated SDK verifier. Quick passed 188 cases and a separate
four-case physics selection. The full GPU sanitizer jobs remained manual in
that run.

A second H100 NVL qualification passed 153 processing cases, including the relocated
SDK verifier and the new spatial consumers. Quick passed 188 cases and
the four-case physics selection. The build used the same CUDA architecture
and toolchain. The quick runner reported NVIDIA H100 NVL with driver 595.91.07.
The full GPU sanitizer jobs remained manual.

## Limits and execution costs

Counts, statuses, padding and exact ties are checked exactly. The close
MUSIC fixture requires each expected peak to exceed off-source candidates by
100×. Its smoothed covariance has absolute error budgets of `5e-7` for
complex float and `1e-14` for complex double. The damped ESPRIT test checks
direction cosines to `1e-8`. The family guides record the separate budgets for
beam power, angles and the eigensystem checks. EFT uses a held-out noise trial
budget and a 95% Wilson lower bound of 95% for exact one- and two-source
recovery in the stated 20 dB orthogonal-source model. A valid zero estimate
is separate from an outcome that supplies no estimate. Smoothing and
forward/backward averaging can change the statistics and carry no implied
increase in independent looks.

Counted work keeps row capacity, usable looks, assumed source model and
written angles separate. The gather/covariance replay changes device counts
without staging them on the host. Supplied-eigenpair MUSIC runs on the
caller stream. An initcheck fixture leaves eigenpairs uninitialized behind
zero-model, invalid-model and inactive-row guards and checks writes through
a strided output. Eager solver waits are still required where documented.
Dual ESPRIT can read back a retry flag. Its model counts and row counts
remain device inputs.

The [covariance reference](../../reference/core/covariance.md) describes dispatch and staging. See [the covariance measurements](#covariance-and-spatial-conditioning) for tested costs.
The [eigensystem guide](../../reference/core/eigensystem.md) documents a 32 MiB packed-matrix
target and a 64 MiB batched solver workspace budget, with a single-matrix
fallback. See the [beamforming measurements](#beamforming-and-angle-estimation) for compact and strided projection times and the fresh/prepared MVDR comparison. The compact projection path allocates a stream-ordered transpose
of the weights. Prepared MVDR retains covariance factors and omits refactorization
on each scan. Standalone grid selection and angle-derived residuals stage
host-generated records and can wait on the caller stream for the copy.
These measurements apply to the tested layouts and apertures.

## Beamforming and angle estimation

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

### Local performance measurements

`curf_beamforming_tests --benchmark` checks every output and reports warm
end-to-end time over 20 complex-float calls, including host submission and
stream work. These measurements come from a single run of the spatial processing follow-up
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

## Covariance and spatial conditioning

On GB10 (aarch64, SM 121) with CUDA 13.0.88 and driver 580.173.02, the sweep measured these warm
end-to-end times per call. The general path uses twice-strided complex
samples. Both routes write counts.

| Precision | Channels | Looks | Items | Eager (µs) | General CUDA (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| complex float | 32 | 64 | 1 | 11.6 | 10.4 |
| complex float | 128 | 256 | 8 | 51.7 | 83.7 |
| complex double | 64 | 64 | 8 | 72.5 | 93.5 |
| complex double | 128 | 256 | 8 | 733.0 | 966.7 |

First eligible submission in this run took about 40 ms for complex float
and 409 ms for complex double, including cuBLASLt first-use work.

## EFT statistical coverage

Each early-step cutoff is the larger of the upper-tail quantiles measured
on full-dimension white noise and on white noise of the candidate dimension.
Both use a per-step budget of `Pfa / (C - 1)`. The last-step cutoff is fitted
on full-dimension trials that passed the earlier steps, using the remaining
empirical false-alarm budget. This calibrates the trial-level probability
of a positive count when the true count is zero while accounting for
dependence between steps.

The qualified grid is `C in {4, 8, 16}`, `K in {64, 128}`, and
`Pfa in {0.01, 0.05}`. Each profile uses 32,768 independent training
spectra. The held-out test uses 16,384 fresh noise-only trials per profile
and 2,048 trials each for one and two orthogonal sources at 20 dB. The
reference uses complex Wishart Bartlett factors and NumPy's Hermitian
eigensolver, independent of cuRF's covariance and solver. Both public
precisions are tested. The noise-only test checks each observed rate
within four combined training and held-out binomial standard errors of its
target, and reports Wilson 95% intervals for the held-out measurements.
The signal tests require the lower end of each held-out Wilson 95% interval
to reach 95% exact model-count recovery.

On GB10 with CUDA 13.0, both precisions produced the same counts on the
held-out fixture. The observed trial-level false-alarm rates were:

| Channels | Looks | Pfa target 1% | Pfa target 5% |
| ---: | ---: | ---: | ---: |
| 4 | 64 | 1.03% | 5.01% |
| 4 | 128 | 0.90% | 4.96% |
| 8 | 64 | 0.98% | 5.10% |
| 8 | 128 | 1.23% | 5.24% |
| 16 | 64 | 0.92% | 4.69% |
| 16 | 128 | 1.05% | 5.02% |

The minimum exact source-count recovery across tested one- and two-source
profiles was 1,983 of 2,048 trials (96.83%, Wilson 95% interval
95.98%–97.50%).

The qualified model is uncentered, unloaded sample covariance with
independent circular complex white Gaussian looks. Positive scaling
preserves the score. Additive loading changes the profile. For a known
uniform load `delta`, the caller can recover unloaded eigenvalues as
`lambda_unloaded = lambda_loaded - delta`. When the load is much larger
than a noise eigenvalue, the loaded decomposition may already have lost
the relative precision needed for this subtraction. Smoothing,
forward/backward averaging, tapering, or colored or correlated noise
can change the statistical model. Use an explicitly justified look count
and preserve both the eigensystem and EFT outcomes in a composed pipeline.

The checked-in table is reproduced by
`python tests/processing/eft_calibration.py --table src/signal/spatial/eft_thresholds.cuh`.
CTest runs `curf.eft_calibration` when NumPy is available.
