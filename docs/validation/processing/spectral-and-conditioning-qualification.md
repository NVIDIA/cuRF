<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spectral and conditioning qualification

Spectral and conditioning provides independent spectral and conditioning stages, reference chirps and
nominal monostatic physical axes. It does not define channel organization, MIMO,
spatial estimation, detection, or a combined public range-Doppler owner.
The [spectral](../../reference/core/spectral.md), [generation](../../reference/core/fmcw-generation.md) and
[notch](../../reference/core/velocity-notch.md) guides define the supported contracts.

## Local profile

The local source build uses Linux aarch64 on NVIDIA GB10 (SM 121), GCC 13,
CUDA 13.0.88, MatX 1.1.0 and CCCL 3.3.4, with shared CUDA runtime and 64-bit
MatX indices. Tests use caller-owned managed/device tensors and explicit streams.
OptiX headers are unavailable, so the complex-scene plugin and its tests are
excluded. CPHD and experimental backprojection are disabled in this local profile.
The separate x86 CI profile is tracked below; this local run does not establish
other GPUs, binary-distribution or ABI stability.

The physics drivers use Python 3.13, NumPy 2.2.4, SciPy 1.15.3, pytest 9.0.2
and PyYAML 6.0.2 in a temporary test environment.

This host supplies fmt 9/spdlog 1.12 from an external dependency prefix. The
relocation harness clears SDK search-path environment variables; local execution
requires those external libraries to be loaded explicitly. They are dependencies
of the native core, not bundled spectral and conditioning or private MatX headers.

## Independent evidence

| Contract | Executable evidence |
| --- | --- |
| DFT phase/amplitude, real-half/full complex, float/double, odd/even/padded FFT, arbitrary rank and positive strides, generated/supplied taps | `curf.spectral` |
| Analytic chirp, axis signs, approaching/receding real-IF targets, both slopes, receive-channel phase and explicit conjugation recipe | `curf.fmcw_generation` |
| Conjugation/dechirp/complex gain multiplication, exact primary alias, arbitrary rank, active counts and poisoned inactive payload | `curf.conditioning` and `curf.conditioning_c` |
| Elementwise/summed power, selected-axis removal and scalar result | `curf.power` |
| Weighted/unweighted mean, single/double delay, shortened shapes, per-call denominator status | `curf.clutter` |
| Cyclic/noncyclic physical notch, nearest-bin and taper boundaries, axis admission and per-item status | `curf.notch` |
| Shared windows and native simulator/SAR conventions, including independent native range/Doppler DFT | `dsp_unification.windows`, `.sar`, `.fmcw` |
| Strict C11 rank-one real range shorthand and sizing; C++20/CUDA-host stage composition in both precisions | `fmcw_c_consumer`, `fmcw_cpp_consumer`, `fmcw_cuda_consumer` |
| Optional MatX and mixed tensor producers, borrowed-coefficient replay | `curf.matx_interop` and its copied installed consumer |

Numerical tolerances belong to the independent fixtures and their explicit
precision/operation budgets; matching another cuFFT wrapper is not an oracle.
Metadata errors are checked separately from device numerical statuses.
The generation fixture states its isolated-target, unaliased-bin and real-IF
amplitude assumptions. Nominal axis generation does not reinterpret bistatic MapAxes.

Fixed-signature capture changes samples, coefficients, valid counts and numerical
status at stable addresses. Spectral, power and clutter fixtures also exercise
eager resource growth while a graph remains live. Graph allocation/free nodes own
captured scratch; graph cloning and concurrent mutation of borrowed payloads are
outside the qualification. Generate chirps and axes eagerly before capture.

The installed/relocated SDK harness passes locally, including standalone C/C++
headers, strict C11/C++20/CUDA-host consumers, optional MatX discovery/absence,
MatX/mixed execution and compatibility mismatch checks. It uses copied consumer
sources and a renamed prefix with the original prefix absent. Ordinary consumers
disable MatX, CCCL and Holoscan discovery.

The final local processing tier passes all 87 cases, including the complete
installed/relocated harness. All 36 selected memory/race/initialization/
synchronization cases pass: five new spectral and conditioning suites, the optional MatX argument suite,
existing conditioning and shared SAR/FMCW adapters. All ten simulator FMCW
regressions pass. The installed physics fixtures also pass all 41 FMCW and 33 SAR
cases, including the affected TD path and independent window/resolution oracles.
Required C++ auto rules, repository formatting, Python lint/format,
processing documentation and DSP ownership checks pass. Sanitizers remain the
separate full GPU tier.

## Separate runner profile

A CI run passes lint, full enabled build, processing and quick jobs. The processing tier passes all 103
cases, including installed/relocated SDK and CPHD-enabled consumers. The quick
tier passes all 180 selected cases and all four pipeline fixture/mode cases
(install, pulse-Doppler, FMCW and SAR).

The runner profile is Linux x86-64, GCC 13, CUDA 13.0.88, MatX 1.1.0, CCCL 3.3.4
and SM 90 on NVIDIA H100 NVL (driver 610.57.04), with one visible GPU selected.
CI includes CPHD and the available complex-scene build. This provides a second
source-build/runtime profile; the 36 changed-path sanitizer results above remain
local GB10 evidence, not a claim that the complete full GPU CI tier was run.

## SAR workload integration

The merged SAR formation and range-compression work is included in the spectral and conditioning
integration. Its SAR formation/range-compression implementations and shared
context/plan resources remain unchanged. Spectral and conditioning retains the SAR semantic revision 2,
lazy driver lookup and private `libcurf_sar` dependency. The
[spectral guide](../../reference/core/spectral.md#relationship-to-sar-workloads) records the distinct
forward-FFT, checked-SAR geometric-center and simulator integer-bin conventions.

At the integration revision, local GB10
checks pass all 88 processing cases (including relocated consumers), 17 host-only
cases with GPUs hidden, 12 selected spectral/shared-SAR/FMCW sanitizer cases,
25 native SAR/FMCW simulator cases, and all 41 FMCW plus 33 SAR physics cases.
The added independent DFT fixture mixes forward and SAR inverse transforms with
identical plan signatures across streams and eager/captured calls, changing
borrowed taps while both graphs remain live. Host-only requirements tests cover
real-half/complex spectral and conditioning sizing, and the ELF dependency check confirms the processing
and SAR libraries do not directly require `libcuda.so.1`.

A second CI run passes lint, build, all 104 processing cases, all 180 quick cases and all four
pipeline fixture/mode cases on the x86/H100 profile with CPHD enabled. Required
auto, formatting, documentation and ownership checks also pass locally. These
results qualify the integrated code separately from the original spectral and conditioning measurements
below; the original timing samples have not been relabeled as post-integration
benchmarks.

## Measured resource and performance evidence

The optional `curf_fmcw_resources` and `curf_fmcw_native_resources`
[diagnostics](../../../tests/processing/benchmarks/README.md#spectral-and-conditioning-resources)
record first/warm completion, untimed allocation requests and graph completion.
Measurements below use this local profile with no concurrent test execution.
Each native run takes nine warm samples; three baseline/candidate process pairs
alternate order. The table gives the median of those three warm medians in us.

For the baseline, only `fmcw_fft.cu` and `privatekernels.cuh` from before spectral and conditioning
were compiled with the current target's compiler/options and linked into a
separate temporary native DSP library; the candidate uses the spectral and conditioning output math.
Other objects/dependencies are identical. The baseline library is selected by
`LD_PRELOAD` for the same benchmark executable. Both versions pass its independent
DC oracle and the earlier long-double native DFT fixture.

| Native c64 operation | Shape (chirps x samples) | Before (us) | Shared output (us) |
| --- | --- | ---: | ---: |
| Range, ortho | 64x1024 | 22.128 | 21.248 |
| Range, ortho | 128x2048 | 64.384 | 64.448 |
| Doppler, ortho + centered | 64x1024 | 27.312 | 24.192 |
| Doppler, ortho + centered | 128x2048 | 84.336 | 81.008 |

The small large-range difference is within observed run variation (candidate
62.928–65.121 us, baseline 63.841–65.232 us). Doppler combines the former two
output passes and improves in these samples. No regression threshold is inferred.
Native range fixed storage is 524,292 / 2,097,156 bytes for these shapes;
Doppler uses 1,048,580 / 4,194,308 bytes. Workspace is zero for the selected
plans; warmed execution requests no new allocation.
Planning and preparation remain reported separately by the executable.

For the functional float 64x1024 profile, median warm completion is 17.792 us
for supplied range, 21.056 us for Doppler-only and 16.032 us for real-half range.
Per-call scratch is respectively 1,048,576 / 1,048,576 / 524,800 requested bytes,
one allocation each, excluding caller input/output and retained resources.
Changing taps to half amplitude is observed without re-preparation. The generated
Hann signature has an initial preparation cost and then 17.072 us warm completion;
its cached coefficients remain separate from per-call scratch. In that process,
the first supplied-range call takes 13.755 ms, the first generated-Hann call
1.643 ms and the first Doppler call 0.181 ms. The first larger-shape and double
signatures are reported independently in the CSV. These include lazy preparation
and initialization; they are not warm throughput. No unused second
FFT stage is executed by the independent range-only/Doppler-only calls.

MatX temporary allocation costs are visible for newly implemented conditioning.
With the host's default pool threshold zero, float 64x1024 mean/notch/power warm
completion is 1.704 / 1.761 / 1.747 ms. In a separate process explicitly retaining
the default pool, the same operations measure 34.896 / 91.824 / 77.201 us;
graph completion is 26.320 / 83.521 / 70.944 us. This controlled difference
identifies eager pool-release overhead rather than a second FFT or hidden host
readback. The SDK leaves application pool policy alone. Notch's serial shared-axis
admission and MatX reductions still contribute to device execution cost.

For that profile mean/notch/power request 1,064,969 / 276 / 524,293 peak bytes in
4 / 4 / 3 allocations. For 128x2048 float they request 4,227,081 / 532 / 2,097,157
bytes; double 64x1024 requests 1,064,969 / 532 / 1,048,585 bytes. These are requested
scratch figures, not total GPU residency. CSV artifacts also retain first-call,
changed-shape and double-precision results. They do not establish throughput for
all shapes or GPUs. The evidence favors retaining the native resource/layout
adapters while sharing equivalent FFT/window mathematics; replacing those
adapters wholesale has no demonstrated benefit in this milestone.

## Review regressions and preparation costs

The native FMCW adapter now consumes the shared normalizer's device status in its
existing four-byte mean slot. Invalid denominator or output-range status marks the
native window NaN before packing; native success still means enqueue success,
and the resulting spectrum stays nonfinite. The public checked normalizer retains
its status-plus-zero-placeholder contract. Independent native tests cover zero-sum,
Inf and NaN taps on range/Doppler paths with strides 1, 2 and -2. No host status
readback or additional caller storage is introduced.

The notch fixture includes the noncyclic double axis `[0, 8e307]`, zero center/stop
and transition width `1.6e308`. Computing the bounded transition ratio before
multiplying by pi produces the expected half gain with success status. Layout
contracts now name the exact [separated-stride rule](../../reference/core/tensors.md#checked-separated-stride-rule),
including its conservative rejection of injective `[3,2]`/`[2,3]` views and host-only
query preflight. Historical flat combined-configuration decisions are explicitly
superseded by the independent-stage declarations.

The installed C++20/CUDA-host composition retains a known moving component after
mean removal. Reference cancellation, gains and conjugation place its centered
Doppler peak at row 1 and natural range bin 6, with complex value `16-8i`, peak
power 320 and total power 320, for both precisions. This replaces the earlier
all-zero composition assertion. Independent primitive fixtures remain the
exhaustive numerical evidence.

### Native normalized preparation

The original native timing comparison above used `supplied_as_given`; it did not
measure normalization or its scratch. The extended native diagnostic now measures
all three window modes, checking prepared coefficients against an independent
analytic oracle and the resulting FFT against its DC oracle. Planning and input
copies complete outside preparation timing; nine fresh-owner warm preparations
reuse caller buffers, followed by a separate untimed allocation trace.

A controlled comparison links the same executable/dependencies against native
`fmcw_fft.cu`/`privatekernels.cuh` from the reviewed sources predating these spectral and conditioning stages or the fixed shared
path. The following GB10 samples use shape 64x1024; values are warm median us:

| Preparation | Target native | Shared, default pool | Shared, retained default pool |
| --- | ---: | ---: | ---: |
| Range supplied normalized | 12.768 | 1672.261 | 36.624 |
| Range generated Hamming normalized | 28.432 | 1681.493 | 51.536 |
| Doppler supplied normalized | 11.712 | 1645.140 | 31.056 |
| Doppler generated Hamming normalized | 27.264 | 1671.796 | 43.041 |

Both normalized shared modes request four scratch allocations with a 13-byte
host-observed requested peak; target native and as-given preparation request zero.
The existing four-byte caller mean/status slot and cached window coefficients are
excluded from those temporary figures. Initial shared preparation samples were
42.318 ms for supplied normalization and 22.553 ms for generated Hamming; these
include operation-first initialization and are not cold-boot/JIT guarantees.
The CSV also retains 128x2048 and per-operation first-call/min/max results.

This is a real preparation-latency regression, mostly explained by stream
synchronization releasing the default MatX allocation pool in this profile.
`--retain-default-pool` is a benchmark-process diagnostic; it restores the prior
threshold at successful exit. The SDK does not change application-wide pool
policy. Additional reduction/status/kernel work remains visible with retention.
Native prepare is one-shot per planned owner; these numbers must not be presented
as warmed FFT execution costs or hidden behind the as-given comparison.

### Elementwise power

With no selected sum axes, power now uses direct strided access and MatX's scalar
squared-magnitude operation, with zero temporary allocation requests. GB10 warm
completion samples are 7.888 us for float 64x1024, 11.568 us for float 128x2048,
and 8.064 us for double 64x1024; graph completion is 6.624 / 10.320 / 6.992 us.
Explicit sum reductions retain their MatX packing/reduction path. The earlier
integrated-power timings above are not elementwise baselines.

## FMCW reference generation and axes

`curf.fmcw_generation` checks float/double analytic phase, host/device agreement,
strided/offset output, singleton and odd/even lengths, both slope signs, signed
Nyquist, full/half interpretation, velocity ordering, requirements, invalid scalar
controls, representability failure and capture rejection. An independent real-IF
fixture composes range FFT, explicit slope-dependent conjugation and Doppler FFT
for approaching/receding targets and nonzero receive-channel phase. It checks
physical labels, complex phase and the unrepaired half-spectrum amplitude.

Strict C11 calls are exercised by `curf.spectral_c`. Current local environment:
GB10/aarch64, GCC 13, CUDA 13.0.88, MatX 1.1.0 and CCCL 3.3.4.
