<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Processing integration history

## SAR and CPHD import closeout

This section reconciles the bounded SAR and CPHD import against the main branch
and the compression candidate of that time. The sections below preserve historical
checkpoints. Earlier consolidation and ARM qualification runs used their own
source revisions and profiles.

### Qualification and migration

- Main's CI pipeline
  passed the x86 simulator-enabled build, lint, quick and processing jobs.
  The separate standalone job
  tested identical SDK sources on x86_64/H100 NVL, driver
  595.91.07, CUDA 13, GCC 13, with simulator and native tests off and processing
  tests, CPHD and image formation on. It passed all 93 selected tests, including
  installed and relocated SDK and CPHD verification. The standalone install
  contains no simulator runtime or runner. Both jobs used the same cuRF
  development image.
- On ARM GB10/SM 121, Release, driver 580.173.02, CUDA 13.0.88 and GCC 13.3,
  fresh builds of the same sources passed the installed and relocated SDK and CPHD
  verifiers in both simulator profiles. The verifiers exercise ordinary
  C11/C++20/CUDA host consumers, optional MatX discovery and refusal, and
  the installed CPHD example. The local fixture supplies the existing
  fmt/spdlog/yaml-cpp runtime libraries inside the isolated installations.
  The first standalone verifier run failed to link optional native consumers
  without those dependencies. The same verifier passed with them provisioned.
  The installed radar-effects model and custom-CFAR stage both built and
  executed in the simulator-enabled profile.
- Independent ARM CPHD qualification of the same sources used SARkit 1.12.0 and the
  hash-verified TinyXML2 11.0.0 sources. All 14 interoperability compatibility
  cases and all 12 authoring profiles passed, including both read/write
  directions, XML schema validation and payload checks. CTest registered
  these as two optional interoperability suites plus their shared fixture.
- The candidate x86 pipeline
  passed the simulator-enabled build, lint, quick and
  processing jobs. The same revision passed the standard simulator-enabled
  merge-request pipeline.
  The standalone job
  passed all 93 selected tests on the pinned H100 NVL image and the same SDK
  sources. The CI branch differs from the candidate only in its temporary job.
- The ARM candidate accounted for all 95 selected processing entries, including
  the optional SARkit checks. Ninety-four passed in the first run and the sole
  installed verifier, which picked up an intermediate test fixture, passed on
  the clean rerun. All 12 selected CUDA sanitizer entries and the image
  formation fixture passed. A test-only follow-up checks compact
  graph replay with changed input, strided taps and all three normalization modes
  against the long-double DFT. It passed with memcheck, racecheck, initcheck
  and synccheck in its compression-only test mode.
- Doxygen 1.9.8 generates the API reference with warnings treated as errors.
  The processing documentation audit checked 42 pages without errors.
  Clang-format 18.1.3 and Ruff passed. The production clang-tidy 18.1.3 target
  completed successfully on the baseline simulator-enabled profile with CPHD
  and receiver hardware enabled. It reported non-fatal diagnostics, including
  narrowing and missing `[[nodiscard]]` suggestions. The candidate CI's
  dedicated `auto` rules passed.
- Keep MatX 1.1.0, CCCL 3.3.4, 64-bit MatX indices and
  `MATX_DISABLE_CUB_CACHE`. Rebuild consumers and external plug-ins from the
  matching installed SDK. Doxygen comment corrections change the generated
  checked C contract digest because it hashes the public C headers as text.
  Public declarations and ABI layouts retain their existing definitions.

### Native comparisons and independent oracles

The ARM native comparison harness used the preserved pre-consolidation SDK
with MatX 1.1.0 and 64-bit indices, and the simulator-enabled installation of
the reconciled sources. The archive has an `unknown`
embedded revision and is distinct from the older MatX 1.0.0/32-bit installation
described below. Both runs in each pair saw the same rewritten output paths,
settings and inputs.

| Scenario | Result |
| --- | --- |
| Pulse Doppler, FMCW, frequency-domain SAR, time-domain SAR | Identical file inventories and SHA-256 hashes |
| Receiver hardware | Identical payloads and other files. Detection metadata differed only in Chebyshev Doppler and Taylor range taper gain/ENBW |
| FMCW land clutter | Identical payloads and other files. Detection metadata differed only in Hamming range taper gain/ENBW |

The first land clutter run failed on both installations because the harness
rewrote YAML `off` as boolean `false`. The corrected harness preserves the
string. For receiver hardware and land clutter, independent SciPy calculations
of coherent gain and equivalent noise bandwidth agreed with both installations
within `1.2e-15` absolute. The differences are consistent with the already
qualified window consolidation. The harness preserves the raw byte differences.

The original ARM `simulator.mapping.beam` fixture reproduced
`1.4158768304852284e-19` versus zero in the polarized Gaussian quaternion
on a fresh build of an earlier revision. On the reconciled sources it passed the unmodified exact pipeline
comparison and the independent steering check. The maximum relative deviation
from the two-way Gaussian prediction was `8.91e-8` against the existing 1% gate.

### MatX SAR workflow reconciliation

- [MatX #1298](https://github.com/NVIDIA/MatX/pull/1298) introduced bounded fallback
  reads and conditional accumulation in a backprojection pulse loop.
  The equivalent cuRF GB10 prototype reduced median warmed device time for
  the dense vectorized LUT case from about 0.243 ms to 0.227 ms. The same prototype
  increased time for the mostly out-of-swath case from about 0.174 ms to 0.204 ms.
  Keep the existing guard for these profiles. A future change needs a reliable
  way to select the fast path across swath occupancy and hardware.
- [MatX #1299](https://github.com/NVIDIA/MatX/pull/1299) moves the output shift and
  scale into FFT input weights. For compact rank-two views and power-of-two FFT
  lengths greater than one, cuRF folds the exact alternating sign and the
  selected normalization into packing, then writes the inverse FFT directly to
  the caller's output. General layouts and other lengths use the existing
  packed transform and output scatter. The odd-length prototype showed no
  consistent benefit across cases. Keep per-call zero padding and the current
  stream-ordered workspace because persistent padding needs separate storage
  and lifecycle qualification. Taylor windows use the existing shared generator.
  Simulator two-leg arithmetic and the combined centering/precision conversion
  retain their existing paths.

On GB10, three paired runs of the existing resource benchmark measured the
median warmed CUDA event interval for compact 2048 × 4096 compression at
1.743 ms → 1.223 ms for FP32 and 4.391 ms → 3.222 ms for FP64. The tested
strided controls and the large odd-length control were within 1.6% of baseline.
A separate FP32 resource probe at that size measured 67,108,864 bytes of peak
scratch in each build. Nsight Systems showed one fewer application kernel launch
per compression call. These measurements describe the tested GB10 configuration.

### MatX-native packing revision

In this revision, MatX's shift, slices,
concatenation, broadcast and arithmetic expressions execute the fused packing
in one assignment. They replace the custom compact packing kernel from the
previous candidate. One borrowed view supplies the input; a caller-supplied
window remains a borrowed strided view. The FFT inputs preserve the same
spectral layout, normalization and capture behavior.

The existing independent DFT and SAR profile tests and both capture tests
passed on GB10. Three paired benchmark trials gave the following median warmed
CUDA event intervals for compact 2048 × 4096 compression. The older candidate
column uses the hand-written packing kernel in a separate binary.

| Precision | Original path | Custom packing | MatX packing |
| --- | ---: | ---: | ---: |
| FP32 | 1.743 ms | 1.243 ms | 1.249 ms |
| FP64 | 4.391 ms | 3.236 ms | 3.218 ms |

For compact 3 × 8, MatX packing measured 11.74 µs FP32 and 13.15 µs FP64,
against 9.46 µs and 11.70 µs for custom packing and 13.74 µs and 14.29 µs
for the original route. Raw package and graph behavior still apply to every
admitted precision and layout; the performance measurements apply to these
fixtures.

The public `matx::ifft` route was evaluated separately using the pinned
MatX 1.1.0 [FFT resource probe](../../tests/processing/dependency_probe/fft_resources.cu).
Eager execution, warmed changed-input replay and serialized reuse passed.
The probe also recorded a fresh 4 MiB scratch allocation when growing the
cache while a graph remained live, even though CUDA reused the original
virtual address. A second CUDA context on the same device reused the first
context's scratch key. The probe did not replay after invalidation or execute
a cached plan in the second context. The production adapter therefore still
owns context identity, cuFFT error reporting and graph workspace lifetime.
This is the remaining exception to direct MatX execution for this operation.

The x86 qualification pipeline
uses the same library source, with a temporary CI-only
job for the simulator-disabled profile.

### Acceptance disposition

| Closeout item | Disposition |
| --- | --- |
| Source, install, relocation and ordinary/optional consumers | Completed for the recorded x86 and ARM profiles. |
| Current CI evidence | Completed for the applicable quick, processing, build and lint jobs. A full platform CI campaign is separate work. |
| Native regressions, independent comparisons and external plug-ins | Completed for the recorded selections. Broader ARM qualification is separate work. |
| Formatting, lint, API documentation and migration | Completed with the tool versions, lint status and rebuild guidance above. |
| Original acceptance bounds | Completed for callable SAR and bounded native CPHD. Unsupported profiles and separately owned delivery work are listed below. |

### Bounds

The closeout covers the deployed callable profiles and native bounded CPHD 1.1.0.
The earlier complete ARM run of 985 passes and 11 optional ship-asset skips
qualifies its own earlier revision. Shared CI, broader ARM platform work
and the source release are separate work. Full P0,
SICD/HDF5, Holoscan operator migration, general bistatic APIs, all-platform
certification and the approximately 52 GB stress case are outside this delivery.

## Completed checks

- Full SDK build with simulator disabled, focused processing tests, CPHD and
  image formation enabled; installation succeeded.
- Full SDK build with simulator and existing native tests enabled succeeded.
- Initial focused functional selection: 61/61 passed, including independent
  numerical oracles and the 25 backprojection profiles available at that checkpoint.
  It also covered conditioning, compression, PGA/phase application,
  capture/retirement and bounded CPHD.
- Compute-sanitizer: all 97 instrumentation checks passed (99 CTest executions
  including fixtures), covering memcheck, racecheck, initcheck and synccheck.
- Independent CPHD compatibility: all 14 Python checks passed with SARkit 1.12.0.
- Installed C11/C++ processing consumers with MatX and CCCL discovery disabled:
  3/3 passed against the callable-only installation.
- Export inspection: exactly 72 processing C ABI symbols, no C++ symbol leakage.
- Repository C/C++ formatting and Python Ruff lint/format checks passed.
- The CI configuration linter accepted the updated configuration without warnings.

## Historical SAR integration checks

The expanded 87-test local selection initially exposed three integration-path
failures. The installed aggregate CUDA include, standalone example include and
independent CPHD tool import were corrected. CPHD installed/interoperability
reruns passed. Native host regressions subsequently passed 264/264.
Native quick/physics regression and the six deterministic baseline comparisons
were outside that local run.

### Installed-header CI correction

A CI pipeline passed image build, lint, SDK build and native quick
checks, but failed the processing job: 84/85 tests passed. The sole failure was
`curf.installed_sdk`, whose pure-processing header project scanned legacy
native headers without their CUDA/MatX dependencies. It also retained the old
C++ grid/epoch wrapper names in isolated include closures.

The header project now checks the narrow C contract, its matching C++ wrappers
(including the renamed wrappers), and their detail headers. All 61 new non-MatX
headers are still covered; optional MatX and legacy native consumers are checked
separately. The negative component test requests optional formats that are absent
from the installed configuration. Package discovery classifies actual exported components
and reports a required missing component without an unrelated MatX lookup.

Local reproduction used the archived SDK binaries with the corrected package
configuration in a temporary installation fixture; no scientific kernels were
rebuilt or changed. The complete installed verifier passed relocation, C11/C++20/
CUDA/MatX consumers, exports, header isolation and negative contract checks.
All 98 isolated header translation units compiled (65 headers, including all 61
new non-MatX headers). A further 22/22 installed processing consumers passed with
both MatX and CCCL discovery disabled. Native installed consumers passed 2/2 with
their required dependencies. Ruff lint/format and diff whitespace checks passed.
These targeted results do not replace a fresh complete SDK build or a passing
CI pipeline for the correction.

The pre-integration comparison SDK is the preserved Stage 1 installation built
with MatX 1.0.0/32-bit indices. Scientific changes are outside this integration;
any baseline discrepancy must be investigated and reported.

## CI coverage

Every quick CI pipeline explicitly enables focused processing tests, CPHD and
image formation. The `processing` GPU job runs the non-sanitizer processing
selection with `--no-tests=error`: independent numerical tests, source C11/C++20/
CUDA consumers, lifecycle/capture contracts, CPHD and installed/relocated SDK
consumers. The full GPU tier additionally runs sanitizer checks. Changes to
`container/` build a commit-specific dependency image before lint/build, including
MatX 1.1.0/64-bit indices and static tinyxml2 11.0.0.

Independent SARkit interoperability requires the optional Python environment and
is not enabled in CI. The maximum-FFT stress profile is explicitly disabled.
The x86 pipeline built its new dependency image and SDK and passed native quick
checks; the installed-header failure above prevented a fully green DSP result.
That run predates the installed-header correction.

## Gaps and bounds

Native external model/stage plug-in rebuild/run checks, final simulator-disabled
installed checks, API documentation generation and production clang-tidy were outside this historical selection.
No ship assets are required; generated-mesh coverage is retained. Long ocean
scientific tests and previously reported prerequisite failures are not resolved
or reclassified by these DSP results. Full P0, SICD/HDF5, wider archives/platforms,
Holoscan adapters and the approximately 52 GB stress run are outside this slice.

## TinyXML2 character-reference remediation

CVE-2024-50614 and CVE-2024-50615 identify character-reference assertions in
TinyXML2 10.0.0. CPHD input reaches this parser through `File::File` in
`src/io/cphd/reader.cpp`, including the channel identifiers retained by the
public metadata API.

The dependency is now pinned to TinyXML2 11.0.0 in CMake, the image source lock,
and the dependency provenance manifest. Archive and source-file SHA-256 values
were recomputed from the upstream release; its license text is unchanged.
TinyXML2 remains a private, statically linked dependency, so the CPHD library
must be rebuilt to pick up the fix. Merely updating an installed XML parser
package does not replace the embedded code.

Upstream evidence:

- [Character-reference fix 494735d](https://github.com/leethomason/tinyxml2/commit/494735de30c946bc7d684c65ff8ece05beeb232d),
  contained in release 11.0.0.
- [Upstream releases](https://github.com/leethomason/tinyxml2/releases/tag/11.0.0).
- [Issue 996](https://github.com/leethomason/tinyxml2/issues/996) and
  [issue 997](https://github.com/leethomason/tinyxml2/issues/997).

Local comparison on aarch64 with GCC 13 reproduced assertion termination in
10.0.0 Debug mode for hexadecimal and decimal references with oversized values
or long zero prefixes. Release 10.0.0 did not terminate for these cases, but
oversized references were dropped from the parsed text. Version 11.0.0 passed
the same five cases in Debug and Release: valid zero-prefixed references decoded
to `A`, and the three out-of-range references retained the upstream literal
fallback. Both upstream `xmltest` configurations passed.

The production image recipe uses Release mode and does not enable
`TINYXML2_DEBUG`. The Debug reproductions therefore do not establish an
assertion-abort exploit in the shipped Release library. The CPHD regression
fixtures check these inputs through the public reader, including both valid
reference decoding and the fixed out-of-range fallback. They do not claim full
XML conformance or cover every malformed XML input.

Focused cuRF validation passed 6/6 CTests with the Release parser and again
6/6 with the assertion-enabled Debug parser: fixtures, public C and C++ CPHD
readers, native format profiles, structured metadata, and host writing. Repository `curf-auto-check`, C/C++ formatting, and Python Ruff lint
and formatting checks also passed. These are aarch64 checks; CI qualifies the dependency image on x86_64.

After updating, rebuild the dependency image and CPHD library so the fixed parser
is embedded.
