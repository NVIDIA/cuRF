# DSP integration validation

This record describes destination qualification on DGX Spark (aarch64, CUDA 13,
GCC 13, SM 121), using MatX 1.1.0, CCCL 3.3.4 and 64-bit indices. Earlier source
qualification is inherited evidence only. No Holoscan source checkout is needed
to build or run the destination tests.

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

The [reproduction instructions](../../tools/sicd/README.md) record fixture
provenance and checksums. Tests compare all native complex pixels in bounded
windows and verify selected metadata, nonzero crops, malformed input statuses,
strides, overlap and incomplete finalize recovery. The CUDA consumer qualifies
ordered reads, synchronous writes, narrowing refusal, close completion and
capture refusal. The MatX consumer binds a tensor directly through the same
public API. CUDA memcheck, racecheck, initcheck and synccheck reported zero errors. Additional container probes cover sparse 9,000- and 10,000-column
single-block inputs, including the zero block-size sentinel.

Local qualification uses NVIDIA GB10, aarch64, CUDA 13.0.88 and GCC 13.3.
Relocated processing-only, CPHD-only, SICD-only and combined package probes
check discovery, header presence and matching contract fingerprints. The
SICD-only install was also used for native C11, C++20, CUDA and MatX consumers.
This is source-profile evidence for the listed configurations.


## SAR graph replay qualification

The capture suites exercise the [SAR replay profile](sar.md#sar-replay-support)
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
See the [coordinate contract](coordinates.md).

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

Use the [standalone Release build](sar.md#build-and-package-targets) on GB10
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
3.3.4. The [SAR guide](sar.md#fixed-grid-accumulation) records the supported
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

Use the [standalone build](sar.md#build-and-package-targets). Run from the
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

Tested on top of the merged SAR formation work. The standalone Release build used
GB10 (aarch64, SM 121), driver 580.173.02, CUDA 13.0.88, GCC 13.3.0,
MatX 1.1.0 with 64-bit indices, and CCCL 3.3.4. The resulting recommendation
is the [checked eager path](sar.md#recommended-eager-tensor-to-image-path).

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

The TaylorFast follow-up
reran these aperture checks on GB10 using complex64 samples and float64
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
the [host Taylor admission bound](backprojection.md#checked-txrx-admission).

Use the [standalone CMake configuration](sar.md#build-and-package-targets) and run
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
`CURF_BUILD_PROCESSING_TESTS` and `CURF_BUILD_EXPERIMENTAL_BACKPROJECTION`.
The [backprojection guide](backprojection.md#independent-midpoint-limits) lists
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
