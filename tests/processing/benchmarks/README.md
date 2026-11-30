<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuRF diagnostic benchmarks

Enable `CURF_BUILD_BENCHMARKS=ON` in the configured standalone build. Benchmarks have no timing pass/fail thresholds and do not
run in the ordinary test suite. `curf_sar_benchmark` measures formation/compression profiles.

## ECEF/ENU transforms

Run from the repository root:

```bash
cmake --build build --parallel 2 --target curf_transform_benchmark
mkdir -p build/benchmark-results
build/curf_transform_benchmark component build/benchmark-results/component.csv
# Rebuild the numerical implementation under comparison, without changing the public contract.
build/curf_transform_benchmark point build/benchmark-results/point.csv
python3 tests/processing/benchmarks/compare_transforms.py \
  build/benchmark-results/component.csv build/benchmark-results/point.csv
```

CSV files are local run artifacts: keep them under the ignored build directory, not in commits.
Commit benchmark code and concise documentation of hardware, method, results and limitations.

The sweep verifies and times 360 cases: 1, 512, 65,536 and 1,048,576 points; all four float32/64
input/output pairs; compact, padded, planar, image-grid and rank-eight layouts; positions/vectors;
both directions; plus sparse and dense invalid-input cases at 65,536 points. Rank-eight cases
use six nontrivial binary axes when the point count permits. Buffer allocation and transfers are
outside timing. The largest case needs under 100 MiB of explicit GPU payload storage.

Each case checks status and sampled output values before timing. Independent scientific accuracy,
edge cases, replay resource safety and sanitizers remain the separate coordinate test suite.

- `first_enqueue_us` and `first_complete_us`: first call for that case in the running process,
  including any lazy signature initialization; not a fresh-process cold-load or PTX-JIT claim.
- `eager_enqueue_us`: median host time per complete public C++ call, including compatibility,
  descriptor, transform and context validation plus both kernel submissions.
- `eager_complete_us`: median wall time per call through stream completion, including host/GPU gaps.
- `graph_us`: CUDA-event elapsed time for replaying sixteen captured calls, divided by sixteen,
  median of five warmed trials. Includes status clearing and transformation, amortizes graph launch
  overhead, and excludes host API validation at replay. Controls and addresses are fixed.
- `logical_GBps`: minimum input-plus-output bytes divided by `graph_us`, not measured DRAM traffic.
  Repeated buffers may hit cache. CSV driver/runtime fields are CUDA API version integers.

Use alternating baseline/candidate runs on the same idle GPU and report variability rather than
selecting one favorable sample. Graph and eager timings answer different questions; first-call
outliers are retained but must not be described as steady-state throughput.

For the Cartesian completion, an optional third argument selects legacy (the default), ecef_enu,
enu_ned or enu_scene. Each runs the same 360-case precision/layout/size sweep, with reverse cases
using the inverse relationship. The CSV comment records the frame pair. Compare legacy with the
locally retained point baseline for regression, then legacy versus ecef_enu for generic-interface overhead.
The enu_ned and enu_scene sweeps characterize different local origins/orientations. Each case checks
values and status before timing; host reference checks are not independent numerical qualification.

## Compression resources: unmodified MatX versus cuRF

Build `curf_compression_resources` with the same benchmark option. It uses the unchanged pinned
MatX dependency, not the experimental workspace patch. From the repository root:

```bash
cmake --build build --parallel 2 --target curf_compression_resources
mkdir -p build/benchmark-results
build/curf_compression_resources > build/benchmark-results/compression.csv \
  2> build/benchmark-results/compression-allocations.log
build/curf_compression_resources matx-retained-pool \
  > build/benchmark-results/compression-retained.csv \
  2> build/benchmark-results/compression-retained-allocations.log
```

The default `both` mode alternates route order. `matx` and `curf` isolate a route for profiling.
`matx-retained-pool` uses unmodified MatX with CUDA's standard default-pool release threshold raised
for this diagnostic process only. It does not replace the FFT cache, preallocate a public workspace
or change cuRF. Retaining memory trades footprint for reduced pool regrowth; the library must
not silently change this application-wide setting on the strength of this benchmark.

Both paths pack spectral halves, insert padding, execute an unnormalized inverse FFT and apply the
same once-rounded backward scale and output shift. The MatX candidate deliberately uses ordinary
public FFT expressions and per-call MatX stream-ordered packing storage. Inputs contain two spectral
impulses; sampled outputs are checked against a long-double analytical DFT. Independent full
compression qualification remains in `test_sar.cpp`, not this timing fixture.

Cases cover float/double, compact/padded-row inputs, 3x8, 3x10007, 512x4096 padded to 4097, and
2048x4096, and the Kourou selection dimensions 512x23999 padded to 32769. Real-size double cases can exceed 1 GiB of explicit payload/scratch.
Caller payload alone is not a safe footprint estimate; pool retention and driver/backend
allocations add storage. The resource-closeout harness reports observed allocation high-water. Eight calls per route/case report the first call separately and the median
of seven warmed calls. First means first for that case in the running process, not a fresh-process
cold/JIT measurement. The second order sweep can reuse cuRF plans; compare warmed observations.
CUDA event intervals include host submission gaps and allocator stalls; they are not isolated
kernel durations. MatX allocation counters exclude cuRF's private pool and cuFFT allocations.

Use Nsight Systems to distinguish allocation behavior from execution:

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true \
  -o build/benchmark-results/matx build/curf_compression_resources matx
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum \
  build/benchmark-results/matx.nsys-rep
```

Repeat with `curf` and `matx-retained-pool`. Profiling changes timing; use unprofiled runs for
comparisons. The [previous resource measurements](#previous-resource-measurements)
record the results and capture boundaries.

For the example's named stages, export the report and summarize actual kernel durations:

```bash
nsys export --type sqlite --force-overwrite=true \
  -o build/benchmark-results/image-formation.sqlite \
  build/benchmark-results/image-formation.nsys-rep
python3 tests/processing/benchmarks/workflow_profile.py \
  build/benchmark-results/image-formation.sqlite \
  > build/benchmark-results/image-formation-stages.csv
```

The summarizer expects one GPU process and all named stages. It attributes kernels to their launch
API's host range, checks for missing launch correlations and reports allocation requests separately.
Copies and unlabelled teardown are excluded from kernel sums. These sums can exceed host submission
time because queued GPU execution continues after the range ends; they are not end-to-end times.
The SQLite schema is the Nsight Systems 2025.3 export, not a cuRF SDK interface.

## Midpoint backprojection comparison

`curf_midpoint_suite` compares the eight cuRF midpoint presets and the
third-order TaylorFast options with the corresponding upstream MatX v1.1.0
operator configurations. Experimental builds also time
`block_taylor_expanded_fused` and
`block_taylor_expanded_fused_phase_lut_vectorized`. Standard builds record
their refusals. Pass `--focused` to run the representative midpoint subset.
With `--size-sweep --focused`, the suite includes both checked Tx/Rx backends
and both simulator methods on the small and medium images. CSV rows use
descriptive backend IDs. Build
with `CURF_BUILD_BENCHMARKS=ON`. See the
[backprojection results](#median-timing-by-scenario-and-image-size).

```bash
cmake --build build --parallel 2 --target curf_midpoint_suite
mkdir -p build/benchmark-results
build/curf_midpoint_suite --trials 21 > build/benchmark-results/midpoint-gb10.csv
```

The CSV separates first completed call, warm host submission and completion,
and the warm CUDA-event interval. First calls run in fixed route order within
one process. The first route can bear common CUDA initialization and first-touch
costs, so compare warmed rows for route selection. The ECEF oracle staggers interior samples so float coordinate narrowing
between regularly spaced sample positions is visible.

All fixtures use synthetic nonzero complex64 compressed profiles, float64
geometry, a 9.6 GHz carrier and 0.25 m pixel and bin spacing. The CSV includes checked
formation on cropped/even profiles and selecting the applicable uniform height.

| Fixture | Pixels | Pulses × bins | Geometry and inputs |
| --- | --- | --- | --- |
| Far local | 512 × 512 | 1024 × 1025 | Local zero-height plane, nominal 11.2 km stand-off. |
| Near local | 65 × 65 | 128 × 257 | Local zero-height plane, nominal 100 m stand-off. |
| Far ECEF | 257 × 257 | 512 × 513 | Plane translated to ECEF, nonzero fixed processing-frame height. |
| Cropped even | 129 × 129 | 128 × 256 | Explicit cropped origin, nominal 5 km stand-off. |
| Weighted strided | 257 × 257 | 256 × 513 | Nonuniform pulse weights, padded rows and a bin stride of two. |

Each case checks 81 sampled pixels against an independent long-double distance,
interpolation and carrier sum. The reported error is the maximum complex error
on those pixels divided by the sum of their contributing pulse magnitudes, with
a denominator floor of one. Full-image complex NRMSE uses upstream MatX Double
for midpoint, checked direct FP64 for separate-leg profiles, and native exact
for simulator frequency history.

The benchmark reports the median, minimum and maximum warmed CUDA-event
intervals and median wall time through completion. The scenario sweep defaults
to seven trials. Use `--trials ODD_COUNT` to set a larger sample. Route order
alternates forward and backward. Timings include checked cuRF setup and
scratch. Upstream measures the public MatX operator with caller-prepared voxel
coordinates and reference ranges. The timed upstream weighted case packs and
weights the profiles on each call. The upstream cropped case shifts the prepared
reference ranges by the difference between the supplied origin and MatX's native
origin, then applies a common carrier phase correction in the timed call.
Input allocation, compression, and graph replay are outside these timings.

### Image-size sweep with explicit Tx/Rx

`--size-sweep` times the midpoint presets and options, two checked Tx/Rx backends,
and both native simulator formation methods at 256×256, 1024×1024 and
8192×8192. See the [median timings by image size](#median-timing-by-scenario-and-image-size).

```bash
build/curf_midpoint_suite --size-sweep --trials 11 > build/benchmark-results/backprojection-size-gb10.csv
```

The sweep holds the nominal 128 m square scene, 11.2 km stand-off, 32 pulses,
9.6 GHz carrier and 0.25 m profile-bin spacing fixed. Pixel spacing is 0.5 m,
0.125 m and 0.015625 m. Explicit Tx/Rx runs use sensors separated by 500 m,
with their midpoint used for the effective-centre runs.

The callable routes use complex64 profiles and float64 geometry. The profiles
are prepared outside timing from nine synthetic RF samples per pulse. Their
1025 bins include one extra periodic endpoint to align the physical zero-delay
sample with MatX's odd-length centre. The native stage chains read the same RF
samples directly. Native anchored formation times spectrum preparation, the
1024-point inverse FFT in batches of 16, profile centering, and image formation.
Native exact formation evaluates all nine frequencies at every pixel. Both
native timings include clearing their image accumulators. Stage admission,
FFT planning, pipeline scheduling, and output publication are outside timing.

The size sweep defaults to three warmed trials per row and accepts the same
`--trials` override. Error measurements run outside the timed intervals.

- **Full-image NRMSE** is the complex L2 norm of the image difference divided
  by the L2 norm of its reference image. The references are upstream MatX
  Double for midpoint profiles, checked direct FP64 for Tx/Rx profiles, and
  native exact formation for the simulator. The reference rows are zero by
  definition. See the [archived full-image error table](#full-image-complex-nrmse).
- **Sampled maximum error** uses an independent long-double oracle at 81
  pixels. The native oracle sums the input RF samples directly, so the native
  anchored error includes interpolation error. The callable oracle uses the
  same compressed profiles as the callable backends.

The largest case uses several GiB of managed storage for pixel coordinates,
images, simulator state and library scratch.

## SAR resource closeout comparisons

`curf_sar_resources` compares finite formation, reset plus retained addition, and phase-only
PGA through the public APIs. Formation uses nonzero 512x1025 profiles on a 256x256 local grid;
the fast and scalar routes select MatX TaylorFast and Float respectively. PGA uses a 128x512 defocused
point-row fixture with a shared analytical phase error and requires an accepted correction.
The compact float compression case uses the real-selection 512x23999-to-32769 dimensions and
checks an analytical two-impulse DFT. These are diagnostic smoke checks; independent numerical tests remain the accuracy gate.

```bash
cmake --build build --parallel 2 --target curf_sar_resources
mkdir -p build/benchmark-results
build/curf_sar_resources retained > build/benchmark-results/retained.csv
build/curf_sar_resources pga > build/benchmark-results/pga.csv
```

For backprojection, pass a workload name to `curf_sar_resources`.

| Workload | Boundary |
| --- | --- |
| `formation`, `scalar` | Fresh midpoint image with TaylorFast or Float. |
| `direct-fp64`, `direct-fp64-lut` | Matched fresh midpoint images, differing only in phase-table use. |
| `formation-shifted` | Fresh midpoint image using a shifted origin. |
| `retained`, `retained-scalar` | Owner creation followed by reset/add updates. |
| `retained-shifted` | Reset/add using the same shifted origin as fresh formation. |
| `retained-subtract`, `retained-subtract-unit` | Weighted and unit-weight subtraction. The input image is prepared outside timing. |
| `formation-replay` | Fresh-image graph replay. Capture and instantiation are measured separately. |
| `retained-replay` | Captured reset/add and snapshot. Output validation and graph retirement are outside replay timing. |
| `txrx-direct`, `txrx-anchored` | Fresh checked explicit Tx/Rx on the same image shape. |
| `experimental-fused`, `experimental-vectorized` | Optional experimental midpoint routes. |

Preparation timing includes stream completion. The allocation trace repeats
preparation after releasing the first owner or graph. Eager and replay traces
also run separately from timing. The benchmark resets the scratch pool's
used-memory high-water mark for each trace and reports pool usage before,
peak usage during, usage after completion, and reserved bytes after
completion. Reservation includes blocks cached from earlier calls. The
interposer counts requested CUDA allocations separately, including graph
capture requests that replay can use without further allocation calls. Pool
counters exclude CUDA's separate graph allocation cache.

For complex64 samples and an image of `H × W` pixels, the midpoint scratch
includes 8 bytes per pulse for reference ranges and, in LUT modes, 8 bytes
per bin for the table (16 bytes per bin in Double). A shifted origin adds
`8 × H × W` bytes and carrier correction. Retained midpoint subtraction with either weight mode
adds `8 × min(pulses, 1024) × bins` bytes for the staged profile tile.
Experimental formation materializes three double coordinate planes
(`24 × H × W` bytes). The image temporary scales from 512 KiB on this
fixture to 128 MiB at 4,096 × 4,096. The coordinate planes scale from
1.5 MiB to 384 MiB. Complex128 doubles the image and weighted-tile byte
counts. Checked Tx/Rx provides a route without adapter scratch.

### H100 NVL resource sample

This Release run used SM90, driver 610.57.04, CUDA 13.0.88, GCC 13.3.0,
MatX 1.1.0 and CCCL 3.3.4. Each row is a separate process and reports
the median wall-clock completion time across nine warmed calls.

| Workload | Warm completion, ms | Allocation requests | Requested peak bytes |
| --- | ---: | ---: | ---: |
| Direct Double | 0.396 | 1 | 4,096 |
| Double + LUT | 0.402 | 2 | 20,496 |
| Centred eager TaylorFast | 0.157 | 2 | 12,296 |
| Shifted eager TaylorFast | 0.161 | 3 | 536,584 |
| Centred retained TaylorFast | 0.158 | 2 | 12,296 |
| Shifted retained TaylorFast | 0.159 | 3 | 536,584 |
| Retained subtraction, unit / weighted | 0.163 / 0.168 | 3 / 3 | 4,210,696 / 4,210,696 |
| Formation / retained replay | 0.149 / 0.154 | 0 / 0 | 0 / 0 |
| Experimental fused / vectorized | 0.258 / 0.166 | 3 / 4 | 1,589,248 / 1,597,448 |

The shifted retained call added a 512 KiB image while the two completion
ranges overlapped. Both retained subtraction modes staged the same 4 MiB
profile tile, and the scratch pool relinquished all live bytes after completion.
Centred formation and retained replay both reused graphs without new CUDA
allocation calls. Their scratch pools still reported 32 MiB reserved.
Double + LUT allocated an extra 16,400 bytes and had a slightly higher median
than direct Double, with overlapping completion ranges. These results support
retaining the current pool and replay paths on this fixture. Larger images
and batches and reduced-FP64 hardware need matched measurements before
retaining per-owner scratch or caching immutable preparation across calls.

For revision comparisons, build the baseline in a separate checkout/build directory with matching
compiler, dependencies, architecture and I/O options. The public contract digest must match.
Run the same benchmark executable with LD_LIBRARY_PATH selecting each matching processing library,
alternating order and repeating each case. Never bypass compatibility checks. Keep raw outputs
outside Git. On Linux the executable forwards observed CUDA allocations/frees to the real runtime;
it does not substitute an allocator or change pool settings.

Each fresh process reports first-call enqueue/completion milliseconds, then the median of nine
warmed calls and the warmed completion minimum/maximum. First-call costs include lazy setup and
managed-memory first touch; they are not isolated JIT measurements. Input construction is outside
timing, and output validation runs after the timed sequence. The retained measurement includes
reset and addition; its final snapshot/validation is outside timing.

One additional untimed call counts successful cudaMalloc/cudaMallocAsync/cudaMallocFromPoolAsync requests and the
peak requested bytes outstanding before the corresponding free API calls. Caller buffers and
pre-existing owner allocations are excluded. Async-free submission is not device completion:
this host-observed peak is not total GPU memory. The private pool's UsedMemHigh and current reserved
bytes are queried separately after completion; the former includes warmup and the latter reflects
retention. Driver/cuFFT-internal allocations are not fully observed. PGA still has packed input
and optional publication buffers in addition to its two working images.

Use the existing compression-resources harness for compact/strided, float/double and real-size
FFT comparisons. GPU contention and profiling affect timing: preserve variation and report shared
versus quiet conditions. Allocation reductions alone do not establish an isolated speedup or
justify a new retained owner. See the [closeout evidence](#previous-resource-measurements).

The additional compression-retained-pool mode is a process-local diagnostic control. One untimed
call observes the private pool, then raises that pool's release threshold for this process only
before warmed measurements. It does not alter library defaults or CUDA's application-wide default
pool. Compare warmed values; this control intentionally prepares before the first reported call.
Retained device memory is the cost of avoiding regrowth, and may be substantial for prime FFTs.

## Spectral and conditioning resources

`curf_fmcw_resources` measures float 64x1024 and 128x2048, then double 64x1024,
using separate range, Doppler, real-half, clutter, notch, elementwise power and
scalar power calls.
Each operation verifies an analytic DC/status/zero/power property where applicable;
the independent test suites establish general numerical correctness. It records
first call, median of nine warm calls, warm min/max, and captured-call completion.
Generated windows are warmed eagerly and are excluded from capture. Supplied taps
change at fixed addresses between measurements. Signature changes stay in one process.

`curf_fmcw_native_resources` measures caller-budgeted native c64 range/Doppler
with raw unit taps, normalized nonunit supplied taps, and generated normalized
Hamming taps, all with orthonormal output. It reports planning/preparation separately
from execution, fixed storage and cuFFT workspace. For each mode, nine warm
preparations use fresh planned owners with caller storage reused; planning and
completed input copies are outside preparation timing. A separate untimed prepare
traces allocation count/requested peak bytes. Every preparation is checked against
independent analytic coefficients. This includes the normalized paths and their
shared-normalizer scratch; the original as-given profile bypasses normalization. It does not time public calls
with different scaling and describe them as interchangeable native replacements.

Both diagnostics trace allocation requests outside timed calls. Requested-byte
peaks reflect host submission/free order, not physical device peak; asynchronous
frees can still be pending. Pool high water is cumulative, and zero pool fields
mean no explicitly named pool was observed (default-pool allocation is still
counted). Payloads, retained plans/windows and managed-memory residency are excluded
from per-call scratch figures. Completion includes host submission and stream
synchronization, not just device kernel time. First-call results are per signature
in a process, not fresh-process JIT or disk-cache measurements.

Run on an otherwise idle GPU, saving CSV under the ignored build directory:

```bash
build/curf_fmcw_resources > build/fmcw-default.csv
build/curf_fmcw_resources --retain-default-pool > build/fmcw-retained.csv
build/curf_fmcw_native_resources > build/fmcw-native.csv
build/curf_fmcw_native_resources --retain-default-pool > build/fmcw-native-retained.csv
```

The retention option changes the default pool release threshold only in the
benchmark process and restores it at successful exit. It diagnoses eager MatX
allocation costs; the SDK does not change the application's default pool policy.
Use alternating runs of a known baseline and candidate for native comparisons.
See the [spectral qualification](../../../docs/validation/processing/spectral-and-conditioning-qualification.md) for the measured
local profile and limits. No fixed timing threshold determines acceptance.

## Conventional pulse compression

Configure with `CURF_BUILD_BENCHMARKS=ON` and build
`curf_pulse_compression_benchmark`. It reports first and warm caller wall time for shared
references and several burst sizes, including a non-power-of-two receive window. The warm
measurement averages twenty submissions and their completion. The same reference is passed
on each call. The benchmark also reports preparation time and warm prepared execution on the
same input and reference. Packed bytes cover receive and reference FFT buffers. Measure cuFFT work areas
and allocator retention separately when assessing peak GPU memory.

Repeat runs under known load across the intended platforms before drawing throughput
conclusions. The valid and input-length crops have different output supports, so their timings characterize
the cost of those modes. This benchmark makes no pass/fail performance decision.

Pass `--weighted` to the pulse-compression benchmark for the generated Hamming design
with an explicit tap count twice the reference length. Functional timings include
filter design. Prepared timings report construction and per-call costs separately.
The packed-byte estimate covers execution buffers and excludes design scratch and
cuFFT work areas.

Three local aarch64 runs on NVIDIA GB10, CUDA 13.0.88 and driver 580.173.02, measured
122–125 µs per warm functional call and 49–56 µs per warm prepared call for 256
rows of 1,589 receive samples and a 64-sample reference with 128 taps in input-length
mode. Prepared construction took 589–702 µs after the functional trials. Each warm
measurement averages 20 calls through stream completion. The device process list
was empty before the runs. First-use timings varied across processes and machines
other than this GB10 remain unmeasured.

## Scheduled TDM and sparse snapshots

Build and run `curf_mimo_resources` with `CURF_BUILD_BENCHMARKS=ON`.

- `both` (default), `small`, and `large` compare prepared sparse gathering with
  dense compensation, assembly and gathering.
- `chain` measures compensation API return and stream completion on an idle
  stream and with range and Doppler FFTs queued ahead of it.
- `maps` repeats the latency measurements for functional virtual assembly and
  sparse TDM gathering. The sparse fixture checks the corrected complex tone.
- `geometry` measures host-only virtual channel counting by assembly policy.

The [scheduled TDM qualification](../../../docs/validation/processing/scheduled-tdm-qualification.md) documents the
fixture sizes, staging trace and timing methodology.

## Historical SAR benchmark results

The November 2026 measurements characterize the listed fixtures and toolchains. Use the commands above to measure the current revision and hardware.

### Median timing by scenario and image size

Release builds ran on NVIDIA GB10 using CUDA 13.0.88 and MatX v1.1.0. The
baseline is cuRF as of 2026-11-21. Values are median warmed CUDA-event
milliseconds from 21 trials per scenario and 11 per size. The size
sweep uses 32 pulses and a 128 m region. Each trial forms a fresh image.
All synthetic image-error values reproduced the initial run. The checked timing
includes adapter work. The public MatX operator rows use prepared geometry, with profile
weighting and cropped-origin correction included where required.
[Benchmark methodology](#midpoint-backprojection-comparison)

| Checked implementation | 256×256 | 1024×1024 | 8192×8192 | Far local | Near local | Far ECEF | Cropped even | Weighted strided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct_fp64` | 0.644 | 9.070 | 575.328 | 72.908 | 0.425 | 9.958 | 0.845 | 4.992 |
| `direct_mixed` | 0.532 | 7.481 | 474.744 | 60.065 | 0.353 | 8.204 | 0.698 | 4.115 |
| `direct_fp64_phase_lut` | 0.690 | 9.683 | 614.746 | 77.760 | 0.467 | 10.607 | 0.905 | 5.321 |
| `direct_mixed_phase_lut` | 0.225 | 2.994 | 190.598 | 23.556 | 0.156 | 3.235 | 0.289 | 1.632 |
| `direct_fp32` | 0.058 | 0.638 | 40.010 | 4.695 | 0.081 | 0.693 | 0.097 | 0.355 |
| `direct_fp32_phase_lut` | 0.033 | 0.200 | 11.587 | 1.401 | 0.047 | 0.262 | 0.049 | 0.145 |
| `direct_compensated_phase_lut` | 0.047 | 0.393 | 24.110 | 2.887 | 0.053 | 0.475 | 0.066 | 0.252 |
| `block_taylor_fast` | 0.043 | 0.240 | 13.252 | 1.300 | 0.045 | 0.256 | 0.049 | 0.145 |
| TaylorFast, third order | 0.043 | 0.244 | 13.515 | 1.378 | 0.045 | 0.266 | 0.049 | 0.149 |
| TaylorFast, third order and uniform z | 0.041 | 0.227 | 12.800 | 1.337 | 0.045 | 0.260 | 0.049 | 0.147 |
| Checked Tx/Rx · `direct_fp64` | 1.874 | 29.032 | 1857.472 | — | — | — | — | — |
| Checked Tx/Rx · `block_taylor_two_leg_fp64` | 0.792 | 11.271 | 715.884 | — | — | — | — | — |
| Simulator · Exact | 11.994 | 186.354 | 11909.835 | — | — | — | — | — |
| Simulator · FFT-based | 1.038 | 14.162 | 895.361 | — | — | — | — | — |

| Public MatX operator | 256×256 | 1024×1024 | 8192×8192 | Far local | Near local | Far ECEF | Cropped even | Weighted strided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Double | 0.632 | 9.025 | 572.717 | 72.892 | 0.417 | 9.948 | 0.836 | 4.983 |
| Mixed | 0.521 | 7.437 | 471.964 | 60.035 | 0.345 | 8.193 | 0.690 | 4.105 |
| Double + LUT | 0.705 | 9.993 | 636.110 | 80.882 | 0.458 | 11.041 | 0.930 | 5.533 |
| Mixed + LUT | 0.212 | 2.949 | 187.973 | 23.537 | 0.147 | 3.375 | 0.277 | 1.705 |
| Float | 0.046 | 0.593 | 37.369 | 4.676 | 0.073 | 0.685 | 0.090 | 0.346 |
| Float + LUT | 0.024 | 0.232 | 14.639 | 1.396 | 0.038 | 0.255 | 0.041 | 0.138 |
| FloatFloat + LUT | 0.036 | 0.387 | 24.312 | 2.871 | 0.044 | 0.464 | 0.056 | 0.244 |
| TaylorFast, second order | 0.031 | 0.235 | 15.327 | 1.281 | 0.034 | 0.243 | 0.039 | 0.136 |
| TaylorFast, third order | 0.032 | 0.236 | 14.639 | 1.357 | 0.036 | 0.254 | 0.039 | 0.141 |
| TaylorFast, third order and uniform z | 0.030 | 0.235 | 14.748 | 1.325 | 0.034 | 0.249 | 0.039 | 0.138 |

#### Full-image complex NRMSE

The before and after midpoint sweeps share the same public MatX Double
reference. The separate-leg routes use checked direct FP64 as their reference.
The simulator routes use native exact frequency summation. All cases also
check 81 pixels against an independent long-double calculation.

| Checked implementation | 256×256 | 1024×1024 | 8192×8192 | Far local | Near local | Far ECEF | Cropped even | Weighted strided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct_fp64` | 2.54e-09 | 2.39e-09 | 2.41e-09 | 1.68e-09 | 7.43e-12 | 1.97e-09 | 2.58e-09 | 1.1e-09 |
| `direct_mixed` | 1.43e-07 | 1.42e-07 | 1.43e-07 | 2.18e-06 | 2.42e-07 | 1.22 | 2.57e-07 | 4.24e-07 |
| `direct_fp64_phase_lut` | 2.55e-09 | 2.41e-09 | 2.41e-09 | 1.68e-09 | 7.43e-12 | 1.98e-09 | 2.59e-09 | 1.09e-09 |
| `direct_mixed_phase_lut` | 3.54e-06 | 3.54e-06 | 3.54e-06 | 4.07e-06 | 3.63e-06 | 1.22 | 3.44e-06 | 3.48e-06 |
| `direct_fp32` | 0.079 | 0.079 | 0.079 | 0.0709 | 0.000671 | 1.12 | 0.022 | 0.0346 |
| `direct_fp32_phase_lut` | 0.079 | 0.079 | 0.079 | 0.0709 | 0.000673 | 1.12 | 0.022 | 0.0346 |
| `direct_compensated_phase_lut` | 3.55e-06 | 3.55e-06 | 3.55e-06 | 4.07e-06 | 3.63e-06 | 1.22 | 3.44e-06 | 3.49e-06 |
| `block_taylor_fast` | 3.65e-05 | 6.96e-06 | 3.65e-06 | 1.13e-05 | 0.057 | 1.09e-05 | 1.86e-05 | 1.96e-05 |
| TaylorFast, third order | 2.91e-05 | 6.96e-06 | 3.65e-06 | 1.13e-05 | 0.000512 | 1.09e-05 | 1.13e-05 | 1.24e-05 |
| TaylorFast, third order and uniform z | 2.91e-05 | 6.96e-06 | 3.65e-06 | 1.13e-05 | 0.000512 | 1.09e-05 | 1.13e-05 | 1.24e-05 |
| Checked Tx/Rx · `direct_fp64` | 0 | 0 | 0 | — | — | — | — | — |
| Checked Tx/Rx · `block_taylor_two_leg_fp64` | 1.34e-08 | 6.99e-10 | 9.25e-11 | — | — | — | — | — |
| Simulator · Exact | 0 | 0 | 0 | — | — | — | — | — |
| Simulator · FFT-based | 2.75e-05 | 2.75e-05 | 2.75e-05 | — | — | — | — | — |

At Far ECEF, the checked Mixed, FloatFloat and Float modes can lose pixel
precision despite float64 input geometry. The original sampled oracle fell on
exactly representable coordinates and missed error between samples. Use the full-image
NRMSE to assess this case. Accuracy for these three modes on this ECEF fixture is unqualified.

### Previous resource measurements

The resource baseline used NVIDIA GB10 (aarch64), CUDA 13.0.88, driver 580.173.02, GCC 13.3, and the CPHD-enabled Release build.

The comparison held the benchmark executable, compiler, MatX and CCCL inputs, architecture,
and build settings fixed. Both revisions had the same public contract digest.
Three fresh processes per version/case alternate baseline/candidate order. Each reports one first
call and nine warmed calls. Values below are medians of the three process medians, in milliseconds.
First includes lazy setup and managed-memory touch; it is not an isolated cold/JIT metric.

| Workload | First completion, before / after | Warm completion, before / after | Observed warm range, before / after |
| --- | --- | --- | --- |
| Finite selector 22, 512 pulses, 256x256 | 84.14 / 92.33 | 2.560 / 2.522 | 2.528–2.631 / 2.491–2.553 |
| Finite selector 9, same dimensions | 88.28 / 92.45 | 2.679 / 2.665 | 2.629–2.685 / 2.604–2.727 |
| Reset + retained selector 22 | 41.12 / 41.22 | 2.553 / 2.543 | 2.515–2.605 / 2.522–2.580 |
| Reset + retained selector 9 | 39.12 / 43.25 | 2.683 / 2.659 | 2.640–2.745 / 2.604–2.697 |
| Phase-only PGA, 128x512 | 64.35 / 52.96 | 23.787 / 23.735 | 23.678–23.938 / 23.685–23.818 |
| Float compression, 512x23999 to 32769 | 263.27 / 223.87 | 77.709 / 77.675 | 77.196–79.936 / 77.010–78.267 |

Ranges span the 27 warmed observations across the three processes. Three unrelated CUDA jobs
remained resident; no quiet window was available and none was interrupted. These are shared-GPU
observations, not isolated speedup claims. Warmed ranges overlap; no consistent end-to-end
regression is detected in this sample. First-call differences cannot be assigned solely to these
code changes. A quiet-machine throughput guarantee is not established or advertised.

The existing compression harness also checks float/double and compact/padded layouts over its
full signature sweep. Representative warmed completion medians before/after are 7.011/7.009 ms
for float 512x4096 to 4097, 4.125/4.122 ms for float 2048x4096, and 184.618/184.639 ms for double
512x23999 to 32769. These process-median ranges also overlap; all sampled analytical DFT checks
pass. Independent numerical coverage remains separate from benchmark smoke checks.

| Workload | Allocation requests, before / after | Peak requested bytes, before / after |
| --- | --- | --- |
| Finite or retained selector 22 | 8 / 6 | 2134024 / 1597448 |
| Finite or retained selector 9 | 13 / 5 | 2926592 / 794624 |
| Phase-only PGA | 23 / 22 | 2108569 / 1584281 |
| Real-size float compression | 1 / 1 | 671698944 / 671698944 |

Tracing is a separate untimed call and includes malloc, async malloc and pool malloc requests.
Peaks are outstanding requested bytes before free submission, excluding caller buffers and
pre-existing retained images. They are not total GPU memory. Async submission lifetime can differ
from device lifetime; the private-pool high-water independently matches the formation/compression
values. Small cases retain a 32 MiB pool reservation despite lower live scratch. PGA's default-pool
and MatX allocations differ from the private FFT pool, whose one-byte workspace is not its total
footprint. Driver/cuFFT-internal allocations are not fully observed. Raw CSVs, traces, snapshots
and process inventories stay outside Git; the committed harness and guide reproduce the work.
