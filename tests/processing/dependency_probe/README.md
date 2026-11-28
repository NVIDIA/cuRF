<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Released backend dependency probe

This separate developer project checks canonical DLPack 1.3 and MatX headers in
both include orders, and compares float/double GPU FFTs with a long-double DFT.
It uses the same installed MatX 1.1.0 / CCCL 3.3.4 profile and active-header
feature probe as the SDK: 64-bit indices and `MATX_DISABLE_CUB_CACHE` enabled.
It fetches nothing. Provision dependencies with the
[dependency recipe](../../../docs/getting-started.md#getting-the-dependencies) or
[locked development image](../../../container/README.md).

```sh
cmake -S tests/processing/dependency_probe -B /tmp/curf-matx-probe \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/curf/deps \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_CUDA_HOST_COMPILER=g++-13
cmake --build /tmp/curf-matx-probe --parallel 2
ctest --test-dir /tmp/curf-matx-probe --output-on-failure
```

The main SDK builds the two include-order probes when
`CURF_BUILD_PROCESSING_TESTS=ON`. Its `curf.dependency_contract` test
also rejects real packages with the required cache definition removed or
32-bit indices enabled. Relocated installed tests repeat those negative checks
for explicit `cuRF::matx` consumers. Ordinary C11/C++20 processing consumers
disable MatX/CCCL discovery and do not need their headers.

The former `dependency_packages` fixture targeted CCCL 3.3.0 and an obsolete
MatX source layout. Use the maintained dependency recipe instead. Source
versions and archive hashes live in
[dependencies.json](../../../cmake/processing/dependencies.json) and the image
[source lock](../../../container/sources.lock.tsv). A version match alone does
not identify the installed source commit.

## Historical resource investigation

The results below predate the current dependency profile. They explain the
upstream resource investigation; they are not current release qualification.
The standalone FFT resource probe intentionally inspects version-specific MatX
internals and is separate from cuRF's own resource and capture tests.

## FFT resource qualification under D264

The standalone project also builds fft_resources. It uses actual MatX IFFT expressions, independent impulse expectations and native CUDA graphs, then inspects the pinned cache without executing knowingly invalid graphs. Run the same configure/build commands above, followed by:

```sh
ctest --test-dir /tmp/curf-matx-probe --verbose
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 86 \
  /tmp/curf-matx-probe/fft_resources
```

On the existing GB10/aarch64/CUDA 13.0.88 configuration, float/double 3x8 inverse FFTs pass warmed capture, unchanged output during capture, changing input values and three alternating launches of the graph/clone. The subsequent 1024x1009 FFT leaves the inspected 2 MiB scratch allocation unchanged. A forced 4 MiB cache request allocates 4 MiB afresh after freeing the old scratch; the CUDA pool reuses the same virtual address locally. Address equality therefore does not establish allocation lifetime. No graph is replayed after growth, and all graphs retire before cache clearing.

Two CUDA contexts on the same device/thread receive the same cached scratch entry for the default-stream key. No cached FFT plan is executed in the other context. This inspection, combined with the source's device/thread plan key, leaves context isolation unqualified. The plan constructor also retains params_.stream=0 while Forward/Inverse bind cuFFT to the requested stream; InternalExec uses that retained key for scratch. A successful single-stream graph does not qualify concurrent independent streams or scratch growth.

Cleanup clears caches before destroying streams, then synchronizes the stream-ordered frees. All three developer-probe checks pass. Full memcheck reports zero errors and zero leaked bytes. These are bounded qualification results, not a production ownership API or complete resource-management support. The inspected detail APIs stay confined to this version-specific developer probe.

## Extended unmodified FFT profile, 2026-11-17

The resource probe now runs 3x8 and 3x10007 in float/double. The latter was independently measured
with cuFFT to require 972800/1945600 workspace bytes; the small transform alone cannot establish
nonzero-workspace safety. Changing impulses replay through original/cloned graphs, with error
checks scaled by transform length and signal amplitude. A separate stream executes a same-size FFT
while the graph is idle, completes, and then the graph replays. This qualifies serialized reuse,
not concurrent use of shared scratch. MatX remains unmodified.

All graphs retire before cache clearing. After intentional scratch growth the probe inspects
allocation behavior but never replays the invalidated graphs. The context probe only inspects key
reuse; it does not execute a cached FFT in a second context. Primary-context numerical execution
and the context-key inspection pass memcheck with zero leaks/errors and racecheck with zero hazards.
This does not qualify secondary-context FFT teardown or revise its earlier outstanding report.
See the [SAR replay qualification](../../../docs/processing/validation.md#sar-graph-replay-qualification)
for cuRF's independently tested capture behavior.
