<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Callable API and compatibility boundaries

For new standalone SAR processing, use the checked C11/DLPack interface or its
header-only C++20 conveniences through `cuRF::processing`; add `cuRF::cphd`
for the optional CPHD profile. Existing simulator DSP uses native domain targets,
but remains preliminary and intended for internal simulator use with private algorithm headers and internal runtime linkage. The checked processing profile is
the official public DSP implementation within its documented limits. Both routes are implemented;
their tensor, error, geometry and resource contracts differ.

## Choose a consumer interface

| Consumer | Components and targets | Public entry points and classification |
| --- | --- | --- |
| Ordinary C11 or C++20 processing | `processing` / `cuRF::processing` | **Recommended** for implemented checked processing: [C SAR](../../include/curf/signal/sar.h), [C++ SAR](../../include/curf/signal/sar_processing.hpp), [windows](../../include/curf/signal/window.hpp), [conditioning](../../include/curf/signal/conditioning.hpp), [geometry](../../include/curf/coordinates/image_grid.hpp), [tensor metadata](../../include/curf/tensor.hpp). Match each `.h` or `.hpp` to the language; names in future plans are not installed APIs |
| Native CPHD access | `processing cphd` / `cuRF::processing`, `cuRF::cphd` | **Recommended** for the optional bounded profile: [file access](../../include/curf/io/cphd.hpp), [metadata](../../include/curf/io/cphd_metadata.hpp), [device transfer](../../include/curf/io/cphd_device.hpp), [writer](../../include/curf/io/cphd_writer.hpp), with corresponding C headers. Native raw/product-directory writers are separate interfaces |
| Detection and grouping | Checked C11 and C++20 on `cuRF::signal`; packed I/Q on `cuRF::processing` | CA/GO/SO/OS, immutable calibration, sparse access, DBSCAN, reductions and explicit device byte decoding. [Profile](../processing/detection.md) |
| Existing simulator-origin DSP | Private in-tree implementation targets | **Preliminary, intended internal**: FMCW/pulsed DSP, MTI, CA-CFAR, clustering and native SAR helpers use private capability headers and in-tree targets. Installed shared binaries provide internal runtime symbols; capability review precedes public promotion |
| Simulation, coordinates and I/O domains | Required subset of `coordinates io simulation` and domain targets | Existing callable domains below; the simulator-DSP readiness classification does not reclassify all physics, coordinate or I/O interfaces |
| MatX arguments to checked processing | `processing matx` / `cuRF::matx`, plus `cphd` when used | **Optional advanced integration**: [interop/matx.hpp](../../include/curf/interop/matx.hpp) registers supported materialized MatX tensors once for shared `TensorInput`/`TensorOutput`; operations keep the same signatures |
| Native lease-backed MatX views | Native `core` dependency via the relevant domain target | **Specialized**: [core/matx.hpp](../../include/curf/core/matx.hpp) and `MatXView<T, Rank>` preserve native lease and admission rules; they are not the checked argument adapter |
| Simulator stages/models and external plug-ins | Optional simulator `runtime` and appropriate registration targets | **Supported simulator path**: [stage](../extending/stage-author-guide.md), [model](../extending/model-author-guide.md) and [plug-in](../extending/plugin-packaging.md) guides. `simulation` is the callable domain, not the stage/model registration library |
| Existing source compatibility | `cuRF::curf`, `cuRF::bootstrap`; historical forwarding includes | **Compatibility**: `curf` forwards to `processing`; `bootstrap` links the same processing library. Prefer `processing` in new code. Preliminary DSP forwarding headers have been removed; other relocations are in [Stage 1 migration](../extending/stage-1-migration.md) |
| Kernel launch and implementation helpers | No recommended public processing component | **Preliminary, intended internal**: [two-leg image helpers](../../src/signal/sar/two_leg/image.hpp) are private simulator-origin SAR launches. Their distinct two-leg physics remains necessary; dynamic linkage is not public-readiness approval. `src/`, private targets, `curf/detail` helpers and implementation namespaces are not independent public processing entry points |

The processing component exposes [scheduled TDM and dense compensation](../../include/curf/signal/tdm.hpp),
[virtual geometry and assembly](../../include/curf/signal/virtual_array.hpp), and
[count-aware snapshot access](../../include/curf/signal/snapshot.hpp), with corresponding
C headers. Snapshot status is device-resident. Eager sparse TDM accepts
`TdmGeometry` with a length-checked firing schedule or a
`TdmVirtualChannelAssembly`. A scheduled preparation also supplies a virtual
assembly view. Prepared assembly and prepared sparse TDM can be captured on
the originating CUDA device. Retain the owner through all dependent work.
Layout conversion and compensation copy schedules of up to 512 transmitters
into kernel arguments and support capture. Larger schedules and functional
map operations use staged uploads on the supplied stream. Doppler
neighborhoods adjust the center's supplied fold at the signed-bin seam in
both FFT orderings. The geometry query and functional requirements use host
metadata. See the [F2 qualification record](../processing/f2-qualification.md)
for tested routes and resource costs.

[Standalone FMCW DDM](../processing/ddm.md) exposes checked C11 and C++20
entry points for centered linear bands, folded power, explicit code
correlation, Zadoff–Chu generation, and sparse virtual snapshots. Sizing
uses host metadata. Sparse validation status stays on the device.

[Array geometry and steering](../processing/steering.md) exposes driverless
array construction and subarray queries, angle conversion and CUDA
steering. It accepts the same array values produced by virtual geometry.

[Covariance and spatial conditioning](../processing/covariance.md) exposes
masked covariance, aperture smoothing, mirror averaging, and diagonal loading
through the [C++ covariance header](../../include/curf/signal/covariance.hpp).

[Subspace angle estimation](../processing/subspace.md) exposes MUSIC,
Root-MUSIC, ESPRIT, and rank-one residuals in the
[checked subspace header](../../include/curf/signal/subspace.hpp).
Standalone list and grid selection have a shared
[angle-selection header](../../include/curf/signal/angle_selection.hpp).
[Covariance eigensystems and EFT](../processing/eigensystem.md) provides
selective decomposition and standalone source counting.

[Beamforming and MVDR](../processing/beamforming.md) provides checked complex
contraction, Bartlett power, and functional and prepared MVDR. The simulator uses
checked contraction for receive beamforming. See the [C++ beamforming header](../../include/curf/signal/beamforming.hpp).

See the [F3 qualification record](../processing/f3-qualification.md) for
independent truth, calibrated EFT profiles and execution limits.

For conventional pulse-Doppler processing, use [pulse compression](../../include/curf/signal/pulse_compression.hpp),
the shared [Doppler FFT](../../include/curf/signal/spectral.hpp), and the
[pulsed axes](../../include/curf/coordinates/pulsed_axes.hpp). The
[pulsed processing guide](../processing/pulse-doppler.md) covers lag, status and timing conventions.

An ordinary processing CMake consumer selects only its actual dependencies:

```cmake
find_package(cuRF CONFIG REQUIRED COMPONENTS processing)
target_link_libraries(my_processing_client PRIVATE cuRF::processing)
```

Add `cphd` to both the component and target lists when needed. These installed
consumers require CUDA Toolkit 13.x discovery, but do not require MatX, CCCL or
XML-parser development packages. CPHD's tinyxml2 implementation dependency is
private. GPU calls still require the appropriate CUDA runtime/device support.
For optional MatX, request `COMPONENTS processing OPTIONAL_COMPONENTS matx` and
check `cuRF_matx_FOUND`; requesting `matx` as required fails if unavailable.

The `signal` facade now forwards only to processing and also avoids native development
dependencies. Other native domain selection, or package discovery without a component list, brings
native dependency discovery: GCC 13/C++20 checks and exactly MatX 1.1.0 / CCCL
3.3.4, with 64-bit MatX indices and the required disabled CUB-cache setting.
Do not use an unrestricted `find_package(cuRF)` to demonstrate ordinary
processing isolation. The [package configuration](../../cmake/cuRFConfig.cmake.in)
and [target definitions](../../cmake/cuRFProcessing.cmake) define these rules.
Building the SDK itself still needs its implementation dependencies; installed
consumer isolation is a separate claim.

## Native callable domains

Request and link the subset the application uses. None of these domain facades
requires the optional simulator runtime; they do carry native core dependencies.
Fine-grained targets remain available for existing consumers.

This table describes actual package exposure, not public-readiness approval for
simulator-origin DSP. Its installed interfaces can be internalized or replaced in
pre-release cleanup with repository callers migrated together; backward compatibility
is not required. Public promotion needs implementation, numerical/statistical,
performance and API/resource review, not only a checked C wrapper.

| Target | Representative headers and operations |
| --- | --- |
| `cuRF::coordinates` | `curf/coordinates/time.hpp` for phase/time calculations; `math.hpp`, `axes.hpp`, `array.hpp`, `grid.hpp` for native coordinate values and helpers |
| `cuRF::signal` | Official checked signal headers via processing. Preliminary `taper.hpp`/`cuRF::taper` remain through radio/schema dependencies; `sar_reference.hpp` remains through raw I/O. DSP and launch headers/targets are private |
| `cuRF::io` | `curf/io/raw_writer.hpp`, `output_directory.hpp`, `product_writer.hpp`, `record_json.hpp`; serialization and directory formats, not the optional `cphd` component |
| `cuRF::simulation` | `curf/simulation/interfaces.hpp`, `data.hpp`, `radio/*.hpp`, `environment/sea_surface/*.hpp`; physical interfaces, values and existing physics |

`RunContext` is the native model setup context. Its allocator and borrowed scene
and phase references must outlive their documented uses. `ExecCtx` supplies the
call's stream, workspace, RNG and work limits. Neither object is a required new
context for checked processing. The simulator receiver prepare base remains in
`curf/simulator/receiver_effect.hpp`; callable receiver checks do not require it.

## Tensor and error crossings

| Contract | Native interface | Checked C / C++ interface | Crossing rule |
| --- | --- | --- | --- |
| Tensor metadata | `TensorView`: borrowed dense row-major, rank at most 5; `Tensor`: lease-backed storage and strided views | Borrowed `DLTensor`; `TensorDescriptor` owns host metadata only; operation-specific rank/stride rules | Use explicit field validation or the existing optional MatX route described in [tensor crossings](../processing/tensors.md#crossing-native-and-checked-tensor-boundaries); never reinterpret records |
| Dtype and memory | `DType`, `Device`, native complex types and native device-ID/alignment rules | DLPack code/bits/lanes, device and byte offset; explicit C++ precision checks | Map meaning and prove representation, span and readiness. No enum cast, implicit packing, precision promotion or upload |
| Host errors | `Status` with a native `StatusCode` and borrowed message | C `curf_status` with optional bounded `curf_error`; C++ `Error` or contract-mismatch exception | Handle the originating interface first, then translate deliberately at the application boundary; status integers and diagnostic lifetimes differ |
| Completion and validity | Launch/submission status, native stream/lease rules and algorithm outcomes | Host status/exceptions, CUDA completion and operation-specific numerical statuses/counts | Host success is neither GPU completion nor scientific acceptance; preserve separate observations |

Native status numbers are not the C status numbers: native `work_limit` is 3,
while C 3 is `CURF_ERROR_OUT_OF_MEMORY`. Native `out_of_memory` and `cuda_error`
are 4 and 5; their C categories are 3 and 4. Do not cast between them. An explicit
application switch can map common categories (`ok`, `invalid_argument`,
`not_supported`, `out_of_memory`, `cuda_error`, `io_error`, `internal`) by name.
Native `work_limit` and `stopped` have no exact generic C category; C `BACKEND`
has no exact native category. Preserve those distinctions in the caller's result
and keep the originating diagnostic rather than silently collapsing them.

A native message can refer to static, registry-owned or documented caller-buffer
storage. Copy it if the receiving diagnostic must outlive that storage. C error
text is bounded and owned by the supplied record; C++ `Error` retains its bounded
diagnostics. Partial GPU submission is not rolled back by translating an error.
The [processing foundation](../processing/foundation.md#compatibility-and-errors)
and [native core](../core-api.md#status-and-errors) define each error contract.

## Geometry and physical models

| Existing native value | Checked value | Required explicit interpretation |
| --- | --- | --- |
| `Epoch` in [epoch.hpp](../../include/curf/coordinates/epoch.hpp): integer GPS nanoseconds | `coordinates::FrameEpoch` in [frame_epoch.hpp](../../include/curf/coordinates/frame_epoch.hpp): Gregorian UTC/TAI reference and separate elapsed seconds | No automatic conversion exists. A scientific time-scale/reference conversion needs an explicit policy and evidence; structural epoch validation does not supply leap-second history or make instants equivalent |
| `GridSpec` in [grid.hpp](../../include/curf/coordinates/grid.hpp): scene-frame 2D origin/spacing and `nx`, `ny` | `coordinates::ImageGrid` in [image_grid.hpp](../../include/curf/coordinates/image_grid.hpp): frame metadata, 3D origin/row/column vectors and 64-bit extents | Supply the actual scene embedding, height and row/column order; validate extents, independent step vectors and frame metadata. Do not cast dimensions or assume `nx` means rows |
| Native scene-frame position/vector values | Checked frame/anchor metadata and Cartesian transforms | State axes, origin, units, handedness and actual physical frame first. Copying a label performs no transformation; use qualified [coordinate transforms](../processing/coordinates.md) when a supported crossing requires one |
| Native explicit Tx/Rx SAR launch inputs | Checked effective-centre SAR sampling, grid and backend selection | Separate-Tx/Rx and midpoint propagation are distinct physical models. A backend choice or matching storage cannot convert one into the other |

Checked C records have explicit validation and C++ wrappers copy validated metadata;
constructing an aggregate alone is not validation. Keep the native/checked header
pairs above: the native headers were not replaced by the checked wrappers.
Consolidated propagation/backend declarations and their independent qualification
are separate work. This boundary map adds no propagation selector, resource rewrite
or equivalence claim for those models. Current [SAR conventions](../processing/sar.md) remain applicable.

## Ownership and resource crossings

| Resource | Required lifetime and completion behavior |
| --- | --- |
| Borrowed DLPack or checked tensor argument | Host descriptors/axes/export metadata survive the host call; caller payloads survive all queued uses and graph retirement. Adaptation does not transfer allocation ownership or establish stream dependencies |
| Native `Tensor`, `AllocationLease` and `MatXView` | Copies/views retain the storage lease. `wait_ready` establishes native allocation readiness on the consumer stream; establish any producer-work dependency separately. Register consuming stream use with `record_use` and observe failures before releasing owners. Native default-stream/capture rules still apply |
| Checked retained SAR owner | Use its documented precision, signature and [capture/retirement restrictions](../processing/sar.md#resource-and-replay-limits). Explicit `close()` observes errors; destructor cleanup uses deferred close. No conversion transfers a native pool lease into this owner |
| Native memory pool | `close()` refuses new reservations while existing leases remain valid; `drain()` is an explicit host wait and refuses live leases. A descriptor conversion does not drain a pool or turn it into checked FFT scratch |
| CPHD file, metadata and device I/O | Respect each owned snapshot or file-tied view lifetime. Finalize writers explicitly and handle close/transfer failures; I/O may block and remains outside captured GPU chains |
| Native raw/product writer | Raw-writer preflight validates options/path/buffers before opening output; a failed preflight keeps the first failure. Explicit close publishes a final manifest only for a successful complete collection. Directory writers retain their own partial-manifest rules; CPHD finalization is not interchangeable |

Neither API family promises universal allocation-free execution or no backend
waits. Shared windows and compact FFT planning reuse canonical mathematics;
caller-budgeted native storage and checked graph-pinned caches have distinct
ownership. Retain those mechanisms and documented deviations rather than adding
a universal allocator, context, workspace or implicit synchronization bridge.

## Migration and existing qualification

For new checked SAR callers, select `processing`, include `sar_processing.hpp`
and use `TensorInput`/`TensorOutput`; opt into MatX only when actually needed.
Keep existing internal simulator DSP callers on their current domain path until
the capability-specific review migrates them. This is not a recommendation to
start new public consumers on preliminary DSP. When crossing,
validate types/layouts/geometry, establish producer-consumer ordering, retain the
original storage owner, handle the originating error contract, then invoke the
consumer. Migration does not change normalization, phase, units or propagation.

The following tests cover the individual and composed boundaries:

| Boundary evidence | Test source |
| --- | --- |
| Processing-only discovery without MatX/CCCL | [Installed processing consumers](../../tests/installed_processing/CMakeLists.txt) |
| Independent C11, C++20 and CUDA-host use | [Copied consumers](../../tests/processing/consumers/README.md) and [installed SDK verifier](../../tests/processing/verify_installed_sdk.py) |
| Header isolation, including host-only CPHD and renamed wrappers | [Installed header checks](../../tests/processing/headers/CMakeLists.txt) |
| Optional MatX absence, required-component refusal and mixed CUDA arguments | [MatX installed verifier](../../tests/processing/verify_matx_sdk.py), [interop consumer](../../tests/processing/test_matx_interop.cu) and [argument tests](../../tests/processing/test_tensor_argument.cpp) |
| Native real/complex strided views through checked operations, including dtype refusal, output guards and lease retention | [Crossing regression](../../tests/processing/test_native_interop.cu), registered as `curf.native_interop`; [relocated-consumer verifier](../../tests/processing/verify_matx_sdk.py) |
| Compatibility mismatch before descriptor/export access | [Installed mismatch consumers](../../tests/processing/installed_mismatch/CMakeLists.txt) and the installed SDK verifier |

The co-inclusion and individual MatX adapters have existing coverage. The composed
native-to-checked route additionally needs `curf.native_interop`: it applies a
checked window to native float and complex64 views with a stride and offset,
checks independent scalar results and untouched guards, refuses wrong native and
checked precision, and retains storage after the original tensor owners are reset.
`verify_native_matx_sdk` copies the same source into an independent consumer and
runs it against the relocated installation as `installed.native_interop`.
This is eager same-stream coverage; graph and cross-stream combinations retain
their separate qualification requirements.

The dated [destination validation](../processing/validation.md) identifies historical tested
profiles and limits. Source or installed success for this focused crossing does
not promote those historical results to a new full SDK qualification.

Processing and I/O bootstrap functions return a shared contract digest that
covers the generated feature metadata and public C headers, including the
enabled I/O components.

[Generated API reference](../api-reference.md),
[native contracts](../contracts.md) and [core API](../core-api.md) describe existing
interfaces and actual exposure; preliminary simulator DSP is not an official public
implementation merely because those references list its declarations.
