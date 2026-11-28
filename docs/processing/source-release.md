<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bounded SAR source profile

This source-build profile covers the checked C11/DLPack and C++20 SAR interfaces,
optional MatX tensor integration, and the optional CPHD image-formation application.
Use the [API map](../api/callable-domains.md) to distinguish these interfaces from
native simulation and internal simulator DSP. Building other capabilities into
the SDK does not extend this profile's qualification.

## Workloads and numerical limits

| Workload | Qualified scope and caller decisions |
| --- | --- |
| Frequency history to image | Negative-phase, ascending uniform frequency samples; complex64 or complex128 samples with float64 geometry; backward-normalized compression with an explicit window and matching derived spacing, origin and carrier. |
| Effective-centre formation | Centred compressed profiles; `direct_fp64` for the reference route and `block_taylor_fast` for well-separated tiles. Choose local Cartesian or ECEF geometry consistently. Check midpoint suitability and compare Taylor output against direct formation when the collection or error budget changes. |
| Separate transmit/receive paths | `direct_fp64` on affine grids or explicit points. The anchored `block_taylor_two_leg_fp64` route needs the documented conservative minimum leg distance and admitted grid. Keep both trajectories and reference points in the same frame. |
| Retained images | Fixed-grid add, subtract, reset and snapshot; copied explicit-point geometry and the documented eager replacement/scroll operations. Serialize mutations and retire graphs before geometry changes. Sample precision binds the retained image's rounding behavior. |
| Geometry | Checked Cartesian transforms, affine and polar lattices, setup assessments, WGS84 reference-height surfaces and tile placement within their documented admission limits. A reference-height surface is not a terrain model. |
| Autofocus | Eager, host-driven PGA and uniform phase transfer, including the bounded effective-centre CPHD single-image autofocus application. Respect setup refusal and the auxiliary-image sampling/phase bounds. Arbitrary bistatic autofocus is outside this profile. |
| CPHD | Optional uncompressed CPHD 1.1.0 CF8/CI4/CI2, FX/TOA, both stored phase signs, PVPs and support arrays. Format read/write support does not imply image compatibility: the image application requires negative-sign FX and accepts only selections passing the common-axis and geometry assessments. |
| CUDA Graphs | Completed same-stream warm-up followed by fixed-signature compression, phase application, formation and retained operations, with fixed addresses and changing payload values. File I/O, host geometry setup and PGA remain eager. |

The [SAR guide](sar.md), [backend guide](backprojection.md),
[geometry guide](coordinates.md), [CPHD profile](cphd.md) and
[numerical evidence](validation.md) define the detailed contracts and fixture
error budgets. Numerical precision selectors describe arithmetic, not a universal
scene-independent accuracy guarantee. Taylor approximation and phase-table error
are separate from midpoint propagation error. Float32 coordinates at ECEF scale
and shifted-origin midpoint interpolation endpoints are outside the recommended
profile. Use explicit Tx/Rx for cropped or arbitrary profile origins when endpoint
membership matters. Additional midpoint presets remain available with their own
documented restrictions; experimental kernels are disabled in this profile.

## Build and dependency profile

| Input | Requirement |
| --- | --- |
| Platform | Linux source builds. Runtime evidence is specific to the tested H100 NVL/x86_64 and GB10/aarch64 configurations, rather than every architecture accepted by CMake. |
| Toolchain | CMake 3.30 or newer; GCC 13, including nvcc's host compiler; CUDA Toolkit and nvcc 13.x; explicit Ampere-or-newer CUDA architectures. The locked x86 development image uses CMake 3.30.4 and nvcc 13.0.88. |
| MatX / CCCL | MatX 1.1.0 and CCCL 3.3.4, 64-bit MatX indices, `MATX_DISABLE_CUB_CACHE` enabled. Active-header checks enforce these features both for SDK builds and explicit installed MatX consumers. |
| Tensor metadata | Bundled, unmodified DLPack 1.3. Ordinary processing consumers require no MatX or CCCL development headers. |
| CPHD | tinyxml2 11.0.0, linked privately. Installed CPHD consumers require no tinyxml2 development package. |
| Native libraries | The source SDK also builds native libraries and requires spdlog. Simulator orchestration additionally requires yaml-cpp and OpenSSL. OptiX headers enable optional mesh functionality and are not required for the checked SAR path. |
| Qualification tools | Python 3.10 or newer with the test dependencies, compute-sanitizer, Doxygen and clang-tidy. SARkit 1.12.1 with NumPy/lxml supplies independent CPHD checks. These are test tools, not processing runtime dependencies. |

Provision dependencies explicitly using the
[build recipe](../getting-started.md#getting-the-dependencies) or
[locked development image](../../container/README.md). SDK configuration performs
no downloads. The dependency recipe's explicit upstream provisioning may access
the network; the SDK build itself works with networking disabled. The source
dependency locks and retained licenses identify the reviewed inputs.

For a clean source directory, build the CPHD profile as follows. Use a new build
and prefix, an explicit source revision, and the architecture of the device that
will execute the result.

```sh
cmake -S '<source>' -B '<build>' -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH='<dependencies>' \
  -DCMAKE_INSTALL_PREFIX='<SDK>' -DCURF_BUILD_REVISION='<revision>' \
  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCURF_CUDA_ARCHITECTURES=90 \
  -DCURF_BUILD_SIMULATOR=OFF -DCURF_BUILD_TESTS=OFF \
  -DCURF_BUILD_CPHD=ON -DCURF_BUILD_IMAGE_FORMATION=ON
cmake --build '<build>' --parallel 2
cmake --install '<build>'
```

For processing without CPHD, set both CPHD and image-formation options to `OFF`.
SICD and experimental backprojection default to `OFF`. With CPHD disabled its
headers and component are absent; requesting that component fails. Native
simulation libraries remain part of the SDK when orchestration is disabled.
Simulator-on builds preserve their separate native contracts and dependency
closure. The simulator's sealed plug-ins embed a configured absolute run path;
reconfigure for a new installation prefix before loading relocated plug-ins.
Checked processing libraries use relative run paths and are independently
relocatable.

Ordinary consumers use
`find_package(cuRF CONFIG REQUIRED COMPONENTS processing)` and link
`cuRF::processing`. Add component `cphd` and target `cuRF::cphd` for CPHD.
Opt into component/target `matx` for MatX producers; use matching dependencies
throughout the application. The CUDA Toolkit is required for package discovery
even for ordinary C/C++ consumers. The
[installed public example](../../examples/synthetic-aperture-radar/image_formation/README.md#build)
documents the independent application build and explicit data download.

## Ownership and compatibility

The application owns payloads, streams, events, output capacity and graph handles.
Descriptors and their shape/stride metadata are host-readable during each call;
payloads survive all queued GPU use and graph retirement. Observe asynchronous
completion and device status outputs separately from successful host submission.
Physical distances are metres, frequencies hertz, angles radians and times seconds
unless the operation explicitly states otherwise. Use the declared phase sign,
reference point and normalization consistently; no implicit scientific conversion
or host/device upload repairs incompatible inputs.

Prepare signatures eagerly and serialize retained owners. Contexts must outlive
cached plans and deferred cleanup. Follow the documented retirement/close sequence;
an allocation-node graph is not generically cloneable. Device reset, recycled
contexts, graph updates, concurrent use of shared preparation and actual hot
unmapping remain unsupported. A scratch pool's release threshold is not a live
memory limit. Allocation size depends on the chosen FFT, image and retained state;
the approximately 52 GB maximum-FFT stress profile is disabled.

The development ABI may change before release. Rebuild applications and plug-ins
after interface, option or toolchain changes. C callers compare the library's
bootstrap digest before accessing layouts; C++ wrappers check it automatically.
The current digest combines processing and enabled format C headers, so an I/O
feature change may change processing identity too. C linkage and SONAME major 1
do not promise binary compatibility or a frozen v1 API.

## Qualification and remaining work

Release qualification evidence covers clean source archives and dependency inputs,
installed and relocated
C11/C++20/CUDA-host and optional MatX consumers, independent numerical and CPHD
checks, graph lifetime tests and sanitizer outcomes. Historical ARM results are
identified separately from fresh candidate runs.

This source profile excludes binary SDK distribution, ABI freeze, arbitrary
bistatic autofocus, universal CPHD vendor conformance, external DEM integration,
SICD/NITF and HDF5 qualification, and performance guarantees across all backends
or platforms. Their broader implementation and qualification work continues
independently. Required Apache and third-party notices remain in the source and
installation. Repository hygiene checks establish file/notice presence and
reproducibility; they do not substitute for the separate distribution review.
