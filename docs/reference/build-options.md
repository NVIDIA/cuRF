<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Build reference

Every CMake option and cache variable of the C++ SDK, the checks the
configure step makes, the optional parts and what turns them off, the install
layout and the developer targets. The short build recipe is in
[Build and install cuRF](../how-to/install/build-and-install.md); building a plug-in against an
installed SDK is in [Package and load a plug-in](../how-to/simulation/plugins/package-a-plugin.md).
Each refusal message quoted below appears at configure time.

## Options and cache variables

Configure with `cmake -S <repo> -B <build> ...`.

### SDK (`CMakeLists.txt`)

| Name | Type | Default | Effect | Defined in |
| --- | --- | --- | --- | --- |
| `CURF_CUDA_ARCHITECTURES` | STRING | `CMAKE_CUDA_ARCHITECTURES` if that is defined, else `80;86;87;89;90;100;120` | The CUDA architectures of the SDK and of every plug-in built against it. Copied into `CMAKE_CUDA_ARCHITECTURES`. Rules in [CUDA architectures](#cuda-architectures). | `CMakeLists.txt` |
| `CURF_BUILD_REVISION` | STRING | `unknown` | Source revision recorded in the build metadata and the configuration ID. Letters, digits, `.`, `_`, `+`, `-` only. | `CMakeLists.txt` |
| `CURF_SOURCE_URL` | STRING | empty | Web prefix for viewing a repository file at a revision, for example `https://github.com/<owner>/curf/blob`. The API reference main page and the installed Markdown link repository files as `<prefix>/<revision>/<path>`; when empty, those links become plain text. An `https://` URL without spaces, parentheses or a trailing `/`. | `CMakeLists.txt`, `cmake/cuRFApiDocs.cmake`, `cmake/core/InstallMarkdown.cmake.in` |
| `CURF_BUILD_TESTS` | BOOL (option) | value of `BUILD_TESTING` (`ON` unless set; `include(CTest)` defines it) | Adds the main test suite with `CURF_BUILD_SIMULATOR=ON`. | `CMakeLists.txt` |
| `CURF_BUILD_API_DOCS` | BOOL (option) | `OFF` | Adds the `curf-api-docs` target ([generate the API reference](#generate-the-api-reference)). The configure fails when Doxygen is not found. | `CMakeLists.txt`, `cmake/cuRFApiDocs.cmake` |
| `CURF_BUILD_SIMULATOR` | BOOL (option) | `ON` | Builds the configuration, scenario and runtime libraries, the plug-ins, `curf::Simulator` and `curf-run`. `OFF` still builds the checked Core SDK and callable simulation libraries and registers none of the simulator tests; the `dsp_unification` and processing tests still follow their own options. | `CMakeLists.txt` |
| `CURF_BUILD_RECEIVER_HW` | BOOL (option) | `ON` | Builds the `receiver_hw` plug-in (STC, filter, ADC). `OFF` skips `src/simulator/plugins/receiver_hw`; its tests are then not registered, and the configure says so in a `-- Tests:` status line. | `CMakeLists.txt`, `src/simulator/plugins/CMakeLists.txt` |
| `CURF_OPTIX_INCLUDE_DIR` | PATH | `/opt/nvidia/OptiX-9.0.0/include` (the default search location) | OptiX 9.0 header directory for the `complex_scene` plug-in. See [Optional components](#optional-components). The environment variable of the same name is not read. | `src/simulation/complex_scene/CMakeLists.txt` |
| `CURF_CLANG_FORMAT`, `CURF_CLANG_TIDY` | FILEPATH (`find_program`) | first of `clang-format`, `clang-format-18` / `clang-tidy`, `clang-tidy-18` on `PATH` | Tools behind the [contributor quality targets](../../CONTRIBUTING.md#developer-targets). Not found: the target is not created. | `cmake/cuRFQuality.cmake` |

Plug-in selection has no other switch: every directory listed in
`src/simulator/plugins/CMakeLists.txt` is built when the simulator is enabled, except `receiver_hw`
(`CURF_BUILD_RECEIVER_HW`). Without the OptiX headers `complex_scene` is built without its
ray-traced solvers ([optional components](#optional-components)). Older
switches of the form `CURF_BUILD_<plug-in>` do not exist.

### Core (`cmake/cuRFCore.cmake`)

| Name | Type | Default | Effect |
| --- | --- | --- | --- |
| `CURF_BUILD_CPHD` | BOOL (option) | `OFF` | Builds native bounded CPHD read and write. |
| `CURF_BUILD_SICD` | BOOL (option) | `OFF` | Builds bounded SICD/NITF read/write and metadata authoring; requires private tinyxml2 11.0.0. Separate from the initial SAR source profile. |
| `CURF_BUILD_EXPERIMENTAL_BACKPROJECTION` | BOOL (option) | `OFF` | Enables the two experimental midpoint routes documented in the backprojection guide. Disabled in the bounded SAR source profile. |
| `CURF_BUILD_IMAGE_FORMATION` | BOOL (option) | `OFF` | Builds the CPHD image-formation example; needs `CURF_BUILD_CPHD=ON` (otherwise the configure fails with `The image-formation example needs CURF_BUILD_CPHD=ON.`). |
| `CURF_BUILD_CORE_TESTS` | BOOL (option) | `OFF` | Builds the focused C and DLPack processing tests. |
| `CURF_BUILD_BENCHMARKS` | BOOL (option) | `OFF` | Builds the SAR diagnostic benchmarks. |

### Standard CMake variables the SDK reads

| Name | Use |
| --- | --- |
| `CMAKE_PREFIX_PATH` | Must include the directory that holds CCCL and MatX (and any other dependency not in a system location). The variable can also come from the environment. |
| `CMAKE_INSTALL_PREFIX` | Install root; also the absolute `RUNPATH` written into the shipped plug-ins (`<prefix>/lib`). |
| `CMAKE_BUILD_TYPE` | Ordinary CMake meaning; the SDK sets none. |
| `CMAKE_CXX_COMPILER` | Must be GCC 13.x. |
| `CMAKE_CUDA_HOST_COMPILER`, environment `CUDAHOSTCXX` | nvcc's host compiler; must be GCC 13.x. |
| `CMAKE_CXX_STANDARD`, `CMAKE_CUDA_STANDARD` | Optional; values below 20 are refused. |
| `CMAKE_CXX_FLAGS`, `CMAKE_CUDA_FLAGS` | Checked for an old libstdc++ ABI, 64-bit MatX indices and fast-math (see below). Their per-configuration variants are checked for fast-math only. |
| `CMAKE_EXPORT_COMPILE_COMMANDS` | Needed by `curf-tidy-check` and `curf-auto-check`. |
| `CMAKE_CUDA_RUNTIME_LIBRARY` | Set to `Shared` by the SDK: one CUDA runtime per process. |

### Test configuration

`CURF_BUILD_STRESS_TESTING` opts into the large processing stress cases.
`CURF_CPHD_INTEROP_PYTHON` selects a Python interpreter with independent CPHD tools.
SICD interoperability uses `CURF_SICD_INTEROP_PYTHON`, `CURF_SICD_MONO_XML`, and
`CURF_SICD_BISTATIC_XML` with the pinned tools and independent metadata fixtures.

## CUDA architectures

`curf_validate_architectures` (`cmake/cuRFToolchain.cmake`) checks
every entry of `CURF_CUDA_ARCHITECTURES`:

- Each entry is a number with an optional `-real` or `-virtual` suffix
  (`^([0-9]+)(-real|-virtual)?$`).
- The number is at least 80 (Ampere).
- The list is not empty.

| Value | Result |
| --- | --- |
| `90`, `87;90;100`, `90-real;90-virtual` | accepted |
| `native` (also through `-DCMAKE_CUDA_ARCHITECTURES=native`), `all` | `cuRF CUDA architecture 'native' is not an explicit numeric target. Use a list such as 87;90;100. native, all, all-major, and OFF are not SDK targets.` |
| `75` | `cuRF requires Ampere or newer (sm_80+); found '75'.` |
| empty | `cuRF requires a nonempty explicit CUDA architecture list.` |

Compiling for a target does not test it on that hardware.
The list is recorded in the build metadata (`CURF_SDK_CUDA_ARCHITECTURES`)
and exported to the package; `curf_add_plugin` compiles every plug-in for
exactly this list, and the loader refuses a plug-in that lacks one of the SDK's
architectures. Building for a single architecture (for example `90`) shortens
the build and limits the SDK and its plug-ins to that GPU generation.

## Compiler and flag checks

All of these fail the configure with exit status 1. Use a separate build
directory for each configuration: a failed configure leaves its cache behind.

| Condition | Message | Checked by |
| --- | --- | --- |
| CMake older than 3.30 | The SDK configure stops at `cmake_minimum_required(VERSION 3.30)` in `CMakeLists.txt` with CMake's own message, before any cuRF check. A package consumer gets `cuRF requires CMake 3.30 or newer.` from `find_package(cuRF)`. | `CMakeLists.txt`; `curf_validate_cxx_toolchain` for consumers |
| `CMAKE_CXX_STANDARD` below 20 | `cuRF requires C++20 or newer; requested 17.` | `curf_validate_cxx_toolchain` |
| `CMAKE_CUDA_STANDARD` below 20 | `cuRF requires CUDA C++20 or newer; requested 17.` | `curf_validate_cuda_toolchain` |
| C++ compiler not GCC 13.x | `cuRF's supported SDK ABI requires GCC 13.x; found <id> <version>.` | `curf_validate_cxx_toolchain` |
| CUDA compiler not nvcc 13.x | `cuRF requires nvcc 13.x; found <id> <version>.` | `curf_validate_cuda_toolchain` |
| nvcc's actual host compiler not GCC 13.x | `cuRF requires nvcc's actual host compiler to be GCC 13.x. Set CMAKE_CUDA_HOST_COMPILER to the supported GCC compiler before enabling CUDA. See CMakeFiles/CMakeConfigureLog.yaml.` | `curf_validate_cuda_toolchain`: a CUDA compile probe (`CURF_CUDA_HOST_GCC_13`) that fails unless `__GNUC__` is 13 and `__clang__` is undefined. Reproduced with `CUDAHOSTCXX=clang++-18`. |
| `_GLIBCXX_USE_CXX11_ABI=0` in `CMAKE_CXX_FLAGS` or `CMAKE_CUDA_FLAGS` | `cuRF requires _GLIBCXX_USE_CXX11_ABI=1; <variable> selects ABI 0.` with `<variable>` the flags variable that holds it | `curf_validate_cxx_toolchain` |
| `MATX_INDEX_32_BIT` defined in those flags | `cuRF requires 64-bit MatX indices; <variable> defines MATX_INDEX_32_BIT.` | `curf_validate_cxx_toolchain` |
| `-ffast-math`, `-Ofast`, `-use_fast_math` or `--use_fast_math` in `CMAKE_CXX_FLAGS`, `CMAKE_CUDA_FLAGS` or a per-configuration variant | `cuRF::strict_math rejects fast-math in <variable>.` (for example `CMAKE_CXX_FLAGS_RELEASE`) | `src/common/strict_math/CMakeLists.txt` |
| CUDA Toolkit not 13.x | `cuRF requires CUDA Toolkit 13.x; found <version>.` | `CMakeLists.txt` |
| `CURF_BUILD_REVISION` with another character (for example `a/b`) | `CURF_BUILD_REVISION must contain only letters, digits, '.', '_', '+', or '-'.` | `CMakeLists.txt` |
| `CURF_SOURCE_URL` not empty and not an `https://` URL, or ending in `/` | `CURF_SOURCE_URL must be an https:// URL without spaces, parentheses, or a trailing '/'.` | `CMakeLists.txt` |

The host-compiler probe tests the compiler nvcc actually invokes, which can
differ from `CMAKE_CXX_COMPILER`. In an environment that sets `CUDAHOSTCXX`
(for example to `g++-13`), CMake used that value even when
`-DCMAKE_CUDA_HOST_COMPILER=clang++-18` was also given, and the
configure passed with GCC 13 as the host compiler; check
`CMakeFiles/CMakeConfigureLog.yaml` for the `-ccbin` actually used.

The configure check is the protection against fast-math. It runs only when
the SDK itself is configured; the installed package configuration does not
repeat it. A plug-in project is covered for the other settings by the header
checks of `<curf/sdk/build_config.hpp>`
([Common API](simulation/common-api.md#build-identity)).

## Dependency checks

| Dependency | Requirement | Where |
| --- | --- | --- |
| CUDA Toolkit | `find_package(CUDAToolkit 13.0 REQUIRED)`, major exactly 13 | `CMakeLists.txt` |
| CCCL | `find_package(CCCL 3.3.4 EXACT REQUIRED CONFIG)`, target `CCCL::CCCL` | `CMakeLists.txt` |
| MatX | `find_package(MatX 1.1.0 EXACT REQUIRED CONFIG)`, target `matx::matx` | `CMakeLists.txt` |
| CCCL headers | header probe, below | `cmake/cuRFDependencies.cmake` |
| spdlog | `find_package(... CONFIG REQUIRED)` | `src/common/CMakeLists.txt` |
| yaml-cpp | 0.8 or newer, with the Simulation runtime | `src/simulator/config/CMakeLists.txt` |
| OpenSSL | 3 or newer, `Crypto` component, with the Simulation runtime | `src/simulator/runtime/CMakeLists.txt` |
| tinyxml2 | Exactly 11.0.0 with CPHD or SICD | `cmake/cuRFCore.cmake` |
| Threads | required | `cuRF::common`, `cuRF::core`, simulator executor |
| Python 3 interpreter | with the SDK, Core, or benchmark test options | `tests/*/CMakeLists.txt` |

**CCCL header probe.** `curf_validate_cccl_headers` builds the small
project in `cmake/cccl_probe/` with `try_compile`, using the same
compiler, flags, `CMAKE_PREFIX_PATH`, `MatX_DIR` and `CCCL_DIR` and the
same link order as `cuRF::common` (`CUDA::cudart`, `matx::matx`,
`CCCL::CCCL`). Its source fails unless the headers that actually win the
include search report CCCL, libcu++, Thrust and CUB 3.3.4. This catches an
older CCCL whose include directory (for example one bundled with MatX or the
CUDA Toolkit) shadows the selected package. It also requires active MatX 1.1.0
headers, 64-bit MatX indices and `MATX_DISABLE_CUB_CACHE`, the prerequisite for
the imported normalization capture qualification. On failure:

```text
cuRF requires matching CCCL/libcu++/Thrust/CUB 3.3.4 and MatX 1.1.0 active headers,
64-bit MatX indices, and MATX_DISABLE_CUB_CACHE enabled for qualified normalization capture.
Supply MatX 1.1.0 and CCCL 3.3.4 packages from the same dependency prefix; remove older
include paths that shadow them. See <build>/cuRFCCCLHeaders.log and
CMakeFiles/CMakeConfigureLog.yaml.
```

The probe output is always written to `<build>/cuRFCCCLHeaders.log`. The
installed package runs the same probe for native-component consumers
(`cuRFConfig.cmake`). Core-only discovery keeps MatX and CCCL optional.

## Optional components

| Component | Built when | Without it |
| --- | --- | --- |
| `complex_scene` tracer and solvers (PO, SBR, scene) | `<CURF_OPTIX_INCLUDE_DIR>/optix.h` exists | The configure prints `complex_scene: <dir>/optix.h not found; the PO, SBR and scene solvers are not built (the plug-in keeps meshes and scatterer tables), mesh occlusion is the stub.` and continues. The `complex_scene` plug-in is still built from `cuRF::complex_scene_mesh`: the mesh model and `curf.complex_scene.table` (scatterer tables) run, and creating `curf.complex_scene.po`, `.sbr`, `.points` or `.scene_sbr` fails ("curf.complex_scene.sbr needs an SDK built with the OptiX headers; without them only curf.complex_scene.table (scatterer tables) runs"). `curf-bake-scatterers` is not built. `cuRF::complex_scene_trace` is a stand-in library whose mesh check works and whose device calls return `not_supported`; the plug-ins that link it (`sea_clutter` and `terrain`) still build, and binding a mesh in the `hulls` slot of `curf.sea_clutter.ocean` or the `meshes` slot of `curf.terrain.clutter` is refused ("... need the complex-scene tracer, which this build lacks (no OptiX)"). `curf::Simulator` runs table meshes and refuses any other mesh, a mesh scene, a sea hull and a wake vessel with `not_supported` (at `meshes`, `mesh_scene`, `sea.hulls`, `wakes.vessels`); a wake without vessels still runs. The `complex_scene.*` tests, every `simulator.meshes.*` test but `simulator.meshes.refusals`, `simulator.meshes.tables`, `simulator.meshes.table_routes` and `simulator.meshes.table_coverage`, and every `simulator.wakes.*` test but `simulator.wakes.none` and `simulator.wakes.refusals` are not registered ([testing guide](../../tests/README.md#optional-components)). |
| `receiver_hw` plug-in | `CURF_BUILD_RECEIVER_HW=ON` (default) | `libcurf_receiver_hw_plugin.so` is not built or installed; nothing else links it. The `receiver_hw.*` tests and `physics.pipeline.receiver_hw` are not registered. |
| Main SDK tests | `CURF_BUILD_TESTS=ON` and `CURF_BUILD_SIMULATOR=ON` | The install has no `lib/acceptance`, `lib/curf/test-plugins` or `lib/curf/test-bin`. |
| Quality targets | `clang-format` / `clang-tidy` found | The target is not created. |

The OptiX device programs are compiled to OptiX IR for the lowest architecture
in the list; the configure fails if the list has no numeric entry.

## Build metadata

`include/curf/sdk/build_config.hpp.in` is configured into
`src/common/include/curf/sdk/build_config.hpp` under `<build>` and installed. The
configuration ID is the SHA-256 of
`<version>|nativeabi<abi>|<revision>|<CUDA version>|<compiler id>|<compiler version>|<architectures>|<MatX>|<CCCL>|index64|cxx11abi1`
(`CURF_SDK_CONFIG_ID_INPUT`). It changes with any of these inputs, not with
the binary. The SDK version is 0.1.0 and the native ABI major is 1
(`CURF_SDK_ABI_MAJOR`). The shared libraries use the SDK version and ABI major,
as in `libcurf_core.so.0.1.0` with SONAME `libcurf_core.so.1`. A plug-in must
be built against an SDK with the same configuration ID, so a
change of revision, toolchain, architecture list or dependency version needs a
rebuild of every plug-in. The macros are listed in
[Common API](simulation/common-api.md#build-identity).

## Install layout

`cmake --install <build>` writes, under `CMAKE_INSTALL_PREFIX` (GNU install
directories, `lib` below meaning `CMAKE_INSTALL_LIBDIR`):

| Availability | Installed artifacts |
| --- | --- |
| All builds | Checked `libcurf_core.so`, native infrastructure `libcurf_common.so`, callable domain libraries including `libcurf_io.so` and native SAR helpers such as `libcurf_sar.so`, `include/curf/`, `include/dlpack/dlpack.h`, the `lib/cmake/cuRF/` package, and `share/curf/` Markdown, skills, licenses, and build metadata; `bin/curf-bake-scatterers` in a build with the OptiX headers |
| `CURF_BUILD_SIMULATOR=ON` | `bin/curf-run`, `libcurf_simulator.so`, the config, scenario, runtime, and adapter libraries, and `lib/curf/plugins/` |
| Simulator and `CURF_BUILD_TESTS=ON` | Acceptance fixture libraries and `lib/curf/test-plugins/` and `lib/curf/test-bin/` |
| `CURF_BUILD_CPHD=ON` | `libcurf_cphd.so`, CPHD headers, and the image-formation example under `share/curf/examples/` |
| `CURF_BUILD_SICD=ON` | `libcurf_sicd.so`, SICD headers, and the SICD example under `share/curf/examples/` |

The shipped plug-ins carry the absolute `RUNPATH` `<prefix>/lib`, fixed at
configure time. With `CURF_BUILD_SIMULATOR` on,
`cmake --install <build> --prefix <other>` warns and then installs. When
a plug-in at the alternate prefix loads, it can use libraries from the
configured prefix while the runner uses libraries from the alternate prefix.
The plug-in can fail to load if its dependencies are absent from the configured
prefix. Configure a separate build with `-DCMAKE_INSTALL_PREFIX=<other>` for an
independent SDK install. A relative `--prefix` is resolved from the directory
where `cmake --install` runs. Without the simulator no plug-ins are built and
the prefix is not checked. SDK configuration performs no `nvidia-smi` query
and downloads nothing.

## Package consumers

`find_package(cuRF <version> CONFIG REQUIRED COMPONENTS ...)` against an
installed SDK:

- The version file uses `SameMinorVersion`: with SDK 0.1.0, a request for
  `0.1` or `0.1.0` is accepted. Requests for `0.0`, `0.2`, `1.0`, or a higher
  patch version are incompatible.
- All installed components require a CUDA Toolkit 13.x package. The checked
  `core`, `signal`, `cphd`, `sicd`, `curf` and `bootstrap` components
  do not request MatX or CCCL development packages. The optional `matx`
  adapter requests both.
- Native components apply the C++ toolchain, ABI, and dependency checks above.
  Requesting no components selects native dependency discovery.
- The package exports the SDK version, ABI major, compiler, CUDA architectures,
  source revision, configuration ID, and install library directory. A package
  with `cuRF::runtime` also defines `curf_add_plugin`. A project with CUDA
  enabled runs the host compiler checks when it calls that helper.

## Generate the API reference

Enable `CURF_BUILD_API_DOCS=ON` and build `curf-api-docs`. The target writes HTML to `<build>/api-docs/html`, with [API reference](api/index.md) as its main page; the page per header is the reference of the declarations described in [Common API](simulation/common-api.md) and [Data contracts](simulation/contracts.md). Any Doxygen warning fails the target. Tested with Doxygen 1.9.8.
