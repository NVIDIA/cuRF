<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Build and install cuRF

Use this guide to build and install cuRF. Choose whether to include the Simulation runtime.
Start in the [development container](use-the-container.md) or
[prepare the source dependencies](#requirements) on your machine.

Source builds require GCC 13, MatX 1.1.0 with 64-bit indices and
`MATX_DISABLE_CUB_CACHE=ON`, CCCL 3.3.4, and spdlog even with
`CURF_BUILD_SIMULATOR=OFF`. An application linking only to the installed
`cuRF::core` target needs the CUDA Toolkit for CMake discovery.

Use separate build directories and install prefixes for each configuration.

## Configure, build and install

From the checkout root, set the dependency prefix for your machine and the desired install path.

```bash
deps_prefix=/opt/curf/deps
gpu_arch=90  # Use the compute capability of your target GPU.
install_prefix="$PWD/build/install"
revision=$(git rev-parse HEAD 2>/dev/null || printf unknown)
cmake -S . -B build/sdk -G Ninja \
  -DCURF_CUDA_ARCHITECTURES="$gpu_arch" \
  -DCURF_BUILD_TESTS=OFF -DCURF_BUILD_SIMULATOR=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$deps_prefix" \
  -DCMAKE_INSTALL_PREFIX="$install_prefix" \
  -DCURF_BUILD_REVISION="$revision"
cmake --build build/sdk
cmake --install build/sdk
```

On bare-metal Linux where GCC 13 is not the default, add
`-DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13` to the cuRF
and MatX configure commands. Use a fresh build directory when changing compilers.

For a Core SDK build without the runtime, set `CURF_BUILD_SIMULATOR=OFF`.
Enable `CURF_BUILD_CPHD` for the [CPHD imaging tutorial](../../tutorials/core/first-sar-image.md).
The [build options](../../reference/build-options.md) describe dependency checks and
the [install layout](../../reference/build-options.md#install-layout).

## Run what you installed

`curf-run` finds the SDK libraries through its run path. The CUDA runtime
libraries and the dependency libraries (`$deps_prefix/lib`, and the system
libraries for spdlog and yaml-cpp) must be on the dynamic loader's search path,
for example through `LD_LIBRARY_PATH`. The development container sets this up.

The runner uses CUDA logical device 0. Select the physical GPU before the
process starts, for example with `CUDA_VISIBLE_DEVICES`.

## Check the Core SDK

Create a scratch directory with these files. This check links the checked C library
and prints its installed contract digest. It works with CPHD disabled and needs no GPU.

```cmake
cmake_minimum_required(VERSION 3.30)
project(curf_check LANGUAGES C)
find_package(cuRF CONFIG REQUIRED COMPONENTS core)
add_executable(curf_check main.c)
target_link_libraries(curf_check PRIVATE cuRF::core)
```

```c
#include <curf/abi.h>
#include <stdio.h>

int main(void) {
  return puts(curf_contract_digest()) == EOF;
}
```

Save those files as `CMakeLists.txt` and `main.c`. Set `sdk` to the cuRF
install directory, then configure and run:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$sdk"
cmake --build build
build/curf_check
```

[Pass your own GPU data](../core/pass-your-own-data.md) to verify GPU
processing with CUDA and the installed SDK. With CPHD enabled, you can also
[form your first SAR image](../../tutorials/core/first-sar-image.md).

## Check Simulation

If you enabled the simulator, run `"$install_prefix/bin/curf-run" --help`
and continue with [your first scenario](../../tutorials/simulation/first-scenario.md)
to validate and run a scenario with the installed plug-ins.


## Requirements

| Requirement | Version | Where it is checked |
|---|---|---|
| Operating system | Linux, x86-64 or aarch64 | `src/simulator/runtime/loader/loader.cpp` (the loader rejects other machines) |
| NVIDIA GPU and driver | compute capability 8.0 or newer and a CUDA 13-compatible driver | `cmake/cuRFToolchain.cmake` rejects any architecture below `80` |
| CUDA Toolkit | 13.x, at least 13.0 | `CMakeLists.txt` (`find_package(CUDAToolkit 13.0)`, major must be 13) |
| C++ compiler | GCC 13.x, also as the nvcc host compiler | `cuRFToolchain.cmake` (compiler probe) |
| CMake | 3.30 or newer | `cmake_minimum_required(VERSION 3.30)` in `CMakeLists.txt` for the SDK configure; `cuRFToolchain.cmake` for a project that consumes the installed package |
| CCCL | exactly 3.3.4 | `find_package(CCCL 3.3.4 EXACT)` |
| MatX | exactly 1.1.0, 64-bit indices, `MATX_DISABLE_CUB_CACHE` enabled | `find_package(MatX 1.1.0 EXACT)` and the dependency header probe |
| spdlog, yaml-cpp (0.8 or newer), OpenSSL (3 or newer, crypto library) | | `common`, `config`, `runtime` |
| OptiX 9.0 headers | optional | `src/simulation/complex_scene/CMakeLists.txt` (`CURF_OPTIX_INCLUDE_DIR`) |

CMake finds CCCL and MatX through their package configurations; both must come
from the same CCCL 3.3.4 installation, and a header probe at configure time
rejects an older CCCL that an include path would shadow. The build does not
download anything and does not need Python. Python 3 (NumPy, SciPy, PyYAML, pytest) is needed
only to run the SDK's own tests and the example scripts.

The probe also requires MatX's exported target to enable `MATX_DISABLE_CUB_CACHE`;
the imported normalization capture qualification depends on that setting.

OptiX 9.0 requires an R570 or newer driver, including the R580 stack shipped on DGX Spark.
See [NVIDIA's OptiX 9.0 release](https://github.com/NVIDIA/optix-dev/releases/tag/v9.0.0).
FD SAR checks the host's strict binary64 environment on both x86-64 (MXCSR) and
ARM64 (FPCR). Round to nearest and gradual underflow are required; the library
refuses incompatible settings rather than changing them. See the
[ARM SAR qualification](../../explanation/simulation/validation.md#arm64-sar-compatibility) for evidence and limits.

## Install the distribution packages

spdlog, yaml-cpp and OpenSSL come from the distribution's development packages (on Ubuntu 24.04:
`libspdlog-dev`, `libyaml-cpp-dev`, `libssl-dev`), as do GCC 13 and Ninja. Install the CUDA
Toolkit 13 and a CMake of at least 3.30 from NVIDIA and Kitware if the distribution's are older.

## Build CCCL and MatX

CCCL and MatX are built from their public sources and installed into one prefix, which
becomes `<deps-prefix>`:

| Package | Source | Notes |
|---|---|---|
| CCCL 3.3.4 | <https://github.com/NVIDIA/cccl>, tag `v3.3.4` | Header-only. Install it first. |
| MatX 1.1.0 | <https://github.com/NVIDIA/MatX>, tag `v1.1.0` | Needs 64-bit indices and the CCCL above in place of the CCCL version it fetches by default. Its configure downloads rapids-cmake. |
| tinyxml2 (optional) | exactly 11.0.0 with position-independent code | required by the CPHD and SICD options |
| OptiX 9.0 headers (optional) | <https://github.com/NVIDIA/optix-dev>, tag `v9.0.0` | Headers only; point `CURF_OPTIX_INCLUDE_DIR` at the `include` directory. |

With the CCCL and MatX sources unpacked in `cccl/` and `MatX/` and GCC 13 as the compiler:

```bash
deps_prefix="$PWD/deps"
gpu_arch=90  # Choose the architecture for your GPU.
cmake -S cccl -B build-cccl -G Ninja \
  -DCMAKE_INSTALL_PREFIX="$deps_prefix" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCCCL_ENABLE_INSTALL_RULES=ON -DCCCL_ENABLE_TESTING=OFF
cmake --install build-cccl

cat > cccl-override.json <<'JSON'
{"packages": {"CCCL": {"version": "3.3.4", "git_shallow": false,
  "git_url": "https://github.com/NVIDIA/cccl.git", "git_tag": "v3.3.4"}}}
JSON
cmake -S MatX -B build-matx -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$deps_prefix" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_PREFIX_PATH="$deps_prefix" -DCMAKE_CUDA_ARCHITECTURES="$gpu_arch" \
  -DMATX_BUILD_32_BIT=OFF -DMATX_DISABLE_CUB_CACHE=ON -DMATX_NVTX_FLAGS=ON \
  -DMATX_BUILD_EXAMPLES=OFF -DMATX_BUILD_TESTS=OFF \
  -DMATX_BUILD_BENCHMARKS=OFF -DMATX_BUILD_DOCS=OFF \
  -DRAPIDS_CMAKE_CPM_OVERRIDE_VERSION_FILE="$PWD/cccl-override.json"
cmake --install build-matx
```

**cuRF's configure needs `<deps-prefix>` on `CMAKE_PREFIX_PATH`.** The cache variable or the
environment variable of that name both work; with neither, `find_package(CCCL ...)` fails.

## Add tinyxml2 for CPHD or SICD

With the [tinyxml2 11.0.0 source](https://github.com/leethomason/tinyxml2/tree/11.0.0) unpacked in `tinyxml2/`, install it into the same
prefix. The development container uses a static position-independent build.

```bash
cmake -S tinyxml2 -B build-tinyxml2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$deps_prefix" -DCMAKE_INSTALL_LIBDIR=lib \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -Dtinyxml2_BUILD_TESTING=OFF
cmake --build build-tinyxml2
cmake --install build-tinyxml2
```

If you use a shared tinyxml2 build, include its library directory on
`LD_LIBRARY_PATH` when building and running consumers.

## Add the OptiX headers (optional)

Without the OptiX 9.0 headers (the default search location, the default of
`CURF_OPTIX_INCLUDE_DIR`, is `/opt/nvidia/OptiX-9.0.0/include`) the configure continues. The
`complex_scene` plug-in is still built, but only scatterer tables (`method: table`) run: they need
no ray tracing. Its PO, SBR, scene and points mechanisms are refused when a pipeline creates
them, and baking a table needs the OptiX build. The mesh occlusion that the `sea_clutter` and
`terrain` plug-ins link is a stand-in whose device calls report "not supported": binding a mesh in
the `hulls` slot of `curf.sea_clutter.ocean` or the `meshes` slot of `curf.terrain.clutter` is
then refused. Pass `-DCURF_OPTIX_INCLUDE_DIR=/path/to/include` at configure time. CMake reads
this setting from the cache.
