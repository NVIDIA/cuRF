<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Use cuRF from a CMake project

An installed cuRF is a CMake package. This guide links a program of your own against it:
one that embeds the simulator, calls the processing functions, or both. For a plug-in that
`curf-run` loads, see [Package and load a plug-in](../simulation/plugins/package-a-plugin.md),
which uses the same package.

## Point CMake at the install

Add the install prefix to `CMAKE_PREFIX_PATH` when you configure your project, next to the
prefix of the dependencies if they are not in a system location:

```bash
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH="<install-prefix>;<deps-prefix>"
```

In the development container the dependencies are already on `CMAKE_PREFIX_PATH`; add only the
install prefix.

## Ask for the components you use

Request only the components your program links; each one is an imported target
`cuRF::<component>`.

A program that embeds the simulator (`curf::Simulator`, see
[Embed the simulator](../simulation/embed-the-simulator.md)):

```cmake
cmake_minimum_required(VERSION 3.30)
project(my_simulation LANGUAGES CXX)

find_package(cuRF 0.1 CONFIG REQUIRED COMPONENTS simulator)
add_executable(my_simulation main.cpp)
target_link_libraries(my_simulation PRIVATE cuRF::simulator)
```

A program that calls the Core SDK (see the [Core reference](../../reference/core/index.md)):

```cmake
find_package(cuRF 0.1 CONFIG REQUIRED COMPONENTS core)
target_link_libraries(my_processing PRIVATE cuRF::core)
```

| Need | Components and targets |
|---|---|
| CPHD read and write | add `cphd` to both lists; the SDK must be built with `CURF_BUILD_CPHD=ON` |
| SICD read and write | `sicd`, built with `CURF_BUILD_SICD=ON` |
| MatX tensor arguments, if available | `OPTIONAL_COMPONENTS matx`, then check `cuRF_matx_FOUND` |
| Native streams, memory pools, or lease-backed tensors | `common` and `cuRF::common` |
| Simulation and Core together | `COMPONENTS simulator core`, as the [embedded simulator examples](../../../examples/simulation/embedded/README.md) do |

A Core-only consumer needs CUDA Toolkit 13.x but not MatX, CCCL or XML-parser development
packages. Asking for the simulator or other native domains, or calling `find_package(cuRF)`
without a component list, also requires GCC 13, C++20 and exactly MatX 1.1.0 and CCCL 3.3.4.
The [callable API map](../../reference/api/callable-domains.md) lists every component and the
headers it provides.

## What `find_package` checks

The [package consumer reference](../../reference/build-options.md#package-consumers)
describes version compatibility, dependency discovery, and build metadata.
`curf_add_plugin` is available with a simulator-enabled SDK.

## Upgrade from the pre-release Processing SDK

Install the renamed SDK into a clean prefix and rebuild applications and plug-ins
against it. The Core DSP library reuses the old native library’s SONAME,
`libcurf_core.so.1`. Update the component and link target together.

| Previous | Current |
| --- | --- |
| `processing` and `cuRF::processing` for the checked DSP API | `core` and `cuRF::core` |
| `core` and `cuRF::core` for native infrastructure | `common` and `cuRF::common` |

For direct library loading, use `libcurf_core.so` for checked DSP and
`libcurf_common.so` for native infrastructure. Use `CURF_BUILD_CORE_TESTS`
when configuring the SDK's focused test suite.

## Run your program

The SDK's shared libraries are under `<install-prefix>/lib`. Put that directory, the CUDA
libraries and the dependency libraries on the dynamic loader's path (for example
`LD_LIBRARY_PATH`), or give your executable a run path to it. As with `curf-run`, select the
GPU with `CUDA_VISIBLE_DEVICES` before the program starts.
