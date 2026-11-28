<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Core

This directory contains the types and resources that every other part of the SDK uses: scalar and
tensor types, memory pools and allocation leases, CUDA stream and event owners, completion
tracking, status codes, random number generation, diagnostics and the SDK version and build
metadata. It builds the shared library `curf_core` (target `cuRF::core`), installed as
`<install-prefix>/lib/libcurf_core.so`. `curf::sdk::version()` and
`curf::sdk::build_config_id()` in `<curf/sdk/version.hpp>` report the version and build
configuration.

## Layout

- `include/curf/core/`: public headers (`types.hpp`, `tensor.hpp`, `allocator.hpp`, `completion.hpp`, `stream_pool.hpp`, `status.hpp`, `rng.hpp`, `matx.hpp`).
- `include/curf/sdk/`: `version.hpp` and the template of the generated `build_config.hpp`.
- `src/`: implementation of the library.
- `strict_math/`: build target that applies strict floating-point compile options (`cuRF::strict_math`).

## Documentation

- [Architecture](../../docs/architecture.md)
- [Conventions](../../docs/conventions.md): units and array layouts.
- [Contracts](../../docs/contracts.md)
- [Plug-in packaging](../../docs/extending/plugin-packaging.md): the `curf_add_plugin` helper and the build metadata.
- [Getting started](../../docs/getting-started.md): build options.
