<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Runtime

This directory contains the part of the SDK that turns a pipeline configuration into a running
pipeline: the plug-in loader, the stage and model registry, the composer, the executor and the
session. It builds the shared library `curf_runtime` (target `cuRF::runtime`), installed as
`<install-prefix>/lib/libcurf_runtime.so`. Plug-ins link it through the `curf_add_plugin`
helper. `curf-run` and the C++ API (`Session`, `configure_yaml`) use it to compose, prepare and
run a pipeline.

## Layout

- `include/curf/runtime/`: public headers (`registry.hpp`, `plugin.hpp`, `composer.hpp`, `executor.hpp`, `session.hpp`, `planning.hpp`, `run_context.hpp`).
- `loader/`: plug-in file checks, manifest check and registration.
- `registry/`: registered stage and model types, looked up by type name.
- `composer/`: pipeline configuration parsing, slot binding, capacity and layout, run context and sessions.
- `executor/`: block scheduling, streams, memory planning and output ownership.

## Documentation

- [Architecture](../../../docs/architecture.md): composition, preparation, execution, memory plan and sessions.
- [Conventions](../../../docs/conventions.md)
- [Contracts](../../../docs/contracts.md)
- [Scenario and pipeline reference](../../../docs/scenario-reference.md)
- [Plug-in packaging](../../../docs/extending/plugin-packaging.md): what the loader checks.
- [Stage author guide](../../../docs/extending/stage-author-guide.md)
- [Model author guide](../../../docs/extending/model-author-guide.md)
