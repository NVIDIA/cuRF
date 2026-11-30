<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Architecture and choosing an interface

cuRF ships one CMake package for two product areas: Core SDK and Simulation.
The [callable API map](../reference/api/callable-domains.md) lists their public
targets, headers, and capability boundaries.

```mermaid
flowchart LR
    A[Application-owned radar samples] --> P[Core SDK]
    P --> O[Range-Doppler, detections, angles, or images]
    C[Scenario or C++ configuration] --> R[Optional simulator runtime]
    N[C++ application] --> S[Callable simulation physics]
    R --> S
    S --> I[Simulated IQ and collection metadata]
    R -->|Stages that call shared processing operations| P
    I -->|When the application supplies the samples and metadata| P
```

## Core SDK

Core operates on caller-supplied tensors and CUDA streams. It provides common signal
processing operations through checked C11 entry points and C++20 wrappers. Applications
compose those operations and choose their inputs, axes, output storage, and completion
policy. CPHD and SICD add format-specific I/O. MatX is an optional way to supply tensor
arguments. Start with the [Core reference](../reference/core/index.md).

## Simulation

Simulation computes radar returns from geometry, scene, motion, waveform, propagation,
and receiver models. Its callable physics libraries underpin the optional runtime.
Native consumers can link `cuRF::simulation` directly. The separate
`cuRF::simulator` and `cuRF::runtime` targets require the runtime build.
The runtime composes stages and models, exposes the embedded C++ interface, and backs
`curf-run`. Pipeline stages can call Core SDK operations internally. The
[simulator architecture](simulation/architecture.md) describes composition and execution.

## Choose a Simulation entry point

| Entry point | Configuration | Execution and data |
| --- | --- | --- |
| [Scenario CLI](../tutorials/simulation/first-scenario.md) | Describe a radar and scene in YAML | `curf-run` expands the scenario into a pipeline, runs it, and writes configured outputs |
| [Pipeline API](../how-to/simulation/pipeline-from-code.md) | Supply a pipeline and run context as typed trees | Your C++ application controls composition, execution, and stage outputs |
| [Embedded simulator](../how-to/simulation/embed-the-simulator.md) | Configure `curf::sim::SimulatorConfig` in C++ | Your application collects and updates consecutive dwells and reads IQ from each |

The embedded API handles pipeline construction internally. Choose the pipeline
API when you need to specify stage connections or bind custom plug-ins directly.
All runtime entry points require `CURF_BUILD_SIMULATOR=ON`.

## Build and source boundaries

The default configure enables Simulation's runtime. Use `CURF_BUILD_SIMULATOR=OFF` to
build without its runtime, plug-ins, embedded target, and CLI. Callable simulation physics
still builds. In an installed application, select only the
[CMake components your program uses](../how-to/install/use-from-cmake.md).

| Source area | Responsibility |
| --- | --- |
| `include/curf/` | Installed C and C++ headers |
| `src/signal/`, `src/coordinates/`, `src/io/` | Signal operations, coordinate transforms, and radar data I/O |
| `src/simulation/` | Callable simulation physics and contracts |
| `src/simulator/`, `tools/curf_run/` | Runtime, configuration, embedded interface, plug-ins, and CLI |
| `src/common/` | Shared infrastructure such as memory, status, validation, and random numbers |
| `examples/`, `tests/`, `docs/` | Runnable examples, verification, and documentation |
