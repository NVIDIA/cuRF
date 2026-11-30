<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scenario

This directory contains the scenario reader. It expands a scenario file (radar, scene, motion and
run settings, in YAML) into the pipeline configuration that the composer accepts, filling in the
stages and models for PD, FMCW and SAR cases, optional clutter and the execution settings. It
builds the shared library `curf_scenario` (target `cuRF::scenario`), installed as
`<install-prefix>/lib/libcurf_scenario.so`. The public entry point is
`<curf/simulator/scenario/scenario.hpp>`.

## Layout

- [`include/curf/simulator/scenario/`](../../../include/curf/simulator/scenario) at repository root: the public header `scenario.hpp`.
- `src/`: parsing and expansion, one file per section (`radar.cpp`, `pd.cpp`, `fmcw.cpp`, `sar.cpp`, `scene.cpp`, `clutter.cpp`, `execution.cpp`, `simulation.cpp`).

## Documentation

- [Scenario and pipeline reference](../../../docs/reference/simulation/scenario.md): every key.
- [Architecture](../../../docs/explanation/simulation/architecture.md): where expansion sits in the chain.
- [Conventions](../../../docs/reference/simulation/conventions.md): units and frames used by the keys.
- [Examples](../../../docs/how-to/examples/index.md): shipped scenarios.
- [Command-line reference](../../../docs/reference/simulation/cli.md)
