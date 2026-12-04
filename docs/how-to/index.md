<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# How-to guides

Each guide gives the steps for one task. They assume you know what you want to do; the
[tutorials](../tutorials/index.md) are the place to start if you do not.

## Install

- [Build in the development container](install/use-the-container.md): build the image that holds
  every dependency, and work in it.
- [Build and install cuRF](install/build-and-install.md): configure, build, and install either SDK configuration.
- [Use cuRF from a CMake project](install/use-from-cmake.md): link your own program against
  the installed SDK.

## Examples

- [Examples](examples/index.md) for both components.

## Simulation

- [Embed the simulator in a C++ program](simulation/embed-the-simulator.md): pulse-Doppler, SAR
  and FMCW simulation with `curf::Simulator`, updating the scene between dwells.
- [Configure a pipeline from code](simulation/pipeline-from-code.md): build a pipeline and its
  run context in C++ without YAML.
- [Bake a scatterer table](simulation/bake-a-scatterer-table.md): turn a mesh into baked
  scattering centers and use them as a pulse-Doppler target.
- [Troubleshoot a simulation run](simulation/troubleshoot.md).

### Plug-ins

- [Write a stage](simulation/plugins/write-a-stage.md): write, register, test and substitute a
  stage.
- [Write a model](simulation/plugins/write-a-model.md): write and register a model and bind it
  to a slot of a shipped stage.
- [Package and load a plug-in](simulation/plugins/package-a-plugin.md): build a plug-in against
  the installed SDK, and what the loader checks.
- [Support collection re-arm](simulation/plugins/support-rearm.md): what a stage or model
  implements to follow a re-arm to the next dwell.

## Core SDK

- [Core guides](core/index.md) for application-owned data, signal processing, and file workflows.
