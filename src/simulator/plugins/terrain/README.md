<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# terrain

This directory builds `curf_terrain_plugin` and its runtime adapters. Shared terrain physics builds under `src/simulation/terrain/`. Land reflectivity tables come from the static library in `src/simulation/land/`.

## Layout

Local `plugin_entry.cpp`, `model/`, `mechanism/`, and `placement/` contain the runtime adapters. `tools/` contains the layer preview script. Terrain generation, layers, surface physics, clutter kernels, and placement implementations live in [callable terrain physics](../../../simulation/terrain).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/terrain.md)
- [Terrain](../../../../docs/explanation/simulation/physics/terrain.md)
- [Land clutter](../../../../docs/explanation/simulation/physics/land-clutter.md)
