<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# land_clutter

This directory builds `curf_land_clutter_plugin` and registers `curf.land_clutter.clutter`. The shared land reflectivity tables come from the static library in `src/simulation/land/`.

## Layout

Local `plugin_entry.cpp` and `stage/` provide the runtime mechanism and schema. The region field, patch lattice, and device kernels live in [callable land-clutter physics](../../../simulation/land_clutter). Shared land tables live in [simulation/land](../../../simulation/land).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/land_clutter.md)
- [Land clutter](../../../../docs/explanation/simulation/physics/land-clutter.md)
- [Terrain](../../../../docs/explanation/simulation/physics/terrain.md)
