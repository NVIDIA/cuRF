<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# terrain

This directory contains the rural-terrain models for SAR: `curf.terrain.surface` (generated
elevation, land cover, canopy and soil layers), `curf.terrain.clutter` (the scattering
mechanism) and `curf.terrain.placement` (objects placed on the surface). It builds the plug-in
`curf_terrain_plugin` (`<install-prefix>/lib/curf/plugins/libcurf_terrain_plugin.so`,
plug-in name `curf.terrain`) and static libraries `curf_terrain_core`,
`curf_terrain_physics`, `curf_terrain_placement` and `curf_terrain_mechanism`. The
reflectivity tables come from the shared library in `land_physics/`.

## Layout

- `plugin_entry.cpp`: plug-in registration.
- `generator/`: GPU generation of elevation, land cover, vegetation, soil and water.
- `layers/`: the layer set, layer files and checks.
- `model/`: the surface model, its parameters and queries.
- `mechanism/`: the clutter mechanism, kernels and shadowing.
- `physics/`: sigma0 and surface scattering models.
- `placement/`: object placement on the terrain.
- `tools/`: `preview_layers.py`, a layer preview script.

## Documentation

- [Plug-in page](../../../../docs/plugins/terrain.md)
- [Terrain](../../../../docs/physics/terrain.md)
- [Land clutter](../../../../docs/physics/land-clutter.md)
