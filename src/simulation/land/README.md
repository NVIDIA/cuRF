<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# land_physics

This directory contains the land-clutter tables and rules that the `land_clutter` and `terrain`
plug-ins share: radar bands, terrain presets, reflectivity against grazing angle and the
Billingsley internal-motion law. It is not a plug-in. It builds the static library
`curf_land_physics` (target `cuRF::land_physics`), which is linked into those plug-ins and
is not installed.

## Layout

- [`include/curf/simulation/land/`](../../../include/curf/simulation/land) at repository root: headers of the shared tables and laws.
- `src/`: `bands.cpp`, `terrain_presets.cpp`, `reflectivity.cpp`, `internal_motion.cpp`.

## Documentation

- [Land clutter](../../../docs/explanation/simulation/physics/land-clutter.md)
- [Terrain](../../../docs/explanation/simulation/physics/terrain.md)
