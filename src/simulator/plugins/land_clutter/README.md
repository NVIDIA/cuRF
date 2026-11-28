<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# land_clutter

This directory contains the statistical ground-clutter model for pulse-Doppler and FMCW scenes. It
registers one scattering mechanism, `curf.land_clutter.clutter`, which lays a grid of scalar patches on
the plane `z = 0`. It builds the plug-in `curf_land_clutter_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_land_clutter_plugin.so`, plug-in name
`curf.land_clutter`) and the static library `curf_land_clutter_core`. The reflectivity tables
come from the shared library in `land_physics/`.

## Layout

- `clutter/`: regions, the patch lattice and the device field and kernels.
- `stage/`: the mechanism and its schema.
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/plugins/land_clutter.md)
- [Land clutter](../../../../docs/physics/land-clutter.md)
- [Terrain](../../../../docs/physics/terrain.md)
- [Land physics](../../../../docs/plugins/land_physics.md)
