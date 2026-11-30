<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# complex_scene

This directory builds `curf_complex_scene_plugin` with OptiX headers. Callable geometry, scattering, and tracer libraries are built under `src/simulation/complex_scene/`.

## Layout

Local `plugin_entry.cpp` and `stage/` register the models and bind runtime slots. Mesh geometry, PO and SBR, tracing, materials, and carriers live in [callable complex-scene physics](../../../simulation/complex_scene). The shared mesh occlusion declaration is in [mesh_occlusion.hpp](../../../../include/curf/simulation/complex_scene/mesh_occlusion.hpp).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/complex_scene.md)
- [Complex-scene scattering](../../../../docs/explanation/simulation/physics/complex-scene-scattering.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
