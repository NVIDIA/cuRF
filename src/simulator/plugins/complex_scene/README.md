<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# complex_scene

This directory builds `curf_complex_scene_plugin` in every build. With the OptiX headers it has every mechanism; without them it has the mesh model and `curf.complex_scene.table` (scatterer tables), and `stage/solvers_unavailable.cpp` stands in for the solver side so the PO, SBR, points and scene types refuse when created. Callable geometry, scattering, and tracer libraries are built under `src/simulation/complex_scene/`; `cuRF::complex_scene_mesh` there needs no OptiX.

## Layout

Local `plugin_entry.cpp` and `stage/` register the models and bind runtime slots. Mesh geometry, PO and SBR, tracing, materials, and carriers live in [callable complex-scene physics](../../../simulation/complex_scene). The shared mesh occlusion declaration is in [mesh_occlusion.hpp](../../../../include/curf/simulation/complex_scene/mesh_occlusion.hpp).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/complex_scene.md)
- [Complex-scene scattering](../../../../docs/explanation/simulation/physics/complex-scene-scattering.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
