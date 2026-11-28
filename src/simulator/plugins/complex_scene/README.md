<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# complex_scene

This directory contains the mesh and point-target geometry model `curf.complex_scene.mesh` and
the scattering mechanisms that read it (point targets, physical optics, shooting-and-bouncing rays
and the scene-level ray tracer with a surface). It builds the plug-in `curf_complex_scene_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_complex_scene_plugin.so`, plug-in name
`curf.complex_scene`), and the static libraries `curf_complex_scene_core` and
`curf_complex_scene_trace`. The plug-in is built only when the OptiX 9.0 headers are found at
configure time; otherwise a mesh-occlusion stand-in is built instead.

## Layout

- `plugin_entry.cpp`: plug-in registration.
- `include/`: `<curf/simulation/complex_scene/mesh_occlusion.hpp>`, the mesh occlusion that other
  plug-ins link through `curf_complex_scene_trace`.
- `mesh/`: geometry types, mesh reading, materials, procedural meshes and tiling.
- `po/`: physical-optics and diffuse scattering.
- `sbr/`: shooting-and-bouncing-ray discovery, walk and evaluation.
- `trace/`: the OptiX ray tracer and its headers; `trace/unavailable/` is the stand-in.
- `surface/`: surface materials and sampling for the tracer, and the sea film table.
- `carriers/`: conversion to equivalent-point carriers.
- `stage/`: the model, the mechanisms, their schemas and the carrier checks.

## Documentation

- [Plug-in page](../../../../docs/plugins/complex_scene.md)
- [Complex-scene scattering](../../../../docs/physics/complex-scene-scattering.md)
- [Contracts](../../../../docs/contracts.md)
