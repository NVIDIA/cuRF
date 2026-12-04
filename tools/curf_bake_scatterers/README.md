<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# curf-bake-scatterers

This directory contains the source of the `curf-bake-scatterers` command. The CMake target is
`curf_bake_scatterers` and the installed executable is `<install-prefix>/bin/curf-bake-scatterers`.
The command bakes an OBJ mesh into a scattering-center table: for every bin of an azimuth/elevation
grid it runs the complex-scene PO (single bounce) and SBR (bounces 2 and up) solvers with a far
monostatic radar along the bin centre, merges the bin's centers into voxels and writes one table
file. It is built only when the complex-scene solvers are (the OptiX headers are present) and runs
on the current CUDA device (`CUDA_VISIBLE_DEVICES` selects it).

```bash
curf-bake-scatterers --obj truck.obj --frequency-hz 9.6e9 --max-bandwidth-hz 50e6 \
  --step-deg 1 --elevation-min-deg 0 --elevation-max-deg 30 --output truck.curfsct
```

`--help` lists every option, and the
[command reference](../../docs/reference/simulation/curf-bake-scatterers.md) describes each. On success it prints one JSON line with the bin, empty-bin and center
counts, the file size and the wall time.

## Voxel size

Each bin's centers are merged into voxels, exactly at the bake frequency and the bin centre. The
default voxel edge keeps the phase error of a merged center at most pi/4 both across the bin
(it depends on the frequency and the grid step) and across the band `--max-bandwidth-hz` (it is
at most c / (8 sqrt(3) B)); the bake's provenance records both limits. A `--voxel-size-m` above
either limit makes a smaller, coarser table: the bake goes ahead and prints a warning that its
returns may not be realistic across the band or within a bin.

Positions are stored in f32. A center's phase is corrected to its stored position, so the return
at the bake radar stays exact however far the mesh lies from the body origin; the shape itself is
resolved to about 1e-7 of that distance.

## Limits

- The solvers model co-polarization only: tables have S_hh and S_vv, and S_hv = 0. The provenance
  records `"cross_polarization": "not_modeled"`.
- Diffuse scattering is off; the mesh is in free space (no ground or sea).
- Coverage near the poles (elevation +/-90 deg) works, but a bin centre exactly at a pole has no
  horizontal axis; the grid never places one there.

## Layout

- `bake.hpp`, `bake.cpp`: the bake loop, as the static library `curf_bake_scatterers_core`
  (tests/scatterer_table links it).
- `main.cpp`: argument parsing, mesh and material loading, provenance and output.

## See also

- `src/simulation/scatterer_table/scatterer_table.hpp`: the table format.
- `src/simulation/complex_scene/mesh/mesh_materials.hpp`: material resolution as `meshes` does it.
