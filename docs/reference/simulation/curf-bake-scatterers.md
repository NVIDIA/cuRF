<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# curf-bake-scatterers

`curf-bake-scatterers` bakes a triangle mesh into a
[scatterer table](scatterer-table-format.md): for every bin of an azimuth and elevation grid it
runs the physical-optics and shooting-and-bouncing-rays solvers with a far monostatic radar
along the bin centre, merges the bin's scattering centers into voxels and writes one file. A
scenario or a `curf::Simulator` configuration then names the file as a mesh's `table`
([bake a scatterer table](../../how-to/simulation/bake-a-scatterer-table.md)).

The installed executable is `<install-prefix>/bin/curf-bake-scatterers`. It is built only when
the SDK is configured with the OptiX headers ([build options](../build-options.md)). It runs on
the current CUDA device; select the GPU with `CUDA_VISIBLE_DEVICES`.

## Synopsis

```text
curf-bake-scatterers --obj FILE --frequency-hz F --max-bandwidth-hz B
                     --step-deg S --output FILE [options]
```

Every option but `--help` and `--quiet` takes one value. An unknown option, a missing value or
a missing required option is a usage error.

## Options

Angles are in the mesh's body frame: azimuth from +x toward +y, elevation up from the x-y plane
([frames and look direction](scatterer-table-format.md#frames-and-look-direction)).

| Option | Value | Default | Meaning |
|---|---|---|---|
| `--obj` | file | required | Wavefront OBJ of the target in the body frame, in metres (+x forward, +z up). |
| `--frequency-hz` | Hz | required | Bake frequency: the carrier of the radars that will use the table. |
| `--max-bandwidth-hz` | Hz | required | Widest radar bandwidth the table is meant for. |
| `--step-deg` | degrees, above 0 and at most 180 | required | Grid step: the height of a row and the width of a bin. |
| `--output` | file | required | The table to write. An existing file is replaced only when the bake succeeds. |
| `--materials` | file | every face a perfect conductor | Materials file, evaluated at `--frequency-hz`, as for a `meshes` entry. |
| `--material-map` | file | none | Map from OBJ material labels to catalog names. Needs `--materials`. |
| `--azimuth-min-deg` | degrees | −180 | Start of the azimuth span. |
| `--azimuth-span-deg` | degrees, above 0 and at most 360 | 360 | Azimuth span. A span of 360 wraps. |
| `--elevation-min-deg` | degrees | −90 | Lowest elevation. |
| `--elevation-max-deg` | degrees | 90 | Highest elevation. |
| `--max-bounces` | 1 to 8 | 5 | Longest ray path. 1 bakes physical optics only. |
| `--voxel-size-m` | m | from the frequency, step and bandwidth | Edge of the voxels that centers are merged into, and of the physical-optics tiles. The default keeps the phase error of a merged center at most π/4 across each bin and across the band; a larger edge bakes with a warning. |
| `--prune-floor-db` | dB, at most 0 | −60 | Centers this far below the strongest center of their bin are dropped. |
| `--launch-nodes` | count, 64 to 67,108,864 | 4,194,304 | Launch-grid nodes of the ray discovery per look direction. The range is checked when `--max-bounces` is 2 or more. |
| `--bins-per-batch` | count | 16 | Bins whose ray paths are discovered and evaluated together. |
| `--far-field-m` | m | the larger of 10 km and 1000 mesh diagonals | Distance of the baking radar from the mesh centre. |
| `--quiet` | none | off | No progress on standard error. |
| `--help`, `-h` | none | | Prints the usage text and exits with 0. |

## Output

On success the command writes the table and prints one JSON line on standard output:

| Field | Meaning |
|---|---|
| `output` | The table path, as given to `--output`. |
| `bins` | Number of bins in the grid. |
| `empty_bins` | Bins with no center above the pruning floor. |
| `centers` | Scattering centers in the file. |
| `bytes` | Size of the file. |
| `seconds` | Wall time of the bake. |

Progress and warnings go to standard error. The file can be large: a full-circle bake of the
31 m generic transport at X-band with a 1° step over 100° of elevation holds about 143 million
centers in 5.3 GB.

## Provenance

The table's `provenance` object ([header fields](scatterer-table-format.md)) records how the
table was baked:

| Key | Value |
|---|---|
| `baker.solvers` | `"complex_scene po + sbr"`. |
| `baker.max_bounces` | The `--max-bounces` value. |
| `baker.voxel_size_m` | The voxel edge the bake used, in metres. |
| `baker.voxel_limits.angular_m`, `baker.voxel_limits.bandwidth_m` | The largest voxel edges that keep the π/4 phase error across a bin and across the band, in metres. |
| `baker.voxel_limits.exceeds_angular`, `baker.voxel_limits.exceeds_bandwidth` | `true` when the voxel edge is above that limit; the bake then printed a warning. |
| `baker.max_tile_m` | The edge of the physical-optics tiles, equal to the voxel edge. |
| `baker.prune_floor_db`, `baker.launch_nodes`, `baker.bins_per_batch` | The values of those options. |
| `baker.far_field_distance_m` | The distance of the baking radar the bake used, in metres. |
| `baker.radar_origin` | `"mesh bounding-box centre"`. |
| `baker.vertical` | `"body +z"`. |
| `baker.diffuse` | `false`. |
| `baker.cross_polarization` | `"not_modeled"`. |
| `sources.obj`, `sources.materials`, `sources.material_map` | For each input file given: `file`, its name without the directory, and `sha256`, the hash of its contents in lowercase hexadecimal. |
| `sources.grid_request.step_deg` | The `--step-deg` value. |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The table was written, or `--help` was given. |
| 1 | The bake failed: a file could not be read or written, a solver reported an error, or the bake refused a value: a `--frequency-hz` or `--max-bandwidth-hz` that is not above 0, a `--max-bounces` outside 1 to 8, a `--prune-floor-db` above 0, a `--bins-per-batch` of 0, a `--launch-nodes` outside its range, or a `--far-field-m` that does not exceed the diagonal of the mesh's bounding box. The message names the file, step or value. |
| 2 | Usage error: an unknown option, an option given twice, a missing value, a missing required option, a value that is not a number (for a count, not a non-negative integer), `--material-map` without `--materials`, a `--step-deg` outside (0, 180], an `--azimuth-span-deg` outside (0, 360], or elevations that do not satisfy −90 ≤ lowest < highest ≤ 90. The usage text follows the message. |

A `--voxel-size-m` or `--far-field-m` of 0 or less selects the default.

## Limits

- Tables hold co-polarized scattering only (S_hv = 0), as the solvers compute it.
- The mesh is baked in free space with diffuse scattering off.
- A bin centre is never placed exactly at a pole (elevation ±90°).
