<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bake a scatterer table and use it in a pulse-Doppler scenario

A mesh target scattered by physical optics (PO) or shooting and bouncing rays (SBR) is traced
on every pulse. A scatterer table does that work once, offline: `curf-bake-scatterers` traces
the mesh from a grid of look directions and stores each direction's scattering centers. A
scenario then uses the table in place of the mesh, and each center becomes a point carrier, at
about the cost of point targets.

Use a table for rigid aircraft, vehicles or ships in pulse-Doppler (`mode: pd`) scenarios,
especially with many targets or many dwells. Keep the mesh path when the target interacts with
the ground or sea, has moving parts, or the radar is bistatic.

## Before you start

- To bake: an SDK built with the OptiX headers, which builds `curf-bake-scatterers` and the PO
  and SBR solvers it runs, and a CUDA GPU.
- To use a table: any Simulation SDK and a CUDA GPU. Reading a table needs no ray tracing, so an
  SDK built without the OptiX headers runs table targets; it refuses the other mesh methods.
- A closed OBJ of the target in the body frame: +x toward the nose or front, +y to port, +z
  up, in metres. The [generic transport](../../../examples/simulation/assets/generic-transport/README.md)
  and [generic box truck](../../../examples/simulation/assets/generic-box-truck/README.md) are
  ready to use.
- The radar's carrier frequency and widest bandwidth.

## 1. Choose the coverage

The table covers a range of look directions: azimuth and elevation of the radar as seen from
the target, in the target's body frame
([file format](../../reference/simulation/scatterer-table-format.md#frames-and-look-direction)).
Cover every direction the scenario can produce, and no more; a smaller range bakes faster and
makes a smaller file.

| Geometry | Azimuth | Elevation |
|---|---|---|
| Ground radar watching aircraft | full circle | about −90° to +10° (the radar is below the aircraft) |
| Airborne radar looking down at vehicles or ships | full circle | about 0° to +90° |
| Air to air at similar altitudes | full circle | about −30° to +30° |
| Any geometry | full circle | −90° to +90° |

Banking, pitch and roll move the radar in the body frame, so widen the elevation range for
manoeuvring targets. A run refuses a look direction outside the table.

## 2. Bake the table

```bash
curf-bake-scatterers \
  --obj examples/simulation/assets/generic-transport/generic-transport.obj \
  --frequency-hz 9.6e9 --max-bandwidth-hz 50e6 \
  --azimuth-min-deg 0 --azimuth-span-deg 360 \
  --elevation-min-deg -90 --elevation-max-deg 10 \
  --step-deg 1 \
  --output generic-transport-x-band.curfsct
```

The command runs on the current CUDA device (`CUDA_VISIBLE_DEVICES` selects it) and needs an
SDK built with the OptiX headers. On success it prints one JSON line with the bin count, the
number of empty bins, the center count, the file size and the wall time
([command reference](../../reference/simulation/curf-bake-scatterers.md)).

This bake is a large one: it writes about 143 million centers in a 5.3 GB file and takes roughly
30 to 45 minutes on one data-center GPU. For a first try, bake a narrower range of elevations or
pass a larger `--voxel-size-m`.

| Option | Default | Meaning |
|---|---|---|
| `--obj` | required | The target mesh. |
| `--materials`, `--material-map` | PEC | Material catalog and map, as for a `meshes` entry. |
| `--frequency-hz` | required | Carrier frequency of the radars that will use the table. |
| `--max-bandwidth-hz` | required | Widest radar bandwidth the table is valid for. |
| `--azimuth-min-deg`, `--azimuth-span-deg` | −180, 360 | Azimuth coverage. A 360° span wraps. |
| `--elevation-min-deg`, `--elevation-max-deg` | −90, 90 | Elevation coverage. |
| `--step-deg` | required | Bin size. Bins are about this wide and high. |
| `--max-bounces` | 5 | Longest SBR path; single reflections come from PO. |
| `--voxel-size-m` | from frequency and step | Centers closer than this are merged into one. |
| `--prune-floor-db` | −60 | Centers this far below the strongest center of their bin are dropped. |
| `--launch-nodes` | 4,194,304 | SBR launch-grid rays per look direction. |
| `--bins-per-batch` | 16 | Bins whose SBR paths are discovered and evaluated together. Lower it if discovery reports a work limit. |
| `--far-field-m` | max(10 km, 1000 mesh diagonals) | Distance of the baking radar from the mesh centre. |
| `--quiet` | off | No progress on standard error. |
| `--output` | required | The table file. An existing file is replaced only when the bake succeeds. |

The default voxel size keeps the phase error of merged centers below π/4 both across a bin and
across the band:

- across a bin, 2*k* *d* Δθ ≤ π/4, with *k* the wavenumber at the top of the band, *d* the voxel
  size and Δθ half the bin width. This keeps the target's fluctuation from dwell to dwell
  realistic;
- across the band, *d* ≤ *c* / (8√3 *B*) for *B* = `--max-bandwidth-hz`. This keeps range
  profiles right at the bandwidth the table declares. It decides the voxel size only for wide
  bands: about 1.1 m at 20 MHz, 1.1 cm at 2 GHz.

A larger `--voxel-size-m` makes a smaller table with fewer centers per bin. The bake goes ahead
and prints a warning for each limit it exceeds: its fluctuation changes too slowly with aspect,
or its returns may be wrong toward the band edges. The table's provenance records both limits
and whether the voxel exceeds them.

The step decides the number of bins: at 1° a sphere takes about 41,000 bins; at 2°, about
10,000. It changes the file size little, because the default voxel shrinks as the bins widen
and each bin then holds more centers. To make a smaller file, narrow the coverage or set a
larger `--voxel-size-m`.

A table matches the traced mesh best for a radar at the bake distance. By default that distance
is in the far field. A target used closer than its far-field distance 2*D*²/λ (*D* its largest
extent) sees a curved wavefront that the bake did not: for a 31 m aircraft at X-band, 2*D*²/λ is about
64 km. For such a target, set `--far-field-m` to a typical range of the scenario. The
[scatterer-table example](../../../examples/simulation/scenarios/pulse-doppler/scatterer-table/README.md)
bakes its transport at the closest range of its pass. With the far-field default, its dwells at
bin centres differed from SBR by up to about 2 dB.

## 3. Use the table in a scenario

Give the mesh entry `mesh: {table: ...}` in place of `obj` or `procedural`, and the scattering
method `table`. The motion keys are those of any mesh (`position_m`, `velocity_m_s`, `attitude`,
or `kinematics`):

```yaml
curf: {scenario: 1}
mode: pd
domain: td
epoch_gps_ns: 1400000000000000000
meshes:
  transport:
    mesh: {table: generic-transport-x-band.curfsct, id: 1}
    scattering: {method: table}
    position_m: [0, 20000, 3000]
    velocity_m_s: [-150, 0, 0]
    attitude: [0.0, 0.0, 0.0, 1.0]   # nose along -x in the scene
radar:
  carrier_hz: 9.6e9
  # ...
execution: {device_budget_bytes: 17179869184, host_budget_bytes: 8589934592}
output: {dir: out}
```

The `radar` block is shortened here. It takes the keys of any pulse-Doppler scenario (pulse
count, PRF, sampling and waveform); the example's
[transport-table.yaml](../../../examples/simulation/scenarios/pulse-doppler/scatterer-table/config/transport-table.yaml)
is a complete file.

The simulator holds the whole table in host and device memory, so the run needs budgets above
the file size. The defaults (32 MiB of host memory, 256 MiB of device memory) refuse a table of
several gigabytes with `minimum working set does not fit the checked plan budgets`; the
`execution` line above allows 8 GiB and 16 GiB. A table this size takes about 20 s to load.

Several entries may name the same file; the simulator loads it once. The embedded simulator
(`curf::Simulator`) reads each table at `setup()` and keeps it on the GPU until the next
`setup()`, so later dwells neither read nor upload it again.

## 4. Check the run's messages

For each dwell the simulator takes the look direction of each target at the middle of the CPI
and uses that bin for every pulse of the dwell, so the target stays coherent across the CPI.
Bins can change from one dwell to the next. In `curf::Simulator`, when every mesh is a table,
a later dwell re-arms the pipeline in place and only selects the new bin; a dwell with a PO or
SBR mesh beside the table is built anew
([dwell routes](../../reference/simulation/embedded-dwells.md)).

| Message | Cause | What to do |
|---|---|---|
| Warning: carrier differs from the table's frequency | The radar carrier is more than 5 % from `frequency_hz`. In `curf::Simulator` it repeats only when the difference changes. | Bake a table at the radar's carrier. The run continues. |
| Warning: bandwidth exceeds the table's | The radar resolves finer than the table was baked for. | Bake with a larger `--max-bandwidth-hz`. The run continues. |
| Refusal: look direction outside the table | The radar is outside the baked azimuth or elevation range. | Bake a wider range. |
| Info: bin holds no centers | Nothing in that bin is above the pruning floor, such as an edge-on view. | Nothing; the target returns no signal for that dwell. |

## Limits

- Monostatic only; a bistatic radar is refused.
- The target is rigid and in free space: no ground or sea reflections, no masking by terrain,
  no rotating parts.
- Tables baked by `curf-bake-scatterers` hold co-polarized scattering only (S_hv = 0), as the PO
  and SBR solvers do. The simulator rotates S into the radar's H and V axes and keeps the
  co-polarized term the antennas select; a cross-polarized return is not simulated.
- The format is described in [Scatterer table file format](../../reference/simulation/scatterer-table-format.md),
  for tools that write tables of their own.
