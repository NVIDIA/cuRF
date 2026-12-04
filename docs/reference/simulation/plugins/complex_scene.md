<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# complex_scene

## Purpose

The `complex_scene` plug-in turns geometry into carriers for the synthesis stage. It registers one geometry model, `curf.complex_scene.mesh` (a point-target list, a triangle mesh or a scattering-center table), and five scattering mechanisms that read it: `points`, `po`, `sbr`, `table` and `scene_sbr`. A mechanism is bound in the `mechanism` list of a `curf.simulation.stage.scatter` stage ([simulation](simulation.md)), which applies the antennas and propagation to the carriers and hands them to `curf.simulation.stage.synthesize`. Nothing in the transmit, receive or imaging stages changes.

Physical optics (PO), shooting-and-bouncing rays (SBR), diffuse scattering, the surface in the ray tracer and their validation are on [physics/complex-scene-scattering.md](../../../explanation/simulation/physics/complex-scene-scattering.md). Ship wakes and sea surfaces that `scene_sbr` can take as its surface are in [wake](wake.md) and [ocean_surface](ocean_surface.md); a terrain surface is in [terrain](terrain.md).

The plug-in is `<install-prefix>/lib/curf/plugins/libcurf_complex_scene_plugin.so` (plug-in name `curf.complex_scene`). It is always built. Its PO, SBR, points and scene mechanisms need the OptiX 9.0 headers at configure time (`CURF_OPTIX_INCLUDE_DIR`; its default, the default search location, is `/opt/nvidia/OptiX-9.0.0/include`). Without them only the mesh model and `curf.complex_scene.table` (scatterer tables, which need no ray tracing) can be created; creating any other mechanism fails with a message that names the OptiX build, and the mesh occlusion used by `sea_clutter` and `terrain` is a stand-in whose device calls return `not_supported`, so binding a mesh in the `hulls` slot of `curf.sea_clutter.ocean` or the `meshes` slot of `curf.terrain.clutter` is refused.

## What it registers

| Type | Kind | Interface |
|---|---|---|
| `curf.complex_scene.mesh` | model | `IComplexSceneMesh` 1.0 (immutable after construction) |
| `curf.complex_scene.points` | model | `IScatteringMechanism` 1.1 |
| `curf.complex_scene.po` | model | `IScatteringMechanism` 1.1 |
| `curf.complex_scene.sbr` | model | `IScatteringMechanism` 1.1 |
| `curf.complex_scene.table` | model | `IScatteringMechanism` 1.1 |
| `curf.complex_scene.scene_sbr` | model | `IScatteringMechanism` 1.1 |

The plug-in registers no stage. The five mechanisms implement stage planning (`IStagePlanning`): their mesh memory is declared to the runtime planner, and they accept one planned shape with equal window and transmission counts of at most 512 windows (no history halo). `table` is the exception to the history rule: it accepts blocks with look-back rows.

| Mechanism | What it emits |
|---|---|
| `points` | One carrier per target of the bound mesh model's point-target list. |
| `po` | Single-bounce physical optics of the bound mesh: one carrier per mesh tile, at its centroid. Optional diffuse carriers. |
| `sbr` | The `po` carriers, plus per transmission row one carrier per candidate face sequence of two or more bounces, each at its equivalent point. |
| `table` | Per transmission row one carrier per scattering center of the table bin of the collection's mid-collection look direction, posed with the mesh. |
| `scene_sbr` | `po` carriers of every bound mesh, shadowed by every mesh, plus path slots whose face sequences may cross between meshes; optionally with a surface in the ray tracer. |

## Inputs and outputs

The mechanisms have no stage ports. They are bound in `curf.simulation.stage.scatter`, whose port `pulse` (PulseBlock) is its input and whose ports `carrier` (CarrierBatch) and `truth` (TruthRecord) are its outputs. Each block a mechanism writes one scalar-identity (per-transmission) carrier sub-batch with velocity and labels into the stage's sink.

| Type | Slot | Interface | Required | Meaning |
|---|---|---|---|---|
| `mesh` | `kinematics` | `IKinematics` 1.0 (list) | optional, repeated | With `targets`: bodies that carry targets by `kinematics_entity`; entity IDs must differ. With `mesh`: exactly one model, the body motion of the mesh. |
| `points`, `po` | `scene` | `IComplexSceneMesh` 1.0 | yes | The mesh model. `points` needs `targets`; `po` needs a `mesh`. |
| `sbr` | `scene` | `IComplexSceneMesh` 1.0 | yes | A mesh model with a `mesh`. |
| `sbr` | `timeline` | `ITimeline` 1.0 | yes | The collection timeline; anchor transmissions are chosen from it. |
| `sbr` | `platform` | `IKinematics` 1.0 | yes | The radar platform. |
| `table` | `scene` | `IComplexSceneMesh` 1.0 | yes | A mesh model with `mesh.table`. |
| `table` | `timeline` | `ITimeline` 1.0 | yes | The collection timeline; the bin is chosen at its middle transmission. |
| `table` | `platform` | `IKinematics` 1.0 | yes | The radar platform. |
| `table` | `waveform` | `IWaveform` 1.0 | yes | Its widest bandwidth is checked against the table's `max_bandwidth_hz`. |
| `scene_sbr` | `meshes` | `IComplexSceneMesh` 1.0 (list) | yes, at least one | Meshes with a `mesh` (no targets), each with at least one triangle. |
| `scene_sbr` | `surface` | `IEnvironmentModel` 1.0 | optional | A sea or a static surface with the elevation field, for example `curf.ocean_surface.sea`, `curf.wake.vessels` or `curf.terrain.surface`. With it every mesh must be closed (no open edges). |
| `scene_sbr` | `timeline` | `ITimeline` 1.0 | yes | |
| `scene_sbr` | `platform` | `IKinematics` 1.0 | yes | |

## Parameters

Unit `1` means dimensionless. Defaults and ranges that the schema does not state come from `src/simulator/plugins/complex_scene/stage/models.cpp`. Unknown keys are refused. Controls of another method are refused rather than ignored: with `points`, `polarization`, `max_tile_m`, `shadowing`, `max_chunk_entries` and `diffuse` are refused; without `sbr`, `max_bounces`, `max_paths_per_row` and `discovery` are refused.

### curf.complex_scene.mesh

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `epoch_gps_ns` | integer | ns | 0 |  | Time origin of the targets and of the mesh's discovery queries (GPS ns). |
| `targets` | array of object | 1 | absent | length >= 0 | Point-target list. Exactly one of `targets` or `mesh` must be given; `body` is refused with `targets`. |
| `targets[]` | object |  | absent |  | One point target, with the defaults of `curf.simulation.scene.points`. |
| `targets[].position_m` | array[3] of number | m | required |  | Scene-frame position at the epoch. |
| `targets[].velocity_m_s` | array[3] of number | m/s | [0, 0, 0] |  | Constant scene-frame velocity. |
| `targets[].rcs_sqm` | number | m^2 | required | >= 0 | Radar cross section. |
| `targets[].id` | integer | 1 | index in the list | >= 0 | Instance ID carried by the target's carrier. |
| `targets[].fluctuation_model` | string |  | `swerling_0` | one of `swerling_0` | Only `swerling_0` is accepted; other values are refused. |
| `targets[].coefficient` | array[2] of number | 1 | [1, 0] |  | Complex coefficient [real, imaginary] that multiplies the return. |
| `targets[].kinematics_entity` | integer | 1 | 0 (not attached) | > 0 | Entity ID of a bound kinematics model that carries the target; it must match one bound model. |
| `mesh` | object |  | absent |  | A triangle mesh or a table. Exactly one of `obj`, `procedural` or `table`. Relative `obj`, `table`, `materials` and `material_map` paths resolve against the process working directory (the repository root for `curf-run`). The file is read at construction, so a missing or malformed file fails validation. A mesh needs exactly one bound kinematics model. |
| `mesh.obj` | string |  | absent |  | Path of a Wavefront OBJ file. |
| `mesh.table` | string |  | absent |  | Path of a scattering-center table file, read at construction (once per file while any model holds it). Scattered by `curf.complex_scene.table` only; refused with `materials`, `material_map` and `material_frequency_hz`. |
| `mesh.procedural` | one of | |  | one object per `shape` | Procedural PEC test mesh; shape selects its arguments. |
| `mesh.procedural<0>` | object |  | absent |  | Plate in the z = 0 plane, centered on the origin, normal +z. |
| `mesh.procedural<0>.shape` | string |  | required | one of `plate` |  |
| `mesh.procedural<0>.width_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<0>.height_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<0>.subdivisions` | integer | 1 | required | 1..4096 | Subdivisions per edge. |
| `mesh.procedural<1>` | object |  | absent |  | Closed box centered on the origin. |
| `mesh.procedural<1>.shape` | string |  | required | one of `box` |  |
| `mesh.procedural<1>.size_x_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<1>.size_y_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<1>.size_z_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<2>` | object |  | absent |  | Right dihedral, fold along x, plates spanning +y and +z. |
| `mesh.procedural<2>.shape` | string |  | required | one of `dihedral` |  |
| `mesh.procedural<2>.fold_length_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<2>.plate_width_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<2>.subdivisions` | integer | 1 | required | 1..4096 | Subdivisions per edge. |
| `mesh.procedural<3>` | object |  | absent |  | Square trihedral with its corner at the origin. |
| `mesh.procedural<3>.shape` | string |  | required | one of `trihedral` |  |
| `mesh.procedural<3>.edge_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<3>.subdivisions` | integer | 1 | required | 1..4096 | Subdivisions per edge. |
| `mesh.procedural<4>` | object |  | absent |  | Icosphere centered on the origin, 20 * 4^refinement triangles. |
| `mesh.procedural<4>.shape` | string |  | required | one of `sphere` |  |
| `mesh.procedural<4>.radius_m` | number | m | required | > 0; finite | Size of the shape. |
| `mesh.procedural<4>.refinement` | integer | 1 | required | >= 0; <= 10 |  |
| `mesh.materials` | string |  | none (every face is PEC) |  | Path of a materials file. With it, every OBJ material name (or mapped catalog name) must have an entry, evaluated at `material_frequency_hz`. |
| `mesh.material_map` | string |  | none |  | Path of a JSON file `{"material_map": {label: {"catalog_material": name or null}}}`. Each OBJ label resolves through the map; an unmapped label is refused; a null `catalog_material` omits that label's faces. Needs `materials`. |
| `mesh.material_frequency_hz` | number | Hz | none | > 0 | Frequency at which the materials are evaluated. Required with `materials`, refused without it. |
| `mesh.id` | integer | 1 | 0 | >= 0 | `instance_id` carried by every carrier of the mesh; the mesh label used to match `curf.wake.vessels` overrides. |
| `body` | object |  | identity |  | Static mesh-to-body transform. Only with `mesh`. |
| `body.rotation_center_m` | array[3] of number | m | [0, 0, 0] |  | Body origin in mesh coordinates: where the bound kinematics position applies and about which the body turns. |
| `body.attitude` | array[4] of number | 1 | [1, 0, 0, 0] | quaternion [w, x, y, z], norm within 1e-3 of 1 | Rotation from the mesh axes to the body axes (x bow, y port, z up); the quaternion is divided by its norm (`attitude_rotation` in `src/simulator/plugins/complex_scene/stage/models.cpp`). |

### curf.complex_scene.points

No parameters.

### curf.complex_scene.po

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `polarization` | string |  | required | one of `hh`, `vv` | Polarization of the PO and SBR amplitudes; must match the antennas (H/H or scalar: `hh`, V/V: `vv`). |
| `max_tile_m` | number | m | required | > 0 | Largest tile edge. Triangles are split until every edge is at most this; one carrier per tile. |
| `shadowing` | boolean |  | true |  | OptiX shadowing of each tile centroid. |
| `max_chunk_entries` | integer | 1 | 1048576 (2^20) | power of two, 256..16777216 (2^24) | [TX row, tile] entries per device chunk. Results do not depend on it; it trades memory against launches. |
| `diffuse` | object |  | disabled |  | Diffuse scattering from materials: with `enabled: true` each tile of a material with scattering coefficient S > 0 also carries seeded point carriers, and S also reduces the specular PO and SBR amplitudes ([physics/complex-scene-scattering.md](../../../explanation/simulation/physics/complex-scene-scattering.md)). |
| `diffuse.enabled` | boolean |  | false |  | Turns diffuse scattering on. |
| `diffuse.density_per_m2` | number | 1/m^2 | 16 | > 0; finite | Carrier density; stratified, 2^m points per tile. |
| `diffuse.seed` | integer | 1 | 1 | >= 0 | Seed of the points and phases. |

### curf.complex_scene.table

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `polarization` | string |  | required | one of `hh`, `vv` | The co-polarized element of each center's S, re-expressed in the row's radar H/V basis (h = up x d / \|up x d\|, v = d x h at the bin's direction d); must match the antennas (H/H or scalar: `hh`, V/V: `vv`). |

Once per collection (at prepare) the mechanism moves the platform at the transmission nearest the middle of the collection into the mesh frame and selects the table bin of that direction from the mesh origin. A direction outside the table's coverage is refused (`invalid_argument`; the log gives the direction and the coverage). A radar carrier more than 5 % from the table's `frequency_hz`, or a waveform bandwidth above its `max_bandwidth_hz`, is logged as a warning and the run continues; an empty bin is logged as info and the target returns nothing. Each block, every TX row carries one column per center of the largest bin; the selected bin's centers are posed with the mesh and the other columns sit at the mesh origin with amplitude 0. A receive position more than 1 degree from the transmit position, seen from the table's center, is refused (`not_supported`): a table is monostatic. Unlike `po` and `sbr`, `table` accepts receive history.

### curf.complex_scene.sbr

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `polarization` | string |  | required | one of `hh`, `vv` | Polarization of the PO and SBR amplitudes; must match the antennas (H/H or scalar: `hh`, V/V: `vv`). |
| `max_tile_m` | number | m | required | > 0 | Largest tile edge. Triangles are split until every edge is at most this; one carrier per tile. |
| `shadowing` | boolean |  | true |  | OptiX shadowing of each tile centroid. |
| `max_chunk_entries` | integer | 1 | 1048576 (2^20) | power of two, 256..16777216 (2^24) | [TX row, tile] entries per device chunk. Results do not depend on it; it trades memory against launches. |
| `max_bounces` | integer | 1 | 3 | 2..8 | Most bounces of a path. |
| `max_paths_per_row` | integer | 1 | required | 1..16777216 (2^24) | Path slots per transmission row; at least the candidate count. |
| `discovery` | object |  | absent |  | Candidate-path discovery, run once before the first block at anchor transmissions chosen by coverage of the look directions: either `anchors` (a count) or `coverage_rad`, not both. At each anchor the grid and facet-seed launches run, and with `from_receiver` the receiver's launches are reversed. The candidates are evaluated at every pulse. |
| `discovery.anchors` | integer | 1 | absent | >= 2 | Number of anchors; every transmission is an anchor when it is at least the transmission count. |
| `discovery.coverage_rad` | number | rad | 0.013089969389957471 (0.75 deg) | > 0; finite | Every transmission lies within this angle of an anchor. |
| `discovery.grid` | object |  | absent |  | Uniform launch grid per anchor. |
| `discovery.grid.launch_nodes` | integer | 1 | 4194304 (2^22) | 0 (off) or 64..67108864 (2^26) | Launch nodes per anchor; the pitch is automatic and never below wavelength / 10. |
| `discovery.grid.refinement_levels` | integer | 1 | 0 | 0..8, needs `launch_nodes` > 0 | Refinement at face-sequence boundaries. |
| `discovery.facet_seeds` | object |  | absent |  | Facet seeds per anchor. |
| `discovery.facet_seeds.rays` | integer | 1 | 1 | 0, 1 or 4 | Rays per triangle: 0 off, 1 centroid, 4 centroid and three barycentric points. |
| `discovery.from_receiver` | boolean |  | true |  | Also launches the receiver's rays, reversed. |
| `diffuse` | object |  | disabled |  | Diffuse scattering from materials: with `enabled: true` each tile of a material with scattering coefficient S > 0 also carries seeded point carriers, and S also reduces the specular PO and SBR amplitudes ([physics/complex-scene-scattering.md](../../../explanation/simulation/physics/complex-scene-scattering.md)). |
| `diffuse.enabled` | boolean |  | false |  | Turns diffuse scattering on. |
| `diffuse.density_per_m2` | number | 1/m^2 | 16 | > 0; finite | Carrier density; stratified, 2^m points per tile. |
| `diffuse.seed` | integer | 1 | 1 | >= 0 | Seed of the points and phases. |

`max_paths_per_row` is the number of path slots per transmission row; the candidate count found by discovery must fit in it. The discovery needs the grid (`launch_nodes` > 0) or facet seeds (`rays` > 0).

### curf.complex_scene.scene_sbr

The controls of `sbr` apply, with the changes below.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `polarization` | string |  | required | one of `hh`, `vv` | Polarization of the PO and SBR amplitudes; must match the antennas (H/H or scalar: `hh`, V/V: `vv`). |
| `max_tile_m` | number | m | required | > 0 | Largest tile edge. Triangles are split until every edge is at most this; one carrier per tile. |
| `shadowing` | boolean |  | true |  | OptiX shadowing of each tile centroid. |
| `max_chunk_entries` | integer | 1 | 1048576 (2^20) | power of two, 256..16777216 (2^24) | [TX row, tile] entries per device chunk. Results do not depend on it; it trades memory against launches. |
| `max_bounces` | integer | 1 | 3 | 2..8 | Most bounces of a path. |
| `max_paths_per_row` | integer | 1 | required without a surface; 8388608 (2^23) with one | 1..16777216 (2^24) | Path slots per transmission row. Face sequences may cross between meshes. |
| `discovery` | object |  | absent |  | Candidate-path discovery, run once before the first block at anchor transmissions chosen by coverage of the look directions: either `anchors` (a count) or `coverage_rad`, not both. At each anchor the grid and facet-seed launches run, and with `from_receiver` the receiver's launches are reversed. The candidates are evaluated at every pulse. |
| `discovery.anchors` | integer | 1 | absent | >= 2 | Number of anchors; every transmission is an anchor when it is at least the transmission count. |
| `discovery.coverage_rad` | number | rad | 0.013089969389957471 (0.75 deg) | > 0; finite | Every transmission lies within this angle of an anchor. |
| `discovery.grid` | object |  | absent |  | Uniform launch grid per anchor. |
| `discovery.grid.launch_nodes` | integer | 1 | 4194304 (2^22); with a surface in `scene_sbr`: 2097152 (2^21) | 0 (off) or 64..67108864 (2^26) | Launch nodes per anchor; the pitch is automatic and never below wavelength / 10. |
| `discovery.grid.refinement_levels` | integer | 1 | 0; with a surface in `scene_sbr`: 2 | 0..8, needs `launch_nodes` > 0 | Refinement at face-sequence boundaries. |
| `discovery.facet_seeds` | object |  | absent |  | Facet seeds per anchor. |
| `discovery.facet_seeds.rays` | integer | 1 | 1 | 0, 1 or 4 | Rays per triangle: 0 off, 1 centroid, 4 centroid and three barycentric points. |
| `discovery.from_receiver` | boolean |  | true |  | Also launches the receiver's rays, reversed. |
| `diffuse` | object |  | disabled |  | Diffuse scattering from materials: with `enabled: true` each tile of a material with scattering coefficient S > 0 also carries seeded point carriers, and S also reduces the specular PO and SBR amplitudes ([physics/complex-scene-scattering.md](../../../explanation/simulation/physics/complex-scene-scattering.md)). |
| `diffuse.enabled` | boolean |  | false |  | Turns diffuse scattering on. |
| `diffuse.density_per_m2` | number | 1/m^2 | 16 | > 0; finite | Carrier density; stratified, 2^m points per tile. |
| `diffuse.seed` | integer | 1 | 1 | >= 0 | Seed of the points and phases. |
| `surface_patch` | object |  | absent (defaults below when a surface is bound) |  | The surface in the ray tracer (needs the `surface` slot bound; refused without it). A fixed-topology grid of the surface's label lattice per cluster of meshes at each anchor. Its faces reflect but carry no PO, and only paths with a mesh face count. |
| `surface_patch.spacing_m` | number | m | the surface model's preferred spacing, else 0.5 | > 0 | Grid spacing; the surface is sampled below k_max = pi / spacing_m. |
| `surface_patch.max_extent_m` | number | m | 2000 | > 0 | Largest side of the patch grid. A calm specular reach beyond it is refused. |
| `surface_patch.update_s` | number | s | T_min / 50, T_min the period of the highest resolved wave present | > 0 | Sampling interval of a moving surface (linear in between). Refused with a static surface. |
| `surface_patch.sea_temperature_c` | number | deg C | 15 | -2..29 | Sea-water temperature of the default Fresnel material. Refused when the surface model supplies its own materials. |
| `surface_patch.salinity_psu` | number | PSU | 35 | 0..40 | Salinity of the default Fresnel material. Refused when the surface model supplies its own materials. |
| `surface_patch.roughness` | string |  | `miller_brown` | one of `miller_brown`, `ament` | Roughness reduction of the sub-grid height, applied to the material. |
| `surface_patch.sample_every_pulse` | boolean |  | false |  | Samples a moving surface at every pulse instead of every `update_s`. Refused with a static surface. |
| `surface_patch.foam_void_fraction` | number | 1 | none | (0, 1) | Void fraction of the foam permittivity. Required when the surface provides foam coverage. |
| `anchor_max_s` | number | s | unlimited; T_min / 40 with a moving surface | > 0 | Adds anchors so that consecutive anchors are at most this far apart in time. |
| `diagnostics` | boolean |  | false |  | Logs one JSON line with the discovery anchors and candidate counts. |

## How to enable

`examples/simulation/scenarios/sar/complex-scene/config/sar-fd-points.yaml` is a complete stepped-frequency SAR pipeline whose scatter stage binds `curf.complex_scene.points`. `examples/simulation/scenarios/sar/complex-scene/config/diffuse-yard-fd-sbr.yaml` binds `curf.complex_scene.sbr` to a tracked mesh with materials and diffuse scattering. Both validate with only the `simulation` and `complex_scene` plug-ins loaded:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/sar/complex-scene/config/diffuse-yard-fd-sbr.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_complex_scene_plugin.so
```

Run from the repository root: the mesh paths in the file are relative to it. The relevant models of `sar-fd-points.yaml`:

```yaml
models:
  complex_mesh:
    type: curf.complex_scene.mesh
    params:
      epoch_gps_ns: 1300000000000000000
      targets:
      - id: 1
        position_m: [0, 1000, 0]
        velocity_m_s: [0, 0, 0]
        rcs_sqm: 1
        coefficient: [1, 0]
  complex_mechanism:
    type: curf.complex_scene.points
    models: {scene: complex_mesh}
```

The relevant models and the scatter stage of `diffuse-yard-fd-sbr.yaml`:

```yaml
models:
  complex_mesh_motion:
    type: curf.simulation.platform.linear
    params:
      reference_epoch_gps_ns: 1300000000000000000
      position_m: [0.0, 2457.4561328669756, 0.0]
      velocity_m_s: [0.0, 0.0, 0.0]
      attitude: [1.0, 0.0, 0.0, 0.0]
  complex_mesh:
    type: curf.complex_scene.mesh
    models:
      kinematics: [complex_mesh_motion]
    params:
      epoch_gps_ns: 1300000000000000000
      mesh: {obj: examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/diffuse-yard.obj,
        id: 1, materials: examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/materials.json,
        material_map: examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/material_map.json,
        material_frequency_hz: 10000000000.0}
  complex_mechanism:
    type: curf.complex_scene.sbr
    models: {scene: complex_mesh, timeline: timing, platform: platform}
    params:
      polarization: hh
      max_tile_m: 3.01
      shadowing: true
      max_bounces: 2
      max_paths_per_row: 65536
      diffuse: {enabled: true, density_per_m2: 16.0, seed: 1}
stages:
  scatter:
    type: curf.simulation.stage.scatter
    models:
      mechanism: [complex_mechanism]
      tx_antenna: tx_pattern
      rx_antenna: rx_pattern
      propagation: propagation
      timeline: timing
```

The other models and stages of both files are the stepped-frequency chain described on [simulation](simulation.md).

A scenario builds the same models from its `meshes` and `mesh_scene` sections ([scenario reference](../scenario.md#meshes-and-mesh_scene)): per mesh `<name>` the model `mesh_<name>`, its pose and its mechanism `mesh_<name>_po`, `mesh_<name>_sbr` or `mesh_<name>_table`, and `mesh_scene` for the meshes with `method: scene`; the mechanisms run in the scatter stage when no other mechanism runs, otherwise in a further scatter stage `mesh_scatter` that feeds the synthesis port after those of `scatter` and the sea clutter's `sea_scatter` (`synthesize.carrier_1` beside one of them). The terrain clutter's `meshes` slot and the sea clutter's `hulls` slot take meshes through `terrain_shadow` and `sea.hulls`. `curf::Simulator` takes the same sections as `SimulatorConfig::meshes` and `mesh_scene` in a build with OptiX, and table meshes in any build, with the models linked into its library ([embedding the simulator](../simulator-config.md#meshes)).

## Cost and memory

- Carriers per transmission row for a mesh mechanism: mesh tiles (set by `max_tile_m`), plus diffuse points when `diffuse.enabled`, plus the `sbr` and `scene_sbr` path slots (`max_paths_per_row`). Paths per block are carriers x transmission rows; both are checked against the pipeline work limits (`execution.work_limits`). For the points method the carrier count is the target count.
- The ray tracer (OptiX acceleration structures) and the mesh, tile and path storage are allocated at prepare. The exact tracer size is estimated at discovery so that the planner sees it as a private allocation of the mechanism.
- A block may hold at most as many transmission rows as the selected plan shape; a larger block fails with `work_limit`.
- `max_chunk_entries` bounds the `[transmission row, tile]` entries per device chunk and so the PO working memory; results do not depend on it.
- SBR discovery runs once before the first block. Its cost grows with the number of anchors (`discovery.anchors` or the coverage angle, and `anchor_max_s` in `scene_sbr`), `discovery.grid.launch_nodes` (up to 2^26), `refinement_levels` and the facet seeds. The candidates are then evaluated at every pulse.
- With a surface in `scene_sbr`, the surface patch grid grows with `surface_patch.max_extent_m` and shrinks with `surface_patch.spacing_m`; a moving surface is resampled every `update_s` (or every pulse with `sample_every_pulse`).

## Limits

- Needs a CUDA device that is logical device 0 and host round-to-nearest arithmetic; otherwise prepare is refused.
- Receive history (look-back transmissions) is supported by `table` only: `points`, `po`, `sbr` and `scene_sbr` refuse a block with look-back rows with `not_supported`.
- `mesh.targets` support only `swerling_0`.
- A mesh needs exactly one bound kinematics model; with targets, kinematics models need distinct entity IDs, and a `kinematics_entity` must match one of them.
- The mesh file is read at construction. A relative path resolves against the process working directory.
- `max_tile_m` is required for `po`, `sbr` and `scene_sbr`.
- `scene_sbr` with a `surface` needs closed meshes; the faces of the surface reflect but carry no PO, and only paths that include a mesh face count. A surface slot with a static surface refuses `update_s` and `sample_every_pulse`; `surface_patch` is refused without a surface.
- `scene_sbr` needs `max_paths_per_row` when no surface is bound.
- The mechanisms provide no truth records. When no other bound mechanism provides truth, the pipeline must set `execution.truth_enabled: false`.
- The carriers use the scalar-identity amplitude form, which the carrier link does not project on
  the antennas, so `polarization` (`hh` or `vv`, required) must match them: `hh` for scalar or
  H/H antennas, `vv` for V/V. The scenario and `curf::Simulator` derive it from the antennas
  and refuse any other pair.
- The accuracy limits of PO, SBR and diffuse scattering are on [physics/complex-scene-scattering.md](../../../explanation/simulation/physics/complex-scene-scattering.md).

## Tests

Tests under the `complex_scene.` prefix, and `physics.pipeline.complex_scene`. How to run a named test is in [the testing guide](../../../../tests/README.md).

```text
complex_scene.sbr.anchor_coverage, complex_scene.mesh.obj_round_trip,
complex_scene.mesh.obj_hand_written, complex_scene.mesh.materials_itu_p2040,
complex_scene.mesh.procedural_plate, complex_scene.mesh.procedural_box,
complex_scene.mesh.procedural_dihedral, complex_scene.mesh.procedural_trihedral,
complex_scene.mesh.procedural_sphere, complex_scene.mesh.sphere_area_convergence,
complex_scene.mesh.obj_negative_indices, complex_scene.mesh.obj_crlf,
complex_scene.mesh.obj_inline_comments, complex_scene.mesh.obj_default_material,
complex_scene.mesh.obj_out_of_range, complex_scene.mesh.obj_degenerate_face,
complex_scene.mesh.open_edge_count, complex_scene.mesh.materials_diffuse_fields,
complex_scene.mesh.material_map_diffuse_override, complex_scene.trace.first_hit_plate,
complex_scene.trace.first_hit_box, complex_scene.trace.first_hit_dihedral,
complex_scene.trace.first_hit_trihedral, complex_scene.trace.first_hit_sphere,
complex_scene.trace.occlusion, complex_scene.trace.near_surface_origins,
complex_scene.trace.max_distance_and_barycentrics, complex_scene.trace.rebuild,
complex_scene.trace.device_stream, complex_scene.trace.occluded_sets, complex_scene.trace.far_posed,
complex_scene.trace.ray_validation, complex_scene.po.plate_normal_incidence,
complex_scene.po.plate_pattern_angle, complex_scene.po.plate_pattern_frequency,
complex_scene.po.phase_convention, complex_scene.po.triangle_quadrature, complex_scene.po.fresnel_oblique,
complex_scene.po.fresnel_normal_incidence, complex_scene.po.fresnel_brewster,
complex_scene.po.phase_off_axis, complex_scene.po.mesh_plate_normal_incidence,
complex_scene.po.sphere_convergence, complex_scene.po.cuda_matches_host,
complex_scene.po.mesh_occlusion, complex_scene.po.material_lookup,
complex_scene.po.cuda_batch_edges, complex_scene.po.diffuse_specular_scale,
complex_scene.sbr.dihedral_bisector, complex_scene.sbr.dihedral_rotation,
complex_scene.sbr.dihedral_hh_vv_sign, complex_scene.sbr.trihedral_boresight,
complex_scene.sbr.trihedral_max_bounces, complex_scene.sbr.corner_path_lengths,
complex_scene.sbr.corner_fresnel_phase,
complex_scene.sbr.dielectric_plate_exit_face, complex_scene.sbr.dielectric_dihedral,
complex_scene.sbr.tessellation_invariance, complex_scene.sbr.rotation_invariance,
complex_scene.sbr.partial_occlusion, complex_scene.sbr.wedge_triple_paths,
complex_scene.sbr.up_direction_sign, complex_scene.sbr.row_up_directions,
complex_scene.sbr.diffuse_specular_scale, complex_scene.sbr_discovery.thin_strip_sweep,
complex_scene.sbr_discovery.reference_agreement, complex_scene.sbr_discovery.candidate_set,
complex_scene.sbr_discovery.kept_cells_by_depth, complex_scene.sbr_discovery.pass_split_identity,
complex_scene.surface.plan_bits, complex_scene.surface.material_lookup,
complex_scene.surface.static_plan, complex_scene.surface.union_clamp,
complex_scene.surface.row_vertices, complex_scene.surface.static_reference,
complex_scene.surface.plane_fit, complex_scene.surface.horizon,
complex_scene.surface.material_dedupe, complex_scene.diffuse.pattern_normalization,
complex_scene.diffuse.lobe_normalization, complex_scene.diffuse.device_reference,
complex_scene.diffuse.lambertian_closed_form, complex_scene.diffuse.energy_split,
complex_scene.diffuse.energy_bound, complex_scene.diffuse.samples_inside,
complex_scene.diffuse.stratification, complex_scene.diffuse.tile_counts,
complex_scene.occlusion.known_segments, complex_scene.occlusion.frames_and_anchor,
complex_scene.occlusion.random_reference, complex_scene.occlusion.chunking,
complex_scene.occlusion.determinism, complex_scene.occlusion.error_paths,
complex_scene.occlusion.frame_check, complex_scene.occlusion.mesh_checks,
complex_scene.occlusion.unavailable, complex_scene.sea_face.roughness_ratio,
complex_scene.sea_face.sigma_h_design, complex_scene.sea_face.interpolation, complex_scene.sea_face.face_surface,
complex_scene.sea_face.foam_reflection, physics.pipeline.complex_scene
```

Tests of other plug-ins that also run these models: `physics.pipeline.ship_motion` and `physics.pipeline.scatter_mechanisms`; the `ship_sea.scene_sbr.`, `ship_sea.sea.`, `ship_sea.seakeeping.` (pipeline tests), `ship_sea.clutter.`, `ship_sea.surfaces.`, `ship_sea.occlusion.` and `ship_sea.terrain.` tests; `wake.one_sea.scene_sbr` and `wake.kelvin_consumers.scene_sbr`; and the `terrain.objects.` and `terrain.mesh_occlusion.` tests (`scene_sbr` over a terrain surface). 
