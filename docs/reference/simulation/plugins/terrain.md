<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# terrain

## Purpose

The `terrain` plug-in provides rural terrain for SAR. It registers three models:

- `curf.terrain.surface` generates, on the GPU at prepare, aligned raster layers in local ENU meters: elevation, land cover, canopy, soil moisture and roughness, crop-row direction, and a table of vegetation instances. The generator starts from a preset and overrides. Layers can be imported from and exported to a directory.
- `curf.terrain.clutter` is a scattering mechanism that turns the bound surface into diagonal HH/VV carriers at true heights (ground, canopy-layer and trunk-ground carriers) with terrain and crown shadow, speckle and wind motion.
- `curf.terrain.placement` is a static pose of an object standing on the surface, for `curf.complex_scene.mesh` and for the object shadows of the clutter.

The surface is also an `IEnvironmentModel` that `curf.complex_scene.scene_sbr` can take as its `surface` ([complex_scene](complex_scene.md)). Equations, sigma0 models, the generator and their validation are on [Terrain physics](../../../explanation/simulation/physics/terrain.md). Statistical clutter on a flat plane for pulse-Doppler and FMCW is [land_clutter](land_clutter.md); both use the internal-motion law from the private source-build library `land_physics`.

The plug-in is `<install-prefix>/lib/curf/plugins/libcurf_terrain_plugin.so` (plug-in name `curf.terrain`). It links cuFFT and the CUDA runtime.

## What it registers

| Type | Kind | Interface |
|---|---|---|
| `curf.terrain.surface` | model | `IEnvironmentModel` 1.0, immutable after construction; fields: elevation, slope, wetness (soil moisture), land cover, canopy, soil roughness, row direction |
| `curf.terrain.clutter` | model | `IScatteringMechanism` 1.1, no truth, reuse only after the block retires |
| `curf.terrain.placement` | model | `IKinematics` 1.0 |

The plug-in registers no stage.

## Inputs and outputs

None of the models has stage ports, and `curf.terrain.surface` has no model slots. `curf.terrain.clutter` is bound in the `mechanism` list of a `curf.simulation.stage.scatter` stage, whose input is `pulse` (PulseBlock) and whose outputs are `carrier` (CarrierBatch) and `truth` (TruthRecord). It writes diagonal ([HH, VV]) carriers, which need a polarized antenna: the scatter stage refuses a run with scalar antennas.

| Type | Slot | Interface | Required | Meaning |
|---|---|---|---|---|
| `clutter` | `terrain` | `IEnvironmentModel` 1.0 | yes | Must be `curf.terrain.surface`. |
| `clutter` | `timeline` | `ITimeline` 1.0 | yes | Carrier frequency (C or X band) and the receive window. |
| `clutter` | `waveform` | `IWaveform` 1.0 | yes | Bandwidth and support (automatic patch spacing). |
| `clutter` | `platform` | `IKinematics` 1.0 | optional | Platform for the automatic patch spacing and visibility interval. |
| `clutter` | `objects` | `IKinematics` 1.0 (list) | optional, repeated | `curf.terrain.placement` models on the clutter's own surface; their footprints and tops become object shadows. |
| `clutter` | `meshes` | `IComplexSceneMesh` 1.0 (list) | optional, repeated | Meshes, each placed by one of the objects, for mesh shadowing. |
| `placement` | `terrain` | `IEnvironmentModel` 1.0 with the elevation field | yes | The surface the object stands on. |

## Parameters

Unit `1` means dimensionless. Defaults and ranges that the schema does not state come from `src/simulator/plugins/terrain/model/surface_params.cpp`, `src/simulator/plugins/terrain/mechanism/clutter_settings.hpp`, `src/simulator/plugins/terrain/mechanism/clutter_schema.cpp`, `src/simulator/plugins/terrain/mechanism/clutter_mechanism.cpp` and `src/simulator/plugins/terrain/placement/placement_model.cpp`. Unknown keys are refused.

### curf.terrain.surface

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `seed` | integer | 1 | 1 | >= 0 | Seed of every generated layer and instance, an integer >= 0. |
| `georeference` | object |  | absent |  | Georeferenced anchor of the local ENU frame; metadata in this version, written to the layer manifest. |
| `georeference.latitude_deg` | number | deg | 0 | [-90, 90] | Anchor latitude in degrees, in [-90, 90]. |
| `georeference.longitude_deg` | number | deg | 0 | [-180, 180] | Anchor longitude in degrees, in [-180, 180]. |
| `georeference.height_m` | number | m | 0 | finite | Anchor height in m. |
| `georeference.crs` | string |  | EPSG:4326 | non-empty | Coordinate reference system of the anchor. |
| `origin_m` | array[2] of number | m | [-1000, -1000] | finite | Lower-left corner [x, y] of the layer rectangle in m, x east and y north of the anchor. |
| `extent_m` | array[2] of number | m | [2000, 2000] | each side in [1, 2000]; whole number of cells | Rectangle size [x, y] in m, each side in [1, 2000] and a whole number of cells. |
| `spacing_m` | number | m | 0.5 | [0.25, 1] | Layer cell size in m, in [0.25, 1]. |
| `preset` | string |  | rolling_mixed | one of `flat_farmland`, `rolling_mixed`, `hilly_forest` | Scene preset setting the terrain, land-cover and soil groups; every other key overrides it. |
| `terrain` | object |  | absent |  | Spectral height field, scaled to the elevation range. |
| `terrain.style` | string |  | from `preset` | one of `flat`, `rolling`, `hilly` | Terrain style; sets roughness, rolloff_length_m and elevation_range_m to the style's values (flat 4, 1000 m, 10 m; rolling 5, 1000 m, 45 m; hilly 4.5, 500 m, 100 m). |
| `terrain.elevation_range_m` | number | m | from `preset` (style) | (0, 2000] | Generated max - min elevation in m, in (0, 2000]; an imported elevation is used as is. A value outside the style's landform range (flat 0.5 to 19 m, rolling 19.5 to 63.5 m, hilly 43 to 187 m) logs a warning. |
| `terrain.roughness` | number | 1 | from `preset` (style) | [2, 8]; below 4 logs a warning | Spectral exponent beta of the height field, in [2, 8]; below 4 warns. |
| `terrain.rolloff_length_m` | number | m | from `preset` (style) | > 0 | Roll-off length L_c of the height spectrum in m, > 0: flat power above this scale. |
| `land_cover` | object |  | absent |  | Classes, parcels and the vegetation placement processes. |
| `land_cover.fractions` | object |  | from `preset` (table below) | each in [0, 1]; sum 1 within 1e-6 | Target area fraction of every class. When given, all eight classes are required. |
| `land_cover.fractions.bare_soil` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.fractions.grass` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.fractions.crop` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.fractions.shrub` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.fractions.forest_broadleaf` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.fractions.forest_conifer` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.fractions.water` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.fractions.road` | number | 1 | required | [0, 1]; finite | Area fraction in [0, 1]. |
| `land_cover.parcel_size_m` | number | m | from `preset` | > 0 | Typical field-parcel size in m, > 0. |
| `land_cover.road_width_m` | number | m | from `preset` | > 0 | Road and track width in m, > 0. |
| `land_cover.forest_clumping` | number | 1 | from `preset` | [0, 1] | Forest clumping strength in [0, 1]. |
| `land_cover.terrain_preference` | number | 1 | from `preset` | [0, 1] | Stand preference for valleys, aspect and gentle slopes in [0, 1]. |
| `land_cover.isolated_trees_per_km2` | number | 1/km^2 | from `preset` | [0, 10000] | Trees per km^2 of bare soil, grass and crop, in [0, 10000]: 60 % stand in copses (about 5 trees within a few m), 40 % are solitary field trees, and shrub clumps add 0.5 shrubs per tree. |
| `land_cover.stand_spacing` | number | 1 | from `preset` | (0, 4] | Poisson-disk factor s, in (0, 4]: two stand trees keep d >= s (R_i + R_j), R = sqrt(ab) of the crown. |
| `land_cover.height_correlation_m` | number | m | from `preset` | > 0 | 1/e distance of the stand-tree heights in m, > 0. |
| `land_cover.hedgerows` | object |  | absent |  | Hedgerows along parcel boundaries. |
| `land_cover.hedgerows.enabled` | boolean |  | from `preset` |  | Hedgerows along parcel boundaries. |
| `land_cover.hedgerows.gap_fraction` | number | 1 | from `preset` | [0, 1] | Share of hedgerow length left open, in [0, 1]. |
| `land_cover.riparian` | boolean |  | from `preset` |  | Trees and shrubs on the water margins, in a 15 m band along the water. |
| `land_cover.river` | boolean |  | from `preset` |  | A river along the steepest-descent path. |
| `soil` | object |  | absent |  | Soil moisture and roughness layers; values outside the ranges where the sigma0 models are valid are refused. |
| `soil.moisture_mean` | number | m^3/m^3 | 0.2 | [0.09, 0.31] | Mean volumetric soil moisture in m^3/m^3, in [0.09, 0.31] where the sigma0 models are valid. |
| `soil.valley_wetness` | number | 1 | 0.5 | [0, 1] | How much wetter valleys and water margins are, in [0, 1]. |
| `soil.rms_height_m` | array[2] of number | m | [0.005, 0.02] | [0.0025, 0.029] each; low <= high | [low, high] soil rms height in m inside [0.0025, 0.029] where the sigma0 models are valid. |
| `soil.correlation_length_m` | array[2] of number | m | [0.02, 0.08] | [0.013, 0.097] each; low <= high | [low, high] soil correlation length in m inside [0.013, 0.097] where the sigma0 models are valid. |
| `templates` | object |  | absent |  | Vegetation templates: broadleaf, conifer, shrub, hedgerow segment. |
| `templates.variations` | boolean |  | true |  | Per-instance variation of height, crown radius, asymmetry, lean, crown-edge irregularity, rotation and foliage brightness (canopy_gain); false sets each to zero and canopy_gain to 1. |
| `templates.crown_scale` | number | 1 | 1 | >= 0.5; <= 2.5; finite | Factor on the crown diameter of broadleaf and conifer instances; the stand spacing and stem diameter follow. |
| `templates.foliage_variation` | object |  | absent |  | Per-instance and within-crown brightness of the canopy, stamped into canopy_gain from the crown whose top wins each cell. |
| `templates.foliage_variation.tree_db` | number | dB | 3.5 | >= 0; <= 10; finite | Spread in dB of the per-tree canopy_gain factor, a unit-mean lognormal, in [0, 10]. |
| `templates.foliage_variation.clump_db` | number | dB | 2 | >= 0; <= 10; finite | Spread in dB of the within-crown clump factor of canopy_gain, a unit-mean lognormal, in [0, 10]. |
| `templates.foliage_variation.clump_scale_m` | number | m | 1 | >= 0.25; <= 10; finite | Lattice spacing in m of the clump noise, in [0.25, 10]. |
| `layers_import` | string |  | absent |  | Directory in the terrain layer format whose listed layers (and instance table, if listed) replace the generated ones; its grid must equal this one. |
| `layers_export` | string |  | absent |  | Directory the layers, the instance table and layers.json are written to after prepare. |

The presets set the terrain style and the `land_cover` defaults (`kPresets` in `src/simulator/plugins/terrain/model/surface_params.cpp`); `soil` and `templates` defaults are the same for every preset.

| Value | `flat_farmland` | `rolling_mixed` (default) | `hilly_forest` |
|---|---|---|---|
| `terrain.style` | flat | rolling | hilly |
| `fractions` bare_soil, grass, crop, shrub, forest_broadleaf, forest_conifer, water, road | 0.15, 0.20, 0.50, 0.03, 0.05, 0.02, 0.02, 0.03 | 0.10, 0.25, 0.30, 0.05, 0.15, 0.05, 0.05, 0.05 | 0.05, 0.20, 0.10, 0.10, 0.30, 0.20, 0.02, 0.03 |
| `parcel_size_m` (m) | 200 | 150 | 120 |
| `road_width_m` (m) | 5 | 5 | 5 |
| `forest_clumping` | 0.6 | 0.7 | 0.8 |
| `terrain_preference` | 0.3 | 0.5 | 0.7 |
| `isolated_trees_per_km2` (1/km^2) | 20 | 40 | 60 |
| `stand_spacing` | 0.8 | 0.8 | 0.8 |
| `height_correlation_m` (m) | 40 | 40 | 40 |
| `hedgerows.enabled` | true | true | true |
| `hedgerows.gap_fraction` | 0.15 | 0.2 | 0.3 |
| `riparian` | true | true | true |
| `river` | false | true | true |

### curf.terrain.clutter

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `seed` | integer | 1 | 1 | >= 0 | Philox seed of the speckle, the canopy dither and the motion draws, an integer >= 0. |
| `region` | object |  | required |  | The clutter region in the scene frame: lower-left corner [x, y] and extent [x, y] in m, each extent > 0. It must lie inside the terrain rectangle and on its layer grid (offset and extent whole numbers of cells). |
| `region.origin_m` | array[2] of number | m | required |  | Lower-left corner [x, y] of the clutter region. The region must lie inside the terrain rectangle and on its layer grid (offset and extent whole numbers of cells). |
| `region.extent_m` | array[2] of number | m | required | > 0 each | Extent [x, y] of the clutter region; a whole number of patches. |
| `patch_spacing_m` | number | m | auto | > 0; the layer spacing divided by a whole number | Patch spacing. Absent selects the spacing automatically from the bound waveform and platform: patches no coarser than the range resolution or the cross-range resolution of the planned aperture. |
| `canopy_layers` | integer | 1 | 2 | 1..8 | Vertical canopy layers per patch cell, 1 to 8. |
| `components` | object |  | absent |  | Component switches, all on by default: ground, canopy and trunk carriers; shadow (off: transmissivity 1 for every carrier); motion (off: every class static). |
| `components.ground` | boolean |  | true |  | Ground carriers. |
| `components.canopy` | boolean |  | true |  | Canopy-layer carriers. |
| `components.trunk` | boolean |  | true |  | Trunk-ground carriers. |
| `components.shadow` | boolean |  | true |  | Terrain and crown shadow. Off: transmissivity 1 for every carrier. |
| `components.motion` | boolean |  | true |  | Billingsley wind motion of the vegetated classes. Off: every class is static. |
| `wind_mps` | number | m/s | 4 | 2..20 | Wind for the Billingsley motion of the vegetated classes and for the water sigma0. |
| `visibility_interval_ns` | integer | ns | auto | >= 0 | Interval tau of the horizon test: it runs at the nearest knot k tau of absolute GPS time; 0 tests every pulse. Absent selects the largest divisor of 1 s within the time a shadow edge takes to move half a patch at the planned platform speed and the scene relief, set at prepare (needs the platform and a bounded timeline). |
| `footprint_radius_m` | number | m | none (no culling) | > 0 | Optional footprint culling: only carriers within this horizontal distance of each window's SAR scene reference point are kept. |
| `max_tile_carriers` | integer | 1 | 4194304 | >= 1 | Largest sub-batch (tile), in carriers. |
| `max_trunks` | integer | 1 | auto: ceil(region area / 4 m^2) | >= 0 | Trunk capacity. More trunks in the region than this are refused at prepare. |
| `max_block_rows` | integer | 1 | 16 | 1..1048576 | Most transmission rows in one block. Prepare sizes the block scratch for it; a larger block is refused with `work_limit`. |
| `motion_reference_epoch_gps_ns` | integer | ns (GPS) | the timeline's collection epoch | >= 0 | Origin of the vegetation motion clock: the Billingsley motion of a carrier at a transmission is evaluated at the transmission's GPS time minus this epoch. Absent, the clock starts at the collection epoch, so a pipeline configured for a later collection restarts the motion; setting it to an earlier collection's epoch continues it. `curf::Simulator` sets it to its first dwell's start in every pipeline it builds for a later dwell. |

### curf.terrain.placement

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity this pose drives (IKinematics::entity_id), an integer > 0. |
| `position_m` | array[2] of number | m | required |  | Footprint center [x, y] in m in the scene ENU frame, from the run anchor (the frame of the surface's origin_m). |
| `heading_deg` | number | deg | 0 | finite | Azimuth of body x in degrees, counterclockwise from +x toward +y; any finite value. |
| `mode` | string |  | upright | one of `upright`, `conform` | upright: vertical, the base at the lowest terrain under the footprint; conform: pitch and roll of the plane fitted to the terrain under the footprint. |
| `footprint_m` | array[2] of number | m | required | each > 0 | Footprint [length, width] in m, length along body x and width along body y, each > 0. |
| `height_m` | number | m | required | > 0 | Object top above its base in m, > 0 (the clutter's object shadows). |
| `base_offset_m` | number | m | 0 | finite | Added to the pose z in m; negative sinks a foundation. |

## How to enable

A SAR scenario takes a `terrain` section with the parameters of the surface and the clutter; `curf-run` expands it into the two models and binds the clutter in the scatter stage next to the point scene (`[points, terrain_clutter]`). Because the carriers are diagonal, the scenario's antenna must be polarized. This command takes the shipped spotlight scenario, adds a 64 m x 64 m flat-farmland terrain around its target and a polarized antenna, and validates it:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml --validate \
  --set 'terrain={surface: {seed: 1, origin_m: [-32.0, 968.0], extent_m: [64.0, 64.0], spacing_m: 0.5, preset: flat_farmland}, clutter: {seed: 3, region: {origin_m: [-32.0, 968.0], extent_m: [64.0, 64.0]}}}' \
  --set 'radar.antenna={type: polarized, family: isotropic, power_gain: 1, polarization: {kind: H}}' \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_terrain_plugin.so
```

Adding `--expand <out.yaml>` instead of `--validate` writes the expanded pipeline. Its terrain models and scatter stage are:

```yaml
models:
  terrain:
    type: curf.terrain.surface
    params:
      seed: 1
      origin_m: [-32.0, 968.0]
      extent_m: [64.0, 64.0]
      spacing_m: 0.5
      preset: flat_farmland
  terrain_clutter:
    type: curf.terrain.clutter
    models: {terrain: terrain, timeline: timeline, waveform: waveform, platform: platform}
    params:
      seed: 3
      region:
        origin_m: [-32.0, 968.0]
        extent_m: [64.0, 64.0]
stages:
  scatter:
    type: curf.simulation.stage.scatter
    models:
      mechanism: [points, terrain_clutter]
      tx_antenna: tx_antenna
      rx_antenna: rx_antenna
      propagation: propagation
      timeline: timeline
    params: {}
```

In a scenario, the clutter keys `patch_spacing_m`, `visibility_interval_ns` and `max_trunks` may be written `auto`. A program can take the same `terrain` section as `curf::Simulator`'s typed `SimulatorConfig::terrain`, with the surface and the clutter linked into the Simulator's library ([embedding the simulator](../simulator-config.md#terrain)). A scenario's `terrain.objects` places objects (`curf.terrain.placement`, bound in the clutter's `objects` slot when they shadow), and a scenario's `meshes` stand on them (`placement`) and shade the clutter (`terrain_shadow`, the clutter's `meshes` slot) ([scenario reference](../scenario.md#meshes-and-mesh_scene)). The `examples/simulation/scenarios/sar/rural-scene` example builds larger terrain-only scenes (no objects) through its scripts; see [Example catalog](../../../how-to/examples/index.md).

## Cost and memory

- The surface holds one device array per layer, each `cell_count` long (`(extent / spacing)` squared; at most 8000 x 8000 cells for a 2000 m side at 0.25 m), plus the instance table of vegetation instances. The layers are generated on the GPU at prepare.
- `layers_export` writes every layer, the instance table and a manifest to a directory after prepare; `layers_import` replaces generated layers with files of an identical grid.
- The clutter's carriers per transmission row grow with the number of patches in `region` (ground, canopy layers `canopy_layers` per cell, and trunks up to `max_trunks`). A sub-batch holds at most `max_tile_carriers` carriers. Each block is checked against the pipeline work limits (`execution.work_limits`).
- Prepare sizes the block scratch for `max_block_rows`; a larger block is refused with `work_limit`.
- `visibility_interval_ns` sets how often the horizon test runs: a larger interval tests fewer times; 0 tests every pulse.
- `footprint_radius_m` drops carriers outside a radius of each window's scene reference point.
- Bound meshes add an occlusion trace; a clutter with meshes cannot be captured in a CUDA graph (`not_supported`).

## Limits

- The clutter and every carrier row must stay in one band: C [4, 8) GHz or X [8, 12) GHz, the band of the timeline carrier; a row outside it is refused.
- The clutter region must lie inside the terrain rectangle and on its layer grid (offset and extent whole numbers of cells); `region.extent_m` must be a whole number of patches; automatic `patch_spacing_m` needs the `platform` slot, a bounded timeline and a waveform bandwidth above 0, and automatic `visibility_interval_ns` needs the `platform` slot and a bounded timeline.
- `curf.terrain.clutter` requires `curf.terrain.surface` in its `terrain` slot, and `objects` must be placements on that same surface.
- The surface rectangle is at most 2000 m on a side with 0.25 to 1 m cells, and the `georeference` is metadata only (written to the layer manifest).
- `footprint_radius_m` needs blocks that carry the SAR group (scene reference points).
- `soil` values outside the ranges where the sigma0 models are valid are refused.
- The terrain scenario front end accepts `terrain` for SAR only; `curf.land_clutter.clutter` is refused in SAR scenarios ([land_clutter](land_clutter.md)).
- The clutter provides no truth records. When no other bound mechanism provides truth, the pipeline must set `execution.truth_enabled: false`.
- The physical limits of the generator and the scattering model are on [Terrain physics](../../../explanation/simulation/physics/terrain.md).

## Tests

Tests under the `terrain.` prefix and the `ship_sea.terrain.` tests (terrain surfaces and placements in the `scene_sbr` ray tracer).  How to run a named test is in [the testing guide](../../../../tests/README.md).

```text
terrain.reference.fft_matches_dft, terrain.reference.special_functions,
terrain.reference.layer_files, terrain.reference.sampling_reference,
terrain.reference.point_patterns, terrain.reference.correlogram,
terrain.reference.distance_and_cover, terrain.reference.elevation_random_phase,
terrain.physics_reference.dielectric, terrain.physics_reference.fresnel_o92,
terrain.physics_reference.water_reference, terrain.physics_reference.study_reproduction,
terrain.physics_reference.canopy_terms_reference, terrain.physics_reference.grid_resolution,
terrain.physics_reference.class_means_reference, terrain.physics_reference.closed_canopy_reference,
terrain.physics.download_layout, terrain.physics.match_reference, terrain.physics.class_means,
terrain.physics.closed_canopy, terrain.physics.coherent_reflectivity, terrain.physics.refusals,
terrain.physics.determinism, terrain.physics.capture, terrain.mechanism_reference.crown_chord,
terrain.mechanism_reference.ridge, terrain.mechanism_reference.dihedral_po,
terrain.mechanism_reference.billingsley, terrain.mechanism_reference.visibility_interval,
terrain.mechanism_reference.patch_spacing, terrain.mechanism_reference.slab_expectation,
terrain.plugin.list, terrain.plugin.describe, terrain.model.factory, terrain.model.schema_refusals,
terrain.model.node_values, terrain.model.sample_matches_reference,
terrain.model.grid_matches_reference, terrain.model.multi_field_columns,
terrain.model.static_in_time, terrain.model.invalid_device_inputs, terrain.model.capacity_errors,
terrain.model.spectral_moments_not_supported, terrain.model.capture, terrain.layers.manifest,
terrain.layers.round_trip, terrain.layers.partial_import, terrain.layers.import_analytic_plane,
terrain.layers.import_refusals, terrain.layers.determinism, terrain.layers.seed_independence,
terrain.generator.land_cover, terrain.generator.valley_wetness, terrain.generator.instances,
terrain.generator.canopy, terrain.generator.poisson_disk, terrain.generator.height_correlation,
terrain.generator.clustering, terrain.generator.crown_variation, terrain.generator.canopy_gain,
terrain.generator.crown_scale, terrain.elevation.flat, terrain.elevation.rolling,
terrain.elevation.hilly, terrain.mechanism.layout, terrain.mechanism.patch_spacing,
terrain.mechanism.error_paths, terrain.mechanism.ground_power,
terrain.mechanism.canopy_transmissivity, terrain.mechanism.canopy_gain, terrain.mechanism.layover,
terrain.mechanism.tree_shadow, terrain.mechanism.ridge_shadow, terrain.mechanism.trunk_ground,
terrain.mechanism.static_speckle, terrain.mechanism.culling, terrain.mechanism.tiles,
terrain.mechanism.determinism, terrain.mechanism.graph_capture, terrain.mechanism.closed_canopy,
terrain.mechanism.vegetation_doppler, terrain.mechanism.motion_reference,
terrain.mechanism.visibility_knots, terrain.scenario.sar,
terrain.placement_reference.quaternion_convention, terrain.placement_reference.conform_closed_form,
terrain.placement_reference.exact_minimum, terrain.placement_reference.lattice,
terrain.placement_reference.box_geometry, terrain.placement.factory,
terrain.placement.schema_refusals, terrain.placement.bind_refusals, terrain.placement.upright_plane,
terrain.placement.conform_plane, terrain.placement.upright_step, terrain.placement.upright_pit,
terrain.placement.conform_bowl, terrain.placement.generated_terrain,
terrain.placement.static_in_time, terrain.placement.pose_views, terrain.placement.footprint_outside,
terrain.objects.objects_slot, terrain.objects.objects_refusals, terrain.objects.clearing,
terrain.objects.shadow_length, terrain.objects.scene, terrain.bench.smoke, terrain.mesh_occlusion.reflectivity,
terrain.mesh_occlusion.placement_source, terrain.mesh_occlusion.other_terrain, terrain.mesh_occlusion.ridge,
terrain.mesh_occlusion.materials_chain, terrain.mesh_occlusion.shadow_box, terrain.mesh_occlusion.shadow_raised,
terrain.mesh_occlusion.shadow_trunk, terrain.mesh_occlusion.shadow_clearing, terrain.mesh_occlusion.shadow_off,
terrain.mesh_occlusion.determinism, terrain.mesh_occlusion.knots, terrain.mesh_occlusion.mesh_refusals, terrain.mesh_occlusion.capture,
ship_sea.terrain.setup, ship_sea.terrain.dihedral,
ship_sea.terrain.trihedral, ship_sea.terrain.image, ship_sea.terrain.fresnel, ship_sea.terrain.placement
```
