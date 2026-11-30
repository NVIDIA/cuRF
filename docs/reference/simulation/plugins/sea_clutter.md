<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# sea_clutter

## Purpose

The `sea_clutter` plug-in turns a sea surface into radar clutter. It registers one scattering mechanism, `curf.sea_clutter.ocean`. The mechanism samples the bound sea on a grid of patches and returns, for every transmission row, diagonal HH/VV carriers: Bragg scattering toward and away from the radar, specular scattering and breaking waves. The carriers go to `curf.simulation.stage.synthesize` through a `curf.simulation.stage.scatter` stage, the same hand-off point that point targets use ([simulation](simulation.md)).

The sigma0 tables, the hydrodynamic modulation, the breaker statistics and their validation are on [physics/sea-clutter.md](../../../explanation/simulation/physics/sea-clutter.md). The sea is [ocean_surface](ocean_surface.md) ([physics/ocean-surface.md](../../../explanation/simulation/physics/ocean-surface.md)); a ship wake over the sea is [wake](wake.md) ([physics/wake.md](../../../explanation/simulation/physics/wake.md)).

The plug-in is `<install-prefix>/lib/curf/plugins/libcurf_sea_clutter_plugin.so`. It uses the ray-tracing mesh occlusion of `complex_scene` for hulls. A scenario binds hulls with `sea.hulls`, naming `meshes` entries ([scenario reference](../scenario.md#sea)).

## What it registers

| Type | Kind | Interface |
|---|---|---|
| `curf.sea_clutter.ocean` | model | `IScatteringMechanism` 1.1, capabilities 0 (provides no truth), reuse only after the block retires |

The registered model slots are `sea` and `hulls`. The plug-in registers no stage.

## Inputs and outputs

The mechanism has no stage ports of its own. It is bound in the `mechanism` list of a `curf.simulation.stage.scatter` stage, which has the port `pulse` (PulseBlock) as input and `carrier` (CarrierBatch) and `truth` (TruthRecord) as outputs. The sea clutter writes diagonal amplitude carriers (HH and VV) into the carrier batch.

| Slot | Interface | Required | Meaning |
|---|---|---|---|
| `sea` | `IEnvironmentModel` 1.0 | yes | A sea that provides elevation, slope, orbital velocity, wind velocity, displacement, Jacobian and velocity divergence. `curf.ocean_surface.sea` and `curf.wake.vessels` qualify; `curf.ocean_surface.components` does not (it has no wind field). Optional fields of the sea (film elasticity, bubble fraction, foam coverage, ambient slope) are sampled with the base columns. A film elasticity field damps the short-wave spectrum: it lowers the Bragg term and changes the breaking fraction through that damped spectrum, with no separate suppression of breaking ([physics/sea-clutter.md](../../../explanation/simulation/physics/sea-clutter.md)). |
| `hulls` | `IComplexSceneMesh` 1.0 (list) | optional, repeated | Closed meshes (`curf.complex_scene.mesh`) whose hulls hide patches: a patch-row is hidden when the segment from the patch's displaced surface point to the transmission position meets a hull posed at the transmission time. Binding a hull is refused when the plug-in was built without OptiX. |

Diagonal carriers need a polarized antenna: the scatter stage refuses a diagonal-carrier mechanism when neither `tx_antenna` nor `rx_antenna` is a polarized model such as `curf.simulation.antenna.polarized`.

## Parameters

Unit `1` means dimensionless. Defaults, ranges and effects that the schema does not state come from `src/simulator/plugins/sea_clutter/mechanism/ocean_schema.cpp` and `src/simulator/plugins/sea_clutter/mechanism/ocean_mechanism.cpp`. Unknown keys are refused.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `seed` | integer | 1 | required | >= 0 | Seed of the clutter draws (speckle, breaker placement). It is independent of the sea seed. |
| `region` | object |  | required |  | Patch region in the scene frame. Patches sit at the cell centers `origin + (i + 1/2, j + 1/2) x patch_spacing_m`; the grid is `ceil(extent / patch_spacing_m)` cells in x and y. |
| `region.origin_m` | array[2] of number | m | required | finite | Lower corner [x, y] of the region. |
| `region.extent_m` | array[2] of number | m | required | > 0; finite | Extent [x, y] of the region. |
| `patch_spacing_m` | number | m | required | >= 0.5; finite | Patch spacing. Below 0.5 m the model is refused (the sea is sampled below pi / spacing, at most 2 pi rad/m). |
| `frequency_hz` | number | Hz | required | C band [4e9, 8e9) or X band [8e9, 12e9) | Radar frequency of the clutter tables. Every transmission row of a block must carry a carrier within 1 % of it, otherwise the block is refused. |
| `components` | object |  | absent |  | Component switches. A component that is off has amplitude 0; without speckle every component factor is 1. |
| `components.bragg` | boolean |  | true |  | Bragg carriers (toward and away from the radar). |
| `components.specular` | boolean |  | true |  | Specular carriers. |
| `components.breaking` | boolean |  | true |  | Breaker carriers (a pool of slots per transmission row). |
| `components.modulation` | boolean |  | true |  | Hydrodynamic modulation of the patch reflectivity. |
| `components.speckle` | boolean |  | true |  | Speckle factor on every component. |
| `breaker_pool_capacity` | integer | 1 | binomial tail: capacity at which the overflow probability is below 1e-9 for a breaking fraction of 0.3 (0 when `components.breaking` is false) | >= 0 and <= patch count | Breaker carriers per transmission row. Breakers beyond the pool are dropped from the highest patch and counted. |
| `max_block_rows` | integer | 1 | 16 | 1..1048576 | Most transmission rows in one block. Prepare sizes the block scratch and the sea reservation for it; a larger block is refused with `work_limit`. Blocks with look-back transmissions are refused. |
| `sea_time_step_s` | number | s | derived at prepare, at most 0.05 s | 0..1 s; 0 or a whole number of ns that divides 1 s | Knot step of the sea sampling. The sea is sampled every step on a global time grid and each pulse is interpolated (4-knot cubic). 0 samples the sea at every pulse (exact). The derived default keeps the line-of-sight position error below wavelength / 100. |
| `diagnostics` | boolean |  | false |  | Logs one record per block, `sea_clutter ocean diagnostics {json}`, with the transmission rows and the patch-rows that hulls mask and shadow. Off: nothing extra runs. |

## How to enable

The excerpt below shows the sea, the clutter model and the scatter stage that binds it, taken from a stepped-frequency SAR pipeline (the pipeline that `examples/simulation/scenarios/maritime/wake-sar/scripts/build_run.py fdr7-u7-xvv30 <out-dir> --runner <install-prefix>/bin/curf-run` writes, with the wake model, the vessel mesh and its track removed and `ocean` bound to `sea`). That file loads with `curf-run <pipeline> --validate --plugin <each .so>` and the plug-ins `simulation`, `ocean_surface` and `sea_clutter`. Binding a hull mesh in the `hulls` slot also needs `complex_scene`; a mesh model that nothing binds is refused at composition ("named model is unused"). The scatter stage's carriers reach the synthesize stage through the flow `sea_scatter.carrier -> synthesize.carrier`; the other stages and models of the pipeline are as in [simulation](simulation.md). Because the carriers are diagonal, the pipeline's `tx_antenna` and `rx_antenna` are `curf.simulation.antenna.polarized` models.

```yaml
models:
  sea:
    type: curf.ocean_surface.sea
    params:
      choppiness: 1.0
      current_mps: [0.0, 0.0]
      direction_deg: -90.0
      epoch_gps_ns: 1300000000000000000
      mean_level_m: 0.0
      overrides: {wind_speed_mps: 7.0}
      region:
        center_m: [0.0, 11517.499999999998]
        extent_m: [1152.0, 1152.0]
        spacing_m: 0.5
      sea_state: 3
      second_order: {enabled: true, rank: 8}
      seed: 7
  ocean:
    type: curf.sea_clutter.ocean
    models: {sea: sea}
    params:
      diagnostics: true
      frequency_hz: 9650000000.0
      max_block_rows: 16
      patch_spacing_m: 1.0
      region:
        extent_m: [1024.0, 1024.0]
        origin_m: [-512.0, 11005.499999999998]
      seed: 3
stages:
  sea_scatter:
    type: curf.simulation.stage.scatter
    models:
      mechanism: [ocean]
      propagation: propagation
      rx_antenna: rx_antenna
      timeline: timeline
      tx_antenna: tx_antenna
    params: {}
```

A scenario takes the same sea and clutter as its `sea: {surface, clutter}` section, whose two mappings are the params of `curf.ocean_surface.sea` and of this mechanism ([scenario reference](../scenario.md#sea)); `curf-run` expands it into the models `sea` and `ocean` and binds `ocean` in a scatter stage of its own, `sea_scatter`, as below (targets run in `scatter`; in SAR the block writer records `scatter`'s carriers, none without targets, never the sea's, and names the sea clutter behind the IQ: [scenario reference](../scenario.md#sea-stages)), deriving the sea's `epoch_gps_ns` (the scenario epoch), the clutter's `frequency_hz` (the carrier) and its `max_block_rows` (the block size). This command validates the test-size case of the sea-clutter SAR example as such a scenario:

```bash
<install-prefix>/bin/curf-run <repo>/tests/simulator/sea_x_ss3_32m.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_ocean_surface_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_sea_clutter_plugin.so
```

A program can take the same section as `curf::Simulator`'s typed `SimulatorConfig::sea`, with the sea and the mechanism linked into the Simulator's library ([embedding the simulator](../simulator-config.md#sea)).

## Cost and memory

- Carriers per transmission row: `3 x patches + breaker pool`, where `patches = ceil(extent_x / patch_spacing_m) x ceil(extent_y / patch_spacing_m)`. The scatter stage's sink and the synthesis cost grow with it.
- Each block is checked against the pipeline work limits (`execution.work_limits`: carriers, paths = carriers x rows, bytes). A path holds 3 f64 coordinates, 3 floats and 2 complex floats.
- Prepare allocates one device block: the persistent per-patch state, the knot cache (unless `sea_time_step_s` is 0) and the scratch for `max_block_rows` rows. A larger block is refused with `work_limit`; raise `max_block_rows` to allow one.
- The mechanism reserves the sea's sampling for `max_block_rows` rows at the patch grid. The sea's own memory cap (`max_device_bytes` of `curf.ocean_surface.sea`) also applies; see [ocean_surface](ocean_surface.md).
- `sea_time_step_s` trades sea evaluations against accuracy: 0 samples the sea at every pulse; a step samples on a global time grid and interpolates.
- Hulls add one occlusion trace per patch and transmission row.
- With `diagnostics: true` a record is logged per block (this waits on the stream when hulls are bound).

## Limits

- Carrier frequency: `frequency_hz` must be in C band [4, 8) GHz or X band [8, 12) GHz, and every transmission row must carry a carrier within 1 % of it.
- Patch spacing at least 0.5 m; the region must hold fewer patches than fit in one carrier header (3 x patches + pool below 2^31).
- The sea must have a positive, finite wind (prepare is refused otherwise). With `curf.ocean_surface.sea` the wind comes from `sea_state` or `overrides.wind_speed_mps`.
- Look-back transmissions are refused (`not_supported`); a block with more rows than `max_block_rows` is refused (`work_limit`).
- A hull whose kinematics move it on another sea than the clutter's sea is refused. A layer such as the wake counts as its base sea.
- Diagonal carriers need a polarized antenna (see above); the clutter cannot be used with scalar-only antennas.
- The mechanism provides no truth records. When no other bound mechanism provides truth, the pipeline must set `execution.truth_enabled: false`; truth enabled without a truth-providing mechanism is refused at composition.
- The physical limits of the clutter model are on [physics/sea-clutter.md](../../../explanation/simulation/physics/sea-clutter.md).

## Tests

`physics.pipeline.sea_clutter` runs the mechanism in a pipeline with `curf.ocean_surface.sea`; it needs the installed-SDK fixture `physics_sdk`. The build fixture `physics.pipeline.sea_clutter_carriers_plugin` (a test carrier plug-in that does not run the mechanism) is needed by `physics.pipeline.diagonal_carriers` and `physics.pipeline.scatter_mechanisms`.  How to run a named test is in [the testing guide](../../../../tests/README.md). The mechanism tests:

```text
sea_clutter.projection.closed_form, sea_clutter.projection.bsa_sign,
sea_clutter.sigma0_reference.identities, sea_clutter.sigma0_reference.local_frame,
sea_clutter.sigma0_reference.specular_term, sea_clutter.sigma0_reference.sea_moments,
sea_clutter.sigma0_reference.breaker_zone, sea_clutter.sigma0_reference.breaking_fraction,
sea_clutter.sigma0_reference.modulation_coefficients, sea_clutter.sigma0_reference.breaking_source,
sea_clutter.sigma0_reference.low_wind_bragg, sea_clutter.sigma0_reference.breaking_level,
sea_clutter.sigma0_reference.clean_polarization, sea_clutter.sigma0_reference.xmod2_transcription,
sea_clutter.sigma0_reference.empirical_mean, sea_clutter.sigma0_reference.calibration_resolution,
sea_clutter.sigma0_reference.khcc_published_report, sea_clutter.sigma0_reference.calibration_report,
sea_clutter.sigma0_reference.calibration_fallback_report, sea_clutter.sigma0_tables.match_reference,
sea_clutter.sigma0_tables.azimuth_wrap,
sea_clutter.sigma0_tables.error_paths, sea_clutter.sigma0_tables.download_layout,
sea_clutter.mechanism_reference.nested_mean,
sea_clutter.mechanism_reference.linear_theory, sea_clutter.mechanism_reference.doppler_model,
sea_clutter.mechanism.layout, sea_clutter.mechanism.single_wave_kinematics,
sea_clutter.mechanism.single_wave_tilt, sea_clutter.mechanism.single_wave_hydrodynamic,
sea_clutter.mechanism.calm_sea_power, sea_clutter.mechanism.speckle_decorrelation,
sea_clutter.mechanism.breaker_slots, sea_clutter.mechanism.mean_power,
sea_clutter.mechanism.doppler_centroid_cdop, sea_clutter.mechanism.doppler_spectrum,
sea_clutter.mechanism.determinism, sea_clutter.mechanism.graph_capture,
sea_clutter.mechanism.error_paths, sea_clutter.mechanism.sea_time_step, sea_clutter.wake_film.identity,
sea_clutter.wake_film.axis, sea_clutter.wake_film.damped_statistics, sea_clutter.wake_film.bragg_closed_form,
sea_clutter.wake_film.bubbles, sea_clutter.wake_film.foam, sea_clutter.wake_film.band_order, sea_clutter.wake_film.same_spectrum,
sea_clutter.wake_film.determinism, sea_clutter.wake_film.error_paths, sea_clutter.wake_film.published_contrasts,
sea_clutter.wake_film.mechanism.requests, sea_clutter.wake_film.mechanism.zero_identity,
sea_clutter.wake_film.mechanism.patch_film, sea_clutter.wake_film.mechanism.foam_breakers,
sea_clutter.wake_film.mechanism.determinism, sea_clutter.wake_film.mechanism.graph_capture,
sea_clutter.ambient_slope.mechanism.requests, sea_clutter.ambient_slope.mechanism.identity,
sea_clutter.ambient_slope.mechanism.ambient_places, sea_clutter.ambient_slope.mechanism.mean_fraction,
sea_clutter.ambient_slope.mechanism.graph_capture, sea_clutter.clean_sea_x.carried_level,
sea_clutter.clean_sea_x.carried_split, sea_clutter.clean_sea_x.tsx_polarization,
sea_clutter.clean_sea_x.x_resolution, sea_clutter.clean_sea_x.dark_wake_report,
sea_clutter.clean_sea_x.factor_condition,
sea_clutter.clean_sea_x.x_nodes, physics.pipeline.sea_clutter
```

Tests of other plug-ins that also run the mechanism: the `ship_sea.clutter.` tests other than the host-only `ship_sea.clutter.setup` (clutter with hull masking and shadowing), `wake.one_sea.sea_clutter`, `wake.kelvin_consumers.sea_clutter` (with `curf.wake.vessels` as the sea) and `wake.ambient_slope.clutter_twin`.
