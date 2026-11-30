<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# wake

## Purpose

The `wake` plug-in adds the wakes of moving ships to a sea surface. It registers one model, `curf.wake.vessels`, which wraps a base sea (any `IEnvironmentModel`, normally `curf.ocean_surface.sea`) and returns the base fields plus the wake's contribution. Four components can be switched on or off: Kelvin waves, a surfactant film, near-surface bubbles and stern foam. Clutter models that read the sea, such as `curf.sea_clutter.ocean` and `curf.complex_scene.scene_sbr`, bind the wake model in place of the bare sea.

The equations, sources, validation and calibration of the wake are on [Wake physics](../../../explanation/simulation/physics/wake.md). The base sea is described in [ocean_surface](ocean_surface.md) and [physics/ocean-surface.md](../../../explanation/simulation/physics/ocean-surface.md). The clutter built from the wake fields is in [sea_clutter](sea_clutter.md) and [physics/sea-clutter.md](../../../explanation/simulation/physics/sea-clutter.md). The vessels that move on the sea are described in [physics/ship-motion-and-ship-sea.md](../../../explanation/simulation/physics/ship-motion-and-ship-sea.md).

The plug-in is the shared library `<install-prefix>/lib/curf/plugins/libcurf_wake_plugin.so` (plug-in name `curf.wake`). It links the public SDK libraries, the CUDA runtime and cuFFT. Run time is on the GPU only.

## What it registers

| Type | Kind | Interface |
|---|---|---|
| `curf.wake.vessels` | model | `IEnvironmentModel` 1.0, also `IEnvironmentLayer` and `IModelBinder` |

The model's registered capabilities are elevation, slope, orbital velocity, wind velocity, displacement, Jacobian, velocity divergence, ambient slope, film elasticity, bubble fraction and foam coverage. `fields()` reports the base sea's fields plus film elasticity, bubble fraction and foam coverage, and the ambient slope whenever the base has a slope. The film, bubble and foam fields exist only on the wake. A consumer finds the base sea of a wake with `IEnvironmentLayer::base_environment()`; two models describe one sea when `root_environment()` returns the same model for both.

The model registers no stage. The wake never replaces a stage and is not a stage model of the signal chain: it is bound by other models.

## Inputs and outputs

The model has no stage ports. Its inputs are the model slots below, bound in the pipeline config under `models: {...}` of the wake model.

| Slot | Interface | Required | Meaning |
|---|---|---|---|
| `sea` | `IEnvironmentModel` 1.0 | yes | The base sea. A sea that is itself a layer is allowed. |
| `vessels` | `IComplexSceneMesh` 1.0 (list) | optional, repeated | One entry per ship. Each must provide a rigid mesh with a bound kinematics model (a track), for example `curf.complex_scene.mesh` bound to `curf.simulation.platform.track`. With no entry the wake has no source. |
| `timeline` | `ITimeline` 1.0 | yes | The collection timeline. It must be bounded; an open-ended timeline is refused. The wake reads its first and last window to bound the history. |

The output is the model itself, bound by a consumer to an `IEnvironmentModel` slot (the `sea` slot of `curf.sea_clutter.ocean`, the `surface` slot of `curf.complex_scene.scene_sbr`). A consumer reserves a region, a sample count and the time reach it reads beyond the times it simulates first (`reserve_samples`), then calls `sample`. Calls on one wake never overlap.

## Parameters

Unit `1` means dimensionless. Defaults and ranges that the schema does not state come from `src/simulator/plugins/wake/model/wake_parameters.cpp` and `src/simulation/wake/film/film_physics.cpp`. An absent key keeps the default named here; unknown keys are refused.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `components` | object |  | absent (all four on) |  | Switches for the four wake components. Each component that is off contributes no field. |
| `components.kelvin` | boolean |  | true |  | Kelvin ship waves; their values are added to the matching base-sea columns. |
| `components.film` | boolean |  | true |  | Surfactant film: the film elasticity field. In `curf.sea_clutter.ocean` the film damps the short-wave spectrum, which lowers the Bragg term and changes the breaking fraction $q(E)$; there is no separate suppression of breaking ([Wake physics](../../../explanation/simulation/physics/wake.md)). |
| `components.bubbles` | boolean |  | true |  | Near-surface bubble void fraction field. Only vessels whose `vessels` entry gives `bubble_source_m` emit bubbles; the others add none. |
| `components.foam` | boolean |  | true |  | Stern foam coverage field. |
| `max_age_s` | number | s | none (no cap) | > 0; finite | Caps the history of every component in s. Without it the history is bounded by the queried regions, which must then be bounded (with the Kelvin component on they must be bounded in either case); a vessel track that stays in reach of a region for the whole scanned track is then refused. With it, every vessel track must cover the run span minus `max_age_s`. |
| `fade_threshold_db` | number | dB | 0.2 | >= 0; finite | Bragg contrast in dB below which the film counts as faded; it sets the film history. 0 never fades and is refused unless `max_age_s` is set (or the film component is off). |
| `evaluation` | string |  | `per_pulse` | one of `per_pulse`, `frozen` | `per_pulse` evaluates the wake at every sample time. `frozen` computes it once at a reference epoch and moves it rigidly with each ship. |
| `frozen_epoch_gps_ns` | integer | ns | run center |  | GPS reference epoch of the frozen evaluation. Accepted only with `evaluation: frozen`; the Kelvin producer refuses an epoch outside the emission window of the run. |
| `vessels` | array of object | 1 | [] | length >= 0 | Per-vessel overrides. Each `mesh_id` must name exactly one mesh bound to the `vessels` slot and appear once. |
| `vessels[]` | object |  | absent |  | Overrides of one vessel, keyed by `mesh_id`. |
| `vessels[].mesh_id` | integer | 1 | required |  | Label of a bound vessel mesh (the `id` of its `curf.complex_scene.mesh`). A value no bound vessel has, or one that several share, is refused at bind. |
| `vessels[].initial_width_m` | number | m | 1.1558542839717736 x hull beam | > 0; finite | Initial Gaussian width of the film element. |
| `vessels[].diffusivity_m2_s` | number | m^2/s | 0.05523630039805482 x speed x beam^2 / length | >= 0; finite | Horizontal diffusivity of the film element; the default follows the water-relative ship speed. |
| `vessels[].entrainment_m_s` | number | m/s | 0 | >= 0; finite | Entrainment velocity that widens the element linearly with age. |
| `vessels[].film_source_mol_m` | number | mol/m | half of the calibrated deposit | >= 0; finite | Film source per unit track length. The default is derived from a calibration at the vessel speed. |
| `vessels[].film_yield_mol_m2` | number | mol/m^2 | none (the bubble-to-film exchange is then half of the calibrated deposit) | >= 0; finite | Film yield of the rising bubbles. When set, the bubble-to-film exchange becomes this value times `bubble_source_m`, and `bubble_source_m` is then required. |
| `vessels[].film_lifetime_s` | number | s | 1671.0441043253882 | > 0; finite | Film lifetime. |
| `vessels[].bubble_source_m` | number | m | none | >= 0; finite | Bubble source per unit track length (the void-fraction-weighted surface area per meter of track). No default exists: a vessel without it emits no bubbles. A vessel that sets `film_yield_mol_m2` must also set it. |
| `vessels[].bubble_lifetime_s` | number | s | 150 | > 0; finite | Bubble lifetime. |
| `vessels[].foam_coverage` | number | 1 | 1 | 0..1; finite | Stern foam coverage at the stern. |
| `vessels[].foam_width_m` | number | m | beam / 2.355 | > 0; finite | Stern foam width (Gaussian sigma). |
| `vessels[].foam_lifetime_s` | number | s | min(2 x beam / (speed x ln 10), 10.4) | > 0; finite | Stern foam lifetime; the default follows the ship speed and is capped at 10.4 s. |
| `vessels[].kelvin_amplitude_scale` | number | 1 | 0.407 | > 0; finite | Scale on the Kelvin amplitude of this vessel. 1 is uncalibrated thin-ship theory. |
| `diagnostics` | boolean |  | false |  | Logs a diagnostics record after prepare and after each reservation. |
| `kelvin_k_max_rad_m` | number | rad/m | 6.283185307179586 (2 pi) | > 0; finite | Caps the wavenumber band of the Kelvin field. A lower cap shrinks the Kelvin device grids. |
| `kelvin_history_s` | number | s | measured horizon of the queried regions | > 0; finite | Kelvin history length. Required (or `max_age_s`) when a vessel stays in reach of the region for the whole track. |
| `kelvin_refinement` | object |  | absent (all levels 0) |  | Refinement levels of the Kelvin source. Each level of `x` or `z` doubles the panel count in that direction; each level of `t` halves the history step. |
| `kelvin_refinement.x` | integer | 1 | 0 | 0..3 | Doubles the panel count along the hull length per level. |
| `kelvin_refinement.z` | integer | 1 | 0 | 0..3 | Doubles the panel count along the hull depth per level. |
| `kelvin_refinement.t` | integer | 1 | 0 | 0..3 | Halves the history step per level. |

Two combinations are refused at construction by `read_wake_parameters`: `frozen_epoch_gps_ns` without `evaluation: frozen`, and `fade_threshold_db: 0` with the film on and no `max_age_s`. A repeated `mesh_id` in `vessels` is refused.

## How to enable

Load the plug-ins `wake`, `ocean_surface`, `sea_clutter`, `complex_scene` and `simulation` and bind the wake as the sea of the sea clutter. The excerpt below is the `models` section of a stepped-frequency SAR pipeline of the kind that `examples/simulation/scenarios/maritime/wake-sar/scripts/build_run.py fdr7-u7-xvv30 <out-dir> --runner <install-prefix>/bin/curf-run` writes: the container feeder at 7 m/s. The hull is the feeder's Wavefront OBJ file, named relative to the repository root, so `curf-run <pipeline> --validate --plugin <each .so>` is run from there; the loader reads the file during validation. A procedural hull is given instead with, for example, `mesh: {id: 1, procedural: {shape: box, size_x_m: 60.0, size_y_m: 10.0, size_z_m: 8.0}}`, the closed box of the test references `tests/simulator/wake_box_32m.yaml` and `wake_kelvin_32m.yaml`.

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
  fdr1_track:
    type: curf.simulation.platform.track
    params:
      entity_id: 1101
      heading_rad: 1.5707963267948966
      kind: constant_velocity
      position_m: [0.0, 11918.914999999997, 0.0]
      reference_epoch_gps_ns: 1300000000931329125
      speed_m_s: 7.0
  fdr1:
    type: curf.complex_scene.mesh
    models:
      kinematics: [fdr1_track]
    params:
      epoch_gps_ns: 1300000000000000000
      mesh:
        id: 1
        obj: examples/simulation/assets/feeder/feeder.obj
  wake:
    type: curf.wake.vessels
    models:
      sea: sea
      timeline: timeline
      vessels: [fdr1]
    params:
      components: {bubbles: true, film: true, foam: true, kelvin: true}
      diagnostics: true
      evaluation: per_pulse
      vessels:
      - {bubble_source_m: 3.824, mesh_id: 1}
  ocean:
    type: curf.sea_clutter.ocean
    models: {sea: wake}
    params:
      diagnostics: true
      frequency_hz: 9650000000.0
      max_block_rows: 16
      patch_spacing_m: 1.0
      region:
        extent_m: [1024.0, 1024.0]
        origin_m: [-512.0, 11005.499999999998]
      seed: 3
```

The `timeline` model is a `curf.simulation.timeline` of the pipeline ([simulation](simulation.md)). The clutter model `ocean` is bound in a `curf.simulation.stage.scatter` stage under `mechanism: [ocean]`.

A scenario writes the same wake as a `wakes` section beside its `sea`, each vessel naming one of its `meshes` (here the feeder on a constant-velocity `track` in `kinematics`); the expander builds the model `wake`, binds it as the clutter's sea and derives each vessel's `mesh_id` from its mesh's `id` ([scenario reference](../scenario.md#wakes)):

```yaml
kinematics:
  fdr1_track: {type: track, kind: constant_velocity, position_m: [0.0, 11918.915, 0.0], heading_rad: 1.5707963267948966, speed_m_s: 7.0, reference_epoch_gps_ns: 1300000000931329125}
meshes:
  fdr1:
    mesh: {id: 1, obj: examples/simulation/assets/feeder/feeder.obj}
    kinematics: fdr1_track
wakes:
  evaluation: per_pulse
  vessels:
    - {mesh: fdr1, bubble_source_m: 3.824}
```

`curf::Simulator` takes it as `SimulatorConfig::wakes` ([embedding the simulator](../simulator-config.md#wakes)).

## Cost and memory

Run time and device memory are set by the region, the history and the Kelvin band:

- The Kelvin device grids depend on the queried region, `kelvin_k_max_rad_m`, the Kelvin history and `kelvin_refinement`. A reservation estimates the bytes first and is refused when they exceed 0.9 of the device memory free at that moment (`invalid_argument` naming `kelvin_k_max_rad_m` and the region). Shrink the region or lower `kelvin_k_max_rad_m`.
- Each vessel's Kochin table is built at prepare, before the grids are admitted, and its build time grows with `kelvin_k_max_rad_m` (about 4 s at 60 rad/m and 28 s at 200 rad/m for the tug at 4 m/s). A band too large for the device is therefore refused only after the build; an info line names the band when the build starts. The default 2π rad/m keeps waves of 1 m and longer, which carry the Kelvin pattern; centimetre waves are capillary waves outside the linear gravity-wave model and add cost without fidelity. Over a 1 km by 1 km region the grids at 200 rad/m need about 1 TB.
- The history of the film, bubbles and foam is bounded by `max_age_s`, by `fade_threshold_db` (film) and by the lifetimes. The film refuses a history that needs more than 2^22 sections or 2^27 grid nodes (`invalid_argument`); a larger `initial_width_m` or a shorter `max_age_s` reduces both.
- A larger reservation (more points or sample times than an earlier one) reallocates the device buffers with `cudaMalloc`, which synchronizes the device. The wake sizes its buffers to the largest reservation seen; a call with more points or times than reserved fails with `work_limit`.
- Workspace and the base calls follow the base sea: `workspace_requirements` returns the base's, and the wake runs the base sea's calls on the context it is given. The base sea's `max_device_bytes` therefore also limits a wake call.
- `evaluation: frozen` computes the wake once; `per_pulse` evaluates it at every sample time.
- With `diagnostics: true` a record is logged after prepare and after each reservation.

The wake has no budget key of its own. The pipeline-level budgets in `execution` ([Scenario reference](../scenario.md)) bound the run as a whole.

## Limits

- A bounded timeline is required; an open-ended timeline is refused at bind.
- Every vessel needs a bound kinematics model. The track must cover the run span, extended earlier by `max_age_s` when it is set, and the Kelvin and film histories the sources need; otherwise prepare is refused (the log names the mesh id). The film, bubble and foam fields answer outside the run span as far as the consumers declare they read (`EnvSampleCapacity::time_before_s`, `time_after_s`), each vessel's wake as far as its own track covers those times, and NaN beyond; a track that ends at the run span is accepted with a warning naming its mesh id, and that vessel's wake then answers inside the span only.
- The kinematics of a vessel may be driven by a sea (`curf.simulation.platform.seakeeping`). That sea and the wake's base sea must be the same sea (same root); otherwise prepare is refused with "bind one sea to both".
- A vessel mesh must cross the waterline `z = 0` in its own frame; the hull length and beam used by the film and foam rules are taken from that section. A mesh that does not cross it is refused. The hull stays at its rest waterline: the wake does not model sinkage or trim at speed.
- `bubble_source_m` has no default: a vessel without it emits no bubbles, whatever `components.bubbles` says. A vessel that sets `film_yield_mol_m2` without `bubble_source_m` is refused at prepare (`invalid_argument`; the log names the mesh id).
- The per-vessel overrides match meshes by `mesh_id`; a value that no bound vessel has, or that several share, is refused.
- Without `max_age_s` and `kelvin_history_s`, a vessel that stays in reach of a queried region for the whole scanned track (for example a ship circling in the region) is refused because the Kelvin reach is unbounded.
- With `components.kelvin` on, every queried region must be bounded, with or without `max_age_s`: an unknown or unbounded region is refused ("the Kelvin field needs a bounded region"). With it off, an unknown or unbounded region needs `max_age_s`.
- The Kelvin amplitude is one calibration constant (0.407) for every hull unless `kelvin_amplitude_scale` overrides it per vessel. The physical limits of the model are in [Wake physics](../../../explanation/simulation/physics/wake.md).
- The model is not a stage and cannot be bound where an `IScatteringMechanism` is expected; it feeds `curf.sea_clutter.ocean` and `curf.complex_scene.scene_sbr`.

## Tests

All tests are registered under the `wake.` prefix. How to run a named test is in [the testing guide](../../../../tests/README.md).

```text
wake.seakeeping.base_kinematics, wake.seakeeping.refuses_wake,
wake.seakeeping.refuses_layer, wake.one_sea.setup, wake.one_sea.scene_sbr,
wake.one_sea.sea_clutter, wake.kelvin_consumers.sea_clutter, wake.kelvin_consumers.scene_sbr,
wake.contract.bits, wake.contract.capacity_defaults, wake.contract.root_environment,
wake.contract.base_kinematics, wake.model.pass_through_fields,
wake.model.pass_through_plain, wake.model.pass_through_band_limited,
wake.model.pass_through_multi_time, wake.model.pass_through_grid_moments, wake.model.span,
wake.model.bindings, wake.model.base_track, wake.model.region, wake.model.region_capped,
wake.model.diagnostics_off, wake.model.capture, wake.model.schema,
wake.model.vessel_overrides, wake.kelvin.reference, wake.kelvin.geometry,
wake.kelvin.cusp_point, wake.kelvin.upstream, wake.kelvin.wave_resistance,
wake.kelvin.band_limit, wake.kelvin.steady, wake.kelvin.transient, wake.kelvin.turning,
wake.kelvin.fp64, wake.kelvin.superposition, wake.kelvin.current, wake.kelvin.frozen,
wake.kelvin.determinism, wake.kelvin.capture, wake.kelvin.transom, wake.kelvin.validity,
wake.kelvin.real_hulls, wake.kelvin.horizon_turning, wake.kelvin.horizon_stopped,
wake.kelvin.horizon_wigley, wake.kelvin.coverage, wake.kelvin.one_sea,
wake.kelvin.schema, wake.kelvin.with_sea, wake.kelvin.convergence.tug_6,
wake.kelvin.convergence_extended.tug_4, wake.film.schema,
wake.film.refusals, wake.film.missing_bubble_source, wake.film.width_law,
wake.film.point_source, wake.film.slender,
wake.film.calibration, wake.film.fade_horizon, wake.film.conservation, wake.film.curved_track, wake.film.foam,
wake.film.combine, wake.film.frozen, wake.film.determinism, wake.film.capture, wake.film.edges,
wake.film.kelvin_horizon, wake.film.light_wind, wake.shared_physics.reference.eos, wake.shared_physics.reference.damping,
wake.shared_physics.reference.water, wake.shared_physics.reference.roughness, wake.shared_physics.reference.resonance,
wake.shared_physics.reference.axis_ends, wake.shared_physics.reference.clean_spectrum, wake.shared_physics.source_rules,
wake.shared_physics.core.eos, wake.shared_physics.core.damping, wake.shared_physics.core.permittivity, wake.shared_physics.core.reflectivity,
wake.shared_physics.core.khcc, wake.shared_physics.core.host_device, wake.calibration.linearity, wake.calibration.schema,
wake.calibration.block_coefficient, wake.calibration.warnings, wake.calibration.real_hulls, wake.ambient_slope.contract,
wake.ambient_slope.fields, wake.ambient_slope.copy, wake.ambient_slope.stacked, wake.ambient_slope.grid, wake.ambient_slope.capture,
wake.ambient_slope.clutter_twin
```
