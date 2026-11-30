<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ocean_surface

## Purpose

The `ocean_surface` plug-in provides sea surfaces as environment models. It registers two sea models and one diagnostic stage:

- `curf.ocean_surface.sea` is a deep-water open-ocean surface: a JONSWAP spectrum with cos-2s spreading, choppy waves, second-order (bound) waves and a uniform current, built from a sea-state preset and overrides. It is evaluated on the GPU by a cascade of periodic FFT tiles.
- `curf.ocean_surface.components` is a linear deep-water sea given as an explicit list of waves.
- `curf.ocean_surface.probe` evaluates one field of a bound sea on a grid at every block epoch and logs a summary.

Other models read a sea through `IEnvironmentModel`: the clutter model [sea_clutter](sea_clutter.md), the ship wake [wake](wake.md), the seakeeping platform model `curf.simulation.platform.seakeeping` ([simulation](simulation.md)) and the ray tracer of [complex_scene](complex_scene.md). The spectrum, the cascade, the choppy and second-order terms and their validation are on [physics/ocean-surface.md](../../../explanation/simulation/physics/ocean-surface.md).

The plug-in is `<install-prefix>/lib/curf/plugins/libcurf_ocean_surface_plugin.so` (plug-in name `curf.ocean_surface`).

## What it registers

| Type | Kind | Interface |
|---|---|---|
| `curf.ocean_surface.sea` | model | `IEnvironmentModel` 1.0 (also `IWaveComponents`, `ISeaCurrent`); fields: elevation, slope, orbital velocity, wind velocity, displacement, Jacobian, velocity divergence |
| `curf.ocean_surface.components` | model | `IEnvironmentModel` 1.0 (also `IWaveComponents`, `ISeaCurrent`); fields: elevation, slope, orbital velocity, displacement, Jacobian, velocity divergence (no wind velocity) |
| `curf.ocean_surface.probe` | stage | no ports; one model slot `sea` |

Both sea models can be reused only after the earlier calls complete, because each call overwrites the model's tile fields and query buffers on the call stream.

## Inputs and outputs

The two sea models have no model slots and no stage ports. A consumer binds them to an `IEnvironmentModel` slot, reserves a sample capacity, and calls `sample` (points) or `grid` (a regular grid).

The `curf.ocean_surface.probe` stage has no input or output ports, so it is not connected by flows. It has one model slot:

| Slot | Interface | Required | Meaning |
|---|---|---|---|
| `sea` | `IEnvironmentModel` 1.0 with the elevation capability | yes | The sea to evaluate. The `field` parameter must be one the sea provides. |

For each block the probe evaluates the grid once and writes a log line of the form `ocean_surface_probe: block <i> <field> <nx>x<ny> finite <count> rms <value>`; the value is not returned in any block.

## Parameters

Unit `1` means dimensionless. Defaults and ranges that the schema does not state come from `src/simulation/ocean_surface/spectrum/sea_inputs.cpp`, `src/simulation/ocean_surface/spectrum/sea_inputs.hpp`, `src/simulation/ocean_surface/cascade/cascade_plan.hpp` and `src/simulator/plugins/ocean_surface/model/sea_schema.hpp`. Unknown keys are refused.

### curf.ocean_surface.sea

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `epoch_gps_ns` | integer | ns | 0 |  | GPS time of the sea's time origin. The surface at an epoch is evaluated at the time offset from this epoch. |
| `seed` | integer | 1 | 0 | >= 0 | Seed of the sea realization (the random draw of the spectral amplitudes). |
| `sea_state` | integer | 1 | 3 | 0..9 | Sea state. Selects wind speed U10, significant wave height Hs and peak period Tp from the preset table below, with JONSWAP gamma 3.3 and spreading s_max 10. |
| `direction_deg` | number | deg | 0 | finite | Direction the waves travel toward, counterclockwise from +x (not a compass bearing). Wrapped to (-180, 180]. |
| `current_mps` | array[2] of number | m/s | [0, 0] | finite; magnitude <= 5 | Uniform surface current [x, y]. It Doppler-shifts every wave and is reported through `ISeaCurrent`. |
| `choppiness` | number | 1 | 1 | 0..1 | Horizontal displacement factor. 0 is the linear surface. |
| `mean_level_m` | number | m | 0 | finite | Mean water level z. |
| `overrides` | object |  | absent |  | Replacements for preset values. Each applies only when set. |
| `overrides.hs_m` | number | m | preset | (0, 30] | Significant wave height. |
| `overrides.tp_s` | number | s | preset | [1, 30] | Peak period. |
| `overrides.gamma` | number | 1 | 3.3 | [1, 10] | JONSWAP peak enhancement; 1 gives Pierson-Moskowitz. |
| `overrides.spreading_s_max` | number | 1 | 10 | [1, 100] | Peak exponent of the cos-2s directional spreading. |
| `overrides.wind_speed_mps` | number | m/s | preset | [0, 60] | Wind speed U10. It is recorded and returned as the wind field for radar models; it does not change the surface. A warning is logged when it is set. |
| `region` | object |  | absent |  | Scene area the sea must cover without visible repetition. The coarsest FFT tile is at least as large as the region extent. |
| `region.center_m` | array[2] of number | m | [0, 0] | finite | Region center [x, y]. |
| `region.extent_m` | array[2] of number | m | [2000, 2000] | (0, 100000] each | Region size [x, y]. |
| `region.spacing_m` | number | m | 0.25 | (0, 100] | Finest raster spacing of the sea. |
| `cascade` | array of object | 1 | automatic | 0 to 4 entries | Explicit FFT tiles, coarsest first. Omitted or empty selects the tiles automatically from the region and the spectrum. An explicit plan is checked: 1 to 4 tiles, sizes decreasing, the coarsest tile at least the region extent, contiguous disjoint wavenumber bands. |
| `cascade[]` | object |  | absent |  | One FFT tile. |
| `cascade[].size_m` | number | m | required | > 0; finite | Tile period. |
| `cascade[].n` | integer | 1 | required | even, 16..4096 | Samples per tile side. |
| `second_order` | object |  | absent |  | Second-order (bound) waves over every pair of free modes, from a low-rank expansion of the kernels: sharper crests and flatter troughs. |
| `second_order.enabled` | boolean |  | true |  | Adds the second-order correction. |
| `second_order.rank` | integer | 1 | 8 | 1..64 | Terms per second-order kernel in the low-rank expansion. |
| `max_device_bytes` | integer | bytes | 4294967296 (4 GiB) | >= 67108864 (64 MiB) | Most device memory the model may hold. Prepare, `reserve_samples` or a call that would need more fails with `work_limit`. |

The sea-state presets of `sea_state` (`src/simulation/ocean_surface/spectrum/sea_inputs.cpp`):

| `sea_state` | U10 (m/s) | Hs (m) | Tp (s) |
|---|---|---|---|
| 0 | 0.5 | 0.02 | 2.0 |
| 1 | 2.0 | 0.10 | 2.5 |
| 2 | 4.0 | 0.35 | 3.5 |
| 3 | 6.5 | 0.85 | 5.0 |
| 4 | 9.0 | 1.75 | 6.5 |
| 5 | 12.0 | 3.0 | 8.0 |
| 6 | 15.5 | 5.0 | 10.0 |
| 7 | 19.0 | 7.5 | 12.0 |
| 8 | 23.0 | 11.5 | 14.0 |
| 9 | 28.0 | 16.0 | 16.0 |

### curf.ocean_surface.components

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `epoch_gps_ns` | integer | ns | required |  | GPS time at which every phase is given (t = 0). |
| `mean_level_m` | number | m | 0 | finite | Mean water level z. |
| `components` | array of object | 1 | [] | length >= 0 | The waves. An empty list is an exactly flat sea at the mean level. |
| `components[]` | object |  | absent |  | One linear deep-water wave, given by amplitude, travel direction, angular frequency and phase. |
| `components[].amplitude_m` | number | m | required | >= 0; finite | Wave amplitude a. |
| `components[].direction_deg` | number | deg | required | finite | Direction the wave travels toward, counterclockwise from +x. |
| `components[].angular_frequency_rad_s` | number | rad/s | required | > 0; finite | Angular frequency. The wavenumber follows from the deep-water dispersion relation ([physics/ocean-surface.md](../../../explanation/simulation/physics/ocean-surface.md)). |
| `components[].phase_rad` | number | rad | required | finite | Phase phi. |

### curf.ocean_surface.probe

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `field` | string |  | required | one of `elevation`, `slope`, `orbital_velocity`, `wind_velocity`, `displacement`, `jacobian`, `velocity_divergence` | Environment field evaluated on the grid. The bound sea must provide it. |
| `origin_m` | array[2] of number | m | required |  | Scene-frame position [x, y] of the first grid point. |
| `spacing_m` | array[2] of number | m | required |  | Grid spacing [x, y]. |
| `nx` | integer | 1 | required | >= 1; <= 4096 | Grid points along x. |
| `ny` | integer | 1 | required | >= 1; <= 4096 | Grid points along y. |
| `t_s` | number | s | 0 | finite | Time after each block epoch at which the grid is evaluated. |

## How to enable

The file `tests/ocean_surface/model_smoke.yaml` is a complete pipeline: the sea model bound to the probe stage, with two blocks. It validates and runs with the plug-in given explicitly:

```bash
<install-prefix>/bin/curf-run tests/ocean_surface/model_smoke.yaml \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_ocean_surface_plugin.so --validate
```

```yaml
curf: {schema: 1}
models:
  ocean:
    type: curf.ocean_surface.sea
    params:
      epoch_gps_ns: 1400000000000000000
      seed: 7
      sea_state: 4
      direction_deg: 30.0
      current_mps: [0.3, 0.0]
      choppiness: 1.0
      overrides: {wind_speed_mps: 9.0}
      region: {center_m: [0.0, 0.0], extent_m: [600.0, 600.0], spacing_m: 1.0}
      cascade: []
      second_order: {enabled: true, rank: 8}
stages:
  probe:
    type: curf.ocean_surface.probe
    models: {sea: ocean}
    params:
      field: elevation
      origin_m: [-32.0, -32.0]
      spacing_m: [1.0, 1.0]
      nx: 64
      ny: 64
      t_s: 0.5
execution:
  run_id: 4
  device_budget_bytes: 2147483648
  pinned_budget_bytes: 8388608
  host_budget_bytes: 8388608
  blocks:
    - {block_index: 0, window_begin: 0, window_count: 1,
       epoch_gps_ns: 1400000000000000000}
    - {block_index: 1, window_begin: 1, window_count: 1,
       epoch_gps_ns: 1400000001000000000}
```

A sea from an explicit list of waves needs the same pipeline with a different model. This file validates with the same command:

```yaml
curf: {schema: 1}
models:
  ocean:
    type: curf.ocean_surface.components
    params:
      epoch_gps_ns: 1400000000000000000
      mean_level_m: 0.0
      components:
        - {amplitude_m: 0.5, direction_deg: 0.0, angular_frequency_rad_s: 1.2, phase_rad: 0.0}
        - {amplitude_m: 0.1, direction_deg: 40.0, angular_frequency_rad_s: 2.5, phase_rad: 1.0}
stages:
  probe:
    type: curf.ocean_surface.probe
    models: {sea: ocean}
    params:
      field: elevation
      origin_m: [-32.0, -32.0]
      spacing_m: [1.0, 1.0]
      nx: 64
      ny: 64
      t_s: 0.5
execution:
  run_id: 4
  device_budget_bytes: 2147483648
  pinned_budget_bytes: 8388608
  host_budget_bytes: 8388608
  blocks:
    - {block_index: 0, window_begin: 0, window_count: 1,
       epoch_gps_ns: 1400000000000000000}
```

Bound in a radar pipeline, the sea is a model of the `models` section that other models name in their `sea` slot. The excerpt below is the sea of the stepped-frequency SAR pipeline of `examples/simulation/scenarios/maritime/wake-sar` (see [sea_clutter](sea_clutter.md) for the clutter that reads it):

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
```

A scenario takes the sea, with the sea clutter that binds it, as its `sea: {surface, clutter}` section, whose two mappings are the params of this model and of `curf.sea_clutter.ocean` ([scenario reference](../scenario.md#sea)); `curf-run` expands it into the models `sea` and `ocean` and binds `ocean` in a scatter stage of its own, `sea_scatter` (targets run in `scatter`; in SAR the block writer records `scatter`'s carriers, none without targets, never the sea's, and names the sea clutter behind the IQ: [scenario reference](../scenario.md#sea-stages)), deriving the sea's `epoch_gps_ns` (the scenario epoch), the clutter's `frequency_hz` (the carrier) and its `max_block_rows` (the block size). This command validates the test-size case of the sea-clutter SAR example as such a scenario:

```bash
<install-prefix>/bin/curf-run <repo>/tests/simulator/sea_x_ss3_32m.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_ocean_surface_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_sea_clutter_plugin.so
```

A program can take the same section as `curf::Simulator`'s typed `SimulatorConfig::sea`, with this model and the mechanism linked into the Simulator's library ([embedding the simulator](../simulator-config.md#sea)).

## Cost and memory

- Device memory and run time are set by the cascade (each tile has `n x n` samples) and by the second-order correction (`second_order.rank` terms per kernel; `second_order.enabled: false` skips it). The automatic cascade uses power-of-two `n` up to 4096 for the finest tile and 2048 for the others (4096 for the coarsest tile when 2048 cannot reach the lowest wavenumber of the spectrum), and prefers the largest finest tile, then the fewest tiles, then the largest coarsest `n`, then the fewest total points.
- A larger `region.extent_m` raises the size of the coarsest tile, which must be at least the region extent.
- `max_device_bytes` (default 4 GiB, minimum 64 MiB) caps the memory. Prepare fails with `work_limit` when the second-order creation peak or the memory after prepare exceeds it; `reserve_samples` and each call fail with `work_limit` when they would add more than it. With second order on, the creation peak is logged at prepare (`create_peak_device_bytes`).
- `reserve_samples` allocates the FP64 times and positions of `sample`; a later reservation grows them. `sample` itself allocates nothing, copies nothing to the host and does not synchronize, so a call can be captured in a CUDA graph. `grid` reallocates a buffer that has to grow with `cudaMalloc`, so a `grid` call that grows its buffers cannot be captured.
- `curf.ocean_surface.components` evaluates the wave sum exactly; its cost grows with the number of waves times the number of points.

## Limits

- Deep water only: `curf.ocean_surface.components` uses the deep-water dispersion relation, and the open-ocean model is a deep-water spectrum.
- `overrides.wind_speed_mps` does not change the surface. It only sets the wind field that radar models read; setting it logs a warning.
- A surface current of magnitude above 5 m/s is refused.
- A cascade has 1 to 4 tiles with even `n` in 16..4096 and sizes decreasing, coarsest first; consecutive sizes must not have a ratio within 1e-3 of an integer. The coarsest tile must be at least the region extent and the band of each finer tile must start at or above 8 times the fundamental wavenumber of that tile; a plan that violates a rule is refused with the name of the rule.
- `curf.ocean_surface.components` provides no wind velocity, so it cannot be the `sea` of `curf.sea_clutter.ocean`, which requires a wind field.
- The probe does not implement stage planning (`IStagePlanning`), so a pipeline with `execution.memory_plan` cannot contain it: composition refuses it, so `--validate` reports it (exit 2), with `$.stages.probe: stage probe (curf.ocean_surface.probe) has no memory planning contract and cannot be used with execution.memory_plan` for `model_smoke.yaml` cut to one block with `execution.memory_plan: {pulses_per_block: 1}` ([../architecture.md](../../../explanation/simulation/architecture.md#memory-plan)).
- The probe has no ports and does not implement `IStageCapacity`; its registration does not declare `derives_capacity`.
- No model or stage of this plug-in implements `ICollectionStart`, so a pipeline that contains one refuses `Session::rearm` ([../architecture.md](../../../explanation/simulation/architecture.md#limits)).
- The probe returns nothing to the chain: its result is a log line. It evaluates one field of one grid with at most 4096 x 4096 points.
- The physical limits of the model are on [physics/ocean-surface.md](../../../explanation/simulation/physics/ocean-surface.md).

## Tests

All tests are registered under the `ocean_surface.` prefix.

```text
ocean_surface.inputs.presets_match_reference_table, ocean_surface.inputs.defaults,
ocean_surface.inputs.presets_resolve, ocean_surface.inputs.overrides_apply,
ocean_surface.inputs.direction_wraps, ocean_surface.inputs.pass_through,
ocean_surface.inputs.rejects_sea_state, ocean_surface.inputs.rejects_hs,
ocean_surface.inputs.rejects_tp, ocean_surface.inputs.rejects_gamma,
ocean_surface.inputs.rejects_spreading_s_max, ocean_surface.inputs.rejects_wind_speed,
ocean_surface.inputs.rejects_direction, ocean_surface.inputs.rejects_current,
ocean_surface.inputs.rejects_choppiness, ocean_surface.inputs.rejects_mean_level,
ocean_surface.inputs.rejects_region_extent, ocean_surface.inputs.rejects_region_spacing,
ocean_surface.inputs.rejects_region_center, ocean_surface.inputs.rejects_cascade_tile,
ocean_surface.inputs.rejects_second_order_rank, ocean_surface.plugin.lists_model,
ocean_surface.plugin.describes_model, ocean_surface.spectrum.reference_quadrature,
ocean_surface.spectrum.normalization, ocean_surface.spectrum.integral_equals_m0,
ocean_surface.spectrum.shape_matches_jonswap, ocean_surface.spectrum.peak_at_peak_frequency,
ocean_surface.spectrum.spreading_exponent, ocean_surface.spectrum.spreading_normalized,
ocean_surface.spectrum.spreading_matches_formula, ocean_surface.spectrum.spreading_large_s,
ocean_surface.spectrum.wavenumber_density_formula,
ocean_surface.spectrum.wavenumber_density_integral, ocean_surface.spectrum.band_limits,
ocean_surface.spectrum.band_limits_rejects_coarse_raster, ocean_surface.cascade.auto_sea_state_0,
ocean_surface.cascade.auto_sea_state_1, ocean_surface.cascade.auto_sea_state_3,
ocean_surface.cascade.auto_sea_state_5, ocean_surface.cascade.auto_sea_state_7,
ocean_surface.cascade.auto_sea_state_9, ocean_surface.cascade.explicit_valid,
ocean_surface.cascade.explicit_rejects_aliasing, ocean_surface.cascade.explicit_rejects_overlap,
ocean_surface.cascade.explicit_rejects_gap, ocean_surface.cascade.explicit_rejects_undersampled,
ocean_surface.cascade.explicit_rejects_integer_ratio,
ocean_surface.cascade.explicit_rejects_small_coarse_tile,
ocean_surface.cascade.explicit_rejects_five_tiles, ocean_surface.cascade.explicit_rejects_bad_tile,
ocean_surface.cascade.explicit_rejects_increasing_sizes,
ocean_surface.cascade.explicit_rejects_high_edge, ocean_surface.cascade.explicit_rejects_empty_band,
ocean_surface.realization.reference_statistics, ocean_surface.realization.band_membership,
ocean_surface.realization.deterministic, ocean_surface.realization.shared_bins_across_n,
ocean_surface.realization.draw_independent_of_tile_and_sea, ocean_surface.realization.draw_keying,
ocean_surface.realization.power_normalization, ocean_surface.realization.draw_statistics,
ocean_surface.evolution.sparse_host, ocean_surface.evolution.time_derivatives_host,
ocean_surface.evolution.variance_constant_host, ocean_surface.evolution.reference_forward_transform,
ocean_surface.evolution.sparse_gpu, ocean_surface.evolution.gpu_matches_host,
ocean_surface.evolution.variance_constant_gpu, ocean_surface.evolution.phase_speed,
ocean_surface.evolution.phase_speed_current, ocean_surface.evolution.ensemble_variance,
ocean_surface.evolution.ensemble_spectrum, ocean_surface.evolution.crest_sharpening,
ocean_surface.evolution.deterministic_gpu, ocean_surface.evolution.error_paths,
ocean_surface.evolution.excluded_bins_ignored, ocean_surface.evolution.device_memory,
ocean_surface.evolution.gpu_matches_host_large, ocean_surface.surface.linear_limit,
ocean_surface.surface.node_values, ocean_surface.surface.choppy_matches_reference,
ocean_surface.surface.inversion, ocean_surface.surface.interpolation_accuracy,
ocean_surface.surface.fold_over, ocean_surface.surface.moments,
ocean_surface.surface.points_match_grid, ocean_surface.surface.windowed_matches_one_shot,
ocean_surface.cascade_surface.label_exact_oracle, ocean_surface.cascade_surface.coarse_no_repeat,
ocean_surface.cascade_surface.matches_exact_sum, ocean_surface.cascade_surface.seams,
ocean_surface.cascade_surface.repetition, ocean_surface.cascade_surface.performance,
ocean_surface.model.factory, ocean_surface.model.grid_matches_surface,
ocean_surface.model.sample_matches_grid, ocean_surface.model.exact_sum,
ocean_surface.model.exact_sum_choppy, ocean_surface.model.epoch_invariance,
ocean_surface.model.tensor_validation, ocean_surface.model.memory_cap,
ocean_surface.model.buffer_growth, ocean_surface.model.defaults,
ocean_surface.model.automatic_cascade, ocean_surface.model.wind_log,
ocean_surface.model.smoke_validate, ocean_surface.model.smoke_run,
ocean_surface.bound_waves.kernels_limits, ocean_surface.bound_waves.exact_oracle,
ocean_surface.bound_waves.single_wave_choppy_oracle, ocean_surface.low_rank.oracle,
ocean_surface.low_rank.truncation, ocean_surface.low_rank.expansion,
ocean_surface.low_rank.slope_variance, ocean_surface.low_rank.slope_variance_c05,
ocean_surface.low_rank.slope_variance_c0, ocean_surface.low_rank.slope_variance_broad_c0,
ocean_surface.low_rank.kernel_reproduction, ocean_surface.low_rank.determinism,
ocean_surface.low_rank.error_paths, ocean_surface.low_rank.skewness,
ocean_surface.low_rank.mean_level, ocean_surface.sampling.new_fields_c0,
ocean_surface.sampling.new_fields_c1, ocean_surface.sampling.wind_velocity,
ocean_surface.sampling.multi_field_columns, ocean_surface.sampling.band_limit_bitwise,
ocean_surface.sampling.band_limit_cascade, ocean_surface.sampling.invalid_device_inputs,
ocean_surface.sampling.capture, ocean_surface.sampling.determinism,
ocean_surface.sampling.capacity_errors, ocean_surface.sampling.band_limit_skewness,
ocean_surface.sampling.band_limit_mean_level, ocean_surface.spectral_moments.matches_quadrature,
ocean_surface.spectral_moments.error_paths
```
