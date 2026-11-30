<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# land_clutter

## Purpose

The `land_clutter` plug-in adds statistical ground clutter to pulse-Doppler and FMCW scenes. It registers one scattering mechanism, `curf.land_clutter.clutter`. The mechanism lays a fixed grid of scalar scattering patches on the ground plane `z = 0`. For every transmission row it writes one carrier per patch, with a reflectivity sigma0 that depends on the grazing angle, a per-patch amplitude statistic (K, Weibull, log-normal or Rayleigh) and an optional wind-driven internal motion. The carriers go to `curf.simulation.stage.synthesize` through a `curf.simulation.stage.scatter` stage, alone or after other mechanisms such as `curf.simulation.scattering.points`.

The radar bands, the terrain presets, the reflectivity tables and the internal-motion law come from the private source-build library `land_physics`. Of these, [terrain](terrain.md) uses only the internal-motion law; the amplitude statistics are this plug-in's own code (`src/simulation/land_clutter/clutter/field.cu`). Their equations, sources and validation are on [physics/land-clutter.md](../../../explanation/simulation/physics/land-clutter.md). Terrain with relief and vegetation for SAR is [terrain](terrain.md) ([physics/terrain.md](../../../explanation/simulation/physics/terrain.md)).

The plug-in is `<install-prefix>/lib/curf/plugins/libcurf_land_clutter_plugin.so` (plug-in name `curf.land_clutter`).

## What it registers

| Type | Kind | Interface |
|---|---|---|
| `curf.land_clutter.clutter` | model | `IScatteringMechanism` 1.1, no capability bits (clutter publishes no truth); also `IModelBinder` |

The plug-in registers no stage. Its model slots are `timeline` and `waveform`.

## Inputs and outputs

The mechanism has no stage ports. It is bound in the `mechanism` list of a `curf.simulation.stage.scatter` stage, whose input is `pulse` (PulseBlock) and whose outputs are `carrier` (CarrierBatch) and `truth` (TruthRecord). Per transmission row and patch, the mechanism writes one carrier: a position on the ground plane (zero velocity), a scalar amplitude and labels.

| Slot | Interface | Required | Meaning |
|---|---|---|---|
| `timeline` | `ITimeline` 1.0 | yes | Carrier frequency (band of the presets, Billingsley motion), receive window and look-back (culling). Fast-time and dechirped timelines are supported; stepped-frequency (`fd_stepped`) timelines are refused with `not_supported`. |
| `waveform` | `IWaveform` 1.0 | yes | Bandwidth (automatic patch spacing `c / (2 B)`) and support (culling). |

## Parameters

Unit `1` means dimensionless. Defaults and ranges that the schema does not state come from `src/simulator/plugins/land_clutter/stage/schema.cpp` and `src/simulator/plugins/land_clutter/stage/mechanism.cpp`. Unknown keys are refused. Errors found by the model name the key, for example `$.models.clutter.params.regions[1]`.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `receive_span` | string |  | `hull` | one of `hull`, `unbounded` | Receive-span culling mode. `hull` (default) culls patches whose two-way delay lies outside the receive span of each transmission row (amplitude 0 in their fixed carrier slot). `unbounded` disables that culling; it is slower and is used to check that culling changes nothing heard. With pulse-Doppler history, patches heard beyond the look-back then fail the run. |
| `max_patches` | integer | 1 | 100000 | >= 1; <= 2147483647 | Declared limit on patches (carriers per source transmission). A larger total over all regions is refused at composition with the count; patches are never thinned. |
| `motion_phasors` | integer | 1 | 32 | >= 1; <= 1024 | Number M of random phasors of each patch's internal-motion process. |
| `regions` | array of object | 1 | required | 1..256 regions | Clutter regions. A patch belongs to a region when its center lies inside the region shape. |
| `regions[]` | object |  | absent |  | One clutter region. |
| `regions[].shape` | object |  | required |  | Exactly one of `annulus` or `polygon`. |
| `regions[].shape.annulus` | object |  | absent |  | Annular sector on z = 0. |
| `regions[].shape.annulus.center_m` | array[2] of number | m | required | each coordinate finite and within 1e9 m of the origin | Center [x, y]. |
| `regions[].shape.annulus.range_m` | array[2] of number | m | required | 0 <= min < max <= 1e9 | Range interval [min, max] from the center. |
| `regions[].shape.annulus.azimuth_deg` | array[2] of number | deg | [-180, 180] (full circle) | 0 < max - min <= 360; may wrap | Azimuth interval [min, max], counterclockwise from +x. |
| `regions[].shape.polygon` | array of array[2] of number | m | absent | 3..1024 vertices, each coordinate finite and within 1e9 m of the origin | Simple polygon on z = 0 with vertices [x, y]: consecutive vertices distinct, nonzero area, not self-intersecting. |
| `regions[].terrain` | object |  | required |  | Reflectivity sigma0 of the region; exactly one of `preset`, `gamma_db` or `sigma0_table`. |
| `regions[].terrain.preset` | string |  | absent | one of `urban`, `mountains`, `forest_high_relief`, `forest_low_relief`, `agricultural_high_relief`, `agricultural_moderate_relief`, `agricultural_low_relief`, `desert_marsh_grassland` | Terrain class: tabled low-angle land clutter below 2 deg, constant gamma above. The band is the one containing the timeline carrier; in the 4 to 8 GHz gap between S and X band it is the band whose edge is nearer in log frequency. A carrier outside 30 MHz to 12 GHz is refused unless `gamma_db` or `sigma0_table` is given. |
| `regions[].terrain.gamma_db` | number | dB | absent | finite | Constant gamma: sigma0 = gamma sin(grazing angle), used at every frequency. |
| `regions[].terrain.sigma0_table` | object |  | absent |  | sigma0 against grazing angle: 2 to 64 nodes, grazing strictly increasing in [0, 90] deg, linear in dB between nodes, not extrapolated. A block whose grazing span (over its patch centers) leaves the range from the first to the last node is refused when the block runs, not at validation, so start the table at a grazing angle at or below the lowest the radar sees (0 is allowed): a radar a few meters up sees well below 0.5 deg at long range. |
| `regions[].terrain.sigma0_table.grazing_deg` | array of number | deg | required | 2..64 values, strictly increasing, in [0, 90] | Grazing angle of each node. |
| `regions[].terrain.sigma0_table.sigma0_db` | array of number | dB | required | same length as `grazing_deg` | sigma0 of each node. |
| `regions[].distribution` | one of | |  | one object per `family` | Amplitude statistics at unit mean power, selected by family: k (shape nu in [0.05, 1000]), weibull (amplitude shape in [0.1, 50]), lognormal (standard deviation of ln power in [0.01, 8]) or rayleigh (no shape). Default: k with nu = 1. k and rayleigh are exact at every time; weibull and lognormal set each patch's static amplitude, which wind modulates. |
| `regions[].distribution<0>` | object |  | absent |  | K: sqrt(texture) times complex Gaussian speckle; texture Gamma(nu, 1/nu). Exact at every time, with or without wind. |
| `regions[].distribution<0>.family` | string |  | required | one of `k` |  |
| `regions[].distribution<0>.shape` | number | 1 | required | >= 0.05; <= 1000; finite | Texture gamma shape nu. |
| `regions[].distribution<1>` | object |  | absent |  | Weibull amplitude of each patch's static value. With wind, the motion modulates the patch's own power, so the time-averaged power follows the family but a fixed-time snapshot does not; use k or rayleigh when fixed-time statistics must be exact. |
| `regions[].distribution<1>.family` | string |  | required | one of `weibull` |  |
| `regions[].distribution<1>.shape` | number | 1 | required | >= 0.1; <= 50; finite | Amplitude shape. |
| `regions[].distribution<2>` | object |  | absent |  | Log-normal power of each patch's static value. With wind, the motion modulates the patch's own power, so the time-averaged power follows the family but a fixed-time snapshot does not; use k or rayleigh when fixed-time statistics must be exact. |
| `regions[].distribution<2>.family` | string |  | required | one of `lognormal` |  |
| `regions[].distribution<2>.shape` | number | 1 | required | >= 0.01; <= 8; finite | Standard deviation of ln power. |
| `regions[].distribution<3>` | object |  | absent |  | Complex Gaussian speckle; exact at every time. |
| `regions[].distribution<3>.family` | string |  | required | one of `rayleigh` |  |
| `regions[].wind_mps` | number | m/s | 0 (internal motion off) | 0, or 0.44704..26.8224 (1 to 60 mph); the schema bounds it to [0, 26.8224] and setup refuses values between 0 and 0.44704 | Wind speed for the internal motion of the patches. With wind the carrier must lie in 30 MHz to 12 GHz. |
| `regions[].patch_spacing_m` | number | m | auto: c / (2 B), B the bound waveform bandwidth | (0, 1e5] | Square patch spacing. Auto needs a waveform bandwidth above 0 and a result of at most 1e5 m. |
| `regions[].seed` | integer | 1 | 0 | >= 0 | Seed of the region's keyed draws. |
| `motion_reference_epoch_gps_ns` | integer | ns | collection epoch of the timeline at bind |  | GPS time origin of the internal-motion clock. A re-armed Session keeps it, so the motion evolves across dwells. |

The scenario front end takes the same content under a top-level `clutter` section (modes `pd` and `fmcw` only); `patch_spacing_m` may be written `auto` and `wind_mps` may be written `off` there ([../scenario-reference.md](../scenario.md)).

## How to enable

`examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml` is a pulse-Doppler scenario with a `clutter` section; `curf-run` expands it into the model above, binds the scatter stage to `[clutter]` (or `[points, clutter]` when the scenario has targets), and sizes the work limits from `max_patches`. The file validates with the plug-ins it uses loaded explicitly:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_land_clutter_plugin.so
```

Its clutter section:

```yaml
clutter:
  max_patches: 28000  # just above the region's patch count
  regions:
    - shape: {annulus: {center_m: [0, 0], range_m: [300, 6000], azimuth_deg: [-10, 10]}}
      terrain: {gamma_db: -20}
      distribution: {family: k, shape: 1.0}
      wind_mps: 10
      patch_spacing_m: auto
      seed: 11
```

`examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml` (a preset terrain with Weibull statistics) and `examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml` (a `sigma0_table` with log-normal statistics) use the same section; the airborne file also needs `libcurf_dsp_beamforming_plugin.so`, and the FMCW file needs `libcurf_dsp_fmcw_fft_plugin.so`.

The same section is `SimulatorConfig::clutter` of `curf::Simulator` (`sim::LandClutter`), which links this model's core into its library, so a program needs no plug-in file ([land clutter through the Simulator](../simulator-config.md#land-clutter)).

## Cost and memory

- Patches per region are the lattice cells (spacing `d`) whose centers lie in the region shape; the total over all regions is checked against `max_patches` and never thinned. Carriers per transmission row equal the patch count.
- The static field (lattice indices, region index, the static statistic and texture, region constants and reflectivity tables) is one device allocation taken from the executor's setup pool, so it counts against `execution.device_budget_bytes` and appears in the memory plan as the model's resident bytes.
- The work-limit check per block counts per path three f64 coordinates, three floats and one complex float (44 bytes) over `patches x rows` paths; the scenario front end sizes `execution.work_limits` from `max_patches`.
- Each block the host checks the nominal transmission pairing, the transmit-position box and the region hulls; a CUDA kernel then writes the carriers without a host read-back or synchronization.
- Patches whose two-way delay lies outside the receive span of a row (including pulse-Doppler look-back) get amplitude 0 in their fixed slot (`receive_span: hull`); they are still carried, so culling does not reduce the carrier count.

## Limits

- Pulse-Doppler and FMCW only. Stepped-frequency timelines are refused by the model, and a SAR scenario with a `clutter` section is refused by the scenario front end ("clutter applies to modes pd and fmcw"); SAR terrain uses [terrain](terrain.md). A bistatic scenario with `clutter` is refused.
- The ground is the plane `z = 0`: no relief and no vegetation height.
- Carriers are scalar; there are no HH/VV polarimetric channels.
- A carrier outside 30 MHz to 12 GHz is refused for presets and for wind; give `gamma_db` or `sigma0_table`.
- The reflectivity of presets and of constant gamma is `gamma sin(grazing angle)` up to 90 deg. The model has no quasi-specular or near-nadir term, so the altitude-line return of a look-down platform is underestimated; a `sigma0_table` can supply a near-nadir rise.
- A `sigma0_table` is bounded and never extrapolated: a block whose grazing span leaves the table range is refused when it runs (`land clutter region N: the block's grazing span [low, high] deg ... leaves its sigma0_table`), while `--validate` passes.
- `max_patches` is a declared limit: a larger total is refused at composition, not thinned.
- A region with `weibull` or `lognormal` statistics and wind has a fixed-time snapshot that does not follow the family; use `k` or `rayleigh` when fixed-time statistics must be exact.
- Auto patch spacing needs a bound waveform with bandwidth above 0 and a spacing of at most 1e5 m.
- The mechanism provides no truth records. When no other bound mechanism provides truth (`curf.simulation.scattering.points` does), the pipeline must set `execution.truth_enabled: false`.
- The physical limits of the model are on [physics/land-clutter.md](../../../explanation/simulation/physics/land-clutter.md).

## Tests

Mechanism and pipeline tests. The `land_clutter.` tests here check the mechanism; all but `grid_counts`, `auto_spacing`, `refusals` and `contract_info` run on the GPU. The two `physics.pipeline.` tests run the example scenarios through the installed `curf-run`. How to run a named test is in [the testing guide](../../../../tests/README.md).

```text
land_clutter.grid_counts, land_clutter.auto_spacing, land_clutter.refusals,
land_clutter.contract_info, land_clutter.carrier_layout, land_clutter.determinism,
land_clutter.default_distribution, land_clutter.sigma0_per_terrain, land_clutter.mean_power,
land_clutter.distribution_fit, land_clutter.motion_autocorrelation, land_clutter.motion_spectrum,
land_clutter.motion_off, land_clutter.receive_span, land_clutter.distribution_with_wind,
land_clutter.block_bounds, physics.pipeline.land_clutter, physics.pipeline.ground_clutter_examples
```
