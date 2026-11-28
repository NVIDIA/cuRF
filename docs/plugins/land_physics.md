# land_physics

## Purpose

`land_physics` is not a plug-in. It is a static library, target `cuRF::land_physics` (`curf_land_physics`), in `land_physics`. It holds the shared land-clutter tables and rules: the radar bands and the band rule, the terrain presets, the reflectivity sigma0 against grazing angle, and the Billingsley internal-motion law. The plug-ins [land_clutter](land_clutter.md) and [terrain](terrain.md) link it, and so do the unit tests of the tables. `land_clutter` uses all of it; `terrain` includes only `curf/simulation/land/internal_motion.hpp` (the internal-motion law). The static library is internal: it is not installed and a plug-in author outside the repository cannot link it. Its headers are under `include/curf/simulation/land/` (with compatibility headers under `include/curf/land_physics/`), and both are installed with the SDK's headers; the namespace is `curf::land_clutter`.

The tables, equations, sources and validation are on [physics/land-clutter.md](../physics/land-clutter.md).

## What it registers

Nothing. The library has no `curf_plugin_register` entry point, no `.so`, and registers no stage or model. Its tables reach a pipeline only through `curf.land_clutter.clutter` of [land_clutter](land_clutter.md); its internal-motion law also through `curf.terrain.clutter` of [terrain](terrain.md).

## Inputs and outputs

The library has no ports and no slots. Its interface is four headers (all host C++; the lookups that the patch kernels use are header-only and compile in CUDA code):

| Header | Provides |
|---|---|
| `curf/simulation/land/bands.hpp` | `Band` (`vhf`, `uhf`, `l`, `s`, `x`), `band_info`, `select_band`. A carrier is mapped to the band whose edges contain it (a shared edge goes to the upper band); in the 4 to 8 GHz gap the nearer edge in log frequency wins, ties to the lower band. A carrier outside [30 MHz, 12 GHz] or not finite returns `not_supported`. |
| `curf/simulation/land/terrain_presets.hpp` | `TerrainPreset` (the eight preset names of `curf.land_clutter.clutter`), `preset_table`, `parse_terrain_preset`, the Billingsley table per band and angle class, the constant-gamma value at 10 GHz and per band, and the default amplitude distribution of a preset (K with nu = 1). |
| `curf/simulation/land/reflectivity.hpp` | `ReflectivitySpec` (preset, constant gamma or user table), `build_reflectivity_table` (builds the trivially copyable `ReflectivityTable` on the host), `check_grazing_span`, and `sigma0(table, grazing_rad)` (the same code on host and device). |
| `curf/simulation/land/internal_motion.hpp` | `billingsley_internal_motion(wind_mps, carrier_hz, motion)`, the DC/AC ratio and shape functions, and `billingsley_ac_velocity` (inverse CDF of the Laplace law). |

## Parameters

The library reads no configuration. Its fixed constants:

| Name | Value | Unit | Effect |
|---|---|---|---|
| Band edges and nominal frequencies | VHF 30 to 300 MHz (167 MHz); UHF 0.3 to 1 GHz (435 MHz); L 1 to 2 GHz (1230 MHz); S 2 to 4 GHz (3240 MHz); X 8 to 12 GHz (9200 MHz) | Hz | Edges select the band of a carrier; the nominal frequency scales the preset's constant gamma. |
| `kTabledLowHz`, `kTabledHighHz` | 30e6, 12e9 | Hz | Carriers outside are refused for presets and for wind. |
| `kBillingsleyTopDeg` | 2 | deg | Top of the tabled low-angle data. |
| `kConstantGammaStartDeg` | 5 | deg | Start of the constant-gamma region. |
| `kMaxReflectivityAnchors` | 64 | 1 | Most nodes of a reflectivity table (a user `sigma0_table` has 2 to 64). |
| Wind span | 1 to 60 mph (0.44704 to 26.8224 m/s) | m/s | Wind outside the span is refused unless it is 0 (internal motion off). |

## How to enable

The library is not enabled by itself. It is linked by `libcurf_land_clutter_plugin.so` and `libcurf_terrain_plugin.so`; enable one of those ([land_clutter](land_clutter.md), [terrain](terrain.md)).

## Cost and memory

Host table lookups at setup; the patch kernels evaluate `sigma0` and `billingsley_ac_velocity` on the device from a `ReflectivityTable` of at most 64 nodes and a few constants per region. The library holds no device memory of its own.

## Limits

- Presets and constant gamma give `gamma sin(grazing angle)` up to 90 deg; there is no near-nadir or quasi-specular term. A user table can add one.
- The nominal band frequencies of VHF, UHF, S and X are marked in the source as unverified; only L (1230 MHz) is marked verified. They scale only a preset's constant gamma between bands.
- The library is internal to the repository: it is not installed, although its headers are installed with the SDK's.

## Tests

These tests check the library alone (host tables and the device lookups):

```text
land_clutter.billingsley_table, land_clutter.gamma_table, land_clutter.preset_names,
land_clutter.band_selection, land_clutter.band_refusals, land_clutter.preset_curves,
land_clutter.transition_continuity, land_clutter.monotone_curves, land_clutter.worked_example,
land_clutter.constant_gamma, land_clutter.user_table, land_clutter.grazing_span,
land_clutter.internal_motion_formulas, land_clutter.internal_motion_published,
land_clutter.internal_motion_refusals, land_clutter.ac_velocity_host,
land_clutter.ac_velocity_guards, land_clutter.nan_grazing, land_clutter.lookup_bounds,
land_clutter.preset_default_distribution, land_clutter.device_reflectivity,
land_clutter.device_ac_velocity, land_clutter.device_upload_refusals,
land_clutter.device_nan_and_guards
```
