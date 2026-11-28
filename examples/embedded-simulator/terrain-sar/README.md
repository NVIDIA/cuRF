<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SAR over terrain

An X-band stepped-frequency SAR on an aircraft 4 km up and 7 km south collects two apertures over
a patch of rolling mixed countryside. The terrain (`SimulatorConfig::terrain`) is generated on
the GPU from a seed: elevation, land cover (fields, hedgerows, trees, roads), canopy and soil;
the terrain clutter turns its ground, canopy layers and trunks into scatterers with shadowing,
speckle and wind-blown vegetation. One of the [embedded simulator examples](../README.md)
(program `terrain_sar`).

## What it shows

- **The radar.** `Mode::sar`, `SampleDomain::frequency`: 9.6 GHz, 2 kW peak, 200 steps of
  0.75 MHz (150 MHz, 1 m in range; 200 m unambiguous), 256 pulses at 400 Hz (0.64 s apertures
  of 77 m, about 1.7 m in cross-range), the ideal frequency-domain pulse of 10 µs of energy,
  noise factor 3. The scene reference point is the scene center, the delay support ±0.5 µs.
- **The antenna.** The terrain clutter writes diagonal [HH, VV] carriers, so the antennas must
  be polarized (`AntennaType::polarized`): a Gaussian beam of 3° by 8° (32 dB), vertical.
- **The aircraft** flies east at 120 m/s on a linear motion model: the clutter's automatic
  visibility interval reads the platform's poses when the pipeline is prepared, so `setup()`
  needs a motion that covers the first dwell (a motion model, or knots in the configuration).
- **The terrain** (`sim::Terrain`): a 256 m surface at 0.5 m, preset `rolling_mixed`, seed 11;
  its clutter over the middle 100 m (`clutter.region`), patches of 0.5 m (the ideal pulse has no
  bandwidth for the automatic spacing), vegetation in a 5 m/s wind.
- **Dwells.** Two apertures; the beam points at the scene center from the aperture's middle:
  the first aperture's in the configuration (`SimulatorConfig::beam`), so `setup()` prepares the
  first dwell, the second's by `update_beam`. Terrain is set by `setup()` only, and every dwell after
  the first is a pipeline built for it, which generates the surface again (from the same seed:
  the same ground).
- **What the program measures.** The clutter-to-noise ratio, and from range profiles of the
  pulses (Σ_k Z[p, k] exp(+i 2π f_k 2r / c) at differential slant range r) the mean power at the
  ranges the region covers (|r| ≤ 50 m: ±50 m of ground at 30° of grazing is ±43 m, plus the
  relief) against the ranges outside it (|r| ≥ 70 m).
- **Self-check.** In both apertures the clutter-to-noise ratio is above 10 dB and the region's
  ranges stand at least 10 dB above the ranges outside it. A failed check prints what failed,
  and the program exits 1.

## Run

```bash
build/example-embedded/terrain_sar
```

(Building: see the [index](../README.md#build-and-run).) It takes about 2 s.

## Expected output

From a Release build; times vary, the other
values are the same on every run. The surface model also prints a warning on stderr, once per
pipeline it builds, that the `rolling_mixed` preset's road fraction is met only in part on so
small a surface ("the parcel boundaries hold 11836 road cells, fewer than the 13107 that
land_cover.fractions.road asks for"); it does not change the checks.

```text
setup: 1601.9 ms
dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  region_vs_outside_dB  beam_az_deg  beam_el_deg  change
    0       0.0  [1, 256, 200]       328.3     2.210e-10  2.40e-13    29.6                  25.5        90.00       -29.74  first dwell (prepared by setup)
    1     640.0  [1, 256, 200]      1098.4     2.197e-10  2.40e-13    29.6                  25.9        90.63       -29.74  beam re-pointed (rebuilt)
every dwell passed its checks
```

How to read it:

- **Shape.** `[1, 256, 200]`: one channel, 256 pulses, 200 frequency steps.
- **Power.** The noise bandwidth of the ideal pulse is samples / energy = 20 MHz:
  k T F B = 2.4e-13 W; the terrain stands about 30 dB above it.
- **Region against outside.** The ranges outside the region hold the receiver noise and the
  region's sidelobes only, about 25 dB below the region.
- **Beam.** The beam's azimuth follows the aircraft (90° at the first aperture's middle), its
  elevation is the depression to the scene center.
- **`execute_ms`.** The first dwell runs the pipeline `setup()` prepared with the configuration's
  beam; the second is a pipeline built for it, which generates the surface again (the setup()
  line pays for the first).

## What to change first

- **The landscape.** `SurfacePreset::flat_farmland` or `hilly_forest`, or set the relief, the
  land-cover fractions, soil and vegetation templates (`TerrainSurface`).
- **Bigger scenes.** The surface's layers take 38 bytes per cell of device memory outside the
  device budget; the [rural example](../../../docs/simulator/embedded-interface.md#the-full-size-rural-example)
  runs 1 km.
- **Objects.** `Terrain::objects` stand boxes on the surface that shadow the clutter, and with
  OptiX meshes can stand on them (see the [meshes example](../meshes/README.md)).
- **An LFM pulse.** It allows the automatic patch spacing; an imager must then divide by its
  spectrum (see `sim::SarDescription`).
