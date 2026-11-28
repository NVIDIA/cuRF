<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sea clutter in pulse-Doppler and in SAR

The ocean surface and its sea clutter (`SimulatorConfig::sea`): a sea-state-4 JONSWAP sea is
generated on the GPU, and the sea clutter samples it on a grid of 1 m patches (Bragg waves toward
and away, specular, breakers, speckle, hydrodynamic modulation). A coastal pulse-Doppler radar
looks out over it at low grazing, and an airborne SAR looks down at it at 35°. One of the
[embedded simulator examples](../README.md) (program `sea_clutter`).

## What it shows

- **The sea** (`sim::Sea`, the same for both radars but centered on each one's patch): seed 7,
  sea state 4 (the preset's wind and wave height), the waves running toward −x
  (`direction_deg` 180, toward the coastal radar), over 96 m at 0.25 m without second-order
  waves; the clutter's patches every 1 m.
- **Pulse-Doppler.** A coastal radar 25 m up (a linear motion model without velocity) looks
  along +x at a 64 m by 32 m patch 500 to 564 m away: under 3° of grazing. 9.4 GHz, 200 W peak,
  an LFM pulse of 1 µs and 50 MHz (3 m in range), 128 pulses at 2 kHz, 132 samples at 60 MHz from
  3 µs. The sea clutter writes diagonal [HH, VV] carriers, so the antennas are polarized: a
  Gaussian beam of 2° by 20° (30 dB), horizontal (HH, as marine radars). Dwell 1 adds a buoy of
  10 m² in the patch (`update_targets`).
- **SAR.** An aircraft 3 km up and 4.3 km south flies east at 100 m/s (a linear motion model)
  over a 32 m patch: 35° of grazing. Stepped frequency, 128 steps of 1.5 MHz (192 MHz, 100 m
  unambiguous), 64 pulses at 400 Hz, the ideal pulse, a beam of 3° by 8° (32 dB, vertical)
  mounted on the patch (`pattern_to_body`: 90° left of the track, 35° down), so the first
  aperture runs the pipeline `setup()` prepared. Two apertures.
- **Every dwell after the first is a pipeline built for it**: the sea and the clutter cannot
  restart for a next collection, and creating them again takes about 5 s. The sea's time origin
  stays at the first dwell's start, so the waves continue; the clutter's speckle and Bragg phase
  start afresh, so the clutter decorrelates at every dwell boundary.
- **What the program measures.** The clutter-to-noise ratio; the matched-filter (pulse-Doppler)
  or range-profile (SAR) power over the patch's ranges against the ranges outside it; in
  pulse-Doppler the Doppler centroid of the sea (the power-weighted mean frequency of the
  compressed patch lags, away from the buoy) and the buoy's peak against the sea's mean.
- **Self-check.** In every dwell the patch stands at least 10 dB above the ranges outside it; in
  pulse-Doppler the Doppler centroid is positive and below 300 Hz (waves running toward the
  radar: the Bragg waves at about 10 Hz plus the surface's drift and orbital motion), and the
  buoy stands at least 15 dB above the sea; in SAR the clutter-to-noise ratio is above 3 dB. A
  failed check prints what failed, and the program exits 1.

## Run

```bash
build/example-embedded/sea_clutter
```

(Building: see the [index](../README.md#build-and-run).) It takes about 25 to 35 s (four pipelines
with a sea, at 6 to 8 s each).

## Expected output

From a Release build; times
vary, the other values are the same on every run.

```text
pulse-Doppler setup: 6924.8 ms
dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  patch_vs_outside_dB  centroid_Hz  buoy_SCR_dB  change
    0       0.0  [1, 128, 132]        10.8     4.243e-10  7.21e-13    27.7                 22.7          9.5            -  first dwell
    1      64.0  [1, 128, 132]      5707.2     5.530e-09  7.21e-13    38.8                 15.8         10.0         21.3  buoy added (rebuilt)
SAR setup: 6253.5 ms
dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  patch_vs_outside_dB  aircraft_x_m  change
    0       0.0  [1, 64, 128]         9.7     1.653e-11  1.54e-13    20.3                 23.9          -4.8  first dwell (prepared by setup)
    1     160.0  [1, 64, 128]      5606.3     1.628e-11  1.54e-13    20.2                 23.8          11.2  next aperture (rebuilt)
every dwell passed its checks
```

How to read it:

- **`execute_ms`.** The first dwell of each radar runs the pipeline `setup()` prepared
  (milliseconds); the second is a pipeline built for it (seconds).
- **Power.** The sea stands 20 to 40 dB above the noise; the mean power changes from dwell to
  dwell because the clutter decorrelates at the boundary (and, in pulse-Doppler dwell 1, by the
  buoy).
- **Centroid.** About 10 Hz: the Bragg waves that run toward the radar (about 10 Hz at X band)
  dominate at this grazing angle.
- **`buoy_SCR_dB`.** In dwell 0 there is no buoy, and the column shows `-`.
- **`aircraft_x_m`.** The aircraft's position at the aperture's middle (from the description's
  phase centers): it moves 16 m per aperture.

## What to change first

- **The sea.** `sea_state` 0 to 9, `overrides` (wave height, peak period, spreading, wind), the
  direction, a current, second-order waves; a bigger `region` at a coarser `spacing_m` for
  longer ranges.
- **The clutter.** Switch components off (`components.speckle`, `breaking`, ...) to see each
  one's share; the C band works as well as the X band.
- **Hulls and wakes.** `Sea::hulls` hides the patches behind a ship's hull, and
  `SimulatorConfig::wakes` lays its wake over the sea (see the
  [vessel-wake example](../vessel-wake/README.md)); both need OptiX.
