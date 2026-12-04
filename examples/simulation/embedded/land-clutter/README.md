<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Land clutter under a moving platform

An X-band pulse-Doppler radar on a helicopter 1000 m up, flying east at 60 m/s, looks down at
farmland 2 to 5 km away. The ground is the land clutter model (`SimulatorConfig::clutter`), set
once by `setup()`; each dwell the program moves the helicopter with knots and, after two dwells,
turns the beam from 30° ahead of broadside to broadside. It compares the clutter's Doppler
centroid with what the beam direction predicts. One of the
[embedded simulator examples](../README.md) (program `land_clutter`).

## What it shows

- **The radar.** 9.5 GHz, 1 kW peak, an LFM pulse of 5 µs and 5 MHz (30 m in range), 128 pulses
  at 5 kHz (30 km unambiguous; 39 Hz Doppler bins), 300 samples at 10 MHz from 13 µs (slant
  ranges of 1950 to 6450 m), noise factor 3.
- **The beam.** A Gaussian fan of 6° in azimuth and 30° in elevation (24 dB), level: the fan
  covers the 11° to 27° of depression to the region. It is steered in azimuth only: 60° from the
  track (30° ahead of broadside) in dwells 0 and 1, given in the configuration
  (`SimulatorConfig::beam`), and 90° in dwell 2 (`update_beam`).
- **The ground** (`sim::LandClutter`): one annular sector 2 to 5 km from the start point, 30° to
  120° from +x, terrain preset `agricultural_low_relief`, Weibull amplitudes of shape 1.2, no
  wind. The patch spacing is automatic, c / 2B = 30 m: about 18,000 patches
  (`max_patches` 30,000). The device budget is raised to 2 GiB for the clutter's carriers.
- **The helicopter.** Level flight east at 60 m/s on two knots per dwell: the first dwell's in
  the configuration (`SimulatorConfig::platforms`), so `setup()` prepares that dwell, the later
  ones by `update_platform`.
- **What the program measures.** The clutter-to-noise ratio of the whole window, and the
  Doppler centroid: the peak of the slow-time power spectrum (Hann window) averaged over every
  sample. The prediction is 2v cos(azimuth) cos(depression) / λ at the region's middle (3.5 km of
  ground range, 16° of depression): positive for the patches ahead, which approach.
- **Self-check.** In every dwell the clutter-to-noise ratio is above 10 dB and the centroid
  within 150 Hz of the prediction (the beam spans about 170 Hz of Doppler over the region's
  depression angles). A failed check prints what failed, and the program exits 1.

## Run

```bash
build/example-embedded/land_clutter
```

(Building: see the [index](../README.md#build-and-run).) It takes about 1 s.

## Expected output

From a Release build; times vary, the other
values are the same on every run.

```text
setup: 678.3 ms
dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  beam_az_deg  centroid_Hz (predicted)  change
    0     0.000  [1, 128, 300]       16.78     3.080e-11  1.20e-13    24.1         60.0    1835.9 (  1828.2)      first dwell (prepared by setup), beam 60 deg
    1    25.600  [1, 128, 300]       21.57     3.065e-11  1.20e-13    24.1         60.0    1835.9 (  1828.2)      platform knots
    2    51.200  [1, 128, 300]       97.55     2.976e-11  1.20e-13    23.9         90.0       0.0 (     0.0)      platform knots, beam 90 deg
every dwell passed its checks
```

How to read it:

- **`execute_ms`.** Dwell 0 runs the pipeline `setup()` prepared with the configuration's knots
  and beam; dwell 1 changes only the platform's knots and is applied to the prepared pipeline in
  place; dwell 2 also turns the beam and is applied in place as well. The times shown were
  measured when a beam change still rebuilt the pipeline, so dwell 2 now runs about as fast as
  dwell 1.
- **Power.** The noise is k T F B = 1.2e-13 W; the clutter stands about 24 dB above it.
- **Centroid.** 30° ahead of broadside the ground approaches at v cos(60°) = 30 m/s along the
  beam, about 1.8 kHz; at broadside the centroid is 0 Hz.
- **The ground repeats.** The clutter's draws are keyed by the region's seed and the lattice
  cell, so the same ground comes back every dwell; the receiver noise does not repeat.

## What to change first

- **The terrain.** Another preset (`sim::ClutterTerrainPreset`), a `gamma_db`, or a sigma0
  table against grazing angle; more regions (polygons or annuli, up to 256).
- **Internal motion.** `wind_mps` (0.45 to 26.8 m/s) spreads each patch's Doppler (Billingsley);
  its clock starts at the first dwell and continues across rebuilt dwells.
- **Range ambiguity.** At a higher PRF, clutter beyond the unambiguous range folds in only with
  `timing.history_pulses` (earlier pulses' echoes); this example keeps the ground within one PRI.
- **A moving platform's checks.** For a platform that moves, the clutter's geometry rules (no
  patch under the transmitter, grazing within a table) are not checked before the dwell: a dwell
  that breaks one fails while it runs and leaves the Simulator broken.
