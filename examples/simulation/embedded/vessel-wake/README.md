<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# A vessel's wake on the sea

An X-band stepped-frequency SAR looks at a 32 m patch of a sea-state-3 sea that a 60 m vessel
has just crossed. The vessel's wake (`SimulatorConfig::wakes`) is its surfactant film, which
damps the short waves, its bubbles and its stern foam over the last two minutes; the sea clutter
samples the wake in place of the plain sea. The program compares the patch with the same aperture
of the same sea without the vessel. One of the [embedded simulator examples](../README.md)
(program `vessel_wake`).

**Needs a build with the complex scene (OptiX):** a vessel is a mesh. Without it `setup()`
refuses the vessel with `not_supported` at `wakes.vessels`; the program then prints a line that
starts with `skipped: built without the complex scene` and exits 0.

## What it shows

- **The radar.** `Mode::sar`, `SampleDomain::frequency`: 9.65 GHz, 1 kW, 128 steps of 1.5 MHz
  (0.8 m in range, 100 m unambiguous), 64 pulses at 200 Hz, the ideal pulse; a polarized beam of
  3° by 8° (32 dB, vertical) mounted 90° left of the track and 35° down. The aircraft flies east
  at 100 m/s, 3 km up and 4.3 km south of the patch (a linear motion model): 35° of grazing.
- **The sea** (`sim::Sea`): sea state 3, waves toward −y, over 160 m at 0.5 m; the clutter's 1 m
  patches over the middle 32 m.
- **The vessel.** A 60 × 10 × 8 m box hull (`meshes[0]`), its center on the waterline, on a
  constant-velocity track heading east at 7 m/s along the patch's middle (`MotionModel` 1); its
  center is 48 m east of the patch center at the first dwell, so its stern has just left the
  patch. The hull does not scatter (`MeshMethod::none`): the radar sees the vessel through its
  wake only.
- **The wake** (`sim::Wakes`): film, bubbles (`bubble_source_m` 4.5) and foam over at most 120 s
  (`max_age_s`); the Kelvin waves are off (their grids take the most time and memory).
- **The comparison.** A first Simulator runs the same configuration without the meshes and the
  wakes, one aperture. Both use the same seeds and the same run key, so their sea, speckle and
  receiver noise are the same: in dwell 0 the difference is the wake alone.
- **Dwells.** Two apertures with the wake; the second is a pipeline built for it (the sea and the
  wake cannot restart), the sea's and the track's clocks continuing from the first dwell's start.
- **What the program measures.** The mean power of range profiles of the pulses over the patch's
  differential slant ranges (|r| ≤ 13 m), with the wake and without it.
- **Self-check.** The wake darkens the patch: dwell 0 at least 1 dB below the sea without the
  vessel at the same instant, and dwell 1 (0.32 s later, a sea of the same statistics) at least
  1 dB below it too. A failed check prints what failed, and the program exits 1.

## Run

```bash
build/example-embedded/vessel_wake
```

(Building: see the [index](../README.md#build-and-run).) It takes about 20 s: three pipelines
with a sea, two of them with the wake.

## Expected output

From a Release build with OptiX; times vary,
the other values are the same on every run.

```text
setup: plain sea 7262.2 ms, with the vessel's wake 8324.5 ms
sea    dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   patch_power  vs_plain_dB
plain      0       0.0  [1, 64, 128]        87.3     1.715e-11  1.54e-13    8.116e-09
wake       0       0.0  [1, 64, 128]       111.3     3.610e-12  1.54e-13    1.669e-09         -6.9
wake       1     320.0  [1, 64, 128]      7679.5     3.491e-12  1.54e-13    1.612e-09         -7.0
every dwell passed its checks
```

In a build without OptiX:

```text
skipped: built without the complex scene (wakes.vessels: a wake vessel is a mesh, which needs the complex scene, which this build lacks (it was built without the OptiX headers))
```

How to read it:

- **`patch_power`.** About 7 dB lower with the wake: the film damps the Bragg waves, which carry
  most of the sea's return at 35° of grazing in VV. The film darkens the whole 32 m patch, not
  only a strip along the track: just behind a 10 m beam the film is wider than the patch.
- **Dwell 1.** The film, bubbles and foam continue across the rebuilt dwell (see the
  [interface](../../../../docs/reference/simulation/simulator-config.md#wakes)); its darkening is the same
  within the sea's change over 0.32 s.

## What to change first

- **The Kelvin waves.** `components.kelvin` true adds them (and their grids' memory and time);
  `kelvin_history_s` and `kelvin_k_max_rad_m` bound their cost.
- **A visible ship.** Give the hull a scattering method (`po`) and list it in `Sea::hulls` so it
  hides the patches behind it.
- **A real hull.** `MeshSource::obj` names an OBJ file; the wake takes the hull's waterline
  length and beam from the mesh.
- **Pulse-Doppler.** The wake works there too, but in a short pulse-Doppler dwell the film,
  bubbles and foam reach the sea clutter mostly through its breakers, so SAR shows the wake
  better.
