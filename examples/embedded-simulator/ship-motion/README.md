<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ships riding the sea

An X-band radar on the 25 m mast of a 120 m patrol ship watches a radar reflector on the
wheelhouse of a 30 m tug 2 km away. Both ships sail straight and ride a sea-state-4 sea:
each is a seakeeping model (`MotionKind::seakeeping`) whose heave, roll and pitch the model
computes from the waves under its waterplane. The program compares the reflector's range and
radial velocity with what the two tracks alone predict; the difference is the ships' motion on
the waves. One of the [embedded simulator examples](../README.md) (program `ship_motion`).

## What it shows

- **The ships** (`SimulatorConfig::motions`): a constant-velocity track and a seakeeping hull on
  it for each.
  - The patrol ship (models 0 and 1): heading east at 6 m/s; 120 m long, 15 m beam, 4.5 m draft,
    its center of gravity 2 m above the waterline (so its track is at z = 2 m: the hull sits at
    the waterline), natural periods of 7 s (heave), 11 s (roll) and 6 s (pitch), damping ratios
    0.2, 0.1 and 0.2.
  - The tug (models 2 and 3): heading west at 4 m/s, 2 km north; the ship-sea example's
    [tug](../../maritime/ship-sea-sar/README.md#the-ship) (waterline 24.36 m × 12.14 m,
    3 m draft, center of gravity 1.02 m above the waterline, natural periods of 4.20 s, 6.32 s
    and 3.64 s).
- **The radar** moves by the patrol ship's hull (`Platform::motion = 1`); its antenna is the
  receive array's one element and the transmit offset, 23 m above the center of gravity (25 m
  above the waterline), so it swings with the roll and the pitch. 9.41 GHz, 1 kW peak, an LFM
  pulse of 1 µs and 50 MHz (3 m in range), 256 pulses at 1 kHz (0.06 m/s Doppler bins), 240
  samples at 60 MHz from 12 µs, a beam of 5° by 20° (26 dB) mounted 90° to port.
- **The reflector** is a plain target of 100 m² on the tug (`PlainTarget::body` 3), on the
  wheelhouse roof, 7 m forward of and 12 m above its center of gravity, given in the
  configuration (`SimulatorConfig::targets`). For the last look it moves to the top of the tug's
  funnel, 20 m above the center of gravity (`update_targets`).
- **The sea** (`Sea::clutter` absent): the surface the ships ride, scattering nothing. Sea
  state 4, waves running north (on both ships' beam), over 600 m × 2400 m at 2 m.
- **Dwells.** The radar looks every 4 s (`execute(start)`). `setup()` prepares the first look,
  with the reflector on the tug, so it computes both ships' response for that look and the
  first `execute()` runs the prepared pipeline. Every later dwell is a pipeline built for it,
  which computes each ship's response again from a steady start a spin-up before the dwell
  (max(5, 1.1 / least damping) longest periods: about two minutes of sea); the tracks and the
  sea continue from the first dwell's start.
- **What the program measures.** The reflector's range (the strongest matched-filter lag) and
  radial velocity (the Doppler peak there, refined by a parabola through three bins), against the
  tracks' prediction at mid-dwell with the ships upright and level.
- **Self-check.** In every look the range within two range bins (6 m) of the tracks' prediction,
  the radial velocity within 6 m/s of it, and in at least one look the radial velocity more than
  one Doppler bin (0.06 m/s) away from it: the ships do move on the waves. A failed check prints
  what failed, and the program exits 1.

## Run

```bash
build/example-embedded/ship_motion
```

(Building: see the [index](../README.md#build-and-run).) It takes about 20 s: `setup()` builds the
first look's pipeline with both ships' response tables (the reflector is in the configuration),
and each later look a pipeline of its own (about 5 s each, most of it the spin-up of the two
response tables).

## Expected output

From a Release build; times vary, the other
values are the same on every run.

```text
setup: 6581.6 ms
dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   range_m (tracks)    radial_velocity_m_s (tracks)  wave_motion_m_s
    0       0.0  [1, 256, 240]        14.9     1.061e-10  7.21e-13   1998.6 ( 2000.6)          2.987 ( -0.229)                      3.215
    1    4000.0  [1, 256, 240]      5914.4     1.252e-10  7.21e-13   1998.6 ( 2000.0)         -2.054 ( -0.029)                     -2.025
    2    8000.0  [1, 256, 240]      6057.5     9.294e-11  7.21e-13   2003.6 ( 2000.4)          2.614 (  0.206)                      2.408
every dwell passed its checks
```

How to read it:

- **`execute_ms`.** The first look runs the pipeline `setup()` prepared (the ships' response
  was computed there, which is most of the `setup` line); each later look builds its own and
  computes the response again, which takes seconds.
- **Range.** The waves move the mast by a meter or less and the tug's wheelhouse roof and
  funnel top by up to a few meters: the range stays within about a bin (3 m) of the tracks'.
- **`wave_motion_m_s`.** The measured radial velocity minus the tracks': 2 to 3 m/s. Most of it
  is the tug's roll: the sea is on its beam, its roll period of 6.3 s is near the waves', and
  the reflector is 12 m to 20 m above its center of gravity. The patrol ship's mast adds tenths
  of a meter per second.
- **Signal.** The reflector stands about 20 dB above the noise in the mean power.

## What to change first

- **The hull.** Metacentric heights (`gm_t_m`, `gm_l_m`) instead of natural periods, the
  waterplane's shape and quadrature, or `SeakeepingMethod::rao` with a response-amplitude file
  (no spin-up: the cheap method per dwell).
- **The sea.** A higher sea state, head or following seas (`direction_deg`), clutter
  (a `sim::SeaClutter` in `Sea::clutter`, with a polarized antenna) so the radar sees the sea too.
- **Meshes on the ships** (OptiX): a hull mesh on a seakeeping model rotates about the hull's
  center of gravity; it can be a sea hull and a wake vessel at once.
- **Not available:** SAR's frequency domain refuses a seakeeping model.
