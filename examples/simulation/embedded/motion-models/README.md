<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Motion models and explicit pulse times

A coastal S-band radar on a 20 m mast watches four targets that the Simulator moves itself,
each by one of the scenario's built-in motion models (`SimulatorConfig::motions`), so the
program hands over no knots per dwell. The pulses follow a staggered schedule given as explicit
transmit times (`Timing::pulse_times_s`). The antenna comes back to the sector every 2 s
(`execute(start)`). One of the [embedded simulator examples](../README.md) (program
`motion_models`).

## What it shows

- **The models** (model i is the scenario's `kinematics.m<i>`):
  - m0, linear without velocity: the mast at (0, 0, 20) m, which the radar's platform moves by
    (`Platform::motion = 0`);
  - m1, a constant-velocity track: a boat heading west at 10 m/s from (3000, 500, 2) m;
  - m2, a constant-turn-rate track: an aircraft at 800 m, 150 m/s, heading north and turning
    left at 0.05 rad/s;
  - m3 and m4: a stationary track at (7000, 1500, 300) m and an oscillation over it (heave 2 m
    over 4 s, sway 1 m over 6 s): a hovering helicopter;
  - m5, sampled: a drone's knots, every 0.5 s over the first 5 s (a sampled model does not
    extrapolate, so its knots must cover every dwell that evaluates it).
- **The targets** are plain targets (`TargetUpdate::plain`) at the origin of their bodies, given
  in the configuration (`SimulatorConfig::targets`), so `setup()` prepares the first dwell:
  boat 50 m², aircraft 10 m², helicopter 5 m², drone 1 m². With a plain target the scene is the
  scenario's own scene with bodies, and every target update rebuilds the pipeline.
- **The radar.** 3 GHz, 25 kW peak, an LFM pulse of 10 µs and 10 MHz (15 m bins), a 30° by 20°
  beam (18 dB) along +x, 600 samples at 10 MHz from 15 µs (echoes starting from 2.25 to
  11.25 km), noise factor 3.
- **Explicit pulse times.** `timing.prf_hz` 0 and 48 transmit times cycling through PRIs of 250,
  280 and 310 µs (dwell 0), then 300, 340, 320 and 290 µs (dwell 1, `update_timing`). A dwell
  with non-uniform times lasts until its last window ends: last pulse + sample delay + samples /
  rate.
- **Dwells.** Three looks 2 s apart (`execute(start)`); every motion clock counts from the first
  dwell's start, so the targets move on between the looks. Dwell 2 sends the helicopter away
  (`update_targets` with three targets).
- **Self-check.** In every look, each target present has a matched-filter peak (summed over the
  pulses) at least 13 dB above the noise floor (the median lag) within two range bins (30 m) of
  its true range, which the program computes from its own evaluation of each model at mid-dwell;
  the helicopter, once gone, leaves nothing above 6 dB at its range. A failed check prints what
  failed, and the program exits 1.

## Run

```bash
build/example-embedded/motion_models
```

(Building: see the [index](../README.md#build-and-run).) It takes about 1 s.

## Expected output

From a Release build; times vary, the other
values are the same on every run.

```text
setup: 545.6 ms
dwell  start_ms  duration_ms  shape           execute_ms  mean_power_W  noise_W   target      model        range_m (true)    peak_dB  change
    0     0.000       13.205  [1, 48, 600]       22.99     3.495e-11  1.20e-13  boat        track cv      3042.9 ( 3041.4)     51.5  first dwell (prepared by setup)
                                                                                       aircraft    track turn    5156.4 ( 5158.1)     29.7  
                                                                                       helicopter  oscillation   7165.0 ( 7164.4)     25.0  
                                                                                       drone       sampled       9008.8 ( 9006.8)     17.8  
    1  2000.000       14.785  [1, 48, 600]       16.59     3.574e-11  1.20e-13  boat        track cv      3027.9 ( 3021.6)     49.1  pulse times
                                                                                       aircraft    track turn    5096.5 ( 5093.8)     31.3  
                                                                                       helicopter  oscillation   7165.0 ( 7164.6)     25.0  
                                                                                       drone       sampled       9008.8 ( 9005.8)     17.7  
    2  4000.000       14.785  [1, 48, 600]       17.74     3.643e-11  1.20e-13  boat        track cv      2997.9 ( 3001.9)     50.9  helicopter gone
                                                                                       aircraft    track turn    5021.5 ( 5017.4)     32.1  
                                                                                       helicopter  oscillation   7150.1 ( 7164.2)     -0.8  (absent)
                                                                                       drone       sampled       9008.8 ( 9005.0)     17.4  
every dwell passed its checks
```

How to read it:

- **Start and duration.** The looks start at 0, 2 and 4 s; a dwell lasts its schedule: 13.2 ms
  for the first schedule, 14.8 ms for the second.
- **`execute_ms`.** The first look runs the pipeline `setup()` prepared with the configuration's
  targets; the second is rebuilt for the new schedule and the third for the target update (a
  scene with plain targets rebuilds every target update).
- **Ranges.** The boat closes by 20 m every look, the aircraft by about 70 m as it turns, the
  helicopter bobs by less than a meter in range (it sways across the line of sight), the drone
  crosses. The measured range is the echo's leading edge, within a 15 m bin.
- **`peak_dB`.** The peak against the noise floor; the absent helicopter shows only noise.

## What to change first

- **The models.** Serpentine tracks, oscillations over a moving base (a ship's roll and pitch
  over its track), a model with its own `reference` epoch.
- **The radar on a model.** The platform may move by a track or an oscillation too
  (`Platform::motion`); a sampled model cannot be a platform's motion (give its knots as the
  platform's trajectory).
- **Knots and models together.** Trajectory targets (`TargetUpdate::targets`) mix with plain
  ones; each then rides a sampled body of its own.
- **Pulse times.** Any finite, strictly increasing times from 0, one per pulse; a uniform list
  lasts one interval past its last pulse.
