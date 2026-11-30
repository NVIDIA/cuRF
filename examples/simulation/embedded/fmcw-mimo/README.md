<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FMCW with TDM-MIMO

A 77 GHz automotive radar in the bumper of a car waiting at a junction: two transmit antennas
take turns ramp by ramp in front of four receive elements (TDM-MIMO), which gives a virtual
array of eight elements half a wavelength apart. The car ahead pulls away; a pedestrian crosses
12 m away, 20° to the left. The program forms what an FMCW processor forms (range FFT, Doppler
DFT per transmit antenna, angle DFT over the virtual array) and compares each target's range,
radial velocity and azimuth with the truth. One of the [embedded simulator examples](../README.md)
(program `fmcw_mimo`).

## What it shows

- **The ramps** (`SimulatorConfig::ramp`, `Mode::fmcw`): sawtooth up-ramps of 40 µs and
  7.5 THz/s (300 MHz), one every 50 µs (`timing.prf_hz` 20 kHz); 256 beat samples per ramp at
  10 MHz from 2 µs after the ramp's start. Range bins of c fs / (2 slope N) = 0.78 m, up to
  100 m.
- **TDM-MIMO.** `antenna.array.tx_offsets_body_m` holds the two transmit antennas 2λ apart,
  `rx_offsets_body_m` the four receive elements λ/2 apart, all along body y; `ramp.tx_sequence`
  {0, 1} alternates them, so ramp k transmits from antenna k mod 2 (`pulse_info()` reports it).
- **The radar.** 20 dBm, patch beams of 60° by 15° (17 dB), noise factor 10; the radar stands
  0.5 m up in the bumper on a linear motion model without velocity (a platform at rest away
  from the origin).
- **The targets.** The car ahead: 10 m², 25 m on boresight, pulling away at 3 m/s. The
  pedestrian: 1 m², 12 m away at 20°, walking across at 1.4 m/s. The first dwell's knots are in
  the configuration (`SimulatorConfig::targets`, from the start to `pulses / prf_hz`), so
  `setup()` prepares that dwell; each later dwell gets their knots over it (`update_targets`).
- **Dwells.** Three frames; the third has 256 ramps instead of 128 (`update_timing`), which
  halves the Doppler bin. Every FMCW dwell after the first is a pipeline built for it.
- **Processing.** Range: a DFT of each ramp's samples; the beat of a target at range R is
  slope × 2R / c. Doppler: a DFT over each virtual element's ramps (every second ramp, 100 µs
  apart); the beat is LO × conj(RX), so a receding target has a positive Doppler 2v/λ. Angle:
  the eight virtual elements at the target's range and Doppler, the second antenna's ramps
  brought back by the Doppler phase of their 50 µs delay, then a beam scan from −60° to 60°.
- **Self-check.** In every dwell each target's range is within one range bin (0.78 m) of the
  truth and its beat frequency within one bin of slope × 2R / c, its radial velocity within one
  Doppler bin and its azimuth within 3°. A failed check prints what failed, and the program
  exits 1.

## Run

```bash
build/example-embedded/fmcw_mimo
```

(Building: see the [index](../README.md#build-and-run).) It takes about 1 s.

## Expected output

From a Release build; times vary, the other
values are the same on every run.

```text
setup: 575.5 ms
dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   target      beat_kHz (expected)  range_m (true)    velocity_m_s (true)  azimuth_deg (true)
    0     0.000  [4, 128, 256]       31.86     9.207e-11  4.00e-13  car          1250.0 ( 1251.4)     24.98 ( 25.01)      3.04 (  3.00)          0.00 (  0.00)
                                                                            pedestrian    585.9 (  600.9)     11.71 ( 12.01)     -0.61 ( -0.48)         20.00 ( 19.98)
    1     6.400  [4, 128, 256]       21.44     9.211e-11  4.00e-13  car          1250.0 ( 1252.3)     24.98 ( 25.03)      3.04 (  3.00)          0.00 (  0.00)
                                                                            pedestrian    585.9 (  600.7)     11.71 ( 12.01)     -0.61 ( -0.48)         19.75 ( 19.94)
    2    12.800  [4, 256, 256]       21.09     9.207e-11  4.00e-13  car          1250.0 ( 1253.8)     24.98 ( 25.06)      3.04 (  3.00)          0.00 (  0.00)
                                                                            pedestrian    585.9 (  600.5)     11.71 ( 12.00)     -0.46 ( -0.48)         20.00 ( 19.88)
every dwell passed its checks
```

How to read it:

- **Shape.** `[4, 128, 256]`: four receive channels, 128 ramps (64 per transmit antenna), 256
  beat samples; the third dwell has 256 ramps.
- **Start.** A dwell lasts its ramps: 128 × 50 µs = 6.4 ms.
- **`execute_ms`.** The first dwell runs the pipeline `setup()` prepared with the configuration's
  targets; every later FMCW dwell is a pipeline built for it (a dechirped timeline cannot
  restart).
- **Power.** The noise is k T F B with F = 10 and B = 10 MHz: 4.0e-13 W.
- **Beat and range.** The beat is a whole bin (39 kHz, 0.78 m) of the range FFT, so the measured
  range is the truth rounded to the bin.
- **Velocity.** One Doppler bin is λ / (2 × 64 × 100 µs) = 0.30 m/s, 0.15 m/s with 256 ramps;
  the pedestrian's radial velocity is small (it walks across).
- **Azimuth.** Eight virtual elements give a beam about 14° wide; the peak is found on a 0.25°
  grid.

## What to change first

- **The array.** More receive elements or transmit antennas (up to 64 rows each); keep
  `tx_sequence` naming every transmit antenna and the ramp count a whole number of repetitions.
- **The ramp.** Slope, duration and the ramp interval set range resolution, maximum range and
  the unambiguous velocity λ / (4 × the sequence's period); the ramp changes only through
  `setup()`.
- **The scene.** Each target is a knot trajectory; add land clutter (`SimulatorConfig::clutter`)
  for a road surface, as the [land clutter example](../land-clutter/README.md) does in
  pulse-Doppler.
