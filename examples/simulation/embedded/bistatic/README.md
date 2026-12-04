<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bistatic pulse-Doppler with a moving receiver

An L-band surveillance radar on a 15 m tower transmits; a receiver on an aircraft 8 km away,
flying north at 1500 m, listens. Both watch an airliner at 5 km altitude. Each dwell the program
hands the Simulator the receiver aircraft's knots (`update_platform` with the receiver's entity
ID) and steers each antenna side in its own platform's frame (`update_beam` with an
`AntennaSide`). One of the [embedded simulator examples](../README.md) (program `bistatic`).

## What it shows

- **The geometry** (`SimulatorConfig::platforms`): a `PlatformRole::transmitter` (entity 1) on a
  linear motion model without velocity at (0, 0, 15) m, and a `PlatformRole::receiver`
  (entity 2) on knots: 8000 m east, flying north (+y) at 60 m/s, 1500 m up, its body x axis along
  its heading (attitude 90° about z). The first dwell's receiver knots are in the configuration,
  so the later ones replace knots and re-arm the pipeline in place.
- **The radar.** 1.3 GHz, 20 kW peak, an LFM pulse of 10 µs and 5 MHz, 64 pulses at 4 kHz
  (75 km of unambiguous range sum), 400 samples at 10 MHz from 60 µs: range sums of 18 to 30 km
  in 30 m bins. Noise factor 3.
- **The beams.** Transmit: 3° in azimuth by a 20° fan in elevation (30 dB); receive: 30° by 40°
  (15 dB). In the bistatic geometry an analytic pattern must not be pitched or rolled, so each
  side is steered in azimuth only, toward the airliner, in its own platform's frame.
- **The target.** An airliner of 20 m², 5 km up, flying west at 200 m/s, on two knots per dwell.
- **The first dwell in the configuration.** The airliner on two knots over the first dwell
  (`SimulatorConfig::targets`) and both beams on it (`SimulatorConfig::beam`, a transmit and a
  receive beam), with the receiver's knots: `setup()` prepares that dwell, and the first
  `execute()` runs it as prepared.
- **Dwells.** Three; from the second on each gets new receiver knots (`update_platform`), new
  airliner knots (`update_targets`) and both beams (`update_beam` with a side). The third dwell
  also halves the pulse to 5 µs (`update_waveform`).
- **What the program measures.** The range sum R_t + R_r = c × (delay of the strongest
  matched-filter lag), and the Doppler of a DFT over the pulses at that lag; the truth is the
  program's own geometry at mid-dwell, the Doppler −(dR_t/dt + dR_r/dt) / λ wrapped into the PRF
  (the echo's phase is −2π f τ). The SNR is the range-Doppler peak against the noise there
  (pulses × N × the replica's energy).
- **Self-check.** In every dwell the range-Doppler peak stands at least 20 dB above the noise,
  the range sum is within two bins (60 m) of the truth and the Doppler within one Doppler bin
  (62.5 Hz). A failed check prints what failed, and the program exits 1.

## Run

```bash
build/example-embedded/bistatic
```

(Building: see the [index](../README.md#build-and-run).) It takes about 1 s.

## Expected output

From a Release build; times vary, the other
values are the same on every run.

```text
setup: 510.2 ms
dwell  start_ms  shape           execute_ms  mean_power_W  noise_W   peak_SNR_dB  range_sum_m (true)    doppler_Hz (true)  tx_beam_deg  rx_beam_deg  change
    0     0.000  [1, 64, 400]       23.14     2.305e-13  1.20e-13         41.8   23114.0 ( 23099.3)   1312.5 ( 1328.9)        26.57       -29.74  first dwell (prepared by setup)
    1    16.000  [1, 64, 400]       24.27     2.290e-13  1.20e-13         42.2   23084.0 ( 23094.4)   1312.5 ( 1328.7)        26.57       -29.72  receiver knots, airliner, beams
    2    32.000  [1, 64, 400]       24.28     1.756e-13  1.20e-13         39.5   23084.0 ( 23089.5)   1312.5 ( 1328.4)        26.58       -29.70  receiver knots, airliner, beams, 5 us pulse
every dwell passed its checks
```

How to read it:

- **Shape.** `[1, 64, 400]`: one receive channel, 64 pulses, 400 samples; each dwell lasts
  64 / 4 kHz = 16 ms.
- **`execute_ms`.** The first dwell runs the pipeline `setup()` prepared with the configuration's
  airliner and beams; the later ones re-arm it in place with their new beams (each side's
  beam turns only its own antenna). The times shown were measured when a beam change still
  rebuilt the pipeline, so the later dwells now run faster than shown.
- **Power.** The echo fills 100 of the 400 samples, so the mean power is about twice the noise
  (k T F B = 1.2e-13 W); the airliner sits about 20° above the transmit fan's center and 23°
  above the receive beam's, which costs about 17 dB. The coherent range-Doppler peak is still
  about 40 dB above the noise, 3 dB less with the shorter pulse.
- **Range sum.** The lag is the echo's leading edge, so the measured sum is within a 30 m bin of
  the truth.
- **Doppler.** The airliner closes on both the tower and the receiver; the bistatic Doppler is
  the sum of the two range rates over λ.

## What to change first

- **The receiver's flight.** `receiver()` is the program's own; knots for either platform (the
  transmitter too, `update_platform(1, ...)`) apply in place when the platform already had
  knots.
- **The direct path.** `advanced.synthesis.direct_path` adds the transmitter-to-receiver signal
  (refused only when a receive phase center would sit on the transmit one).
- **Forward scatter.** `TargetTrajectory::silhouette_area_m2` adds a target's forward-scatter
  lobe, strong when the target crosses the baseline.
- **What is not allowed in bistatic.** Clutter, terrain, sea and meshes, SAR and FMCW, polarized
  or table antennas, and STC are refused.
