<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bistatic pulse-Doppler

An X-band (10 GHz) pulse-Doppler transmitter on a static site and a receiver on
a platform of its own, 2.06 km away, share ideal time and frequency, so the
receiver knows every transmit time and carrier phase. Three Swerling-0 targets
sit on the bistatic grid at the first pulse: each range-rate sum
dR_t/dt + dR_r/dt is a whole number of Doppler bins (λ · PRF / pulses =
4.68 m/s) and each range sum R_t + R_r a twentieth of a range-sum bin
(c / sample rate = 14.99 m) short of a whole number, so the pulse's half-open
support starts just before a sample. Target 2 is seen at a bistatic angle of
99.7°.

| Variant | Receiver | What it shows |
| --- | --- | --- |
| `static-receiver.yaml` | at rest at (2000, 500, 10) m | range sums and range-rate sums of the three targets |
| `moving-receiver.yaml` | flying at 20 m/s along −x | the receiver's motion enters each range-rate sum; the target velocities are chosen so the sums stay on the grid |
| `moving-direct-path.yaml` | as `moving-receiver`, with `radar.synthesis: {direct_path: true}` | the direct TX-to-RX signal at the baseline's range sum L = 2.06 km and range-rate sum dL/dt = −19.4 m/s |
| `forward-scatter.yaml` | at rest at (5005.78, 0, 10) m, 5.01 km from the transmitter | three identical targets with a forward-scatter lobe at bistatic angles of 179°, 175° and 150°; the script also runs the scene without the `forward_scatter` keys (`forward-scatter-off`) |

The scenario names its platforms and gives the radar its roles:

```yaml
platforms:
  tx_site: {position_m: [0, 0, 10]}
  rx_site: {position_m: [2000, 500, 10], velocity_m_s: [-20, 0, 0], attitude: [1, 0, 0, 0]}
radar:
  transmitter: {platform: tx_site}
  receivers:
    - {platform: rx_site}
```

The bistatic maps are range sum by range-rate sum: the detection writer names
the axes `range_sum_m` and `range_rate_sum_m_s` (and keeps `doppler_hz`). See
the [bistatic physics](../../../../../docs/explanation/simulation/physics/bistatic.md).

## Run

Set `SDK` to the installed Simulation SDK prefix and run from the checkout root:

```bash
python3 examples/simulation/scenarios/pulse-doppler/bistatic/bistatic.py --sdk "$SDK" --run RUN_NAME
```

The script runs the variants with every plugin installed in `SDK`
into `data/output/RUN_NAME/<variant>/` beneath this directory (it first
writes `forward-scatter-off.yaml`, `forward-scatter.yaml` without its
`forward_scatter` keys, into `data/output/RUN_NAME/`), then writes
`metrics.json` and one range-sum/Doppler SVG per variant
(`<variant>-range-sum-doppler.svg`, truth marked by circles) there and prints
the tables below. `--analyze-only` analyzes an existing run again.

The truth is evaluated in FP64 from the scenario at the first pulse: range sum,
range-rate sum, bistatic angle β and received power
P_t G_t G_r λ² σ / ((4π)³ R_t² R_r²) (the direct path: L, dL/dt and
P_t G_t G_r (λ / 4πL)²), with σ the mean forward-scatter RCS for a target that
has one. For each, the script takes the map peak within three
bins of the truth cell and the strongest CFAR detection within two bins, and
reports the detection's coordinates against truth, its error in bins, and its
peak power relative to target 1 against the truth power ratio.

## Results

Run `20261112` (installed SDK, `data/output/20261112/`):

| Variant | Target | β | Range sum truth / measured (m) | Error (bins) | Range-rate sum truth / measured (m/s) | Error (bins) | Power vs target 1, truth / measured (dB) | Peak over noise (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static-receiver | 1 | 47.1° | 4496.1 / 4496.9 | +0.05 | -28.11 / -28.11 | 0.00 | 0.00 / 0.00 | 60.4 |
| static-receiver | 2 | 99.7° | 2697.4 / 2698.1 | +0.05 | 18.74 / 18.74 | 0.00 | 5.32 / 5.32 | 65.7 |
| static-receiver | 3 | 12.0° | 8993.0 / 8993.8 | +0.05 | -42.16 / -42.16 | 0.00 | -9.20 / -9.22 | 51.2 |
| moving-receiver | 1 | 47.1° | 4496.1 / 4496.9 | +0.05 | -28.11 / -28.11 | 0.00 | 0.00 / 0.00 | 60.4 |
| moving-receiver | 2 | 99.7° | 2697.4 / 2698.1 | +0.05 | 18.74 / 18.74 | 0.00 | 5.32 / 5.32 | 65.7 |
| moving-receiver | 3 | 12.0° | 8993.0 / 8993.8 | +0.05 | -42.16 / -42.16 | 0.00 | -9.20 / -9.22 | 51.2 |
| moving-direct-path | 1 | 47.1° | 4496.1 / 4496.9 | +0.05 | -28.11 / -28.11 | 0.00 | 0.00 / 0.00 | 60.1 |
| moving-direct-path | 2 | 99.7° | 2697.4 / 2698.1 | +0.05 | 18.74 / 18.74 | 0.00 | 5.32 / 5.32 | 65.5 |
| moving-direct-path | 3 | 12.0° | 8993.0 / 8993.8 | +0.05 | -42.16 / -42.16 | 0.00 | -9.20 / -9.22 | 50.9 |
| moving-direct-path | direct path | – | 2061.6 / 2068.6 | +0.47 | -19.40 / -18.74 | +0.14 | 68.24 / 67.68 | 127.8 |

Every target is detected at the bins of its truth range sum and range-rate sum
in all three variants. The range-sum error is the twentieth of a bin by which
the targets were placed short of the grid (bin centers are reported); the
range-rate sums are exact. Per-leg spreading holds: the measured powers
relative to target 1 match the R_t² R_r² truth ratios to 0.02 dB. The moving
receiver changes each range-rate sum through its own leg (the target
velocities were chosen to keep the sums on the grid), so its table matches the
static one. The direct path, not on the grid, is detected at the cell nearest
L and dL/dt (0.47 and 0.14 bins away) with 128 dB over noise; its power falls
0.6 dB short of the free-space truth ratio, the straddle loss of an off-grid
cell. Its compressed pulse ends 42 range-sum bins short of target 2, so the
targets keep their peaks; peak over noise is taken over the map's median
power, which the direct path's sidelobes raise by 0.27 dB.

## Forward scatter

`forward-scatter.yaml` gives each target `forward_scatter: {silhouette_area_m2: 2}`
on its 10 m² monostatic RCS. The RCS model adds a forward lobe, an incoherent
sum:

```text
mean σ(β) = σ_mono + (4π A² / λ²) [2 J1(x) / x]²,  x = (2π / λ) sqrt(A / π) (π − β)
```

At 10 GHz and A = 2 m² the peak is 5.59e4 m² (47.5 dBsm), the first null
1.31° off the forward direction and half power 0.55° off it. The three
targets sit at β = 179°, 175° and 150° on Doppler bins 0, −6 and +6 (target 2
flies away from the baseline at 322 m/s, target 3 closes at 54 m/s), the
direct path off. The script runs the same scene without the `forward_scatter`
keys and compares the map power at each target's truth cell (same geometry,
noise draw and cell) with the law, at the first pulse and averaged over the
CPI ((mean of sqrt σ over the pulses)², for the moving targets):

Run `20261112-fs2` (installed SDK of this branch, `data/output/20261112-fs2/`):

| Target | β | Mean σ (m²) | Predicted enhancement (dB) | Over the CPI (dB) | Measured (dB) |
| --- | --- | --- | --- | --- | --- |
| 1 | 179.0° | 3582.2 | 25.54 | 25.54 | 25.53 |
| 2 | 175.0° | 51.8 | 7.14 | 7.25 | 7.28 |
| 3 | 150.0° | 10.2 | 0.08 | 0.08 | 0.08 |

The measured enhancement matches the law to 0.03 dB once target 2's motion is
included: its bistatic angle falls to 174.91° over the CPI, toward the lobe's
next maximum. All three targets are detected at their truth bins in both runs
(range-sum error under 0.3 bin, range-rate sums exact); with forward scatter
target 1 rises to 83.5 dB over noise against 58.0 dB without.

**Why the direct path stays off.** A target near β = 180° lies almost on the
baseline, so its range sum R_t + R_r is the baseline L: 0.19 m above L for
target 1 and 4.8 m for target 2, both inside the direct path's 15 m range-sum
cell (bin 334). The static platforms put the direct path at zero range-rate
sum, target 1's Doppler bin, where it is 37 dB stronger than target 1 even
with the lobe (63 dB without it); target 2, six Doppler bins away, is 56 dB
below it and would rest on the direct path's Doppler sidelobes. So the
near-forward targets are separable only with the direct path off (direct-path
cancellation is later work), and target 2 needs a range-rate sum of its own:
near β = 180° the range-rate sum is v · (u_t + u_r) with |u_t + u_r| = 2 cos(β/2),
0.087 at 175°, so one Doppler bin (4.68 m/s) takes 54 m/s across the baseline.
