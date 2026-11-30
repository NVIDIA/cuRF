<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ground clutter: short-range FMCW example

See [Land clutter parameters](../../../../../docs/reference/simulation/plugins/land_clutter.md) for model parameters and limits.

`fmcw-ground-clutter.yaml` puts log-normal ground clutter (`curf.land_clutter.clutter`,
plugin `curf.land_clutter`) and four point targets in front of a 77 GHz
FMCW radar 0.5 m above the road, and runs the scenario's FMCW chain: range
FFT, Doppler FFT and CA-CFAR. The scatter stage binds `[points, clutter]`. The
pulse-Doppler examples are in
[`examples/simulation/scenarios/land-clutter/pulse-doppler`](../pulse-doppler/README.md).

## Run

Set `SDK` to the installed Simulation SDK prefix and run from the checkout root:

```bash
python3 examples/simulation/scenarios/land-clutter/fmcw/fmcw_ground_clutter.py --sdk "$SDK" --run my-run
```

The script runs the scenario through `$SDK/bin/curf-run` with every
installed plugin into `data/output/<run>/` in this directory (`raw/`,
`detections/`, `metrics.json` and SVG figures) and prints the metrics;
`--analyze-only` analyzes an existing run again. The run takes under a second.

## The scene

- 300 MHz ramps of 20 us (15 THz/s) every 40 us, 128 ramps, 256 samples at
  16 MHz; 1 mW peak, isotropic antennas with 20 dB gain.
- Clutter: a 60 degree sector from 2 m to 60 m on the automatic 0.5 m grid
  (7,540 patches; `max_patches: 7600`), log-normal with an ln-power standard deviation of 1,
  no wind (Billingsley's model stops at 12 GHz). Terrain presets are tabled
  only up to X band, so the region gives a sigma0 table: -45 dB at
  0.2 degrees grazing to -20 dB at 15 degrees. The table is illustrative: it
  is not taken from a published 77 GHz measurement of asphalt or grass.
- Targets at 0.5 m height: a car at 15 m receding at 5 m/s, a pedestrian at
  25 m walking away at 1.5 m/s (1.48 m/s radial), a car at 40 m approaching at
  8 m/s, and a stationary car at 30 m.

## Figures and metrics

- `range_doppler.svg`: the pipeline's range-Doppler map with the CFAR
  detections. Clutter fills the zero-Doppler column over the whole region,
  2 to 60 m: about 51 dB above the noise floor within 10 m, 30 dB at 10 to
  20 m and 6 dB at 40 to 60 m (`zero_doppler_over_noise_db`). The three
  moving targets stand clear of it, 21 to 35 dB above the zero-Doppler clutter
  in their range bin; the stationary car sits in the clutter column.
- `range_profile.svg`: the zero-Doppler bin against range (clutter and the
  stationary car), the CFAR noise estimate there, and the noise floor of the
  moving Doppler bins.
- `metrics.json`: per target, whether CFAR detected it within 2 range bins
  and 1 Doppler bin of its true range and radial velocity, and every
  detection assigned to a cause (`detections_by_cause`). Of 43 detections:
  24 at the four targets, 12 in the zero-Doppler clutter, 1 Doppler sidelobe
  and 1 range sidelobe of a target, and 5 noise false alarms beyond the
  scene (more than 2 range bins past 60 m, where only receiver noise is: 5 in
  20,096 cells, 2.5e-4 against the CFAR's nominal 1e-4; two of them are
  adjacent cells of one noise peak). None is unexplained.
