<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ground clutter: pulse-Doppler examples

See [Land clutter parameters](../../../../../docs/reference/simulation/plugins/land_clutter.md) for model parameters and limits.

Two scenario files that put statistical land clutter (`curf.land_clutter.clutter`,
plugin `curf.land_clutter`) under a pulse-Doppler radar. Each is a short
scenario with a top-level `clutter: {regions: [...]}` section; `curf-run`
expands it into the full pipeline (the scatter stage binds `[clutter]`, since
neither has targets). The FMCW example is in
[`examples/simulation/scenarios/land-clutter/fmcw`](../fmcw/README.md).

## Run

Set `SDK` to the installed Simulation SDK prefix and run from the checkout root:

```bash
python3 examples/simulation/scenarios/land-clutter/pulse-doppler/ground_clutter.py surveillance \
  --sdk "$SDK" --run my-run
python3 examples/simulation/scenarios/land-clutter/pulse-doppler/ground_clutter.py airborne \
  --sdk "$SDK" --run my-run-b
```

The script runs the scenario through `$SDK/bin/curf-run` with every
installed plugin, writes everything beneath `data/output/<run>/` in this
directory (`raw/`, `incident/` (the clutter before receiver noise),
`detections/` (the range-Doppler map and CFAR output), `metrics.json` and SVG
figures) and prints the metrics. `--analyze-only` analyzes an existing run
again. To run a scenario by hand, pass an absolute output directory:

```bash
plugins=()
for plugin in "$SDK"/lib/curf/plugins/*.so; do plugins+=(--plugin "$plugin"); done
"$SDK/bin/curf-run" examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml \
  --set "output.dir=$PWD/examples/simulation/scenarios/land-clutter/pulse-doppler/data/output/by-hand" \
  "${plugins[@]}"
```

Each example, run and analysis together, takes about 1 s (a) and 2 s (b).

[`benchmark/`](benchmark/README.md) measures the mechanism at the design point
of 100,000 patches per transmission (time, device memory and block size).

The examples import the repository's pipeline helpers
(`examples/common/pipeline`: the `curf-run` wrapper, the writer readers,
`load_yaml` and the SVG figures) by path; the SDK installs no Python package
for them yet.

## (a) Stationary surveillance radar (`surveillance-pd.yaml`)

An X-band (9.5 GHz) radar on a 20 m mast, 10 kW peak, isotropic antennas with
30 dB gain, a 1 us / 10 MHz LFM pulse sampled at 20 MHz, 128 pulses at 500 Hz.
The clutter is a 20 degree sector from 300 m to 6 km of constant-gamma terrain
(gamma = -20 dB), K-distributed (nu = 1), in a 10 m/s wind, on the automatic
15 m grid: 27,892 patches (`clutter.max_patches: 28000` declares a bound just
above that, which sizes the work limits). The PD processing needs the whole
CPI in one block, so the scenario raises `execution.device_budget_bytes` to
2 GiB.

Figures:

- `cnr_vs_range.svg`: clutter-to-noise ratio per sample against range,
  measured (incident clutter over the measured receiver noise) and predicted
  (the radar-equation sum over the patches over kTFB). They agree to
  +0.02 dB overall (`q` in `metrics.json`; the physics test
  `physics.pipeline.ground_clutter_examples` requires 0.5 dB); `cnr_bins` in
  `metrics.json` lists both per 250 m bin. The innermost bins scatter more:
  their power falls as R^-5 (R^-4 spreading, sigma0 = gamma sin psi), so it
  rests on the few nearest patches, whose K texture and speckle are fixed for
  the whole run. The 0.25-0.5 km bin reads +0.5 dB here; over 12 clutter
  seeds it averages +0.05 dB with a standard deviation of 0.66 dB (0.5-0.75
  km: +0.18 dB, 0.69 dB), so it is this seed's realization, not a bias.
- `doppler_spectrum.svg`: the internal-motion Doppler spectrum against
  Billingsley's windblown-clutter model at 10 m/s (DC fraction 0.206, an
  exponential AC part with a mean |f| of 11.7 Hz), each sample's spectrum
  normalized by its clutter power.
- `mti_residual.svg`: the clutter-to-noise ratio after two- and three-pulse
  MTI cancellers (applied in numpy; the scenario has no MTI stage). Clutter
  attenuation 14.5 dB and 20.9 dB, against 14.7 dB and 20.9 dB expected from
  the Billingsley spectrum.
- `range_doppler.svg`: the pipeline's range-Doppler map after pulse
  compression.

## (b) Airborne look-down radar (`airborne-pd.yaml`)

An X-band radar at 3 km altitude flying along +x at 150 m/s, looking
broadside to its left (+y) with a sinc beam (az first null 0.15 rad), and an
eight-element half-wavelength receive array along the flight line. The
clutter is Weibull farmland (preset `agricultural_low_relief`, amplitude
shape 1.2, no wind) over the half plane the antenna faces, out to 12 km
ground range, on the automatic 75 m grid: 40,282 patches
(`max_patches: 40500`). At 20 kHz PRF (50 us PRI) the clutter beyond 7.5 km
slant range folds. `radar.history_pulses: N` lets each window hear the N
previous pulses: an echo of delay d is heard when d + pulse length - first
sample time <= the look-back, (N + 1 - 1e-6) PRIs. The farthest clutter
(12.37 km slant, d = 82.5 us) needs 82.5 + 5 - 6 = 81.5 us <= (N + 1) x 50 us,
so N = 1 suffices; the physics test checks that N is that minimum, that the
run succeeds, and that it hears the folded clutter (twice the clutter power of
the run without history). `processing.beam` steers the PD
beamformer to the antenna boresight (azimuth 90 degrees; azimuth 0 would point
it along the array axis).

Figures:

- `angle_doppler.svg`: the clutter ridge. Angle-Doppler power of the clutter
  (FFT over the 8 channels and 64 pulses) lies on the line
  f_D = (2 v / lambda) u, u the cosine of the angle from the velocity; the
  slope of the power-weighted fit is 9.58 kHz, 0.8 % above
  2 v / lambda = 9.51 kHz.
- `doppler_profile.svg`: clutter across Doppler for the boresight beam. The
  mainlobe clutter sits at zero Doppler; sidelobe clutter, shaped by the
  antenna's sidelobes, fills |f_D| <= 9.51 kHz and stops there (seen with a
  100 dB Chebyshev window on the clutter alone; the pipeline's Hamming window
  leaks the mainlobe clutter at about -51 dB, which hides it).
- `range_doppler.svg`: the pipeline's range-Doppler map (ambiguous range).

**Not modeled: the altitude line.** The near-nadir return (here at 3 km slant
range, near zero Doppler) has a strong quasi-specular component in real
look-down data. The land-clutter model uses gamma sin psi up to 90 degrees grazing
and has no quasi-specular or near-nadir term, so the
altitude-line return is intentionally not modeled and is underestimated.
