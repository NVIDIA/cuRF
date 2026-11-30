<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ship wakes on the sea: SAR review

See [Wake configuration](../../../../../../docs/reference/simulation/plugins/wake.md) for model parameters and limits.

The review example of the ship-wake models. It images the wakes of a
90 m container feeder ([`examples/simulation/assets/feeder`](../../../../assets/feeder)) with every wake
component switched on together:

- Kelvin waves from thin-ship theory on the hull's mesh, scaled by a global 0.407 calibration,
  the surfactant film, bubbles and stern
  foam: `curf.wake.vessels` over `curf.ocean_surface.sea`, bound to the clutter's `sea`
  slot;
- the damped sea clutter: `curf.sea_clutter.ocean` on the wake (the film's elasticity axis,
  the bubbly permittivity and the stern foam's breaking);
- the ship with its near wake: `curf.complex_scene.scene_sbr` with the wake as its sea (foam
  on the sea faces) and the clutter with `hulls`, in one scatter stage.

## Layout

| Path | What |
|---|---|
| `config/cases.yaml` | the case list (39 runs in four batches), scenes, environments, hulls, tracks |
| `config/review.yaml` | implementation settings: execution block, calibration points, scene_sbr, film rules |
| `config/cases/<run>.yaml` | one generated config per run: geometry, models, mechanisms, calibration, twin, ship frames, H5 expectations |
| `scripts/w5.py` | the case list, the collection geometry, the config builder and the pipeline builder |
| `scripts/make_configs.py` | writes `config/cases/` from the two YAML files (`--check`: fail if stale) |
| `scripts/build_run.py` | writes one run's `pipeline.yaml` and `case.json` (expands the spotlight with `curf-run --expand`) |
| `scripts/make_review.py` | the hard checks H1–H6, the quantities K1–K5, D1–D5, F1–F4, S1–S3, the images and the page |
| `scripts/pngread.py` | a small PNG reader for the satellite reference figures |
| `run_review.sh` | runs the batches and builds the review |
| `reference_imagery/` | CC-BY TerraSAR-X and Sentinel-1 wake figures with `sources.json` |
| `study/` | the wake study (host references used by the review) |

## Running it

Inside the development container, from the checkout, with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
`CUDA_VISIBLE_DEVICES` set to the review GPU. `CURF_REVIEW_GPU` must name the same GPU (the
script checks the mask against it; there is no default):

```bash
export CURF_SDK=build/<build>/install CURF_REVIEW_GPU=<gpu>
examples/simulation/scenarios/maritime/wake-sar/run_review.sh 20261125-fdr @1-core
examples/simulation/scenarios/maritime/wake-sar/run_review.sh 20261125-fdr @2-specials
# ... @3-variations, @4-closeup; no argument runs all four in order
```

- Batches run in order: core, specials, 512² variations, close-up. Each is usable on its own; the page is rebuilt after every invocation from
  whatever runs exist. `run_review.sh RUN CASE...` runs named cases.
- Every case writes `data/output/<run>/<case>/`: `case.json` (every derived number),
  `scenario.yaml`, `pipeline.yaml`, `build.log`, `stdout.log`, `stderr.log` and the final image.
  `status.txt` gets one `CASE EXIT SECONDS [NOTE]` line per attempt; `run.txt` the commit, SDK and
  example status.
- A case that meets its expected outcome is skipped on retry. For `near-refused`, the
  runner must fail with the expected `foam_void_fraction` diagnostic.
- The batch returns a nonzero exit status if a requested case fails or the batch stops early.
- Each `curf-run` is stopped after
  `CASE_TIMEOUT_S` (900 s). A case longer than `STOP_AFTER_S` (660 s) stops the batch for a
  decision. A block that does not fit the device budget is rebuilt with half the TX rows.
- Raw per-pulse and per-carrier records and phase histories are deleted after each run
  (`REVIEW_KEEP_RAW=1` keeps them); the final image stays (about 30 MB per 1024² case).
- `VALIDATE_ONLY=1` builds each case and runs `curf-run --validate`. The driver saves
  the logs under `validation/<case>/` and the results in `validation-status.txt`.
- `make_review.py RUN_DIR` rebuilds the page alone.
- The hull mesh is `examples/simulation/assets/feeder/feeder.obj`, read in place.

After changing `config/cases.yaml` or `config/review.yaml`, regenerate the configs with
`python examples/simulation/scenarios/maritime/wake-sar/scripts/make_configs.py`; `run_review.sh` refuses stale ones.

## Collection and scenes

- **Collection:** sea-clutter-sar's stepped-frequency spotlight (`sar_case.py` there): 250 m/s
  along +x looking +y, slant range 23,035 m at every incidence (θ_i 30°, 60°, 80°), X 9.65 GHz
  and C 5.405 GHz, VV and HH. Resolution equals the patch spacing (Hamming, broadening 1.30);
  X_u = 1.5 × the region's azimuth extent; frequencies over the region's delay support (40 m
  margin, 25 % guard); image = region less max(32 m, 8Δ, 3σ_x) on every side at Δ/2 pixels;
  no noise. One five-point calibration per collection.
- **Scenes:** 1024² patches at Δ = 1 m; 512² at 1.5 m for the variations; 512² at 0.75 m for
  the close-up: 1024 m, 768 m and 384 m, about 12, 9 and 4.5 hull lengths. At U10 7 m/s the
  sea's orbital velocities smear the image by σ_x = 30 m in azimuth, the image margin is 3σ_x,
  and the stern must stay inside the image. The sea raster (seed 7, 0.5 m,
  second order) covers the region plus 64 m.
- **Environments:** U10 3 m/s on sea state 1 and 7 m/s on sea state 3, waves toward the radar.
- **Ship and tracks:** the feeder (86.03 m on the waterline, 13.20 m beam, 5.00 m draft) at
  7 m/s (Froude number 0.24, transverse Kelvin wavelength 31 m) and 9 m/s (0.31, 52 m), heading
  +y with the stern at +0.35 of the region at the aperture center, so the wake fills the scene
  behind it; a serpentine at 8 m/s (yaw ±20°, period 96 s), the just-stopped feeder (a sampled
  track from 7 m/s), two crossing wakes, an azimuth track and two aft windows 12.6 and 25.2 km
  behind the feeder (1800 s and 3600 s at 7 m/s). β₀ = 0.10 (bubble source per vessel) and
  β_foam = 0.90 (scene_sbr's foam).
- **The hull and the wake models:** the feeder is a slender hull (C_B 0.60, length over beam
  6.5) whose form was tuned to the Series 60 coefficients, one of the hull families of the
  Kelvin amplitude calibration (Fn 0.26 to 0.32); 9 m/s lies inside that range and 7 m/s just
  below it. The film, bubble and foam rules were calibrated on ships of 80 m to 370 m
  ([limitations](../../../../../../docs/reference/simulation/limitations.md)). The feeder is fictional, so its wake is a
  demonstration of the models on a realistic hull, not a prediction for a particular ship.
- **Twins:** the same collection, sea and clutter seeds without the wake. Every contrast is
  case / twin on the same pixels, so speckle cancels where only the film acts.

## Reading the review

`data/output/<run>/review/index.html` (or `index-standalone.html`, with the images embedded)
holds the run status, then (1) the overview grids of
σ⁰ and of r = case / twin, (2) per case the single-look and multilook images, the twin, r with the
K1 fit, the K2 periodogram, the D1 contrast along the wake against the host composite, the D2
cross-track profiles, the F1 stern profile, the σ⁰ histograms and the diagnostics table,
(3) the component switches with F2, (4) band, polarization, incidence and orientation with S3,
(5) the turning, stopped and crossing cases with D4, F3 and the frozen difference, (6) the film
source split (D5) and the fade plot with the aft windows (D3), (7) the satellite side-by-sides
with their citations, (8) the limitations and (9) the hard-check table and the K, D, F, S tables. `summary.md` and
`summary.json` hold the same numbers.
