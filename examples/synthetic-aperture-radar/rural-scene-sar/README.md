<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rural-scene SAR

This example images procedurally generated rural terrain (`curf.terrain.surface`) and its
land clutter (`curf.terrain.clutter`: ground, canopy, trunks and shadows) in a
stepped-frequency spotlight SAR. It is the terrain review: ten cases, calibrated σ⁰ images, the
automated checks, and one page that shows them side by side for visual review.

The `study/` directory holds the σ⁰ and terrain study scripts (see
[study/README.md](study/README.md)).

## Running

Build and install the SDK and set `CURF_SDK` to its install prefix. Then, inside the
development container, from anywhere in the checkout:

```bash
E=examples/synthetic-aperture-radar/rural-scene-sar
$E/run_review.sh RUN_NAME                       # every case in the review order
$E/run_review.sh RUN_NAME flat-x-vv-45          # one case (and its calibration)
```

- **Order:** without case names the script runs case 1, cases 2–9, case 10 and the rerun of
  case 1. Run in stages by adding cases to the same run with `REVIEW_APPEND=1`:

  ```bash
  $E/run_review.sh t5 flat-x-vv-45
  REVIEW_APPEND=1 $E/run_review.sh t5 rolling-x-vv-45 hilly-x-vv-45 rolling-x-hh-45 \
      rolling-x-vv-25 hilly-c-vv-45 rolling-x-vv-45-no-shadow hilly-x-vv-45-no-canopy hilly-c-vv-45-no-trunk
  REVIEW_APPEND=1 $E/run_review.sh t5 hilly-x-vv-25 flat-x-vv-45-rerun
  ```

- **Extra view:** `hilly-x-vv-45-0p3m-forest` (not a numbered case) images a 512 m forest
  window at 0.3 m to show crowns and tree shadows; run it by name.
- **Output:** everything goes to `data/output/RUN_NAME/`. The script refuses a non-empty run
  directory (unless `REVIEW_APPEND=1`) and an existing case directory. Each case directory holds
  `scenario.yaml` (the scenario whose expansion fixes the collection), `pipeline.yaml` (the
  config that ran), `case.json` (every derived number), `stdout.log`, `stderr.log`, the image
  under `image/raw/` and the layer export under `layers/`. `status.txt` lists each case's exit
  code and seconds; `run.txt` the commit, SDK and the example's working-tree status.
- **Disk:** the writer's per-pulse and carrier records are deleted after each run
  (`REVIEW_KEEP_RAW=1` keeps them). A 1 km image is about 26 MB (the 0.3 m forest view on 512 m: about 60 MB).
  A layer export is about 0.61 GB; `scripts/layer_store.py` records its SHA-256 (check D2) and keeps one export per
  surface, deleting byte-identical copies.
- **Review page:** `data/output/RUN_NAME/review/index.html`, with `summary.md` and
  `summary.json` (every check with its estimate, reference, tolerance and verdict).
  `index-standalone.html` (from sea-clutter-sar's `scripts/inline_page.py`) embeds every image; click an image to
  see it full size. `python $E/scripts/make_review.py RUN_DIR` rebuilds the page without
  rerunning (CPU only; the march uses `REVIEW_WORKERS` processes, default 16);
  `--case OTHER_RUN/CASE` (repeatable) puts a case of another run on the page in place of the
  case of its name. `REVIEW_PAGE=0` skips the page in `run_review.sh`.
- **SDK:** `CURF_SDK` names the installed SDK and is required.
- **Smoke test:** `config/smoke/` holds a 320 m, 1 m case (352 pulses) on a 512 m rolling-mixed
  terrain, its shadow control and (by name) its rerun, about 15 s in all with the
  review page (each case about 2 s, 9 s without the page):
  `$E/run_review.sh t5-smoke smoke smoke-no-shadow smoke-rerun`. It is not a review case.
- **Requirements:** Python ≥ 3.10 with numpy, scipy and PyYAML (all in the container). The plots
  use the numpy raster layer of [../../maritime/ocean-surface-cpp/scripts](../../maritime/ocean-surface-cpp/scripts),
  and the K-distribution estimators of the sea-clutter review
  ([../../maritime/sea-clutter-sar/scripts/references.py](../../maritime/sea-clutter-sar/scripts/references.py)).

## Cases

Each case is `config/<case>.yaml`, a few keys merged with `config/common.yaml`. Every factor is
varied once from the X VV 45° baseline.

| # | Case | Preset | Band, pol | θ | ρ | Variant | Pairs with |
|---|---|---|---|---|---|---|---|
| 1 | `flat-x-vv-45` | flat farmland | X VV | 45° | 1 m | — | 2, 3 |
| 2 | `rolling-x-vv-45` | rolling mixed | X VV | 45° | 1 m | — (baseline) | |
| 3 | `hilly-x-vv-45` | hilly forest | X VV | 45° | 1 m | — | 1, 2 |
| 4 | `rolling-x-hh-45` | rolling mixed | X HH | 45° | 1 m | — | 2 (P1) |
| 5 | `rolling-x-vv-25` | rolling mixed | X VV | 25° | 1 m | — | 2 |
| 6 | `hilly-c-vv-45` | hilly forest | C VV | 45° | 1 m | — | 3 |
| 7 | `rolling-x-vv-45-no-shadow` | rolling mixed | X VV | 45° | 1 m | `components: {shadow: false}` | 2 (C2, Sh-T) |
| 8 | `hilly-x-vv-45-no-canopy` | hilly forest | X VV | 45° | 1 m | `components: {canopy: false}` | 3 (C1) |
| 9 | `hilly-c-vv-45-no-trunk` | hilly forest | C VV | 45° | 1 m | `components: {trunk: false}` | 6 (C3) |
| 10 | `hilly-x-vv-25` (optional) | hilly forest | X VV | 25° | 1 m | — | 3 |

- **Calibration runs:** `cal-<band>-<resolution>-<incidence>` (with `-<S>m` for a region other
  than 1 km): five unit-RCS points on z = 0 at the scene reference point and at (±0.3 S, 0),
  (0, ±0.3 S) from it, in the same collection.
- **Determinism rerun:** `flat-x-vv-45-rerun` runs case 1's config again (check D1).

## Collection

`scripts/sar_case.py` turns a case into a stepped-frequency (FD) spotlight collection:

- **Platform:** straight and level along +x at 6000 m, 120 m/s, on the track
  y = y_c − H tan θ, looking along +y (broadside). The scene reference point (SRP) is the
  region center on z = 0.
- **Resolution:** ρ = c / (2B), 1 m with B = 149.896229 MHz or 0.2998 m with 500 MHz;
  square nominal cells, aperture angle λ / (2ρ). The Hamming windows widen the −3 dB
  widths to 1.30 ρ (azimuth) and 1.30 ρ / sin θ (ground range).
- **Carriers:** X 9.65 GHz and C 5.405 GHz.
- **Pulses:** the spacing λR / (2 X_u) keeps X_u = 1.1 S unambiguous in azimuth; the count is
  rounded up to a multiple of 16 (1104 pulses for every 1 km case at 1 m, 3680 at 0.3 m).
- **Frequencies:** the delay support covers the region's 33 × 33 grid from its lowest elevation
  to its highest + 40 m (canopy), over every pulse, widened by 20 m on each side; the
  step leaves a guard of 1.25 (about 700–1100 frequencies at 1 m, 3500 at 0.3 m).
- **Image:** back-projection on z = 0 at the SRP, the region minus 50 m on each side, 0.5 m pixels
  at 1 m and 0.15 m at 0.3 m, `range_oversample` 8, `normalization_id: phy00_physical_image`.
- **Antennas:** polarized isotropic, unit gain, H or V; receiver noise off (no NESZ).
- **Block rows:** the largest of 16, 8, 4, 2, 1 with carriers per row × rows × 64 B within
  `execution.block_budget_bytes` (8 GiB). Carriers per row is the clutter's
  bind-time capacity (every patch as a ground carrier and one carrier per canopy layer,
  plus ⌈area / 4 m²⌉ trunks, in 4 194 304-carrier tiles), since the scatter stage's buffers and
  the work limits are sized by it: 29.4 M per row and 4 rows for every 1 km, 1 m case (about
  26 GB of the 32 GB device budget). `stderr.log` holds each run's memory plan
  (`--memory-plan`); `status.txt` lists the wall time and the time in `curf-run`.

## Scene

- **Surface:** `curf.terrain.surface` over 2 km × 2 km at 0.5 m layers, preset
  `flat_farmland`, `rolling_mixed` or `hilly_forest` with its schema defaults, seeds 5101,
  5102 and 5103: one realization per preset, shared by its cases. Each case exports its layers.
- **Clutter:** `curf.terrain.clutter` over the central 1 km, seed 5 for every case (so
  control pairs share speckle), six canopy layers, wind 4 m/s, automatic patch spacing and
  visibility interval, trunk capacity automatic.

### Pipeline

The scenario is a one-point FD spotlight with the `terrain: {surface, clutter}` keys;
`curf-run --expand` gives the skeleton (timeline with the per-pulse SRP Doppler, delay
support, matched FD reference, back-projection image, blocks) and the two terrain models, with
the clutter bound to the terrain, timeline, waveform and platform. `sar_case.py` then drops
the one point target (which only shapes the expansion), binds the terrain clutter alone in the
scatter stage, renamed `terrain_scatter`, that feeds synthesis, and sets the polarized antennas
and the work limits. The block writer gets no carrier input, so the terrain's millions of
carriers per pulse never go to the host; each record's `execution.scene_contents` names
`curf.terrain.clutter` behind the IQ and no carrier records.

## Review and checks

`scripts/make_review.py` computes every check from the images, the calibrations and the
exported layers; no expected value comes from the C++ output.

- **Forward model** (`scripts/forward.py`): the layer sampling rules on the export; the exact
  forward map
  y' = y_t + √((y − y_t)² − 2Hz + z²); the visibility march toward the aperture-center radar (with
  an exact early exit); the ground, canopy and trunk carriers of the clutter model with the σ⁰ of
  `scripts/references.py`; the expected image μ = Σ P ĥ(x − x′) with the Hamming |IPR|²; the class
  masks M_k eroded by the impulse response and the vegetation motion.
- **References** (`scripts/references.py`): the `study/` modules (soil, water-cloud, water,
  handbook loaders) plus the calibration offsets Δ, canopy terms, trunk–ground term and class
  means.
- **Checks:** K0 (references reproduce the tabulated class means and offsets Δ), K1 (calibration
  spread), K2 (march against closed forms), G0–G3 (delay support, patch spacing, visibility
  interval, carriers per row), S1–S3 (σ⁰ per class against the forward model, the class means, the
  forest column), P1 (HH/VV), A1–A2 (amplitude statistics), Sh-T, Sh-R (shadows), C1–C3
  (controls), Reg (registration) and D1–D3 (determinism, layer identity, control pairing).
  Category A must pass or be diagnosed, B may be explained by the
  scene's state (Δ_state), R is reported.
- **Page per case:** the parameters and run time, the layer previews (class map with the
  WorldCover legend, hillshade with 5 m contours, canopy height, soil moisture and roughness,
  crown outlines), the region in image geometry with the masks, the single-look image (−35 to
  +5 dB) and the 4 × 4-cell multilook (−30 to 0 dB), σ⁰ against local
  incidence with the class means and R1, the X and amplitude histograms, the control ratio
  images and shadow profiles, and the check table.

## Comparison with a real scene

The page links to openly licensed X-band data and describes what to compare; no third-party
imagery is in the repository.

- **Capella Space Open Data** (X band, 9.65 GHz, spotlight, CC BY 4.0), AWS Registry of Open
  Data `registry.opendata.aws/capella_opendata`; license at
  `support.capellaspace.com/what-is-the-licensing-for-capellas-open-data`. Scene used for the
  review (rural or agricultural spotlight at 25–50° incidence): *to be recorded with the run
  (STAC item ID, incidence, resolution, date)*. A crop may be shown on the untracked run-output
  page with the attribution "Contains Capella Space open data, CC BY 4.0"; it is never
  committed.
- **MSTAR public clutter scenes** (airborne X band, 0.3 m, rural; U.S. Government public
  release, AFRL SDMS after registration): the closest airborne analog, at about 75° incidence.

## Limits

Receiver noise is off; HH and VV only (no HV); leaf-on; water static; terrain only, with no
buildings or vehicles (the terrain plug-in can place objects and meshes on the surface: see
[the terrain plug-in](../../../docs/plugins/terrain.md)); C-band classes other than forest have
no handbook reference.

## Files

| File | Content |
|---|---|
| `run_review.sh` | Runs the calibrations and cases, keeps one layer export per surface, builds the page |
| `config/common.yaml` | Geometry, bands, resolutions, terrain presets, clutter, image, calibration, execution |
| `config/<case>.yaml` | One case; `config/smoke/` holds the smoke tests |
| `scripts/sar_case.py` | Collection geometry, scenario, expansion and pipeline of a case |
| `scripts/references.py` | FP64 σ⁰ models, class means, canopy and trunk terms; self-check K0 |
| `scripts/forward.py` | Layers, forward map, march, carriers, expected image; self-check K2 |
| `scripts/analysis.py` | Per-case calibration, masks and checks |
| `scripts/make_review.py` | All checks, pair checks, page, `summary.md` and `summary.json` |
| `scripts/render.py` | PNG panels and plots |
| `scripts/layer_store.py` | Layer hashes (D2) and one export per surface |
