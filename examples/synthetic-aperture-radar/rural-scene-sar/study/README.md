<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rural-scene SAR: study scripts

The σ⁰ and terrain studies behind the review's references and settings. The scripts use numpy and
scipy only, on the CPU. Run them inside the project's development container.

## Studies 1–2: σ⁰ references, soil model, water-cloud parameters, vegetation templates

Run from the repository root:

```bash
python examples/synthetic-aperture-radar/rural-scene-sar/study/sigma0_run.py
```

It takes about 40 s. It writes `results.json`, one CSV per result table (including
`calibration_delta.csv`, the calibration offsets Δ) and `summary.md` to
`examples/synthetic-aperture-radar/rural-scene-sar/data/output/t0-study-sigma0/`. To keep an earlier
run, pass `--output-dir` with a new directory under the example's `data/output/`.

| File | Content |
|---|---|
| `sigma0_run.py` | Entry point. Runs both studies and writes every output |
| `sigma0_refs.py` | Bands, grid, prior, tolerance T, and loaders for R1, R2, R4 and R5 (`tests/terrain/references/`) |
| `sigma0_soil.py` | Study 1c candidates: O04, O92 and IEM; D85 soil permittivity; the SPM-limit check |
| `sigma0_water.py` | Study 1a water (R6): numpy port of `tests/sea_clutter/published_references.hpp` |
| `sigma0_wcm.py` | Study 1d water-cloud model: literature values and the A fit |
| `sigma0_study1.py` | Study 1: prior quadrature, S1, S2 and V, the soil model choice, water, road and water-cloud tables |
| `templates_study2.py` | Study 2: templates (J17), variation rule, κ and σ_v (R5), and the closed-canopy rule 2c |
| `templates_j17_fit.py` | Crown diameter against height, fitted to the J17 database (standalone) |
| `sigma0_summary.py` | Renders `summary.md` |

Each module's docstring gives every formula and coefficient with its source, equation or table,
and page. It also says whether the source itself was read or only restated elsewhere.

The crown-diameter constants in `templates_study2.py` come from J17's released database. To
re-derive them, download `GlobalAllometricDatabase.xlsx` (figshare doi
10.6084/m9.figshare.3413539.v1, md5 `5a9e5c0e56c4010a04cf359ece0f756f`) into a directory of its
own. Then run:

```bash
python examples/synthetic-aperture-radar/rural-scene-sar/study/sigma0_run.py --refit-j17 <path/to/GlobalAllometricDatabase.xlsx>
```

The fit runs isolated (`python -I`) and writes `j17_crown_fit.json`. `summary.md` then reports the
largest difference between the constants and the new fit.
