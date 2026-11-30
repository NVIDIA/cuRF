<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sea-clutter design study: Bragg carriers per patch, where the bands meet, carrier budget

These scripts carry out the design study behind the sea-clutter mechanism.

The scripts use only Python 3.10 or later, numpy 2 and the standard library. They do no GPU
work, but they run inside the development container like all project code.

| Script | What it computes |
|---|---|
| `sea_spectrum.py` | The sea's spectrum, ported from `src/simulation/ocean_surface/spectrum/`: presets, JONSWAP with the quadrature A_γ, cos-2s spreading, Φ(k), band limits, and band moments (slope and orbital-velocity variance) |
| `kudryavtsev.py` | The KHCC (2003) short-wave spectrum B_K and the σ⁰ components: two-scale Bragg, specular, breaking zones, and the breaking fraction q |
| `doppler.py` | Study 1: Doppler spectra with one or two Bragg lines, the four measures, r_m, R and the decision |
| `bands.py` | Study 2: slope variance per band, the B_K/B_Φ mismatch, Cox–Munk, and the J1–J5 criteria for candidate joining rules |
| `budget.py` | Study 3: patches, breaker pool and carriers per pulse for the review cases |
| `study_common.py` | Radar bands, quadrature grids, smoke-check reporting and output writers |

## Running

Run inside the development container, from the repository root:

```bash
examples/simulation/scenarios/maritime/sea-clutter-sar/study/run_study.sh --smoke     # every script's checks
examples/simulation/scenarios/maritime/sea-clutter-sar/study/run_study.sh RUN_NAME    # the full study
```

- **Full run:** writes `<script>.md`, `<script>.json` and `<script>.log` for each script to
  `examples/simulation/scenarios/maritime/sea-clutter-sar/data/output/RUN_NAME/`, plus the commit and the study's
  `git status`. The script refuses a run directory that is not empty.
- **Running time:** the Doppler study takes the longest (tens of minutes), because the
  breaker characteristic function is summed exactly over about 3·10⁵ quadrature nodes.
- **Overrides:** `--config CONFIG.json` replaces fields of `doppler.StudyDefinitions`, for
  example `{"wind_speeds_mps": [10.0]}`.
- **One script:** each script also runs alone, with `python <script>.py --output-dir DIR`
  or `python <script>.py --smoke`.

## Smoke checks

`--smoke` prints the checks (PASS/FAIL lines with the checked values), a line per script and a
`smoke: N script(s) with failures` summary, not the study's own results. A failed check fails the
exit code.
The checks are:

- **Internal consistency:**
  - normalizations integrate to 1;
  - quadratures agree with independent ones;
  - symmetric spectra stay symmetric.
- **Closed-form checks E1–E5**.
- **Published anchors P1–P3** for the KHCC transcription.

A failing anchor means the transcribed model disagrees with the paper's printed value. It
does not mean a code error. Such failures are reported, not tuned away.

## Conventions

- **Directions:** the wind blows toward +x. The look azimuth φ_h is the horizontal direction
  from the radar to the cell: upwind π, crosswind π/2, downwind 0.
- **Doppler:** velocities are toward the radar, and f = 2v/λ.
- **Model choices:**
  - the tilt and specular band is k < k_r/4;
  - breakers move at ¼ of their crest phase speed;
  - the breaking fraction has two variants, q_T and q_S = κ_q q_T, so there are 8 deciding
    variants per case;
  - P1 is reported only, and P2 is compared with the digitized KHCC Fig. 2 (method in
    `kudryavtsev.py`).
- **Study 2 settings:**
  - B_K uses the constant C̄_β = 0.024, and P2 is a hard check;
  - these study scripts default to q_S = κ_q q_T (P1 a calibration identity); the production model uses q_T. Study 1
    keeps both q variants;
  - the breaking zones carry KHCC's eq. (55) tilt term with θ_wb = 0.05 in `kudryavtsev.py`'s
    σ⁰ tables. Study 1 keeps σ_wb⁰ without the tilt term, since the term is common to both of its models;
  - Study 2's J5 tests ownership (Φ below k_cut unchanged), and it reports the step's effect
    on the slope variance over [k_j, 2k_j) against a continuous join, flagged above 0.004.
