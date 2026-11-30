<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Japan Bulk Carrier (JBC)

Retrieved 2026-11-11 for the afterbody correction study, the very full hull of its held-out set.
No value here comes from cuRF output or a wave model. Tables written by `../derive_w9.py`; raw
downloads untracked in `examples/simulation/scenarios/maritime/wake-sar/data/output/w9-checker/raw/<item>/`.

## Sources and terms

All from the Tokyo 2015 CFD Workshop site (NMRI), <https://t2015.nmri.go.jp/jbc_gc.html> and
<https://t2015.nmri.go.jp/Instructions_JBC/instruction_JBC.html>. No license or terms of use are
stated. Credit: NMRI (EFD), Osaka University and TUHH (other cases), the Tokyo 2015 organizers.

| Item | URL (under `https://t2015.nmri.go.jp/`) | SHA-256 |
|---|---|---|
| `jbc_case13a_cuts/Case_1.3a-6and7.zip` (105 kB): EFD `exp_y-0.1043.dat`, `exp_y-0.1900.dat` | `Instructions_JBC/instruction_JBC_files/Case_1.3a-6and7.zip` | `a08b6f0a3d6ca854aab9979a2cf057dfaeaa4771ec48a0599fe85801f81a23fe` |
| `jbc_case13a_profile/Case_1.3a-5.zip` (49 kB): EFD `exp_wave_profile.dat` | `Instructions_JBC/instruction_JBC_files/Case_1.3a-5.zip` | `5efb740f91417585045c7ef17161c5746405e63ed75734a39105243931420877` |
| `jbc_case11a_vv/V_and_V_1-1a.xls` (13 kB): Case 1.1a V&V sheet with the EFD C_T, sinkage, trim | `Instructions_JBC/instruction_JBC_files/[Identifier]_V&V_1-1a.xls` | `c513ebbc4e18606de433835443b754b11a5b6dc416016fe22909049e1758ccfe` |
| `jbc_iges/JBC_IGES.zip` (2.5 MB): `jbc.igs` (bare hull, Rhino export, mm, model scale), duct, boss, propeller, CAD note | `file/Geometry_IGES_files/jbc/JBC_IGES.zip` | `e19800ee954f4960ef0ccb5bd764b45774b3200cb5c783fdaf17f6b1661f3f9c` |

Not downloaded: the Case 1.3a-4 wave-elevation contour data (18 MB), PIV and grid files.

## Particulars (Tokyo 2015, design full load, even keel)

| | Full scale | Model (1/40) |
|---|---|---|
| L_pp | 280.0 m | 7.000 m |
| L_WL | 285.0 m | 7.125 m |
| B_WL | 45.0 m | 1.125 m |
| T | 16.5 m | 0.4125 m |
| Displacement | 178 369.9 m³ | 2.7870 m³ |
| Wetted surface (no ESD, no bilge keel) | 19 556.1 m² (S0/L_pp² 0.2494) | 12.2226 m² |
| C_B, C_M, LCB | 0.8580, 0.9981, +2.5475 % L_pp (fwd) | same |
| Service speed | 14.5 kn, Fn 0.142 | U 1.179 m/s, Re 7.46e6 |

## Files

| File | Content | Units and frame | Error |
|---|---|---|---|
| `jbc_wave_cuts_fr0142.csv` | NMRI **longitudinal wave cuts** at y/L_pp −0.1043 and −0.1900 (starboard; stored as \|y\|), 701 points each, x/L_pp −0.94 to 4.955 (step 0.00842), **Fn 0.142**, towed bare hull without rudder, propeller and ESD, **free to heave and pitch** (Case 1.3a) | x/L_pp from the FP, aft positive (the hull profile's bow crest is at x = 0), plus midship (x − 0.5) and ship (0.5 − x) frames; ζ/L_pp | not printed; see below |
| `jbc_hull_wave_profile_fr0142.csv` | EFD wave profile on the hull, 18 points, x/L_pp 0-0.85 | h/L_pp | not printed |
| `jbc_resistance.csv` | Case 1.1a EFD: C_T = 4.289e-3 (U_D 1.0 %), sinkage −0.086 % L_pp (upward positive), trim −0.18 % L_pp (bow-up positive, so bow down); C_F ITTC 1957 at Re 7.46e6 = 3.159e-3 and the k ≥ 0 bound C_R = 1.130e-3 (checker) | × 1e3, S0/L_pp² 0.2494 | U_D(C_T) 1 % |
| `jbc_checks.json` | cut windows and noise statistics | – | – |

## Uncertainty of the cuts

No U_D is printed. The data-only estimate is the noise ratio: the rms of each cut ahead of the
bow (x/L_pp ≤ −0.30, mean removed) over its rms in the comparison window x/L_pp 1.0-3.0 (mean removed),
pooled: **U_A = 0.18** (0.138 on y/L 0.1043, 0.287 on the weaker y/L 0.1900 cut). The waves are
small at Fn 0.142 (rms 2.2e-4 and 1.2e-4 L_pp in the window, against a noise rms of 3.1e-5 and
3.3e-5 L_pp).

## Conditions and limitations

- **Tank:** NMRI 400 m tank, 18 m wide and 8 m deep (half-width 1.29 L_pp): the wall reflection
  reaches the cuts beyond x/L_pp 6.7, outside the record; deep water (k₀h > 50).
- **Free model:** the cuts and C_T are for the model free to sink and trim (bow down 0.18 % L_pp);
  the linear model is at rest. Stated with every result.
- **Geometry:** only IGES (19 trimmed surfaces, entity 143 over 45 rational B-spline surfaces,
  entity 128, with parameter-space trimming curves). No offsets table was found. The mesh step
  and its self-checks are in `../../../w9_hulls.py`.
- **Not retrieved:** a published JBC form factor, wave-pattern resistance, or a fixed-model cut.
  KVLCC2 wave cuts (Gothenburg 2010) remain unretrievable.
