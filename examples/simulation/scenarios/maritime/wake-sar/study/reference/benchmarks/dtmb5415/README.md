<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DTMB model 5415 (US Navy combatant), INSEAN model 2340

Retrieved 2026-11-10 for the panel-method Kelvin sources. Terms of use: none stated by the
Gothenburg 2000 pages; the IGES header says "The geometry conveyed by this file is copyrighted by:"
with the holder left blank. Credit: INSEAN (towing-tank data, model 2340), IIHR and NSWCCD
(geometry and the EFD/CFD collaboration), the Gothenburg 2000 workshop organizers (distribution;
mirrored on the CFD Workshop Tokyo 2005 site). The raw downloads are kept outside the repository
(`examples/simulation/scenarios/maritime/wake-sar/data/output/w7-checker/raw/<item>/`); only derived numeric tables,
URLs and SHA-256 sums are tracked, as for the KCS (../README.md).

## Particulars (published)

| | Full scale (SIMMAN 2008) | INSEAN model 2340 | Source |
|---|---|---|---|
| L_pp | 142.00 m | 5.719 m (5.72 m, G2000) | SIMMAN 2008 5415 geometry page; G2000 geometry page |
| L_wl | 142.18 m | 5.726 m | SIMMAN 2008 |
| B_wl | 19.06 m | 0.768 m | idem |
| T | 6.15 m | 0.248 m | idem; G2000 |
| Displacement | 8424.4 m³ | 0.554 m³ | idem |
| Wetted surface | 2972.6 m² (without rudder) | 4.861 m² (S/L² = 0.1486, G2000, static, bare) | idem |
| C_B, C_M, LCB | 0.507, 0.821, −0.683 % L_pp (fwd +) | 0.506, 0.821, −0.652 % | SIMMAN 2008 |
| Scale | 1 | λ = 24.824 (wpro2340.dat title; SIMMAN prints 24.830) | |
| Test condition | – | Fn 0.28, Re 1.26e7, unpropelled bare hull, free sinkage and trim: sinkage FP −0.0028 L, AP −0.0009 L | G2000 geometry page |

Pages: Gothenburg 2000 5415 pages (archived), base
<https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/5415/>:
`combatant.html` (SHA-256 `da5e940f...b685`), `5415_g&c.htm` (`55af824b...5183`),
`5415_variables.htm` (`c97cedc4...e63`), `5415_format.htm` (`120756bc...e2e`),
`5415_comparison_table.htm` (`1fb813ca...0b7`), `5415_validation_table.htm` (`38ff7b9e...094`);
SIMMAN 2008 <http://www.simman2008.dk/5415/5415_geometry.htm>.

## Files

| File | Content | Source (URL under `.../gothenburg2000/data/5415/` on the archive base above) | Error |
|---|---|---|---|
| raw `5415_static.net` (not tracked) | structured surface grid of the bare hull, one block 193 × 49 points, static orientation, origin at the FP, x aft, z up from the baseline, half hull y ≥ 0 (m, model scale) | `5415_static.net`, SHA-256 `6cda8ea29d4efecab814737d32d487916ed7ba5cbbc85242e77a44ba36612a34` | printed to 1e-9 m; see the self-checks |
| raw `5415.igs` (not tracked) | IGES 4.0, rational B-spline surfaces (entity 128), FAST SHIP export | `5415.igs`, SHA-256 `dac17b470ddadce21ec5a55d9d544181ac13027dd8ceda39e26fe26219bbbc28` | not used (the grid reproduces the published displacement to 0.08 %) |
| `dtmb5415_surface_grid.csv` | the grid above, one row per node (i girth column, j row) | derived by `../derive_5415.py` | transcription exact to 1e-6 m |
| raw `0172cut.dat` (not tracked); `dtmb5415_wave_cut_fr028.csv` | **longitudinal wave cut y/L = 0.172, Fn 0.28**, 249 points, x/L −1.387 to 2.520 (step ≈ 0.0157), ζ/L and the point-wise data uncertainty U_D/L | `INSEAn/0172cut.dat`, SHA-256 `f267fb9c874ee841a49983bc5720f60713a4197f1e90c0da12228a4bfa308887` | U_D per point as printed (8.2e-5 to 5.6e-4 L); rms U_D / rms ζ = 0.116 on x/L 0.5–2.5 and 0.091 on −0.6–0.5 |
| raw `wpro2340.dat` (not tracked); `dtmb5415_hull_wave_profile.csv` | wave profile on the hull at **Fn 0.28 and 0.41**, 40 points each, x/L −0.500 to 0.475, ζ/L with U_z/L | `INSEAn/wpro2340.dat`, SHA-256 `24f3da048facde587ad66d80322e3cc5668e7cccc6acca3b4da09654a127fbc2` | U_z = 8.74e-4 L at every point, as printed |
| raw `028isope.dat` (not tracked, 2.6 MB); `dtmb5415_global_field_rows_fr028.csv` | global wave field, Fn 0.28, 136 longitudinal rows y/L 0.082–0.433 × 363 points x/L −1.356 to 4.347; six rows kept (y/L 0.082, 0.124, 0.172, 0.250, 0.324, 0.433) | `INSEAn/028isope.dat`, SHA-256 `c3d44c1a7b37cb7789e1a9b058b5037e8d7ad08b1179405888573a6e9dce753a` | not stated; its y/L 0.172 row differs from the cut by 14 % rms (`dtmb5415_checks.json`), so it is report-only |
| `dtmb5415_resistance.csv` | G2000 integral variables at Fn 0.28: C_T 4.23e-3 (U_D 0.64 %), C_F0 2.88e-3 (ITTC 1957), k = 0.15 (Prohaska, as printed), C_P = C_T − (1 + k) C_F0 = 0.92e-3 | `5415_comparison_table.htm`, `5415_validation_table.htm` | U_D(C_T) 0.64 %; no uncertainty printed for k |
| `dtmb5415_cw_measured.csv` | measured C_W band: k = 0.15 ± 0.03 and C_T ± 2 U_D give 0.777–1.059e-3 (central 0.918e-3); bound C_R = C_T − C_F0 = 1.350e-3 | derived (`../derive_5415.py`) | the ±0.03 on k is the checker's assumption (no σ printed; the KCS Prohaska fit gave σ = 0.011) |
| `dtmb5415_checks.json` | hydrostatics of the grid at T = 0.248 m, transom immersion and Fn_T, the cut-window statistics and the global-field-against-cut difference | derived by `../derive_5415.py` | – |

### Conventions of the measured data

- **Frame** (G2000 validation-variables page): origin at midship on the undisturbed water plane,
  everything divided by L; x/L positive **aft** (FP at −0.5, AP at +0.5), as for the KCS. The CSVs
  add X_ship/L = −x/L (bow positive). The flat region ahead of x/L = −0.6 (rms 4.7e-5 L) confirms the
  orientation.
- **Condition:** unpropelled bare hull, **free** to sink and trim (the geometry page gives the EFD
  sinkage to apply), Fn 0.28 on L = 5.72 m, Re 1.26e7, g = 9.8033 m/s² (wpro2340.dat title).
- **Fn 0.41:** only the hull wave profile was retrieved; the Fn 0.41 cuts and the resistance curve
  (Olivieri et al. 2001, IIHR Technical Report 421, DTIC ADA458075) were refused by the host (HTTP 403).
- **Tank width** not retrieved. The cut is free of wall reflections to its end (x/L 2.52) if the
  tank half-width is at least 0.62 L (3.55 m at model scale), from the wall-reflection rule
  x = −0.5 + (2b − y)/tan 19.47°.

### Self-checks of the grid (`dtmb5415_checks.json`, model scale, waterline z = 0.248 m)

| Quantity | From the grid | Published | Difference |
|---|---|---|---|
| Displacement | 0.55354 m³ | 0.554 m³ | −0.08 % |
| Wetted surface (static) | 4.8571 m² | 4.861 m² | −0.08 % |
| L_wl | 5.7258 m | 5.726 m | 0.00 % |
| B_wl | 0.76890 m | 0.768 m | +0.12 % |
| LCB | −0.543 % L_pp | −0.652 % | 0.11 % L_pp |
| Waterplane area | 3.4061 m² (C_WP 0.774) | not published | – |
| Transom immersion at the centerline | T_T = 0.02360 m (0.0952 T; 0.586 m full scale) | – | – |
| Fn_T = U/√(g T_T) | 4.36 at Fn 0.28, 6.38 at Fn 0.41 | – | dry regime at both |

The grid includes the transom face (its last girth columns run along the transom to the
centerline at x ≈ 5.717–5.722 m) and the sonar dome (keel minimum z = −0.1217 m, below the
baseline).
