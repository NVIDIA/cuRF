<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KRISO VLCC (KVLCC2)

Retrieved 2026-11-10. Terms of use: none stated (see ../README.md). Credit: KRISO (hull),
Gothenburg 2000 and SIMMAN 2008 organizers (distribution). **Geometry only:** no measured wave
pattern, wave cut or resistance was retrievable (../README.md), so KVLCC2 results are report-only
model values with no measured comparison.

## Particulars (published, SIMMAN 2008, <http://www.simman2008.dk/KVLCC/KVLCC2/kvlcc2_geometry.html>)

| | Full scale | Model (1/45.714) |
|---|---|---|
| L_pp | 320.0 m | 7.0000 m |
| L_wl | 325.5 m | 7.1204 m |
| B_wl | 58.0 m | 1.2688 m |
| T (design, even keel) | 20.8 m | 0.4550 m |
| Displacement | 312 622 m³ | 3.2724 m³ |
| Wetted surface without rudder | 27 194 m² | 13.0129 m² |
| C_B, C_M, LCB | 0.8098, 0.9980, +3.48 % L_pp (fore) | same |
| Service speed | 15.5 kn, Fn 0.142 (on L_pp) | |

## Files

| File | Content | Source (URL) | Error |
|---|---|---|---|
| `raw/g2000_offsets/kvlcc2_offsets.ZIP` | `kvlcc2.fix` body plan (65 stations x 100 points, full scale; x from AP, z from the baseline), `kvlcc2.prf` centerline profile (210 points), `readhull.txt` | <https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/data/KVLCC2_data/kvlcc2_offsets.ZIP>, SHA-256 `693dfc1b07fe4759e2fa98ff8b6ac66c47ac579d14afae3f253a157d58a6e01f` | printed to 0.1 mm |
| `kvlcc2_offsets_stations.csv`, `kvlcc2_centerline_profile.csv` | the same numbers, one row per point | derived by `../derive_tables.py` | exact |

### Self-checks of the offsets (`../offsets_checks.json`)

| Quantity | From the offsets | Published | Difference |
|---|---|---|---|
| Displacement at T = 20.8 m | 312 373 m³ | 312 622 m³ | −0.08 % |
| LCB | 171.212 m from AP (+3.504 % L_pp) | +3.48 % | 0.02 % L_pp |
| Waterline length (profile crossings at z = T: −5.500 m and 320.001 m) | 325.501 m | 325.5 m | 0.000 % |
| Waterline beam | 58.000 m | 58.0 m | 0 |

The stern ends in an **immersed transom** at x = −5.5 m from AP (the aftmost station): the
station is wetted from 18.80 m above the base to the waterline (2.0 m immersion) and its
half-breadth at the waterline is 5.88 m (B_T ≈ 11.8 m). At Fn 0.142 on L_pp
(U = 7.96 m/s) that is Fn_T = U/sqrt(g T_T) ≈ 1.8, the transitional transom regime, so the transom
jump and closure terms apply to this hull. (Read from `kvlcc2_offsets_stations.csv`, station 0.)
