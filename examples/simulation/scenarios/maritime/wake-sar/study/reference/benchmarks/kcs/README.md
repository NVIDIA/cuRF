<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KRISO Container Ship (KCS)

Retrieved 2026-11-10. Terms of use: none stated by any source (see ../README.md). Credit: KRISO
(hull, wave and resistance data, fixed model), NMRI (Tokyo 2015 resistance curve), Gothenburg 2000
and Tokyo 2005/2015 workshop organizers (distribution).

## Particulars (published)

| | Full scale | Model 1 (KRISO/NMRI, 1/31.599) | Source |
|---|---|---|---|
| L_pp | 230.0 m | 7.2786 m | SIMMAN 2008, Tokyo 2015 |
| L_wl | 232.5 m | 7.3577 m | idem |
| B_wl | 32.2 m | 1.0190 m | idem |
| T (design, even keel) | 10.8 m | 0.3418 m | idem |
| Displacement | 52 030 m³ | 1.6490 m³ | idem |
| Wetted surface without rudder | 9424 m² (Tokyo 2015) / 9530 m² (SIMMAN 2008) | 9.4379 m² (S/L_pp² = 0.1781) | the two sources differ by 1.1 % |
| Wetted surface with rudder | 9539 m² | S/L_pp² = 0.1803 | Tokyo 2015 |
| C_B, C_M, LCB | 0.6505, 0.9849, −1.48 % L_pp (aft) | same | idem |
| Design speed | 24 kn, Fn 0.26 | 2.196 m/s, Re 1.26e7 (NMRI) / 1.4e7 (KRISO) | idem; Fn on L_pp |

Pages: <http://www.simman2008.dk/KCS/kcs_geometry.htm>, <https://t2015.nmri.go.jp/kcs_gc.html>,
Gothenburg 2000 geometry and conditions page (archived:
<https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/KCS/kcs_g&c.htm>).

## Files

| File | Content | Source (URL) | Error |
|---|---|---|---|
| `raw/g2000_offsets/kcs_offsets.ZIP` | `kcs.fix` body plan (57 stations x 100 points: half-breadth y and height z from the baseline, m, full scale; x from the AP, 0 at AP, 230 at FP), `kcs.prf` centerline profile (210 points), `readhull.txt` format note | <https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/data/KCS_data/kcs_offsets.ZIP>, SHA-256 `62d73734...bf58` | printed to 0.1 mm (full scale); see self-checks |
| `kcs_offsets_stations.csv`, `kcs_centerline_profile.csv` | the same numbers, one row per point | derived by `../derive_tables.py` | transcription exact |
| `raw/g2000_wave_cut/wave_cut.dat` | longitudinal wave cut y/L_pp = 0.1509, 500 points, x/L_pp −0.597 to 0.996 (x/L, y/L, z/L) | <https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/data/KCS_data/fixed/wavetecp/wave_cut.dat> (identical copy at `.../Detail/data/KCS_data/fixed/wave_cut.dat`), SHA-256 `c54e9be0...bc22` | U_D = 2.4 % ("estimated", Gothenburg 2000 validation-variables page) |
| `kcs_wave_cuts_fr026.csv` | **36 longitudinal cuts** at y/L_pp = 0.0741 ... 0.9904 (headers), 360 points each, x/L_pp −0.912 to 9.920 (step 0.030173), zeta/L_pp | derived from `wave_global.dat` zone 2 (a 360 x 36 rectilinear grid; ../README.md for the URL and SHA-256) | not stated for the field; the y/L = 0.1509 column equals `wave_cut.dat` to 6e-4 of its maximum (interpolation) |
| `raw/g2000_wave_profile/waveprof.dat`, `kcs_hull_wave_profile_fr026.csv` | wave profile on the hull, 22 points, x/L_pp −0.5 (FP) to 0.5 (AP), h (cm, model) and h/L_pp | <https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/data/KCS_data/fixed/wavetecp/waveprof.dat>, SHA-256 `c8bbac66...136c1e` | not stated; printed to 0.05 cm (7e-5 L_pp) |
| `raw/t2015_case21_resistance/vary_Fr_2-1.xls` | NMRI EFD: Fn, C_T x 1e3, sinkage at FP and AP, mean sinkage (cm), trim (deg) at Fn 0.108, 0.152, 0.195, 0.227, 0.260, 0.282 | <https://t2015.nmri.go.jp/Instructions_KCS/Case_2.1/vary_Fr_2-1.xls>, SHA-256 `37e8bae8...cfff` | U_D(C_T) = 1.0 %; sinkage 8.2-5.9 %, trim 9.6-6.8 % (from the next file) |
| `raw/t2015_case21_resistance/6VV_2-1.xls` | Case 2.1 V&V sample sheets: EFD C_T, sinkage, trim and their U_D per Fn; "coefficients based on S/L² = 0.1803 with rudder"; Re per Fn | <https://t2015.nmri.go.jp/Instructions_KCS/Case_2.1/%5BIdentifier%5D_6V&V_2-1.xls> (renamed), SHA-256 `85ad7f39...9444` | as printed |
| `kcs_resistance.csv` | both C_T sources with conditions, Re and ITTC 1957 C_F | derived | as above |
| `kcs_cw_measured.csv` | measured C_W by the Prohaska rule, its ±2σ band from U_D, and the bound C_R = C_T − C_F (k = 0) | derived (`../derive_tables.py`) | see the band columns |

### Conventions of the measured data

- **Frame** (Gothenburg 2000 and Tokyo 2005 pages): origin at midship on the undisturbed water
  plane; x/L_pp positive **aft** (FP at −0.5, AP at +0.5; the propeller center is at x/L = 0.4825);
  z/L_pp positive up; the cuts were measured on one side and are stored as |y|/L_pp. The CSVs add
  X_ship/L_pp = −x/L_pp (bow positive), the study's ship frame.
- **Condition:** bare hull, no rudder, no propeller, **fixed** at the design draft and even keel
  ("fixed static orientation"), Fn = 0.26, Re = 1.4e7 (KRISO towing tank). The Tokyo 2015 C_T
  curve is a different condition: free sinkage and trim, with rudder (NMRI).
- **Gothenburg 2000 C_T:** 3.56e-3 at S/L_pp² = 0.1781 (bare hull, static), U_D 0.64 % (G2000) or
  1.00 % (Tokyo 2005 page); <https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/KCS/kcs_integral_variables_table.htm>.
- The field file also holds a triangulated bow-region field (x/L −0.55 to −0.25, |y|/L ≤ 0.093)
  and a stern-region grid (x/L 0.53 to 0.83, |y|/L ≤ 0.098); they are not transcribed.

### Self-checks of the offsets (`offsets_checks.json`)

| Quantity | From the offsets | Published | Difference |
|---|---|---|---|
| Displacement at T = 10.8 m | 51 959 m³ | 52 030 m³ | −0.14 % |
| LCB | 111.590 m from AP (−1.483 % L_pp) | −1.48 % | 0.003 % L_pp |
| Waterline length (profile crossings at z = T: −2.465 m and 230.000 m from AP) | 232.465 m | 232.5 m | −0.02 % |
| Waterline beam | 32.200 m | 32.2 m | 0 |

The waterline's aft end is a thin point on the stern overhang: the transom (x = −6 m from AP)
starts at 11.3 m above the base, 0.5 m above the design waterline, so no transom is immersed at
rest. Sections are necked (half-breadth below the waterline larger than at the neck) from
x = 218.5 m from AP forward; the bulb reaches 237.0 m (7.0 m ahead of the FP), and forward of the
FP it lies between 4.8 m and 9.2 m above the base. Aft of the FP it merges into the forefoot.
