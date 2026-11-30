<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Series 60, C_B = 0.60

Retrieved 2026-11-11 for the afterbody correction study (thin-ship Kelvin sources with a general
afterbody correction).
No value here comes from cuRF output or from a wave model. The tables are written by
`../derive_w9.py` (`python -I derive_w9.py BENCHMARK_DIR RAW_DIR` in the container); the raw downloads
are not tracked and sit in `examples/simulation/scenarios/maritime/wake-sar/data/output/w9-checker/raw/<item>/`.

Two independent sources describe the same parent hull (Todd's model 4210W):

1. **IIHR (University of Iowa)**: the 3.048 m model of Toda, Stern and Longo (1992). Hull grid,
   18 far-field longitudinal wave cuts and near-field elevations at Fn 0.316, hull wave profiles at
   Fn 0.25, 0.30 and 0.316, and a resistance curve from Fn 0.08 to 0.37.
2. **DTNSRDC**: the 6.1 m model of Kim and Jenkins (1981). Wave-pattern resistance from a
   longitudinal cut, total resistance, sinkage and trim at Fn 0.22 to 0.35, **fixed** at zero
   sinkage and trim and **free**, plus Todd's table of offsets.

## Sources and terms

| Item | Source | SHA-256 | Terms |
|---|---|---|---|
| `s60_steady/S60_steady.ZIP` (427 kB; 27 members) | IIHR Ship Hydrodynamics "Series 60 Steady Flow" page, link `http://www2.iihr.uiowa.edu/efd_data_files/S60_steady.ZIP`, host offline; retrieved from the Internet Archive snapshot <https://web.archive.org/web/20200708041223id_/https://www.iihr.uiowa.edu/efd_data_files/S60_steady.ZIP> (page snapshot 2022-08-18) | `bfdfbd2b4471b0db4f09fb7ce158131a7b4b2fe6575aee36dcab29e76e2906a4` | no license stated; the page asks users to cite Longo (1990), Longo, Stern and Toda (1993), Toda, Stern and Longo (1991, IIHR Report 352) and Toda, Stern and Longo (1992) |
| `dtic_ada105972/ADA105972.pdf` (1.5 MB, scanned, 42 pages) | Kim, Y.-H. and Jenkins, D. (1981), "Trim and sinkage effects on wave resistance with Series 60, C_B = 0.60", DTNSRDC/SPD-1013-01, DTIC AD-A105972; <https://web.archive.org/web/20250202091731id_/https://apps.dtic.mil/sti/tr/pdf/ADA105972.pdf> (the DTIC host refused direct access, HTTP 403) | `3a0984afe9052ca0088cc7d20e090672c64c5fec390be90fe65dc342d900d880` | "Approved for public release; distribution unlimited" (US Government report) |

**Citations.** Toda, Y., Stern, F. and Longo, J. (1992), "Mean-flow measurements in the boundary
layer and wake and wave field of a Series 60 C_B = 0.6 ship model, Part 1: Froude numbers 0.16 and
0.316", J. Ship Research 36(4):360-377. Longo, J., Stern, F. and Toda, Y. (1993), Part 2, J. Ship
Research 37(1):16-24. Kim and Jenkins (1981) as above. Todd, F.H. (1953), "Some further experiments
on single-screw merchant ship forms, Series 60", Trans. SNAME 61.

## Files

| File | Content | Units and frame | Error |
|---|---|---|---|
| `s60_iihr_surface_grid.csv` | IIHR half-hull surface grid `S60_offsets.tec` zone 1 (131 stations j from bow to stern × 40 girth points i from keel to deck, y ≥ 0) | x/L from the FP, **aft positive** (AP at 1); y/L to the measured side; z/L **up from the design waterline**; L = L_pp = 3.048 m | printed to 1e-12 L; see the self-checks |
| `s60_iihr_wave_cuts_fr0316.csv` | far-field longitudinal cuts (capacitance wires) at **Fn 0.316**, x/L −0.382 to 4.147 (800 points, step 0.00567): the three primary cuts y/L 0.07546, 0.15420, 0.20669 and the report cuts 0.10827, 0.25262; the file holds 18 cuts at y/L 0.0755-0.3507 (all y in `s60_checks.json`) | ζ/L; x from the FP aft positive, plus the midship frame (x − 0.5) and the study ship frame X = 0.5 − x | not printed (see "Uncertainty" below) |
| `s60_iihr_nearfield_fr0316.csv` | servo-gauge near-field elevations at Fn 0.316, a bow zone (x/L −0.05 to 0.25) and a stern/wake zone (x/L 0.85-1.2), body-fitted points | as above | not printed |
| `s60_iihr_hull_wave_profiles.csv` | hull wave profiles at Fn 0.25, 0.30, 0.316 (17 points, x/L 0-1, ζ/L) | as above | not printed |
| `s60_iihr_resistance.csv` | 37 resistance points, Fn 0.085-0.369 on L = 3.048 m: U, Re/1e6, C_T, C_F (ITTC 1957, checked to 5e-8), C_R | coefficients × 1e3 | sinkage and trim condition not stated in the retrieved files |
| `s60_kj1981_resistance.csv` | Kim and Jenkins Tables 6 (fixed) and 7 (free): C_T, C_F, C_R, **C_W from a longitudinal wave cut** 2.3 m off the centerplane (y/L_pp 0.377, Eggers method, Reed 1979), Re | **Fn on L_WL** (6.2 m); C on the wetted surface (at rest for the fixed model); × 1e3 | none printed; at least 4 runs per Fn at 0.22, 0.25, 0.28, 0.30, 0.32, 0.35 |
| `s60_kj1981_sinkage_trim.csv` | Table 5: bow and stern rise (cm), sinkage and trim nondimensional (free model) | as printed | none printed |
| `s60_todd1953_offsets.csv` | Todd's table of offsets as reprinted by Kim and Jenkins (Table 2): 25 stations × 8 waterlines, section areas | fractions of the waterline's maximum half-breadth and of the draft; x/L_pp = station/20 from the FP | printed to 0.001 |
| `s60_cw_measured.csv` | the hard C_W band of the afterbody correction study: fixed-model wave-pattern C_W ± 2σ with σ = 10 % (checker assumption), and C_R as the k ≥ 0 bound | Fn on L_WL, × 1e3 | as stated |
| `s60_checks.json` | grid hydrostatics, Todd-against-grid offsets, cut windows and noise statistics, the near-field/far-field overlap, internal checks of the transcribed tables | – | – |

Particulars (Todd 1953 via Kim and Jenkins Table 1, full scale): L_pp 121.92 m, L_WL 123.96 m,
B 16.25 m, C_B 0.60, C_X 0.977, C_P 0.614, C_WP 0.706, half entrance angle 7.0°, L/B 7.50, B/T 2.50,
wetted surface 2534.40 m² (S/L_pp² 0.1705). Forebody and afterbody prismatic coefficients 0.581 and
0.646 (Table 2 header). The IIHR model is this hull at L = 3.048 m; the DTNSRDC model at 6.1 m.
Neither model has a transom: the stern is a cruiser stern with a propeller aperture region.

## Transcription and digitization

- **IIHR files** are Tecplot ASCII; every number is transcribed exactly (`derive_w9.py`).
- **Kim and Jenkins tables:** typed from the OCR text layer of the scan and checked digit by digit
  against page images rendered at 110 and 300 dpi (Tables 1, 2, 6, 7 and the notation page). Internal
  checks: C_T − C_F − C_R = 0 in every printed row; C_F equals ITTC 1957 at the printed Re to 4e-7.
  Remaining transcription error: none found; a misread would show as a non-zero residual in
  C_T − C_F − C_R except in the C_W column, which has no internal check.
- **Fn conventions:** IIHR on L = L_pp (U/√(gL) checked against U_c); Kim and Jenkins on L_WL
  (notation page: F_n = U/√(g L_WL)). Fn_Lpp = Fn_Lwl × √(L_WL/L_pp) = 1.0084 Fn_Lwl.

## Self-checks of the IIHR grid (`s60_checks.json`)

| Quantity | Grid | Published (Todd) | Difference |
|---|---|---|---|
| C_B on L_pp, B, T | 0.5964 | 0.60 | −0.6 % |
| Wetted surface S/L² | 0.17057 | 0.17050 | +0.04 % |
| L_WL/L_pp | 1.01596 | 1.01673 | −0.08 % |
| B_WL/L | 0.13354 | 0.13333 | +0.16 % |
| C_WP | 0.7060 | 0.706 | 0.00 % |
| LCB | −1.47 % L (aft of midship) | not in the retrieved sources | – |
| Todd half-breadths at waterlines 0.25-1.00 T, stations ½-19½ | rms 0.28-0.45 %, max 0.97 % of B/2 | – | – |

## Uncertainty of the cuts

The IIHR uncertainty table (`S60b_ua.doc`) lost its row labels in transcription, so it is not used.
Two data-only estimates are used instead:

- **noise ratio:** the rms of each primary cut ahead of the bow (x/L ≤ −0.15, mean removed) over
  its rms in its comparison window (mean removed), pooled over the three primary cuts: **3.5 %**;
- **gauge consistency:** the near-field servo gauge at y/L 0.075 against the far-field wire at
  y/L 0.0755 over x/L 0.85-1.2 (10 points): **1.6 %** relative rms difference.

The study uses U_A = √(0.035² + 0.016²) = **0.04** for the IIHR cuts.

## Conditions and limitations

- **Tank:** IIHR towing tank 100 m × 3.048 m × 3.048 m (University of Iowa facility page); the tank
  half-width is 0.5 L, so the bow wave's wall reflection reaches cut y at
  x_FP = (1 − y/L)/tan 19.47°: 2.61, 2.39 and 2.24 L for the primary cuts. The comparison windows
  end 0.1 L before that. Deep water (k₀h ≈ 10).
- **Sinkage and trim of the IIHR model:** not stated in the retrieved files or pages; the 1992
  paper was not retrieved. Treated as unknown and stated with every result.
- **Kim and Jenkins:** the fixed model is the condition of a linear model at rest. Their wave-pattern
  C_W "implicitly contains viscous effects" (their words): it measures the radiated wave energy at
  y/L_pp 0.377, the quantity the Kelvin amplitude needs. DTNSRDC deep-water basin 15.54 m wide,
  6.7 m deep.
- **Not retrieved:** IIHR Report 352 and the 1992/1993 papers (TU Delft repository unreachable);
  the ITTC 18th Resistance Committee cooperative Series 60 data (1986/1987); Todd's 1953 LCB table.
