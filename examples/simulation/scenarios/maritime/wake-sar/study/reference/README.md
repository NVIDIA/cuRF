<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Wake study reference values

Published values and closed forms the wake study and its checks compare against. Each file names
its source, units and error. No value here comes from cuRF output or from another simulator's
wake model.

| File | Content | Source | Error |
|---|---|---|---|
| `kelvin_closed_forms.json` | Cusp half-angle and wave direction, the stationary-phase relation, transverse wavelength, amplitude decay laws, Michell's wave-resistance formula, the transient frequency | Reed and Milgram (2002) eqs. (1)-(3); Pierre (2015) slides eqs. (1)-(3); checker derivations where marked | exact closed forms; printed values rounded to 1 arcmin |
| `marangoni_damping.json` | Damping ratio y(k; E, theta) in the resonant form, with X, Y, limits and the resonance identity; the superseded non-resonant form; the Langmuir equation of state and its default Gamma_inf; water constants | Alpers and Huhnerfuss (1989) after Lucassen-Reynders and Lucassen (1969), transcribed from Campagne et al. (2018) eqs. (2)-(3) evaluated at pi - theta; elastic form as printed in Ermakov et al. (2018) eq. (6); Langmuir (1917) | exact formula (checked by both limits and by y = 2 y_inext at X = 1); Gamma_inf a textbook value |
| `dielectric_mixing.json` | Maxwell Garnett for bubbles (water host) and foam (air host); Bruggeman for the model spread | Sihvola (1999) | exact formulas |
| `wake_observations.csv` | Published dark-wake width and growth, bubbly-zone and white-water lengths, persistence, turbulence law, bubble-wake persistence, width, depth and void fraction, whitecap foam decay times, qualitative slick-damping trends | Reed and Milgram (2002); Trevorrow et al. (1994); Stanic et al. (2009); Callaghan et al. (2012); Gade et al. (1998 JGR, 1998 RSE); Alpers and Huhnerfuss (1989) | per row; most are printed ranges or orders of magnitude |
| `hull_particulars.json` | Parabolic Wigley and Wigley I definitions; the review hull's L_wl, B_wl and T; the film calibration anchor (dimensions only); the dimensions of the four earlier review hulls (record only) | ITTC Wigley form (Kajitani et al. 1983, not retrieved; confirmed by Pierre 2015); the study's Wigley I; the feeder's OBJ (not a publication) | exact definitions; OBJ measurements to 0.01 m |

## Review hull

The study reads one ship mesh, the container feeder of the maritime examples
([`examples/simulation/assets/feeder/`](../../../../../assets/feeder)): waterline
length 86.03 m, waterline beam 13.20 m, draft 5.00 m, block coefficient 0.60. Its hull name in
the scripts is `fdr`, and its speeds are 7 m/s (Fn 0.24) and 9 m/s (Fn 0.31), the speeds of the
review campaign ([`config/cases.yaml`](../../config/cases.yaml)). The serpentine track is at
8 m/s with a 96 s period and the stop is from 7 m/s. No script reads a mesh from outside the
repository, and no environment variable names a mesh directory.

The feeder is slender: its waterline is 6.5 beams long, and the wake model's `kelvin_vessel`
record gives rms |dY/dx| 0.171 and bluff share 0.047. Its hull form was tuned to the Series 60
coefficients at a block coefficient of 0.60, one of the three hull families of the Kelvin
amplitude calibration, and 9 m/s lies inside that calibration's Froude range (0.26 to 0.32). It has no transom: below the waterline it ends aft on a vertical sternpost
0.3 m wide and its transom lies above the waterline, so the study's rule, the wake model and
`checks/transom_geometry.py` all find no transom and no step area.

### Results that came from earlier hulls

Before the feeder, the study ran on the tug of the repository ([`examples/simulation/assets/boat/`](../../../../../assets/boat), 24.36 m on the
waterline at 4 and 6 m/s; bluff, with rms |dY/dx| 0.305) and, before that, on three hulls whose meshes are not
distributed: an 81.2 m stern trawler (4 and 7 m/s), a 147.2 m destroyer (8 and 15 m/s; a
serpentine at 10 m/s with a 120 s period) and a 366 m container ship (8 and 12 m/s). `hull_particulars.json` keeps their
dimensions under `earlier_review_hulls` as a record. The results below were produced with the three
earlier hulls and are not reproduced by the scripts as they now stand.

| Result | Where it is used | State |
|---|---|---|
| Film lifetime `film_lifetime_s` = 1671.04 s | `config/review.yaml`, `tests/wake/film_support.hpp` | **Reproducible.** The calibration uses only a length, a beam and a speed. These are kept as the particulars-only anchor `calibration_anchor` (147.2 m × 18.6 m at 8 m/s), a set of dimensions and not a mesh. With the damping model V_a on the spectrum without the clean-sea model, 1671.04 s gives the rule's −1 dB at 3600 s to 1e-14 dB on the anchor. On the clean-sea model the rule has no finite root, and `params_q158.py` holds the value |
| Width law `width_s0` = 1.15585, `kappa_k` = 0.0552363 | the same | **Reproduced.** The fit is in x/L and W/B and uses no hull |
| Kelvin panel-count rule (N_x, N_z coefficients) | `src/simulation/wake/kelvin/discretization.cpp`, `w0_common.SHIPPED_PANEL_RULE` | **Not regenerable.** Fitted by `kelvin_spectral.py` (`rule2`) over the Wigley and the three hulls' convergence protocols. The stored coefficients are the record; `rule2` now refits the Wigley and feeder cases, marks the refit as not the shipped rule and reports the shipped rule's counts against them |
| Per-ship film contents, fade ages T_D, Kelvin reach T_K and `max_age` | wake documentation and `tests/wake/film_support.hpp` (rows for the three hulls) | **Not regenerable for those hulls.** `params_study.py`, `params_q158.py` and `params_q159.py` now write the feeder's rows. The rows depend on dimensions only, which `earlier_review_hulls` keeps |
| Hull validity (rms and max \|dY/dx\|, block coefficient, transom B_T, T_T, A_T, Fn_T and regime, warnings) | wake documentation | **Not regenerable.** Needs the meshes. `kelvin_steady.py`, `kelvin_a8.py`, `kelvin_transom.py` and `checks/transom_geometry.py` now measure the feeder |
| Kelvin convergence levels, time steps, the transom closure against the step alone (T5), the frozen-option errors and the GPU cost tables | wake documentation | **Not regenerable.** Needs the meshes; the scripts now run the feeder's cases |
| Film transport sampling (r of the path sections and of the grid) and the film frozen-option errors | wake documentation | **Not regenerable for those cases.** `film_study.py` and `film_frozen.py` use dimensions only and now run the feeder's cases |
| Panel-method review rows and the afterbody-factor review rows (X_mid, P, γ, a_eff) | wake documentation | **Not regenerable.** Needs the meshes; `panel_study.py`, `panel_report.py` and `w9_fit.py` now run the feeder |
| Kelvin amplitude sensitivity and the SAR checks of the amplitude calibration and of slope-placed breakers | `kelvin_sensitivity.py`, `w10_sar_check.py`, `w11_sar_check.py` | **Not regenerable.** Run on the container ship at 12 m/s and the destroyer at 8 m/s. The scripts now take the feeder's four core cases. `w11_sar_check.py` also needs `w11-diag/`, the output of a script that is not in the repository, and stops without it |

The transom checks proper (T0 to T3) use the Wigley and the truncated Wigley
(`transom_wigley_michell.json`) and are unaffected. The Kelvin benchmark, the panel-method
protocols, the thin-ship baseline and the afterbody fit use the published benchmark hulls in
[benchmarks/](benchmarks/README.md), whose offsets and tank data are in the repository or are
public downloads that its pages name, and are unaffected. The
global Kelvin amplitude 0.407 is a fit on three of those benchmark hulls, not on a review hull.

## Retrieval notes (2026-11-09)

- **Retrieved in full:** Reed and Milgram (2002), Annu. Rev. Fluid Mech. 34:469-502 (an
  author-library copy on Zenodo, record 1234971); Campagne et al. (2018), arXiv:1803.07663;
  Pierre (2015), <https://www.benasque.org/2015pde/talks_contr/262_PIERRE_benasque_2015.pdf>.
  Text was extracted by inflating the PDF content streams; Greek letters are lost in the
  extraction and were restored by dimension checks, as each file states.
- **Abstracts only:** Alpers and Huhnerfuss (1989) and Gade et al. (1998 JGR) via EarthRef
  (ERR/47763, ERR/50442); Peltzer et al. (1992) and Milgram et al. (1993b) via EarthRef
  (ERR/48770, ERR/48838); Stanic et al. (2009) via aquila.usm.edu/fac_pubs/1119. Trevorrow et
  al. (1994), Callaghan et al. (2012) and Gade et al. (1998 RSE) via search-engine summaries
  of their abstracts: their values must be confirmed against the abstracts before any hard
  check uses them.
- **Not retrieved** (publisher or host refused access): Alpers and Huhnerfuss (1989) full
  text and figures; Huhnerfuss et al. measured damping ratios (1981, 1983); Gade et al. (1998)
  values; Peltzer et al. (1992) pressure-elasticity data; Milgram et al. (1993a, b) full text;
  Michell C_w curves and wave cuts for the Wigley hull (Lazauskas 2009 thesis is
  copy-protected; Kajitani et al. 1983; McCarthy 1985; Gotman 2002); Havelock (1949) and
  Wehausen (1964) transients; near-surface void fractions of stern wakes and of foam.
- **Examined and rejected:** the C_w-versus-Fn figure in Pierre (2015). Its hull is not
  stated, and its hump and hollow Froude numbers do not match Michell's integral for the
  parabolic Wigley, so it is not stored.
- **Working copies** of the retrieved PDFs are not kept in the repository. They can be fetched
  again from the sources above.
- **Values must not be adjusted toward any model output.**

## Further open-source references (retrieved 2026-11-09)

Added from open sources only (journal-publisher copies, the author-hosted Nature and IEEE copies
on the Melville lab site, arXiv, KoreaScience, an ESA workshop presentation). Copies on third-party
hosts and the copy-protected Lazauskas thesis were not used. Each file states its source, units
and 1-sigma digitization error.

| File | Content | Source | Error |
|---|---|---|---|
| `slick_contrast_gade1998_digitized.csv` | VV contrast (dB) of oleyl-alcohol slicks against Bragg wavenumber: SIR-C/X-SAR L, C, X and the L-S-C-X-Ku scatterometer at U10 = 5 m/s (35 deg) and 7 m/s (31 deg) | Gade et al. (1998 JGR; 1998 RSE) as **reproduced** in Ermakov et al., SEASAR 2012, slide 21 (secondary) | k 2.5 %, 0.3 dB |
| `slick_contrast_ermakov2012.csv` | Linear contrast of OLE (and DA) slicks against wind, TerraSAR-X, Envisat ASAR, X- and Ka-band scatterometers; 2011 table as printed | Ermakov, da Silva, Kapustin, Sergievskaya, SEASAR 2012, slides 10-11 | printed; digitized 0.07 m/s, 0.015 in log10 |
| `film_properties_ermakov2012.json` | Surface tension and elasticity of Emkarox, vegetable oil, oleyl alcohol (15 mN/m), oleic acid (22 mN/m), dodecyl alcohol (70 mN/m) | same, slide 4 | as printed |
| `wigley_cw_kang1982.csv` | Parabolic Wigley (L 2 m, B/L 0.1, B/T 1.6, C_B 0.444): first-order thin-ship C_w at nine Fn in 0.20-0.40, and the 1979 Workshop envelope of tank C_R/C_w for Fn 0.15-0.45 | Kang, Lee and Hyun (1982), KIMM Bulletin 153-167, Fig. 6 | Fn 0.002, C 0.03e-3 (calc); 0.1e-3 (envelope) |
| `void_fraction_observations.csv` | Breaking-plume void fractions (0-100 %, >20 % for half a period, plume-mean fit 0.8 (t/T)^(-2/3) %), field peaks 24 % at 0.2 m and 5 % at 0.5 m, and model-scale transom-wake void-fraction contours | Lamarre and Melville (1991 Nature; 1992 IEEE JOE); Drazen et al. (2010) arXiv:1410.1872 | per row |

- **Abstracts confirmed** (Crossref, publisher-deposited, 2026-11-09): Trevorrow, Vagle and Farmer
  (1994), doi:10.1121/1.408706: widths "up to 66 m (ship speed 10 kn)", depths "7-12 m", persistence
  "approximately 7.5 min", near-surface Mv peak about 0.3 m^-1 at 120 and 200 kHz, roughly uniform
  in the top 5-6 m. Callaghan, Deane, Stokes **and Ward** (2012), JGR 117, doi:10.1029/2012JC008147:
  0.2-10.4 s for 552 events and 1.4-4.8 s area-weighted. Rows O9-O11, O13 and O14 match these.
- **Gade et al. (1998 RSE)** is doi:10.1016/S0034-4257(98)00034-0, title "On the reduction of the radar
  backscatter by oceanic surface films: scatterometer measurements and their theoretical
  interpretation"; its abstract is withheld from Crossref and Semantic Scholar, so row O16 is still
  unconfirmed against the abstract. The digitized scatterometer points support its trend at 5 m/s.
- **Still not retrieved:** Alpers and Huhnerfuss (1989) figures and table, Huhnerfuss et al. (1981,
  1983) measured damping ratios (the Max Planck repository copy is behind a bot challenge), Peltzer
  et al. (1992) pressure-elasticity data (abstract only, doi:10.1029/91JC01875, no values), Milgram
  et al. (1993a) and Reed and Milgram (2002) Fig. 12, foam void fraction, Havelock (1949) and
  Wehausen (1964) transients, Wigley wave cuts.

## Film wind input and transom references (retrieved 2026-11-09)

References for the film's reduction of wind input and for the transom in the Kelvin source. Each
file states its source, units and error.

| File | Content | Source | Error |
|---|---|---|---|
| `film_wind_input_reduction.json` | Evidence that a film lowers u* over the slick while the growth law in u*/c is unchanged; NSM09's u*_slick = beta u* with beta = 0.7 for an OLA slick (|E| 25.5 mN/m, U10 5.7 m/s); Ermakov et al.'s slick-specific u* in the growth term; the field and laboratory magnitudes | Mitsuyasu and Honda (1982) abstract; Nunziata, Sobieski and Migliaccio (2009) full text (VLIZ open copy); Ermakov et al. (2012) slides; Wei and Wu (1992) abstract; Benetazzo et al. (2019) full text | per source; Wei and Wu's 3-16 % is tertiary and unconfirmed |
| `transom_flow.json` | Transom flow regimes against Fn_T = U/sqrt(g T_T) (wet below 1, dry at about 2.5); Doctors et al. (2007) ventilation regression as reprinted (inconsistent, not used); Robards (2008) on the hollow; the transom closure length lambda/4 (checker derivation, marked as such) | Haase et al. (UCL eprint 1520219) after Maki (2005), Robards and Doctors (2003), Maki et al. (2006); Robards (2008) thesis front matter | Fn_T* 2.5 +- 0.15; closure length exact in 2D linear theory only |
| `transom_wigley_michell.json` | Michell R of the parabolic Wigley truncated at a transom (x_T = -L/4), with the exact step term and with the lambda/4 closure, Fn_wl 0.20-0.50 | checker closed forms (x and z integrals exact; lambda by quadrature), cross-checked two ways | lambda tail < 1e-7 relative |

- **Not retrieved:** the Robards and Doctors (2003) and Doctors (2006) hollow-length regressions and
  transom-hull resistance data; Doctors et al. (2007) in the primary paper; Wei and Wu (1992) full
  text; Gade et al. (1998 RSE) full text with its beta values; the Mitsuyasu and Honda (1982)
  full text (publisher and mirror refused access).
- **Working copies** of the retrieved PDFs are not kept.

## Slick-contrast references (retrieved 2026-11-09)

References for the slick-contrast comparison. Each file states its source, units and error. Values
are as printed; figure readings by eye are marked as such, since the figures were read without a
renderer, and none of them sets a bound.

| File | Content | Source | Error |
|---|---|---|---|
| `slick_contrast_ermakov2018.csv` | Confirmation set: total VV and HH contrasts, with the Bragg and non-Bragg component contrasts, of OLE slicks. S, C and X bands at 60° (three look directions, 7 m/s), and TerraSAR-X at 37° (2014) and 32.5° (2015), with conditions (Table 1) | Ermakov, Sergievskaya, da Silva, Kapustin, Shomina, Kupaev and Molkov (2018), Remote Sens. 10, 1097, Tables 1-2 (CC BY 4.0, MDPI resource host) | printed values, last digit; winds printed to 1 m/s at 6 m |
| `clean_sea_polarization_hansen2016.csv` | Clean-sea C-band Radarsat-2 PR = HH/VV, measured against two-scale Bragg, and CP/PD, for seven cases at 29-49° and 4.3-8 m/s. A clean-model (sea-clutter) comparison | Hansen, Kudryavtsev, Chapron, Brekke and Johannessen (2016), IEEE JSTARS 9(11), Table I (Archimer accepted manuscript) | printed values |
| `slick_models_khcc_family.json` | The elastic-film damping ratio in its resonant form (E18 eq. 6); H16's breaking-crest suppression (eqs. 17-25, m = 20); E16's and E18's statements on non-Bragg contrasts and clean NRCS; checker identities that tell the two damping forms apart | E18 as above; Ermakov et al. (2016) Proc. SPIE 9999 99990A (Porto repository copy); H16 as above; Campagne et al. (2018) Fig. 1 | equations as printed; figure readings by eye (damping ratio ±2-3, NRCS ±1 dB) |

- `marangoni_damping.json` holds the resonant form: C18 eq. (2) evaluated at pi - th. At th = 0 this is Ermakov et al. (2018) eq. (6), y = (1 - X + X Y)/(1 - 2 X + 2 X^2).
  - Its checks add the resonance identity y = 2 y_inext at X = 1 and the bound y >= 1.
  - The earlier th = 0 form is kept under `superseded_form`, with the reason.
  - `checks/marangoni_form_check.py` passes: the identity to 4e-16, and the limits.
  - The EOS is unchanged.
- **Not retrieved:**
  - Ermakov (2010), the IAP RAS monograph behind E16's and E18's model curves;
  - Gade et al. (1998 RSE) full text;
  - AH89's phase convention for the complex modulus.
- **Working copies** of the retrieved PDFs are not kept.

## Kelvin benchmark hulls

KCS and KVLCC2 geometry and the KCS towing-tank data for the Kelvin benchmark are in
[benchmarks/](benchmarks/README.md), each with its source URL, SHA-256, terms and error.

The afterbody correction study adds [benchmarks/series60/](benchmarks/series60/README.md) (IIHR cuts and DTNSRDC wave-pattern C_W), [benchmarks/jbc/](benchmarks/jbc/README.md) (NMRI cuts of a very full hull) and [benchmarks/nm_published/](benchmarks/nm_published/README.md) (published Neumann–Michell C_W, an implementation check only), written by `benchmarks/derive_w9.py`.
