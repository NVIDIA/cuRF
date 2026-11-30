<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Published Neumann–Michell results (implementation check for the NM sources)

Retrieved 2026-11-11. These are **model results of the published theory**, not measurements. The study uses
them only to check that its implementation of the Neumann–Michell (NM) theory reproduces the
authors' own (check V3); they are never a benchmark target.

## Sources

| Item | Source | SHA-256 | Terms |
|---|---|---|---|
| `iwwwfb28_22/iwwwfb28_22.pdf` (4 pages) | Huang, F., Li, X., Noblesse, F., Yang, C. and Duan, W. (2013), "Illustrative applications of the Neumann-Michell theory of ship waves", 28th International Workshop on Water Waves and Floating Bodies (IWWWFB 28), abstract 22, <http://www.iwwwfb.org/Abstracts/iwwwfb28/iwwwfb28_22.pdf> | `4ee0b4c2c05f62d0c7e5cf144d9ba8ead2c9e9b1a23cc272abe0ce43230574a5` | none stated; workshop abstract posted openly |
| `iwwwfb39_28/IWWWFB39_28.pdf` | Liang, H., Liu, J. and Taskar, B. (2024), "A least-square high-order boundary element method for modelling ship waves", IWWWFB 39, <https://sites.dundee.ac.uk/iwwwfb2024/wp-content/uploads/sites/197/2024/04/IWWWFB39_28.pdf>: states the NM boundary-integral equation in vector-Green-function form (its eqs. 5-8), used for the implemented formulation | (not stored; text read only) | none stated |

The journal papers behind them were not retrievable (publisher pages refused automated access):
Noblesse, Huang and Yang (2013), "The Neumann–Michell theory of ship waves", J. Eng. Math.
79:51-71, doi:10.1007/s10665-012-9568-7; Huang, Yang and Noblesse (2013), "Numerical implementation
and validation of the Neumann–Michell theory of ship waves", Eur. J. Mech. B/Fluids 42:47-68,
doi:10.1016/j.euromechflu.2013.05.002; Huang, Noblesse and Yang (2013), Eur. J. Mech. B/Fluids
38:22-37; He et al. (2021).

## Files

| File | Content | Error |
|---|---|---|
| `nm_huang2013_fig4_cw.csv` | Fig. 4 of the IWWWFB 28 abstract: NM wave-drag coefficient C_W against F for the Wigley hull (F 0.10-0.45), Series 60 C_B 0.60 (0.10-0.40), DTMB 5415 (0.10-0.45) and KCS (0.10-0.296), two curves each: `near` (hull-pressure integration) and `far` (Havelock far-field formula). Hulls fixed, no sinkage or trim. 43-82 points per curve, the published polyline vertices | see below |
| `nm_fig4_calibration.json` | the axis calibration of each panel: tick positions and labels, and the fit residuals | – |

## Extraction

The figure is vector graphics. `derive_w9.py` reads the inflated page content stream
(`raw/nm_fig4/nm_stream4.bin`, the fourth Flate stream of the PDF, SHA-256 of the PDF above), takes the
red (near) and blue (far) stroked polylines of each panel, and maps them to (F, C_W) with a linear fit
to the panel's major tick marks and their printed labels. Tick residuals are ≤ 4e-7 in C_W and
≤ 3.2e-5 in F. The error is therefore that of the plotted curves themselves (line width about 0.5 %
of the axis range), not of a digitization. The experimental markers of the figure are not extracted.

- **Hull and F conventions:** "F" is the Froude number as plotted; the abstract does not say whether it
  is on L_pp or L_WL (they differ by 0.8 % in F for the Series 60). The Series 60 and Wigley tank data
  shown are for fixed models; the 5415 and KCS data are for free models.
- **Panels in the published runs:** 8000 flat triangles per half hull for the Wigley and the Series 60,
  9600 for the 5415, 18 960 for the KCS (Fig. 3 caption).
- **Values at the study's check points** (far-field C_W × 1e3, linear interpolation in F): Wigley 1.726
  (F 0.30), 1.371 (0.35), 1.898 (0.40); Series 60 3.105 (0.30), 3.218 (0.32), 3.387 (0.35).
