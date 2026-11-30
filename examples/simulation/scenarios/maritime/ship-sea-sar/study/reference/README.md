<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ship-sea reference values

Published values the ship-sea study and the ship-sea checks compare against. Each file names its
source, units and error. No value here comes from cuRF output.

| File | Content | Source | Error |
|---|---|---|---|
| `meissner_wentz_coefficients.json` | Sea-water permittivity model: equations, coefficients a0–a10, b0–b12, the 2012 b′ and d update, Stogryn conductivity | Meissner and Wentz (2004) IEEE TGRS 42(9) Tables 3 and 6, eqs. (6)–(17); Meissner and Wentz (2012) IEEE TGRS 50(8) Appendix A, Tables 6 and 7 (corrected sign of d3) | exact transcription |
| `meissner_wentz_2004_table2_pure_water.csv` | ε of pure water, measured and the paper's fit, 106 rows (88 used as hard checks) | MW 2004 Table 2 | half a unit of the last printed digit |
| `conductivity_pss78.json` | σ(35 psu, 15 °C) = 4.2914 S/m | UNESCO (1981); Culkin and Smith (1980) | ±0.00005 S/m printed; scale note inside |
| `wigley_I_particulars.json` | Wigley I definition, model particulars, closed-form hydrostatics, full-scale validation ship | Shi et al. (2026) JMSE 14(12) 1132 eqs. (24)–(25) and Table 2; Journée (1992) report 909; closed forms computed from the definition | printed values; closed forms exact to the digits shown |
| `wigley_I_fn03_head_seas_experiment.csv` | Measured heave/ζ_a and pitch × L/(2πζ_a), Wigley I, Fn = 0.3, head seas | Gerritsma (1988), digitized from Shi et al. (2026) Fig. 10, with the scale from Eq. (38) | 1σ: λ/L ±0.02, heave ±0.04, pitch ±0.03, plus an unknown reproduction error |
| `hull_closure_expected.csv` | Open-edge, triangle and keel expectations of the review hulls | measured from the hull meshes, not a publication | exact counts; keel ±0.05 m |

## Retrieval notes (2026-11-06)

- **The papers.** The Meissner–Wentz papers are the authors' copies hosted by Remote Sensing
  Systems:
  - <https://images.remss.com/papers/ssmi/the_complex_dielectric_constant_of_pure_and_sea_water_from_microwave_satellite_observations.pdf>
  - <https://data.remss.com/RTM/RSS_RTM_2012/RSS_RTM_2012/meissner_wentz_TGRS_2012.pdf>
  
  Their text was extracted by inflating the PDF content streams in the container.
- **Not retrieved.** The typeset IEEE versions, Gerritsma (1988) and Journée (1992). The
  Wigley experiment is therefore a secondary-source digitization, and the seakeeping comparison
  against it is report only.
- **Working copies.** The PDFs and the extracted Fig. 10 raster are kept, untracked, in
  `examples/simulation/scenarios/maritime/ship-sea-sar/data/output/ss0-sources/`. They can be fetched again from
  the URLs above and from doi:10.3390/jmse14121132.
- **Wigley digitization.** Marker centers were read by eye from the figure's embedded raster
  (3559 × 1387 px, viewed at 2000 px width), with the axes calibrated on the tick labels. A
  pixel-level re-read in the study may replace them, recording its own error. The values must
  not be adjusted toward any model output.
