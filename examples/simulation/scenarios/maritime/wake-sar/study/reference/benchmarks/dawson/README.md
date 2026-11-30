<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dawson double-body method: retrieval record

Retrieved or attempted 2026-11-10 for the panel-method Kelvin sources. No numeric table is stored
here: the method's equations are derived from the exact free-surface conditions in
`panel_dawson.py`, because no primary text of the method was retrievable.
This file records what was and was not found, so a later retrieval can be checked against that
derivation.

## Not retrieved (primary and method-accuracy sources)

| Item | Citation | Status |
|---|---|---|
| Dawson 1977 | C. W. Dawson, "A practical computer method for solving ship-wave problems", Proc. 2nd Int. Conf. on Numerical Ship Hydrodynamics, Berkeley, 1977, pp. 30–38 | no open copy found; the citation, the double-body two-stage solution and the "four upwind point" first-derivative operator are confirmed only by secondary search summaries. Its printed operator coefficients were not seen |
| Raven 1996 | H. C. Raven, "A solution method for the nonlinear ship wave resistance problem", PhD thesis, TU Delft, ISBN 90-75757-03-4 (<http://resolver.tudelft.nl/uuid:e407e639-2a0e-476c-bc8d-446525756f16>) | repository connection refused |
| Raven 1998 | "Inviscid calculations of ship wave making — capabilities, limitations, and prospects", 22nd Symp. Naval Hydrodynamics | MARIN abstract only (raised-singularity methods; a difference scheme without numerical damping; resistance and stern flow as the critical issues; viscous neglect as the main limitation) |
| Raven 2010 | "Validation of an approach to analyse and understand ship wave making", J. Mar. Sci. Technol. 15 (doi 10.1007/s00773-010-0102-1) | paywalled |
| Sclavounos & Nakos 1988; Nakos 1990 | "Stability analysis of panel methods for free-surface flows with forward speed", 17th Symp. Naval Hydrodynamics; D. E. Nakos, PhD thesis, MIT (<https://dspace.mit.edu/handle/1721.1/13651>) | DSpace refused the download (HTTP 429) |
| Janson 1997 | C.-E. Janson, "Potential flow panel methods for the calculation of free-surface flows with lift", PhD thesis, Chalmers (SHIPFLOW XPAN) | record only |
| Larsson, Stern, Bertram 2003 | "Benchmarking of CFD for ship flows: the Gothenburg 2000 workshop", J. Ship Res. 47(1), 63–81 | abstract only |
| Choi et al. 2011 | "Panel cutting method: new approach to generate panels on a hull in Rankine source potential approximation", IJNAOE 3(4), 225–232 (KCS and Series 60 against data) | publisher HTTP 403 |
| Huang, Yang, Noblesse 2013; Ma et al. 2018 | Neumann–Michell theory, validation on DTMB 5415 (Fn 0.28 and 0.41) | an author-hosted copy was retrieved but its fonts carry no Unicode map, so no number could be read |
| IIHR Technical Report 421 | Olivieri et al. 2001, INSEAN 2340 resistance, sinkage, trim and wave data Fn 0.05–0.41 (DTIC ADA458075) | HTTP 403 |

## Consequences

- **Equations:** derived by the checker from the exact steady free-surface conditions linearized
  about the double-body flow. They reproduce Dawson's published form as quoted by secondary
  sources: (Φ_l² φ_l)_l + g φ_z = 2 Φ_l² Φ_ll on z = 0.
- **Radiation operator:** candidates defined by their order of accuracy (backward differences exact
  for quadratics or cubics on the local spacing), not by Dawson's printed coefficients. Their
  damping and dispersion are measured in the study by check P1 against the exact Kelvin source.
- **Method-class accuracy:** no published Dawson-method number on the KCS or the Wigley hull was
  retrieved. The hard tolerances therefore come from a ±30 % target combined with
  the data uncertainty, not from a published method spread.
- **Raw files:** none from this list is stored.
