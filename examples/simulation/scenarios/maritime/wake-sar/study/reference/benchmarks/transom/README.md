<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Transom-stern constants

`transom_constants.json` holds the published transom regime thresholds and the dead-water closure
length retrieved on 2026-11-10, each with its URL, SHA-256, terms and error, and the constants that
the panel-method Kelvin sources adopt from them (`adopted_constants`). The earlier transom items (Haase et al. after Maki 2005; Robards 2008; the inconsistent
reprint of Doctors et al. 2007) stay in [../../transom_flow.json](../../transom_flow.json).

| Key | Source | What it gives |
|---|---|---|
| D06 | Doctors (2006), IWWWFB21 abstract 10 | effective hollow length never below **6.680 T_T** (backward-facing-step dead water); static-draft analysis preferred; the regression coefficients are only in the figures |
| MTB04 | Maki, Troesch, Beck (2004), IWWWFB19 abstract 32 | ventilation thresholds: Saunders 4–5, naval combatants 3–3.5, Doctors 2.5, 2-D potential-flow crossing 2.6 |
| D10 | Drazen et al. (2010), arXiv:1410.1872, model 5673 | wet at static Fn_T 1.49 and 2.08, dry at 2.38 and 2.68 (dynamic 1.91 wet, 2.10 dry) |

**Not retrieved:** Robards and Doctors (2003, FAST) and Doctors et al. (2007, ISP 54) regression
coefficients (ResearchGate HTTP 403); Doctors (2007) "A numerical study of the resistance of
transom-stern monohulls". The raw PDFs have no stated terms and are kept outside the repository
(`examples/simulation/scenarios/maritime/wake-sar/data/output/w7-checker/raw/`).
