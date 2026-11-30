<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Kelvin benchmark hulls

Public hull geometry and towing-tank data for the Kelvin benchmark.
No value here comes from cuRF output or from a wave model.

| Hull | Directory | Geometry | Measured data |
|---|---|---|---|
| KRISO Container Ship (KCS) | [kcs/](kcs/README.md) | Station offsets and centerline profile, full scale (L_pp 230 m) | KRISO wave cuts (36 longitudinal cuts) and hull wave profile at Fn 0.26, fixed; C_T at Fn 0.26 (KRISO, fixed) and at six Fn 0.108-0.282 (NMRI, free sinkage and trim) |
| KRISO VLCC (KVLCC2) | [kvlcc2/](kvlcc2/README.md) | Station offsets and centerline profile, full scale (L_pp 320 m) | **not retrieved** (no wave cut, wave pattern or resistance at Fn 0.142) |
| DTMB 5415 (INSEAN model 2340) | [dtmb5415/](dtmb5415/README.md) | Gothenburg 2000 structured surface grid (193 × 49, model scale 5.72 m), IGES kept outside | INSEAN longitudinal cut y/L 0.172 with point-wise U_D, hull wave profiles at Fn 0.28 and 0.41, global wave field (report-only), C_T, C_F0 and k at Fn 0.28 (free sinkage and trim) |
| Parabolic Wigley | [../wigley_cw_kang1982.csv](../wigley_cw_kang1982.csv) | closed form (`w0_common.py`) | Kang et al. (1982) thin-ship C_w and the 1979 tank envelope; no new retrieval |

The panel-method Kelvin sources add [transom/](transom/README.md) (transom regime thresholds and
the dead-water closure length) and [dawson/](dawson/README.md) (the retrieval record of the Dawson
method sources; nothing numeric).

## Files in this directory

| File | Content |
|---|---|
| `derive_tables.py` | Transcribes the raw files into the CSV tables, computes the offsets self-checks and the measured C_W (Prohaska rule). Run in the container: `python -I derive_tables.py BENCHMARK_DIR [wave_global.dat]` |
| `xls_cells.py` | Minimal reader for the legacy `.xls` sheets (cell values only; no formula or macro evaluation) |
| `offsets_checks.json` | Displacement, LCB, waterline length and beam integrated from the published offsets |
| `derive_5415.py` | Transcribes the DTMB 5415 downloads into `dtmb5415/` and integrates the grid's hydrostatics. Run in the container: `python -I derive_5415.py BENCHMARK_DIR RAW_DIR` |

## Handling of downloaded files

- Each download sits unmodified in its own `raw/<item>/` directory and is read only as data, with
  `python -I` inside the container. Zip members are read in memory and never extracted.
- **Terms.** None of the source pages states a license or terms of use. The files were posted by
  the workshop organizers (Gothenburg 2000, CFD Workshop Tokyo 2005 and 2015, SIMMAN 2008) for
  public CFD validation and are credited below to KRISO, SRI/NMRI and FORCE Technology. The raw
  copies are small (under 200 kB in all) and are not tracked (see [Raw source copies](#raw-source-copies)): the derived tables, URLs and
  SHA-256 sums below suffice to re-fetch and re-derive.
- **Kept outside the repository** (regenerable, under
  `examples/simulation/scenarios/maritime/wake-sar/data/output/w5-kelvin-benchmark/raw/`):
  - `wave_global.dat` (KCS Fn 0.26 wave field, 1.45 MB), SHA-256
    `861b5e6d0b6877770a4e086bc625da1dca39a24b254d2ac74023e6aa50c8831c`, from
    <https://web.archive.org/web/2010id_/http://www.nmri.go.jp/cfd/cfdws05/gothenburg2000/data/KCS_data/fixed/wavetecp/wave_global.dat>;
  - the KCS IGES `KCS_hull_SVA.zip` (SHA-256 `b50adace1ddf255fc0b471d3394edaacd27d3bebb298f3b1fc5dad5ae4f7f88c`,
    <http://www.simman2008.dk/PDF/KCS_hull_SVA.zip>, also on <https://t2015.nmri.go.jp/kcs_gc.html>)
    and the KVLCC2 IGES `kvlcc2.zip` (SHA-256 `dc032647f00a68d354ede2f4b1ee3d68cd048bc3d34d221c2a8c9aac3a6dd548`,
    <http://www.simman2008.dk/Technical%20data/ships/Tanker%20VLCC2/ship%20data/Geometry/Hull/kvlcc2.zip>).
    Both are untrimmed NURBS surfaces (IGES entity 128); not used, since the offsets reproduce the
    published displacement to 0.14 %.

## Retrieval notes (2026-11-10)

- **Retrieved:** the Gothenburg 2000 KCS and KVLCC2 pages and data as mirrored on the CFD
  Workshop Tokyo 2005 site (`www.nmri.go.jp/cfd/cfdws05/`, now offline), through Internet Archive
  snapshots; the Tokyo 2015 KCS pages and Case 2.1 sheets (`t2015.nmri.go.jp`); the SIMMAN 2008
  KCS and KVLCC2 particulars and IGES files (`www.simman2008.dk`).
- **Not retrieved:**
  - KVLCC2 measured wave pattern, wave cuts and resistance at Fn 0.142 (Gothenburg 2010 Case 1.x,
    KRISO). The Gothenburg 2010 site is offline and its data were on an FTP server that no archive
    holds; the Gothenburg 2000 KVLCC2 data are wind-tunnel (Fn 0) only.
  - A published KCS form factor. Lee, Ha et al. (Brodogradnja, KCS geosims including 1/31.6,
    Prohaska) was refused by the host (HTTP 418); Kim, Van and Kim (2001), Exp. Fluids 31:567-578,
    and the Tokyo 2015 assessment book (Hino et al. 2021, Springer) are paywalled. The Prohaska rule
    derives (1 + k) from the Tokyo 2015 C_T curve instead (kcs/README.md).
  - KRISO towing-tank dimensions (needed for wall reflections); the benchmark treats the tank as
    open water.
- **Examined, not used:** Hosseinzadeh et al. (2025), Data in Brief 58:111257 (KCS at Fn 0.26,
  self-propelled with rudder and waves; no longitudinal wave cuts).
- **Values must not be adjusted toward any model output.**

## Raw source copies

The sources state no license or terms of use, so the raw downloads named `raw/...` in the
per-hull READMEs are not tracked. Only the derived numeric tables, the URLs and the SHA-256
hashes are. To reproduce, fetch each file from its URL, check its hash, and place it under the
hull's `raw/` directory before running `derive_tables.py`.
