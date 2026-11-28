# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 2a: crown diameter against height from the J17 Global Allometric Database.

J17 (Jucker et al., Global Change Biology 23(1) 177-190, 2017; open access, PMC6849852, read)
publishes stem-diameter models D = alpha (H x CD)^beta per region, forest type and functional
group (Appendix S4, Tables S3-S4, Supporting Information GCB-23-177-s001.docx, read), but no
crown-diameter-against-height equation. The 2a rule asks for "J17 ... crown diameter
against height" with J17's 90 % prediction interval. Resolution used here (recorded as an open
question): fit ln CD = a + b ln H by ordinary least squares to the raw trees of J17's own database
for the same subsets J17 uses (biogeographic zone x biome x functional group), and take the 90 %
prediction interval of that fit.

Data: "GlobalAllometricDatabase.xlsx", figshare doi 10.6084/m9.figshare.3413539.v1 (file 5342839,
md5 5a9e5c0e56c4010a04cf359ece0f756f, 79 334 trees with D, H and CD; the paper's 108 753 include
trees not released). Columns: D (cm), AGB, H (m), CD (m), Functional_type (Angio/Gymno),
Biogeographic zone, Biome.

Standalone (stdlib + numpy + scipy) so it can run isolated (python -I) on the downloaded file:
    python -I templates_j17_fit.py <GlobalAllometricDatabase.xlsx> <out.json>
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy import stats

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"

SUBSETS = [
    ("Palearctic", "Temperate mixed forests", "Angio"),
    ("Palearctic", "Temperate coniferous forests", "Gymno"),
    ("Nearctic", "Temperate mixed forests", "Angio"),
    ("Nearctic", "Temperate coniferous forests", "Gymno"),
]


def _col(ref: str) -> str:
    return "".join(ch for ch in ref if ch.isalpha())


def read_data(path: str) -> dict:
    with zipfile.ZipFile(path) as zf:
        strings = ["".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
                   for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("m:si", NS)]
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = {r.get("Id"): r.get("Target")
                for r in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels")).iter(f"{REL_NS}Relationship")}
        sheet = next(s for s in wb.find("m:sheets", NS) if s.get("name") == "Data")
        target = rels[sheet.get(f"{{{NS['r']}}}id")]
        sheet_path = "xl/" + target.lstrip("/").removeprefix("xl/")
        header = None
        rows = []
        with zf.open(sheet_path) as handle:
            for _, elem in ET.iterparse(handle):
                if elem.tag != f"{{{NS['m']}}}row":
                    continue
                cells = {}
                for c in elem.findall("m:c", NS):
                    v = c.find("m:v", NS)
                    if v is None:
                        continue
                    cells[_col(c.get("r"))] = strings[int(v.text)] if c.get("t") == "s" else v.text
                if header is None:
                    header = cells
                else:
                    rows.append(cells)
                elem.clear()
    name = {v: k for k, v in header.items()}
    return {"header": header, "rows": rows, "col": name}


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def fit(data: dict) -> dict:
    col = data["col"]
    zone_col = next(k for k, v in data["header"].items() if v not in ("D", "AGB", "H", "CD",
                    "Functional_type", "Biome", "Reference") and k not in ("A",))
    out = {"columns": data["header"], "zone_column": zone_col, "subsets": []}
    for zone, biome, group in SUBSETS:
        h, cd = [], []
        for r in data["rows"]:
            if r.get(zone_col) == zone and r.get(col["Biome"]) == biome and r.get(col["Functional_type"]) == group:
                hv, cv = _float(r.get(col["H"])), _float(r.get(col["CD"]))
                if hv > 0 and cv > 0:
                    h.append(hv)
                    cd.append(cv)
        x, y = np.log(np.array(h)), np.log(np.array(cd))
        n = x.size
        b, a = np.polyfit(x, y, 1)
        resid = y - (a + b * x)
        sigma = math.sqrt(float(np.sum(resid**2)) / (n - 2))
        out["subsets"].append({
            "zone": zone, "biome": biome, "group": group, "n": n,
            "a": float(a), "b": float(b), "sigma_ln": sigma,
            "x_mean": float(x.mean()), "sxx": float(np.sum((x - x.mean()) ** 2)),
            "t90": float(stats.t.ppf(0.95, n - 2)),
            "h_min_m": float(np.min(h)), "h_p05_m": float(np.percentile(h, 5)),
            "h_median_m": float(np.median(h)), "h_p95_m": float(np.percentile(h, 95)),
            "h_max_m": float(np.max(h)),
            "form": "ln CD[m] = a + b ln H[m]; 90 % PI half-width t90 sigma sqrt(1 + 1/n + (ln H - x_mean)^2/sxx)",
        })
    return out


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    result = fit(read_data(argv[1]))
    with open(argv[2], "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    for s in result["subsets"]:
        print(f"{s['zone']:10s} {s['biome']:30s} {s['group']:5s} n={s['n']:6d} a={s['a']:.4f} "
              f"b={s['b']:.4f} sigma={s['sigma_ln']:.4f} H {s['h_min_m']:.1f}-{s['h_max_m']:.1f} m")


if __name__ == "__main__":
    main(sys.argv)
