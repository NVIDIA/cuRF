# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Input to the c_tau bound (independent check): pooled within-cluster scatter of the stored slick
# contrasts.
# Data only (no model). A cluster is a set of points of one data set with the same panel/date, instrument,
# U10, incidence and look, and Bragg wavenumbers within 3 % of each other; the pooled standard deviation is
# sqrt(sum (x - mean_c)^2 / sum (n_c - 1)).
import os as _os
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[7]
import csv
import json
import math
import sys

REF = str(_ROOT / "examples/simulation/scenarios/maritime/wake-sar/study/reference") + "/"
def rows(name):
    with open(REF + name) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))
def clusters(points):
    # points: list of (key, k, value); split each key's points into k-clusters (gap > 3 %)
    out = {}
    for key, k, v in points:
        out.setdefault(key, []).append((k, v))
    cl = []
    for key, pts in out.items():
        pts.sort()
        cur = [pts[0]]
        for p in pts[1:]:
            if p[0] > cur[-1][0] * 1.03:
                cl.append((key, cur)); cur = [p]
            else:
                cur.append(p)
        cl.append((key, cur))
    return cl
def pooled(cl):
    ss = dof = 0.0
    for _, pts in cl:
        if len(pts) < 2: continue
        m = sum(v for _, v in pts) / len(pts)
        ss += sum((v - m) ** 2 for _, v in pts); dof += len(pts) - 1
    return math.sqrt(ss / dof), int(dof)
g = rows("slick_contrast_gade1998_digitized.csv")
gpts = [((r["panel"], r["instrument"].split()[-1] if "SAR" in r["instrument"] else "scat"), float(r["k_br_rad_m"]), float(r["contrast_dB"])) for r in g]
e = rows("slick_contrast_ermakov2012.csv")
epts = [((r["kind"], r["date"], r["instrument"], r["incidence_deg"], r["U10_m_s"], r["look"]), 1.0, float(r["contrast_dB"]))
        for r in e if r["kind"] == "digitized" and r["incidence_deg"] and r["film"] in ("OLE",)]
cg = clusters(gpts); ce = clusters(epts)
sg = pooled(cg); se = pooled(ce); sa = pooled(cg + ce)
res = {"gade": {"sd_dB": sg[0], "dof": sg[1]}, "ermakov_digitized_OLE": {"sd_dB": se[0], "dof": se[1]},
       "pooled_all": {"sd_dB": sa[0], "dof": sa[1]},
       "clusters": [[list(k), [list(p) for p in pts]] for k, pts in cg + ce if len(pts) > 1]}
print(json.dumps({k: v for k, v in res.items() if k != "clusters"}, indent=1))
for k, pts in cg + ce:
    if len(pts) > 1:
        vals = [v for _, v in pts]
        print(k, len(pts), "k~%.0f" % pts[0][0], "mean %.2f sd %.2f" % (sum(vals)/len(vals), math.sqrt(sum((v-sum(vals)/len(vals))**2 for v in vals)/(len(vals)-1))))
json.dump(res, open(sys.argv[1], "w"), indent=1)
