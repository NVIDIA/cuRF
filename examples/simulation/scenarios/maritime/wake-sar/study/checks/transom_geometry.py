# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Transom evidence (independent check): transom geometry of the review hull from its OBJ mesh.
# Half-breadth envelope Y(x; z) of every triangle below z = 0 on horizontal slices; the wet extent
# per slice and the half-breadth at its aft and fore ends (the steps). Reports T_T, B_T, A_T, Fn_T,
# and the rest-waterline length and beam from the slice nearest z = 0.
# Evidence only: not a pass/fail check. The review hull is the feeder. Below the waterline it
# ends aft on a vertical sternpost and forward on a stem bar, each 0.3 m wide; its transom lies
# above the waterline. The slices end in half-breadths of 0.16 m at both ends, under the step
# threshold, so this check reports no transom and no step area (A_T = 0), as the study's transom
# rule (kelvin_a8.validity_of: the section just forward of the aftmost waterline point, a
# transom when A_T / A_M >= 0.05) and the wake model do. The transom figures quoted in the wake
# documentation for a trawler, a destroyer and a container ship came from earlier runs of this
# check on meshes that are not distributed.
#
#     python checks/transom_geometry.py OUT.json
import json
import sys
from pathlib import Path as _Path

import numpy as np

_ROOT = _Path(__file__).resolve().parents[7]
G = 9.80665
_FEEDER = _ROOT / "examples" / "simulation" / "assets" / "feeder" / "feeder.obj"
HULLS = {"fdr": (str(_FEEDER), (7.0, 9.0))}

def load(path):
    vs, fs = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                vs.append(line[2:])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line[2:].split()]
                for i in range(1, len(idx) - 1):
                    fs.append((idx[0], idx[i], idx[i + 1]))
    v = np.array([list(map(float, s.split()[:3])) for s in vs])
    f = np.array(fs, dtype=np.int64) - 1
    return v, f

def slice_segments(tri, z0):
    # tri: (n,3,3); intersections of each triangle with plane z = z0 -> segments (n,2,2) in (x,y)
    z = tri[:, :, 2] - z0
    s = np.sign(z)
    keep = (s.min(axis=1) < 0) & (s.max(axis=1) > 0)
    t, z = tri[keep], z[keep]
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        cross = (z[:, a] * z[:, b]) < 0
        w = np.where(cross, z[:, a] / np.where(cross, z[:, a] - z[:, b], 1.0), np.nan)
        p = t[:, a, :2] + w[:, None] * (t[:, b, :2] - t[:, a, :2])
        pts.append(p)
    pts = np.stack(pts, axis=1)  # (n,3,2), two valid
    valid = ~np.isnan(pts[:, :, 0])
    order = np.argsort(~valid, axis=1, kind="stable")[:, :2]
    seg = np.take_along_axis(pts, order[:, :, None], axis=1)
    return seg

def envelope(seg, x_edges):
    # half-breadth (ymax - ymin)/2 at bin centers sampled by each segment
    nb = len(x_edges) - 1
    ymax = np.full(nb, -np.inf); ymin = np.full(nb, np.inf)
    x1, y1, x2, y2 = seg[:, 0, 0], seg[:, 0, 1], seg[:, 1, 0], seg[:, 1, 1]
    lo = np.minimum(x1, x2); hi = np.maximum(x1, x2)
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    i0 = np.searchsorted(xc, lo, "left"); i1 = np.searchsorted(xc, hi, "right")
    cnt = np.maximum(i1 - i0, 0)
    rep = np.repeat(np.arange(len(seg)), cnt)
    idx = np.concatenate([np.arange(a, b) for a, b in zip(i0[cnt > 0], i1[cnt > 0])]) if cnt.sum() else np.array([], int)
    dx = x2[rep] - x1[rep]
    w = np.where(np.abs(dx) > 0, (xc[idx] - x1[rep]) / np.where(np.abs(dx) > 0, dx, 1.0), 0.5)
    y = y1[rep] + w * (y2[rep] - y1[rep])
    np.maximum.at(ymax, idx, y); np.minimum.at(ymin, idx, y)
    # segments shorter than a bin still mark their own bin (both endpoints)
    for xs, ys in ((x1, y1), (x2, y2)):
        j = np.clip(np.searchsorted(x_edges, xs, "right") - 1, 0, nb - 1)
        np.maximum.at(ymax, j, ys); np.minimum.at(ymin, j, ys)
    Y = np.where(np.isfinite(ymax), 0.5 * (ymax - ymin), 0.0)
    return np.maximum(Y, 0.0)

def main():
    out = {}
    for name, (path, speeds) in HULLS.items():
        v, f = load(path)
        tri = v[f]
        tri = tri[tri[:, :, 2].min(axis=1) < 0.0]
        x_lo, x_hi = tri[:, :, 0].min(), tri[:, :, 0].max()
        T = -tri[:, :, 2].min()
        nb = 4096
        x_edges = np.linspace(x_lo, x_hi, nb + 1); dx = x_edges[1] - x_edges[0]
        zs = -T * (np.arange(64) + 0.5) / 64
        rows = []
        for z0 in zs:
            seg = slice_segments(tri, z0)
            if len(seg) == 0:
                rows.append(None); continue
            Y = envelope(seg, x_edges)
            wet = np.nonzero(Y > 1e-6)[0]
            if len(wet) == 0:
                rows.append(None); continue
            a, b = wet[0], wet[-1]
            # end values: median of the first/last 3 wet bins (the limit from inside)
            ya = float(np.median(Y[a:a + 3])); yb = float(np.median(Y[b - 2:b + 1]))
            rows.append({"z": float(z0), "x_aft": float(x_edges[a]), "x_fore": float(x_edges[b + 1]),
                         "Y_aft": ya, "Y_fore": yb, "Y_max": float(Y.max())})
        Bmax = max(r["Y_max"] for r in rows if r) * 2
        thr = 0.05 * Bmax / 2
        aft = [r for r in rows if r and r["Y_aft"] > thr]
        fore = [r for r in rows if r and r["Y_fore"] > thr]
        dz = T / 64
        TT = max((-r["z"] + dz / 2 for r in aft), default=0.0)
        AT = 2 * sum(r["Y_aft"] for r in aft) * dz
        AF = 2 * sum(r["Y_fore"] for r in fore) * dz
        BT = 2 * max((r["Y_aft"] for r in aft), default=0.0)
        AM = max(2 * r["Y_max"] for r in rows if r) * T  # crude: max half-breadth times draft
        top = next(r for r in rows if r)          # the slice nearest the rest waterline
        rec = {"x_range": [float(x_lo), float(x_hi)], "T": float(T), "B_max": Bmax, "T_transom": TT,
               "L_wl_top_slice": top["x_fore"] - top["x_aft"], "B_wl_top_slice": 2 * top["Y_max"],
               "A_step_over_B_max_T": AT / AM,
               "B_transom": BT, "A_transom_m2": AT, "A_fore_step_m2": AF,
               "x_transom_range": [min((r["x_aft"] for r in aft), default=None), max((r["x_aft"] for r in aft), default=None)],
               "Fn_T": {str(u): (u / np.sqrt(G * TT) if TT > 0 else None) for u in speeds},
               "rows": [r for r in rows if r]}
        out[name] = rec
        print(f"{name}: x [{x_lo:.2f},{x_hi:.2f}] T {T:.2f} Bmax {Bmax:.2f} | transom T_T {TT:.2f} B_T {BT:.2f} "
              f"A_T {AT:.1f} m2 x_T {rec['x_transom_range']} | fore-step area {AF:.1f} m2 | Fn_T "
              + ", ".join(f"{u}: {val:.2f}" for u, val in rec["Fn_T"].items() if val))
        xt = rec["x_transom_range"]
        spread = (xt[1] - xt[0]) / (x_hi - x_lo) if aft else 0.0
        print(f"   waterline (slice z {top['z']:.3f}): L {rec['L_wl_top_slice']:.2f} "
              f"B {rec['B_wl_top_slice']:.2f} | aft step area / (B_max T) {AT / AM:.3f}, "
              f"steps spread over {100 * spread:.1f} % of the length")
        for r in rec["rows"][::8]:
            print(f"   z {r['z']:7.2f}  x_aft {r['x_aft']:8.2f}  Y_aft {r['Y_aft']:6.2f}  x_fore {r['x_fore']:8.2f}  Y_fore {r['Y_fore']:6.2f}  Ymax {r['Y_max']:6.2f}")
    json.dump(out, open(sys.argv[1], "w"), indent=1)

main()
