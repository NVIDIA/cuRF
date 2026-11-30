# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel-method study hulls as ingestion inputs, and the 5415 OBJ builder.

Inputs carry mesh, units, axes and waterline:

  - Wigley: the analytic parabolic hull meshed with a wall-sided extension to z = +0.5 T (I-2), and the
    beam-scaled family s B;
  - KCS and KVLCC2: the benchmark OBJs (body frame, meters, lid on z = 0);
  - DTMB 5415: the G2000 surface grid (model scale), mirrored, closed by a deck lid along the sheer line;
  - I-4 variants: a leaky KCS (0.5 % of the triangles removed in patches), a doubled-shell KCS and a
    two-Wigley catamaran;
  - the review hull, the feeder (OBJ in meters, body frame, rest waterline z = 0: the study
    convention, stated).
"""

from __future__ import annotations

import csv
import math

import benchmark_common as bc
import numpy as np
import panel_geometry as pg
import w0_common as wc

I3_PUBLISHED = {
    "kcs": {"V": 52030.0, "L_wl": 232.5, "B_wl": 32.2, "T": 10.8, "A_WP": 6147.5, "S": (9424.0, 9530.0)},
    "kvlcc2": {"V": 312622.0, "L_wl": 325.5, "B_wl": 58.0, "T": 20.8, "A_WP": 16724.0, "S": (27194.0,)},
    "dtmb5415": {"V": 0.554, "L_wl": 5.726, "B_wl": 0.768, "T": 0.248, "A_WP": 3.4061, "S": (4.861,)},
}
L_PP = {"kcs": 230.0, "kvlcc2": 320.0, "dtmb5415": 5.72, "wigley": 100.0}
DTMB_T = 0.248
DTMB_LAMBDA = 24.824


def wigley_input(s: float = 1.0, name: str | None = None) -> pg.HullInput:
    tri = pg.wigley_mesh(B=10.0 * s)
    return pg.HullInput(name or f"wigley_s{s:g}", tri, 1.0, np.eye(3), rest_waterline_m=0.0, L_ref=100.0,
                        note="analytic parabolic Wigley, wall-sided above z = 0 to +0.5 T, deck lid")


def obj_input(name: str) -> pg.HullInput:
    tri = wc.load_obj_triangles(bc.mesh_path(name))
    return pg.HullInput(name, tri, 1.0, np.eye(3), rest_waterline_m=0.0, L_ref=L_PP[name],
                        note=f"benchmark OBJ {bc.mesh_path(name).name} "
                             "(body frame, m, lid on z = 0)")


def dtmb_grid():
    with open(bc.BENCH_DIR / "dtmb5415" / "dtmb5415_surface_grid.csv") as handle:
        rows = [(int(r["i_girth_column"]), int(r["j_row"]), float(r["x_from_FP_aft_m"]), float(r["y_port_m"]),
                 float(r["z_from_baseline_m"])) for r in csv.DictReader(handle)]
    ni = max(r[0] for r in rows) + 1
    nj = max(r[1] for r in rows) + 1
    X = np.zeros((nj, ni)); Y = np.zeros((nj, ni)); Z = np.zeros((nj, ni))
    for i, j, x, y, z in rows:
        X[j, i], Y[j, i], Z[j, i] = x, y, z
    return X, Y, Z


def dtmb_mesh():
    """Section 3: the G2000 grid (rows j from the sheer line down to the keel centerline, columns i from the
    stem to the transom centerline), mirrored with the y = 0 boundary shared, closed by a deck lid between
    the mirrored sheer lines. Body frame: X = L_pp/2 - x_FP, z = z_base - T (model scale, m)."""
    X, Y, Z = dtmb_grid()
    Xb = 0.5 * L_PP["dtmb5415"] - X
    Zb = Z - DTMB_T
    # rows run top (sheer, j = 0) to bottom; grid_mesh closes its last row, so flip
    tri = pg.grid_mesh(Xb[::-1], np.maximum(Y[::-1], 0.0), Zb[::-1], close_top=True)
    return tri


def dtmb_input() -> pg.HullInput:
    return pg.HullInput("dtmb5415", dtmb_mesh(), 1.0, np.eye(3), rest_waterline_m=0.0, L_ref=L_PP["dtmb5415"],
                        note="G2000 5415_static.net grid (INSEAN model 2340), mirrored, deck lid; model scale")


def leaky(tri: np.ndarray, fraction=0.005, patch=12, seed=7) -> np.ndarray:
    """Remove `fraction` of the triangles below the waterline in patches of about `patch` triangles."""
    rng = np.random.default_rng(seed)
    cen = tri.mean(axis=1)
    below = np.nonzero(cen[:, 2] < -1e-6)[0]
    target = int(fraction * tri.shape[0])
    removed = np.zeros(tri.shape[0], bool)
    while removed.sum() < target:
        c = cen[rng.choice(below)]
        d = np.linalg.norm(cen - c, axis=1)
        idx = np.argsort(d)[:patch]
        removed[idx] = True
    return tri[~removed]


def doubled(tri: np.ndarray) -> np.ndarray:
    """A second, inner shell: the mesh scaled by 0.99 in x and 0.98 in y and z about its centroid."""
    c = tri.reshape(-1, 3).mean(axis=0)
    inner = (tri - c) * np.array([0.99, 0.98, 0.98]) + c
    return np.concatenate([tri, inner])


def catamaran() -> pg.HullInput:
    t = pg.wigley_mesh()
    off = np.array([0.0, 15.0, 0.0])
    return pg.HullInput("catamaran", np.concatenate([t + off, t - off]), 1.0, np.eye(3), rest_waterline_m=0.0,
                        L_ref=100.0, note="two parabolic Wigleys 30 m apart (centerlines y = +-15 m)")


def review_input(name: str) -> pg.HullInput:
    tri = wc.load_obj_triangles(wc.OBJ_PATHS[name])
    return pg.HullInput(name, tri, 1.0, np.eye(3), rest_waterline_m=0.0,
                        note="review OBJ in meters, body frame, rest waterline z = 0 "
                             "(study convention, stated)")


def i3_check(name: str, q: dict) -> dict:
    """I-3: the panel body against the published values (V, L, B, T, A_WP 1 %; S 3 % of either value)."""
    pub = I3_PUBLISHED[name]
    out = {}
    for key, bound in (("V", 0.01), ("L_wl", 0.01), ("B_wl", 0.01), ("T", 0.01), ("A_WP", 0.01)):
        rel = (q[key] - pub[key]) / pub[key]
        out[key] = {"panel": q[key], "published": pub[key], "rel": rel, "bound": bound, "pass": abs(rel) <= bound}
    rels = [(q["S"] - s) / s for s in pub["S"]]
    best = min(rels, key=abs)
    out["S"] = {"panel": q["S"], "published": pub["S"], "rel": best, "bound": 0.03, "pass": abs(best) <= 0.03}
    return out


def i1_check(q: dict, ref: dict, tiers=None) -> dict:
    tiers = tiers or {"V": 0.0025, "A_WP": 0.005, "S": 0.005, "L_wl": 0.002, "B_wl": 0.002, "T": 0.002}
    out = {}
    for k, b in tiers.items():
        rel = (q[k] - ref[k]) / ref[k]
        out[k] = {"panel": q[k], "reference": ref[k], "rel": rel, "bound": b, "pass": abs(rel) <= b}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out
