# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the Kelvin benchmark (numpy FP64, no GPU).

  - the benchmark data (KCS cuts, hull wave profile, measured C_W) and hull particulars;
  - the closed below-waterline meshes from the published offsets and their self-checks S1-S4;
  - source subsets of the exact-jump source (regions), the speed change of the closure length, and the
    displacement-thickness layer (D5);
  - the far-field split at the cusp angle theta_c (transverse |theta| <= theta_c, divergent beyond);
  - the cut evaluator: the steady kernel of kelvin_spectral.evaluate (the study's spectral evaluator) for
    several source sets at once, with the alpha (= theta) integral split at +-theta_c and the sheet depth
    integrals tabulated once per worker (identical numerics, checked against kelvin_spectral.evaluate);
  - the cut metrics.

Frames: body X bow positive, midship 0, z up from the rest waterline; the data's x/L_pp is aft positive,
X = -x. Lengths in meters at full scale.
"""

from __future__ import annotations

import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import kelvin_spectral as ksp
import numpy as np
import w0_common as wc

G = wc.G
BENCH_DIR = wc.REFERENCE_DIR / "benchmarks"
OUTPUT_ROOT = wc.STUDY_DIR.parent / "data" / "output" / "w5-kelvin-benchmark"
WAVE_GLOBAL = OUTPUT_ROOT / "raw" / "kcs_g2000_wave_global" / "wave_global.dat"
THETA_C = math.atan(1.0 / math.sqrt(2.0))          # 35.264 deg: the cusp's wave angle
N_ROWS = int(os.environ.get("W5B_ROWS", "256"))      # mesh rows (N_r)

HULLS = {
    "kcs": {"L_pp": 230.0, "T": 10.8, "D": 16.0, "volume": 52030.0, "volume_offsets": 51959.1,
            "L_wl": 232.5, "B": 32.2, "lcb_pct": -1.48, "S_pub": {"Tokyo 2015": 9424.0, "SIMMAN 2008": 9530.0},
            "Fn": (0.108, 0.152, 0.195, 0.227, 0.260, 0.282), "Re": 1.4e7,
            "bulb_x_ap": 0.5 * (212.75 + 218.5), "bulb_neck_z_base": 9.8},
    "kvlcc2": {"L_pp": 320.0, "T": 20.8, "D": 26.0, "volume": 312622.0, "volume_offsets": 312372.5,
               "L_wl": 325.5, "B": 58.0, "lcb_pct": 3.48, "S_pub": {"SIMMAN 2008": 27194.0},
               "Fn": (0.10, 0.12, 0.142, 0.16, 0.18), "Re": None},
}
PRIMARY_CUTS = (0.0741, 0.1509, 0.4224)
REPORT_CUT = 0.2520
W_H = (-0.60, 0.50)          # x/L_pp, aft positive, closed
W_W = (0.50, 2.50)           # (0.5, 2.5]


def mesh_path(name: str) -> Path:
    return OUTPUT_ROOT / "meshes" / f"{name}_nr{N_ROWS}.obj"


for _name in HULLS:                                  # the study's hull table (w0_common.OBJ_PATHS)
    wc.OBJ_PATHS[_name] = mesh_path(_name)


def speed(name: str, fn: float) -> float:
    return fn * math.sqrt(G * HULLS[name]["L_pp"])


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------

def read_stations(name: str):
    """[(x_from_AP, z_unique, y_max_at_z)] sorted by x: the largest y where z repeats."""
    st = {}
    with open(BENCH_DIR / name / f"{name}_offsets_stations.csv") as handle:
        for r in csv.DictReader(handle):
            st.setdefault(float(r["x_from_ap_m"]), []).append((float(r["z_from_base_m"]), float(r["half_breadth_m"])))
    out = []
    for x in sorted(st):
        a = np.array(st[x])
        zu = np.unique(a[:, 0])
        yu = np.array([a[a[:, 0] == v, 1].max() for v in zu])
        out.append((x, zu, yu))
    return out


def read_profile(name: str) -> np.ndarray:
    with open(BENCH_DIR / name / f"{name}_centerline_profile.csv") as handle:
        return np.array([(float(r["x_from_ap_m"]), float(r["z_from_base_m"])) for r in csv.DictReader(handle)])


def read_cuts():
    """x/L (aft positive) and the measured zeta/L per cut y/L (the 36 KRISO cuts, Fn 0.26)."""
    with open(BENCH_DIR / "kcs" / "kcs_wave_cuts_fr026.csv") as handle:
        rows = list(csv.reader(handle))
    head, data = rows[0], np.array(rows[1:], dtype=float)
    cuts = {float(h.rsplit("_", 1)[1]): data[:, i] for i, h in enumerate(head) if h.startswith("zeta")}
    return data[:, 0], cuts


def read_hull_profile():
    """x/L (aft positive), h/L, and y/L from wave_global.dat zone 7 (the published waterline half-breadth)."""
    with open(BENCH_DIR / "kcs" / "kcs_hull_wave_profile_fr026.csv") as handle:
        d = np.array([[float(v) for v in r] for r in list(csv.reader(handle))[1:]])
    x, h = d[:, 0], d[:, 3]
    y, source = None, "wave_global.dat zone 7"
    if WAVE_GLOBAL.exists():
        lines = WAVE_GLOBAL.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith("ZONE T=\"ZONE 001\"") and "I=23" in lines[i + 1]:
                vals = []
                for ln in lines[i + 3:]:
                    if ln.startswith("ZONE"):
                        break
                    vals += [float(v) for v in ln.split()]
                zx, zy = np.array(vals[:23]), np.array(vals[23:46])
                y = np.array([abs(zy[np.argmin(np.abs(zx - xv))]) for xv in x])
                break
    if y is None:
        source = "not available (wave_global.dat missing); mesh waterline half-breadth"
    return x, h, y, source


def read_cw_measured():
    rows = []
    with open(BENCH_DIR / "kcs" / "kcs_cw_measured.csv") as handle:
        for r in csv.DictReader(handle):
            rows.append({"source": r["source"], "Fn": float(r["Fn_Lpp"]), "S_over_L2": float(r["S_over_Lpp2"]),
                         "CT": 1e-3 * float(r["CT_e3"]), "CF": 1e-3 * float(r["CF_e3"]),
                         "CR": 1e-3 * float(r["CR_e3_upper_bound_k0"]), "CW": 1e-3 * float(r["CW_e3"]),
                         "CW_band": sorted((1e-3 * float(r["CW_e3_k_minus_2sigma"]), 1e-3 * float(r["CW_e3_k_plus_2sigma"]))),
                         "rW": 1e-3 * float(r["RW_over_half_rho_U2_Lpp2_e3"]), "fixed": r["source"].startswith("G2000")})
    with open(BENCH_DIR / "kcs" / "kcs_resistance.csv") as handle:
        extra = {(r["source"][:5], float(r["Fn_Lpp"])): r for r in csv.DictReader(handle)}
    for row in rows:
        r = extra.get((row["source"][:5], row["Fn"]))
        if r is not None:
            row["sinkage_cm_model"] = r["sinkage_mean_cm_model"] or None
            row["trim_deg_bow_up"] = r["trim_deg_bow_up"] or None
            row["Re"] = float(r["Re_Lpp"])
    return rows


# --------------------------------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------------------------------

def polygon_crossings(poly: np.ndarray, zb: float):
    """x of the closed profile polygon's crossings of height zb (half-open rule, even-odd), and whether the
    crossed edge is vertical (both ends within 1 mm in x)."""
    P, Q = poly, np.roll(poly, -1, axis=0)
    z1, z2 = P[:, 1], Q[:, 1]
    hit = ((z1 <= zb) & (zb < z2)) | ((z2 <= zb) & (zb < z1))
    t = (zb - z1[hit]) / (z2[hit] - z1[hit])
    x = P[hit, 0] + t * (Q[hit, 0] - P[hit, 0])
    vert = np.abs(Q[hit, 0] - P[hit, 0]) < 1e-3
    order = np.argsort(x, kind="stable")
    return x[order], vert[order]


def build_mesh(name: str, n_rows: int = N_ROWS):
    """Returns (vertices (n, 3), faces (m, 3) 0-based, info). Body frame X = x_AP - L_pp/2,
    z = z_base - T. For an immersed transom, a crossing on a vertical profile edge
    that coincides (1 mm) with a station whose half-breadth is positive keeps the station's value, and the
    hull is closed there by a vertical face; the literal rule (Y = 0 at every crossing) would ramp the
    KVLCC2's 2 m transom down over the 2.3 m to the next station. The KCS has no such crossing below its
    waterline."""
    hp = HULLS[name]
    L, T = hp["L_pp"], hp["T"]
    stations = read_stations(name)
    poly = read_profile(name)
    sx = np.array([s[0] for s in stations])
    zbs = np.arange(n_rows + 1) * T / n_rows
    zbs[-1] = T
    cross = [polygon_crossings(poly, zb) for zb in zbs]
    # columns: stations and every crossing, deduplicated to 1 mm (a station x represents its cluster)
    cand = np.concatenate([sx] + [c[0] for c in cross])
    is_st = np.concatenate([np.ones(sx.size, bool)] + [np.zeros(c[0].size, bool) for c in cross])
    order = np.argsort(cand, kind="stable")
    cand, is_st = cand[order], is_st[order]
    clusters, cur = [], [0]
    for i in range(1, cand.size):
        if cand[i] - cand[cur[0]] <= 1e-3:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)
    colx = np.array([cand[[i for i in c if is_st[i]][0]] if any(is_st[i] for i in c) else cand[c].mean()
                     for c in clusters])

    def col_of(x):
        return int(np.argmin(np.abs(colx - x)))

    st_col = np.array([col_of(x) for x in sx])
    ncol = colx.size
    Y = np.zeros((n_rows + 1, ncol))
    seg_in = np.zeros((n_rows + 1, ncol - 1), bool)
    face = np.zeros((n_rows + 1, ncol), np.int8)       # +1 aft face (outward -X), -1 forward face
    empty_intervals = 0
    for j, zb in enumerate(zbs):
        xc, vert = cross[j]
        if xc.size % 2:
            raise RuntimeError(f"{name}: odd crossing count at z_base {zb}")
        ys = np.array([np.interp(zb, s[1], s[2]) for s in stations])
        for a in range(0, xc.size, 2):
            ia, ib = col_of(xc[a]), col_of(xc[a + 1])
            if ib <= ia:
                continue
            ax, ay = [colx[ia]], [0.0]
            inner = [(colx[c], ys[k]) for k, c in enumerate(st_col) if ia < c < ib]
            end_y = 0.0
            for side, ic, v in ((0, ia, vert[a]), (1, ib, vert[a + 1])):
                hit = np.nonzero(st_col == ic)[0]
                if v and hit.size and ys[hit[0]] > 0.0:
                    face[j, ic] = 1 if side == 0 else -1
                    if side == 0:
                        ay[0] = ys[hit[0]]
                    else:
                        end_y = ys[hit[0]]
            for x, y in inner:
                ax.append(x)
                ay.append(y)
            ax.append(colx[ib])
            ay.append(end_y)
            if not inner and ay[0] == 0.0 and end_y == 0.0:
                empty_intervals += 1
            Y[j, ia:ib + 1] = np.interp(colx[ia:ib + 1], ax, ay)
            seg_in[j, ia:ib] = True
    X = colx - 0.5 * L
    z = zbs - T
    z[-1] = 0.0
    # vertices: +Y and -Y copies, shared where Y = 0
    nv = (n_rows + 1) * ncol
    vid_p = np.arange(nv).reshape(n_rows + 1, ncol)
    vid_m = np.where(Y > 0.0, nv + vid_p, vid_p)
    XX, ZZ = np.meshgrid(X, z)
    verts = np.concatenate([np.stack([XX.ravel(), Y.ravel(), ZZ.ravel()], 1),
                            np.stack([XX.ravel(), -Y.ravel(), ZZ.ravel()], 1)])
    faces = []
    j, k = np.nonzero(seg_in[:-1] | seg_in[1:])
    zero = Y == 0.0
    for tri_p, tri_m in ((((0, 0), (1, 1), (0, 1)), ((0, 0), (0, 1), (1, 1))),
                         (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (1, 0)))):
        # cell corners (dj, dk); +Y sheet uses tri_p (outward +y), -Y the mirrored order
        allzero = np.ones(j.size, bool)
        for dj, dk in tri_p:
            allzero &= zero[j + dj, k + dk]
        keep = ~allzero
        faces.append(np.stack([vid_p[j[keep] + dj, k[keep] + dk] for dj, dk in tri_p], 1))
        faces.append(np.stack([vid_m[j[keep] + dj, k[keep] + dk] for dj, dk in tri_m], 1))
    # lids: bottom (row 0, outward -z) and top (row n_rows, outward +z)
    for row, up in ((0, False), (n_rows, True)):
        kk = np.nonzero((Y[row, :-1] > 0) | (Y[row, 1:] > 0))[0]
        mk, mk1, pk, pk1 = vid_m[row, kk], vid_m[row, kk + 1], vid_p[row, kk], vid_p[row, kk + 1]
        t1 = np.stack([mk, mk1, pk1], 1) if up else np.stack([mk, pk1, mk1], 1)
        t2 = np.stack([mk, pk1, pk], 1) if up else np.stack([mk, pk, pk1], 1)
        faces.append(t1[Y[row, kk + 1] > 0])
        faces.append(t2[Y[row, kk] > 0])
    # vertical faces at transom-type crossings (rows j..j+1 at column c)
    jf, cf = np.nonzero((face[:-1] != 0) | (face[1:] != 0))
    for jj, cc in zip(jf, cf):
        sgn = face[jj, cc] if face[jj, cc] != 0 else face[jj + 1, cc]
        mj, pj, mj1, pj1 = vid_m[jj, cc], vid_p[jj, cc], vid_m[jj + 1, cc], vid_p[jj + 1, cc]
        tris = [(mj, pj1, pj), (mj, mj1, pj1)] if sgn > 0 else [(mj, pj, pj1), (mj, pj1, mj1)]
        for t in tris:
            if len(set(t)) == 3:
                faces.append(np.array([t]))
    F = np.concatenate([f for f in faces if f.size])
    used, inv = np.unique(F, return_inverse=True)
    V = verts[used]
    F = inv.reshape(F.shape)
    info = {"rows": n_rows, "row_step_m": T / n_rows, "columns": int(ncol), "vertices": int(V.shape[0]),
            "triangles": int(F.shape[0]), "face_rows": int(np.count_nonzero(face)),
            "intervals_without_station": int(empty_intervals)}
    return V, F, info


def write_obj(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        handle.write("# Kelvin benchmark hull, below the rest waterline, body frame (m)\n")
        np.savetxt(handle, V, fmt="v %.6f %.6f %.6f")
        np.savetxt(handle, F + 1, fmt="f %d %d %d")


def mesh_checks(V: np.ndarray, F: np.ndarray, L: float):
    """S1 (closure, orientation, areas, positive volume) and the divergence-theorem volume and centroid."""
    tri = V[F]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    directed_unique = np.unique(e, axis=0).shape[0] == e.shape[0]
    und = np.sort(e, axis=1)
    _, counts = np.unique(und, axis=0, return_counts=True)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    v6 = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
    vol = v6.sum() / 6.0
    cen = ((v6[:, None] * tri.sum(1)).sum(0) / 4.0) / v6.sum()
    s1 = {"edges_used_twice": bool(np.all(counts == 2)), "edge_use_counts": np.unique(counts).tolist(),
          "directed_edges_once": bool(directed_unique), "min_area_over_L2": float(area.min() / L**2),
          "area_bound_over_L2": 1e-10, "signed_volume_m3": float(vol)}
    s1["pass"] = bool(s1["edges_used_twice"] and directed_unique and area.min() >= 1e-10 * L**2 and vol > 0)
    return s1, float(vol), cen


# --------------------------------------------------------------------------------------------
# Source variants and subsets
# --------------------------------------------------------------------------------------------

def at_speed(src: wc.Sources, U: float) -> wc.Sources:
    """The same exact-jump source at speed U: only the closure length (pi/2) U^2/g of the aft-facing sheets changes
    (exact form: the grid holds the continuous part only and does not depend on U)."""
    ell = 0.5 * math.pi * U * U / G
    sheets = [dict(s, ell=(ell if s["ell"] > 0 else 0.0)) for s in src.sheets]
    return replace(src, ell=ell, sheets=sheets)


def subset(src: wc.Sources, region) -> wc.Sources:
    """The panel sources and sheets (with their closures) whose X and z fall in region(X, z); a sheet belongs
    to the region of its row band's midpoint."""
    Xg, Zg = np.meshgrid(src.x, src.z, indexing="ij")
    m = np.where(region(Xg, Zg), src.m, 0.0)
    sheets = [s for s in src.sheets if region(np.array(s["x"]), np.array(0.5 * (s["zn"][0] + s["zn"][-1])))]
    return trimmed(replace(src, m=m, sheets=sheets, ex=np.zeros(0), ez=np.zeros(0), em=np.zeros(0)))


def trimmed(src: wc.Sources) -> wc.Sources:
    """The grid cut to the bounding box of its nonzero strengths (the same sources; cheaper rays)."""
    ix = np.nonzero(np.any(src.m != 0.0, axis=1))[0]
    iz = np.nonzero(np.any(src.m != 0.0, axis=0))[0]
    if ix.size == 0:
        return replace(src, x=src.x[:1].copy(), z=src.z[:1].copy(), m=np.zeros((1, 1)))
    sx, sz = slice(ix[0], ix[-1] + 1), slice(iz[0], iz[-1] + 1)
    return replace(src, x=src.x[sx].copy(), z=src.z[sz].copy(), m=src.m[sx, sz].copy())


def scaled(src: wc.Sources, factor: float) -> wc.Sources:
    return replace(src, m=factor * src.m, sheets=[dict(s, dyn=factor * np.asarray(s["dyn"])) for s in src.sheets])


def regions(name: str):
    """D1-D3 boxes in the body frame."""
    hp = HULLS[name]
    if "bulb_x_ap" in hp:                 # KCS: fixed bulb box (D2)
        xb = hp["bulb_x_ap"] - 0.5 * hp["L_pp"]
        zn = hp["bulb_neck_z_base"] - hp["T"]
    else:                                 # KVLCC2: the same rule read from the offsets
        box = necked_box(name)
        xb, zn = box["X_body"], box["z_body"]
    out = {"fore": lambda X, Z: X >= 0.0,
           "bulb": lambda X, Z: (X >= xb) & (Z <= zn)}
    if name == "kcs":
        out["counter"] = lambda X, Z: (X <= -111.5) & (Z >= -1.0)
    return out


def necked_box(name: str):
    """Bulb box from the offsets (V1 rule): X at the midpoint between the last unnecked and the
    first necked station; z at the deepest neck. A station is necked when its widest point below the
    waterline exceeds by more than 1 % the smallest half-breadth between that point and the waterline; its
    neck is the height of that smallest half-breadth, counted where it is positive (stations behind the
    stem). On the KCS this reproduces the fixed box (215.625 m from the AP, neck 9.784 m above the base)."""
    hp = HULLS[name]
    T = hp["T"]
    rows = []
    for x, z, y in read_stations(name):
        if x < 0.75 * hp["L_pp"]:
            continue
        sel = z <= T + 1e-9
        zz, yy = z[sel], y[sel]
        zz, yy = np.append(zz, T), np.append(yy, np.interp(T, z, y))
        jb = int(np.argmax(yy))
        above = np.arange(jb, yy.size)
        jn = above[np.argmin(yy[above])]
        necked = yy[jb] - yy[jn] > 0.01 * yy[jb]
        rows.append((x, necked, float(zz[jn]), float(yy[jn])))
    first = next(i for i, r in enumerate(rows) if r[1])
    x_mid = 0.5 * (rows[first - 1][0] + rows[first][0])
    necks = [r[2] for r in rows if r[1] and r[3] > 0.0]
    return {"last_unnecked_x_ap": rows[first - 1][0], "first_necked_x_ap": rows[first][0], "x_ap": x_mid,
            "X_body": x_mid - 0.5 * hp["L_pp"], "deepest_neck_z_base": min(necks), "z_body": min(necks) - T}


def delta_star(s: np.ndarray, re_l: float, L: float) -> np.ndarray:
    """D5: delta*(s) = H theta(s), theta = s C_F,ITTC(Re_s) / 2, Re_s = Re s / L_pp, H = 1.3. Re_s is floored
    at 1e4 (the ITTC line is singular at Re_s = 100; delta* < 3 mm there)."""
    s = np.maximum(np.asarray(s, float), 0.0)
    re_s = np.maximum(re_l * s / L, 1e4)
    return 1.3 * 0.5 * s * 0.075 / (np.log10(re_s) - 2.0) ** 2


def layer_source(hull: wc.Hull, base: wc.Sources, re_l: float, L_pp: float, U: float) -> wc.Sources:
    """D5 displacement-thickness layer as an exact-jump source on base's grid: on each source row, delta*(s) where
    Y > 0, s from the row's forward end; the layer's aft ends are aft-facing jumps (closure), its forward
    ends behind the row's forward end forward-facing jumps (point sheets)."""
    dx, dz = base.dx, base.dz
    edges = base.x[0] - 0.5 * dx + dx * np.arange(base.x.size + 1)
    m = np.zeros_like(base.m)
    jumps = []
    for j, z in enumerate(base.z):
        xb = wc.slice_breaks(hull, z)
        if xb.size < 2:
            jumps.append([])
            continue
        d = 1e-6 * hull.L
        ym = hull.half_breadth(xb - d, np.full_like(xb, z))
        yp = hull.half_breadth(xb + d, np.full_like(xb, z))
        mid = 0.5 * (xb[1:] + xb[:-1])
        wet = hull.half_breadth(mid, np.full_like(mid, z)) > 0
        # wetted intervals [a, f] between breaks
        ivs = []
        for i in np.nonzero(wet)[0]:
            if ivs and abs(ivs[-1][1] - xb[i]) < 1e-9:
                ivs[-1][1] = xb[i + 1]
            else:
                ivs.append([xb[i], xb[i + 1]])
        if not ivs:
            jumps.append([])
            continue
        x_f = max(iv[1] for iv in ivs)
        row = []
        for a, f in ivs:
            row.append((a, float(delta_star(x_f - a, re_l, L_pp))))           # aft end: dY > 0
            if f < x_f - 1e-9:
                row.append((f, -float(delta_star(x_f - f, re_l, L_pp))))     # forward end: dY < 0
        lay = np.zeros(edges.size)
        for a, f in ivs:
            inside = (edges >= a) & (edges <= f)
            lay[inside] = delta_star(x_f - edges[inside], re_l, L_pp)
        lc = lay - sum(dy * (edges >= xm) for xm, dy in row)
        m[:, j] = dz * (lc[1:] - lc[:-1]) / (2.0 * math.pi)
        jumps.append(row)
    ell = 0.5 * math.pi * U * U / G
    sheets = wc._group_sheets(jumps, base.z, dz, hull.L, ell, True)
    return wc.Sources(base.x.copy(), base.z.copy(), m, dx, dz, np.zeros(0), np.zeros(0), np.zeros(0), jumps, ell,
                      sheets)


# --------------------------------------------------------------------------------------------
# Far field and resistance with the cusp split
# --------------------------------------------------------------------------------------------

def split_theta_grid(tmax: float, n1: int = 200, n2: int = 800, order: int = 16):
    """Gauss-Legendre nodes on (0, theta_c) (uniform panels) and (theta_c, tmax) (graded toward tmax)."""
    x, w = np.polynomial.legendre.leggauss(order)
    e1 = np.linspace(0.0, THETA_C, n1 + 1)
    s = np.linspace(0.0, 1.0, n2 + 1)
    e2 = THETA_C + (tmax - THETA_C) * (1.0 - (1.0 - s) ** 2)
    edges = np.concatenate([e1, e2[1:]])
    a, b = edges[:-1, None], edges[1:, None]
    return (0.5 * (b - a) * (x + 1) + a).ravel(), (0.5 * (b - a) * w).ravel()


def kochin_theta(src, U: float, theta: np.ndarray) -> np.ndarray:
    k0 = G / U**2
    K = k0 / np.cos(theta) ** 2
    return wc.kochin_panels(src, K, K * np.cos(theta), U)


def resistance_parts(H: dict, U: float, theta: np.ndarray, weight: np.ndarray):
    """R of each Kochin function, R_ab interferences, and transverse shares: R = (pi rho U^2/2) int |A|^2
    cos^3, A = -(4 k0/U) sec^3 H, over both halves of theta (wc.resistance_theta's convention)."""
    k0 = G / U**2
    c = math.pi * wc.RHO * U**2 / 2 * 2.0 * (4 * k0 / U) ** 2 * weight / np.cos(theta) ** 3
    T = theta <= THETA_C
    out = {}
    for a, Ha in H.items():
        r = np.abs(Ha) ** 2 * c
        out[a] = {"R": float(r.sum()), "transverse_share": float(r[T].sum() / r.sum()),
                  "R_transverse": float(r[T].sum())}
    return out, c, T


def interference(Ha, Hb, c, T):
    r = 2.0 * np.real(Ha * np.conj(Hb)) * c
    return float(r.sum()), float(r[T].sum())


# --------------------------------------------------------------------------------------------
# Cut evaluator: the steady kernel of kelvin_spectral (several sources, alpha split at theta_c)
# --------------------------------------------------------------------------------------------

class SheetTable:
    """The exact-jump sheets of one source, vectorized: depth integrals tabulated on a kappa grid, x-transforms per ray."""

    def __init__(self, sheets):
        self.n = len(sheets)
        self.x = np.array([s["x"] for s in sheets], float)
        self.ell = np.array([s["ell"] for s in sheets], float)
        za, zb, fa, fb, sid = [], [], [], [], []
        for i, s in enumerate(sheets):
            zn, fn = np.asarray(s["zn"], float), np.asarray(s["dyn"], float)
            ok = zn[1:] - zn[:-1] > 0
            za.append(zn[:-1][ok]); zb.append(zn[1:][ok]); fa.append(fn[:-1][ok]); fb.append(fn[1:][ok])
            sid.append(np.full(int(ok.sum()), i))
        cat = (lambda v: np.concatenate(v) if v else np.zeros(0))
        self.za, self.zb, self.fa, self.fb = cat(za), cat(zb), cat(fa), cat(fb)
        self.sid = cat(sid).astype(np.int64)

    def depth(self, kappa: np.ndarray) -> np.ndarray:
        """(n_sheets, n_kappa): int dY(z) exp(kappa z) dz, the closed form of w0_common._depth_integral."""
        out = np.zeros((self.n, kappa.size))
        step = max(1, int(4e6 // max(kappa.size, 1)))
        for s in range(0, self.za.size, step):
            za, zb = self.za[s:s + step, None], self.zb[s:s + step, None]
            fa, fb = self.fa[s:s + step, None], self.fb[s:s + step, None]
            h = zb - za
            t = kappa[None, :] * h
            ea, eb = np.exp(kappa[None, :] * za), np.exp(kappa[None, :] * zb)
            small = np.abs(t) < 1e-3
            ts = np.where(small, 1.0, t)
            i0 = np.where(small, ea * (1 + t / 2 + t * t / 6 + t**3 / 24), (eb - ea) / ts)
            i1 = np.where(small, ea * (0.5 + t / 3 + t * t / 8 + t**3 / 30), (eb * (t - 1) + ea) / (ts * ts))
            np.add.at(out, self.sid[s:s + step], h * (fa * i0 + (fb - fa) * i1))
        return out

    def xform(self, q: np.ndarray) -> np.ndarray:
        """(n_sheets, n_q): exp(-i q x) for a point jump, the raised-cosine closure transform otherwise."""
        q = np.asarray(q, float)[None, :]
        x0, ell = self.x[:, None], self.ell[:, None]
        point = np.exp(-1j * q * x0)
        a = q * ell
        near = np.abs(np.abs(a) - math.pi) < 1e-6
        an = np.where(near, 0.0, a)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = math.pi * (1 + np.exp(1j * an)) / (math.pi**2 - an * an)
        clo = np.exp(-1j * q * x0) * 0.5 * math.pi * np.where(near, 0.5j * np.sign(a), val)
        return np.where(ell > 0, clo, point)

    # performance only; off by default, so the benchmark runs are unchanged
    def ray_sum(self, Z: np.ndarray, dq: float, block: int = 64) -> np.ndarray:
        """sum over sheets of Z * xform(q) on the uniform grid q_k = k dq (k = 0..n-1, n = Z.shape[1]). The
        closure factor depends on q ell alone, so it is applied once per distinct ell to the sum over that
        ell's sheets; the phases exp(-i q_k x0) are formed as exp(-i m block dq x0) exp(-i r dq x0),
        k = m block + r. Agrees with the xform sum to ~1e-14."""
        n = Z.shape[1]
        nb = -(-n // block)
        mb = np.arange(nb) * block * dq
        rb = np.arange(block) * dq
        P = (np.exp(-1j * mb[None, :, None] * self.x[:, None, None])
             * np.exp(-1j * rb[None, None, :] * self.x[:, None, None])).reshape(self.n, nb * block)[:, :n]
        q = np.arange(n) * dq
        out = np.zeros(n, complex)
        for ell in np.unique(self.ell):
            rows = self.ell == ell
            part = np.sum(Z[rows] * P[rows], axis=0)
            if ell > 0:
                a = q * ell
                near = np.abs(np.abs(a) - math.pi) < 1e-6
                an = np.where(near, 0.0, a)
                with np.errstate(divide="ignore", invalid="ignore"):
                    val = math.pi * (1 + np.exp(1j * an)) / (math.pi**2 - an * an)
                part = part * 0.5 * math.pi * np.where(near, 0.5j * np.sign(a), val)
            out += part
        return out


SHEETS_UNIFORM = False       # True selects SheetTable.ray_sum in the ray Kochin function


def _ray_kochin(src, tab, Z, Ez, kappa, c, U):
    from scipy.signal import czt
    N = kappa.size
    dk = kappa[1] - kappa[0]
    H = np.zeros(N, complex)
    if np.any(src.m):
        M = czt(src.m.T, m=N, w=np.exp(-1j * dk * c * src.dx), a=1.0, axis=-1)
        M *= np.exp(-1j * kappa * c * src.x[0])[None, :]
        H = np.sum(M * Ez, axis=0)
    if tab.n:
        if SHEETS_UNIFORM:
            H = H + tab.ray_sum(Z, (kappa[1] - kappa[0]) * c) / (2.0 * math.pi)
        else:
            H = H + np.sum(Z * tab.xform(kappa * c), axis=0) / (2.0 * math.pi)
    return U * H


def _point_kochin(src, tab, r, c, U):
    H = np.sum((np.exp(-1j * r * c * src.x) @ src.m) * np.exp(r * src.z))
    if tab.n:
        H += np.sum(tab.depth(np.array([r]))[:, 0] * tab.xform(np.array([r * c]))[:, 0]) / (2.0 * math.pi)
    return U * H


def alpha_nodes_split(k0, kmax, r, extra_edges=(), order=12, per_osc=1.0, graded=10):
    """kelvin_spectral.alpha_nodes (steady kernel) with extra panel edges (here +-theta_c)."""
    th_m = math.acos(math.sqrt(min(1.0, k0 / kmax)))
    fine = np.linspace(0, 0.5 * math.pi, 200001)[:-1]
    K = k0 / np.cos(fine) ** 2
    rate = np.where(K < kmax, K * r * (1 + 2 * np.tan(fine)), 0.0) + kmax * r + 1.0
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(fine))])
    npan = max(32, int(math.ceil(cum[-1] * per_osc / (2 * math.pi))))
    edges = np.interp(np.linspace(0, cum[-1], npan + 1), cum, fine)
    edges[-1] = 0.5 * math.pi
    extra = []
    if 1e-6 < th_m < 0.5 * math.pi - 1e-6:
        jj = np.searchsorted(edges, th_m)
        wdt = edges[min(jj, edges.size - 1)] - edges[max(jj - 1, 0)]
        extra += [th_m] + [th_m - wdt * 0.5**k for k in range(1, graded + 1)] + [th_m + wdt * 0.5**k for k in range(1, graded + 1)]
    extra += list(extra_edges)
    edges = np.unique(np.clip(np.concatenate([edges, extra]), 0, 0.5 * math.pi))
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = edges[:-1, None], edges[1:, None]
    nodes = (0.5 * (b - a) * (x + 1) + a).ravel()
    weights = (0.5 * (b - a) * w).ravel()
    return np.concatenate([-nodes[::-1], nodes]), np.concatenate([weights[::-1], weights])


def _cut_block(args):
    alphas, weights, srcs, U, kmax, X, y, N, M, split = args
    kappa = np.linspace(0.0, kmax, N + 1)
    d = kappa[1]
    tabs = [SheetTable(getattr(s, "sheets", None) or []) for s in srcs]
    Zs = [t.depth(kappa) if t.n else None for t in tabs]
    Ezs = [np.exp(np.outer(s.z, kappa)) for s in srcs]
    acc = np.zeros((len(srcs), 2, X.size), complex)
    nc = N // 2
    kc = kappa[nc]
    h = 2 * math.pi / (M * d)
    sq = np.sqrt(G * kappa)
    kernel = {"kind": "steady"}
    for al, wa in zip(alphas, weights):
        c, s = math.cos(al), math.sin(al)
        php = kappa * U * c + sq
        phm = kappa * U * c - sq
        with np.errstate(divide="ignore", invalid="ignore"):
            Q = 0.5 * (ksp.kernel_W(php, kernel) + ksp.kernel_W(phm, kernel))
        Q[0] = 0.0
        kx = np.concatenate([kappa, kmax + d * np.arange(1, 9)])
        sqx = np.sqrt(G * kx)
        roots = [(r, dd, m) for r, dd, m in ksp.ray_roots(kx, kx * U * c + sqx, +1, U, c, kernel, kmax)]
        roots += [(r, dd, m) for r, dd, m in ksp.ray_roots(kx, kx * U * c - sqx, -1, U, c, kernel, kmax)]
        w0 = X * c + y * s
        sinc2 = np.sinc(d * w0 / (2 * math.pi)) ** 2
        t = w0 / h
        demod = np.exp(1j * kc * w0)
        A0 = ksp.half_hat(w0, d)
        AN = np.exp(1j * kmax * w0) * ksp.half_hat(-w0, d)
        pint = [ksp.pole_integral(w0, r, kmax, np.sign(dd)) for r, dd, m in roots]
        reg = 0 if (split and abs(al) <= THETA_C) else (1 if split else 0)
        for i, (src, tab, Z, Ez) in enumerate(zip(srcs, tabs, Zs, Ezs)):
            H = _ray_kochin(src, tab, Z, Ez, kappa, c, U)
            g = -(1.0 / math.pi) * kappa * H * Q
            val = np.zeros(X.size, complex)
            for (r, dd, m), pi_ in zip(roots, pint):
                hr = _point_kochin(src, tab, r, c, U)
                b = -(1.0 / math.pi) * r * hr * 0.5 * ksp.pole_residue(m, kernel) / dd
                g = g - b / (kappa - r)
                val += b * pi_
            bad = ~np.isfinite(g)
            if np.any(bad):
                idx = np.arange(g.size)
                g[bad] = np.interp(idx[bad], idx[~bad], g[~bad].real) + 1j * np.interp(idx[bad], idx[~bad], g[~bad].imag)
            xx = np.zeros(M, complex)
            n = np.arange(1, N)
            xx[(n - nc) % M] = g[1:N]
            S = M * np.fft.ifft(xx)
            val += d * sinc2 * demod * ksp.cubic_periodic(S, t) + g[0] * A0 + g[N] * AN
            acc[i, reg] += wa * val
    return 2.0 * acc.real


def evaluate_cuts(srcs: list, U: float, kmax: float, X, y, L: float, workers: int, split: bool = True,
                  per_osc: float = 1.0, oversample: int = 8):
    """eta of each source set at (X, y), split into |alpha| <= theta_c (transverse) and beyond (divergent).
    Returns (array (n_src, 2, n_pts), info). The kappa grid, FFT size and alpha panels follow
    kelvin_spectral.evaluate (steady kernel), with +-theta_c as extra panel edges when split."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    k0 = G / U**2
    r = float(np.max(np.hypot(X, y))) + 0.5 * L
    dkappa = min(math.pi / (1.1 * r), 0.2 / L)
    N = int(math.ceil(kmax / dkappa))
    M = int(2 ** math.ceil(math.log2(oversample * N)))
    al, wa = alpha_nodes_split(k0, kmax, r, (THETA_C,) if split else (), per_osc=per_osc)
    nblk = max(1, min(4 * workers, al.size // 8))
    edges = np.linspace(0, al.size, nblk + 1).astype(int)
    jobs = [(al[a:b], wa[a:b], srcs, U, kmax, X, y, N, M, split) for a, b in zip(edges[:-1], edges[1:])]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        parts = list(pool.map(_cut_block, jobs))
    return sum(parts), {"alpha_nodes": int(al.size), "N_kappa": N, "M_fft": M, "kmax": kmax}


# --------------------------------------------------------------------------------------------
# Metrics (sections 4.2-4.4)
# --------------------------------------------------------------------------------------------

def window_mask(x: np.ndarray, win) -> np.ndarray:
    lo, hi = win
    return (x >= lo - 1e-9) & (x <= hi + 1e-9) if win == W_H else (x > lo + 1e-9) & (x <= hi + 1e-9)


def cut_metrics(x, em, ee, win, lam_T, fine=None):
    """R_A, E_rms, R_pk, lag (Delta x / lambda_T, rho_0, rho*) on a window after mean removal.

    fine = (x_fine, eta_fine): the model on a finer x grid covering the window +- lambda_T/2 for the lag."""
    sel = window_mask(x, win)
    a, b = em[sel], ee[sel]
    ma, mb = float(a.mean()), float(b.mean())
    a, b = a - ma, b - mb
    out = {"points": int(sel.sum()), "raw_mean_model": ma, "raw_mean_measured": mb,
           "R_A": float(np.sqrt(np.sum(a * a) / np.sum(b * b))),
           "E_rms": float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b * b))),
           "R_pk": float(np.max(np.abs(a)) / np.max(np.abs(b)))}
    if fine is not None:
        xf, ef = fine
        xs = x[sel]
        lags = np.linspace(-0.5 * lam_T, 0.5 * lam_T, 401)
        rho = []
        for dl in lags:
            s = np.interp(xs + dl, xf, ef)
            s = s - s.mean()
            rho.append(float(np.sum(s * b) / math.sqrt(np.sum(s * s) * np.sum(b * b))))
        rho = np.array(rho)
        i = int(np.argmax(rho))
        out.update({"lag_over_lambda_T": float(lags[i] / lam_T), "rho_0": float(rho[200]), "rho_star": float(rho[i])})
    return out


def fit_td(parts_T, parts_D, parts_e):
    """a_T, a_D minimizing sum (e - a_T eta_T - a_D eta_D)^2 (inputs already mean-removed and pooled)."""
    t, dd, e = (np.concatenate(p) for p in (parts_T, parts_D, parts_e))
    A = np.array([[t @ t, t @ dd], [t @ dd, dd @ dd]])
    rhs = np.array([t @ e, dd @ e])
    aT, aD = np.linalg.solve(A, rhs)
    resid = float(np.linalg.norm(e - aT * t - aD * dd) / np.linalg.norm(e))
    cond = float(np.linalg.cond(A))
    ok = cond <= 10 and aT > 0 and aD > 0
    return {"a_T": float(aT), "a_D": float(aD), "R_T": float(1 / aT) if aT > 0 else None,
            "R_D": float(1 / aD) if aD > 0 else None, "residual_fraction": resid, "condition_number": cond,
            "identifiable": bool(ok)}
