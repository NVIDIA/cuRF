# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel-method hull ingestion (numpy FP64 host reference, no GPU).

  - mesh input with stated units, axes and exactly one of rest_waterline_m or displacement_m3;
  - waterline culling at z_wl + 0.05 T; the culled mesh is clipped at that plane and closed by a fan cap
    (see `clip_and_cap`);
  - the generalized winding number w(p) = (1/4 pi) sum Omega_t(p) (Van Oosterom-Strackee), with a
    cell-dipole far field (Barill et al. 2018, first order) and exact near cells;
  - station offsets: wet y-intervals at each (station, row) by scanning w - 1/2 along y and bisection
    to 1e-4 of the row spacing; per y-interval, no symmetry assumed;
  - structured panels: port and starboard sheets per component on the union of the stations and the
    row ends (twin columns at faces), bottom and top lids; transom faces and their closures;
  - the I-1 quantities of the input mesh and of the panel body, the validity record, X1-X3, warnings.

Body frame: x toward the bow, y to port, z up, z = 0 the rest waterline.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import w0_common as wc

FOUR_PI = 4.0 * math.pi
CULL_MARGIN = 0.05        # triangles reaching below z_wl + 0.05 T
SCAN_POINTS = 64          # X1 lattice: points across the wet beam
FACE_TOL = 0.01           # an end is a face when the width just inside exceeds FACE_TOL * B_wl


# --------------------------------------------------------------------------------------------
# mesh input
# --------------------------------------------------------------------------------------------

@dataclass
class HullInput:
    """A user hull: the mesh, its units (meters per unit), axes (rows: the body x, y, z as combinations of
    the mesh axes) and exactly one of rest_waterline_m (body z of the rest waterline, after units) or
    displacement_m3."""
    name: str
    triangles: np.ndarray
    units: float
    axes: np.ndarray
    rest_waterline_m: float | None = None
    displacement_m3: float | None = None
    L_ref: float | None = None          # length for Fn of the benchmark (L_pp); else L_wl
    note: str = ""

    def __post_init__(self):
        if (self.rest_waterline_m is None) == (self.displacement_m3 is None):
            raise ValueError(f"{self.name}: exactly one of rest_waterline_m or displacement_m3 is required")
        if not (self.units > 0):
            raise ValueError(f"{self.name}: units (meters per mesh unit) must be stated and positive")


def to_body(inp: HullInput) -> np.ndarray:
    tri = np.asarray(inp.triangles, float) * inp.units
    return tri @ np.asarray(inp.axes, float).T


def clip_below(tri: np.ndarray, zc: float):
    """Triangles clipped to z <= zc (fan-triangulated) and the oriented cut segments on z = zc."""
    z = tri[:, :, 2]
    below = z <= zc
    nb = below.sum(axis=1)
    keep = [tri[nb == 3]]
    segs = []
    part = tri[(nb > 0) & (nb < 3)]
    pb = part[:, :, 2] <= zc
    for t, b in zip(part, pb):
        poly, cut = [], []
        for a in range(3):
            p, q = t[a], t[(a + 1) % 3]
            ia, ib = b[a], b[(a + 1) % 3]
            if ia:
                poly.append(p)
            if ia != ib:
                s = (zc - p[2]) / (q[2] - p[2])
                x = p + s * (q - p)
                x[2] = zc
                poly.append(x)
                cut.append(len(poly) - 1)
        poly = np.array(poly)
        for k in range(1, len(poly) - 1):
            keep.append(poly[[0, k, k + 1]][None])
        # the polygon edge between the two cut points that lies on the plane, in polygon order
        i0, i1 = cut
        if (i0 + 1) % len(poly) == i1:
            segs.append((poly[i0], poly[i1]))
        else:
            segs.append((poly[i1], poly[i0]))
    out = np.concatenate([k.reshape(-1, 3, 3) for k in keep if k.size]) if keep else np.zeros((0, 3, 3))
    return out, (np.array(segs) if segs else np.zeros((0, 2, 3)))


def clip_and_cap(tri: np.ndarray, zc: float):
    """The culled mesh is clipped at the cull plane and closed by a
    fan cap from the mean of the cut points. The literal cull (whole triangles reaching below the plane)
    leaves the hull open just above the waterline, and the open top lowers w at the waterline to
    1 - atan(b/h)/pi (b the half beam, h the opening's height above the point): about 0.51 at the
    waterline centerline of any beamy hull, so X1 would refuse every real ship. For a closed mesh the cap
    is exact; for a leaky one its error is the leak's."""
    below, segs = clip_below(tri, zc)
    if segs.shape[0] == 0:
        return below, 0
    c0 = segs.reshape(-1, 3).mean(axis=0)
    cap = np.stack([np.broadcast_to(c0, (segs.shape[0], 3)), segs[:, 1], segs[:, 0]], axis=1)
    return np.concatenate([below, cap]), int(segs.shape[0])


def divergence_volume(tri: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def waterline_from_displacement(tri: np.ndarray, disp: float, tol: float = 1e-4) -> float:
    """Waterline z with the clipped, capped volume equal to disp (bisection to tol relative)."""
    zlo, zhi = float(tri[:, :, 2].min()), float(tri[:, :, 2].max())
    vtop = divergence_volume(clip_and_cap(tri, zhi - 1e-9 * (zhi - zlo))[0])
    if disp > vtop:
        raise ValueError(f"X2: displacement_m3 {disp} above the volume of the mesh below its top ({vtop:.6g} m^3)")
    a, b = zlo, zhi
    for _ in range(200):
        m = 0.5 * (a + b)
        v = divergence_volume(clip_and_cap(tri, m)[0])
        if abs(v - disp) <= tol * disp * 0.25:
            return m
        if v < disp:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def mesh_exact(tri_body: np.ndarray):
    """I-1 reference values of the input mesh at the rest waterline z = 0: divergence-theorem volume of the
    mesh clipped at z = 0 and capped, the exact waterline polygon (A_WP from the cut segments, L, B), the
    clipped area S (the cap excluded) and T (the deepest point)."""
    below, segs = clip_below(tri_body, 0.0)
    if segs.shape[0]:
        c0 = segs.reshape(-1, 3).mean(axis=0)
        cap = np.stack([np.broadcast_to(c0, (segs.shape[0], 3)), segs[:, 1], segs[:, 0]], axis=1)
        closed = np.concatenate([below, cap])
        a, b = segs[:, 0, :2], segs[:, 1, :2]
        awp = float(abs(0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])))
        pts = segs.reshape(-1, 3)
        L = float(pts[:, 0].max() - pts[:, 0].min())
        B = float(pts[:, 1].max() - pts[:, 1].min())
    else:            # a mesh whose top lid lies on z = 0 (the benchmark meshes)
        closed = below
        top = below[np.all(np.abs(below[:, :, 2]) < 1e-9, axis=1)]
        av = 0.5 * np.cross(top[:, 1] - top[:, 0], top[:, 2] - top[:, 0])
        awp = float(np.abs(av[:, 2]).sum())
        pts = top.reshape(-1, 3)
        L = float(pts[:, 0].max() - pts[:, 0].min())
        B = float(pts[:, 1].max() - pts[:, 1].min())
    lid = np.all(np.abs(below[:, :, 2]) < 1e-9, axis=1)
    S = float(0.5 * np.linalg.norm(np.cross(below[~lid, 1] - below[~lid, 0], below[~lid, 2] - below[~lid, 0]),
                                   axis=1).sum())
    return {"V": divergence_volume(closed), "A_WP": awp, "S": S, "L_wl": L, "B_wl": B,
            "T": float(-tri_body[:, :, 2].min()), "cut_segments": int(segs.shape[0])}


# --------------------------------------------------------------------------------------------
# generalized winding number
# --------------------------------------------------------------------------------------------

def solid_angles(q: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """(nq,) sum over tri of the Van Oosterom-Strackee solid angle at each query point."""
    out = np.zeros(q.shape[0])
    step = max(1, int(3e6 // max(tri.shape[0], 1)))
    for s in range(0, q.shape[0], step):
        qq = q[s:s + step, None, :]
        a = tri[None, :, 0, :] - qq
        b = tri[None, :, 1, :] - qq
        c = tri[None, :, 2, :] - qq
        la = np.sqrt(np.einsum("ijk,ijk->ij", a, a))
        lb = np.sqrt(np.einsum("ijk,ijk->ij", b, b))
        lc = np.sqrt(np.einsum("ijk,ijk->ij", c, c))
        num = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("ijk,ijk->ij", a, b) * lc + np.einsum("ijk,ijk->ij", a, c) * lb
               + np.einsum("ijk,ijk->ij", b, c) * la)
        out[s:s + step] = 2.0 * np.arctan2(num, den).sum(axis=1)
    return out


class Winding:
    """w(p) with exact near cells and a first-order dipole for cells beyond beta cell radii."""

    def __init__(self, tri: np.ndarray, per_cell: int = 150, beta: float = 3.0):
        self.tri = np.ascontiguousarray(tri, float)
        self.beta = beta
        cen = self.tri.mean(axis=1)
        av = 0.5 * np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        aa = np.linalg.norm(av, axis=1)
        area = aa.sum()
        h = math.sqrt(per_cell * area / max(self.tri.shape[0], 1))
        lo = cen.min(axis=0) - 1e-9
        ijk = np.floor((cen - lo) / h).astype(np.int64)
        key = (ijk[:, 0] * 1000003 + ijk[:, 1]) * 1000003 + ijk[:, 2]
        order = np.argsort(key, kind="stable")
        self.tri = self.tri[order]
        key, cen, av, aa = key[order], cen[order], av[order], aa[order]
        ukey, start, counts = np.unique(key, return_index=True, return_counts=True)
        self.start, self.count = start, counts
        w = np.maximum(aa, 1e-300)
        self.cp = np.add.reduceat(cen * w[:, None], start, axis=0) / np.add.reduceat(w, start)[:, None]
        self.cd = np.add.reduceat(av, start, axis=0)
        vmax = np.zeros(start.size)
        for k in range(3):
            d = np.linalg.norm(self.tri[:, k] - np.repeat(self.cp, counts, axis=0), axis=1)
            vmax = np.maximum(vmax, np.maximum.reduceat(d, start))
        self.cr = vmax
        self.h = h

    def near_cells(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Cells within beta radii of the box [lo, hi]."""
        d = np.maximum(np.maximum(lo[None, :] - self.cp, self.cp - hi[None, :]), 0.0)
        return np.nonzero(np.linalg.norm(d, axis=1) < self.beta * self.cr)[0]

    def near_triangles(self, cells: np.ndarray) -> np.ndarray:
        if cells.size == 0:
            return np.zeros((0, 3, 3))
        idx = np.concatenate([np.arange(self.start[c], self.start[c] + self.count[c]) for c in cells])
        return self.tri[idx]

    def __call__(self, q: np.ndarray, cells: np.ndarray | None = None, near_tri=None) -> np.ndarray:
        q = np.atleast_2d(np.asarray(q, float))
        if cells is None:
            cells = self.near_cells(q.min(axis=0), q.max(axis=0))
        if near_tri is None:
            near_tri = self.near_triangles(cells)
        far = np.ones(self.cp.shape[0], bool)
        far[cells] = False
        d = self.cp[None, far, :] - q[:, None, :]
        r3 = np.einsum("ijk,ijk->ij", d, d) ** 1.5
        wfar = np.einsum("ijk,jk->ij", d, self.cd[far]) / r3
        return (wfar.sum(axis=1) + solid_angles(q, near_tri)) / FOUR_PI

    def exact(self, q: np.ndarray) -> np.ndarray:
        return solid_angles(np.atleast_2d(q), self.tri) / FOUR_PI


def line_crossings(tri: np.ndarray, x: float, z: float) -> np.ndarray:
    """y of the crossings of the line (x, ., z) with the triangles (xz-projection test)."""
    p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 2] - p0[:, 2]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 2] - p0[:, 2])
    ok = np.abs(det) > 1e-30
    p0, p1, p2, det = p0[ok], p1[ok], p2[ok], det[ok]
    l1 = ((x - p0[:, 0]) * (p2[:, 2] - p0[:, 2]) - (p2[:, 0] - p0[:, 0]) * (z - p0[:, 2])) / det
    l2 = ((p1[:, 0] - p0[:, 0]) * (z - p0[:, 2]) - (x - p0[:, 0]) * (p1[:, 2] - p0[:, 2])) / det
    l0 = 1 - l1 - l2
    ins = (l0 >= -1e-12) & (l1 >= -1e-12) & (l2 >= -1e-12)
    return np.sort(l0[ins] * p0[ins, 1] + l1[ins] * p1[ins, 1] + l2[ins] * p2[ins, 1])


# --------------------------------------------------------------------------------------------
# station offsets
# --------------------------------------------------------------------------------------------

@dataclass
class LineScan:
    intervals: list           # [(y_lo, y_hi), ...] wet y-intervals
    n_pos: int                # lattice points with w > 1/2
    n_amb: int                # lattice points with 0.1 < w < 0.9 (among those with w > 1/2)


def scan_line(W: Winding, x: float, z: float, ylo: float, yhi: float, tol: float) -> LineScan:
    lo = np.array([x, ylo, z])
    hi = np.array([x, yhi, z])
    cells = W.near_cells(lo, hi)
    ntri = W.near_triangles(cells)
    lat = np.linspace(ylo, yhi, SCAN_POINTS)
    cr = line_crossings(ntri, x, z)
    cr = cr[(cr > ylo) & (cr < yhi)]
    extra = 0.5 * (cr[1:] + cr[:-1]) if cr.size > 1 else np.zeros(0)
    ys = np.concatenate([lat, extra])
    pts = np.stack([np.full(ys.size, x), ys, np.full(ys.size, z)], axis=1)
    w = W(pts, cells, ntri)
    wl = w[:SCAN_POINTS]
    n_pos = int(np.count_nonzero(wl > 0.5))
    n_amb = int(np.count_nonzero((wl > 0.1) & (wl < 0.9) & (wl > 0.5)))
    order = np.argsort(ys, kind="stable")
    ys, w = ys[order], w[order]
    inside = w > 0.5
    flips = np.nonzero(inside[1:] != inside[:-1])[0]
    edges = []
    if flips.size:
        a = ys[flips].copy()
        b = ys[flips + 1].copy()
        ain = inside[flips].copy()
        for _ in range(64):
            if np.all(b - a <= tol):
                break
            m = 0.5 * (a + b)
            wm = W(np.stack([np.full(m.size, x), m, np.full(m.size, z)], axis=1), cells, ntri) > 0.5
            same = wm == ain
            a = np.where(same, m, a)
            b = np.where(same, b, m)
        edges = list(0.5 * (a + b))
    ivs = []
    state = bool(inside[0])
    cur = ys[0] if state else None
    for e, f in zip(edges, flips):
        if not inside[f]:
            cur = e
        else:
            if cur is not None:
                ivs.append((cur, e))
            cur = None
    return LineScan(ivs, n_pos, n_amb)


_POOL_STATE: dict = {}


def _pool_init(state):
    _POOL_STATE.clear()
    _POOL_STATE.update(state)


def _scan_job(args):
    jobs, ylo, yhi, tol = args
    W = _POOL_STATE["W"]
    return [scan_line(W, x, z, ylo, yhi, tol) for x, z in jobs]


def scan_many(W, xz, ylo, yhi, tol, workers):
    xz = list(xz)
    if workers <= 1 or len(xz) < 16:
        _pool_init({"W": W})
        return _scan_job((xz, ylo, yhi, tol))
    nb = min(len(xz), 4 * workers)
    parts = [xz[k::nb] for k in range(nb)]
    with ProcessPoolExecutor(workers, initializer=_pool_init, initargs=({"W": W},)) as pool:
        res = list(pool.map(_scan_job, [(p, ylo, yhi, tol) for p in parts]))
    out = [None] * len(xz)
    for k, r in enumerate(res):
        out[k::nb] = r
    return out


# --------------------------------------------------------------------------------------------
# ingestion result and panel body
# --------------------------------------------------------------------------------------------

def transom_from_mesh(tri: np.ndarray, x_lo: float, L: float, T: float, n_z: int = 200) -> dict | None:
    """The stern's aft-facing immersed face from the mesh: triangles below z = 0 with n_x < -0.9 within
    0.02 L of the aft end. A_T is their projected area (-sum a n_x), B_T their y extent just below the
    waterline, T_T the depth of their lowest point; the width, center and mean x per depth are tabulated.
    None when no such face reaches the waterline (an internal step is not a transom)."""
    below, _ = clip_below(tri, 0.0)
    av = 0.5 * np.cross(below[:, 1] - below[:, 0], below[:, 2] - below[:, 0])
    a = np.linalg.norm(av, axis=1)
    ok = a > 0
    nx = np.where(ok, av[:, 0] / np.where(ok, a, 1.0), 0.0)
    c = below.mean(axis=1)
    sel = ok & (nx < -0.9) & (c[:, 0] < x_lo + 0.02 * L)
    if not np.any(sel):
        return None
    ft = below[sel]
    T_T = float(-ft[:, :, 2].min())
    zs = -T_T * (np.arange(n_z + 1) / n_z) ** 1.0
    zs[0] = -1e-6 * T
    zs[-1] = -T_T * (1 - 1e-6)
    w, yc, xm = np.zeros(zs.size), np.zeros(zs.size), np.zeros(zs.size)
    for i, z in enumerate(zs):
        cr = (ft[:, :, 2].min(axis=1) <= z) & (ft[:, :, 2].max(axis=1) >= z)
        if not np.any(cr):
            continue
        p = ft[cr].reshape(-1, 3)
        w[i] = p[:, 1].max() - p[:, 1].min()
        yc[i] = 0.5 * (p[:, 1].max() + p[:, 1].min())
        xm[i] = float(p[:, 0].min())
    if w[0] <= 0:
        return None
    return {"A_T": float(-av[sel, 0].sum()), "B_T": float(w[0]), "T_T": T_T, "x_T": float(xm[0]),
            "z": zs, "width": w, "y_center": yc, "x": xm, "triangles": int(sel.sum())}


# aft waterline edge detection (opt-in); its free-surface start is incomplete
A4 = os.environ.get("W7_A4", "0") == "1"


def waterline_segments(tri: np.ndarray) -> np.ndarray:
    """The rest waterline C as (n, 2, 2) segments in (x, y): the cut of the mesh at z = 0, or the boundary
    edges of a lid lying on z = 0."""
    _, segs = clip_below(tri, 0.0)
    if segs.shape[0]:
        return segs[:, :, :2]
    lid = tri[np.all(np.abs(tri[:, :, 2]) < 1e-9, axis=1)]
    if lid.shape[0] == 0:
        return np.zeros((0, 2, 2))
    e = np.concatenate([lid[:, [0, 1]], lid[:, [1, 2]], lid[:, [2, 0]]])[:, :, :2]
    key = np.round(e.reshape(-1, 2) / 1e-9).astype(np.int64).reshape(-1, 2, 2)
    a = [tuple(map(tuple, k)) for k in key]
    und = {}
    for i, (p0, p1) in enumerate(a):
        k = (min(p0, p1), max(p0, p1))
        und.setdefault(k, []).append(i)
    keep = [v[0] for v in und.values() if len(v) == 1]
    return e[keep]


def aft_waterline_edge(tri: np.ndarray, L: float) -> dict | None:
    """The aft waterline edge: the aft part of the rest waterline whose tangent is more transverse
    than longitudinal (|t_y| > |t_x|), as one edge of total breadth B_E (None when there is none).
    Starting from the aftmost waterline point, the transverse segments connected to it on either
    side are collected."""
    seg = waterline_segments(tri)
    if seg.shape[0] == 0:
        return None
    d = seg[:, 1] - seg[:, 0]
    ln = np.linalg.norm(d, axis=1)
    ok = ln > 0
    seg, d, ln = seg[ok], d[ok], ln[ok]
    trans = np.abs(d[:, 1]) > np.abs(d[:, 0])
    pts = seg.reshape(-1, 2)
    x_aft = float(pts[:, 0].min())
    # connected transverse segments from the aftmost point
    key = lambda p: (round(p[0] / (1e-7 * L)), round(p[1] / (1e-7 * L)))
    adj = {}
    for i, (p0, p1) in enumerate(seg):
        for p in (p0, p1):
            adj.setdefault(key(p), []).append(i)
    start = [i for i in range(seg.shape[0]) if min(seg[i, 0, 0], seg[i, 1, 0]) <= x_aft + 1e-9 * L]
    chosen, stack = set(), [i for i in start if trans[i]]
    while stack:
        i = stack.pop()
        if i in chosen:
            continue
        chosen.add(i)
        for p in seg[i]:
            for j in adj.get(key(p), []):
                if j not in chosen and trans[j]:
                    stack.append(j)
    if not chosen:
        return None
    sel = np.array(sorted(chosen))
    ys = seg[sel].reshape(-1, 2)
    B_E = float(ys[:, 1].max() - ys[:, 1].min())
    if B_E <= 1e-6 * L:
        return None
    x_E = float(np.average(seg[sel].mean(axis=1)[:, 0], weights=ln[sel]))
    return {"B_E": B_E, "x_E": x_E, "x_aft": x_aft, "y_center": float(0.5 * (ys[:, 1].max() + ys[:, 1].min())),
            "segments": int(sel.size), "length_m": float(ln[sel].sum())}


def _immersed_face(tm: dict, A_M: float) -> bool:
    """An immersed transom face (A_T/A_M >= 0.005 and B_T >= T_T); a smaller face
    or none leaves the stern's waterline edge to the aft-edge treatment."""
    return tm["T_T"] > 0 and tm["A_T"] / A_M >= 0.005 and tm["B_T"] >= tm["T_T"]


def section_area_mesh(tri: np.ndarray, x_lo: float, x_hi: float, T: float, nx: int = 48, nz: int = 32) -> float:
    """The largest section area below z = 0 from the mesh (crossing widths on a station x row grid)."""
    best = 0.0
    zs = -(np.arange(nz) + 0.5) * T / nz
    under = tri[tri[:, :, 2].min(axis=1) < 0]
    for x in x_lo + (np.arange(nx) + 0.5) * (x_hi - x_lo) / nx:
        sel = (under[:, :, 0].min(axis=1) <= x) & (under[:, :, 0].max(axis=1) >= x)
        t = under[sel]
        a = 0.0
        for z in zs:
            cr = line_crossings(t, x, z)
            if cr.size >= 2:
                a += (cr.max() - cr.min()) * T / nz
        best = max(best, a)
    return best


def transom_at(tm: dict, z: float):
    """(x, y_lo, y_hi) of the mesh transom face at depth z (None below it)."""
    if tm is None:
        return None
    # aft edge: the edge face on the top row
    zlow = float(np.min(tm["z"])) if tm.get("edge") else -tm["T_T"]
    if z < zlow:
        return None
    zz = tm["z"][::-1]
    w = np.interp(z, zz, tm["width"][::-1])
    if w <= 0:
        return None
    yc = np.interp(z, zz, tm["y_center"][::-1])
    x = np.interp(z, zz, tm["x"][::-1])
    return float(x), float(yc - 0.5 * w), float(yc + 0.5 * w)


@dataclass
class Ingested:
    name: str
    tri: np.ndarray                    # body-frame triangles, waterline z = 0 (whole mesh)
    tri_gwn: np.ndarray                # clipped and capped at the cull plane
    W: Winding
    T: float
    x_lo: float
    x_hi: float
    ylo: float
    yhi: float
    mesh: dict                         # I-1 reference values
    culled_tri: int
    cap_segments: int
    literal_amb: float | None = None   # ambiguous fraction with the literal cull (evidence)
    transom_mesh: dict | None = None
    edge: dict | None = None           # the aft waterline edge (detection result)
    L_ref: float | None = None
    record: dict = field(default_factory=dict)


def ingest(inp: HullInput, literal_evidence: bool = False) -> Ingested:
    tri = to_body(inp)
    if inp.displacement_m3 is not None:
        zw = waterline_from_displacement(tri, inp.displacement_m3)
    else:
        zw = float(inp.rest_waterline_m)
    tri = tri - np.array([0.0, 0.0, zw])
    T = float(-tri[:, :, 2].min())
    if not T > 0:
        raise ValueError(f"{inp.name}: the mesh does not reach below the waterline")
    zc = CULL_MARGIN * T
    culled = tri[tri[:, :, 2].min(axis=1) < zc]
    tri_g, ncap = clip_and_cap(culled, zc)
    W = Winding(tri_g)
    under = tri[tri[:, :, 2].min(axis=1) < 0.0]
    x_lo, x_hi = float(under[:, :, 0].min()), float(under[:, :, 0].max())
    ylo, yhi = float(tri_g[:, :, 1].min()), float(tri_g[:, :, 1].max())
    pad = 0.02 * (yhi - ylo)
    ing = Ingested(inp.name, tri, tri_g, W, T, x_lo, x_hi, ylo - pad, yhi + pad, mesh_exact(tri),
                   int(culled.shape[0]), ncap, L_ref=inp.L_ref)
    ing.transom_mesh = transom_from_mesh(tri, x_lo, x_hi - x_lo, T)
    ing.edge = aft_waterline_edge(tri, x_hi - x_lo)
    if A4 and ing.edge is not None and (ing.transom_mesh is None or
                                        not _immersed_face(ing.transom_mesh, section_area_mesh(tri, x_lo, x_hi, T))):
        e = ing.edge
        zs = np.array([-1e-6 * T, -2e-6 * T])
        # aft edge: a transom of zero immersion: the face is the edge itself (the top row only),
        # T_T = 0
        ing.transom_mesh = {"A_T": 0.0, "B_T": e["B_E"], "T_T": 0.0, "x_T": e["x_E"], "edge": True,
                            "z": np.array([-1e-6 * T, -1e-4 * T]), "width": np.array([e["B_E"], 0.0]),
                            "y_center": np.array([e["y_center"], e["y_center"]]), "x": np.array([e["x_E"], e["x_E"]]),
                            "triangles": 0}
    if literal_evidence and ncap:
        Wl = Winding(culled)
        xs = np.linspace(x_lo, x_hi, 18)[1:-1]
        zs = -T * np.array([0.02, 0.1, 0.3, 0.6, 0.9])
        n_pos = n_amb = 0
        for x in xs:
            for z in zs:
                ys = np.linspace(ing.ylo, ing.yhi, SCAN_POINTS)
                w = Wl(np.stack([np.full(ys.size, x), ys, np.full(ys.size, z)], axis=1))
                n_pos += int(np.count_nonzero(w > 0.5))
                n_amb += int(np.count_nonzero((w > 0.5) & (w < 0.9)))
        ing.literal_amb = n_amb / max(n_pos, 1)
    return ing


@dataclass
class Offsets:
    stations: np.ndarray       # (N_st,)
    rows: np.ndarray           # (N_r + 1,) z, row 0 at -T, last at 0
    scans: list                # [row][station] LineScan
    amb_fraction: float
    max_intervals: int
    components: list           # [(y_lo, y_hi)] merged wet y ranges
    ends: list                 # [row][component] list of (x_c, kind, (ylo, yhi) just inside or None)


def _iv_in(scan: LineScan, comp):
    ivs = [iv for iv in scan.intervals if iv[1] > comp[0] and iv[0] < comp[1]]
    if not ivs:
        return None, 0
    return (min(i[0] for i in ivs), max(i[1] for i in ivs)), len(ivs)


def offsets(ing: Ingested, n_st: int, n_r: int, workers: int = 8) -> Offsets:
    L = ing.x_hi - ing.x_lo
    dxs = L / n_st
    st = ing.x_lo + (np.arange(n_st) + 0.5) * dxs
    rows = -ing.T + np.arange(n_r + 1) * ing.T / n_r
    rows[-1] = 0.0
    dz = ing.T / n_r
    eps = 1e-4 * dz
    zev = np.clip(rows, -ing.T + eps, -eps)
    tol = 1e-4 * dz
    xz = [(x, z) for z in zev for x in st]
    sc = scan_many(ing.W, xz, ing.ylo, ing.yhi, tol, workers)
    scans = [sc[j * n_st:(j + 1) * n_st] for j in range(n_r + 1)]
    n_pos = sum(s.n_pos for s in sc)
    n_amb = sum(s.n_amb for s in sc)
    max_iv = max((len(s.intervals) for s in sc), default=0)
    # components: merged y-ranges of every interval
    allv = sorted([iv for s in sc for iv in s.intervals])
    comps = []
    for a, b in allv:
        if comps and a <= comps[-1][1] + 1e-9:
            comps[-1][1] = max(comps[-1][1], b)
        else:
            comps.append([a, b])
    comps = [tuple(c) for c in comps]
    # row ends per component: bisection in x on existence between stations (and the x range ends)
    xs_ext = np.concatenate([[ing.x_lo], st, [ing.x_hi]])
    jobs = []
    for j, z in enumerate(zev):
        for k, comp in enumerate(comps):
            ex = [False] + [_iv_in(s, comp)[0] is not None for s in scans[j]] + [False]
            for i in range(len(ex) - 1):
                if ex[i] != ex[i + 1]:
                    jobs.append((j, k, z, xs_ext[i], xs_ext[i + 1], ex[i]))
    res = _end_jobs(ing, jobs, comps, dxs, workers)
    ends = [[[] for _ in comps] for _ in rows]
    for (j, k, *_), r in zip(jobs, res):
        ends[j][k].append(r + (False,))
    # the stern transom from the mesh replaces the aftmost end of its component on the rows it spans
    tm = ing.transom_mesh
    if tm is not None and tm.get("edge"):
        # an edge of zero immersion has no face; the top row's waterline is the edge
        tm = None
    for j, z in enumerate(zev):
        face = transom_at(tm, z)
        if face is None:
            continue
        yc = 0.5 * (face[1] + face[2])
        for k, comp in enumerate(comps):
            if not (comp[0] <= yc <= comp[1]):
                continue
            aft = [e for e in ends[j][k] if e[1] == "aft"]
            if not aft:
                continue
            first = min(aft, key=lambda e: e[0])
            ends[j][k].remove(first)
            ends[j][k].append((face[0], "aft", (face[1], face[2]), True))
    for j in range(len(rows)):
        for k in range(len(comps)):
            ends[j][k].sort(key=lambda e: e[0])
    return Offsets(st, rows, scans, n_amb / max(n_pos, 1), max_iv, comps, ends)


def _end_one(args):
    j, k, z, xa, xb, a_wet, comp, dxs = args
    ing = _POOL_STATE["ing"]
    tol = 1e-4 * dxs
    exists = lambda x: _iv_in(scan_line(ing.W, x, z, ing.ylo, ing.yhi, 1e-4 * ing.T), comp)[0] is not None
    a, b = xa, xb
    for _ in range(60):
        if b - a <= tol:
            break
        m = 0.5 * (a + b)
        if exists(m) == a_wet:
            a = m
        else:
            b = m
    xc = 0.5 * (a + b)
    # the side that is wet: aft end when the wet side is forward (x larger)
    kind = "aft" if not a_wet else "fwd"
    delta = 1e-3 * dxs
    xin = xc + delta if kind == "aft" else xc - delta
    iv, _ = _iv_in(scan_line(ing.W, xin, z, ing.ylo, ing.yhi, 1e-4 * ing.T * 1e-1), comp)
    return (xc, kind, iv)


def _end_jobs(ing, jobs, comps, dxs, workers):
    args = [(j, k, z, xa, xb, a_wet, comps[k], dxs) for (j, k, z, xa, xb, a_wet) in jobs]
    if workers <= 1 or len(args) < 8:
        _pool_init({"ing": ing})
        return [_end_one(a) for a in args]
    with ProcessPoolExecutor(workers, initializer=_pool_init, initargs=({"ing": ing},)) as pool:
        return list(pool.map(_end_one, args, chunksize=max(1, len(args) // (4 * workers))))


@dataclass
class Body:
    """The structured panel body of one component set. Quads are (n, 4, 3) with outward normals."""
    name: str
    sheets: np.ndarray        # port and starboard sheets (hull panels)
    bottom: np.ndarray        # bottom lids at row 0 (hull panels)
    faces_fwd: np.ndarray     # forward-facing faces (hull panels)
    faces_aft: np.ndarray     # the transom face (hull panels; dry, or replaced by a closure, by speed)
    top: np.ndarray           # waterplane lid on z = 0 (not a hull panel)
    rows: np.ndarray
    cols: list                # per component: column x (twins repeated)
    Yp: list                  # per component: (N_r + 1, ncol) port edge y
    Ym: list                  # per component: starboard edge y
    aft_faces: list           # per component: per row: None or (x_c, y_lo, y_hi)
    T: float
    B_wl: float
    L_wl: float
    transom_mesh: dict | None = None

    def hull(self, faces_aft: bool = True) -> np.ndarray:
        """The hull panels; faces_aft=False leaves out the transom face (other faces are in faces_fwd)."""
        parts = [self.sheets, self.bottom, self.faces_fwd] + ([self.faces_aft] if faces_aft else [])
        return np.concatenate([p for p in parts if p.size])


def _interp_row(xcol, known_x, known_lo, known_hi, wet_ranges, center):
    """Port/starboard y on a row at the columns: linear between known points inside the wet x-ranges;
    collapsed to the center outside."""
    lo = np.full(xcol.size, center)
    hi = np.full(xcol.size, center)
    for a, b in wet_ranges:
        sel = (known_x >= a - 1e-12) & (known_x <= b + 1e-12)
        kx, kl, kh = known_x[sel], known_lo[sel], known_hi[sel]
        if kx.size == 0:
            continue
        order = np.argsort(kx, kind="stable")
        kx, kl, kh = kx[order], kl[order], kh[order]
        inside = (xcol >= a - 1e-12) & (xcol <= b + 1e-12)
        lo[inside] = np.interp(xcol[inside], kx, kl)
        hi[inside] = np.interp(xcol[inside], kx, kh)
    return lo, hi


def build_body(ing: Ingested, off: Offsets, symmetric: bool = False) -> Body:
    """Section 3 panels: per component, columns at the stations and every row end (twin columns at the
    ends, so a face is a vertical panel), sheets between rows, the bottom lid at row 0, the top lid at
    z = 0, and vertical face panels at the ends where the width just inside is finite."""
    rows = off.rows
    nr = rows.size
    L = ing.x_hi - ing.x_lo
    sheets, bottom, ffwd, faft, top = [], [], [], [], []
    cols_all, Yp_all, Ym_all, aftf_all = [], [], [], []
    B_wl = 0.0
    wl_x = []
    for k, comp in enumerate(off.components):
        center = 0.5 * (comp[0] + comp[1])
        endx = sorted(set(round(e[0] / (1e-7 * L)) for j in range(nr) for e in off.ends[j][k]))
        endx = np.array(endx) * 1e-7 * L
        xc = np.concatenate([off.stations, endx])
        tw = np.concatenate([np.zeros(off.stations.size, bool), np.ones(endx.size, bool)])
        order = np.argsort(xc, kind="stable")
        xc, tw = xc[order], tw[order]
        # twin columns: every end x appears twice (aft side first)
        cols = np.repeat(xc, np.where(tw, 2, 1))
        side = np.concatenate([[0, 1] if t else [-1] for t in tw])   # 0: aft twin, 1: fore twin, -1 station
        ncol = cols.size
        Yp = np.full((nr, ncol), center)
        Ym = np.full((nr, ncol), center)
        aftf = [None] * nr
        for j in range(nr):
            kx, kl, kh = [], [], []
            for i, s in enumerate(off.scans[j]):
                iv, _ = _iv_in(s, comp)
                if iv is not None:
                    kx.append(off.stations[i]); kl.append(iv[0]); kh.append(iv[1])
            ends = off.ends[j][k]
            # wet x-ranges between paired ends (aft end, then forward end)
            ranges = []
            cur = None
            for xe, kind, iv, _tr in ends:
                xe = round(xe / (1e-7 * L)) * 1e-7 * L
                if kind == "aft":
                    cur = xe
                elif cur is not None:
                    ranges.append((cur, xe))
                    cur = None
            kx_a, kl_a, kh_a = list(kx), list(kl), list(kh)
            face_vals = {}
            for xe, kind, iv, is_tr in ends:
                xe = round(xe / (1e-7 * L)) * 1e-7 * L         # the column's own (deduplicated) x
                width_in = (iv[1] - iv[0]) if iv is not None else 0.0
                is_face = is_tr or width_in > FACE_TOL * max(ing.mesh["B_wl"], 1e-9)
                if is_face:
                    face_vals[round(xe / (1e-7 * L))] = (kind, iv)
                    kx_a.append(xe); kl_a.append(iv[0]); kh_a.append(iv[1])
                    if is_tr:
                        aftf[j] = (xe, iv[0], iv[1])
                else:
                    kx_a.append(xe); kl_a.append(center); kh_a.append(center)
            lo, hi = _interp_row(cols, np.array(kx_a), np.array(kl_a), np.array(kh_a), ranges, center)
            # twins: the outer twin of a face is collapsed (width 0), the inner keeps the face values
            for c in range(ncol):
                if side[c] < 0:
                    continue
                key = round(cols[c] / (1e-7 * L))
                if key in face_vals:
                    kind, iv = face_vals[key]
                    outer = (side[c] == 0 and kind == "aft") or (side[c] == 1 and kind == "fwd")
                    if outer:
                        lo[c] = hi[c] = center
                    else:
                        lo[c], hi[c] = iv
                else:
                    # an end without a face, or another row's end: both twins carry the row's value
                    pass
            Ym[j], Yp[j] = lo, hi
        if symmetric:
            # a port-starboard symmetric body (benchmark hulls, half-domain solves after P2): half widths
            # averaged about y = 0
            half = 0.5 * (Yp - Ym)
            Yp, Ym = half, -half
            center = 0.0
            aftf = [None if f is None else (f[0], -0.5 * (f[2] - f[1]), 0.5 * (f[2] - f[1])) for f in aftf]
        cols_all.append(cols); Yp_all.append(Yp); Ym_all.append(Ym); aftf_all.append(aftf)
        Z = np.repeat(rows[:, None], ncol, axis=1)
        Xc = np.repeat(cols[None, :], nr, axis=0)
        P = np.stack([Xc, Yp, Z], axis=2)
        M = np.stack([Xc, Ym, Z], axis=2)
        for j in range(nr - 1):
            for c in range(ncol - 1):
                wet = (Yp[j, c] - Ym[j, c]) + (Yp[j, c + 1] - Ym[j, c + 1]) + (Yp[j + 1, c] - Ym[j + 1, c]) \
                    + (Yp[j + 1, c + 1] - Ym[j + 1, c + 1])
                if wet <= 0.0:
                    continue
                if cols[c + 1] == cols[c]:
                    # a face between twins: port and starboard halves of the vertical panel
                    if (np.array_equal(P[j, c], P[j, c + 1]) and np.array_equal(P[j + 1, c], P[j + 1, c + 1])
                            and np.array_equal(M[j, c], M[j, c + 1]) and np.array_equal(M[j + 1, c], M[j + 1, c + 1])):
                        continue
                    q_p = np.array([P[j, c], P[j + 1, c], P[j + 1, c + 1], P[j, c + 1]])
                    q_m = np.array([M[j, c], M[j, c + 1], M[j + 1, c + 1], M[j + 1, c]])
                    out_p = _quad_or_none(q_p)
                    out_m = _quad_or_none(q_m)
                    # outward normal of a twin face: -x at an aft face (the aft twin is the outer one)
                    for q in (out_p, out_m):
                        if q is None:
                            continue
                        q = _orient(q, np.array([-1.0, 0, 0]) if _face_kind(Yp, Ym, j, c) == "aft"
                                    else np.array([1.0, 0, 0]))
                        key = round(cols[c] / (1e-7 * L))
                        is_tr = any(aftf[jj] is not None and round(aftf[jj][0] / (1e-7 * L)) == key
                                    for jj in (j, j + 1))
                        (faft if is_tr else ffwd).append(q)
                    continue
                coll = [Yp[j, c] - Ym[j, c] <= 0, Yp[j + 1, c] - Ym[j + 1, c] <= 0,
                        Yp[j + 1, c + 1] - Ym[j + 1, c + 1] <= 0, Yp[j, c + 1] - Ym[j, c + 1] <= 0]
                qp = np.array([P[j, c], P[j + 1, c], P[j + 1, c + 1], P[j, c + 1]])
                qm = np.array([M[j, c], M[j, c + 1], M[j + 1, c + 1], M[j + 1, c]])
                if not any(coll):
                    sheets.append(qp)
                    sheets.append(qm)
                    continue
                # triangles on the diagonal (j, c)-(j + 1, c + 1); a triangle with every vertex on the
                # collapsed line is skipped on both sheets (it would be a zero-thickness fin)
                cm = [coll[0], coll[3], coll[2], coll[1]]
                for tri_idx, cset in (((0, 1, 2), (0, 1, 2)), ((0, 2, 3), (0, 2, 3))):
                    if all(coll[i] for i in cset):
                        continue
                    t = _quad_or_none(np.concatenate([qp[list(tri_idx)], qp[[tri_idx[2]]]]))
                    if t is not None:
                        sheets.append(t)
                for tri_idx in ((0, 1, 2), (0, 2, 3)):
                    if all(cm[i] for i in tri_idx):
                        continue
                    t = _quad_or_none(np.concatenate([qm[list(tri_idx)], qm[[tri_idx[2]]]]))
                    if t is not None:
                        sheets.append(t)
        for row, lst, up in ((0, bottom, False), (nr - 1, top, True)):
            wd = Yp[row] - Ym[row]
            for c in range(ncol - 1):
                if cols[c + 1] == cols[c]:
                    continue
                if wd[c] + wd[c + 1] <= 0:
                    continue
                # a face between twin columns splits its lid edge at the collapsed twin (its center)
                lc = (c >= 1 and cols[c - 1] == cols[c] and wd[c - 1] <= 0 < wd[c])
                rc = (c + 2 < ncol and cols[c + 2] == cols[c + 1] and wd[c + 2] <= 0 < wd[c + 1])
                outn = np.array([0, 0, 1.0 if up else -1.0])
                if not (lc or rc):
                    q = _quad_or_none(np.array([M[row, c], M[row, c + 1], P[row, c + 1], P[row, c]]))
                    if q is not None:
                        lst.append(_orient(q, outn))
                    continue
                poly = [M[row, c], M[row, c + 1]] + ([P[row, c + 2]] if rc else []) + [P[row, c + 1], P[row, c]] \
                    + ([P[row, c - 1]] if lc else [])
                hub = len(poly) - 1 if lc else 2
                order = [(hub + i) % len(poly) for i in range(len(poly))]
                poly = [poly[i] for i in order]
                for i in range(1, len(poly) - 1):
                    t = _quad_or_none(np.array([poly[0], poly[i], poly[i + 1], poly[i + 1]]))
                    if t is not None:
                        lst.append(_orient(t, outn))
        wtop = Yp[-1] - Ym[-1]
        if np.any(wtop > 0):
            B_wl = max(B_wl, float(np.max(Yp[-1][wtop > 0]) - np.min(Ym[-1][wtop > 0])))
            wl_x += [float(cols[wtop > 0].min()), float(cols[wtop > 0].max())]
            wl_x += [e[0] for e in off.ends[nr - 1][k]]
    arr = lambda l: np.array(l) if l else np.zeros((0, 4, 3))
    return Body(ing.name, arr(sheets), arr(bottom), arr(ffwd), arr(faft), arr(top), rows, cols_all, Yp_all,
                Ym_all, aftf_all, ing.T, B_wl, (max(wl_x) - min(wl_x)) if wl_x else 0.0, ing.transom_mesh)


def _face_kind(Yp, Ym, j, c):
    # at a twin pair (c, c+1): the aft face has the outer (collapsed) twin first
    w0 = max(Yp[j, c] - Ym[j, c], Yp[min(j + 1, Yp.shape[0] - 1), c] - Ym[min(j + 1, Yp.shape[0] - 1), c])
    w1 = max(Yp[j, c + 1] - Ym[j, c + 1], Yp[min(j + 1, Yp.shape[0] - 1), c + 1] - Ym[min(j + 1, Yp.shape[0] - 1), c + 1])
    return "aft" if w0 <= w1 else "fwd"


def _quad_or_none(q):
    """Drop repeated vertices; a quad with three distinct vertices becomes a triangle (repeated last)."""
    keep = [q[0]]
    for p in q[1:]:
        if np.linalg.norm(p - keep[-1]) > 1e-12 and np.linalg.norm(p - keep[0]) > 1e-12:
            keep.append(p)
    if len(keep) < 3:
        return None
    if len(keep) == 3:
        keep.append(keep[2])
    q = np.array(keep)
    av = 0.5 * np.cross(q[2] - q[0], q[3] - q[1])
    if np.linalg.norm(av) <= 0:
        return None
    return q


def _orient(q, out):
    av = np.cross(q[2] - q[0], q[3] - q[1])
    return q if av @ out >= 0 else q[::-1].copy()


# --------------------------------------------------------------------------------------------
# panel-body quantities and closure checks
# --------------------------------------------------------------------------------------------

def quads_to_tris(q: np.ndarray) -> np.ndarray:
    t1 = q[:, [0, 1, 2]]
    t2 = q[:, [0, 2, 3]]
    t = np.concatenate([t1, t2])
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return t[a > 0]


def body_quantities(body: Body, hull_quads: np.ndarray | None = None) -> dict:
    hq = body.hull() if hull_quads is None else hull_quads
    closed = np.concatenate([hq, body.top])
    tris = quads_to_tris(closed)
    V = divergence_volume(tris)
    area = lambda q: float(np.linalg.norm(0.5 * np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1).sum()) \
        if q.size else 0.0
    S = float(sum(0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in quads_to_tris(hq)))
    return {"V": V, "A_WP": area(body.top), "S": S, "L_wl": body.L_wl, "B_wl": body.B_wl, "T": body.T}


def closure_checks(quads: np.ndarray, L: float) -> dict:
    """X3: open edges and orientation (every directed edge once, every undirected edge twice), the net
    area vector |sum n dS| / S and the smallest panel area / L^2."""
    tris = quads_to_tris(quads)
    pts = tris.reshape(-1, 3)
    key = np.round(pts / (1e-9 * L)).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    F = vid.reshape(-1, 3)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    und = np.sort(e, axis=1)
    sgn = np.where(e[:, 0] < e[:, 1], 1, -1)
    uu, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    bal = np.zeros(uu.shape[0], np.int64)
    np.add.at(bal, inv.ravel(), sgn)
    # a closed oriented surface: every edge used as often in each direction (pinches allowed)
    directed_once = bool(np.all(bal == 0))
    av = 0.5 * np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    S = float(np.linalg.norm(av, axis=1).sum())
    net = float(np.linalg.norm(av.sum(axis=0)) / S)
    amin = float(np.linalg.norm(av, axis=1).min() / L**2)
    even = bool(np.all(cnt % 2 == 0))
    ok = bool(directed_once and even and net <= 1e-6 and amin >= 1e-10)
    return {"edges_even": even, "edge_counts": np.unique(cnt).tolist(), "pinch_edges": int(np.sum(cnt > 2)),
            "orientation_balanced": directed_once, "net_area_vector_over_S": net, "min_area_over_L2": amin,
            "pass": ok}


# --------------------------------------------------------------------------------------------
# transom record and the speed-dependent hull
# --------------------------------------------------------------------------------------------

def section_area_max(body: Body) -> float:
    """A_M: the largest section area of the panel body (columns, trapezoid over rows)."""
    best = 0.0
    for cols, Yp, Ym in zip(body.cols, body.Yp, body.Ym):
        w = np.maximum(Yp - Ym, 0.0)
        a = np.trapezoid(w, body.rows, axis=0)
        best = max(best, float(a.max()))
    return best


def transom_record(body: Body) -> dict | None:
    """Section 1.4 at rest: the stern's aft-facing face from the mesh (A_T projected, B_T at the waterline,
    T_T its lowest point, x_T its aftmost point at the waterline), A_M the largest section area of the panel body, and whether the rule
    applies (A_T/A_M >= 0.005 and B_T >= T_T). The rows it spans carry its face in the panel body."""
    tm = body.transom_mesh
    if tm is None:
        return None
    if tm.get("edge"):
        return {"x_T": tm["x_T"], "B_T": tm["B_T"], "T_T": 0.0, "A_T": 0.0, "A_M": section_area_max(body),
                "A_T_over_A_M": 0.0, "B_T_over_T_T": math.inf, "rule_applies": True, "edge": True,
                "component": 0, "face_rows": []}
    ks = [k for k, f in enumerate(body.aft_faces) if any(x is not None for x in f)]
    fr = [j for j, f in enumerate(body.aft_faces[ks[0]]) if f is not None] if ks else []
    A_M = section_area_max(body)
    return {"x_T": tm["x_T"], "B_T": tm["B_T"], "T_T": tm["T_T"], "A_T": tm["A_T"], "A_M": A_M,
            "A_T_over_A_M": tm["A_T"] / A_M, "B_T_over_T_T": (tm["B_T"] / tm["T_T"]) if tm["T_T"] > 0 else math.inf,
            "rule_applies": bool(tm.get("edge") or (tm["A_T"] / A_M >= 0.005 and tm["B_T"] >= tm["T_T"])),
            "edge": bool(tm.get("edge")),
            "component": ks[0] if ks else None, "face_rows": fr}


def regime(fn_t: float) -> tuple[str, float]:
    if fn_t < 1.0:
        return "wet", 0.0
    if fn_t < 2.5:
        return "transitional", (fn_t - 1.0) / 1.5
    return "dry", 1.0


def closure_patch(body: Body, k: int, ell: float, n_c: int) -> np.ndarray:
    """The cos^2 virtual body behind the aft face of component k, length ell, n_c columns: each face
    row continues aft with Y(s) = Y_face cos^2(pi s / (2 ell)) about the face's center; the row band
    below the lowest face row closes on the keel line extended aft at that row."""
    faces = body.aft_faces[k]
    rows = body.rows
    fr = [j for j, f in enumerate(faces) if f is not None]
    if not fr:
        return np.zeros((0, 4, 3))
    j0 = max(min(fr) - 1, 0)
    s = ell * (np.arange(n_c + 1) / n_c)
    f = np.cos(0.5 * math.pi * s / ell) ** 2
    nr = rows.size
    X = np.zeros((nr, n_c + 1))
    Yp = np.zeros((nr, n_c + 1))
    Ym = np.zeros((nr, n_c + 1))
    for j in range(j0, nr):
        jf = j if faces[j] is not None else min(fr, key=lambda q: abs(q - j))
        xc, ylo, yhi = faces[jf]
        yc = 0.5 * (ylo + yhi)
        X[j] = xc - s
        if faces[j] is None:
            Yp[j] = Ym[j] = yc
        else:
            Yp[j] = yc + (yhi - yc) * f
            Ym[j] = yc + (ylo - yc) * f
    quads = []
    for j in range(j0, nr - 1):
        for c in range(n_c):
            P = lambda jj, cc: np.array([X[jj, cc], Yp[jj, cc], rows[jj]])
            M = lambda jj, cc: np.array([X[jj, cc], Ym[jj, cc], rows[jj]])
            q_p = _quad_or_none(np.array([P(j, c + 1), P(j, c), P(j + 1, c), P(j + 1, c + 1)]))
            q_m = _quad_or_none(np.array([M(j, c + 1), M(j + 1, c + 1), M(j + 1, c), M(j, c)]))
            for q, out in ((q_p, np.array([0, 1.0, 0])), (q_m, np.array([0, -1.0, 0]))):
                if q is not None:
                    quads.append(_orient(q, out))
    return np.array(quads) if quads else np.zeros((0, 4, 3))


def closure_top(body: Body, k: int, ell: float, n_c: int) -> np.ndarray:
    faces = body.aft_faces[k]
    if faces[-1] is None:
        return np.zeros((0, 4, 3))
    xc, ylo, yhi = faces[-1]
    yc = 0.5 * (ylo + yhi)
    s = ell * (np.arange(n_c + 1) / n_c)
    f = np.cos(0.5 * math.pi * s / ell) ** 2
    quads = []
    up = np.array([0, 0, 1.0])
    for c in range(n_c):
        a = [xc - s[c + 1], yc + (ylo - yc) * f[c + 1], 0.0]
        b = [xc - s[c], yc + (ylo - yc) * f[c], 0.0]
        d = [xc - s[c], yc + (yhi - yc) * f[c], 0.0]
        e = [xc - s[c + 1], yc + (yhi - yc) * f[c + 1], 0.0]
        if c == 0:       # the main lid splits the transom edge at its center: hub there
            hub = [xc, yc, 0.0]
            for t in ((hub, d, e), (hub, e, a), (hub, a, b)):
                t = _quad_or_none(np.array([t[0], t[1], t[2], t[2]]))
                if t is not None:
                    quads.append(_orient(t, up))
            continue
        q = _quad_or_none(np.array([a, b, d, e]))
        if q is not None:
            quads.append(_orient(q, up))
    return np.array(quads) if quads else np.zeros((0, 4, 3))


@dataclass
class SpeedBody:
    """The hull panels at one speed: the double-body hull and the wave-problem hull."""
    U: float
    double_hull: np.ndarray
    wave_hull: np.ndarray
    regime: str | None
    weight: float              # blend weight w of the dry solution (1 dry, 0 wet or no rule)
    closure_m: float
    transom: dict | None
    mode: str                  # "none", "small", "wet", "dry"
    top_wave: np.ndarray       # waterplane lid of the wave-problem body (A_W)
    top_double: np.ndarray     # waterplane lid of the double body's hull (closure checks)


def speed_bodies(body: Body, U: float, dx_closure: float) -> list[SpeedBody]:
    """One SpeedBody (or two for the transitional regime: wet then dry) at speed U."""
    tr = transom_record(body)
    lam4 = 0.5 * math.pi * U * U / wc.G
    base = body.hull(faces_aft=False)
    if tr is not None and tr.get("edge"):
        # aft edge: a transom of zero immersion: dry, the free surface leaves the waterline edge.
        # The cos^2 closure of a zero-height face has no panels, so both hulls are the body itself;
        # its footprint (length lambda_T/4 from the edge's corner) still sets the base flow behind
        # the edge
        return [SpeedBody(U, body.hull(), body.hull(), "dry", 1.0, lam4, dict(tr, Fn_T=math.inf), "edge",
                          body.top, body.top)]
    if tr is None or tr["component"] is None:
        return [SpeedBody(U, body.hull(), body.hull(), None, 0.0, 0.0, None, "none", body.top, body.top)]
    k = tr["component"]
    if not tr["rule_applies"]:
        n_c = max(4, int(math.ceil(lam4 / dx_closure)))
        cp = closure_patch(body, k, lam4, n_c)
        hull = np.concatenate([base, cp])
        topw = np.concatenate([body.top, closure_top(body, k, lam4, n_c)])
        return [SpeedBody(U, hull, hull, None, 0.0, lam4, tr, "small", topw, topw)]
    fn_t = U / math.sqrt(wc.G * tr["T_T"]) if tr["T_T"] > 0 else math.inf     # an aft edge is dry
    reg, w = regime(fn_t)
    out = []
    if reg in ("wet", "transitional"):
        ell = max(6.680, 0.5 * math.pi * fn_t**2) * tr["T_T"]
        n_c = max(4, int(math.ceil(ell / dx_closure)))
        cp = closure_patch(body, k, ell, n_c)
        hull = np.concatenate([base, cp])
        topw = np.concatenate([body.top, closure_top(body, k, ell, n_c)])
        out.append(SpeedBody(U, hull, hull, reg, 0.0, ell, dict(tr, Fn_T=fn_t), "wet", topw, topw))
    if reg in ("dry", "transitional"):
        n_c = max(4, int(math.ceil(lam4 / dx_closure)))
        cp = closure_patch(body, k, lam4, n_c)
        out.append(SpeedBody(U, np.concatenate([base, cp]), base, reg, 1.0, lam4, dict(tr, Fn_T=fn_t), "dry",
                             body.top, np.concatenate([body.top, closure_top(body, k, lam4, n_c)])))
    return out


# --------------------------------------------------------------------------------------------
# validity record, refusals and warnings
# --------------------------------------------------------------------------------------------

class Refusal(ValueError):
    """invalid_argument: the hull cannot be paneled (X1-X3)."""


def validity(ing: Ingested, off: Offsets, body: Body, speeds, L_fn: float | None = None) -> dict:
    q = body_quantities(body)
    V_gwn = ing.mesh["V"]
    tr = transom_record(body)
    L_wl = q["L_wl"]
    rec = {"name": ing.name, "panel": q, "mesh": ing.mesh, "V_GWN": V_gwn, "V_panels": q["V"],
           "V_GWN_minus_V_panels_rel": (V_gwn - q["V"]) / V_gwn, "ambiguous_fraction": off.amb_fraction,
           "literal_cull_ambiguous_fraction": ing.literal_amb, "components": len(off.components),
           "max_y_intervals": off.max_intervals, "stations": int(off.stations.size),
           "rows": int(off.rows.size - 1), "culled_triangles": ing.culled_tri, "cap_segments": ing.cap_segments,
           "transom": tr, "aft_waterline_edge": ing.edge, "warnings": [], "refusals": []}
    if off.amb_fraction > 0.01:
        rec["refusals"].append(f"X1: ambiguous inside test: fraction {off.amb_fraction:.4g} > 0.01")
    elif off.amb_fraction > 0.001:
        rec["warnings"].append(f"inside test: ambiguous fraction {off.amb_fraction:.4g}")
    if abs(q["V"] - V_gwn) / V_gwn > 0.01:
        rec["refusals"].append(f"X2: displacement mismatch |V_panels - V_GWN|/V_GWN = "
                               f"{abs(q['V'] - V_gwn) / V_gwn:.4g} > 0.01")
    clo = closure_checks(np.concatenate([body.hull(), body.top]), L_wl or (ing.x_hi - ing.x_lo))
    rec["closure"] = clo
    if not clo["pass"]:
        rec["refusals"].append(f"X3: closure: edges even {clo['edges_even']}, orientation balanced "
                               f"{clo['orientation_balanced']}, |sum n dS|/S {clo['net_area_vector_over_S']:.3g} "
                               f"(1e-6), min area/L^2 {clo['min_area_over_L2']:.3g} (1e-10)")
    multi = len(off.components) > 1 or _multi_interval_share(off) >= 0.05
    if multi:
        rec["warnings"].append("multihull: more than one wet component; interaction from linear theory")
    per = []
    for U in speeds:
        fn = U / math.sqrt(wc.G * (L_fn or L_wl))
        w = []
        if fn > 0.45:
            w.append("Fn > 0.45: linear free-surface theory")
        entry = {"U": U, "Fn": fn, "Fn_wl": U / math.sqrt(wc.G * L_wl), "warnings": w}
        if tr is not None and tr["rule_applies"]:
            fnt = U / math.sqrt(wc.G * tr["T_T"]) if tr["T_T"] > 0 else math.inf
            reg, bw = regime(fnt)
            entry.update({"Fn_T": fnt, "regime": reg, "w": bw})
            if reg == "transitional":
                w.append(f"transom: transitional (Fn_T {fnt:.3g}), wet and dry solutions blended (w {bw:.3g})")
                entry["ell_w"] = max(6.680, 0.5 * math.pi * fnt**2) * tr["T_T"]
            elif reg == "wet":
                w.append("transom: wet; dead-water closure 6.68 T_T from backward-facing-step flow")
                entry["ell_w"] = max(6.680, 0.5 * math.pi * fnt**2) * tr["T_T"]
            if 2.5 <= fnt < 3.5:
                entry["dry_threshold_spread"] = "published dry thresholds 2.4-3.5"
        per.append(entry)
    rec["speeds"] = per
    return rec


def _multi_interval_share(off: Offsets) -> float:
    st = off.stations
    multi = np.zeros(st.size, bool)
    for row in off.scans:
        for i, s in enumerate(row):
            if len(s.intervals) > 1:
                multi[i] = True
    return float(multi.mean())


# --------------------------------------------------------------------------------------------
# meshes of the study hulls
# --------------------------------------------------------------------------------------------

def grid_mesh(X, Yp, Z, close_top=True):
    """Triangles of a symmetric structured half-surface (rows j along z, columns i along x; y >= 0),
    mirrored to y <= 0 with shared y = 0 vertices, closed by a deck lid between the mirrored top rows."""
    nj, ni = X.shape
    tris = []
    for j in range(nj - 1):
        for i in range(ni - 1):
            a = (X[j, i], Yp[j, i], Z[j, i]); b = (X[j, i + 1], Yp[j, i + 1], Z[j, i + 1])
            c = (X[j + 1, i + 1], Yp[j + 1, i + 1], Z[j + 1, i + 1]); d = (X[j + 1, i], Yp[j + 1, i], Z[j + 1, i])
            for t in ((a, b, c), (a, c, d)):
                tris.append(t)
                tris.append(tuple((p[0], -p[1], p[2]) for p in (t[0], t[2], t[1])))
    if close_top:
        j = nj - 1
        for i in range(ni - 1):
            p0 = (X[j, i], Yp[j, i], Z[j, i]); p1 = (X[j, i + 1], Yp[j, i + 1], Z[j, i + 1])
            m0 = (X[j, i], -Yp[j, i], Z[j, i]); m1 = (X[j, i + 1], -Yp[j, i + 1], Z[j, i + 1])
            tris.append((m0, m1, p1))
            tris.append((m0, p1, p0))
    t = np.array(tris, float)
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    t = t[a > 0]
    # orientation: make the volume positive (outward normals)
    if divergence_volume(t) < 0:
        t = t[:, [0, 2, 1]]
    return t


def wigley_mesh(L=100.0, B=10.0, T=6.25, nx=400, nz=100, ext=0.5):
    """The parabolic Wigley Y = (B/2)(1 - (2x/L)^2)(1 - (z/T)^2) below z = 0, wall-sided above to z = ext T,
    closed by a deck lid; keel and ends at y = 0."""
    x = np.linspace(-L / 2, L / 2, nx + 1)
    zb = -T + T * (1 - np.cos(np.linspace(0, 0.5 * math.pi, nz + 1)))      # graded toward z = 0
    za = np.linspace(0, ext * T, max(4, nz // 8) + 1)[1:]
    z = np.concatenate([zb, za])
    Xg, Zg = np.meshgrid(x, z)
    Y = 0.5 * B * (1 - (2 * Xg / L) ** 2) * (1 - (np.minimum(Zg, 0) / T) ** 2)
    return grid_mesh(Xg, Y, Zg)


def wigley_exact(L=100.0, B=10.0, T=6.25):
    """Closed-form V and A_WP; S by Gauss-Legendre (as w7_numbers.py)."""
    V = L * B * T * (2 / 3) * (2 / 3)
    A = L * B * 2 / 3
    h = wc.Hull("w", -L / 2, L / 2, T, B, "wigley")
    S = wc.wetted_area_analytic(h, 800)
    return {"V": V, "A_WP": A, "S": S, "L_wl": L, "B_wl": B, "T": T}
