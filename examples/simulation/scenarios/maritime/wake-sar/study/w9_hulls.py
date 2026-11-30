# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin-ship study hull meshes, their self-checks and the hull predictors (X_mid, P, P_alt).

numpy/scipy FP64 on the host; no GPU.

Hulls (body frame: X bow positive, midship 0, y port, z up from the rest waterline; meters, full scale):

    wigley    the parabolic Wigley (closed form, w0_common.wigley), B/L 0.1, L 100 m
    kcs       the Kelvin benchmark OBJ (w5-kelvin-benchmark/meshes/kcs_nr256.obj; built by
              benchmark_common if missing)
    kvlcc2    the Kelvin benchmark OBJ (report only)
    dtmb5415  the panel_hulls builder (G2000 grid, mirrored, deck lid) scaled by lambda = 24.824
              (L_pp 141.99 m)
    series60  the IIHR half grid (131 stations x 40 girth points), mirrored, deck lid, L_pp 121.92 m
    jbc       the Tokyo 2015 IGES, evaluated here: the 19 bounded surfaces (entity 143) on their rational
              B-spline surfaces (128), trimmed by their parameter-space boundary curves (141/126), and
              the 26 independent untrimmed surfaces (128) that complete the hull; sliced at the mesh rows
              and re-meshed on rows and columns as the benchmark offsets meshes; mm -> model
              L_pp 7.0 m -> full scale 280 m; rest waterline 16.5 m above the base

Every built hull is written twice under w9-study/meshes/: the closed mesh (<name>_closed.obj, with the part
above the waterline where the source has one) and the wave mesh (<name>.obj): the closed mesh clipped at
z = 0 and closed by a lid on z = 0 (the benchmark OBJ convention). S1 is checked on both; S2-S5 on
the wave mesh.

    python w9_hulls.py --out DIR [--hulls ...]      build, check and write meshes.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zipfile
from pathlib import Path

import benchmark_common as bc
import kelvin_a8 as ka8
import numpy as np
import panel_geometry as pg
import panel_hulls as ph
import w0_common as wc
from scipy.interpolate import BSpline

G = wc.G
W9_ROOT = wc.STUDY_DIR.parent / "data" / "output" / "w9-study"
MESH_DIR = W9_ROOT / "meshes"
JBC_ZIP = wc.STUDY_DIR.parent / "data" / "output" / "w9-checker" / "raw" / "jbc_iges" / "JBC_IGES.zip"
DTMB_LAMBDA = ph.DTMB_LAMBDA

# Particulars and the published values of the self-checks (S2 volume, S3 L_wl, S4 waterline
# beam, S5 wetted area); S_cw is the wetted area of the data's C_W normalization, as S/L_pp^2.
HULLS9 = {
    "wigley": {"L_pp": 100.0, "T": 6.25, "S_cw": 0.1488, "volume": 100.0 * 10.0 * 6.25 * 4.0 / 9.0, "L_wl": 100.0, "B": 10.0,
               "S": 1487.906, "Fn_D6": (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)},
    "kcs": {"L_pp": 230.0, "T": 10.8, "S_cw": 0.1781, "volume": 52030.0, "L_wl": 232.5, "B": 32.2, "S": (9424.0, 9530.0),
            "Fn_D6": (0.26,)},
    "kvlcc2": {"L_pp": 320.0, "T": 20.8, "S_cw": None, "volume": 312622.0, "L_wl": 325.5, "B": 58.0, "S": (27194.0,),
               "Fn_D6": (0.142,)},
    "dtmb5415": {"L_pp": 5.72 * DTMB_LAMBDA, "T": 0.248 * DTMB_LAMBDA, "S_cw": 0.1486, "volume": 0.554 * DTMB_LAMBDA**3,
                 "L_wl": 5.726 * DTMB_LAMBDA, "B": 0.768 * DTMB_LAMBDA, "S": (4.861 * DTMB_LAMBDA**2,),
                 "Fn_D6": (0.28,)},
    "series60": {"L_pp": 121.92, "T": 121.92 / 18.75, "S_cw": 0.1705, "volume": 0.60 * 121.92 * (121.92 / 7.5) * (121.92 / 18.75),
                 "L_wl": 1.01675 * 121.92, "B": 121.92 / 7.5, "S": (0.1705 * 121.92**2,), "Fn_D6": (0.316,)},
    "jbc": {"L_pp": 280.0, "S_cw": 0.2494, "volume": 178369.9, "L_wl": 285.0, "B": 45.0, "S": (19556.1,),
            "T": 16.5, "Fn_D6": (0.142,)},
}
JBC_SCALE = 1e-3 * 40.0          # mm (model, 1/40) -> m full scale
JBC_ROWS = 256                   # rows of the JBC re-mesh, as the offsets meshes (N_r 256). The row heights
                                 # are set to the exact binary values -m T/256, so every A8 panel row center
                                 # -(j + 1/2) T/N_z (N_z 16-128) lies exactly on a mesh row and the slicer meets
                                 # only mesh vertices. Otherwise the + and - sheets' edge crossings differ by an
                                 # ulp, and w0_common's row_jumps / obj_half_breadth then report spurious jumps
                                 # (a vertical face counted twice; a duplicate query returning Y = 0)


def wave_mesh_path(name: str) -> Path:
    if name in ("kcs", "kvlcc2"):
        return bc.mesh_path(name)
    return MESH_DIR / f"{name}.obj"


def register_paths() -> None:
    """w0_common.obj_hull reads OBJ_PATHS[name]."""
    for name in HULLS9:
        if name != "wigley":
            wc.OBJ_PATHS[name] = wave_mesh_path(name)


register_paths()


# --------------------------------------------------------------------------------------------
# Mesh utilities
# --------------------------------------------------------------------------------------------

def weld(tri: np.ndarray, tol: float, drop_centerplane: bool = False):
    """(V, F) from a triangle soup, vertices merged on a grid of size tol (exact duplicates and
    round-off neighbors); triangles that collapse are dropped. drop_centerplane: a mirrored half-surface
    grid gives each cell with all corners on y = 0 twice, with opposite orientations; both copies are
    dropped (they cancel; the benchmark offsets meshes drop such cells the same way)."""
    if drop_centerplane:
        tri = tri[~np.all(np.abs(tri[:, :, 1]) <= tol, axis=1)]
    pts = tri.reshape(-1, 3)
    key = np.round(pts / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = pts[first]
    F = inv.reshape(-1, 3)
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V, F[ok]


def write_obj(path: Path, V: np.ndarray, F: np.ndarray, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        handle.write(f"# hull: {note}; body frame, m\n")
        np.savetxt(handle, V, fmt="v %.10f %.10f %.10f")      # exact row heights (-m T/256)
        np.savetxt(handle, F + 1, fmt="f %d %d %d")


def s1_of(tri: np.ndarray, L: float) -> dict:
    """S1 on a soup: welded at 1e-7 L, then benchmark_common.mesh_checks (edges in two triangles, consistent
    orientation, smallest triangle >= 1e-10 L^2, volume > 0)."""
    V, F = weld(tri, 1e-7 * L)
    s1, vol, _ = bc.mesh_checks(V, F, L)
    s1["triangles"] = int(F.shape[0])
    s1["dropped_on_weld"] = int(tri.shape[0] - F.shape[0])
    return s1


def wave_mesh(tri_closed: np.ndarray) -> np.ndarray:
    """The closed mesh clipped at z = 0 and closed by a lid on z = 0 (panel_geometry.clip_and_cap)."""
    if tri_closed[:, :, 2].max() <= 1e-12:
        return tri_closed
    tri_closed = tri_closed.copy()
    span = float(np.ptp(tri_closed[:, :, 0]))
    near = np.abs(tri_closed[:, :, 2]) < 1e-5 * span        # vertices within 1e-5 L of z = 0 snap to it,
    tri_closed[:, :, 2][near] = 0.0                          # so the clip leaves no slivers (S1 area bound)
    out, _ = pg.clip_and_cap(tri_closed, 0.0)
    a = 0.5 * np.linalg.norm(np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0]), axis=1)
    return out[a > 0]


# --------------------------------------------------------------------------------------------
# Series 60 (IIHR grid) and DTMB 5415 (panel_hulls builder)
# --------------------------------------------------------------------------------------------

def series60_closed() -> np.ndarray:
    """IIHR grid: j station (bow to stern), i girth (keel to deck); x/L from the FP aft positive, z/L up from
    the design waterline. Body frame X = (0.5 - x/L) L_pp, z = z/L L_pp; rows i (last = deck), columns j."""
    import csv
    L = HULLS9["series60"]["L_pp"]
    with open(bc.BENCH_DIR / "series60" / "s60_iihr_surface_grid.csv") as handle:
        rows = [(int(r["j_station"]), int(r["i_girth"]), float(r["x_over_L_from_FP_aft"]), float(r["y_over_L"]),
                 float(r["z_over_L_from_WL"])) for r in csv.DictReader(handle)]
    nj = max(r[0] for r in rows) + 1
    ni = max(r[1] for r in rows) + 1
    X = np.zeros((ni, nj)); Y = np.zeros((ni, nj)); Z = np.zeros((ni, nj))
    for j, i, x, y, z in rows:
        X[i, j], Y[i, j], Z[i, j] = (0.5 - x) * L, y * L, z * L
    return pg.grid_mesh(X, np.maximum(Y, 0.0), Z, close_top=False)


def dtmb_closed() -> np.ndarray:
    """panel_hulls.dtmb_mesh without its deck lid, scaled to full scale; the lid is added by
    fill_holes, oriented with the sides (grid_mesh's lid order does not follow the side orientation of
    these grids)."""
    X, Y, Z = ph.dtmb_grid()
    Xb = 0.5 * ph.L_PP["dtmb5415"] - X
    Zb = Z - ph.DTMB_T
    return pg.grid_mesh(Xb[::-1], np.maximum(Y[::-1], 0.0), Zb[::-1], close_top=False) * DTMB_LAMBDA


# --------------------------------------------------------------------------------------------
# IGES (entities 126, 128, 141, 143) and rational B-splines
# --------------------------------------------------------------------------------------------

def iges_read(text: str) -> dict:
    """{DE: (type, form, status, params)} of an IGES file (fixed 80-column records, ',' and ';' delimiters)."""
    lines = text.splitlines()
    dlines = [ln for ln in lines if len(ln) >= 73 and ln[72] == "D"]
    plines = [ln for ln in lines if len(ln) >= 73 and ln[72] == "P"]
    pdata = {}
    for ln in plines:
        de = int(ln[64:72])
        pdata.setdefault(de, []).append(ln[:64])
    ents = {}
    for k in range(0, len(dlines), 2):
        a, b = dlines[k], dlines[k + 1]
        de = 2 * (k // 2) + 1
        etype = int(a[0:8])
        status = a[64:72].strip()
        form = int(b[32:40] or 0)
        raw = "".join(pdata.get(de, [])).split(";")[0]
        toks = [t.strip() for t in raw.split(",")]
        if etype not in (126, 128, 141, 143):
            ents[de] = (etype, form, status, [])
            continue
        vals = [float(t.replace("D", "E")) if t else 0.0 for t in toks[1:]]
        ents[de] = (etype, form, status, vals)
    return ents


class NurbsSurface:
    """IGES entity 128: rational B-spline surface S(u, v) = sum N_i(u) M_j(v) w_ij P_ij / sum N M w."""

    def __init__(self, p):
        K1, K2, M1, M2 = (int(v) for v in p[:4])
        i = 9
        n1, n2 = K1 + 1, K2 + 1
        self.tu = np.array(p[i:i + K1 + M1 + 2]); i += K1 + M1 + 2
        self.tv = np.array(p[i:i + K2 + M2 + 2]); i += K2 + M2 + 2
        w = np.array(p[i:i + n1 * n2]); i += n1 * n2
        P = np.array(p[i:i + 3 * n1 * n2]).reshape(n2, n1, 3); i += 3 * n1 * n2
        self.U0, self.U1, self.V0, self.V1 = p[i:i + 4]
        self.ku, self.kv = M1, M2
        self.w = w.reshape(n2, n1).T                       # (n1, n2): first index varies fastest in IGES
        self.P = np.transpose(P, (1, 0, 2))
        self.wP = self.P * self.w[:, :, None]
        self.bbox = (self.P.reshape(-1, 3).min(0), self.P.reshape(-1, 3).max(0))

    @staticmethod
    def _basis(x, t, k):
        x = np.clip(np.asarray(x, float), t[k], t[-k - 1])
        return BSpline.design_matrix(x, t, k).toarray()

    def grid(self, u, v):
        """(nu, nv, 3) points on the tensor grid u x v."""
        Bu, Bv = self._basis(u, self.tu, self.ku), self._basis(v, self.tv, self.kv)
        num = np.einsum("ai,ijc,bj->abc", Bu, self.wP, Bv)
        den = Bu @ self.w @ Bv.T
        return num / den[:, :, None]

    def points(self, u, v):
        """(n, 3) points at the parameter pairs (u_k, v_k)."""
        Bu, Bv = self._basis(u, self.tu, self.ku), self._basis(v, self.tv, self.kv)
        num = np.einsum("ai,ijc,aj->ac", Bu, self.wP, Bv)
        den = np.einsum("ai,ij,aj->a", Bu, self.w, Bv)
        return num / den[:, None]


class NurbsCurve:
    """IGES entity 126: rational B-spline curve (here the parameter-space trimming curves, z = 0)."""

    def __init__(self, p):
        K, M = int(p[0]), int(p[1])
        i = 6
        self.t = np.array(p[i:i + K + M + 2]); i += K + M + 2
        self.w = np.array(p[i:i + K + 1]); i += K + 1
        self.P = np.array(p[i:i + 3 * (K + 1)]).reshape(K + 1, 3); i += 3 * (K + 1)
        self.V0, self.V1 = p[i:i + 2]
        self.k = M

    def sample(self, n):
        """n points from V0 to V1, denser where the curve has knots (each span gets >= 8 points)."""
        knots = np.unique(self.t[(self.t >= self.V0) & (self.t <= self.V1)])
        knots = np.unique(np.concatenate([[self.V0, self.V1], knots]))
        per = max(8, int(math.ceil(n / max(1, knots.size - 1))))
        s = np.concatenate([np.linspace(a, b, per, endpoint=False) for a, b in zip(knots[:-1], knots[1:])] + [[self.V1]])
        B = NurbsSurface._basis(s, self.t, self.k)
        num = B @ (self.P * self.w[:, None])
        return num / (B @ self.w)[:, None]


def jbc_iges_text() -> str:
    with zipfile.ZipFile(JBC_ZIP) as z:
        name = next(n for n in z.namelist() if n.lower().endswith("jbc.igs"))
        return z.read(name).decode("latin-1")


class TrimmedPatch:
    """A bounded surface (143) with its trimming loops in (u, v), or an untrimmed surface (128)."""

    def __init__(self, ents, de):
        etype, _, _, p = ents[de]
        self.de = de
        self.trimmed = etype == 143
        if self.trimmed:
            sptr, nb = int(p[1]), int(p[2])
            bptrs = [int(v) for v in p[3:3 + nb]]
        else:
            sptr, bptrs = de, []
        self.surface = NurbsSurface(ents[sptr][3])
        self.loops = []
        for b in bptrs:
            q = ents[b][3]
            n = int(q[3])
            i = 4
            loop = []
            for _ in range(n):
                sense, k = int(q[i + 1]), int(q[i + 2])
                pcs = [int(v) for v in q[i + 3:i + 3 + k]]
                i += 3 + k
                for pc in pcs:
                    pts = NurbsCurve(ents[pc][3]).sample(600)[:, :2]
                    loop.append(pts[::-1] if sense == 2 else pts)
            self.loops.append(np.concatenate(loop))
        if self.trimmed:
            self._bin_edges()

    def _bin_edges(self, nbins=512):
        a = np.concatenate([lp for lp in self.loops])
        b = np.concatenate([np.roll(lp, -1, axis=0) for lp in self.loops])
        self.ea, self.eb = a, b
        lo = min(a[:, 1].min(), b[:, 1].min())
        hi = max(a[:, 1].max(), b[:, 1].max())
        self.vlo, self.vhi, self.nb = lo, hi + 1e-12 * max(1.0, abs(hi)), nbins
        w = (self.vhi - self.vlo) / nbins
        b0 = np.clip(((np.minimum(a[:, 1], b[:, 1]) - lo) / w).astype(int), 0, nbins - 1)
        b1 = np.clip(((np.maximum(a[:, 1], b[:, 1]) - lo) / w).astype(int), 0, nbins - 1)
        self.bins = [[] for _ in range(nbins)]
        for e, (p, q) in enumerate(zip(b0, b1)):
            for k in range(p, q + 1):
                self.bins[k].append(e)
        self.bins = [np.array(v, dtype=np.int64) for v in self.bins]

    def inside(self, uv: np.ndarray) -> np.ndarray:
        """Even-odd test of (u, v) points against the trimming loops (loop edges binned in v)."""
        if not self.trimmed:
            return np.ones(uv.shape[0], bool)
        res = np.zeros(uv.shape[0], bool)
        v = uv[:, 1]
        ok = (v >= self.vlo) & (v < self.vhi)
        ib = np.where(ok, ((v - self.vlo) / (self.vhi - self.vlo) * self.nb).astype(int), -1)
        for k in np.unique(ib[ok]):
            pts = np.nonzero(ib == k)[0]
            E = self.bins[k]
            if E.size == 0:
                continue
            a, b = self.ea[E], self.eb[E]
            pu, pv = uv[pts, 0:1], uv[pts, 1:2]
            cond = (a[None, :, 1] > pv) != (b[None, :, 1] > pv)
            with np.errstate(divide="ignore", invalid="ignore"):
                xc = a[None, :, 0] + (pv - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / (b[None, :, 1] - a[None, :, 1])
            res[pts] = np.count_nonzero(cond & (pu < xc), axis=1) % 2 == 1
        return res


def jbc_patches():
    """The IGES entities, the bounded surfaces (143) and the independent untrimmed surfaces (128 whose
    subordinate switch is 00). The JBC hull is both: 19 bounded and 26 untrimmed surfaces."""
    ents = iges_read(jbc_iges_text())
    bounded = sorted(de for de, e in ents.items() if e[0] == 143)
    used = {int(ents[de][3][1]) for de in bounded}
    free = sorted(de for de, e in ents.items() if e[0] == 128 and de not in used and e[2][2:4] == "00")
    return ents, bounded, free


def _arc_params(s: NurbsSurface, h: float, nmax: int = 4000):
    """Parameter samples along u and v spaced about h in arc length (the mean of the coarse grid's
    cumulative chord length), at least 8 intervals."""
    uc = np.linspace(s.U0, s.U1, 101)
    vc = np.linspace(s.V0, s.V1, 101)
    P = s.grid(uc, vc)
    out = []
    for axis, pc in ((0, uc), (1, vc)):
        d = np.linalg.norm(np.diff(P, axis=axis), axis=2)
        cum = np.concatenate([[0.0], np.cumsum(d.mean(axis=1 - axis))])
        n = int(np.clip(math.ceil(d.sum(axis=axis).max() / h), 8, nmax))
        out.append(np.interp(np.linspace(0.0, cum[-1], n + 1), cum, pc) if cum[-1] > 0 else np.linspace(pc[0], pc[-1], n + 1))
    return out


def slice_patch(tp: TrimmedPatch, z_rows: np.ndarray, h: float, chunk: int = 1_000_000):
    """Exact-trim slices of one patch at heights z_rows: the patch is tessellated on an arc-length grid of
    step about h (flat triangles; chordal error ~ h^2 curvature / 8), each triangle crossing a row gives a
    segment, and each segment is clipped to the trimming loops in (u, v) by bisection (2^-30 of its length).
    Returns (row, x1, y1, x2, y2) and the grid size."""
    s = tp.surface
    if s.bbox[1][2] < z_rows[0] or s.bbox[0][2] > z_rows[-1]:
        return np.zeros((0, 5)), (0, 0)
    u, v = _arc_params(s, h)
    P = s.grid(u, v)
    nu, nv = u.size, v.size
    Pf = P.reshape(-1, 3)
    UV = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
    i, k = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    i, k = i.ravel(), k.ravel()
    idx = lambda a, b: a * nv + b                                        # noqa: E731
    tri = np.concatenate([np.stack([idx(i, k), idx(i + 1, k), idx(i + 1, k + 1)], 1),
                          np.stack([idx(i, k), idx(i + 1, k + 1), idx(i, k + 1)], 1)])
    zt = Pf[tri, 2]
    jlo = np.searchsorted(z_rows, zt.min(1), "left")
    jhi = np.searchsorted(z_rows, zt.max(1), "left")
    cnt = jhi - jlo
    sel = np.nonzero(cnt > 0)[0]
    tid = np.repeat(sel, cnt[sel])
    row = jlo[tid] + (np.arange(tid.size) - np.repeat(np.cumsum(cnt[sel]) - cnt[sel], cnt[sel]))
    out = []
    for c0 in range(0, tid.size, chunk):
        t_, r_ = tid[c0:c0 + chunk], row[c0:c0 + chunk]
        A, Q = Pf[tri[t_]], UV[tri[t_]]
        sg = A[:, :, 2] - z_rows[r_][:, None]
        above = sg > 0
        pts = np.zeros((t_.size, 3, 3))
        uvs = np.zeros((t_.size, 3, 2))
        cross = np.zeros((t_.size, 3), bool)
        for e, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
            cross[:, e] = above[:, a] != above[:, b]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(cross[:, e], sg[:, a] / (sg[:, a] - sg[:, b]), 0.0)
            pts[:, e] = A[:, a] + t[:, None] * (A[:, b] - A[:, a])
            uvs[:, e] = Q[:, a] + t[:, None] * (Q[:, b] - Q[:, a])
        order = np.argsort(~cross, axis=1, kind="stable")[:, :2]
        n = np.arange(t_.size)
        p1, p2 = pts[n, order[:, 0]], pts[n, order[:, 1]]
        q1, q2 = uvs[n, order[:, 0]], uvs[n, order[:, 1]]
        if tp.trimmed:
            in1, in2 = tp.inside(q1), tp.inside(q2)
            keep = in1 | in2
            one = in1 ^ in2
            if np.any(one):
                anc_p = np.where(in1[one, None], p1[one], p2[one])
                oth_p = np.where(in1[one, None], p2[one], p1[one])
                anc_q = np.where(in1[one, None], q1[one], q2[one])
                oth_q = np.where(in1[one, None], q2[one], q1[one])
                lo = np.zeros(anc_p.shape[0])
                hi = np.ones(anc_p.shape[0])
                for _ in range(30):
                    m = 0.5 * (lo + hi)
                    ins = tp.inside(anc_q + m[:, None] * (oth_q - anc_q))
                    lo = np.where(ins, m, lo)
                    hi = np.where(ins, hi, m)
                cut = anc_p + lo[:, None] * (oth_p - anc_p)
                p1[one], p2[one] = anc_p, cut
            p1, p2, r_ = p1[keep], p2[keep], r_[keep]
        out.append(np.stack([r_, p1[:, 0], p1[:, 1], p2[:, 0], p2[:, 1]], 1))
    return (np.concatenate(out) if out else np.zeros((0, 5))), (nu, nv)


def jbc_slices(n_rows: int = JBC_ROWS, h: float = 2.0):
    """Row heights (model mm above the base; row 0 at 1e-6 T above the flat bottom) and the trimmed slice
    segments of every JBC surface (both sides; model mm)."""
    ents, bounded, free = jbc_patches()
    T = HULLS9["jbc"]["T"] / JBC_SCALE
    z_rows = np.linspace(0.0, T, n_rows + 1)
    z_rows[0] = 1e-6 * T
    segs, grids = [], {}
    for de in bounded + free:
        tp = TrimmedPatch(ents, de)
        sg, g = slice_patch(tp, z_rows, h)
        grids[de] = {"kind": 143 if tp.trimmed else 128, "grid": list(g), "segments": int(sg.shape[0])}
        segs.append(sg)
    return z_rows, np.concatenate(segs), {"bounded": len(bounded), "untrimmed": len(free), "patches": grids,
                                          "h_mm": h, "rows": n_rows}


# --------------------------------------------------------------------------------------------
# Rows to a closed mesh (the benchmark offsets-mesh layout: shared columns, +Y and -Y sheets that
# share their Y = 0 vertices, lids on the bottom and top rows; ends with Y > 0 closed by planar
# faces)
# --------------------------------------------------------------------------------------------

def _cluster(x: np.ndarray, tol: float):
    """Representatives of x clustered from the smallest value: each cluster spans at most tol and is
    represented by its first (smallest) member, so successive representatives are more than tol apart
    (columns closer than 2e-6 L would again give w0_common.row_jumps overlapping jump windows)."""
    xs = np.sort(x)
    reps = [float(xs[0])]
    for v in xs[1:]:
        if v - reps[-1] > tol:
            reps.append(float(v))
    return np.array(reps)


def rows_to_mesh(z_rows: np.ndarray, segs: np.ndarray, col_step: float, tol_x: float, tol_y: float,
                 tol_end: float = 1e-5):
    """Closed triangle mesh from per-row slice segments (row, x1, y1, x2, y2), body frame. Each row is one
    interval [a_j, f_j] (the x extent of its segments) with Y_j(x) = max |y| of the segments covering x
    (the half-breadth envelope, as w0_common.obj_half_breadth); columns: a uniform grid of step col_step and
    every row end (clustered at tol_x). The end values Y_j(a_j), Y_j(f_j) are the largest |y| of the
    segment ends within tol_end of the row's end (a face gives its half-width; a rounded stem gives ~0);
    values below tol_y are zero. Returns (V, F, info)."""
    n1 = z_rows.size
    r = segs[:, 0].astype(int)
    xl = np.minimum(segs[:, 1], segs[:, 3])
    xh = np.maximum(segs[:, 1], segs[:, 3])
    a = np.array([xl[r == j].min() for j in range(n1)])
    f = np.array([xh[r == j].max() for j in range(n1)])
    reps = _cluster(np.concatenate([a, f]), tol_x)
    base = np.arange(a.min(), f.max(), col_step)
    base = base[np.min(np.abs(base[:, None] - reps[None, :]), axis=1) > 0.5 * col_step]
    colx = np.unique(np.concatenate([base, reps]))
    ia = np.array([int(np.argmin(np.abs(colx - v))) for v in a])
    if_ = np.array([int(np.argmin(np.abs(colx - v))) for v in f])
    C = colx.size
    Y = np.zeros((n1, C))
    inside = np.zeros((n1, C), bool)
    gaps, gap_max = 0, 0.0
    for j in range(n1):
        m = r == j
        x1, y1, x2, y2 = segs[m, 1], np.abs(segs[m, 2]), segs[m, 3], np.abs(segs[m, 4])
        lo, hi = np.minimum(x1, x2), np.maximum(x1, x2)
        c0 = np.searchsorted(colx, lo, "left")
        c1 = np.searchsorted(colx, hi, "right")
        cnt = c1 - c0
        s = np.nonzero(cnt > 0)[0]
        sid = np.repeat(s, cnt[s])
        cid = c0[sid] + (np.arange(sid.size) - np.repeat(np.cumsum(cnt[s]) - cnt[s], cnt[s]))
        dx = x2[sid] - x1[sid]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(np.abs(dx) > 1e-12, (colx[cid] - x1[sid]) / dx, 0.0)
        yv = np.where(np.abs(dx) > 1e-12, y1[sid] + t * (y2[sid] - y1[sid]), np.maximum(y1[sid], y2[sid]))
        row = np.full(C, -1.0)
        np.maximum.at(row, cid, yv)
        inside[j, ia[j]:if_[j] + 1] = True
        cov = row >= 0
        ends = np.zeros(C, bool)
        ends[[ia[j], if_[j]]] = True
        miss = inside[j] & ~cov & ~ends
        if np.any(miss):
            gaps += int(miss.sum())
            gap_max = max(gap_max, float(np.max(np.diff(colx)[np.clip(np.nonzero(miss)[0], 0, C - 2)])))
            ok = inside[j] & cov
            row[miss] = np.interp(colx[miss], colx[ok], row[ok])
        ex = np.concatenate([x1, x2])
        ey = np.concatenate([y1, y2])
        row[ia[j]] = ey[ex <= a[j] + tol_end].max()
        row[if_[j]] = ey[ex >= f[j] - tol_end].max()
        row = np.where(inside[j], np.maximum(row, 0.0), 0.0)
        row[row < tol_y] = 0.0
        Y[j] = row
    V, F = _assemble(colx, z_rows, Y, inside)
    F, filled = fill_holes(V, F)
    info = {"rows": int(n1), "columns": int(C), "column_step_m": col_step, "gap_columns_filled": gaps,
            "gap_max_m": gap_max, "end_faces_filled": filled,
            "aft_end_Y_positive_rows": int(np.count_nonzero(Y[np.arange(n1), ia] > 0)),
            "fwd_end_Y_positive_rows": int(np.count_nonzero(Y[np.arange(n1), if_] > 0))}
    return V, F, info


def _assemble(colx, z, Y, inside):
    n1, C = Y.shape
    nv = n1 * C
    vid_p = np.arange(nv).reshape(n1, C)
    vid_m = np.where(Y > 0.0, nv + vid_p, vid_p)
    XX, ZZ = np.meshgrid(colx, z)
    verts = np.concatenate([np.stack([XX.ravel(), Y.ravel(), ZZ.ravel()], 1),
                            np.stack([XX.ravel(), -Y.ravel(), ZZ.ravel()], 1)])
    seg_in = inside[:, :-1] & inside[:, 1:]
    j, k = np.nonzero(seg_in[:-1] | seg_in[1:])
    zero = Y == 0.0
    faces = []
    for tri_p, tri_m in ((((0, 0), (1, 1), (0, 1)), ((0, 0), (0, 1), (1, 1))),
                         (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (1, 0)))):
        allzero = np.ones(j.size, bool)
        for dj, dk in tri_p:
            allzero &= zero[j + dj, k + dk]
        keep = ~allzero
        faces.append(np.stack([vid_p[j[keep] + dj, k[keep] + dk] for dj, dk in tri_p], 1))
        faces.append(np.stack([vid_m[j[keep] + dj, k[keep] + dk] for dj, dk in tri_m], 1))
    for row, up in ((0, False), (n1 - 1, True)):
        kk = np.nonzero((Y[row, :-1] > 0) | (Y[row, 1:] > 0))[0]
        mk, mk1, pk, pk1 = vid_m[row, kk], vid_m[row, kk + 1], vid_p[row, kk], vid_p[row, kk + 1]
        t1 = np.stack([mk, mk1, pk1], 1) if up else np.stack([mk, pk1, mk1], 1)
        t2 = np.stack([mk, pk1, pk], 1) if up else np.stack([mk, pk, pk1], 1)
        faces.append(t1[Y[row, kk + 1] > 0])
        faces.append(t2[Y[row, kk] > 0])
    F = np.concatenate([f for f in faces if f.size])
    used, inv = np.unique(F, return_inverse=True)
    return verts[used], inv.reshape(F.shape)


def _ear_clip(P2: np.ndarray):
    idx = list(range(P2.shape[0]))
    scale = float(np.ptp(P2, axis=0).max()) ** 2
    eps = 1e-14 * scale
    tris = []
    while len(idx) > 3:
        best = None
        n = len(idx)
        for t in range(n):
            i0, i1, i2 = idx[t - 1], idx[t], idx[(t + 1) % n]
            a, b, c = P2[i0], P2[i1], P2[i2]
            cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cr <= eps:
                continue
            others = np.array([q for q in idx if q not in (i0, i1, i2)])
            if others.size:
                p = P2[others]
                d1 = (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])
                d2 = (c[0] - b[0]) * (p[:, 1] - b[1]) - (c[1] - b[1]) * (p[:, 0] - b[0])
                d3 = (a[0] - c[0]) * (p[:, 1] - c[1]) - (a[1] - c[1]) * (p[:, 0] - c[0])
                if np.any((d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps)):
                    continue
            best = t
            break
        if best is None:
            raise RuntimeError("ear clipping found no ear (non-simple boundary loop)")
        tris.append((idx[best - 1], idx[best], idx[(best + 1) % len(idx)]))
        idx.pop(best)
    tris.append(tuple(idx))
    return tris


def boundary_loops(F: np.ndarray):
    """Loops of the boundary edges (edges in one triangle), in the order a filling surface must use."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = e[:, 0].astype(np.int64) * (F.max() + 1) + e[:, 1]
    rkey = e[:, 1].astype(np.int64) * (F.max() + 1) + e[:, 0]
    bnd = e[~np.isin(key, rkey)]
    succ = {}
    for a, b in bnd:
        if int(b) in succ:
            raise RuntimeError("non-manifold boundary vertex")
        succ[int(b)] = int(a)
    loops = []
    while succ:
        start = next(iter(succ))
        loop = [start]
        nxt = succ.pop(start)
        while nxt != start:
            loop.append(nxt)
            nxt = succ.pop(nxt)
        loops.append(loop)
    return loops


def fill_holes(V: np.ndarray, F: np.ndarray):
    """Close every boundary loop by ear clipping in its best-fit plane (Newell normal)."""
    loops = boundary_loops(F)
    extra = []
    for loop in loops:
        P = V[loop]
        nrm = np.zeros(3)
        for i in range(len(loop)):
            p, q = P[i], P[(i + 1) % len(loop)]
            nrm += np.array([(p[1] - q[1]) * (p[2] + q[2]), (p[2] - q[2]) * (p[0] + q[0]), (p[0] - q[0]) * (p[1] + q[1])])
        nrm /= np.linalg.norm(nrm)
        e1 = np.cross(nrm, [1.0, 0.0, 0.0] if abs(nrm[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        P2 = np.stack([(P - P[0]) @ e1, (P - P[0]) @ e2], 1)
        for t in _ear_clip(P2):
            extra.append([loop[t[0]], loop[t[1]], loop[t[2]]])
    if extra:
        F = np.concatenate([F, np.array(extra)])
    return F, {"loops": len(loops), "loop_sizes": sorted(len(l) for l in loops)[-6:], "triangles": len(extra)}


def jbc_mesh():
    """JBC below the rest waterline: slices of the IGES surfaces at 257 rows, re-meshed (body frame, m)."""
    t0 = time.time()
    z_rows, segs, sinfo = jbc_slices()
    T = HULLS9["jbc"]["T"]
    zb = -T + np.arange(z_rows.size) * (T / (z_rows.size - 1))     # exact: -m T/256 (T = 16.5 = 33/2)
    sb = segs.copy()
    sb[:, 1:] *= JBC_SCALE
    V, F, minfo = rows_to_mesh(zb, sb, col_step=HULLS9["jbc"]["L_pp"] / 400, tol_x=1e-2, tol_y=1e-4 * HULLS9["jbc"]["B"])
    minfo.update(sinfo)
    minfo["seconds"] = time.time() - t0
    return V, F, minfo


# --------------------------------------------------------------------------------------------
# Build, self-checks and predictors
# --------------------------------------------------------------------------------------------

def _close_and_check(V, F, L):
    s1, _, _ = bc.mesh_checks(V, F, L)
    filled = None
    if not s1["edges_used_twice"]:
        F, filled = fill_holes(V, F)
        s1, _, _ = bc.mesh_checks(V, F, L)
    s1["holes_filled"] = filled
    s1["triangles"] = int(F.shape[0])
    return V, F, s1


def build(name: str) -> dict:
    """Builds the hull's meshes (where this study builds them), writes OBJs, returns S1 records."""
    hp = HULLS9[name]
    L = hp["L_pp"]
    rec = {"name": name}
    t0 = time.time()
    if name == "wigley":
        rec["source"] = "closed form (w0_common.wigley); no mesh used by the thin-ship source"
        return rec
    if name in ("kcs", "kvlcc2"):
        path = bc.mesh_path(name)
        if not path.exists():
            V, F, info = bc.build_mesh(name)
            bc.write_obj(path, V, F)
            rec["rebuilt"] = info
        tri = wc.load_obj_triangles(path)
        V, F = weld(tri, 1e-7 * L)
        rec["source"] = f"Kelvin benchmark OBJ {path.name}"
        _, _, rec["S1_wave"] = _close_and_check(V, F, L)
    else:
        if name == "jbc":
            V, F, info = jbc_mesh()
            rec["build"] = info
            V, F, s1 = _close_and_check(V, F, L)
            rec["S1_closed"] = s1
            rec["closed_is_wave_mesh"] = True
        else:
            closed = series60_closed() if name == "series60" else dtmb_closed()
            Vc, Fc = weld(closed, 1e-7 * L, drop_centerplane=True)
            Vc, Fc, rec["S1_closed"] = _close_and_check(Vc, Fc, L)
            write_obj(MESH_DIR / f"{name}_closed.obj", Vc, Fc, f"{name}, closed (deck lid)")
            V, F = weld(wave_mesh(Vc[Fc]), 1e-7 * L)
            V, F, _ = _close_and_check(V, F, L)
        rec["S1_wave"] = bc.mesh_checks(V, F, L)[0]
        path = wave_mesh_path(name)
        write_obj(path, V, F, f"{name}, below the rest waterline, lid on z = 0")
        rec["source"] = {"series60": "IIHR grid s60_iihr_surface_grid.csv (131 x 40), mirrored, deck lid",
                         "dtmb5415": f"G2000 grid (panel_hulls builder) x lambda {DTMB_LAMBDA}",
                         "jbc": "Tokyo 2015 jbc.igs, 45 surfaces sliced and re-meshed"}[name]
    path = wave_mesh_path(name)
    rec["wave_mesh"] = str(path.relative_to(wc.REPOSITORY_ROOT))
    rec["wave_mesh_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    rec["build_seconds"] = time.time() - t0
    return rec


def hull(name: str, cache_dir: Path) -> wc.Hull:
    if name == "wigley":
        return wc.wigley(100.0)
    return wc.obj_hull(name, cache_dir)


def x_mid_of(h: wc.Hull) -> float:
    """X_mid: the midpoint of the waterline length (w0_common.waterline_length)."""
    if h.kind != "obj":
        return 0.5 * (h.x_min + h.x_max)
    xb = wc.slice_breaks(h, -1e-4 * h.T)
    return float(0.5 * (xb.max() + xb.min()))


def afterbody_slope(h: wc.Hull, x_mid: float, rows: int = 64) -> dict:
    """P: kelvin_a8.validity_of's rms |dY/dX| (64 rows, intervals between the slice's
    breakpoints, |slope| <= 1, weighted by the interval length where wet) restricted to X < x_mid (each
    interval weighted by its part aft of x_mid)."""
    zs = -(np.arange(rows) + 0.5) * h.T / rows
    d = 1e-6 * h.L
    s2 = w_tot = 0.0
    for z in zs:
        xb = wc.slice_breaks(h, z) if h.kind == "obj" else np.linspace(h.x_min, h.x_max, 4097)
        if xb.size < 2:
            continue
        yp = h.half_breadth(xb + d, np.full_like(xb, z))
        ym = h.half_breadth(xb - d, np.full_like(xb, z))
        dx = np.diff(xb)
        slope = (ym[1:] - yp[:-1]) / dx
        wet = (yp[:-1] > 0) | (ym[1:] > 0)
        w = np.clip(np.minimum(xb[1:], x_mid) - xb[:-1], 0.0, None)
        sel = wet & (np.abs(slope) <= 1.0) & (w > 0)
        s2 += float(np.sum(slope[sel] ** 2 * w[sel]))
        w_tot += float(np.sum(w[sel]))
    return math.sqrt(s2 / w_tot)


def prismatic_aft(name: str, h: wc.Hull, V: np.ndarray | None, F: np.ndarray | None, x_mid: float, L_wl: float):
    """P_alt = C_PA = V(X < X_mid) / (A_M L_wl / 2); A_M the largest section area (kelvin_a8.validity_of's
    A_M, 401 sections). V(X < X_mid) from the wave mesh clipped at X = X_mid (exact for the mesh); the
    Wigley's from the closed form (2/9 L B T)."""
    xs = np.linspace(h.x_min, h.x_max, 401)
    A_M = max(ka8.section_area(h, x)[0] for x in xs)
    if name == "wigley":
        V_aft = 2.0 / 9.0 * h.L * h.B * h.T
    else:
        tri = V[F][:, :, [1, 2, 0]]                  # (y, z, x): a rotation, so the signed volume is kept
        V_aft = pg.divergence_volume(pg.clip_and_cap(tri, x_mid)[0])
    return {"P_alt_C_PA": V_aft / (A_M * 0.5 * L_wl), "V_aft_m3": V_aft, "A_M_m2": A_M}


def hull_record(name: str, cache_dir: Path, fns) -> dict:
    """S2-S5, X_mid, P, P_alt and the A8 validity record (D6) of one hull."""
    hp = HULLS9[name]
    L = hp["L_pp"]
    h = hull(name, cache_dir)
    rec = {}
    if name == "wigley":
        V = F = None
        vol = hp["volume"]
        L_wl = h.L
        S = wc.wetted_area_analytic(h, 800)
    else:
        tri = wc.load_obj_triangles(wave_mesh_path(name))
        V, F = weld(tri, 1e-7 * L)
        vol = pg.divergence_volume(V[F])
        L_wl = wc.waterline_length(h)
        S = h.wetted_area
    pub_S = hp["S"] if isinstance(hp["S"], tuple) else (hp["S"],)
    rel_S = min(((S - s) / s for s in pub_S), key=abs)
    rec["S2"] = {"volume_m3": vol, "published_m3": hp["volume"], "rel": vol / hp["volume"] - 1,
                 "pass": abs(vol / hp["volume"] - 1) <= 0.01}
    rec["S3"] = {"L_wl_m": L_wl, "published_m": hp["L_wl"], "rel": L_wl / hp["L_wl"] - 1,
                 "pass": abs(L_wl / hp["L_wl"] - 1) <= 0.01}
    rec["S4"] = {"B_m": h.B, "published_m": hp["B"], "rel": h.B / hp["B"] - 1, "pass": abs(h.B / hp["B"] - 1) <= 0.01}
    rec["S5"] = {"S_m2": S, "published_m2": pub_S, "rel": rel_S, "pass": abs(rel_S) <= 0.03}
    rec["T_panel_m"] = h.T
    rec["x_range_m"] = [h.x_min, h.x_max]
    rec["C_B_on_Lpp_B_T"] = vol / (L * hp["B"] * hp["T"])
    x_mid = x_mid_of(h)
    rec["X_mid_m"] = x_mid
    rec["X_mid_over_Lpp"] = x_mid / L
    rec["P"] = afterbody_slope(h, x_mid)
    rec["rms_dYdx_full_check"] = afterbody_slope(h, math.inf)
    if name == "wigley":
        closed = (h.B / h.L) * 4.0 / math.sqrt(12.0) * math.sqrt(8.0 / 15.0)
        rec["P_closed_form"] = closed
        rec["P_closed_form_rel"] = rec["P"] / closed - 1
        rec["P_closed_form_pass"] = abs(rec["P"] / closed - 1) <= 0.01
    rec.update(prismatic_aft(name, h, V, F, x_mid, L_wl))
    speeds = [fn * math.sqrt(G * L) for fn in fns]
    rec["D6"] = ka8.validity_of(h, speeds, L_ref=L)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hulls", nargs="+", default=list(HULLS9))
    ap.add_argument("--cache", default=str(W9_ROOT / "cache"))
    a = ap.parse_args()
    cache = Path(a.cache)
    out = {}
    for name in a.hulls:
        rec = build(name)
        c = cache / f"hull_{name}.npz"
        if c.exists():
            c.unlink()
        rec.update(hull_record(name, cache, HULLS9[name]["Fn_D6"]))
        out[name] = rec
        print(name, json.dumps({k: v for k, v in rec.items() if k not in ("D6", "build")}, default=str), flush=True)
        print("  D6", {k: v for k, v in rec["D6"].items() if k != "speeds"}, flush=True)
        if "build" in rec:
            print("  build", {k: v for k, v in rec["build"].items() if k != "patches"}, flush=True)
    wc.write_json(MESH_DIR / f"meshes_{'_'.join(a.hulls)}.json", out)


if __name__ == "__main__":
    main()
