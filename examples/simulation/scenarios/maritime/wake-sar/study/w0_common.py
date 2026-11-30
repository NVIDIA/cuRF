# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the Kelvin wake study (numpy FP64 on the host; nothing here touches the GPU).

This module holds:
  - constants (g = 9.80665, rho = 1025) and paths;
  - the hulls: the parabolic Wigley and Wigley I (closed forms) and the review hull (the
    container feeder of the maritime examples), whose half-breadth Y(x, z) is sampled from the
    closed OBJ mesh at its rest waterline;
  - the panel discretization m_ij = (U / 2 pi) dz [Y(x_i + dx/2, z_j) - Y(x_i - dx/2, z_j)];
  - the Kochin function H(kappa, q) = sum_p m_p exp(kappa z_p) exp(-i q x_p) of panels and of the
    continuous hulls, the far-field amplitude, Michell's resistance in both forms and f_drop;
  - output helpers (JSON, CSV, a minimal SVG line plot: the container has no matplotlib).

Body frame: x bow, y port, z up, origin on the rest waterline at midship (the panel grid spans the
hull's own underwater x range). Ship frame for the steady field: X = x - U t, waves at X < 0.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = STUDY_DIR / "reference"
OUTPUT_ROOT = STUDY_DIR.parent / "data" / "output" / "w0-kelvin"
REPOSITORY_ROOT = STUDY_DIR.parents[5]
# The review hull: the container feeder (examples/simulation/assets/feeder) of the maritime
# examples. Results quoted from earlier runs of this study on three hulls that are
# not distributed (reference/README.md lists them) are not reproduced by these tables.
OBJ_PATHS = {
    "fdr": REPOSITORY_ROOT / "examples" / "simulation" / "assets" / "feeder" / "feeder.obj",
}

G = 9.80665            # curf::kStandardGravity
RHO = 1025.0           # kg m^-3
K_UPPER = 2.0 * math.pi / 0.15   # KHCC breaking scale, the f_drop upper cut
KMAX_CASES = {"pi/0.5": math.pi / 0.5, "pi/2": math.pi / 2.0, "unlimited": math.inf}
# m/s: Fn 0.26 and 0.39 on L_wl 24.36 m, the speeds of the review campaign (config/cases.yaml)
REVIEW_SPEEDS = {"fdr": (7.0, 9.0)}
# Coefficients [c0, a, b, c] of the panel-count rule the wake model ships
# (src/simulation/wake/kelvin/discretization.cpp, before its one-octave N_z margin):
# log2 N = ceil(c0 + a log2(L k0) + b log2(T k0) + c log2(k_max / k0)). The rule was fitted by
# kelvin_spectral.py's rule2 item over the parabolic Wigley and three earlier review hulls
# (81.2 m, 147.2 m and 366 m long) whose meshes are not distributed, so that fit cannot be
# regenerated from the repository; the coefficients are kept here as the record.
SHIPPED_PANEL_RULE = {
    "Nx": (0.735051599039903, 1.3577548563786623, -0.3509416274192164, 0.2612430736216086),
    "Nz": (-2.222022741519888, 0.9396229904998274, -0.0480913034225536, 0.8934860016700276),
}
WIGLEY_FN = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)

# Run GPU (nvidia-smi --query-gpu=name inside the container: "NVIDIA H100 NVL").
# Datasheet peaks per GPU (NVIDIA H100 NVL product brief): FP32 60 TFLOPS, FP64 30 TFLOPS,
# HBM3 3.9 TB/s, 94 GB. The datasheet gives FP64 = FP32 / 2, so the cost model uses that ratio.
GPU = {"name": "NVIDIA H100 NVL", "fp32_flops": 60e12, "fp64_flops": 30e12, "bandwidth_bps": 3.9e12,
       "memory_bytes": 95830 * 2**20}


def k0_of(U: float) -> float:
    return G / (U * U)


# --------------------------------------------------------------------------------------------
# Hulls
# --------------------------------------------------------------------------------------------

@dataclass
class Hull:
    """A hull's underwater half-breadth. x_min..x_max and T span the panel grid."""
    name: str
    x_min: float
    x_max: float
    T: float
    B: float                       # maximum breadth at the waterline (2 max Y(x, 0))
    kind: str                      # "wigley", "wigley1" or "obj"
    _obj_cache: dict = field(default_factory=dict, repr=False)
    tri_xz: np.ndarray | None = field(default=None, repr=False)   # (n, 3, 3) underwater triangles
    wetted_area: float | None = None

    @property
    def L(self) -> float:
        return self.x_max - self.x_min

    def half_breadth(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Y(x, z) >= 0 on the broadcast of x and z (z <= 0), zero outside the hull."""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        if self.kind == "wigley":
            X = 2.0 * x / self.L
            Z = z / self.T
            Y = 0.5 * self.B * (1.0 - X * X) * (1.0 - Z * Z)
        elif self.kind == "wigley_trunc":
            X = x / self.x_max                     # the parent hull spans [-x_max, x_max]
            Z = z / self.T
            Y = 0.5 * self.B * (1.0 - X * X) * (1.0 - Z * Z)
            inside = (x >= self.x_min) & (x <= self.x_max) & (Z >= -1.0) & (Z <= 0.0)
            return np.where(inside, Y, 0.0)
        elif self.kind == "wigley1":
            X = 2.0 * x / self.L
            Z = z / self.T
            Y = 0.5 * self.B * ((1 - Z**2) * (1 - X**2) * (1 + 0.2 * X**2) + Z**2 * (1 - Z**8) * (1 - X**2) ** 4)
        else:
            return obj_half_breadth(self, x, z)
        inside = (np.abs(X) <= 1.0) & (Z >= -1.0) & (Z <= 0.0)
        return np.where(inside, Y, 0.0)


def wigley(L: float = 100.0) -> Hull:
    """The parabolic (ITTC cooperative) Wigley: B/L = 0.1, T/L = 0.0625."""
    return Hull("wigley", -L / 2, L / 2, 0.0625 * L, 0.1 * L, "wigley")


def wigley_truncated(L: float = 100.0, x_t: float = -25.0) -> Hull:
    """The parabolic Wigley truncated at a transom x_t (reference/transom_wigley_michell.json)."""
    return Hull("wigley_trunc", x_t, L / 2, 0.0625 * L, 0.1 * L, "wigley_trunc")


def wigley_one(L: float = 60.0) -> Hull:
    """Wigley I, B/L = 0.1, T/L = 0.0625."""
    return Hull("wigley_I", -L / 2, L / 2, 0.0625 * L, 0.1 * L, "wigley1")


def load_obj_triangles(path: Path) -> np.ndarray:
    """(n, 3, 3) triangles of an OBJ with plain 'v x y z' and triangular 'f a b c' records."""
    vertices, faces = [], []
    with open(path, "r") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append(line[2:])
            elif line.startswith("f "):
                faces.append(line[2:])
    v = np.array(" ".join(vertices).split(), dtype=np.float64).reshape(-1, 3)
    tokens = " ".join(faces).split()
    if any("/" in t for t in tokens[:30]):
        tokens = [t.split("/", 1)[0] for t in tokens]
    f = np.array(tokens, dtype=np.int64).reshape(-1, 3)
    f = np.where(f > 0, f - 1, len(v) + f)
    return v[f]


def obj_hull(name: str, cache_dir: Path) -> Hull:
    """The review hull from its OBJ: the triangles reaching below z = 0, cached as .npz."""
    cache = cache_dir / f"hull_{name}.npz"
    if cache.exists():
        data = np.load(cache)
        tri = data["tri"]
    else:
        tri = load_obj_triangles(OBJ_PATHS[name])
        tri = tri[tri[:, :, 2].min(axis=1) < 0.0]
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache, tri=tri)
    zmin = tri[:, :, 2].min()
    under = tri[:, :, 2].min(axis=1) < -1e-9
    x_lo = tri[under][:, :, 0].min()
    x_hi = tri[under][:, :, 0].max()
    hull = Hull(name, float(x_lo), float(x_hi), float(-zmin), 0.0, "obj", tri_xz=tri)
    xs = np.linspace(x_lo, x_hi, 801)
    hull.B = float(2.0 * obj_half_breadth(hull, xs, np.full_like(xs, -1e-6)).max())
    hull.wetted_area = clipped_area(tri)
    return hull


def clipped_area(tri: np.ndarray) -> float:
    """Area of the mesh below z = 0 (each triangle clipped by the plane, fan-triangulated)."""
    total = 0.0
    for t in tri:
        pts = []
        for a in range(3):
            p, q = t[a], t[(a + 1) % 3]
            if p[2] <= 0.0:
                pts.append(p)
            if (p[2] < 0.0) != (q[2] < 0.0):
                s = p[2] / (p[2] - q[2])
                pts.append(p + s * (q - p))
        for k in range(1, len(pts) - 1):
            total += 0.5 * np.linalg.norm(np.cross(pts[k] - pts[0], pts[k + 1] - pts[0]))
    return float(total)


def obj_half_breadth(hull: Hull, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Half of the section width at (x, z): every triangle whose xz-projection holds the point
    gives a y; Y = (max y - min y) / 2 (zero where no triangle covers the point)."""
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    shape = np.broadcast(x, z).shape
    xq, zq = np.broadcast_arrays(x, z)
    xq, zq = xq.ravel(), zq.ravel()
    out = np.zeros(xq.size)
    if xq.size == 0:
        return out.reshape(shape)
    tri = hull.tri_xz
    # Bin the query points on their own unique x and z values (study queries are grids).
    ux, ix = np.unique(xq, return_inverse=True)
    uz, iz = np.unique(zq, return_inverse=True)
    grid_index = -np.ones((ux.size, uz.size), dtype=np.int64)
    grid_index[ix, iz] = np.arange(xq.size)
    ymax = np.full(xq.size, -np.inf)
    ymin = np.full(xq.size, np.inf)
    p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 2] - p0[:, 2]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 2] - p0[:, 2])
    keep = np.abs(det) > 1e-14
    p0, p1, p2, det = p0[keep], p1[keep], p2[keep], det[keep]
    xlo = np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])
    xhi = np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])
    zlo = np.minimum(np.minimum(p0[:, 2], p1[:, 2]), p2[:, 2])
    zhi = np.maximum(np.maximum(p0[:, 2], p1[:, 2]), p2[:, 2])
    a0 = np.searchsorted(ux, xlo, "left")
    a1 = np.searchsorted(ux, xhi, "right")
    b0 = np.searchsorted(uz, zlo, "left")
    b1 = np.searchsorted(uz, zhi, "right")
    na, nb = a1 - a0, b1 - b0
    count = na * nb
    sel = count > 0
    if not np.any(sel):
        return out.reshape(shape)
    t_id = np.repeat(np.nonzero(sel)[0], count[sel])
    offs = np.arange(t_id.size) - np.repeat(np.cumsum(count[sel]) - count[sel], count[sel])
    ia = a0[t_id] + offs // nb[t_id]
    ib = b0[t_id] + offs % nb[t_id]
    q = grid_index[ia, ib]
    ok = q >= 0
    t_id, ia, ib, q = t_id[ok], ia[ok], ib[ok], q[ok]
    px, pz = ux[ia], uz[ib]
    P0, P1, P2, D = p0[t_id], p1[t_id], p2[t_id], det[t_id]
    l1 = ((px - P0[:, 0]) * (P2[:, 2] - P0[:, 2]) - (P2[:, 0] - P0[:, 0]) * (pz - P0[:, 2])) / D
    l2 = ((P1[:, 0] - P0[:, 0]) * (pz - P0[:, 2]) - (px - P0[:, 0]) * (P1[:, 2] - P0[:, 2])) / D
    l0 = 1.0 - l1 - l2
    eps = 1e-12
    inside = (l0 >= -eps) & (l1 >= -eps) & (l2 >= -eps)
    y = l0 * P0[:, 1] + l1 * P1[:, 1] + l2 * P2[:, 1]
    np.maximum.at(ymax, q[inside], y[inside])
    np.minimum.at(ymin, q[inside], y[inside])
    hit = np.isfinite(ymax) & np.isfinite(ymin)
    out[hit] = 0.5 * (ymax[hit] - ymin[hit])
    return out.reshape(shape)


def waterline_length(hull: Hull) -> float:
    """The length of the rest waterline (z = 0) from the exact mesh slice just below it; the
    closed-form hulls' L."""
    if hull.kind != "obj":
        return hull.x_max - (-hull.x_max) if hull.kind == "wigley_trunc" else hull.L
    xb = slice_breaks(hull, -1e-4 * hull.T)
    return float(xb.max() - xb.min())


def review_hull(name: str) -> Hull:
    return obj_hull(name, OUTPUT_ROOT / "cache")


# --------------------------------------------------------------------------------------------
# Panels and Kochin functions
# --------------------------------------------------------------------------------------------

@dataclass
class Panels:
    x: np.ndarray      # (Nx,) panel centers, body x
    z: np.ndarray      # (Nz,) panel centers, z < 0
    m: np.ndarray      # (Nx, Nz) source strengths for U = 1 (scale by U)
    dx: float
    dz: float

    @property
    def count(self) -> int:
        return self.m.size

    def flat(self, U: float = 1.0):
        X, Z = np.meshgrid(self.x, self.z, indexing="ij")
        return X.ravel(), Z.ravel(), U * self.m.ravel()


_PANEL_CACHE: dict = {}


def panels(hull: Hull, Nx: int, Nz: int) -> Panels:
    """m_ij for U = 1: (1 / 2 pi) dz [Y(x_i + dx/2, z_j) - Y(x_i - dx/2, z_j)]."""
    key = (hull.name, hull.L, Nx, Nz)
    if key in _PANEL_CACHE:
        return _PANEL_CACHE[key]
    dx = hull.L / Nx
    dz = hull.T / Nz
    edges = hull.x_min + dx * np.arange(Nx + 1)
    zc = -(np.arange(Nz) + 0.5) * dz
    Y = hull.half_breadth(edges[:, None], zc[None, :])
    m = dz * (Y[1:] - Y[:-1]) / (2.0 * math.pi)
    p = Panels(0.5 * (edges[1:] + edges[:-1]), zc, m, dx, dz)
    _PANEL_CACHE[key] = p
    return p


def kochin_panels(p: Panels, kappa: np.ndarray, q: np.ndarray, U: float = 1.0) -> np.ndarray:
    """H(kappa, q) = sum_ij m_ij exp(kappa z_j) exp(-i q x_i), broadcast over kappa and q (1D)."""
    kappa = np.asarray(kappa, float)
    q = np.asarray(q, float)
    out = np.empty(np.broadcast(kappa, q).shape, complex)
    kb, qb = np.broadcast_arrays(kappa, q)
    kf, qf, of = kb.ravel(), qb.ravel(), out.reshape(-1)
    chunk = max(1, int(2e7 // max(p.x.size, p.z.size, 1)))
    for s in range(0, kf.size, chunk):
        e = np.exp(-1j * np.outer(qf[s:s + chunk], p.x))          # (n, Nx)
        M = e @ p.m                                                 # (n, Nz)
        of[s:s + chunk] = np.sum(M * np.exp(np.outer(kf[s:s + chunk], p.z)), axis=1)
        if isinstance(p, Sources) and p.em.size:
            of[s:s + chunk] += (np.exp(np.outer(kf[s:s + chunk], p.ez) - 1j * np.outer(qf[s:s + chunk], p.ex))
                                @ p.em)
        if isinstance(p, Sources) and p.sheets:
            of[s:s + chunk] += sheet_kochin(p.sheets, kf[s:s + chunk], qf[s:s + chunk])
    return U * out


# --------------------------------------------------------------------------------------------
# A8 sources: exact jumps and the virtual closure
# --------------------------------------------------------------------------------------------

@dataclass
class Sources(Panels):
    """A8 source set: a regular grid (the continuous part plus the closures as panels,
    extended aft over the closures) and exact point sources for the forward-facing jumps.
    Strengths are for U = 1 (the closure length uses the build speed)."""
    ex: np.ndarray = None       # extra point sources (forward-facing jumps; aft ones too when closure is off)
    ez: np.ndarray = None
    em: np.ndarray = None
    jumps: list = None          # per row: [(x_m, dY_m), ...]
    ell: float = 0.0            # closure length (pi/2) U^2 / g
    sheets: list = None         # exact form: [{"x", "ell", "zn", "dyn"}], integrated in closed form

    def flat(self, U: float = 1.0):
        X, Z = np.meshgrid(self.x, self.z, indexing="ij")
        return (np.concatenate([X.ravel(), self.ex]), np.concatenate([Z.ravel(), self.ez]),
                U * np.concatenate([self.m.ravel(), self.em]))


def slice_breaks(hull: Hull, z: float) -> np.ndarray:
    """x of the vertices of the mesh's horizontal slice at z (triangle-plane intersection endpoints)."""
    tri = hull.tri_xz
    zz = tri[:, :, 2] - z
    xs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za, zb = zz[:, a], zz[:, b]
        cross = (za * zb < 0.0)
        t = za[cross] / (za[cross] - zb[cross])
        xs.append(tri[cross, a, 0] + t * (tri[cross, b, 0] - tri[cross, a, 0]))
        on = za == 0.0
        xs.append(tri[on, a, 0])
    return np.unique(np.concatenate(xs))


def row_jumps(hull: Hull, z: float, rel_tol: float = 1e-4) -> list:
    """Jumps dY = Y(x+) - Y(x-) of the slice half-breadth at z (exact positions; |dY| > rel_tol B)."""
    if hull.kind == "wigley_trunc":
        return [(hull.x_min, float(hull.half_breadth(np.array([hull.x_min + 1e-9]), np.array([z]))[0]))]
    if hull.kind != "obj":
        return []
    xb = slice_breaks(hull, z)
    if xb.size == 0:
        return []
    d = 1e-6 * hull.L
    yp = hull.half_breadth(xb + d, np.full_like(xb, z))
    ym = hull.half_breadth(xb - d, np.full_like(xb, z))
    dy = yp - ym
    keep = np.abs(dy) > rel_tol * hull.B
    return [(float(x), float(v)) for x, v in zip(xb[keep], dy[keep])]


def closure_w(s):
    """w(s) = (1 + cos(pi s)) / 2 on [0, 1]."""
    return 0.5 * (1.0 + np.cos(math.pi * np.clip(s, 0.0, 1.0)))


_A8_CACHE: dict = {}


def _depth_integral(kappa, zn, fn):
    """int f(z) exp(kappa z) dz for f piecewise linear through (zn, fn), zn ascending, in closed form."""
    kappa = np.asarray(kappa, float)
    out = np.zeros(kappa.shape)
    for za, zb, fa, fb in zip(zn[:-1], zn[1:], fn[:-1], fn[1:]):
        h = zb - za
        if h <= 0:
            continue
        t = kappa * h
        ea, eb = np.exp(kappa * za), np.exp(kappa * zb)
        small = np.abs(t) < 1e-3
        ts = np.where(small, 1.0, t)
        i0 = np.where(small, ea * (1 + t / 2 + t * t / 6 + t**3 / 24), (eb - ea) / ts)
        i1 = np.where(small, ea * (0.5 + t / 3 + t * t / 8 + t**3 / 30), (eb * (t - 1) + ea) / (ts * ts))
        out += h * (fa * i0 + (fb - fa) * i1)
    return out


def _raised_cosine_transform(q, x0, ell):
    """int dW/dx exp(-i q x) dx for the cos^2 closure W rising from 0 at x0 - ell to 1 at x0:
    exp(-i q x0) (pi/2) pi (1 + exp(i q ell)) / (pi^2 - (q ell)^2); i/2 times pi/2 at q ell = pi."""
    a = np.asarray(q, float) * ell
    near = np.abs(np.abs(a) - math.pi) < 1e-6
    an = np.where(near, 0.0, a)
    val = math.pi * (1 + np.exp(1j * an)) / (math.pi**2 - an * an)
    lim = 0.5j * np.sign(a)
    return np.exp(-1j * np.asarray(q, float) * x0) * 0.5 * math.pi * np.where(near, lim, val)


def sheet_kochin(sheets, kappa, q):
    """Sum over the jump sheets of (1/2 pi) [int dY(z) exp(kappa z) dz] X(q): X = exp(-i q x_m) for a
    point jump, the raised-cosine transform for a closure (U = 1)."""
    kappa = np.asarray(kappa, float)
    q = np.asarray(q, float)
    out = np.zeros(np.broadcast(kappa, q).shape, complex)
    for sh in sheets:
        Z = _depth_integral(kappa, sh["zn"], sh["dyn"])
        X = _raised_cosine_transform(q, sh["x"], sh["ell"]) if sh["ell"] > 0 else np.exp(-1j * q * sh["x"])
        out += Z * X
    return out / (2.0 * math.pi)


def _group_sheets(jumps, zc, dz, L, ell, closure):
    """Group the rows' jumps into sheets (same x within 1e-6 L and same sign on consecutive rows) and
    give each a piecewise-linear depth profile through its rows, extended linearly to its band ends
    (z = 0 for the top row), sign-preserving."""
    groups = []
    for j, row in enumerate(jumps):
        for x, dy in row:
            for g in groups:
                if g["last"] == j - 1 and abs(g["x"] - x) < 1e-6 * L and np.sign(g["dy"][-1]) == np.sign(dy):
                    g["rows"].append(j)
                    g["dy"].append(dy)
                    g["last"] = j
                    break
            else:
                groups.append({"x": x, "rows": [j], "dy": [dy], "last": j})
    sheets = []
    for g in groups:
        z = [zc[j] for j in g["rows"]]
        f = list(g["dy"])
        top, bot = z[0] + dz / 2, z[-1] - dz / 2
        if len(z) >= 2:
            ft = f[0] + (f[0] - f[1]) / (z[0] - z[1]) * (top - z[0])
            fb = f[-1] + (f[-1] - f[-2]) / (z[-1] - z[-2]) * (bot - z[-1])
        else:
            ft = fb = f[0]
        ft = ft if np.sign(ft) == np.sign(f[0]) else 0.0
        fb = fb if np.sign(fb) == np.sign(f[-1]) else 0.0
        zn = np.array([bot] + z[::-1] + [top])
        fn = np.array([fb] + f[::-1] + [ft])
        sheets.append({"x": g["x"], "ell": ell if (closure and f[0] > 0) else 0.0, "zn": zn, "dyn": fn})
    return sheets

SOURCE_MODE = os.environ.get("W0_SOURCE", "S1")  # "S1": plain panels; "A8": jumps and closures


def source(hull: Hull, Nx: int, Nz: int, U: float):
    """The Kelvin source of the run: the plain panels, or the A8 source when W0_SOURCE=A8."""
    return panels_a8(hull, Nx, Nz, U) if SOURCE_MODE == "A8" else panels(hull, Nx, Nz)


def panels_a8(hull: Hull, Nx: int, Nz: int, U: float, closure: bool = True, exact: bool = True) -> Sources:
    """The A8 source: on each row z_j the continuous part of Y (jumps removed) and, behind every
    aft-facing jump (dY > 0), the virtual body dY w((x_m - x)/l), l = (pi/2) U^2/g, are panelized as
    plain panels on a grid of dx = L / N_x extended aft over the closures; forward-facing jumps
    (and, with closure=False, the aft-facing ones too: option (a) alone) are exact point sources
    (1/2 pi) dY dz at (x_m, z_j). Jump-free rows reproduce the plain panels bit for bit.

    exact (the default): the grid holds only the continuous part (no aft extension); every jump is
    a sheet integrated in closed form, its piecewise-linear depth profile against exp(kappa z) and,
    behind an aft-facing jump, the raised-cosine closure's exact x-transform. exact=False is the first
    A8 implementation (quadrature of sheets and closures on the panel grid), kept as evidence."""
    ell = 0.5 * math.pi * U * U / G if (closure and U > 0) else 0.0
    key = (hull.name, hull.L, Nx, Nz, round(ell, 12), closure, exact)
    if key in _A8_CACHE:
        return _A8_CACHE[key]
    dx = hull.L / Nx
    dz = hull.T / Nz
    zc = -(np.arange(Nz) + 0.5) * dz
    jumps = [row_jumps(hull, z) for z in zc]
    any_aft = closure and any(dy > 0 for row in jumps for _, dy in row)
    n_ext = int(math.ceil(ell / dx)) if (any_aft and not exact) else 0
    edges = hull.x_min + dx * np.arange(-n_ext, Nx + 1)
    m = np.zeros((edges.size - 1, Nz))
    ex, ez, em = [], [], []
    d = 1e-6 * hull.L
    for j, z in enumerate(zc):
        row = jumps[j]
        if not row:
            Y = hull.half_breadth(edges, np.full_like(edges, z))
            m[:, j] = dz * (Y[1:] - Y[:-1]) / (2.0 * math.pi)
            continue
        xm = np.array([r[0] for r in row])
        dym = np.array([r[1] for r in row])
        at = np.min(np.abs(edges[:, None] - xm[None, :]), axis=1) < d
        Y = hull.half_breadth(np.where(at, edges + 2 * d, edges), np.full_like(edges, z))
        # continuous part: remove every jump at or behind the edge
        Yc = Y - (dym[None, :] * (xm[None, :] <= np.where(at, edges + 2 * d, edges)[:, None])).sum(1)
        Ys = Yc.copy()
        if exact:
            m[:, j] = dz * (Ys[1:] - Ys[:-1]) / (2.0 * math.pi)
            continue
        for x0, dy in row:
            if closure and dy > 0:
                Ys += dy * np.where(edges >= x0, 1.0, closure_w((x0 - edges) / ell) * (edges >= x0 - ell))
            else:
                ex.append(x0)
                ez.append(z)
                em.append(dz * dy / (2.0 * math.pi))
        m[:, j] = dz * (Ys[1:] - Ys[:-1]) / (2.0 * math.pi)
    sheets = _group_sheets(jumps, zc, dz, hull.L, ell, closure) if exact else None
    src = Sources(0.5 * (edges[1:] + edges[:-1]), zc, m, dx, dz, np.array(ex, float), np.array(ez, float),
                  np.array(em, float), jumps, ell, sheets)
    _A8_CACHE[key] = src
    return src


def _gl(n: int):
    return np.polynomial.legendre.leggauss(n)


def kochin_continuous(hull: Hull, kappa: np.ndarray, q: np.ndarray, U: float = 1.0,
                      nx: int = 600, nz: int = 160) -> np.ndarray:
    """H of the continuous source sheet m = (U / 2 pi) dY/dx.

    Parabolic Wigley: closed-form x- and z-integrals. Other analytic hulls: by parts in x
    (Y = 0 at both ends), H = (U / 2 pi) i q int int Y exp(kappa z) exp(-i q x), Gauss-Legendre.
    """
    kappa, q = np.broadcast_arrays(np.asarray(kappa, float), np.asarray(q, float))
    if hull.kind == "wigley":
        a = hull.L / 2
        T = hull.T
        qa = q * a
        small = np.abs(qa) < 1e-3
        qs = np.where(small, 1.0, q)
        # int_{-a}^{a} x exp(-i q x) dx = -2i [sin(qa)/q^2 - a cos(qa)/q]
        Ix = np.where(small, -2j * (qa * a * a / 3.0 - qa**3 * a * a / 30.0),
                      -2j * (np.sin(qa) / qs**2 - a * np.cos(qa) / qs))
        Ix = Ix * (-4.0 * hull.B / hull.L**2)      # dY/dx = (B/2)(-8 x / L^2)(1 - z^2/T^2)
        kT = kappa * T
        ks = np.where(kT < 1e-2, 1.0, kappa)
        e = np.exp(-kT)
        I0 = np.where(kT < 1e-2, T * (1 - kT / 2 + kT**2 / 6 - kT**3 / 24), -np.expm1(-kT) / ks)
        I2 = np.where(kT < 1e-2, T**3 * (1 / 3 - kT / 4 + kT**2 / 10 - kT**3 / 36),
                      2 / ks**3 - e * (T * T / ks + 2 * T / ks**2 + 2 / ks**3))
        Iz = I0 - I2 / T**2
        return U * Ix * Iz / (2.0 * math.pi)
    xg, wx = _gl(nx)
    zg, wz = _gl(nz)
    xs = hull.x_min + 0.5 * hull.L * (xg + 1.0)
    wxs = 0.5 * hull.L * wx
    zs = -0.5 * hull.T * (zg + 1.0)
    wzs = 0.5 * hull.T * wz
    Y = hull.half_breadth(xs[:, None], zs[None, :]) * wxs[:, None] * wzs[None, :]
    kf, qf = kappa.ravel(), q.ravel()
    out = np.empty(kf.size, complex)
    chunk = 4000
    for s in range(0, kf.size, chunk):
        e = np.exp(-1j * np.outer(qf[s:s + chunk], xs))
        M = e @ Y
        out[s:s + chunk] = 1j * qf[s:s + chunk] * np.sum(M * np.exp(np.outer(kf[s:s + chunk], zs)), axis=1)
    return (U * out / (2.0 * math.pi)).reshape(kappa.shape)


def theta_grid(theta_max: float, n_panels: int = 400, order: int = 16):
    """Gauss-Legendre nodes on (0, theta_max), graded toward theta_max (cos -> 0)."""
    s = np.linspace(0.0, 1.0, n_panels + 1)
    edges = theta_max * (1.0 - (1.0 - s) ** 2)
    x, w = _gl(order)
    a, b = edges[:-1, None], edges[1:, None]
    return (0.5 * (b - a) * (x + 1) + a).ravel(), (0.5 * (b - a) * w).ravel()


def theta_max_of(k0: float, kmax: float, panel_depth: float | None = None) -> float:
    """Upper theta of the far-field integrals: K(theta) = kmax, or where exp(K z_top) < 1e-18."""
    if math.isfinite(kmax):
        return math.acos(math.sqrt(k0 / kmax))
    if panel_depth is None:
        return 0.5 * math.pi * (1 - 1e-9)
    kcut = 42.0 / panel_depth
    return math.acos(math.sqrt(min(1.0, k0 / kcut)))


@dataclass
class FarField:
    theta: np.ndarray   # nodes on (0, theta_max)
    weight: np.ndarray
    H: np.ndarray       # H(theta) at K(theta) (and H(-theta) = H(theta) for a symmetric hull)
    U: float
    k0: float


def far_nodes(k0: float, theta_max: float, r_max: float, order: int = 16, per_osc: float = 1.5):
    """Gauss-Legendre theta nodes on (0, theta_max) resolving exp(i K r cos(theta - alpha)) for
    r <= r_max: phase rate bound K r (1 + 2 tan theta), per_osc panels per 2 pi of phase."""
    fine = np.linspace(0.0, theta_max, 40001)
    rate = k0 / np.cos(fine) ** 2 * max(r_max, 1.0) * (1 + 2 * np.tan(fine)) + 1.0
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(fine))])
    npan = max(64, int(math.ceil(cum[-1] * per_osc / (2 * math.pi))))
    edges = np.interp(np.linspace(0, cum[-1], npan + 1), cum, fine)
    x, w = _gl(order)
    a, b = edges[:-1, None], edges[1:, None]
    return (0.5 * (b - a) * (x + 1) + a).ravel(), (0.5 * (b - a) * w).ravel()


def far_field(source, U: float, kmax: float, n_panels: int = 600, order: int = 16,
              r_max: float | None = None) -> FarField:
    """H(theta) = sum m exp(K z) exp(-i K x cos theta) on theta nodes up to the band edge.

    source: a Panels instance or a Hull (continuous). With r_max the nodes resolve the far-field
    phase out to that distance (eta_far); otherwise a graded grid for the resistance integrals.
    """
    k0 = k0_of(U)
    depth = source.dz / 2 if isinstance(source, Panels) else None
    tmax = theta_max_of(k0, kmax, depth)
    if r_max is None:
        th, w = theta_grid(tmax, n_panels, order)
    else:
        th, w = far_nodes(k0, tmax, r_max, order)
    K = k0 / np.cos(th) ** 2
    q = K * np.cos(th)
    H = kochin_panels(source, K, q, U) if isinstance(source, Panels) else kochin_continuous(source, K, q, U)
    return FarField(th, w, H, U, k0)


def resistance_theta(ff: FarField) -> float:
    """R = (pi rho U^2 / 2) int |A|^2 cos^3 dtheta, A = -(4 k0/U) sec^3 H (both halves of theta)."""
    integrand = (4 * ff.k0 / ff.U) ** 2 * np.abs(ff.H) ** 2 / np.cos(ff.theta) ** 3
    return math.pi * RHO * ff.U**2 / 2 * 2.0 * np.sum(ff.weight * integrand)


def resistance_michell(source, U: float, kmax: float, n_panels: int = 600, order: int = 16) -> float:
    """Michell (M1898 as printed in P15): R = 4 rho g^2/(pi U^2) int_1^lmax |I + iJ|^2 l^2/sqrt(l^2-1) dl,
    I + iJ = int int dY/dx exp(l^2 k0 z) exp(i l k0 x) dx dz = (2 pi / U) conj(H). Substitution
    lambda = cosh(u) removes the endpoint singularity."""
    k0 = k0_of(U)
    depth = source.dz / 2 if isinstance(source, Panels) else None
    tmax = theta_max_of(k0, kmax, depth)
    umax = math.acosh(1.0 / math.cos(tmax))
    s = np.linspace(0.0, 1.0, n_panels + 1)
    edges = umax * s ** 1.5
    x, w = _gl(order)
    a, b = edges[:-1, None], edges[1:, None]
    u = (0.5 * (b - a) * (x + 1) + a).ravel()
    wu = (0.5 * (b - a) * w).ravel()
    lam = np.cosh(u)
    kappa = lam * lam * k0
    q = lam * k0
    H = kochin_panels(source, kappa, q, U) if isinstance(source, Panels) else kochin_continuous(source, kappa, q, U)
    IJ2 = (2 * math.pi / U) ** 2 * np.abs(H) ** 2
    return 4 * RHO * G**2 / (math.pi * U**2) * np.sum(wu * IJ2 * lam**2)


def f_drop(ff_full: FarField, kmax: float) -> float:
    """Dropped slope fraction: int_{kmax <= K < K_u} S / int_{K < K_u} S, S = |A|^2 cos^3 K^2."""
    K = ff_full.k0 / np.cos(ff_full.theta) ** 2
    S = np.abs(ff_full.H) ** 2 / np.cos(ff_full.theta) ** 7      # common factors cancel
    den = np.sum((ff_full.weight * S)[K < K_UPPER])
    num = np.sum((ff_full.weight * S)[(K >= kmax) & (K < K_UPPER)])
    return float(num / den)


def eta_far(ff: FarField, X: np.ndarray, y: np.ndarray, complex_envelope: bool = False):
    """eta_far = -(4 k0/U) Re int_{-th_m}^{th_m} sec^3 H exp(i K (X cos + y sin)) dtheta.

    The far field integral itself (no Re) is returned when complex_envelope; its modulus is the
    envelope used for the cusp angle (the analytic signal of the Airy caustic)."""
    X = np.asarray(X, float).ravel()
    y = np.asarray(y, float).ravel()
    out = np.zeros(X.size, complex)
    th, w = ff.theta, ff.weight
    K = ff.k0 / np.cos(th) ** 2
    c = -(4 * ff.k0 / ff.U) * w / np.cos(th) ** 3
    chunk = max(1, int(4e6 // th.size))
    for s in range(0, X.size, chunk):
        Xs, ys = X[s:s + chunk, None], y[s:s + chunk, None]
        ph_p = K * (Xs * np.cos(th) + ys * np.sin(th))
        ph_m = K * (Xs * np.cos(th) - ys * np.sin(th))
        out[s:s + chunk] = (np.exp(1j * ph_p) * (c * ff.H)).sum(1) + (np.exp(1j * ph_m) * (c * ff.H)).sum(1)
    return out if complex_envelope else out.real


def wetted_area_analytic(hull: Hull, n: int = 400) -> float:
    """S = 2 int int sqrt(1 + Y_x^2 + Y_z^2) dx dz over the centerplane (Gauss-Legendre)."""
    xg, wx = _gl(n)
    zg, wz = _gl(n // 2)
    xs = hull.x_min + 0.5 * hull.L * (xg + 1)
    zs = -0.5 * hull.T * (zg + 1)
    h = 1e-6 * hull.L
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    Yx = (hull.half_breadth(X + h, Z) - hull.half_breadth(X - h, Z)) / (2 * h)
    Yz = (hull.half_breadth(X, np.minimum(Z + h, 0)) - hull.half_breadth(X, Z - h)) / (np.minimum(Z + h, 0) - (Z - h))
    return float(2 * np.sum(np.sqrt(1 + Yx**2 + Yz**2) * (0.5 * hull.L * wx)[:, None] * (0.5 * hull.T * wz)[None, :]))


def slope_stats(hull: Hull, n: int = 400):
    """rms and max |dY/dx| over the centerplane where the hull exists (area weighted)."""
    xs = hull.x_min + (np.arange(n) + 0.5) * hull.L / n
    zs = -(np.arange(n // 4) + 0.5) * hull.T / (n // 4)
    edges = hull.x_min + np.arange(n + 1) * hull.L / n
    Y = hull.half_breadth(edges[:, None], zs[None, :])
    Yc = hull.half_breadth(xs[:, None], zs[None, :])
    Yx = np.diff(Y, axis=0) / (hull.L / n)
    inside = Yc > 0
    return float(np.sqrt(np.mean(Yx[inside] ** 2))), float(np.max(np.abs(Yx[inside])))


# --------------------------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------------------------

def _json_default(value):
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, complex):
        return [value.real, value.imag]
    raise TypeError(f"not JSON serializable: {type(value)}")


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=_json_default, allow_nan=True) + "\n")


def write_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow([f"{v:.10g}" if isinstance(v, float) else v for v in row])


def markdown_table(header: list[str], rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}g}"


def svg_plot(path: Path, series: list, title: str, xlabel: str, ylabel: str,
             logx: bool = False, logy: bool = False, width: int = 720, height: int = 420) -> None:
    """A minimal line plot: series = [(label, x, y), ...]."""
    colors = ["#1f5fa8", "#c4452d", "#2a8a4a", "#8a4fb0", "#b8860b", "#333333", "#d0679d", "#4aa3a3"]
    tx = (lambda v: np.log10(v)) if logx else (lambda v: v)
    ty = (lambda v: np.log10(np.maximum(v, 1e-300))) if logy else (lambda v: v)
    xs = np.concatenate([tx(np.asarray(s[1], float)) for s in series])
    ys = np.concatenate([ty(np.asarray(s[2], float)) for s in series])
    good = np.isfinite(xs) & np.isfinite(ys)
    x0, x1 = xs[good].min(), xs[good].max()
    y0, y1 = ys[good].min(), ys[good].max()
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    pad = 0.05 * (y1 - y0)
    y0, y1 = y0 - pad, y1 + pad
    left, right, top, bottom = 70, 160, 40, 50
    W, Hh = width - left - right, height - top - bottom

    def px(v):
        return left + (v - x0) / (x1 - x0) * W

    def py(v):
        return top + (1 - (v - y0) / (y1 - y0)) * Hh

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="12">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="22" font-size="14">{title}</text>',
             f'<rect x="{left}" y="{top}" width="{W}" height="{Hh}" fill="none" stroke="#888"/>']
    for i in range(6):
        vx = x0 + (x1 - x0) * i / 5
        vy = y0 + (y1 - y0) * i / 5
        lx = f"1e{vx:.2g}" if logx else f"{vx:.4g}"
        ly = f"1e{vy:.2g}" if logy else f"{vy:.4g}"
        parts.append(f'<text x="{px(vx):.1f}" y="{top + Hh + 16}" text-anchor="middle">{lx}</text>')
        parts.append(f'<text x="{left - 6}" y="{py(vy) + 4:.1f}" text-anchor="end">{ly}</text>')
    parts.append(f'<text x="{left + W / 2}" y="{height - 10}" text-anchor="middle">{xlabel}</text>')
    parts.append(f'<text x="16" y="{top + Hh / 2}" transform="rotate(-90 16 {top + Hh / 2})" text-anchor="middle">{ylabel}</text>')
    for i, (label, x, y) in enumerate(series):
        X = tx(np.asarray(x, float))
        Y = ty(np.asarray(y, float))
        ok = np.isfinite(X) & np.isfinite(Y)
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(X[ok], Y[ok]))
        c = colors[i % len(colors)]
        parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.5" points="{pts}"/>')
        parts.append(f'<text x="{left + W + 10}" y="{top + 16 * (i + 1)}" fill="{c}">{label}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n")
