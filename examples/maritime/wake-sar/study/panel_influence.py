# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel method: constant-strength flat source panels (numpy FP64 host reference; no GPU).

Flat source quadrilaterals with exact (Hess-Smith type) influence
integrals, collocation at the panel centroids. Rankine convention of the study: a panel of strength
sigma has the potential sigma * S(p), S(p) = int_panel 1/|p - q| dA_q.

Exact form for a flat polygon (vertices counter-clockwise about the unit normal n, field point p with
local coordinates (x, y, z) in the panel frame, z along n):

    S      = sum_k h_k Q_k - z Omega,              Q_k = log((r_k + r_k+1 + d_k) / (r_k + r_k+1 - d_k))
    dS/dx  = -sum_k nu_x,k Q_k,  dS/dy = -sum_k nu_y,k Q_k,  dS/dz = -Omega

h_k the in-plane distance from the projection of p to edge k (positive inside), nu_k the in-plane outward
edge normal, d_k the edge length, r_k the distance to vertex k, and Omega = int z / r^3 dA the signed
solid angle (Van Oosterom-Strackee on the fan triangles). On the panel itself (the fluid side, +n):
Omega = 2 pi, so dS/dn = -2 pi there. Beyond `far` panel diameters the monopole A / R is used.

Twisted quadrilaterals are projected on their mean plane (normal along the cross product of the
diagonals), as Hess and Smith; the closure and volume checks use the exact triangle-pair area vectors.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

FAR = 8.0          # monopole beyond FAR panel diameters (velocity error ~1e-3 of the panel's own term)


@dataclass
class PanelSet:
    """Flat quadrilateral source panels (a triangle repeats a vertex)."""
    v: np.ndarray          # (n, 4, 3) vertices
    c: np.ndarray          # (n, 3) centroid of the projected quadrilateral
    n: np.ndarray          # (n, 3) unit normal (vertices counter-clockwise about it)
    e1: np.ndarray         # (n, 3) local x axis
    e2: np.ndarray         # (n, 3) local y axis
    lv: np.ndarray         # (n, 4, 2) local vertex coordinates (projected)
    area: np.ndarray       # (n,)
    diam: np.ndarray       # (n,) largest vertex distance from the centroid, times 2
    avec: np.ndarray       # (n, 3) exact area vector 0.5 d1 x d2 (triangle pair)

    @property
    def size(self) -> int:
        return self.c.shape[0]


def make_panels(v: np.ndarray) -> PanelSet:
    """Panels from (n, 4, 3) vertices; the normal follows the right-hand rule of the vertex order."""
    v = np.asarray(v, float)
    d1 = v[:, 2] - v[:, 0]
    d2 = v[:, 3] - v[:, 1]
    avec = 0.5 * np.cross(d1, d2)
    na = np.linalg.norm(avec, axis=1)
    if np.any(na <= 0):
        raise ValueError("degenerate panel (zero area vector)")
    n = avec / na[:, None]
    cm = v.mean(axis=1)
    vp = v - np.einsum("nk,nj->nkj", np.einsum("nkj,nj->nk", v - cm[:, None, :], n), n)
    e1 = vp[:, 2] - vp[:, 0]
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(n, e1)
    rel = vp - cm[:, None, :]
    lx = np.einsum("nkj,nj->nk", rel, e1)
    ly = np.einsum("nkj,nj->nk", rel, e2)
    # polygon area and centroid of the projected quadrilateral (shoelace)
    x0, y0 = lx, ly
    x1, y1 = np.roll(lx, -1, axis=1), np.roll(ly, -1, axis=1)
    cr = x0 * y1 - x1 * y0
    A = 0.5 * cr.sum(axis=1)
    cx = ((x0 + x1) * cr).sum(axis=1) / (6 * A)
    cy = ((y0 + y1) * cr).sum(axis=1) / (6 * A)
    c = cm + cx[:, None] * e1 + cy[:, None] * e2
    lx = lx - cx[:, None]
    ly = ly - cy[:, None]
    lv = np.stack([lx, ly], axis=2)
    diam = 2.0 * np.sqrt((lx * lx + ly * ly).max(axis=1))
    return PanelSet(v, c, n, e1, e2, lv, A, diam, avec)


def mirrored(p: PanelSet, axis: int) -> PanelSet:
    """The mirror image of a panel set in the plane x_axis = 0 (vertex order kept)."""
    v = p.v.copy()
    v[:, :, axis] *= -1.0
    return make_panels(v)


def concat(*sets: PanelSet) -> PanelSet:
    return make_panels(np.concatenate([s.v for s in sets]))


# --------------------------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------------------------

def _exact(pts, P: PanelSet, j, self_mask, want_phi):
    """Exact S and grad S for the pairs (pts[i], panel j[i]). pts (m, 3), j (m,)."""
    d = pts - P.c[j]
    e1, e2, nn = P.e1[j], P.e2[j], P.n[j]
    x = np.einsum("ij,ij->i", d, e1)
    y = np.einsum("ij,ij->i", d, e2)
    z = np.einsum("ij,ij->i", d, nn)
    z = np.where(self_mask, 0.0, z)
    lv = P.lv[j]
    dx = lv[:, :, 0] - x[:, None]
    dy = lv[:, :, 1] - y[:, None]
    r = np.sqrt(dx * dx + dy * dy + (z * z)[:, None])
    S = np.zeros(x.size)
    gx = np.zeros(x.size)
    gy = np.zeros(x.size)
    for k in range(4):
        k1 = (k + 1) % 4
        ex = lv[:, k1, 0] - lv[:, k, 0]
        ey = lv[:, k1, 1] - lv[:, k, 1]
        dk = np.sqrt(ex * ex + ey * ey)
        ok = dk > 0
        dks = np.where(ok, dk, 1.0)
        rs = r[:, k] + r[:, k1]
        den = np.maximum(rs - dk, 1e-300)
        Q = np.where(ok, np.log((rs + dk) / den), 0.0)
        nux, nuy = ey / dks, -ex / dks
        gx -= nux * Q
        gy -= nuy * Q
        if want_phi:
            S += np.where(ok, (dx[:, k] * ey - dy[:, k] * ex) / dks, 0.0) * Q
    # signed solid angle int z / r^3 dA: fan triangles (0, 1, 2) and (0, 2, 3)
    om = np.zeros(x.size)
    a = np.stack([dx[:, 0], dy[:, 0], -z], axis=1)
    ra = r[:, 0]
    for k1, k2 in ((1, 2), (2, 3)):
        b = np.stack([dx[:, k1], dy[:, k1], -z], axis=1)
        cc = np.stack([dx[:, k2], dy[:, k2], -z], axis=1)
        rb, rc = r[:, k1], r[:, k2]
        num = np.einsum("ij,ij->i", a, np.cross(b, cc))
        den = (ra * rb * rc + np.einsum("ij,ij->i", a, b) * rc + np.einsum("ij,ij->i", a, cc) * rb
               + np.einsum("ij,ij->i", b, cc) * ra)
        om -= 2.0 * np.arctan2(num, den)
    om = np.where(z == 0.0, 0.0, om)
    om = np.where(self_mask, 2.0 * math.pi, om)
    gz = -om
    if want_phi:
        S -= z * om
    g = gx[:, None] * e1 + gy[:, None] * e2 + gz[:, None] * nn
    return (S if want_phi else None), g


def block(pts: np.ndarray, P: PanelSet, self_index=None, want_phi=True, far=FAR):
    """S (m, n) and grad S (3, m, n) of every panel at every point. self_index: (m,) panel index whose
    centroid the point is (collocation on that panel's fluid side), or -1."""
    m, n = pts.shape[0], P.size
    d = pts[:, None, :] - P.c[None, :, :]
    R2 = np.einsum("ijk,ijk->ij", d, d)
    R = np.sqrt(R2)
    near = R < far * P.diam[None, :]
    if self_index is not None:
        si = np.asarray(self_index)
        rows = np.nonzero(si >= 0)[0]
        near[rows, si[rows]] = True
    with np.errstate(divide="ignore", invalid="ignore"):
        inv3 = np.where(near, 0.0, P.area[None, :] / (R2 * R))
        S = np.where(near, 0.0, P.area[None, :] / R) if want_phi else None
    G = -d * inv3[:, :, None]
    ii, jj = np.nonzero(near)
    if ii.size:
        smask = np.zeros(ii.size, bool)
        if self_index is not None:
            smask = si[ii] == jj
        s_e, g_e = _exact(pts[ii], P, jj, smask, want_phi)
        G[ii, jj] = g_e
        if want_phi:
            S[ii, jj] = s_e
    return S, np.moveaxis(G, 2, 0)


# --------------------------------------------------------------------------------------------
# parallel helpers (workers x BLAS threads <= 8; workers run single-threaded BLAS)
# --------------------------------------------------------------------------------------------

def workers_default() -> int:
    return int(os.environ.get("W7_WORKERS", "8"))


def _chunks(m, size):
    return [(a, min(a + size, m)) for a in range(0, m, size)]


def _field_job(args):
    pts, sets, sig, self_index, want_phi = args
    phi = np.zeros(pts.shape[0]) if want_phi else None
    grad = np.zeros((3, pts.shape[0]))
    for (P, s), si in zip(zip(sets, sig), self_index):
        S, G = block(pts, P, si, want_phi)
        if want_phi:
            phi += S @ s
        grad += G @ s
    return phi, grad


def field(pts: np.ndarray, sets: list, sig: list, self_index=None, want_phi=True, workers=None, chunk=None):
    """phi = sum sigma S and grad phi at the points, summed over (panel set, strength) pairs."""
    workers = workers or workers_default()
    pts = np.asarray(pts, float)
    m = pts.shape[0]
    ntot = sum(P.size for P in sets)
    chunk = chunk or max(16, min(4096, int(4e6 // max(ntot, 1))))
    if self_index is None:
        self_index = [None] * len(sets)
    jobs = []
    for a, b in _chunks(m, chunk):
        si = [None if s is None else s[a:b] for s in self_index]
        jobs.append((pts[a:b], sets, sig, si, want_phi))
    if len(jobs) == 1 or workers <= 1:
        parts = [_field_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(workers, len(jobs)), initializer=_set_threads) as pool:
            parts = list(pool.map(_field_job, jobs))
    phi = np.concatenate([p[0] for p in parts]) if want_phi else None
    grad = np.concatenate([p[1] for p in parts], axis=1)
    return phi, grad


def _assemble_job(args):
    (a, b, pts, sets, offsets, self_index, modes, ncol) = args
    want_phi = any(mo[0] == "phi" for mo in modes)
    outs = [np.zeros((b - a, ncol)) for _ in modes]
    for P, off, si in zip(sets, offsets, self_index):
        S, G = block(pts[a:b], P, None if si is None else si[a:b], want_phi=want_phi)
        cols = slice(off, off + P.size)
        for k, mo in enumerate(modes):
            if mo[0] == "phi":
                outs[k][:, cols] += S
            elif mo[0] == "dir":           # directional derivative along per-point vectors
                vec = mo[1][a:b]
                outs[k][:, cols] += G[0] * vec[:, 0:1] + G[1] * vec[:, 1:2] + G[2] * vec[:, 2:3]
            else:                           # one gradient component
                outs[k][:, cols] += G[mo[1]]
        del S, G
    return a, b, outs


class Matrices:
    """Influence matrices (call release() when done; kept for the interface of the solver)."""

    def __init__(self, arrays):
        self.arrays = arrays

    def release(self):
        self.arrays = []


def assemble(pts: np.ndarray, sets: list, offsets: list, ncol: int, modes: list, self_index=None, workers=None):
    """Influence matrices (m, ncol) for each mode: ("phi",), ("dir", vectors (m, 3)) or ("comp", axis).
    Panel i of set s adds into column offsets[s] + i (an image set repeats its original's offset).
    Workers return row blocks (the container's /dev/shm is too small for shared matrices)."""
    from concurrent.futures import as_completed
    workers = workers or workers_default()
    m = pts.shape[0]
    out = [np.zeros((m, ncol)) for _ in modes]
    ntot = sum(P.size for P in sets)
    chunk = max(8, min(1024, int(1.5e6 // max(ntot, 1))))
    if self_index is None:
        self_index = [None] * len(sets)
    jobs = [(a, b, pts, sets, offsets, self_index, modes, ncol) for a, b in _chunks(m, chunk)]
    if workers <= 1 or len(jobs) == 1:
        for j in jobs:
            a, b, blk = _assemble_job(j)
            for k in range(len(modes)):
                out[k][a:b] = blk[k]
    else:
        with ProcessPoolExecutor(min(workers, len(jobs)), initializer=_set_threads) as pool:
            futs = [pool.submit(_assemble_job, j) for j in jobs]
            for fu in as_completed(futs):
                a, b, blk = fu.result()
                for k in range(len(modes)):
                    out[k][a:b] = blk[k]
                del blk
    return Matrices(out)


def blas_threads(n: int) -> None:
    """Set the thread count of every loaded OpenBLAS (numpy's and scipy's) at run time (workers x threads
    <= 8)."""
    import ctypes

    import scipy.linalg  # noqa: F401  (loads scipy's BLAS)
    try:
        maps = open("/proc/self/maps").read()
    except OSError:
        return
    for lib in sorted(set(l.split()[-1] for l in maps.splitlines() if "openblas" in l.lower())):
        try:
            d = ctypes.CDLL(lib)
        except OSError:
            continue
        for sym in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                    "openblas_set_num_threads64_", "openblas_set_num_threads"):
            if hasattr(d, sym):
                getattr(d, sym)(ctypes.c_int(n))
                break


def _set_threads():
    blas_threads(1)
