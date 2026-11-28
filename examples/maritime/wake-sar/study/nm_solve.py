# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Neumann-Michell (NM) sources: the NM hull potential iteration.

    4 pi phit(x) = Int_SH { n_x G(x, xi) + [n x grad phit(xi)] . Gv(x, xi) } dS(xi),
    phit^0 = 0,  phit^{k+1} = phit_H + psit_W(phit^k)   (collocation at the triangle centroids, fluid side),

with G and Gv of nm_green. Discretization:
  - phit piecewise constant on the flat triangles of the mean wetted hull (values at the centroids);
  - tangential gradient by a least-squares fit over each triangle's edge neighbors (centroids unfolded into
    the triangle's plane; no neighbor across a crease; same-side vertex neighbors are added where fewer than two
    edge neighbors give a well-posed fit), first order, the same on every hull;
  - influence integrals: one point (the centroid) per source triangle for the free-surface parts (GPU), and
    an accurate quadrature of the analytic parts (-1/r + 1/r', V_L[-1/r] + P) for the near pairs: the
    triangle is clipped at the plane xi = x (where the antiderivative jumps), the self triangle is split at the
    collocation point into sub-triangles integrated in Duffy coordinates, and other near triangles are
    subdivided until each piece is smaller than half its distance to the field point and to the image line
    (eta, zeta) = (y, -z) (where P is singular), then a 7-point degree-5 rule;
  - symmetric hulls: collocation on the port half only; phit on the mirror by symmetry (used
    only where it reproduces the full evaluation to 1e-10, checked by nm_study).

Stopping: C_W change <= 1 % between iterates, at most 6 iterates.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import nm_core as nc
import nm_green as ng
import numpy as np
import scipy.sparse as sps

FOUR_PI = 4.0 * math.pi
CREASE_COS = math.cos(math.radians(45.0))

# Dunavant degree-5, 7 points (barycentric, weights summing to 1)
_D7_A = np.array([[1 / 3, 1 / 3, 1 / 3],
                  [0.0597158717, 0.4701420641, 0.4701420641], [0.4701420641, 0.0597158717, 0.4701420641],
                  [0.4701420641, 0.4701420641, 0.0597158717],
                  [0.7974269853, 0.1012865073, 0.1012865073], [0.1012865073, 0.7974269853, 0.1012865073],
                  [0.1012865073, 0.1012865073, 0.7974269853]])
_D7_W = np.array([0.225, 0.1323941527, 0.1323941527, 0.1323941527, 0.1259391805, 0.1259391805, 0.1259391805])
_D7_A[1:4] /= _D7_A[1:4].sum(axis=1, keepdims=True)
_D7_A[4:] /= _D7_A[4:].sum(axis=1, keepdims=True)
_D7_W = _D7_W / _D7_W.sum()


# --------------------------------------------------------------------------------------------
# tangential gradient
# --------------------------------------------------------------------------------------------

def _unfolded(mesh: nc.TriMesh, i: int, j: int, e1, e2):
    """In-plane coordinates of the centroid of edge neighbor j unfolded about the shared edge into the plane of
    triangle i (the surface distance across a crease is kept)."""
    sh = [v for v in mesh.F[i] if v in mesh.F[j]]
    p, q = mesh.V[sh[0]], mesh.V[sh[1]]
    e = (q - p) / np.linalg.norm(q - p)
    cj = mesh.centroid[j] - p
    al = cj @ e
    be = np.linalg.norm(cj - al * e)
    ci = mesh.centroid[i] - p
    wi = ci - (ci @ e) * e
    wi /= np.linalg.norm(wi)
    d = p + al * e - be * wi - mesh.centroid[i]
    return np.array([d @ e1, d @ e2])


def gradient_operator(mesh: nc.TriMesh):
    """Sparse (3 nt, nt): rows 3i..3i+2 give the in-plane (tangential) gradient of a piecewise-constant field
    at triangle i from a least-squares fit over its edge neighbors, each neighbor's centroid unfolded about the
    shared edge into the plane of i. Neighbors across a crease (normals more than 45 degrees apart: the keel,
    stem and stern lines where the port and starboard sheets meet) are excluded, since the surface gradient is
    one-sided there. Where fewer than two edge neighbors give a well-posed fit, the vertex neighbors on the same
    side of any crease are added (projected on the plane)."""
    nb = mesh.edge_neighbors()
    vnb = None
    rows, cols, vals = [], [], []
    n = mesh.normal
    c = mesh.centroid
    for i in range(mesh.nt):
        js = [j for j in nb[i] if n[i] @ n[j] > CREASE_COS]
        e1 = mesh.tri[i, 1] - mesh.tri[i, 0]
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(n[i], e1)
        D = np.array([_unfolded(mesh, i, j, e1, e2) for j in js]) if js else np.zeros((0, 2))
        if len(js) < 2 or np.linalg.cond(D.T @ D) > 1e6:
            if vnb is None:
                vnb = mesh.vertex_neighbors()
            extra = [j for j in vnb[i] if j not in js and n[i] @ n[j] > CREASE_COS]
            dx = c[extra] - c[i]
            D = np.concatenate([D, np.stack([dx @ e1, dx @ e2], axis=1)])
            js = js + extra
        P = np.linalg.pinv(D)                     # (2, k): g = P (phi_j - phi_i)
        W3 = np.outer(e1, P[0]) + np.outer(e2, P[1])   # (3, k)
        for comp in range(3):
            rows += [3 * i + comp] * (len(js) + 1)
            cols += js + [i]
            vals += list(W3[comp]) + [-W3[comp].sum()]
    return sps.csr_matrix((vals, (rows, cols)), shape=(3 * mesh.nt, mesh.nt))


def tangential_a(mesh: nc.TriMesh, Gop, phi_full):
    """a = n x grad(phit) per triangle (nt, 3)."""
    g = (Gop @ phi_full).reshape(-1, 3)
    return np.cross(mesh.normal, g)


# --------------------------------------------------------------------------------------------
# accurate near-pair quadrature of the analytic parts
# --------------------------------------------------------------------------------------------

def _clip_x(tri, x0):
    """Pieces (list of (3, 3)) of a triangle on either side of the plane x = x0."""
    s = tri[:, 0] - x0
    if np.all(s >= 0) or np.all(s <= 0):
        return [tri]
    pos = s > 0
    if pos.sum() == 1:
        lone = int(np.nonzero(pos)[0][0])
    else:
        lone = int(np.nonzero(~pos)[0][0])
    a = tri[lone]
    b = tri[(lone + 1) % 3]
    c = tri[(lone + 2) % 3]
    sa, sb, sc = s[lone], s[(lone + 1) % 3], s[(lone + 2) % 3]
    pab = a + (b - a) * (sa / (sa - sb))
    pac = a + (c - a) * (sa / (sa - sc))
    return [np.array([a, pab, pac]), np.array([pab, b, c]), np.array([pab, c, pac])]


def _duffy_pieces(P, tri, n=12):
    """Points and weights on the triangle split at its interior point P (singular vertex), Duffy coordinates."""
    xg, wg = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (xg + 1)
    wu = 0.5 * wg
    U, V = np.meshgrid(u, u, indexing="ij")
    W = np.outer(wu, wu) * U
    pts, wts = [], []
    for k in range(3):
        B, C = tri[k], tri[(k + 1) % 3]
        a2 = np.linalg.norm(np.cross(B - P, C - P))
        if a2 < 1e-14 * np.linalg.norm(B - C) ** 2:
            continue
        q = P[None, None, :] + U[..., None] * ((B - P)[None, None, :] + V[..., None] * (C - B)[None, None, :])
        pts.append(q.reshape(-1, 3))
        wts.append((W * a2).ravel())
    return pts, wts


def _rule7(tris):
    """Degree-5 points and weights on triangles (m, 3, 3)."""
    pts = np.einsum("qk,mkd->mqd", _D7_A, tris)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return pts.reshape(-1, 3), (area[:, None] * _D7_W[None, :]).ravel()


def _subdivide(tris):
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
    return np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1),
                           np.stack([ab, bc, ca], 1)])


def _adaptive_points(x, tris, eta=0.5, max_depth=8):
    """Points and weights for the analytic kernels at field point x over the triangles tris (m, 3, 3) that do
    not contain x: subdivide until size <= eta * min(|c - x|, rho'(c)) (rho' the distance to the image line)."""
    pts, wts = [], []
    cur = tris
    for depth in range(max_depth + 1):
        if cur.shape[0] == 0:
            break
        c = cur.mean(axis=1)
        size = np.sqrt(np.max(np.sum((cur - np.roll(cur, 1, axis=1)) ** 2, axis=2), axis=1))
        dist = np.linalg.norm(c - x, axis=1)
        rho = np.hypot(c[:, 1] - x[1], c[:, 2] + x[2])
        ok = size <= eta * np.minimum(dist, rho)
        if depth == max_depth:
            ok[:] = True
        if np.any(ok):
            p, w = _rule7(cur[ok])
            pts.append(p)
            wts.append(w)
        cur = _subdivide(cur[~ok]) if np.any(~ok) else cur[:0]
    return np.concatenate(pts), np.concatenate(wts)


def near_pair_integral(x, tri, self_pair):
    """Accurate integral over one source triangle of the analytic parts (G_R, Gv_A y, Gv_A z). The vertices
    are first put in a mirror-invariant order (by x, z, |y|), so that a pair and its port-starboard mirror use
    mirror-image quadratures (the symmetric reduction then reproduces the full evaluation to round-off)."""
    tri = tri[np.lexsort((np.abs(tri[:, 1]), tri[:, 2], tri[:, 0]))]
    pieces = _clip_x(tri, x[0])
    out = np.zeros(3)
    if self_pair:
        for pc in pieces:
            # the collocation point lies on the clip line (or inside the single piece): Duffy from it
            pts, wts = _duffy_pieces(x, pc)
            for p, w in zip(pts, wts):
                g = ng.analytic_parts(x[None, :], p)
                out += np.array([np.dot(w, g[0]), np.dot(w, g[1]), np.dot(w, g[2])])
        return out
    p, w = _adaptive_points(x, np.array(pieces))
    g = ng.analytic_parts(x[None, :], p)
    return np.array([np.dot(w, g[0]), np.dot(w, g[1]), np.dot(w, g[2])])


def near_pairs(mesh: nc.TriMesh, rows: np.ndarray, c_near: float = 2.0):
    """(i, j) pairs (i in rows, the collocation triangles) that need the accurate analytic quadrature: near the
    field point, near its image line, or straddling the plane xi = x_i."""
    c = mesh.centroid
    size = mesh.size
    xmin, xmax = mesh.tri[:, :, 0].min(axis=1), mesh.tri[:, :, 0].max(axis=1)
    I, J = [], []
    step = max(1, int(2e7 // mesh.nt))
    for s in range(0, rows.size, step):
        r = rows[s:s + step]
        x = c[r]
        d = np.linalg.norm(x[:, None, :] - c[None, :, :], axis=2)
        rho = np.hypot(x[:, None, 1] - c[None, :, 1], x[:, None, 2] + c[None, :, 2])
        m = (d < c_near * size[None, :]) | (rho < c_near * size[None, :]) | \
            ((xmin[None, :] < x[:, None, 0]) & (xmax[None, :] > x[:, None, 0]))
        ii, jj = np.nonzero(m)
        I.append(r[ii])
        J.append(jj)
    return np.concatenate(I), np.concatenate(J)


def _corr_job(args):
    tri, cen, area, I, J = args
    out = np.zeros((I.size, 3))
    for k, (i, j) in enumerate(zip(I, J)):
        x = cen[i]
        acc = near_pair_integral(x, tri[j], i == j)
        p7, w7 = _rule7(tri[j][None])
        w7 = np.where(np.linalg.norm(p7 - x, axis=1) >= 1e-9 * math.sqrt(area[j]), w7, 0.0)   # as the GPU rule
        with np.errstate(divide="ignore", invalid="ignore"):
            pt = [np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for v in ng.analytic_parts(x[None, :], p7)]
        out[k] = acc - np.array([w7 @ pt[0], w7 @ pt[1], w7 @ pt[2]])
    return out


def near_corrections(mesh: nc.TriMesh, rows: np.ndarray, workers: int = 4):
    """Corrections (accurate - one-point) of the analytic parts for the near pairs; independent of the speed."""
    I, J = near_pairs(mesh, rows)
    nblk = max(1, workers * 8)
    edges = np.linspace(0, I.size, nblk + 1).astype(int)
    jobs = [(mesh.tri, mesh.centroid, mesh.area, I[a:b], J[a:b]) for a, b in zip(edges[:-1], edges[1:])]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_corr_job, jobs))
    return I, J, np.concatenate(parts)


# --------------------------------------------------------------------------------------------
# influence matrices and the iteration
# --------------------------------------------------------------------------------------------

class Influence:
    """Rows: collocation triangles (port half for a symmetric mesh); columns: every source triangle. Holds on
    the GPU g = Sum_j n_x,j Int G (the Hogner sum), and My, Mz = Int Gv_y, Int Gv_z."""

    def __init__(self, mesh: nc.TriMesh, U: float, corr=None, cstep: float = 3.0, workers: int = 4,
                 sym: bool | None = None):
        import cupy as cp
        self.mesh, self.U = mesh, U
        self.k0 = nc.G / U**2
        self.sym = mesh.sym if sym is None else sym
        self.rows = np.arange(mesh.n_port) if self.sym else np.arange(mesh.nt)
        t0 = time.time()
        sp = np.concatenate([mesh.centroid, mesh.area[:, None]], axis=1)
        out, npan = ng.pair_values(mesh.centroid[self.rows], sp, self.k0, cstep=cstep, count=True, tri=mesh.tri)
        cp.cuda.Device().synchronize()
        self.t_gpu = time.time() - t0
        self.panels_mean = float(npan.mean())
        del npan
        t1 = time.time()
        if corr is None:
            corr = near_corrections(mesh, self.rows, workers)
        I, J, dv = corr
        self.t_near = time.time() - t1
        self.n_near = int(I.size)
        pos = {int(r): k for k, r in enumerate(self.rows)}
        Ir = np.array([pos[int(i)] for i in I]) if I.size else I
        flat = out.reshape(-1, 3)
        idx = cp.asarray(Ir * mesh.nt + J)
        for comp in range(3):
            cp.add.at(flat[:, comp], idx, cp.asarray(dv[:, comp]))
        nx = cp.asarray(mesh.normal[:, 0])
        self.g = (out[:, :, 0] @ nx).get()
        self.My = cp.ascontiguousarray(out[:, :, 1])
        self.Mz = cp.ascontiguousarray(out[:, :, 2])
        del out, flat
        self.corr = corr

    def phi_hogner(self):
        return self.g / FOUR_PI

    def psi(self, a):
        import cupy as cp
        v = self.My @ cp.asarray(a[:, 1]) + self.Mz @ cp.asarray(a[:, 2])
        return v.get() / FOUR_PI

    def full(self, phi_rows):
        if not self.sym:
            return phi_rows
        return np.concatenate([phi_rows, phi_rows])


def iterate(inf: Influence, Gop, th, w, max_iter: int = 6, tol: float = 0.01, regions=None, xp=None):
    """The NM iteration from phit^0 = 0. Returns the record of every iterate (C_W-free: R_W and H) and the
    final potential and tangential field."""
    import cupy as cp
    xp = xp or cp
    mesh, U = inf.mesh, inf.U
    phiH = inf.phi_hogner()
    regions = regions or {"all": np.ones(mesh.nt, bool)}
    recs = []
    phi = np.zeros_like(phiH)
    a = None
    R_prev = None
    for k in range(1, max_iter + 1):
        a_prev = tangential_a(mesh, Gop, inf.full(phi)) if k > 1 else np.zeros((mesh.nt, 3))
        phi = phiH + (inf.psi(a_prev) if k > 1 else 0.0)
        a = tangential_a(mesh, Gop, inf.full(phi))
        H = nc.kochin_nm(mesh, U, th, a, regions, xp)
        R = nc.resistance(U, th, w, H["all"] if "all" in H else sum(H.values()))
        ch = abs(R / R_prev - 1) if R_prev else None
        recs.append({"iterate": k, "R_W": R, "change": ch, "phi_rms": float(np.sqrt(np.mean(phi**2)))})
        R_prev = R
        if ch is not None and ch <= tol:
            break
    converged = recs[-1]["change"] is not None and recs[-1]["change"] <= tol
    return {"iterates": recs, "converged": converged, "phi": phi, "a": a, "H": H}
