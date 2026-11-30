# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kochin function of the panel solution and its propagation.

    H(kappa, q, p) = -(1/4pi) Int_SH (E dphi/dn - phi dE/dn) dS                 hull, n into the fluid
                     + (U^2/(4 pi g)) Oint_C (E phi_x - phi E_x) nu_x ds           waterline
                     + (1/(4 pi g)) Int_SF f_D E dA                                double-body forcing
                     + (1/4pi)(kappa - U^2 q^2/g) Int_AW phi_int E dA              zero on the curve
    E = exp(kappa z - i (q x + p y)),  kappa = sqrt(q^2 + p^2),  dphi/dn = U n_x on the hull,
    f_D = U^2 phi_xx + 2 Phi_l^2 Phi_ll - d/dl(Phi_l^2 dphi/dl)  (the same grid operator for both
    derivatives, so f_D vanishes identically where the base flow is uniform).

Quadrature: Gauss-Legendre on the flat hull panels with an order that resolves
the band (min(k_max, 30/|z_top|) per panel); the waterline as a piecewise-linear line sampled finely;
the free-surface forcing and the waterplane term as panel point masses with a Gaussian smoothing of
width half the panel size (the point sums would alias at 2 pi / Delta_F inside the band).

Propagation: the steady spectral evaluator of the benchmark (benchmark_common._cut_block, the
kelvin_spectral steady kernel) with the ray Kochin function taken from these terms (both signs of the
cross-track wavenumber), and the far field and R_W of w0_common.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import benchmark_common as bc
import kelvin_spectral as ksp
import numpy as np
import panel_dawson as pd
import panel_geometry as pg
import panel_influence as pi
import w0_common as wc

G = wc.G
FOUR_PI = 4.0 * math.pi


@dataclass
class TermSet:
    """Point terms sum (a + kappa b + q c + p d) exp(kappa z - i(q x + p y)) times exp(-(kappa s)^2 / 2)."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray
    smooth: float = 0.0
    aw: bool = False                 # multiply by (kappa - U^2 q^2 / g) (the waterplane term)

    def select(self, mask):
        return TermSet(self.x[mask], self.y[mask], self.z[mask], self.a[mask], self.b[mask], self.c[mask],
                       self.d[mask], self.smooth, self.aw)

    @property
    def size(self):
        return self.x.size


@dataclass
class Kochin:
    U: float
    terms: dict                       # name -> TermSet
    info: dict

    @property
    def k0(self):
        return G / self.U**2

    def points(self, kappa, q, p, names=None) -> np.ndarray:
        """Direct sums at arbitrary (kappa, q, p) (broadcast, 1-D)."""
        kappa, q, p = np.broadcast_arrays(np.asarray(kappa, float), np.asarray(q, float), np.asarray(p, float))
        kf, qf, pf = kappa.ravel(), q.ravel(), p.ravel()
        out = np.zeros(kf.size, complex)
        for name, t in self.terms.items():
            if names is not None and name not in names:
                continue
            if t.size == 0:
                continue
            step = max(1, int(2e7 // t.size))
            for s in range(0, kf.size, step):
                k, qq, pp = kf[s:s + step, None], qf[s:s + step, None], pf[s:s + step, None]
                E = np.exp(k * t.z[None, :] - 1j * (qq * t.x[None, :] + pp * t.y[None, :]))
                coef = t.a[None, :] + k * t.b[None, :] + qq * t.c[None, :] + pp * t.d[None, :]
                val = np.sum(coef * E, axis=1)
                if t.smooth:
                    val *= np.exp(-0.5 * (k[:, 0] * t.smooth) ** 2)
                if t.aw:
                    val *= (k[:, 0] - self.U**2 * qq[:, 0] ** 2 / G)
                out[s:s + step] += val
        return out.reshape(kappa.shape)

    def ray(self, kappa: np.ndarray, alpha: float, names=None, block: int = 64) -> np.ndarray:
        """H on the ray q = kappa cos(alpha), p = kappa sin(alpha), at the uniform kappa_n = n dk
        (n = 0..N): powers of zeta_p = exp(dk (z - i u)) by blocks, summed with complex matrix products."""
        c, s = math.cos(alpha), math.sin(alpha)
        N = kappa.size
        dk = kappa[1] - kappa[0]
        nb = (N + block - 1) // block
        out = np.zeros(N, complex)
        for name, t in self.terms.items():
            if (names is not None and name not in names) or t.size == 0:
                continue
            u = c * t.x + s * t.y
            zeta = np.exp(dk * (t.z - 1j * u))
            alpha_p = t.a
            beta_p = t.b + c * t.c + s * t.d
            S = np.zeros(N, complex)
            # depth groups: a point at depth z contributes only for kappa <= 36 / |z| (exp(-36) = 2e-16)
            zmin = np.minimum(t.z, 0.0)
            kcut = np.where(zmin < 0, 36.0 / np.maximum(-zmin, 1e-300), np.inf)
            nmax_p = np.minimum(N, np.ceil(kcut / dk).astype(np.int64) + 1) if np.all(np.isfinite(kcut)) else None
            if nmax_p is None:
                groups = [(np.arange(t.size), N)]
            else:
                edges_n = np.unique(np.minimum(N, (N * 0.5 ** np.arange(8)).astype(np.int64)))
                gid = np.searchsorted(edges_n, nmax_p)
                groups = []
                for g in np.unique(gid):
                    sel = np.nonzero(gid == g)[0]
                    groups.append((sel, int(min(N, edges_n[min(g, edges_n.size - 1)]))))
            for sel, nmax in groups:
                if sel.size == 0 or nmax <= 0:
                    continue
                nbg = (nmax + block - 1) // block
                zt = zeta[sel]
                W = np.empty((block, sel.size), complex)
                W[0] = 1.0
                for j in range(1, block):
                    W[j] = W[j - 1] * zt
                zB = W[-1] * zt
                V = np.empty((sel.size, nbg), complex)
                V[:, 0] = 1.0
                for b in range(1, nbg):
                    V[:, b] = V[:, b - 1] * zB
                Ma = W @ (alpha_p[sel][:, None] * V)
                Mb = W @ (beta_p[sel][:, None] * V)
                m = min(N, nbg * block)
                S[:m] += Ma.T.ravel()[:m] + kappa[:m] * Mb.T.ravel()[:m]
            if t.smooth:
                S *= np.exp(-0.5 * (kappa * t.smooth) ** 2)
            if t.aw:
                S *= kappa - self.U**2 * (kappa * c) ** 2 / G
            out += S
        return out

    def curve(self, theta: np.ndarray, names=None, workers: int = 8) -> np.ndarray:
        K = self.k0 / np.cos(theta) ** 2
        return self.points_parallel(K, K * np.cos(theta), K * np.sin(theta), names, workers)

    def points_parallel(self, kappa, q, p, names=None, workers: int = 8) -> np.ndarray:
        """points() over chunks in worker processes (the direct sums are single-threaded)."""
        kappa, q, p = (np.asarray(v, float).ravel() for v in (kappa, q, p))
        npts = sum(t.size for t in self.terms.values())
        if workers <= 1 or kappa.size * npts < 2e7:
            return self.points(kappa, q, p, names)
        edges = np.linspace(0, kappa.size, workers + 1).astype(int)
        jobs = [(self, kappa[a:b], q[a:b], p[a:b], names) for a, b in zip(edges[:-1], edges[1:])]
        with ProcessPoolExecutor(workers, initializer=pi._set_threads) as pool:
            parts = list(pool.map(_points_job, jobs))
        return np.concatenate(parts)

    def extent(self) -> float:
        r = 0.0
        for t in self.terms.values():
            if t.size:
                r = max(r, float(np.max(np.hypot(t.x, t.y))))
        return r


def _points_job(args):
    K, kappa, q, p, names = args
    return K.points(kappa, q, p, names)


# --------------------------------------------------------------------------------------------
# building the terms from a solution
# --------------------------------------------------------------------------------------------

def _gauss_on_panels(P: pi.PanelSet, kmax: float, z_top: np.ndarray):
    """Gauss-Legendre points and weights on the flat (projected) panels; per panel an order that resolves
    exp(kappa z - i k.x) up to k_eff = min(kmax, 30/|z_top|)."""
    pts, wts, owner = [], [], []
    for j in range(P.size):
        lv = P.lv[j]
        e1 = np.linalg.norm(lv[1] - lv[0]) + np.linalg.norm(lv[2] - lv[3])
        e2 = np.linalg.norm(lv[3] - lv[0]) + np.linalg.norm(lv[2] - lv[1])
        keff = min(kmax, 30.0 / max(abs(z_top[j]), 1e-12))
        n1 = int(min(24, max(2, math.ceil(0.35 * keff * 0.5 * e1) + 2)))
        n2 = int(min(24, max(2, math.ceil(0.35 * keff * 0.5 * e2) + 2)))
        x1, w1 = np.polynomial.legendre.leggauss(n1)
        x2, w2 = np.polynomial.legendre.leggauss(n2)
        XI, ET = np.meshgrid(x1, x2, indexing="ij")
        WW = np.outer(w1, w2)
        # bilinear map of the local quadrilateral
        N0 = 0.25 * (1 - XI) * (1 - ET); N1 = 0.25 * (1 + XI) * (1 - ET)
        N2 = 0.25 * (1 + XI) * (1 + ET); N3 = 0.25 * (1 - XI) * (1 + ET)
        X = N0 * lv[0, 0] + N1 * lv[1, 0] + N2 * lv[2, 0] + N3 * lv[3, 0]
        Y = N0 * lv[0, 1] + N1 * lv[1, 1] + N2 * lv[2, 1] + N3 * lv[3, 1]
        dXdxi = 0.25 * (-(1 - ET) * lv[0, 0] + (1 - ET) * lv[1, 0] + (1 + ET) * lv[2, 0] - (1 + ET) * lv[3, 0])
        dXdet = 0.25 * (-(1 - XI) * lv[0, 0] - (1 + XI) * lv[1, 0] + (1 + XI) * lv[2, 0] + (1 - XI) * lv[3, 0])
        dYdxi = 0.25 * (-(1 - ET) * lv[0, 1] + (1 - ET) * lv[1, 1] + (1 + ET) * lv[2, 1] - (1 + ET) * lv[3, 1])
        dYdet = 0.25 * (-(1 - XI) * lv[0, 1] - (1 + XI) * lv[1, 1] + (1 + XI) * lv[2, 1] + (1 - XI) * lv[3, 1])
        J = np.abs(dXdxi * dYdet - dXdet * dYdxi)
        g = P.c[j][None, :] + X.ravel()[:, None] * P.e1[j][None, :] + Y.ravel()[:, None] * P.e2[j][None, :]
        pts.append(g)
        wts.append((WW * J).ravel())
        owner.append(np.full(g.shape[0], j))
    return np.concatenate(pts), np.concatenate(wts), np.concatenate(owner)


def grid_neighbors(fs: pd.FSGrid):
    """Neighbors of every FS panel: along its strip (pos +- 1) and across (the adjacent strips on the same
    side, nearest centroid in x)."""
    n = fs.quads.shape[0]
    cen = fs.quads.mean(axis=1)
    key = {(int(s), int(p)): i for i, (s, p) in enumerate(zip(fs.strip, fs.pos))}
    nb = [[] for _ in range(n)]
    strips = {}
    for i in range(n):
        strips.setdefault(int(fs.strip[i]), []).append(i)
    xs_of = {s: np.array([cen[i, 0] for i in idx]) for s, idx in strips.items()}
    for i in range(n):
        s, p = int(fs.strip[i]), int(fs.pos[i])
        for dp in (-1, 1):
            j = key.get((s, p + dp))
            if j is not None:
                nb[i].append(j)
        for ds in (-1, 1):
            t = s + ds
            if t in strips and fs.side[strips[t][0]] == fs.side[i]:
                k = int(np.argmin(np.abs(xs_of[t] - cen[i, 0])))
                j = strips[t][k]
                if abs(cen[j, 0] - cen[i, 0]) < 0.75 * fs.delta + 1e-9:
                    nb[i].append(j)
    return nb


def ls_gradient(cen: np.ndarray, f: np.ndarray, nb: list) -> np.ndarray:
    """(n, 2) least-squares gradient of f on the FS centroids from the neighbors (a linear operator, the
    same one for every field)."""
    g = np.zeros((cen.shape[0], 2))
    for i, js in enumerate(nb):
        if len(js) < 2:
            continue
        d = cen[js, :2] - cen[i, :2]
        df = f[js] - f[i]
        sol, *_ = np.linalg.lstsq(d, df, rcond=None)
        g[i] = sol
    return g


def _surface_terms(P: pi.PanelSet, gp, gw, own, phi, dphidn, U, sym, phibar):
    """-(1/4pi) sum w (E dphi/dn - (phi - phibar) dE/dn) with dE/dn = (kappa n_z - i q n_x - i p n_y) E."""
    n = P.n[own]
    ph = phi - phibar
    a = (-(1.0 / FOUR_PI) * gw * dphidn).astype(complex)
    b = ((1.0 / FOUR_PI) * gw * ph * n[:, 2]).astype(complex)
    c = (1.0 / FOUR_PI) * gw * ph * (-1j * n[:, 0])
    d = (1.0 / FOUR_PI) * gw * ph * (-1j * n[:, 1])
    X, Y, Z = gp[:, 0], gp[:, 1], gp[:, 2]
    if sym:     # the mirror image: y -> -y, n_y -> -n_y, phi even
        X, Y, Z = np.concatenate([X, X]), np.concatenate([Y, -Y]), np.concatenate([Z, Z])
        a, b, c, d = np.concatenate([a, a]), np.concatenate([b, b]), np.concatenate([c, c]), np.concatenate([d, -d])
    return X, Y, Z, a, b, c, d


def build_kochin(sol: pd.WaveSolution, sb: pg.SpeedBody | None, kmax: float, workers=None,
                 fs_smooth: float = 0.5, split_hull: bool = False, face_quads: np.ndarray | None = None) -> Kochin:
    """The Kochin terms of a wave solution (sym: the port half and its mirror image).

    phi enters the hull, waterline and waterplane terms through phi - phibar (phibar the mean of phi on
    the hull's waterline): for a constant phi the three terms cancel identically at every kappa (Green's
    theorem on the hull interior with the divergence theorem on A_W), so the shift changes nothing in the
    identity and removes the large cancellation of the free-surface sheet's near-constant potential.
    The waterline C is the hull panels' own top edges (z = 0), so C bounds exactly the A_W that closes
    the hull surface. face_quads: a dry transom's face (port half when sym), which closes the interior,
    with dphi/dn from the solution (no sheet there)."""
    U = sol.U
    terms = {}
    info = {}
    sym = sol.sym
    fs = sol.fsgrid
    cen = sol.fs.base.c
    phi_f, grad_f = sol.field(cen, want_phi=True, workers=workers)
    surf = [sol.hull.base] if sol.hull is not None else []
    Pface = pi.make_panels(face_quads) if face_quads is not None and face_quads.size else None
    if Pface is not None:
        surf.append(Pface)
    edges = []
    for ip, P in enumerate(surf):
        for j in range(P.size):
            v = P.v[j]
            for k in range(4):
                p0, p1 = v[k], v[(k + 1) % 4]
                if abs(p0[2]) < 1e-12 and abs(p1[2]) < 1e-12 and np.linalg.norm(p1 - p0) > 0:
                    nh = P.n[j, :2]
                    if np.linalg.norm(nh) < 1e-9:
                        continue
                    # face edges (ip = 1): their own normal derivative from the solution
                    edges.append((p0, p1, nh / np.linalg.norm(nh), P.n[j], ip == 1))
    h = math.pi / (2.0 * kmax)
    wl_pts = np.zeros((0, 3))
    phibar = 0.0
    if edges:
        pts_l, w_l, nu_l, n_l, f_l = [], [], [], [], []
        for p0, p1, nu, nn, isface in edges:
            Ls = float(np.linalg.norm(p1 - p0))
            n_s = max(2, int(math.ceil(Ls / h)))
            s = (np.arange(n_s) + 0.5) / n_s
            pts_l.append(p0[None, :] + s[:, None] * (p1 - p0)[None, :])
            w_l.append(np.full(n_s, Ls / n_s))
            nu_l.append(np.repeat(nu[None, :], n_s, axis=0))
            n_l.append(np.repeat(nn[None, :], n_s, axis=0))
            f_l.append(np.full(n_s, isface))
        wl_pts, wl_w, wl_nu = np.concatenate(pts_l), np.concatenate(w_l), np.concatenate(nu_l)
        wl_n, wl_face = np.concatenate(n_l), np.concatenate(f_l)
        wl_pts[:, 2] = 0.0
        phi_wl, grad_wl = sol.field(wl_pts, want_phi=True, workers=workers)
        phix_wl = _phix_tangential(sol, wl_pts, wl_nu, wl_n, wl_face, phi_wl, grad_wl, U)
        phibar = float(np.sum(wl_w * phi_wl) / np.sum(wl_w))
    info["phibar"] = phibar
    # ---- hull (and a dry face)
    if sol.hull is not None:
        P = sol.hull.base
        gp, gw, own = _gauss_on_panels(P, kmax, P.v[:, :, 2].max(axis=1))
        phi, _ = sol.field(gp, want_phi=True, workers=workers)
        dn_bc = U * P.n[own, 0]
        if getattr(sol, "vn", None) is not None:
            dn_bc = dn_bc + sol.vn[own]
        X, Y, Z, a, b, c, d = _surface_terms(P, gp, gw, own, phi, dn_bc, U, sym, phibar)
        if Pface is not None:
            gpf, gwf, ownf = _gauss_on_panels(Pface, kmax, Pface.v[:, :, 2].max(axis=1))
            phif, gradf = sol.field(gpf, want_phi=True, workers=workers)
            dn = np.einsum("ij,ji->i", Pface.n[ownf], gradf)
            Xf, Yf, Zf, af, bf, cf, df = _surface_terms(Pface, gpf, gwf, ownf, phif, dn, U, sym, phibar)
            X, Y, Z = np.concatenate([X, Xf]), np.concatenate([Y, Yf]), np.concatenate([Z, Zf])
            a, b, c, d = np.concatenate([a, af]), np.concatenate([b, bf]), np.concatenate([c, cf]), np.concatenate([d, df])
        if split_hull:
            zc = np.zeros(X.size, complex)
            terms["hull_source"] = TermSet(X, Y, Z, a, zc, zc, zc)
            terms["hull_dipole"] = TermSet(X, Y, Z, zc, b, c, d)
        else:
            terms["hull"] = TermSet(X, Y, Z, a, b, c, d)
        info["hull_points"] = int(X.size)
    # ---- known Rankine sources in the fluid (the stern model's wake): H_R = sum m E
    if sol.extra_source is not None:
        x, y, z, m = (np.atleast_1d(v) for v in sol.extra_source)
        zc = np.zeros(x.size, complex)
        terms["wake"] = TermSet(x, y, z, m.astype(complex), zc, zc, zc)
    # ---- waterline term
    if wl_pts.shape[0]:
        coef = U**2 / (FOUR_PI * G) * wl_w * wl_nu[:, 0]
        A = (coef * phix_wl).astype(complex)
        Cc = coef * 1j * (phi_wl - phibar)
        X, Y = wl_pts[:, 0], wl_pts[:, 1]
        if sym:
            X, Y, A, Cc = np.concatenate([X, X]), np.concatenate([Y, -Y]), np.concatenate([A, A]), np.concatenate([Cc, Cc])
        zero = np.zeros(X.size, complex)
        terms["waterline"] = TermSet(X, Y, np.zeros(X.size), A, zero, Cc, zero)
    # ---- free-surface forcing: f_D by one grid operator
    nb = grid_neighbors(fs)
    t = sol.t
    Gl = sol.Phil**2 * (-U * t[:, 0] + np.einsum("ij,ji->i", t, grad_f))
    gx_phix = ls_gradient(cen, grad_f[0], nb)[:, 0]
    gG = ls_gradient(cen, Gl, nb)
    gPl = ls_gradient(cen, sol.Phil, nb)
    Phill = np.einsum("ij,ij->i", t[:, :2], gPl)
    f_D = U**2 * gx_phix + 2.0 * sol.Phil**2 * Phill - np.einsum("ij,ij->i", t[:, :2], gG)
    w = sol.fs.base.area * f_D / (FOUR_PI * G)
    keep = np.abs(w) > 1e-7 * np.max(np.abs(w)) if np.any(w) else np.zeros(w.size, bool)
    info["fs_points_kept"] = int(keep.sum())          # f_D vanishes away from the hull (uniform base flow)
    X, Y = cen[keep, 0], cen[keep, 1]
    w = w[keep]
    a = w.astype(complex)
    if sym:
        X, Y, a = np.concatenate([X, X]), np.concatenate([Y, -Y]), np.concatenate([a, a])
    zero = np.zeros(X.size, complex)
    terms["fs"] = TermSet(X, Y, np.zeros(X.size), a, zero, zero, zero, smooth=fs_smooth * fs.delta)
    info["f_D_rms"] = float(np.sqrt(np.mean(f_D**2)))
    info["f_D_max"] = float(np.max(np.abs(f_D)))
    # ---- waterplane (off the curve only)
    if sb is not None:
        top = sb.top_wave
        if sym:
            top = pd.port_half(pd.split_at_centerplane(top))
        Pl = pi.make_panels(top)
        ctop = Pl.c.copy()
        ctop[:, 2] = -1e-9 * max(1.0, float(np.max(np.abs(ctop))))
        phi_i, _ = sol.field(ctop, want_phi=True, workers=workers)
        wa = (Pl.area * (phi_i - phibar) / FOUR_PI).astype(complex)
        X, Y = ctop[:, 0], ctop[:, 1]
        if sym:
            X, Y, wa = np.concatenate([X, X]), np.concatenate([Y, -Y]), np.concatenate([wa, wa])
        zero = np.zeros(X.size, complex)
        terms["aw"] = TermSet(X, Y, np.zeros(X.size), wa, zero, zero, zero,
                              smooth=0.5 * float(np.sqrt(np.median(Pl.area))), aw=True)
    return Kochin(U, terms, info)


def _interp_on_edges(edges, vert, phi_v, pts):
    """phi on each waterline edge, linear between its end vertices."""
    from scipy.spatial import cKDTree
    tree = cKDTree(vert)
    out = np.zeros(pts.shape[0])
    k = 0
    h_pts = pts
    # the points were generated edge by edge in order: rebuild the per-edge spans
    idx = 0
    for p0, p1, _ in edges:
        L = float(np.linalg.norm(p1 - p0))
        seg = []
        while idx < h_pts.shape[0]:
            q = h_pts[idx]
            t = float((q - p0) @ (p1 - p0)) / (L * L)
            if 0.0 <= t <= 1.0 and np.linalg.norm(p0 + t * (p1 - p0) - q) <= 1e-9 * (1.0 + L):
                seg.append((idx, t))
                idx += 1
            else:
                break
        if not seg:
            continue
        i0 = tree.query(p0)[1]
        i1 = tree.query(p1)[1]
        for j, t in seg:
            out[j] = (1 - t) * phi_v[i0] + t * phi_v[i1]
    return out


def _phix_tangential(sol, pts, nu, nrm, isface, phi, grad, U):
    """phi_x on C (fluid side) = t_x dphi/ds + nu_x dphi/dnu: the tangential derivative of phi (continuous)
    along C, ordered by x on each side, and the normal derivative from the hull condition, dphi/dnu =
    U n_x / |n_h| (the flare term n_z phi_z / |n_h| neglected). On a dry face's edge the
    representation's own gradient is used (no condition there)."""
    out = np.zeros(pts.shape[0])
    side = np.sign(pts[:, 1] + 1e-12 * (1 + np.abs(pts[:, 0])))
    hull = ~isface
    for sgn in (1.0, -1.0):
        idx = np.nonzero(hull & (side == sgn))[0]
        if idx.size < 3:
            continue
        idx = idx[np.argsort(pts[idx, 0])]
        P = pts[idx, :2]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        keep = np.concatenate([[True], np.diff(s) > 1e-12])
        idx, s = idx[keep], s[keep]
        dphids = np.gradient(phi[idx], s, edge_order=1)
        t = np.gradient(pts[idx, :2], s, axis=0, edge_order=1)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-300)[:, None]
        nh = np.linalg.norm(nrm[idx, :2], axis=1)
        dphidnu = U * nrm[idx, 0] / np.maximum(nh, 1e-12)
        out[idx] = t[:, 0] * dphids + nu[idx, 0] * dphidnu
    f = np.nonzero(isface)[0]
    out[f] = grad[0, f]
    return out


def _phix_on_waterline(sol, grad_f, pts, nu):
    """phi_x at waterline points: linear extrapolation along nu from the nearest FS centroid outside C and
    the next one across (role 1 then role 2 of the same station interval; dry rows 1 then 2 behind a
    transom)."""
    fs = sol.fsgrid
    cen = sol.fs.base.c
    out = np.zeros(pts.shape[0])
    r1 = np.nonzero(fs.role == 1)[0]
    dry1 = np.nonzero(fs.dry_row == 1)[0]
    for k, (p, n) in enumerate(zip(pts, nu)):
        if n[0] < -0.9 and dry1.size:
            i = dry1[np.argmin(np.linalg.norm(cen[dry1, :2] - p[:2], axis=1))]
            js = np.nonzero((fs.strip == fs.strip[i]) & (fs.dry_row == 2))[0]
        else:
            i = r1[np.argmin(np.linalg.norm(cen[r1, :2] - p[:2], axis=1))]
            js = np.nonzero((fs.role == 2) & (fs.ist == fs.ist[i]) & (fs.side == fs.side[i]))[0]
        if js.size == 0:
            out[k] = grad_f[0, i]
            continue
        j = js[0]
        d0 = float((cen[i, :2] - p[:2]) @ n)
        d1 = float((cen[j, :2] - p[:2]) @ n)
        out[k] = grad_f[0, i] if abs(d1 - d0) < 1e-12 else (d1 * grad_f[0, i] - d0 * grad_f[0, j]) / (d1 - d0)
    return out


# --------------------------------------------------------------------------------------------
# far field and resistance
# --------------------------------------------------------------------------------------------

def far_field(K: Kochin, kband: float, n_panels: int = 600, order: int = 16, names=None):
    """theta nodes on (-theta_m, theta_m), theta_m where K(theta) = kband, and H on the curve."""
    tm = math.acos(math.sqrt(min(1.0, K.k0 / kband)))
    th, w = wc.theta_grid(tm, n_panels, order)
    th = np.concatenate([-th[::-1], th])
    w = np.concatenate([w[::-1], w])
    return th, w, K.curve(th, names)


def resistance(U: float, th: np.ndarray, w: np.ndarray, H: np.ndarray) -> float:
    """R_W = (pi rho U^2 / 2) int |A|^2 cos^3 dtheta, A = -(4 k0/U) sec^3 H (both signs of theta)."""
    k0 = G / U**2
    return float(math.pi * wc.RHO * U**2 / 2 * np.sum(w * (4 * k0 / U) ** 2 * np.abs(H) ** 2 / np.cos(th) ** 3))


def m2_change(th, w, Ha, Hb, deg=85.0) -> float:
    """M2: the energy-weighted (sec^3) relative L2 change of H(theta), |theta| <= 85 deg."""
    sel = np.abs(th) <= math.radians(deg)
    wt = w[sel] / np.cos(th[sel]) ** 3
    return float(math.sqrt(np.sum(wt * np.abs(Ha[sel] - Hb[sel]) ** 2) / np.sum(wt * np.abs(Hb[sel]) ** 2)))


# --------------------------------------------------------------------------------------------
# cut evaluator (the benchmark's steady kernel, rays from the panel Kochin function)
# --------------------------------------------------------------------------------------------

def _cut_block(args):
    alphas, weights, K, kmax, X, y, N, M, names_list = args[:9]
    # pre: (H on the rays (n_alpha, N + 1), [H at each ray's poles]) computed elsewhere (panel_cuts_gpu)
    pre = args[9] if len(args) > 9 else None
    pi.blas_threads(1)
    U = K.U
    kappa = np.linspace(0.0, kmax, N + 1)
    d = kappa[1]
    acc = np.zeros((len(names_list), X.size), complex)
    nc = N // 2
    kc = kappa[nc]
    h = 2 * math.pi / (M * d)
    sq = np.sqrt(G * kappa)
    kernel = {"kind": "steady"}
    for ia, (al, wa) in enumerate(zip(alphas, weights)):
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
        for i, names in enumerate(names_list):
            H = K.ray(kappa, al, names) if pre is None else pre[0][ia]
            g = -(1.0 / math.pi) * kappa * H * Q
            val = np.zeros(X.size, complex)
            for ir, ((r, dd, m), pi_) in enumerate(zip(roots, pint)):
                hr = (complex(K.points(np.array([r]), np.array([r * c]), np.array([r * s]), names)[0])
                      if pre is None else pre[1][ia][ir])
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
            acc[i] += wa * val
    return 2.0 * acc.real


def evaluate_cuts(K: Kochin, kmax: float, X, y, L: float, workers: int, names_list=(None,), per_osc: float = 1.0,
                  oversample: int = 8, part: tuple | None = None):
    """eta at (X, y) for each subset of terms in names_list (None: all), by the steady spectral evaluator
    with the panel rays. The kappa spacing resolves the largest distance between a cut point and a source
    point (the free-surface forcing extends beyond the hull)."""
    if os.environ.get("W7_CUTS") == "gpu" and list(names_list) == [None]:
        import panel_cuts_gpu  # the Kochin sums on the GPU (validated against this CPU path)
        return panel_cuts_gpu.evaluate_cuts(K, kmax, X, y, L, workers, names_list, per_osc, oversample, part)
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    k0 = G / K.U**2
    r = float(np.max(np.hypot(X, y))) + K.extent()
    dkappa = min(math.pi / (1.1 * r), 0.2 / L)
    N = int(math.ceil(kmax / dkappa))
    M = int(2 ** math.ceil(math.log2(oversample * N)))
    al, wa = bc.alpha_nodes_split(k0, kmax, r, (), per_osc=per_osc)
    if part is not None:            # (index, count): one slice of the alpha nodes (resumable sums)
        i, nparts = part
        e = np.linspace(0, al.size, nparts + 1).astype(int)
        al, wa = al[e[i]:e[i + 1]], wa[e[i]:e[i + 1]]
    nblk = max(1, min(4 * workers, al.size // 8))
    edges = np.linspace(0, al.size, nblk + 1).astype(int)
    jobs = [(al[a:b], wa[a:b], K, kmax, X, y, N, M, list(names_list)) for a, b in zip(edges[:-1], edges[1:])]
    with ProcessPoolExecutor(min(workers, len(jobs)), initializer=pi._set_threads) as pool:
        parts = list(pool.map(_cut_block, jobs))
    return sum(parts), {"alpha_nodes": int(al.size), "N_kappa": N, "M_fft": M, "r": r}


# --------------------------------------------------------------------------------------------
# the same identity on a control box in the fluid (the hull-surface form is ill-conditioned at
# the waterline corner, where the hull sheet meets the free-surface sheet)
# --------------------------------------------------------------------------------------------

def _gl(n):
    return np.polynomial.legendre.leggauss(n)


def box_surface(x0, x1, yh, zb, kmax, sym, h_top=None):
    """Quadrature on the vertical walls of the box [x0, x1] x [-yh, yh] x [zb, 0] (and its bottom face at
    z = zb), normals out of the box. Depth panels graded toward z = 0; horizontal spacing resolving
    exp(i k.x) up to min(kmax, 30/|z|) on each depth panel. sym: only the port half (y >= 0)."""
    pts, wts, nrm = [], [], []
    # depth panels: geometric from |z| = h0 to |zb|
    h0 = h_top or min(0.5 * math.pi / kmax, 0.05 * abs(zb))
    edges = [0.0]
    while edges[-1] > zb:
        d = max(h0, 0.35 * abs(edges[-1]))
        edges.append(max(zb, edges[-1] - d))
    edges = np.array(edges)
    xz, wz = _gl(4)

    def wall(p0, p1, nvec):
        L = np.linalg.norm(p1 - p0)
        for za, zb_ in zip(edges[:-1], edges[1:]):
            zq = 0.5 * (za - zb_) * xz + 0.5 * (za + zb_)
            wq = 0.5 * (za - zb_) * wz
            keff = min(kmax, 30.0 / max(abs(za), 1e-9))
            n_s = max(4, int(math.ceil(L * keff / (0.5 * math.pi))))
            s = (np.arange(n_s) + 0.5) / n_s
            P = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
            for z_, w_ in zip(zq, wq):
                pts.append(np.column_stack([P, np.full(n_s, z_)]))
                wts.append(np.full(n_s, w_ * L / n_s))
                nrm.append(np.repeat(nvec[None, :], n_s, axis=0))
    ylo = 0.0 if sym else -yh
    wall(np.array([x1, ylo]), np.array([x1, yh]), np.array([1.0, 0, 0]))      # bow face
    wall(np.array([x0, ylo]), np.array([x0, yh]), np.array([-1.0, 0, 0]))     # stern face
    wall(np.array([x0, yh]), np.array([x1, yh]), np.array([0, 1.0, 0]))       # port wall
    if not sym:
        wall(np.array([x0, -yh]), np.array([x1, -yh]), np.array([0, -1.0, 0]))
    # bottom face (normal -z)
    keff = min(kmax, 30.0 / abs(zb))
    nx = max(8, int(math.ceil((x1 - x0) * keff / (0.5 * math.pi))))
    ny = max(4, int(math.ceil((yh - ylo) * keff / (0.5 * math.pi))))
    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    ys = ylo + (np.arange(ny) + 0.5) * (yh - ylo) / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts.append(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, zb)]))
    wts.append(np.full(X.size, (x1 - x0) * (yh - ylo) / X.size))
    nrm.append(np.tile(np.array([0, 0, -1.0]), (X.size, 1)))
    return np.concatenate(pts), np.concatenate(wts), np.concatenate(nrm)


def build_kochin_box(sol: pd.WaveSolution, sb, kmax: float, d_box: float, z_box: float, workers=None,
                     fs_smooth: float = 0.5, fs_keep: float = 1e-7) -> Kochin:
    """Section 1.5's identity with the hull S_H replaced by a vertical box S_c around it (d_box beyond the
    waterline's extent, down to z_box, with its bottom face), the waterline C by the box's top edge on the
    free surface, A_W by the plane inside the box, and the forcing f_D taken outside the box only:
        H = -(1/4pi) Int_Sc (E dphi/dn - (phi - phibar) dE/dn) + (U^2/(4 pi g)) Oint_Cc (E phi_x - (phi - phibar) E_x) nu_x
            + (1/(4 pi g)) Int_outside f_D E + (1/4pi)(kappa - U^2 q^2/g) Int_Ac (phi - phibar) E.
    The field on the box comes from the representation (smooth away from the panels); phi, phi_x on C_c
    and phi on A_c from the free-surface collocation values (C1 interpolation) and, inside the waterline,
    the representation at z = 0-."""
    from scipy.interpolate import CloughTocher2DInterpolator
    U = sol.U
    sym = sol.sym
    fs = sol.fsgrid
    cen = sol.fs.base.c
    terms, info = {}, {}
    xa, xf = fs.domain["x_wl_aft"], fs.domain["x_wl_fwd"]
    hb = fs.domain["half_beam"]
    x0, x1, yh = xa - d_box, xf + d_box, hb + d_box
    info.update({"box": [x0, x1, yh, z_box]})
    phi_f, grad_f = sol.field(cen, want_phi=True, workers=workers)
    if getattr(sol, "inner", "point") == "mean":
        grad_f = sol.gradphi_f          # the along-line derivative from the panel mean (P1 fix)
    tt = getattr(sol, "tline", sol.t)
    # C_c: the box's top edge on z = 0 (sampled at pi/(2 kmax)), values interpolated from the FS centroids
    c2 = cen[:, :2]
    pf, gx = phi_f, grad_f[0]
    if sym:
        c2 = np.concatenate([c2, c2 * np.array([1.0, -1.0])])
        pf = np.concatenate([pf, pf])
        gx = np.concatenate([gx, gx])
    I_phi = CloughTocher2DInterpolator(c2, pf)
    I_phx = CloughTocher2DInterpolator(c2, gx)
    h = math.pi / (2.0 * kmax)
    segs = [(np.array([x1, 0.0 if sym else -yh]), np.array([x1, yh]), np.array([1.0, 0.0])),
            (np.array([x0, 0.0 if sym else -yh]), np.array([x0, yh]), np.array([-1.0, 0.0])),
            (np.array([x0, yh]), np.array([x1, yh]), np.array([0.0, 1.0]))]
    if not sym:
        segs.append((np.array([x0, -yh]), np.array([x1, -yh]), np.array([0.0, -1.0])))
    cp, cw, cn = [], [], []
    for p0, p1, nu in segs:
        Ls = float(np.linalg.norm(p1 - p0))
        n_s = max(4, int(math.ceil(Ls / h)))
        s = (np.arange(n_s) + 0.5) / n_s
        cp.append(p0[None, :] + s[:, None] * (p1 - p0)[None, :])
        cw.append(np.full(n_s, Ls / n_s))
        cn.append(np.repeat(nu[None, :], n_s, axis=0))
    cp, cw, cn = np.concatenate(cp), np.concatenate(cw), np.concatenate(cn)
    phi_c = I_phi(cp[:, 0], cp[:, 1])
    phx_c = I_phx(cp[:, 0], cp[:, 1])
    if np.any(~np.isfinite(phi_c)) or np.any(~np.isfinite(phx_c)):
        raise ValueError("control box outside the free-surface domain")
    phibar = float(np.sum(cw * phi_c) / np.sum(cw)) * (1.0 if not sym else 1.0)
    info["phibar"] = phibar
    # S_c
    sp, sw, sn = box_surface(x0, x1, yh, z_box, kmax, sym)
    phi_s, grad_s = sol.field(sp, want_phi=True, workers=workers)
    dn = np.einsum("ij,ji->i", sn, grad_s)
    ph = phi_s - phibar
    a = (-(1.0 / FOUR_PI) * sw * dn).astype(complex)
    b = ((1.0 / FOUR_PI) * sw * ph * sn[:, 2]).astype(complex)
    c = (1.0 / FOUR_PI) * sw * ph * (-1j * sn[:, 0])
    dd = (1.0 / FOUR_PI) * sw * ph * (-1j * sn[:, 1])
    X, Y, Z = sp[:, 0], sp[:, 1], sp[:, 2]
    if sym:   # the starboard half: y -> -y, n_y -> -n_y (the port wall's image is the starboard wall)
        X, Y, Z = np.concatenate([X, X]), np.concatenate([Y, -Y]), np.concatenate([Z, Z])
        a, b, c, dd = np.concatenate([a, a]), np.concatenate([b, b]), np.concatenate([c, c]), np.concatenate([dd, -dd])
    terms["box"] = TermSet(X, Y, Z, a, b, c, dd)
    info["box_points"] = int(sp.shape[0])
    # waterline C_c
    coef = U**2 / (FOUR_PI * G) * cw * cn[:, 0]
    A = (coef * phx_c).astype(complex)
    Cc = coef * 1j * (phi_c - phibar)
    X, Y = cp[:, 0], cp[:, 1]
    if sym:
        X, Y, A, Cc = np.concatenate([X, X]), np.concatenate([Y, -Y]), np.concatenate([A, A]), np.concatenate([Cc, Cc])
    zero = np.zeros(X.size, complex)
    terms["waterline"] = TermSet(X, Y, np.zeros(X.size), A, zero, Cc, zero)
    # f_D outside the box
    nb = grid_neighbors(fs)
    t = tt
    Gl = sol.Phil**2 * (-U * t[:, 0] + np.einsum("ij,ji->i", t, grad_f))
    gx_phix = ls_gradient(cen, grad_f[0], nb)[:, 0]
    gG = ls_gradient(cen, Gl, nb)
    gPl = ls_gradient(cen, sol.Phil, nb)
    Phill = np.einsum("ij,ij->i", t[:, :2], gPl)
    f_D = U**2 * gx_phix + 2.0 * sol.Phil**2 * Phill - np.einsum("ij,ij->i", t[:, :2], gG)
    inside = (cen[:, 0] > x0) & (cen[:, 0] < x1) & (np.abs(cen[:, 1]) < yh)
    w = sol.fs.base.area * f_D / (FOUR_PI * G)
    keep = (~inside) & (np.abs(w) > fs_keep * np.max(np.abs(w)))
    X, Y, wk = cen[keep, 0], cen[keep, 1], w[keep].astype(complex)
    if sym:
        X, Y, wk = np.concatenate([X, X]), np.concatenate([Y, -Y]), np.concatenate([wk, wk])
    zero = np.zeros(X.size, complex)
    terms["fs"] = TermSet(X, Y, np.zeros(X.size), wk, zero, zero, zero, smooth=fs_smooth * fs.delta)
    info["f_D_rms"] = float(np.sqrt(np.mean(f_D**2)))
    im = int(np.argmax(np.abs(f_D)))
    info["f_D_max"] = {"value": float(f_D[im]), "x": float(cen[im, 0]), "y": float(cen[im, 1]),
                       "over_U2_k0": float(f_D[im] / (U**2 * G / U**2))}
    # the base-flow part alone (phi' = 0): which part of f_D grows under refinement
    gGb = ls_gradient(cen, sol.Phil**2 * (-U * t[:, 0]), nb)
    f_Db = 2.0 * sol.Phil**2 * Phill - np.einsum("ij,ij->i", t[:, :2], gGb)
    ib = int(np.argmax(np.abs(f_Db)))
    info["f_D_base_max"] = {"over_U2_k0": float(f_Db[ib] / G), "x": float(cen[ib, 0]), "y": float(cen[ib, 1])}
    info["f_D_at_max_base_part"] = float(f_Db[im] / G)
    ip = int(np.argmin(sol.Phil))
    info["Phi_l_min"] = {"over_U": float(sol.Phil[ip] / U), "x": float(cen[ip, 0]), "y": float(cen[ip, 1])}
    # A_c (off the curve): FS collocation values inside the box and the waterplane interior
    Xa, Ya, Wa = [cen[inside, 0]], [cen[inside, 1]], [sol.fs.base.area[inside] * (phi_f[inside] - phibar)]
    if sb is not None:
        top = sb.top_wave
        if sym:
            top = port_half_split(top)
        Pl = pi.make_panels(top)
        ctop = Pl.c.copy()
        ctop[:, 2] = -1e-9 * max(1.0, float(np.max(np.abs(ctop))))
        phi_i, _ = sol.field(ctop, want_phi=True, workers=workers)
        Xa.append(ctop[:, 0]); Ya.append(ctop[:, 1]); Wa.append(Pl.area * (phi_i - phibar))
    Xa, Ya, Wa = np.concatenate(Xa), np.concatenate(Ya), (np.concatenate(Wa) / FOUR_PI).astype(complex)
    if sym:
        Xa, Ya, Wa = np.concatenate([Xa, Xa]), np.concatenate([Ya, -Ya]), np.concatenate([Wa, Wa])
    zero = np.zeros(Xa.size, complex)
    terms["aw"] = TermSet(Xa, Ya, np.zeros(Xa.size), Wa, zero, zero, zero, smooth=0.5 * fs.delta, aw=True)
    if sol.extra_source is not None:
        # known sources outside the box would need their own term; inside, the box data carry them
        xs_ = np.atleast_1d(sol.extra_source[0])
        out_ = (xs_ < x0) | (xs_ > x1)
        if np.any(out_):
            x, y, z, m = (np.atleast_1d(v)[out_] for v in sol.extra_source)
            zc = np.zeros(x.size, complex)
            terms["wake"] = TermSet(x, y, z, m.astype(complex), zc, zc, zc)
    return Kochin(U, terms, info)


def port_half_split(q):
    return pd.port_half(pd.split_at_centerplane(q))
