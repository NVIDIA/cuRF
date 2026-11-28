# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steady Kelvin source field at z = 0 in the PV-plus-residue form.

For a source m at (x_p, 0, z_p) and w = (X - x_p) cos(theta) + y sin(theta), zeta = z_p + i w:

    eta = (2 m / (pi U)) int sec(theta) [Im P(theta) - pi K exp(K z_p) cos(K w) [K < k_max]] dtheta
    P   = PV int_0^{k_max} kappa exp(kappa zeta) / (kappa - K) dkappa

Fast path (the "theta-integral"): the kappa-integral in closed form. With
PV int_{-K}^{inf} exp(s zeta)/s ds = E1(K zeta) + i pi sgn(w) =: PVE(K zeta) (principal E1,
Re zeta < 0), A(u) = exp(u) PVE(u) and G(v) = exp(v) E1(v):

    k_max = inf  : P = -1/zeta + K A(K zeta)
    K <  k_max   : P = (exp(k_max zeta) - 1)/zeta + K [A(K zeta) - exp(k_max zeta) G(-(k_max - K) zeta)]
    K >= k_max   : P = (exp(k_max zeta) - 1)/zeta + K [A(K zeta) - exp(k_max zeta) A((K - k_max) zeta)]

PVE(u) = -gamma - ln|u| - i arg(-u) + Ein(u) is continuous across w = 0, so the integrand is
smooth there. The direct 2D quadrature of K3 integrates the kappa-integral numerically instead.

Nothing here touches the GPU.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import exp1

EULER = 0.5772156649015329
NEAR_AXIS = 0.6          # radians from the negative real axis: the series region of PVE
ASYM_TERMS = 26


def _ein(u: np.ndarray, terms: int) -> np.ndarray:
    """Ein(u) = sum_{n>=1} (-1)^(n+1) u^n / (n n!)."""
    term = u.copy()
    total = u.copy()
    for n in range(2, terms + 1):
        term = term * (-u) / n
        total += term / n
    return total


def _asym(u: np.ndarray, minus_inverse: bool = False) -> np.ndarray:
    """exp(u) E1(u) ~ sum_n (-1)^n n! / u^(n+1), |u| >= 30 (error < 1e-13 off the Stokes line)."""
    inv = 1.0 / u
    term = inv.copy()
    total = np.zeros_like(u) if minus_inverse else term.copy()
    for n in range(1, ASYM_TERMS):
        term = term * (-n) * inv
        total += term
    return total


def scaled_e1(v: np.ndarray) -> np.ndarray:
    """G(v) = exp(v) E1(v), principal branch, Re v >= 0: series |v| <= 2, scipy's exp1 for
    2 < |v| < 30, the asymptotic series beyond."""
    v = np.asarray(v, complex)
    out = np.empty_like(v)
    r = np.abs(v)
    small = r <= 2.0
    large = r >= 30.0
    mid = ~(small | large)
    if np.any(small):
        vs = v[small]
        out[small] = np.exp(vs) * (-EULER - np.log(vs) + _ein(vs, 40))
    if np.any(mid):
        vm = v[mid]
        out[mid] = np.exp(vm) * exp1(vm)
    if np.any(large):
        out[large] = _asym(v[large])
    return out


def scaled_pve(u: np.ndarray, minus_inverse: bool = False) -> np.ndarray:
    """A(u) = exp(u) [E1(u) + i pi sgn(Im u)] for Re u < 0 (or A(u) - 1/u when minus_inverse).

    Regions: the PVE series for |u| <= 2 and within NEAR_AXIS of the negative real axis up to
    |u| = 30 (continuous across the axis; cancellation below 3 digits there); elsewhere
    exp(u) E1(u) (scipy for |u| < 30, the asymptotic series beyond) plus i pi sgn(Im u) exp(u).
    Near the axis beyond |u| = 30, |exp(u)| < 1e-10, so the Stokes smoothing of that term is
    below the FP64 noise of the result."""
    u = np.asarray(u, complex)
    out = np.empty_like(u)
    r = np.abs(u)
    near = np.abs(np.arctan2(u.imag, -u.real)) < NEAR_AXIS
    series = (r <= 2.0) | (near & (r < 30.0))
    large = (r >= 30.0) & ~series
    mid = ~(series | large)
    if np.any(series):
        us = u[series]
        terms = int(min(140, max(30, math.e * float(np.abs(us).max()) + 25)))
        pve = -EULER - np.log(np.abs(us)) - 1j * np.arctan2(-us.imag, -us.real) + _ein(us, terms)
        out[series] = np.exp(us) * pve - (1.0 / us if minus_inverse else 0.0)
    if np.any(mid):
        um = u[mid]
        out[mid] = (np.exp(um) * exp1(um) + 1j * math.pi * np.sign(um.imag) * np.exp(um)
                    - (1.0 / um if minus_inverse else 0.0))
    if np.any(large):
        ul = u[large]
        out[large] = _asym(ul, minus_inverse) + 1j * math.pi * np.sign(ul.imag) * np.exp(ul)
    return out


def kappa_integral(K: np.ndarray, zeta: np.ndarray, kmax: float, slope: bool = False):
    """P = PV int_0^kmax kappa exp(kappa zeta)/(kappa - K) dkappa (and dP/dw when slope)."""
    u = K * zeta
    if not math.isfinite(kmax):
        P = K * scaled_pve(u, minus_inverse=True)
        I1 = 1.0 / zeta**2
    else:
        P = np.empty_like(u)
        below = K < kmax
        e = np.exp(kmax * zeta)
        if np.any(below):
            Kb, zb, eb = K[below], zeta[below], e[below]
            P[below] = Kb * scaled_pve(u[below], True) + eb * (1.0 / zb - Kb * scaled_e1(-(kmax - Kb) * zb))
        if np.any(~below):
            Ka, za, ea = K[~below], zeta[~below], e[~below]
            P[~below] = Ka * scaled_pve(u[~below], True) + ea * (1.0 / za - Ka * scaled_pve((Ka - kmax) * za))
        I1 = e * (kmax / zeta - 1.0 / zeta**2) + 1.0 / zeta**2
    if not slope:
        return P
    return P, 1j * (I1 + K * P)          # d/dw of P (w enters zeta as i w)


def integrand_block(theta, weight, X, y, xp, zp, mp, U, k0, kmax, slope=False):
    """Sum over panels of the theta-integrand times weight, for one block of theta nodes.

    Returns arrays over points: eta and, when slope, (d eta/dX, d eta/dy)."""
    c, s = np.cos(theta), np.sin(theta)
    K = k0 / c**2
    sec = 1.0 / c
    npt = X.size
    eta = np.zeros(npt)
    ex = np.zeros(npt)
    ey = np.zeros(npt)
    for ip in range(xp.size):
        w = (X[:, None] - xp[ip]) * c[None, :] + y[:, None] * s[None, :]
        Kb = np.broadcast_to(K, w.shape)
        zeta = zp[ip] + 1j * w
        res = kappa_integral(Kb.ravel(), zeta.ravel(), kmax, slope)
        wave = np.where(Kb < kmax, math.pi * Kb * np.exp(Kb * zp[ip]), 0.0)
        fac = 2.0 * mp[ip] / (math.pi * U) * (weight * sec)[None, :]
        if slope:
            P, dP = res
            P, dP = P.reshape(w.shape), dP.reshape(w.shape)
            dval = dP.imag + wave * Kb * np.sin(Kb * w)
            # d/dw P = i (I1 + K P) cancels to O(1/K) at large K; beyond K = 1e4 k_max (1e4/|z_p|
            # unbanded) the FP64 cancellation dominates and the integrand (O(cos theta)) is dropped.
            kcap = 1e4 * (kmax if math.isfinite(kmax) else 1.0 / abs(zp[ip]))
            dval = np.where(Kb < kcap, dval, 0.0)
            ex += np.sum(fac * c[None, :] * dval, axis=1)
            ey += np.sum(fac * s[None, :] * dval, axis=1)
        else:
            P = res.reshape(w.shape)
        eta += np.sum(fac * (P.imag - wave * np.cos(Kb * w)), axis=1)
    return (eta, ex, ey) if slope else eta


def theta_nodes(X, y, xp, k0, kmax, zmin_abs, per_osc=2.0, order=12, graded=14):
    """Composite Gauss-Legendre theta nodes on (-pi/2, pi/2) for the fast path.

    Panel widths keep the phase of exp(i K w) and exp(i kmax w) below 2 pi / per_osc per panel;
    geometric grading on both sides of theta_m (K = kmax, a log singularity and the residue
    jump) and toward +-pi/2."""
    r = float(np.max(np.hypot(np.abs(X)[:, None] + np.abs(xp)[None, :], y[:, None])))
    r = max(r, 1.0)
    kcap = kmax if math.isfinite(kmax) else 46.0 / zmin_abs
    th_m = math.acos(math.sqrt(min(1.0, k0 / kcap)))
    # phase rate bound in theta: d(K w)/dtheta <= K r (1 + 2 tan) ; d(kmax w)/dtheta <= kmax r
    fine = np.linspace(0.0, th_m, 20001)
    rate = k0 / np.cos(fine) ** 2 * r * (1 + 2 * np.tan(fine)) + (kmax * r if math.isfinite(kmax) else 0.0)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(fine))])
    npan = max(4, int(math.ceil(cum[-1] * per_osc / (2 * math.pi))))
    edges = np.interp(np.linspace(0, cum[-1], npan + 1), cum, fine)
    # graded toward th_m from below
    d0 = edges[-1] - edges[-2]
    grade = th_m - d0 * 0.5 ** np.arange(1, graded + 1)
    edges = np.unique(np.concatenate([edges[:-1], grade[grade > edges[-2]], [th_m]]))
    if math.isfinite(kmax):
        # beyond th_m: phase kmax w only; grade upward from th_m and toward pi/2
        span = 0.5 * math.pi - th_m
        n2 = max(4, int(math.ceil(kmax * r * span * per_osc / (2 * math.pi))))
        upper = th_m + span * np.linspace(0, 1, n2 + 1)[1:]
        gr = th_m + (upper[0] - th_m) * 0.5 ** np.arange(graded, 0, -1)
        edges = np.unique(np.concatenate([edges, gr, upper]))
        edges = edges[edges < 0.5 * math.pi]
        tail = 0.5 * math.pi - (0.5 * math.pi - edges[-1]) * 0.5 ** np.arange(1, 30)
        edges = np.concatenate([edges, tail])
    else:
        tail = th_m + (0.5 * math.pi - th_m) * (1 - 0.5 ** np.arange(1, 40))
        edges = np.unique(np.concatenate([edges, tail]))
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = edges[:-1, None], edges[1:, None]
    nodes = (0.5 * (b - a) * (x + 1) + a).ravel()
    weights = (0.5 * (b - a) * w).ravel()
    return np.concatenate([-nodes[::-1], nodes]), np.concatenate([weights[::-1], weights])


def _worker(args):
    return integrand_block(*args)


def steady_eta(X, y, xp, zp, mp, U, kmax, slope=False, nodes=None, workers=None, block=64):
    """Steady eta (and slopes) at points (X, y) in the ship frame, by the fast path."""
    X = np.atleast_1d(np.asarray(X, float))
    y = np.atleast_1d(np.asarray(y, float))
    k0 = 9.80665 / U**2
    if nodes is None:
        nodes = theta_nodes(X, y, xp, k0, kmax, float(np.min(np.abs(zp))))
    th, wt = nodes
    jobs = []
    for s in range(0, th.size, block):
        jobs.append((th[s:s + block], wt[s:s + block], X, y, xp, zp, mp, U, k0, kmax, slope))
    workers = workers or min(48, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_worker, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    if slope:
        return tuple(sum(p[i] for p in parts) for i in range(3))
    return sum(parts)


# --------------------------------------------------------------------------------------------
# K3: the same theta nodes, the kappa-integral by direct quadrature
# --------------------------------------------------------------------------------------------

def _direct_block(args):
    theta, weight, X, y, xp, zp, mp, U, k0, kmax = args
    out = np.zeros(X.size)
    xg, wg = np.polynomial.legendre.leggauss(24)
    zmax = float(np.max(zp))           # shallowest (closest to 0, negative)
    for it, (th, wt) in enumerate(zip(theta, weight)):
        c, s = math.cos(th), math.sin(th)
        K = k0 / c**2
        w0 = X * c + y * s                                   # (npt,)
        wp = w0[:, None] - xp[None, :] * c                   # (npt, np)
        top = kmax if math.isfinite(kmax) else 60.0 / abs(zmax)
        wmax = float(np.max(np.abs(wp))) + 1.0

        def h(kappa):                       # sum_p m_p kappa exp(kappa (z_p + i w_p)) -> (npt, nk)
            acc = np.zeros((X.size, kappa.size), complex)
            for ip in range(xp.size):
                acc += mp[ip] * np.exp(kappa[None, :] * (zp[ip] + 1j * wp[:, ip:ip + 1]))
            return acc * kappa[None, :]

        def nodes(a, b):
            n = max(2, int(math.ceil((b - a) * wmax / math.pi * 1.5)) + int(math.ceil((b - a) * abs(zmax))))
            e = np.linspace(a, b, n + 1)
            A, B = e[:-1, None], e[1:, None]
            return (0.5 * (B - A) * (xg + 1) + A).ravel(), (0.5 * (B - A) * wg).ravel()

        # PV by subtraction: [g(k) - g(K)]/(k - K) on [0, b1], g(K) log|b1 - K|/K, then the tail.
        # The same form for K beyond the band edge removes the near-endpoint singularity there.
        b1 = min(2 * K, top)
        kn, kw = nodes(0.0, b1)
        gK = h(np.array([K]))[:, 0]
        val = ((h(kn) - gK[:, None]) / (kn - K)[None, :]) @ kw
        val += gK * math.log(abs(b1 - K) / K)
        if b1 < top:
            kn2, kw2 = nodes(b1, top)
            val += (h(kn2) / (kn2 - K)[None, :]) @ kw2
        if K < kmax:
            wave = math.pi * K * (np.exp(K * zp[None, :]) * mp[None, :] * np.cos(K * wp)).sum(1)
        else:
            wave = 0.0
        out += 2.0 / (math.pi * U) * wt / c * (val.imag - wave)
    return out


def steady_eta_direct(X, y, xp, zp, mp, U, kmax, nodes, workers=None, block=16):
    X = np.atleast_1d(np.asarray(X, float))
    y = np.atleast_1d(np.asarray(y, float))
    k0 = 9.80665 / U**2
    th, wt = nodes
    jobs = [(th[s:s + block], wt[s:s + block], X, y, xp, zp, mp, U, k0, kmax) for s in range(0, th.size, block)]
    workers = workers or min(48, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_direct_block, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    return sum(parts)
