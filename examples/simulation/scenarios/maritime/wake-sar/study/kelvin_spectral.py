# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Spectral (polar ray) evaluator of the Kelvin fields on cuts, for A2, A4 and K4.

The memory integral of the Kelvin source history for a straight track at constant U, written with
J0(kR) = (1/2 pi) int exp(i k.R) d alpha, is in the ship frame (X = x - U t)

    eta(X, y) = 2 Re int_{-pi/2}^{pi/2} d alpha int_0^{k_max} d kappa  g(kappa, alpha) exp(i kappa w0),
    g = -(1/pi) kappa H(kappa, alpha) (1/2) [W(phi+) + W(phi-)],   phi+- = kappa U cos(alpha) +- sqrt(g kappa),

w0 = X cos(alpha) + y sin(alpha), H = sum_p m_p exp(kappa z_p) exp(-i kappa x_p cos(alpha)), and the
time kernel W of the history sum sum_n w_n exp(i phi s_n) (phi -> phi + i0, Rayleigh):

  steady      W = i / (phi + i0)                              (continuous history, T -> inf)
  discrete    W = delta dt exp(i phi delta dt/2) + dt exp(i phi delta dt) i / (2 sin(phi dt/2))
              history steps of dt, newest partial step delta dt (0 < delta <= 1), sources at step
              centers (second order for every phase delta); T -> inf
  finite      the same sum truncated after T_run (no poles)

The steady kernel reproduces the PV-plus-residue form (checked against kelvin_green.py).
Slopes multiply g by i kappa cos(alpha) or i kappa sin(alpha).

Along each ray the poles (phi = 2 pi m / dt) are subtracted, b / (kappa - r + i s 0), and integrated in
closed form (Ci, Si); the smooth remainder is integrated exactly as a piecewise-linear function times
exp(i kappa w) (Filon), its sum evaluated by FFT on a fine w-grid and cubic interpolation.

    python kelvin_spectral.py --run RUN --items validate a2 a4 k4 rule

The rule and rule2 items fit the panel-count rule over the cases of the run. The rule the wake
model ships was fitted over cases that included three review hulls whose meshes are not
distributed (item_rule2 and w0_common.SHIPPED_PANEL_RULE state this); a fit made now covers the
Wigley and the feeder only and is not the shipped rule.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import kelvin_green as kg
import kelvin_steady as ks
import numpy as np
import w0_common as wc
from scipy.optimize import brentq
from scipy.signal import czt
from scipy.special import sici

G = wc.G


# --------------------------------------------------------------------------------------------
# kernels

def kernel_W(phi, kernel):
    kind = kernel["kind"]
    if kind == "steady":
        return 1j / phi
    dt, delta = kernel["dt"], kernel["delta"]
    x = phi * dt
    head = delta * dt * np.exp(0.5j * phi * delta * dt)
    if kind == "discrete":
        return head + dt * np.exp(1j * phi * delta * dt) * 1j / (2.0 * np.sin(0.5 * x))
    n = kernel["steps"]
    sx = np.sin(0.5 * x)
    k = np.round(x / (2 * math.pi))
    small = np.abs(sx) < 1e-12
    limit = n * np.where((k * (n - 1)) % 2 == 0, 1.0, -1.0)
    ratio = np.where(small, limit, np.sin(0.5 * n * x) / np.where(small, 1.0, sx))
    return head + dt * np.exp(1j * phi * (delta + 0.5) * dt) * np.exp(0.5j * (n - 1) * x) * ratio


def pole_residue(m, kernel):
    """W ~ a / (phi - phi_m) near the pole phi_m = 2 pi m / dt."""
    if kernel["kind"] == "steady":
        return 1j
    return 1j * (-1) ** m * np.exp(2j * math.pi * m * kernel["delta"])


def ray_roots(kappa, phi, branch, U, c, kernel, kmax):
    """Roots of phi(kappa) = phi_m in (0, kmax] on one ray: list of (r, phi'(r), m)."""
    if kernel["kind"] == "finite":
        return []
    if kernel["kind"] == "steady":
        targets = [0] if branch < 0 else []
    else:
        dt = kernel["dt"]
        lo, hi = phi[1:].min(), phi[1:].max()
        targets = [m for m in range(int(math.ceil(lo * dt / (2 * math.pi))), int(math.floor(hi * dt / (2 * math.pi))) + 1)]
        if branch > 0:
            targets = [m for m in targets if m != 0]
    out = []
    for m in targets:
        target = 2 * math.pi * m / kernel["dt"] if kernel["kind"] != "steady" else 0.0
        f = phi[1:] - target
        idx = np.nonzero(np.sign(f[1:]) != np.sign(f[:-1]))[0]
        for i in idx:
            a, b = kappa[i + 1], kappa[i + 2]
            fun = lambda k: k * U * c + branch * math.sqrt(G * k) - target
            r = brentq(fun, a, b, xtol=1e-15, rtol=1e-15) if fun(a) * fun(b) < 0 else (a if fun(a) == 0 else b)
            if abs(r - kmax) < 1e-9 * kmax:
                continue           # a pole exactly on the band edge: a measure-zero alpha, skipped
            d = U * c + branch * 0.5 * math.sqrt(G / r)
            out.append((r, d, m))
    return out


# --------------------------------------------------------------------------------------------
# Filon helpers

def half_hat(w, d):
    """A(w) = int_0^d (1 - k/d) exp(i k w) dk."""
    w = np.asarray(w, float)
    a = 1j * w
    small = np.abs(w * d) < 1e-3
    ws = np.where(small, 1.0, w)
    asx = 1j * ws
    full = -1.0 / asx + (np.exp(asx * d) - 1.0) / (asx * asx * d)
    ser = d / 2 + a * d * d / 6 + a * a * d**3 / 24 + a**3 * d**4 / 120
    return np.where(small, ser, full)


def pole_integral(w, r, kmax, s):
    """int_0^kmax exp(i k w) / (k - r + i s 0) dk; r beyond kmax (a pole just outside the band,
    subtracted so that the remainder stays smooth) has no residue term."""
    w = np.asarray(w, float)
    aw = np.abs(w)
    b = kmax - r
    tiny = aw < 1e-12
    awn = np.where(tiny, 1.0, aw)
    si_b, ci_b = sici(abs(b) * awn)
    si_r, ci_r = sici(r * awn)
    sgn = np.sign(w)
    re = np.where(tiny, math.log(abs(b) / r), ci_b - ci_r)
    im = np.where(tiny, 0.0, sgn * (math.copysign(1.0, b) * si_b + si_r))
    res = -1j * math.pi * s if b > 0 else 0.0
    return np.exp(1j * r * w) * (re + 1j * im + res)


def cubic_periodic(grid, t):
    """4-point Lagrange interpolation of a periodic sampled function at fractional indices t."""
    M = grid.size
    i0 = np.floor(t).astype(np.int64)
    f = t - i0
    wm1 = -f * (f - 1) * (f - 2) / 6
    w0 = (f + 1) * (f - 1) * (f - 2) / 2
    w1 = -(f + 1) * f * (f - 2) / 2
    w2 = (f + 1) * f * (f - 1) / 6
    return (wm1 * grid[(i0 - 1) % M] + w0 * grid[i0 % M] + w1 * grid[(i0 + 1) % M] + w2 * grid[(i0 + 2) % M])


# --------------------------------------------------------------------------------------------
# the evaluator

def _kochin_ray(src, U, kappa, c, Ez=None):
    if isinstance(src, wc.Panels):
        N = kappa.size
        dk = kappa[1] - kappa[0]
        w = np.exp(-1j * dk * c * src.dx)
        M = czt(src.m.T, m=N, w=w, a=1.0, axis=-1)            # (Nz, N): sum_i m_ij w^(i n)
        M *= np.exp(-1j * kappa * c * src.x[0])[None, :]
        if Ez is None:
            Ez = np.exp(np.outer(src.z, kappa))
        H = np.sum(M * Ez, axis=0)
        if isinstance(src, wc.Sources) and src.em.size:      # exact jump sources
            H += np.exp(np.outer(kappa, src.ez) - 1j * np.outer(kappa * c, src.ex)) @ src.em
        if isinstance(src, wc.Sources) and src.sheets:       # sheets and closures in closed form
            H += wc.sheet_kochin(src.sheets, kappa, kappa * c)
        return U * H
    return wc.kochin_continuous(src, kappa, kappa * c, U)


def _kochin_point(src, U, r, c):
    if isinstance(src, wc.Panels):
        return complex(wc.kochin_panels(src, np.array([r]), np.array([r * c]), U)[0])
    return complex(wc.kochin_continuous(src, np.array([r]), np.array([r * c]), U)[0])


def _alpha_block(args):
    alphas, weights, src, U, kmax, kernel, X, y, N, M, outputs = args
    kappa = np.linspace(0.0, kmax, N + 1)
    d = kappa[1]
    Ez = np.exp(np.outer(src.z, kappa)) if isinstance(src, wc.Panels) else None
    acc = {o: np.zeros(X.size, complex) for o in outputs}
    nc = N // 2
    kc = kappa[nc]
    h = 2 * math.pi / (M * d)
    sq = np.sqrt(G * kappa)
    for al, wa in zip(alphas, weights):
        c, s = math.cos(al), math.sin(al)
        H = _kochin_ray(src, U, kappa, c, Ez)
        php = kappa * U * c + sq
        phm = kappa * U * c - sq
        with np.errstate(divide="ignore", invalid="ignore"):
            Q = 0.5 * (kernel_W(php, kernel) + kernel_W(phm, kernel))
        Q[0] = 0.0                           # kappa H -> 0 at kappa = 0
        # roots on an extended grid: a pole just beyond k_max is subtracted too (smooth remainder)
        kx = np.concatenate([kappa, kmax + d * np.arange(1, 9)])
        sqx = np.sqrt(G * kx)
        roots = [(r, dd, m, +1) for r, dd, m in ray_roots(kx, kx * U * c + sqx, +1, U, c, kernel, kmax)]
        roots += [(r, dd, m, -1) for r, dd, m in ray_roots(kx, kx * U * c - sqx, -1, U, c, kernel, kmax)]
        Hr = [_kochin_point(src, U, r, c) for r, *_ in roots]
        w0 = X * c + y * s
        sinc2 = np.sinc(d * w0 / (2 * math.pi)) ** 2
        t = w0 / h
        demod = np.exp(1j * kc * w0)
        A0 = half_hat(w0, d)
        AN = np.exp(1j * kmax * w0) * half_hat(-w0, d)
        pint = [pole_integral(w0, r, kmax, np.sign(dd)) for r, dd, m, br in roots]
        for o in outputs:
            mult = 1.0 if o == "eta" else (1j * kappa * (c if o == "ex" else s))
            base = -(1.0 / math.pi) * kappa * H * mult
            g = base * Q
            val = np.zeros(X.size, complex)
            for (r, dd, m, br), hr, pi_ in zip(roots, Hr, pint):
                mr = 1.0 if o == "eta" else 1j * r * (c if o == "ex" else s)
                b = -(1.0 / math.pi) * r * hr * mr * 0.5 * pole_residue(m, kernel) / dd
                g = g - b / (kappa - r)
                val += b * pi_
            bad = ~np.isfinite(g)
            if np.any(bad):      # a grid node on a pole: the smooth remainder there from its neighbours
                idx = np.arange(g.size)
                g[bad] = np.interp(idx[bad], idx[~bad], g[~bad].real) + 1j * np.interp(idx[bad], idx[~bad], g[~bad].imag)
            x = np.zeros(M, complex)
            n = np.arange(1, N)
            x[(n - nc) % M] = g[1:N]
            S = M * np.fft.ifft(x)
            val += d * sinc2 * demod * cubic_periodic(S, t) + g[0] * A0 + g[N] * AN
            acc[o] += wa * val
    return {o: 2.0 * acc[o].real for o in outputs}


def alpha_nodes(k0, kmax, r, U, kernel, order=12, per_osc=1.5, graded=10, extra_rate=0.0):
    """Gauss-Legendre alpha nodes on (-pi/2, pi/2): panel phase <= 2 pi / per_osc, breakpoints and
    geometric grading where a pole leaves the band (kappa = k_max)."""
    th_m = math.acos(math.sqrt(min(1.0, k0 / kmax)))
    breaks = [th_m]
    if kernel["kind"] == "discrete":
        dt = kernel["dt"]
        for branch in (+1, -1):
            for m in range(-200, 201):
                cc = (2 * math.pi * m / dt - branch * math.sqrt(G * kmax)) / (kmax * U)
                if 0 < cc < 1:
                    breaks.append(math.acos(cc))
    breaks = sorted(set(b for b in breaks if 1e-6 < b < 0.5 * math.pi - 1e-6))
    fine = np.linspace(0, 0.5 * math.pi, 200001)[:-1]
    K = k0 / np.cos(fine) ** 2
    rate = np.where(K < kmax, K * r * (1 + 2 * np.tan(fine)), 0.0) + kmax * r + extra_rate + 1.0
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(fine))])
    npan = max(32, int(math.ceil(cum[-1] * per_osc / (2 * math.pi))))
    edges = list(np.interp(np.linspace(0, cum[-1], npan + 1), cum, fine))
    edges[-1] = 0.5 * math.pi
    edges = np.array(edges)
    extra = []
    for b in breaks:
        j = np.searchsorted(edges, b)
        wdt = edges[min(j, edges.size - 1)] - edges[max(j - 1, 0)]
        extra += [b] + [b - wdt * 0.5**k for k in range(1, graded + 1)] + [b + wdt * 0.5**k for k in range(1, graded + 1)]
    edges = np.unique(np.clip(np.concatenate([edges, extra]), 0, 0.5 * math.pi))
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = edges[:-1, None], edges[1:, None]
    nodes = (0.5 * (b - a) * (x + 1) + a).ravel()
    weights = (0.5 * (b - a) * w).ravel()
    return np.concatenate([-nodes[::-1], nodes]), np.concatenate([weights[::-1], weights])


def evaluate(src, U, kmax, X, y, kernel, outputs=("eta", "ex", "ey"), workers=48, dkappa=None,
             oversample=8, extra_rate=0.0, per_osc=1.0):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    k0 = G / U**2
    L = (src.x[-1] - src.x[0] + src.dx) if isinstance(src, wc.Panels) else src.L
    r = float(np.max(np.hypot(X, y))) + 0.5 * L
    if dkappa is None:
        dkappa = min(math.pi / (1.1 * r), 0.2 / L)
    N = int(math.ceil(kmax / dkappa))
    M = int(2 ** math.ceil(math.log2(oversample * N)))
    al, wa = alpha_nodes(k0, kmax, r, U, kernel, extra_rate=extra_rate, per_osc=per_osc)
    nblk = max(1, min(4 * workers, al.size // 8))
    edges = np.linspace(0, al.size, nblk + 1).astype(int)
    jobs = [(al[a:b], wa[a:b], src, U, kmax, kernel, X, y, N, M, outputs) for a, b in zip(edges[:-1], edges[1:])]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        parts = list(pool.map(_alpha_block, jobs))
    return {o: sum(p[o] for p in parts) for o in outputs}, {"alpha_nodes": int(al.size), "N_kappa": N, "M_fft": M}


# --------------------------------------------------------------------------------------------
# the A2 cuts

A2_SCALE = float(os.environ.get("W0_A2_SCALE", "1.0"))


def a2_cuts(L, kmax):
    """Longitudinal y = 0.5 L, 1 L (X in [-3L, 0]) and transverse X = -L, -2L (y in [0, 2L], the
    field is even in y), sampled at pi / k_max (at least 300 points per cut)."""
    h = min(math.pi / kmax, 3 * L / 300)
    cuts = {}
    Xl = np.arange(-3 * L * A2_SCALE, 0.0 + h / 2, h)
    for yc in (0.5, 1.0):
        cuts[f"y={yc}L"] = (Xl, np.full_like(Xl, yc * L), "ex")
    yt = np.arange(0.0, 2 * L * A2_SCALE + h / 2, h)
    for xc in (-1.0, -2.0):
        cuts[f"X={xc}L"] = (np.full_like(yt, xc * L), yt, "ey")
    return cuts


def eval_cuts(src, U, kmax, L, kernel, workers):
    cuts = a2_cuts(L, kmax)
    X = np.concatenate([c[0] for c in cuts.values()])
    y = np.concatenate([c[1] for c in cuts.values()])
    res, info = evaluate(src, U, kmax, X, y, kernel, workers=workers)
    out, s = {}, 0
    for name, (cx, cy, comp) in cuts.items():
        n = cx.size
        out[name] = {"eta": res["eta"][s:s + n], "slope": res[comp][s:s + n]}
        s += n
    return out, info


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cut_metric(f, ref):
    """A2 metric: the largest relative L2 of eta and of the along-cut slope over the four cuts."""
    worst = 0.0
    per = {}
    for name in ref:
        e = rel_l2(f[name]["eta"], ref[name]["eta"])
        s = rel_l2(f[name]["slope"], ref[name]["slope"])
        per[name] = {"eta": e, "slope": s}
        worst = max(worst, e, s)
    return worst, per


# --------------------------------------------------------------------------------------------
# items

def item_validate(out_dir, workers):
    """The spectral evaluator (steady kernel) against the fast path (16 x 4 panels) on A2 cut points."""
    data = {}
    for fn, kname in ((0.3, "pi/2"), (0.3, "pi/0.5"), (0.2, "pi/2"), (0.5, "pi/2")):
        U = fn * math.sqrt(G * 100.0)
        kmax = wc.KMAX_CASES[kname]
        h = wc.wigley(100.0)
        p = wc.panels(h, 16, 4)
        cuts = a2_cuts(h.L, kmax)
        X = np.concatenate([c[0][::max(1, c[0].size // 25)] for c in cuts.values()])
        y = np.concatenate([c[1][::max(1, c[1].size // 25)] for c in cuts.values()])
        t0 = time.time()
        spec, info = evaluate(p, U, kmax, X, y, {"kind": "steady"}, workers=workers)
        t1 = time.time() - t0
        xp, zp, mp = p.flat(U)
        e, ex, ey = kg.steady_eta(X, y, xp, zp, mp, U, kmax, slope=True, workers=workers)
        scale = np.max(np.abs(e))
        sl = max(np.max(np.abs(ex)), np.max(np.abs(ey)))
        row = {"eta_max_rel": float(np.max(np.abs(spec["eta"] - e)) / scale),
               "ex_max_rel": float(np.max(np.abs(spec["ex"] - ex)) / sl),
               "ey_max_rel": float(np.max(np.abs(spec["ey"] - ey)) / sl),
               "points": int(X.size), "seconds": t1, **info}
        data[f"Fn{fn}|{kname}"] = row
        print("validate", fn, kname, row, flush=True)
    wc.write_json(out_dir / "spectral_validate.json", data)


def _level_metrics(cache, key, src, U, kmax, L, workers):
    if key not in cache:
        cache[key], _ = eval_cuts(src, U, kmax, L, {"kind": "steady"}, workers)
    return cache[key]


def protocol_case(name, U, kname, far, workers):
    """Convergence protocol for panels: halve dx, then dz, until the change of every
    metric (A1 1 %, A2 2 %, A3 0.05 deg) between a step and its half is <= half its bound; keep
    the coarser of the final pair."""
    kmax = wc.KMAX_CASES[kname]
    h = ks.hull_of(name)
    L = h.L
    lv = far["levels"]
    cache = {}
    cut_ok = math.isfinite(kmax)

    def metrics(nx, nz):
        m = {"A1": lv[f"{nx}x{nz}"]["R"]}
        if math.isfinite(kmax):
            m["A3"] = lv[f"{nx}x{nz}"]["cusp10"]
        return m

    def change(a, b):
        ma, mb = metrics(*a), metrics(*b)
        ch = {"A1": abs(ma["A1"] - mb["A1"]) / abs(mb["A1"])}
        if "A3" in ma:
            ch["A3"] = abs(ma["A3"] - mb["A3"])
        if cut_ok:
            fa = _level_metrics(cache, a, wc.source(h, *a, U), U, kmax, L, workers)
            fb = _level_metrics(cache, b, wc.source(h, *b, U), U, kmax, L, workers)
            ch["A2"] = cut_metric(fa, fb)[0]
        return ch

    bounds = {"A1": 0.01, "A2": 0.02, "A3": 0.05}

    def ok(ch):
        return all(v <= 0.5 * bounds[k] for k, v in ch.items())

    nx, nz = 16, 4
    history = []
    capped = False
    for _ in range(12):
        moved = False
        while True:
            if nx * 2 > ks.NX_LEVELS[-1]:
                capped = True
                break
            ch = change((nx, nz), (2 * nx, nz))
            history.append({"from": [nx, nz], "to": [2 * nx, nz], "change": ch})
            print(name, U, kname, "x", nx, nz, ch, flush=True)
            if ok(ch):
                break
            nx *= 2
            moved = True
        while True:
            if nz * 2 > ks.NZ_LEVELS[-1]:
                capped = True
                break
            ch = change((nx, nz), (nx, 2 * nz))
            history.append({"from": [nx, nz], "to": [nx, 2 * nz], "change": ch})
            print(name, U, kname, "z", nx, nz, ch, flush=True)
            if ok(ch):
                break
            nz *= 2
            moved = True
        if not moved:
            break
    # error of the chosen level against the converged reference
    err = {}
    if h.kind == "wigley" and "R" in far["continuous"]:
        err["A1"] = abs(metrics(nx, nz)["A1"] - far["continuous"]["R"]) / far["continuous"]["R"]
        if "cusp10" in far["continuous"]:
            err["A3"] = abs(metrics(nx, nz)["A3"] - far["continuous"]["cusp10"])
        if cut_ok:
            ref, _ = eval_cuts(h, U, kmax, L, {"kind": "steady"}, workers)
            err["A2"] = cut_metric(_level_metrics(cache, (nx, nz), wc.source(h, nx, nz, U), U, kmax, L, workers), ref)[0]
    else:
        fx, fz = ks.NX_LEVELS[-1], ks.NZ_LEVELS[-1]
        err["A1_vs_finest"] = abs(metrics(nx, nz)["A1"] - metrics(fx, fz)["A1"]) / metrics(fx, fz)["A1"]
        if math.isfinite(kmax):
            err["A3_vs_finest"] = abs(metrics(nx, nz)["A3"] - metrics(fx, fz)["A3"])
    return {"chosen": [nx, nz], "capped": capped, "history": history, "error_vs_reference": err,
            "f_drop": lv[f"{nx}x{nz}"]["f_drop"], "Fn": far["Fn"], "L": L, "T": h.T, "U": U, "kmax": kname}


def item_a2(out_dir, workers, only=None):
    far = json.loads((out_dir / "farfield.json").read_text())
    tag = os.environ.get("W0_TAG", "")
    path = out_dir / f"protocol{tag}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    for key, val in far.items():
        if key in data or (only and only not in key):
            continue
        t0 = time.time()
        res = protocol_case(val["hull"], val["U"], val["kmax"], val, workers)
        res["seconds"] = time.time() - t0
        data[key] = res
        wc.write_json(path, data)
        print("protocol", key, res["chosen"], res["error_vs_reference"], f"{res['seconds']:.0f}s", flush=True)


def item_a4(out_dir, workers, only=None):
    """Time step: the discrete-history kernel (T -> inf) against the steady kernel on the A2 cuts at
    the chosen panels, for history phases delta = 1 and 1/2; halve dt from 2 pi / (8 omega_ref)."""
    prot = json.loads((out_dir / "protocol.json").read_text())
    path = out_dir / "a4.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    for key, pr in prot.items():
        if key in data or pr["kmax"] == "unlimited" or (only and only not in key):
            continue
        name, U, kname = key.split("|")[0], pr["U"], pr["kmax"]
        kmax = wc.KMAX_CASES[kname]
        h = ks.hull_of(name)
        p = wc.source(h, *pr["chosen"], U)
        k0 = G / U**2
        omega_ref = math.sqrt(G * min(kmax, 4 * k0))
        dt = 2 * math.pi / (8 * omega_ref)
        steady, _ = eval_cuts(p, U, kmax, h.L, {"kind": "steady"}, workers)
        t0 = time.time()

        def err_at(dt_):
            worst, per = 0.0, {}
            for delta in (1.0, 0.5):
                f, _ = eval_cuts(p, U, kmax, h.L, {"kind": "discrete", "dt": dt_, "delta": delta}, workers)
                e, pc = cut_metric(f, steady)
                per[str(delta)] = {"err": e, "fields": f}
                worst = max(worst, e)
            return worst, per

        hist = []
        e0, f0 = err_at(dt)
        while True:
            e1, f1 = err_at(dt / 2)
            change = max(cut_metric(f0[d]["fields"], f1[d]["fields"])[0] for d in ("1.0", "0.5"))
            hist.append({"dt": dt, "err_vs_steady": e0, "dt_half": dt / 2, "err_half": e1, "change": change})
            print("A4", key, dt, e0, e1, change, flush=True)
            if change <= 0.01 or dt < 1e-3:
                break
            dt, e0, f0 = dt / 2, e1, f1
        data[key] = {"chosen_dt": dt, "err_vs_steady": e0, "history": hist, "omega_ref": omega_ref,
                     "alias_free_dt": 2 * math.pi / (kmax * U + math.sqrt(G * kmax)), "panels": pr["chosen"],
                     "seconds": time.time() - t0}
        wc.write_json(path, data)


def item_k4(out_dir, workers):
    """K4: (a) the finite-T memory sum, spectral form, against a direct time-domain sum of the
    tabulated kernel -2 int k cos(omega s) J0(k R) exp(k z) dk; (b) the T -> inf limit (dt small)
    against the steady fast path on the K1 windows; (c) T_run doubling near the ship."""
    from scipy.special import j0
    data = {}
    fn, kname = 0.3, "pi/2"
    U = fn * math.sqrt(G * 100.0)
    kmax = wc.KMAX_CASES[kname]
    h = wc.wigley(100.0)
    L = h.L
    p = wc.panels(h, 16, 4)
    xp, zp, mp = p.flat(U)
    dt, delta = 0.1, 0.5
    # (a) T = 30 s, five points near the ship
    T = 30.0
    steps = int(round(T / dt))
    Xa = np.array([-0.5, -1.0, -1.5, -0.8, 0.3]) * L
    ya = np.array([0.3, 0.5, 0.2, 0.0, 0.2]) * L
    spec, info = evaluate(p, U, kmax, Xa, ya, {"kind": "finite", "dt": dt, "delta": delta, "steps": steps},
                          outputs=("eta",), workers=workers, dkappa=0.05 / (U * T + L), extra_rate=kmax * U * T)
    s_n = np.concatenate([[delta * dt / 2], delta * dt + (np.arange(1, steps + 1) - 0.5) * dt])
    w_n = np.concatenate([[delta * dt], np.full(steps, dt)])
    xg, wg = np.polynomial.legendre.leggauss(24)
    direct = np.zeros(Xa.size)
    for ip in range(Xa.size):
        R = np.hypot(Xa[ip] - xp[:, None] + U * s_n[None, :], ya[ip])         # (np, ns)
        npan = int(math.ceil((kmax * R.max() + math.sqrt(G * kmax) * s_n.max()) / 2.0)) + 8
        e = np.linspace(0, kmax, npan + 1)
        k = (0.5 * (e[1:, None] - e[:-1, None]) * (xg + 1) + e[:-1, None]).ravel()
        wk = (0.5 * (e[1:, None] - e[:-1, None]) * wg).ravel()
        tot = 0.0
        for jp in range(xp.size):
            Fk = (k * wk)[None, :] * np.cos(np.sqrt(G * k)[None, :] * s_n[:, None]) * \
                j0(k[None, :] * R[jp][:, None]) * np.exp(k * zp[jp])[None, :]
            tot += mp[jp] * np.sum(w_n * (-2.0) * Fk.sum(1))
        direct[ip] = tot
    data["a_time_domain_vs_spectral"] = {"T": T, "dt": dt, "delta": delta, "spectral": spec["eta"], "direct": direct,
                                         "max_rel": float(np.max(np.abs(spec["eta"] - direct)) / np.max(np.abs(direct))),
                                         **info}
    print("K4a", data["a_time_domain_vs_spectral"]["max_rel"], flush=True)
    # (b) T -> inf limit on the K1 windows, dt = 0.05 s, against the steady fast path
    lam = 2 * math.pi / (G / U**2)
    res = {}
    for Xc in (-20 * L, -40 * L):
        for line in ("track", "10deg"):
            X = Xc + np.linspace(-2 * lam, 2 * lam, 49)
            y = np.zeros_like(X) if line == "track" else -X * math.tan(math.radians(10.0))
            st = kg.steady_eta(X, y, xp, zp, mp, U, kmax, workers=workers)
            un, _ = evaluate(p, U, kmax, X, y, {"kind": "discrete", "dt": 0.05, "delta": 0.5}, outputs=("eta",),
                             workers=workers)
            rel = rel_l2(un["eta"], st)
            res[f"{Xc / L:.0f}L_{line}"] = {"rel_L2": rel, "pass": rel <= 2e-3}
            print("K4b", Xc / L, line, rel, flush=True)
    data["b_limit_vs_steady"] = {"dt": 0.05, "delta": 0.5, "windows": res}
    # (c) T_run doubling at points near the ship (relative L2 change against T)
    Xc_ = np.linspace(-1.5 * L, -0.25 * L, 11)
    yc_ = np.full_like(Xc_, 0.5 * L)
    st = kg.steady_eta(Xc_, yc_, xp, zp, mp, U, kmax, workers=workers)
    seq = []
    prev = None
    for T in (25.0, 50.0, 100.0, 200.0):
        steps = int(round(T / dt))
        un, _ = evaluate(p, U, kmax, Xc_, yc_, {"kind": "finite", "dt": dt, "delta": delta, "steps": steps},
                         outputs=("eta",), workers=workers, dkappa=0.05 / (U * T + L), extra_rate=kmax * U * T)
        row = {"T": T, "T_g_over_U": T * G / U, "rel_vs_steady": rel_l2(un["eta"], st),
               "change_vs_previous": rel_l2(un["eta"], prev) if prev is not None else None}
        seq.append(row)
        prev = un["eta"]
        print("K4c", row, flush=True)
    data["c_T_doubling"] = {"points": "y = 0.5 L, X in [-1.5 L, -0.25 L]", "dt": dt, "sequence": seq}
    wc.write_json(out_dir / "k4.json", data)


def item_rule(out_dir):
    """Fit Nx, Nz and dt as power laws in L k0, T k0 and k_max/k0 over every measured case."""
    prot = json.loads((out_dir / "protocol.json").read_text())
    a4p = out_dir / "a4.json"
    a4 = json.loads(a4p.read_text()) if a4p.exists() else {}
    rows = []
    for key, pr in prot.items():
        if pr["kmax"] == "unlimited":
            continue
        k0 = G / pr["U"] ** 2
        kmax = wc.KMAX_CASES[pr["kmax"]]
        rows.append((key, pr["L"] * k0, pr["T"] * k0, kmax / k0, pr["chosen"][0], pr["chosen"][1],
                     a4.get(key, {}).get("chosen_dt"), pr["U"], kmax))
    out = {"cases": rows}

    def fit(target_idx, transform):
        A, b = [], []
        for r in rows:
            v = transform(r)
            if v is None:
                continue
            A.append([1.0, math.log(r[1]), math.log(r[2]), math.log(r[3])])
            b.append(math.log(v))
        A, b = np.array(A), np.array(b)
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        return coef, A, b

    rules = {}
    fits = {}
    for label, tr in (("Nx", lambda r: r[4]), ("Nz", lambda r: r[5])):
        coef, A, b = fit(None, tr)
        fits[label] = (coef, A, b)
    # one common intercept shift: the predicted panel count (before rounding up to powers of two)
    # is at least twice the measured count for every case
    pred = fits["Nx"][1] @ fits["Nx"][0] + fits["Nz"][1] @ fits["Nz"][0]
    meas = fits["Nx"][2] + fits["Nz"][2]
    shift = 0.5 * float(np.max(math.log(2.0) + meas - pred))
    for label in ("Nx", "Nz"):
        coef = fits[label][0]
        rules[label] = {"log_coef": coef.tolist(), "intercept_with_margin": float(coef[0] + shift),
                        "form": f"{label} = 2^ceil(log2(exp(c0) (L k0)^a (T k0)^b (kmax/k0)^c))"}
    # time step: the largest dt0 / 2^n below 0.9 of the alias-free step (the A4 evidence)
    rules["dt"] = {"form": "dt = largest 2 pi / (8 omega_ref) / 2^n <= 0.9 * 2 pi / (kmax U + sqrt(g kmax))",
                   "check": []}
    for r in rows:
        if r[6]:
            k0 = G / r[7] ** 2
            dt0 = 2 * math.pi / (8 * math.sqrt(G * min(r[8], 4 * k0)))
            alias = 2 * math.pi / (r[8] * r[7] + math.sqrt(G * r[8]))
            dt = dt0
            while dt > 0.9 * alias:
                dt /= 2
            rules["dt"]["check"].append({"case": r[0], "measured": r[6], "rule": dt, "ok": dt <= r[6] + 1e-12,
                                         "measured_over_alias": r[6] / alias})
    out["rules"] = rules
    # evaluate the rules on every case: predicted counts (power of two) against the measured
    check = []
    for r in rows:
        x = np.array([1.0, math.log(r[1]), math.log(r[2]), math.log(r[3])])
        pred = {}
        for label in ("Nx", "Nz"):
            c = np.array(rules[label]["log_coef"])
            c[0] = rules[label]["intercept_with_margin"]
            pred[label] = int(2 ** math.ceil(math.log2(math.exp(x @ c))))
        check.append({"case": r[0], "measured": [r[4], r[5]], "rule": [pred["Nx"], pred["Nz"]],
                      "panel_margin": pred["Nx"] * pred["Nz"] / (r[4] * r[5])})
    out["check"] = check
    wc.write_json(out_dir / "rule.json", out)
    print(json.dumps(rules, indent=1))
    for c in check:
        print(c)


def item_rule2(out_dir, extra_dirs=()):
    """Panel rule fit for the exact-jump source: N_x and N_z power laws in (L k0, T k0, k_max/k0), each intercept raised by the
    smallest shift (0.05 steps in log2) such that, after rounding up to powers of two, every case has
    N_x >= measured, N_z >= measured and N_x N_z >= 2 x measured. Inputs: protocol.json of out_dir and of
    extra_dirs (the jump-free Wigley cases are unchanged by the exact jumps, T0).

    The rule the wake model ships (w0_common.SHIPPED_PANEL_RULE) is this fit over the Wigley
    and three earlier review hulls whose meshes are not distributed, so it cannot be regenerated
    from the repository. Run now, the item fits the Wigley and feeder cases: rule.json holds
    that refit under "Nx" and "Nz", marked as not the shipped rule, and under "shipped" the
    shipped coefficients with their counts against every measured case."""
    prot = {}
    for d in (*extra_dirs, out_dir):
        p = json.loads((d / "protocol.json").read_text())
        prot.update({k: v for k, v in p.items() if not (d != out_dir and not k.startswith("wigley"))})
    rows = []
    for key, pr in prot.items():
        if pr["kmax"] == "unlimited":
            continue
        k0 = G / pr["U"] ** 2
        kmax = wc.KMAX_CASES[pr["kmax"]]
        L = wc.waterline_length(ks.hull_of(key.split("|")[0]))       # the rest waterline length
        rows.append((key, math.log2(L * k0), math.log2(pr["T"] * k0), math.log2(kmax / k0),
                     math.log2(pr["chosen"][0]), math.log2(pr["chosen"][1]), pr["capped"]))
    A = np.array([[1.0, r[1], r[2], r[3]] for r in rows])
    bx = np.array([r[4] for r in rows])
    bz = np.array([r[5] for r in rows])
    cx, *_ = np.linalg.lstsq(A, bx, rcond=None)
    cz, *_ = np.linalg.lstsq(A, bz, rcond=None)
    best = None
    for sx in np.arange(0.0, 6.0, 0.05):
        for sz in np.arange(0.0, 6.0, 0.05):
            nx = np.ceil(A @ cx + sx)
            nz = np.ceil(A @ cz + sz)
            if np.all(nx >= bx) and np.all(nz >= bz) and np.all(nx + nz >= bx + bz + 1):
                cost = float(np.sum(2 ** (nx + nz)))
                if best is None or cost < best[0]:
                    best = (cost, sx, sz, nx, nz)
    _, sx, sz, nx, nz = best
    check = [{"case": r[0], "measured": [int(2 ** r[4]), int(2 ** r[5])], "capped": r[6],
              "rule": [int(2 ** a), int(2 ** b)], "panel_margin": float(2 ** (a + b - r[4] - r[5]))}
             for r, a, b in zip(rows, nx, nz)]
    out = {"form": "log2 N = ceil(c0 + a log2(L k0) + b log2(T k0) + c log2(kmax/k0))",
           "Nx": {"coef": (cx + np.array([sx, 0, 0, 0])).tolist()}, "Nz": {"coef": (cz + np.array([sz, 0, 0, 0])).tolist()},
           "check": check, "margin_min": min(c["panel_margin"] for c in check),
           "margin_max": max(c["panel_margin"] for c in check),
           "margin_median": float(np.median([c["panel_margin"] for c in check]))}
    a4 = {}
    for d in (*extra_dirs, out_dir):
        p = d / "a4.json"
        if p.exists():
            a4.update({k: v for k, v in json.loads(p.read_text()).items()
                       if d == out_dir or k.startswith("wigley")})
    dts = []
    for key, v in a4.items():
        pr = prot[key]
        kmax = wc.KMAX_CASES[pr["kmax"]]
        k0 = G / pr["U"] ** 2
        dt0 = 2 * math.pi / (8 * math.sqrt(G * min(kmax, 4 * k0)))
        alias = 2 * math.pi / (kmax * pr["U"] + math.sqrt(G * kmax))
        dt = dt0
        while dt > 0.9 * alias:
            dt /= 2
        dts.append({"case": key, "measured": v["chosen_dt"], "rule": dt, "ok": dt <= v["chosen_dt"] + 1e-12,
                    "measured_over_alias": v["chosen_dt"] / alias, "err_vs_steady": v["err_vs_steady"]})
    out["dt"] = {"form": "largest 2 pi/(8 omega_ref)/2^n <= 0.9 * 2 pi/(kmax U + sqrt(g kmax))", "check": dts}
    out["note"] = ("Nx and Nz are a refit over the cases of this run (Wigley and the feeder). "
                   "They are not the rule the wake model ships: that one, under 'shipped', was "
                   "fitted over the Wigley and three earlier review hulls whose meshes are not "
                   "distributed and cannot be regenerated from the repository.")
    shipped = wc.SHIPPED_PANEL_RULE
    sx, sz = (np.ceil(A @ np.array(shipped[k])) for k in ("Nx", "Nz"))
    out["shipped"] = {
        "Nx": {"coef": list(shipped["Nx"])}, "Nz": {"coef": list(shipped["Nz"])},
        "check": [{"case": r[0], "measured": [int(2 ** r[4]), int(2 ** r[5])], "capped": r[6],
                   "rule": [int(2 ** a), int(2 ** b)], "covers": bool(a >= r[4] and b >= r[5])}
                  for r, a, b in zip(rows, sx, sz, strict=True)]}
    wc.write_json(out_dir / "rule.json", out)
    print("NOTE:", out["note"])
    shown = {k: v for k, v in out.items() if k not in ("check", "dt", "shipped")}
    print(json.dumps(shown, indent=1))
    for c in out["shipped"]["check"]:
        print("shipped", c)
    for c in check:
        print(c)
    print(sum(d["ok"] for d in dts), len(dts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", nargs="+", default=["validate", "a2", "a4", "k4", "rule"])
    ap.add_argument("--workers", type=int, default=8)   # at most 8 worker processes
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    out_dir = wc.OUTPUT_ROOT / args.run
    for item in args.items:
        t0 = time.time()
        if item == "rule":
            item_rule(out_dir)
        elif item == "rule2":
            item_rule2(out_dir, (wc.OUTPUT_ROOT / os.environ.get("W0_REF_RUN", "ref"),))
        elif item in ("a2", "a4"):
            globals()[f"item_{item}"](out_dir, args.workers, args.only)
        else:
            globals()[f"item_{item}"](out_dir, args.workers)
        print(f"== {item} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
