# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kelvin field: the frozen option against per-pulse evaluation, and the turning case.

Per-pulse reference: the memory integral of the Kelvin source history for an arbitrary path,
accumulated on a periodic water-frame wavenumber grid (spacing pi / k_max, the disk |k| < k_max):

    eta_hat(k, t) = -(1/pi) A_c,   A_c = sum_n w_n h_n(k) cos(omega (t - tau_n)),
    h_n(k) = U_n sum_j exp(|k| z_j) M_j(k . e_x(psi_n)) exp(-i k . p(tau_n)),   M_j(q) = sum_i m_ij exp(-i q x_i),

with history steps of dt (sources at step centers, the newest partial step at its center). The
fields are the frozen multipliers (eta, slope = i k eta). Wrap-around is checked by repeating the
straight case on a larger domain.

frozen: F(t_ref) in the ship's base frame, moved rigidly with the base pose (vectors rotate).
e_F(t) = ||F_frozen - F_pp|| / ||F_pp|| over the wake region (|F_pp| >= 1e-3 max), on a body-frame
box X in [-3 L, 0.5 L], y in [-1.5 L, 1.5 L]. The slope part of eps_sigma is
(10 log10 e) |d ln sigma0 / d theta_i| rms((s_frozen - s_pp) . h) for a broadside and an along-track look.

Turning case extras (report only): T_K from the reach rule, the field of the emission older than
t_first - T_K in the region (energy fraction), and the energy identity
E(t) - E(t0) = int U R dt + 4 pi rho [sum m phi_mem(sources)]_{t0}^{t} with R from Lagally.

Cases (the review hull, the feeder, on the tracks of the review campaign, config/cases.yaml):
straight at 6 m/s; turning at 5 m/s on psi = 20 deg sin(2 pi t / 96 s); stopped: a linear
deceleration from 4 m/s to 0 over 60 s, stopped 120 s before t_ref.

    python kelvin_frozen.py --run RUN [--cases straight turning stopped] [--dt 0.05]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import kelvin_steady as ks
import numpy as np
import w0_common as wc

G = wc.G
KMAX = math.pi / 2.0          # the frozen-option cases use the coarser band of the study (logged)
T_AP = 1.08                   # SAR geometry, 30 deg grazing, X band, 1 m: R * 1.30 lambda / (2 rho) / V
EVAL_OFFSETS = (0.0, -T_AP / 2, T_AP / 2, -5.0, 5.0, -30.0, 30.0)
TURN_SPEED, TURN_PERIOD_S = 8.0, 96.0     # the serpentine of the review campaign (yaw +-20 deg)


# --------------------------------------------------------------------------------------------
# paths (water frame = world, no current)

class Path:
    def __init__(self, t0, t1, speed, heading, step=0.01):
        self.tau = np.arange(t0, t1 + step, step)
        self.U = speed(self.tau)
        self.psi = heading(self.tau)
        v = np.stack([self.U * np.cos(self.psi), self.U * np.sin(self.psi)], 1)
        p = np.concatenate([[[0.0, 0.0]], np.cumsum(0.5 * (v[1:] + v[:-1]) * step, axis=0)])
        i0 = int(np.argmin(np.abs(self.tau)))
        self.p = p - p[i0]                       # p(0) = 0 (t_ref = 0)
        self.speed, self.heading = speed, heading

    def at(self, t):
        t = np.atleast_1d(t)
        return (np.stack([np.interp(t, self.tau, self.p[:, 0]), np.interp(t, self.tau, self.p[:, 1])], 1),
                self.heading(t), self.speed(t))


def case_definition(name):
    if name == "straight":
        return "fdr", lambda t: np.full_like(t, 9.0), lambda t: np.zeros_like(t)
    if name == "turning":
        amp = math.radians(20.0)
        return ("fdr", lambda t: np.full_like(t, TURN_SPEED),
                lambda t: amp * np.sin(2 * math.pi * t / TURN_PERIOD_S))
    if name == "stopped":
        def speed(t):
            return np.clip(7.0 * (-120.0 - t) / 60.0, 0.0, 7.0)
        return "fdr", speed, lambda t: np.zeros_like(t)
    raise ValueError(name)


def body_box(L, step):
    X = np.arange(-3.0 * L, 0.5 * L + step / 2, step)
    y = np.arange(-1.5 * L, 1.5 * L + step / 2, step)
    return np.meshgrid(X, y, indexing="ij")


def kelvin_reach(path, hull, L, t_first, t_last, box_step=8.0):
    """T_K: the smallest T with d(tau) > U(tau) (t_last - tau) / 2 for every tau < t_first - T.
    d(tau): distance from the stern at tau to the nearest point of the queried regions (the body
    boxes at the evaluation times)."""
    BX, BY = body_box(L, box_step)
    pts = []
    for te in (t_first, 0.0, t_last):
        p, psi, _ = path.at(te)
        c, s = math.cos(psi[0]), math.sin(psi[0])
        pts.append(np.stack([p[0, 0] + c * BX.ravel() - s * BY.ravel(), p[0, 1] + s * BX.ravel() + c * BY.ravel()], 1))
    pts = np.concatenate(pts)
    tau = path.tau[path.tau < t_first]
    p, psi, U = path.at(tau)
    stern = p + hull.x_min * np.stack([np.cos(psi), np.sin(psi)], 1)
    d = np.array([np.min(np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)) for sx, sy in stern[::10]])
    tt, UU = tau[::10], U[::10]
    bad = d <= 0.5 * UU * (t_last - tt)
    if not np.any(bad):
        return 0.0
    return float(t_first - tt[np.nonzero(bad)[0].min()])


# --------------------------------------------------------------------------------------------
# accumulation on the wavenumber grid (workers own disjoint wavenumber chunks)

def geom_of(src):
    """(grid x, rows z, grid m, jump x, jump z, jump m) of a panel or exact-jump source (U = 1)."""
    if isinstance(src, wc.Sources):
        return (src.x, src.z, src.m, src.ex, src.ez, src.em, src.sheets or [])
    e = np.zeros(0)
    return (src.x, src.z, src.m, e, e, e, [])


def kochin_table(geom, tk, tq):
    """H(|k|, q) on a (|k|, q) grid for the bilinear reads of a turning path."""
    px, zj, m, ex, ez, em, sheets = geom
    H = (np.exp(-1j * np.outer(tq, px)) @ m) @ np.exp(np.outer(zj, tk))          # (nq, nk)
    if em.size:
        H = H + (np.exp(-1j * np.outer(tq, ex)) * em[None, :]) @ np.exp(np.outer(ez, tk))
    if sheets:
        H = H + wc.sheet_kochin(sheets, tk[None, :], tq[:, None])
    return H.T.copy()


def _accumulate(args):
    (kx, ky, steps, tau, wts, P, PSI, US, geoms, gidx, table, evals, tail_cut, diag) = args
    kk = np.hypot(kx, ky)
    om = np.sqrt(G * kk)
    Ez = np.exp(np.outer(kk, geoms[0][1]))              # (nk, Nz); every geometry shares the rows
    Pp = np.zeros(kk.size, complex)
    Pm = np.zeros(kk.size, complex)
    tailP = None
    out = {}
    diag_rows = []
    order = np.argsort(evals)
    ev_sorted = [evals[i] for i in order]
    e_i = 0
    last_psi = None
    Hk = None
    for n in range(steps):
        t_n = tau[n]
        while e_i < len(ev_sorted) and ev_sorted[e_i] < t_n - 1e-12:
            out[ev_sorted[e_i]] = (Pp.copy(), Pm.copy())
            e_i += 1
        if tailP is None and t_n >= tail_cut:
            tailP = (Pp.copy(), Pm.copy())
        psi = PSI[n]
        if last_psi is None or (psi, gidx[n]) != last_psi:
            q = kx * math.cos(psi) + ky * math.sin(psi)
            if table is None:
                px, zj, m, ex, ez, em, sheets = geoms[gidx[n]]
                Hk = np.empty(kk.size, complex)
                for a in range(0, kk.size, 8192):               # chunks bound the memory per worker
                    b = a + 8192
                    M = np.exp(-1j * np.outer(q[a:b], px)) @ m        # (nk, Nz), exact
                    Hk[a:b] = np.sum(M * Ez[a:b], axis=1)
                    if em.size:
                        Hk[a:b] += np.exp(np.outer(kk[a:b], ez) - 1j * np.outer(q[a:b], ex)) @ em
                    if sheets:
                        Hk[a:b] += wc.sheet_kochin(sheets, kk[a:b], q[a:b])
            else:                                                    # bilinear in (|k|, q)
                tk, tq, Ht = table
                fa = kk / tk[1]
                fb = (q - tq[0]) / (tq[1] - tq[0])
                ia = np.minimum(fa.astype(np.int64), tk.size - 2)
                ib = np.minimum(fb.astype(np.int64), tq.size - 2)
                ua, ub = fa - ia, fb - ib
                Hk = ((1 - ua) * (1 - ub) * Ht[ia, ib] + ua * (1 - ub) * Ht[ia + 1, ib]
                      + (1 - ua) * ub * Ht[ia, ib + 1] + ua * ub * Ht[ia + 1, ib + 1])
            last_psi = (psi, gidx[n])
        a = wts[n] * US[n] * Hk * np.exp(-1j * (kx * P[n, 0] + ky * P[n, 1]))
        ph = np.exp(1j * om * t_n)
        Pp += a * ph
        Pm += a / ph
        if diag and (n % diag == 0):
            t = t_n
            e = np.exp(1j * om * t)
            Ac = 0.5 * (e * Pm + Pp / e)
            As = (0.5 / 1j) * (e * Pm - Pp / e)
            Ht = US[n] * Hk * np.exp(-1j * (kx * P[n, 0] + ky * P[n, 1]))
            kdot = kx * math.cos(psi) + ky * math.sin(psi)
            with np.errstate(divide="ignore", invalid="ignore"):
                w_over_k = np.where(kk > 0, om / kk, 0.0)
            energy = np.sum(np.abs(Ac) ** 2 + np.abs(As) ** 2)
            lag = np.sum((1j * kdot * w_over_k * As * np.conj(Ht)).real)
            mphi = np.sum((w_over_k * As * np.conj(Ht)).real)
            diag_rows.append((t, energy, lag, mphi))
    while e_i < len(ev_sorted):
        out[ev_sorted[e_i]] = (Pp.copy(), Pm.copy())
        e_i += 1
    if tailP is None:
        tailP = (Pp.copy(), Pm.copy())
    return out, tailP, diag_rows


def run_case(name, out_dir, dt, workers, scale=1.0, panels=None):
    hull_name, speed, heading = case_definition(name)
    hull = ks.hull_of(hull_name)
    L = hull.L
    t_first, t_last = min(EVAL_OFFSETS), max(EVAL_OFFSETS)
    long_path = Path(-800.0, t_last + 1.0, speed, heading)
    TK = kelvin_reach(long_path, hull, L, t_first, t_last)
    t_start = t_first - TK - 20.0                       # 20 s beyond the reach: the tail is measured
    path = Path(t_start - 1.0, t_last + 1.0, speed, heading)
    Umax = float(np.max(path.U))
    T_hist = t_last - t_start
    # domain: the path's bounding box plus the body boxes, extended by U T / 2 + L
    ext = scale * (0.5 * Umax * T_hist + L)
    lo = path.p.min(0) - ext
    hi = path.p.max(0) + ext
    d = math.pi / KMAX
    nx = int(2 ** math.ceil(math.log2((hi[0] - lo[0]) / d)))
    ny = int(2 ** math.ceil(math.log2((hi[1] - lo[1]) / d)))
    Px, Py = nx * d, ny * d
    origin = 0.5 * (lo + hi) - 0.5 * np.array([Px, Py])
    kxv = 2 * math.pi * np.fft.fftfreq(nx, d)
    kyv = 2 * math.pi * np.fft.fftfreq(ny, d)
    KX, KY = np.meshgrid(kxv, kyv, indexing="ij")
    inside = (np.hypot(KX, KY) < KMAX) & (np.hypot(KX, KY) > 0)
    kx, ky = KX[inside], KY[inside]
    # steps: centers of [t_start + n dt, t_start + (n + 1) dt]; evaluation times on step edges
    nsteps = int(round((t_last - t_start) / dt))
    edges = t_start + dt * np.arange(nsteps + 1)
    tau = 0.5 * (edges[1:] + edges[:-1])
    evals = [t_start + dt * round((te - t_start) / dt) for te in EVAL_OFFSETS]
    p_tau, psi_tau, U_tau = path.at(tau)
    P = p_tau - origin
    if panels is None:
        panels = choose_panels(out_dir, hull_name, float(np.max(U_tau)))
    # the source per history step: one geometry at constant speed; with exact jumps the closure length follows
    # the speed through water, so a decelerating track uses ten speed levels (nearest level per step)
    if wc.SOURCE_MODE == "A8" and np.ptp(U_tau) > 0:
        levels = np.linspace(0.1, 1.0, 10) * float(np.max(U_tau))
        gidx = np.argmin(np.abs(U_tau[:, None] - levels[None, :]), axis=1)
        srcs = [wc.source(hull, *panels, float(u)) for u in levels]
    else:
        gidx = np.zeros(U_tau.size, dtype=np.int64)
        srcs = [wc.source(hull, *panels, float(np.max(U_tau)))]
    geoms = [geom_of(sv) for sv in srcs]
    pan = srcs[0]
    tail_cut = t_first - TK
    diag = max(1, int(round(0.5 / dt))) if name == "turning" else 0
    chunks = np.array_split(np.arange(kx.size), workers)
    table = None
    if np.ptp(psi_tau) > 0:
        tk = np.linspace(0.0, KMAX, 257)
        tq = np.linspace(-KMAX, KMAX, int(math.ceil(2 * KMAX * L / 0.1)) + 1)
        table = (tk, tq, kochin_table(geoms[0], tk, tq))
    jobs = [(kx[c], ky[c], nsteps, tau, np.full(nsteps, dt), P, psi_tau, U_tau, geoms, gidx, table,
             evals, tail_cut, diag) for c in chunks]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_accumulate, jobs))
    t_acc = time.time() - t0
    dk2 = (2 * math.pi / Px) * (2 * math.pi / Py)
    om_all = np.sqrt(G * np.hypot(kx, ky))

    def gather(te, tail=False):
        Pp = np.concatenate([(p[1] if tail else p[0][te])[0] for p in parts])
        Pm = np.concatenate([(p[1] if tail else p[0][te])[1] for p in parts])
        order = np.concatenate(chunks)
        A_pp, A_pm = np.empty_like(Pp), np.empty_like(Pm)
        A_pp[order], A_pm[order] = Pp, Pm
        e = np.exp(1j * om_all * te)
        return 0.5 * (e * A_pm + A_pp / e)                 # A_c(k, te)

    BX, BY = body_box(L, 2.0)
    dkx, dky = 2 * math.pi / Px, 2 * math.pi / Py

    def fields_at(Ac, te):
        """eta, slopes (body components) on the body box posed at te: the k-grid amplitude is
        transformed onto a 0.5 m window around the box by two chirp-z transforms, then read by
        bicubic interpolation."""
        spec = np.zeros((nx, ny), complex)
        spec[inside] = -(1.0 / math.pi) * dk2 * Ac
        p, psi, _ = path.at(te)
        c, s = math.cos(psi[0]), math.sin(psi[0])
        wx = p[0, 0] + c * BX - s * BY - origin[0]
        wy = p[0, 1] + s * BX + c * BY - origin[1]
        h = d / 4
        x0, y0 = wx.min() - 4 * h, wy.min() - 4 * h
        nxw = int(math.ceil((wx.max() - x0) / h)) + 5
        nyw = int(math.ceil((wy.max() - y0) / h)) + 5
        res = []
        for mult in (1.0, 1j * KX, 1j * KY):
            res.append(interp_window(window_field(spec * mult, dkx, dky, x0, nxw, y0, nyw, h),
                                     (wx - x0) / h, (wy - y0) / h))
        eta, sx, sy = res
        return eta, c * sx + s * sy, -s * sx + c * sy, psi[0]

    cache = {te: fields_at(gather(te), te) for te in evals}

    ref_te = evals[0]
    eta_r, bx_r, by_r, psi_r = cache[ref_te]
    rows = []
    for off, te in zip(EVAL_OFFSETS, evals):
        eta, bx, by, psi = cache[te]
        mask_e = np.abs(eta) >= 1e-3 * np.abs(eta).max()
        smag = np.hypot(bx, by)
        mask_s = smag >= 1e-3 * smag.max()
        e_eta = float(np.linalg.norm((eta_r - eta)[mask_e]) / np.linalg.norm(eta[mask_e]))
        e_s = float(np.sqrt(np.sum(((bx_r - bx) ** 2 + (by_r - by) ** 2)[mask_s]) / np.sum(smag[mask_s] ** 2)))
        rms_broad = float(np.sqrt(np.mean(((by_r - by)[mask_s]) ** 2)))
        rms_along = float(np.sqrt(np.mean(((bx_r - bx)[mask_s]) ** 2)))
        win = (min(0.0, te), max(0.0, te))
        tt = np.linspace(*win, 2001) if te != 0 else np.array([0.0])
        psi_t = path.heading(tt)
        U_t = path.speed(tt)
        turn_total = float(np.sum(np.abs(np.diff(psi_t)))) if tt.size > 1 else 0.0
        turn_net = float(abs((psi_t[-1] - psi_t[0] + math.pi) % (2 * math.pi) - math.pi))
        dU = float(np.max(np.abs(U_t - path.speed(np.array([0.0]))[0])) / max(path.speed(np.array([0.0]))[0], 1e-12))
        rows.append({"offset_s": off, "t": te, "e_eta": e_eta, "e_slope": e_s, "rms_dslope_broadside": rms_broad,
                     "rms_dslope_along": rms_along, "turn_total_deg": math.degrees(turn_total),
                     "turn_net_deg": math.degrees(turn_net), "speed_change": dU,
                     "max_eta": float(np.abs(eta).max()), "max_slope": float(smag.max())})
        print(name, off, rows[-1], flush=True)
    result = {"hull": hull_name, "L": L, "panels": list(panels), "dt": dt, "kmax": KMAX, "T_K": TK,
              "t_start": t_start, "domain_m": [Px, Py], "grid": [nx, ny], "rows": rows,
              "accumulate_seconds": t_acc}
    # tail (emission before t_first - T_K) in the region, at each evaluation time
    tails = []
    for off, te in zip(EVAL_OFFSETS, evals):
        Ac_tail_raw = gather(te, tail=True)
        eta_t, bx_t, by_t, _ = fields_at(Ac_tail_raw, te)
        eta, bx, by, _ = cache[te]
        tails.append({"offset_s": off, "energy_fraction_eta": float(np.sum(eta_t**2) / np.sum(eta**2)),
                      "energy_fraction_slope": float(np.sum(bx_t**2 + by_t**2) / np.sum(bx**2 + by**2))})
    result["tail_before_t_first_minus_TK"] = tails
    if diag:
        t_d = np.array([r[0] for r in parts[0][2]])
        E = 2 * wc.RHO * G * dk2 * np.sum([[r[1] for r in p[2]] for p in parts], axis=0)
        R = -4 * wc.RHO * dk2 * np.sum([[r[2] for r in p[2]] for p in parts], axis=0)
        mphi = (1.0 / math.pi) * dk2 * np.sum([[r[3] for r in p[2]] for p in parts], axis=0)
        U_d = path.speed(t_d)
        work = np.concatenate([[0.0], np.cumsum(0.5 * (U_d[1:] * R[1:] + U_d[:-1] * R[:-1]) * np.diff(t_d))])
        bound = 4 * math.pi * wc.RHO * (mphi - mphi[0])
        lhs = E - E[0]
        rhs = work + bound
        sel = t_d > t_d[0] + 30
        result["energy_identity"] = {
            "max_rel_mismatch": float(np.max(np.abs(lhs[sel] - rhs[sel])) / np.max(np.abs(lhs[sel]))),
            "R_mean_N": float(np.mean(R[sel])), "R_min_N": float(np.min(R[sel])), "R_max_N": float(np.max(R[sel]))}
        wc.write_csv(out_dir / f"frozen_{name}_energy.csv", ["t", "E", "R", "work", "boundary"],
                     zip(t_d.tolist(), E.tolist(), R.tolist(), work.tolist(), bound.tolist()))
        print("energy", result["energy_identity"], flush=True)
    return result


def window_field(spec, dkx, dky, x0, nxw, y0, nyw, h):
    """f(x0 + a h, y0 + b h) = sum_k spec_k exp(i k . x) for spec in FFT order (two chirp-z passes)."""
    from scipy.signal import czt
    nx, ny = spec.shape
    g = np.fft.fftshift(spec)                     # index n <-> k = (n - N/2) dk
    ny2, nx2 = ny // 2, nx // 2
    gy = g * np.exp(1j * np.arange(ny) * dky * y0)[None, :]
    t = czt(gy, m=nyw, w=np.exp(1j * dky * h), a=1.0, axis=1)
    t *= np.exp(-1j * ny2 * dky * (y0 + h * np.arange(nyw)))[None, :]
    tx = t * np.exp(1j * np.arange(nx) * dkx * x0)[:, None]
    f = czt(tx, m=nxw, w=np.exp(1j * dkx * h), a=1.0, axis=0)
    f *= np.exp(-1j * nx2 * dkx * (x0 + h * np.arange(nxw)))[:, None]
    return f.real


def interp_window(grid, fx, fy):
    """Bicubic (4 x 4 Lagrange) interpolation inside a window grid (indices stay inside)."""
    ix = np.clip(np.floor(fx).astype(np.int64), 1, grid.shape[0] - 3)
    iy = np.clip(np.floor(fy).astype(np.int64), 1, grid.shape[1] - 3)
    tx, ty = fx - ix, fy - iy

    def w(t):
        return [-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2, -(t + 1) * t * (t - 2) / 2,
                (t + 1) * t * (t - 1) / 6]
    wx, wy = w(tx), w(ty)
    out = np.zeros(fx.shape)
    for a in range(4):
        for b in range(4):
            out += wx[a] * wy[b] * grid[ix - 1 + a, iy - 1 + b]
    return out


def interp_periodic(grid, fx, fy):
    """Bicubic (4 x 4 Lagrange) interpolation of a periodic grid at fractional indices."""
    nx, ny = grid.shape
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    tx, ty = fx - ix, fy - iy

    def w(t):
        return [-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2, -(t + 1) * t * (t - 2) / 2,
                (t + 1) * t * (t - 1) / 6]
    wx, wy = w(tx), w(ty)
    out = np.zeros(fx.shape)
    for a in range(4):
        for b in range(4):
            out += wx[a] * wy[b] * grid[(ix - 1 + a) % nx, (iy - 1 + b) % ny]
    return out


def choose_panels(out_dir, hull_name, U):
    """The protocol's chosen panels for this hull at k_max = pi/2 (nearest review speed), else 64 x 16."""
    path = out_dir / "protocol.json"
    if path.exists():
        prot = json.loads(path.read_text())
        best = None
        for key, val in prot.items():
            h, u, k = key.split("|")
            if h == hull_name and k == "pi/2":
                if best is None or abs(float(u) - U) < abs(best[0] - U):
                    best = (float(u), val["chosen"])
        if best:
            return tuple(best[1])
    return (64, 16)


def ktheta_sensitivity():
    """(10 log10 e) |d ln sigma0 / d theta_i| per radian at X band, 30 deg, crosswind look, from the
    KHCC composite (film_common, E = 0)."""
    import film_common as fc
    out = {}
    for u10 in (3.0, 7.0):
        st = fc.band_state(u10, 0.0, "X")
        for pol in ("VV", "HH"):
            for inc in (30.0, 60.0):
                h = 0.5
                sp = fc.sigma0(st, inc + h, "crosswind", pol)["total"]
                sm = fc.sigma0(st, inc - h, "crosswind", pol)["total"]
                out[f"U10={u10}|{pol}|{inc}"] = abs(10 * math.log10(sp / sm) / math.radians(2 * h))
    return out


def square_reach(path, hull, R, t_first, t_last):
    """T_K for a square query region of half-side R centered on the ship at t_last
    (axes along the world frame; the heading at t_last is 0.6 deg): the smallest T with
    d(tau) > U(tau) (t_last - tau) / 2 for every tau < t_first - T."""
    c, _, _ = path.at(t_last)
    tau = path.tau[path.tau < t_first][::5]
    p, psi, U = path.at(tau)
    stern = p + hull.x_min * np.stack([np.cos(psi), np.sin(psi)], 1)
    dx = np.maximum(np.abs(stern[:, 0] - c[0, 0]) - R, 0.0)
    dy = np.maximum(np.abs(stern[:, 1] - c[0, 1]) - R, 0.0)
    d = np.hypot(dx, dy)
    bad = d <= 0.5 * U * (t_last - tau)
    return 0.0 if not np.any(bad) else float(t_first - tau[np.nonzero(bad)[0].min()])


def run_tail(R, out_dir, workers, kmax, dt, ext_factor=1.0, panels=(64, 16)):
    """Report only: the turning feeder, square region of half-side R, T_run 1.1 s.
    Energy of the Kelvin elevation from track times older than t_first - T_K, over the region,
    as a fraction of the total; every component |k| < kmax is kept, including the unsteady ones
    below k0. Smallest grid: kmax well above k0 (the energy-bearing band), dt below the alias-free step."""
    hull_name, speed, heading = case_definition("turning")
    hull = ks.hull_of(hull_name)
    t_first, t_last = -0.55, 0.55
    long_path = Path(-1500.0, t_last + 1.0, speed, heading, step=0.05)
    TK = square_reach(long_path, hull, R, t_first, t_last)
    t_start = t_first - TK - 200.0                    # 200 s of tail emission is accumulated
    path = Path(t_start - 1.0, t_last + 1.0, speed, heading, step=0.05)
    T_hist = t_last - t_start
    Umax = float(np.max(path.U))
    ext = ext_factor * Umax * T_hist + R                # components up to group velocity U stay inside
    lo = path.p.min(0) - ext
    hi = path.p.max(0) + ext
    d = math.pi / kmax
    nx = int(2 ** math.ceil(math.log2((hi[0] - lo[0]) / d)))
    ny = int(2 ** math.ceil(math.log2((hi[1] - lo[1]) / d)))
    Px, Py = nx * d, ny * d
    origin = 0.5 * (lo + hi) - 0.5 * np.array([Px, Py])
    KX, KY = np.meshgrid(2 * math.pi * np.fft.fftfreq(nx, d), 2 * math.pi * np.fft.fftfreq(ny, d), indexing="ij")
    kk = np.hypot(KX, KY)
    inside = (kk < kmax) & (kk > 0)
    kx, ky = KX[inside], KY[inside]
    nsteps = int(round((t_last - t_start) / dt))
    edges = t_start + dt * np.arange(nsteps + 1)
    tau = 0.5 * (edges[1:] + edges[:-1])
    evals = [t_start + dt * round((te - t_start) / dt) for te in (t_first, 0.0, t_last)]
    p_tau, psi_tau, U_tau = path.at(tau)
    pan = wc.panels(hull, *panels)
    L = hull.L
    tk = np.linspace(0.0, kmax, 257)
    tq = np.linspace(-kmax, kmax, int(math.ceil(2 * kmax * L / 0.1)) + 1)
    geoms = [geom_of(pan)]
    table = (tk, tq, kochin_table(geoms[0], tk, tq))
    chunks = np.array_split(np.arange(kx.size), workers)
    jobs = [(kx[c], ky[c], nsteps, tau, np.full(nsteps, dt), p_tau - origin, psi_tau, U_tau, geoms,
             np.zeros(nsteps, dtype=np.int64), table, evals, t_first - TK, 0) for c in chunks]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_accumulate, jobs))
    order = np.concatenate(chunks)
    om = np.sqrt(G * np.hypot(kx, ky))
    dk2 = (2 * math.pi / Px) * (2 * math.pi / Py)
    rows = []
    for te in evals:
        res = {}
        for label in ("total", "tail"):
            Pp = np.concatenate([(p[1] if label == "tail" else p[0][te])[0] for p in parts])
            Pm = np.concatenate([(p[1] if label == "tail" else p[0][te])[1] for p in parts])
            A_pp, A_pm = np.empty_like(Pp), np.empty_like(Pm)
            A_pp[order], A_pm[order] = Pp, Pm
            e = np.exp(1j * om * te)
            Ac = 0.5 * (e * A_pm + A_pp / e)
            spec = np.zeros((nx, ny), complex)
            spec[inside] = -(1.0 / math.pi) * dk2 * Ac
            c, _, _ = path.at(te)
            h = d / 2
            nw = int(round(2 * R / h)) + 1
            res[label] = window_field(spec, 2 * math.pi / Px, 2 * math.pi / Py, c[0, 0] - R - origin[0], nw,
                                      c[0, 1] - R - origin[1], nw, h)
        frac = float(np.sum(res["tail"] ** 2) / np.sum(res["total"] ** 2))
        rows.append({"t": te, "tail_energy_fraction": frac, "rms_eta_total_m": float(np.sqrt(np.mean(res["total"] ** 2))),
                     "rms_eta_tail_m": float(np.sqrt(np.mean(res["tail"] ** 2)))})
        print("tail", R, kmax, rows[-1], flush=True)
    return {"R_m": R, "T_K_s": TK, "kmax": kmax, "k0": G / TURN_SPEED**2, "dt": dt, "panels": list(panels),
            "t_start": t_start, "domain_m": [Px, Py], "grid": [nx, ny], "ext_factor": ext_factor, "rows": rows,
            "max_fraction": max(r["tail_energy_fraction"] for r in rows), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cases", nargs="+", default=["straight", "turning", "stopped"])
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)   # at most 8 worker processes
    ap.add_argument("--wrap-check", action="store_true")
    ap.add_argument("--tail", action="store_true", help="the tail-energy item only")
    args = ap.parse_args()
    out_dir = wc.OUTPUT_ROOT / args.run
    path = out_dir / "frozen.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    if args.tail:
        tail = {}
        for R, kmax in ((1000.0, math.pi / 8), (1000.0, math.pi / 4), (2500.0, math.pi / 8)):
            tail[f"R={R:.0f}|kmax={kmax:.4f}"] = run_tail(R, out_dir, args.workers, kmax, 0.25)
            wc.write_json(out_dir / "tail_reach.json", tail)
        tail["R=1000|kmax=0.3927|ext1.5"] = run_tail(1000.0, out_dir, args.workers, math.pi / 8, 0.25, ext_factor=1.5)
        wc.write_json(out_dir / "tail_reach.json", tail)
        return
    try:
        data["sensitivity_db_per_rad"] = ktheta_sensitivity()
    except Exception as exc:          # the film module is another implementer's; report if absent
        data["sensitivity_db_per_rad"] = {"error": repr(exc)}
    for name in args.cases:
        t0 = time.time()
        data[name] = run_case(name, out_dir, args.dt, args.workers)
        data[name]["seconds"] = time.time() - t0
        wc.write_json(path, data)
    if args.wrap_check:
        res = run_case("straight", out_dir, args.dt, args.workers, scale=1.5, panels=tuple(data["straight"]["panels"]))
        base = data["straight"]["rows"]
        data["wrap_check_straight_1.5x"] = {"rows": res["rows"],
                                            "max_eta_change": max(abs(a["max_eta"] - b["max_eta"]) / b["max_eta"]
                                                                  for a, b in zip(res["rows"], base))}
        wc.write_json(path, data)


if __name__ == "__main__":
    main()
