# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel-method stern residual: Head's integral boundary layer with transpiration.

  - turbulent from x/L = 0.05 aft of the FP (flat-plate 1/7-power start, H = 1.4), marched along the hull
    rows (the double-body surface streamlines approximated by the structured rows) with the
    double-body edge speed U_e;
  - Head's entrainment method with the Ludwieg-Tillmann skin friction (published constants only):
        d theta/ds = C_f/2 - (H + 2)(theta/U_e) dU_e/ds
        d(U_e theta H1)/ds = U_e F,  F = 0.0306 (H1 - 3.0)^-0.6169
        H1 = 3.3 + 0.8234 (H - 1.1)^-1.287 (H <= 1.6),  3.3 + 1.5501 (H - 0.6778)^-3.064 (H > 1.6)
        C_f = 0.246 10^(-0.678 H) Re_theta^-0.268
  - separation at H >= 2.4: delta* frozen at its separation value (the separated area fraction reported);
  - the displacement effect: the transpiration velocity d(U_e delta*)/ds on the hull panels (both the
    double body and the wave problem), and behind the stern a wake of displacement thickness continuing
    from the trailing-edge values with C_f = 0 (H relaxing toward 1), as thin-ship sources on the
    centerplane, m = (U/2 pi) d(delta*_w)/dx dx dz.
"""

from __future__ import annotations

import math

import numpy as np
import w0_common as wc


def H1_of(H):
    H = np.asarray(H, float)
    return np.where(H <= 1.6, 3.3 + 0.8234 * np.maximum(H - 1.1, 1e-6) ** -1.287,
                    3.3 + 1.5501 * np.maximum(H - 0.6778, 1e-6) ** -3.064)


def H_of(H1):
    """Inverse of H1(H) by bisection on [1.11, 3.0]."""
    lo, hi = np.full(np.shape(H1), 1.1001), np.full(np.shape(H1), 3.0)
    for _ in range(60):
        m = 0.5 * (lo + hi)
        big = H1_of(m) > H1           # H1 decreases with H
        lo = np.where(big, m, lo)
        hi = np.where(big, hi, m)
    return 0.5 * (lo + hi)


def cf_lt(H, re_theta):
    return 0.246 * 10.0 ** (-0.678 * H) * np.maximum(re_theta, 10.0) ** -0.268


def march(s, ue, nu, theta0, H0, wall=True, step=None):
    """Head's method along s with edge speed ue(s) (arrays). Returns theta, H, delta*, separated flags."""
    n = s.size
    theta = np.zeros(n)
    H = np.zeros(n)
    sep = np.zeros(n, bool)
    theta[0], H[0] = theta0, H0
    due = np.gradient(ue, s) if n > 2 else np.zeros(n)
    frozen = None
    for i in range(n - 1):
        th, h = theta[i], H[i]
        ds = s[i + 1] - s[i]
        nsub = max(1, int(math.ceil(ds / (step or ds))))
        hh = ds / nsub
        for k in range(nsub):
            f = (k + 0.5) / nsub
            u = ue[i] + f * (ue[i + 1] - ue[i])
            du = due[i] + f * (due[i + 1] - due[i])

            def rhs(th_, h_):
                h1 = float(H1_of(h_))
                cf = float(cf_lt(h_, u * th_ / nu)) if wall else 0.0
                dth = cf / 2 - (h_ + 2) * th_ / u * du
                F = 0.0306 * max(h1 - 3.0, 1e-6) ** -0.6169
                # d(u th h1)/ds = u F  ->  dh1/ds = (u F - h1 (du th + u dth)) / (u th)
                dh1 = (u * F - h1 * (du * th_ + u * dth)) / (u * th_)
                return dth, dh1
            h1 = float(H1_of(h))
            a1 = rhs(th, h)
            th2, h12 = th + 0.5 * hh * a1[0], h1 + 0.5 * hh * a1[1]
            a2 = rhs(th2, float(H_of(np.array(max(h12, 3.0001)))))
            th = th + hh * a2[0]
            h1 = h1 + hh * a2[1]
            h = float(H_of(np.array(max(h1, 3.0001))))
        theta[i + 1], H[i + 1] = th, h
        if wall and h >= 2.4 and frozen is None:
            frozen = (th, h)
        if frozen is not None:
            theta[i + 1], H[i + 1] = frozen
            sep[i + 1] = True
    return theta, H, H * theta, sep


def hull_layer(case, Re_L: float, L: float, x_fp: float, step_frac: float = 0.002):
    """delta* and the transpiration velocity on the wave-problem hull panels (port half when sym).

    The layer is marched along strips of the structured hull (the double-body surface streamlines
    approximated by them): on the side sheets one strip per row band, on the bottom lids one strip per
    lane (the panels of a column ordered by y), each strip ordered in x; transom and other x-facing faces
    carry no layer. U_e is the tangential speed of the wave hull's own double body (for an aft-edge
    case the base-flow closure replaces the hull aft of x_c, so the hull is solved again without
    it).
    Returns (v_n per hull panel, record, per-strip trailing-edge state of the side strips for the wake)."""
    import panel_case as pc
    import panel_dawson as pd
    P = case.sol.hull.base
    U = case.U
    nu = U * L / Re_L
    db = case.db
    if case.sb.mode == "edge":
        db = pd.solve_double_body(pc.hull_quads_for(case.sb.wave_hull, case.sol.sym), U, case.sol.sym)
    g = db.velocity(P.c + 1e-6 * L * P.n)
    ue_vec = g.T
    ue = np.linalg.norm(ue_vec - np.einsum("ij,ij->i", ue_vec, P.n)[:, None] * P.n, axis=1)
    rows = np.asarray(case.body.rows)
    zc = P.c[:, 2]
    band = np.clip(np.searchsorted(rows, zc) - 1, 0, rows.size - 2)
    kind = np.where(np.abs(P.n[:, 2]) > 0.9, 1, np.where(np.abs(P.n[:, 0]) > 0.9, 2, 0))   # 0 side, 1 bottom, 2 face
    # lanes: the panels of one group sharing a column (x within 1e-6 L) ranked by y
    lane = np.zeros(P.size, np.int64)
    for k in (0, 1):
        for b in np.unique(band[kind == k]):
            idx = np.nonzero((band == b) & (kind == k))[0]
            xr = np.round(P.c[idx, 0] / (1e-6 * L)).astype(np.int64)
            order = np.lexsort((P.c[idx, 1], xr))
            ranks = np.zeros(idx.size, np.int64)
            for i in range(1, idx.size):
                ranks[order[i]] = ranks[order[i - 1]] + 1 if xr[order[i]] == xr[order[i - 1]] else 0
            lane[idx] = ranks
    vn = np.zeros(P.size)
    dstar = np.zeros(P.size)
    sep = np.zeros(P.size, bool)
    sep_area = 0.0
    te = []
    groups = sorted({(int(k), int(b), int(l)) for k, b, l in zip(kind, band, lane) if k != 2})
    for k, b, l in groups:
        idx = np.nonzero((kind == k) & (band == b) & (lane == l))[0]
        if idx.size < 3:
            continue
        idx = idx[np.argsort(-P.c[idx, 0])]
        x = P.c[idx, 0]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P.c[idx], axis=0), axis=1))])
        s = s + (x_fp - x[0])
        s0 = 0.05 * L
        u = np.maximum(ue[idx], 1e-3 * U)
        re_s = max(U * s0 / nu, 1.0)
        th0 = (7.0 / 72.0) * 0.37 * s0 * re_s ** -0.2
        start = s >= s0
        if not np.any(start):
            continue
        sel = np.nonzero(start)[0]
        ss = np.concatenate([[s0], s[sel]])
        uu = np.concatenate([[np.interp(s0, s, u)], u[sel]])
        th, H, ds, sp = march(ss, uu, nu, th0, 1.4, step=step_frac * L)
        dstar[idx[sel]] = ds[1:]
        sep[idx[sel]] = sp[1:]
        # transpiration d(U_e delta*)/ds (centered along the strip)
        f = uu * ds
        d = np.gradient(f, ss) if ss.size > 2 else np.zeros(ss.size)
        vn[idx[sel]] = d[1:]
        sep_area += float(np.sum(P.area[idx[sel]][sp[1:]]))
        if k == 0:
            te.append({"z": float(np.mean(zc[idx])), "x_te": float(x[-1]), "theta": float(th[-1]), "H": float(H[-1]),
                       "dstar": float(ds[-1]), "ue": float(uu[-1]), "dz": float(rows[b + 1] - rows[b])})
    # study checks (a bound against a runaway march, not a fit): flat-plate turbulent delta*/x = 0.046 Re_x^-0.2
    # on the parallel midbody's side strips, and delta* < 0.05 L where attached
    xs = x_fp - P.c[:, 0]
    mid = (kind == 0) & (np.abs(P.c[:, 0]) < 0.15 * L) & (P.c[:, 2] < -0.2 * case.body.T) & (dstar > 0)
    fp = 0.046 * xs * np.maximum(U * xs / nu, 1.0) ** -0.2
    ratio = dstar[mid] / fp[mid]
    att = (dstar > 0) & ~sep
    rec = {"nu": nu, "Re_L": Re_L, "separated_area_fraction": sep_area / float(P.area.sum()),
           "dstar_max_over_L": float(dstar.max() / L), "vn_rms_over_U": float(np.sqrt(np.mean(vn**2)) / U),
           "strips": len(groups),
           "flat_plate_ratio_midbody": [float(ratio.min()), float(np.median(ratio)), float(ratio.max())] if ratio.size else None,
           "dstar_AP_flat_plate_over_L": float(0.046 * L * (U * L / nu) ** -0.2 / L),
           "dstar_max_attached_over_L": float(dstar[att].max() / L) if att.any() else 0.0}
    rec["sanity_pass"] = bool(ratio.size and 0.5 <= rec["flat_plate_ratio_midbody"][0]
                              and rec["flat_plate_ratio_midbody"][2] <= 2.0 and rec["dstar_max_attached_over_L"] < 0.05)
    return vn, rec, te


def wake_sources(case, te: list, L: float, length: float, n: int = 64):
    """Thin-ship sources on the centerplane behind each row's trailing edge: the wake displacement
    thickness from Head's equations with C_f = 0 along the double-body speed at (x, 0, z)."""
    U = case.U
    xs, zs, ms = [], [], []
    for r in te:
        s = np.linspace(0.0, length, n + 1)
        x = r["x_te"] - s
        pts = np.stack([x, np.zeros_like(x), np.full_like(x, r["z"])], axis=1)
        g = case.db.velocity(pts)
        ue = np.maximum(np.linalg.norm(g, axis=0), 1e-3 * U)
        ue[0] = r["ue"]
        nu = U * L / 1e7
        th, H, ds, _ = march(s, ue, nu, r["theta"], min(r["H"], 2.39), wall=False, step=0.002 * L)
        # half-thickness of the wake = the one-side delta* (both sides shed); Y(x) = ds(s)
        Y = ds
        xc = 0.5 * (x[1:] + x[:-1])
        dY = Y[:-1] - Y[1:]                 # Y(x + dx) - Y(x) with x decreasing along s
        ms.append(U / (2 * math.pi) * dY * r["dz"])
        xs.append(xc)
        zs.append(np.full(xc.size, r["z"]))
    return np.concatenate(xs), np.concatenate(zs), np.concatenate(ms)
