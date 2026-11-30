# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kelvin study, steady part (source, far field and validity):

  hulls      the hull table (Fn, L/B, B/T, rms and max |dY/dx|, wetted area) and the validity warnings
  wigley     Michell R and C_w of the parabolic Wigley against Fn (continuous H), humps and hollows,
             Wigley I; K7 (lambda-form against theta-form, 1e-8)
  farfield   per case (hull, U, k_max) and panel level (Nx, Nz): R (A1), cusp angle on r = 10 L (A3),
             f_drop; written for the convergence protocol (kelvin_spectral.py adds A2)
  k5         cusp angle fit over r = 10, 20, 40, 80 L and the decay exponents (report only)
  k1 k2 k3 k6  the reference's own checks with the fast path (kelvin_green.py)

    python kelvin_steady.py --run RUN [--items hulls wigley farfield k5 k1 k2 k3 k6]

Outputs: examples/simulation/scenarios/maritime/wake-sar/data/output/w0-kelvin/RUN/<item>.json (+ .csv, .svg).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import kelvin_green as kg
import numpy as np
import w0_common as wc

# N_x cap: 512 for the panel source; 1024 for every hull with the exact-jump source
NX_LEVELS = (16, 32, 64, 128, 256, 512) + ((1024,) if wc.SOURCE_MODE == "A8" else ())
NZ_LEVELS = (4, 8, 16, 32, 64, 128)
CUSP_DEG = math.degrees(math.atan(1 / (2 * math.sqrt(2))))   # 19.47122


def hull_of(name: str) -> wc.Hull:
    if name == "wigley":
        return wc.wigley(100.0)
    if name == "wigley_I":
        return wc.wigley_one(60.0)
    return wc.review_hull(name)


def cases():
    """(hull name, U) of the study: Wigley at the six Fn (L = 100 m), the review hull (the
    feeder) at the review speeds."""
    out = [("wigley", fn * math.sqrt(wc.G * 100.0)) for fn in wc.WIGLEY_FN]
    for name, speeds in wc.REVIEW_SPEEDS.items():
        out += [(name, U) for U in speeds]
    return out


def case_key(name, U, kname):
    return f"{name}|{U:.4f}|{kname}"


# --------------------------------------------------------------------------------------------

def item_hulls(out_dir):
    rows, data = [], {}
    for name in ("wigley", "wigley_I", *wc.REVIEW_SPEEDS):
        h = hull_of(name)
        rms, mx = wc.slope_stats(h)
        S = h.wetted_area if h.wetted_area is not None else wc.wetted_area_analytic(h)
        speeds = wc.REVIEW_SPEEDS.get(name, ())
        if name == "wigley":
            speeds = tuple(fn * math.sqrt(wc.G * h.L) for fn in wc.WIGLEY_FN)
        if name == "wigley_I":
            speeds = tuple(fn * math.sqrt(wc.G * h.L) for fn in (0.2, 0.3, 0.4))
        fns = [U / math.sqrt(wc.G * h.L) for U in speeds]
        warn = [("Fn<0.2" if fn < 0.2 else "") + (" rms|dY/dx|>0.1" if rms > 0.1 else "") for fn in fns]
        d = {"L_panel_m": h.L, "x_range_m": [h.x_min, h.x_max], "B_wl_m": h.B, "T_m": h.T,
             "L_over_B": h.L / h.B, "B_over_T": h.B / h.T, "rms_dYdx": rms, "max_dYdx": mx,
             "wetted_area_m2": S, "speeds_mps": speeds, "Fn": fns, "warnings": warn}
        data[name] = d
        rows.append([name, wc.fmt(h.L, 5), wc.fmt(h.B, 4), wc.fmt(h.T, 4), wc.fmt(h.L / h.B, 3),
                     wc.fmt(h.B / h.T, 3), wc.fmt(rms, 3), wc.fmt(mx, 3), wc.fmt(S, 5),
                     ", ".join(f"{fn:.3f}" for fn in fns), "; ".join(w.strip() or "-" for w in warn)])
        print(name, d, flush=True)
    wc.write_json(out_dir / "hulls.json", data)
    md = wc.markdown_table(["hull", "L (m)", "B (m)", "T (m)", "L/B", "B/T", "rms dY/dx", "max dY/dx",
                            "S (m^2)", "Fn", "warnings"], rows)
    (out_dir / "hulls.md").write_text(md + "\n")


def item_wigley(out_dir):
    h = wc.wigley(100.0)
    S = wc.wetted_area_analytic(h)
    fns = np.round(np.arange(0.15, 0.6001, 0.0025), 4)
    cw_cont, cw_pan, k7 = [], [], []
    p = wc.panels(h, 256, 64)
    for fn in fns:
        U = fn * math.sqrt(wc.G * h.L)
        R = wc.resistance_theta(wc.far_field(h, U, math.inf, n_panels=1200))
        Rm = wc.resistance_michell(h, U, math.inf, n_panels=1200)
        Rp = wc.resistance_theta(wc.far_field(p, U, math.inf, n_panels=1200))
        cw_cont.append(R / (0.5 * wc.RHO * U * U * S))
        cw_pan.append(Rp / (0.5 * wc.RHO * U * U * S))
        k7.append(abs(R - Rm) / R)
    cw_cont, cw_pan, k7 = map(np.array, (cw_cont, cw_pan, k7))
    # humps and hollows of the continuous-H curve (local extrema, parabolic refinement)
    ext = []
    for i in range(1, fns.size - 1):
        a, b, c = cw_cont[i - 1], cw_cont[i], cw_cont[i + 1]
        if (b > a and b > c) or (b < a and b < c):
            d = 0.5 * (a - c) / (a - 2 * b + c)
            ext.append({"kind": "hump" if b > a else "hollow", "Fn": float(fns[i] + d * 0.0025), "Cw": float(b)})
    # Wigley I (report only, L = 60 m): 512 x 128 panels, with the 256 x 64 change as its error
    h1 = wc.wigley_one(60.0)
    S1 = wc.wetted_area_analytic(h1)
    w1 = []
    p1, p1c = wc.panels(h1, 512, 128), wc.panels(h1, 256, 64)
    for fn in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        U = fn * math.sqrt(wc.G * h1.L)
        R = wc.resistance_theta(wc.far_field(p1, U, math.inf, n_panels=1200))
        Rc = wc.resistance_theta(wc.far_field(p1c, U, math.inf, n_panels=1200))
        w1.append({"Fn": fn, "U": U, "R_N": R, "Cw": R / (0.5 * wc.RHO * U * U * S1),
                   "rel_change_256x64": abs(Rc - R) / R})
    data = {"wetted_area_m2": S, "Fn": fns, "Cw_continuous": cw_cont, "Cw_panels_256x64": cw_pan,
            "K7_max_rel": float(k7.max()), "K7_bound": 1e-8, "extrema": ext,
            "wigley_I": {"wetted_area_m2": S1, "rows": w1}}
    wc.write_json(out_dir / "wigley.json", data)
    wc.write_csv(out_dir / "wigley_cw.csv", ["Fn", "Cw_continuous", "Cw_panels_256x64", "K7_rel"],
                 zip(fns.tolist(), cw_cont.tolist(), cw_pan.tolist(), k7.tolist()))
    wc.svg_plot(out_dir / "wigley_cw.svg", [("Michell, continuous H", fns, 1e3 * cw_cont),
                                            ("256 x 64 panels", fns, 1e3 * cw_pan)],
                "Parabolic Wigley (B/L 0.1, T/L 0.0625): Michell C_w", "Fn", "1000 C_w")
    print("wigley K7 max", k7.max(), "extrema", ext, flush=True)


# --------------------------------------------------------------------------------------------
# Far-field quantities per panel level: A1 (R), A3 (cusp on 10 L), f_drop

def cusp_on_arc(ff, r, lo=13.0, hi=20.8, coarse=0.02, step=0.002):
    """Angle of the cusp's envelope maximum on the arc r behind the ship.

    Envelope: |complex far field| (the analytic signal of the Airy caustic). The cusp maximum is
    the outermost (largest-angle) local maximum of the envelope that reaches 30 % of the scan's
    maximum: the Airy function's first lobe. (At r = 10-20 L the interference of transverse and
    diverging waves inside the wedge can exceed it, so the global maximum is not used.)
    A 0.02 deg scan, a 0.002 deg scan around the chosen lobe, then a parabolic refinement."""
    def env_of(a):
        ar = np.radians(a)
        return np.abs(wc.eta_far(ff, -r * np.cos(ar), r * np.sin(ar), complex_envelope=True))
    a0 = np.arange(lo, hi + coarse / 2, coarse)
    e0 = env_of(a0)
    peaks = [i for i in range(1, a0.size - 1) if e0[i] >= e0[i - 1] and e0[i] >= e0[i + 1]
             and e0[i] >= 0.3 * e0.max()]
    j = peaks[-1] if peaks else int(np.argmax(e0))
    a = np.arange(a0[j] - 2 * coarse, a0[j] + 2 * coarse + step / 2, step)
    env = env_of(a)
    i = int(np.argmax(env))
    i = min(max(i, 1), a.size - 2)
    y0, y1, y2 = env[i - 1], env[i], env[i + 1]
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(a[i] + d * step), float(y1), (a0, e0)


def item_a3(out_dir, workers):
    """Recompute A3 (cusp angle on r = 10 L) for every case and level with cusp_on_arc, in place."""
    far = json.loads((out_dir / "farfield.json").read_text())
    jobs = [(k, v["hull"], v["U"], v["kmax"]) for k, v in far.items() if v["kmax"] != "unlimited"]
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        for key, levels, ref in pool.map(_a3_case, jobs):
            for lv, a in levels.items():
                far[key]["levels"][lv]["cusp10"] = a
            if ref is not None:
                far[key]["continuous"]["cusp10"] = ref
            print("A3", key, levels["16x4"], levels["512x128"], ref, flush=True)
    wc.write_json(out_dir / "farfield.json", far)


def _a3_case(args):
    key, name, U, kname = args
    kmax = wc.KMAX_CASES[kname]
    h = hull_of(name)
    out = {}
    for Nx in NX_LEVELS:
        for Nz in NZ_LEVELS:
            ff = wc.far_field(wc.source(h, Nx, Nz, U), U, kmax, r_max=10 * h.L)
            out[f"{Nx}x{Nz}"] = cusp_on_arc(ff, 10 * h.L)[0]
    ref = None
    if h.kind == "wigley":
        ref = cusp_on_arc(wc.far_field(h, U, kmax, r_max=10 * h.L), 10 * h.L)[0]
    return key, out, ref


def _farfield_case(args):
    name, U, kname = args
    kmax = wc.KMAX_CASES[kname]
    h = hull_of(name)
    L = h.L
    res = {}
    t0 = time.time()
    for Nx in NX_LEVELS:
        for Nz in NZ_LEVELS:
            p = wc.source(h, Nx, Nz, U)
            R = wc.resistance_theta(wc.far_field(p, U, kmax, n_panels=800))
            row = {"R": R}
            if math.isfinite(kmax):
                ff = wc.far_field(p, U, kmax, r_max=10 * L)
                row["cusp10"] = cusp_on_arc(ff, 10 * L)[0]
            ffall = wc.far_field(p, U, wc.K_UPPER, n_panels=800)
            row["f_drop"] = wc.f_drop(ffall, kmax) if math.isfinite(kmax) else 0.0
            res[f"{Nx}x{Nz}"] = row
    ref = {}
    if h.kind == "wigley":
        ref["R"] = wc.resistance_theta(wc.far_field(h, U, kmax, n_panels=1600))
        if math.isfinite(kmax):
            ref["cusp10"] = cusp_on_arc(wc.far_field(h, U, kmax, r_max=10 * L), 10 * L)[0]
    return case_key(name, U, kname), {"hull": name, "U": U, "kmax": kname, "L": L,
                                       "Fn": U / math.sqrt(wc.G * L), "levels": res,
                                       "continuous": ref, "seconds": time.time() - t0}


def item_farfield(out_dir, workers):
    for name in wc.REVIEW_SPEEDS:
        hull_of(name)          # build the triangle caches once, before the workers start
    jobs = [(n, U, k) for n, U in cases() for k in wc.KMAX_CASES
            if not (wc.SOURCE_MODE == "A8" and n == "wigley")]      # exact jumps leave the Wigley bit-identical (T0)
    only = os.environ.get("W0_ONLY")
    if only:
        jobs = [j for j in jobs if only in case_key(*j)]
    bands = os.environ.get("W0_BANDS")             # e.g. "pi/2 unlimited": the bands to run (time limits)
    if bands:
        jobs = [j for j in jobs if j[2] in bands.split()]
    data = {}
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        for key, val in pool.map(_farfield_case, jobs):
            data[key] = val
            print(key, f"{val['seconds']:.0f}s", flush=True)
    wc.write_json(out_dir / "farfield.json", data)


# --------------------------------------------------------------------------------------------
# K5: cusp angle fit and decay exponents

def _k5_case(args):
    name, U, kname, Nx, Nz = args
    kmax = wc.KMAX_CASES[kname]
    k0 = wc.k0_of(U)
    if name.startswith("point"):
        # a single source at the arc center, depth f = f~ / k0 (L = 100 m sets the arc radii)
        ft = float(name.split(":")[1])
        L = 100.0
        src = wc.Panels(np.array([0.0]), np.array([-ft / k0]), np.array([[1.0]]), 1.0, 2 * ft / k0)
    else:
        h = hull_of(name)
        L = h.L
        src = h if h.kind == "wigley" else wc.panels(h, Nx, Nz)
    ff = wc.far_field(src, U, kmax, r_max=80 * L)
    radii = np.array([10, 20, 40, 80]) * L
    amax, env_max, interior = [], [], []
    for r in radii:
        a, e, _ = cusp_on_arc(ff, r)
        amax.append(a)
        env_max.append(e)
        ar = np.radians(np.arange(6.0, 14.0, 0.08))
        interior.append(float(np.sqrt(np.mean(wc.eta_far(ff, -r * np.cos(ar), r * np.sin(ar)) ** 2))))
    amax = np.array(amax)
    x = (k0 * radii) ** (-2.0 / 3.0)
    (alpha_c, c), *_ = np.linalg.lstsq(np.vstack([np.ones_like(x), -x]).T, amax, rcond=None)
    # with the bow/stern origin offset (L / 2) sin(alpha_c) / r of a finite hull (a logged addition)
    (alpha_c3, b3, c3), *_ = np.linalg.lstsq(np.vstack([np.ones_like(x), 1.0 / (k0 * radii), -x]).T, amax, rcond=None)
    p_cusp = np.polyfit(np.log(radii), np.log(env_max), 1)[0]
    p_int = np.polyfit(np.log(radii), np.log(interior), 1)[0]
    return case_key(name, U, kname), {"alpha_max_deg": amax, "alpha_c_fit_deg": alpha_c, "c": c,
                                       "error_deg": alpha_c - CUSP_DEG, "pass": abs(alpha_c - CUSP_DEG) <= 0.05,
                                       "alpha_c_fit3_deg": alpha_c3, "b3": b3, "c3": c3,
                                       "error3_deg": alpha_c3 - CUSP_DEG, "pass3": abs(alpha_c3 - CUSP_DEG) <= 0.05,
                                       "decay_cusp": p_cusp, "decay_interior": p_int,
                                       "source": name if name.startswith("point") else
                                       ("continuous" if name == "wigley" else f"{Nx}x{Nz}")}


def item_k5(out_dir, workers):
    U3 = 0.3 * math.sqrt(wc.G * 100)
    jobs = [("point:0.1", U3, "pi/2", 0, 0), ("point:0.5", U3, "pi/2", 0, 0), ("point:0.1", U3, "pi/0.5", 0, 0)]
    jobs += [(n, U, "pi/2", 128, 32) for n, U in cases()]
    data = {}
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        for key, val in pool.map(_k5_case, jobs):
            data[key] = val
            print("K5", key, val["alpha_max_deg"], val["alpha_c_fit_deg"], val["alpha_c_fit3_deg"],
                  val["decay_cusp"], val["decay_interior"], flush=True)
    wc.write_json(out_dir / "k5.json", data)


# --------------------------------------------------------------------------------------------
# K1, K2, K3, K6 with the fast path

def _flat(name, Nx, Nz, U):
    h = hull_of(name)
    return h, wc.panels(h, Nx, Nz).flat(U)


def item_k1(out_dir, workers):
    data = {}
    for fn, kname in ((0.2, "pi/2"), (0.3, "pi/2"), (0.5, "pi/2"), (0.3, "pi/0.5")):
        U = fn * math.sqrt(wc.G * 100.0)
        kmax = wc.KMAX_CASES[kname]
        h, (xp, zp, mp) = _flat("wigley", 16, 4, U)
        L = h.L
        lam = 2 * math.pi / wc.k0_of(U)
        res = {}
        for Xc in (-20 * L, -40 * L):
            for line in ("track", "10deg"):
                X = Xc + np.linspace(-2 * lam, 2 * lam, 49)
                y = np.zeros_like(X) if line == "track" else -X * math.tan(math.radians(10.0))
                t0 = time.time()
                full = kg.steady_eta(X, y, xp, zp, mp, U, kmax, workers=workers)
                ff = wc.far_field(wc.panels(h, 16, 4), U, kmax, r_max=float(np.max(np.hypot(X, y))) + L)
                far = wc.eta_far(ff, X, y)
                rel = float(np.linalg.norm(full - far) / np.linalg.norm(full))
                res[f"{Xc / L:.0f}L_{line}"] = {"rel_L2": rel, "pass": rel <= 1e-3,
                                                "max_abs_eta": float(np.max(np.abs(full))),
                                                "seconds": time.time() - t0}
                print("K1", fn, kname, Xc / L, line, rel, f"{time.time() - t0:.0f}s", flush=True)
        data[f"Fn{fn}|{kname}"] = res
    wc.write_json(out_dir / "k1.json", data)


def item_k2(out_dir, workers):
    data = {}
    for fn, kname in ((0.2, "pi/2"), (0.35, "pi/2"), (0.5, "pi/2"), (0.3, "pi/0.5")):
        U = fn * math.sqrt(wc.G * 100.0)
        kmax = wc.KMAX_CASES[kname]
        h, (xp, zp, mp) = _flat("wigley", 32, 8, U)
        L = h.L
        Xu, yu = np.meshgrid(np.linspace(3 * L, 5 * L, 9), np.linspace(-L, L, 9), indexing="ij")
        Xn, yn = np.meshgrid(np.linspace(-1.5 * L, 0.6 * L, 85), np.linspace(0.0, 0.6 * L, 13), indexing="ij")
        up = kg.steady_eta(Xu.ravel(), yu.ravel(), xp, zp, mp, U, kmax, workers=workers)
        near = kg.steady_eta(Xn.ravel(), yn.ravel(), xp, zp, mp, U, kmax, workers=workers)
        ratio = float(np.max(np.abs(up)) / np.max(np.abs(near)))
        data[f"Fn{fn}|{kname}"] = {"max_upstream": float(np.max(np.abs(up))), "max_eta": float(np.max(np.abs(near))),
                                   "ratio": ratio, "pass": ratio <= 1e-4}
        print("K2", fn, kname, ratio, flush=True)
    wc.write_json(out_dir / "k2.json", data)


def item_k2u(out_dir, workers):
    """K2 unbanded: the steady elevation without a band limit, the wavenumber integral cut only
    where the Michell amplitude |A(theta)| = (4 k0/U) sec^3 |H| has fallen below 1e-6 of its peak."""
    data = {}
    for fn in (0.2, 0.35, 0.5):
        U = fn * math.sqrt(wc.G * 100.0)
        h = hull_of("wigley")
        p = wc.panels(h, 16, 4)
        xp, zp, mp = p.flat(U)
        k0 = wc.k0_of(U)
        th = np.linspace(0, 0.5 * math.pi * (1 - 1e-6), 200001)
        K = k0 / np.cos(th) ** 2
        A = 4 * k0 / U / np.cos(th) ** 3 * np.abs(wc.kochin_panels(p, K, K * np.cos(th), U))
        k_cut = float(K[np.nonzero(A >= 1e-6 * A.max())[0].max()])
        L = h.L
        Xu, yu = np.meshgrid(np.linspace(3 * L, 5 * L, 9), np.linspace(-L, L, 9), indexing="ij")
        Xn, yn = np.meshgrid(np.linspace(-1.5 * L, 0.6 * L, 43), np.linspace(0.0, 0.6 * L, 7), indexing="ij")
        up = kg.steady_eta(Xu.ravel(), yu.ravel(), xp, zp, mp, U, k_cut, workers=workers)
        near = kg.steady_eta(Xn.ravel(), yn.ravel(), xp, zp, mp, U, k_cut, workers=workers)
        ratio = float(np.max(np.abs(up)) / np.max(np.abs(near)))
        data[f"Fn{fn}"] = {"k_cut": k_cut, "k_cut_over_k0": k_cut / k0, "max_upstream": float(np.max(np.abs(up))),
                           "max_eta": float(np.max(np.abs(near))), "ratio": ratio, "pass": ratio <= 1e-4}
        print("K2u", fn, data[f"Fn{fn}"], flush=True)
    wc.write_json(out_dir / "k2_unbanded.json", data)


def item_k2a13(out_dir, workers):
    """K2 power-law form (unbanded as k2u): (a) over X in [3L, 20L], |y| < L, the upstream residual
    max_y |eta| fits a power law with exponent >= 2; (b) for X >= 5L, the Hann-windowed Fourier
    amplitude of eta at k0 along x (y = 0 and 0.5 L) is <= 1e-4 max|eta|."""
    path = out_dir / f"k2_a13{os.environ.get('W0_TAG', '')}.json"
    data = {}
    fns = [float(f) for f in os.environ.get("W0_K2_FN", "0.2 0.35 0.5").split()]
    for fn in fns:
        U = fn * math.sqrt(wc.G * 100.0)
        h = hull_of("wigley")
        p = wc.panels(h, 16, 4)
        xp, zp, mp = p.flat(U)
        k0 = wc.k0_of(U)
        L = h.L
        th = np.linspace(0, 0.5 * math.pi * (1 - 1e-6), 200001)
        K = k0 / np.cos(th) ** 2
        A = 4 * k0 / U / np.cos(th) ** 3 * np.abs(wc.kochin_panels(p, K, K * np.cos(th), U))
        k_cut = float(K[np.nonzero(A >= 1e-6 * A.max())[0].max()])
        Xn, yn = np.meshgrid(np.linspace(-1.5 * L, 0.6 * L, 43), np.linspace(0.0, 0.6 * L, 7), indexing="ij")
        eta_max = float(np.max(np.abs(kg.steady_eta(Xn.ravel(), yn.ravel(), xp, zp, mp, U, k_cut, workers=workers))))
        # (a) power law
        Xa = np.geomspace(3 * L, 20 * L, 10)
        ya = np.array([0.0, 0.5 * L, L])
        XA, YA = np.meshgrid(Xa, ya, indexing="ij")
        ea = kg.steady_eta(XA.ravel(), YA.ravel(), xp, zp, mp, U, k_cut, workers=workers).reshape(XA.shape)
        res = np.max(np.abs(ea), axis=1)
        p_mid = -np.polyfit(np.log(Xa), np.log(res), 1)[0]
        p_bow = -np.polyfit(np.log(Xa - h.x_max), np.log(res), 1)[0]
        # (b) windowed k0 component
        lam = 2 * math.pi / k0
        Xb = np.arange(5 * L, 20 * L, lam / 6)
        comp = {}
        for yv in (0.0, 0.5 * L):
            eb = kg.steady_eta(Xb, np.full_like(Xb, yv), xp, zp, mp, U, k_cut, workers=workers)
            w = np.hanning(Xb.size)
            comp[f"y={yv / L:.1f}L"] = float(2 * np.abs(np.sum(w * eb * np.exp(-1j * k0 * Xb))) / np.sum(w))
        worst = max(comp.values())
        data[f"Fn{fn}"] = {"k_cut": k_cut, "max_eta": eta_max, "X_over_L": (Xa / L).tolist(), "residual": res.tolist(),
                           "exponent_vs_X_midship": p_mid, "exponent_vs_distance_from_bow": p_bow,
                           "a_pass": p_mid >= 2.0, "k0_component": comp, "k0_component_over_max": worst / eta_max,
                           "b_pass": worst <= 1e-4 * eta_max}
        print("K2-A13", fn, data[f"Fn{fn}"], flush=True)
        wc.write_json(path, data)


def item_k3(out_dir, workers):
    data = {}
    plan = [("wigley", 0.2, "pi/2"), ("wigley", 0.35, "pi/2"), ("wigley", 0.5, "pi/2"),
            ("wigley", 0.2, "pi/0.5"), ("wigley", 0.35, "pi/0.5"), ("wigley", 0.3, "unlimited"),
            ("fdr", 7.0, "pi/2"), ("fdr", 9.0, "pi/2")]
    for name, sp, kname in plan:
        h = hull_of(name)
        L = h.L
        U = sp * math.sqrt(wc.G * L) if name == "wigley" else sp
        kmax = wc.KMAX_CASES[kname]
        xp, zp, mp = wc.panels(h, 16, 4).flat(U)
        if kname == "unlimited":
            X = np.array([-0.4, -0.7, 0.55, -0.2, -0.6]) * L
            y = np.array([0.15, 0.3, 0.2, 0.35, 0.0]) * L
        else:
            X = np.array([-0.75, -1.5, 0.6, -0.3, -1.2]) * L
            y = np.array([0.25, 0.5, 0.3, 0.6, 0.0]) * L
        nodes = kg.theta_nodes(X, y, xp, wc.k0_of(U), kmax, float(np.min(np.abs(zp))))
        t0 = time.time()
        fast = kg.steady_eta(X, y, xp, zp, mp, U, kmax, nodes=nodes, workers=workers)
        direct = kg.steady_eta_direct(X, y, xp, zp, mp, U, kmax, nodes, workers=workers)
        rel = float(np.max(np.abs(fast - direct)) / np.max(np.abs(fast)))
        data[f"{name}|{U:.3f}|{kname}"] = {"fast": fast, "direct": direct, "max_rel": rel, "pass": rel <= 1e-8,
                                          "theta_nodes": int(nodes[0].size), "seconds": time.time() - t0}
        print("K3", name, U, kname, rel, f"{time.time() - t0:.0f}s", flush=True)
    wc.write_json(out_dir / "k3.json", data)


def item_k6(out_dir, workers):
    data = {}
    for fn in wc.WIGLEY_FN:
        U = fn * math.sqrt(wc.G * 100.0)
        h, (xp, zp, mp) = _flat("wigley", 16, 4, U)
        L = h.L
        lam = 2 * math.pi * U * U / wc.G
        row = {}
        for kname in ("pi/2", "unlimited"):
            X = np.linspace(-5 * L - 11 * lam, -5 * L, int(11 * 60) + 1)
            eta = kg.steady_eta(X, np.zeros_like(X), xp, zp, mp, U, wc.KMAX_CASES[kname], workers=workers)
            s = np.sign(eta)
            idx = np.nonzero(s[1:] * s[:-1] < 0)[0][::-1]          # from X = -5L backward
            xc = X[idx] - eta[idx] * (X[idx + 1] - X[idx]) / (eta[idx + 1] - eta[idx])
            gaps = -np.diff(xc)
            n = 20
            lam_m = float((xc[0] - xc[n]) / 10.0) if xc.size > n else float("nan")
            row[kname] = {"lambda_measured": lam_m, "lambda_theory": lam, "rel": lam_m / lam - 1,
                          "pass": abs(lam_m / lam - 1) <= 2e-3, "crossings": int(xc.size),
                          "gap_cv": float(np.std(gaps[:n]) / np.mean(gaps[:n]))}
            print("K6", fn, kname, lam_m / lam - 1, flush=True)
        data[f"Fn{fn}"] = row
    wc.write_json(out_dir / "k6.json", data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", nargs="+", default=["hulls", "wigley", "farfield", "k5", "k1", "k2", "k3", "k6"])
    ap.add_argument("--workers", type=int, default=8)   # at most 8 worker processes
    args = ap.parse_args()
    out_dir = wc.OUTPUT_ROOT / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in args.items:
        t0 = time.time()
        if item in ("farfield", "k5", "a3"):
            globals()[f"item_{item}"](out_dir, args.workers)
        elif item in ("k1", "k2", "k2u", "k2a13", "k3", "k6"):
            globals()[f"item_{item}"](out_dir, args.workers)
        else:
            globals()[f"item_{item}"](out_dir)
        print(f"== {item} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
