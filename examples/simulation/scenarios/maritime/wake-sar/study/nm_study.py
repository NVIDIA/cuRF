# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Neumann-Michell (NM) sources: implementation checks V0, V1, V2, V4, V5, the symmetry check and
the cost at the cap, on closed-form hulls only.

    python nm_study.py --run r1 --items v4,v0,v1,v2,v5,sym,cost --workers 4

Each item writes <out>/<item>.json under examples/simulation/scenarios/maritime/wake-sar/data/output/w9-study/nm/<run>/ and is
skipped when its file exists (resumable).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import nm_core as nc
import nm_green as ng
import numpy as np
import w0_common as wc

OUT_ROOT = wc.STUDY_DIR.parent / "data" / "output" / "w9-study" / "nm"
G = nc.G
L_W = 100.0
FN_V = (0.25, 0.30, 0.35, 0.40, 0.50)
S_V = (0.125, 0.25)
KBAND_DA = math.pi / 2.0          # d_A band of the Wigley regression H9 (its M3 band)


def speed(fn, L=L_W):
    return fn * math.sqrt(G * L)


def save(path: Path, data):
    path.write_text(json.dumps(data, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def script_hashes():
    out = {}
    for f in ("nm_core.py", "nm_green.py", "nm_solve.py", "nm_cuts.py", "nm_study.py"):
        out[f] = hashlib.sha256((wc.STUDY_DIR / f).read_bytes()).hexdigest()[:16]
    return out


# --------------------------------------------------------------------------------------------
# V4: exact triangle integral of E
# --------------------------------------------------------------------------------------------

def _collapsed_rule(n=8):
    x, w = np.polynomial.legendre.leggauss(n)
    u, wu = 0.5 * (x + 1), 0.5 * w
    U, V = np.meshgrid(u, u, indexing="ij")
    W = np.outer(wu, wu) * (1 - U)
    return U.ravel(), (V * (1 - U)).ravel(), W.ravel()


def _refined_integral(k, tri, level):
    s, t, w = _collapsed_rule(8)           # 64 points, exact to degree 15
    subs = [tri]
    for _ in range(level):
        new = []
        for a, b, c in subs:
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            new += [np.array([a, ab, ca]), np.array([ab, b, bc]), np.array([ca, bc, c]), np.array([ab, bc, ca])]
        subs = new
    S = np.array(subs)
    a2 = np.linalg.norm(np.cross(S[:, 1] - S[:, 0], S[:, 2] - S[:, 0]), axis=1)
    P = S[:, None, 0] + s[None, :, None] * (S[:, None, 1] - S[:, None, 0]) + t[None, :, None] * (S[:, None, 2] - S[:, None, 0])
    return np.sum(a2[:, None] * w[None, :] * np.exp(P @ k))


def item_v4(od, args):
    rng = np.random.default_rng(20261111)
    rows = []
    kinds = []
    # random triangles and wavenumbers; K h from 1e-4 to 50 (Taylor branch to strongly oscillatory)
    for trial in range(300):
        tri = rng.normal(size=(3, 3))
        tri[:, 2] = -np.abs(tri[:, 2])
        sc = 10 ** rng.uniform(-3, 1)
        tri *= sc
        K = 10 ** rng.uniform(-4, math.log10(50.0)) / sc
        th = rng.uniform(-1.55, 1.55)
        kinds.append((tri, K, th, "random"))
    # special directions: k orthogonal to an edge, a vertical waterline triangle, near-degenerate slivers
    for K in (1e-3, 0.3, 3.0, 30.0):
        tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, -0.8]])
        kinds.append((tri, K, 0.5 * math.pi - 1e-3, "edge-orthogonal"))
        kinds.append((tri, K, 0.0, "waterline"))
        sl = np.array([[0.0, 0.0, -0.1], [1.0, 1e-4, -0.1], [0.5, 2e-4, -0.1 - 1e-4]])
        kinds.append((sl, K, 0.3, "sliver"))
    worst = 0.0
    for tri, K, th, kind in kinds:
        k = nc.wave_vector(K, K * math.cos(th), K * math.sin(th))
        v = nc.tri_plane_wave(k[None], nc.shallow_first(tri[None]))[0]
        size = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=0), axis=1))
        lev = 3 if K * size < 3 else (5 if K * size < 20 else 6)
        r = _refined_integral(k, tri, lev)
        e = abs(v - r) / abs(r)
        worst = max(worst, e)
        rows.append({"kind": kind, "K_h": K * size, "rel_err": e})
    res = {"cases": len(rows), "max_rel_err": worst, "bound": 1e-10, "pass": worst <= 1e-10,
           "reference": "8x8 collapsed Gauss-Legendre (64 points, degree 15) on the triangle refined 3-6 times",
           "worst": sorted(rows, key=lambda r: -r["rel_err"])[:5]}
    save(od / "v4.json", res)
    print("V4", res["max_rel_err"], res["pass"], flush=True)


# --------------------------------------------------------------------------------------------
# V0: Green function
# --------------------------------------------------------------------------------------------

def item_v0(od, args):
    import cupy as cp
    import kelvin_green as kg
    from scipy.integrate import quad
    res = {}
    # (a) far field of a submerged Kelvin source at k0 f = 1 (the panel study's P1 case): eta on
    # y = 0.5 lambda_T, X in [-3.5, -0.5] lambda_T, against kelvin_green.steady_eta (unbanded),
    # relative L2 <= 1e-3
    U = 10.0
    k0 = G / U**2
    f = 1.0 / k0
    lam = 2 * math.pi / k0
    X = np.linspace(-3.5 * lam, -0.5 * lam, 241)
    y = np.full(X.size, 0.5 * lam)
    t0 = time.time()
    ref = kg.steady_eta(X, y, np.array([0.0]), np.array([-f]), np.array([1.0]), U, math.inf, workers=args.workers)
    t_ref = time.time() - t0
    fp = np.stack([X, y, np.zeros(X.size)], axis=1)
    sp = np.array([[0.0, 0.0, -f, 1.0]])
    t0 = time.time()
    out = ng.pair_values(fp, sp, k0, cstep=args.cstep, analytic=False, want_dx=True).get()
    t_gpu = time.time() - t0
    # phi = -m G, eta = (U/g) phi_x = -(U m / g) dG^F/dx at z = 0 (-1/r + 1/r' vanishes there)
    eta = -(U / G) * out[:, 0, 3]
    e = float(np.linalg.norm(eta - ref) / np.linalg.norm(ref))
    res["far_field"] = {"U": U, "k0_f": 1.0, "points": int(X.size), "rel_L2": e, "bound": 1e-3, "pass": e <= 1e-3,
                        "rms_ref": float(np.sqrt(np.mean(ref**2))), "t_ref_s": t_ref, "t_gpu_s": t_gpu}
    print("V0 far field", e, flush=True)
    # (b) the Rankine parts at r >= 0.1 f against exact closed forms (1e-10):
    #   (b1) the closed-form 1/u part: (k0/pi) Int sec^2 2Re(1/u) = -2/r', and the PV-paired Gv integrals
    #        = Gv_sym[-2/r'];  (b2) Liang's eq. 11 antiderivative of -1/r and -1/r' against direct quadrature
    #        of d/dzeta and d/deta of the kernel along xi from the far end on the same side.
    rng = np.random.default_rng(7)
    worst_b1, worst_b2 = 0.0, 0.0
    for _ in range(40):
        r = f * 10 ** rng.uniform(-1, 1)
        dirv = rng.normal(size=3)
        dirv /= np.linalg.norm(dirv)
        x = np.array([0.0, 0.0, -f * rng.uniform(0.05, 2.0)])
        xi = x + r * dirv
        xi[2] = -abs(xi[2]) - 1e-3 * f
        Xd, Yd, Zd = x[0] - xi[0], x[1] - xi[1], x[2] + xi[2]

        def integ(al, comp):
            c, s = math.cos(al), math.sin(al)
            u = (Zd + 1j * (Xd * c + Yd * s)) / c**2       # u / k0
            if comp == 0:
                return (1 / math.pi) * 2 * (1 / u).real / c**2
            if comp == 1:
                return -(2 / math.pi) * (1 / u).imag / c**3
            return -(2 / math.pi) * (s / c) * (1 / u).real / c**2

        vals = []
        for comp in range(3):
            # alpha and -alpha paired (the q-principal value at +-pi/2)
            v, _ = quad(lambda a: integ(a, comp) + integ(-a, comp), 0, 0.5 * math.pi, epsabs=0, epsrel=1e-13, limit=400)
            vals.append(v)
        exact = np.array(ng.sym_image(x, xi))
        worst_b1 = max(worst_b1, float(np.max(np.abs(np.array(vals) - exact) / np.max(np.abs(exact)))))
        # (b2) Liang eq. 11: G^xi_zeta, G^xi_eta of -1/r and -1/r', integrated from the far end on xi's side
        sgn = math.copysign(1.0, xi[0] - x[0])
        for img in (False, True):
            zs = -1.0 if img else 1.0          # 1/r' uses (zeta + z)

            def kern(t, comp):
                p = np.array([t, xi[1], xi[2]])
                dz = p[2] - zs * x[2]
                rr = math.sqrt((p[0] - x[0]) ** 2 + (p[1] - x[1]) ** 2 + dz**2)
                # d/dzeta(-1/rr) = dz / rr^3, d/deta(-1/rr) = (eta - y) / rr^3
                return (dz if comp == 0 else (p[1] - x[1])) / rr**3

            lo, hi = (xi[0], math.inf) if sgn > 0 else (-math.inf, xi[0])
            num = []
            for comp in range(2):
                v, _ = quad(lambda t: kern(t, comp), lo, hi, epsabs=0, epsrel=1e-13, limit=400)
                num.append(-v if sgn > 0 else v)
            d = xi[0] - x[0]
            dz = xi[2] - zs * x[2]
            rr = math.sqrt(d * d + (xi[1] - x[1]) ** 2 + dz * dz)
            liang = [-sgn * dz / (rr * (rr + abs(d))), -sgn * (xi[1] - x[1]) / (rr * (rr + abs(d)))]
            worst_b2 = max(worst_b2, float(np.max(np.abs(np.array(num) - liang) / np.max(np.abs(liang)))))
    res["rankine"] = {"pairs": 40, "r_over_f": [0.1, 10.0], "closed_form_1_over_u_max_rel": worst_b1,
                      "liang_eq11_max_rel": worst_b2, "bound": 1e-10,
                      "pass": max(worst_b1, worst_b2) <= 1e-10}
    print("V0 rankine", worst_b1, worst_b2, flush=True)
    # (c) reported: the GPU kernel against the numpy reference (scipy E1) at random hull-like pairs, the
    # alpha-panel count, the free-surface condition and the antiderivative relations by finite differences
    k0 = G / speed(0.25) ** 2
    pts = [(rng.uniform(-100, 100), rng.uniform(-12, 12), -rng.uniform(0.1, 12.5)) for _ in range(30)]
    fp = np.array([[p[0], p[1], 0.0] for p in pts])
    sp = np.array([[0.0, 0.0, p[2], 1.0] for p in pts])
    allv = ng.pair_values(fp, sp, k0, cstep=args.cstep, analytic=False).get()
    worst_c = 0.0
    for i, p in enumerate(pts):
        r = ng.green_ref_quad(*p, k0, 1e-11)
        m2, gy, gz = ng.sym_image(np.array([p[0], p[1], 0.0]), np.array([0.0, 0.0, p[2]]))
        refv = np.array([m2 + r[0], gy + r[1], gz + r[2]])
        worst_c = max(worst_c, float(np.max(np.abs(allv[i, i] - refv)) / np.max(np.abs(refv))))
    Xc, Yc, Zc, h = -12.0, 3.0, -1.5, 1e-3
    fr = lambda a, b, c: ng.green_ref(a, b, c, k0, 0.25, 16)
    dX = (fr(Xc + h, Yc, Zc) - fr(Xc - h, Yc, Zc)) / (2 * h)
    dY = (fr(Xc, Yc + h, Zc) - fr(Xc, Yc - h, Zc)) / (2 * h)
    dZ = (fr(Xc, Yc, Zc + h) - fr(Xc, Yc, Zc - h)) / (2 * h)
    res["kernel"] = {"cstep": args.cstep, "gpu_vs_scipy_max_rel": worst_c, "pairs": len(pts),
                     "fd_dxi_Gv_y_minus_dzeta_G": float(-dX[1] - dZ[0]),
                     "fd_dxi_Gv_z_plus_deta_G": float(-dX[2] - dY[0]),
                     "Gv_decay_ahead_X300": fr(300.0, 3.0, -1.0)[:3].tolist()}
    print("V0 kernel", worst_c, flush=True)
    save(od / "v0.json", res)


# --------------------------------------------------------------------------------------------
# V1 / V2 / V5 / sym on the Wigley family
# --------------------------------------------------------------------------------------------

def _cw_norm(s, U):
    S = nc.wigley_mesh(s, 2).area.sum()
    return 0.5 * wc.RHO * U**2 * S


def item_v1(od, args):
    import cupy as cp
    res = {"cases": {}}
    for s in S_V:
        for lev in (0, 1, 2):
            m = nc.wigley_mesh(s, lev)
            for fn in FN_V:
                U = speed(fn)
                th, w = nc.theta_grid_full(G / U**2)
                H = nc.kochin_nm(m, U, th, xp=cp)["all"]
                R = nc.resistance(U, th, w, H)
                RM = nc.resistance(U, th, w, nc.michell_wigley(s, U, th))
                res["cases"][f"s{s:g}_l{lev}_Fn{fn:.2f}"] = {"s": s, "level": lev, "Fn": fn, "nt_half": m.n_port,
                                                           "R": R, "R_Michell": RM, "d_R": abs(R / RM - 1)}
    # protocol: M1 <= 2 % between levels, coarser of the final pair
    verdict = {}
    for s in S_V:
        for fn in FN_V:
            c = [res["cases"][f"s{s:g}_l{l}_Fn{fn:.2f}"] for l in (0, 1, 2)]
            ch = [abs(c[l + 1]["R"] / c[l]["R"] - 1) for l in (0, 1)]
            lev = 0 if ch[0] <= 0.02 else (1 if ch[1] <= 0.02 else 2)
            verdict[f"s{s:g}_Fn{fn:.2f}"] = {"level": lev, "changes": ch, "d_R": c[lev]["d_R"]}
    ok = True
    for fn in FN_V:
        d8, d4 = verdict[f"s0.125_Fn{fn:.2f}"]["d_R"], verdict[f"s0.25_Fn{fn:.2f}"]["d_R"]
        p = d8 <= 0.03 and (d8 <= 0.6 * d4 or d8 <= 0.01)
        verdict[f"Fn{fn:.2f}"] = {"d8": d8, "d4": d4, "pass": p}
        ok &= p
    res["verdict"] = verdict
    res["pass"] = ok
    save(od / "v1.json", res)
    print("V1", ok, {k: v for k, v in verdict.items() if k.startswith("Fn")}, flush=True)


def _corr_path(od, mesh):
    return od / "cache" / f"near_{mesh.name}.npz"


def near_cached(od, mesh, workers):
    import nm_solve as ns
    p = _corr_path(od, mesh)
    if p.exists():
        z = np.load(p)
        return z["I"], z["J"], z["dv"], 0.0
    p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = np.arange(mesh.n_port)
    I, J, dv = ns.near_corrections(mesh, rows, workers)
    np.savez(p, I=I, J=J, dv=dv)
    return I, J, dv, time.time() - t0


def solve_case(od, mesh, fn, args, regions=None, L=L_W):
    """One (mesh, Fn): influence, iteration, record. Returns (record, result dict incl. a and H)."""
    import nm_solve as ns
    U = speed(fn, L)
    I, J, dv, t_near = near_cached(od, mesh, args.workers)
    t0 = time.time()
    inf = ns.Influence(mesh, U, corr=(I, J, dv), cstep=args.cstep, workers=args.workers)
    t_inf = time.time() - t0
    Gop = ns.gradient_operator(mesh)
    th, w = nc.theta_grid_full(G / U**2)
    t1 = time.time()
    it = ns.iterate(inf, Gop, th, w, regions=regions)
    t_it = time.time() - t1
    rec = {"Fn": fn, "U": U, "nt_half": mesh.n_port, "n_near": inf.n_near, "panels_mean": inf.panels_mean,
           "t_gpu_s": inf.t_gpu, "t_influence_s": t_inf, "t_near_s": t_near, "t_iterate_s": t_it,
           "iterates": it["iterates"], "converged": it["converged"], "R_W": it["iterates"][-1]["R_W"]}
    del inf
    return rec, it, (th, w)


def item_v2(od, args):
    """Full NM against Michell on Wigley s = 1/8, 1/4: d_R and d_A (A2 cuts, band pi/2) and linear vanishing."""
    import nm_cuts as nm_c
    f = od / "v2.json"
    res = json.loads(f.read_text()) if f.exists() else {"cases": {}}
    levels = [int(v) for v in args.levels.split(",")]
    svals = [float(v) for v in args.svals.split(",")] if args.svals else S_V
    fns = [float(v) for v in args.fns.split(",")] if args.fns else FN_V
    Xc, yc = _a2_cuts()
    for s in svals:
        for lev in levels:
            mesh = nc.wigley_mesh(s, lev)
            for fn in fns:
                key = f"s{s:g}_l{lev}_Fn{fn:.2f}"
                if key in res["cases"]:
                    continue
                rec, it, (th, w) = solve_case(od, mesh, fn, args)
                U = rec["U"]
                RM = nc.resistance(U, th, w, nc.michell_wigley(s, U, th))
                H0 = nc.kochin_nm(mesh, U, th, None, xp=__import__("cupy"))["all"]
                rec.update({"s": s, "level": lev, "R_Michell": RM, "R_Hogner": nc.resistance(U, th, w, H0),
                            "d_R": abs(rec["R_W"] / RM - 1)})
                S = mesh.area.sum()
                bn = band_record(U, th, w, it["H"]["all"], S)
                bm = band_record(U, th, w, nc.michell_wigley(s, U, th), S)
                rec["d_R_band"] = {k: abs(bn[k] / bm[k] - 1) for k in bn}
                if lev == args.da_level:
                    t0 = time.time()
                    eN, info = nm_c.evaluate_cuts(mesh, U, it["a"], KBAND_DA, Xc, yc, L_W, args.workers)
                    eM, _ = nm_c.michell_cuts(s, U, KBAND_DA, Xc, yc, L_W, args.workers)
                    rec["d_A"] = float(np.linalg.norm(eN - eM) / np.linalg.norm(eM))
                    rec["cuts_s"] = time.time() - t0
                    rec["cuts_info"] = info
                res["cases"][key] = rec
                save(f, res)
                print("V2", key, f"d_R {rec['d_R']:.4f}", rec.get("d_A"), "iters", len(rec["iterates"]),
                      f"{rec['t_influence_s']:.0f}s", flush=True)
    save(f, res)


def _a2_cuts(L=L_W):
    """The A2 cuts (as the Wigley regression H9).

    y = 0.5 L and 1 L over X in [-3 L, 0]; X = -L and -2 L over y in [0, 2 L].
    """
    h = 3 * L / 150
    Xl = np.arange(-3 * L, 0.0 + h / 2, h)
    yt = np.arange(0.0, 2 * L + h / 2, h)
    return (np.concatenate([Xl, Xl, np.full(yt.size, -L), np.full(yt.size, -2 * L)]),
            np.concatenate([np.full(Xl.size, 0.5 * L), np.full(Xl.size, 1.0 * L), yt, yt]))


def item_v5(od, args):
    """gamma = 1 in (a o b): H_fore + H_aft and R(gamma = 1) from the split reproduce (b)."""
    import cupy as cp
    mesh = nc.wigley_mesh(1.0, 0)
    rec, it, (th, w) = solve_case(od, mesh, 0.30, args)
    U = rec["U"]
    reg = nc.fore_aft(mesh, mesh.info["X_mid"])
    reg["all"] = np.ones(mesh.nt, bool)
    H = nc.kochin_nm(mesh, U, th, it["a"], reg, cp)
    Hs = H["fore"] + 1.0 * H["aft"]
    eH = float(np.max(np.abs(Hs - H["all"])) / np.max(np.abs(H["all"])))
    sp = nc.resistance_split(U, th, w, H["fore"], H["aft"])
    Rg = sp["R_ff"] + sp["R_fa"] + sp["R_aa"]
    R = nc.resistance(U, th, w, H["all"])
    eR = abs(Rg / R - 1)
    res = {"case": "wigley s=1 level 0 Fn 0.30 (final NM iterate)", "H_rel_max": eH, "R_rel": eR, "bound": 1e-12,
           "pass": max(eH, eR) <= 1e-12, "split": sp, "aft_share": sp["R_aa"] / R}
    save(od / "v5.json", res)
    print("V5", eH, eR, flush=True)


def item_sym(od, args):
    """Symmetric (port collocation + mirror) against the full evaluation (all triangles collocated), level 0."""
    import cupy as cp
    import nm_solve as ns
    mesh = nc.wigley_mesh(1.0, 0)
    U = speed(0.30)
    th, w = nc.theta_grid_full(G / U**2)
    Gop = ns.gradient_operator(mesh)
    out = {}
    for sym in (True, False):
        rows = np.arange(mesh.n_port) if sym else np.arange(mesh.nt)
        corr = ns.near_corrections(mesh, rows, args.workers)
        inf = ns.Influence(mesh, U, corr=corr, cstep=args.cstep, sym=sym)
        it = ns.iterate(inf, Gop, th, w, max_iter=3, tol=0.0)
        out[sym] = (it["H"]["all"], it["iterates"][-1]["R_W"], inf.full(it["phi"]))
        del inf
    eH = float(np.max(np.abs(out[True][0] - out[False][0])) / np.max(np.abs(out[False][0])))
    eP = float(np.max(np.abs(out[True][2] - out[False][2])) / np.max(np.abs(out[False][2])))
    res = {"case": "wigley s=1 level 0 Fn 0.30, 3 iterates", "H_rel_max": eH, "phi_rel_max": eP,
           "R_rel": abs(out[True][1] / out[False][1] - 1), "bound": 1e-10, "pass": max(eH, eP) <= 1e-10}
    save(od / "sym.json", res)
    print("sym", res, flush=True)


def band_record(U, th, w, H, S):
    """C_W (on the wetted area S) of H over K <= b k0 for the bands b, and unbanded."""
    k0 = G / U**2
    K = k0 / np.cos(th) ** 2
    q = 0.5 * wc.RHO * U**2 * S
    out = {}
    for b in (2, 4, 10, 30):
        sel = K <= b * k0
        out[f"K<={b}k0"] = nc.resistance(U, th[sel], w[sel], H[sel]) / q
    out["unbanded"] = nc.resistance(U, th, w, H) / q
    return out


def wigley_s1_record(mesh, rec, it, th, w):
    """C_W of the final NM iterate and of the Hogner source by band, with Michell's (diagnostic for the
    published NM check V3, which is not run here)."""
    import cupy as cp
    U = rec["U"]
    S = mesh.area.sum()
    H0 = nc.kochin_nm(mesh, U, th, None, xp=cp)["all"]
    return {"S": S, "NM": band_record(U, th, w, it["H"]["all"], S), "Hogner": band_record(U, th, w, H0, S),
            "Michell": band_record(U, th, w, nc.michell_wigley(1.0, U, th), S)}


def item_cost(od, args):
    """Cost at the cap (7936 triangles per half hull): influence (GPU pair sums, near quadrature), iteration and
    the Kochin evaluation, on the Wigley s = 1; with the C_W by band (diagnostic)."""
    import cupy as cp
    f = od / "cost.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    mesh = nc.wigley_mesh(1.0, 2)
    for fn in (0.25, 0.30):
        if f"Fn{fn:.2f}" in res:
            continue
        rec, it, (th, w) = solve_case(od, mesh, fn, args)
        U = rec["U"]
        t0 = time.time()
        reg = nc.fore_aft(mesh, 0.0)
        nc.kochin_nm(mesh, U, th, it["a"], reg, cp)
        rec["t_kochin_split_s"] = time.time() - t0
        rec["theta_nodes"] = int(th.size)
        rec["cw"] = wigley_s1_record(mesh, rec, it, th, w)
        res[f"Fn{fn:.2f}"] = rec
        save(f, res)
        print("cost", fn, {k: rec[k] for k in ("t_gpu_s", "t_near_s", "t_iterate_s", "t_kochin_split_s", "panels_mean")},
              flush=True)


def item_diag_s1(od, args):
    """Wigley s = 1 at Fn 0.30, 0.35, 0.40 (the published-curve speeds of V3), levels 0 and 1: NM, Hogner and
    Michell C_W by band. A diagnostic of the formulation; V3 itself is not evaluated here."""
    f = od / "diag_s1.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    for lev in (0, 1):
        mesh = nc.wigley_mesh(1.0, lev)
        for fn in (0.30, 0.35, 0.40):
            key = f"l{lev}_Fn{fn:.2f}"
            if key in res:
                continue
            rec, it, (th, w) = solve_case(od, mesh, fn, args)
            rec["cw"] = wigley_s1_record(mesh, rec, it, th, w)
            res[key] = rec
            save(f, res)
            print("diag", key, rec["cw"]["NM"]["unbanded"], rec["cw"]["Hogner"]["unbanded"], flush=True)


ITEMS = {"diag_s1": item_diag_s1, "v4": item_v4, "v0": item_v0, "v1": item_v1, "v2": item_v2, "v5": item_v5, "sym": item_sym,
         "cost": item_cost}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r1")
    ap.add_argument("--items", default="v4,v0,v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cstep", type=float, default=3.0)
    ap.add_argument("--levels", default="0,1")
    ap.add_argument("--da-level", type=int, default=1)
    ap.add_argument("--svals", default="")
    ap.add_argument("--fns", default="")
    args = ap.parse_args()
    od = OUT_ROOT / args.run
    od.mkdir(parents=True, exist_ok=True)
    for name in args.items.split(","):
        if name not in ("v2", "cost", "diag_s1") and (od / f"{name}.json").exists():
            print("skip", name, flush=True)
            continue
        t0 = time.time()
        prov = {"scripts": script_hashes(), "argv": vars(args), "start": time.strftime("%Y-%m-%d %H:%M:%S")}
        ITEMS[name](od, args)
        prov["wall_s"] = time.time() - t0
        provf = od / "provenance.json"
        allp = json.loads(provf.read_text()) if provf.exists() else {}
        allp = allp if "scripts" not in allp else {}
        allp.setdefault(name, []).append(prov)
        provf.write_text(json.dumps(allp, indent=1))
        print(f"item {name} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
