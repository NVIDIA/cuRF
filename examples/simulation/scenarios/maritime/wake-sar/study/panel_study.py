# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel-method Kelvin sources: the study stages (numpy FP64; with W7_CUTS=gpu the cut Kochin sums
run in CuPy FP64, panel_cuts_gpu.py).

    ingest[:group]  hull ingestion: I-1..I-5, validity records, X1-X3, warnings (groups: bench,
                    variants, review)
    p4 p1           the double-body sphere; the submerged source (U2, U3 against Delta_F)
    protocol:CASE   the convergence protocol for kcs, dtmb5415, wigley (resumable; M3 at the band
                    pi/2)
    p2              full against half domain at KCS Fn 0.26
    kcs dtmb wigley kvlcc2   the hard targets and the reported items
    levels          speed-level spacing on the KCS
    review          the review hulls' Kochin and R_W against thin-ship
    rule cost report
    python panel_study.py --run RUN --items ITEM ... [--workers 8]

Outputs: examples/simulation/scenarios/maritime/wake-sar/data/output/w7-panel/RUN/ (JSON per stage; fields as .npz).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import traceback

import benchmark_common as bc
import numpy as np
import panel_case as pc
import panel_dawson as pd
import panel_geometry as pg
import panel_hulls as ph
import panel_influence as pi
import panel_kochin as pk
import w0_common as wc

G = wc.G
OUT_ROOT = wc.STUDY_DIR.parent / "data" / "output" / "w7-panel"
STAGE_BUDGET_S = float(os.environ.get("W7_STAGE_BUDGET_S", "1080"))
BOUNDS = {"M1": 0.02, "M2": 0.02, "M3": 0.03}
CAP = 30000
KBAND_M3 = math.pi / 2.0              # protocol cuts (16x cheaper). Not valid M3 evidence for the
                                      # panel sources: a band test moved a cut part by 22 %
T_START = time.time()


def out_dir(run):
    d = OUT_ROOT / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def save(path, data):
    wc.write_json(path, data)


def left():
    return STAGE_BUDGET_S - (time.time() - T_START)


def speed(name, fn):
    return fn * math.sqrt(G * pc.scale_of(name)["L"])


# --------------------------------------------------------------------------------------------
# ingestion (sections 3 and 7)
# --------------------------------------------------------------------------------------------

STUDY_SPEEDS = {"kcs": [0.195, 0.227, 0.26, 0.282, 0.152], "dtmb5415": [0.28, 0.41],
                "kvlcc2": [0.10, 0.12, 0.142, 0.16, 0.18], "wigley_s1": [0.25, 0.3, 0.35, 0.4, 0.5]}


def item_ingest(od, workers, group):
    res = load(od / "ingest.json", {})
    t_lad = ((32, 8), (64, 16), (128, 32))
    extra = {"dtmb5415": ((128, 64), (256, 64))}
    if group in ("bench", "all"):
        for name in ("wigley_s1", "kcs", "kvlcc2", "dtmb5415"):
            if name in res and "ladder" in res[name]:
                continue
            if left() < 700:          # a hull's ladder takes about 10 minutes; resume in the next stage
                print("stage budget: stop before", name, flush=True)
                break
            t0 = time.time()
            ing = pc.ingested(name, workers)
            t_ing = time.time() - t0
            lad = {}
            for nst, nr in t_lad + extra.get(name, ()):
                off, body, t_off = pc.offsets(name, nst, nr, workers)
                q = pg.body_quantities(body)
                ref = pg.wigley_exact() if name.startswith("wigley") else ing.mesh
                lad[f"{nst}x{nr}"] = {"I1": ph.i1_check(q, ing.mesh), "time_s": t_off,
                                      "I2": ph.i1_check(q, pg.wigley_exact()) if name.startswith("wigley") else None,
                                      "I3": ph.i3_check(name, q) if name in ph.I3_PUBLISHED else None,
                                      "panels": int(body.hull().shape[0])}
                print(name, nst, nr, {k: round(v["rel"] * 100, 3) for k, v in lad[f"{nst}x{nr}"]["I1"].items()
                                      if isinstance(v, dict)}, round(t_off, 1), flush=True)
            off, body, _ = pc.offsets(name, 64, 16, workers)
            L_fn = pc.scale_of(name)["L"]
            rec = pg.validity(ing, off, body, [fn * math.sqrt(G * L_fn) for fn in STUDY_SPEEDS.get(name, [])], L_fn)
            rec["ingest_time_s"] = t_ing
            tm = ing.transom_mesh
            rec["transom_mesh"] = None if tm is None else {k: tm[k] for k in ("A_T", "B_T", "T_T", "x_T", "triangles")}
            res[name] = {"ladder": lad, "record": rec, "mesh": ing.mesh}
            save(od / "ingest.json", res)
    if group in ("variants", "all"):
        base = pc.ingested("kcs", workers)
        for vname, make in (("kcs_leaky", lambda: ph.leaky(base.tri)), ("kcs_doubled", lambda: ph.doubled(base.tri))):
            if vname in res:
                continue
            if left() < 700:
                print("stage budget: stop before", vname, flush=True)
                return
            ing = pg.ingest(pg.HullInput(vname, make(), 1.0, np.eye(3), rest_waterline_m=0.0, L_ref=230.0))
            out = {}
            for nst, nr in ((128, 32),):
                off = pg.offsets(ing, nst, nr, workers)
                body = pg.build_body(ing, off)
                q = pg.body_quantities(body)
                out[f"{nst}x{nr}"] = {"I1_vs_intact": ph.i1_check(q, base.mesh), "amb": off.amb_fraction,
                                      "record": pg.validity(ing, off, body, [], 230.0)}
            res[vname] = out
            save(od / "ingest.json", res)
        if "catamaran" not in res:
            ing = pg.ingest(ph.catamaran())
            off = pg.offsets(ing, 64, 16, workers)
            body = pg.build_body(ing, off)
            q = pg.body_quantities(body)
            single = pg.wigley_exact()
            ref = {k: (2 * v if k in ("V", "A_WP", "S") else v) for k, v in single.items()}
            ref["B_wl"] = 30.0 + 10.0
            res["catamaran"] = {"I1_vs_two_wigleys": ph.i1_check(q, ref), "record": pg.validity(ing, off, body, [], 100.0)}
            save(od / "ingest.json", res)
    if group in ("review", "all"):
        for name in wc.REVIEW_SPEEDS:
            if name in res:
                continue
            if left() < 300:
                print("budget: stop before", name, flush=True)
                break
            t0 = time.time()
            ing = pc.ingested(name, workers)
            t_ing = time.time() - t0
            lad = {}
            for nst, nr in ((32, 8), (64, 16)):
                off, body, t_off = pc.offsets(name, nst, nr, workers)
                q = pg.body_quantities(body)
                lad[f"{nst}x{nr}"] = {"I1": ph.i1_check(q, ing.mesh), "time_s": t_off}
            rec = pg.validity(ing, off, body, list(wc.REVIEW_SPEEDS[name]), None)
            rec["ingest_time_s"] = t_ing
            tm = ing.transom_mesh
            rec["transom_mesh"] = None if tm is None else {k: tm[k] for k in ("A_T", "B_T", "T_T", "x_T", "triangles")}
            res[name] = {"ladder": lad, "record": rec, "mesh": ing.mesh, "triangles": int(ing.tri.shape[0])}
            save(od / "ingest.json", res)
            print(name, "done", round(time.time() - t0, 1), flush=True)


# --------------------------------------------------------------------------------------------
# P1, P4
# --------------------------------------------------------------------------------------------

def hemisphere(a, nth, nph):
    th = np.linspace(0, math.pi, nth + 1)
    ph_ = np.linspace(math.pi, 2 * math.pi, nph + 1)
    q = []
    for i in range(nth):
        for j in range(nph):
            P = lambda t, p: np.array([a * math.cos(t), a * math.sin(t) * math.cos(p), a * math.sin(t) * math.sin(p)])
            quad = np.array([P(th[i], ph_[j]), P(th[i + 1], ph_[j]), P(th[i + 1], ph_[j + 1]), P(th[i], ph_[j + 1])])
            if np.cross(quad[2] - quad[0], quad[3] - quad[1]) @ quad.mean(0) < 0:
                quad = quad[::-1]
            q.append(pg._quad_or_none(quad) if np.linalg.norm(quad[0] - quad[1]) > 0 else pg._quad_or_none(quad))
    return np.array([x for x in q if x is not None])


def item_p4(od, workers):
    a, U = 1.0, 1.0
    out = []
    for nth, nph in ((24, 12), (48, 24), (96, 48)):
        q = hemisphere(a, nth, nph)
        db = pd.solve_double_body(pd.port_half(q), U, True, workers=workers)
        P = db.hull.base
        g = db.velocity(P.c + 1e-9 * P.n, workers=workers)
        spd = np.linalg.norm(g, axis=0)
        th = np.arccos(np.clip(P.c[:, 0] / np.linalg.norm(P.c, axis=1), -1, 1))
        ex = 1.5 * U * np.sin(th)
        rr = np.linspace(1.5, 4, 12)
        ang = np.linspace(0, math.pi, 13)
        R, A = np.meshgrid(rr, ang)
        x, y = (R * np.cos(A)).ravel(), (R * np.sin(A)).ravel()
        g2 = db.velocity(np.stack([x, y, np.zeros_like(x)], 1), workers=workers)
        r = np.sqrt(x * x + y * y)
        ux = -U * (1 + a**3 / (2 * r**3) - 3 * a**3 * x**2 / (2 * r**5))
        uy = U * 3 * a**3 * x * y / (2 * r**5)
        e_pl = float(np.max(np.hypot(g2[0] - ux, g2[1] - uy) / np.hypot(ux, uy)))
        e_sp = float(np.max(np.abs(spd - ex)) / (1.5 * U))
        out.append({"panels_half": int(P.size), "sphere_max_rel_to_peak": e_sp, "plane_max_rel": e_pl,
                    "P5": db.net_source, "pass_sphere": e_sp <= 0.01, "pass_plane": e_pl <= 0.005})
        print(out[-1], flush=True)
    save(od / "p4.json", out)


def item_p1(od, workers):
    import kelvin_green as kg
    lam = 100.0
    U = math.sqrt(G * lam / (2 * math.pi))
    k0 = G / U**2
    f = 1 / k0
    m = 1.0
    X = np.linspace(-0.5 * lam, -3.5 * lam, 241)
    y = np.full_like(X, 0.5 * lam)
    ref = kg.steady_eta(X, y, np.array([0.0]), np.array([-f]), np.array([m]), U, math.inf, workers=workers)
    res = load(od / "p1.json", {"cases": []})
    res["inner"] = "mean (panel-mean inner derivative)"
    done = {(c["n_lam"], c["scheme"]) for c in res["cases"]}

    def zc(e):
        s = np.nonzero((e[:-1] < 0) & (e[1:] >= 0))[0]
        xc = X[s] + (X[s + 1] - X[s]) * (-e[s]) / (e[s + 1] - e[s])
        return float(np.mean(np.abs(np.diff(xc)))) if len(xc) > 1 else float("nan")
    for n_lam in (8, 16, 32, 64):
        for scheme in ("U2", "U3"):
            if (n_lam, scheme) in done or left() < 120:
                continue
            fs = pd.build_fs(None, None, None, U, lam, lam / n_lam, {"up": 1.5, "down": 3.75, "lat": 1.25}, True,
                             uniform=True)
            sol = pd.solve_wave(None, None, None, fs, U, scheme=scheme, sym=True, source=(0.0, 0.0, -f, m),
                                workers=workers)
            eta = pd.eta_at(sol, np.stack([X, y], 1))
            rel = float(np.linalg.norm(eta - ref) / np.linalg.norm(ref))
            # damping per wavelength and phase drift: fit amplitude and lag on thirds of the cut
            thirds = []
            for sl in (slice(0, 80), slice(80, 160), slice(160, 241)):
                lags = np.linspace(-0.25 * lam, 0.25 * lam, 501)
                cand = []
                for dl in lags:
                    sv = np.interp(X[sl] + dl, X[::-1], eta[::-1])
                    cand.append((float(np.sum(sv * ref[sl]) / math.sqrt(np.sum(sv**2) * np.sum(ref[sl] ** 2))), dl))
                best = max(cand)
                thirds.append({"amp": float(np.linalg.norm(eta[sl]) / np.linalg.norm(ref[sl])),
                               "lag_over_lambda": best[1] / lam, "rho": best[0]})
            amp = [t["amp"] for t in thirds]
            damping = (amp[2] / amp[0]) ** (1.0 / 2.0) if amp[0] > 0 else float("nan")   # per lambda (thirds 1 lambda apart)
            c = {"n_lam": n_lam, "scheme": scheme, "N_F": sol.counts["N_F"], "rel_L2": rel,
                 "zero_crossing_ratio": zc(eta) / zc(ref), "thirds": thirds, "amplitude_ratio_per_lambda": damping,
                 "phase_drift_per_lambda": (thirds[2]["lag_over_lambda"] - thirds[0]["lag_over_lambda"]) / 2.0,
                 "pass": bool(rel <= 0.05 and abs(zc(eta) / zc(ref) - 1) <= 0.01)}
            res["cases"].append(c)
            save(od / "p1.json", res)
            print(c, flush=True)


# --------------------------------------------------------------------------------------------
# cases with cuts
# --------------------------------------------------------------------------------------------

def kcs_cut_points(window="W_w"):
    x, cuts = bc.read_cuts()
    pts = {}
    for yc in bc.PRIMARY_CUTS + (bc.REPORT_CUT,):
        sel = bc.window_mask(x, bc.W_W if window == "W_w" else bc.W_H)
        pts[yc] = (x[sel], cuts[yc][sel])
    return pts


def dtmb_cut():
    with open(bc.BENCH_DIR / "dtmb5415" / "dtmb5415_wave_cut_fr028.csv") as handle:
        d = np.array([[float(r["x_over_L_aft_positive"]), float(r["zeta_over_L"]), float(r["UD_over_L"])]
                      for r in csv.DictReader(handle)])
    return d[:, 0], d[:, 1], d[:, 2]


def m3_points(name):
    """The primary cuts on W_w in body coordinates (X = -x L, y L)."""
    L = pc.scale_of(name)["L"]
    if name == "kcs":
        x = np.linspace(0.5, 2.5, 67)
        X = np.concatenate([-x * L for _ in bc.PRIMARY_CUTS])
        y = np.concatenate([np.full(x.size, yc * L) for yc in bc.PRIMARY_CUTS])
        return X, y
    if name == "dtmb5415":
        x = np.linspace(0.5, 2.5, 127)
        return -x * L, np.full(x.size, 0.172 * L)
    if name.startswith("wigley"):
        # the A2 cuts: y = 0.5 L and 1 L over X in [-3 L, 0]; X = -L and -2 L over y in [0, 2 L]
        h = 3 * L / 150
        Xl = np.arange(-3 * L, 0.0 + h / 2, h)
        yt = np.arange(0.0, 2 * L + h / 2, h)
        return (np.concatenate([Xl, Xl, np.full(yt.size, -L), np.full(yt.size, -2 * L)]),
                np.concatenate([np.full(Xl.size, 0.5 * L), np.full(Xl.size, 1.0 * L), yt, yt]))
    return None


def measure(name, fn, p: pc.Params, workers, with_cuts=True, kband=None):
    U = speed(name, fn)
    cases = pc.run_case(name, U, p, workers, kband=kband)
    th, w, H = pc.far(cases[0])
    if len(cases) > 1:
        H = pc.blend_H(cases, th)
    R = pk.resistance(U, th, w, H)
    rec = {"params": p.as_dict(), "U": U, "R": R, "N": max(c.N for c in cases),
           "R_pressure": pressure_resistance(cases[-1]), "aft_eta": aft_eta(name, cases[-1]),
           "kochin_info": {k: v for k, v in cases[-1].K.info.items() if k in ("f_D_max", "Phi_l_min", "box", "f_D_base_max", "f_D_at_max_base_part")},
           "N_H": cases[0].sol.counts["N_H"], "N_F": cases[0].sol.counts["N_F"],
           "times": cases[0].times, "modes": [c.sb.mode for c in cases]}
    eta = None
    if with_cuts and m3_points(name) is not None:
        X, y = m3_points(name)
        L = pc.scale_of(name)["L"]
        kb = KBAND_M3 * (ph.DTMB_LAMBDA if name == "dtmb5415" else 1.0)
        t0 = time.time()
        parts = []
        for c in cases:
            # a Kochin with the box quadrature of the M3 band (the far field keeps the full band)
            Km = pk.build_kochin_box(c.sol, c.sb, kb, c.p.box * c.extra['L'], -pc.BOX_Z * c.body.T,
                                     workers=workers, fs_keep=1e-4)
            e, info = pk.evaluate_cuts(Km, kb, X, y, L, workers)
            parts.append(e[0])
        if len(cases) == 1:
            eta = parts[0]
        else:
            wgt = (cases[1].sb.transom["Fn_T"] - 1.0) / 1.5
            eta = (1 - wgt) * parts[0] + wgt * parts[1]
        rec["cut_s"] = time.time() - t0
    return rec, th, w, H, eta, cases


def measure_capped(name, fn, p: pc.Params, workers):
    """measure() at p; when the case exceeds the 30 000-panel cap, Delta_F is coarsened by halves
    until it fits, and the next coarser level is solved too, so the capped case carries its last change."""
    q, n_cap = p, None
    while True:
        try:
            out = measure(name, fn, q, workers, with_cuts=False)
            break
        except pc.CapExceeded as e:
            n_cap = n_cap or e.n
            if q.n_lam <= 8:
                raise
            q = pc.Params(**{**q.as_dict(), "n_lam": q.n_lam // 2})
            print(f"{name} Fn {fn}: capped ({e.n} panels); n_lam {q.n_lam}", flush=True)
    if n_cap is None:
        return out, None
    coarse = measure(name, fn, pc.Params(**{**q.as_dict(), "n_lam": q.n_lam // 2}), workers, with_cuts=False)[0]
    return out, {"N_at_requested": n_cap, "n_lam_requested": p.n_lam, "n_lam_used": q.n_lam,
                 "n_lam_coarser": q.n_lam // 2, "R_coarser": coarse["R"], "N_coarser": coarse["N"]}


def pressure_resistance(case) -> dict:
    """A third R_W estimate: -int p n_x dS on the hull with p = rho/2 (U^2 - |grad phi|^2) of the wave solution,
    minus the same integral of the double body (d'Alembert: zero for the exact double body)."""
    sol = case.sol
    if sol.hull is None:
        return {}
    P = sol.hull.base
    sets, sig = [], []
    for g, s_ in zip(sol.groups, sol.sigmas):
        for ps_ in g.sets:
            sets.append(ps_)
            sig.append(s_)
    si = [np.arange(P.size) if k == 0 else None for k in range(len(sets))]
    _, grad = pi.field(P.c, sets, sig, self_index=si, want_phi=False)
    v = grad.T + np.array([-case.U, 0.0, 0.0])
    mult = 2.0 if sol.sym else 1.0
    fx = lambda vv, Q=P: float(mult * np.sum(-(0.5 * wc.RHO * (case.U**2 - np.sum(vv * vv, axis=1))) * Q.n[:, 0] * Q.area))
    if case.sb.mode == "edge":
        # aft edge: the double body differs from the wave hull aft of x_c: its d'Alembert residual
        # on its own panels
        Q = pi.make_panels(pc.hull_quads_for(case.sb.double_hull, sol.sym))
        gdb = case.db.velocity(Q.c + 1e-6 * case.extra["L"] * Q.n).T
        rdb = -fx(gdb, Q)
    else:
        gdb = case.db.velocity(P.c + 1e-6 * case.extra["L"] * P.n).T
        rdb = -fx(gdb)
    # the force on the hull is -int p n dS (n into the fluid); resistance is minus its x component
    return {"R_wave_solution": -fx(v), "R_double_body": rdb, "R_pressure": -fx(v) - rdb}


def aft_eta(name, case) -> dict:
    """The panel solution's own eta rms just behind the stern (x/L 0.5-0.98 aft of midship) on y/L 0.0741
    and 0.1509, over L (the measured KCS rms beside it)."""
    L = case.extra["L"]
    xs = np.linspace(0.5, 0.98, 33)
    out = {}
    for yc in (0.0741, 0.1509):
        e = pd.eta_at(case.sol, np.stack([-xs * L, np.full(xs.size, yc * L)], 1)) / L
        ok = np.isfinite(e)
        out[f"y{yc}"] = float(np.std(e[ok])) if ok.sum() > 3 else None
    if name == "kcs":
        x, cuts = bc.read_cuts()
        sel = (x > 0.5) & (x < 0.98)
        out["measured"] = {f"y{yc}": float(np.std(cuts[yc][sel])) for yc in (0.0741, 0.1509)}
    return out


def theta_res_deg(n_lam: float) -> float:
    """Resolution limit: k0 sec^2(theta_res) = k0 n / 16 (16 panels per wavelength, finer level)."""
    c2 = 16.0 / max(n_lam, 16.0)
    return math.degrees(math.acos(math.sqrt(c2)))


def changes(a, b):
    """M1, M2, M3 of level a against level b (b the reference). M2 (and P6) over
    |theta| <= min(85 deg, theta_res) of the finer level; the unrestricted M2 and the R_W share
    beyond theta_res reported."""
    th, w = np.array(a["th"]), np.array(a["w"])
    Ha, Hb = np.array(a["H"]), np.array(b["H"])
    n = max(a["params"]["n_lam"], b["params"]["n_lam"])
    tr = min(85.0, theta_res_deg(n))
    sel = np.abs(th) <= math.radians(tr)
    out = {"M1": abs(a["R"] - b["R"]) / b["R"],
           "M2": pk.m2_change(th, w, Ha, Hb, deg=tr) if sel.sum() >= 8 else 0.0,
           "M2_full": pk.m2_change(th, w, Ha, Hb), "theta_res_deg": tr}
    wt = w / np.cos(th) ** 3 * np.abs(Hb) ** 2
    out["R_share_beyond_theta_res"] = float(wt[~sel].sum() / wt.sum())
    if a.get("eta") is not None and b.get("eta") is not None:
        ea, eb = np.array(a["eta"]), np.array(b["eta"])
        out["M3"] = float(np.linalg.norm(ea - eb) / np.linalg.norm(eb))
    return out


def converged(ch):
    return all(ch[k] <= BOUNDS[k] / 2 for k in ch if k in BOUNDS)


PROTOCOL_CASES = {"kcs": ("kcs", 0.26), "dtmb5415": ("dtmb5415", 0.28), "wigley": ("wigley_s0.125", 0.25)}


def item_protocol(od, workers, case):
    name, fn = PROTOCOL_CASES[case]
    path = od / f"protocol_{case}.json"
    st = load(path, {"levels": {}, "steps": [], "state": None})
    levels = st["levels"]
    npz_path = od / f"protocol_{case}.npz"

    def key(p):
        return json.dumps(p.as_dict(), sort_keys=True)

    def get(p):
        k = key(p)
        if k in levels:
            return levels[k]
        if left() < 240:
            raise TimeoutError("stage budget")
        t0 = time.time()
        try:
            rec, th, w, H, eta, cases = measure(name, fn, p, workers, with_cuts=(case != "wigley"))
        except pc.CapExceeded as e:
            levels[k] = {"params": p.as_dict(), "capped": True, "N": e.n}
            save(path, st)
            return levels[k]
        rec.update({"th": th.tolist(), "w": w.tolist(), "H": [list(z) for z in zip(H.real, H.imag)],
                    "eta": None if eta is None else eta.tolist(), "wall_s": time.time() - t0})
        levels[k] = rec
        save(path, st)
        print(case, p.as_dict(), "N", rec["N"], "R", rec["R"], "t", round(time.time() - t0, 1), flush=True)
        return rec

    def hc(rec):
        return {**rec, "H": np.array([complex(a, b) for a, b in rec["H"]])}

    def step(p, field_, values):
        """Advance one parameter through values until two successive levels converge."""
        prev = None
        hist = []
        for v in values:
            q = pc.Params(**{**p.as_dict(), field_: v})
            r = get(q)
            if r.get("capped"):
                hist.append({"value": v, "capped": True, "N": r["N"]})
                break
            if prev is not None:
                ch = changes(hc(r), hc(prev[1]))
                hist.append({"value": v, "changes": ch, "N": r["N"]})
                if converged(ch):
                    return pc.Params(**{**p.as_dict(), field_: prev[0]}), hist, ch, False
            prev = (v, r)
        last = prev[0] if prev else getattr(p, field_)
        ch = hist[-1].get("changes") if hist and "changes" in hist[-1] else None
        return pc.Params(**{**p.as_dict(), field_: last}), hist, ch, True

    p = pc.Params() if st["state"] is None else pc.Params(**st["state"])
    plan = [("n_st", [32, 64, 128, 256]), ("n_r", [8, 16, 32, 64]), ("n_lam", [8, 16, 32, 64]),
            ("up", [0.25, 0.5, 1.0]), ("down", [0.5, 1.0, 2.0]), ("lat", [0.25, 0.5, 1.0]),
            ("box", [0.05, 0.1, 0.2])]
    done_steps = {s["field"] for s in st["steps"]}
    try:
        for field_, values in plan:
            if field_ in done_steps:
                continue
            extra = {}
            if field_ == "box":
                # d <= half the smallest margin between the hull and the domain edges
                dmax = 0.5 * min(p.up, p.down, p.lat)
                values = sorted({v for v in values if v <= dmax + 1e-12} | {round(dmax, 6)})
                extra["d_max"] = dmax
            values = [v for v in values if v >= getattr(p, field_)]
            p, hist, ch, capped = step(p, field_, values)
            if field_ == "box":
                Rs = [get(pc.Params(**{**p.as_dict(), "box": v})).get("R") for v in values]
                Rs = [r for r in Rs if r]
                extra["R_spread_rel"] = (max(Rs) - min(Rs)) / max(Rs) if Rs else None
                if capped:
                    p = pc.Params(**{**p.as_dict(), "box": values[-1]})
            st["steps"].append({"field": field_, "chosen": getattr(p, field_), "history": hist,
                                "last_change": ch, "capped_or_unconverged": capped, **extra})
            st["state"] = p.as_dict()
            save(path, st)
        if "scheme" not in done_steps:
            r2 = get(p)
            r3 = get(pc.Params(**{**p.as_dict(), "scheme": "U3"}))
            ch = changes(hc(r3), hc(r2)) if not r3.get("capped") else None
            ok = ch is not None and all(ch[k] <= BOUNDS[k] for k in ch if k in BOUNDS)
            st["steps"].append({"field": "scheme", "P6_changes": ch, "P6_pass": ok, "chosen": "U2" if ok else "U3"})
            if not ok:
                p = pc.Params(**{**p.as_dict(), "scheme": "U3"})
            st["state"] = p.as_dict()
            save(path, st)
        if "recheck" not in done_steps:
            base = get(p)
            hist = {}
            for field_ in ("n_st", "n_r"):
                q = pc.Params(**{**p.as_dict(), field_: 2 * getattr(p, field_)})
                r = get(q)
                hist[field_] = None if r.get("capped") else changes(hc(r), hc(base))
            st["steps"].append({"field": "recheck", "changes": hist})
        st["final"] = p.as_dict()
        save(path, st)
    except TimeoutError:
        print("stage budget reached; rerun to resume", flush=True)


# --------------------------------------------------------------------------------------------
# hard targets
# --------------------------------------------------------------------------------------------

def final_params(od, case, default=None, floor=True):
    """The protocol's choice, with the hull counts raised to the smallest ingestion level that meets I-1
    (I-1 holds for the panel body that is solved)."""
    st = load(od / f"protocol_{case}.json")
    if st and st.get("final"):
        p = pc.Params(**st["final"])
    elif st and st.get("state"):
        p = pc.Params(**st["state"])
    else:
        p = default or pc.Params()
    if floor:
        name = PROTOCOL_CASES.get(case, (case,))[0]
        name = "wigley_s1" if name.startswith("wigley") else name
        lad = (load(od / "ingest.json", {}).get(name) or {}).get("ladder", {})
        ok = sorted((int(k.split("x")[0]), int(k.split("x")[1])) for k, v in lad.items() if v["I1"]["pass"])
        if ok:
            p = pc.Params(**{**p.as_dict(), "n_st": max(p.n_st, ok[0][0]), "n_r": max(p.n_r, ok[0][1])})
    return p


def cut_eval(cases, X, y, kband, L, workers, names_list=(None,), od=None, tag=None, nparts=1, sub=4):
    """Cuts of one case (two blended for a transitional transom). With od/tag the alpha integral is split
    in nparts slices stored as they finish, so a stage that reaches its budget resumes (TimeoutError)."""
    parts = []
    info = {}
    for ic, c in enumerate(cases):
        acc = None
        t_part = 0.0
        # the cut Kochin: f_D points below 1e-4 of the largest dropped (they only widen the kappa spacing)
        Kc = pk.build_kochin_box(c.sol, c.sb, kband, c.p.box * c.extra['L'], -pc.BOX_Z * c.body.T,
                                 workers=workers, fs_keep=1e-4) if c.sol.hull is not None else c.K
        for i in range(nparts):
            f = None if od is None else od / f"partial_{tag}_{ic}_{i}of{nparts}.npy"
            if f is not None and f.exists():
                e = np.load(f)
            elif f is None or nparts == 1:
                t0 = time.time()
                e, info = pk.evaluate_cuts(Kc, kband, X, y, L, workers, names_list=names_list,
                                           part=(i, nparts) if nparts > 1 else None)
                if f is not None:
                    np.save(f, e)
            else:
                # each part in `sub` slices of the alpha nodes, stored as they finish (a full-band KCS part
                # takes about 18 min; the slices of part i are exactly its nodes: the edges coincide)
                e = None
                for j in range(sub):
                    fj = od / f"partial_{tag}_{ic}_{i * sub + j}of{nparts * sub}.npy"
                    if fj.exists():
                        ej = np.load(fj)
                    else:
                        if left() < max(240.0, 1.3 * t_part):
                            raise TimeoutError("stage budget")
                        t0 = time.time()
                        ej, info = pk.evaluate_cuts(Kc, kband, X, y, L, workers, names_list=names_list,
                                                    part=(i * sub + j, nparts * sub))
                        t_part = time.time() - t0
                        np.save(fj, ej)
                        print(f"cut part {i + 1}/{nparts} slice {j + 1}/{sub} {t_part:.0f} s", flush=True)
                    e = ej if e is None else e + ej
                np.save(f, e)
                for j in range(sub):
                    (od / f"partial_{tag}_{ic}_{i * sub + j}of{nparts * sub}.npy").unlink(missing_ok=True)
            acc = e if acc is None else acc + e
        parts.append(acc)
    if len(cases) == 1:
        return parts[0], info
    wgt = (cases[1].sb.transom["Fn_T"] - 1.0) / 1.5
    return (1 - wgt) * parts[0] + wgt * parts[1], info


def cut_metrics_pooled(x_list, model_list, meas_list, lam_over_L, fine_list):
    parts_m, parts_e = [], []
    per = []
    for x, em, ee, fine in zip(x_list, model_list, meas_list, fine_list):
        m = bc.cut_metrics(x, em, ee, bc.W_W, lam_over_L, fine)
        per.append(m)
        sel = bc.window_mask(x, bc.W_W)
        a, b = em[sel] - em[sel].mean(), ee[sel] - ee[sel].mean()
        parts_m.append(a)
        parts_e.append(b)
    a, b = np.concatenate(parts_m), np.concatenate(parts_e)
    RA = float(np.sqrt(np.sum(a * a) / np.sum(b * b)))
    # pooled lag: the lag maximizing the pooled correlation over the cuts (fine model grids)
    lags = np.linspace(-0.5 * lam_over_L, 0.5 * lam_over_L, 401)
    rho = []
    for dl in lags:
        num = den1 = den2 = 0.0
        for x, ee, (xf, ef) in zip(x_list, meas_list, fine_list):
            sel = bc.window_mask(x, bc.W_W)
            s = np.interp(x[sel] + dl, xf, ef)
            s = s - s.mean()
            e = ee[sel] - ee[sel].mean()
            num += np.sum(s * e)
            den1 += np.sum(s * s)
            den2 += np.sum(e * e)
        rho.append(num / math.sqrt(den1 * den2))
    rho = np.array(rho)
    i = int(np.argmax(rho))
    return {"R_A": RA, "E_rms": float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b * b))),
            "lag_over_lambda_T": float(lags[i] / lam_over_L), "rho_star": float(rho[i]), "rho_0": float(rho[200]),
            "per_cut": per}


def item_kcs(od, workers, part="main"):
    p = final_params(od, "kcs")
    res = load(od / "kcs.json", {})
    res["params"] = p.as_dict()
    L = 230.0
    cw_rows = bc.read_cw_measured()
    if "cw" not in res:
        res["cw"] = {}
    solved = {}
    for row in cw_rows:
        fn = row["Fn"]
        key = f"{row['source'][:5]}_{fn:.3f}"
        if key in res["cw"] or fn < 0.19 or left() < 300:
            continue
        capped = None
        if fn not in solved:
            solved[fn], capped = measure_capped("kcs", fn, p, workers)
        rec, th, w, H, _, cases = solved[fn]
        S = row["S_over_L2"] * L**2
        cwm = rec["R"] / (0.5 * wc.RHO * rec["U"] ** 2 * S)
        if capped is not None:
            capped["C_W_coarser"] = capped["R_coarser"] / (0.5 * wc.RHO * rec["U"] ** 2 * S)
            capped["last_change_C_W"] = abs(cwm - capped["C_W_coarser"])
        # fore/aft split on the panel H
        Hf = _subset_curve(cases[0].K, th, lambda x: x >= 0.0)
        Ha = H - Hf
        k0 = G / rec["U"] ** 2
        cfac = math.pi * wc.RHO * rec["U"] ** 2 / 2 * (4 * k0 / rec["U"]) ** 2 * w / np.cos(th) ** 3
        Rff = float(np.sum(cfac * np.abs(Hf) ** 2)); Raa = float(np.sum(cfac * np.abs(Ha) ** 2))
        Rfa = float(np.sum(cfac * 2 * np.real(Hf * np.conj(Ha))))
        res["cw"][key] = {"Fn": fn, "source": row["source"], "C_W": cwm, "R_W": rec["R"], "S_over_L2": row["S_over_L2"],
                          "measured": row["CW"], "band": row["CW_band"], "C_R": row["CR"], "N": rec["N"],
                          "split": {"R_ff": Rff / rec["R"], "R_aa": Raa / rec["R"], "R_fa": Rfa / rec["R"]},
                          "sinkage_trim": sinkage_trim(cases[0]), "wall_s": rec["times"]["case_s"],
                          "n_lam": rec["params"]["n_lam"], "capped": capped,
                          "R_pressure": rec.get("R_pressure"), "f_D_max": rec["kochin_info"].get("f_D_max")}
        save(od / "kcs.json", res)
        print("kcs cw", key, cwm, flush=True)
    if part in ("main", "cuts") and "cuts" not in res and left() > 300:
        U = speed("kcs", 0.26)
        cases = pc.run_case("kcs", U, p26(res, p), workers)
        x, cuts = bc.read_cuts()
        lam_over_L = 2 * math.pi * 0.26**2
        i0 = int(np.nonzero(x >= -0.85)[0][0]); i1 = int(np.nonzero(x <= 2.75)[0][-1])
        xf = np.linspace(x[i0], x[i1], 4 * (i1 - i0) + 1)
        ycuts = bc.PRIMARY_CUTS + (bc.REPORT_CUT,)
        X = np.concatenate([-xf * L for _ in ycuts])
        y = np.concatenate([np.full(xf.size, yc * L) for yc in ycuts])
        t0 = time.time()
        names_fore = [n for n in cases[0].K.terms]
        try:
            eta, info = cut_eval(cases, X, y, pc.KBAND_FULL, L, workers, od=od, tag="kcs_cuts", nparts=6)
        except TimeoutError:
            print("stage budget; rerun kcs to resume the cuts", flush=True)
            return
        eta = eta[0]
        n = xf.size
        model = {yc: eta[k * n:(k + 1) * n] / L for k, yc in enumerate(ycuts)}
        xs, ms, es, fines = [], [], [], []
        for yc in bc.PRIMARY_CUTS:
            xm = xf[::4]
            xs.append(xm); ms.append(model[yc][::4]); es.append(cuts[yc][i0:i1 + 1]); fines.append((xf, model[yc]))
        met = cut_metrics_pooled(xs, ms, es, lam_over_L, fines)
        rep = bc.cut_metrics(xf[::4], model[bc.REPORT_CUT][::4], cuts[bc.REPORT_CUT][i0:i1 + 1], bc.W_W, lam_over_L,
                             (xf, model[bc.REPORT_CUT]))
        wh = [bc.cut_metrics(xf[::4], model[yc][::4], cuts[yc][i0:i1 + 1], bc.W_H, lam_over_L, (xf, model[yc]))
              for yc in bc.PRIMARY_CUTS]
        res["cuts"] = {"pooled_W_w": met, "report_cut_W_w": rep, "W_h": wh, "eval": info, "eval_s": time.time() - t0}
        np.savez(od / "kcs_cuts.npz", xf=xf, **{f"y{yc:.4f}": model[yc] for yc in ycuts})
        save(od / "kcs.json", res)
        print("kcs cuts", met["R_A"], met["lag_over_lambda_T"], met["rho_star"], flush=True)
    if part in ("main", "p3") and "P3" not in res and left() > 300:
        try:
            res["P3"] = p3_case("kcs", 0.26, p26(res, p), workers, od)
            save(od / "kcs.json", res)
        except TimeoutError:
            print("stage budget; rerun kcs to resume P3", flush=True)
    if len(res.get("cw", {})) < 5 or "cuts" not in res or "P3" not in res:
        print("stage budget: kcs incomplete; rerun to resume", flush=True)


def p26(res, p):
    """The parameters solved at Fn 0.26 (Delta_F coarsened if the final level exceeded the cap)."""
    r = res.get("cw", {}).get("G2000_0.260") or {}
    return pc.Params(**{**p.as_dict(), "n_lam": r.get("n_lam", p.n_lam)})


def _subset_curve(K: pk.Kochin, th, region):
    """H on the curve from the terms whose points satisfy region(x)."""
    sub = {}
    for nme, t in K.terms.items():
        sub[nme] = t.select(region(t.x))
    return pk.Kochin(K.U, sub, {}).curve(th)


def sinkage_trim(case: pc.Case) -> dict:
    """Section 1.6 (report): heave force and pitch moment of p = rho/2 (U^2 - |grad phi|^2) on the hull,
    over the waterplane stiffness. Sinkage positive down (m), trim positive bow down (rad)."""
    sol = case.sol
    if sol.hull is None:
        return {}
    P = sol.hull.base
    sets, sig = [], []
    for g, s in zip(sol.groups, sol.sigmas):
        for ps in g.sets:
            sets.append(ps)
            sig.append(s)
    si = [np.arange(P.size) if k == 0 else None for k in range(len(sets))]
    _, grad = pi.field(P.c, sets, sig, self_index=si, want_phi=False)
    v = grad.T + np.array([-case.U, 0, 0])
    pdyn = 0.5 * wc.RHO * (case.U**2 - np.sum(v * v, axis=1))
    F = -(pdyn[:, None] * P.n * P.area[:, None])
    r = P.c
    M = np.cross(r, F)
    mult = 2.0 if sol.sym else 1.0
    Fz = mult * F[:, 2].sum()
    My = mult * M[:, 1].sum()
    top = pd.split_at_centerplane(case.sb.top_wave) if sol.sym else case.sb.top_wave
    Pl = pi.make_panels(top)
    Awp = float(Pl.area.sum())
    xf = float(np.sum(Pl.area * Pl.c[:, 0]) / Awp)
    IL = float(np.sum(Pl.area * (Pl.c[:, 0] - xf) ** 2))
    sink = -Fz / (wc.RHO * G * Awp)
    trim = My / (wc.RHO * G * IL)        # positive My (about +y, port) pitches the bow down
    L = pc.scale_of(case.name)["L"]
    return {"F_z_N": Fz, "M_y_Nm": My, "sinkage_m": sink, "trim_rad_bow_down": trim,
            "sinkage_FP_over_L": -(sink + trim * (0.5 * L - xf)) / L, "sinkage_AP_over_L": -(sink - trim * (0.5 * L + xf)) / L,
            "x_F": xf, "A_WP": Awp}


def p3_case(name, fn, p, workers, od):
    """P3: the table's steady eta against the panel solution's own eta on y/L 0.1509 and 0.2520, x/L from
    AP + 0.2 L to the domain end - 0.1 L."""
    U = speed(name, fn)
    cases = pc.run_case(name, U, p, workers)
    c = cases[-1] if len(cases) > 1 else cases[0]
    L = pc.scale_of(name)["L"]
    fs = c.sol.fsgrid
    x_ap = fs.domain["x_wl_aft"]
    x_end = fs.domain["x_down"] + 0.1 * L
    X = np.linspace(x_ap - 0.2 * L, x_end, 160)
    out = {}
    for yc in (0.1509, 0.2520):
        y = np.full(X.size, yc * L)
        own = pd.eta_at(c.sol, np.stack([X, y], 1))
        tab, info = cut_eval([c], X, y, c.extra["kband"], L, workers, od=od, tag=f"p3_{name}_{yc}", nparts=4)
        tab = tab[0]
        ok = np.isfinite(own)
        rel = float(np.linalg.norm(tab[ok] - own[ok]) / np.linalg.norm(own[ok]))
        out[f"y{yc}"] = {"rel_L2": rel, "pass": rel <= 0.08, "points": int(ok.sum()),
                         "rms_own": float(np.sqrt(np.mean(own[ok] ** 2))), "rms_table": float(np.sqrt(np.mean(tab[ok] ** 2)))}
        np.savez(od / f"p3_{name}_y{yc}.npz", X=X, own=own, table=tab)
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    out["params"] = p.as_dict()
    return out


def item_dtmb(od, workers):
    name = "dtmb5415"
    p = final_params(od, "dtmb5415")
    res = load(od / "dtmb.json", {})
    res["params"] = p.as_dict()
    L = ph.L_PP[name]
    U = speed(name, 0.28)
    if "cw" not in res:
        rec, th, w, H, _, cases = measure(name, 0.28, p, workers, with_cuts=False)
        S = 0.1486 * L**2
        res["cw"] = {"C_W": rec["R"] / (0.5 * wc.RHO * U**2 * S), "R_W": rec["R"], "N": rec["N"],
                     "modes": rec["modes"], "transom": cases[0].sb.transom and {k: v for k, v in cases[0].sb.transom.items()
                                                                              if k not in ("x_T_rows",)},
                     "slope": cases[0].extra["slope"], "sinkage_trim": sinkage_trim(cases[0])}
        save(od / "dtmb.json", res)
        print("dtmb cw", res["cw"]["C_W"], flush=True)
    if "cut" not in res and left() > 300:
        cases = pc.run_case(name, U, p, workers)
        x, z, ud = dtmb_cut()
        xf = np.linspace(x.min(), x.max(), 4 * (x.size - 1) + 1)
        X, y = -xf * L, np.full(xf.size, 0.172 * L)
        t0 = time.time()
        try:
            eta, info = cut_eval(cases, X, y, pc.KBAND_FULL * ph.DTMB_LAMBDA, L, workers, od=od, tag="dtmb_cut",
                                 nparts=4)
        except TimeoutError:
            print("stage budget; rerun dtmb to resume the cut", flush=True)
            return
        model_f = eta[0] / L
        model = np.interp(x, xf, model_f)
        lam_over_L = 2 * math.pi * 0.28**2
        met = cut_metrics_pooled([x], [model], [z], lam_over_L, [(xf, model_f)])
        wh = bc.cut_metrics(x, model, z, bc.W_H, lam_over_L, (xf, model_f))
        res["cut"] = {"W_w": met, "W_h": wh, "eval": info, "eval_s": time.time() - t0}
        np.savez(od / "dtmb_cut.npz", xf=xf, model=model_f)
        save(od / "dtmb.json", res)
        print("dtmb cut", met["R_A"], met["lag_over_lambda_T"], met["rho_star"], flush=True)
    if "P3" not in res and left() > 300:
        try:
            res["P3"] = p3_case(name, 0.28, p, workers, od)
            save(od / "dtmb.json", res)
        except TimeoutError:
            print("stage budget; rerun dtmb to resume P3", flush=True)
    if "cw" not in res or "cut" not in res or "P3" not in res:
        print("stage budget: dtmb incomplete; rerun to resume", flush=True)


# --------------------------------------------------------------------------------------------
# Wigley regression (H9)
# --------------------------------------------------------------------------------------------

def michell_kochin(s: float, U: float) -> pk.Kochin:
    """Michell's thin-ship source as point terms on the centerplane (w0_common panels, fine)."""
    h = wc.Hull("w", -50.0, 50.0, 6.25, 10.0 * s, "wigley")
    P = wc.panels(h, 512, 64)
    X, Z, M = P.flat(U)
    zero = np.zeros(X.size, complex)
    return pk.Kochin(U, {"michell": pk.TermSet(X, np.zeros(X.size), Z, M.astype(complex), zero, zero, zero)}, {})


def item_wigley(od, workers):
    pw = final_params(od, "wigley")
    res = load(od / "wigley.json", {"cases": {}})
    res["params"] = pw.as_dict()
    L = 100.0
    X, y = m3_points("wigley_s1")
    for s in (0.125, 0.25, 0.5, 1.0):
        for fn in (0.25, 0.30, 0.35, 0.40, 0.50):
            key = f"s{s:g}_Fn{fn:.2f}"
            if key in res["cases"] or left() < 200:
                continue
            name = f"wigley_s{s:g}"
            U = speed(name, fn)
            t0 = time.time()
            cases = pc.run_case(name, U, pw, workers)
            c = cases[0]
            th, w, H = pc.far(c)
            hM = wc.Hull("w", -50.0, 50.0, 6.25, 10.0 * s, "wigley")
            K0 = G / U**2
            HM = wc.kochin_continuous(hM, K0 / np.cos(th) ** 2, K0 / np.cos(th), U)
            R, RM = pk.resistance(U, th, w, H), pk.resistance(U, th, w, HM)
            rec = {"s": s, "Fn": fn, "R": R, "R_Michell": RM, "d_R": abs(R / RM - 1), "N": c.N,
                   "C_W": R / (0.5 * wc.RHO * U**2 * pg.wigley_exact(B=10.0 * s)["S"])}
            if s <= 0.25 or (s == 1.0 and fn == 0.30):
                # d_A on the A2 cuts at the band pi/2 (the M3 band; both sources alike)
                kb = KBAND_M3
                Kc = pk.build_kochin_box(c.sol, c.sb, kb, c.p.box * c.extra['L'], -pc.BOX_Z * c.body.T,
                                         workers=workers, fs_keep=1e-4)
                eP, _ = pk.evaluate_cuts(Kc, kb, X, y, L, workers)
                eM, _ = pk.evaluate_cuts(michell_kochin(s, U), kb, X, y, L, workers)
                rec["d_A"] = float(np.linalg.norm(eP[0] - eM[0]) / np.linalg.norm(eM[0]))
            rec["wall_s"] = time.time() - t0
            res["cases"][key] = rec
            save(od / "wigley.json", res)
            print("wigley", key, {k: rec[k] for k in ("d_R", "N") if k in rec}, rec.get("d_A"), flush=True)
    if "P3" not in res and left() > 300:
        try:
            res["P3"] = p3_case("wigley_s1", 0.30, pw, workers, od)
            save(od / "wigley.json", res)
        except TimeoutError:
            print("stage budget; rerun wigley to resume P3", flush=True)
    if len(res["cases"]) < 20 or "P3" not in res:
        print("stage budget: wigley incomplete; rerun to resume", flush=True)


# --------------------------------------------------------------------------------------------
# P2
# --------------------------------------------------------------------------------------------

def item_p2(od, workers):
    p = final_params(od, "kcs")
    # a small level (the check is an identity): the box inside the smaller domain
    # (d <= half the margin)
    p = pc.Params(**{**p.as_dict(), "n_lam": min(p.n_lam, 16), "up": 0.25, "down": 0.5, "lat": 0.25,
                     "box": min(p.box, 0.125)})
    U = speed("kcs", 0.26)
    out = {}
    hs = []
    for sym in (True, False):
        q = pc.Params(**{**p.as_dict(), "sym": sym})
        c = pc.run_case("kcs", U, q, workers, mirror=not sym)[0]
        th, w, H = pc.far(c)
        hs.append((H, pk.resistance(U, th, w, H), c.N))
    (Hh, Rh, Nh), (Hf, Rf, Nf) = hs
    out = {"params": p.as_dict(), "N_half": Nh, "N_full": Nf, "full": "the half domain's panels and their mirror image",
           "H_rel_L2": float(np.linalg.norm(Hh - Hf) / np.linalg.norm(Hf)), "C_W_rel": abs(Rh / Rf - 1)}
    out["pass"] = bool(out["H_rel_L2"] <= 1e-6 and out["C_W_rel"] <= 1e-6)
    save(od / "p2.json", out)
    print(out, flush=True)


# --------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    od = out_dir(a.run)
    for item in a.items:
        t0 = time.time()
        name, _, arg = item.partition(":")
        try:
            if name == "ingest":
                item_ingest(od, a.workers, arg or "bench")
            elif name == "p4":
                item_p4(od, a.workers)
            elif name == "p1":
                item_p1(od, a.workers)
            elif name == "p2":
                item_p2(od, a.workers)
            elif name == "protocol":
                item_protocol(od, a.workers, arg)
            elif name == "kcs":
                item_kcs(od, a.workers, arg or "main")
            elif name == "dtmb":
                item_dtmb(od, a.workers)
            elif name == "wigley":
                item_wigley(od, a.workers)
            elif name == "stern":
                item_stern(od, a.workers, arg or "kcs")
            else:
                import panel_report as pr
                pr.run_item(name, arg, od, a.workers)
        except Exception:
            traceback.print_exc()
            raise
        print(f"item {item} {time.time() - t0:.1f} s", flush=True)




# --------------------------------------------------------------------------------------------
# the stern residual (Head's boundary layer with transpiration)
# --------------------------------------------------------------------------------------------

STERN_RE = {"kcs": 1.4e7, "dtmb5415": 1.26e7}


def stern_trigger(od):
    """H1, H3 or H4 missed by potential flow, and the aft half the larger share of R_W."""
    k = load(od / "kcs.json", {})
    cw = k.get("cw", {})
    miss = []
    c = k.get("cuts", {}).get("pooled_W_w")
    if c and not (0.70 <= c["R_A"] <= 1.30):
        miss.append("H1")
    h3 = cw.get("G2000_0.260")
    if h3 and not (0.204e-3 <= h3["C_W"] <= 0.536e-3):
        miss.append("H3")
    bands = {0.227: (0.034e-3, 0.242e-3), 0.260: (0.213e-3, 0.658e-3), 0.282: (0.674e-3, 1.738e-3)}
    for fn, (lo, hi) in bands.items():
        r = cw.get(f"T2015_{fn:.3f}")
        if r and not (lo <= r["C_W"] <= hi):
            miss.append(f"H4@{fn}")
    split = (h3 or {}).get("split", {})
    aft_larger = split.get("R_aa", 0) > split.get("R_ff", 0)
    return {"missed": miss, "aft_share_larger": bool(aft_larger), "split": split,
            "triggered": bool(miss) and bool(aft_larger)}


def item_stern(od, workers, part):
    res = load(od / "stern.json", {})
    res["trigger"] = stern_trigger(od)
    save(od / "stern.json", res)
    if not res["trigger"]["triggered"]:
        print("stern residual not triggered", res["trigger"], flush=True)
        return
    name = {"kcs": "kcs", "dtmb": "dtmb5415"}[part]
    case = "kcs" if part == "kcs" else "dtmb5415"
    p = final_params(od, case)
    L = pc.scale_of(name)["L"]
    out = res.setdefault(part, {})
    fns = (0.26, 0.227, 0.282, 0.195) if part == "kcs" else (0.28,)
    S = {"kcs": None, "dtmb5415": 0.1486 * L**2}
    import panel_stern as pst
    for fn in fns:
        key = f"{fn:.3f}"
        f0 = 0.26 if part == "kcs" else 0.28
        all_cw = all(f"{g:.3f}" in out.get("cw", {}) for g in fns)
        # C_W at every Fn first, then the cuts at f0 (solved again for them)
        if (key in out.get("cw", {}) and not (fn == f0 and "cuts" not in out and all_cw)) or left() < 400:
            continue
        U = speed(name, fn)
        # the Delta_F that fitted the cap at this Fn in the potential-flow stage (the same level)
        kc = [r for r in load(od / "kcs.json", {}).get("cw", {}).values() if abs(r["Fn"] - fn) < 1e-9] if part == "kcs" else []
        pf = pc.Params(**{**p.as_dict(), "n_lam": kc[0].get("n_lam", p.n_lam)}) if kc else p
        cases, info = pc.run_case_stern(name, U, pf, STERN_RE[name], workers)
        th, w, H = pc.far(cases[0])
        if len(cases) > 1:
            H = pc.blend_H(cases, th)
        R = pk.resistance(U, th, w, H)
        Hb = pc.blend_H(info["base"], th)        # the potential-flow H of the same solve (one curve evaluation)
        R0 = pk.resistance(U, th, w, Hb)
        rec = {"R_W": R, "R_W_potential": R0, "ratio": R / R0, "records": info["records"], "n_lam": pf.n_lam}
        if fn == f0 and "march_convergence" not in out:
            # the marching step halved (delta* change <= 1 %)
            c0 = info["base"][-1]
            d1 = pst.hull_layer(c0, STERN_RE[name], L, pc.ingested(name).x_hi, step_frac=0.002)[1]
            d2 = pst.hull_layer(c0, STERN_RE[name], L, pc.ingested(name).x_hi, step_frac=0.001)[1]
            ch = abs(d2["dstar_max_over_L"] / d1["dstar_max_over_L"] - 1)
            out["march_convergence"] = {"step_over_L": [0.002, 0.001], "dstar_max_over_L": [d1["dstar_max_over_L"],
                                        d2["dstar_max_over_L"]], "change": ch, "vn_rms_over_U": [d1["vn_rms_over_U"],
                                        d2["vn_rms_over_U"]], "pass": ch <= 0.01}
        if part == "kcs":
            rec["C_W_KRISO"] = R / (0.5 * wc.RHO * U**2 * 0.1781 * L**2)
            rec["C_W_NMRI"] = R / (0.5 * wc.RHO * U**2 * 0.1803 * L**2)
        else:
            rec["C_W"] = R / (0.5 * wc.RHO * U**2 * S[name])
        out.setdefault("cw", {})[key] = rec
        save(od / "stern.json", res)
        print("stern", part, key, rec.get("C_W_KRISO", rec.get("C_W")), flush=True)
        if fn == f0 and "cuts" not in out and all_cw and left() > 600:
            try:
                if part == "kcs":
                    x, cuts = bc.read_cuts()
                    i0 = int(np.nonzero(x >= -0.85)[0][0]); i1 = int(np.nonzero(x <= 2.75)[0][-1])
                    xf = np.linspace(x[i0], x[i1], 4 * (i1 - i0) + 1)
                    X = np.concatenate([-xf * L for _ in bc.PRIMARY_CUTS])
                    y = np.concatenate([np.full(xf.size, yc * L) for yc in bc.PRIMARY_CUTS])
                    eta, _ = cut_eval(cases, X, y, pc.KBAND_FULL, L, workers, od=od, tag="stern_kcs", nparts=6)
                    n = xf.size
                    model = {yc: eta[0][k * n:(k + 1) * n] / L for k, yc in enumerate(bc.PRIMARY_CUTS)}
                    xs = [xf[::4]] * 3
                    met = cut_metrics_pooled(xs, [model[yc][::4] for yc in bc.PRIMARY_CUTS],
                                             [cuts[yc][i0:i1 + 1] for yc in bc.PRIMARY_CUTS], 2 * math.pi * 0.26**2,
                                             [(xf, model[yc]) for yc in bc.PRIMARY_CUTS])
                else:
                    x, z, ud = dtmb_cut()
                    xf = np.linspace(x.min(), x.max(), 4 * (x.size - 1) + 1)
                    eta, _ = cut_eval(cases, -xf * L, np.full(xf.size, 0.172 * L), pc.KBAND_FULL * ph.DTMB_LAMBDA, L,
                                      workers, od=od, tag="stern_dtmb", nparts=4)
                    mf = eta[0] / L
                    met = cut_metrics_pooled([x], [np.interp(x, xf, mf)], [z], 2 * math.pi * 0.28**2, [(xf, mf)])
                out["cuts"] = met
                save(od / "stern.json", res)
            except TimeoutError:
                print("stage budget; rerun to resume the stern cuts", flush=True)
                return
    if len(out.get("cw", {})) < len(fns) or "cuts" not in out:
        print("stage budget: stern incomplete; rerun to resume", flush=True)


if __name__ == "__main__":
    main()
