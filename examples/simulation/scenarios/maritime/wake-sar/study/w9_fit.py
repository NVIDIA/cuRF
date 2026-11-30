# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Candidate (a): the geometry-driven afterbody factor on thin-ship sources, fitted and evaluated
on held-out targets, ranked against the thin-ship baseline and applied to the review hulls.

The candidate scales the sources aft of X_mid: eta = eta_fore + gamma eta_aft and
R(gamma) = R_ff + gamma R_fa + gamma^2 R_aa, gamma(P) = exp(-c max(0, P - P0)). Every quantity is
linear (fields) or quadratic (R_W) in gamma, so the fit and the held-out evaluation reuse the thin-ship
baseline's stored fore and full fields and its R splits at X_mid (w9-study/baseline/r1) exactly; only
the Series 60 hull profiles at Fn 0.25 and 0.30 and the review-hull fields are computed.

    fit                 the fit (grid 101 x 201, bounded Nelder-Mead), for P and for P_alt
    profiles            Series 60 hull wave profiles at Fn 0.25 and 0.30 with the forebody field
    heldout             held-out targets and every reported item at the fitted gamma; the ranking
    review_p            X_mid, P, P_alt and gamma of the review hull (the feeder)
    review_field:H:U    thin-ship and candidate fields on y/L 0.1-0.4, x/L 1-5 behind
                        the stern (A8 source at the A1 halving level, k_max = pi/0.5), a_eff and u
    report              fit.json, heldout.json, review.json -> summary.md

The fit and the held-out evaluation use the benchmark hulls only (reference/benchmarks/). The
review items apply the fitted factor to the feeder at 7 and 9 m/s (review_field:fdr:7,
review_field:fdr:9). The review rows quoted from earlier runs were for three other hulls (366 m at
12 m/s, 147.2 m at 8 m/s, 81.2 m at 7 m/s) whose meshes are not distributed.

Outputs: examples/simulation/scenarios/maritime/wake-sar/data/output/w9-study/fit/RUN/.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import benchmark_common as bc
import benchmark_kelvin as bk
import numpy as np
import w0_common as wc
import w9_baseline as wb
import w9_hulls as wh
from scipy.optimize import minimize

G = wc.G
FIT_ROOT = wh.W9_ROOT / "fit"
BASE = wb.run_dir("r1")
P0_RANGE = (0.0, 0.5)
C_RANGE = (0.0, 200.0)
WIGLEY_ENVELOPE_MID = {0.25: 1.03e-3, 0.30: 1.62e-3, 0.35: 1.72e-3, 0.40: 2.615e-3}
REVIEW = {"fdr": 7.0}             # review_p's speed (Fn 0.24); review_field takes its own U
CUTS_REVIEW = (0.1, 0.2, 0.3, 0.4)


def gamma(P, P0, c):
    return math.exp(-c * max(0.0, P - P0))


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def R_parts(name, fn):
    d = load(BASE / "resistance.json")[name][wb.fkey(fn)]["D1_X_mid"]
    return d["R_ff_N"], d["R_fa_N"], d["R_aa_N"]


def rW_of(name, fn, g):
    ff, fa, aa = R_parts(name, fn)
    U = wb.speed(name, fn)
    return (ff + g * fa + g * g * aa) / wb.rw_norm(name, U)


def cw_of(name, fn, g, S):
    return rW_of(name, fn, g) / S


def kcs_cut_quadratic(name="kcs"):
    """|f + g a|^2 / |e|^2 pooled over the hull's primary cuts on W_w (window means removed), so that
    R_A(g)^2 = (ff + 2 g fa + g^2 aa) / ee exactly."""
    z = wb.load_cuts(BASE, name)
    L = wb.L_of(name)
    pts = wb.points(name)
    fn = wb.CUT_FN[name]
    for label, pfn, x, zz, yy in wb.profile_data(name):
        if abs(pfn - fn) < 1e-9:
            pts[label] = {"x": x, "measured_x": x, "measured": zz, "role": "profile"}
    if name == "series60":
        for zone, (x, yy, zz) in wb.nearfield_data().items():
            pts[f"near_{zone}"] = {"x": x, "measured_x": x, "measured": zz, "role": "near"}
    keys = list(pts)
    names = [str(v) for v in z["names"]]
    eta = {n: bk.unflatten(z["eta_split"][i].sum(0) / L, pts, keys) for i, n in enumerate(names)}
    F, A, E = [], [], []
    for k in keys:
        if pts[k].get("role") != "primary":
            continue
        fo, _ = wb.cut_split(pts[k], eta["fore"][k])
        fu, _ = wb.cut_split(pts[k], eta["full"][k])
        sel = bc.window_mask(pts[k]["measured_x"], pts[k]["W_w"])
        f, a, e = fo[sel], (fu - fo)[sel], pts[k]["measured"][sel]
        F.append(f - f.mean()); A.append(a - a.mean()); E.append(e - e.mean())
    f, a, e = (np.concatenate(v) for v in (F, A, E))
    return {"ff": float(f @ f), "fa": float(f @ a), "aa": float(a @ a), "ee": float(e @ e)}


# --------------------------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------------------------

def fit_targets():
    """The nine fit targets as functions of gamma (one per hull), with weights and verdict bounds."""
    q = kcs_cut_quadratic()
    meas = {(m["source"][:5], round(m["Fn"], 3)): m for m in bc.read_cw_measured()}
    T = []
    T.append({"hull": "kcs", "id": "KCS R_A pooled W_w Fn 0.26 (KRISO)", "kind": "cut", "w": 0.2,
              "value": lambda g: math.sqrt((q["ff"] + 2 * g * q["fa"] + g * g * q["aa"]) / q["ee"]),
              "bound": (0.70, 1.30), "bound_src": "panel study H1"})
    m = meas[("G2000", 0.26)]
    T.append({"hull": "kcs", "id": "KCS C_W KRISO Fn 0.26", "kind": "cw", "w": 0.2, "C_ref": m["CW"],
              "value": lambda g: cw_of("kcs", 0.26, g, 0.1781), "bound": (0.204e-3, 0.536e-3),
              "bound_src": "panel study H3"})
    for fn, b in ((0.227, (0.034e-3, 0.242e-3)), (0.282, (0.674e-3, 1.738e-3))):
        m = meas[("T2015", fn)]
        T.append({"hull": "kcs", "id": f"KCS C_W NMRI Fn {fn}", "kind": "cw", "w": 0.2, "C_ref": m["CW"] / 1.264,
                  "value": (lambda g, fn=fn: cw_of("kcs", fn, g, 0.1803)), "bound": b,
                  "bound_src": "panel study H4"})
    m = meas[("T2015", 0.195)]
    T.append({"hull": "kcs", "id": "KCS C_R bound NMRI Fn 0.195", "kind": "bound", "w": 0.2, "C_R": m["CR"],
              "value": lambda g: cw_of("kcs", 0.195, g, 0.1803), "bound": (-math.inf, m["CR"]),
              "bound_src": "panel study H5"})
    kang = wb.read_csv(bc.BENCH_DIR.parent / "wigley_cw_kang1982.csv")
    env = {}
    for r in kang:
        if r["kind"].startswith("env"):
            env.setdefault(round(float(r["Fn"]), 3), {})[r["kind"]] = 1e-3 * float(r["C_e3"])
    for fn, mid in WIGLEY_ENVELOPE_MID.items():
        e = env[round(fn, 3)]
        T.append({"hull": "wigley", "id": f"Wigley C_W Fn {fn:.2f}", "kind": "cw", "w": 0.25, "C_ref": mid,
                  "value": (lambda g, fn=fn: cw_of("wigley", fn, g, 0.1488)), "bound": (e["env_low"], e["env_high"]),
                  "bound_src": "Kang (1982) tank envelope"})
    return T, q


def err(t, g):
    v = t["value"](g)
    if t["kind"] == "cut":
        return math.log(v)
    if t["kind"] == "cw":
        return 0.5 * math.log(v / t["C_ref"])
    return max(0.0, 0.5 * math.log(v / t["C_R"]))


def objective(T, P):
    def J(P0, c):
        return sum(t["w"] * err(t, gamma(P[t["hull"]], P0, c)) ** 2 for t in T)
    return J


def fit_one(T, P, label):
    J = objective(T, P)
    p0s = np.linspace(*P0_RANGE, 101)
    cs = np.linspace(*C_RANGE, 201)
    grid = np.array([[J(p0, c) for c in cs] for p0 in p0s])
    i, j = np.unravel_index(int(np.argmin(grid)), grid.shape)
    start = np.array([p0s[i], cs[j]])
    res = minimize(lambda v: J(v[0], v[1]), start, method="Nelder-Mead",
                   bounds=[P0_RANGE, C_RANGE], options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000})
    P0, c = (float(v) for v in res.x)
    # curvature: Hessian in parameters scaled by their ranges, central differences
    s = np.array([P0_RANGE[1] - P0_RANGE[0], C_RANGE[1] - C_RANGE[0]])
    h = 1e-3
    x0 = np.array([P0, c]) / s

    def Js(u):
        v = np.clip(u * s, [P0_RANGE[0], C_RANGE[0]], [P0_RANGE[1], C_RANGE[1]])
        return J(v[0], v[1])

    H = np.zeros((2, 2))
    for a in range(2):
        for b in range(2):
            ea, eb = np.eye(2)[a] * h, np.eye(2)[b] * h
            H[a, b] = (Js(x0 + ea + eb) - Js(x0 + ea - eb) - Js(x0 - ea + eb) + Js(x0 - ea - eb)) / (4 * h * h)
    w, V = np.linalg.eigh(H)
    # the near-optimal set on the grid (J within 1 % of the minimum, or 1e-6 absolute)
    tol = max(0.01 * res.fun, 1e-6)
    near = np.argwhere(grid <= res.fun + tol)
    gam = {h_: gamma(P[h_], P0, c) for h_ in P}
    out = {"predictor": label, "P": P, "grid_best": {"P0": float(start[0]), "c": float(start[1]), "J": float(grid[i, j])},
           "P0": P0, "c": c, "J": float(res.fun), "nm_message": str(res.message), "nm_nit": int(res.nit),
           "gamma": gam,
           "hessian_scaled": H.tolist(), "hessian_eigenvalues": w.tolist(), "hessian_eigenvectors": V.T.tolist(),
           "near_optimal_grid_points": int(len(near)),
           "near_optimal_P0_range": [float(p0s[near[:, 0]].min()), float(p0s[near[:, 0]].max())],
           "near_optimal_c_range": [float(cs[near[:, 1]].min()), float(cs[near[:, 1]].max())],
           "targets": []}
    for t in T:
        g = gam[t["hull"]]
        v = t["value"](g)
        lo, hi = t["bound"]
        out["targets"].append({"id": t["id"], "weight": t["w"], "gamma": g, "value": v, "value_thin_ship": t["value"](1.0),
                               "e": err(t, g), "bound": [lo, hi], "bound_src": t["bound_src"],
                               "met": bool(lo <= v <= hi)})
    return out


def item_fit(od, workers):
    T, q = fit_targets()
    out = {"kcs_cut_quadratic": q}
    for label, key in (("P", "P"), ("P_alt", "P_alt_C_PA")):
        P = {h: load(BASE / f"mesh_{h}.json")[key] for h in ("kcs", "wigley")}
        out[label] = fit_one(T, P, label)
        r = out[label]
        print(label, f"P0 {r['P0']:.5f} c {r['c']:.4f} J {r['J']:.5g}", "gamma", r["gamma"], "eig", r["hessian_eigenvalues"],
              "near-opt P0", r["near_optimal_P0_range"], "c", r["near_optimal_c_range"], flush=True)
        for t in r["targets"]:
            print("  ", t["id"], f"value {t['value']:.4g} (thin {t['value_thin_ship']:.4g}) e {t['e']:+.4f}",
                  "met" if t["met"] else "missed", flush=True)
    wc.write_json(od / "fit.json", out)


# --------------------------------------------------------------------------------------------
# held-out evaluation
# --------------------------------------------------------------------------------------------

def gammas(od, label="P"):
    f = load(od / "fit.json")[label]
    key = "P" if label == "P" else "P_alt_C_PA"
    out = {}
    for h in wh.HULLS9:
        P = load(BASE / f"mesh_{h}.json")[key]
        out[h] = {"P": P, "gamma": gamma(P, f["P0"], f["c"])}
    return out, f


def item_profiles(od, workers):
    """Series 60 hull profiles at Fn 0.25 and 0.30: full and forebody fields (the baseline stored the full only)."""
    od_b = BASE
    h = wb.hull_of(od, "series60")
    L = wb.L_of("series60")
    x_mid = load(od_b / "mesh_series60.json")["X_mid_m"]
    out = {}
    for label, pfn, x, z, _ in wb.profile_data("series60"):
        if abs(pfn - 0.316) < 1e-9:
            continue
        U = wb.speed("series60", pfn)
        lvl, _, _ = wb.chosen(od_b, "series60", pfn)
        src = wb.source(h, "series60", *lvl, U)
        yy = h.half_breadth(-x * L, np.full_like(x, -1e-6))
        eta, _ = bc.evaluate_cuts([src, bc.subset(src, lambda X, Z: X >= x_mid)], U, wb.KMAX_CUT, -x * L, yy, h.L,
                                  workers, split=False)
        out[label] = {"Fn": pfn, "level": list(lvl), "x": x.tolist(), "measured": z.tolist(),
                      "full": (eta[0, 0] / L).tolist(), "fore": (eta[1, 0] / L).tolist()}
        print(label, "done", flush=True)
    wc.write_json(od / "profiles_series60.json", out)


def item_heldout(od, workers):
    gam, f = gammas(od)
    rep = {"gammas": gam, "fit": {k: f[k] for k in ("P0", "c", "J")}, "cases": {}, "verdicts": {}}
    prot = load(BASE / "protocol.json")
    for name in ("dtmb5415", "series60", "jbc", "kcs"):
        g = gam[name]["gamma"]
        c = wb.cut_report(BASE, name, gamma=g)
        p = prot[f"{name}|{wb.fkey(wb.CUT_FN[name])}"]
        c["capped"], c["capped_axes"] = wb.capped_of(p)
        c["last_change"] = wb.last_change(p)
        rep["cases"][name] = c
    for tid, name in (("HS1", "series60"), ("HD1", "dtmb5415"), ("HJ1", "jbc")):
        c = rep["cases"][name]
        ra = c["pooled"]["W_w"]["R_A"]
        margin = ra * c["last_change"].get("A2", 0.0) if c["capped"] else 0.0
        rep["verdicts"][tid] = wb.verdict(ra, *wb.BOUNDS[tid], margin)
    # resistance at gamma
    res = load(BASE / "resistance.json")
    cw = {}
    g60 = gam["series60"]["gamma"]
    rows = []
    for e in wb.s60_dtnsrdc():
        d = res["series60"][wb.fkey(e["Fn_Lpp"])]
        r = {"Fn_WL": e["Fn_WL"], "Fn_Lpp": e["Fn_Lpp"], "CW_model": cw_of("series60", e["Fn_Lpp"], g60, 0.1705),
             "CW_thin": d["rW"] / 0.1705, "fixed_CW": e.get("fixed_CW_wave_pattern_e3"), "free_CW": e.get("free_CW_wave_pattern_e3"),
             "fixed_CR": e.get("fixed_CR_e3"), "capped": d["capped"], "last_change_A1": d["last_change"].get("A1")}
        if r["fixed_CW"]:
            r["rho_W"] = r["CW_model"] / r["fixed_CW"]
            r["sqrt_rho_W"] = math.sqrt(r["rho_W"])
            r["HS2_bound"] = [0.56 * r["fixed_CW"], 1.56 * r["fixed_CW"]]
        rows.append(r)
    hs2 = []
    for r in rows:
        if any(abs(r["Fn_WL"] - x) < 1e-9 for x in wb.HS2_FN_WL):
            margin = r["CW_model"] * (r["last_change_A1"] or 0.0) if r["capped"] else 0.0
            v = wb.verdict(r["CW_model"], *r["HS2_bound"], margin)
            v["Fn_WL"] = r["Fn_WL"]
            hs2.append(v)
    rep["verdicts"]["HS2"] = {"points": hs2, "met": all(v["met"] for v in hs2), "decisive": any(v["decisive"] for v in hs2)}
    cw["series60_dtnsrdc"] = rows
    cw["series60_iihr"] = [{"Fn": e["Fn"], "CW_model": cw_of("series60", e["Fn"], g60, 0.1705), "CR": e["CR"],
                            "ratio": cw_of("series60", e["Fn"], g60, 0.1705) / e["CR"],
                            "capped": res["series60"][wb.fkey(e["Fn"])]["capped"]} for e in wb.s60_iihr_resistance()]
    g = gam["dtmb5415"]["gamma"]
    v = cw_of("dtmb5415", 0.28, g, 0.1486)
    cw["dtmb5415"] = {"CW_model": v, "central": 0.918e-3, "sqrt_rho_W": math.sqrt(v / 0.918e-3),
                      "band_rule": [0.70 * 0.777e-3, 1.30 * 1.059e-3], "band_rule_met": 0.70 * 0.777e-3 <= v <= 1.30 * 1.059e-3,
                      "CR": 1.350e-3}
    g = gam["jbc"]["gamma"]
    v = cw_of("jbc", 0.142, g, 0.2494)
    cw["jbc"] = {"CW_model": v, "CR": 1.1303e-3, "ratio_to_CR": v / 1.1303e-3}
    g = gam["kvlcc2"]["gamma"]
    cw["kvlcc2"] = {"rW": rW_of("kvlcc2", 0.142, g), "CW_SIMMAN_S": rW_of("kvlcc2", 0.142, g) / (27194.0 / 320.0**2),
                    "note": "not reportable as a hull property"}
    gk = gam["kcs"]["gamma"]
    cw["kcs"] = [{"source": m["source"], "Fn": m["Fn"], "CW_model": cw_of("kcs", m["Fn"], gk, m["S_over_L2"]),
                  "CW_meas": m["CW"], "band": m["CW_band"], "CR": m["CR"]} for m in bc.read_cw_measured()]
    gw = gam["wigley"]["gamma"]
    cw["wigley"] = [{"Fn": fn, "CW_model": cw_of("wigley", fn, gw, 0.1488)} for fn in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)]
    rep["resistance"] = cw
    prof = load(od / "profiles_series60.json", {})
    rep["series60_profiles_other_fn"] = {}
    for k, d in prof.items():
        x, ee = np.array(d["x"]), np.array(d["measured"])
        em = np.array(d["fore"]) + g60 * (np.array(d["full"]) - np.array(d["fore"]))
        rep["series60_profiles_other_fn"][k] = {kk: v for kk, v in wb.profile_metrics(x, em, ee).items()
                                                if kk in ("R_A", "E_rms", "bow_crest_ratio")}
    rep["held_out_met"] = sum(1 for v in rep["verdicts"].values() if v.get("met"))
    # ranking: the baseline row and (a)
    base = load(BASE / "report.json")
    held_cut = ("series60", "dtmb5415", "jbc")
    rep["ranking"] = [
        {"candidate": "thin-ship baseline (reference)", "held_out_met": base["held_out_met"], "constants": 0,
         "cost": "thin-ship", "mean_abs_ln_RA": float(np.mean([abs(math.log(base["cases"][h]["pooled"]["W_w"]["R_A"])) for h in held_cut]))},
        {"candidate": "(a) afterbody factor on thin-ship", "held_out_met": rep["held_out_met"], "constants": 2,
         "cost": "thin-ship plus one scaled afterbody field (within 2x of thin-ship)",
         "mean_abs_ln_RA": float(np.mean([abs(math.log(rep["cases"][h]["pooled"]["W_w"]["R_A"])) for h in held_cut]))}]
    rep["stop_rule"] = ("continue to the calibration" if rep["held_out_met"] == 4 else "stop for review")
    # the P_alt diagnostic: held-out R_A at its gamma
    galt, falt = gammas(od, "P_alt")
    rep["flat_direction"] = flat_direction(od)
    rep["P_alt_diagnostic"] = {"fit": {k: falt[k] for k in ("P0", "c", "J")}, "gammas": galt,
                               "R_A": {h: wb.cut_report(BASE, h, gamma=galt[h]["gamma"])["pooled"]["W_w"]["R_A"] for h in held_cut}}
    wc.write_json(od / "heldout.json", rep)
    print(json.dumps({"gammas": gam, "verdicts": rep["verdicts"], "ranking": rep["ranking"],
                      "P_alt": rep["P_alt_diagnostic"]}, indent=1, default=str), flush=True)


def flat_direction(od):
    """Diagnostic only (no choice depends on it): the held-out measures over the grid points whose J is
    within 1 % of the fitted minimum, i.e. along the objective's flat direction."""
    T, _ = fit_targets()
    P = {h: load(BASE / f"mesh_{h}.json")["P"] for h in wh.HULLS9}
    Jf = objective(T, P)
    Jmin = load(od / "fit.json")["P"]["J"]
    q = {h: kcs_cut_quadratic(h) for h in ("series60", "dtmb5415", "jbc")}
    ra = lambda h, g: math.sqrt((q[h]["ff"] + 2 * g * q[h]["fa"] + g * g * q[h]["aa"]) / q[h]["ee"])   # noqa: E731
    hs2 = [(e["Fn_Lpp"], 0.56 * e["fixed_CW_wave_pattern_e3"], 1.56 * e["fixed_CW_wave_pattern_e3"])
           for e in wb.s60_dtnsrdc() if any(abs(e["Fn_WL"] - x) < 1e-9 for x in wb.HS2_FN_WL)]
    rows = []
    for p0 in np.linspace(*P0_RANGE, 101):
        for c in np.linspace(*C_RANGE, 201):
            if Jf(p0, c) > Jmin * 1.01:
                continue
            g = {h: gamma(P[h], p0, c) for h in P}
            r = {"P0": p0, "c": c, "gamma": g, "R_A": {h: ra(h, g[h]) for h in q}}
            r["HS1"] = 0.69 <= r["R_A"]["series60"] <= 1.31
            r["HD1"] = 0.68 <= r["R_A"]["dtmb5415"] <= 1.32
            r["HJ1"] = 0.65 <= r["R_A"]["jbc"] <= 1.35
            r["HS2"] = all(lo <= cw_of("series60", f, g["series60"], 0.1705) <= hi for f, lo, hi in hs2)
            r["met"] = sum(r[k] for k in ("HS1", "HS2", "HD1", "HJ1"))
            rows.append(r)
    out = {"points": len(rows), "J_within": 0.01}
    for h in ("series60", "dtmb5415", "jbc"):
        out[h] = {"gamma_range": [min(r["gamma"][h] for r in rows), max(r["gamma"][h] for r in rows)],
                  "R_A_range": [min(r["R_A"][h] for r in rows), max(r["R_A"][h] for r in rows)]}
    out["met_count_range"] = [min(r["met"] for r in rows), max(r["met"] for r in rows)]
    out["share_meeting"] = {k: float(np.mean([r[k] for r in rows])) for k in ("HS1", "HS2", "HD1", "HJ1")}
    return out


# --------------------------------------------------------------------------------------------
# review hulls
# --------------------------------------------------------------------------------------------

def item_review_p(od, workers):
    f = load(od / "fit.json")
    out = {}
    for name in REVIEW:
        h = wc.review_hull(name)
        x_mid = wh.x_mid_of(h)
        P = wh.afterbody_slope(h, x_mid)
        L_wl = wc.waterline_length(h)
        xs = np.linspace(h.x_min, h.x_max, 401)
        A_M = max(wh.ka8.section_area(h, x)[0] for x in xs)
        out[name] = {"X_mid_m": x_mid, "L_wl_m": L_wl, "P": P, "A_M_m2": A_M,
                     "gamma": gamma(P, f["P"]["P0"], f["P"]["c"]), "U": REVIEW[name],
                     "Fn_wl": REVIEW[name] / math.sqrt(G * L_wl), "rms_dYdx_full": wh.afterbody_slope(h, math.inf)}
        print(name, out[name], flush=True)
    wc.write_json(od / "review_p.json", out)


def item_review_field(od, workers, name, U):
    U = float(U)
    rp = load(od / "review_p.json")[name]
    h = wc.review_hull(name)
    L = rp["L_wl_m"]
    x_mid = rp["X_mid_m"]
    g = rp["gamma"]
    t0 = time.time()
    R = {}

    def src(lvl):
        return wc.panels_a8(h, *lvl, U)

    def Rof(lvl):
        if lvl not in R:
            R[lvl] = wc.resistance_theta(wc.far_field(src(lvl), U, math.inf, n_panels=800))
        return R[lvl]

    prot = bk.halving(lambda a, b: {"A1": abs(Rof(a) - Rof(b)) / abs(Rof(b))})
    lvl = tuple(prot["chosen"])
    capped, axes = wb.capped_of(prot)
    s = src(lvl)
    fore = bc.subset(s, lambda X, Z: X >= x_mid)
    xb = wc.slice_breaks(h, -1e-4 * h.T)
    x_stern = float(xb.min())
    lt = 2 * math.pi * U * U / G
    xs = np.arange(1.0 * L, 5.0 * L + 1e-9, lt / 16.0)
    X = np.concatenate([x_stern - xs for _ in CUTS_REVIEW])
    y = np.concatenate([np.full(xs.size, yc * L) for yc in CUTS_REVIEW])
    eta, info = bc.evaluate_cuts([s, fore], U, wb.KMAX_CUT, X, y, h.L, workers, split=False)
    thin = eta[0, 0]
    cand = eta[1, 0] + g * (eta[0, 0] - eta[1, 0])
    a_eff = float(np.sqrt(np.sum(cand**2) / np.sum(thin**2)))
    u = float(np.linalg.norm(cand - a_eff * thin) / np.linalg.norm(cand))
    k0 = G / U**2
    ffs = wc.far_field(s, U, math.inf, n_panels=800)
    R_thin = wc.resistance_theta(ffs)
    out = load(od / "review_field.json", {})
    out[f"{name}|{U:g}"] = {"level": list(lvl), "capped": capped, "capped_axes": axes, "gamma": g, "a_eff": a_eff, "u": u,
                            "u_le_0p10": u <= 0.10, "points": int(X.size), "x_stern_m": x_stern, "L_wl_m": L,
                            "k_max": wb.KMAX_CUT, "lambda_T_m": lt, "k0": k0, "R_thin_N": R_thin,
                            "per_cut_a": [float(np.sqrt(np.sum(cand[i*xs.size:(i+1)*xs.size]**2) /
                                                        np.sum(thin[i*xs.size:(i+1)*xs.size]**2))) for i in range(len(CUTS_REVIEW))],
                            "seconds": time.time() - t0, **info}
    np.savez(od / f"review_field_{name}_{U:g}.npz", X=X, y=y, thin=thin, fore=eta[1, 0], gamma=g)
    wc.write_json(od / "review_field.json", out)
    print(name, U, json.dumps(out[f"{name}|{U:g}"]), flush=True)

SENS = wc.STUDY_DIR.parent / "data" / "output" / "kelvin-sensitivity" / "summary.json"
SENS_CASES = {"fdr|9": ("fdr9-u3-xvv30", "fdr9-u7-xvv30"), "fdr|7": ("fdr7-u3-xvv30", "fdr7-u7-xvv30")}


def interp_log_a(a, pts):
    """Piecewise linear in log2 a through [(a_i, v_i)] (a_i > 0), extrapolated linearly at the ends."""
    xs = np.log2([p[0] for p in pts])
    vs = np.array([p[1] for p in pts])
    o = np.argsort(xs)
    xs, vs = xs[o], vs[o]
    x = math.log2(a)
    if x <= xs[0]:
        return float(vs[0] + (x - xs[0]) * (vs[1] - vs[0]) / (xs[1] - xs[0])), True
    if x >= xs[-1]:
        return float(vs[-1] + (x - xs[-1]) * (vs[-1] - vs[-2]) / (xs[-1] - xs[-2])), True
    return float(np.interp(x, xs, vs)), False


def item_report(od, workers):
    """For u > 0.10: the image measures interpolated in log a from the kelvin-sensitivity
    tables at a = a_eff, marked as an estimate."""
    rf = load(od / "review_field.json", {})
    sens = load(SENS)["cases"]
    out = {}
    for hull, cases in SENS_CASES.items():
        f = [v for k, v in rf.items() if k == hull]      # review_field keys are "name|U"
        if not f:
            continue
        f = f[0]
        a = f["a_eff"]
        for case in cases:
            s = sens[case]
            arm = [(x, s["arm_contrast"][f"a{x:g}"]["both"]["C_db"]) for x in (0.25, 0.5, 1.0)]
            loc = [(x, s["spectral"]["all"][f"a{x:g}"]["total_to_background_db"]) for x in (0.25, 0.5, 1.0)]
            vis = [(1.0, 0.0), (0.5, s["visibility"]["a1-a0.5"]["V"]), (0.25, s["visibility"]["a1-a0.25"]["V"])]
            C, ex1 = interp_log_a(a, arm)
            Lc, ex2 = interp_log_a(a, loc)
            V, ex3 = interp_log_a(a, vis)
            out[case] = {"a_eff": a, "u": f["u"], "estimate": True, "extrapolated": bool(ex1 or ex2 or ex3),
                         "arm_contrast_db": {"a1": arm[2][1], "a_eff": C, "change": C - arm[2][1],
                                             "null_db": s["arm_contrast"]["twin_s2"]["both"]["C_db"]},
                         "locus_power_db": {"a1": loc[2][1], "a_eff": Lc, "change": Lc - loc[2][1],
                                            "single_image_noise_db": s["spectral"]["all"].get("noise_single_db")},
                         "visibility_V_1_vs_a_eff": V}
            print(case, json.dumps(out[case]), flush=True)
    wc.write_json(od / "sar_estimate.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 worker processes")
    od = FIT_ROOT / a.run
    od.mkdir(parents=True, exist_ok=True)
    for it in a.items:
        t0 = time.time()
        stage, *args = it.split(":")
        globals()[f"item_{stage}"](od, a.workers, *args)
        print(f"== {it} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
