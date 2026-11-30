# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel-method report items: KVLCC2, the speed-level spacing, the review hull (the feeder)
against thin-ship, the production rule, the prepare cost and the summary."""

from __future__ import annotations

import json
import math
import time

import benchmark_common as bc
import numpy as np
import panel_case as pc
import panel_dawson as pd
import panel_geometry as pg
import panel_hulls as ph
import panel_kochin as pk
import panel_study as ps
import w0_common as wc

G = wc.G


def run_item(name, arg, od, workers):
    {"kvlcc2": item_kvlcc2, "levels": item_levels, "review": item_review, "rule": item_rule,
     "cost": item_cost, "report": item_report}[name](od, workers)


def scaled_params(p: pc.Params, **over) -> pc.Params:
    return pc.Params(**{**p.as_dict(), **over})


def fitting(name, U, p, cap=ps.CAP):
    """The protocol's parameters, with Delta_F coarsened (n_lam halved) until the solve fits the cap."""
    q = p
    while True:
        try:
            return pc.run_case(name, U, q, 8, cap=cap), q
        except pc.CapExceeded:
            if q.n_lam <= 4:
                raise
            q = scaled_params(q, n_lam=q.n_lam // 2)


# --------------------------------------------------------------------------------------------
# KVLCC2 (report only)
# --------------------------------------------------------------------------------------------

def item_kvlcc2(od, workers):
    # report only: the KCS domain (1.0/1.0/0.5 L) leaves lambda/8 under the cap at Fn 0.142 (lambda_T 0.127 L), so
    # the protocol's starting domain is used and Delta_F is the finest that fits (stated with the
    # result)
    p = scaled_params(ps.final_params(od, "kcs"), up=0.25, down=0.5, lat=0.25, box=0.125)
    res = ps.load(od / "kvlcc2.json", {"cases": {}})
    L = 320.0
    S = 27194.0
    thin = json.loads((bc.OUTPUT_ROOT / "r1" / "resistance.json").read_text()) if (bc.OUTPUT_ROOT / "r1" / "resistance.json").exists() else {}
    # the extra Froude numbers are first in the fixed drop order (dropped)
    for fn in (0.142,):
        key = f"{fn:.3f}"
        if key in res["cases"] or ps.left() < 300:
            continue
        U = ps.speed("kvlcc2", fn)
        t0 = time.time()
        try:
            cases, q = fitting("kvlcc2", U, p)
        except pc.CapExceeded as e:
            res["cases"][key] = {"capped": True, "N": e.n}
            ps.save(od / "kvlcc2.json", res)
            continue
        th, w, _ = pc.far(cases[0])
        Hb = pc.blend_H(cases, th)
        rec = {"Fn": fn, "params": q.as_dict(), "N": max(c.N for c in cases), "modes": [c.sb.mode for c in cases]}
        rec["C_W"] = pk.resistance(U, th, w, Hb) / (0.5 * wc.RHO * U**2 * S)
        for c in cases:
            rec[f"C_W_{c.sb.mode}"] = pk.resistance(U, th, w, c.K.curve(th)) / (0.5 * wc.RHO * U**2 * S)
        tr = cases[0].sb.transom
        rec["transom"] = None if tr is None else {k: tr[k] for k in ("B_T", "T_T", "A_T_over_A_M", "Fn_T") if k in tr}
        if len(cases) == 2:
            rec["w"] = (cases[1].sb.transom["Fn_T"] - 1.0) / 1.5
        # fore/aft split on the blended H
        Hf = sum(((1 - rec.get("w", 0.0)) if c.sb.mode == "wet" else (rec.get("w", 1.0) if c.sb.mode == "dry" else 1.0))
                 * ps._subset_curve(c.K, th, lambda x: x >= 0.0) for c in cases)
        Ha = Hb - Hf
        k0 = G / U**2
        cf = math.pi * wc.RHO * U**2 / 2 * (4 * k0 / U) ** 2 * w / np.cos(th) ** 3
        R = float(np.sum(cf * np.abs(Hb) ** 2))
        rec["split"] = {"R_ff": float(np.sum(cf * np.abs(Hf) ** 2)) / R, "R_aa": float(np.sum(cf * np.abs(Ha) ** 2)) / R,
                        "R_fa": float(np.sum(cf * 2 * np.real(Hf * np.conj(Ha)))) / R}
        if fn == 0.142 and ps.left() > 400:
            xs = np.linspace(0.5, 2.5, 67)
            X = np.concatenate([-xs * L for _ in bc.PRIMARY_CUTS])
            y = np.concatenate([np.full(xs.size, yc * L) for yc in bc.PRIMARY_CUTS])
            eta, info = ps.cut_eval(cases, X, y, pc.KBAND_FULL, L, workers)
            n = xs.size
            rec["cuts_rms_eta_over_L_W_w"] = {f"y={yc:.4f}": float(np.std(eta[0][k * n:(k + 1) * n] / L))
                                              for k, yc in enumerate(bc.PRIMARY_CUTS)}
        rec["thin_ship_W5"] = thin.get("kvlcc2", {}).get(key) if isinstance(thin.get("kvlcc2"), dict) else None
        rec["wall_s"] = time.time() - t0
        res["cases"][key] = rec
        ps.save(od / "kvlcc2.json", res)
        print("kvlcc2", key, rec["C_W"], flush=True)


# --------------------------------------------------------------------------------------------
# speed levels on the KCS
# --------------------------------------------------------------------------------------------

def item_levels(od, workers):
    """Levels U_n spaced dFn over the KCS's measured range; at every mid-level, H interpolated
    (H/U linear in U) against a direct solve, on the mid-level's curve (M2). dFn halves from 0.04 until
    the worst M2 is <= 1 %. Solves are kept in memory within the stage (a rerun recomputes a step)."""
    p = ps.final_params(od, "kcs")
    # the level study at Delta_F = lambda_T/16 and the starting domain (H's speed dependence is
    # a property of the hull; the run budget does not allow the converged free surface at 12 speeds)
    p = scaled_params(p, n_lam=min(16, p.n_lam), up=0.25, down=0.5, lat=0.25)
    res = ps.load(od / "levels.json", {"steps": []})
    res["params"] = p.as_dict()
    lo, hi = 0.195, 0.282

    def kochin(fn):
        key = round(fn, 6)
        if key not in _KC:
            if ps.left() < 200:
                raise TimeoutError
            t0 = time.time()
            _KC[key] = pc.run_case("kcs", ps.speed("kcs", fn), p, workers)[0].K
            print("levels solve", fn, round(time.time() - t0, 1), flush=True)
        return _KC[key]

    try:
        for dfn in (0.04, 0.02, 0.01):
            if any(s["dFn"] == dfn for s in res["steps"]):
                if [s for s in res["steps"] if s["dFn"] == dfn][0]["pass"]:
                    break
                continue
            n = int(math.ceil((hi - lo) / dfn - 1e-9))
            lev = lo + dfn * np.arange(n + 1)
            per = []
            for a_, b_ in zip(lev[:-1], lev[1:]):
                mid = 0.5 * (a_ + b_)
                Um, Ua, Ub = (ps.speed("kcs", f) for f in (mid, a_, b_))
                th, w, Hm = pk.far_field(kochin(mid), pc.KBAND_FULL)
                K = (G / Um**2) / np.cos(th) ** 2
                q, pp = K * np.cos(th), K * np.sin(th)
                Ha = kochin(a_).points_parallel(K, q, pp)
                Hb_ = kochin(b_).points_parallel(K, q, pp)
                t = (Um - Ua) / (Ub - Ua)
                Hi = Um * ((1 - t) * Ha / Ua + t * Hb_ / Ub)
                per.append({"lo": float(a_), "hi": float(b_), "mid": float(mid), "M2": pk.m2_change(th, w, Hi, Hm)})
            worst = max(x["M2"] for x in per)
            res["steps"].append({"dFn": dfn, "levels": lev.tolist(), "mid_checks": per, "worst_M2": worst,
                                 "pass": worst <= 0.01})
            ps.save(od / "levels.json", res)
            print("levels", dfn, worst, flush=True)
            if worst <= 0.01:
                break
    except TimeoutError:
        print("stage budget; rerun to resume", flush=True)


_KC: dict = {}


# --------------------------------------------------------------------------------------------
# review hulls against thin-ship (item 7)
# --------------------------------------------------------------------------------------------

def w2_rule_counts(L, T, U, k):
    """The thin-ship panel counts by the shipped rule (w0_common.SHIPPED_PANEL_RULE, with the
    model's one-octave N_z margin). The rule was fitted on cases that included three earlier
    review hulls whose meshes are not distributed; it is kept as the record."""
    k0 = G / U**2
    nx = math.ceil(0.735051599039903 + 1.3577548563786623 * math.log2(L * k0) - 0.3509416274192164 * math.log2(T * k0)
                   + 0.2612430736216086 * math.log2(k / k0))
    nz = math.ceil(-1.222022741519888 + 0.9396229904998274 * math.log2(L * k0) - 0.0480913034225536 * math.log2(T * k0)
                   + 0.8934860016700276 * math.log2(k / k0))
    return min(2**nx, 1024), min(2**nz, 256)


def item_review(od, workers):
    p = ps.final_params(od, "kcs", floor=False)
    res = ps.load(od / "review.json", {"cases": {}})
    for name in wc.REVIEW_SPEEDS:
        for U in wc.REVIEW_SPEEDS[name]:
            key = f"{name}_{U:g}"
            if key in res["cases"] or ps.left() < 400:
                continue
            t0 = time.time()
            lad = (ps.load(od / "ingest.json", {}).get(name) or {}).get("ladder", {})
            ok = sorted((int(k.split("x")[0]), int(k.split("x")[1])) for k, v in lad.items() if v["I1"]["pass"])
            nst, nr = ok[0] if ok else (64, 16)
            q = scaled_params(p, sym=False, n_st=nst, n_r=nr)
            try:
                cases, q = fitting(name, U, q)
            except pc.CapExceeded as e:
                res["cases"][key] = {"capped": True, "N": e.n}
                ps.save(od / "review.json", res)
                continue
            th, w, _ = pc.far(cases[0])
            Hp = pc.blend_H(cases, th)
            Rp = pk.resistance(U, th, w, Hp)
            # thin-ship (with the transom virtual body; mesh-rule counts at the band)
            h = wc.review_hull(name)
            nx, nz = w2_rule_counts(wc.waterline_length(h), h.T, U, pc.KBAND_FULL)
            src = wc.panels_a8(h, nx, nz, U)
            K0 = G / U**2
            Ht = wc.kochin_panels(src, K0 / np.cos(th) ** 2, K0 / np.cos(th), U)
            Rt = pk.resistance(U, th, w, Ht)
            rec = {"U": U, "Fn_wl": U / math.sqrt(G * wc.waterline_length(h)), "params": q.as_dict(),
                   "N": max(c.N for c in cases), "modes": [c.sb.mode for c in cases], "R_panel": Rp, "R_thin": Rt,
                   "R_ratio": Rp / Rt, "H_change_M2": pk.m2_change(th, w, Hp, Ht), "thin_counts": [nx, nz],
                   "transom": None if cases[0].sb.transom is None else
                   {k: cases[0].sb.transom.get(k) for k in ("B_T", "T_T", "A_T_over_A_M", "Fn_T", "rule_applies")},
                   "times": cases[0].times, "wall_s": time.time() - t0}
            res["cases"][key] = rec
            ps.save(od / "review.json", res)
            print("review", key, rec["R_ratio"], rec["N"], flush=True)


# --------------------------------------------------------------------------------------------
# production rule and cost
# --------------------------------------------------------------------------------------------

def item_rule(od, workers):
    rows = []
    for case, (name, fn) in ps.PROTOCOL_CASES.items():
        st = ps.load(od / f"protocol_{case}.json")
        if not st or not st.get("final"):
            continue
        f = st["final"]
        ing = pc.ingested(name)
        L, B, T = ing.mesh["L_wl"], ing.mesh["B_wl"], ing.mesh["T"]
        U = ps.speed(name, fn)
        k0 = G / U**2
        rows.append({"case": case, "Fn": U / math.sqrt(G * L), "L_over_B": L / B, "B_over_T": B / T, "T_k0": T * k0,
                     **{k: f[k] for k in ("n_st", "n_r", "n_lam", "up", "down", "lat", "scheme")}})
    rule = {"form": "log2 n = c0 + a log2(Fn) + b log2(L/B) + c log2(B/T) + d log2(T k0), each intercept shifted "
                    "so every converged case keeps a factor 2 margin in panel count; with fewer cases than "
                    "variables the exponents are set to 0 (intercept only, the largest converged value doubled)",
            "cases": rows}
    for var in ("n_st", "n_r", "n_lam"):
        vals = np.array([math.log2(r[var]) for r in rows]) if rows else np.zeros(0)
        if vals.size == 0:
            continue
        Xm = np.array([[1, math.log2(r["Fn"]), math.log2(r["L_over_B"]), math.log2(r["B_over_T"]), math.log2(r["T_k0"])]
                       for r in rows])
        ncoef = min(Xm.shape[1], max(1, len(rows) - 1))
        coef, *_ = np.linalg.lstsq(Xm[:, :ncoef], vals, rcond=None)
        pred = Xm[:, :ncoef] @ coef
        shift = float(np.max(vals - pred)) + 1.0          # +1 octave: the factor 2 margin
        coef = np.concatenate([coef, np.zeros(Xm.shape[1] - ncoef)])
        coef[0] += shift
        rule[var] = {"coef": coef.tolist(), "variables": ["1", "log2 Fn", "log2 L/B", "log2 B/T", "log2 T k0"][:Xm.shape[1]]}
    rule["domain"] = {k: max((r[k] for r in rows), default=None) for k in ("up", "down", "lat")}
    rule["scheme"] = sorted({r["scheme"] for r in rows})
    lv = ps.load(od / "levels.json")
    if lv and lv.get("steps"):
        ok = [s for s in lv["steps"] if s["pass"]]
        rule["speed_level_dFn"] = (ok[0]["dFn"] if ok else lv["steps"][-1]["dFn"]) / 2.0
        rule["speed_level_note"] = "the converged spacing halved (factor 2 margin)"
    ps.save(od / "rule.json", rule)
    print(json.dumps(rule, indent=1)[:2000], flush=True)


def item_cost(od, workers):
    """Section 9 with the measured counts: N_H from the hull rule, N_F from Delta_F and the domain."""
    rule = ps.load(od / "rule.json", {})
    P32 = 60e12
    out = {"assumed": {"n_it": 100, "c_inf": 40, "c_exp": 20, "c_gwn": 60, "levels": 8, "table": [256, 512]}, "rows": []}
    # measured Krylov iterations on one case (KCS Fn 0.26 at the protocol start parameters)
    try:
        out["gmres"] = gmres_iterations(od)
    except Exception as e:     # report, do not fail the cost table
        out["gmres"] = {"error": str(e)}
    n_it = out["gmres"].get("iterations", 100) if isinstance(out["gmres"], dict) else 100
    ing_all = ps.load(od / "ingest.json", {})
    for name, L, U in (("fdr", 86.03, 7.0), ("fdr", 86.03, 9.0), ("kcs", 232.5, 12.35)):
        rec = ing_all.get(name, {}).get("record", {})
        Lwl = rec.get("panel", {}).get("L_wl", L)
        B = rec.get("panel", {}).get("B_wl", 0.1 * L)
        T = rec.get("panel", {}).get("T", 0.05 * L)
        Fn = U / math.sqrt(G * Lwl)
        k0 = G / U**2
        lam = 2 * math.pi / k0

        def rv(var, default):
            r = rule.get(var)
            if not r:
                return default
            x = np.array([1, math.log2(Fn), math.log2(Lwl / B), math.log2(B / T), math.log2(T * k0)])
            return 2 ** math.ceil(float(np.dot(r["coef"], x[:len(r["coef"])])))
        n_st, n_r, n_lam = rv("n_st", 64), rv("n_r", 16), rv("n_lam", 16)
        dom = rule.get("domain", {"up": 0.5, "down": 1.0, "lat": 0.75})
        N_H = 2 * n_st * n_r
        dF = lam / n_lam
        area = (dom["up"] + 1 + dom["down"]) * Lwl * 2 * (B / 2 + dom["lat"] * Lwl)
        N_F = int(area / dF**2)
        N = N_H + N_F
        t_solve = n_it * N**2 * 40 / (0.5 * P32)
        t_table = 2 * 256 * 512 * (4 * N_H + N_F) * 20 / (0.5 * P32)
        t_db = n_it * (2 * N_H) * N_H * 40 / (0.5 * P32) + N_F * 2 * N_H * 40 / (0.5 * P32)
        t_prep = 8 * (t_solve + t_db + t_table)
        out["rows"].append({"hull": name, "U": U, "Fn": Fn, "lambda_T_over_L": lam / Lwl, "n_st": n_st, "n_r": n_r,
                            "n_lam": n_lam, "N_H": N_H, "N_F": N_F, "N": N, "t_solve_s": t_solve,
                            "t_prep_8_levels_s": t_prep, "dense_fp32_GB": N * N * 4 / 1e9, "fits_30s": t_prep <= 30})
    ps.save(od / "cost.json", out)
    print(json.dumps(out, indent=1)[:3000], flush=True)


def gmres_iterations(od):
    """Unpreconditioned GMRES (restart 200) iterations to 1e-6 on the KCS Fn 0.26 system at the protocol's
    starting parameters (the measured Krylov count)."""
    import scipy.sparse.linalg as spla
    p = pc.Params()
    U = ps.speed("kcs", 0.26)
    c = pc.run_case("kcs", U, p, 8)[0]
    # rebuild the matrix (the solver frees it): the same assembly as solve_wave
    sol = c.sol
    sets, offs, n = pd.flat_sets(sol.groups)
    import panel_influence as pi
    nH = sol.counts["N_H"]
    Hg, Fg = sol.hull, sol.fs
    A = np.zeros((n, n))
    si = [np.arange(nH) if k == 0 else None for k in range(len(sets))]
    A[:nH] = pi.assemble(Hg.base.c, sets, offs, n, [("dir", Hg.base.n)], self_index=si).arrays[0]
    si = [np.arange(Fg.size) if (offs[k] == nH and sets[k] is Fg.base) else None for k in range(len(sets))]
    Vt, Vz = pi.assemble(Fg.base.c, sets, offs, n, [("dir", sol.t), ("comp", 2)], self_index=si).arrays
    D, outside = pd.build_fd(sol.fsgrid, Fg.base.c, 2, U)
    import scipy.sparse as sp
    A[nH:] = (D @ sp.diags(sol.Phil**2)) @ Vt + G * Vz
    b = A @ np.concatenate([sol.sigma_h, sol.sigma_f])
    it = [0]
    x, info = spla.gmres(A, b, rtol=1e-6, restart=200, maxiter=2000, callback=lambda r: it.__setitem__(0, it[0] + 1),
                         callback_type="pr_norm")
    return {"iterations": it[0], "info": int(info), "N": n,
            "rel_error": float(np.linalg.norm(x - np.concatenate([sol.sigma_h, sol.sigma_f])) /
                               np.linalg.norm(np.concatenate([sol.sigma_h, sol.sigma_f])))}


def item_report(od, workers):
    """Collect the stage outputs in one summary (report.json)."""
    rep = {}
    for f in sorted(od.glob("*.json")):
        if f.name == "report.json":
            continue
        try:
            rep[f.stem] = json.loads(f.read_text())
        except Exception:
            pass
    # drop bulky arrays of the protocol levels
    for k in list(rep):
        if k.startswith("protocol_"):
            for lv in rep[k].get("levels", {}).values():
                for big in ("th", "w", "H", "eta"):
                    lv.pop(big, None)
    ps.save(od / "report.json", rep)
    print("report keys", list(rep), flush=True)
