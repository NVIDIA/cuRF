# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-jump transom source (W0_SOURCE=A8): the transom checks T0-T5 and its validity table.

    t0123     T0 Wigley sources bitwise; T1 the truncated Wigley's R_step (closure off) and R_closure
              against reference/transom_wigley_michell.json at the convergence protocol's chosen levels;
              T2 the error and order of R_closure in N_x (and the panel scheme's, reported);
              T3 jump and closure sources identical across N_x
    validity  the validity table from exact mesh slices (64 rows), steps excluded, transom B_T, T_T, A_T,
              A_T/A_M, Fn_T and regime, warnings (including the transom warning)
    t5        per review case: R, the A2 cuts and f_drop with the closure against option (a) alone

    W0_SOURCE=A8 python kelvin_a8.py --run RUN --items t0123 validity t5

The review hull is the feeder. It has no transom by the validity rule (A_T / A_M < 0.05: its
waterline closes on a narrow sternpost and its transom lies above the waterline), so on it the validity table carries no transom warning and t5
compares sources that differ only by a closure of negligible strength; the transom checks proper
are T0-T3 on the Wigley and the truncated Wigley. The transom regimes and closures quoted for
three earlier review hulls came from meshes that are not distributed.
"""

from __future__ import annotations

import argparse
import json
import math

import kelvin_spectral as ksp
import kelvin_steady as ks
import numpy as np
import w0_common as wc

G = wc.G
WIGLEY_CHOSEN_UNBANDED = {0.2: (128, 16), 0.25: (128, 16), 0.3: (64, 8), 0.35: (64, 16), 0.4: (64, 4), 0.5: (32, 4)}


def item_t0123(out_dir):
    out = {}
    # T0
    t0 = []
    for name in ("wigley", "wigley_I"):
        h = ks.hull_of(name)
        for nx in ks.NX_LEVELS:
            for nz in ks.NZ_LEVELS:
                a, b = wc.panels(h, nx, nz), wc.panels_a8(h, nx, nz, 9.0)
                t0.append(bool(np.array_equal(a.x, b.x) and np.array_equal(a.z, b.z) and np.array_equal(a.m, b.m)
                               and b.em.size == 0))
    out["T0"] = {"cases": len(t0), "bitwise_equal": all(t0)}
    print("T0", out["T0"], flush=True)
    # T1, T2, T3 on the truncated Wigley
    ref = json.loads((wc.REFERENCE_DIR / "transom_wigley_michell.json").read_text())
    h = wc.wigley_truncated()
    t1 = []
    for case in ref["cases"]:
        fn, U = case["Fn_wl"], case["U_mps"]
        nx, nz = WIGLEY_CHOSEN_UNBANDED[min(WIGLEY_CHOSEN_UNBANDED, key=lambda f: abs(f - fn))]
        r_step = wc.resistance_theta(wc.far_field(wc.panels_a8(h, nx, nz, U, closure=False), U, math.inf, n_panels=1200))
        r_clo = wc.resistance_theta(wc.far_field(wc.panels_a8(h, nx, nz, U), U, math.inf, n_panels=1200))
        row = {"Fn_wl": fn, "panels": [nx, nz], "R_step": r_step, "R_step_ref": case["R_step_N"],
               "err_step": r_step / case["R_step_N"] - 1, "R_closure": r_clo, "R_closure_ref": case["R_closure_N"],
               "err_closure": r_clo / case["R_closure_N"] - 1}
        row["pass"] = abs(row["err_step"]) <= 0.01 and abs(row["err_closure"]) <= 0.01
        t1.append(row)
        print("T1", row, flush=True)
    out["T1"] = t1
    # T2: order in N_x at a converged N_z (the change 64 -> 128 checked)
    t2 = []
    for case in ref["cases"]:
        fn, U = case["Fn_wl"], case["U_mps"]
        nz = 64
        rows = {}
        for nx in (16, 32, 64, 128):
            r = wc.resistance_theta(wc.far_field(wc.panels_a8(h, nx, nz, U), U, math.inf, n_panels=1200))
            r_old = wc.resistance_theta(wc.far_field(wc.panels(h, nx, nz), U, math.inf, n_panels=1200))
            rows[nx] = (r / case["R_closure_N"] - 1, r_old / case["R_step_N"] - 1)
        rz = wc.resistance_theta(wc.far_field(wc.panels_a8(h, 128, 128, U), U, math.inf, n_panels=1200))
        e = {nx: abs(v[0]) for nx, v in rows.items()}
        eo = {nx: abs(v[1]) for nx, v in rows.items()}
        row = {"Fn_wl": fn, "Nz": nz, "err_closure": {k: v[0] for k, v in rows.items()},
               "order_32_64": math.log2(e[32] / e[64]) if e[64] > 0 else None,
               "pass": e[64] <= 0.005 and (e[64] == 0 or math.log2(e[32] / e[64]) >= 1.5),
               "section1_scheme_err_vs_R_step": {k: v[1] for k, v in rows.items()},
               "section1_order_32_64": math.log2(eo[32] / eo[64]) if eo[64] > 0 else None,
               "Nz_check_128x128_err": rz / case["R_closure_N"] - 1}
        t2.append(row)
        print("T2", row, flush=True)
    out["T2"] = t2
    # T3: jumps and closures across N_x (fixed rows)
    t3 = []
    for nz in (16, 64):
        base = wc.panels_a8(h, 16, nz, 8.0)
        worst = 0.0
        worst_net = 0.0
        for nx in (32, 64, 128, 256, 512):
            s = wc.panels_a8(h, nx, nz, 8.0)
            for ra, rb in zip(base.jumps, s.jumps):
                for (xa, da), (xb, db) in zip(ra, rb):
                    worst = max(worst, abs(xa - xb) / h.L, abs(da - db) / max(abs(da), 1e-300))
            worst = max(worst, abs(s.ell - base.ell) / base.ell)
            # each row stays closed: the grid strengths plus the exact jump sources sum to zero
            net = np.abs(s.m.sum(0) + np.array([s.em[s.ez == z].sum() for z in s.z]))
            worst_net = max(worst_net, float(net.max() / (np.abs(s.m).sum(0).max())))
        t3.append({"Nz": nz, "max_rel_diff_jumps_and_length": worst, "max_row_net_source": worst_net,
                   "pass": worst <= 1e-12})
        print("T3", t3[-1], flush=True)
    out["T3"] = t3
    wc.write_json(out_dir / "a8_t0123.json", out)


def section_area(h, x, nzq=400):
    z = -(np.arange(nzq) + 0.5) * h.T / nzq
    Y = h.half_breadth(np.full_like(z, x), z)
    return float(np.sum(2 * Y) * h.T / nzq), z, Y


def item_validity(out_dir):
    out = {}
    for name in ("wigley", "wigley_I", *wc.REVIEW_SPEEDS):
        h = ks.hull_of(name)
        speeds = wc.REVIEW_SPEEDS.get(name, ())
        if name == "wigley":
            speeds = tuple(fn * math.sqrt(G * h.L) for fn in wc.WIGLEY_FN)
        out[name] = validity_of(h, speeds)
        print(name, {k: v for k, v in out[name].items() if k != "speeds"}, flush=True)
        for p in out[name]["speeds"]:
            print("   ", p, flush=True)
    wc.write_json(out_dir / "a8_validity.json", out)


def validity_of(h, speeds, L_ref=None):
    """The validity row and the transom of one hull at the given speeds (Fn on L_ref, else the
    panel length h.L)."""
    rows = 64
    zs = -(np.arange(rows) + 0.5) * h.T / rows
    d = 1e-6 * h.L
    s2dx = dx_tot = bluff = total = 0.0
    smax = 0.0
    for z in zs:
        if h.kind == "obj":
            xb = wc.slice_breaks(h, z)
        else:                     # analytic hulls: dense breakpoints (piecewise-linear sampling)
            xb = np.linspace(h.x_min, h.x_max, 4097)
        if xb.size < 2:
            continue
        yp = h.half_breadth(xb + d, np.full_like(xb, z))
        ym = h.half_breadth(xb - d, np.full_like(xb, z))
        jump = np.abs(yp - ym)
        jump[jump < 1e-4 * h.B] = 0.0
        dx = np.diff(xb)
        slope = (ym[1:] - yp[:-1]) / dx
        wet = (yp[:-1] > 0) | (ym[1:] > 0)
        dx, slope = dx[wet], slope[wet]
        rms_sel = np.abs(slope) <= 1.0
        s2dx += np.sum(slope[rms_sel] ** 2 * dx[rms_sel])
        dx_tot += np.sum(dx[rms_sel])
        if np.any(rms_sel):
            smax = max(smax, float(np.max(np.abs(slope[rms_sel]))))
        bluff += np.sum(jump) + np.sum(np.abs(slope[~rms_sel]) * dx[~rms_sel])
        total += np.sum(jump) + np.sum(np.abs(slope) * dx)
    rms = math.sqrt(s2dx / dx_tot)
    # transom: aftmost waterline point and the section just forward of it
    if h.kind == "obj":
        x_t = float(wc.slice_breaks(h, -1e-4 * h.T).min())
    else:
        x_t = h.x_min
    a_t, z, Y = section_area(h, x_t + 1e-4 * h.L)
    wetz = Y > 1e-3 * h.B
    B_t = float(2 * Y.max())
    T_t = float(-z[wetz].min()) if np.any(wetz) else 0.0
    xs = np.linspace(h.x_min, h.x_max, 401)
    a_m = max(section_area(h, x)[0] for x in xs)
    per = []
    for U in speeds:
        fn = U / math.sqrt(G * (L_ref or h.L))
        fnt = U / math.sqrt(G * T_t) if T_t > 0 else None
        regime = None if fnt is None else ("wet" if fnt < 1 else ("transitional" if fnt < 2.5 else "dry"))
        warn = []
        if fn < 0.2:
            warn.append("Fn < 0.2")
        if rms > 0.1:
            warn.append("rms |dY/dx| > 0.1")
        if a_t / a_m >= 0.05:
            w = f"transom: closure from 2D linear theory ({regime})"
            if regime == "wet":
                w += "; dead-water closure longer than modeled; stern wave may be overestimated"
            warn.append(w)
        per.append({"U": U, "Fn": fn, "Fn_T": fnt, "regime": regime, "warnings": warn})
    return {"rms_dYdx": rms, "max_dYdx_rms_edges": smax, "bluff_share": bluff / total if total else 0.0,
            "x_T": x_t, "B_T": B_t, "T_T": T_t, "A_T": a_t, "A_M": a_m, "A_T_over_A_M": a_t / a_m,
            "speeds": per}


def item_t5(out_dir, workers):
    prot = json.loads((out_dir / "protocol.json").read_text())
    far = json.loads((out_dir / "farfield.json").read_text())
    res = {}
    for key, pr in sorted(prot.items(), key=lambda kv: kv[1]["chosen"][0] * kv[1]["chosen"][1]):   # cheapest first
        if pr["kmax"] != "pi/2":
            continue
        name, U = key.split("|")[0], pr["U"]
        h = ks.hull_of(name)
        kmax = wc.KMAX_CASES["pi/2"]
        nx, nz = pr["chosen"]
        sc, sa = wc.panels_a8(h, nx, nz, U), wc.panels_a8(h, nx, nz, U, closure=False)
        Rc = wc.resistance_theta(wc.far_field(sc, U, math.inf, n_panels=800))
        Ra = wc.resistance_theta(wc.far_field(sa, U, math.inf, n_panels=800))
        fc = wc.f_drop(wc.far_field(sc, U, wc.K_UPPER, n_panels=800), kmax)
        fa = wc.f_drop(wc.far_field(sa, U, wc.K_UPPER, n_panels=800), kmax)
        cc, _ = ksp.eval_cuts(sc, U, kmax, h.L, {"kind": "steady"}, workers)
        ca, _ = ksp.eval_cuts(sa, U, kmax, h.L, {"kind": "steady"}, workers)
        a2 = ksp.cut_metric(ca, cc)
        res[key] = {"panels": [nx, nz], "ell_m": sc.ell, "R_closure": Rc, "R_step_only": Ra, "R_ratio": Rc / Ra,
                    "f_drop_closure": fc, "f_drop_step_only": fa, "A2_step_only_vs_closure": a2[0],
                    "A2_per_cut": a2[1]}
        print("T5", key, {k: v for k, v in res[key].items() if k != "A2_per_cut"}, flush=True)
        wc.write_json(out_dir / "a8_t5.json", res)          # after every case (the 15 min cap may stop it)


def item_t2a17(out_dir):
    """T2 with a noise floor: the order on the finest doubling whose coarser error is >= 10x the floor;
    the floor is the error at the finest N_x (128) with N_z (64 -> 128) and the theta quadrature
    (n_panels 1200 -> 2400) both doubled. Reads T2 from a8_t0123.json of the same run."""
    ref = json.loads((wc.REFERENCE_DIR / "transom_wigley_michell.json").read_text())
    t2 = json.loads((out_dir / "a8_t0123.json").read_text())["T2"]
    h = wc.wigley_truncated()
    out = []
    for case, row in zip(ref["cases"], t2):
        U = case["U_mps"]
        r = wc.resistance_theta(wc.far_field(wc.panels_a8(h, 128, 2 * row["Nz"], U), U, math.inf, n_panels=2400))
        floor = abs(r / case["R_closure_N"] - 1)
        e = {int(k): abs(v) for k, v in row["err_closure"].items()}
        judged = None
        for n in (64, 32, 16):
            if e[n] >= 10 * floor:
                judged = (n, 2 * n, math.log2(e[n] / e[2 * n]))
                break
        res = {"Fn_wl": case["Fn_wl"], "floor": floor, "e": e, "judged_doubling": judged,
               "order_32_64": math.log2(e[32] / e[64]),
               "order_32_64_floor_subtracted": (math.log2((e[32] - floor) / (e[64] - floor))
                                                if e[64] > floor and e[32] > floor else None),
               "order_16_128_average": math.log2(e[16] / e[128]) / 3.0,
               "e32_over_floor": e[32] / floor, "e64_over_floor": e[64] / floor,
               "order_pass": judged is not None and judged[2] >= 1.5, "e64_pass": e[64] <= 0.005}
        out.append(res)
        print("T2-floor", res, flush=True)
    wc.write_json(out_dir / "t2_a17.json", out)


def item_t4dom(out_dir):
    """Where the N_x 256 -> 512 change of the review cases sits: the Kochin contribution of each
    x-bin (64 bins) and row, differenced between the two levels, at theta = 0, theta_c and 1.2 rad.
    (The earlier runs took the capped cases of two hulls that are not distributed, at 4 and 8 m/s.)"""
    out = {}
    for name, U, nz in (("fdr", 7.0, 4), ("fdr", 7.0, 16), ("fdr", 9.0, 4)):
        h = ks.hull_of(name)
        k0 = wc.k0_of(U)
        a, b = wc.panels_a8(h, 256, nz, U), wc.panels_a8(h, 512, nz, U)
        nb = 64
        edges = np.linspace(h.x_min - a.dx, h.x_max + a.dx, nb + 1)
        best = []
        for th in (0.0, math.atan(1 / math.sqrt(2)), 1.2):
            K = k0 / math.cos(th) ** 2
            q = K * math.cos(th)

            def contrib(s):
                X, Z = np.meshgrid(s.x, s.z, indexing="ij")
                return X, s.m * np.exp(K * Z - 1j * q * X)
            Xa, ca = contrib(a)
            Xb, cb = contrib(b)
            D = np.zeros((nb + 2, nz), complex)
            for j in range(nz):
                np.add.at(D[:, j], np.digitize(Xa[:, j], edges), -ca[:, j])
                np.add.at(D[:, j], np.digitize(Xb[:, j], edges), cb[:, j])
            i, j = np.unravel_index(np.argmax(np.abs(D)), D.shape)
            best.append({"theta_deg": round(math.degrees(th), 2),
                         "bin_x_m": [round(float(edges[max(i - 1, 0)]), 2), round(float(edges[min(i, nb)]), 2)],
                         "row_z_m": round(float(a.z[j]), 3), "share": round(float(np.abs(D[i, j]) / np.abs(D).sum()), 3)})
        out[f"{name}|{U}|Nz{nz}"] = best
        print("T4dom", name, U, nz, best, flush=True)
    wc.write_json(out_dir / "t4_dominant.json", out)


def item_q86frozen(out_dir):
    """At the frozen-option geometries (k_max = pi/2), the far-field Kochin function and R of the exact
    sheets against the quadrature sheets (exact=False): relative L2 over theta. The cases are
    kelvin_frozen's (straight 6 m/s, serpentine 5 m/s, stop from 4 m/s)."""
    out = {}
    for name, U, nx, nz in (("fdr", 9.0, 128, 32), ("fdr", 8.0, 256, 32), ("fdr", 7.0, 512, 128)):
        h = ks.hull_of(name)
        kmax = wc.KMAX_CASES["pi/2"]
        fe = wc.far_field(wc.panels_a8(h, nx, nz, U), U, kmax, n_panels=800)
        fo = wc.far_field(wc.panels_a8(h, nx, nz, U, exact=False), U, kmax, n_panels=800)
        rel = float(np.sqrt(np.sum(fe.weight * np.abs(fe.H - fo.H) ** 2) / np.sum(fo.weight * np.abs(fo.H) ** 2)))
        dr = wc.resistance_theta(fe) / wc.resistance_theta(fo) - 1.0
        out[f"{name}|{U}|{nx}x{nz}"] = {"kochin_rel_L2": rel, "R_exact_over_first_minus_1": dr}
        print("exact-sheets", name, U, out[f"{name}|{U}|{nx}x{nz}"], flush=True)
    wc.write_json(out_dir / "q86_frozen.json", out)


def item_waterline(out_dir):
    """The rest-waterline lengths from the exact z = 0 slices, against the panel-grid x range."""
    out = {}
    for name in wc.REVIEW_SPEEDS:
        h = ks.hull_of(name)
        L_wl = wc.waterline_length(h)
        out[name] = {"L_wl_m": L_wl, "x_range_m": h.L,
                     "Fn_at_review_speeds": [U / math.sqrt(G * L_wl) for U in wc.REVIEW_SPEEDS[name]]}
        print("L_wl", name, out[name], flush=True)
    wc.write_json(out_dir / "waterline_lengths.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", nargs="+", default=["t0123", "validity"])
    ap.add_argument("--workers", type=int, default=8)   # at most 8 worker processes
    args = ap.parse_args()
    out_dir = wc.OUTPUT_ROOT / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    for it in args.items:
        if it == "t5":
            item_t5(out_dir, args.workers)
        elif it in ("t2a17", "t4dom", "waterline", "q86frozen"):
            globals()[f"item_{it}"](out_dir)
        else:
            globals()[f"item_{it}"](out_dir)


if __name__ == "__main__":
    main()
