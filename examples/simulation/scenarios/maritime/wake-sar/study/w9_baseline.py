# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin-ship baseline: the uncorrected A8 source (panels_a8, closure on, exact sheets and
closures) exactly as the Kelvin benchmark (benchmark_kelvin.py) used it, on the w9_hulls meshes,
at every (hull, Fn) of the cases below. A measurement: no candidate (gamma or Neumann-Michell)
code runs here.

    mesh:H        build (if missing) and check hull H (w9_hulls): S1-S5, X_mid, P, P_alt, D6
    farfield:H    R_W at the levels the A1-only halving protocol visits, at every Fn of H (k_max unlimited)
    protocol:H    the halving protocol (A1 and A2, A2 on the primary cuts over W_h and W_w) at H's
                  cut Fn;
                  resumable (each level's A2 field is stored as soon as it is computed)
    resistance:H  R_W, C_W against the data, the fore/aft split at X_mid, the transverse share and
                  the Michell-form check (K7) at each Fn's chosen level
    cuts:H        the model at the measured cut points (primary and report cuts), on a fine x grid for the
                  lag, at the hull wave profiles and (Series 60) the near field: full source split at
                  theta_c, and the forebody (X >= X_mid) source
    report        metrics, verdicts (the "thin-ship baseline" line), report.json and report.md

Hulls H: kcs, dtmb5415, series60, jbc, wigley, kvlcc2. Outputs under
examples/simulation/scenarios/maritime/wake-sar/data/output/w9-study/baseline/RUN/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time

import benchmark_common as bc
import benchmark_kelvin as bk
import numpy as np
import w0_common as wc
import w9_hulls as wh

G = wc.G
bc.SHEETS_UNIFORM = True  # the ray Kochin sheet sum by SheetTable.ray_sum (same sums to ~1e-16)
OUT_ROOT = wh.W9_ROOT / "baseline"
KMAX_CUT = math.pi / 0.5
TAN_KELVIN = math.tan(math.radians(19.47))
SQRT_WL = math.sqrt(1.01675)                    # Series 60 Fn_Lpp = Fn_WL sqrt(L_WL / L_pp) (Todd)
BENCH = bc.BENCH_DIR


def fkey(fn: float) -> str:
    return f"{fn:.5f}"


def read_csv(path):
    with open(path) as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


# --------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------

def s60_dtnsrdc():
    rows = read_csv(BENCH / "series60" / "s60_kj1981_resistance.csv")
    out = {}
    for r in rows:
        fw = float(r["Fn_Lwl"])
        e = out.setdefault(fw, {"Fn_WL": fw, "Fn_Lpp": fw * SQRT_WL})
        for k in ("CT_e3", "CF_e3", "CR_e3", "CW_wave_pattern_e3"):
            if r[k]:
                e[f"{r['condition']}_{k}"] = 1e-3 * float(r[k])
    for r in read_csv(BENCH / "series60" / "s60_cw_measured.csv"):
        e = out[float(r["Fn_Lwl"])]
        e["band"] = [1e-3 * float(r["CW_band_lo_e3"]), 1e-3 * float(r["CW_band_hi_e3"])]
    return [out[k] for k in sorted(out)]


def s60_iihr_resistance():
    return [{"Fn": float(r["Fn_L"]), "CT": 1e-3 * float(r["CT_e3"]), "CF": 1e-3 * float(r["CF_e3_ITTC1957"]),
             "CR": 1e-3 * float(r["CR_e3"]), "Re": 1e6 * float(r["Re_e6"])}
            for r in read_csv(BENCH / "series60" / "s60_iihr_resistance.csv")]


HS2_FN_WL = (0.28, 0.30, 0.33, 0.35)


def case_fns(name):
    if name == "kcs":
        return list(bc.HULLS["kcs"]["Fn"])
    if name == "dtmb5415":
        return [0.28]
    if name == "series60":
        fns = [0.316, 0.25, 0.30] + [e["Fn_Lpp"] for e in s60_dtnsrdc()] + [e["Fn"] for e in s60_iihr_resistance()]
        out = []
        for f in fns:
            if all(abs(f - g) > 5e-6 for g in out):
                out.append(f)
        return out
    if name == "jbc":
        return [0.142]
    if name == "wigley":
        return [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    if name == "kvlcc2":
        return [0.142]
    raise KeyError(name)


CUT_FN = {"kcs": 0.26, "dtmb5415": 0.28, "series60": 0.316, "jbc": 0.142}
TANK_B = {"kcs": None, "dtmb5415": None, "series60": 0.5, "jbc": 1.286}      # half-width / L_pp (None: >= assumed)


def w_w_of(name, y):
    """W_w = (0.5, min(2.5, x_R(y) - 0.10)], x_R(y) = -0.5 + (2b - y)/tan 19.47 deg."""
    b = TANK_B[name]
    if b is None:
        return (0.5, 2.5)
    return (0.5, min(2.5, -0.5 + (2 * b - y) / TAN_KELVIN - 0.10))


def cut_data(name):
    """{y: (x midship aft positive, zeta/L, role)} of the hull's cuts."""
    if name == "kcs":
        x, cuts = bc.read_cuts()
        out = {y: (x, cuts[y], "primary") for y in bc.PRIMARY_CUTS}
        out[bc.REPORT_CUT] = (x, cuts[bc.REPORT_CUT], "report")
        return out
    if name == "dtmb5415":
        r = read_csv(BENCH / "dtmb5415" / "dtmb5415_wave_cut_fr028.csv")
        return {0.172: (np.array([float(v["x_over_L_aft_positive"]) for v in r]),
                        np.array([float(v["zeta_over_L"]) for v in r]), "primary")}
    if name == "series60":
        r = read_csv(BENCH / "series60" / "s60_iihr_wave_cuts_fr0316.csv")
        out = {}
        for v in r:
            out.setdefault((float(v["y_over_L"]), v["cut_role"]), []).append((float(v["x_over_L_midship_aft"]), float(v["zeta_over_L"])))
        return {y: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]), role) for (y, role), pts in out.items()}
    if name == "jbc":
        r = read_csv(BENCH / "jbc" / "jbc_wave_cuts_fr0142.csv")
        out = {}
        for v in r:
            out.setdefault(float(v["abs_y_over_Lpp"]), []).append((float(v["x_over_Lpp_midship_aft"]), float(v["zeta_over_Lpp"])))
        return {y: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]), "primary") for y, pts in out.items()}
    raise KeyError(name)


def profile_data(name):
    """[(label, Fn, x midship aft positive, zeta/L, y/L or None)] hull wave profiles (y None: from the mesh)."""
    if name == "kcs":
        hx, hh, hy, _ = bc.read_hull_profile()
        return [("hull_profile", 0.26, hx, hh, hy)]
    if name == "dtmb5415":
        r = read_csv(BENCH / "dtmb5415" / "dtmb5415_hull_wave_profile.csv")
        return [("hull_profile", 0.28, np.array([float(v["x_over_L_aft_positive"]) for v in r]),
                 np.array([float(v["zeta_over_L_Fn_0.28"]) for v in r]), None)]
    if name == "series60":
        r = read_csv(BENCH / "series60" / "s60_iihr_hull_wave_profiles.csv")
        out = []
        for fn in (0.316, 0.25, 0.30):
            sel = [v for v in r if abs(float(v["Fn_L"]) - fn) < 1e-9]
            out.append((f"hull_profile_{fn:.3f}", fn, np.array([float(v["x_over_L_from_FP_aft"]) - 0.5 for v in sel]),
                        np.array([float(v["zeta_over_L"]) for v in sel]), None))
        return out
    if name == "jbc":
        r = read_csv(BENCH / "jbc" / "jbc_hull_wave_profile_fr0142.csv")
        return [("hull_profile", 0.142, np.array([float(v["x_over_Lpp_from_FP_aft"]) - 0.5 for v in r]),
                 np.array([float(v["h_over_Lpp"]) for v in r]), None)]
    return []


def nearfield_data():
    r = read_csv(BENCH / "series60" / "s60_iihr_nearfield_fr0316.csv")
    return {zone: (np.array([float(v["x_over_L_from_FP_aft"]) - 0.5 for v in r if v["zone"] == zone]),
                   np.array([float(v["y_over_L"]) for v in r if v["zone"] == zone]),
                   np.array([float(v["zeta_over_L"]) for v in r if v["zone"] == zone]))
            for zone in sorted({v["zone"] for v in r})}


def lam_T(fn):
    return 2 * math.pi * fn * fn


def points(name):
    """Evaluation points per cut (dict as benchmark_kelvin.kcs_points: x, y, measured_x, measured, fine).
    KCS: exactly the Kelvin benchmark's points (primary cuts on a 4x finer grid over x in
    [-0.85, 2.75]). Others: the measured x inside [-0.6 - lambda_T/2, W_w end + lambda_T/2], plus
    (primary cuts) a fine grid of step lambda_T/64 over the same span for the lag."""
    if name == "kcs":
        pts = bk.kcs_points()
        for k, p in pts.items():
            if k.startswith("y="):
                y = float(k[2:])
                p["role"] = "primary" if any(abs(y - c) < 1e-9 for c in bc.PRIMARY_CUTS) else "report"
                p["W_w"] = bc.W_W
                if p["fine"]:
                    p["fine_x"], p["fine_stride"] = p["x"], 4
        return pts
    lt = lam_T(CUT_FN[name])
    pts = {}
    for y, (x, z, role) in sorted(cut_data(name).items()):
        ww = w_w_of(name, y)
        lo, hi = bc.W_H[0] - 0.5 * lt, ww[1] + 0.5 * lt
        sel = (x >= lo) & (x <= hi)
        p = {"x": x[sel], "y": np.full(int(sel.sum()), y), "measured_x": x[sel], "measured": z[sel], "fine": False,
             "role": role, "W_w": ww}
        if role == "primary":
            xf = np.arange(lo, hi + 1e-12, lt / 32.0)
            p["n_meas"] = int(sel.sum())
            p["x"] = np.concatenate([x[sel], xf])
            p["y"] = np.full(p["x"].size, y)
            p["fine_x"] = xf
        pts[f"y={y:.5f}"] = p
    return pts


def cut_split(p, field):
    """(model at the measured points, model on the fine grid or None)."""
    if "fine_stride" in p:
        return field[::p["fine_stride"]], (p["fine_x"], field)
    if "fine_x" in p:
        n = p["n_meas"]
        return field[:n], (p["fine_x"], field[n:])
    return field, None


# --------------------------------------------------------------------------------------------
# Hulls, sources, run directory
# --------------------------------------------------------------------------------------------

def run_dir(run):
    return OUT_ROOT / run


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def hull_of(od, name):
    return wh.hull(name, od / "cache")


def L_of(name):
    return wh.HULLS9[name]["L_pp"]


def speed(name, fn):
    return fn * math.sqrt(G * L_of(name))


def ref_fn(name):
    return CUT_FN.get(name, case_fns(name)[0])


def source(h, name, nx, nz, U):
    """The A8 source exactly as benchmark_kelvin.source: built once per level at the reference speed
    (the cut Fn; the benchmark's K1 for the KCS), moved to speed U by its closure length
    (benchmark_common.at_speed)."""
    base = wc.panels_a8(h, nx, nz, speed(name, ref_fn(name)))
    return bc.at_speed(base, U)


def rw_norm(name, U):
    return 0.5 * wc.RHO * U * U * L_of(name) ** 2


def dominant_change(h, name, U, a, b):
    """benchmark_kelvin.dominant_change with this module's source."""
    k0 = G / U**2
    sa, sb = source(h, name, *a, U), source(h, name, *b, U)
    edges = np.linspace(h.x_min - sa.dx, h.x_max + sa.dx, 65)
    best = []
    for th in (0.0, bc.THETA_C, 1.2):
        K = k0 / math.cos(th) ** 2
        q = K * math.cos(th)
        D = {}
        for s, sign in ((sa, -1.0), (sb, 1.0)):
            Xg, Zg = np.meshgrid(s.x, s.z, indexing="ij")
            c = sign * s.m * np.exp(K * Zg - 1j * q * Xg)
            ib = np.digitize(Xg, edges)
            for i, z, v in zip(ib.ravel(), Zg.ravel(), c.ravel()):
                D[(i, round(z, 6))] = D.get((i, round(z, 6)), 0.0) + v
        tot = sum(abs(v) for v in D.values())
        (i, z), v = max(D.items(), key=lambda kv: abs(kv[1]))
        best.append({"theta_deg": round(math.degrees(th), 2),
                     "bin_X_m": [round(float(edges[max(i - 1, 0)]), 2), round(float(edges[min(i, 64)]), 2)],
                     "row_z_m": z, "share": round(float(abs(v) / tot), 3)})
    return best


# --------------------------------------------------------------------------------------------
# mesh
# --------------------------------------------------------------------------------------------

def item_mesh(od, name, workers):
    rec = wh.build(name)
    c = od / "cache" / f"hull_{name}.npz"
    if c.exists():
        c.unlink()
    rec.update(wh.hull_record(name, od / "cache", case_fns(name)))
    s_ok = all(rec[k]["pass"] for k in ("S2", "S3", "S4", "S5"))
    s1_ok = all(rec[k]["pass"] for k in ("S1_closed", "S1_wave") if rec.get(k))
    rec["self_checks_pass"] = bool(s_ok and s1_ok)
    wc.write_json(od / f"mesh_{name}.json", rec)
    print(name, json.dumps({k: v for k, v in rec.items() if k not in ("D6", "build")}, default=str), flush=True)
    print("  D6", {k: v for k, v in rec["D6"].items() if k != "speeds"}, flush=True)
    if not rec["self_checks_pass"]:
        raise SystemExit(f"{name}: a mesh self-check failed; the hull stops until fixed")


# --------------------------------------------------------------------------------------------
# far field (A1) and the protocol (A1 + A2)
# --------------------------------------------------------------------------------------------

class Levels:
    """R_W per (Fn, level), computed on demand and stored in farfield.json (resumable)."""

    def __init__(self, od, name):
        self.path = od / "farfield.json"
        self.od, self.name = od, name
        self.all = load(self.path, {})
        self.d = self.all.setdefault(name, {"R_N": {}})
        self.h = None

    def R(self, fn, lvl):
        key = f"{lvl[0]}x{lvl[1]}"
        e = self.d["R_N"].setdefault(fkey(fn), {})
        if key not in e:
            if self.h is None:
                self.h = hull_of(self.od, self.name)
            U = speed(self.name, fn)
            e[key] = wc.resistance_theta(wc.far_field(source(self.h, self.name, *lvl, U), U, math.inf, n_panels=800))
            self.save()
        return e[key]

    def save(self):
        wc.write_json(self.path, self.all)


def item_farfield(od, name, workers):
    lv = Levels(od, name)
    t0 = time.time()
    proto = lv.d.setdefault("A1_protocol", {})
    for fn in case_fns(name):
        if fkey(fn) in proto:
            continue
        res = bk.halving(lambda a, b, fn=fn: {"A1": abs(lv.R(fn, a) - lv.R(fn, b)) / abs(lv.R(fn, b))})
        if res["capped"]:
            last = res["history"][-1]
            res["last_change"] = last["change"]
        proto[fkey(fn)] = res
        lv.save()
        if len(wc._A8_CACHE) > 6:
            wc._A8_CACHE.clear()
        print(name, f"Fn {fn:.4f}", "A1 chosen", res["chosen"], "capped" if res["capped"] else "",
              f"{time.time() - t0:.0f}s", flush=True)


def a2_points(pts):
    sub = {}
    for k, p in pts.items():
        if p.get("role") != "primary":
            continue
        xm = p["measured_x"]
        sel = bc.window_mask(xm, bc.W_H) | bc.window_mask(xm, p["W_w"])
        sub[k] = {"x": xm[sel], "y": np.full(int(sel.sum()), p["y"][0])}
    return sub


def item_protocol(od, name, workers):
    fn = CUT_FN[name]
    lv = Levels(od, name)
    h = hull_of(od, name)
    L = L_of(name)
    U = speed(name, fn)
    a2 = a2_points(points(name))
    X, y, keys = bk.flatten(a2, L)
    store = od / f"protocol_levels_{name}.npz"
    cache = {}
    if store.exists():
        with np.load(store) as z:
            cache = {tuple(int(v) for v in k.split("x")): bk.unflatten(z[k], a2, keys) for k in z.files}
    t0 = time.time()

    def cuts_at(level):
        if level not in cache:
            s = source(h, name, *level, U)
            eta, _ = bc.evaluate_cuts([s], U, KMAX_CUT, X, y, h.L, workers, split=False)
            cache[level] = bk.unflatten(eta[0, 0], a2, keys)
            wc._A8_CACHE.clear()
            np.savez(store, **{f"{a}x{b}": np.concatenate([v[k] for k in keys]) for (a, b), v in cache.items()})
            print(name, fn, "cuts", level, f"{time.time() - t0:.0f}s", flush=True)
        return cache[level]

    def change(a, b):
        ch = {"A1": abs(lv.R(fn, a) - lv.R(fn, b)) / abs(lv.R(fn, b))}
        ca, cb = cuts_at(a), cuts_at(b)
        ch["A2"] = max(float(np.linalg.norm(ca[k] - cb[k]) / np.linalg.norm(cb[k])) for k in keys)
        print(name, fn, a, "->", b, ch, flush=True)
        return ch

    res = bk.halving(change)
    if res["capped"]:
        last = res["history"][-1]
        res["last_change"] = last["change"]
        res["dominant_change"] = dominant_change(h, name, U, tuple(last["from"]), tuple(last["to"]))
    res["kmax_cut"] = KMAX_CUT
    res["seconds"] = time.time() - t0
    prot = load(od / "protocol.json", {})
    prot[f"{name}|{fkey(fn)}"] = res
    wc.write_json(od / "protocol.json", prot)
    print(name, fn, "chosen", res["chosen"], "capped" if res["capped"] else "", f"{res['seconds']:.0f}s", flush=True)


def chosen(od, name, fn):
    prot = load(od / "protocol.json", {})
    if f"{name}|{fkey(fn)}" in prot:
        p = prot[f"{name}|{fkey(fn)}"]
        return tuple(p["chosen"]), p, "A1+A2"
    p = load(od / "farfield.json")[name]["A1_protocol"][fkey(fn)]
    return tuple(p["chosen"]), p, "A1"


def capped_of(p):
    """(capped, axes). An axis is capped when its last halving test failed (the cap stopped further
    halving). benchmark_kelvin.halving resets its flag when a later pass halves the other axis, so a case
    capped in z and then refined in x reads as converged there; this reads the history instead."""
    axes = []
    for ax, name in ((0, "x"), (1, "z")):
        tests = [e for e in p["history"] if e["from"][ax] != e["to"][ax]]
        if tests and not tests[-1]["ok"]:
            axes.append(name)
    return bool(axes), axes


def last_change(p):
    """Per measure: for a capped case, the failed last test on each capped axis; otherwise the largest
    change of the final pair (the tests that start at the chosen level)."""
    capped, axes = capped_of(p)
    if capped:
        used = [[e for e in p["history"] if e["from"][i] != e["to"][i]][-1] for i, a in enumerate("xz") if a in axes]
    else:
        used = [e for e in p["history"] if e["from"] == p["chosen"]]
    out = {}
    for e in used:
        for k, v in e["change"].items():
            out[k] = max(out.get(k, 0.0), v)
    return out


def item_dominant(od, name, workers):
    """For a cut case that capped_of reads as capped: the row and x of the dominant change of its failed
    last test (benchmark_kelvin.dominant_change's T4 rule)."""
    fn = CUT_FN[name]
    prot = load(od / "protocol.json", {})
    p = prot[f"{name}|{fkey(fn)}"]
    capped, axes = capped_of(p)
    p["capped_read"] = {"capped": capped, "axes": axes, "last_change": last_change(p)}
    if capped:
        h = hull_of(od, name)
        U = speed(name, fn)
        out = []
        for i, a in enumerate("xz"):
            if a in axes:
                e = [t for t in p["history"] if t["from"][i] != t["to"][i]][-1]
                out.append({"axis": a, "from": e["from"], "to": e["to"], "change": e["change"],
                            "dominant": dominant_change(h, name, U, tuple(e["from"]), tuple(e["to"]))})
        p["dominant_change"] = out
    prot[f"{name}|{fkey(fn)}"] = p
    wc.write_json(od / "protocol.json", prot)
    print(name, json.dumps(p["capped_read"]), json.dumps(p.get("dominant_change")), flush=True)


# --------------------------------------------------------------------------------------------
# resistance (C_W, fore/aft split at X_mid, transverse share, K7)
# --------------------------------------------------------------------------------------------

def decompose(h, name, src, U, x_mid):
    k0 = G / U**2
    tmax = wc.theta_max_of(k0, math.inf, src.dz / 2)
    th, w = bc.split_theta_grid(tmax)
    H = {"full": bc.kochin_theta(src, U, th),
         "fore": bc.kochin_theta(bc.subset(src, lambda X, Z: X >= x_mid), U, th)}
    H["aft"] = H["full"] - H["fore"]
    parts, c, T = bc.resistance_parts(H, U, th, w)
    R = parts["full"]["R"]
    fa, faT = bc.interference(H["fore"], H["aft"], c, T)
    return {"R_N": R, "rW": R / rw_norm(name, U), "transverse_share": parts["full"]["transverse_share"],
            "R_theta_grid_check": wc.resistance_theta(wc.far_field(src, U, math.inf, n_panels=800)) / R - 1,
            "D1_X_mid": {"X_mid_m": x_mid, "R_ff": parts["fore"]["R"] / R, "R_aa": parts["aft"]["R"] / R, "R_fa": fa / R,
                         "sum_check": (parts["fore"]["R"] + parts["aft"]["R"] + fa) / R - 1,
                         "transverse_share_fore": parts["fore"]["transverse_share"],
                         "transverse_share_aft": parts["aft"]["transverse_share"],
                         "R_ff_N": parts["fore"]["R"], "R_aa_N": parts["aft"]["R"], "R_fa_N": fa}}


def item_resistance(od, name, workers):
    mesh = load(od / f"mesh_{name}.json")
    x_mid = mesh["X_mid_m"]
    h = hull_of(od, name)
    rows = {}
    for fn in case_fns(name):
        t0 = time.time()
        U = speed(name, fn)
        lvl, p, how = chosen(od, name, fn)
        src = source(h, name, *lvl, U)
        d = decompose(h, name, src, U, x_mid)
        d.update({"Fn": fn, "U_mps": U, "level": list(lvl), "protocol": how, "capped": capped_of(p)[0], "capped_axes": capped_of(p)[1],
                  "capped_flag_halving": bool(p["capped"]),
                  "last_change": last_change(p), "Fn_wl": U / math.sqrt(G * mesh["S3"]["L_wl_m"])})
        d["K7_rel"] = abs(wc.resistance_michell(src, U, math.inf, n_panels=800) - d["R_N"]) / d["R_N"]
        d["seconds"] = time.time() - t0
        rows[fkey(fn)] = d
        if len(wc._A8_CACHE) > 6:
            wc._A8_CACHE.clear()
        print(name, f"{fn:.4f}", lvl, f"rW {d['rW']:.4e}", f"T {d['transverse_share']:.3f}",
              {k: round(v, 4) for k, v in d["D1_X_mid"].items() if not k.endswith("_N")}, f"{d['seconds']:.0f}s", flush=True)
    res = load(od / "resistance.json", {})
    res[name] = rows
    wc.write_json(od / "resistance.json", res)


# --------------------------------------------------------------------------------------------
# cuts
# --------------------------------------------------------------------------------------------

def item_cuts(od, name, workers, part=None):
    """part None: the full and the forebody source together (cuts_H.npz); "full" or "fore": one of them
    (cuts_H_full.npz, cuts_H_fore.npz), so that a costly hull's stage stays within the time limit."""
    fn = CUT_FN[name]
    mesh = load(od / f"mesh_{name}.json")
    x_mid = mesh["X_mid_m"]
    h = hull_of(od, name)
    L = L_of(name)
    U = speed(name, fn)
    lvl, _, _ = chosen(od, name, fn)
    src = source(h, name, *lvl, U)
    srcs = {"full": src, "fore": bc.subset(src, lambda X, Z: X >= x_mid)}
    if part:
        srcs = {part: srcs[part]}
    pts = points(name)
    for label, pfn, x, z, yy in profile_data(name):
        if abs(pfn - fn) > 1e-9:
            continue
        if yy is None:
            yy = h.half_breadth(-x * L, np.full_like(x, -1e-6)) / L
        pts[label] = {"x": x, "y": yy, "measured_x": x, "measured": z, "fine": False, "role": "profile"}
    if name == "series60":
        for zone, (x, yy, z) in nearfield_data().items():
            pts[f"near_{zone}"] = {"x": x, "y": yy, "measured_x": x, "measured": z, "fine": False, "role": "near"}
    X, y, keys = bk.flatten(pts, L)
    t0 = time.time()
    eta, info = bc.evaluate_cuts(list(srcs.values()), U, KMAX_CUT, X, y, h.L, workers, split=True)
    print(name, "cuts", info, f"{time.time() - t0:.0f}s", flush=True)
    tag = f"cuts_{name}" + (f"_{part}" if part else "")
    np.savez(od / f"{tag}.npz", X=X, y=y, names=np.array(list(srcs)), eta_split=eta, level=np.array(lvl),
             kmax_cut=KMAX_CUT, U=U)
    wc.write_json(od / f"{tag}_info.json", {**info, "level": list(lvl), "seconds": time.time() - t0, "keys": keys,
                                                  "sources": list(srcs), "points": int(X.size)})


def item_profiles(od, name, workers):
    """Series 60 hull wave profiles at Fn 0.25 and 0.30 (each at its A1 level)."""
    h = hull_of(od, name)
    L = L_of(name)
    out = {}
    for label, pfn, x, z, _ in profile_data(name):
        if abs(pfn - CUT_FN[name]) < 1e-9:
            continue
        U = speed(name, pfn)
        lvl, _, _ = chosen(od, name, pfn)
        src = source(h, name, *lvl, U)
        yy = h.half_breadth(-x * L, np.full_like(x, -1e-6))
        eta, info = bc.evaluate_cuts([src], U, KMAX_CUT, -x * L, yy, h.L, workers, split=False)
        em = eta[0, 0] / L
        out[label] = {"Fn": pfn, "level": list(lvl), **profile_metrics(x, em, z)}
        print(name, label, out[label]["R_A"], flush=True)
    wc.write_json(od / f"profiles_{name}.json", out)


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------

def profile_metrics(x, em, ee):
    bow = x <= -0.40 + 1e-9
    return {"R_A": float(np.sqrt(np.sum(em * em) / np.sum(ee * ee))),
            "E_rms": float(np.sqrt(np.sum((em - ee) ** 2) / np.sum(ee * ee))),
            "bow_crest_ratio": float(np.max(em[bow]) / np.max(ee[bow])) if np.any(bow) else None,
            "model_over_L": em.tolist(), "measured_over_L": ee.tolist(), "x_over_L": x.tolist()}


def pooled_lag(pts, prim, field, win_of, lt):
    lags = np.linspace(-0.5 * lt, 0.5 * lt, 401)
    num = np.zeros(lags.size)
    sa = np.zeros(lags.size)
    sb = 0.0
    for k in prim:
        p = pts[k]
        xm, ee = p["measured_x"], p["measured"]
        sel = bc.window_mask(xm, win_of(k))
        b = ee[sel] - ee[sel].mean()
        sb += float(b @ b)
        _, (xf, ef) = cut_split(p, field[k])
        for i, dl in enumerate(lags):
            s = np.interp(xm[sel] + dl, xf, ef)
            s = s - s.mean()
            num[i] += s @ b
            sa[i] += s @ s
    rho = num / np.sqrt(sa * sb)
    i = int(np.argmax(rho))
    return {"lag_over_lambda_T": float(lags[i] / lt), "rho_0": float(rho[200]), "rho_star": float(rho[i])}


def load_cuts(od, name):
    """The stored cut fields: cuts_H.npz, or cuts_H_full.npz and cuts_H_fore.npz merged."""
    if (od / f"cuts_{name}.npz").exists():
        z = np.load(od / f"cuts_{name}.npz")
        return {k: z[k] for k in z.files}
    a, b = np.load(od / f"cuts_{name}_full.npz"), np.load(od / f"cuts_{name}_fore.npz")
    if not (np.array_equal(a["X"], b["X"]) and np.array_equal(a["level"], b["level"])):
        raise SystemExit(f"{name}: the full and fore cut fields differ in points or level")
    z = {k: a[k] for k in a.files}
    z["names"] = np.concatenate([a["names"], b["names"]])
    z["eta_split"] = np.concatenate([a["eta_split"], b["eta_split"]])
    return z


def has_cuts(od, name):
    return (od / f"cuts_{name}.npz").exists() or ((od / f"cuts_{name}_full.npz").exists()
                                                   and (od / f"cuts_{name}_fore.npz").exists())


def cut_report(od, name, gamma=1.0):
    """The cut measures from the stored fields. gamma != 1: the field of the afterbody factor
    (w9_hulls), eta = eta_fore + gamma (eta_full - eta_fore), per theta_c region (exact: the fields
    are linear in the source strengths)."""
    z = load_cuts(od, name)
    L = L_of(name)
    fn = CUT_FN[name]
    lt = lam_T(fn)
    pts = points(name)
    for label, pfn, x, zz, yy in profile_data(name):
        if abs(pfn - fn) < 1e-9:
            pts[label] = {"x": x, "measured_x": x, "measured": zz, "role": "profile"}
    if name == "series60":
        for zone, (x, yy, zz) in nearfield_data().items():
            pts[f"near_{zone}"] = {"x": x, "measured_x": x, "measured": zz, "role": "near"}
    keys = list(pts)
    names = [str(v) for v in z["names"]]
    eta = {n: bk.unflatten(z["eta_split"][i] / L, pts, keys) for i, n in enumerate(names)}
    if gamma != 1.0:
        eta["full"] = {k: eta["fore"][k] + gamma * (eta["full"][k] - eta["fore"][k]) for k in keys}
    full = {k: eta["full"][k].sum(0) for k in keys}
    fore = {k: eta["fore"][k].sum(0) for k in keys}
    fields = {"model": full, "fore": fore, "aft": {k: full[k] - fore[k] for k in keys},
              "T": {k: eta["full"][k][0] for k in keys}, "D": {k: eta["full"][k][1] for k in keys}}
    prim = [k for k in keys if pts[k].get("role") == "primary"]
    reps = [k for k in keys if pts[k].get("role") == "report"]
    win_of = lambda k: pts[k]["W_w"]                                       # noqa: E731
    rep = {"Fn": fn, "gamma": gamma, "level": z["level"].tolist(), "kmax_cut": float(z["kmax_cut"]), "lambda_T_over_L": lt,
           "W_w": {k: list(pts[k]["W_w"]) for k in prim + reps}, "cuts": {}}
    for k in prim + reps:
        rep["cuts"][k] = {"role": pts[k]["role"]}
        em, fine = cut_split(pts[k], full[k])
        for wname, win in (("W_h", bc.W_H), ("W_w", win_of(k))):
            rep["cuts"][k][wname] = bc.cut_metrics(pts[k]["measured_x"], em, pts[k]["measured"], win, lt, fine)

    def window_parts(field, which, cuts=prim):
        pm, pe = [], []
        for k in cuts:
            em, _ = cut_split(pts[k], field[k])
            xm, ee = pts[k]["measured_x"], pts[k]["measured"]
            sel = bc.window_mask(xm, bc.W_H if which == "W_h" else win_of(k))
            pm.append(em[sel] - em[sel].mean())
            pe.append(ee[sel] - ee[sel].mean())
        return pm, pe

    rep["pooled"] = {}
    for wname in ("W_h", "W_w"):
        rep["pooled"][wname] = bk.pooled(*window_parts(full, wname))
        rep["pooled"][wname].update(pooled_lag(pts, prim, full, (lambda k: bc.W_H) if wname == "W_h" else win_of, lt))
        rep["pooled"][wname]["points"] = int(sum(v.size for v in window_parts(full, wname)[1]))
    pw = rep["pooled"]["W_w"]
    pw["W7_phase_rule_pass"] = bool(abs(pw["lag_over_lambda_T"]) <= 0.10 and pw["rho_star"] >= 0.80)
    rep["raw_means_W_w"] = {k: {"model": rep["cuts"][k]["W_w"]["raw_mean_model"],
                                "measured": rep["cuts"][k]["W_w"]["raw_mean_measured"]} for k in prim}
    pT, pe = window_parts(fields["T"], "W_w")
    pD, _ = window_parts(fields["D"], "W_w")
    if len(prim) > 0:
        try:
            rep["TD_fit_pooled_W_w"] = bc.fit_td(pT, pD, pe)
        except np.linalg.LinAlgError:
            rep["TD_fit_pooled_W_w"] = None
        rep["TD_fit_per_cut"] = {}
        for k in prim:
            try:
                rep["TD_fit_per_cut"][k] = bc.fit_td(window_parts(fields["T"], "W_w", [k])[0],
                                                     window_parts(fields["D"], "W_w", [k])[0],
                                                     window_parts(full, "W_w", [k])[1])
            except np.linalg.LinAlgError:
                rep["TD_fit_per_cut"][k] = None
    rep["D1_cuts_W_w"] = {f: bk.pooled(*window_parts(fields[f], "W_w")) for f in ("fore", "aft")}
    rep["profiles"] = {}
    for k in keys:
        if pts[k].get("role") == "profile":
            rep["profiles"][k] = profile_metrics(pts[k]["x"], full[k], pts[k]["measured"])
        if pts[k].get("role") == "near":
            em, ee = full[k], pts[k]["measured"]
            rep["profiles"][k] = {"R_A": float(np.sqrt(np.sum(em * em) / np.sum(ee * ee))),
                                  "E_rms": float(np.sqrt(np.sum((em - ee) ** 2) / np.sum(ee * ee))), "points": int(em.size)}
    return rep


BOUNDS = {"HS1": (0.69, 1.31), "HD1": (0.68, 1.32), "HJ1": (0.65, 1.35)}


def verdict(value, lo, hi, margin):
    """Met: inside [lo, hi]; a capped or unconverged case is met
    only if it is inside by more than its last refinement change (margin, in the value's units; 0 when
    converged). A miss is decisive when it misses by more than that change."""
    inside = lo <= value <= hi
    dist = min(value - lo, hi - value)
    met = inside and dist > margin
    return {"value": value, "bound": [lo, hi], "met": bool(met), "inside_band": bool(inside),
            "margin_used": margin, "decisive": bool((not inside) and -dist > margin)}


def item_report(od, workers):
    res = load(od / "resistance.json", {})
    rep = {"cases": {}, "meshes": {}, "verdicts": {}}
    for name in wh.HULLS9:
        m = load(od / f"mesh_{name}.json")
        if m:
            rep["meshes"][name] = {k: m[k] for k in ("S2", "S3", "S4", "S5", "X_mid_m", "X_mid_over_Lpp", "P",
                                                     "P_alt_C_PA", "V_aft_m3", "A_M_m2", "C_B_on_Lpp_B_T",
                                                     "self_checks_pass", "T_panel_m") if k in m}
            rep["meshes"][name]["S1"] = {k: m[k]["pass"] for k in ("S1_closed", "S1_wave") if m.get(k)}
            rep["meshes"][name]["D6"] = {k: v for k, v in m["D6"].items() if k != "speeds"}
            rep["meshes"][name]["D6_speeds"] = m["D6"]["speeds"]
            if "P_closed_form" in m:
                rep["meshes"][name]["P_closed_form"] = m["P_closed_form"]
                rep["meshes"][name]["P_closed_form_rel"] = m["P_closed_form_rel"]
    prot = load(od / "protocol.json", {})
    for name, fn in CUT_FN.items():
        if has_cuts(od, name):
            c = cut_report(od, name)
            p = prot.get(f"{name}|{fkey(fn)}")
            c["protocol"] = p
            c["last_change"] = last_change(p) if p else None
            rep["cases"][name] = c
    # resistance comparisons
    cw = {}
    for name, rows in res.items():
        S = wh.HULLS9[name]["S_cw"]
        cw[name] = {}
        for k, d in rows.items():
            e = {"Fn": d["Fn"], "level": d["level"], "protocol": d["protocol"], "capped": d["capped"],
                 "last_change_A1": d["last_change"].get("A1"), "rW": d["rW"], "transverse_share": d["transverse_share"],
                 "D1_X_mid": {kk: v for kk, v in d["D1_X_mid"].items() if not kk.endswith("_N")}, "K7_rel": d["K7_rel"],
                 "theta_grid_check": d["R_theta_grid_check"]}
            if S:
                e["CW_model"] = d["rW"] / S
            cw[name][k] = e
    rep["resistance"] = cw
    # data comparisons
    comp = {}
    if "kcs" in res:
        comp["kcs"] = []
        for m in bc.read_cw_measured():
            d = res["kcs"].get(fkey(m["Fn"]))
            if not d:
                continue
            c = 1.264 if not m["fixed"] else 1.0
            cwm = d["rW"] / m["S_over_L2"]
            e = {"source": m["source"], "Fn": m["Fn"], "S_over_L2": m["S_over_L2"], "CW_model": cwm, "CW_meas": m["CW"],
                 "band": m["CW_band"], "CR": m["CR"], "c": c}
            if m["CW_band"][0] > 0:
                e["rho_W"] = cwm / m["CW"]
                e["sqrt_rho_W"] = math.sqrt(e["rho_W"])
                e["band_rule"] = [0.70 * m["CW_band"][0] / c, 1.30 * m["CW_band"][1]]
                e["band_rule_met"] = e["band_rule"][0] <= cwm <= e["band_rule"][1]
            else:
                e["CR_bound_met"] = cwm <= m["CR"]
            comp["kcs"].append(e)
    if "dtmb5415" in res:
        d = res["dtmb5415"][fkey(0.28)]
        cwm = d["rW"] / 0.1486
        comp["dtmb5415"] = {"Fn": 0.28, "CW_model": cwm, "band": [0.777e-3, 1.059e-3], "central": 0.918e-3, "CR": 1.350e-3,
                            "rho_W": cwm / 0.918e-3, "sqrt_rho_W": math.sqrt(cwm / 0.918e-3),
                            "band_rule": [0.70 * 0.777e-3, 1.30 * 1.059e-3],
                            "band_rule_met": 0.70 * 0.777e-3 <= cwm <= 1.30 * 1.059e-3}
    if "series60" in res:
        rows = []
        for e in s60_dtnsrdc():
            d = res["series60"].get(fkey(e["Fn_Lpp"]))
            if not d:
                continue
            cwm = d["rW"] / 0.1705
            r = {"Fn_WL": e["Fn_WL"], "Fn_Lpp": e["Fn_Lpp"], "CW_model": cwm, "capped": d["capped"],
                 "last_change_A1": d["last_change"].get("A1"),
                 "fixed_CW": e.get("fixed_CW_wave_pattern_e3"), "free_CW": e.get("free_CW_wave_pattern_e3"),
                 "fixed_CR": e.get("fixed_CR_e3"), "free_CR": e.get("free_CR_e3")}
            if r["fixed_CW"]:
                r["rho_W"] = cwm / r["fixed_CW"]
                r["sqrt_rho_W"] = math.sqrt(r["rho_W"])
                r["HS2_bound"] = [0.56 * r["fixed_CW"], 1.56 * r["fixed_CW"]]
            rows.append(r)
        iihr = []
        for e in s60_iihr_resistance():
            d = res["series60"].get(fkey(e["Fn"]))
            if d:
                cwm = d["rW"] / 0.1705
                iihr.append({"Fn": e["Fn"], "CW_model": cwm, "CR": e["CR"], "CW_model_over_CR": cwm / e["CR"],
                             "capped": d["capped"]})
        comp["series60"] = {"dtnsrdc": rows, "iihr": iihr}
    if "jbc" in res:
        d = res["jbc"][fkey(0.142)]
        cwm = d["rW"] / 0.2494
        comp["jbc"] = {"CW_model": cwm, "CR_bound": 1.1303e-3, "CW_model_over_CR": cwm / 1.1303e-3}
    if "wigley" in res:
        kang = read_csv(BENCH.parent / "wigley_cw_kang1982.csv")
        calc = [(float(r["Fn"]), 1e-3 * float(r["C_e3"])) for r in kang if r["kind"] == "calc"]
        env = {}
        for r in kang:
            if r["kind"].startswith("env"):
                env.setdefault(round(float(r["Fn"]), 3), {})[r["kind"]] = 1e-3 * float(r["C_e3"])
        rows = []
        for k, d in sorted(res["wigley"].items()):
            fn = d["Fn"]
            cwm = d["rW"] / 0.1488
            r = {"Fn": fn, "CW_model": cwm}
            exact = [c for f, c in calc if abs(f - fn) < 1e-6]
            if exact:
                r["kang_michell"] = exact[0]
                r["rel_kang"] = cwm / exact[0] - 1
                r["within_2pct"] = abs(r["rel_kang"]) <= 0.02
            else:
                fs = np.array([f for f, _ in calc]); cs = np.array([c for _, c in calc])
                if fs.min() <= fn <= fs.max():
                    r["kang_interpolated_indicative"] = float(np.interp(fn, fs, cs))
            e = env.get(round(fn, 3))
            if e:
                r["envelope"] = [e["env_low"], e["env_high"]]
                r["in_envelope"] = e["env_low"] <= cwm <= e["env_high"]
            rows.append(r)
        comp["wigley"] = rows
    if "kvlcc2" in res:
        d = res["kvlcc2"][fkey(0.142)]
        comp["kvlcc2"] = {"CW_model_SIMMAN_S": d["rW"] / (27194.0 / 320.0**2), "rW": d["rW"]}
    rep["comparisons"] = comp
    # verdicts as the thin-ship baseline reference line
    V = {}
    for tid, name in (("HS1", "series60"), ("HD1", "dtmb5415"), ("HJ1", "jbc")):
        c = rep["cases"].get(name)
        if not c:
            continue
        ra = c["pooled"]["W_w"]["R_A"]
        p = c["protocol"] or {}
        margin = ra * c["last_change"].get("A2", 0.0) if (p and capped_of(p)[0]) else 0.0
        V[tid] = verdict(ra, *BOUNDS[tid], margin)
    if "series60" in comp:
        hs2 = []
        for r in comp["series60"]["dtnsrdc"]:
            if any(abs(r["Fn_WL"] - f) < 1e-9 for f in HS2_FN_WL):
                margin = r["CW_model"] * (r["last_change_A1"] or 0.0) if r["capped"] else 0.0
                v = verdict(r["CW_model"], *r["HS2_bound"], margin)
                v["Fn_WL"] = r["Fn_WL"]
                hs2.append(v)
        V["HS2"] = {"points": hs2, "met": bool(hs2) and all(v["met"] for v in hs2),
                    "decisive": any(v["decisive"] for v in hs2)}
    rep["verdicts"] = V
    rep["held_out_met"] = sum(1 for v in V.values() if v.get("met"))
    # KCS against the Kelvin benchmark's run r1
    r1 = bc.OUTPUT_ROOT / "r1"
    if (r1 / "report.json").exists() and "kcs" in rep["cases"]:
        w5 = load(r1 / "report.json")
        w5r = load(r1 / "resistance.json")["kcs"]["0.260"]
        ra9 = rep["cases"]["kcs"]["pooled"]["W_w"]["R_A"]
        cw9 = res["kcs"][fkey(0.26)]["rW"] / 0.1781
        cw5 = [m for m in w5r["measured"] if m["source"].startswith("G2000")][0]["CW_model"]
        rep["kcs_vs_w5_r1"] = {"R_A_w9": ra9, "R_A_w5": w5["pooled"]["W_w"]["R_A"],
                               "R_A_rel": ra9 / w5["pooled"]["W_w"]["R_A"] - 1, "CW_w9": cw9, "CW_w5": cw5,
                               "CW_rel": cw9 / cw5 - 1, "level_w9": rep["cases"]["kcs"]["level"], "level_w5": w5["level"],
                               "within_0p1pct": abs(ra9 / w5["pooled"]["W_w"]["R_A"] - 1) <= 1e-3 and abs(cw9 / cw5 - 1) <= 1e-3}
    wc.write_json(od / "report.json", rep)
    write_markdown(od, rep)
    print(json.dumps({"verdicts": V, "kcs_vs_w5_r1": rep.get("kcs_vs_w5_r1")}, indent=1, default=str), flush=True)


def write_markdown(od, rep):
    f = wc.fmt
    lines = ["# Thin-ship baseline: tables", ""]
    rows = []
    for tid, v in rep["verdicts"].items():
        if tid == "HS2":
            for p in v["points"]:
                rows.append([f"HS2 Fn_WL {p['Fn_WL']:.2f}", f"{1e3 * p['bound'][0]:.3f}-{1e3 * p['bound'][1]:.3f} e-3",
                             f"{1e3 * p['value']:.3f} e-3", "met" if p["met"] else "missed", str(p["decisive"])])
        else:
            rows.append([tid, f"{v['bound'][0]:.2f}-{v['bound'][1]:.2f}", f(v["value"]), "met" if v["met"] else "missed",
                         str(v["decisive"])])
    lines += [wc.markdown_table(["target", "bound", "thin-ship baseline", "verdict", "decisive"], rows), ""]
    rows = []
    for name, c in rep["cases"].items():
        p = c["pooled"]
        rows.append([name, f"{c['Fn']:.3f}", str(c["level"]), str(capped_of(c["protocol"]) if c["protocol"] else None),
                     f(p["W_w"]["R_A"]), f(p["W_w"]["E_rms"]), f(p["W_w"]["R_pk"]), f(p["W_w"]["lag_over_lambda_T"]),
                     f(p["W_w"]["rho_0"]), f(p["W_w"]["rho_star"]), f(p["W_h"]["R_A"]),
                     f((c.get("TD_fit_pooled_W_w") or {}).get("R_T")), f((c.get("TD_fit_pooled_W_w") or {}).get("R_D")),
                     f(c["D1_cuts_W_w"]["fore"]["R_A"]), f(c["D1_cuts_W_w"]["aft"]["R_A"])])
    lines += [wc.markdown_table(["hull", "Fn", "level", "capped", "R_A W_w", "E_rms", "R_pk", "lag/lam_T", "rho_0", "rho*",
                                 "R_A W_h", "R_T", "R_D", "R_A fore", "R_A aft"], rows), ""]
    rows = []
    for name, c in rep["cases"].items():
        for k, v in c["cuts"].items():
            for w in ("W_h", "W_w"):
                rows.append([name, k, v["role"], w, f(v[w]["R_A"]), f(v[w]["E_rms"]), f(v[w]["R_pk"]),
                             f(v[w].get("lag_over_lambda_T")), f(v[w].get("rho_star")), str(v[w]["points"])])
    lines += [wc.markdown_table(["hull", "cut", "role", "window", "R_A", "E_rms", "R_pk", "lag", "rho*", "points"], rows), ""]
    rows = []
    for name, m in rep["meshes"].items():
        rows.append([name, f(m["P"], 4), f(m["P_alt_C_PA"], 4), f(m["X_mid_over_Lpp"], 4), f(m["S2"]["rel"]), f(m["S3"]["rel"]),
                     f(m["S4"]["rel"]), f(m["S5"]["rel"]), str(m["S1"]), f(m["D6"]["rms_dYdx"], 4), f(m["D6"]["A_T_over_A_M"])])
    lines += [wc.markdown_table(["hull", "P", "P_alt", "X_mid/L", "S2", "S3", "S4", "S5", "S1", "rms dY/dX (all)", "A_T/A_M"], rows), ""]
    rows = []
    for name, rr in rep["resistance"].items():
        for k, e in rr.items():
            d1 = e["D1_X_mid"]
            rows.append([name, f"{e['Fn']:.4f}", str(e["level"]), e["protocol"], str(e["capped"]), f(e.get("last_change_A1")),
                         f(1e3 * e["CW_model"]) if "CW_model" in e else "n/a", f(e["transverse_share"]), f(d1["R_ff"]),
                         f(d1["R_aa"]), f(d1["R_fa"]), f(e["K7_rel"])])
    lines += [wc.markdown_table(["hull", "Fn", "level", "protocol", "capped", "last A1", "1e3 C_W model", "transverse share",
                                 "R_ff/R", "R_aa/R", "R_fa/R", "K7"], rows), ""]
    (od / "report.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 worker processes (shared machine)")
    od = run_dir(a.run)
    od.mkdir(parents=True, exist_ok=True)
    for it in a.items:
        t0 = time.time()
        if it == "report":
            item_report(od, a.workers)
        else:
            stage, name, *part = it.split(":")
            if part:
                globals()[f"item_{stage}"](od, name, a.workers, part[0])
            else:
                globals()[f"item_{stage}"](od, name, a.workers)
        print(f"== {it} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
