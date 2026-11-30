# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kelvin benchmark, report only.

    mesh       the KCS and KVLCC2 meshes from the offsets, S1-S4, LCB, wetted area, bulb boxes,
               and the exact-jump validity and transom table (D6)
    farfield   R_W (A1) at every panel level (N_x 64-1024, N_z 16-128) and Froude number (k_max unlimited);
               the A1-only halving protocol at each Froude number
    protocol   the convergence protocol with A1 and A2 (three primary cuts over W_h and W_w) at K1 (KCS Fn 0.26)
               and V1 (KVLCC2 Fn 0.142)
    resistance the model r_W, C_W, K7, transverse shares and D1-D5 resistance parts at the chosen levels;
               the measured comparison
    validate   the cut evaluator against kelvin_spectral.evaluate, and the alpha split against the theta split
               of kelvin_green.steady_eta
    cuts:main  K1: eta on the primary and report cuts and the hull profile for the full source (split at
               theta_c), its unsplit check and the band check
    cuts:diag  K1: the same points for the fore half, the bulb, the stern counter and the D5 layer
    kvlcc2     V1: the cuts with the closure against option (a) alone, the fore half and the bulb (model only)
    report     metrics and tables (report.json, report.md) from the stored fields

    python benchmark_kelvin.py --run RUN --items mesh farfield protocol:kcs protocol:kvlcc2 resistance validate cuts:main cuts:diag kvlcc2 report

Outputs: examples/simulation/scenarios/maritime/wake-sar/data/output/w5-kelvin-benchmark/RUN/. The probe evaluation uses the
spectral evaluator (kelvin_spectral's steady kernel) at a finite k_max (--kmax-cut, default pi/0.5): the
"unlimited" band is kept for every resistance quantity, where it is exact and cheap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time

import benchmark_common as bc
import kelvin_a8 as ka8
import numpy as np
import w0_common as wc

NX = (64, 128, 256, 512, 1024)
NZ = (16, 32, 64, 128)
BOUNDS = {"A1": 0.01, "A2": 0.02}
K1 = ("kcs", 0.26)
V1 = ("kvlcc2", 0.142)


def run_dir(run):
    return bc.OUTPUT_ROOT / run


def load_json(path):
    return json.loads(path.read_text())


def hull_of(out_dir, name):
    return wc.obj_hull(name, out_dir / "cache")


def ref_speed(name):
    return bc.speed(name, K1[1] if name == "kcs" else V1[1])


def source(h, name, nx, nz, U, closure=True):
    """The exact-jump source (exact sheets) at speed U, built once per level at the reference speed."""
    base = wc.panels_a8(h, nx, nz, ref_speed(name), closure=closure)
    return bc.at_speed(base, U) if closure else base


def rw_norm(name, U):
    return 0.5 * wc.RHO * U * U * bc.HULLS[name]["L_pp"] ** 2


def fn_key(fn):
    return f"{fn:.3f}"


# --------------------------------------------------------------------------------------------
# mesh

def item_mesh(out_dir, workers):
    out = {}
    for name in ("kcs", "kvlcc2"):
        hp = bc.HULLS[name]
        t0 = time.time()
        V, F, info = bc.build_mesh(name)
        path = bc.mesh_path(name)
        bc.write_obj(path, V, F)
        cache = out_dir / "cache" / f"hull_{name}.npz"
        if cache.exists():
            cache.unlink()
        s1, vol, cen = bc.mesh_checks(V, F, hp["L_pp"])
        h = hull_of(out_dir, name)
        L_wl = wc.waterline_length(h)
        d = {"mesh": str(path.relative_to(wc.REPOSITORY_ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             **info, "S1": s1,
             "S2": {"volume_m3": vol, "published_m3": hp["volume"], "rel": vol / hp["volume"] - 1,
                    "pass": abs(vol / hp["volume"] - 1) <= 0.01,
                    "offsets_integral_m3": hp["volume_offsets"], "rel_offsets": vol / hp["volume_offsets"] - 1},
             "S3": {"L_wl_m": L_wl, "published_m": hp["L_wl"], "rel": L_wl / hp["L_wl"] - 1,
                    "pass": abs(L_wl / hp["L_wl"] - 1) <= 0.01},
             "S4": {"B_m": h.B, "published_m": hp["B"], "rel": h.B / hp["B"] - 1, "pass": abs(h.B / hp["B"] - 1) <= 0.01},
             "LCB_pct_Lpp": 100.0 * cen[0] / hp["L_pp"], "LCB_published_pct": hp["lcb_pct"],
             "wetted_area_m2": h.wetted_area, "wetted_published_m2": hp["S_pub"],
             "panel_x_range_m": [h.x_min, h.x_max], "T_m": h.T,
             "Fn_wl_over_Fn": math.sqrt(hp["L_pp"] / L_wl), "bulb_box_rule": bc.necked_box(name)}
        d["self_checks_pass"] = bool(s1["pass"] and d["S2"]["pass"] and d["S3"]["pass"] and d["S4"]["pass"])
        speeds = [bc.speed(name, fn) for fn in hp["Fn"]]
        d["validity_D6"] = ka8.validity_of(h, speeds, L_ref=hp["L_pp"])
        d["seconds"] = time.time() - t0
        out[name] = d
        print(name, {k: v for k, v in d.items() if k not in ("validity_D6",)}, flush=True)
        print("  D6", {k: v for k, v in d["validity_D6"].items() if k != "speeds"}, flush=True)
    ref = wc.OUTPUT_ROOT / "a8" / "a8_validity.json"
    if ref.exists():
        out["fdr_review_W0"] = load_json(ref).get("fdr")      # the review hull's validity row
    wc.write_json(out_dir / "mesh.json", out)
    if not all(out[n]["self_checks_pass"] for n in ("kcs", "kvlcc2")):
        raise SystemExit("a mesh self-check failed: the comparison stops for that hull")


# --------------------------------------------------------------------------------------------
# far field levels and the A1 protocol

def item_farfield(out_dir, workers):
    out = {}
    for name in ("kcs", "kvlcc2"):
        h = hull_of(out_dir, name)
        fns = bc.HULLS[name]["Fn"]
        lv = {fn_key(fn): {} for fn in fns}
        t0 = time.time()
        for nx in NX:
            for nz in NZ:
                base = wc.panels_a8(h, nx, nz, ref_speed(name))
                for fn in fns:
                    U = bc.speed(name, fn)
                    R = wc.resistance_theta(wc.far_field(bc.at_speed(base, U), U, math.inf, n_panels=800))
                    lv[fn_key(fn)][f"{nx}x{nz}"] = R
                print(name, nx, nz, f"{time.time() - t0:.0f}s",
                      {k: f"{v[f'{nx}x{nz}'] / rw_norm(name, bc.speed(name, float(k))):.4e}" for k, v in lv.items()}, flush=True)
                wc._A8_CACHE.clear()
        chosen = {}
        for fn in fns:
            levels = lv[fn_key(fn)]
            res = halving(lambda a, b: {"A1": abs(levels[f"{a[0]}x{a[1]}"] - levels[f"{b[0]}x{b[1]}"])
                                        / abs(levels[f"{b[0]}x{b[1]}"])})
            chosen[fn_key(fn)] = res
            print(name, fn, "A1 protocol", res["chosen"], "capped" if res["capped"] else "", flush=True)
        out[name] = {"levels_R_N": lv, "A1_protocol": chosen, "seconds": time.time() - t0}
    wc.write_json(out_dir / "farfield.json", out)


def halving(change, nx=64, nz=16):
    """Halve dx, then dz, until every change between a level and its half is <= half its bound;
    keep the coarser of the final pair. Capped when a needed halving would pass (1024, 128)."""
    history, capped = [], {"x": False, "z": False}

    def ok(ch):
        return all(v <= 0.5 * BOUNDS[k] for k, v in ch.items())

    for _ in range(12):
        moved = False
        while True:
            if 2 * nx > NX[-1]:
                capped["x"] = bool(history) and history[-1]["to"][0] == nx and not history[-1]["ok"]
                break
            ch = change((nx, nz), (2 * nx, nz))
            history.append({"from": [nx, nz], "to": [2 * nx, nz], "change": ch, "ok": ok(ch)})
            if ok(ch):
                break
            nx *= 2
            moved = True
        while True:
            if 2 * nz > NZ[-1]:
                capped["z"] = bool(history) and history[-1]["to"][1] == nz and not history[-1]["ok"]
                break
            ch = change((nx, nz), (nx, 2 * nz))
            history.append({"from": [nx, nz], "to": [nx, 2 * nz], "change": ch, "ok": ok(ch)})
            if ok(ch):
                break
            nz *= 2
            moved = True
        if not moved:
            break
    return {"chosen": [nx, nz], "capped": capped["x"] or capped["z"], "capped_axes": capped, "history": history}


def dominant_change(h, name, U, a, b):
    """Where the change between two levels sits (as kelvin_a8 T4): Kochin contribution per x-bin and row at theta
    = 0, theta_c and 1.2 rad, differenced between the levels (64 bins)."""
    k0 = wc.G / U**2
    sa, sb = source(h, name, *a, U), source(h, name, *b, U)
    rows = sorted(set(sa.z.tolist()) | set(sb.z.tolist()))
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
    del rows
    return best


# --------------------------------------------------------------------------------------------
# points

def kcs_points():
    """Primary cuts on a 4x finer grid over x/L in [-0.85, 2.75] (the measured points are every 4th),
    the report cut at the measured points of W_h and W_w, and the hull profile."""
    x, cuts = bc.read_cuts()
    i0 = int(np.nonzero(x >= -0.85)[0][0])
    i1 = int(np.nonzero(x <= 2.75)[0][-1])
    xf = np.linspace(x[i0], x[i1], 4 * (i1 - i0) + 1)
    xm = xf[::4]
    pts = {}
    for yc in bc.PRIMARY_CUTS:
        pts[f"y={yc:.4f}"] = {"x": xf, "y": np.full_like(xf, yc), "measured_x": xm,
                              "measured": cuts[yc][i0:i1 + 1], "fine": True}
    sel = (x >= bc.W_H[0] - 1e-9) & (x <= bc.W_W[1] + 1e-9)
    pts[f"y={bc.REPORT_CUT:.4f}"] = {"x": x[sel], "y": np.full(int(sel.sum()), bc.REPORT_CUT), "measured_x": x[sel],
                                     "measured": cuts[bc.REPORT_CUT][sel], "fine": False}
    hx, hh, hy, src = bc.read_hull_profile()
    if hy is None:
        raise SystemExit(f"hull profile half-breadths: {src}")
    pts["hull_profile"] = {"x": hx, "y": hy, "measured_x": hx, "measured": hh, "fine": False, "y_source": src}
    return pts


def flatten(pts, L, keys=None):
    keys = keys or list(pts)
    X = np.concatenate([-pts[k]["x"] * L for k in keys])
    y = np.concatenate([pts[k]["y"] * L for k in keys])
    return X, y, keys


def unflatten(arr, pts, keys):
    out, s = {}, 0
    for k in keys:
        n = pts[k]["x"].size
        out[k] = arr[..., s:s + n]
        s += n
    return out


def primary_window_points(pts):
    """The measured points of the primary cuts inside W_h or W_w (the A2 points)."""
    sub = {}
    for yc in bc.PRIMARY_CUTS:
        p = pts[f"y={yc:.4f}"]
        xm = p["measured_x"]
        sel = bc.window_mask(xm, bc.W_H) | bc.window_mask(xm, bc.W_W)
        sub[f"y={yc:.4f}"] = {"x": xm[sel], "y": np.full(int(sel.sum()), yc)}
    return sub


# --------------------------------------------------------------------------------------------
# protocol with A2

def item_protocol(out_dir, workers, kmax_cut, hulls=("kcs", "kvlcc2")):
    far = load_json(out_dir / "farfield.json")
    pts = kcs_points()
    a2pts = primary_window_points(pts)
    path = out_dir / "protocol.json"
    out = load_json(path) if path.exists() else {}
    for name, fn in [c for c in (K1, V1) if c[0] in hulls]:
        h = hull_of(out_dir, name)
        L = bc.HULLS[name]["L_pp"]
        U = bc.speed(name, fn)
        levels = far[name]["levels_R_N"][fn_key(fn)]
        X, y, keys = flatten(a2pts, L)
        # A2 fields per level, kept on disk so that a stage stopped by the 10-minute limit resumes
        store = out_dir / f"protocol_levels_{name}.npz"
        cache = {}
        if store.exists():
            with np.load(store) as z:
                cache = {tuple(int(v) for v in k.split("x")): unflatten(z[k], a2pts, keys) for k in z.files}
        t0 = time.time()

        def cuts_at(level):
            if level not in cache:
                s = source(h, name, *level, U)
                eta, _ = bc.evaluate_cuts([s], U, kmax_cut, X, y, h.L, workers, split=False)
                cache[level] = unflatten(eta[0, 0], a2pts, keys)
                wc._A8_CACHE.clear()
                np.savez(store, **{f"{a}x{b}": np.concatenate([v[k] for k in keys]) for (a, b), v in cache.items()})
                print(name, fn, "cuts", level, f"{time.time() - t0:.0f}s", flush=True)
            return cache[level]

        def change(a, b):
            ch = {"A1": abs(levels[f"{a[0]}x{a[1]}"] - levels[f"{b[0]}x{b[1]}"]) / abs(levels[f"{b[0]}x{b[1]}"])}
            ca, cb = cuts_at(a), cuts_at(b)
            ch["A2"] = max(float(np.linalg.norm(ca[k] - cb[k]) / np.linalg.norm(cb[k])) for k in keys)
            print(name, fn, a, "->", b, ch, flush=True)
            return ch

        res = halving(change)
        if res["capped"]:
            last = res["history"][-1]
            res["dominant_change"] = dominant_change(h, name, U, tuple(last["from"]), tuple(last["to"]))
        res["kmax_cut"] = kmax_cut
        res["seconds"] = time.time() - t0
        out[f"{name}|{fn_key(fn)}"] = res
        print(name, fn, "chosen", res["chosen"], "capped" if res["capped"] else "", f"{res['seconds']:.0f}s", flush=True)
        wc.write_json(path, out)


def chosen_level(out_dir, name, fn):
    prot = out_dir / "protocol.json"
    if prot.exists():
        p = load_json(prot).get(f"{name}|{fn_key(fn)}")
        if p:
            return tuple(p["chosen"])
    return tuple(load_json(out_dir / "farfield.json")[name]["A1_protocol"][fn_key(fn)]["chosen"])


# --------------------------------------------------------------------------------------------
# resistance and its decompositions

def decompose(h, name, src, U, extra=None):
    """R parts of one source at speed U on the cusp-split theta grid."""
    k0 = wc.G / U**2
    tmax = wc.theta_max_of(k0, math.inf, src.dz / 2)
    th, w = bc.split_theta_grid(tmax)
    reg = bc.regions(name)
    H = {"full": bc.kochin_theta(src, U, th)}
    for k, f in reg.items():
        H[k] = bc.kochin_theta(bc.subset(src, f), U, th)
    H["aft"] = H["full"] - H["fore"]
    for k, v in (extra or {}).items():
        H[k] = bc.kochin_theta(v, U, th)
    parts, c, T = bc.resistance_parts(H, U, th, w)
    R = parts["full"]["R"]
    RT = parts["full"]["R_transverse"]
    d = {"R_N": R, "rW": R / rw_norm(name, U), "transverse_share": parts["full"]["transverse_share"],
         "R_theta_grid_check": wc.resistance_theta(wc.far_field(src, U, math.inf, n_panels=800)) / R - 1}
    fa, faT = bc.interference(H["fore"], H["aft"], c, T)
    d["D1"] = {"R_ff": parts["fore"]["R"] / R, "R_aa": parts["aft"]["R"] / R, "R_fa": fa / R,
               "sum_check": (parts["fore"]["R"] + parts["aft"]["R"] + fa) / R - 1,
               "transverse_share_fore": parts["fore"]["transverse_share"],
               "transverse_share_aft": parts["aft"]["transverse_share"],
               "transverse_share_interference": faT / fa if fa else None,
               "R_ff_N": parts["fore"]["R"], "R_aa_N": parts["aft"]["R"], "R_fa_N": fa}
    for k in [r for r in ("bulb", "counter") if r in H]:
        rest = H["full"] - H[k]
        ir, irT = bc.interference(H[k], rest, c, T)
        rr = parts.get(k)
        d["D2" if k == "bulb" else "D3"] = {
            "R_alone": rr["R"] / R, "R_interference_with_rest": ir / R, "R_carried": (rr["R"] + ir) / R,
            "transverse_energy_alone": rr["R_transverse"] / RT, "transverse_energy_interference": irT / RT,
            "transverse_energy_carried": (rr["R_transverse"] + irT) / RT,
            "rW_without": float((np.abs(rest) ** 2 * c).sum()) / rw_norm(name, U)}
    for k in (extra or {}):
        tot = H["full"] + H[k]
        d[f"rW_with_{k}"] = float((np.abs(tot) ** 2 * c).sum()) / rw_norm(name, U)
    return d


def item_resistance(out_dir, workers):
    meas = bc.read_cw_measured()
    mesh = load_json(out_dir / "mesh.json")
    out = {}
    for name in ("kcs", "kvlcc2"):
        h = hull_of(out_dir, name)
        hp = bc.HULLS[name]
        L_wl = mesh[name]["S3"]["L_wl_m"]
        rows = {}
        for fn in hp["Fn"]:
            t0 = time.time()
            U = bc.speed(name, fn)
            lvl = chosen_level(out_dir, name, fn)
            src = source(h, name, *lvl, U)
            extra = {}
            if name == "kcs":
                extra["D5_layer"] = bc.layer_source(h, src, hp["Re"], hp["L_pp"], U)
            d = decompose(h, name, src, U, extra)
            d["level"] = list(lvl)
            d["Fn"] = fn
            d["Fn_wl"] = U / math.sqrt(wc.G * L_wl)
            d["U_mps"] = U
            d["K7_rel"] = abs(wc.resistance_michell(src, U, math.inf, n_panels=800) - d["R_N"]) / d["R_N"]
            if name == "kvlcc2":
                sa = source(h, name, *lvl, U, closure=False)
                d["R_step_only_over_R_closure"] = wc.resistance_theta(wc.far_field(sa, U, math.inf, n_panels=800)) / d["R_N"]
            if name == "kcs":
                d["measured"] = []
                for m in meas:
                    if abs(m["Fn"] - fn) > 1e-9:
                        continue
                    S = m["S_over_L2"]
                    e = {"source": m["source"], "fixed": m["fixed"], "S_over_L2": S, "CW_model": d["rW"] / S,
                         "CW_meas": m["CW"], "CW_band": m["CW_band"], "CR_bound": m["CR"],
                         "rW_meas": m["CW"] * S, "rW_band": [b * S for b in m["CW_band"]], "rW_bound": m["CR"] * S,
                         "sinkage_cm_model": m.get("sinkage_cm_model"), "trim_deg_bow_up": m.get("trim_deg_bow_up")}
                    if m["CW_band"][0] > 0:
                        e["rho_W"] = d["rW"] / e["rW_meas"]
                        e["rho_W_range"] = [d["rW"] / e["rW_band"][1], d["rW"] / e["rW_band"][0]]
                        e["sqrt_rho_W"] = math.sqrt(e["rho_W"])
                        e["sqrt_rho_W_range"] = [math.sqrt(v) for v in e["rho_W_range"]]
                        # D4 (gamma on the aft sources) and D5 at this point
                        D1 = d["D1"]
                        g = {}
                        for gam in (1.0, 0.8, 0.6, 0.4):
                            rg = (D1["R_ff_N"] + gam * D1["R_fa_N"] + gam * gam * D1["R_aa_N"]) / rw_norm(name, U)
                            g[f"{gam:.1f}"] = {"rW": rg, "rho_W": rg / e["rW_meas"], "sqrt_rho_W": math.sqrt(rg / e["rW_meas"])}
                        e["D4"] = g
                        e["gamma_W"] = gamma_for(D1, e["rW_meas"] * rw_norm(name, U))
                        e["gamma_W_band"] = [gamma_for(D1, b * rw_norm(name, U)) for b in e["rW_band"]]
                        e["D5_rho_W"] = d["rW_with_D5_layer"] / e["rW_meas"]
                    else:
                        e["within_band"] = m["CW_band"][0] <= e["CW_model"] <= m["CW_band"][1]
                        e["below_bound"] = d["rW"] <= e["rW_bound"]
                        e["rW_model_over_bound"] = d["rW"] / e["rW_bound"]
                    d["measured"].append(e)
            d["seconds"] = time.time() - t0
            rows[fn_key(fn)] = d
            wc._A8_CACHE.clear()
            print(name, fn, lvl, f"rW {d['rW']:.4e}", f"T {d['transverse_share']:.3f}",
                  {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d["D1"].items() if not k.endswith("_N")},
                  f"{d['seconds']:.0f}s", flush=True)
        out[name] = rows
    wc.write_json(out_dir / "resistance.json", out)


def smallest_root(a, b, c):
    """The smallest root gamma >= 0 of a gamma^2 + b gamma + c = 0, or None."""
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    roots = sorted(r for r in ((-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)) if r >= 0)
    return float(roots[0]) if roots else None


def gamma_for(D1, R_target):
    """gamma >= 0 with R_ff + gamma R_fa + gamma^2 R_aa = R_target (the smallest such root), or None."""
    return smallest_root(D1["R_aa_N"], D1["R_fa_N"], D1["R_ff_N"] - R_target)


# --------------------------------------------------------------------------------------------
# evaluator checks

def item_validate(out_dir, workers):
    import kelvin_green as kg
    import kelvin_spectral as ksp
    h = hull_of(out_dir, "kcs")
    U = bc.speed("kcs", 0.26)
    L = 230.0
    X = np.array([-0.6, -1.0, -1.5, -2.0, -2.5, 0.3, -0.2]) * L
    y = np.array([0.0741, 0.1509, 0.4224, 0.0741, 0.1509, 0.2, 0.0741]) * L
    out = {}
    kmax = math.pi / 2
    s = wc.panels_a8(h, 128, 32, U)
    ref, info = ksp.evaluate(s, U, kmax, X, y, {"kind": "steady"}, outputs=("eta",), workers=workers)
    mine, _ = bc.evaluate_cuts([s], U, kmax, X, y, h.L, workers, split=False)
    split, _ = bc.evaluate_cuts([s], U, kmax, X, y, h.L, workers, split=True)
    sc = np.max(np.abs(ref["eta"]))
    out["vs_kelvin_spectral"] = {"source": "exact-jump 128x32", "kmax": kmax, "max_rel": float(np.max(np.abs(mine[0, 0] - ref["eta"])) / sc),
                                 "split_sum_max_rel": float(np.max(np.abs(split[0].sum(0) - ref["eta"])) / sc), **info}
    print("validate spectral", out["vs_kelvin_spectral"], flush=True)
    # alpha split against the theta split of steady_eta (panels 32 x 8 as point sources)
    p = wc.panels(h, 32, 8)
    xp, zp, mp = p.flat(U)
    Xs, ys = X[:4], y[:4]
    spec, _ = bc.evaluate_cuts([p], U, kmax, Xs, ys, h.L, workers, split=True)
    full = kg.steady_eta(Xs, ys, xp, zp, mp, U, kmax, workers=workers)
    nT = 4000
    e = np.linspace(-bc.THETA_C, bc.THETA_C, nT + 1)
    gx, gw = np.polynomial.legendre.leggauss(12)
    a, b = e[:-1, None], e[1:, None]
    nodes = ((0.5 * (b - a) * (gx + 1) + a).ravel(), (0.5 * (b - a) * gw).ravel())
    etaT = kg.steady_eta(Xs, ys, xp, zp, mp, U, kmax, nodes=nodes, workers=workers)
    sc = np.max(np.abs(full))
    out["alpha_vs_theta_split"] = {"source": "panels 32x8", "kmax": kmax,
                                   "full_max_rel": float(np.max(np.abs(spec[0].sum(0) - full)) / sc),
                                   "T_max_rel": float(np.max(np.abs(spec[0, 0] - etaT)) / sc),
                                   "D_max_rel": float(np.max(np.abs(spec[0, 1] - (full - etaT))) / sc)}
    print("validate split", out["alpha_vs_theta_split"], flush=True)
    wc.write_json(out_dir / "validate.json", out)


# --------------------------------------------------------------------------------------------
# K1 cuts

def item_cuts(out_dir, workers, kmax_cut, band_check, part):
    """part "main": the full source (alpha split at theta_c), the unsplit check and the band check;
    part "diag": the fore half, the bulb, the stern counter and the D5 layer. Two calls keep each within
    the 10-minute limit."""
    name, fn = K1
    h = hull_of(out_dir, name)
    hp = bc.HULLS[name]
    L = hp["L_pp"]
    U = bc.speed(name, fn)
    lvl = chosen_level(out_dir, name, fn)
    src = source(h, name, *lvl, U)
    reg = bc.regions(name)
    if part == "main":
        srcs = {"full": src}
    else:
        srcs = {"fore": bc.subset(src, reg["fore"]), "bulb": bc.subset(src, reg["bulb"]),
                "counter": bc.subset(src, reg["counter"]), "D5_layer": bc.layer_source(h, src, hp["Re"], L, U)}
    pts = kcs_points()
    X, y, keys = flatten(pts, L)
    t0 = time.time()
    eta, info = bc.evaluate_cuts(list(srcs.values()), U, kmax_cut, X, y, h.L, workers, split=True)
    print("cuts", part, info, f"{time.time() - t0:.0f}s", flush=True)
    save = {"X": X, "y": y, "names": np.array(list(srcs)), "eta_split": eta, "level": np.array(lvl),
            "kmax_cut": kmax_cut, "U": U}
    if part == "main":
        t1 = time.time()
        unsplit, _ = bc.evaluate_cuts([src], U, kmax_cut, X, y, h.L, workers, split=False)
        save["eta_full_unsplit"] = unsplit[0, 0]
        print("cuts unsplit", f"{time.time() - t1:.0f}s", flush=True)
        for kb in band_check:
            t2 = time.time()
            e2, inf2 = bc.evaluate_cuts([src], U, kb, X, y, h.L, workers, split=False)
            save[f"eta_full_kmax_{kb:.6f}"] = e2[0, 0]
            print("band check", kb, inf2, f"{time.time() - t2:.0f}s", flush=True)
    np.savez(out_dir / f"cuts_k1_{part}.npz", **save)
    wc.write_json(out_dir / f"cuts_k1_{part}_info.json", {**info, "level": list(lvl), "seconds": time.time() - t0,
                                                          "keys": keys, "sources": list(srcs)})


# --------------------------------------------------------------------------------------------
# V1 (KVLCC2) cuts: closure against option (a) alone

def item_kvlcc2(out_dir, workers, kmax_cut):
    name, fn = V1
    h = hull_of(out_dir, name)
    L = bc.HULLS[name]["L_pp"]
    U = bc.speed(name, fn)
    lvl = chosen_level(out_dir, name, fn)
    src = source(h, name, *lvl, U)
    step = source(h, name, *lvl, U, closure=False)
    reg = bc.regions(name)
    srcs = {"full": src, "step_only": step, "fore": bc.subset(src, reg["fore"]), "bulb": bc.subset(src, reg["bulb"])}
    pts = primary_window_points(kcs_points())
    X, y, keys = flatten(pts, L)
    t0 = time.time()
    eta, info = bc.evaluate_cuts(list(srcs.values()), U, kmax_cut, X, y, h.L, workers, split=True)
    full = unflatten(eta.sum(1), pts, keys)
    res = {"level": list(lvl), "kmax_cut": kmax_cut, "seconds": time.time() - t0, **info, "per_cut": {}}
    for i, k in enumerate(keys):
        e = {n: full[k][j] for j, n in enumerate(srcs)}
        xm = pts[k]["x"]
        r = {}
        for win, wname in ((bc.W_H, "W_h"), (bc.W_W, "W_w")):
            sel = bc.window_mask(xm, win)
            f = e["full"][sel] - e["full"][sel].mean()
            sa = e["step_only"][sel] - e["step_only"][sel].mean()
            fo = e["fore"][sel] - e["fore"][sel].mean()
            bu = e["bulb"][sel] - e["bulb"][sel].mean()
            r[wname] = {"rms_eta_over_L": float(np.sqrt(np.mean(f * f)) / L),
                        "step_only_vs_closure_rel_L2": float(np.linalg.norm(sa - f) / np.linalg.norm(f)),
                        "rms_ratio_step_only": float(np.linalg.norm(sa) / np.linalg.norm(f)),
                        "rms_ratio_fore": float(np.linalg.norm(fo) / np.linalg.norm(f)),
                        "rms_ratio_aft": float(np.linalg.norm(f - fo) / np.linalg.norm(f)),
                        "rms_ratio_without_bulb": float(np.linalg.norm(f - bu) / np.linalg.norm(f))}
        res["per_cut"][k] = r
    print(name, fn, json.dumps(res["per_cut"], indent=None), flush=True)
    np.savez(out_dir / "cuts_v1.npz", X=X, y=y, names=np.array(list(srcs)), eta_split=eta)
    wc.write_json(out_dir / "cuts_v1.json", res)


# --------------------------------------------------------------------------------------------
# report

def pooled(parts_m, parts_e):
    a = np.concatenate(parts_m)
    b = np.concatenate(parts_e)
    return {"R_A": float(np.sqrt(np.sum(a * a) / np.sum(b * b))),
            "E_rms": float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b * b))),
            "R_pk": float(np.max(np.abs(a)) / np.max(np.abs(b)))}


def item_report(out_dir, workers):
    name, fn = K1
    L = bc.HULLS[name]["L_pp"]
    lam_T = 2 * math.pi * fn * fn                 # in units of L_pp
    z = np.load(out_dir / "cuts_k1_main.npz")
    zd = np.load(out_dir / "cuts_k1_diag.npz")
    if not (np.array_equal(z["level"], zd["level"]) and float(z["kmax_cut"]) == float(zd["kmax_cut"])):
        raise SystemExit("cuts main and diag differ in level or band")
    pts = kcs_points()
    keys = list(pts)
    eta = {}
    for zz in (z, zd):
        for i, n in enumerate(str(v) for v in zz["names"]):
            eta[n] = unflatten(zz["eta_split"][i] / L, pts, keys)      # [region T/D][pts]
    full = {k: eta["full"][k].sum(0) for k in keys}
    unsplit = unflatten(z["eta_full_unsplit"] / L, pts, keys)
    rep = {"level": z["level"].tolist(), "kmax_cut": float(z["kmax_cut"]), "lambda_T_over_L": lam_T}
    cons = max(float(np.max(np.abs(full[k] - unsplit[k]))) for k in keys) / max(float(np.max(np.abs(unsplit[k]))) for k in keys)
    rep["split_consistency_max_rel"] = cons

    def cut_arrays(k, field):
        p = pts[k]
        if p["fine"]:
            return p["measured_x"], field[k][::4], p["measured"], (p["x"], field[k])
        return p["measured_x"], field[k], p["measured"], None

    fields = {"model": full, "fore": {k: eta["fore"][k].sum(0) for k in keys},
              "bulb": {k: eta["bulb"][k].sum(0) for k in keys}, "counter": {k: eta["counter"][k].sum(0) for k in keys},
              "layer": {k: eta["D5_layer"][k].sum(0) for k in keys},
              "T": {k: eta["full"][k][0] for k in keys}, "D": {k: eta["full"][k][1] for k in keys}}
    fields["aft"] = {k: full[k] - fields["fore"][k] for k in keys}
    fields["no_bulb"] = {k: full[k] - fields["bulb"][k] for k in keys}
    fields["no_counter"] = {k: full[k] - fields["counter"][k] for k in keys}
    fields["D5"] = {k: full[k] + fields["layer"][k] for k in keys}
    for kb in [f for f in z.files if f.startswith("eta_full_kmax_")]:
        fields[f"band_{float(kb.rsplit('_', 1)[1]):.4f}"] = unflatten(z[kb] / L, pts, keys)

    prim = [f"y={yc:.4f}" for yc in bc.PRIMARY_CUTS]
    cutrep = {}
    for k in prim + [f"y={bc.REPORT_CUT:.4f}"]:
        cutrep[k] = {}
        for wname, win in (("W_h", bc.W_H), ("W_w", bc.W_W)):
            xm, em, ee, fine = cut_arrays(k, full)
            cutrep[k][wname] = bc.cut_metrics(xm, em, ee, win, lam_T, fine)
    rep["cuts"] = cutrep

    def window_parts(field, win, cuts=prim):
        pm, pe = [], []
        for k in cuts:
            xm, em, ee, _ = cut_arrays(k, field)
            sel = bc.window_mask(xm, win)
            pm.append(em[sel] - em[sel].mean())
            pe.append(ee[sel] - ee[sel].mean())
        return pm, pe

    rep["pooled"] = {}
    for wname, win in (("W_h", bc.W_H), ("W_w", bc.W_W)):
        pm, pe = window_parts(full, win)
        rep["pooled"][wname] = pooled(pm, pe)
        # pooled lag
        lags = np.linspace(-0.5 * lam_T, 0.5 * lam_T, 401)
        num = np.zeros(lags.size)
        sa = np.zeros(lags.size)
        sb = 0.0
        for k in prim:
            p = pts[k]
            xm, ee = p["measured_x"], p["measured"]
            sel = bc.window_mask(xm, win)
            b = ee[sel] - ee[sel].mean()
            sb += float(b @ b)
            for i, dl in enumerate(lags):
                s = np.interp(xm[sel] + dl, p["x"], full[k])
                s = s - s.mean()
                num[i] += s @ b
                sa[i] += s @ s
        rho = num / np.sqrt(sa * sb)
        i = int(np.argmax(rho))
        rep["pooled"][wname].update({"lag_over_lambda_T": float(lags[i] / lam_T), "rho_0": float(rho[200]),
                                     "rho_star": float(rho[i])})
    # transverse / divergent fit on W_w
    pT, pe = window_parts(fields["T"], bc.W_W)
    pD, _ = window_parts(fields["D"], bc.W_W)
    rep["TD_fit_pooled_W_w"] = bc.fit_td(pT, pD, pe)
    rep["TD_fit_per_cut"] = {k: bc.fit_td(*[window_parts(f, bc.W_W, [k])[0] for f in (fields["T"], fields["D"])],
                                          window_parts(full, bc.W_W, [k])[1]) for k in prim}
    rep["TD_rms_share_W_w"] = {"T_rms_over_model_rms": pooled(pT, window_parts(full, bc.W_W)[0])["R_A"],
                               "D_rms_over_model_rms": pooled(pD, window_parts(full, bc.W_W)[0])["R_A"]}
    # hull wave profile
    hx, he = pts["hull_profile"]["x"], pts["hull_profile"]["measured"]
    hm = full["hull_profile"]
    bow = hx <= -0.40 + 1e-9
    rep["hull_profile"] = {"R_A": float(np.sqrt(np.sum(hm * hm) / np.sum(he * he))),
                           "E_rms": float(np.sqrt(np.sum((hm - he) ** 2) / np.sum(he * he))),
                           "bow_crest_ratio": float(np.max(hm[bow]) / np.max(he[bow])),
                           "y_source": pts["hull_profile"]["y_source"],
                           "model_over_L": hm.tolist(), "measured_over_L": he.tolist(), "x_over_L": hx.tolist()}
    # diagnostics on W_w (pooled), each against the measured cuts
    diag = {}
    for f in ("model", "fore", "aft", "no_bulb", "no_counter", "D5") + tuple(k for k in fields if k.startswith("band_")):
        pm, pe = window_parts(fields[f], bc.W_W)
        diag[f] = pooled(pm, pe)
        diag[f]["y=0.0741"] = pooled(*window_parts(fields[f], bc.W_W, [prim[0]]))["R_A"]
    # D4 gamma sweep and gamma_rms (closed form)
    pf, pe = window_parts(fields["fore"], bc.W_W)
    pa, _ = window_parts(fields["aft"], bc.W_W)
    f_, a_, e_ = (np.concatenate(v) for v in (pf, pa, pe))
    for gam in (1.0, 0.8, 0.6, 0.4):
        diag[f"gamma_{gam:.1f}"] = pooled([f_ + gam * a_], [e_])
        diag[f"gamma_{gam:.1f}"]["y=0.0741"] = pooled(
            [window_parts(fields["fore"], bc.W_W, [prim[0]])[0][0] + gam * window_parts(fields["aft"], bc.W_W, [prim[0]])[0][0]],
            window_parts(full, bc.W_W, [prim[0]])[1])["R_A"]
    g_rms = float(np.clip(a_ @ (e_ - f_) / (a_ @ a_), 0.0, 1.0))
    diag["gamma_rms"] = {"gamma": g_rms, **pooled([f_ + g_rms * a_], [e_])}
    # gamma that makes R_A = 1 (pooled W_w): |f + g a|^2 = |e|^2
    diag["gamma_R_A_1"] = smallest_root(a_ @ a_, 2 * f_ @ a_, f_ @ f_ - e_ @ e_)
    rep["diagnostics_W_w"] = diag
    rep["measured_window_rms_over_L"] = {k: float(np.sqrt(np.mean((lambda v: v - v.mean())(window_parts(full, bc.W_W, [k])[1][0]) ** 2))) for k in prim}
    wc.write_json(out_dir / "report.json", rep)
    write_markdown(out_dir, rep)
    print(json.dumps({k: rep[k] for k in ("pooled", "TD_fit_pooled_W_w", "split_consistency_max_rel")}, indent=1), flush=True)
    print(json.dumps(diag, indent=1), flush=True)


def write_markdown(out_dir, rep):
    res = load_json(out_dir / "resistance.json") if (out_dir / "resistance.json").exists() else {}
    lines = ["# Kelvin benchmark: tables", ""]
    lines.append(f"Level (N_x, N_z) = {rep['level']}, cut band k_max = {rep['kmax_cut']:.4f} rad/m; "
                 f"split consistency {rep['split_consistency_max_rel']:.1e}.")
    lines.append("")
    rows = []
    for w in ("W_h", "W_w"):
        p = rep["pooled"][w]
        rows.append([f"pooled {w}", wc.fmt(p["R_A"]), wc.fmt(p["E_rms"]), wc.fmt(p["R_pk"]), wc.fmt(p["lag_over_lambda_T"]),
                     wc.fmt(p["rho_0"]), wc.fmt(p["rho_star"])])
    for k, v in rep["cuts"].items():
        for w in ("W_h", "W_w"):
            p = v[w]
            rows.append([f"{k} {w}", wc.fmt(p["R_A"]), wc.fmt(p["E_rms"]), wc.fmt(p["R_pk"]), wc.fmt(p.get("lag_over_lambda_T")),
                         wc.fmt(p.get("rho_0")), wc.fmt(p.get("rho_star"))])
    lines += [wc.markdown_table(["cut, window", "R_A", "E_rms", "R_pk", "lag/lambda_T", "rho_0", "rho*"], rows), ""]
    rows = [[k, wc.fmt(v["R_A"]), wc.fmt(v["E_rms"]), wc.fmt(v.get("y=0.0741")), wc.fmt(v.get("gamma"))]
            for k, v in rep["diagnostics_W_w"].items() if isinstance(v, dict)]
    lines += [wc.markdown_table(["diagnostic (W_w pooled)", "R_A", "E_rms", "R_A y=0.0741", "gamma"], rows), ""]
    if res:
        rows = []
        for fk, d in res["kcs"].items():
            for m in d.get("measured", []):
                rows.append([fk, m["source"][:22], wc.fmt(1e3 * m["CW_model"]), wc.fmt(1e3 * m["CW_meas"]),
                             f"{1e3 * m['CW_band'][0]:.3f} to {1e3 * m['CW_band'][1]:.3f}", wc.fmt(m.get("sqrt_rho_W")),
                             wc.fmt(d["transverse_share"]), wc.fmt(d["D1"]["R_aa"])])
        lines += [wc.markdown_table(["Fn", "source", "1e3 C_W model", "1e3 C_W meas", "band", "sqrt rho_W",
                                     "transverse share", "R_aa/R"], rows), ""]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)          # at most 8 worker processes
    ap.add_argument("--kmax-cut", type=float, default=math.pi / 0.5)
    ap.add_argument("--band-check", type=float, nargs="*", default=[math.pi / 2])
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("at most 8 workers")
    out_dir = run_dir(args.run)
    out_dir.mkdir(parents=True, exist_ok=True)
    for it in args.items:
        t0 = time.time()
        if it.startswith("protocol"):         # protocol, protocol:kcs or protocol:kvlcc2 (one per 10-minute stage)
            hulls = (it.split(":", 1)[1],) if ":" in it else ("kcs", "kvlcc2")
            item_protocol(out_dir, args.workers, args.kmax_cut, hulls)
        elif it == "kvlcc2":
            item_kvlcc2(out_dir, args.workers, args.kmax_cut)
        elif it in ("cuts:main", "cuts:diag"):
            item_cuts(out_dir, args.workers, args.kmax_cut, args.band_check, it.split(":")[1])
        else:
            globals()[f"item_{it}"](out_dir, args.workers)
        print(f"== {it} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
