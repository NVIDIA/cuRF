# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 1: sigma0 references and model choice (rules 1a-1d).

Computations (deterministic, no Monte Carlo):

- 1c S1: m_M(theta, p) = E_prior[sigma0_M,dB] by tensor Gauss-Legendre quadrature over the uniform
  prior box (s split at 1.5 cm, where the IEM correlation function switches); convergence is checked
  against a finer rule and reported.
- 1c S2 (reported; UD89 SD not in hand): 5th and 95th percentiles of sigma0_M,dB on a midpoint grid of
  the prior.
- 1c V: prior mass inside each model's validity box (closed form for boxes; grid fraction for the
  IEM's coupled condition C17 eq. 10, reported per theta, minimum used).
- 1a water: R6 closed forms (sigma0_water.py). 1a road: a single smooth state of the chosen soil
  model fitted to R1 roads (design choice, see summary.md).
- 1d: water-cloud A fit per class, band and polarization (sigma0_wcm.py).
"""

from __future__ import annotations

import math

import numpy as np
import sigma0_refs as refs
import sigma0_soil as soil
import sigma0_water as water
import sigma0_wcm as wcm

MODELS = ("O04", "O92", "IEM")
S_SPLIT_CM = 1.5


def _gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def prior_quadrature(n_s_panel, n_l, n_mv):
    """Nodes (s_m, l_m, mv) and weights (sum 1) for the uniform prior."""
    s_lo, s_hi = refs.PRIOR["s_cm"]
    xs1, ws1 = _gl(s_lo, S_SPLIT_CM, n_s_panel)
    xs2, ws2 = _gl(S_SPLIT_CM, s_hi, n_s_panel)
    xs, ws = np.concatenate([xs1, xs2]), np.concatenate([ws1, ws2])
    xl, wl = _gl(*refs.PRIOR["l_cm"], n_l)
    xm, wm = _gl(*refs.PRIOR["mv"], n_mv)
    s, l, m = np.meshgrid(xs, xl, xm, indexing="ij")
    w = (ws[:, None, None] * wl[None, :, None] * wm[None, None, :])
    w = w / w.sum()
    return s.ravel() / 100.0, l.ravel() / 100.0, m.ravel(), w.ravel()


def prior_midpoints(n_s, n_l, n_mv):
    def mid(lo, hi, n):
        return lo + (np.arange(n) + 0.5) * (hi - lo) / n

    s, l, m = np.meshgrid(mid(*refs.PRIOR["s_cm"], n_s), mid(*refs.PRIOR["l_cm"], n_l),
                          mid(*refs.PRIOR["mv"], n_mv), indexing="ij")
    return s.ravel() / 100.0, l.ravel() / 100.0, m.ravel()


def _model_db(model, band, s, l, m, theta, chunk=4096):
    b = refs.BANDS[band]
    hh = np.empty(s.size)
    vv = np.empty(s.size)
    for i in range(0, s.size, chunk):
        sl = slice(i, i + chunk)
        h, v = soil.model_sigma(model, b["k_rad_per_m"], b["frequency_hz"], s[sl], l[sl], m[sl], theta)
        hh[sl], vv[sl] = h, v
    return {"HH": 10.0 * np.log10(hh), "VV": 10.0 * np.log10(vv)}


def candidate_statistics(model, band, quad=(16, 16, 16), grid=(40, 16, 16)):
    """m_M(theta, p) and P5/P95 of sigma0_M,dB on the grid."""
    s, l, m, w = prior_quadrature(*quad)
    if not model.startswith("IEM"):  # no l dependence: collapse the l axis
        s, l, m, w = _collapse_l(s, l, m, w)
    gs, gl, gm = prior_midpoints(*grid)
    out = {"HH": {"mean_db": [], "p05_db": [], "p95_db": []},
           "VV": {"mean_db": [], "p05_db": [], "p95_db": []}}
    for theta_deg in refs.THETA_GRID_DEG:
        theta = math.radians(theta_deg)
        mean = _model_db(model, band, s, l, m, theta)
        spread = _model_db(model, band, gs, gl, gm, theta)
        for pol in ("HH", "VV"):
            out[pol]["mean_db"].append(float(np.sum(w * mean[pol])))
            out[pol]["p05_db"].append(float(np.percentile(spread[pol], 5.0)))
            out[pol]["p95_db"].append(float(np.percentile(spread[pol], 95.0)))
    return out


def _collapse_l(s, l, m, w):
    key = np.round(s * 1e9).astype(np.int64) * 10**6 + np.round(m * 1e6).astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    w2 = np.bincount(inv, weights=w)
    first = np.zeros(uniq.size, dtype=int)
    first[inv[::-1]] = np.arange(inv.size)[::-1]
    return s[first], l[first], m[first], w2


def validity_mass(model, band):
    """Prior mass inside the model's validity range at the band (V)."""
    k = refs.BANDS[band]["k_rad_per_m"]
    val = soil.VALIDITY[model]

    def frac(lo, hi, vlo, vhi):
        return max(0.0, min(hi, vhi) - max(lo, vlo)) / (hi - lo)

    s_lo, s_hi = (x / 100.0 for x in refs.PRIOR["s_cm"])
    l_lo, l_hi = (x / 100.0 for x in refs.PRIOR["l_cm"])
    mv_lo, mv_hi = refs.PRIOR["mv"]
    parts = {"ks": frac(k * s_lo, k * s_hi, *val["ks"])}
    if "kl" in val:
        parts["kl"] = frac(k * l_lo, k * l_hi, *val["kl"])
    if "mv" in val:
        parts["mv"] = frac(mv_lo, mv_hi, *val["mv"])
    mass = float(np.prod(list(parts.values())))
    result = {"box_parts": parts, "mass": mass}
    if model == "IEM":  # coupled condition, eq. (10), on a fine midpoint grid in (s, l)
        n = 400
        s = s_lo + (np.arange(n) + 0.5) * (s_hi - s_lo) / n
        l = l_lo + (np.arange(n) + 0.5) * (l_hi - l_lo) / n
        ss, ll = np.meshgrid(s, l, indexing="ij")
        per_theta = []
        for theta_deg in refs.THETA_GRID_DEG:
            ok = (k * ss <= val["ks"][1]) & (
                soil.iem_c17_eq10(k * ss, k * ll, math.radians(theta_deg)) < val["c17_eq10"])
            per_theta.append(float(ok.mean()))
        result["per_theta"] = per_theta
        result["mass_eq10_min_over_theta"] = min(per_theta)
        result["mass"] = min(mass, min(per_theta))
    return result


def compare(model_db, ref):
    """Rows of the 1b comparison on the reference's theta values."""
    rows = []
    for theta, ref_db, err in zip(ref["theta"], ref["sigma0_db"], ref["error_db"]):
        idx = int(np.argmin(np.abs(refs.THETA_GRID_DEG - theta)))
        if abs(refs.THETA_GRID_DEG[idx] - theta) > 1e-9:
            continue
        t = float(refs.tolerance_db(err))
        diff = float(model_db[idx] - ref_db)
        rows.append({"theta_deg": float(theta), "model_db": float(model_db[idx]), "ref_db": float(ref_db),
                     "diff_db": diff, "T_db": t, "excess_db": abs(diff) - t, "pass": abs(diff) <= t})
    return rows


REPORTED_VARIANTS = ("IEM_R0switch",)


def soil_choice():
    r1 = refs.load_r1()
    results = {}
    for model in MODELS + REPORTED_VARIANTS:
        stats = {band: candidate_statistics(model, band) for band in ("X", "C")}
        rows = {pol: compare(np.array(stats["X"][pol]["mean_db"]), r1[("soil_rock", pol)])
                for pol in ("HH", "VV")}
        worst = max(((r["excess_db"], pol, r["theta_deg"]) for pol in rows for r in rows[pol]))
        v = validity_mass("IEM" if model.startswith("IEM") else model, "X")
        s1 = all(r["pass"] for pol in rows for r in rows[pol])
        results[model] = {
            "stats": stats,
            "s1_rows": rows,
            "s1_pass": s1,
            "max_excess_db": worst[0],
            "argmax": {"pol": worst[1], "theta_deg": worst[2]},
            "validity": v,
            "v_pass": v["mass"] >= 0.9,
            "c_minus_x_db": {pol: (np.array(stats["C"][pol]["mean_db"])
                                   - np.array(stats["X"][pol]["mean_db"])).tolist() for pol in ("HH", "VV")},
            "pol_ratio_hh_minus_vv_x_db": (np.array(stats["X"]["HH"]["mean_db"])
                                           - np.array(stats["X"]["VV"]["mean_db"])).tolist(),
        }
    chosen = next((m for m in MODELS if results[m]["s1_pass"] and results[m]["v_pass"]), None)
    rule = "1: first candidate passing S1 and V (S2 not gated: UD89 SD not in hand)"
    if chosen is None:
        chosen = min(MODELS, key=lambda m: results[m]["max_excess_db"])
        rule = "2: none passes; smallest max excess"
    ref_ratio = {}
    for theta in refs.THETA_GRID_DEG:
        hh = r1[("soil_rock", "HH")]
        vv = r1[("soil_rock", "VV")]
        if theta in hh["theta"] and theta in vv["theta"]:
            ref_ratio[float(theta)] = float(hh["sigma0_db"][hh["theta"] == theta][0]
                                            - vv["sigma0_db"][vv["theta"] == theta][0])
    return {"candidates": results, "chosen": chosen, "decision_rule": rule,
            "ref_pol_ratio_hh_minus_vv_db": ref_ratio}


def quadrature_convergence(model, band="X"):
    """Max |m_M(16) - m_M(24)| over grid and polarization (dB)."""
    out = 0.0
    for quad in ((16, 16, 16), (24, 24, 24)):
        s, l, m, w = prior_quadrature(*quad)
        if not model.startswith("IEM"):
            s, l, m, w = _collapse_l(s, l, m, w)
        means = []
        for theta_deg in refs.THETA_GRID_DEG:
            d = _model_db(model, band, s, l, m, math.radians(theta_deg))
            means.append([np.sum(w * d["HH"]), np.sum(w * d["VV"])])
        if quad[0] == 16:
            base = np.array(means)
        else:
            out = float(np.max(np.abs(np.array(means) - base)))
    return out


def water_table():
    rows = []
    for band in ("X", "C"):
        for pol in ("HH", "VV"):
            lo, hi = water.water_theta_range(band, pol)
            for wind in (4.0, 6.0):
                for theta in refs.THETA_GRID_DEG:
                    if lo <= theta <= hi:
                        sigma = water.water_sigma0(band, pol, wind, float(theta))
                        rows.append({"band": band, "pol": pol, "wind_mps": wind, "theta_deg": float(theta),
                                     "sigma0_db": 10.0 * math.log10(sigma), "e_ref_db": 0.0})
    return rows


def _soil_state_db(model, band, s_m, l_m, mv, theta_deg):
    b = refs.BANDS[band]
    out = {"HH": [], "VV": []}
    for theta in np.radians(theta_deg):
        h, v = soil.model_sigma(model, b["k_rad_per_m"], b["frequency_hz"], np.array([s_m]),
                                np.array([l_m]), np.array([mv]), theta)
        out["HH"].append(10.0 * math.log10(float(h[0])))
        out["VV"].append(10.0 * math.log10(float(v[0])))
    return {p: np.array(v) for p, v in out.items()}


def road_fit(model):
    """Road = one smooth state (s, mv) of the chosen soil model, least squares in dB to R1 roads (X)."""
    r1 = refs.load_r1()
    k = refs.BANDS["X"]["k_rad_per_m"]
    val = soil.VALIDITY[model]
    s_min = max(val["ks"][0], 1e-3) / k
    mv_lo, mv_hi = val.get("mv", (0.02, 0.4))
    l_m = 0.05  # unused by O04/O92; recorded
    ss, mm = np.meshgrid(np.exp(np.linspace(math.log(s_min), math.log(0.02), 160)),
                         np.linspace(mv_lo, mv_hi, 80), indexing="ij")
    ss, mm = ss.ravel(), mm.ravel()
    cost = np.zeros(ss.size)
    for i, theta_deg in enumerate(refs.THETA_GRID_DEG):
        d = _model_db(model, "X", ss, np.full(ss.size, l_m), mm, math.radians(theta_deg))
        for p in ("HH", "VV"):
            cost += (d[p] - r1[("roads", p)]["sigma0_db"][i]) ** 2
    best = int(np.argmin(cost))
    s, mv = float(ss[best]), float(mm[best])
    d = _soil_state_db(model, "X", s, l_m, mv, refs.THETA_GRID_DEG)
    rows = {p: compare(d[p], r1[("roads", p)]) for p in ("HH", "VV")}
    c = _soil_state_db(model, "C", s, l_m, mv, refs.THETA_GRID_DEG)
    return {"model": model, "s_cm": s * 100.0, "ks_x": k * s, "mv": mv, "rows": rows,
            "pass": all(r["pass"] for p in rows for r in rows[p]),
            "max_excess_db": max(r["excess_db"] for p in rows for r in rows[p]),
            "c_band_db": {p: c[p].tolist() for p in c}}


B_SENSITIVITY = (0.5, 1.0, 2.0, 4.0)


def wcm_study(model):
    """1d: per class and band, B from the literature (or the flagged placeholder), A fitted at X."""
    r1 = refs.load_r1()
    theta = np.radians(refs.THETA_GRID_DEG)
    ns = refs.NOMINAL_SOIL
    soil_db = {band: _soil_state_db(model, band, ns["s_cm"] / 100.0, ns["l_cm"] / 100.0, ns["mv"],
                                    refs.THETA_GRID_DEG) for band in ("X", "C")}
    handbook = {"grass": "grasses", "crop": "shrubs", "shrub": "shrubs"}
    out = {}
    for cls, hb in handbook.items():
        v = wcm.NOMINAL_STATE[cls]["ndvi"]
        entry = {"handbook_class": hb, "V_ndvi": v, "vwc_nominal_kg_m2": wcm.NOMINAL_STATE[cls]["vwc_kg_m2"]}
        b_c = wcm.literature_b(cls, "C")
        b_x = wcm.literature_b(cls, "X")
        entry["B_C"] = b_c
        entry["B_X"] = b_x
        # C band: no reference (1a "none: reported"): A and B from Baghdadi 2017 (VV; HH flagged).
        a_c = wcm.BAGHDADI_2017["VV"]["A"]
        c_vals = {}
        for pol in ("HH", "VV"):
            sig, tau2 = wcm.wcm_sigma0(a_c, b_c["B"], v, theta, refs.from_db(soil_db["C"][pol]))
            c_vals[pol] = (10.0 * np.log10(sig)).tolist()
        entry["C"] = {"A": a_c, "B": b_c["B"], "sigma0_db": c_vals,
                      "B_vwc_per_kg_m2": b_c["B"] * v / wcm.NOMINAL_STATE[cls]["vwc_kg_m2"],
                      "note": "A, B of Baghdadi 2017 VV; HH reuses VV parameters (flagged); not gated"}
        # X band: B not sourced; placeholder B_X = B_C (flagged) and a sensitivity sweep.
        b_placeholder = b_c["B"]
        x_fits = {}
        for mult in B_SENSITIVITY:
            b = b_placeholder * mult
            fit = {}
            for pol in ("HH", "VV"):
                a, model_db, tau2 = wcm.fit_a(b, v, theta, refs.from_db(soil_db["X"][pol]),
                                              r1[(hb, pol)]["sigma0_db"])
                rows = compare(model_db, r1[(hb, pol)])
                fit[pol] = {"A": a, "model_db": model_db.tolist(), "tau2": tau2.tolist(), "rows": rows,
                            "pass": all(r["pass"] for r in rows),
                            "max_excess_db": max(r["excess_db"] for r in rows)}
            x_fits[f"{mult:g}"] = {"B": b, **fit}
        entry["X"] = {"B_status": "not sourced (El Hajj 2016, Graham & Harris 2003 not accessible)",
                      "B_placeholder": b_placeholder, "fits_by_B_multiplier": x_fits,
                      "diagnostic_joint_AB": {pol: wcm.fit_ab_diagnostic(
                          v, theta, refs.from_db(soil_db["X"][pol]), r1[(hb, pol)]["sigma0_db"])
                          for pol in ("HH", "VV")}}
        # Fine B scan under the A-only fit (reported; B_X stays B_C by the fixed median rule).
        scan = {}
        b_grid = np.exp(np.linspace(math.log(0.05), math.log(20.0), 801))
        for pol in ("HH", "VV"):
            ok = []
            for b in b_grid:
                _, model_db, _ = wcm.fit_a(b, v, theta, refs.from_db(soil_db["X"][pol]), r1[(hb, pol)]["sigma0_db"])
                ok.append(all(r["pass"] for r in compare(model_db, r1[(hb, pol)])))
            ok = np.array(ok)
            scan[pol] = {"B_passing_min": float(b_grid[ok].min()) if ok.any() else None,
                         "B_passing_max": float(b_grid[ok].max()) if ok.any() else None,
                         "contiguous": bool(ok.any() and np.all(ok[np.argmax(ok):len(ok) - np.argmax(ok[::-1])]))}
        both = None
        if all(scan[p]["B_passing_min"] is not None for p in scan):
            lo = max(scan[p]["B_passing_min"] for p in scan)
            hi = min(scan[p]["B_passing_max"] for p in scan)
            both = [lo, hi] if lo <= hi else None
        entry["X"]["B_scan_A_only"] = {"grid": "801 log-spaced B in [0.05, 20]", "per_pol": scan,
                                       "both_pols": both}
        out[cls] = entry
    # short_vegetation consistency (reported): grass and shrub X means bracket R1 short_vegetation?
    sv = {}
    for pol in ("HH", "VV"):
        g = np.array(out["grass"]["X"]["fits_by_B_multiplier"]["1"][pol]["model_db"])
        s = np.array(out["shrub"]["X"]["fits_by_B_multiplier"]["1"][pol]["model_db"])
        ref = r1[("short_vegetation", pol)]["sigma0_db"]
        sv[pol] = {"bracketed": [bool(min(a, b) - 1e-9 <= r <= max(a, b) + 1e-9) for a, b, r in zip(g, s, ref)],
                   "ref_db": ref.tolist()}
    # Forest, WCM form (report): H99 eq. (2) at biomass 100, 200, 300 t/ha against R4.
    r4 = refs.load_r4()
    forest = {}
    for biomass in (100.0, 200.0, 300.0):
        gamma = r4["wcm_C_linear"] * (1.0 - np.exp(-r4["wcm_D_per_t_ha"] * biomass / np.cos(theta)))
        forest[f"{biomass:g}"] = (10.0 * np.log10(gamma * np.cos(theta))).tolist()
    return {"classes": out, "short_vegetation": sv, "nominal_soil": ns,
            "soil_db": {b: {p: soil_db[b][p].tolist() for p in soil_db[b]} for b in soil_db},
            "forest_h99_sigma0_db_by_biomass": forest,
            "forest_r4_sigma0_db": {p: refs.r4_reference(p, refs.THETA_GRID_DEG)["sigma0_db"].tolist()
                                    for p in ("HH", "VV")},
            "forest_pulliainen_kappa_db_per_m": 0.08}


def _delta_entry(cls, handbook_class, pol, model_label, rows):
    """Calibration correction: quadratic dB correction for a gated X-band (class, pol).

    Delta(theta) = a0 + a1 x + a2 x^2, x = (theta - 40 deg)/20 deg, least squares to (ref - model) on
    the grid points where the reference exists; Delta = 0 when the uncorrected max excess is <= 0.
    """
    theta = np.array([r["theta_deg"] for r in rows])
    model = np.array([r["model_db"] for r in rows])
    ref = np.array([r["ref_db"] for r in rows])
    tol = np.array([r["T_db"] for r in rows])
    uncorrected = float(np.max(np.abs(model - ref) - tol))
    coef = np.zeros(3)
    if uncorrected > 0.0:
        x = (theta - 40.0) / 20.0
        design = np.stack([np.ones_like(x), x, x**2], axis=1)
        coef = np.linalg.lstsq(design, ref - model, rcond=None)[0]

    def delta(th):
        x = (np.asarray(th, float) - 40.0) / 20.0
        return coef[0] + coef[1] * x + coef[2] * x**2

    corrected = float(np.max(np.abs(model + delta(theta) - ref) - tol))
    return {"class": cls, "handbook_class": handbook_class, "pol": pol, "model": model_label,
            "a0": float(coef[0]), "a1": float(coef[1]), "a2": float(coef[2]),
            "max_abs_delta_20_60_db": float(np.max(np.abs(delta(refs.THETA_GRID_DEG)))),
            "ref_theta_deg": [float(theta.min()), float(theta.max())],
            "uncorrected_max_excess_db": uncorrected, "corrected_max_excess_db": corrected,
            "applied": bool(uncorrected > 0.0)}


def calibration_delta(soil_res, road, wcm_res):
    out = []
    o92 = soil_res["candidates"][soil_res["chosen"]]
    for pol in ("HH", "VV"):
        out.append(_delta_entry("bare soil", "soil_rock", pol, f"{soil_res['chosen']} prior mean m_M",
                                o92["s1_rows"][pol]))
    for cls in ("grass", "crop", "shrub"):
        e = wcm_res["classes"][cls]
        fit = e["X"]["fits_by_B_multiplier"]["1"]
        for pol in ("HH", "VV"):
            out.append(_delta_entry(cls, e["handbook_class"], pol,
                                    f"water-cloud, B_X = B_C = {fit['B']:.4f}, fitted A = {fit[pol]['A']:.6f}",
                                    fit[pol]["rows"]))
    for pol in ("HH", "VV"):
        out.append(_delta_entry("road", "roads", pol, f"{road['model']} fitted smooth state", road["rows"][pol]))
    return out
