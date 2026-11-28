# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 2: vegetation templates, kappa and sigma_v, closed-canopy consistency (2a-2c).

Sources (read for this study unless marked):

- J17: Jucker et al., Global Change Biology 23(1) 177-190, 2017 (open access, PMC6849852).
  Stem diameter, Appendix S4 Table S4 (Supporting Information GCB-23-177-s001.docx, read):
  D[cm] = alpha (H[m] x CD[m])^beta (form: J17 Fig. 3 caption, "D = alpha (H x CD)^beta"; J17 eq. 6
  adds the log-bias factor exp(sigma^2/2), sigma = 0.056 globally, a 0.16 % factor; Table S4 gives no
  sigma per group, so the factor is omitted). Rows used:
      Palearctic, Temperate mixed forests, Angiosperm:      alpha 0.694, beta 0.730, CV 23.4 %
      Palearctic, Temperate coniferous forests, Gymnosperm: alpha 0.974, beta 0.748, CV 25.2 %
  ("temperate biome": the Palearctic zone is chosen as the nearest to a European rural landscape with
  hedgerows; the Nearctic rows are reported beside them.)
  Crown diameter against height: J17 has no such equation. Fitted here to J17's released database
  (templates_j17_fit.py; constants J17_CROWN below, reproduced from the fit output).
- R5 (kappa), R1 (trees X), R4 (Amazon C): see sigma0_refs.py.
- Crown ratio (crown length / height): not sourced (Hasenauer & Monserud, For. Ecol. Manage. 84,
  49-60, 1996 not accessible). Design choice: broadleaf 0.6, conifer 0.7, shrub 1.0.
- Hedgerow dimensions: not sourced (Defra Hedgerow Survey Handbook, 2nd ed., 2007, not accessed).
  Design choice: height 2.5 m (range 1.5-4 m), width 2.0 m (range 1.5-3 m).
- Shrub and hedgerow kappa: not sourced; rule 2b: kappa d = B V with the crop class's B
  (flagged). sigma_v follows the water-cloud slab identity (slab gamma_v = A V, kappa d = B V):
  sigma_v = 2 kappa A V.

Trunk-ground upper bound (2c share): a vertical perfectly conducting cylinder (radius a, length h_t)
over a perfectly reflecting flat ground. The double-bounce path is specular for every incidence; by
image theory the two orders add in phase. Physical optics gives the cylinder's specular bistatic RCS
k a h_t^2 cos(psi) at elevation psi = 90 deg - theta, so sigma_tg = 4 k a h_t^2 sin(theta) per tree
(at grazing it equals the broadside RCS k a (2 h_t)^2 of the image-doubled cylinder). The clutter's
closed form is the physics checker's; this bound only sizes the share.
"""

from __future__ import annotations

import json
import math

import numpy as np
import sigma0_refs as refs
import sigma0_soil as soil
import sigma0_wcm as wcm
from scipy.stats import norm

# ---- J17 constants -------------------------------------------------------------------------------
J17_TABLE_S4 = {
    ("Palearctic", "Temperate mixed forests", "Angio"): {"alpha": 0.694, "beta": 0.730, "cv_pct": 23.4},
    ("Palearctic", "Temperate coniferous forests", "Gymno"): {"alpha": 0.974, "beta": 0.748, "cv_pct": 25.2},
    ("Nearctic", "Temperate mixed forests", "Angio"): {"alpha": 0.367, "beta": 0.887, "cv_pct": 31.6},
    ("Nearctic", "Temperate coniferous forests", "Gymno"): {"alpha": 0.589, "beta": 0.817, "cv_pct": 37.9},
}
# ln CD = a + b ln H, OLS on J17's database (templates_j17_fit.py output, 2026-11-06), 4 digits.
J17_CROWN = {
    ("Palearctic", "Temperate mixed forests", "Angio"):
        {"a": -0.5625, "b": 0.7583, "sigma_ln": 0.4108, "n": 3122, "h_range_m": (1.3, 43.3), "h_p05_m": 8.4},
    ("Palearctic", "Temperate coniferous forests", "Gymno"):
        {"a": 0.0436, "b": 0.4718, "sigma_ln": 0.3696, "n": 4162, "h_range_m": (2.6, 48.6), "h_p05_m": 4.9},
    ("Nearctic", "Temperate mixed forests", "Angio"):
        {"a": -0.5424, "b": 0.7956, "sigma_ln": 0.3239, "n": 8007, "h_range_m": (1.6, 43.6), "h_p05_m": 9.5},
    ("Nearctic", "Temperate coniferous forests", "Gymno"):
        {"a": -0.7000, "b": 0.6859, "sigma_ln": 0.3955, "n": 5377, "h_range_m": (1.5, 63.3), "h_p05_m": 3.1},
}
BROADLEAF_GROUP = ("Palearctic", "Temperate mixed forests", "Angio")
CONIFER_GROUP = ("Palearctic", "Temperate coniferous forests", "Gymno")
Z90 = norm.ppf(0.95)  # 1.645; n > 3000 so t_0.95 = z to 1e-3

# ---- Templates (design choices unless sourced) -----------------------------------------------------
TEMPLATES = {
    "broadleaf": {"group": BROADLEAF_GROUP, "shape": "ellipsoid", "height_nominal_m": 20.0,
                  "height_range_m": (8.0, 30.0), "crown_ratio": 0.6, "trunk": True},
    "conifer": {"group": CONIFER_GROUP, "shape": "cone on cylinder", "height_nominal_m": 20.0,
                "height_range_m": (8.0, 35.0), "crown_ratio": 0.7, "cylinder_fraction": 0.2, "trunk": True},
    "shrub": {"group": BROADLEAF_GROUP, "shape": "half-ellipsoid on the ground", "height_nominal_m": 2.0,
              "height_range_m": (1.0, 4.0), "crown_ratio": 1.0, "trunk": False},
    "hedgerow": {"group": None, "shape": "extruded half-ellipse", "height_nominal_m": 2.5,
                 "height_range_m": (1.5, 4.0), "width_nominal_m": 2.0, "width_range_m": (1.5, 3.0),
                 "crown_ratio": 1.0, "trunk": False, "segment_length_m": 5.0,
                 "trees": "small trees in the hedgerow use the broadleaf template"},
}
# Per-instance visual variation ranges (design choice), the CD range is J17's 90 % PI.
VARIATION = {
    "asymmetry_ratio": (1.0 / 1.3, 1.3),  # CD_x/CD_y log-uniform, CD_x CD_y = CD^2 (area-exact)
    "lean_deg": (0.0, 5.0),               # uniform; azimuth uniform
    "edge_irregularity": (0.0, 0.15),     # eps uniform; r = r0 [1 + eps sum_m w_m cos(m psi + phi_m)]
    "edge_modes": (3, 4, 5, 6, 7),        # w_m equal, sum w_m^2 = 1; r0 normalized by (1 + eps^2/2)^-1/2
    "rotation_deg": (0.0, 360.0),
}


def crown_diameter_m(group, h):
    c = J17_CROWN[group]
    return math.exp(c["a"] + c["b"] * math.log(h))


def stem_diameter_cm(group, h, cd):
    c = J17_TABLE_S4[group]
    return c["alpha"] * (h * cd) ** c["beta"]


def cd_factor_normalization(sigma_ln):
    """c such that f = exp(sigma z - c), z ~ N(0,1) truncated to |z| <= 1.645, has E[f^2] = 1."""
    p = norm.cdf(Z90) - norm.cdf(-Z90)
    e2 = math.exp(2.0 * sigma_ln**2) * (norm.cdf(Z90 - 2.0 * sigma_ln) - norm.cdf(-Z90 - 2.0 * sigma_ln)) / p
    return 0.5 * math.log(e2)


def variation_checks(sigma_ln, aspect_c_over_a, n=400_000, seed=20261106):
    """Mean crown horizontal area and volume ratio per variation (rule: |mean - 1| <= 2 %).

    Deterministic Monte Carlo (fixed seed) plus closed forms where they exist.
    """
    rng = np.random.default_rng(seed)
    out = {}
    c = cd_factor_normalization(sigma_ln)
    z = rng.standard_normal(4 * n)
    z = z[np.abs(z) <= Z90][:n]
    f = np.exp(sigma_ln * z - c)
    out["crown_diameter_pi90"] = {"area": float(np.mean(f**2)), "volume": float(np.mean(f**2)),
                                  "normalization_c": c, "closed_form": 1.0}
    lo, hi = VARIATION["asymmetry_ratio"]
    r = np.exp(rng.uniform(math.log(lo), math.log(hi), n))
    out["asymmetry"] = {"area": float(np.mean(np.sqrt(r) / np.sqrt(r))), "volume": 1.0, "closed_form": 1.0}
    lean = np.radians(rng.uniform(*VARIATION["lean_deg"], n))
    # Ellipsoid (horizontal semi-axis 1, vertical c/a) leaned by phi: the horizontal projection is
    # an ellipse of area ratio sqrt(cos^2 + (c/a)^2 sin^2). Compensation (design, per instance):
    # horizontal semi-axes x g = proj^-1/2 and vertical x proj keep the volume exact and the area
    # exact to second order in the lean.
    def proj_area(c_over_a, phi):
        return np.sqrt(np.cos(phi) ** 2 + c_over_a**2 * np.sin(phi) ** 2)

    proj = proj_area(aspect_c_over_a, lean)
    g = proj**-0.5
    compensated = g * g * proj_area(aspect_c_over_a * proj / g, lean)
    out["lean"] = {"area_uncompensated": float(np.mean(proj)), "area": float(np.mean(compensated)),
                   "volume": float(np.mean(g * g * proj)),
                   "note": f"bounding ellipsoid c/a = {aspect_c_over_a:.2f}; compensated per instance"}
    eps = rng.uniform(*VARIATION["edge_irregularity"], n)
    m = np.array(VARIATION["edge_modes"], float)
    w = np.full(m.size, 1.0 / math.sqrt(m.size))
    phases = rng.uniform(0.0, 2.0 * math.pi, (2000, m.size))
    psi = np.linspace(0.0, 2.0 * math.pi, 721)[:-1]
    eps_s = eps[:2000]
    radial = 1.0 + eps_s[:, None] * np.sum(w * np.cos(m * psi[:, None, None] + phases[None]), axis=-1).T
    area_raw = np.mean(radial**2, axis=1)  # relative to pi r0^2
    area_norm = area_raw / (1.0 + eps_s**2 / 2.0)
    out["edge_irregularity"] = {"area_unnormalized": float(np.mean(area_raw)), "area": float(np.mean(area_norm)),
                                "volume": float(np.mean(area_norm)), "closed_form_unnormalized":
                                1.0 + VARIATION["edge_irregularity"][1] ** 2 / 6.0}
    out["rotation"] = {"area": 1.0, "volume": 1.0, "closed_form": 1.0}
    for v in out.values():
        v["pass"] = abs(v["area"] - 1.0) <= 0.02 and abs(v["volume"] - 1.0) <= 0.02
    return out


def template_table():
    rows = {}
    for name, t in TEMPLATES.items():
        h = t["height_nominal_m"]
        row = {"shape": t["shape"], "height_nominal_m": h, "height_range_m": t["height_range_m"],
               "crown_ratio": t["crown_ratio"], "crown_base_m": h * (1.0 - t["crown_ratio"]),
               "crown_depth_m": h * t["crown_ratio"]}
        if t["group"] is not None:
            g = t["group"]
            cd = crown_diameter_m(g, h)
            c = J17_CROWN[g]
            se = c["sigma_ln"]  # PI half-width ~ z90 sigma (1 + 1/n + ...)^1/2, n > 3000
            row.update({"j17_group": list(g), "crown_diameter_m": cd,
                        "crown_diameter_pi90_m": [cd * math.exp(-Z90 * se), cd * math.exp(Z90 * se)],
                        "crown_sigma_ln": se, "j17_height_range_m": c["h_range_m"],
                        "below_j17_data": h < c["h_range_m"][0]})
            if t["trunk"]:
                d = stem_diameter_cm(g, h, cd)
                row.update({"stem_diameter_cm": d, "stem_cv_pct": J17_TABLE_S4[g]["cv_pct"]})
            if name == "conifer":
                cl = row["crown_depth_m"]
                r0 = cd / 2.0
                row["crown_volume_m3"] = math.pi * r0**2 * (t["cylinder_fraction"] * cl) + math.pi * r0**2 * (
                    (1.0 - t["cylinder_fraction"]) * cl) / 3.0
            elif name == "broadleaf":
                row["crown_volume_m3"] = 4.0 / 3.0 * math.pi * (cd / 2.0) ** 2 * (row["crown_depth_m"] / 2.0)
            else:
                row["crown_volume_m3"] = 2.0 / 3.0 * math.pi * (cd / 2.0) ** 2 * h
        else:
            row.update({"width_nominal_m": t["width_nominal_m"], "width_range_m": t["width_range_m"],
                        "segment_length_m": t["segment_length_m"],
                        "crown_volume_m3_per_m": math.pi * (t["width_nominal_m"] / 2.0) * h / 2.0})
        rows[name] = row
    return rows


# ---- 2b kappa ------------------------------------------------------------------------------------
CONIFER_TYPES = {"boreal", "sparse pine"}
BROADLEAF_TYPES = {"tropical", "tropical primary", "tropical secondary", "dense mountainous temperate"}
# Representative value of a range entry (interpretation, recorded): the value the review states as
# the mean or best fit; otherwise the midpoint of the printed range.
RANGE_REPRESENTATIVE = {
    "Treuhaft et al. 1996 [3]": (float(np.median([0.11, 0.22, 0.12, 0.24, 0.21, 0.42])),
                                 "median of the six printed frozen/thawed values"),
    "Garestier et al. 2008 [39]": (1.6, "review: '1.6 dB/m the mean value'"),
    "Hajnsek et al. 2009 [41]": (0.3, "review: '0.3 dB/m mean value'"),
    "Praks et al. 2012 [43]": (0.4, "review: '0.4; estimates up to 0.8'"),
    "Torano-Caicoya et al. 2016 [47]": (0.1, "review: '0.1 dB/m the best fit'"),
}


def kappa_table():
    rows = refs.load_r5()
    out = {}
    for band in ("C", "X"):
        for group, types in (("conifer", CONIFER_TYPES), ("broadleaf", BROADLEAF_TYPES)):
            used, reported = [], []
            for r in rows:
                bands = {"C and X": {"C", "X"}}.get(r["band"], {r["band"]})
                if band not in bands or r["forest_type"] not in types:
                    continue
                lo, hi = r["kappa_db_per_m_low"], r["kappa_db_per_m_high"]
                entry = {"reference": r["reference"], "forest_type": r["forest_type"],
                         "polarization": r["polarization"], "incidence_deg": r["incidence_deg"],
                         "low": lo, "high": hi, "kind": r["kind"]}
                reason = None
                if r["kind"] == "assumed":
                    reason = "assumed (reported, not used)"
                elif r["polarization"] == "HV":
                    reason = "HV only (reported, not used)"
                elif r["incidence_deg"] not in ("", None) and float(r["incidence_deg"]) == 0.0:
                    reason = "nadir only (reported, not used)"
                if reason:
                    entry["excluded"] = reason
                    reported.append(entry)
                    continue
                if lo == hi:
                    entry["value"], entry["value_rule"] = lo, "printed single value"
                elif r["reference"] in RANGE_REPRESENTATIVE:
                    entry["value"], entry["value_rule"] = RANGE_REPRESENTATIVE[r["reference"]]
                else:
                    entry["value"], entry["value_rule"] = 0.5 * (lo + hi), "midpoint of the printed range"
                used.append(entry)
            if used:
                vals = np.array([e["value"] for e in used])
                nominal = float(np.median(vals))
                rng = [float(min(e["low"] for e in used)), float(max(e["high"] for e in used))]
            else:
                nominal, rng = None, None
            out[(band, group)] = {"nominal_db_per_m": nominal, "range_db_per_m": rng, "used": used,
                                  "reported": reported}
    # C-band broadleaf: no usable entry. Recommended fallback (flagged): the C-band median of all
    # usable forest entries (all are boreal), range the same.
    if out[("C", "broadleaf")]["nominal_db_per_m"] is None:
        src = out[("C", "conifer")]
        out[("C", "broadleaf")].update({"nominal_db_per_m": src["nominal_db_per_m"],
                                         "range_db_per_m": src["range_db_per_m"],
                                         "fallback": "no usable C-band broadleaf entry in R5; the C-band "
                                                     "median of all usable forest entries is used (flagged)"})
    for v in out.values():
        if v["nominal_db_per_m"] is not None:
            v["nominal_np_per_m"] = v["nominal_db_per_m"] / refs.DB_PER_NEPER
            v["range_np_per_m"] = [x / refs.DB_PER_NEPER for x in v["range_db_per_m"]]
    return out


def gamma_ref_db(band, pol):
    """Mean over the grid of sigma0_ref,dB - 10 log10 cos(theta) for 'trees' (2b)."""
    if band == "X":
        ref = refs.load_r1()[("trees", pol)]
        return float(np.mean(ref["sigma0_db"] - 10.0 * np.log10(np.cos(np.radians(ref["theta"])))))
    return refs.load_r4()[pol]["gamma_db"]


def tree_reference(band, pol):
    if band == "X":
        return refs.load_r1()[("trees", pol)]
    return refs.r4_reference(pol, refs.THETA_GRID_DEG)


def closed_canopy(gamma_v, kappa_np, depth_m, sigma_g, sigma_tg, theta):
    att = np.exp(-2.0 * kappa_np * depth_m / np.cos(theta))
    return gamma_v * np.cos(theta) * (1.0 - att) + att * (sigma_g + sigma_tg), att


def study2(soil_model, wcm_result):
    theta = np.radians(refs.THETA_GRID_DEG)
    templates = template_table()
    kappa = kappa_table()
    ns = refs.NOMINAL_SOIL
    sigma_g = {}
    for band in ("X", "C"):
        b = refs.BANDS[band]
        hh, vv = [], []
        for t in theta:
            h, v = soil.model_sigma(soil_model, b["k_rad_per_m"], b["frequency_hz"],
                                    np.array([ns["s_cm"] / 100.0]), np.array([ns["l_cm"] / 100.0]),
                                    np.array([ns["mv"]]), t)
            hh.append(float(h[0]))
            vv.append(float(v[0]))
        sigma_g[band] = {"HH": np.array(hh), "VV": np.array(vv)}

    volume = {}
    for name in ("broadleaf", "conifer"):
        for band in ("X", "C"):
            k = kappa[(band, name)]
            for pol in ("HH", "VV"):
                g_db = gamma_ref_db(band, pol)
                volume[(name, band, pol)] = {
                    "kappa_db_per_m": k["nominal_db_per_m"], "kappa_np_per_m": k["nominal_np_per_m"],
                    "gamma_ref_db": g_db,
                    "sigma_v_m2_per_m3": 2.0 * k["nominal_np_per_m"] * refs.from_db(g_db).item(),
                    "sigma_v_range": [2.0 * x * refs.from_db(g_db).item() for x in k["range_np_per_m"]],
                }
    # Shrub and hedgerow: kappa d = B V with the crop B; sigma_v = 2 kappa A V (WCM slab identity).
    shrub_d = templates["shrub"]["crown_depth_m"]
    v_crop = wcm.NOMINAL_STATE["crop"]["ndvi"]
    for band in ("X", "C"):
        crop = wcm_result["classes"]["crop"]
        b_val = crop["C"]["B"] if band == "C" else crop["X"]["B_placeholder"]
        kappa_np = b_val * v_crop / shrub_d
        for pol in ("HH", "VV"):
            a_val = crop["C"]["A"] if band == "C" else crop["X"]["fits_by_B_multiplier"]["1"][pol]["A"]
            entry = {"kappa_np_per_m": kappa_np, "kappa_db_per_m": kappa_np * refs.DB_PER_NEPER,
                     "sigma_v_m2_per_m3": 2.0 * kappa_np * a_val * v_crop,
                     "flag": "not sourced: crop B (X: placeholder B_X = B_C) and A analogue, depth = shrub height"}
            volume[("shrub", band, pol)] = entry
            volume[("hedgerow", band, pol)] = dict(entry, flag=entry["flag"] + "; hedgerow reuses shrub")

    # 2c closed-canopy rule.
    checks = {}
    for name in ("broadleaf", "conifer"):
        t = templates[name]
        depth = t["crown_depth_m"]
        cd = t["crown_diameter_m"]
        a_trunk = t["stem_diameter_cm"] / 200.0
        h_trunk = t["crown_base_m"]
        density = 1.0 / (math.pi * cd**2 / 4.0)
        for band in ("X", "C"):
            k_band = refs.BANDS[band]["k_rad_per_m"]
            for pol in ("HH", "VV"):
                vol = volume[(name, band, pol)]
                gamma_v = refs.from_db(vol["gamma_ref_db"]).item()
                ref = tree_reference(band, pol)
                gated = not (name == "conifer" and band == "C")
                res = {"gated": gated, "depth_m": depth}
                for label, kap in (("nominal", vol["kappa_np_per_m"]),
                                   ("kappa_min", kappa[(band, name)]["range_np_per_m"][0]),
                                   ("kappa_max", kappa[(band, name)]["range_np_per_m"][1])):
                    gv = vol["gamma_ref_db"]  # sigma_v = 2 kappa gamma_ref keeps gamma_v = gamma_ref
                    sig, att = closed_canopy(refs.from_db(gv), kap, depth, sigma_g[band][pol], 0.0, theta)
                    model_db = 10.0 * np.log10(sig)
                    rows = []
                    for th, rdb, err in zip(ref["theta"], ref["sigma0_db"], ref["error_db"]):
                        i = int(np.argmin(np.abs(refs.THETA_GRID_DEG - th)))
                        tol = float(refs.tolerance_db(err))
                        diff = float(model_db[i] - rdb)
                        rows.append({"theta_deg": float(th), "model_db": float(model_db[i]), "ref_db": float(rdb),
                                     "diff_db": diff, "T_db": tol, "excess_db": abs(diff) - tol,
                                     "pass": abs(diff) <= tol, "two_way_transmissivity": float(att[i])})
                    res[label] = {"rows": rows, "pass": all(r["pass"] for r in rows),
                                  "max_excess_db": max(r["excess_db"] for r in rows)}
                # Which kappa inside the R5 range would pass (reported).
                k_lo, k_hi = kappa[(band, name)]["range_np_per_m"]
                scan = np.linspace(k_lo, k_hi, 801)
                ok = []
                for kap in scan:
                    sig, _ = closed_canopy(refs.from_db(vol["gamma_ref_db"]), kap, depth, sigma_g[band][pol],
                                           0.0, theta)
                    model_db = 10.0 * np.log10(sig)
                    passed = True
                    for th, rdb, err in zip(ref["theta"], ref["sigma0_db"], ref["error_db"]):
                        i = int(np.argmin(np.abs(refs.THETA_GRID_DEG - th)))
                        passed &= abs(model_db[i] - rdb) <= float(refs.tolerance_db(err))
                    ok.append(passed)
                ok = np.array(ok)
                res["kappa_passing_db_per_m"] = (
                    [float(scan[ok].min() * refs.DB_PER_NEPER), float(scan[ok].max() * refs.DB_PER_NEPER)]
                    if ok.any() else None)
                res["kappa_passing_contiguous"] = bool(ok.any() and np.all(ok[np.argmax(ok):len(ok) - np.argmax(ok[::-1])]))
                # Trunk-ground share at nominal kappa: perfect-reflector upper bound.
                sig0, att = closed_canopy(gamma_v, vol["kappa_np_per_m"], depth, sigma_g[band][pol], 0.0, theta)
                sigma_tg_tree = 4.0 * k_band * a_trunk * h_trunk**2 * np.sin(theta)
                sig_tg = density * sigma_tg_tree
                with_tg, _ = closed_canopy(gamma_v, vol["kappa_np_per_m"], depth, sigma_g[band][pol], sig_tg, theta)
                # Informational: the same bound times the nominal soil's coherent reflectivity.
                eps = soil.dobson85_permittivity(ns["mv"], refs.BANDS[band]["frequency_hz"])
                r_v, r_h = soil.fresnel(eps, theta)
                rp = np.abs(r_h if pol == "HH" else r_v) ** 2
                coh = np.exp(-4.0 * (k_band * ns["s_cm"] / 100.0 * np.cos(theta)) ** 2)
                with_tg_soil, _ = closed_canopy(gamma_v, vol["kappa_np_per_m"], depth, sigma_g[band][pol],
                                                sig_tg * rp * coh, theta)
                res["trunk_ground"] = {
                    "trunk_radius_m": a_trunk, "trunk_length_m": h_trunk, "trees_per_m2": density,
                    "sigma_tg_per_tree_m2": sigma_tg_tree.tolist(),
                    "share_upper_bound_db": (10.0 * np.log10(with_tg / sig0)).tolist(),
                    "share_with_nominal_soil_coherent_reflectivity_db":
                        (10.0 * np.log10(with_tg_soil / sig0)).tolist()}
                checks[(name, band, pol)] = res

    def eval_2c(name, band, pol, kappa_np):
        """Max excess of the 2c rule (sigma0_tg = 0) at a given kappa (Np/m)."""
        ref = tree_reference(band, pol)
        sig, _ = closed_canopy(refs.from_db(volume[(name, band, pol)]["gamma_ref_db"]), kappa_np,
                               templates[name]["crown_depth_m"], sigma_g[band][pol], 0.0, theta)
        model_db = 10.0 * np.log10(sig)
        excess = []
        for th, rdb, err in zip(ref["theta"], ref["sigma0_db"], ref["error_db"]):
            i = int(np.argmin(np.abs(refs.THETA_GRID_DEG - th)))
            excess.append(abs(model_db[i] - rdb) - float(refs.tolerance_db(err)))
        return {"kappa_db_per_m": kappa_np * refs.DB_PER_NEPER, "max_excess_db": float(max(excess)),
                "pass": bool(max(excess) <= 0.0)}

    # Follow-up: broadleaf X at kappa = 0.21 dB/m, and the BB20 dB-per-Np ambiguity (R5 values
    # doubled if BB20 used 20 log10 e = 8.686 dB/Np for a power coefficient, halved in the opposite case).
    broadleaf_x_021 = {pol: eval_2c("broadleaf", "X", pol, 0.21 / refs.DB_PER_NEPER) for pol in ("HH", "VV")}
    kappa_scale = {}
    for scale in (2.0, 0.5):
        kappa_scale[f"{scale:g}"] = {
            (name, band, pol): dict(eval_2c(name, band, pol, scale * kappa[(band, name)]["nominal_np_per_m"]),
                                    gated=checks[(name, band, pol)]["gated"])
            for name in ("broadleaf", "conifer") for band in ("X", "C") for pol in ("HH", "VV")}
    variation = {}
    for name in ("broadleaf", "conifer", "shrub"):
        t = templates[name]
        # vertical over horizontal semi-axis; the conifer's cone is treated as its bounding
        # ellipsoid for the lean projection (an approximation, reported)
        vertical = t["crown_depth_m"] if name == "shrub" else t["crown_depth_m"] / 2.0
        variation[name] = variation_checks(J17_CROWN[TEMPLATES[name]["group"]]["sigma_ln"],
                                           vertical / (t["crown_diameter_m"] / 2.0))
    return {"templates": templates, "variation": variation,
            "kappa": kappa, "volume": volume, "closed_canopy": checks,
            "broadleaf_x_kappa_0p21": broadleaf_x_021, "kappa_scale_sensitivity": kappa_scale,
            "sigma_g_nominal_db": {b: {p: (10.0 * np.log10(sigma_g[b][p])).tolist() for p in sigma_g[b]}
                                   for b in sigma_g}}


def check_crown_fit_file(path):
    """Compare J17_CROWN with a fresh templates_j17_fit.py output, if present (max |diff|)."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    worst = 0.0
    for s in data["subsets"]:
        key = (s["zone"], s["biome"], s["group"])
        c = J17_CROWN[key]
        worst = max(worst, abs(c["a"] - s["a"]), abs(c["b"] - s["b"]), abs(c["sigma_ln"] - s["sigma_ln"]))
    return worst
