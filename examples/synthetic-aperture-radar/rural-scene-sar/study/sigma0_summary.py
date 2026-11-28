# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Renders summary.md for Studies 1-2 from the results dictionary of sigma0_run.py."""

from __future__ import annotations

import numpy as np
import sigma0_refs as refs
import sigma0_wcm as wcm
import templates_study2 as study2

GRID = [int(t) for t in refs.THETA_GRID_DEG]


def _f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def _pf(ok):
    return "pass" if ok else "**FAIL**"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _soil_section(res):
    soil = res["study1"]["soil"]
    cands = soil["candidates"]
    lines = ["## Study 1c: soil model choice (fixed rule)", ""]
    rows = []
    for m, c in cands.items():
        gated = m in ("O04", "O92", "IEM")
        rows.append([m + ("" if gated else " (variant, reported only)"), _pf(c["s1_pass"]),
                     _f(c["max_excess_db"]), f"{c['argmax']['pol']} {c['argmax']['theta_deg']:.0f}°",
                     _f(c["validity"]["mass"], 3), _pf(c["v_pass"]), "not gated (UD89 SD not in hand)"])
    lines += [_table(["Candidate", "S1", "max excess dB, abs(m − ref) − T", "arg-max", "V mass", "V (≥ 0.9)", "S2"], rows), ""]
    lines += [f"**Decision: {soil['chosen']}** by rule step {soil['decision_rule']}.", ""]
    lines += ["m_M(θ, p) at X band (prior mean of σ⁰ in dB) against R1 soil_rock; cell = m_M (m_M − ref), "
              "**bold** where |m_M − ref| > T:", ""]
    for pol in ("HH", "VV"):
        ref_rows = {int(r["theta_deg"]): r for r in cands["O04"]["s1_rows"][pol]}
        rows = []
        for i, th in enumerate(GRID):
            if th not in ref_rows:
                continue
            row = [th, _f(ref_rows[th]["ref_db"]), _f(ref_rows[th]["T_db"])]
            for m, c in cands.items():
                r = {int(x["theta_deg"]): x for x in c["s1_rows"][pol]}[th]
                cell = f"{r['model_db']:.2f} ({r['diff_db']:+.2f})"
                row.append(cell if r["pass"] else f"**{cell}**")
            rows.append(row)
        lines += [f"{pol}:", "", _table(["θ°", "ref dB", "T dB"] + list(cands), rows), ""]
    ratio = soil["ref_pol_ratio_hh_minus_vv_db"]
    lines += ["Polarization ratio HH − VV (dB, reported): R1 soil_rock "
              + ", ".join(f"{float(k):.0f}° {v:+.2f}" for k, v in ratio.items()) + "; models at X "
              + "; ".join(f"{m} " + ", ".join(f"{v:+.2f}" for v in c["pol_ratio_hh_minus_vv_x_db"][:7])
                          for m, c in cands.items()) + " (20–50°).", ""]
    lines += ["5th/95th percentiles of σ⁰_M,dB over the prior (S2, reported) and C-band behavior "
              "(reported): see `soil_candidates.csv`. C-band m_M − X-band m_M (dB) at 20/40/60°: "
              + "; ".join(f"{m} HH {c['c_minus_x_db']['HH'][0]:+.2f}/{c['c_minus_x_db']['HH'][4]:+.2f}/"
                          f"{c['c_minus_x_db']['HH'][8]:+.2f}, VV {c['c_minus_x_db']['VV'][0]:+.2f}/"
                          f"{c['c_minus_x_db']['VV'][4]:+.2f}/{c['c_minus_x_db']['VV'][8]:+.2f}"
                          for m, c in cands.items()) + ".", ""]
    v = cands["IEM"]["validity"]
    lines += ["### Validity ranges", "",
              _table(["Model", "Range used", "Confirmed from", "V mass at X"], [
                  ["O04", "0.13 ≤ ks ≤ 6.98, 0.04 ≤ mv ≤ 0.291, 10–70°",
                   "C17 p. 6 (read); O02 Table II p. 1351, 95 % range of the data base O04 refits (read)",
                   _f(cands["O04"]["validity"]["mass"], 3) + " (mv > 0.291 is outside)"],
                  ["O92", "0.1 ≤ ks ≤ 6.0, 2.6 ≤ kl ≤ 19.7, 0.09 ≤ mv ≤ 0.31, 10–70°",
                   "**not confirmed**: O92 paywalled; values as restated in the study design", _f(cands["O92"]["validity"]["mass"], 3)],
                  ["IEM", "ks ≤ 3 and C17 eq. (10) (coupled ks, kl, θ) < 0.25",
                   "C17 eq. (10) p. 6 (read; secondary, citing F92)",
                   f"{v['box_parts']['ks']:.3f} (ks only); {v['mass_eq10_min_over_theta']:.3f} with eq. (10), "
                   "minimum over θ"],
                  ["I2EM", "–", "**not evaluated**: FC04 and UL14 not accessible", "–"]]), ""]
    c = res["checks"]
    lines += ["Checks: IEM → SPM limit at ks = 0.02 within "
              f"{c['spm_limit_max_abs_db']['X']:.3f} dB (both bands, both correlation functions); quadrature "
              "16 vs 24 Gauss–Legendre nodes per axis: max change "
              + ", ".join(f"{m} {x:.1e} dB" for m, x in c["quadrature_16_vs_24_max_abs_db"].items()) + ".", ""]
    return lines


def _water_road_section(res):
    lines = ["## Study 1a: water and road", "",
             "**Water (R6, e_ref = 0).** Azimuthal mean of linear σ⁰ (HH = VV/PR(φ) before averaging); "
             "XMOD2 port reproduces the digitized XMOD2 Fig. 6.3 within "
             f"{res['checks']['xmod2_port_vs_sc2_figure63_max_abs_db']:.2f} dB (reading error 0.15 dB). "
             "Recommended water model: these closed forms themselves (then |model − ref| = 0 ≤ T, pass).", ""]
    rows = {}
    for r in res["study1"]["water"]:
        rows.setdefault((r["band"], r["pol"], r["wind_mps"]), {})[int(r["theta_deg"])] = r["sigma0_db"]
    table = [[b, p, f"{w:g}"] + [_f(d.get(t)) for t in GRID] for (b, p, w), d in rows.items()]
    lines += [_table(["Band", "Pol", "U10 m/s"] + [f"{t}°" for t in GRID], table), ""]
    road = res["study1"]["road"]
    lines += [f"**Road (R1 roads, gated at X).** Design choice: the chosen soil model ({road['model']}) at one "
              f"smooth state fitted by least squares in dB to R1 roads (HH and VV): s = {road['s_cm']:.3f} cm "
              f"(ks = {road['ks_x']:.3f} at X), mv = {road['mv']:.3f} (inside the O92 box; l is not an O92 input "
              f"and is free inside 2.6 ≤ kl ≤ 19.7). 1b: {_pf(road['pass'])}, max excess {road['max_excess_db']:.2f} dB.", ""]
    rows = []
    for pol in ("HH", "VV"):
        rows.append([pol + " X diff"] + [f"{r['diff_db']:+.2f}" for r in road["rows"][pol]])
        rows.append([pol + " C (reported)"] + [_f(x) for x in road["c_band_db"][pol]])
    lines += [_table(["", *[f"{t}°" for t in GRID]], rows), ""]
    return lines


def _wcm_section(res):
    w = res["study1"]["wcm"]
    lines = ["## Study 1d: water-cloud parameters", "",
             f"Nominal soil under vegetation (design): prior center s = {w['nominal_soil']['s_cm']:.3f} cm, "
             f"l = {w['nominal_soil']['l_cm']:.2f} cm, mv = {w['nominal_soil']['mv']:.2f}. V = NDVI (the source's "
             "descriptor). B from Baghdadi et al. 2017 Table 2 p. 5 (C band, VV; one fit for crops and grasslands: "
             f"A = {wcm.BAGHDADI_2017['VV']['A']}, B = {wcm.BAGHDADI_2017['VV']['B']}). **X-band B is not sourced** "
             "(El Hajj 2016 and Graham & Harris 2003 refused download): the fits below use the placeholder "
             "B_X = B_C (flagged) and a sweep of B × {0.5, 1, 2, 4}.", ""]
    rows = []
    for cls, e in w["classes"].items():
        for mult, fit in e["X"]["fits_by_B_multiplier"].items():
            rows.append([cls, e["handbook_class"], e["V_ndvi"], f"{fit['B']:.3f} (×{mult})",
                         f"{fit['HH']['A']:.4f}", f"{_pf(fit['HH']['pass'])} ({fit['HH']['max_excess_db']:+.2f})",
                         f"{fit['VV']['A']:.4f}", f"{_pf(fit['VV']['pass'])} ({fit['VV']['max_excess_db']:+.2f})"])
    lines += [_table(["Class", "R1 class", "V (NDVI)", "B", "A HH", "1b HH (max excess dB)", "A VV",
                      "1b VV (max excess dB)"], rows), ""]
    rows = []
    for cls, e in w["classes"].items():
        for pol in ("HH", "VV"):
            d = e["X"]["diagnostic_joint_AB"][pol]
            rows.append([cls, pol, f"{d['A']:.4f}", f"{d['B']:.3f}", _f(d["rms_db"]), _f(d["max_abs_db"])])
    lines += ["Diagnostic only (not the fixed rule): joint A, B least squares at X:", "",
              _table(["Class", "Pol", "A", "B", "rms dB", "max abs diff dB"], rows), ""]
    rows = []
    for cls, e in w["classes"].items():
        sc = e["X"]["B_scan_A_only"]
        cell = {p: ("none" if sc["per_pol"][p]["B_passing_min"] is None else
                    f"{sc['per_pol'][p]['B_passing_min']:.3f}–{sc['per_pol'][p]['B_passing_max']:.3f}")
                for p in ("HH", "VV")}
        both = sc["both_pols"]
        rows.append([cls, cell["HH"], cell["VV"], "none" if both is None else f"{both[0]:.3f}–{both[1]:.3f}"])
    lines += ["The ×{0.5, 1, 2, 4} sweep above is coarse. A fine scan (801 log-spaced B in [0.05, 20], A-only fit, "
              "reported) gives the B values that pass 1b; B_X stays B_C by the fixed median rule (the only "
              "literature value):", "",
              _table(["Class", "passing B, HH", "passing B, VV", "passing B, both"], rows), ""]
    lines += ["A-range check (fixed rule: fitted A inside the literature A range widened by T): **not applicable** — "
              "no X-band literature A exists in hand, and at C band there is no reference to fit A to.", ""]
    rows = []
    for cls, e in w["classes"].items():
        for pol in ("HH", "VV"):
            rows.append([cls, pol] + [_f(x) for x in e["C"]["sigma0_db"][pol]])
    lines += [f"C band (reported, no reference): A = {wcm.BAGHDADI_2017['VV']['A']}, B = "
              f"{wcm.BAGHDADI_2017['VV']['B']} (VV values used for HH, flagged); B per kg m⁻² of VWC at the "
              "nominal state: " + ", ".join(f"{cls} {e['C']['B_vwc_per_kg_m2']:.3f}"
                                           for cls, e in w["classes"].items()) + ".", "",
              _table(["Class", "Pol", *[f"{t}°" for t in GRID]], rows), ""]
    sv = w["short_vegetation"]
    lines += ["short_vegetation consistency (reported): grass and shrub X means bracket R1 at "
              + "; ".join(f"{p} {sum(sv[p]['bracketed'])}/{len(sv[p]['bracketed'])} angles" for p in sv)
              + " (misses at 20–25°).", ""]
    h99 = w["forest_h99_sigma0_db_by_biomass"]
    lines += ["Forest, WCM form (report): H99 eq. (2) with C = 0.23, D = 0.05 per t/ha gives σ⁰ "
              + ", ".join(f"{b} t/ha {h99[b][0]:.2f}…{h99[b][-1]:.2f} dB" for b in h99)
              + f" over 20–60°, against R4 {w['forest_r4_sigma0_db']['HH'][0]:.2f}…"
              f"{w['forest_r4_sigma0_db']['HH'][-1]:.2f} dB (|diff| ≤ 0.1 dB; the canopy is saturated). "
              f"Pulliainen 1994 (BB20 Table 1): κ = {w['forest_pulliainen_kappa_db_per_m']} dB/m at C and X "
              "(reported; enters the 2b conifer median).", ""]
    return lines


def _delta_section(res):
    deltas = res["study1"]["calibration_delta"]
    lines = ["## Calibration correction Δ", "",
             "For every gated X-band (class, pol) whose uncorrected 1b max excess is > 0: Δ(θ) = a0 + a1·x + a2·x² "
             "dB, x = (θ − 40°)/20°, least squares to (ref − model) on the grid points where the reference exists. "
             "The model is exactly what the 1b gate compares: bare soil the O92 prior mean m_M, vegetated classes "
             "the 1d water-cloud model (B_X = B_C, fitted A, nominal state), road the fitted O92 state. Classes with "
             "uncorrected excess ≤ 0 get Δ ≡ 0. Forests are gated through 2c and κ (Study 2c), not through Δ. "
             "Full-precision coefficients: `calibration_delta.csv`.", ""]
    rows = []
    for d in deltas:
        rows.append([d["class"], d["pol"], "yes" if d["applied"] else "Δ ≡ 0", f"{d['a0']:.6f}", f"{d['a1']:.6f}",
                     f"{d['a2']:.6f}", f"{d['max_abs_delta_20_60_db']:.3f}",
                     f"{d['ref_theta_deg'][0]:.0f}–{d['ref_theta_deg'][1]:.0f}°",
                     f"{d['uncorrected_max_excess_db']:+.3f}", f"{d['corrected_max_excess_db']:+.3f}"])
    lines += [_table(["Class", "Pol", "Δ applied", "a0 dB", "a1 dB", "a2 dB", "max abs Δ on 20–60° dB",
                      "fit range", "uncorrected max excess dB", "corrected max excess dB"], rows), ""]
    lines += ["Bare-soil VV is fitted on 20–50° (R1 has no VV soil_rock point beyond 50°); its max |Δ| on 20–60° "
              "includes the extrapolation to 55–60°.", ""]
    return lines


def _study2_section(res):
    s2 = res["study2"]
    lines = ["## Study 2a: vegetation templates", ""]
    rows = []
    for name, t in s2["templates"].items():
        rows.append([name, t["shape"], f"{t['height_nominal_m']:g} ({t['height_range_m'][0]:g}–{t['height_range_m'][1]:g})",
                     t["crown_ratio"], _f(t.get("crown_diameter_m")),
                     "–" if "crown_diameter_pi90_m" not in t else
                     f"{t['crown_diameter_pi90_m'][0]:.2f}–{t['crown_diameter_pi90_m'][1]:.2f}",
                     _f(t.get("stem_diameter_cm"), 1), " ".join(t.get("j17_group", ["–"]))])
    lines += [_table(["Template", "Crown shape (design)", "H nominal (range) m (design)", "Crown ratio (design)",
                      "CD at H m", "CD 90 % PI m", "D cm (J17 S4)", "J17 group"], rows), ""]
    lines += ["- CD(H): ln CD = a + b ln H fitted to J17's released database (79 334 trees) per J17 subset; "
              "J17 itself has no CD(H) equation (open question). Constants in `templates_study2.py`; the fit "
              f"is reproduced by `templates_j17_fit.py` (max |constant − fit| "
              f"{_f(res['checks']['j17_crown_constants_vs_fit_max_abs'], 5)}).",
              "- D = α (H × CD)^β, J17 Appendix S4 Table S4 (Palearctic temperate mixed angiosperm α 0.694, β 0.730; "
              "Palearctic temperate coniferous gymnosperm α 0.974, β 0.748).",
              "- Shrub uses the broadleaf (angiosperm) CD(H) at 1–4 m, below 95 % of that subset's trees "
              f"(5th percentile of H {study2.J17_CROWN[study2.BROADLEAF_GROUP]['h_p05_m']} m; J17 keeps trees with "
              "H ≥ 1.3 m, D ≥ 1 cm): flagged extrapolation to shrubs. Hedgerow: design dimensions "
              "(Defra handbook not accessed); small trees in hedgerows use the broadleaf template.",
              "- Conifer: cone on a cylinder of 20 % of the crown length (design).", ""]
    rows = []
    for name, v in s2["variation"].items():
        for var, d in v.items():
            rows.append([name, var, f"{d['area']:.4f}", f"{d['volume']:.4f}", _pf(d["pass"]),
                         d.get("note", "") + (f" uncompensated area {d['area_uncompensated']:.4f}"
                                              if "area_uncompensated" in d else "")])
    lines += ["Variation rule (fixed: each variation zero-mean in crown horizontal area and volume within 2 %), "
              "mean ratio over 4·10⁵ instances (fixed seed):", "",
              _table(["Template", "Variation", "Mean area", "Mean volume", "Rule", "Note"], rows), ""]
    vr = study2.VARIATION
    lines += [f"Ranges (design choice): CD factor exp(σ z − c), z ~ N(0,1) truncated to the 90 % PI "
              f"(|z| ≤ 1.645), c sets E[CD²] = CD²; asymmetry CD_x/CD_y log-uniform in "
              f"[{vr['asymmetry_ratio'][0]:.3f}, {vr['asymmetry_ratio'][1]}] with CD_x CD_y = CD²; lean "
              f"{vr['lean_deg'][0]:g}–{vr['lean_deg'][1]:g}° (horizontal × proj^−½, vertical × proj per instance); "
              f"edge irregularity ε ∈ [{vr['edge_irregularity'][0]:g}, {vr['edge_irregularity'][1]}] over modes "
              f"{vr['edge_modes']}, r0 × (1 + ε²/2)^−½; rotation uniform.", ""]

    lines += ["## Study 2b: κ and σ_v", ""]
    rows = []
    for key, k in s2["kappa"].items():
        band, group = key if isinstance(key, tuple) else key.split("|")
        rows.append([band, group, _f(k["nominal_db_per_m"], 3),
                     f"{k['range_db_per_m'][0]:g}–{k['range_db_per_m'][1]:g}",
                     _f(k["nominal_np_per_m"], 4), len(k["used"]), len(k["reported"]), k.get("fallback", "")])
    lines += [_table(["Band", "Group", "κ nominal dB/m", "range dB/m", "κ Np/m", "entries used", "reported only",
                      "note"], rows), "",
              "Entries and the value taken from each range entry: `kappa_entries.csv` (rule: the value the review "
              "states as mean/best fit, else the midpoint; Treuhaft 1996: median of its six printed values).", ""]
    rows = []
    for key, v in s2["volume"].items():
        name, band, pol = key if isinstance(key, tuple) else key.split("|")
        rows.append([name, band, pol, _f(v["kappa_db_per_m"], 3), _f(v.get("gamma_ref_db")),
                     f"{v['sigma_v_m2_per_m3']:.4g}", v.get("flag", "σ_v = 2κγ_ref")])
    lines += [_table(["Template", "Band", "Pol", "κ dB/m", "γ_ref dB", "σ_v m²/m³", "source"], rows), ""]

    lines += ["## Study 2c: closed-canopy consistency (fixed rule)", "",
              "Slab at nominal height, crown depth d = crown ratio × H, closure 1, σ⁰_g = chosen soil model at the "
              "nominal soil state, σ⁰_tg = 0; |σ⁰_closed − ref| ≤ T on the grid.", ""]
    rows = []
    for key, c in s2["closed_canopy"].items():
        name, band, pol = key if isinstance(key, tuple) else key.split("|")
        kp = c["kappa_passing_db_per_m"]
        tg = c["trunk_ground"]
        rows.append([name, band, pol, "gated" if c["gated"] else "report", _f(c["depth_m"], 1),
                     f"{_pf(c['nominal']['pass'])} ({c['nominal']['max_excess_db']:+.2f})",
                     f"{_pf(c['kappa_min']['pass'])} / {_pf(c['kappa_max']['pass'])}",
                     "none" if kp is None else f"{kp[0]:.3f}–{kp[1]:.3f}",
                     f"{min(tg['share_upper_bound_db']):.1f}…{max(tg['share_upper_bound_db']):.1f}",
                     f"{max(tg['share_with_nominal_soil_coherent_reflectivity_db']):.2f}"])
    lines += [_table(["Template", "Band", "Pol", "Status", "d m", "nominal κ (max excess dB)",
                      "κ min / κ max of R5", "passing κ dB/m (in R5 range)", "trunk–ground share, PEC upper "
                      "bound dB", "share with soil coherent reflectivity, max dB"], rows), ""]
    bx = s2["closed_canopy"].get(("broadleaf", "X", "HH")) or s2["closed_canopy"].get("broadleaf|X|HH")
    lines += ["Residual by θ (nominal κ, broadleaf X HH, dB): "
              + ", ".join(f"{int(r['theta_deg'])}° {r['diff_db']:+.2f}" for r in bx["nominal"]["rows"])
              + ". The failure is not only angular shape: at κ = 0.125 dB/m the two-way transmissivity is "
              + f"{bx['nominal']['rows'][0]['two_way_transmissivity']:.2f}–"
              + f"{bx['nominal']['rows'][-1]['two_way_transmissivity']:.2f}, so the bright soil adds up to "
              + f"{max(r['diff_db'] for r in bx['nominal']['rows']):.1f} dB.",
              "",
              "Broadleaf X at κ = 0.21 dB/m: "
              + ", ".join(f"{p} {_pf(v['pass'])} (max excess {v['max_excess_db']:+.2f} dB)"
                          for p, v in s2["broadleaf_x_kappa_0p21"].items()) + ".", ""]
    rows = []
    for key in s2["kappa_scale_sensitivity"]["2"]:
        name, band, pol = key if isinstance(key, tuple) else key.split("|")
        d2, dh = s2["kappa_scale_sensitivity"]["2"][key], s2["kappa_scale_sensitivity"]["0.5"][key]
        rows.append([name, band, pol, "gated" if d2["gated"] else "report",
                     f"{d2['kappa_db_per_m']:.3f}", f"{_pf(d2['pass'])} ({d2['max_excess_db']:+.2f})",
                     f"{dh['kappa_db_per_m']:.3f}", f"{_pf(dh['pass'])} ({dh['max_excess_db']:+.2f})"])
    lines += ["κ unit sensitivity (BB20 dB per neper, open question 7b): 2c at twice and half the R5 median κ "
              "(values in the table are the R5 dB/m numbers rescaled; conversion 4.343 dB/Np kept):", "",
              _table(["Template", "Band", "Pol", "Status", "κ ×2 dB/m", "2c at ×2 (max excess dB)", "κ ×0.5 dB/m",
                      "2c at ×0.5 (max excess dB)"], rows), "",
              "Trunk–ground: per tree 4 k a h_t² sin θ (PEC cylinder of the J17 stem radius and crown-base length "
              "over a perfect flat reflector), trees per m² = 1/(π CD²/4). This bound "
              f"(+{_tg(s2)['pec_min']:.0f} to +{_tg(s2)['pec_max']:.0f} dB) is far above any physical value; with the "
              "nominal soil's coherent reflectivity |R_p|² exp(−4k²s²cos²θ) the share is ≤ "
              f"{_tg(s2)['soil_max']['X']:.2f} dB at X and ≤ {_tg(s2)['soil_max']['C']:.2f} dB at C. "
              "The trunk–ground closed form of the clutter must include that reflectivity.", ""]
    return lines


def _scale_summary(s2, scale):
    d = s2["kappa_scale_sensitivity"][scale]
    fails = [("|".join(k) if isinstance(k, tuple) else k) + f" {v['max_excess_db']:+.2f} dB"
             for k, v in d.items() if not v["pass"]]
    worst = max(v["max_excess_db"] for v in d.values())
    if not fails:
        return f"worst max excess {worst:+.2f} dB"
    return "FAIL: " + ", ".join(fails)


def _tg(s2):
    pec, soil_max = [], {"X": 0.0, "C": 0.0}
    for key, c in s2["closed_canopy"].items():
        band = key[1] if isinstance(key, tuple) else key.split("|")[1]
        pec += c["trunk_ground"]["share_upper_bound_db"]
        soil_max[band] = max(soil_max[band], max(c["trunk_ground"]["share_with_nominal_soil_coherent_reflectivity_db"]))
    return {"pec_min": min(pec), "pec_max": max(pec), "soil_max": soil_max}


SOURCES = """## Parameter values and sources

| Parameter | Value | Source or design choice |
|---|---|---|
| Bands, grid, T | X 9.65 GHz, C 5.405 GHz; θ 20–60° step 5; T = 1.5 dB + e_ref | study design |
| Soil prior | s 0.25–2.9 cm, l 1.3–9.7 cm, mv 0.09–0.31, uniform | study design (1c) |
| Soil texture | sand 0.40, clay 0.20, ρ_b 1.4 g/cm³ | study design (1c) |
| ρ_s, temperature | 2.66 g/cm³, 20 °C | D85 specific density (restated); design |
| D85 ε(mv) | α 0.65, ε_s, β′, β″, σ_eff, Stogryn free water | D85 restated: ISPRS XLIII-B3-2022 p. 250; UL14 eq. 4.68 via SENSE (`sigma0_soil.py`) |
| O04 | p, q, σ_hv coefficients | O02 eqs. (12), (15) pp. 1351–1352 (read); C17 eqs. (6), (8), (9) pp. 5–6 (read) |
| O92 | p, σ_vv | C17 eqs. (2)–(4) p. 5 (read); σ_vv form from SENSE `oh1992.py` (UL14 §10.5) |
| IEM | single scattering, W⁽ⁿ⁾ | C17 eqs. (10)–(21) pp. 6–7 (read), two misprints corrected, F_hh replaced (see open questions) |
| Correlation function | exponential s < 1.5 cm, Gaussian s ≥ 1.5 cm | B11, restated in C17 p. 3 (read) |
| Nominal soil state | prior center: s 1.575 cm, l 5.5 cm, mv 0.20 | design choice |
| Water | CMOD5.N, XMOD2, Mouche, TS-X ratio | `tests/sea_clutter/published_references.hpp` (ported) |
| Road state | fitted smooth state of the chosen soil model | design choice (fit to R1 roads) |
| WCM A, B at C | A 0.0950, B 0.5513 (VV, NDVI) | Baghdadi et al. 2017 Table 2 p. 5 (read) |
| WCM B at X | placeholder = B_C | **not sourced** (flagged) |
| Nominal NDVI / VWC | grass 0.65 / 0.5; crop, shrub 0.75 / 1.5 kg m⁻² | design choice |
| Crown CD(H) | ln CD = a + b ln H per J17 subset | fit to J17 database (figshare 3413539, md5 5a9e5c0e…) |
| Stem D | α (H·CD)^β | J17 Appendix S4 Table S4 (read) |
| Crown ratio | broadleaf 0.6, conifer 0.7, shrub/hedgerow 1.0 | design choice (Hasenauer & Monserud 1996 not accessible) |
| Template heights | broadleaf 20 m (8–30), conifer 20 m (8–35), shrub 2 m (1–4), hedgerow 2.5 m (1.5–4) × 2 m wide | design choice |
| Variation ranges | asymmetry ≤ 1.3, lean ≤ 5°, edge ε ≤ 0.15, rotation uniform | design choice |
| κ | R5 per 2b rule | BB20 Tables 1–2 via R5 |
| σ_v (forest) | 2κγ_ref | Study 2b rule with R1 trees (X), R4 (C) |
| σ_v, κ (shrub, hedgerow) | κd = B·V, σ_v = 2κAV | Study 2b rule analogue (flagged) |
| Calibration Δ(θ) | quadratic in x = (θ − 40°)/20°, `calibration_delta.csv` | least-squares fit (this study, Δ section) |
"""


def _open_questions(res):
    soil = res["study1"]["soil"]
    o92 = soil["candidates"]["O92"]
    s2 = res["study2"]
    cc = s2["closed_canopy"]

    def kp(key):
        c = cc.get(key) or cc.get("|".join(key))
        return c["kappa_passing_db_per_m"]

    bx = kp(("broadleaf", "X", "HH"))
    bv = kp(("broadleaf", "X", "VV"))
    w = res["study1"]["wcm"]["classes"]
    gv = w["grass"]["X"]["fits_by_B_multiplier"]["1"]["VV"]["max_excess_db"]
    gs = w["grass"]["X"]["B_scan_A_only"]["per_pol"]
    b021 = s2["broadleaf_x_kappa_0p21"]
    ratio = list(soil["ref_pol_ratio_hh_minus_vv_db"].values())
    tg = _tg(s2)
    bxc = cc.get(("broadleaf", "X", "HH")) or cc.get("broadleaf|X|HH")
    soil_add = max(r["diff_db"] for r in bxc["nominal"]["rows"])
    return [
        "## Open questions (each with the recommended answer)", "",
        f"1. **Soil model (rule 2 applies).** No candidate passes S1; {soil['chosen']} has the smallest max excess "
        f"({o92['max_excess_db']:.2f} dB at {o92['argmax']['pol']} {o92['argmax']['theta_deg']:.0f}°). R1 soil_rock "
        f"has HH − VV = {ratio[0]:+.1f} dB at 20° falling to {ratio[-1]:+.1f} dB at 50°; O04 and O92 give HH − VV "
        "between −0.2 and −0.7 dB and the IEM gives a rising HH − VV, so no candidate follows the reference's "
        "polarization trend and none can meet HH and VV at 20–30° together. *Recommended:* log O92 as the soil "
        "model, note the R1 polarization anomaly (a possible digitization or handbook-pooling artifact), "
        "and re-check S1 when UD89 is in hand.",
        "2. **O92 validity range unconfirmed.** O92 is paywalled; its range is the restated one. *Recommended:* "
        "accept (V mass 1.0, margin large), confirm when the paper is obtained.",
        "3. **IEM F_hh (C17 eq. 16).** As printed it misses the SPM limit by up to 1.8 dB; the F92 standard form "
        "reproduces SPM to 0.008 dB and is used. C17's prefactors k/2, k/8 and the middle power are also "
        "misprints (dimensions). *Recommended:* accept the corrected form; only the IEM results depend on it.",
        "4. **I2EM not evaluated** (FC04/UL14 not accessible). The reported variant with R(0) for ks·kl ≥ "
        f"1.2√|ε| has max excess {soil['candidates']['IEM_R0switch']['max_excess_db']:.2f} dB, still above O92, "
        "and its V mass is the IEM's (0.35). *Recommended:* no action; the decision does not depend on it.",
        "5. **X-band water-cloud B not sourced** (El Hajj 2016, Graham & Harris 2003 refused download), so the 1d "
        f"median rule cannot be applied at X. With B_X = B_C: crop and shrub pass 1b; grass HH passes and grass VV "
        f"fails by {gv:.2f} dB. The ×{{0.5, 1, 2, 4}} sweep was coarse: under the A-only fit grass VV passes for "
        f"B {gs['VV']['B_passing_min']:.3f}–{gs['VV']['B_passing_max']:.3f} (e.g. B = 0.971 = 1.76 B_C) and grass HH "
        f"for B {gs['HH']['B_passing_min']:.3f}–{gs['HH']['B_passing_max']:.3f}; no single B passes both. B_X "
        "stays B_C by the fixed median rule (the only literature value), and the grass-VV excess is removed by "
        "the calibration correction Δ. *Recommended:* obtain El Hajj 2016's X-band WCM table and re-run.",
        "6. **C-band WCM HH parameters** are Baghdadi's VV values (only VV fitted). *Recommended:* accept for the "
        "reported C-band cases.",
        f"7. **2c broadleaf X fails at nominal κ** (0.125 dB/m: canopy too transparent, ground adds up to "
        f"{soil_add:.1f} dB). "
        f"Passing κ inside the R5 range: HH {bx[0]:.3f}–{bx[1]:.3f}, VV {bv[0]:.3f}–{bv[1]:.3f} dB/m. *Recommended:* "
        "set the X broadleaf κ to the smallest value passing both (rounded up), which stays inside its R5 range "
        "(the rule keeps κ inside R5 'in every case'); conifer X and broadleaf C pass at nominal κ. At "
        f"κ = 0.21 dB/m: HH {_pf(b021['HH']['pass'])} ({b021['HH']['max_excess_db']:+.2f} dB), VV "
        f"{_pf(b021['VV']['pass'])} ({b021['VV']['max_excess_db']:+.2f} dB).",
        "7b. **BB20 dB per neper (4.343 or 8.686).** R5 gives κ in dB/m and the study converts with 4.343 dB/Np "
        "(power). If BB20's dB/m values came from 20 log10 e = 8.686 dB/Np, the power κ in Np/m is half of what is "
        "used here; if the opposite holds, double. Effect on 2c (table in Study 2c): at the doubled medians "
        f"{_scale_summary(s2, '2')}; at the halved medians {_scale_summary(s2, '0.5')}. *Recommended:* keep 4.343 (BB20 eq. 1 uses σ as a one-way power "
        "extinction, exp(−2σh/cos θ)), and confirm against one original paper (e.g. Askne 2017) when accessible.",
        "8. **C-band broadleaf κ** has no usable R5 entry (only Cartus 2019, 'assumed'). *Recommended:* the C-band "
        "median of all usable forest entries (0.36 dB/m, all boreal), as used here, flagged.",
        "9. **J17 has no CD(H) equation.** *Recommended:* accept the fit to J17's own database for the same "
        "subsets (this study) as the 2a source; record the J17 Table S4 rows for the stem.",
        "10. **Crown ratio, template heights, hedgerow size** are design choices (Hasenauer & Monserud 1996 and the "
        "Defra handbook were not accessed). *Recommended:* accept; revisit at the terrain visual review.",
        f"11. **Trunk–ground share.** The PEC/perfect-reflector bound is +{tg['pec_min']:.0f} to "
        f"+{tg['pec_max']:.0f} dB (meaningless as a share); with the nominal soil's coherent reflectivity it is ≤ "
        f"{max(tg['soil_max'].values()):.1f} dB. *Recommended:* the clutter's trunk–ground "
        "closed form must include the ground's coherent reflectivity and a dielectric trunk.",
        "12. **Road model.** One fitted smooth O92 state passes 1b at X. *Recommended:* accept; C band reported.",
        "13. **Water.** *Recommended:* the water class evaluates the R6 closed forms directly (e_ref = 0, exact).",
        "",
    ]


def render(res):
    lines = ["# Studies 1–2: σ⁰ references, soil model, water-cloud parameters, vegetation templates", "",
             "Generated by `examples/synthetic-aperture-radar/rural-scene-sar/study/sigma0_run.py` from the fixed "
             "rules of Studies 1–2. Machine-readable: "
             "`results.json` and the CSV files in this directory.", ""]
    lines += _soil_section(res)
    lines += _water_road_section(res)
    lines += _wcm_section(res)
    lines += _delta_section(res)
    lines += _study2_section(res)
    lines += [SOURCES]
    lines += _open_questions(res)
    return "\n".join(lines) + "\n"
