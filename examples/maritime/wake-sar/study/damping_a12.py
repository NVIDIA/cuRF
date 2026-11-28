# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The resonant elastic-film damping (a) and the H16 breaking-crest suppression variant (b);
the variant choice on Gade et al., the held-out test on Ermakov et al. (2012) with the clean
Bragg-share filter, the confirmation on Ermakov et al. (2018) Table 2, and the outcome rule.

Models: "pre" (the earlier damping form, c_tau = 0), "V_a" ((a) alone), "V_ab" ((a) + (b)). The
wind-input reduction stays inactive (c_tau = 0). Evaluation as the c_tau fit (damping_c4.py): VV
unless stated, the unknown look as the mean over four, a 60 dB cap on a zero slick sigma0.

    python damping_a12.py --run-dir DIR [--workers N]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import film_common as fc
import numpy as np
from damping_c4 import CAP_DB, SIGMA_DIG_DB, SIGMA_OBS_DB, fit_points, held_out_points, rows

SPEED_OF_LIGHT = 299_792_458.0
E18_MODULUS = 0.0316  # the geometric mean of E18's 25-40 mN/m


def evaluate(point, model, overrides=None):
    """Per look: (C_total, C_Bragg spectral at k_B, C_breaking term), dB, positive when dark."""
    fc.configure_model(model)
    p = dict(point, **(overrides or {}))
    clean = fc.band_state_from(fc.spectrum_for(p["U10"], 0.0), "X", k_radar=p["k_radar"])
    slick = fc.band_state_from(fc.spectrum_for(p["U10"], p["E"]), "X", k_radar=p["k_radar"])
    k_b = 2.0 * p["k_radar"] * math.sin(math.radians(p["incidence_deg"]))
    out = []
    for phi in p["looks"]:
        a = fc.sigma0(clean, p["incidence_deg"], phi, p["pol"])
        b = fc.sigma0(slick, p["incidence_deg"], phi, p["pol"])
        total = min(CAP_DB, float(fc.db(a["total"] / b["total"]))) if b["total"] > 0 else CAP_DB
        bc = float(clean.spectrum.folded(k_b, phi))
        bs = float(slick.spectrum.folded(k_b, phi))
        bragg = float(fc.db(bc / bs)) if bs > 0 else math.inf
        breaking = float(fc.db(a["breaking"] / b["breaking"])) if b["breaking"] > 0 else math.inf
        out.append((total, bragg, breaking))
    return out


def _task(task):
    point, model, overrides = task
    return evaluate(point, model, overrides)


def clean_bragg_share(point):
    clean = fc.band_state_from(fc.spectrum_for(point["U10"], 0.0), "X", k_radar=point["k_radar"])
    shares = []
    for phi in point["looks"]:
        v = fc.sigma0(clean, point["incidence_deg"], phi, "VV")
        shares.append(v["bragg"] / v["total"])
    return float(np.mean(shares))


def wind_at_10m(speed_at_height, height=6.0):
    """U10 whose KHCC log profile gives speed_at_height at height (bisection)."""
    low, high = 0.5 * speed_at_height, 2.0 * speed_at_height
    for _ in range(100):
        middle = 0.5 * (low + high)
        if fc.kd.wind_at_height(fc.kd.wind_from_speed(middle), height) < speed_at_height:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def confirmation_points():
    out = []
    for r in rows(fc.REFERENCE_DIR / "slick_contrast_ermakov2018.csv"):
        if r["date"] == "2014-08-31":
            continue
        u6 = float(r["U_m_s"])
        f = float(r["frequency_GHz"]) * 1e9
        for pol, column in (("VV", "K_VV"), ("HH", "K_HH")):
            printed = r[column]
            decimals = len(printed.split(".")[1]) if "." in printed else 0
            value = float(printed)
            out.append({"source": "E18", "condition": f"{r['date']} {r['sensor']} {r['transect']} {r['band']}",
                        "instrument": r["sensor"], "band": r["band"], "U6": u6, "U10": wind_at_10m(u6),
                        "wind_range_6m": (u6 - 0.5, u6 + 0.5), "incidence_deg": float(r["incidence_deg"]),
                        "k_radar": 2 * math.pi * f / SPEED_OF_LIGHT, "E": E18_MODULUS,
                        "looks": (math.radians(float(r["kV_deg"])),), "look_kind": "stated", "pol": pol,
                        "published_db": 10 * math.log10(value),
                        "sigma_dig_db": 4.343 * (10.0 ** -decimals / 2) / (math.sqrt(3) * value),
                        "K_Bragg_db": 10 * math.log10(float(r["K_Bragg"])), "K_NBC_db": 10 * math.log10(float(r["K_NBC"]))})
    return out


class Runner:
    def __init__(self, workers):
        self.pool = ProcessPoolExecutor(max_workers=workers)

    def run(self, points, model, overrides=None):
        overrides = overrides or [None] * len(points)
        return list(self.pool.map(_task, [(p, model, o) for p, o in zip(points, overrides)], chunksize=1))

    def totals(self, points, model, overrides=None):
        return np.array([float(np.mean([v[0] for v in r])) for r in self.run(points, model, overrides)])


def uncertainties(runner, points, model, base):
    c_mod = np.array([float(np.mean([v[0] for v in r])) for r in base])
    two = runner.totals(points, model, [{"E": 2 * p["E"]} for p in points])
    half = runner.totals(points, model, [{"E": 0.5 * p["E"]} for p in points])
    sigma_e = np.abs(two - half) / (2 * math.sqrt(3))
    sigma_look = np.array([float(np.std([v[0] for v in r])) if p["look_kind"] == "unknown" else
                           abs(r[0][0] - r[1][0]) / 2 if p["look_kind"] == "parallel" else 0.0
                           for r, p in zip(base, points)])
    hi, lo = [], []
    for p in points:
        if p.get("wind_range_6m"):
            hi.append({"U10": wind_at_10m(p["wind_range_6m"][1])})
            lo.append({"U10": wind_at_10m(p["wind_range_6m"][0])})
        elif p.get("wind_range"):
            hi.append({"U10": p["wind_range"][1]})
            lo.append({"U10": p["wind_range"][0]})
        else:
            hi.append({"U10": p["U10"] + 0.07})
            lo.append({"U10": p["U10"] - 0.07})
    c_hi, c_lo = runner.totals(points, model, hi), runner.totals(points, model, lo)
    ranged = np.array([bool(p.get("wind_range_6m") or p.get("wind_range")) for p in points])
    sigma_u = np.where(ranged, np.abs(c_hi - c_lo) / (2 * math.sqrt(3)), np.abs(c_hi - c_lo) / 2)
    if points[0]["source"] == "E18":
        sigma_pol = np.zeros(len(points))
    else:
        c_hh = runner.totals(points, model, [{"pol": "HH"} for _ in points])
        sigma_pol = np.abs(c_mod - c_hh) / 2
    sigma_dig = np.array([p["sigma_dig_db"] for p in points])
    s2 = SIGMA_OBS_DB ** 2 + sigma_dig ** 2 + sigma_e ** 2 + sigma_look ** 2 + sigma_u ** 2 + sigma_pol ** 2
    return c_mod, s2, {"sigma_E": sigma_e, "sigma_look": sigma_look, "sigma_U": sigma_u, "sigma_pol": sigma_pol,
                       "sigma_dig": sigma_dig}


def criteria(points, c_mod, s2, sigma_e, conditions=None):
    r = c_mod - np.array([p["published_db"] for p in points])
    n = len(points)
    nc = conditions or n
    h1 = 2 * math.sqrt(float(np.sum(s2 - sigma_e ** 2)) / (n * nc) + float(np.mean(sigma_e)) ** 2)
    h2 = math.sqrt(2 / math.pi) * float(np.mean(np.sqrt(s2))) + 2 * math.sqrt((1 - 2 / math.pi) * float(np.sum(s2)) / (n * nc))
    bias, mae = float(np.mean(r)), float(np.mean(np.abs(r)))
    return {"n": n, "n_conditions": nc, "bias_db": bias, "mae_db": mae,
            "nmae": mae / float(np.mean([p["published_db"] for p in points])), "H1_bound_db": h1,
            "H1_pass": abs(bias) <= h1, "H2_bound_db": h2, "H2_pass": mae <= h2}


def stats(points, c_mod, key):
    out = {}
    observed = np.array([p["published_db"] for p in points])
    for value in sorted({key(p) for p in points}, key=str):
        idx = [i for i, p in enumerate(points) if key(p) == value]
        r = c_mod[idx] - observed[idx]
        out[str(value)] = {"n": len(idx), "bias_db": float(r.mean()), "mae_db": float(np.abs(r).mean())}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    arguments = parser.parse_args()
    checks = fc.Checks("a12")
    runner = Runner(arguments.workers)
    gade = fit_points()
    observed = np.array([p["published_db"] for p in gade])
    gade_c = {m: runner.totals(gade, m) for m in ("pre", "V_a", "V_ab")}
    sse = {m: float(np.sum((gade_c[m] - observed) ** 2)) for m in gade_c}
    chosen = "V_ab" if sse["V_ab"] < sse["V_a"] else "V_a"  # a tie goes to V_a
    checks.report("variant choice on Gade (53 rows)", f"SSE V_a {sse['V_a']:.4g}, V_ab {sse['V_ab']:.4g} -> {chosen}")
    # Held-out: the clean Bragg-share filter.
    ermakov = held_out_points()
    shares = [clean_bragg_share(p) for p in ermakov]
    held = [p for p, s in zip(ermakov, shares) if s >= 0.01]
    low = [p for p, s in zip(ermakov, shares) if s < 0.01]
    checks.check("held-out filter: 11 rows with a clean Bragg share >= 1 %, 7 below", len(held) == 11 and len(low) == 7,
                 f"{len(held)} / {len(low)}")
    confirm = confirmation_points()
    checks.check("confirmation: 20 values from 10 conditions", len(confirm) == 20)
    results = {}
    for model in (chosen, "pre"):
        base_h = runner.run(held, model)
        c_h, s2_h, terms_h = uncertainties(runner, held, model, base_h)
        base_c = runner.run(confirm, model)
        c_c, s2_c, terms_c = uncertainties(runner, confirm, model, base_c)
        results[model] = {"held_out": criteria(held, c_h, s2_h, terms_h["sigma_E"]),
                          "confirmation": criteria(confirm, c_c, s2_c, terms_c["sigma_E"], conditions=10),
                          "held_points": [{"instrument": p["instrument"], "U10": p["U10"], "incidence_deg": p["incidence_deg"],
                                           "look": p["look_kind"], "published_db": p["published_db"], "model_db": float(m),
                                           "s_db": float(math.sqrt(v)), **{k: float(t[i]) for k, t in terms_h.items()}}
                                          for i, (p, m, v) in enumerate(zip(held, c_h, s2_h))],
                          "confirm_points": [{"condition": p["condition"], "pol": p["pol"], "U10": p["U10"],
                                              "published_db": p["published_db"], "model_db": float(m),
                                              "s_db": float(math.sqrt(v)), "K_Bragg_pub_db": p["K_Bragg_db"],
                                              "Bragg_model_db": float(np.mean([x[1] for x in r])),
                                              "K_NBC_pub_db": p["K_NBC_db"], "breaker_model_db": float(np.mean([x[2] for x in r])),
                                              **{k: float(t[i]) for k, t in terms_c.items()}}
                                             for i, (p, m, v, r) in enumerate(zip(confirm, c_c, s2_c, base_c))],
                          "held_by_instrument": stats(held, c_h, lambda p: p["instrument"]),
                          "confirm_by_band": stats(confirm, c_c, lambda p: p["band"]),
                          "confirm_by_pol": stats(confirm, c_c, lambda p: p["pol"])}
    r = results[chosen]
    passed = all([r["held_out"]["H1_pass"], r["held_out"]["H2_pass"], r["confirmation"]["H1_pass"], r["confirmation"]["H2_pass"]])
    lower = (r["held_out"]["mae_db"] < results["pre"]["held_out"]["mae_db"]
             and r["confirmation"]["mae_db"] < results["pre"]["confirmation"]["mae_db"])
    if passed:
        outcome, w4 = f"pass: {chosen} is the production model; C4 hard on held-out and confirmation rows", chosen
    elif lower:
        outcome, w4 = f"fail, {chosen} has a lower MAE than the pre model on both sets: {chosen} kept; C4 report-only", chosen
    else:
        outcome, w4 = "fail otherwise: V_a is the production model, (b) dropped; C4 report-only; the gap stays open", "V_a"
    checks.report("damping model outcome", outcome)
    low_c = {m: runner.totals(low, m) for m in (chosen, "pre")}
    data = {"sse_gade": sse, "chosen_variant": chosen, "outcome": outcome, "w4_model": w4, "passed": passed,
            "lower_mae_both": lower, "c_tau": 0.0, "results": results,
            "gade": {m: {"all": stats(gade, gade_c[m], lambda p: "all")["all"], "by_band": stats(gade, gade_c[m], lambda p: p["band"]),
                         "by_wind": stats(gade, gade_c[m], lambda p: p["U10"])} for m in gade_c},
            "low_wind_SC_L1": {m: {"all": stats(low, low_c[m], lambda p: "all")["all"],
                                   "points": [{"instrument": p["instrument"], "U10": p["U10"], "published_db": p["published_db"],
                                               "model_db": float(c)} for p, c in zip(low, low_c[m])]} for m in low_c},
            "held_out_shares": [{"instrument": p["instrument"], "U10": p["U10"], "incidence_deg": p["incidence_deg"],
                                 "clean_bragg_share": s} for p, s in zip(ermakov, shares)]}
    fc.write_outputs(arguments.run_dir, "damping_a12", render(data), data)
    print(render(data))
    return checks.finish()


def render(d):
    c = d["chosen_variant"]
    lines = ["# Damping variant choice, held-out, confirmation, outcome", "",
             f"SSE on Gade (53 rows): {d['sse_gade']} -> chosen **{c}**.", ""]
    for m, r in d["results"].items():
        h, k = r["held_out"], r["confirmation"]
        lines += [f"## {m}", "",
                  fc.markdown_table(["set", "N", "bias dB", "H1 bound", "H1", "MAE dB", "H2 bound", "H2", "NMAE"],
                                    [["held-out (11)", str(h["n"]), fc.fmt(h["bias_db"]), fc.fmt(h["H1_bound_db"]), str(h["H1_pass"]),
                                      fc.fmt(h["mae_db"]), fc.fmt(h["H2_bound_db"]), str(h["H2_pass"]), fc.fmt(h["nmae"])],
                                     ["confirmation (20/10)", str(k["n"]), fc.fmt(k["bias_db"]), fc.fmt(k["H1_bound_db"]),
                                      str(k["H1_pass"]), fc.fmt(k["mae_db"]), fc.fmt(k["H2_bound_db"]), str(k["H2_pass"]),
                                      fc.fmt(k["nmae"])]]), "",
                  f"Held-out by instrument: {r['held_by_instrument']}", "", f"Confirmation by band: {r['confirm_by_band']}; by pol: {r['confirm_by_pol']}", "",
                  fc.markdown_table(["condition", "pol", "U10", "published", "model", "s", "K_Bragg pub", "B ratio model", "K_NBC pub", "breaker model"],
                                    [[p["condition"], p["pol"], fc.fmt(p["U10"]), fc.fmt(p["published_db"]), fc.fmt(p["model_db"]),
                                      fc.fmt(p["s_db"]), fc.fmt(p["K_Bragg_pub_db"]), fc.fmt(p["Bragg_model_db"]),
                                      fc.fmt(p["K_NBC_pub_db"]), fc.fmt(p["breaker_model_db"])] for p in r["confirm_points"]]), "",
                  fc.markdown_table(["instrument", "U10", "inc", "look", "published", "model", "s"],
                                    [[p["instrument"], fc.fmt(p["U10"]), fc.fmt(p["incidence_deg"]), p["look"], fc.fmt(p["published_db"]),
                                      fc.fmt(p["model_db"]), fc.fmt(p["s_db"])] for p in r["held_points"]]), ""]
    lines += [f"Gade: {d['gade']}", "", f"Low-wind rows (clean sea): { {m: v['all'] for m, v in d['low_wind_SC_L1'].items()} }", "",
              f"**Outcome:** {d['outcome']} -> production model {d['w4_model']}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
