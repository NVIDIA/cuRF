# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The film's reduction of wind input: fit c_tau on the Gade et al. subset, test it on the
held-out Ermakov et al. subset (C4).

  - Fit subset: slick_contrast_gade1998_digitized.csv, 53 rows (all but the row clipped by the
    20 dB frame); OLA, E = 15 mN/m; VV; k_r = k_B / (2 sin theta_i); look unknown (mean of the
    contrast over phi_h in {0, pi/2, pi, 3 pi/2}).
  - Held-out subset: slick_contrast_ermakov2012.csv, 18 rows (the 2008-2009 digitized rows with
    an incidence and a film, and the printed 2011 TS-X and X-band scatterometer rows); X band
    9.65 GHz; OLE 22 mN/m (DA 70 mN/m); U10 the midpoint of a printed range; looks as printed.
  - C = 10 log10(sigma0_clean / sigma0_slick) (positive when dark), the damped composite
    (theta = 0) with the wind-input reduction.
  - Fit: c_tau = argmin of the sum of squares over {0} U 81 log nodes on [1e-2, 1e2], refined by
    golden section to 1e-3 relative; ties go to the smaller value.
  - Held-out: H1 (bias) and H2 (MAE) with the fixed per-point uncertainty s_i; the outcome rule.
A fully damped slick (sigma0_slick = 0) would give C = inf; it is capped at 60 dB (it does not
occur in either subset).

    python damping_c4.py --run-dir DIR [--workers N]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import film_common as fc
import numpy as np

SIGMA_OBS_DB = 1.38
SIGMA_DIG_DB = 0.15
UNKNOWN_LOOK = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
CAP_DB = 60.0
INV_PHI = (math.sqrt(5.0) - 1.0) / 2.0


def rows(path):
    with open(path) as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def contrast(speed, modulus, k_radar, incidence_deg, looks, pol, c_tau):
    """Mean over the looks of 10 log10(sigma_clean / sigma_slick)."""
    clean = fc.band_state_from(fc.spectrum_for(speed, 0.0), "X", k_radar=k_radar)
    ratio = fc.friction_ratio(speed, modulus, c_tau)
    slick = fc.band_state_from(fc.spectrum_for(speed, modulus, ratio=ratio), "X", k_radar=k_radar)
    values = []
    for phi in looks:
        a = fc.sigma0(clean, incidence_deg, phi, pol)["total"]
        b = fc.sigma0(slick, incidence_deg, phi, pol)["total"]
        values.append(min(CAP_DB, float(fc.db(a / b))) if b > 0 else CAP_DB)
    return values


def _point(task):
    point, c_tau, overrides = task
    p = dict(point, **overrides)
    return contrast(p["U10"], p["E"], p["k_radar"], p["incidence_deg"], p["looks"], p["pol"], c_tau)


def fit_points():
    out = []
    for r in rows(fc.REFERENCE_DIR / "slick_contrast_gade1998_digitized.csv"):
        if "clipped" in r["note"]:
            continue
        inc, k_b = float(r["incidence_deg"]), float(r["k_br_rad_m"])
        band = "L" if " L" in r["instrument"] else "C" if " C" in r["instrument"] else "X" if " X" in r["instrument"] \
            else "scatterometer"
        out.append({"source": "Gade", "instrument": r["instrument"], "band": band, "U10": float(r["U10_m_s"]),
                    "incidence_deg": inc, "k_bragg": k_b, "k_radar": k_b / (2 * math.sin(math.radians(inc))),
                    "E": 0.015, "looks": UNKNOWN_LOOK, "look_kind": "unknown", "pol": "VV",
                    "published_db": float(r["contrast_dB"])})
    return out


def held_out_points():
    films = json.loads((fc.REFERENCE_DIR / "film_properties_ermakov2012.json").read_text())["films"]
    moduli = {"OLE": films["OLE (oleic acid)"]["elasticity"] * 1e-3, "DA": films["DA (dodecyl alcohol)"]["elasticity"] * 1e-3}
    k_r = fc.radar_wavenumber_rad_m("X")
    out = []
    for r in rows(fc.REFERENCE_DIR / "slick_contrast_ermakov2012.csv"):
        if r["band"] != "X" or not r["incidence_deg"]:
            continue
        kind = r["kind"]
        if kind == "digitized":
            if r["date"] not in ("2008", "2009") or r["film"] not in ("OLE", "DA"):
                continue
        inc = float(r["incidence_deg"])
        film = r["film"] if r["film"] else "OLE"
        if "-" in r["U10_m_s"]:
            lo, hi = (float(v) for v in r["U10_m_s"].split("-"))
            speed, wind_range = 0.5 * (lo + hi), (lo, hi)
        else:
            speed, wind_range = float(r["U10_m_s"]), None
        look = r["look"]
        if look.startswith("kV~"):
            looks, look_kind = (math.radians(float(look[3:])),), "stated"
        elif look == "k||V":
            looks, look_kind = (0.0, math.pi), "parallel"
        elif look == "k perpendicular V":
            looks, look_kind = (0.5 * math.pi,), "stated"
        else:
            looks, look_kind = UNKNOWN_LOOK, "unknown"
        printed = r["contrast_linear"]
        if kind == "printed":
            decimals = len(printed.split(".")[1]) if "." in printed else 0
            unit = 10.0 ** -decimals
            dig = 4.343 * (unit / 2) / (math.sqrt(3) * float(printed))
        else:
            dig = SIGMA_DIG_DB
        out.append({"source": "Ermakov", "instrument": r["instrument"], "band": "X", "date": r["date"], "kind": kind,
                    "film": film, "E": moduli[film], "U10": speed, "wind_range": wind_range, "incidence_deg": inc,
                    "k_radar": k_r, "looks": looks, "look_kind": look_kind, "pol": "VV",
                    "published_db": float(r["contrast_dB"]), "sigma_dig_db": dig})
    return out


class Model:
    def __init__(self, workers):
        self.pool = ProcessPoolExecutor(max_workers=workers)

    def values(self, points, c_tau, overrides=None):
        overrides = overrides or [{}] * len(points)
        return list(self.pool.map(_point, [(p, c_tau, o) for p, o in zip(points, overrides)], chunksize=1))

    def contrasts(self, points, c_tau, overrides=None):
        return np.array([float(np.mean(v)) for v in self.values(points, c_tau, overrides)])


def fit(model, points):
    observed = np.array([p["published_db"] for p in points])
    nodes = [0.0] + list(np.logspace(-2.0, 2.0, 81))
    tasks = [(p, c, {}) for c in nodes for p in points]
    flat = list(model.pool.map(_point, tasks, chunksize=4))
    sse = []
    for i, c in enumerate(nodes):
        values = np.array([float(np.mean(v)) for v in flat[i * len(points):(i + 1) * len(points)]])
        sse.append(float(np.sum((values - observed) ** 2)))
    best = int(np.argmin(sse))  # first minimum: ties go to the smaller value
    cache = dict(zip(nodes, sse))

    def objective(c):
        if c not in cache:
            cache[c] = float(np.sum((model.contrasts(points, c) - observed) ** 2))
        return cache[c]

    if best == 0:
        a, b = 0.0, nodes[1]
    elif best == len(nodes) - 1:
        return {"c_tau": nodes[-1], "sse": sse[-1], "on_bound": "upper", "grid": list(zip(nodes, sse))}
    else:
        a, b = nodes[best - 1], nodes[best + 1]
    c1, c2 = b - INV_PHI * (b - a), a + INV_PHI * (b - a)
    while (b - a) > 1e-3 * max(abs(0.5 * (a + b)), 1e-12):
        if objective(c1) <= objective(c2):
            b, c2 = c2, c1
            c1 = b - INV_PHI * (b - a)
        else:
            a, c1 = c1, c2
            c2 = a + INV_PHI * (b - a)
    c = 0.5 * (a + b)
    candidates = {k: v for k, v in cache.items()}
    candidates[c] = objective(c)
    c_best = min(candidates, key=lambda k: (candidates[k], k))
    on_bound = "lower" if c_best == 0.0 else None
    return {"c_tau": float(c_best), "sse": candidates[c_best], "on_bound": on_bound, "grid": list(zip(nodes, sse))}


def held_out_test(model, points, c_tau):
    base = model.values(points, c_tau)
    c_mod = np.array([float(np.mean(v)) for v in base])
    r = c_mod - np.array([p["published_db"] for p in points])
    two_e = model.contrasts(points, c_tau, [{"E": 2 * p["E"]} for p in points])
    half_e = model.contrasts(points, c_tau, [{"E": 0.5 * p["E"]} for p in points])
    sigma_e = np.abs(two_e - half_e) / (2 * math.sqrt(3))
    sigma_look = np.array([float(np.std(v)) if p["look_kind"] == "unknown" else
                           abs(v[0] - v[1]) / 2 if p["look_kind"] == "parallel" else 0.0 for v, p in zip(base, points)])
    hi = [{"U10": p["wind_range"][1]} if p["wind_range"] else {"U10": p["U10"] + 0.07} for p in points]
    lo = [{"U10": p["wind_range"][0]} if p["wind_range"] else {"U10": p["U10"] - 0.07} for p in points]
    c_hi, c_lo = model.contrasts(points, c_tau, hi), model.contrasts(points, c_tau, lo)
    sigma_u = np.array([abs(a - b) / (2 * math.sqrt(3)) if p["wind_range"] else abs(a - b) / 2
                        for a, b, p in zip(c_hi, c_lo, points)])
    c_hh = model.contrasts(points, c_tau, [{"pol": "HH"} for _ in points])
    sigma_pol = np.abs(c_mod - c_hh) / 2
    sigma_dig = np.array([p["sigma_dig_db"] for p in points])
    s2 = SIGMA_OBS_DB ** 2 + sigma_dig ** 2 + sigma_e ** 2 + sigma_look ** 2 + sigma_u ** 2 + sigma_pol ** 2
    n = len(points)
    h1_bound = 2 * math.sqrt(float(np.sum(s2 - sigma_e ** 2)) / n ** 2 + float(np.mean(sigma_e)) ** 2)
    h2_bound = math.sqrt(2 / math.pi) * float(np.mean(np.sqrt(s2))) + 2 * math.sqrt((1 - 2 / math.pi) * float(np.sum(s2))) / n
    bias, mae = float(np.mean(r)), float(np.mean(np.abs(r)))
    table = [{"instrument": p["instrument"], "date": p["date"], "kind": p["kind"], "film": p["film"], "U10": p["U10"],
              "incidence_deg": p["incidence_deg"], "look": p["look_kind"], "published_db": p["published_db"],
              "model_db": float(m), "residual_db": float(x), "s_db": float(math.sqrt(v)), "sigma_E": float(e),
              "sigma_look": float(l), "sigma_U": float(u), "sigma_pol": float(q), "sigma_dig": float(d)}
             for p, m, x, v, e, l, u, q, d in zip(points, c_mod, r, s2, sigma_e, sigma_look, sigma_u, sigma_pol, sigma_dig)]
    return {"c_tau": c_tau, "bias_db": bias, "mae_db": mae,
            "nmae": mae / float(np.mean([p["published_db"] for p in points])),
            "H1_bound_db": h1_bound, "H1_pass": abs(bias) <= h1_bound, "H2_bound_db": h2_bound, "H2_pass": mae <= h2_bound,
            "pass": abs(bias) <= h1_bound and mae <= h2_bound, "points": table}


def summary(points, model_db, groups):
    out = {}
    observed = np.array([p["published_db"] for p in points])
    for name, key in groups:
        for value in sorted({key(p) for p in points}, key=str):
            idx = [i for i, p in enumerate(points) if key(p) == value]
            r = model_db[idx] - observed[idx]
            out[f"{name}={value}"] = {"n": len(idx), "bias_db": float(r.mean()), "mae_db": float(np.abs(r).mean()),
                                      "nmae": float(np.abs(r).mean() / observed[idx].mean())}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    arguments = parser.parse_args()
    checks = fc.Checks("c4")
    fit_set, held = fit_points(), held_out_points()
    checks.check("split: 53 fit rows and 18 held-out rows", len(fit_set) == 53 and len(held) == 18,
                 f"{len(fit_set)} / {len(held)}")
    model = Model(arguments.workers)
    result = fit(model, fit_set)
    c_tau = result["c_tau"]
    checks.report("c_tau fit", f"c_tau = {c_tau:.6g}, SSE {result['sse']:.4g}, bound: {result['on_bound']}")
    fitted = model.contrasts(fit_set, c_tau)
    zero = model.contrasts(fit_set, 0.0)
    ratios = {f"U10 {u:g}, E {e * 1e3:g} mN/m": fc.friction_ratio(u, e, c_tau) for u, e in sorted({(p["U10"], p["E"]) for p in fit_set})}
    held_fit = held_out_test(model, held, c_tau)
    held_zero = held_out_test(model, held, 0.0)
    if held_fit["pass"]:
        outcome = "pass: the fitted c_tau is the production model; C4 held-out becomes a hard check"
    elif held_fit["mae_db"] < held_zero["mae_db"]:
        outcome = "fail, held-out MAE lower than at c_tau = 0: the fitted c_tau kept; C4 report-only"
    else:
        outcome = "fail, held-out MAE not lower: c_tau = 0 (reduction inactive); C4 report-only; the gap stays open"
    checks.report("c_tau outcome", outcome)
    held_c = np.array([p["model_db"] for p in held_fit["points"]])
    groups = [("band", lambda p: p["band"]), ("U10", lambda p: p["U10"])]
    data = {"c_tau": c_tau if held_fit["pass"] or held_fit["mae_db"] < held_zero["mae_db"] else 0.0,
            "c_tau_fitted": c_tau, "fit": result, "outcome": outcome,
            "fit_subset": {"fitted": summary(fit_set, fitted, groups), "c_tau_0": summary(fit_set, zero, groups),
                           "all_fitted": summary(fit_set, fitted, [("all", lambda p: "all")]),
                           "all_c_tau_0": summary(fit_set, zero, [("all", lambda p: "all")]),
                           "points": [{"instrument": p["instrument"], "U10": p["U10"], "k_bragg": p["k_bragg"],
                                       "published_db": p["published_db"], "model_db": float(m), "model_c0_db": float(z)}
                                      for p, m, z in zip(fit_set, fitted, zero)]},
            "u_star_ratio_fit_set": ratios, "held_out": held_fit, "held_out_c_tau_0": held_zero,
            "held_out_by_wind": summary(held, held_c, [("U10", lambda p: p["U10"])]),
            "held_out_by_instrument": summary(held, held_c, [("instrument", lambda p: p["instrument"])])}
    fc.write_outputs(arguments.run_dir, "damping_c4", render(data), data)
    print(render(data))
    return checks.finish()


def render(d):
    h, z = d["held_out"], d["held_out_c_tau_0"]
    rows_ = [[p["instrument"], p["kind"], p["film"], fc.fmt(p["U10"]), fc.fmt(p["incidence_deg"]), p["look"],
              fc.fmt(p["published_db"]), fc.fmt(p["model_db"]), fc.fmt(p["residual_db"]), fc.fmt(p["s_db"])]
             for p in h["points"]]
    grid = [[fc.fmt(c, 3), fc.fmt(s, 4)] for c, s in d["fit"]["grid"][::8]]
    return ("# c_tau fit (Gade) and held-out test (Ermakov), C4\n\n"
            f"c_tau = {d['c_tau_fitted']:.6g} (bound: {d['fit']['on_bound']}); u*_f/u* on the fit set: "
            f"{ {k: round(v, 4) for k, v in d['u_star_ratio_fit_set'].items()} } (NSM09 0.7; WW92 0.84-0.97).\n\n"
            f"Fit subset: fitted {d['fit_subset']['all_fitted']}; c_tau = 0 {d['fit_subset']['all_c_tau_0']}.\n\n"
            f"By band and wind (fitted): {d['fit_subset']['fitted']}\n\nBy band and wind (c_tau = 0): {d['fit_subset']['c_tau_0']}\n\n"
            f"Held-out (fitted c_tau): bias {h['bias_db']:.3f} dB (H1 bound {h['H1_bound_db']:.3f}, pass {h['H1_pass']}); "
            f"MAE {h['mae_db']:.3f} dB (H2 bound {h['H2_bound_db']:.3f}, pass {h['H2_pass']}); NMAE {h['nmae']:.3f}.\n\n"
            f"Held-out (c_tau = 0): bias {z['bias_db']:.3f} (H1 {z['H1_bound_db']:.3f}, {z['H1_pass']}); MAE {z['mae_db']:.3f} "
            f"(H2 {z['H2_bound_db']:.3f}, {z['H2_pass']}); NMAE {z['nmae']:.3f}.\n\n**Outcome:** {d['outcome']}.\n\n"
            f"Held-out by wind: {d['held_out_by_wind']}\n\nHeld-out by instrument: {d['held_out_by_instrument']}\n\n"
            + fc.markdown_table(["instrument", "kind", "film", "U10", "inc", "look", "published dB", "model dB", "r dB", "s dB"], rows_)
            + "\n\nSSE grid (every 8th node):\n\n" + fc.markdown_table(["c_tau", "SSE"], grid) + "\n")


if __name__ == "__main__":
    sys.exit(main())
