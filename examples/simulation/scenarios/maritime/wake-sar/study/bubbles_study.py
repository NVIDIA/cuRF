# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Maxwell Garnett effective permittivity of bubbly water and foam on
Meissner-Wentz, Fresnel effects, Bruggeman spread, and the bubble-to-sea-clutter rule (R1/R2/R3,
cheapest within 0.1 dB of R1).

The sigma0 components are the clean KHCC composite of film_common (the sea-clutter study's port)
at U10 3, 7, 12 m/s; R1 and R2 multiply the Bragg coefficient at the local incidences of the
two-point tilt average, and specular and breaking by the |R(0)|^2 ratio; R3 multiplies the total.

    python bubbles_study.py --run-dir DIR
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import film_common as fc
import numpy as np

sys.path.insert(0, str(fc.SHIP_SEA_STUDY_DIR))
import permittivity  # noqa: E402  (the ship-sea study's Meissner-Wentz port)

FREQUENCIES_HZ = {"X": 9.65e9, "C": 5.405e9}
BETAS = (1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.64)
GRAZING_DEG = (0.5, 1, 2, 5, 10, 20, 30, 45, 60, 75, 90)
WINDS = (3.0, 7.0, 12.0)
BOUND_DB = 0.1


def maxwell_garnett(eps_host, eps_inclusion, fraction):
    contrast = (eps_inclusion - eps_host) / (eps_inclusion + 2.0 * eps_host)
    return eps_host * (1.0 + 2.0 * fraction * contrast) / (1.0 - fraction * contrast)


def bruggeman(eps_host, eps_inclusion, fraction):
    """Root of 2 e^2 - b e - e_h e_i = 0, b = (2 - 3f) e_h + (3f - 1) e_i, with Re > 0."""
    b = (2.0 - 3.0 * fraction) * eps_host + (3.0 * fraction - 1.0) * eps_inclusion
    root = np.sqrt(b * b + 8.0 * eps_host * eps_inclusion + 0j)
    first, second = (b + root) / 4.0, (b - root) / 4.0
    return np.where(np.real(first) > 0, first, second)


def eps_mw(band):
    return complex(permittivity.sea_water_permittivity(FREQUENCIES_HZ[band]))


def eps_bubbly(band, beta):
    return maxwell_garnett(eps_mw(band), 1.0 + 0j, beta)


def spm_g(theta, eps, pol):
    s2 = math.sin(theta) ** 2
    root = np.sqrt(eps - s2 + 0j)
    if pol == "HH":
        return (eps - 1.0) / (math.cos(theta) + root) ** 2
    return (eps - 1.0) * (eps * (1.0 + s2) - s2) / (eps * math.cos(theta) + root) ** 2


def plant_g2(theta, eps, pol):
    a = abs(eps) ** -0.5
    c, s = math.cos(theta), math.sin(theta)
    if pol == "VV":
        return c ** 4 * (1 + s * s) ** 2 / (c + a) ** 4
    return c ** 4 / (a * c + 1.0) ** 4


def normal_reflectivity(eps):
    n = np.sqrt(eps + 0j)
    return abs((1.0 - n) / (1.0 + n)) ** 2


def bragg_factor(rule, band, beta, pol):
    """The Bragg coefficient multiplier as a function of the local incidence; exactly 1 at beta = 0."""
    if beta == 0.0:
        return lambda theta: 1.0
    e0, e1 = eps_mw(band), eps_bubbly(band, beta)
    if rule == "R1":
        return lambda theta: abs(spm_g(theta, e1, pol)) ** 2 / abs(spm_g(theta, e0, pol)) ** 2
    return lambda theta: plant_g2(theta, e1, pol) / plant_g2(theta, e0, pol)


def reflectivity_factor(band, beta):
    if beta == 0.0:
        return 1.0
    return normal_reflectivity(eps_bubbly(band, beta)) / normal_reflectivity(eps_mw(band))


def rule_sigma0(rule, state, incidence_deg, look, pol, band, beta, clean):
    if rule == "R3":
        return clean["total"] * reflectivity_factor(band, beta)
    theta = math.radians(incidence_deg)
    in_plane, _ = fc.kd.project_slope_variances(state.up, state.cross, fc.LOOKS[look])
    bragg = fc.bragg_with_factor(state.spectrum, state.k_radar, theta, fc.LOOKS[look], pol, in_plane,
                                 factor=bragg_factor(rule, band, beta, pol)) * (1.0 - state.q)
    rf = reflectivity_factor(band, beta)
    return bragg + clean["specular"] * rf + clean["breaking"] * rf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    arguments = parser.parse_args()
    checks = fc.Checks("bubbles")
    result = {"eps_MW": {b: [eps_mw(b).real, eps_mw(b).imag] for b in fc.BANDS}}
    # Permittivity and Fresnel tables.
    eps_rows, fresnel_rows = [], []
    for band in fc.BANDS:
        e0 = eps_mw(band)
        for beta in (0.0,) + BETAS:
            mg = maxwell_garnett(e0, 1.0 + 0j, beta)
            br = bruggeman(e0, 1.0 + 0j, beta)
            eps_rows.append([band, beta, mg.real, mg.imag, br.real, br.imag, abs(br - mg) / abs(mg),
                             normal_reflectivity(mg)])
            for psi in GRAZING_DEG:
                gh, gv = permittivity.fresnel(mg, math.radians(psi))
                fresnel_rows.append([band, beta, float(psi), float(abs(gh) ** 2), float(abs(gv) ** 2)])
    fc.write_csv(arguments.run_dir / "bubbles_permittivity.csv",
                 ["band", "beta", "mg_real", "mg_imag", "bruggeman_real", "bruggeman_imag", "rel_diff", "R0_squared"], eps_rows)
    fc.write_csv(arguments.run_dir / "bubbles_fresnel.csv", ["band", "beta", "grazing_deg", "R_H_squared", "R_V_squared"],
                 fresnel_rows)
    first_order = maxwell_garnett(eps_mw("X"), 1.0 + 0j, 1e-3)
    linear = eps_mw("X") * (1 + 3e-3 * (1 - eps_mw("X")) / (1 + 2 * eps_mw("X")))
    first_order_error = abs(first_order - linear) / abs(linear)
    checks.check("MG agrees with its first-order form at beta = 1e-3 (1e-4)", first_order_error <= 1e-4,
                 f"{first_order_error:.1e}")
    checks.check("MG at beta = 0 is eps_MW exactly", maxwell_garnett(eps_mw("C"), 1.0 + 0j, 0.0) == eps_mw("C"))
    foam_rows = [[band, bf, *(lambda e: [e.real, e.imag])(maxwell_garnett(1.0 + 0j, eps_mw(band), 1.0 - bf)),
                  *(lambda e: [e.real, e.imag])(bruggeman(1.0 + 0j, eps_mw(band), 1.0 - bf))]
                 for band in fc.BANDS for bf in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)]
    result["foam"] = foam_rows
    s09 = {b: abs(eps_bubbly(b, 4e-7) - eps_mw(b)) / abs(eps_mw(b)) for b in fc.BANDS}
    result["S09_context"] = {"beta": 4e-7, "relative_change_of_eps": s09, "relative_change_R0_squared":
                             {b: 1 - reflectivity_factor(b, 4e-7) for b in fc.BANDS}}
    # Hard requirements: monotone factors.
    fine = np.concatenate([[0.0], np.logspace(-7, math.log10(0.64), 300)])
    monotone = True
    for band in fc.BANDS:
        r0 = [reflectivity_factor(band, b) for b in fine]
        monotone &= bool(np.all(np.diff(r0) <= 0))
        for pol in fc.POLS:
            for rule in ("R1", "R2"):
                for inc in (15.0, 20.0, 30.0, 45.0, 60.0, 65.0):
                    values = [bragg_factor(rule, band, b, pol)(math.radians(inc)) for b in fine]
                    monotone &= bool(np.all(np.diff(values) <= 1e-15))
    checks.check("Rule factors are non-increasing in beta (R(0) ratio; R1, R2 Bragg ratios at 15-65 deg)", monotone)
    # Criterion.
    rows, worst = [], {"R2": 0.0, "R3": 0.0}
    where = {}
    for speed in WINDS:
        for band in fc.BANDS:
            state = fc.band_state(speed, 0.0, band)
            for inc in fc.INCIDENCES_DEG:
                for look in fc.LOOKS:
                    for pol in fc.POLS:
                        clean = fc.sigma0(state, inc, look, pol)
                        same = [rule_sigma0(r, state, inc, look, pol, band, 0.0, clean) for r in ("R1", "R2", "R3")]
                        if not (same[0] == clean["total"] and same[2] == clean["total"]):
                            monotone = False
                        for beta in BETAS:
                            s = {r: rule_sigma0(r, state, inc, look, pol, band, beta, clean) for r in ("R1", "R2", "R3")}
                            d = {r: abs(10 * math.log10(s[r] / s["R1"])) for r in ("R2", "R3")}
                            for r in d:
                                if d[r] > worst[r]:
                                    worst[r] = d[r]
                                    where[r] = {"U10": speed, "band": band, "incidence_deg": inc, "look": look, "pol": pol,
                                                "beta": beta}
                            rows.append([speed, band, inc, look, pol, beta, 10 * math.log10(s["R1"] / clean["total"]),
                                         10 * math.log10(s["R2"] / clean["total"]), 10 * math.log10(s["R3"] / clean["total"])])
    checks.check("Every rule returns the clean sigma0 bit-identically at beta = 0", monotone)
    fc.write_csv(arguments.run_dir / "bubbles_rules.csv",
                 ["U10_mps", "band", "incidence_deg", "look", "pol", "beta", "R1_db", "R2_db", "R3_db"], rows)
    chosen = "R3" if worst["R3"] <= BOUND_DB else "R2" if worst["R2"] <= BOUND_DB else "R1"
    # Where R3 and R2 pass: the largest beta with every case within 0.1 dB.
    passing_beta = {}
    for r, column in (("R2", 7), ("R3", 8)):
        ok = [b for b in BETAS if all(abs(row[column] - row[6]) <= BOUND_DB for row in rows if row[5] == b)]
        passing_beta[r] = max(ok) if ok else None
    result.update({"worst_db_vs_R1": worst, "worst_case": where, "chosen_rule": chosen,
                   "largest_beta_within_bound": passing_beta,
                   "R1_range_db": [min(r[6] for r in rows), max(r[6] for r in rows)]})
    checks.report("bubble rule", f"R2 worst {worst['R2']:.3g} dB, R3 worst {worst['R3']:.3g} dB -> {chosen}")
    eps_md = [[r[0], fc.fmt(r[1]), f"{r[2]:.4g} - j{-r[3]:.4g}", f"{r[4]:.4g} - j{-r[5]:.4g}", fc.fmt(r[6], 3), fc.fmt(r[7], 4)]
              for r in eps_rows]
    markdown = (
        "# Bubbles: effective permittivity and the sea-clutter rule\n\n"
        f"eps_MW (15 C, 35 psu): X {eps_mw('X'):.4g}, C {eps_mw('C'):.4g}.\n\n"
        + fc.markdown_table(["band", "beta", "Maxwell Garnett", "Bruggeman", "|Br - MG|/|MG|", "|R(0)|^2"], eps_md)
        + f"\n\nRule criterion over beta {BETAS}, theta_i {fc.INCIDENCES_DEG}, X/C, HH/VV, U10 {WINDS}, three looks: "
          f"max |dsigma0| vs R1: R2 {worst['R2']:.4g} dB at {where.get('R2')}, R3 {worst['R3']:.4g} dB at {where.get('R3')}. "
          f"Largest beta with every case within 0.1 dB: {passing_beta}. R1 itself spans {result['R1_range_db'][0]:.3g} to "
          f"{result['R1_range_db'][1]:.3g} dB.\n\n**Chosen: {chosen}.**\n\n"
          f"S09 context (beta = 4e-7): relative change of eps {s09}.\n")
    fc.write_outputs(arguments.run_dir, "bubbles", markdown, result)
    print(markdown)
    return checks.finish()


if __name__ == "__main__":
    sys.exit(main())
