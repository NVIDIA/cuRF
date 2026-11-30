# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sea-water permittivity (Meissner-Wentz 2004 with the 2012 update) and the
H/V Fresnel reflection of the sea against grazing.

Coefficients come from reference/meissner_wentz_coefficients.json; the
salinity coefficients b', d (MW12) and b (MW04) are also transcribed here a second time,
and the two transcriptions are compared (double transcription).

Convention: eps = eps' - j eps'' with eps'' >= 0 (exp(+j omega t)); psi is the grazing angle.

    python permittivity.py --output-dir DIR
    python permittivity.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
from ss0_common import (
    OPERATING_BANDS_HZ,
    REFERENCE_DIR,
    STUDY_BANDS_HZ,
    Checks,
    fmt,
    markdown_table,
    write_outputs,
)

COEFFICIENTS = json.loads((REFERENCE_DIR / "meissner_wentz_coefficients.json").read_text())
A = COEFFICIENTS["pure_water"]["a"]
B = COEFFICIENTS["sea_water_MW2004"]["b"]
B_PRIME = COEFFICIENTS["sea_water_MW2012_update"]["b0_b1_b2"]
D = COEFFICIENTS["sea_water_MW2012_update"]["d"]
# 1/(2 pi eps_0) in GHz m/S, the MW04 constant of eq. (6).
CONDUCTIVITY_FACTOR = 17.97510

# Second transcription of the published coefficients.
EXPECTATIONS_B_PRIME = [-3.33330e-3, 4.74868e-6, 0.0]
EXPECTATIONS_D = [0.23232e-2, -0.79208e-4, 0.36764e-5, -0.35594e-6, 0.89795e-8]
EXPECTATIONS_PURE_EPS_S = (3.70886e4, 8.2168e1, 4.21854e2)

TEMPERATURE_C = 15.0
SALINITY_PSU = 35.0
GRAZING_TABLE_DEG = (0.1, 0.5, 1, 2, 5, 10, 15, 20, 30, 45, 60, 75, 90)


def pure_water_parameters(t):
    """eps_s, eps_1, nu_1, eps_inf, nu_2 of pure water (MW04 eqs. 7-8, Table 3)."""
    eps_s = (3.70886e4 - 8.2168e1 * t) / (4.21854e2 + t)
    eps_1 = A[0] + A[1] * t + A[2] * t ** 2
    nu_1 = (45.0 + t) / (A[3] + A[4] * t + A[5] * t ** 2)
    eps_inf = A[6] + A[7] * t
    nu_2 = (45.0 + t) / (A[8] + A[9] * t + A[10] * t ** 2)
    return eps_s, eps_1, nu_1, eps_inf, nu_2


def conductivity_s_m(t, s):
    """Stogryn (1995) conductivity, MW04 eqs. (11)-(16)."""
    sigma_35 = 2.903602 + 8.607e-2 * t + 4.738817e-4 * t ** 2 - 2.991e-6 * t ** 3 + 4.3047e-9 * t ** 4
    r15 = s * (37.5109 + 5.45216 * s + 1.4409e-2 * s ** 2) / (1004.75 + 182.283 * s + s ** 2)
    alpha0 = (6.9431 + 3.2841 * s - 9.9486e-2 * s ** 2) / (84.850 + 69.024 * s + s ** 2)
    alpha1 = 49.843 - 0.2276 * s + 0.198e-2 * s ** 2
    rt_over_r15 = 1.0 + alpha0 * (t - 15.0) / (alpha1 + t)
    return sigma_35 * r15 * rt_over_r15


def sea_water_parameters(t, s, update_2012=True):
    """eps_s, eps_1, nu_1, eps_inf, nu_2 and sigma of sea water (MW04 eq. 17, Table 6; with
    update_2012 the MW12 eqs. (29)-(30) replace eps_s and nu_1)."""
    eps_s0, eps_10, nu_10, eps_inf0, nu_20 = pure_water_parameters(t)
    if update_2012:
        eps_s = eps_s0 * np.exp(B_PRIME[0] * s + B_PRIME[1] * s ** 2 + B_PRIME[2] * t * s)
        nu_1 = nu_10 * (1.0 + s * (D[0] + D[1] * t + D[2] * t ** 2 + D[3] * t ** 3 + D[4] * t ** 4))
    else:
        eps_s = eps_s0 * np.exp(B[0] * s + B[1] * s ** 2 + B[2] * t * s)
        nu_1 = nu_10 * (1.0 + s * (B[3] + B[4] * t + B[5] * t ** 2))
    eps_1 = eps_10 * np.exp(B[6] * s + B[7] * s ** 2 + B[8] * t * s)
    nu_2 = nu_20 * (1.0 + s * (B[9] + B[10] * t))
    eps_inf = eps_inf0 * (1.0 + s * (B[11] + B[12] * t))
    return eps_s, eps_1, nu_1, eps_inf, nu_2, conductivity_s_m(t, s)


def double_debye(nu_ghz, eps_s, eps_1, nu_1, eps_inf, nu_2, sigma):
    """MW04 eq. (6): eps' - j eps''."""
    return ((eps_s - eps_1) / (1.0 + 1j * nu_ghz / nu_1) + (eps_1 - eps_inf) / (1.0 + 1j * nu_ghz / nu_2)
            + eps_inf - 1j * sigma * CONDUCTIVITY_FACTOR / nu_ghz)


def pure_water_permittivity(frequency_hz, t):
    """The pure-water code path (no salinity terms, sigma = 0)."""
    return double_debye(frequency_hz / 1e9, *pure_water_parameters(t), 0.0)


def sea_water_permittivity(frequency_hz, t=TEMPERATURE_C, s=SALINITY_PSU, update_2012=True):
    return double_debye(frequency_hz / 1e9, *sea_water_parameters(t, s, update_2012))


def fresnel(eps, grazing_rad):
    """Gamma_H and Gamma_V in the grazing form (principal root)."""
    sin_psi = np.sin(grazing_rad)
    root = np.sqrt(eps - np.cos(grazing_rad) ** 2 + 0j)
    gamma_h = (sin_psi - root) / (sin_psi + root)
    gamma_v = (eps * sin_psi - root) / (eps * sin_psi + root)
    return gamma_h, gamma_v


def fresnel_snell(eps, grazing_rad):
    """The Snell form with n = sqrt(eps), theta = 90 deg - psi (check F4)."""
    theta = 0.5 * math.pi - grazing_rad
    n = np.sqrt(eps + 0j)
    cos_t = np.sqrt(1.0 - np.sin(theta) ** 2 / eps + 0j)
    cos_i = np.cos(theta)
    gamma_h = (cos_i - n * cos_t) / (cos_i + n * cos_t)
    gamma_v = (n * cos_i - cos_t) / (n * cos_i + cos_t)
    return gamma_h, gamma_v


def pseudo_brewster_rad(eps) -> float:
    """The grazing angle of minimum |Gamma_V|: golden-section search to 1e-6 rad."""
    low, high = 1e-6, 0.5 * math.pi
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = high - ratio * (high - low), low + ratio * (high - low)
    fa, fb = abs(fresnel(eps, a)[1]), abs(fresnel(eps, b)[1])
    while high - low > 1e-6:
        if fa < fb:
            high, b, fb = b, a, fa
            a = high - ratio * (high - low)
            fa = abs(fresnel(eps, a)[1])
        else:
            low, a, fa = a, b, fb
            b = low + ratio * (high - low)
            fb = abs(fresnel(eps, b)[1])
    return 0.5 * (low + high)


def printed_half_unit(text: str) -> float:
    """Half a unit of the last printed digit of a decimal string."""
    exponent = Decimal(text.strip()).as_tuple().exponent
    return 0.5 * 10.0 ** exponent


def table2_rows():
    with (REFERENCE_DIR / "meissner_wentz_2004_table2_pure_water.csv").open() as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def run_checks(checks: Checks) -> dict:
    """E1-E3, the double transcription and F1-F4. Returns the measured values."""
    results = {}
    checks.check("double transcription: MW12 b' (JSON = second transcription)", B_PRIME == EXPECTATIONS_B_PRIME)
    checks.check("double transcription: MW12 d (JSON = second transcription, corrected d3 sign)",
                 D == EXPECTATIONS_D)

    worst_ratio, hard_count, failures = 0.0, 0, []
    bertolini = []
    for row in table2_rows():
        eps = pure_water_permittivity(float(row["frequency_ghz"]) * 1e9, float(row["temperature_c"]))
        re_error = abs(eps.real - float(row["re_fit_printed"]))
        im_error = abs(-eps.imag - float(row["im_fit_printed"]))
        re_bound = printed_half_unit(row["re_fit_printed"]) + 1e-9
        im_bound = printed_half_unit(row["im_fit_printed"]) + 1e-9
        if row["hard_check"] == "yes":
            hard_count += 2
            worst_ratio = max(worst_ratio, re_error / re_bound, im_error / im_bound)
            if re_error > re_bound or im_error > im_bound:
                failures.append((row["source"], row["frequency_ghz"], row["temperature_c"]))
        else:
            bertolini.append({"frequency_ghz": float(row["frequency_ghz"]),
                              "temperature_c": float(row["temperature_c"]),
                              "re_error": re_error, "im_error": im_error})
    checks.check(f"E1: {hard_count} hard Table 2 values within half a printed unit", not failures,
                 f"largest error / bound {worst_ratio:.3f}")
    results["E1"] = {"values": hard_count, "largest_error_over_bound": worst_ratio, "failures": failures}
    results["E1b"] = {"rows": len(bertolini),
                      "largest_re_error": max(r["re_error"] for r in bertolini),
                      "largest_im_error": max(r["im_error"] for r in bertolini)}
    checks.report("E1b: Bertolini rows (report only)",
                  f"largest |d eps'| {results['E1b']['largest_re_error']:.3g}, "
                  f"|d eps''| {results['E1b']['largest_im_error']:.3g}")

    sigma = conductivity_s_m(15.0, 35.0)
    reference = json.loads((REFERENCE_DIR / "conductivity_pss78.json").read_text())["value_S_per_m"]
    checks.check("E2: sigma(15 C, 35 psu) = 4.2914 S/m +- 5e-4", abs(sigma - reference) <= 5e-4,
                 f"{sigma:.6f} S/m, difference {sigma - reference:+.2e}")
    results["E2"] = {"sigma_s_m": sigma, "difference_s_m": sigma - reference}

    worst = 0.0
    for t in (-2.0, 5.0, 15.0, 25.0, 29.0):
        for f in (1.4e9, 5.4e9, 9.6e9, 37e9):
            for update in (True, False):
                sea = sea_water_permittivity(f, t, 0.0, update)
                pure = pure_water_permittivity(f, t)
                worst = max(worst, abs(sea - pure) / abs(pure))
    checks.check("E3: sea-water code at S = 0 equals the pure-water code", worst <= 1e-15,
                 f"largest relative difference {worst:.1e}")
    results["E3"] = {"largest_relative_difference": worst}

    f_results = {}
    for band, frequency in STUDY_BANDS_HZ.items():
        eps = sea_water_permittivity(frequency)
        gh90, gv90 = fresnel(eps, 0.5 * math.pi)
        f1 = abs(gh90 + gv90)
        gh0, gv0 = fresnel(eps, 1e-6)
        f2 = max(abs(gh0 + 1.0), abs(gv0 + 1.0))
        psi = np.radians(np.array(GRAZING_TABLE_DEG, dtype=float))
        gh, gv = fresnel(eps, psi)
        f3 = bool(np.all(np.abs(gh) <= 1.0) and np.all(np.abs(gv) <= 1.0))
        sh, sv = fresnel_snell(eps, psi)
        f4 = float(max(np.max(np.abs(gh - sh)), np.max(np.abs(gv - sv))))
        checks.check(f"F1 {band}: Gamma_H(90) + Gamma_V(90) = 0", f1 <= 1e-14, f"{f1:.1e}")
        checks.check(f"F2 {band}: |Gamma + 1| at psi = 1e-6 rad", f2 <= 1e-4, f"{f2:.1e}")
        checks.check(f"F3 {band}: |Gamma| <= 1 at every tabulated psi", f3)
        checks.check(f"F4 {band}: grazing form = Snell form", f4 <= 1e-13, f"{f4:.1e}")
        f_results[band] = {"F1": f1, "F2": f2, "F3": f3, "F4": f4}
    results["F"] = f_results
    return results


def permittivity_grid() -> list[dict]:
    """E4: eps at the study and operating frequencies x T x S, with and without MW12."""
    entries = []
    frequencies = sorted(set(STUDY_BANDS_HZ.values()) | set(OPERATING_BANDS_HZ.values()))
    for frequency in frequencies:
        for t in (5.0, 15.0, 25.0):
            for s in (0.0, 30.0, 35.0, 38.0):
                updated = sea_water_permittivity(frequency, t, s, True)
                original = sea_water_permittivity(frequency, t, s, False)
                entries.append({"frequency_hz": frequency, "temperature_c": t, "salinity_psu": s,
                                "eps_real": updated.real, "eps_imag": updated.imag,
                                "eps_real_mw2004": original.real, "eps_imag_mw2004": original.imag,
                                "relative_change": abs(updated - original) / abs(original)})
    return entries


def fresnel_table() -> dict:
    tables = {}
    for band, frequency in STUDY_BANDS_HZ.items():
        eps = sea_water_permittivity(frequency)
        psi = np.radians(np.array(GRAZING_TABLE_DEG, dtype=float))
        gh, gv = fresnel(eps, psi)
        brewster = pseudo_brewster_rad(eps)
        tables[band] = {"frequency_hz": frequency, "eps": [eps.real, eps.imag],
                        "grazing_deg": list(GRAZING_TABLE_DEG),
                        "abs_h": np.abs(gh), "abs_v": np.abs(gv),
                        "arg_h_deg": np.degrees(np.angle(gh)), "arg_v_deg": np.degrees(np.angle(gv)),
                        "pseudo_brewster_deg": math.degrees(brewster),
                        "abs_v_at_brewster": abs(fresnel(eps, brewster)[1])}
    return tables


def markdown(results, grid, tables) -> str:
    parts = ["# Sea-water permittivity and Fresnel reflection\n"]
    parts.append(f"E1: {results['E1']['values']} hard values, largest error / bound "
                 f"{results['E1']['largest_error_over_bound']:.3f}. E2: sigma(15, 35) = "
                 f"{results['E2']['sigma_s_m']:.6f} S/m. E3: {results['E3']['largest_relative_difference']:.1e}.\n")
    rows = [[fmt(e["frequency_hz"] / 1e9, 5), fmt(e["temperature_c"]), fmt(e["salinity_psu"]),
             f"{e['eps_real']:.4f}", f"{e['eps_imag']:.4f}", f"{e['eps_real_mw2004']:.4f}",
             f"{e['eps_imag_mw2004']:.4f}", f"{e['relative_change']:.2e}"] for e in grid]
    parts.append("## E4: eps (MW04 + MW12) and MW04 alone\n")
    parts.append(markdown_table(["f (GHz)", "T (C)", "S (psu)", "eps'", "-eps'' (signed imag)",
                                 "eps' MW04", "imag MW04", "|d eps|/|eps|"], rows))
    for band, table in tables.items():
        parts.append(f"\n## Fresnel, {band} {table['frequency_hz'] / 1e9:g} GHz, eps = "
                     f"{table['eps'][0]:.4f} {table['eps'][1]:+.4f}j\n")
        rows = [[fmt(p), f"{h:.5f}", f"{v:.5f}", f"{ah:.3f}", f"{av:.3f}"]
                for p, h, v, ah, av in zip(table["grazing_deg"], table["abs_h"], table["abs_v"],
                                           table["arg_h_deg"], table["arg_v_deg"])]
        parts.append(markdown_table(["psi (deg)", "|Gamma_H|", "|Gamma_V|", "arg H (deg)", "arg V (deg)"], rows))
        parts.append(f"\nPseudo-Brewster psi_B = {table['pseudo_brewster_deg']:.4f} deg, "
                     f"|Gamma_V| = {table['abs_v_at_brewster']:.5f}.")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    checks = Checks("permittivity")
    results = run_checks(checks)
    status = checks.finish()
    if arguments.smoke:
        return status
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    grid, tables = permittivity_grid(), fresnel_table()
    write_outputs(arguments.output_dir, "permittivity", markdown(results, grid, tables),
                  {"checks": results, "E4": grid, "fresnel": tables})
    return status


if __name__ == "__main__":
    sys.exit(main())
