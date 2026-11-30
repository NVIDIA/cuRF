# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 2: where the bands meet, with B_K at C_beta bar = 0.024 and the band-joining criteria
J1-J5.

For patch spacing Delta (k_cut = pi / Delta), sea state (preset U10) and radar band (no band
edge depends on incidence):
  - slope variance per band, total and along/across the wind, for the sea's Phi, for B_K and
    for the joined spectrum of each candidate joining rule:
        resolved      k_min <= k < k_cut
        intermediate  k_cut <= k < k_t = k_r/4
        Bragg         k >= k_t (to 3e4 rad/m, where B_K has vanished)
  - the intermediate-band variance the tilt average must carry and its share of the total;
  - the mismatch R_B = B_K / B_Phi at k_cut (omnidirectional and at phi = 0), the
    wavenumbers in [k_p, k_t] where R_B = 1, k_cut / k_p, and the JONSWAP tail level;
  - the orbital-velocity variance of the sea in each band (input to sigma_v, sigma_cell);
  - Cox-Munk at U12.5, B_K alone against Cox-Munk, and the criteria J1-J5 of each rule;
  - the step's effect (J2): the slope variance over [k_j, 2 k_j) of the joined spectrum
    minus that of a continuous join, which blends from Phi at k_j to B_K at 2 k_j linearly in
    ln k. For the fixed join that is [2 pi, 4 pi); |effect| > 0.004 (the J3 scatter) reopens
    the join.

J5 is ownership: the joined spectrum's resolved band [k_min, k_cut) equals the sea's Phi
exactly, so every rule with k_j >= k_cut passes, the cut rule included.

Candidate rules (J4 favors a fixed join):
  fixed_2pi  Phi below k_j = 2 pi rad/m, B_K above;
  crossover  Phi below the lowest k_j >= 2 pi with omnidirectional B_K = B_Phi, B_K above;
  cut        Phi below k_j = k_cut (the patch Nyquist), B_K above.

    python bands.py --output-dir DIR
    python bands.py --smoke
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import kudryavtsev as kd
import numpy as np
import sea_spectrum as ss
from study_common import (
    GRAVITY_MPS2,
    Checks,
    angle_nodes,
    fmt,
    markdown_table,
    radar_wavenumber_rad_m,
    split_polar_grid,
    write_outputs,
)

SPACINGS_M = (0.5, 1.0, 2.0, 4.0)
SEA_STATES = (3, 5, 7)
BANDS = ("X", "C")
RULES = ("fixed_2pi", "crossover", "cut")
CONTINUITY_BOUND = 1.1           # J2
SPACING_INDEPENDENCE_BOUND = 0.001  # J4
STEP_EFFECT_BOUND = 0.004        # J2 reopening: the J3 scatter
COX_MUNK_LIMIT_MPS = 14.0        # CM data reach about 14 m/s: judged only below
PANELS = 400
STEP_EFFECT_PANELS = 64          # one octave in ln k
COMPONENTS = ("total", "up", "cross")


def omnidirectional_sea(sea: ss.SeaParameters, k_rad_m) -> np.ndarray:
    angle, w = angle_nodes()
    k = np.atleast_1d(np.asarray(k_rad_m, dtype=float))
    return np.sum(w[None, :] * ss.saturation(sea, k[:, None], angle[None, :]), axis=1)


def jonswap_tail_level(sea: ss.SeaParameters) -> float:
    """B_Phi(k -> inf), omnidirectional: A_gamma 5 Hs^2 omega_p^4 / (32 g^2) for the omega^-5
    tail with omega^2 = g k."""
    return (ss.jonswap_normalization(sea.gamma) * 5.0 * sea.hs_m ** 2 * sea.peak_rad_s ** 4
            / (32.0 * GRAVITY_MPS2 ** 2))


def crossovers(sea: ss.SeaParameters, spectrum: kd.ShortWaveSpectrum, k_low: float, k_high: float) -> list[float]:
    """Wavenumbers in [k_low, k_high] where omnidirectional B_K = B_Phi (bisection in ln k)."""
    if not k_high > k_low:
        return []
    k = np.logspace(math.log10(k_low), math.log10(k_high), 600)
    difference = np.log(np.maximum(spectrum.omnidirectional(k), 1e-300)) - np.log(omnidirectional_sea(sea, k))
    roots = []
    for index in np.nonzero(np.sign(difference[:-1]) != np.sign(difference[1:]))[0]:
        low, high = k[index], k[index + 1]
        low_sign = np.sign(difference[index])
        for _ in range(60):
            middle = math.sqrt(low * high)
            value = math.log(max(float(spectrum.omnidirectional(middle)[0]), 1e-300)) - math.log(
                float(omnidirectional_sea(sea, middle)[0]))
            if np.sign(value) == low_sign:
                low = middle
            else:
                high = middle
        roots.append(math.sqrt(low * high))
    return roots


class Integrals:
    """Slope variances of Phi and B_K over arbitrary intervals, memoized."""

    def __init__(self, sea: ss.SeaParameters, spectrum: kd.ShortWaveSpectrum):
        self.sea, self.spectrum, self._cache = sea, spectrum, {}

    def sea_band(self, low: float, high: float) -> dict:
        key = ("sea", low, high)
        if key not in self._cache:
            self._cache[key] = ss.slope_variances(self.sea, low, high, panels=PANELS)
        return self._cache[key]

    def kudryavtsev_band(self, low: float, high: float) -> dict:
        key = ("kd", low, high)
        if key not in self._cache:
            self._cache[key] = self.spectrum.slope_variances(low, high, panels=PANELS)
        return self._cache[key]

    def joined_band(self, low: float, high: float, k_join: float) -> dict:
        """Phi below k_join, B_K above, over [low, high)."""
        below = self.sea_band(low, min(high, k_join)) if low < k_join else _zero()
        above = self.kudryavtsev_band(max(low, k_join), high) if high > k_join else _zero()
        return {name: below[name] + above[name] for name in below}

    def step_effect(self, k_join: float, panels: int = STEP_EFFECT_PANELS) -> dict:
        """Slope variance over [k_j, 2 k_j) of the joined spectrum (B_K there) minus that of a
        continuous join B_c = (1 - w) B_Phi + w B_K, w = ln(k/k_j)/ln 2, which equals Phi at
        k_j and B_K at 2 k_j: int int (1 - w)(B_K - B_Phi) dphi d ln k (total, up, cross)."""
        key = ("step", k_join, panels)
        if key not in self._cache:
            grid = split_polar_grid(k_join, 2.0 * k_join, self.spectrum.breakpoints, panels=panels)
            ramp = 1.0 - np.log(grid.k / k_join) / math.log(2.0)
            excess = ramp * (self.spectrum.saturation(grid.k, grid.angle) - ss.saturation(self.sea, grid.k, grid.angle))
            self._cache[key] = {"total": grid.integrate(excess),
                                "up": grid.integrate(excess * np.cos(grid.angle) ** 2),
                                "cross": grid.integrate(excess * np.sin(grid.angle) ** 2)}
        return self._cache[key]


def _zero() -> dict:
    return {name: 0.0 for name in COMPONENTS}


def join_wavenumber(rule: str, k_cut: float, crossover_k: float | None) -> float | None:
    if rule == "fixed_2pi":
        return 2.0 * math.pi
    if rule == "crossover":
        return crossover_k
    if rule == "cut":
        return k_cut
    raise ValueError(rule)


def cox_munk_comparison(mss: dict, cox_munk: dict) -> dict:
    """mss minus Cox-Munk for total/up/cross, and whether all lie inside CM's scatter."""
    difference = {name: mss[name] - cox_munk[name] for name in COMPONENTS}
    inside = all(abs(difference[name]) <= cox_munk[f"scatter_{name}"] for name in COMPONENTS)
    return {"difference": difference, "inside_scatter": inside}


def run_study(sea_states=SEA_STATES, bands=BANDS, spacings_m=SPACINGS_M, rules=RULES) -> dict:
    cases, rule_rows, per_sea = [], [], []
    for sea_state in sea_states:
        sea = ss.sea_parameters(sea_state)
        wind = kd.wind_from_speed(sea.wind_speed_mps)
        spectrum = kd.ShortWaveSpectrum(wind)
        integrals = Integrals(sea, spectrum)
        k_min, _ = ss.band_limits(sea, 1.0)
        k_peak = sea.peak_rad_s ** 2 / GRAVITY_MPS2
        speed_12p5 = kd.wind_at_height(wind, 12.5)
        cox_munk = kd.cox_munk_clean(speed_12p5)
        crossing = crossovers(sea, spectrum, 2.0 * math.pi, 1.0e3)
        kudryavtsev_total = integrals.kudryavtsev_band(kd.K_LOWER_RAD_M, kd.K_UPPER_RAD_M)
        per_sea.append({"sea_state": sea_state, "wind_speed_mps": sea.wind_speed_mps,
                        "friction_velocity_mps": wind.friction_velocity_mps, "u12p5_mps": speed_12p5,
                        "k_peak_rad_m": k_peak, "k_min_rad_m": k_min,
                        "jonswap_tail_level": jonswap_tail_level(sea),
                        "kudryavtsev_omni_at_2pi": float(spectrum.omnidirectional(2.0 * math.pi)[0]),
                        "crossovers_above_2pi": crossing, "cox_munk": cox_munk,
                        "cox_munk_judged": speed_12p5 <= COX_MUNK_LIMIT_MPS,
                        "kudryavtsev_total_mss": kudryavtsev_total,
                        "fixed_join_step_effect": integrals.step_effect(2.0 * math.pi),
                        "kudryavtsev_alone_vs_cox_munk": cox_munk_comparison(kudryavtsev_total, cox_munk)})
        for band in bands:
            k_tilt = kd.tilt_wavenumber(radar_wavenumber_rad_m(band))
            crossing_in_range = crossovers(sea, spectrum, k_peak, k_tilt)
            totals_by_rule = {rule: [] for rule in rules}
            for spacing in spacings_m:
                k_cut = math.pi / spacing
                edges = (k_min, k_cut, k_tilt, kd.K_UPPER_RAD_M)
                velocity = ss.band_moments(sea, [k_min, k_cut, k_tilt], 0.0, 0.0)
                record = {
                    "sea_state": sea_state, "band": band, "spacing_m": spacing,
                    "k_cut_rad_m": k_cut, "k_tilt_rad_m": k_tilt, "k_cut_over_k_peak": k_cut / k_peak,
                    "sea": [integrals.sea_band(a, b) for a, b in zip(edges[:-1], edges[1:])],
                    "kudryavtsev": [integrals.kudryavtsev_band(max(a, kd.K_LOWER_RAD_M), b)
                                    for a, b in zip(edges[:-1], edges[1:])],
                    "velocity_variance": [{name: v[name] for name in
                                           ("velocity_vertical", "velocity_up", "velocity_cross")}
                                          for v in velocity],
                    "mismatch_omni_at_k_cut": float(spectrum.omnidirectional(k_cut)[0])
                    / float(omnidirectional_sea(sea, k_cut)[0]),
                    "mismatch_downwind_at_k_cut": float(spectrum.saturation(k_cut, 0.0))
                    / float(ss.saturation(sea, k_cut, 0.0)),
                    "crossovers_in_k_peak_to_k_tilt": crossing_in_range, "rules": {}}
                for rule in rules:
                    k_join = join_wavenumber(rule, k_cut, crossing[0] if crossing else None)
                    if k_join is None:
                        record["rules"][rule] = None
                        continue
                    parts = [integrals.joined_band(a, b, k_join) for a, b in zip(edges[:-1], edges[1:])]
                    summed = {n: sum(p[n] for p in parts) for n in COMPONENTS}
                    direct = {n: integrals.sea_band(k_min, k_join)[n]
                              + integrals.kudryavtsev_band(k_join, kd.K_UPPER_RAD_M)[n] for n in COMPONENTS}
                    step = float(spectrum.omnidirectional(k_join)[0]) / float(omnidirectional_sea(sea, k_join)[0])
                    step_effect = integrals.step_effect(k_join)
                    comparison = cox_munk_comparison(summed, cox_munk)
                    # J5 (ownership): the resolved band of the joined spectrum is the sea's Phi, exactly.
                    resolved_sea = integrals.sea_band(k_min, k_cut)
                    record["rules"][rule] = {
                        "k_join_rad_m": k_join, "bands": parts, "total": summed,
                        "intermediate_share": parts[1]["total"] / summed["total"],
                        "J1_relative_error": abs(summed["total"] - direct["total"]) / direct["total"],
                        "J2_step": step, "J2_pass": 1.0 / CONTINUITY_BOUND <= step <= CONTINUITY_BOUND,
                        "J2_step_effect": step_effect,
                        "J2_step_effect_reopens": abs(step_effect["total"]) > STEP_EFFECT_BOUND,
                        "J3": comparison["difference"], "J3_judged": speed_12p5 <= COX_MUNK_LIMIT_MPS,
                        "J3_pass": comparison["inside_scatter"],
                        "J5_pass": all(parts[0][n] == resolved_sea[n] for n in COMPONENTS)}
                    totals_by_rule[rule].append(summed["total"])
                cases.append(record)
            for rule, totals in totals_by_rule.items():
                if not totals:
                    continue
                spread = max(totals) - min(totals)
                rule_rows.append({"sea_state": sea_state, "band": band, "rule": rule, "J4_spread": spread,
                                  "J4_pass": spread <= SPACING_INDEPENDENCE_BOUND})
    return {"sea_states": per_sea, "cases": cases, "spacing_independence": rule_rows}


def _signed(difference: dict) -> str:
    return "/".join(f"{difference[name]:+.4f}" for name in COMPONENTS)


def render(result: dict) -> str:
    sea_rows = []
    for s in result["sea_states"]:
        alone = s["kudryavtsev_alone_vs_cox_munk"]
        sea_rows.append([str(s["sea_state"]), fmt(s["wind_speed_mps"]), fmt(s["u12p5_mps"]), fmt(s["k_peak_rad_m"]),
                         fmt(s["jonswap_tail_level"]), fmt(s["kudryavtsev_omni_at_2pi"]),
                         ", ".join(fmt(k) for k in s["crossovers_above_2pi"]) or "none",
                         fmt(s["kudryavtsev_total_mss"]["total"]), fmt(s["cox_munk"]["total"]),
                         _signed(alone["difference"]),
                         ("yes" if alone["inside_scatter"] else "no") if s["cox_munk_judged"] else "not judged",
                         _signed(s["fixed_join_step_effect"]),
                         "yes" if abs(s["fixed_join_step_effect"]["total"]) > STEP_EFFECT_BOUND else "no"])
    case_rows, rule_rows = [], []
    for c in result["cases"]:
        case_rows.append([str(c["sea_state"]), c["band"], fmt(c["spacing_m"]), fmt(c["k_tilt_rad_m"]),
                          fmt(c["k_cut_over_k_peak"]), fmt(c["sea"][0]["total"]), fmt(c["sea"][1]["total"]),
                          fmt(c["kudryavtsev"][1]["total"]), fmt(c["kudryavtsev"][2]["total"]),
                          fmt(c["mismatch_omni_at_k_cut"]), fmt(c["mismatch_downwind_at_k_cut"]),
                          ", ".join(fmt(k) for k in c["crossovers_in_k_peak_to_k_tilt"]) or "none",
                          fmt(c["velocity_variance"][1]["velocity_vertical"])])
        for rule, values in c["rules"].items():
            if values is None:
                continue
            rule_rows.append([str(c["sea_state"]), c["band"], fmt(c["spacing_m"]), rule,
                              fmt(values["k_join_rad_m"]), fmt(values["total"]["total"]),
                              fmt(values["intermediate_share"]), fmt(values["J1_relative_error"], 2),
                              fmt(values["J2_step"]), "yes" if values["J2_pass"] else "no",
                              _signed(values["J3"]),
                              ("yes" if values["J3_pass"] else "no") if values["J3_judged"] else "not judged",
                              "yes" if values["J5_pass"] else "no",
                              _signed(values["J2_step_effect"]),
                              "yes" if values["J2_step_effect_reopens"] else "no"])
    spread_rows = [[str(r["sea_state"]), r["band"], r["rule"], fmt(r["J4_spread"], 2),
                    "yes" if r["J4_pass"] else "no"] for r in result["spacing_independence"]]
    return "\n".join([
        "# Study 2: where the bands meet", "",
        f"B_K with C_beta bar = {kd.MEAN_GROWTH_PARAMETER}.", "",
        "Bands: resolved k < k_cut = pi/Delta, intermediate k_cut <= k < k_t = k_r/4, Bragg k >= k_t.", "",
        "## Per sea state", "",
        "B tail: JONSWAP omnidirectional B_Phi(k -> inf); B_K(2pi): omnidirectional B_K at 2 pi rad/m; "
        "crossovers: k >= 2 pi where B_K = B_Phi; mss B_K: all k; CM: Cox-Munk clean total at U12.5; "
        "B_K - CM: B_K alone minus Cox-Munk, total/up/cross (bounds 0.004/0.004/0.002); step effect: "
        "the fixed join's slope variance over [2 pi, 4 pi) minus a continuous join's (Phi at 2 pi to "
        f"B_K at 4 pi, linear in ln k), total/up/cross; reopen: |total| > {STEP_EFFECT_BOUND}.", "",
        markdown_table(["Sea state", "U10", "U12.5", "k_p", "B tail", "B_K(2pi)", "Crossovers", "mss B_K", "CM",
                        "B_K - CM", "Inside", "Step effect", "Reopen"], sea_rows), "",
        "## Slope variance per band", "",
        "res/int: the sea's Phi in the resolved and intermediate bands; B_K int/Bragg: B_K in the "
        "intermediate and Bragg bands; R_B: B_K/B_Phi at k_cut (omnidirectional, downwind); R_B = 1: "
        "wavenumbers in [k_p, k_t]; w^2 int: vertical orbital-velocity variance of Phi in the "
        "intermediate band (m^2/s^2).", "",
        markdown_table(["SS", "Band", "Delta", "k_t", "k_cut/k_p", "Phi res", "Phi int", "B_K int", "B_K Bragg",
                        "R_B omni", "R_B down", "R_B = 1", "w^2 int"], case_rows), "",
        "## Joining rules: J1, J2, J3, J5", "",
        "J3: joined minus Cox-Munk, total/up/cross (bounds 0.004/0.004/0.002); judged for U12.5 <= 14 m/s. "
        "J5: the resolved band is the sea's Phi, exactly. Step effect: slope variance over [k_j, 2 k_j) of "
        "the joined spectrum minus a continuous join's, total/up/cross; reopen: |total| > "
        f"{STEP_EFFECT_BOUND}.", "",
        markdown_table(["SS", "Band", "Delta", "Rule", "k_j", "mss", "int share", "J1 err", "J2 step",
                        "J2", "J3 diff", "J3", "J5", "Step effect", "Reopen"], rule_rows), "",
        "## J4: spread of the joined total mss over Delta (bound 0.001)", "",
        markdown_table(["SS", "Band", "Rule", "Spread", "J4"], spread_rows)])


def smoke() -> int:
    checks = Checks("bands")
    sea = ss.sea_parameters(5)
    spectrum = kd.ShortWaveSpectrum(kd.wind_from_speed(sea.wind_speed_mps))
    checks.relative("JONSWAP tail level: closed form vs B_Phi at large k",
                    float(omnidirectional_sea(sea, 400.0)[0]), jonswap_tail_level(sea), 1e-4)
    integrals = Integrals(sea, spectrum)
    k_min, _ = ss.band_limits(sea, 1.0)
    whole = integrals.sea_band(k_min, 30.0)
    parts = [integrals.sea_band(k_min, 3.0), integrals.sea_band(3.0, 30.0)]
    checks.relative("Phi slope variance additive over bands", parts[0]["total"] + parts[1]["total"],
                    whole["total"], 1e-6)
    joined = integrals.joined_band(1.0, 100.0, 2.0 * math.pi)
    expected = (integrals.sea_band(1.0, 2.0 * math.pi)["total"]
                + integrals.kudryavtsev_band(2.0 * math.pi, 100.0)["total"])
    checks.relative("joined band = Phi below k_j + B_K above", joined["total"], expected, 1e-14)
    roots = crossovers(sea, spectrum, 2.0 * math.pi, 1.0e3)
    if roots:
        ratio = float(spectrum.omnidirectional(roots[0])[0]) / float(omnidirectional_sea(sea, roots[0])[0])
        checks.relative("crossover: B_K = B_Phi there", ratio, 1.0, 1e-8)
    else:
        checks.check("crossover search runs (no crossing above 2 pi for sea state 5)", True)
    result = run_study(sea_states=(5,), bands=("X",), spacings_m=(1.0, 2.0))
    checks.check("band edges: k_t = k_r/4 for every case",
                 all(abs(c["k_tilt_rad_m"] - 0.25 * radar_wavenumber_rad_m(c["band"])) < 1e-12
                     for c in result["cases"]))
    worst_j1 = max(values["J1_relative_error"] for case in result["cases"]
                   for values in case["rules"].values() if values)
    checks.check("J1 (counted once) holds as an identity to 1e-6", worst_j1 <= 1e-6, f"worst {worst_j1:.1e}")
    fixed = [row for row in result["spacing_independence"] if row["rule"] == "fixed_2pi"]
    checks.check("J4 spread of a fixed join is numerical only (<= 1e-9)",
                 all(row["J4_spread"] <= 1e-9 for row in fixed))
    checks.check("J5 (ownership): every rule with k_j >= k_cut, the cut rule included, keeps Phi below k_cut",
                 all(values["J5_pass"] == (values["k_join_rad_m"] >= case["k_cut_rad_m"])
                     for case in result["cases"] for values in case["rules"].values() if values)
                 and all(case["rules"]["cut"]["J5_pass"] for case in result["cases"]))
    below_cut = integrals.joined_band(k_min, 3.0, 2.0)
    checks.check("J5 encoding fails a join below k_cut", below_cut["total"] != integrals.sea_band(k_min, 3.0)["total"])
    # Step effect (J2): (1 - w) in [0, 1], so it lies between 0 and the window's B_K - Phi.
    effect = integrals.step_effect(2.0 * math.pi)
    window = (integrals.kudryavtsev_band(2.0 * math.pi, 4.0 * math.pi)["total"]
              - integrals.sea_band(2.0 * math.pi, 4.0 * math.pi)["total"])
    checks.check("step effect lies between 0 and the window's B_K - Phi slope variance",
                 min(0.0, window) <= effect["total"] <= max(0.0, window),
                 f"effect {effect['total']:+.5f}, window {window:+.5f}")
    checks.relative("step effect: up + cross = total", effect["up"] + effect["cross"], effect["total"], 1e-12)
    checks.relative("step effect converged in the quadrature (64 vs 128 panels)", effect["total"],
                    integrals.step_effect(2.0 * math.pi, panels=128)["total"], 1e-6)
    sea_sum = ss.slope_variances(sea, 2.0 * math.pi, 4.0 * math.pi, panels=PANELS)["total"]
    kd_sum = spectrum.slope_variances(2.0 * math.pi, 4.0 * math.pi, panels=PANELS)["total"]
    checks.report("J2: fixed join's step effect on the slope variance over [2 pi, 4 pi), sea state 5",
                  f"{effect['total']:+.5f} (bound {STEP_EFFECT_BOUND}); B_K {kd_sum:.5f}, Phi {sea_sum:.5f}")
    checks.check("study pipeline runs on the smoke grid and renders", bool(render(result)))
    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, help="write bands.md and .json here")
    parser.add_argument("--smoke", action="store_true", help="internal-consistency checks only")
    arguments = parser.parse_args()
    if arguments.smoke:
        return smoke()
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    result = run_study()
    write_outputs(arguments.output_dir, "bands", render(result), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
