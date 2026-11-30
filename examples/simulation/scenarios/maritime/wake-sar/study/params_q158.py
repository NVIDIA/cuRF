# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The study's film rules re-applied to the clean-sea KHCC model (the K05 breaking source J and
the breaking level K of the clean-sea model).

  1. Validates film_common's port (J, B_K clean and damped with the clean wind's J, the tilt slope
     variances, q_T and <cos>) against the FP64 C++ reference
     (tests/wake/shared_physics_reference.hpp on
     tests/sea_clutter/sigma0_reference.hpp), whose values the host helper
     run5/helper/clean_sea_reference.cpp writes to clean_sea_reference.json. K is the reference
     Calibration's breaking_scale() with the damping study's sea-state rule.
  2. Reruns, under the study's rules and the damping model V_a (c_tau = 0):
     - the film calibration (tau_f, M_f0, Y_s M_b0; x0 = 0.5, phi_s = 0.5, -1 dB at 3600 s in the
       reference case: the 147.2 m x 18.6 m calibration anchor at 8 m/s, a set of dimensions
       and not a mesh, U10 3, X, VV, 30 deg, upwind);
     - T_D for the review ship (the feeder) at U10 3, 7, 15 and 2 m/s (|Bragg contrast|
       < 0.2 dB, phi = 0);
     - r(k; E) at the damping study's R4 points (U10 7, 256 midpoint directions as w4_reference).
     Old values: run4 (the pre-clean-sea spectrum); U10 2 old from the pre-clean-sea port
     (CLEAN_SEA off) with run4's tau_f.

    python params_q158.py --run-dir DIR --helper JSON [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import film_common as fc
import numpy as np
import params_study as ps

WINDS_TD = (2.0, 3.0, 7.0, 15.0)


def _init(levels):
    fc.configure(0.0, "resonant", False, True, levels)


def _contrast(task):
    modulus, case = task
    return ps.reference_contrast(modulus, case)


def solve_modulus(pool, case):
    """As params_study.solve_modulus: the smallest E with C(E) <= -1 dB, scan in parallel, then
    bisection in ln E (40 steps from a 0.115 bracket: 1e-13 in ln E)."""
    scan = np.logspace(-6, 0, 121)
    values = list(pool.map(_contrast, [(float(e), case) for e in scan], chunksize=2))
    index = next(i for i, v in enumerate(values) if v <= case["contrast_db"])
    low, high = math.log(scan[index - 1]), math.log(scan[index])
    for _ in range(40):
        middle = 0.5 * (low + high)
        if ps.reference_contrast(math.exp(middle), case) <= case["contrast_db"]:
            high = middle
        else:
            low = middle
    return math.exp(high), {f"{e:.3g}": v for e, v in zip(scan[::10], values[::10])}


def validation(ref):
    rows, worst = [], {}
    ks = np.array(ref["ks"])
    phis = np.array([0.0, 0.5 * math.pi, math.pi])
    for speed, data in ref["spectra"].items():
        u = float(speed)
        clean = fc.spectrum_for(u, 0.0)
        j = clean.source.integral(np.array(ref["J_ks"]))
        jr = np.array(data["J"])
        j_err = float(np.max(np.where(jr > 0, np.abs(j - jr) / np.where(jr > 0, jr, 1), np.abs(j))))
        b = clean.saturation(ks[:, None], phis[None, :]).ravel()
        br = np.array(data["B"])
        b_err = float(np.max(np.where(br > 0, np.abs(b - br) / np.where(br > 0, br, 1), np.abs(b))))
        damped = np.concatenate([fc.spectrum_for(u, e).saturation(ks[:, None], phis[None, :]).ravel() for e in (0.01, 0.1)])
        dr = np.array(data["B_damped"])
        d_err = float(np.max(np.where(dr > 0, np.abs(damped - dr) / np.where(dr > 0, dr, 1), np.abs(damped))))
        bands = {}
        for band in fc.BANDS:
            st = fc.band_state(u, 0.0, band)
            r = data["bands"][band]
            bands[band] = {"up": abs(st.up / r["up"] - 1), "cross": abs(st.cross / r["cross"] - 1),
                           "q_T": abs(st.q / st.breaking_scale / r["q_T"] - 1) if r["q_T"] > 0 else abs(st.q),
                           "mean_cos": abs(st.mean_cosine - r["mean_cos"])}
        rows.append({"U10": u, "J_rel": j_err, "B_rel": b_err, "B_damped_rel": d_err, "bands": bands})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--old-run", type=Path, required=True, help="run4 (pre-clean-sea values)")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    ref = json.loads(arguments.helper.read_text())
    old = fc.read_result(arguments.old_run, "params")
    checks = fc.Checks("q158")
    fc.configure(0.0, "resonant", False, True, ref["K"])
    # 1. Validation.
    rows = validation(ref)
    for r in rows:
        worst_band = max(max(v for k, v in b.items() if k != "mean_cos") for b in r["bands"].values())
        checks.report(f"port vs reference U10 {r['U10']:g}",
                      f"J {r['J_rel']:.1e}, B {r['B_rel']:.1e}, B damped {r['B_damped_rel']:.1e}, "
                      f"tilt/q_T {worst_band:.1e}, <cos> {max(b['mean_cos'] for b in r['bands'].values()):.1e}")
    j_ok = all(r["J_rel"] <= 1e-6 for r in rows)
    b_ok = all(max(r["B_rel"], r["B_damped_rel"]) <= 1e-6 for r in rows)
    checks.check("port J against the reference (1e-6 rel)", j_ok)
    checks.check("port B_K clean and damped against the reference (1e-6 rel)", b_ok)
    # 2. Width law (spectrum-independent): unchanged.
    width_fit = ps.fit_width_law()
    unchanged = all(abs(width_fit[k] - old["width_law"][k]) <= 1e-12 * max(1.0, abs(old["width_law"][k]))
                    for k in ("s0", "kappa_K"))
    checks.check("width law unchanged by the clean-sea model", unchanged)
    width = fc.WidthLaw(width_fit["s0"], width_fit["kappa_K"], width_fit["kappa_e"])
    ships = fc.review_ships()
    case = ps.REFERENCE_CASE
    with ProcessPoolExecutor(max_workers=arguments.workers, initializer=_init, initargs=(ref["K"],)) as pool:
        modulus, scan = solve_modulus(pool, case)
    gamma_target = float(fc.gamma_from_modulus(modulus))
    hob = fc.calibration_anchor()          # the particulars-only anchor of the reference case
    tau_f, monotone = ps.solve_tau_f(width, hob, case, gamma_target)
    feasible = math.isfinite(tau_f)
    # The no-decay limit: the largest x the tau_f rule allows at 3600 s, its contrast, and the age
    # at which the no-decay contrast falls to -1 dB.
    no_decay = 1e12
    x_limit = float(fc.peak_film(case["age_s"], width, hob.length_m, hob.beam_m, 8.0, no_decay)) / fc.GAMMA_INF_MOL_M2
    limit_db = ps.reference_contrast(float(fc.langmuir_modulus(x_limit * fc.GAMMA_INF_MOL_M2)), case)
    lo, hi = math.log(200.0), math.log(3600.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        g = float(fc.peak_film(math.exp(mid), width, hob.length_m, hob.beam_m, 8.0, no_decay))
        if g >= gamma_target:
            lo = mid
        else:
            hi = mid
    age_limit = math.exp(lo)
    checks.check("tau_f rule feasible (a finite tau_f gives -1 dB at 3600 s)", feasible,
                 f"E at -1 dB {modulus:.4g} N/m (x {gamma_target / fc.GAMMA_INF_MOL_M2:.3f}); no-decay limit at 3600 s: "
                 f"x {x_limit:.3f}, C {limit_db:.3f} dB; with no decay -1 dB is reached at a = {age_limit:.0f} s")
    tau_used = tau_f if feasible else old["tau_f"]["tau_f_s"]
    check_db = ps.reference_contrast(float(fc.langmuir_modulus(fc.peak_film(case["age_s"], width, hob.length_m,
                                                                               hob.beam_m, 8.0, tau_used))), case)
    if feasible:
        checks.check("reference contrast -1 dB at 3600 s (1e-3 dB)", abs(check_db + 1.0) <= 1e-3, f"{check_db:.5f} dB")
    else:
        checks.report("interim: tau_f held at run4's value; the reference contrast at 3600 s", f"{check_db:.4f} dB at tau_f {tau_used:.1f} s")
    checks.check("tau_f root unique (Gamma_peak(3600) monotone in tau_f)", monotone)
    tau_f = tau_used
    per_ship, old_rows = {}, {}
    for name, ship in ships.items():
        for speed in ship.speeds_mps:
            cal = fc.film_calibration(width, ship.length_m, ship.beam_m, speed, tau_f)
            fade = {f"{u:g}": ps.fade_age(width, ship, speed, u, tau_f) for u in WINDS_TD}
            ages = np.unique(np.concatenate([[0.0, cal["a_peak_s"]], np.logspace(-3.0, 6.0, 20001)]))
            peak_x = float(np.max(fc.peak_film(ages, width, ship.length_m, ship.beam_m, speed, tau_f))) / fc.GAMMA_INF_MOL_M2
            per_ship[f"{name} {speed:g}"] = {"m_f0_mol_m": cal["m_f0_mol_m"], "yield_times_mb0_mol_m": cal["yield_times_mb0_mol_m"],
                                             "a_peak_s": cal["a_peak_s"], "peak_x": peak_x, "T_D_s": fade}
            o = old["per_ship"][name][f"{speed:g}"]
            old_rows[f"{name} {speed:g}"] = {"m_f0_mol_m": o["calibration"]["m_f0_mol_m"], "T_D_s": dict(o["T_D_s"])}
    checks.check("peak x <= x0 + 1e-6 for every ship", all(v["peak_x"] <= fc.X0_FILM + 1e-6 for v in per_ship.values()))
    # Old T_D at U10 2 (not in run4): the pre-clean-sea port with run4's tau_f.
    fc.configure(0.0, "resonant", False, False)
    old_tau = old["tau_f"]["tau_f_s"]
    for name, ship in ships.items():
        for speed in ship.speeds_mps:
            old_rows[f"{name} {speed:g}"]["T_D_s"]["2"] = ps.fade_age(width, ship, speed, 2.0, old_tau)
    fc.configure(0.0, "resonant", False, True, ref["K"])
    # 3. r(k; E) at R4's points, 256 midpoint directions.
    phi = -math.pi + (np.arange(256) + 0.5) * 2.0 * math.pi / 256
    ks = [1.0, 10.0, 30.0, 100.0, 200.0]
    moduli = [1e-3, 1e-2, 0.1, 1.0]
    clean = fc.spectrum_for(7.0, 0.0)
    r = []
    for e in moduli:
        damped = fc.spectrum_for(7.0, e)
        row = []
        for k in ks:
            c = float(np.sum(clean.saturation(k, phi)))
            row.append(float(np.sum(damped.saturation(k, phi)) / c) if c > 0 else 1.0)
        r.append(row)
    reference_r = np.array(ref["roughness_U7"]).reshape(4, 5)
    r_err = float(np.max(np.abs(np.array(r) - reference_r)))
    checks.check("r(k; E) at R4's points against w4_reference (half unit 5e-7)", r_err <= 5e-7, f"max |diff| {r_err:.1e}")
    old_r = [[1.000, 1.000, 1.000, 0.997, 0.975], [1.000, 1.000, 0.995, 0.709, 0.0], [1.000, 0.956, 0.0, 0.0, 0.0],
             [0.976, 0.0, 0.0, 0.235, 0.0]]
    result = {"helper": str(arguments.helper), "K": ref["K"], "validation": rows, "width_law": width_fit,
              "tau_f_rule_feasible": feasible, "no_decay_x_at_3600": x_limit, "no_decay_contrast_db_at_3600": limit_db,
              "no_decay_age_at_minus_1db_s": age_limit, "tau_f_s": tau_f, "tau_f_interim": not feasible, "tau_f_old_s": old["tau_f"]["tau_f_s"], "E_at_minus_1db_N_m": modulus,
              "E_at_minus_1db_old_N_m": old["tau_f"]["E_at_minus_1db_N_m"], "x_target": gamma_target / fc.GAMMA_INF_MOL_M2,
              "contrast_check_db": check_db, "contrast_scan_db": scan,
              "reference_calibration": fc.film_calibration(width, hob.length_m, hob.beam_m, 8.0, tau_f),
              "per_ship": per_ship, "per_ship_old": old_rows, "roughness_U7": {"k": ks, "E": moduli, "r": r, "reference": reference_r.tolist(),
                                                                                  "max_abs_diff": r_err, "old_run4": old_r}}
    fc.write_outputs(arguments.run_dir, "params_q158", render(result), result)
    print(render(result))
    return checks.finish()


def render(d):
    v = [[fc.fmt(r["U10"]), f"{r['J_rel']:.1e}", f"{r['B_rel']:.1e}", f"{r['B_damped_rel']:.1e}",
          f"{max(b['up'] for b in r['bands'].values()):.1e}", f"{max(b['q_T'] for b in r['bands'].values()):.1e}",
          f"{max(b['mean_cos'] for b in r['bands'].values()):.1e}", f"{d['K'][str(int(r['U10']))]['X']:.4g} / {d['K'][str(int(r['U10']))]['C']:.4g}"]
         for r in d["validation"]]
    rows = []
    for key, n in d["per_ship"].items():
        o = d["per_ship_old"][key]
        rows.append([key, f"{n['m_f0_mol_m']:.3e} ({o['m_f0_mol_m']:.3e})"]
                    + [f"{n['T_D_s'][u]:.0f} ({o['T_D_s'][u]:.0f})" for u in ("2", "3", "7", "15")])
    rr = d["roughness_U7"]
    rrows = [[f"{e:g}"] + [f"{x:.6f}" for x in row] + [" / ".join(f"{x:g}" for x in old)]
             for e, row, old in zip(rr["E"], rr["r"], rr["old_run4"])]
    return ("# Film rules on the clean-sea model\n\n"
            "## Port against the FP64 reference (relative errors)\n\n"
            + fc.markdown_table(["U10", "J", "B_K clean", "B_K damped", "tilt", "q_T", "<cos> abs", "K X / C"], v)
            + f"\n\n## Film calibration\n\nRule feasible: {d['tau_f_rule_feasible']}. No-decay limit at 3600 s: x "
              f"{d['no_decay_x_at_3600']:.3f}, C {d['no_decay_contrast_db_at_3600']:.3f} dB; with no decay -1 dB at a = "
              f"{d['no_decay_age_at_minus_1db_s']:.0f} s.\n\ntau_f used = {d['tau_f_s']:.1f} s"
              f"{' (INTERIM: run4 value, rule infeasible)' if d['tau_f_interim'] else ''} (run4 {d['tau_f_old_s']:.1f} s); E at -1 dB "
              f"{d['E_at_minus_1db_N_m']:.4g} N/m (run4 {d['E_at_minus_1db_old_N_m']:.4g}); x = {d['x_target']:.4g}; "
              f"reference ship M_f0 = Y_s M_b0 = {d['reference_calibration']['m_f0_mol_m']:.4g} mol/m, peak at "
              f"{d['reference_calibration']['a_peak_s']:.1f} s. Width law unchanged: {d['width_law']['s0']:.4f}, "
              f"{d['width_law']['kappa_K']:.5g}, {d['width_law']['kappa_e']:.3g}.\n\n"
            + fc.markdown_table(["ship U", "M_f0 = Y_s M_b0 (run4)", "T_D U10 2 (old)", "T_D 3 (run4)", "T_D 7 (run4)",
                                 "T_D 15 (run4)"], rows)
            + f"\n\n## r(k; E), U10 7, k = {rr['k']}; max |diff| vs w4_reference {rr['max_abs_diff']:.1e}\n\n"
            + fc.markdown_table(["E"] + [f"k {k:g}" for k in rr["k"]] + ["run4 (old)"], rrows) + "\n")


if __name__ == "__main__":
    sys.exit(main())
