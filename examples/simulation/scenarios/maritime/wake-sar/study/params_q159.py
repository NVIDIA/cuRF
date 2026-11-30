# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The film calibration parameters with tau_f = inf (no chemical decay: the film thins by spreading
only), on the clean-sea model of params_q158.py (model V_a).
M_f(a) = M_f0 + Y_s M_b0 (1 - e^(-a/tau_b)), x0 = 0.5, phi_s = 0.5. Reports M_f0 and Y_s M_b0 per
ship, T_D at U10 2/3/7/15 m/s, the reference case's contrast at 1800 and 3600 s, and
max_age = max(T_K, T_D) at the review winds.

    python params_q159.py --run-dir DIR --helper JSON --old-run RUN4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import film_common as fc
import numpy as np
import params_study as ps

WINDS_TD = (2.0, 3.0, 7.0, 15.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--old-run", type=Path, required=True)
    arguments = parser.parse_args()
    ref = json.loads(arguments.helper.read_text())
    old = fc.read_result(arguments.old_run, "params")
    checks = fc.Checks("q159")
    fc.configure(0.0, "resonant", False, True, ref["K"])
    width = fc.WidthLaw(old["width_law"]["s0"], old["width_law"]["kappa_K"], old["width_law"]["kappa_e"])
    tau_f = math.inf
    ships = fc.review_ships()
    # M_f in the limit against the closed form.
    a = np.array([0.0, 10.0, 150.0, 1000.0, 1e5])
    limit = fc.film_content(a, 2.0, 3.0, tau_f)
    closed = 2.0 + 3.0 * (1.0 - np.exp(-a / fc.TAU_B_S))
    checks.check("M_f(a; tau_f = inf) = M_f0 + Y_s M_b0 (1 - e^(-a/tau_b)) (1e-15)",
                 bool(np.allclose(limit, closed, rtol=1e-15, atol=0)))
    case = ps.REFERENCE_CASE
    hob = fc.calibration_anchor()          # the particulars-only anchor of the reference case
    history = {}
    for age in (1800.0, 3600.0):
        gamma = float(fc.peak_film(age, width, hob.length_m, hob.beam_m, 8.0, tau_f))
        history[f"{age:g}"] = {"x": gamma / fc.GAMMA_INF_MOL_M2,
                               "C_db": ps.reference_contrast(float(fc.langmuir_modulus(gamma)), case)}
    per_ship = {}
    for name, ship in ships.items():
        for speed in ship.speeds_mps:
            cal = fc.film_calibration(width, ship.length_m, ship.beam_m, speed, tau_f)
            ages = np.unique(np.concatenate([[0.0, cal["a_peak_s"]], np.logspace(-3.0, 6.0, 20001)]))
            peak_x = float(np.max(fc.peak_film(ages, width, ship.length_m, ship.beam_m, speed, tau_f))) / fc.GAMMA_INF_MOL_M2
            fade = {f"{u:g}": ps.fade_age(width, ship, speed, u, tau_f) for u in WINDS_TD}
            reach = old["per_ship"][name][f"{speed:g}"]["T_K_s"]
            per_ship[f"{name} {speed:g}"] = {
                "m_f0_mol_m": cal["m_f0_mol_m"], "yield_times_mb0_mol_m": cal["yield_times_mb0_mol_m"],
                "a_peak_s": cal["a_peak_s"], "peak_x": peak_x, "T_D_s": fade, "T_K_s": reach,
                "max_age_s": {f"R{r}_U{u:g}": max(reach[r], fade[f"{u:g}"]) for r in ("1000", "2500") for u in (3.0, 7.0)}}
    checks.check("peak x <= x0 + 1e-6 for every ship (tau_f = inf)",
                 all(v["peak_x"] <= fc.X0_FILM + 1e-6 for v in per_ship.values()))
    result = {"tau_f_s": "inf", "x0": fc.X0_FILM, "phi_s": fc.PHI_S, "tau_b_s": fc.TAU_B_S, "K": ref["K"],
              "reference_case": case, "reference_history": history, "per_ship": per_ship}
    rows = [[k, f"{v['m_f0_mol_m']:.4e}", f"{v['yield_times_mb0_mol_m']:.4e}", f"{v['a_peak_s']:.1f}"]
            + [f"{v['T_D_s'][u]:.0f}" for u in ("2", "3", "7", "15")]
            + [f"{v['max_age_s']['R2500_U3']:.0f}", f"{v['max_age_s']['R2500_U7']:.0f}"] for k, v in per_ship.items()]
    markdown = ("# tau_f = inf on the clean-sea model\n\n"
                f"Reference case (147.2 m x 18.6 m anchor at 8 m/s, U10 3, X VV 30, upwind): 1800 s x {history['1800']['x']:.4f}, "
                f"C {history['1800']['C_db']:.3f} dB; 3600 s x {history['3600']['x']:.4f}, C {history['3600']['C_db']:.3f} dB.\n\n"
                + fc.markdown_table(["ship U", "M_f0 (mol/m)", "Y_s M_b0 (mol/m)", "peak age (s)", "T_D U10 2", "T_D 3",
                                     "T_D 7", "T_D 15", "max_age R 2.5 km U10 3", "max_age R 2.5 km U10 7"], rows) + "\n")
    fc.write_outputs(arguments.run_dir, "params_q159", markdown, result)
    print(markdown)
    return checks.finish()


if __name__ == "__main__":
    sys.exit(main())
