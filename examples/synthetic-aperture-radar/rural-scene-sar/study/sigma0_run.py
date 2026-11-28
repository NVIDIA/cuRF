# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Studies 1-2 entry point: reproduces every output under data/output/t0-study-sigma0/.

    python examples/synthetic-aperture-radar/rural-scene-sar/study/sigma0_run.py [--output-dir DIR]
        [--refit-j17 XLSX]

--output-dir defaults to the study's own directory data/output/t0-study-sigma0/; pass a new
directory (under the example's data/output/) to keep an earlier run.

Writes results.json (everything), one CSV per result table, and summary.md. With --refit-j17
the J17 crown fit (templates_j17_fit.py) is re-run isolated (python -I) on the downloaded
GlobalAllometricDatabase.xlsx and compared with the constants in templates_study2.py.
numpy/scipy only, CPU only.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sigma0_refs as refs
import sigma0_soil as soil
import sigma0_study1 as study1
import sigma0_summary as summary
import sigma0_water as water
import templates_study2 as study2


def _jsonable(obj):
    if isinstance(obj, dict):
        return {("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


OUTPUT_DIR = refs.OUTPUT_DIR  # set by main() from --output-dir


def _write_csv(name, header, rows):
    path = OUTPUT_DIR / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])


def write_tables(res):
    s1 = res["study1"]["soil"]
    rows = []
    for model, c in s1["candidates"].items():
        for band in ("X", "C"):
            for pol in ("HH", "VV"):
                st = c["stats"][band][pol]
                for i, theta in enumerate(refs.THETA_GRID_DEG):
                    rows.append([model, band, pol, float(theta), st["mean_db"][i], st["p05_db"][i], st["p95_db"][i]])
    _write_csv("soil_candidates.csv", ["model", "band", "pol", "theta_deg", "m_M_db", "p05_db", "p95_db"], rows)
    rows = [[model, pol, r["theta_deg"], r["model_db"], r["ref_db"], r["diff_db"], r["T_db"], r["excess_db"],
             r["pass"]] for model, c in s1["candidates"].items() for pol in ("HH", "VV") for r in c["s1_rows"][pol]]
    _write_csv("soil_s1_x_band.csv", ["model", "pol", "theta_deg", "m_M_db", "ref_db", "diff_db", "T_db",
                                      "excess_db", "pass"], rows)
    _write_csv("water_reference.csv", ["band", "pol", "wind_mps", "theta_deg", "sigma0_db", "e_ref_db"],
               [[r["band"], r["pol"], r["wind_mps"], r["theta_deg"], r["sigma0_db"], r["e_ref_db"]]
                for r in res["study1"]["water"]])
    road = res["study1"]["road"]
    _write_csv("road_x_band.csv", ["pol", "theta_deg", "model_db", "ref_db", "diff_db", "T_db", "excess_db", "pass"],
               [[pol, r["theta_deg"], r["model_db"], r["ref_db"], r["diff_db"], r["T_db"], r["excess_db"], r["pass"]]
                for pol in ("HH", "VV") for r in road["rows"][pol]])
    rows = []
    for cls, e in res["study1"]["wcm"]["classes"].items():
        for mult, fit in e["X"]["fits_by_B_multiplier"].items():
            for pol in ("HH", "VV"):
                for r in fit[pol]["rows"]:
                    rows.append([cls, mult, fit["B"], pol, fit[pol]["A"], r["theta_deg"], r["model_db"], r["ref_db"],
                                 r["diff_db"], r["T_db"], r["excess_db"], r["pass"]])
    _write_csv("wcm_x_band_fits.csv", ["class", "B_multiplier", "B", "pol", "A_fit", "theta_deg", "model_db",
                                       "ref_db", "diff_db", "T_db", "excess_db", "pass"], rows)
    rows = []
    for (band, group), k in res["study2"]["kappa"].items():
        for e in k["used"]:
            rows.append([band, group, e["reference"], e["forest_type"], e["polarization"], e["value"], e["low"],
                         e["high"], "used", e["value_rule"]])
        for e in k["reported"]:
            rows.append([band, group, e["reference"], e["forest_type"], e["polarization"], "", e["low"], e["high"],
                         "reported", e["excluded"]])
    _write_csv("kappa_entries.csv", ["band", "group", "reference", "forest_type", "pol", "value_db_per_m",
                                     "low", "high", "use", "rule"], rows)
    rows = []
    for (name, band, pol), c in res["study2"]["closed_canopy"].items():
        for label in ("nominal", "kappa_min", "kappa_max"):
            for r in c[label]["rows"]:
                rows.append([name, band, pol, label, c["gated"], r["theta_deg"], r["model_db"], r["ref_db"],
                             r["diff_db"], r["T_db"], r["excess_db"], r["pass"], r["two_way_transmissivity"]])
    _write_csv("closed_canopy_2c.csv", ["template", "band", "pol", "kappa", "gated", "theta_deg", "model_db",
                                        "ref_db", "diff_db", "T_db", "excess_db", "pass", "transmissivity"], rows)
    # Calibration correction: coefficients at full precision (repr).
    with (OUTPUT_DIR / "calibration_delta.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "handbook_class", "pol", "applied", "a0_db", "a1_db", "a2_db",
                         "max_abs_delta_20_60_db", "uncorrected_max_excess_db", "corrected_max_excess_db",
                         "ref_theta_low_deg", "ref_theta_high_deg", "model"])
        for d in res["study1"]["calibration_delta"]:
            writer.writerow([d["class"], d["handbook_class"], d["pol"], d["applied"], repr(d["a0"]), repr(d["a1"]),
                             repr(d["a2"]), repr(d["max_abs_delta_20_60_db"]), repr(d["uncorrected_max_excess_db"]),
                             repr(d["corrected_max_excess_db"]), d["ref_theta_deg"][0], d["ref_theta_deg"][1],
                             d["model"]])


def main(argv=None):
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit-j17", metavar="XLSX", help="re-run the J17 crown fit on this file")
    parser.add_argument("--output-dir", type=Path, default=refs.OUTPUT_DIR,
                        help="output directory (default: the study's own output directory, "
                             "examples/synthetic-aperture-radar/rural-scene-sar/data/output/t0-study-sigma0)")
    args = parser.parse_args(argv)
    OUTPUT_DIR = args.output_dir.resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fit_json = OUTPUT_DIR / "j17_crown_fit.json"
    if args.refit_j17:
        subprocess.run([sys.executable, "-I", str(refs.STUDY_DIR / "templates_j17_fit.py"), args.refit_j17,
                        str(fit_json)], check=True)
    elif not fit_json.exists():  # compare with the last refit kept in the default directory
        fit_json = refs.OUTPUT_DIR / "j17_crown_fit.json"

    checks = {
        "spm_limit_max_abs_db": {b: soil.spm_check(refs.BANDS[b]["k_rad_per_m"]) for b in ("X", "C")},
        "xmod2_port_vs_sc2_figure63_max_abs_db": water.check_against_published(),
        "quadrature_16_vs_24_max_abs_db": {m: study1.quadrature_convergence(m) for m in study1.MODELS},
        "j17_crown_constants_vs_fit_max_abs": study2.check_crown_fit_file(fit_json),
        "permittivity_d85": {b: {f"{mv:.2f}": [float(np.real(e)), float(np.imag(e))] for mv in (0.09, 0.2, 0.31)
                                 for e in [soil.dobson85_permittivity(mv, refs.BANDS[b]["frequency_hz"])]}
                             for b in ("X", "C")},
    }
    soil_res = study1.soil_choice()
    chosen = soil_res["chosen"]
    res = {
        "conventions": {"bands": refs.BANDS, "theta_grid_deg": refs.THETA_GRID_DEG, "prior": refs.PRIOR,
                        "nominal_soil": refs.NOMINAL_SOIL, "soil_texture": soil.SOIL_TEXTURE,
                        "validity": soil.VALIDITY},
        "checks": checks,
        "study1": {"soil": soil_res, "water": study1.water_table(), "road": study1.road_fit(chosen),
                   "wcm": study1.wcm_study(chosen)},
    }
    res["study1"]["calibration_delta"] = study1.calibration_delta(soil_res, res["study1"]["road"],
                                                                  res["study1"]["wcm"])
    res["study2"] = study2.study2(chosen, res["study1"]["wcm"])
    res["runtime_s"] = time.time() - t0
    write_tables(res)
    with (OUTPUT_DIR / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(res), handle, indent=1)
    (OUTPUT_DIR / "summary.md").write_text(summary.render(res), encoding="utf-8")
    print(f"Studies 1-2: soil model {chosen} ({soil_res['decision_rule']}); "
          f"outputs in {OUTPUT_DIR} ({res['runtime_s']:.1f} s)")


if __name__ == "__main__":
    main()
