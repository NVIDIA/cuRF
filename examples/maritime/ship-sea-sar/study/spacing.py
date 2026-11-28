# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spacing study that sets the spacing_m default, and the extent rule's
check (report only).

The feeder (the closed
feeder mesh, PEC) joined with a sea sheet (sea_water, Meissner-Wentz at 9.65 GHz, 15 C, 35 psu)
over the extent rule's rectangle; calm and sea state 3 (seeds 1-4, then groups of 4 up to 16 while
a paired standard error exceeds 0.33 dB), synthesized on one periodic 0.25 m FFT grid (256 m);
X 9.65 GHz, psi 30 and 10 deg, broadside to the port side, upwind; 64 transmissions over the
1.16 deg integration angle; sbr discovery: max_bounces 2, launch_nodes 2^22, refinement 2,
one facet seed ray, receiver launches on; anchors from the default coverage (0.75 deg): the
first and last transmission.

  E(t) = sum over hull-sea paths p of rho_sub S_p(t) exp(-j 2 k_r R_p(t)),
         rho_sub = Miller-Brown at the radar psi for the band [pi/spacing, 4 pi),
  M(spacing) = 10 log10 mean over seeds of mean over t of |E(t)|^2,
  D(spacing) = max over the 8 cases of |M(spacing) - M(0.5)|,
  spacing_m = the largest of 2, 1 m with D <= 1 dB, otherwise 0.5 m.

    python spacing.py --output-dir DIR --probe PROBE [--work-dir DIR]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import prototype as proto
import ships
from ss0_common import (
    OPERATING_BANDS_HZ,
    FEEDER_OBJ,
    fmt,
    markdown_table,
    radar_positions_m,
    sea_preset,
    write_outputs,
)

SPACINGS_M = (0.5, 1.0, 2.0)
GRAZING_DEG = (30.0, 10.0)
TRANSMISSIONS = 64
FIRST_SEEDS, SEED_GROUP, MAX_SEEDS = 4, 4, 16
SEED_SE_LIMIT_DB = 0.33
DECISION_LIMIT_DB = 1.0
UPWIND_DEG = 90.0  # waves travel toward the radar (+y)
SHIP_SEA = proto.TYPE_NAMES.index("ship_sea")


def scene_for(rows, spacing, sea, realization, eta_cache):
    feeder = ships.particulars("feeder")
    sigma_eta = proto.resolved_sigma_m(sea, spacing)
    rectangle = proto.static_rectangle([feeder.hull], rows, spacing, sigma_eta)
    z = None
    if realization is not None:
        if spacing not in eta_cache:
            eta_cache[spacing] = realization.field(spacing)
        xs, ys = proto.lattice(rectangle, spacing)
        z = realization.sample(eta_cache[spacing], xs, ys)
    return proto.ProbeScene([proto.Hull(FEEDER_OBJ, 0)], rectangle, spacing, z), sigma_eta


def run_case(probe, scene, rows, rho_sub):
    start = time.time()
    result = probe.run(scene, ["discover d", "evaluate e"], anchors=rows[[0, -1]], rows=rows)
    seconds = time.time() - start
    log = {entry["step"]: entry for entry in result["log"]}
    evaluated = result["outputs"]["e"]
    types = evaluated["types"]
    entry = {"rectangle": scene.rectangle, "triangles_sea": log["build"]["sea_triangles"],
             "triangles_hull": log["build"]["hull_triangles"], "rho_sub": rho_sub, "seconds": seconds,
             "probe_seconds": {"build": log["build"]["seconds"], "discover": log["discover"]["seconds"],
                               "evaluate": sum(p["seconds"] for p in log["evaluate"]["polarizations"])},
             "candidates": log["discover"]["candidates"], "types": log["discover"]["types"],
             "n_hs": int(log["discover"]["types"]["ship_sea"]), "sea_eps": log["build"]["sea_eps"]}
    for polarization in ("hh", "vv"):
        field = rho_sub * evaluated[polarization]["rowsum"][:, SHIP_SEA]
        entry[polarization] = {"power": float(np.mean(np.abs(field) ** 2)),
                               "n_hs_found": int(np.sum((types == SHIP_SEA) & (evaluated[polarization]["found"] > 0)))}
    return entry


def db(value: float) -> float:
    return 10.0 * math.log10(value) if value > 0 else -math.inf


def spacing_study(probe: proto.Probe, log=print) -> dict:
    feeder = ships.particulars("feeder")
    sea = sea_preset(3, UPWIND_DEG)
    row_sets = {grazing: radar_positions_m(grazing, TRANSMISSIONS) for grazing in GRAZING_DEG}
    largest = 0.0
    for grazing, rows in row_sets.items():
        for spacing in SPACINGS_M:
            r = proto.static_rectangle([feeder.hull], rows, spacing, proto.resolved_sigma_m(sea, spacing))
            largest = max(largest, r[1] - r[0], r[3] - r[2])
    period = largest + 1.0
    runs = {"calm": {}, "ss3": {}}
    for grazing, rows in row_sets.items():
        for spacing in SPACINGS_M:
            scene, _ = scene_for(rows, spacing, None, None, {})
            runs["calm"][(grazing, spacing)] = run_case(probe, scene, rows, 1.0)
            log(f"calm psi {grazing:g} spacing {spacing:g}: {runs['calm'][(grazing, spacing)]['seconds']:.1f} s")

    def add_seeds(seeds):
        for seed in seeds:
            realization = proto.SeaRealization(sea, seed, period)
            cache = {}
            for grazing, rows in row_sets.items():
                for spacing in SPACINGS_M:
                    scene, _ = scene_for(rows, spacing, sea, realization, cache)
                    rho_sub = proto.subgrid_factor(sea, spacing, math.radians(grazing), OPERATING_BANDS_HZ["X"])
                    runs["ss3"][(seed, grazing, spacing)] = run_case(probe, scene, rows, rho_sub)
            log(f"seed {seed} done")

    seeds = list(range(1, FIRST_SEEDS + 1))
    add_seeds(seeds)
    while True:
        standard_errors = paired_standard_errors(runs, seeds)
        worst = max(standard_errors.values())
        if worst <= SEED_SE_LIMIT_DB or len(seeds) >= MAX_SEEDS:
            break
        more = list(range(len(seeds) + 1, len(seeds) + SEED_GROUP + 1))
        add_seeds(more)
        seeds += more
    return summarize(runs, seeds, standard_errors, period)


def paired_standard_errors(runs, seeds) -> dict:
    errors = {}
    for grazing in GRAZING_DEG:
        for polarization in ("hh", "vv"):
            for spacing in SPACINGS_M[1:]:
                differences = [db(runs["ss3"][(s, grazing, spacing)][polarization]["power"])
                               - db(runs["ss3"][(s, grazing, 0.5)][polarization]["power"]) for s in seeds]
                errors[(grazing, polarization, spacing)] = float(np.std(differences, ddof=1) / math.sqrt(len(seeds)))
    return errors


def summarize(runs, seeds, standard_errors, period) -> dict:
    cases, deviations = [], {spacing: 0.0 for spacing in SPACINGS_M[1:]}
    for sea_name in ("calm", "ss3"):
        for grazing in GRAZING_DEG:
            for polarization in ("hh", "vv"):
                case = {"sea": sea_name, "grazing_deg": grazing, "polarization": polarization, "spacings": {}}
                for spacing in SPACINGS_M:
                    if sea_name == "calm":
                        members = [runs["calm"][(grazing, spacing)]]
                    else:
                        members = [runs["ss3"][(s, grazing, spacing)] for s in seeds]
                    power = float(np.mean([m[polarization]["power"] for m in members]))
                    case["spacings"][spacing] = {
                        "M_db": db(power),
                        "per_seed_db": [db(m[polarization]["power"]) for m in members],
                        "n_hs": [m["n_hs"] for m in members],
                        "n_hs_found": [m[polarization]["n_hs_found"] for m in members],
                        "triangles_sea": members[0]["triangles_sea"], "rectangle": members[0]["rectangle"],
                        "rho_sub": members[0]["rho_sub"],
                        "seconds": float(np.mean([m["seconds"] for m in members]))}
                    if sea_name == "ss3" and spacing != 0.5:
                        case["spacings"][spacing]["paired_se_db"] = standard_errors[(grazing, polarization, spacing)]
                for spacing in SPACINGS_M[1:]:
                    difference = case["spacings"][spacing]["M_db"] - case["spacings"][0.5]["M_db"]
                    case["spacings"][spacing]["difference_db"] = difference
                    deviations[spacing] = max(deviations[spacing], abs(difference))
                cases.append(case)
    passing = [spacing for spacing in (2.0, 1.0) if deviations[spacing] <= DECISION_LIMIT_DB]
    default = passing[0] if passing else 0.5
    return {"cases": cases, "D_db": deviations, "seeds": seeds, "spacing_m_default": default,
            "largest_paired_se_db": max(standard_errors.values()), "synthesis_period_m": period,
            "sea_eps": runs["calm"][(30.0, 1.0)]["sea_eps"],
            "candidates": {f"{k[0]}-{k[1]}": v["candidates"] for k, v in runs["calm"].items()},
            "per_run": {"calm": {f"{k[0]}-{k[1]}": {kk: vv for kk, vv in v.items() if kk not in ("hh", "vv")}
                                 for k, v in runs["calm"].items()},
                        "ss3": {f"{k[0]}-{k[1]}-{k[2]}": {kk: vv for kk, vv in v.items() if kk not in ("hh", "vv")}
                                for k, v in runs["ss3"].items()}}}


def extent_check(probe: proto.Probe, spacings=SPACINGS_M, seed=1, log=print) -> list:
    """Extent check (report only): on a patch twice as large (each side doubled about the
    rule rectangle's center), the share of hull-sea path energy (sum over rows of |S|^2, HH +
    VV) at rows where a sea point lies outside the rule's rectangle, and the change of the
    coherent hull-sea power when those paths are dropped."""
    feeder = ships.particulars("feeder")
    sea = sea_preset(3, UPWIND_DEG)
    results = []
    for grazing in GRAZING_DEG:
        rows = radar_positions_m(grazing, TRANSMISSIONS)
        for sea_name in ("calm", "ss3"):
            for spacing in spacings:
                sigma = proto.resolved_sigma_m(sea, spacing) if sea_name == "ss3" else 0.0
                rule = proto.static_rectangle([feeder.hull], rows, spacing, sigma)
                cx, cy = 0.5 * (rule[0] + rule[1]), 0.5 * (rule[2] + rule[3])
                wx, wy = rule[1] - rule[0], rule[3] - rule[2]
                big = (math.floor((cx - wx) / spacing) * spacing, math.ceil((cx + wx) / spacing) * spacing,
                       math.floor((cy - wy) / spacing) * spacing, math.ceil((cy + wy) / spacing) * spacing)
                z = None
                if sea_name == "ss3":
                    realization = proto.SeaRealization(sea, seed, max(big[1] - big[0], big[3] - big[2]) + 1.0)
                    xs, ys = proto.lattice(big, spacing)
                    z = realization.sample(realization.field(spacing), xs, ys)
                scene = proto.ProbeScene([proto.Hull(FEEDER_OBJ, 0)], big, spacing, z)
                result = probe.run(scene, ["discover d", "evaluate e"], anchors=rows[[0, -1]], rows=rows,
                                   rectangles=[rule])
                evaluated = result["outputs"]["e"]
                hull_sea = evaluated["types"] == SHIP_SEA
                entry = {"grazing_deg": grazing, "sea": sea_name, "spacing_m": spacing, "rule": rule, "doubled": big}
                total = outside = 0.0
                for polarization in ("hh", "vv"):
                    total += float(np.sum(evaluated[polarization]["energy"][hull_sea]))
                    outside += float(np.sum(evaluated[polarization]["outside"][0][hull_sea]))
                    # The coherent effect: hull-sea power with only the inside paths, against all.
                    rowsum = evaluated[polarization]["rowsum"]
                    entry[f"coherent_change_db_{polarization}"] = db(float(np.mean(np.abs(rowsum[:, -1]) ** 2))) - db(
                        float(np.mean(np.abs(rowsum[:, SHIP_SEA]) ** 2)))
                entry["outside_share"] = outside / total if total > 0 else 0.0
                results.append(entry)
                log(f"extent check psi {grazing:g} {sea_name} spacing {spacing:g}: "
                    f"{100 * entry['outside_share']:.4f} %, coherent change HH "
                    f"{entry['coherent_change_db_hh']:+.3f} dB, VV {entry['coherent_change_db_vv']:+.3f} dB")
    return results


def markdown(summary, check) -> str:
    parts = ["# Spacing study\n",
             f"Seeds {summary['seeds'][0]}-{summary['seeds'][-1]}; largest paired SE "
             f"{summary['largest_paired_se_db']:.3f} dB. D(1 m) = {summary['D_db'][1.0]:.3f} dB, "
             f"D(2 m) = {summary['D_db'][2.0]:.3f} dB -> spacing_m = {summary['spacing_m_default']:g} m. "
             f"Sea eps passed: {summary['sea_eps'][0]:.4f} {summary['sea_eps'][1]:+.4f}j.\n"]
    rows = []
    for case in summary["cases"]:
        for spacing, entry in case["spacings"].items():
            rows.append([case["sea"], fmt(case["grazing_deg"]), case["polarization"], fmt(spacing),
                         f"{entry['M_db']:.2f}", "" if spacing == 0.5 else f"{entry['difference_db']:+.2f}",
                         "" if "paired_se_db" not in entry else f"{entry['paired_se_db']:.3f}",
                         f"{np.mean(entry['n_hs']):.0f}", f"{entry['triangles_sea']:,}",
                         f"{entry['rho_sub']:.3f}", f"{entry['seconds']:.1f}"])
    parts.append(markdown_table(["sea", "psi", "pol", "spacing (m)", "M (dB)", "M - M(0.5) (dB)",
                                 "paired SE (dB)", "N_hs", "sea triangles", "rho_sub", "run (s)"], rows))
    if check:
        parts.append("\n## Extent check (report only)\n")
        parts.append(markdown_table(["psi", "sea", "spacing", "outside energy share (%)", "coherent change HH (dB)",
                                     "coherent change VV (dB)"],
                                    [[fmt(c["grazing_deg"]), c["sea"], fmt(c["spacing_m"]),
                                      f"{100 * c['outside_share']:.4f}", f"{c['coherent_change_db_hh']:+.3f}",
                                      f"{c['coherent_change_db_vv']:+.3f}"] for c in check]))
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    arguments = parser.parse_args()
    probe = proto.Probe(arguments.probe, arguments.work_dir or arguments.output_dir / "work")
    start = time.time()
    summary = spacing_study(probe)
    check = extent_check(probe)
    summary["wall_seconds"] = time.time() - start
    text = markdown(summary, check)
    serializable = dict(summary)
    serializable["D_db"] = {str(k): v for k, v in summary["D_db"].items()}
    for case in serializable["cases"]:
        case["spacings"] = {str(k): v for k, v in case["spacings"].items()}
    write_outputs(arguments.output_dir, "spacing", text,
                  {"study": serializable, "extent_check": check})
    return 0


if __name__ == "__main__":
    sys.exit(main())
