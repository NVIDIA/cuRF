# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The slope-aware extent against a large reference patch.

The base extent rule takes the hull-sea leg at the radar grazing psi. A sea facet tilted by alpha
toward the hull lowers it to psi - 2 alpha, so the specular point lies farther toward the
radar. The slope-aware rule (prototype.SlopeExtension) uses
    psi_eff = max(psi_min - 2 k s_along, f psi_min),   d_max = (z_top + 4 sigma_eta)/tan psi_eff,
with s_along the rms slope of the resolved sea along the look, and widens the two sides
across the look by d_max 2 k s_across tan psi_eff.

The measurement: the feeder (at rest) on the sea at spacing 0.5 m, psi 30 and 10 deg, sea
states 3 and 5 upwind, the prototype discovery (max_bounces 2) at the adopted 2^20 launch
nodes. The reference patch spans the
base rule's rectangle widened to twice its width along the ship and reaching 4 d_max toward
the radar. For each candidate rectangle: the share of hull-sea path energy (sum of |S|^2 over
rows, HH + VV) with a sea point outside it, and the change of the coherent hull-sea power
(mean over rows of |sum S exp(-j 2 k R)|^2) when those paths are dropped.

Choice: the smallest candidate (by area, summed over the cases) whose coherent change is within
0.1 dB in every case and polarization.

    python extent_residual.py --output-dir DIR --probe PROBE [--seeds 1 2]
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
from ss0_common import FEEDER_OBJ, markdown_table, radar_positions_m, sea_preset, write_outputs

SPACING_M = 0.5
TRANSMISSIONS = 64
UPWIND_DEG = 90.0
COHERENT_LIMIT_DB = 0.1
REACH_FACTOR = 4.0
LAUNCH_NODES = 2 ** 20
CANDIDATES = {"fixed rule": None, "extent_factor 2": "factor2",
              "k 1, floor psi/2": proto.SlopeExtension(1.0, 0.5),
              "k 1, floor psi/3": proto.SlopeExtension(1.0, 1.0 / 3.0),
              "k 2, floor psi/2": proto.SlopeExtension(2.0, 0.5),
              "k 2, floor psi/3": proto.SlopeExtension(2.0, 1.0 / 3.0)}
HULL_SEA = (proto.TYPE_NAMES.index("ship_sea"), proto.TYPE_NAMES.index("ship_sea_ship"))


def db(value: float) -> float:
    return 10.0 * math.log10(value) if value > 0 else -math.inf


def doubled(rectangle):
    """Each side doubled about the center (extent_factor 2), on the 0.5 m lattice."""
    cx, cy = 0.5 * (rectangle[0] + rectangle[1]), 0.5 * (rectangle[2] + rectangle[3])
    wx, wy = rectangle[1] - rectangle[0], rectangle[3] - rectangle[2]
    return (math.floor((cx - wx) / SPACING_M) * SPACING_M, math.ceil((cx + wx) / SPACING_M) * SPACING_M,
            math.floor((cy - wy) / SPACING_M) * SPACING_M, math.ceil((cy + wy) / SPACING_M) * SPACING_M)


def run_case(probe, grazing, sea_state, seed) -> dict:
    feeder = ships.particulars("feeder")
    sea = sea_preset(sea_state, UPWIND_DEG)
    rows = radar_positions_m(grazing, TRANSMISSIONS)
    sigma = proto.resolved_sigma_m(sea, SPACING_M)
    frozen_details = []
    frozen = proto.static_rectangle([feeder.hull], rows, SPACING_M, sigma, details=frozen_details)
    rectangles, details = {}, {}
    for name, rule in CANDIDATES.items():
        if rule is None:
            rectangles[name], details[name] = frozen, frozen_details[0]
        elif rule == "factor2":
            rectangles[name], details[name] = doubled(frozen), {}
        else:
            info = []
            rectangles[name] = proto.static_rectangle([feeder.hull], rows, SPACING_M, sigma, slope=rule, sea=sea,
                                                      details=info)
            details[name] = info[0]
    width = frozen[1] - frozen[0]
    reach = REACH_FACTOR * frozen_details[0]["d_max_m"]
    reference = (math.floor((frozen[0] - 0.5 * width) / SPACING_M) * SPACING_M,
                 math.ceil((frozen[1] + 0.5 * width) / SPACING_M) * SPACING_M,
                 math.floor((frozen[2] - 20.0) / SPACING_M) * SPACING_M,
                 math.ceil((feeder.hull[:, 1].max() + reach + 2 * SPACING_M) / SPACING_M) * SPACING_M)
    covered = {name: (r[0] >= reference[0] and r[1] <= reference[1] and r[2] >= reference[2]
                      and r[3] <= reference[3]) for name, r in rectangles.items()}
    realization = proto.SeaRealization(sea, seed, max(reference[1] - reference[0], reference[3] - reference[2]) + 1.0)
    xs, ys = proto.lattice(reference, SPACING_M)
    z = realization.sample(realization.field(SPACING_M), xs, ys)
    scene = proto.ProbeScene([proto.Hull(FEEDER_OBJ, 0)], reference, SPACING_M, z)
    # The adopted launch-node default; 2^22 with refinement 2 is refused on the large
    # 10 deg reference patch (refinement beyond 2^26 rays).
    scene.discovery = dict(scene.discovery, launch_nodes=LAUNCH_NODES)
    names = list(rectangles)
    start = time.time()
    result = probe.run(scene, ["discover d", "evaluate e"], anchors=rows[[0, -1]], rows=rows,
                       rectangles=[rectangles[n] for n in names])
    evaluated = result["outputs"]["e"]
    hull_sea = np.isin(evaluated["types"], HULL_SEA)
    entry = {"grazing_deg": grazing, "sea_state": sea_state, "seed": seed, "reference": reference,
             "reference_triangles": 2 * len(xs[:-1]) * len(ys[:-1]), "seconds": time.time() - start,
             "candidates": {}}
    for index, name in enumerate(names):
        total = outside = 0.0
        coherent = {}
        for polarization in ("hh", "vv"):
            total += float(np.sum(evaluated[polarization]["energy"][hull_sea]))
            outside += float(np.sum(evaluated[polarization]["outside"][index][hull_sea]))
            rowsum = evaluated[polarization]["rowsum"]
            everything = rowsum[:, HULL_SEA[0]] + rowsum[:, HULL_SEA[1]]
            inside = rowsum[:, len(proto.TYPE_NAMES) + index]
            coherent[polarization] = db(float(np.mean(np.abs(inside) ** 2))) - db(float(np.mean(np.abs(everything) ** 2)))
        r = rectangles[name]
        entry["candidates"][name] = {"rectangle": r, "area_m2": (r[1] - r[0]) * (r[3] - r[2]),
                                     "outside_share": outside / total if total > 0 else 0.0,
                                     "coherent_change_db": coherent, "covered": covered[name],
                                     **details[name]}
    return entry


def choose(entries) -> str | None:
    passing = []
    for name in CANDIDATES:
        if all(abs(v) <= COHERENT_LIMIT_DB for e in entries for v in e["candidates"][name]["coherent_change_db"].values()):
            passing.append((sum(e["candidates"][name]["area_m2"] for e in entries), name))
    return min(passing)[1] if passing else None


def markdown(entries, chosen) -> str:
    rows = []
    for e in entries:
        for name, c in e["candidates"].items():
            rows.append([f"{e['grazing_deg']:g}", f"SS{e['sea_state']}", str(e["seed"]), name,
                         f"{c['rectangle'][1] - c['rectangle'][0]:.1f} x {c['rectangle'][3] - c['rectangle'][2]:.1f}",
                         f"{c.get('psi_eff_deg', float('nan')):.2f}", f"{100 * c['outside_share']:.2f}",
                         f"{c['coherent_change_db']['hh']:+.3f} / {c['coherent_change_db']['vv']:+.3f}",
                         "yes" if c["covered"] else "no"])
    return ("# Slope-aware extent\n\n"
            f"Chosen: {chosen} (smallest with |coherent change| <= {COHERENT_LIMIT_DB} dB everywhere).\n\n"
            + markdown_table(["psi", "sea", "seed", "rectangle", "E_x x E_y (m)", "psi_eff (deg)",
                              "outside share (%)", "coherent change HH / VV (dB)", "inside reference"], rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    arguments = parser.parse_args()
    probe = proto.Probe(arguments.probe, arguments.output_dir / "work")
    entries = []
    for grazing in (30.0, 10.0):
        for sea_state in (3, 5):
            for seed in arguments.seeds:
                entries.append(run_case(probe, grazing, sea_state, seed))
                print(f"psi {grazing:g} SS{sea_state} seed {seed}: {entries[-1]['seconds']:.1f} s", flush=True)
    chosen = choose(entries)
    rule = CANDIDATES.get(chosen)
    write_outputs(arguments.output_dir, "extent_residual", markdown(entries, chosen),
                  {"entries": entries, "chosen": chosen, "coherent_limit_db": COHERENT_LIMIT_DB,
                   "chosen_rule": rule.__dict__ if isinstance(rule, proto.SlopeExtension) else None})
    return 0


if __name__ == "__main__":
    sys.exit(main())
