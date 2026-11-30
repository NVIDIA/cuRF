# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Budgets under the adopted configuration.

- Sea spacing 0.5 m; the slope-aware extent (extent_residual.py's choice) over the whole run:
  one earth-fixed patch covering the hulls' track over the aperture.
- max_bounces 3 (the scene_sbr default) and 2, the prototype's discovery companions
  (refinement_levels 2, one facet seed ray, receiver launches) unless stated.
- The candidate union over the real anchor schedule: one anchor every T_min/40 over the
  review aperture, each with its own radar position, the hulls posed (track, heave, roll and
  pitch from ships.steady_response) and the sea evolved to that time.
- Launch-node completeness by the launch-node rule at the first anchor's scene, for
  refinement_levels 2 and 0: discovery at the first and last transmission of the aperture
  for L = 2^20 .. 2^24, the union over every L and both refinements evaluated at 16
  transmissions, C(L) = kept energy found / kept energy of the union.
- Whole-aperture capacity estimate: the next power of two >= 2 P_max, where P_max is
  the largest run union of kept sequences (excluding sea-only) at the chosen L.

    python adopted.py --output-dir DIR --probe PROBE --extent DIR/extent_residual.json [--seeds 1]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import extent
import numpy as np
import prototype as proto
import ships
from budgets import KEPT_TYPES, LAUNCH_NODES, next_power_of_two
from ss0_common import GRAVITY_MPS2, aperture_time_s, markdown_table, write_outputs

SPACING_M = 0.5
ANCHOR_FRACTION = 1.0 / 40.0
COMPLETENESS_LIMIT = 0.99
COMPLETENESS_ROWS = 16
CASE_NAMES = ("feeder-ss3-10deg-upwind", "feeder-ss5-10deg-upwind", "alongside-ss3-30deg-upwind")
BATCH_ANCHORS = 16
TYPE_KEYS = proto.TYPE_NAMES


def slope_rule(extent_json: Path) -> proto.SlopeExtension:
    rule = json.loads(extent_json.read_text())["chosen_rule"]
    if rule is None:
        raise ValueError("extent_residual chose no slope-aware rule")
    return proto.SlopeExtension(**rule)


def schedule(case, case_index):
    """Anchor times, radar positions and posed hulls (proto.Hull per ship per anchor)."""
    duration = aperture_time_s(case.grazing_deg)
    t_min = 2.0 * math.pi / math.sqrt(GRAVITY_MPS2 * math.pi / SPACING_M)
    times = np.arange(0.0, duration + 1e-12, ANCHOR_FRACTION * t_min)
    radar = extent.radar_track(case, times)
    hulls, points = [], []
    for index in range(len(case.ships)):
        ship, positions, q, _ = extent.ship_poses(case, index, times, case_index)
        hulls.append([proto.Hull(ship.obj, index, (float(positions[a, 0]), float(positions[a, 1]), float(q[0, a])),
                                 float(q[1, a]), float(q[2, a]), tuple(float(v) for v in ship.pivot_m))
                      for a in range(len(times))])
        points.append(ships.posed_points(ship, q, positions))
    return times, radar, hulls, points


def run_patch(case, radar, points, rule):
    """One earth-fixed slope-aware patch over the run: the union of the per-ship boxes of the
    hull at every anchor (the posed convex hull points)."""
    sea = case.sea()
    sigma = proto.resolved_sigma_m(sea, SPACING_M)
    boxes, details = [], []
    for ship_points in points:
        cloud = ship_points.reshape(-1, 3)
        info = []
        boxes.append(proto.static_rectangle([cloud], radar, SPACING_M, sigma, slope=rule, sea=sea, details=info))
        details.append(info[0])
    merged = extent.merge_boxes(boxes)
    box = (min(b[0] for b in merged), max(b[1] for b in merged), min(b[2] for b in merged), max(b[3] for b in merged))
    return box, details


def grid_bytes(rectangle, z) -> np.ndarray:
    nx, ny = round((rectangle[1] - rectangle[0]) / SPACING_M), round((rectangle[3] - rectangle[2]) / SPACING_M)
    header = np.array([nx, ny], dtype=np.int64).tobytes() + np.array(
        [rectangle[0], rectangle[2], SPACING_M], dtype=np.float64).tobytes()
    return np.frombuffer(header + np.ascontiguousarray(z, dtype=np.float64).tobytes(), dtype=np.uint8)


def scene_at(case, realization, rectangle, hulls, anchor, time_s):
    xs, ys = proto.lattice(rectangle, SPACING_M)
    z = realization.sample(realization.field(SPACING_M, time_s), xs, ys)
    return proto.ProbeScene([h[anchor] for h in hulls], rectangle, SPACING_M, z), z


def discovery_settings(scene, max_bounces, refinement, nodes):
    scene.discovery = dict(scene.discovery, max_bounces=max_bounces, refinement_levels=refinement,
                           launch_nodes=nodes)
    return scene


def completeness(probe, case, realization, rectangle, hulls, radar, max_bounces) -> dict:
    """The launch-node rule at the first anchor's scene, refinement 2 and 0."""
    scene, _ = scene_at(case, realization, rectangle, hulls, 0, 0.0)
    discovery_settings(scene, max_bounces, 2, LAUNCH_NODES[0])
    rows = extent.radar_track(case, np.linspace(0.0, aperture_time_s(case.grazing_deg), COMPLETENESS_ROWS))
    steps, names = [], []
    for refinement in (2, 0):
        steps.append(f"refinement_levels {refinement}")
        for nodes in LAUNCH_NODES:
            names.append((refinement, nodes))
            steps += [f"launch_nodes {nodes}", f"discover d{refinement}_{nodes}"]
    present = [f"d{r}_{n}.candidates.i32" for r, n in names]
    steps += [f"use {present[0]}"] + [f"union {p}" for p in present[1:]] + ["evaluate u"]
    start = time.time()
    result = probe.run(scene, steps, anchors=rows[[0, -1]], rows=rows)
    log = [e for e in result["log"] if e["step"] == "discover"]
    union = result["outputs"]["u"]
    keys = proto.sequence_keys(union["candidates"])
    kept = np.isin(union["types"], KEPT_TYPES)
    entry = {"max_bounces": max_bounces, "union": int(len(keys)), "seconds": time.time() - start, "launch": {}}
    for (refinement, nodes), discovery in zip(names, log):
        label = f"r{refinement}_{nodes}"
        if "refused" in discovery:
            entry["launch"][label] = {"refused": discovery["refused"]}
            continue
        found = np.isin(keys, proto.sequence_keys(result["outputs"][f"d{refinement}_{nodes}"]["candidates"]))
        values = {}
        for polarization in ("hh", "vv"):
            energy = union[polarization]["energy"]
            values[polarization] = float(np.sum(energy[kept & found]) / np.sum(energy[kept]))
        entry["launch"][label] = {"candidates": discovery["candidates"], "types": discovery["types"],
                                  "completeness": values, "seconds": discovery["seconds"],
                                  "peak_bytes": discovery["peak_bytes"]}
    return entry


def run_union(probe, case, realization, rectangle, hulls, radar, times, max_bounces, refinement, nodes,
              union_path: Path) -> dict:
    """The candidate union over every anchor of the schedule, in batches of probe processes."""
    np.zeros((0, 8), dtype=np.int32).tofile(union_path)
    per_anchor, last = [], None
    start = time.time()
    for first in range(0, len(times), BATCH_ANCHORS):
        batch = range(first, min(len(times), first + BATCH_ANCHORS))
        files, steps, base = {}, [], None
        for position, anchor in enumerate(batch):
            scene, z = scene_at(case, realization, rectangle, hulls, anchor, float(times[anchor]))
            files[f"a{anchor}.f64"] = radar[anchor:anchor + 1].astype(np.float64)
            if position == 0:
                base = discovery_settings(scene, max_bounces, refinement, nodes)
            else:
                files[f"sea{anchor}.grid"] = grid_bytes(rectangle, z)
                steps.append("reset")
                steps += [h.directive() for h in scene.hulls]
                steps += [f"sea {{work}}/sea{anchor}.grid", "build"]
            # The union keeps the kept types only: sea-only sequences never take a slot.
            steps += [f"anchors {{work}}/a{anchor}.f64", "discover d", f"union {union_path}",
                      f"save_kept {union_path}"]
        result = probe.run(base, steps, anchors=radar[batch[0]:batch[0] + 1], polarizations=("hh",), files=files)
        discoveries = [e for e in result["log"] if e["step"] == "discover"]
        per_anchor += [{"candidates": d["candidates"], "types": d["types"], "seconds": d["seconds"],
                        "peak_bytes": d["peak_bytes"]} for d in discoveries]
        last = [e for e in result["log"] if e["step"] == "save"][-1]
    kept = last["candidates"]
    union_path.unlink()
    return {"max_bounces": max_bounces, "refinement_levels": refinement, "launch_nodes": nodes,
            "anchors": len(times), "union": last["candidates"], "union_types": last["types"], "union_kept": kept,
            "per_anchor_kept_max": max(sum(v for k, v in a["types"].items() if k != "sea_only") for a in per_anchor),
            "per_anchor_kept_mean": float(np.mean([sum(v for k, v in a["types"].items() if k != "sea_only")
                                                   for a in per_anchor])),
            "discover_seconds_mean": float(np.mean([a["seconds"] for a in per_anchor])),
            "discover_peak_bytes_max": max(a["peak_bytes"] for a in per_anchor), "seconds": time.time() - start}


def chosen_nodes(entries, refinement) -> int | None:
    for nodes in LAUNCH_NODES:
        label = f"r{refinement}_{nodes}"
        if all("completeness" in e["launch"][label] and min(e["launch"][label]["completeness"].values())
               >= COMPLETENESS_LIMIT for e in entries):
            return nodes
    return None


def capacity_summary(results, decisions) -> dict:
    """Summarize the full-aperture candidate union for each bounce count."""
    summary = {}
    for max_bounces in (3, 2):
        union_kept_max = max(e["run_union"][max_bounces]["union_kept"] for e in results)
        summary[max_bounces] = {
            "launch_nodes_r2": decisions[f"mb{max_bounces}_r2"],
            "launch_nodes_r0": decisions[f"mb{max_bounces}_r0"],
            "whole_aperture_union_kept_max": union_kept_max,
            "whole_aperture_capacity_estimate": next_power_of_two(2 * union_kept_max),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--extent", type=Path, required=True, help="extent_residual.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    arguments = parser.parse_args()
    probe = proto.Probe(arguments.probe, arguments.output_dir / "work")
    rule = slope_rule(arguments.extent)
    cases = extent.ss5_cases()
    started = time.time()
    results = []
    for case_index, case in enumerate(cases):
        if case.name not in CASE_NAMES:
            continue
        times, radar, hulls, points = schedule(case, case_index)
        rectangle, details = run_patch(case, radar, points, rule)
        for seed in arguments.seeds:
            realization = proto.SeaRealization(case.sea(), seed, max(rectangle[1] - rectangle[0],
                                                                     rectangle[3] - rectangle[2]) + 1.0)
            entry = {"case": case.name, "seed": seed, "patch": rectangle, "patch_details": details,
                     "sea_triangles": 2 * round((rectangle[1] - rectangle[0]) / SPACING_M)
                     * round((rectangle[3] - rectangle[2]) / SPACING_M),
                     "completeness": {}, "run_union": {}}
            for max_bounces in (3, 2):
                entry["completeness"][max_bounces] = completeness(probe, case, realization, rectangle, hulls, radar,
                                                                  max_bounces)
                print(f"{case.name} seed {seed} mb {max_bounces}: completeness "
                      f"{entry['completeness'][max_bounces]['seconds']:.0f} s", flush=True)
            results.append(entry)
    decisions = {}
    for max_bounces in (3, 2):
        for refinement in (2, 0):
            decisions[f"mb{max_bounces}_r{refinement}"] = chosen_nodes(
                [e["completeness"][max_bounces] for e in results], refinement)
    for entry in results:
        case_index = next(i for i, c in enumerate(cases) if c.name == entry["case"])
        case = cases[case_index]
        times, radar, hulls, _ = schedule(case, case_index)
        realization = proto.SeaRealization(case.sea(), entry["seed"], max(entry["patch"][1] - entry["patch"][0],
                                                                          entry["patch"][3] - entry["patch"][2]) + 1.0)
        for max_bounces in (3, 2):
            nodes = decisions[f"mb{max_bounces}_r2"] or LAUNCH_NODES[0]
            entry["run_union"][max_bounces] = run_union(probe, case, realization, entry["patch"], hulls, radar, times,
                                                        max_bounces, 2, nodes,
                                                        (arguments.output_dir / f"union-{case_index}.i32").resolve())
            print(f"{entry['case']} seed {entry['seed']} mb {max_bounces}: run union "
                  f"{entry['run_union'][max_bounces]['union_kept']:,} kept, "
                  f"{entry['run_union'][max_bounces]['seconds']:.0f} s", flush=True)
    output = {"results": results, "summary": capacity_summary(results, decisions),
              "slope_rule": rule.__dict__, "wall_seconds": time.time() - started}
    write_outputs(arguments.output_dir, "adopted", markdown(output), output)
    return 0


def markdown(output) -> str:
    parts = ["# Budgets under the adopted configuration\n",
             f"Slope rule {output['slope_rule']}. Summary: {output['summary']}\n",
             "The capacity estimate covers the full aperture. The simulator's "
             "`max_paths_per_row` setting applies to the candidate union for the "
             "anchor window of each row. Use those windows to size a per-row setting.\n"]
    rows = []
    for e in output["results"]:
        for max_bounces, c in e["completeness"].items():
            for label, launch in c["launch"].items():
                rows.append([e["case"], str(e["seed"]), str(max_bounces), label,
                             "refused" if "refused" in launch else f"{launch['candidates']:,}",
                             "" if "refused" in launch else
                             f"{launch['completeness']['hh']:.4f} / {launch['completeness']['vv']:.4f}"])
    parts.append(markdown_table(["case", "seed", "max_bounces", "refinement_L", "candidates", "C(L) HH / VV"], rows))
    rows = []
    for e in output["results"]:
        for max_bounces, u in e["run_union"].items():
            rows.append([e["case"], str(e["seed"]), str(max_bounces), str(u["anchors"]), f"{u['union']:,}",
                         f"{u['union_kept']:,}", f"{u['per_anchor_kept_max']:,}",
                         " ".join(f"{k} {v:,}" for k, v in u["union_types"].items()),
                         f"{u['discover_seconds_mean']:.2f}", f"{u['discover_peak_bytes_max'] / 2 ** 30:.2f}"])
    parts.append("\n" + markdown_table(["case", "seed", "max_bounces", "anchors", "run union", "kept",
                                        "largest anchor (kept)", "types", "discover (s)", "peak (GiB)"], rows))
    return "\n".join(parts)


if __name__ == "__main__":
    sys.exit(main())
