# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Budgets of the review cases with the prototype scene, and the defaults of
launch_nodes, max_paths_per_row and anchor_max_s.

Per case and seed (sea frozen at t = 0, hulls at rest, the 64 transmissions of the review
aperture, anchors the first and last transmission):
- discovery at launch nodes L = 2^20 .. 2^24; the union of the face sequences over every L is
  evaluated (HH and VV) and C(L) = energy of the kept paths found at L / energy of the union;
- path counts by type, per anchor and the union; the PO tiles at max_tile_m 1.0;
- GPU memory: the probe's peak device memory (build, discovery) plus the declared evaluation
  bytes of a 16-row block; bytes per sea triangle from a fit over spacings 0.5, 1, 2 m.
Dropout(tau) for tau = c T_min, c in 1/40 .. 1/5: discovery at t0 and t0 + tau (the sea evolved,
the hull moved by its speed), both sets evaluated at t0 + tau; 8 start times 3.7 s apart.
Anchors per second: the anchor triggers simulated over the review aperture with the ships.py poses.

    python budgets.py --output-dir DIR --probe PROBE --spacing-m 0.5
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import extent
import numpy as np
import prototype as proto
import ships
from ss0_common import (
    GRAVITY_MPS2,
    aperture_time_s,
    markdown_table,
    radar_positions_m,
    write_outputs,
)

LAUNCH_NODES = tuple(2 ** p for p in range(20, 25))
COMPLETENESS_LIMIT = 0.99
DROPOUT_FRACTIONS = (1.0 / 40.0, 1.0 / 20.0, 1.0 / 10.0, 1.0 / 5.0)
DROPOUT_LIMIT = 0.01
START_TIMES_S = tuple(3.7 * i for i in range(8))
TRANSMISSIONS = 64
SEEDS = (1, 2, 3, 4)
MAX_TILE_M = 1.0
COVERAGE_RAD = math.radians(0.75)
ANCHOR_SIMULATION_STEP_S = 1e-3
KEPT_TYPES = tuple(i for i, name in enumerate(proto.TYPE_NAMES) if name != "sea_only")
SHIP_SEA_TYPES = tuple(i for i, name in enumerate(proto.TYPE_NAMES) if "sea" in name and name != "sea_only")


def case_hulls(case):
    hulls, points = [], []
    for index, entry in enumerate(case.ships):
        ship = ships.particulars(entry.vessel_class)
        offset = (entry.center_xy_m[0], entry.center_xy_m[1], 0.0)
        hulls.append(proto.Hull(ship.obj, index, offset))
        points.append(ship.hull + np.array(offset))
    return hulls, points


def case_scene(case, seed, spacing, shift_x=0.0, time_s=0.0, realization=None, rectangle=None):
    """The prototype scene: hulls at rest shifted by shift_x along x, the sea at time_s."""
    hulls, points = case_hulls(case)
    hulls = [proto.Hull(h.obj, h.ship, (h.offset_m[0] + shift_x, h.offset_m[1], h.offset_m[2])) for h in hulls]
    points = [p + np.array([shift_x, 0.0, 0.0]) for p in points]
    rows = radar_positions_m(case.grazing_deg, TRANSMISSIONS)
    sea = case.sea()
    if rectangle is None:
        rectangle = proto.static_rectangle(points, rows, spacing, proto.resolved_sigma_m(sea, spacing))
    if realization is None:
        realization = proto.SeaRealization(sea, seed, max(rectangle[1] - rectangle[0], rectangle[3] - rectangle[2]) + 1.0)
    xs, ys = proto.lattice(rectangle, spacing)
    z = realization.sample(realization.field(spacing, time_s), xs, ys)
    return proto.ProbeScene(hulls, rectangle, spacing, z), rows, realization


def completeness_run(probe, case, seed, spacing) -> dict:
    scene, rows, _ = case_scene(case, seed, spacing)
    steps = []
    for nodes in LAUNCH_NODES:
        steps += [f"launch_nodes {nodes}", f"discover d{nodes}", f"discover_each p{nodes}"]
    steps += [f"use d{LAUNCH_NODES[0]}.candidates.i32"] + [f"union d{n}.candidates.i32" for n in LAUNCH_NODES[1:]]
    steps += ["evaluate u"]
    start = time.time()
    result = probe.run(scene, steps, anchors=rows[[0, -1]], rows=rows)
    seconds = time.time() - start
    log = result["log"]
    build = next(e for e in log if e["step"] == "build")
    discoveries = [e for e in log if e["step"] == "discover"]
    per_anchor = [e for e in log if e["step"] == "discover_each"]
    evaluation = next(e for e in log if e["step"] == "evaluate")
    union = result["outputs"]["u"]
    union_keys = proto.sequence_keys(union["candidates"])
    kept = np.isin(union["types"], KEPT_TYPES)
    entry = {"case": case.name, "seed": seed, "spacing_m": spacing, "sea_triangles": build["sea_triangles"],
             "hull_triangles": build["hull_triangles"], "gas_estimate_bytes": build["gas_estimate_bytes"],
             "build_peak_bytes": build["peak_bytes"], "seconds": seconds,
             "union_candidates": int(len(union_keys)), "union_types": evaluation["types"],
             "evaluation_bytes_16_rows": evaluation["evaluation_bytes_declared_16_rows"], "launch": {}}
    for nodes, discovery, anchors in zip(LAUNCH_NODES, discoveries, per_anchor):
        if "refused" in discovery:
            entry["launch"][nodes] = {"refused": discovery["refused"], "kept": None,
                                      "completeness": {"hh": math.nan, "vv": math.nan}}
            continue
        found = np.isin(union_keys, proto.sequence_keys(result["outputs"][f"d{nodes}"]["candidates"]))
        completeness = {}
        for polarization in ("hh", "vv"):
            energy = union[polarization]["energy"]
            total = float(np.sum(energy[kept]))
            completeness[polarization] = float(np.sum(energy[kept & found])) / total if total > 0 else 1.0
        entry["launch"][nodes] = {"candidates": discovery["candidates"], "types": discovery["types"],
                                  "kept": int(sum(v for k, v in discovery["types"].items() if k != "sea_only")),
                                  "per_anchor": anchors["per_anchor"], "completeness": completeness,
                                  "discover_seconds": discovery["seconds"], "discover_peak_bytes": discovery["peak_bytes"],
                                  "discovery_bytes_declared": discovery["discovery_bytes_declared"]}
    return entry


def memory_fit(probe, case, seed, nodes) -> dict:
    """The probe process's peak device bytes (polled; the largest of build, discovery and a
    16-row evaluation, the review block), against the sea triangle count at spacings 0.5, 1, 2 m;
    least-squares slope. The build peak alone (GAS and mesh) is fitted too, for comparison."""
    points = []
    for spacing in (0.5, 1.0, 2.0):
        scene, rows, _ = case_scene(case, seed, spacing)
        block = rows[np.linspace(0, len(rows) - 1, 16).round().astype(int)]
        result = probe.run(scene, [f"launch_nodes {nodes}", "discover d", "use d.candidates.i32", "evaluate e"],
                           anchors=rows[[0, -1]], rows=block, polarizations=("hh",))
        log = {e["step"]: e for e in result["log"]}
        peaks = {phase: log[phase]["peak_bytes"] for phase in ("build", "discover", "evaluate")}
        points.append({"spacing_m": spacing, "sea_triangles": log["build"]["sea_triangles"],
                       "bytes": max(peaks.values()), "peaks": peaks,
                       "gas_estimate_bytes": log["build"]["gas_estimate_bytes"],
                       "evaluation_bytes_declared_16_rows": log["evaluate"]["evaluation_bytes_declared_16_rows"],
                       "candidates": log["discover"]["candidates"]})
    x = np.array([p["sea_triangles"] for p in points], dtype=float)
    slope, intercept = np.polyfit(x, np.array([p["bytes"] for p in points], dtype=float), 1)
    build_slope, _ = np.polyfit(x, np.array([p["peaks"]["build"] for p in points], dtype=float), 1)
    gas_slope, _ = np.polyfit(x, np.array([p["gas_estimate_bytes"] for p in points], dtype=float), 1)
    return {"case": case.name, "seed": seed, "launch_nodes": nodes, "points": points,
            "bytes_per_sea_triangle": float(slope), "intercept_bytes": float(intercept),
            "build_bytes_per_sea_triangle": float(build_slope),
            "gas_estimate_bytes_per_sea_triangle": float(gas_slope)}


RECOVERY_RINGS = (0, 1, 2, 4)


def sea_cells(sequences, hull_triangles, nx):
    """Per order-2 hull-sea sequence: the hull face, which position it holds (0 or 1), and the
    sea face's label-grid cell (i, j); -1 rows for any other sequence."""
    faces = sequences[:, :2].astype(np.int64)
    order2 = (sequences[:, 2] < 0) & (faces[:, 1] >= 0)
    sea0, sea1 = faces[:, 0] >= hull_triangles, faces[:, 1] >= hull_triangles
    usable = order2 & (sea0 != sea1)
    hull_position = np.where(sea0, 1, 0)
    hull_face = np.where(sea0, faces[:, 1], faces[:, 0])
    cell = (np.where(sea0, faces[:, 0], faces[:, 1]) - hull_triangles) // 2
    return usable, hull_face * 2 + hull_position, cell % nx, cell // nx


def classify_lost(first, union, energy, lost, hull_triangles, nx):
    """Energy of the lost hull-sea sequences (in the union, absent from the first set) whose
    hull face (same position) has a first-set sequence with a sea cell within Chebyshev ring r,
    per r in RECOVERY_RINGS, and the energy of those whose hull face has none ("moved")."""
    usable0, key0, i0, j0 = sea_cells(first, hull_triangles, nx)
    order = np.argsort(key0[usable0], kind="stable")
    keys, ci, cj = key0[usable0][order], i0[usable0][order], j0[usable0][order]
    usable1, key1, i1, j1 = sea_cells(union, hull_triangles, nx)
    recovered = {r: 0.0 for r in RECOVERY_RINGS}
    moved = other = 0.0
    for index in np.flatnonzero(lost):
        if not usable1[index]:
            other += energy[index]
            continue
        low, high = np.searchsorted(keys, key1[index], "left"), np.searchsorted(keys, key1[index], "right")
        if low == high:
            moved += energy[index]
            continue
        distance = int(np.min(np.maximum(np.abs(ci[low:high] - i1[index]), np.abs(cj[low:high] - j1[index]))))
        for r in RECOVERY_RINGS:
            if distance <= r:
                recovered[r] += energy[index]
    return recovered, moved, other


def dropout_run(probe, case, seed, spacing, nodes, t_min, hull_still=False) -> dict:
    """Dropout(tau) averaged over the start times, per polarization, with the lost energy
    classified by the label-grid ring that a neighbor search would need. hull_still
    holds the hull at its t0 position (the control)."""
    speed = 0.0 if hull_still else case.ships[0].velocity_mps[0]
    taus = [c * t_min for c in DROPOUT_FRACTIONS]
    per_start = []
    realization = None
    for t0 in START_TIMES_S:
        shift = case.ships[0].velocity_mps[0] * t0
        scene0, rows, realization = case_scene(case, seed, spacing, shift, t0, realization)
        rectangle = scene0.rectangle
        nx, _ = scene0.counts()
        steps = [f"launch_nodes {nodes}", "discover a"]
        grids = {}
        for index, tau in enumerate(taus):
            scene1, _, _ = case_scene(case, seed, spacing, shift + speed * tau, t0 + tau, realization, rectangle)
            grids[index] = scene1
        result = probe_sequence(probe, scene0, grids, rows[[0, -1]], steps)
        hull_triangles = next(e for e in result["log"] if e["step"] == "build")["hull_triangles"]
        first = result["outputs"]["a"]["candidates"]
        start_entry = {}
        for index, tau in enumerate(taus):
            evaluated = result["outputs"][f"e{index}"]
            in_first = np.isin(proto.sequence_keys(evaluated["candidates"]), proto.sequence_keys(first))
            hull_sea = np.isin(evaluated["types"], SHIP_SEA_TYPES)
            values = {}
            for polarization in ("hh", "vv"):
                energy = evaluated[polarization]["energy"]
                total = float(np.sum(energy[hull_sea]))
                lost = hull_sea & ~in_first
                recovered, moved, other = classify_lost(first, evaluated["candidates"], energy, lost,
                                                        hull_triangles, nx)
                scale = 1.0 / total if total > 0 else 0.0
                values[polarization] = {"dropout": float(np.sum(energy[lost])) * scale,
                                        "recovered": {r: v * scale for r, v in recovered.items()},
                                        "moved_hull_face": moved * scale, "other": other * scale}
            start_entry[index] = values
        per_start.append(start_entry)
    result = {"case": case.name, "seed": seed, "t_min_s": t_min, "tau_s": taus, "hull_still": hull_still,
              "dropout": {}, "classification": {}}
    for index, fraction in enumerate(DROPOUT_FRACTIONS):
        result["dropout"][fraction] = {p: float(np.mean([s[index][p]["dropout"] for s in per_start]))
                                       for p in ("hh", "vv")}
        result["classification"][fraction] = {
            p: {"recovered": {r: float(np.mean([s[index][p]["recovered"][r] for s in per_start]))
                              for r in RECOVERY_RINGS},
                "moved_hull_face": float(np.mean([s[index][p]["moved_hull_face"] for s in per_start])),
                "other": float(np.mean([s[index][p]["other"] for s in per_start]))}
            for p in ("hh", "vv")}
    return result


def probe_sequence(probe, scene0, scenes1, rows, steps0):
    """One probe process: discover at scene0, then for each scene1 rebuild, discover, add the
    first set and evaluate at the scene1 geometry."""
    steps = list(steps0)
    files = {}
    for index, scene1 in scenes1.items():
        grid_name = f"sea{index}.grid"
        nx, ny = scene1.counts()
        header = np.array([nx, ny], dtype=np.int64).tobytes() + np.array(
            [scene1.rectangle[0], scene1.rectangle[2], scene1.spacing_m], dtype=np.float64).tobytes()
        files[grid_name] = np.frombuffer(header + np.ascontiguousarray(scene1.z, dtype=np.float64).tobytes(),
                                         dtype=np.uint8)
        steps.append("reset")
        for hull in scene1.hulls:
            steps.append(hull.directive())
        steps += [f"sea {{work}}/{grid_name}", "build", f"discover b{index}", "union a.candidates.i32",
                  f"evaluate e{index}"]
    return probe.run(scene0, steps, anchors=rows, rows=rows, files=files)


def anchor_rate(case, case_index, spacing, anchor_max_s) -> dict:
    """Anchor triggers over the aperture: the radar direction in any ship frame (attitude from
    the steady wave-follower) more than coverage_rad from the anchor's, or anchor_max_s
    elapsed. The patch at an anchor covers the interval up to anchor_max_s, so re-centering
    never fires first."""
    duration = aperture_time_s(case.grazing_deg)
    times = np.arange(0.0, duration, ANCHOR_SIMULATION_STEP_S)
    radar = extent.radar_track(case, times)
    directions = []
    for index in range(len(case.ships)):
        ship, positions, q, _ = extent.ship_poses(case, index, times, case_index)
        rotation = ships.rotation_matrices(q[1], q[2])
        center = np.concatenate([positions, np.zeros((len(times), 1))], axis=1) + ship.pivot_m
        look = radar - center
        look /= np.linalg.norm(look, axis=1)[:, None]
        directions.append(np.einsum("tji,tj->ti", rotation, look))  # R^T look: the ship frame
    anchors, last = [0.0], 0
    for step in range(1, len(times)):
        moved = max(math.acos(min(1.0, float(np.dot(d[step], d[last])))) for d in directions)
        if moved > COVERAGE_RAD or times[step] - times[last] >= anchor_max_s:
            anchors.append(times[step])
            last = step
    return {"case": case.name, "aperture_s": duration, "anchors": len(anchors),
            "anchors_per_second": len(anchors) / duration}


def three_bounce_counts(probe, case, seed, spacing, nodes) -> dict:
    """Report only: the path types with max_bounces 3 (the prototype's value is 2, so
    ship-sea-ship paths need this run to be counted)."""
    scene, rows, _ = case_scene(case, seed, spacing)
    scene.discovery = dict(scene.discovery, max_bounces=3)
    result = probe.run(scene, [f"launch_nodes {nodes}", "discover d"], anchors=rows[[0, -1]])
    discovery = next(e for e in result["log"] if e["step"] == "discover")
    return {"case": case.name, "seed": seed, "launch_nodes": nodes,
            **{k: discovery.get(k) for k in ("candidates", "types", "refused", "seconds", "peak_bytes")}}


def tile_counts(probe) -> dict:
    counts = {}
    for vessel_class in ("feeder",):
        ship = ships.particulars(vessel_class)
        scene = proto.ProbeScene([proto.Hull(ship.obj, 0)], (0.0, 1.0, 0.0, 1.0), 1.0, None)
        result = probe.run(scene, [f"tiles {MAX_TILE_M}"])
        counts[vessel_class] = next(e for e in result["log"] if e["step"] == "tiles")["tiles"]
    return counts


def next_power_of_two(value: float) -> int:
    return 1 << max(0, math.ceil(math.log2(max(value, 1.0))))


def run(probe, spacing, log=print, quick=False, dropout_control=False) -> dict:
    cases = extent.ss5_cases()
    seeds = SEEDS[:1] if quick else SEEDS
    started = time.time()
    completeness = []
    for case in cases:
        for seed in seeds:
            completeness.append(completeness_run(probe, case, seed, spacing))
            log(f"completeness {case.name} seed {seed}: {completeness[-1]['seconds']:.1f} s")
    chosen = None
    for nodes in LAUNCH_NODES:
        # A refused discovery (NaN) never meets the rule.
        if all(min(e["launch"][nodes]["completeness"].values()) >= COMPLETENESS_LIMIT for e in completeness):
            chosen = nodes
            break
    nodes = chosen if chosen is not None else LAUNCH_NODES[-1]
    p_max = max(e["launch"][nodes]["kept"] for e in completeness)
    max_paths = next_power_of_two(2 * p_max)

    t_min = 2.0 * math.pi / math.sqrt(GRAVITY_MPS2 * math.pi / spacing)
    dropouts = []
    for case in cases:
        if len(case.ships) != 1:   # the single-feeder cases
            continue
        for seed in seeds:
            dropouts.append(dropout_run(probe, case, seed, spacing, nodes, t_min))
            log(f"dropout {case.name} seed {seed}: {dropouts[-1]['dropout']}")
    controls = []
    if dropout_control:
        for case in cases:
            if len(case.ships) == 1 and case.ships[0].velocity_mps[0] != 0.0:
                controls.append(dropout_run(probe, case, 1, spacing, nodes, t_min, hull_still=True))
                log(f"dropout control {case.name}: {controls[-1]['dropout']}")
    passing = [c for c in DROPOUT_FRACTIONS
               if all(max(d["dropout"][c].values()) <= DROPOUT_LIMIT for d in dropouts)]
    fraction = max(passing) if passing else DROPOUT_FRACTIONS[0]
    anchor_max_s = fraction * t_min

    feeder_case = next(c for c in cases if c.name == "feeder-ss3-10deg-upwind")
    memory = memory_fit(probe, feeder_case, 1, nodes)
    triple = [three_bounce_counts(probe, next(c for c in cases if c.name == name), 1, spacing, nodes)
              for name in ("feeder-ss3-30deg-upwind", "feeder-ss3-10deg-upwind")]
    tiles = tile_counts(probe)
    rates = [anchor_rate(case, index, spacing, anchor_max_s) for index, case in enumerate(cases)]
    carriers = {case.name: sum(tiles[s.vessel_class] for s in case.ships) + max_paths for case in cases}
    return {"spacing_m": spacing, "seeds": list(seeds), "completeness": completeness,
            "launch_nodes_default": nodes, "launch_nodes_rule_met": chosen is not None,
            "p_max": p_max, "max_paths_per_row_default": max_paths,
            "t_min_s": t_min, "dropout": dropouts, "dropout_control": controls, "anchor_fraction": fraction,
            "anchor_fraction_rule_met": bool(passing), "anchor_max_s_default": anchor_max_s,
            "memory": memory, "three_bounces": triple, "tiles": tiles, "carriers_per_row": carriers, "anchor_rates": rates,
            "wall_seconds": time.time() - started}


def markdown(result) -> str:
    parts = ["# Budgets\n",
             f"spacing {result['spacing_m']:g} m; launch_nodes = {result['launch_nodes_default']} "
             f"(rule met: {result['launch_nodes_rule_met']}); P_max = {result['p_max']}, "
             f"max_paths_per_row = {result['max_paths_per_row_default']}; T_min = {result['t_min_s']:.4f} s, "
             f"anchor_max_s = {result['anchor_fraction']:g} T_min = {result['anchor_max_s_default']:.4f} s "
             f"(rule met: {result['anchor_fraction_rule_met']}); bytes per sea triangle "
             f"{result['memory']['bytes_per_sea_triangle']:.1f}.\n"]
    rows = []
    for e in result["completeness"]:
        for nodes, launch in e["launch"].items():
            if "refused" in launch:
                rows.append([e["case"], str(e["seed"]), f"2^{int(math.log2(nodes))}", "refused"] + [""] * 8)
                continue
            types = launch["types"]
            rows.append([e["case"], str(e["seed"]), f"2^{int(math.log2(nodes))}", f"{launch['candidates']:,}",
                         f"{types['ship_only']:,}", f"{types['ship_ship']:,}", f"{types['ship_sea']:,}",
                         f"{types['sea_only']:,}",
                         " / ".join(f"{a['candidates']:,}" if 'candidates' in a else 'refused' for a in launch["per_anchor"]),
                         f"{launch['completeness']['hh']:.4f} / {launch['completeness']['vv']:.4f}",
                         f"{launch['discover_seconds']:.2f}", f"{launch['discover_peak_bytes'] / 2**30:.2f}"])
    parts.append(markdown_table(["case", "seed", "L", "union", "ship only", "ship-ship", "ship-sea", "sea only",
                                 "per anchor", "C(L) HH / VV", "discover (s)", "discover peak (GiB)"], rows))
    parts.append("\n## Dropout\n")
    rows = [[d["case"], str(d["seed"])] + [f"{max(d['dropout'][c].values()):.4f}" for c in DROPOUT_FRACTIONS]
            for d in result["dropout"]]
    parts.append(markdown_table(["case", "seed"] + [f"c = 1/{round(1 / c)}" for c in DROPOUT_FRACTIONS], rows))
    parts.append("\n## Lost energy by recovery ring (share of the hull-sea energy at t0 + tau, larger polarization)\n")
    rows = []
    for d in result["dropout"]:
        for c in DROPOUT_FRACTIONS:
            worst = max(("hh", "vv"), key=lambda p: d["dropout"][c][p])
            k = d["classification"][c][worst]
            rows.append([d["case"], str(d["seed"]), f"1/{round(1 / c)}", f"{100 * d['dropout'][c][worst]:.2f}"]
                        + [f"{100 * k['recovered'][r]:.2f}" for r in RECOVERY_RINGS]
                        + [f"{100 * k['moved_hull_face']:.2f}", f"{100 * k['other']:.2f}"])
    parts.append(markdown_table(["case", "seed", "c", "dropout (%)"] + [f"ring {r} (%)" for r in RECOVERY_RINGS]
                                + ["hull face moved (%)", "other (%)"], rows))
    if result["dropout_control"]:
        parts.append("\n## Dropout with the hull held still (seed 1)\n")
        rows = [[d["case"]] + [f"{max(d['dropout'][c].values()):.4f}" for c in DROPOUT_FRACTIONS]
                for d in result["dropout_control"]]
        parts.append(markdown_table(["case"] + [f"c = 1/{round(1 / c)}" for c in DROPOUT_FRACTIONS], rows))
    parts.append("\n## Anchors per second, carriers per row\n")
    rows = [[r["case"], f"{r['anchors_per_second']:.2f}", f"{result['carriers_per_row'][r['case']]:,}"]
            for r in result["anchor_rates"]]
    parts.append(markdown_table(["case", "anchors / s", "carriers per row"], rows))
    parts.append(f"\nTiles at max_tile_m {MAX_TILE_M}: {result['tiles']}. Memory points: {result['memory']['points']}")
    parts.append(f"\nmax_bounces 3 (report only): {result['three_bounces']}")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--spacing-m", type=float, required=True)
    parser.add_argument("--quick", action="store_true", help="seed 1 only (development)")
    parser.add_argument("--dropout-control", action="store_true",
                        help="also the dropout with the hull held still (seed 1, feeder under way)")
    arguments = parser.parse_args()
    probe = proto.Probe(arguments.probe, arguments.output_dir / "work")
    result = run(probe, arguments.spacing_m, quick=arguments.quick, dropout_control=arguments.dropout_control)
    text = markdown(result)
    for entry in result["completeness"]:
        entry["launch"] = {str(k): v for k, v in entry["launch"].items()}
    for entry in result["dropout"] + result["dropout_control"]:
        entry["dropout"] = {str(k): v for k, v in entry["dropout"].items()}
        entry["classification"] = {str(k): v for k, v in entry["classification"].items()}
    write_outputs(arguments.output_dir, "budgets", text, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
