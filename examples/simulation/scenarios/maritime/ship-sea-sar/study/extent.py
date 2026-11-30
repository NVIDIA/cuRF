# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The extent rule of the sea patch, the patch table of the review cases, the
max_extent_m default, and the sea-update interpolation bound.

Per anchor interval and
ship: psi_min over the run's transmissions, z_top over the run (posed hull), sigma_eta of the
resolved band, d_max = (z_top + 4 sigma_eta)/tan psi_min, the footprint F over the interval,
F expanded toward the radar azimuths by d_max and on every side by 2 spacing +
4 choppiness sigma_eta, snapped outward to the spacing lattice, overlapping boxes merged.

The review geometry is the study's assumption (sea-clutter-sar platform, ships broadside, the
feeder and the alongside pair of feeders at 7 m/s); the poses come from ships.steady_response.

    python extent.py --output-dir DIR [--spacing-m 1.0] [--budgets DIR/budgets.json]
    python extent.py --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import prototype as proto
import ships
from roughness import band_variance
from ss0_common import (
    ALONGSIDE_GAP_M,
    ALTITUDE_M,
    GRAVITY_MPS2,
    PLATFORM_SPEED_MPS,
    SHIP_SPEED_MPS,
    STUDY_BANDS_HZ,
    Checks,
    aperture_time_s,
    fmt,
    ground_range_m,
    integration_angle_rad,
    markdown_table,
    sea_preset,
    sea_spectrum,
    slant_range_m,
    swell,
    wavenumber_rad_m,
    write_outputs,
)

SPACINGS_M = (0.5, 1.0, 2.0)
SS5_CHOPPINESS = 1.0           # sea-clutter-sar common.yaml sea.choppiness
ANCHOR_FRACTION = 0.1          # anchor_max_s = T_min / 10 (a tentative value) for the intervals
COMPONENT_SEED_BASE = 20261106 + 100
UPWIND_DEG, CROSSWIND_DEG = 90.0, 180.0  # waves toward the radar (+y); head seas (toward -x)
POSE_STEP_S = 0.01
PATCH_MEMORY_LIMIT_BYTES = 8 * 2 ** 30


@dataclass
class ShipInCase:
    vessel_class: str
    center_xy_m: tuple      # body origin at the aperture center
    velocity_mps: tuple


@dataclass
class Ss5Case:
    name: str
    ships: list
    sea_state: int | None   # None: the swell
    direction_deg: float
    grazing_deg: float

    def sea(self):
        return swell(self.direction_deg) if self.sea_state is None else sea_preset(self.sea_state, self.direction_deg)


def ss5_cases() -> list[Ss5Case]:
    cases = []
    for state in (3, 5):
        for grazing in (30.0, 10.0):
            for look, direction in (("upwind", UPWIND_DEG), ("crosswind", CROSSWIND_DEG)):
                cases.append(Ss5Case(f"feeder-ss{state}-{grazing:g}deg-{look}",
                                     [ShipInCase("feeder", (0.0, 0.0), (SHIP_SPEED_MPS, 0.0))],
                                     state, direction, grazing))
    # Two feeders: one nearer the radar (+y), the other on its starboard side, ALONGSIDE_GAP_M
    # between the waterline sides.
    offset = ships.particulars("feeder").beam_m + ALONGSIDE_GAP_M
    cases.append(Ss5Case("alongside-ss3-30deg-upwind",
                         [ShipInCase("feeder", (0.0, 0.0), (SHIP_SPEED_MPS, 0.0)),
                          ShipInCase("feeder", (0.0, -offset), (SHIP_SPEED_MPS, 0.0))],
                         3, UPWIND_DEG, 30.0))
    cases.append(Ss5Case("moored-swell-30deg", [ShipInCase("feeder", (0.0, 0.0), (0.0, 0.0))],
                         None, UPWIND_DEG, 30.0))
    return cases


def resolved_sigma_m(sea, spacing_m: float) -> float:
    k_min, k_max = sea_spectrum.band_limits(sea, spacing_m)
    return math.sqrt(band_variance(sea, k_min, k_max))


def shortest_period_s(spacing_m: float) -> float:
    return 2.0 * math.pi / math.sqrt(GRAVITY_MPS2 * math.pi / spacing_m)


def radar_track(case: Ss5Case, times_s: np.ndarray) -> np.ndarray:
    """Platform positions: straight and level along +x at the case's ground range, broadside
    to the scene origin at the aperture center."""
    duration = aperture_time_s(case.grazing_deg)
    x = PLATFORM_SPEED_MPS * (times_s - 0.5 * duration)
    return np.stack([x, np.full_like(x, ground_range_m(case.grazing_deg)),
                     np.full_like(x, ALTITUDE_M)], axis=1)


def ship_poses(case: Ss5Case, ship_index: int, times_s: np.ndarray, case_index: int):
    entry = case.ships[ship_index]
    ship = ships.particulars(entry.vessel_class)
    duration = aperture_time_s(case.grazing_deg)
    velocity = np.asarray(entry.velocity_mps)
    positions = np.asarray(entry.center_xy_m)[None, :] + velocity[None, :] * (times_s - 0.5 * duration)[:, None]
    waves = ships.components(case.sea(), COMPONENT_SEED_BASE + case_index)
    start = positions[0] - velocity * times_s[0]
    q, q_dot = ships.steady_response(ship, waves, times_s, velocity, 0.0, start)
    return ship, positions, q, q_dot


def snap_out(low: float, high: float, spacing: float):
    return math.floor(low / spacing) * spacing, math.ceil(high / spacing) * spacing


def merge_boxes(boxes: list) -> list:
    """Overlapping boxes merge into their union rectangle, repeatedly."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                    boxes[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def patch_for_case(case: Ss5Case, case_index: int, spacing: float, choppiness: float = SS5_CHOPPINESS,
                   interval_s: float | None = None, slope=None) -> dict:
    """The rule's patches over every anchor interval of the run; returns the largest union and
    the per-ship quantities. slope (a prototype.SlopeExtension) selects the slope-aware d_max
    and the widening across the look."""
    duration = aperture_time_s(case.grazing_deg)
    times = np.arange(0.0, duration + 0.5 * POSE_STEP_S, POSE_STEP_S)
    interval = interval_s if interval_s is not None else ANCHOR_FRACTION * shortest_period_s(spacing)
    radar = radar_track(case, times)
    sea = case.sea()
    sigma_eta = resolved_sigma_m(sea, spacing)
    margin = 2.0 * spacing + 4.0 * choppiness * sigma_eta
    per_ship = []
    for index in range(len(case.ships)):
        ship, positions, q, _ = ship_poses(case, index, times, case_index)
        posed = ships.posed_points(ship, q, positions)                 # (T, n, 3)
        z_top = float(posed[..., 2].max())
        to_radar = radar[:, :2] - positions
        horizontal = np.linalg.norm(to_radar, axis=1)
        psi_min = float(np.min(np.arctan2(radar[:, 2], horizontal)))
        psi_eff, lateral = psi_min, 0.0
        if slope is not None:
            mean_look = np.mean(to_radar, axis=0)
            along, across = proto.look_slopes(sea, spacing, math.atan2(mean_look[1], mean_look[0]))
            psi_eff = max(psi_min - 2.0 * slope.k * along, slope.floor_fraction * psi_min)
            lateral = 2.0 * slope.k * across * math.tan(psi_eff)
        d_max = (z_top + 4.0 * sigma_eta) / math.tan(psi_eff)
        azimuth = to_radar / horizontal[:, None]
        per_ship.append({"vessel_class": ship.name, "z_top_m": z_top, "z_top_rest_m": float(ship.bounds[1, 2]),
                         "psi_min_deg": math.degrees(psi_min), "psi_eff_deg": math.degrees(psi_eff),
                         "d_max_m": d_max, "lateral_m": d_max * lateral, "posed": posed,
                         "azimuth": azimuth, "heave_max_m": float(np.abs(q[0]).max()),
                         "roll_max_deg": math.degrees(float(np.abs(q[1]).max())),
                         "pitch_max_deg": math.degrees(float(np.abs(q[2]).max()))})
    largest, intervals = None, 0
    start = 0.0
    while start < duration:
        mask = (times >= start) & (times <= min(start + interval, duration))
        boxes, footprints = [], []
        for entry in per_ship:
            points = entry["posed"][mask].reshape(-1, 3)
            footprint = [points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max()]
            u = entry["azimuth"][mask]
            reach = [entry["d_max_m"] * max(0.0, float(np.max(-u[:, 0]))) + entry["lateral_m"],   # -x
                     entry["d_max_m"] * max(0.0, float(np.max(u[:, 0]))) + entry["lateral_m"],    # +x
                     entry["d_max_m"] * max(0.0, float(np.max(-u[:, 1]))),   # -y
                     entry["d_max_m"] * max(0.0, float(np.max(u[:, 1])))]    # +y
            x0, x1 = snap_out(footprint[0] - reach[0] - margin, footprint[1] + reach[1] + margin, spacing)
            y0, y1 = snap_out(footprint[2] - reach[2] - margin, footprint[3] + reach[3] + margin, spacing)
            boxes.append([x0, x1, y0, y1])
            footprints.append(footprint)
        for box in merge_boxes(boxes):
            area = (box[1] - box[0]) * (box[3] - box[2])
            if largest is None or area > largest["area"]:
                largest = {"box": box, "area": area, "footprints": footprints, "boxes": boxes,
                           "start_s": start}
        intervals += 1
        start += interval
    box = largest["box"]
    nx, ny = round((box[1] - box[0]) / spacing), round((box[3] - box[2]) / spacing)
    for entry in per_ship:
        del entry["posed"], entry["azimuth"]
    return {"case": case.name, "spacing_m": spacing, "sigma_eta_m": sigma_eta, "margin_m": margin,
            "interval_s": interval, "intervals": intervals, "aperture_s": duration, "ships": per_ship,
            "footprints": largest["footprints"], "ship_boxes": largest["boxes"], "patch": box,
            "extent_x_m": box[1] - box[0], "extent_y_m": box[3] - box[2],
            "vertices": (nx + 1) * (ny + 1), "triangles": 2 * nx * ny}


def max_extent_default(e_need: float) -> float:
    return max(2000.0, 500.0 * math.ceil(1.25 * e_need / 500.0))


def interpolation_bound() -> list[dict]:
    """sigma_err,z^2 = int_{omega < omega_max} S (1 - cos(omega h/2))^2 d omega, h = T_min/50."""
    rows = []
    for state in (3, 5, 7):
        sea = sea_preset(state, 0.0)
        for spacing in SPACINGS_M:
            omega_max = math.sqrt(GRAVITY_MPS2 * math.pi / spacing)
            step = shortest_period_s(spacing) / 50.0
            nodes, weights = np.polynomial.legendre.leggauss(16)
            edges = np.linspace(0.0, omega_max, 4001)
            half = 0.5 * np.diff(edges)
            omega = ((0.5 * (edges[:-1] + edges[1:]))[:, None] + half[:, None] * nodes[None, :]).ravel()
            w = (half[:, None] * weights[None, :]).ravel()
            bracket = (1.0 - np.cos(omega * step / 2.0)) ** 2
            spectrum = sea_spectrum.frequency_spectrum(sea, omega)
            sigma_z = math.sqrt(float(np.sum(w * spectrum * bracket)))
            sigma_v = math.sqrt(float(np.sum(w * spectrum * bracket * omega ** 2)))
            row = {"sea_state": state, "spacing_m": spacing, "sea_update_s": step,
                   "largest_bracket": float(bracket.max()), "sigma_err_z_m": sigma_z,
                   "sigma_err_velocity_mps": sigma_v}
            for band, frequency in STUDY_BANDS_HZ.items():
                for psi in (10.0, 30.0):
                    row[f"phase_{band}_{psi:g}_rad"] = 2.0 * wavenumber_rad_m(frequency) * sigma_z * math.sin(
                        math.radians(psi))
            rows.append(row)
    return rows


def memory_estimate(build_bytes_per_triangle: float, gas_estimate_bytes_per_triangle: float | None) -> dict:
    """Device bytes per sea triangle of the moving sea patch, for its 8 GiB check (report;
    the plugin measures its real buffers). The measured build slope (device-wide used memory during the
    GAS build and the solver's mesh upload) plus the state for linear motion between two sea
    samples: per vertex two samples of position and orbital velocity in FP64 (96 B), about
    0.5 vertex per triangle (48 B). An updatable GAS keeps its output and needs an update scratch
    buffer below the build scratch, so the build estimate (optixAccelComputeMemoryUsage scratch +
    uncompacted + compacted output, plus vertices and indices) bounds it."""
    two_samples = 0.5 * 2 * (24 + 24)
    measured = build_bytes_per_triangle + two_samples
    bound = (gas_estimate_bytes_per_triangle or build_bytes_per_triangle) + two_samples
    result = {"two_sample_state_bytes": two_samples, "measured_plus_state": measured, "estimate_bound_plus_state": bound}
    for name, value in (("measured_plus_state", measured), ("estimate_bound_plus_state", bound)):
        result[f"largest_side_m_{name}"] = 500.0 * math.floor(
            math.sqrt(PATCH_MEMORY_LIMIT_BYTES / value / 2.0) * 0.5 / 500.0)
    return result


def run(spacing_m: float, bytes_per_triangle: float | None, anchor_max_s: float | None = None,
        build_bytes_per_triangle: float | None = None, slope=None, gas_bytes_per_triangle: float | None = None):
    """anchor_max_s (from the budgets) sets the interval length at the chosen spacing; other
    spacings, and the chosen one without it, use T_min / 10. slope adds the slope-aware patches
    at the chosen spacing."""
    cases = ss5_cases()
    table = [patch_for_case(case, index, spacing,
                            interval_s=anchor_max_s if spacing == spacing_m else None)
             for index, case in enumerate(cases) for spacing in SPACINGS_M]
    sloped = []
    if slope is not None:
        sloped = [patch_for_case(case, index, spacing_m, interval_s=anchor_max_s, slope=slope)
                  for index, case in enumerate(cases)]
    chosen = [entry for entry in table if entry["spacing_m"] == spacing_m]
    e_need = max(max(entry["extent_x_m"], entry["extent_y_m"]) for entry in chosen)
    default = max_extent_default(e_need)
    memory = None
    if bytes_per_triangle is not None:
        triangles = 2.0 * (default / spacing_m) ** 2
        memory = {"bytes_per_triangle": bytes_per_triangle, "rule_default_m": default,
                  "square_patch_bytes": triangles * bytes_per_triangle,
                  "fits": triangles * bytes_per_triangle <= PATCH_MEMORY_LIMIT_BYTES}
        if build_bytes_per_triangle is not None:  # report only: the GAS and mesh share alone
            memory["build_bytes_per_triangle"] = build_bytes_per_triangle
            memory["square_patch_build_bytes"] = triangles * build_bytes_per_triangle
        if not memory["fits"]:
            side = 500.0 * math.floor(math.sqrt(PATCH_MEMORY_LIMIT_BYTES / bytes_per_triangle / 2.0)
                                      * spacing_m / 500.0)
            memory["reduced_default_m"] = side
            memory["conflict"] = side < e_need
            default = side
    slope_summary = None
    if sloped:
        e_need_slope = max(max(entry["extent_x_m"], entry["extent_y_m"]) for entry in sloped)
        slope_summary = {"rule": slope.__dict__, "e_need_m": e_need_slope,
                         "max_extent_m_rule": max_extent_default(e_need_slope)}
        if build_bytes_per_triangle is not None:
            slope_summary["memory"] = memory_estimate(build_bytes_per_triangle, gas_bytes_per_triangle)
    return {"cases": table, "spacing_m": spacing_m, "e_need_m": e_need, "max_extent_m": default,
            "slope_cases": sloped, "slope_summary": slope_summary,
            "memory_check": memory, "interpolation": interpolation_bound(),
            "geometry": {"altitude_m": ALTITUDE_M, "platform_speed_mps": PLATFORM_SPEED_MPS,
                         "integration_angle_deg": math.degrees(integration_angle_rad()),
                         "slant_range_m": {f"{g:g}": slant_range_m(g) for g in (30.0, 10.0)},
                         "aperture_s": {f"{g:g}": aperture_time_s(g) for g in (30.0, 10.0)},
                         "choppiness": SS5_CHOPPINESS}}


def markdown(result) -> str:
    parts = ["# Extent of the sea patch\n",
             f"Chosen spacing {result['spacing_m']:g} m: E_need = {result['e_need_m']:.1f} m, "
             f"max_extent_m = {result['max_extent_m']:.0f} m. Memory check: {result['memory_check']}.\n"]
    rows = []
    for entry in result["cases"]:
        for ship in entry["ships"]:
            rows.append([entry["case"], fmt(entry["spacing_m"]), ship["vessel_class"], f"{ship['z_top_m']:.2f}",
                         f"{ship['psi_min_deg']:.3f}", f"{entry['sigma_eta_m']:.3f}", f"{ship['d_max_m']:.1f}",
                         f"{entry['extent_x_m']:.1f} x {entry['extent_y_m']:.1f}", f"{entry['vertices']:,}",
                         f"{entry['triangles']:,}"])
    parts.append(markdown_table(["case", "spacing (m)", "ship", "z_top (m)", "psi_min (deg)", "sigma_eta (m)",
                                 "d_max (m)", "patch E_x x E_y (m)", "vertices", "triangles"], rows))
    if result["slope_cases"]:
        parts.append(f"\n## Slope-aware patches at {result['spacing_m']:g} m: {result['slope_summary']}\n")
        rows = []
        for entry in result["slope_cases"]:
            for ship in entry["ships"]:
                rows.append([entry["case"], ship["vessel_class"], f"{ship['psi_eff_deg']:.2f}", f"{ship['d_max_m']:.1f}",
                             f"{ship['lateral_m']:.1f}", f"{entry['extent_x_m']:.1f} x {entry['extent_y_m']:.1f}",
                             f"{entry['triangles']:,}"])
        parts.append(markdown_table(["case", "ship", "psi_eff (deg)", "d_max (m)", "lateral (m)",
                                     "patch E_x x E_y (m)", "triangles"], rows))
    parts.append("\n## Sea-update interpolation bound (h = T_min / 50)\n")
    rows = [[str(r["sea_state"]), fmt(r["spacing_m"]), f"{r['sea_update_s']:.4f}", f"{r['sigma_err_z_m']:.2e}",
             f"{r['phase_X_10_rad']:.2e}", f"{r['phase_X_30_rad']:.2e}", f"{r['phase_C_10_rad']:.2e}",
             f"{r['phase_C_30_rad']:.2e}"] for r in result["interpolation"]]
    parts.append(markdown_table(["SS", "spacing (m)", "sea_update_s", "sigma_err,z (m)", "phase X 10",
                                 "phase X 30", "phase C 10", "phase C 30"], rows))
    return "\n".join(parts)


def smoke() -> int:
    checks = Checks("extent")
    checks.check("snap_out is outward and on the lattice", snap_out(-1.2, 3.1, 0.5) == (-1.5, 3.5))
    merged = merge_boxes([[0, 2, 0, 2], [1, 3, 1, 3], [10, 11, 10, 11]])
    checks.check("overlapping boxes merge, separate ones stay", sorted(map(tuple, merged)) ==
                 [(0, 3, 0, 3), (10, 11, 10, 11)])
    checks.check("max_extent default: 2000 floor and 500 m steps",
                 max_extent_default(300.0) == 2000.0 and max_extent_default(1700.0) == 2500.0)
    rows = interpolation_bound()
    checks.check("interpolation bracket <= 1 - cos(pi/50) = 1.97e-3 squared",
                 all(r["largest_bracket"] <= (1.0 - math.cos(math.pi / 50.0)) ** 2 * (1 + 1e-12) for r in rows))
    feeder = ships.particulars("feeder")   # raises when the mesh is not FEEDER's (86.03 m x 13.20 m x 5.00 m)
    checks.check("feeder keel -5.0 m and top 26.3 m",
                 abs(feeder.bounds[0, 2] + 5.0) <= 0.005 and abs(feeder.bounds[1, 2] - 26.3) <= 0.005,
                 f"L_wl {feeder.length_m:.2f} m, B_wl {feeder.beam_m:.2f} m, z {feeder.bounds[0, 2]:.3f}..{feeder.bounds[1, 2]:.3f} m")
    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--spacing-m", type=float, default=1.0)
    parser.add_argument("--budgets", type=Path, help="budgets.json with bytes_per_sea_triangle")
    parser.add_argument("--slope", type=Path, help="extent_residual.json: the chosen slope-aware rule")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        return smoke()
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    bytes_per_triangle = anchor_max_s = build_bytes = None
    if arguments.budgets is not None:
        budgets = json.loads(arguments.budgets.read_text())
        bytes_per_triangle = budgets["memory"]["bytes_per_sea_triangle"]
        build_bytes = budgets["memory"]["build_bytes_per_sea_triangle"]
        anchor_max_s = budgets["anchor_max_s_default"]
    slope = gas_bytes = None
    if arguments.slope is not None:
        residual = json.loads(arguments.slope.read_text())
        slope = proto.SlopeExtension(**residual["chosen_rule"])
    if arguments.budgets is not None:
        gas_bytes = budgets["memory"].get("gas_estimate_bytes_per_sea_triangle")
    result = run(arguments.spacing_m, bytes_per_triangle, anchor_max_s, build_bytes, slope, gas_bytes)
    write_outputs(arguments.output_dir, "extent", markdown(result), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
