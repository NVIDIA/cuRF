# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The wake SAR review: the case list, the collection geometry, the per-run configs and the
pipeline builder (shared by make_configs.py, build_run.py and make_review.py).

config/cases.yaml fixes the cases, the collection, the scenes and the environments;
config/review.yaml holds the implementation settings. Every run is one of:

- `calibration`: five unit-RCS points in one collection (sea-clutter-sar's `calibrate`);
- `twin`: the sea and its clutter (`curf.sea_clutter.ocean` on `curf.ocean_surface.sea`),
  no wake;
- `wake`: the same with `curf.wake.vessels` over the sea bound to the clutter's `sea` slot, and
  the ships' meshes on their tracks bound to the wake's `vessels` (no ship echo, no `hulls`);
- `closeup`: `curf.complex_scene.scene_sbr` over the feeder and the clutter with `hulls`, in
  one scatter stage, both `sea` slots on the wake model (or on the plain sea for `-nowake`).

Frames: the platform flies along +x at y = 0 at 250 m/s and looks +y; the SRP is (0, R sin
theta_i, 0) with R = 23,035 m. The aperture center t_ref (mid pulse) is the tracks' reference
epoch: every track position is its position at t_ref. Times in a config are seconds after the
collection epoch unless the key says otherwise.

numpy and PyYAML; make_configs.py also imports the study module film_common (S0, S1).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
ROOT = EXAMPLE.parents[4]
CASES_YAML = EXAMPLE / "config" / "cases.yaml"
REVIEW_YAML = EXAMPLE / "config" / "review.yaml"
CONFIG_DIR = EXAMPLE / "config" / "cases"
STUDY_DIR = EXAMPLE / "study"
SEA_CLUTTER = ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "sea-clutter-sar"

C0 = 299792458.0
GRAVITY = 9.80665
KELVIN_HALF_ANGLE_DEG = math.degrees(math.asin(1.0 / 3.0))  # 19.47
BATCH_ORDER = ("1-core", "2-specials", "3-variations", "4-closeup")
SEA, CLUTTER, WAKE, SBR = "sea", "ocean", "wake", "ship_sbr"

# H5 expected kelvin_vessel warnings: none. The feeder has no immersed transom (its transom sits
# above the waterline and its stern closes on a narrow sternpost) and Fn is above 0.2 at every
# speed of the review.
EXPECTED_WARNINGS = {
    ("fdr", 7.0): [],
    ("fdr", 8.0): [],
    ("fdr", 9.0): [],
}

sys.path.insert(0, str(SEA_CLUTTER / "scripts"))
sys.path.insert(0, str(SEA_CLUTTER / "study"))
import sar_case  # noqa: E402  (the sea-clutter-sar FD spotlight: scenario, expansion, scatter stage, antennas)
import sea_spectrum  # noqa: E402  (the C++ sea spectrum, numpy)

# --- inputs -------------------------------------------------------------------------------------


def load_cases() -> dict:
    return yaml.safe_load(CASES_YAML.read_text())


def load_review() -> dict:
    return yaml.safe_load(REVIEW_YAML.read_text())


def resolve_asset(relative: str) -> Path:
    """A hull asset (repository-relative OBJ), read in place."""
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f"{path}: no such hull mesh")
    return path


# --- the case list ------------------------------------------------------------------------------


def _calibration_spec(name: str) -> dict:
    """cal-<scene>-<band><inc>, cal5-fdr-<band><inc> (the t512 scene)."""
    match = re.fullmatch(r"cal(5?)-(fdr|near)-([xc])(\d+)", name)
    if match:
        scene = "t512" if match.group(1) else match.group(2)
        return {"name": name, "kind": "calibration", "scene": scene, "band": match.group(3),
                "inc": float(match.group(4))}
    raise SystemExit(f"unknown calibration {name}")


def case_list() -> list[dict]:
    """Every run in batch order (calibrations first in each batch), `like:` entries expanded."""
    cases = load_cases()
    out, by_name = [], {}
    for batch in BATCH_ORDER:
        entry = cases["batches"][batch]
        for name in entry.get("calibrations", []):
            spec = dict(_calibration_spec(name), batch=batch)
            out.append(spec)
            by_name[name] = spec
        for raw in entry["cases"]:
            raw = copy.deepcopy(raw)
            if "like" in raw:
                base = copy.deepcopy(by_name[raw.pop("like")])
                base.pop("twin_of", None)
                base.update(raw)
                raw = base
            raw["batch"] = batch
            raw.setdefault("ships", [])
            if raw.get("scene_sbr"):
                raw["kind"] = "closeup"
            elif not raw["ships"]:
                raw["kind"] = "twin"
            else:
                raw["kind"] = "wake"
            out.append(raw)
            by_name[raw["name"]] = raw
    return out


def cases_by_name() -> dict:
    return {case["name"]: case for case in case_list()}


def case_passed(expect: dict, code: int, stderr: Path) -> bool:
    """Check the runner exit code and the authored diagnostic for a refusal case."""
    if not expect.get("refused"):
        return code == 0
    message = expect.get("message_contains")
    return bool(
        code in (1, 2)
        and message
        and stderr.is_file()
        and message in stderr.read_text(errors="replace")
    )


def batch_names(batch: str) -> list[str]:
    """The runs of a batch in run order: `1`, `1-core` and `core` all work."""
    match = [batch] if batch in BATCH_ORDER else [key for key in BATCH_ORDER if batch in key.split("-", 1)]
    if len(match) != 1:
        raise SystemExit(f"unknown batch {batch!r}; one of {', '.join(BATCH_ORDER)}")
    return [case["name"] for case in case_list() if case["batch"] == match[0]]


def all_names() -> list[str]:
    """Every run of the four batches, in run order."""
    return [case["name"] for case in case_list()]


# --- scenes, environments and seas ----------------------------------------------------------------


def scene_spec(cases: dict, scene: str) -> dict:
    """Spacing and cell count of a scene."""
    entry = cases["scenes"][scene]
    return {"spacing_m": float(entry["spacing_m"]), "cells": int(entry["cells"])}


def sea_parameters(sea: dict):
    """The sea_spectrum parameters of a sea model's params (preset plus overrides)."""
    o = sea.get("overrides") or {}
    return sea_spectrum.sea_parameters(int(sea["sea_state"]), float(sea["direction_deg"]),
                                       hs_m=o.get("hs_m"), tp_s=o.get("tp_s"), gamma=o.get("gamma"),
                                       spreading_s_max=o.get("spreading_s_max"),
                                       wind_speed_mps=o.get("wind_speed_mps"))


def radial_velocity_std(sea: dict, incidence_deg: float, look_deg: float = 90.0) -> float:
    """sigma_vr: the line-of-sight orbital velocity std of the linear sea over [k_min, pi /
    spacing] (sea_spectrum.band_moments, the sigma_v integrand)."""
    params = sea_parameters(sea)
    k_low, k_high = sea_spectrum.band_limits(params, float(sea["region"]["spacing_m"]))
    look = math.radians(look_deg) - params.direction_rad
    moments = sea_spectrum.band_moments(params, [k_low, k_high], look, math.radians(incidence_deg))
    return math.sqrt(moments[0]["velocity_los"])


def wind_of(sea: dict) -> float:
    return float(sea_parameters(sea).wind_speed_mps)


# --- collection geometry ----------------------------------------------------------------------------


def collection(cases: dict, review: dict, *, region_m, spacing_m, band, incidence_deg, slant_range_m,
               speed_mps, sigma_x_m) -> dict:
    """The review's FD spotlight over a patch region (x, y extents, centered on the SRP).

    Resolution = the patch spacing (Hamming both axes, broadening 1.30); X_u = 1.5 x the region's
    azimuth extent; N = 1.30 X_u / delta rounded up to a block; frequencies over the region's
    delay support with a 40 m slant margin and a 25 % guard; image = region less m on every side,
    m = max(32 m, 8 delta, 3 sigma_x), pixel delta / 2."""
    g = cases["common"]["geometry"]
    execution = review["execution"]
    carrier = float(cases["common"]["bands"][band])
    wavelength = C0 / carrier
    theta = math.radians(incidence_deg)
    slant, speed = float(slant_range_m), float(speed_mps)
    altitude, ground = slant * math.cos(theta), slant * math.sin(theta)
    broadening = float(g["hamming_broadening"])
    delta = float(spacing_m)
    region_x, region_y = (float(v) for v in region_m)
    srp = np.array([0.0, ground, 0.0])
    bandwidth = broadening * C0 / (2.0 * delta * math.sin(theta))
    aperture = broadening * wavelength * slant / (2.0 * delta)
    xu = float(g["azimuth_extent_factor"]) * region_x
    pulse_spacing = wavelength * slant / (2.0 * xu)
    block = int(execution["pulses_per_block"])
    pulses = int(math.ceil(aperture / pulse_spacing / block)) * block
    prf = speed / pulse_spacing
    times = np.arange(pulses) / prf
    start_x = -0.5 * (pulses - 1) / prf * speed
    platform = np.stack([start_x + speed * times, np.zeros(pulses), np.full(pulses, altitude)], 1)
    margin = float(g["delay_margin_m"])
    gx, gy = np.meshgrid(np.linspace(-region_x / 2, region_x / 2, 33), np.linspace(-region_y / 2, region_y / 2, 33))
    points = np.stack([gx.ravel(), gy.ravel() + ground, np.zeros(gx.size)], 1)
    to_srp = np.linalg.norm(platform - srp, axis=1)
    stride = max(1, pulses // 512)  # the support's extremes are at the aperture ends and center
    rows = np.unique(np.concatenate([np.arange(0, pulses, stride), [pulses - 1]]))
    difference = np.linalg.norm(platform[rows, None, :] - points[None, :, :], axis=2) - to_srp[rows, None]
    support = (float(difference.min()) - margin, float(difference.max()) + margin)
    delay = [2.0 * support[0] / C0, 2.0 * support[1] / C0]
    max_step = 1.0 / (float(g["delay_guard"]) * (delay[1] - delay[0]))
    samples = int(math.ceil(bandwidth / max_step)) + 1
    samples += 1 - samples % 2
    im = review["image"]
    image_margin = max(float(im["margin_min_m"]), float(im["margin_spacings"]) * delta,
                       float(im["margin_sigma_x"]) * sigma_x_m)
    pixel = float(im["pixel_per_spacing"]) * delta
    nx = int(round((region_x - 2.0 * image_margin) / pixel))
    ny = int(round((region_y - 2.0 * image_margin) / pixel))
    mid = 0.5 * (pulses - 1) / prf
    epoch = int(execution["epoch_gps_ns"])
    half_y = 0.5 * region_y
    incidences = np.degrees(np.arctan2(ground + np.array([-half_y, half_y]), altitude))
    return {
        "band": band, "carrier_hz": carrier, "wavelength_m": wavelength,
        "incidence_deg": float(incidence_deg), "incidence_span_deg": incidences.tolist(),
        "altitude_m": altitude, "ground_range_m": ground, "slant_range_m": slant, "speed_mps": speed,
        "r_over_v_s": slant / speed, "srp_m": srp.tolist(), "resolution_m": delta,
        "bandwidth_hz": bandwidth, "aperture_m": aperture, "unambiguous_azimuth_m": xu,
        "pulse_spacing_m": pulse_spacing, "pulses": pulses, "prf_hz": prf, "duration_s": pulses / prf,
        "mid_time_s": mid, "epoch_gps_ns": epoch, "t_ref_gps_ns": epoch + int(round(mid * 1e9)),
        "platform_start_m": platform[0].tolist(), "delay_support_s": delay, "samples": samples,
        "frequency_step_hz": bandwidth / (samples - 1), "region_m": [region_x, region_y],
        "patch_spacing_m": delta, "cells": [int(round(region_x / delta)), int(round(region_y / delta))],
        "sigma_x_m": sigma_x_m, "image_margin_m": image_margin,
        "image_m": [nx * pixel, ny * pixel], "pixel_m": pixel, "nx": nx, "ny": ny,
        "pulses_per_block": block,
    }


# --- ships and tracks ----------------------------------------------------------------------------------


def quaternion_yaw(yaw_rad: float) -> list[float]:
    return [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]


def sampled_stop(speed, start_s, decel, end_s, step, origin_stop_xy, heading_rad):
    """Knots (t after t_ref) of the just-stopped track: speed along the heading from start_s,
    linear deceleration to 0 over decel = [t0, t1] (knots every `step` s), stopped at
    origin_stop_xy from t1 on. Cubic Hermite with the exact velocities reproduces it."""
    t0, t1 = decel
    rate = speed / (t1 - t0)
    unit = np.array([math.cos(heading_rad), math.sin(heading_rad)])
    stop = np.asarray(origin_stop_xy, float)

    def back(t):  # distance short of the stop point, and speed
        if t >= t1:
            return 0.0, 0.0
        if t >= t0:
            return 0.5 * rate * (t1 - t) ** 2, rate * (t1 - t)
        return 0.5 * rate * (t1 - t0) ** 2 + speed * (t0 - t), speed

    times = [start_s] + list(np.arange(t0, t1 + 0.5 * step, step)) + [end_s]
    knots = []
    for t in times:
        d, v = back(float(t))
        knots.append((float(t), stop - d * unit, v * unit))
    return knots


def sampled_model(knots, t_ref_ns, entity, heading_rad=None) -> dict:
    """curf.simulation.platform.sampled from knots (t after t_ref, xy, vxy[, yaw]); its epoch is the first
    knot, so every times_s is >= 0."""
    first = knots[0][0]
    epoch = int(t_ref_ns + round(first * 1e9))
    times, positions, velocities, attitudes = [], [], [], []
    for knot in knots:
        t, xy, v = knot[0], knot[1], knot[2]
        yaw = knot[3] if len(knot) > 3 else heading_rad
        times.append(float(t - first))
        positions.append([round(float(xy[0]), 9), round(float(xy[1]), 9), 0.0])
        velocities.append([round(float(v[0]), 12), round(float(v[1]), 12), 0.0])
        attitudes.append(quaternion_yaw(float(yaw)))
    return {"type": "curf.simulation.platform.sampled",
            "params": {"entity_id": int(entity), "epoch_gps_ns": epoch, "times_s": times, "positions_m": positions,
                       "velocities_m_s": velocities, "attitudes": attitudes}}


def track_model(kind: str, *, entity, t_ref_ns, origin_xy, heading_rad, speed=0.0, extra=None) -> dict:
    params = {"entity_id": int(entity), "reference_epoch_gps_ns": int(t_ref_ns), "kind": kind,
              "position_m": [float(origin_xy[0]), float(origin_xy[1]), 0.0], "heading_rad": float(heading_rad)}
    if kind != "stationary":
        params["speed_m_s"] = float(speed)
    params.update(extra or {})
    return {"type": "curf.simulation.platform.track", "params": params}


def evaluate_track(model: dict, t_ref_ns: int, t_rel) -> tuple[np.ndarray, np.ndarray]:
    """Mesh-origin (midship, waterline) xy and yaw of a track model at t_rel seconds after t_ref."""
    t_rel = np.atleast_1d(np.asarray(t_rel, float))
    p = model["params"]
    if model["type"] == "curf.simulation.platform.track":
        t = t_rel + (t_ref_ns - int(p["reference_epoch_gps_ns"])) * 1e-9
        h = float(p.get("heading_rad", 0.0))
        unit, port = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        origin = np.asarray(p["position_m"][:2], float)
        speed = float(p.get("speed_m_s", 0.0))
        if p["kind"] == "serpentine":
            k = 2.0 * math.pi / float(p["wavelength_m"])
            phase = float(p.get("phase_rad", 0.0))
            amplitude = float(p["lateral_amplitude_m"])
            along = speed * t
            lateral = amplitude * (np.sin(k * along + phase) - math.sin(phase))
            lateral_speed = amplitude * k * speed * np.cos(k * along + phase)
            xy = origin + along[:, None] * unit + lateral[:, None] * port
            yaw = h + np.arctan2(lateral_speed, speed)
            return xy, yaw
        if p["kind"] == "constant_turn_rate":
            raise NotImplementedError("constant_turn_rate is not used by the review")
        return origin + (speed * t)[:, None] * unit, np.full(t.size, h)
    # curf.simulation.platform.sampled: cubic Hermite in position, yaw from the attitude (linear in angle)
    times = np.asarray(p["times_s"], float) + (int(p["epoch_gps_ns"]) - t_ref_ns) * 1e-9
    pos = np.asarray(p["positions_m"], float)[:, :2]
    vel = np.asarray(p["velocities_m_s"], float)[:, :2]
    q = np.asarray(p["attitudes"], float)
    yaw_knots = np.unwrap(2.0 * np.arctan2(q[:, 3], q[:, 0]))
    t = np.clip(t_rel, times[0], times[-1])
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    h = times[i + 1] - times[i]
    u = (t - times[i]) / h
    h00, h10 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u
    h01, h11 = -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    xy = (h00[:, None] * pos[i] + (h10 * h)[:, None] * vel[i] + h01[:, None] * pos[i + 1]
          + (h11 * h)[:, None] * vel[i + 1])
    yaw = yaw_knots[i] + u * (yaw_knots[i + 1] - yaw_knots[i])
    return xy, yaw


# --- film references --------------------------------------------------------------------------------


def film_split_sources(review: dict, length_m: float, beam_m: float, speed_mps: float, bubble_source_m: float) -> dict:
    """S0 and S1 of the phi_s cases by the film peak rule (study/film_common.py, host FP64)."""
    sys.path.insert(0, str(STUDY_DIR))
    import film_common as fc  # noqa: PLC0415  (scipy; config generation only)

    film = review["film"]
    width = fc.WidthLaw(float(film["width_s0"]), float(film["kappa_k"]), float(film["kappa_e"]))
    tau_f, tau_b = float(film["film_lifetime_s"]), float(film["bubble_lifetime_s"])
    out = {}
    for phi in (0.0, 1.0):
        cal = fc.film_calibration(width, length_m, beam_m, speed_mps, tau_f, x0=float(film["peak_film_x"]),
                                  phi_s=phi, tau_b=tau_b)
        out[f"phi{int(phi)}"] = {"m_f0_mol_m": float(cal["m_f0_mol_m"]),
                                 "yield_times_mb0_mol_m": float(cal["yield_times_mb0_mol_m"]),
                                 "a_peak_s": float(cal["a_peak_s"])}
    s0 = out["phi0"]["m_f0_mol_m"]
    s1 = out["phi1"]["yield_times_mb0_mol_m"]
    return {"S0_mol_m": s0, "S1_mol_m": s1, "phi0": out["phi0"], "phi1": out["phi1"],
            "film_yield_phi1_mol_m2": s1 / bubble_source_m, "length_m": length_m, "beam_m": beam_m,
            "speed_mps": speed_mps, "tau_f_s": tau_f, "tau_b_s": tau_b}


# --- configs ----------------------------------------------------------------------------------------------


class Builder:
    """Turns the case list into one config per run (make_configs.py writes them)."""

    def __init__(self):
        self.cases = load_cases()
        self.review = load_review()
        self.by_name = cases_by_name()
        self._film_split = None

    # seas
    def env_sea(self, env: str, region_m, spacing_override=None) -> dict:
        common = self.cases["common"]["sea"]
        e = self.cases["environments"][env]
        margin = float(common["region_margin_m"])
        return {
            "type": "curf.ocean_surface.sea",
            "params": {
                "epoch_gps_ns": int(self.review["execution"]["epoch_gps_ns"]),
                "seed": int(common["seed"]),
                "sea_state": int(e["sea_state"]),
                "direction_deg": float(e["direction_deg"]),
                "current_mps": [0.0, 0.0],
                "choppiness": float(common["choppiness"]),
                "mean_level_m": 0.0,
                "overrides": {"wind_speed_mps": float(e["wind_speed_mps"])},
                "region": {"center_m": None, "extent_m": [float(region_m[0]) + 2 * margin, float(region_m[1]) + 2 * margin],
                           "spacing_m": float(spacing_override or common["spacing_m"])},
                "second_order": dict(common["second_order"]),
            },
        }

    def scene_geometry(self, case: dict, sea: dict) -> dict:
        spec = scene_spec(self.cases, case["scene"])
        region = [spec["cells"] * spec["spacing_m"]] * 2
        g = self.cases["common"]["geometry"]
        slant, speed = float(g["slant_range_m"]), float(g["speed_mps"])
        # Rounded to 1 um: the spectral integral's last digits vary between machines, and the
        # generated configs must be the same text everywhere (make_configs.py --check).
        sigma_x = round((slant / speed) * radial_velocity_std(sea, float(case["inc"])), 6) if sea else 0.0
        return collection(self.cases, self.review, region_m=region, spacing_m=spec["spacing_m"], band=case["band"],
                          incidence_deg=float(case["inc"]), slant_range_m=slant, speed_mps=speed, sigma_x_m=sigma_x)

    def clutter(self, geometry: dict, sea_model: str, hulls=None) -> dict:
        c = self.cases["common"]["clutter"]
        srp = geometry["srp_m"]
        rx, ry = geometry["region_m"]
        model = {"type": "curf.sea_clutter.ocean", "models": {"sea": sea_model},
                 "params": {"seed": int(c["seed"]), "region": {"origin_m": [srp[0] - rx / 2, srp[1] - ry / 2],
                                                               "extent_m": [rx, ry]},
                            "patch_spacing_m": geometry["patch_spacing_m"], "frequency_hz": geometry["carrier_hz"],
                            "max_block_rows": int(c["max_block_rows"]), "diagnostics": bool(c["diagnostics"])}}
        if hulls:
            model["models"]["hulls"] = list(hulls)
        return model

    def wake_model(self, case: dict, meshes: list[str], vessels: list[dict]) -> dict:
        w = self.cases["common"]["wake"]
        components = dict(w["components"])
        components.update(case.get("components") or {})
        params = {"components": components, "evaluation": case.get("evaluation", w["evaluation"]),
                  "diagnostics": bool(w["diagnostics"]), "vessels": vessels}
        return {"type": "curf.wake.vessels",
                "models": {"sea": SEA, "timeline": "timeline", "vessels": list(meshes)}, "params": params}

    def hull(self, key: str) -> dict:
        return self.cases["hulls"][key]

    # ships of the review cases
    def q21_ships(self, case: dict, geometry: dict) -> list[dict]:
        """Each ship's hull, mesh id, track model and frame data."""
        E = geometry["region_m"][1]
        srp = np.array(geometry["srp_m"][:2])
        t_ref = geometry["t_ref_gps_ns"]
        review = self.review
        out = []
        for index, ship in enumerate(case["ships"]):
            hull = self.hull(ship["hull"])
            L, B = float(hull["L_wl"]), float(hull["B"])
            mesh_id = int(review["ships"]["first_mesh_id"]) + index
            entity = int(review["ships"]["first_entity_id"]) + index
            track = ship.get("track")
            heading_deg = float(ship.get("heading_deg", 90.0))
            entry = {"hull": ship["hull"], "mesh_id": mesh_id, "entity_id": entity, "L_wl_m": L, "B_m": B,
                     "obj": hull["obj"], "bubble_source_m": float(hull["bubble_source_m"]), "overrides": {}}
            if track == "serpentine":
                spec = self.cases["tracks"]["serpentine"]
                heading = math.radians(float(spec["heading_deg"]))
                origin = srp + np.array([0.0, 0.35 * E + L / 2])
                model = track_model("serpentine", entity=entity, t_ref_ns=t_ref, origin_xy=origin, heading_rad=heading,
                                    speed=float(spec["speed_m_s"]),
                                    extra={"lateral_amplitude_m": float(spec["lateral_amplitude_m"]),
                                           "wavelength_m": float(spec["wavelength_m"]),
                                           "phase_rad": float(spec["phase_rad"])})
                entry.update(speed_mps=float(spec["speed_m_s"]), heading_deg=float(spec["heading_deg"]),
                             track="serpentine", straight=False)
            elif track == "stop":
                spec = self.cases["tracks"]["stop"]
                heading = math.radians(float(spec["heading_deg"]))
                origin = srp + np.array([0.0, 0.35 * E + L / 2])
                st = review["sampled_tracks"]
                knots = sampled_stop(float(spec["speed_m_s"]), float(spec["start_s"]), [float(v) for v in spec["decel_s"]],
                                     float(st["end_after_tref_s"]), float(st["turn_knot_step_s"]), origin, heading)
                model = sampled_model(knots, t_ref, entity, heading)
                entry.update(speed_mps=0.0, approach_speed_mps=float(spec["speed_m_s"]),
                             heading_deg=float(spec["heading_deg"]), track="sampled_stop", straight=False)
            else:
                speed = float(ship["speed"])
                heading = math.radians(heading_deg)
                unit = np.array([math.cos(heading), math.sin(heading)])
                placement = ship.get("placement", "range")
                if placement == "azimuth":  # body origin at x = +0.35 E + L/2, y = 0 (from the SRP)
                    origin = srp + np.array([0.35 * E + L / 2, 0.0])
                elif placement == "center":  # close-up: the hull over the SRP at t_ref
                    origin = srp.copy()
                elif "crossed_center_s_before_tref" in ship:  # the stern crossed the center then
                    origin = srp + (speed * float(ship["crossed_center_s_before_tref"]) + L / 2) * unit
                elif "stern_y_m" in ship:  # aft windows: the stern that far ahead along +y
                    origin = srp + np.array([0.0, float(ship["stern_y_m"]) + L / 2])
                else:  # stern at y = +0.35 E
                    origin = srp + np.array([0.0, 0.35 * E + L / 2])
                model = track_model("constant_velocity", entity=entity, t_ref_ns=t_ref, origin_xy=origin,
                                    heading_rad=heading, speed=speed)
                entry.update(speed_mps=speed, heading_deg=heading_deg, track="constant_velocity", straight=True)
                if "phi_s" in ship:
                    entry["overrides"] = self.phi_overrides(int(ship["phi_s"]), speed, L, B, entry["bubble_source_m"])
                    entry["phi_s"] = int(ship["phi_s"])
            entry["origin_xy_tref"] = [float(v) for v in origin]
            entry["track_model"] = model
            entry["expected_warnings"] = EXPECTED_WARNINGS.get((ship["hull"], entry["speed_mps"]))
            out.append(entry)
        return out

    def phi_overrides(self, phi: int, speed, L, B, m_b0) -> dict:
        film = self.review["film"]
        if self._film_split is None:
            self._film_split = film_split_sources(self.review, L, B, speed, m_b0)
        split = self._film_split
        base = {"film_lifetime_s": float(film["film_lifetime_s"]), "bubble_lifetime_s": float(film["bubble_lifetime_s"])}
        if phi == 0:
            return dict(base, film_source_mol_m=split["S0_mol_m"], film_yield_mol_m2=0.0)
        return dict(base, film_source_mol_m=0.0, film_yield_mol_m2=split["film_yield_phi1_mol_m2"])

    # one config
    def config(self, name: str) -> dict:
        case = self.by_name[name]
        kind = case["kind"]
        review = self.review
        out = {"name": name, "batch": case["batch"], "kind": kind, "case": {k: v for k, v in case.items()},
               "source": "examples/simulation/scenarios/maritime/wake-sar/config/cases.yaml"}
        if kind == "calibration":
            return self._calibration_config(case, out)
        sea = self.env_sea(case["env"], [1.0, 1.0])
        geometry = self.scene_geometry(case, sea["params"])
        sea = self.env_sea(case["env"], geometry["region_m"])
        ships = self.q21_ships(case, geometry) if case["ships"] else []
        out["calibration"] = self.calibration_of(case)
        out["polarization"] = case["pol"]
        sea["params"]["region"]["center_m"] = geometry["srp_m"][:2]
        out["geometry"] = geometry
        out["twin"] = case.get("twin")
        if kind == "closeup" and case.get("wake") and f"{name}-nowake" in self.by_name:
            out["twin"] = f"{name}-nowake"  # close-up: the wake run against the plain sea
        out["expect"] = case.get("expect")
        out["wind_speed_mps"] = wind_of(sea["params"])
        out["sea_direction_deg"] = float(sea["params"]["direction_deg"])
        models = {SEA: sea}
        mechanisms = []
        wake_on = kind == "wake" or (kind == "closeup" and case.get("wake", False))
        meshes, vessels = [], []
        for ship in ships:
            mesh = f"{ship['hull']}{ship['mesh_id']}"
            track = f"{mesh}_track"
            models[track] = ship["track_model"]
            models[mesh] = {"type": "curf.complex_scene.mesh", "models": {"kinematics": [track]},
                            "params": {"epoch_gps_ns": int(review["execution"]["epoch_gps_ns"]),
                                       "mesh": {"obj": ship["obj"], "id": ship["mesh_id"]}}}
            meshes.append(mesh)
            ship["mesh_model"] = mesh
            vessels.append(dict({"mesh_id": ship["mesh_id"], "bubble_source_m": ship["bubble_source_m"]},
                                **ship["overrides"]))
        sea_slot = SEA
        if wake_on:
            models[WAKE] = self.wake_model(case, meshes, vessels)
            sea_slot = WAKE
        if kind == "closeup":
            sbr = review["scene_sbr"]
            params = {"polarization": case["pol"], "max_tile_m": float(sbr["max_tile_m"]),
                      "shadowing": bool(sbr["shadowing"]), "max_bounces": int(sbr["max_bounces"]),
                      "diagnostics": bool(sbr["diagnostics"])}
            if case.get("foam_void_fraction") is not None:
                params["surface_patch"] = {"foam_void_fraction": float(case["foam_void_fraction"])}
            models[SBR] = {"type": "curf.complex_scene.scene_sbr",
                           "models": {"meshes": meshes, "timeline": "timeline", "platform": "platform", "surface": sea_slot},
                           "params": params}
            mechanisms.append(SBR)
        models[CLUTTER] = self.clutter(geometry, sea_slot, meshes if kind == "closeup" else None)
        mechanisms.append(CLUTTER)
        if not wake_on:
            # the plain sea only: the meshes stay for scene_sbr and the hulls (close-up), not otherwise
            if kind != "closeup":
                for ship in ships:
                    models.pop(ship["mesh_model"], None)
                    models.pop(f"{ship['mesh_model']}_track", None)
        for ship in ships:
            ship.pop("track_model", None)
        out["ships"] = ships
        out["models"] = models
        out["mechanisms"] = mechanisms
        return out

    def calibration_of(self, case: dict) -> str:
        scene = case["scene"]
        tag = f"{case['band']}{int(case['inc'])}"
        if scene == "t512":
            return f"cal5-fdr-{tag}"
        return f"cal-{scene}-{tag}"

    def _calibration_config(self, case: dict, out: dict) -> dict:
        geometry = self.scene_geometry(case, None)
        # The five points at 0.3 x the region from the SRP, along each axis.
        cal = self.review["calibration"]
        rx, ry = geometry["region_m"]
        f = float(cal["offset_fraction"])
        srp = np.array(geometry["srp_m"])
        offsets = [(0.0, 0.0), (f * rx, 0.0), (-f * rx, 0.0), (0.0, f * ry), (0.0, -f * ry)]
        out["geometry"] = geometry
        out["calibration_targets"] = [{"id": i + 1, "position_m": (srp + [dx, dy, 0.0]).tolist(),
                                       "rcs_sqm": float(cal["rcs_m2"]), "coefficient": [1, 0]}
                                      for i, (dx, dy) in enumerate(offsets)]
        out["polarization"] = str(cal["polarization"])
        out["models"], out["mechanisms"], out["ships"] = {}, [], []
        return out


# --- configs on disk ---------------------------------------------------------------------------------------


def config_path(name: str) -> Path:
    return CONFIG_DIR / f"{name}.yaml"


def load_config(name: str) -> dict:
    path = config_path(name)
    if not path.exists():
        raise SystemExit(f"{path} is missing: run scripts/make_configs.py")
    return yaml.safe_load(path.read_text())


# --- pipelines ----------------------------------------------------------------------------------------------


def scenario_common(review: dict, cases: dict) -> dict:
    """What sar_case.scenario reads from sea-clutter-sar's common.yaml."""
    return {"geometry": {"window": cases["common"]["geometry"]["window"]},
            "image": {"range_oversample": int(cases["common"]["geometry"]["range_oversample"])},
            "execution": dict(review["execution"])}


def resolve_models(models: dict) -> dict:
    """Absolute mesh paths (read in place)."""
    models = copy.deepcopy(models)
    for model in models.values():
        if model.get("type") == "curf.complex_scene.mesh":
            model["params"]["mesh"]["obj"] = str(resolve_asset(model["params"]["mesh"]["obj"]))
    return models


def work_limits(review: dict, geometry: dict, carriers_per_row: int) -> dict:
    rows = int(geometry["pulses_per_block"])
    carriers = rows * (int(carriers_per_row) + int(review["execution"]["carriers_per_row_headroom"]))
    return {"max_carriers": carriers, "max_paths": carriers * (int(geometry["samples"]) + 1),
            "max_bytes": int(review["execution"]["device_budget_bytes"])}


def pipeline(config: dict, out: Path, runner: Path, rows: int | None = None, tiles: int = 0) -> dict:
    """The run's pipeline: the expanded FD spotlight (curf-run --expand of sar_case.scenario)
    with the config's models in a scatter stage feeding synthesis (sar_case.scatter_for_synthesis)
    and polarized isotropic antennas. tiles: scene_sbr's tile count (work limits, close-up)."""
    review, cases = load_review(), load_cases()
    geometry = dict(config["geometry"])
    if rows:
        if geometry["pulses"] % rows:
            raise SystemExit(f"{geometry['pulses']} pulses are not a multiple of {rows} rows")
        geometry["pulses_per_block"] = rows
    calibration = config["kind"] == "calibration"
    targets = config["calibration_targets"] if calibration else [
        {"id": 1, "position_m": geometry["srp_m"], "coefficient": [1, 0]}]
    sar_geometry = dict(geometry, pixels=geometry["nx"])
    image_dir = (out / "image").resolve()
    image_dir.mkdir(parents=True, exist_ok=True)
    document = sar_case.scenario(sar_geometry, scenario_common(review, cases), targets, image_dir)
    document["epoch_gps_ns"] = int(geometry["epoch_gps_ns"])
    document["processing"]["image"]["nx"] = int(geometry["nx"])
    document["processing"]["image"]["ny"] = int(geometry["ny"])
    scenario_path = out / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(document, sort_keys=False))
    result = sar_case.expand(runner, scenario_path, out / "pipeline.yaml")
    result["models"]["reference"]["params"]["setup_work_limits"] = {
        "max_carriers": 0, "max_paths": 1 << 34, "max_bytes": 1 << 34}
    if calibration:
        sar_case.polarize(result, config["polarization"])
        result["execution"]["work_limits"] = work_limits(review, geometry, 0)
        return result
    result["models"].update(resolve_models(config["models"]))
    sar_case.scatter_for_synthesis(result, list(config["mechanisms"]))
    sar_case.polarize(result, config["polarization"])
    cells = int(geometry["cells"][0]) * int(geometry["cells"][1])
    per_row = 4 * cells
    if SBR in config["mechanisms"]:
        per_row += int(review["scene_sbr"]["sea_default_paths_per_row"]) + int(tiles)
    result["execution"]["work_limits"] = work_limits(review, geometry, per_row)
    return result


def expand_check(runner: Path) -> bool:
    """True when the runner exists (build_run.py needs it for --expand)."""
    return Path(runner).exists() and os.access(runner, os.X_OK)


def runner_version(runner: Path) -> str:
    try:
        return subprocess.run([str(runner), "--help"], capture_output=True, text=True, timeout=30).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def to_json(value):
    return json.loads(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
