# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The review's case matrix, collection geometry and pipeline builders (shared by build_run.py,
size_collections.py and make_review.py).

config/common.yaml holds the numbers. Every run is one of:

- `ship`: scene_sbr over the case's hulls (with or without the sea, on a track or on
  curf.simulation.platform.seakeeping) in sea-clutter-sar's stepped-frequency spotlight;
- `clutter`: curf.sea_clutter.ocean on the same sea, with the hulls (at rest on their track or
  moving) or without them;
- `combined`: a ship and its clutter in one scatter stage (G3);
- `cal5` / `cal1`: unit-RCS point targets in the same collection;
- `pose`: the PD pipeline of pd-polarized.yaml with four body targets per ship, 10 Hz over
  1800 s centered on the aperture plus 100 Hz over the aperture +- 1 s, with the SAR runs'
  sea, track and seakeeping blocks byte for byte.

The ships keep one trajectory per group whatever the collection: the center of gravity is over
its position at the standard collection's mid-aperture time. A wide collection has the same
aperture time and more pulses; its epoch is shifted so that its mid-aperture time is the same.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
ROOT = EXAMPLE.parents[4]
COMMON = EXAMPLE / "config" / "common.yaml"
PD_CONFIG = ROOT / "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-polarized.yaml"
REFERENCE_JSON = EXAMPLE / "review/reference/ss5_reference.json"
sys.path.insert(0, str(ROOT / "examples/simulation/scenarios/maritime/sea-clutter-sar/scripts"))
import sar_case  # noqa: E402  (sea-clutter-sar's collection, scatter stage, antennas)

C0 = 299792458.0
HEADING_SHORT = {"upwind": "up", "crosswind": "cross"}
SEA_MODEL, CLUTTER_MODEL = "sea", "ocean"


def load_common() -> dict:
    """config/common.yaml, with the mesh paths resolved against the repository root."""
    common = yaml.safe_load(COMMON.read_text())
    for mesh in common["ships"]["meshes"].values():
        mesh["obj"] = str(ROOT / mesh["obj"])
    return common


def load_reference() -> dict:
    return json.loads(REFERENCE_JSON.read_text())


# --- the case matrix ------------------------------------------------------------------------------


@dataclass
class Run:
    name: str
    kind: str                      # ship | clutter | combined | pose | cal5 | cal1
    grazing: int = 30
    group: str | None = None       # pose group: ss3-30-up, a, m; None for the static no-sea runs
    sea: str | None = None         # ss3 | ss5 | swell (the group's sea; None: no sea model at all)
    heading: str = "upwind"
    polarization: str = "hh"
    scene: str = "feeder"             # feeder | alongside | moored
    sea_in_sbr: bool = False       # multipath: the sea bound to scene_sbr
    motion: bool = False           # seakeeping on the track
    hulls: str | None = None       # clutter: rest | moving | None (no hulls slot)
    separate: bool = False         # alongside: one scene_sbr per ship
    repeat_of: str | None = None   # G2
    parts: tuple = ()              # combined: (ship run, clutter run)
    collection: str = "standard"   # standard, or a wide collection's name
    note: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def group_name(sea: str, grazing: int, heading: str) -> str:
    return f"{sea}-{grazing}-{HEADING_SHORT[heading]}"


def matrix() -> list[Run]:
    """Every run of the matrix: 33 ship, 31 clutter, 10 pose, 4 calibration (78)."""
    runs: list[Run] = []
    for grazing in (30, 10):
        runs += [Run(f"cal5-{grazing}", "cal5", grazing), Run(f"cal1-{grazing}", "cal1", grazing)]
    for grazing in (30, 10):
        runs.append(Run(f"t-{grazing}-none", "ship", grazing, note="no sea, no motion; shared by the 4 groups"))
    for sea in ("ss3", "ss5"):
        for grazing in (30, 10):
            for heading in ("upwind", "crosswind"):
                g = group_name(sea, grazing, heading)
                common = dict(grazing=grazing, group=g, sea=sea, heading=heading)
                runs += [
                    Run(f"p-{g}", "pose", **common),
                    Run(f"t-{g}-mp", "ship", sea_in_sbr=True, **common),
                    Run(f"t-{g}-motion", "ship", motion=True, **common),
                    Run(f"t-{g}-both", "ship", sea_in_sbr=True, motion=True, **common),
                    Run(f"c-{g}-rest", "clutter", hulls="rest", **common),
                    Run(f"c-{g}-moving", "clutter", hulls="moving", motion=True, **common),
                    Run(f"c-{g}-nohull", "clutter", **common),
                ]
    vv = dict(grazing=10, group="ss3-10-up", sea="ss3", heading="upwind", polarization="vv")
    runs += [
        Run("t-ss3-10-up-mp-vv", "ship", sea_in_sbr=True, **vv),
        Run("t-10-none-vv", "ship", grazing=10, polarization="vv"),
        Run("c-ss3-10-up-rest-vv", "clutter", hulls="rest", **vv),
        Run("c-ss3-10-up-nohull-vv", "clutter", **vv),
    ]
    a = dict(grazing=30, group="a", sea="ss3", heading="upwind", scene="alongside")
    runs += [
        Run("p-a", "pose", **a),
        Run("a-ss", "ship", sea_in_sbr=True, motion=True, **a),
        Run("a-sep", "ship", sea_in_sbr=True, motion=True, separate=True, **a),
        Run("c-a-moving", "clutter", hulls="moving", motion=True, **a),
        Run("c-a-nohull", "clutter", **a),
    ]
    m = dict(grazing=30, group="m", sea="swell", heading="upwind", scene="moored")
    runs += [
        Run("p-m", "pose", **m),
        Run("m-both", "ship", sea_in_sbr=True, motion=True, **m),
        Run("c-m-moving", "clutter", hulls="moving", motion=True, **m),
        Run("c-m-nohull", "clutter", **m),
    ]
    det = dict(grazing=30, group="ss3-30-up", sea="ss3", heading="upwind")
    runs += [
        Run("t-ss3-30-up-both-repeat", "ship", sea_in_sbr=True, motion=True, repeat_of="t-ss3-30-up-both", **det),
        Run("c-ss3-30-up-moving-repeat", "clutter", hulls="moving", motion=True,
            repeat_of="c-ss3-30-up-moving", **det),
        Run("t-ss3-30-up-both-combined", "combined", sea_in_sbr=True, motion=True, hulls="moving",
            parts=("t-ss3-30-up-both", "c-ss3-30-up-moving"), **det),
    ]
    return runs


def reduction(level: int) -> set[str]:
    """The runs dropped at reduction level 1..3 (cumulative)."""
    dropped = set()
    if level >= 1:
        dropped |= {f"t-{s}-10-cross-mp" for s in ("ss3", "ss5")}
    if level >= 2:
        dropped |= {f"t-{s}-30-cross-motion" for s in ("ss3", "ss5")}
    if level >= 3:
        dropped |= {"t-ss3-10-cross-motion", "t-ss3-10-cross-both", "c-ss3-10-cross-moving"}
    return dropped


# Rerun sets for run_review.sh (BASE_RUN=... run_review.sh NEW @SET). "g10": six 10-degree
# sea runs checked by G10 (their G5 and G11 rows come from the same runs);
# "sea-10": every 10-degree run with the sea bound to scene_sbr (the six, the two passing SS5
# "both" runs and the VV multipath run of G11); "sea": every run with the sea bound to scene_sbr.
RERUN_SETS = {
    "g10": ["t-ss3-10-up-mp", "t-ss3-10-up-both", "t-ss3-10-cross-mp", "t-ss3-10-cross-both",
            "t-ss5-10-up-mp", "t-ss5-10-cross-mp"],
}
RERUN_SETS["sea-10"] = RERUN_SETS["g10"] + ["t-ss5-10-up-both", "t-ss5-10-cross-both", "t-ss3-10-up-mp-vv"]


def _sea_runs() -> list[str]:
    """Every run with the sea bound to scene_sbr (22): what a scene_sbr sea change affects."""
    return [r.name for r in matrix() if r.sea_in_sbr and r.kind in ("ship", "combined")]


def runs_by_name() -> dict[str, Run]:
    return {run.name: run for run in matrix()}


def wide_runs(group: str) -> list[str]:
    """The runs of a group that take its wide collection: the moving ones."""
    return [r.name for r in matrix() if r.group == group and r.motion and r.kind in ("ship", "clutter", "combined")]


# --- geometry ----------------------------------------------------------------------------------


def srp_m(common: dict, grazing: float) -> np.ndarray:
    altitude = float(common["collection"]["altitude_m"])
    return np.array([0.0, altitude / math.tan(math.radians(grazing)), 0.0])


def standard_pulses(common: dict) -> int:
    c = common["collection"]
    block = int(c["pulses_per_block"])
    ratio = float(c["hamming_broadening"]) * float(c["unambiguous_azimuth_m"]) / float(c["ground_resolution_m"])
    return int(math.ceil(ratio / block)) * block


def collection(common: dict, grazing: float, xu_m: float | None = None, image_half_x_m: float | None = None,
               name: str = "standard") -> dict:
    """The FD spotlight of sea-clutter-sar's sar_case.derive at a grazing angle, with an
    unambiguous azimuth extent xu_m (default: the standard 768 m) and an image of half-width
    image_half_x_m in azimuth (default: the standard 224 m)."""
    c = common["collection"]
    carrier = float(c["carrier_hz"])
    wavelength = C0 / carrier
    theta = math.radians(90.0 - grazing)
    altitude, speed = float(c["altitude_m"]), float(c["speed_mps"])
    resolution, broadening = float(c["ground_resolution_m"]), float(c["hamming_broadening"])
    xu = float(xu_m or c["unambiguous_azimuth_m"])
    region = float(common["patches"]["region_m"])
    ground = altitude * math.tan(theta)
    slant = altitude / math.cos(theta)
    srp = np.array([0.0, ground, 0.0])
    bandwidth = broadening * C0 / (2.0 * resolution * math.sin(theta))
    aperture = broadening * wavelength * slant / (2.0 * resolution)
    spacing = wavelength * slant / (2.0 * xu)
    block = int(c["pulses_per_block"])
    pulses = int(math.ceil(aperture / spacing / block)) * block
    prf = speed / spacing
    duration = pulses / prf
    times = np.arange(pulses) / prf
    start_x = -0.5 * (pulses - 1) / prf * speed
    platform = np.stack([start_x + speed * times, np.zeros(pulses), np.full(pulses, altitude)], 1)
    image_y = float(common["image"]["extent_m"])
    half_x = max(0.5 * image_y, float(image_half_x_m or 0.0))
    # Delay support: the clutter region and the image, against the SRP, every pulse, + margin.
    margin = float(c["delay_margin_m"])
    hx, hy = max(0.5 * region, half_x), 0.5 * region
    gx, gy = np.meshgrid(np.linspace(-hx, hx, 65), np.linspace(-hy, hy, 33))
    points = np.stack([gx.ravel(), gy.ravel() + ground, np.zeros(gx.size)], 1)
    to_srp = np.linalg.norm(platform - srp, axis=1)
    difference = np.linalg.norm(platform[:, None, :] - points[None, :, :], axis=2) - to_srp[:, None]
    support = (float(difference.min()) - margin, float(difference.max()) + margin)
    delay = [2.0 * support[0] / C0, 2.0 * support[1] / C0]
    max_step = 1.0 / (float(c["delay_guard"]) * (delay[1] - delay[0]))
    samples = int(math.ceil(bandwidth / max_step)) + 1
    samples += 1 - samples % 2
    pixel = float(common["image"]["pixel_m"])
    return {
        "name": name,
        "grazing_deg": float(grazing),
        "incidence_deg": 90.0 - float(grazing),
        "carrier_hz": carrier,
        "wavelength_m": wavelength,
        "altitude_m": altitude,
        "speed_mps": speed,
        "ground_range_m": ground,
        "slant_range_m": slant,
        "r_over_v_s": slant / speed,
        "srp_m": srp.tolist(),
        "bandwidth_hz": bandwidth,
        "aperture_m": aperture,
        "unambiguous_azimuth_m": xu,
        "pulse_spacing_m": spacing,
        "pulses": pulses,
        "prf_hz": prf,
        "duration_s": duration,
        "mid_time_s": 0.5 * (pulses - 1) / prf,
        "platform_start_m": platform[0].tolist(),
        "delay_support_s": delay,
        "samples": samples,
        "frequency_step_hz": bandwidth / (samples - 1),
        "region_m": region,
        "patch_spacing_m": float(common["patches"]["spacing_m"]),
        "image_x_m": 2.0 * half_x,
        "image_y_m": image_y,
        "pixel_m": pixel,
        "nx": int(round(2.0 * half_x / pixel)),
        "ny": int(round(image_y / pixel)),
        "pulses_per_block": block,
        "epoch_shift_ns": 0,
    }


def wide_collection(common: dict, grazing: float, envelope_half_m: float, name: str) -> dict:
    """X_u = 2.5 x the envelope half-width rounded up to 256 m; image azimuth = envelope
    +- 30 m. The epoch moves so that the mid-aperture time equals the standard one."""
    w = common["collection"]["wide"]
    step = float(w["xu_step_m"])
    xu = math.ceil(float(w["xu_factor"]) * envelope_half_m / step) * step
    half = math.ceil((envelope_half_m + float(w["image_margin_m"])) / 8.0) * 8.0
    geometry = collection(common, grazing, xu, half, name)
    standard = collection(common, grazing)
    geometry["epoch_shift_ns"] = int(round((standard["mid_time_s"] - geometry["mid_time_s"]) * 1e9))
    geometry["envelope_half_m"] = envelope_half_m
    return geometry


# --- ships ---------------------------------------------------------------------------------------


def particulars(reference: dict, ship: str) -> dict:
    """Every ship (feeder, feeder2) is the one hull: ss5_reference.json "particulars" feeder."""
    del ship
    return reference["particulars"]["feeder"]


def ships_of(run: Run) -> list[str]:
    """The mesh names of a run: two feeders alongside (feeder nearer the radar), else one."""
    return ["feeder", "feeder2"] if run.scene == "alongside" else ["feeder"]


def ship_layout(common: dict, reference: dict, run: Run) -> dict:
    """Per ship: the center of gravity's horizontal position at the mid-aperture time of the
    standard collection, its track speed and the mesh-frame center of gravity."""
    srp = srp_m(common, run.grazing)
    speed = 0.0 if run.scene == "moored" else float(common["ships"]["speed_mps"])
    out = {}
    for ship in ships_of(run):
        p = particulars(reference, ship)
        y = srp[1]
        if ship == "feeder2":
            # Starboard (+y, away from the radar) of the first feeder, waterline sides one gap apart.
            y += p["beam_m"] + float(common["ships"]["alongside_gap_m"])
        out[ship] = {"xy_mid_m": [float(srp[0]), float(y)], "speed_mps": speed,
                     "cg_m": [float(v) for v in p["center_of_gravity_m"]]}
    return out


def track_model(common: dict, layout: dict, mid_time_s: float, entity: int) -> dict:
    """curf.simulation.platform.track: the rest pose of the center of gravity, heading 180 deg."""
    epoch = int(common["execution"]["epoch_gps_ns"])
    heading = float(common["ships"]["heading_rad"])
    speed = layout["speed_mps"]
    x_mid, y = layout["xy_mid_m"]
    # Heading 180 deg: x(t) = x0 - speed t, so the CG is over xy_mid at mid_time_s.
    x0 = x_mid - speed * math.cos(heading) * mid_time_s
    params = {
        "entity_id": entity,
        "reference_epoch_gps_ns": epoch,
        "kind": "constant_velocity" if speed > 0 else "stationary",
        "position_m": [float(x0), float(y - speed * math.sin(heading) * mid_time_s), float(layout["cg_m"][2])],
        "heading_rad": heading,
    }
    if speed > 0:
        params["speed_m_s"] = speed
    return {"type": "curf.simulation.platform.track", "params": params}


def seakeeping_model(common: dict, reference: dict, ship: str, base: str, timeline: str, entity: int) -> dict:
    p = particulars(reference, ship)
    s = common["seakeeping"]
    hull = {
        "length_m": float(p["length_m"]),
        "beam_m": float(p["beam_m"]),
        "draft_m": float(p["draft_m"]),
        "center_of_gravity_m": [float(v) for v in p["center_of_gravity_m"]],
        "natural_periods_s": {k: float(v) for k, v in p["natural_periods_s"].items()},
        "damping_ratio": {k: float(v) for k, v in p["damping_ratio"].items()},
        "waterplane": copy.deepcopy(s["waterplane"]),
    }
    return {
        "type": "curf.simulation.platform.seakeeping",
        "models": {"base": base, "sea": SEA_MODEL, "timeline": timeline},
        "params": {"entity_id": entity, "method": s["method"], "hull": hull, "step_s": float(s["step_s"]),
                   "diagnostics": bool(s["diagnostics"])},
    }


def sea_model(common: dict, run: Run) -> dict:
    s = common["sea"]
    preset = s["presets"][run.sea]
    srp = srp_m(common, run.grazing)
    return {
        "type": "curf.ocean_surface.sea",
        "params": {
            "epoch_gps_ns": int(common["execution"]["epoch_gps_ns"]),
            "seed": int(s["seed"]),
            "sea_state": int(preset["sea_state"]),
            "direction_deg": float(s["direction_deg"][run.heading]),
            "current_mps": [0.0, 0.0],
            "choppiness": float(s["choppiness"]),
            "mean_level_m": 0.0,
            "overrides": dict(preset["overrides"]),
            "region": {"center_m": [float(srp[0]), float(srp[1])],
                       "extent_m": [float(s["region_m"])] * 2, "spacing_m": float(s["spacing_m"])},
            "second_order": dict(s["second_order"]),
        },
    }


def motion_models(common: dict, reference: dict, run: Run, timeline: str, with_motion: bool) -> tuple[dict, dict]:
    """(models, kinematics name per ship): the track of each ship, and the seakeeping model on it
    when with_motion. Entity ids: track 1100 + i, seakeeping 100 + i (pose runs read them too)."""
    standard = collection(common, run.grazing)
    layout = ship_layout(common, reference, run)
    models, names = {}, {}
    for index, ship in enumerate(ships_of(run)):
        track = f"{ship}_track"
        models[track] = track_model(common, layout[ship], standard["mid_time_s"], 1101 + index)
        if with_motion:
            models[f"{ship}_motion"] = seakeeping_model(common, reference, ship, track, timeline, 101 + index)
            names[ship] = f"{ship}_motion"
        else:
            names[ship] = track
    return models, names


def mesh_model(common: dict, reference: dict, ship: str, kinematics: str) -> dict:
    mesh = common["ships"]["meshes"][ship]
    return {
        "type": "curf.complex_scene.mesh",
        "models": {"kinematics": [kinematics]},
        "params": {
            "epoch_gps_ns": int(common["execution"]["epoch_gps_ns"]),
            "mesh": {"obj": mesh["obj"], "id": int(mesh["id"])},
            "body": {"rotation_center_m": [float(v) for v in particulars(reference, ship)["center_of_gravity_m"]]},
        },
    }


# --- tiles (work limits) ----------------------------------------------------------------------------


def load_triangles(path: str) -> np.ndarray:
    """(n, 3, 3) float64 triangles of an OBJ (fan-split polygons), parsed with numpy."""
    vertices, faces = [], []
    with open(path) as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("f "):
                index = [int(token.split("/", 1)[0]) for token in line.split()[1:]]
                faces += [(index[0], index[k], index[k + 1]) for k in range(1, len(index) - 1)]
    v = np.array(vertices, dtype=np.float64)
    f = np.array(faces, dtype=np.int64)
    f = np.where(f > 0, f - 1, len(v) + f)
    return v[f]


def tile_bound(triangles: np.ndarray, max_tile_m: float) -> int:
    """The PO tile count of complex_scene/mesh/tiling.hpp: split the longest edge (the first of
    e0, e1, e2 on ties) at its midpoint until every edge is at most max_tile_m."""
    count = 0
    work = np.asarray(triangles, dtype=np.float64)
    while work.size:
        lengths = np.stack([np.sqrt(np.sum((work[:, b] - work[:, a]) ** 2, axis=1))
                            for a, b in ((0, 1), (1, 2), (2, 0))], 1)
        split = lengths.max(axis=1) > max_tile_m
        count += int(np.count_nonzero(~split))
        work, lengths = work[split], lengths[split]
        edge = np.argmax(lengths, axis=1)  # first maximum on ties
        a = np.take_along_axis(work, edge[:, None, None].repeat(3, 2), 1)[:, 0]
        b = np.take_along_axis(work, ((edge + 1) % 3)[:, None, None].repeat(3, 2), 1)[:, 0]
        c = np.take_along_axis(work, ((edge + 2) % 3)[:, None, None].repeat(3, 2), 1)[:, 0]
        m = 0.5 * (a + b)
        work = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return count


def mesh_stats(common: dict, cache: Path) -> dict:
    """Tile bounds per mesh at scene_sbr's max_tile_m; cached as JSON."""
    if cache.exists():
        return json.loads(cache.read_text())
    size = float(common["scene_sbr"]["max_tile_m"])
    stats, counted = {}, {}
    for ship, mesh in common["ships"]["meshes"].items():
        if mesh["obj"] not in counted:
            triangles = load_triangles(mesh["obj"])
            counted[mesh["obj"]] = {"triangles": int(len(triangles)),
                                    "tiles": {f"{size:g}": tile_bound(triangles, size)}}
        stats[ship] = copy.deepcopy(counted[mesh["obj"]])
    cache.write_text(json.dumps(stats, indent=1) + "\n")
    return stats


def max_tile_m(common: dict, stats: dict, run: Run) -> float:
    """scene_sbr's max_tile_m: one size for every scene (a-sep's too, so that only ship-ship
    paths differ from a-ss)."""
    del stats, run
    return float(common["scene_sbr"]["max_tile_m"])


def paths_class(run: Run) -> str | None:
    """The max_paths_per_row class of a run: "nosea", or None with a sea (scene_sbr's default)."""
    return None if run.sea_in_sbr else "nosea"


def slots_per_row(common: dict, run: Run, paths: int | None) -> int:
    return int(common["scene_sbr"]["sea_default_paths_per_row"]) if run.sea_in_sbr else int(paths)


# --- SAR pipelines --------------------------------------------------------------------------------


def scenario_common(common: dict) -> dict:
    """The parts of sea-clutter-sar's common.yaml that sar_case.scenario reads."""
    return {
        "geometry": {"window": common["collection"]["window"]},
        "image": {"range_oversample": int(common["image"]["range_oversample"])},
        "execution": dict(common["execution"]),
    }


def calibration_targets(common: dict, geometry: dict, five: bool) -> list[dict]:
    offset = float(common["calibration"]["offset_fraction"]) * geometry["region_m"]
    rcs = float(common["calibration"]["rcs_m2"])
    srp = np.array(geometry["srp_m"])
    offsets = [(0, 0), (offset, 0), (-offset, 0), (0, offset), (0, -offset)] if five else [(0, 0)]
    return [{"id": i + 1, "position_m": (srp + [dx, dy, 0.0]).tolist(), "rcs_sqm": rcs, "coefficient": [1, 0]}
            for i, (dx, dy) in enumerate(offsets)]


def expanded_pipeline(common: dict, geometry: dict, targets: list, out: Path, runner: Path) -> dict:
    """The expanded FD spotlight (sar_case.scenario through curf-run --expand), with the
    image's nx and the collection epoch of `geometry`."""
    sar_geometry = dict(geometry, pixels=geometry["nx"])
    document = sar_case.scenario(sar_geometry, scenario_common(common), targets, (out / "image").resolve())
    document["epoch_gps_ns"] = int(common["execution"]["epoch_gps_ns"]) + int(geometry["epoch_shift_ns"])
    document["processing"]["image"]["nx"] = geometry["nx"]
    document["processing"]["image"]["ny"] = geometry["ny"]
    scenario_path = out / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(document, sort_keys=False))
    pipeline = sar_case.expand(runner, scenario_path, out / "pipeline.yaml")
    pipeline["models"]["reference"]["params"]["setup_work_limits"] = {
        "max_carriers": 0, "max_paths": 1 << 34, "max_bytes": 1 << 34}
    return pipeline


def work_limits(common: dict, geometry: dict, carriers_per_row: int) -> dict:
    rows = geometry["pulses_per_block"]
    carriers = rows * (carriers_per_row + 200000)
    return {"max_carriers": carriers, "max_paths": carriers * (geometry["samples"] + 1),
            "max_bytes": int(common["execution"]["device_budget_bytes"])}


def scene_sbr_model(common: dict, run: Run, meshes: list[str], tile_m: float, paths: int) -> dict:
    sbr = common["scene_sbr"]
    models = {"meshes": meshes, "timeline": "timeline", "platform": "platform"}
    if run.sea_in_sbr:
        models["surface"] = SEA_MODEL
    params = {
        "polarization": run.polarization,
        "max_tile_m": tile_m,
        "shadowing": bool(sbr["shadowing"]),
        "max_bounces": int(sbr["max_bounces"]),
        "diagnostics": bool(sbr["diagnostics"]),
    }
    if not run.sea_in_sbr:  # with a sea: scene_sbr's defaults
        params["max_paths_per_row"] = int(paths)
        params["discovery"] = copy.deepcopy(sbr["nosea_discovery"])
    return {"type": "curf.complex_scene.scene_sbr", "models": models, "params": params}


def clutter_model(common: dict, geometry: dict, hull_meshes: list[str] | None) -> dict:
    p = common["patches"]
    region = float(p["region_m"])
    srp = geometry["srp_m"]
    params = {
        "seed": int(p["seed"]),
        "region": {"origin_m": [srp[0] - region / 2, srp[1] - region / 2], "extent_m": [region, region]},
        "patch_spacing_m": float(p["spacing_m"]),
        "frequency_hz": geometry["carrier_hz"],
        "max_block_rows": int(p["max_block_rows"]),
        "diagnostics": True,
    }
    models = {"sea": SEA_MODEL}
    if hull_meshes:
        models["hulls"] = list(hull_meshes)
    return {"type": "curf.sea_clutter.ocean", "models": models, "params": params}


def sar_pipeline(common: dict, reference: dict, run: Run, geometry: dict, out: Path, runner: Path,
                 stats: dict, paths: int | None) -> dict:
    """The run's pipeline (ship, clutter, combined or calibration)."""
    if run.kind in ("cal5", "cal1"):
        pipeline = expanded_pipeline(common, geometry, calibration_targets(common, geometry, run.kind == "cal5"),
                                     out, runner)
        sar_case.polarize(pipeline, "hh")
        pipeline["execution"]["work_limits"] = work_limits(common, geometry, 0)
        return pipeline
    pipeline = expanded_pipeline(common, geometry, [{"id": 1, "position_m": geometry["srp_m"], "coefficient": [1, 0]}],
                                 out, runner)
    models = pipeline["models"]
    needs_sea = run.sea is not None and (run.sea_in_sbr or run.motion or run.kind in ("clutter", "combined"))
    if needs_sea:
        models[SEA_MODEL] = sea_model(common, run)
    meshes = {}
    if run.kind in ("ship", "combined") or run.hulls:
        kinematics, names = motion_models(common, reference, run, "timeline", run.motion)
        models.update(kinematics)
        for ship in ships_of(run):
            models[ship] = mesh_model(common, reference, ship, names[ship])
            meshes[ship] = ship
    mechanisms, per_row = [], 0
    if run.kind in ("ship", "combined"):
        tile = max_tile_m(common, stats, run)
        if run.separate:
            for ship in ships_of(run):
                models[f"{ship}_sbr"] = scene_sbr_model(common, run, [ship], tile, paths)
                mechanisms.append(f"{ship}_sbr")
                per_row += stats[ship]["tiles"][f"{tile:g}"] + slots_per_row(common, run, paths)
        else:
            models["ship"] = scene_sbr_model(common, run, list(meshes), tile, paths)
            mechanisms.append("ship")
            per_row += sum(stats[s]["tiles"][f"{tile:g}"] for s in meshes) + slots_per_row(common, run, paths)
    if run.kind in ("clutter", "combined"):
        models[CLUTTER_MODEL] = clutter_model(common, geometry, list(meshes) if run.hulls else None)
        mechanisms.append(CLUTTER_MODEL)
        per_row += 4 * int(round(geometry["region_m"] / geometry["patch_spacing_m"])) ** 2
    sar_case.scatter_for_synthesis(pipeline, mechanisms)
    sar_case.polarize(pipeline, run.polarization)
    pipeline["execution"]["work_limits"] = work_limits(common, geometry, per_row)
    return pipeline


# --- pose runs ------------------------------------------------------------------------------------


def pose_times(common: dict, run: Run) -> np.ndarray:
    """Pulse times (s after the SAR epoch): 10 Hz over the record centered on the standard
    aperture and 100 Hz over the aperture +- 1 s, padded at the end to whole blocks."""
    p = common["pose"]
    standard = collection(common, run.grazing)
    mid, duration = standard["mid_time_s"], standard["duration_s"]
    coarse = mid + np.arange(-0.5 * p["record_s"], 0.5 * p["record_s"] + 1e-9, 1.0 / p["record_rate_hz"])
    dense = np.arange(-p["dense_margin_s"], duration + p["dense_margin_s"] + 1e-9, 1.0 / p["dense_rate_hz"])
    times = np.unique(np.round(np.concatenate([coarse, dense]), 9))
    block = int(p["pulses_per_block"])
    extra = (-times.size) % block
    if extra:
        times = np.concatenate([times, times[-1] + (np.arange(extra) + 1) / p["record_rate_hz"]])
    return times


def rename_model(document: dict, old: str, new: str) -> None:
    """Rename a model and every binding of it (model and stage slots)."""
    document["models"][new] = document["models"].pop(old)
    for owner in list(document["models"].values()) + list(document.get("stages", {}).values()):
        for slot, value in (owner.get("models") or {}).items():
            if value == old:
                owner["models"][slot] = new
            elif isinstance(value, list):
                owner["models"][slot] = [new if v == old else v for v in value]


def pose_pipeline(common: dict, reference: dict, run: Run) -> tuple[dict, np.ndarray]:
    """pd-polarized with a static radar, the pose times, the group's sea, tracks and seakeeping
    models (the SAR runs' blocks) and four body targets per ship (the seakeeping observable)."""
    document = yaml.safe_load(PD_CONFIG.read_text())
    rename_model(document, "timing", "timeline")  # the SAR runs' name, so the blocks match
    p = common["pose"]
    epoch = int(common["execution"]["epoch_gps_ns"])
    lead_ns = int(p["epoch_lead_s"]) * 1_000_000_000
    times = pose_times(common, run)
    models = document["models"]
    timing = models["timeline"]["params"]
    timing["epoch_gps_ns"] = epoch - lead_ns
    timing["pulse_times_s"] = [float(t + p["epoch_lead_s"]) for t in times]
    timing["transmission_ids"] = [7_000_000_001 + 11 * k for k in range(times.size)]
    timing.pop("nominal_rx_jones", None)
    srp = srp_m(common, run.grazing)
    radar = np.array([0.0, 0.0, float(common["collection"]["altitude_m"])])
    distance = float(np.linalg.norm(srp - radar))
    timing["carrier_hz"] = float(common["collection"]["carrier_hz"])
    timing["sample_count"] = 256
    timing["axis0"] = 2.0 * (distance - 300.0) / C0
    models["platform"] = {"type": "curf.simulation.platform.linear",
                          "params": {"entity_id": 7, "reference_epoch_gps_ns": epoch - lead_ns,
                                     "position_m": radar.tolist(), "velocity_m_s": [0.0, 0.0, 0.0],
                                     "attitude": [1.0, 0.0, 0.0, 0.0]}}
    for key in ("tx_pattern", "rx_pattern"):
        models[key] = {"type": "curf.simulation.antenna.isotropic", "params": {"power_gain": 1}}
    models[SEA_MODEL] = sea_model(common, run)
    kinematics, names = motion_models(common, reference, run, "timeline", True)
    models.update(kinematics)
    arm = float(p["arm_m"])
    targets, entities = [], []
    for s, ship in enumerate(ships_of(run)):
        entity = models[names[ship]]["params"]["entity_id"]
        entities.append(names[ship])
        for i, body in enumerate(([0.0, 0.0, 0.0], [arm, 0.0, 0.0], [0.0, arm, 0.0], [0.0, 0.0, arm])):
            targets.append({"id": 1 + 4 * s + i, "position_m": body, "velocity_m_s": [0.0, 0.0, 0.0],
                            "rcs_sqm": 1.0, "coefficient": [1, 0], "kinematics_entity": entity})
    scene = models["scene"]
    scene["models"] = {"kinematics": entities}
    scene["params"]["epoch_gps_ns"] = epoch - lead_ns
    scene["params"]["target_capacity"] = len(targets)
    scene["params"]["targets"] = targets
    execution = document["execution"]
    template = execution["blocks"][0]
    block = int(p["pulses_per_block"])
    execution["blocks"] = [
        {**template, "block_index": b, "window_begin": b * block, "window_count": block,
         "epoch_gps_ns": epoch - lead_ns}
        for b in range(times.size // block)
    ]
    execution["memory_plan"] = {"pulses_per_block": block, "maximum_windows": block}
    rows = block * len(targets)
    limits = execution["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], rows)
    limits["max_paths"] = max(limits["max_paths"], rows * 300)
    limits["max_bytes"] = max(limits["max_bytes"], 2 << 30)
    execution["device_budget_bytes"] = 4 << 30
    execution["pinned_budget_bytes"] = max(execution["pinned_budget_bytes"], 256 << 20)
    execution["host_budget_bytes"] = max(execution["host_budget_bytes"], 256 << 20)
    return document, times


def model_blocks(pipeline: dict) -> dict:
    """The sea, track and seakeeping model blocks of a pipeline (G1: pose runs equal SAR runs)."""
    keep = {}
    for name, model in pipeline["models"].items():
        if model.get("type") in (
            "curf.ocean_surface.sea",
            "curf.simulation.platform.track",
            "curf.simulation.platform.seakeeping",
        ):
            keep[name] = model
    return keep


RERUN_SETS["sea"] = _sea_runs()
