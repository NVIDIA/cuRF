# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cases, configs and readers of the resolved-wave sea checks (test_sea.py, test_sea_setup.py).

Every case is the PD pipeline of pd-polarized.yaml with unit
isotropic antennas, explicit pulse times, a stationary radar 20 km from the scene at grazing psi
(broadside: the radar lies in the plane x = 0), and the scatter stage's mechanism replaced by
scene_sbr over closed hulls written here as OBJ files (boundaries of filled grid cells, closed
by construction), with an curf.ocean_surface.components sea (an empty list is the exactly
flat sea at mean level 0) or the FFT sea in the `surface` slot.
Expected values come from sea_reference.py: image theory with Meissner-Wentz Fresnel, the
Ament / Miller-Brown closed forms, and independent numerics (ray counting, the Gaussian ensemble
of explicit components).

This module holds the frozen values and tolerances, the hulls, the seas, the cases and their
configs, the readers of the written carriers, the image-theory classes of the calm cases, the
extent rule, the ray counting of the apertures and the finite-range PO leak. test_clutter.py,
test_surfaces.py, test_terrain.py and test_wake_one_sea.py build on them.

Runs and generated configs land under the ship–sea SAR example's data/output/ (physics/ and
sea/).
"""

import copy
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import numpy as np
import test_kinematics as km
import yaml

# This directory's modules (the references and the other tests' helpers), under any import mode.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import sea_reference as ref  # noqa: E402
import test_scene_sbr as sbr_tests  # noqa: E402
import test_seakeeping as seakeeping_tests  # noqa: E402

ROOT = curf_pipeline.ROOT
OUTPUT = Path("examples/simulation/scenarios/maritime/ship-sea-sar/data/output")
CONFIG_DIRECTORY = OUTPUT / "sea" / "configs"
MESH_DIRECTORY = OUTPUT / "sea" / "meshes"
SUMMARY_DIRECTORY = OUTPUT / "sea" / "summaries"
STUDY = ROOT / "examples/simulation/scenarios/maritime/ship-sea-sar/study"

SCENE_SBR = "curf.complex_scene.scene_sbr"
COMPONENTS = "curf.ocean_surface.components"
FFT_SEA = "curf.ocean_surface.sea"
SEAKEEPING = "curf.simulation.platform.seakeeping"
EPOCH_NS = km.EPOCH_NS
C = ref.C0
SEA_MODEL, SEA_MODEL_B = "test_sea", "test_sea_b"

# ---------------------------------------------------------------------------
# Frozen values and tolerances
# ---------------------------------------------------------------------------

RANGE_M = 20000.0  # radar to the scene origin (the fold, waterline, corner)
CARRIER_HZ = 1.0e10  # pd-polarized
SPACING_M = 0.5  # surface_patch.spacing_m default
K_MAX = math.pi / SPACING_M
CALM_FIELD_RTOL = 1e-2  # calm: |E_class - S_ref| / |S_ref|
PATH_RANGE_TOL_M = 1e-4  # calm: |e - r| of a class carrier against L_class / 2
OUTSIDE_SHARE_MAX = 1e-3  # calm: sum |a| outside every class over sum |a| (wall, stepped)
RATIO_FLOOR = (
    2e-6  # calm, seawater and roughness: per-carrier ratios, f32 storage, beyond the grazing spread
)
SPREAD_MARGIN = 1.5  # calm, seawater and roughness: grazing spread of the sea points, widened
LEAK_MARGIN = 1.5  # calm VV/HH: the finite-range PO leak, widened
PERMITTIVITY_RTOL = 1e-12  # seawater
SIGMA_H_RTOL = 1e-12  # roughness: discrete sum of components
FFT_SIGMA_H_RTOL = 1e-9  # fft
TILE_POSITION_TOL_M = 1e-9  # ownership: tiles of the sea run on the no-sea run's tiles
MC_SEEDS, MC_TIMES, MC_SPACING_S, MC_FIRST_S = 32, 32, 29.0, 0.5  # montecarlo
MC_SE_MULTIPLE, MC_DETERMINISTIC = 4.0, 0.01  # montecarlo: |rho - rho_A| <= 4 SE + 0.01
MC_SLOPE_BIAS_MAX = 0.005  # montecarlo premise: slope-pattern bias inside the 0.01 allowance
MOTION_MARGIN, MOTION_FLOOR = 1.5, 1e-5  # motion: bound = 1.5 (first-order terms) + 1e-5
DROPOUT_MAX = 1e-2  # anchoring: sum |E_anchor - E_every|^2 / sum |E_every|^2
EXTENT_TOL_M = 1e-6  # extent: patch contains the rule rectangle
REFUSAL_EXIT = (1, 2)

# Discovery for every case: a grid (default node count) refined at sequence boundaries,
# facet seeds and the receiver's launches. The calm closed forms need the slivers small (calm).
DISCOVERY = {
    "grid": {"launch_nodes": 1 << 20, "refinement_levels": 4},
    "facet_seeds": {"rays": 4},
    "from_receiver": True,
}

# ---------------------------------------------------------------------------
# Hulls: closed solids in the mesh frame, waterline z = 0, the radar toward -y
# ---------------------------------------------------------------------------

WALL = {"width_m": 0.6, "thickness_m": 0.3, "draft_m": 0.4, "height_m": 0.6}
STEP = {
    "width_m": 0.6,
    "setback_m": 0.2,
    "depth_m": 0.5,
    "draft_m": 0.3,
    "deck_m": 0.3,
    "top_m": 0.9,
}
CORNER = {"arm_m": 0.6, "thickness_m": 0.05, "draft_m": 0.4, "height_m": 0.9}
CORNER_YAW_DEG = -135.0  # turns the opening (+x', +y') / sqrt 2 toward the radar (-y)
MC_WALL = {"width_m": 4.0, "thickness_m": 1.0, "draft_m": 1.0, "height_m": 1.0}
ANCHOR_WALL = {"width_m": 2.0, "thickness_m": 0.3, "draft_m": 1.0, "height_m": 1.5}
SUBMERGED_BOX = {"size_m": 6.0, "top_m": -1.0, "bottom_m": -2.0}
HIGH_CUBE = {
    "x_m": (-0.05, 0.05),
    "y_m": (0.1, 0.2),
    "z_m": (20.0, 20.1),
}  # extent: widens the patch


def wall_solid(width_m, thickness_m, draft_m, height_m) -> np.ndarray:
    """A box x in +-w/2, y in [0, t], z in [-d, h]; front face y = 0 split at the waterline."""
    breaks = ([-width_m / 2, width_m / 2], [0.0, thickness_m], [-draft_m, 0.0, height_m])
    return ref.grid_solid(breaks, {(0, 0, 0), (0, 0, 1)})


def step_solid(width_m, setback_m, depth_m, draft_m, deck_m, top_m) -> np.ndarray:
    """Lower block to the deck, superstructure from y = setback to the back, up to top."""
    breaks = (
        [-width_m / 2, width_m / 2],
        [0.0, setback_m, depth_m],
        [-draft_m, 0.0, deck_m, top_m],
    )
    filled = {(0, j, k) for j in (0, 1) for k in (0, 1)} | {(0, 1, 2)}
    return ref.grid_solid(breaks, filled)


def corner_solid(arm_m, thickness_m, draft_m, height_m) -> np.ndarray:
    """An L of two walls: inner faces y' = 0 (x' in [0, arm]) and x' = 0 (y' in [0, arm])."""
    breaks = ([-thickness_m, 0.0, arm_m], [-thickness_m, 0.0, arm_m], [-draft_m, 0.0, height_m])
    return ref.grid_solid(breaks, {(i, j, k) for i, j in ((0, 0), (1, 0), (0, 1)) for k in (0, 1)})


def submerged_solid(size_m, top_m, bottom_m) -> np.ndarray:
    """A block x in +-size/2, y in [0, size], z in [bottom, top]."""
    return ref.grid_solid(
        ([-size_m / 2, size_m / 2], [0.0, size_m], [bottom_m, top_m]), {(0, 0, 0)}
    )


def yaw_quaternion(degrees: float) -> tuple:
    """The (w, x, y, z) quaternion of a rotation by `degrees` about +z."""
    half = math.radians(degrees) / 2
    return (math.cos(half), 0.0, 0.0, math.sin(half))


@dataclass(frozen=True)
class Body:
    """One mesh model: its mesh-frame triangles (or a procedural source) and its pose."""

    name: str
    triangles: np.ndarray
    mesh_id: int
    yaw_deg: float = 0.0
    procedural: dict | None = None
    body_block: dict | None = None
    seakeeping_sea: str | None = None  # bind curf.simulation.platform.seakeeping to this sea model

    def scene_triangles(self) -> np.ndarray:
        """The body's triangles rotated by its yaw into the scene frame."""
        rotation = cs.rotation_matrix(yaw_quaternion(self.yaw_deg))
        return self.triangles @ rotation.T


BODIES = {
    "wall": lambda: Body("wall", wall_solid(**WALL), 1),
    "step": lambda: Body("step", step_solid(**STEP), 2),
    "corner": lambda: Body("corner", corner_solid(**CORNER), 3, CORNER_YAW_DEG),
    "mc_wall": lambda: Body("mc_wall", wall_solid(**MC_WALL), 4),
    "anchor_wall": lambda: Body("anchor_wall", wall_solid(**ANCHOR_WALL), 5),
    "submerged": lambda: Body("submerged", submerged_solid(**SUBMERGED_BOX), 6),
    "high_cube": lambda: Body(
        "high_cube", ref.grid_solid(tuple(HIGH_CUBE.values()), {(0, 0, 0)}), 8
    ),
    "open_plate": lambda: Body(
        "open_plate",
        np.array(cs.plate_triangles(0.6, 0.6, 1)),
        7,
        procedural={"shape": "plate", "width_m": 0.6, "height_m": 0.6, "subdivisions": 1},
    ),
}


def write_obj(triangles: np.ndarray, name: str) -> str:
    """Mesh-frame triangles as an OBJ with shared vertices (bitwise-equal welded); absolute path."""
    path = ROOT / MESH_DIRECTORY / f"{name}.obj"
    path.parent.mkdir(parents=True, exist_ok=True)
    index: dict[tuple, int] = {}
    faces = []
    for triangle in triangles:
        faces.append([index.setdefault(tuple(map(float, v)), len(index)) + 1 for v in triangle])
    lines = [f"# Generated by sea_cases.py ({name}); closed; do not edit."]
    lines += ["v " + " ".join(repr(c) for c in vertex) for vertex in index]
    lines += [f"f {a} {b} {c}" for a, b, c in faces]
    text = "\n".join(lines) + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return str(path)


# ---------------------------------------------------------------------------
# Seas
# ---------------------------------------------------------------------------


def components_model(rows=(), mean_level_m: float = 0.0) -> dict:
    """An curf.ocean_surface.components sea model with the given rows and mean level."""
    return {
        "type": COMPONENTS,
        "params": {
            "epoch_gps_ns": EPOCH_NS,
            "mean_level_m": float(mean_level_m),
            "components": list(rows),
        },
    }


CALM = components_model()

# roughness: sub-grid components only (k >= k_max = 2 pi rad/m): the mesh stays exactly flat, and
# sigma_h^2 = sum a^2 / 2. Amplitudes give x = k_r sigma_h sin(psi) = X_SUBGRID at 30 deg, 10 GHz.
SUBGRID_K = (7.0, 9.0, 12.0, 20.0)
SUBGRID_DIRECTIONS = (270.0, 300.0, 250.0, 0.0)
SUBGRID_PHASES = (0.3, 1.7, 4.1, 2.9)


def subgrid_rows(x: float) -> list[dict]:
    """Sub-grid component rows whose roughness gives k_r sigma_h sin(psi) = x at 30 deg."""
    sigma = x / (ref.wavenumber(CARRIER_HZ) * math.sin(math.radians(30.0)))
    amplitude = sigma * math.sqrt(2.0 / len(SUBGRID_K))
    return [
        {
            "amplitude_m": amplitude,
            "direction_deg": d,
            "angular_frequency_rad_s": math.sqrt(ref.G * k),
            "phase_rad": p,
        }
        for k, d, p in zip(SUBGRID_K, SUBGRID_DIRECTIONS, SUBGRID_PHASES, strict=True)
    ]


def sigma_h_of(rows) -> float:
    """sqrt(sum a^2/2) over [k_max, 1000 k_max) (the components' moment [5])."""
    total = 0.0
    for row in rows:
        k = row["angular_frequency_rad_s"] ** 2 / ref.G
        if K_MAX <= k < 1000 * K_MAX:
            total += row["amplitude_m"] ** 2 / 2
    return math.sqrt(total)


# / determinism: one regular wave toward the radar, T = 4 s, a = 0.05 m.
REGULAR = {
    "amplitude_m": 0.05,
    "direction_deg": 270.0,
    "angular_frequency_rad_s": math.pi / 2,
    "phase_rad": 0.3,
}
MOTION_UPDATE_S = 0.08  # T / 50
MOTION_ANCHOR_S = 0.25
MOTION_TIMES = tuple(0.0137 + 0.0613 * p for p in range(16))

# ownership: a steep regular wave (a k = 1; mesh chords near 43 deg at 0.5 m) over a submerged box.
STEEP = {
    "amplitude_m": 0.4,
    "direction_deg": 90.0,
    "angular_frequency_rad_s": math.sqrt(ref.G * 2.5),
    "phase_rad": 0.0,
}

# montecarlo: Gaussian component seas (explicit, so the ensemble is exactly known).
MC_SEA = ref.ComponentSea.jonswap(
    10.0,
    3.3,
    75.0,
    270.0,
    (0.6 * 2 * math.pi / 10, 3.0 * 2 * math.pi / 10),
    256,
    16,
    20261106 + 200,
)
MC_TIMES_S = tuple(MC_FIRST_S + MC_SPACING_S * p for p in range(MC_TIMES))
MC_CASES = {
    # name: (carrier Hz, x_res, polarization)
    "x05-X-hh": (9.6e9, 0.5, "hh"),
    "x10-C-vv": (5.4e9, 1.0, "vv"),
}

# anchoring: a sea-state-3 component sea resolved up to k_max (Hs 0.85 m, Tp 5 s), toward the radar.
ANCHOR_SEA = ref.ComponentSea.jonswap(
    5.0, 3.3, 10.0, 270.0, (0.5 * 2 * math.pi / 5, 5.0 * 2 * math.pi / 5), 64, 16, 20261106 + 300
).scaled((0.85 / 4) ** 2)
ANCHOR_TIMES = tuple(0.0041 + 0.0073 * p for p in range(16))
ANCHOR_MAX_S = 2 * math.pi / math.sqrt(ref.G * K_MAX) / 40  # T_min / 40


def fft_model(seed: int = 7) -> dict:
    """The FFT sea model with the given seed."""
    return {
        "type": FFT_SEA,
        "params": {
            "epoch_gps_ns": EPOCH_NS,
            "seed": seed,
            "sea_state": 3,
            "direction_deg": 270.0,
            "current_mps": [0.0, 0.0],
            "choppiness": 1.0,
            "mean_level_m": 0.0,
            "overrides": {},
            "region": {"center_m": [0.0, 0.0], "extent_m": [128.0, 128.0], "spacing_m": 0.25},
            "cascade": [],
            "second_order": {"enabled": False, "rank": 8},
        },
    }


# ---------------------------------------------------------------------------
# Cases and configs
# ---------------------------------------------------------------------------

CALM_TIMES = (0.0, 0.001, 0.002, 0.003)


@dataclass
class Case:
    """One pipeline run of scene_sbr."""

    bodies: tuple  # BODIES keys
    grazing_deg: float
    sea: dict | None  # the sea model, or None (no surface slot)
    polarization: str = "hh"
    times: tuple = CALM_TIMES
    tx_per_block: int = 2
    carrier_hz: float = CARRIER_HZ
    max_bounces: int = 2
    max_paths: int = 4096
    max_tile_m: float = 0.15
    discovery: dict = field(default_factory=lambda: copy.deepcopy(DISCOVERY))
    surface_patch: dict | None = None
    anchor_max_s: float | None = None
    diagnostics: bool | None = None
    second_sea: dict | None = None
    seakeeping: bool = False  # the first body rides curf.simulation.platform.seakeeping on the sea
    seakeeping_sea: str = SEA_MODEL
    device_budget_bytes: int = 2 << 30

    def radar_m(self) -> np.ndarray:
        """The radar position: RANGE_M from the origin at the grazing angle, in x = 0."""
        psi = math.radians(self.grazing_deg)
        return RANGE_M * np.array([0.0, -math.cos(psi), math.sin(psi)])


def isotropic() -> dict:
    """A unit-gain isotropic antenna model."""
    return {"type": "curf.simulation.antenna.isotropic", "params": {"power_gain": 1}}


def seakeeping_ship() -> "seakeeping_tests.Ship":
    """The full Wigley hull ship of the seakeeping checks, at the origin."""
    return seakeeping_tests.Ship(
        "mixed_ship", seakeeping_tests.hull("wigley_full"), 0.0, 0.0, position_xy_m=(0.0, 0.0)
    )


def build_config(case: Case) -> dict:
    """pd-polarized with isotropic antennas, a static radar and scene_sbr over the case's hulls."""
    source = cs.load_config(km.POLARIZED)
    source["models"]["tx_pattern"] = isotropic()
    source["models"]["rx_pattern"] = isotropic()
    config = cs.build_dihedral_variant(source, "sbr")
    models = config["models"]
    del models[cs.MESH_MODEL], models[cs.MESH_MOTION_MODEL]
    timing = models["timing"]["params"]
    timing.pop("nominal_rx_jones", None)
    timing["pulse_times_s"] = [float(t) for t in case.times]
    timing["transmission_ids"] = [7_000_000_001 + 11 * k for k in range(len(case.times))]
    timing["carrier_hz"] = float(case.carrier_hz)
    timing["sample_count"] = 256
    timing["axis0"] = 2.0 * (RANGE_M - 200.0) / C
    models["platform"] = {
        "type": "curf.simulation.platform.linear",
        "params": {
            "entity_id": 7,
            "reference_epoch_gps_ns": EPOCH_NS,
            "position_m": [float(v) for v in case.radar_m()],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "attitude": [1.0, 0.0, 0.0, 0.0],
        },
    }
    meshes, columns = [], 0
    for index, key in enumerate(case.bodies):
        body = BODIES[key]()
        mesh, motion = f"body_{body.name}", f"body_{body.name}_motion"
        source_block = (
            {"procedural": body.procedural}
            if body.procedural
            else {"obj": write_obj(body.triangles, body.name)}
        )
        params = {"epoch_gps_ns": EPOCH_NS, "mesh": {**source_block, "id": body.mesh_id}}
        if case.seakeeping and index == 0:
            ship = seakeeping_ship()
            params["body"] = {"rotation_center_m": [float(v) for v in ship.hull.cg_m]}
            models[motion] = {
                "type": SEAKEEPING,
                "models": {
                    "base": f"{motion}_base",
                    "sea": case.seakeeping_sea,
                    "timeline": "timing",
                },
                "params": ship.params(301, None),
            }
            models[f"{motion}_base"] = ship.base_model(1301)
        else:
            models[motion] = sbr_tests.linear_motion(
                201 + index, (0.0, 0.0, 0.0), attitude=yaw_quaternion(body.yaw_deg)
            )
        models[mesh] = {
            "type": "curf.complex_scene.mesh",
            "models": {"kinematics": [motion]},
            "params": params,
        }
        meshes.append(mesh)
        columns += cs.midpoint_split_bound(list(body.triangles), case.max_tile_m)
    slots = {"meshes": meshes, "timeline": "timing", "platform": "platform"}
    if case.sea is not None:
        models[SEA_MODEL] = copy.deepcopy(case.sea)
        slots["surface"] = SEA_MODEL
    if case.second_sea is not None:
        models[SEA_MODEL_B] = copy.deepcopy(case.second_sea)
    params = {
        "polarization": case.polarization,
        "max_tile_m": case.max_tile_m,
        "shadowing": True,
        "max_bounces": case.max_bounces,
        "max_paths_per_row": case.max_paths,
        "discovery": copy.deepcopy(case.discovery),
    }
    if case.anchor_max_s is not None:
        params["anchor_max_s"] = float(case.anchor_max_s)
    if case.surface_patch is not None:
        params["surface_patch"] = copy.deepcopy(case.surface_patch)
    if case.diagnostics is not None:
        params["diagnostics"] = bool(case.diagnostics)
    models[cs.MECHANISM_MODEL] = {"type": SCENE_SBR, "models": slots, "params": params}
    execution = config["execution"]
    template = execution["blocks"][0]
    count = len(case.times)
    assert count % case.tx_per_block == 0
    execution["blocks"] = [
        {
            **template,
            "block_index": b,
            "window_begin": b * case.tx_per_block,
            "window_count": case.tx_per_block,
            "epoch_gps_ns": EPOCH_NS,
        }
        for b in range(count // case.tx_per_block)
    ]
    execution["memory_plan"] = {
        "pulses_per_block": case.tx_per_block,
        "maximum_windows": case.tx_per_block,
    }
    rows = case.tx_per_block * (columns + case.max_paths)
    limits = execution["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], rows)
    limits["max_paths"] = max(limits["max_paths"], rows)
    limits["max_bytes"] = max(limits["max_bytes"], case.device_budget_bytes)
    execution["device_budget_bytes"] = max(
        execution["device_budget_bytes"], case.device_budget_bytes
    )
    for budget in ("pinned_budget_bytes", "host_budget_bytes"):
        execution[budget] = max(execution[budget], 256 << 20)
    bound = cs.bound_models(config)
    config["models"] = {name: model for name, model in config["models"].items() if name in bound}
    return config


def write_config(config: dict, name: str) -> str:
    """Write the config under CONFIG_DIRECTORY/name and return its repository-relative path."""
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by sea_cases.py from pd-polarized.yaml; do not edit.\n"
    body = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False, default_flow_style=False)
    (ROOT / path).write_text(header + body)
    return str(path)


def calm(bodies, grazing, polarization, **extra) -> Case:
    """A calm-sea case of the given bodies, grazing angle and polarization."""
    has_corner = "corner" in bodies
    max_bounces = 3 if has_corner else 2
    max_paths = 8192 if has_corner else 4096
    if has_corner:
        # The three-bounce corner plan with two windows can exceed 2 GiB.
        extra.setdefault("device_budget_bytes", (2 << 30) + (64 << 20))
    return Case(
        tuple(bodies),
        grazing,
        CALM,
        polarization,
        max_bounces=max_bounces,
        max_paths=max_paths,
        **extra,
    )


def build_runs() -> dict:
    """Every named case of the sea checks."""
    runs = {}
    for shape in ("wall", "step", "corner"):
        for grazing in (30, 10):
            for pol in ("hh", "vv"):
                runs[f"{shape}-{grazing}-{pol}"] = calm([shape], grazing, pol)
    for grazing in (30, 10):
        runs[f"wall-{grazing}-nosea"] = replace(calm(["wall"], grazing, "hh"), sea=None)
    runs["wall-30-hh-diagnostics"] = calm(["wall"], 30, "hh", diagnostics=True)
    runs["wall-30-hh-t5s30"] = calm(
        ["wall"],
        30,
        "hh",
        diagnostics=True,
        surface_patch={"sea_temperature_c": 5.0, "salinity_psu": 30.0},
    )
    for name, x, model, grazing in (
        ("rough-x05-default", 0.5, None, 30),
        ("rough-x05-ament", 0.5, "ament", 30),
        ("rough-x10-mb", 1.0, "miller_brown", 30),
        ("rough-x10-ament", 1.0, "ament", 30),
        ("rough10-x05-mb", 0.5, "miller_brown", 10),
    ):
        patch = None if model is None else {"roughness": model}
        runs[name] = replace(
            calm(["wall"], grazing, "hh"),
            sea=components_model(subgrid_rows(x)),
            surface_patch=patch,
            diagnostics=True if model is None else None,
        )
    motion = Case(
        ("wall",),
        30,
        components_model([REGULAR]),
        times=MOTION_TIMES,
        tx_per_block=4,
        anchor_max_s=MOTION_ANCHOR_S,
        surface_patch={"update_s": MOTION_UPDATE_S},
    )
    runs["motion-linear"] = motion
    runs["motion-every-pulse"] = replace(
        motion, surface_patch={"update_s": MOTION_UPDATE_S, "sample_every_pulse": True}
    )
    runs["motion-linear-repeat"] = motion
    runs["motion-linear-tx2"] = replace(motion, tx_per_block=2)
    runs["motion-linear-tx8"] = replace(motion, tx_per_block=8)
    anchoring = Case(
        ("anchor_wall",),
        10,
        components_model(ANCHOR_SEA.realization(20261106 + 301)),
        times=ANCHOR_TIMES,
        tx_per_block=4,
        max_paths=1 << 15,
        max_tile_m=0.5,
        anchor_max_s=ANCHOR_MAX_S,
        surface_patch={"sample_every_pulse": True},
        diagnostics=True,
    )
    runs["anchoring-anchor-max"] = anchoring
    every = copy.deepcopy(DISCOVERY)
    every["anchors"] = len(ANCHOR_TIMES)
    runs["anchoring-every-pulse"] = replace(anchoring, discovery=every, diagnostics=None)
    extent = replace(anchoring, times=ANCHOR_TIMES[:8], diagnostics=True, max_paths=1 << 16)
    runs["extent-wall"] = extent
    runs["extent-reference"] = replace(extent, bodies=("anchor_wall", "high_cube"))
    submerged = Case(
        ("submerged",), 60, components_model([STEEP]), max_tile_m=1.0, diagnostics=True
    )
    runs["submerged-steep"] = submerged
    runs["submerged-nosea"] = replace(submerged, sea=None, diagnostics=None)
    runs["fft-smoke"] = replace(
        calm(["wall"], 30, "hh"), sea=fft_model(), diagnostics=True, max_paths=1 << 15
    )
    runs["extent-cap-control"] = calm(["wall"], 10, "hh", surface_patch={"max_extent_m": 50.0})
    runs["two-seas-control"] = Case(("wall",), 30, components_model([REGULAR]), seakeeping=True)
    return runs


def build_refusals() -> dict:
    """name -> (Case, stderr pattern)."""
    return {
        "open-hull": (calm(["open_plate"], 30, "hh"), r"open[ _-]?edge|not closed|closed"),
        "extent-cap": (
            calm(["wall"], 10, "hh", surface_patch={"max_extent_m": 2.0}),
            r"max_extent_m|extent",
        ),
        "two-seas": (
            Case(
                ("wall",),
                30,
                components_model([REGULAR]),
                seakeeping=True,
                seakeeping_sea=SEA_MODEL_B,
                second_sea=components_model([{**REGULAR, "phase_rad": 1.3}]),
            ),
            # names the sea and says there are two, or that they differ (not "not supported")
            r"\b(two|different|differs?|mix\w*|same|single|one)\b[^\n]*\bseas?\b"
            r"|\bseas?\b[^\n]*\b(two|different|differs?|mix\w*|same|single|one)\b",
        ),
    }


RUNS = build_runs()
REFUSALS = build_refusals()


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


@dataclass
class Rows:
    """Every written TX row: times, radar, carrier, carriers [T, N] (scene frame)."""

    time_s: np.ndarray
    tx_m: np.ndarray
    carrier_hz: np.ndarray
    position_m: np.ndarray  # [T, N, 3]
    velocity_mps: np.ndarray  # [T, N, 3]
    amplitude: np.ndarray  # [T, N] scattering amplitude, sqrt(m^2)
    raw: np.ndarray  # [T, N] the written complex64 (bitwise checks)
    order: np.ndarray  # [T, N] bounce_order label of the row's block
    instance: np.ndarray  # [T, N]

    @property
    def columns(self) -> int:
        """The number of carriers per row."""
        return self.amplitude.shape[1]

    def paths(self, row: int) -> np.ndarray:
        """Mask of the row's nonzero carriers of bounce order 2 or more."""
        return (self.order[row] >= 2) & (self.amplitude[row] != 0)

    def ranges_m(self, row: int) -> np.ndarray:
        """Distances from the row's radar to its carriers."""
        return np.linalg.norm(self.position_m[row] - self.tx_m[row], axis=1)


def read_rows(run) -> Rows:
    """Read every written TX row of the run."""
    parts = {k: [] for k in ("time", "tx", "hz", "pos", "vel", "amp", "raw", "order", "inst")}
    for block in cs.written_blocks(run):

        def field_(name, record="carrier", block=block):
            return cs.written_carrier_field(run, block, name, record)

        times = field_("tx_TxTime", "pulse")
        raw = field_("amplitude")[..., 0]
        hz = field_("tx_carrier_hz", "pulse").astype(float)
        aperture = C / hz / math.sqrt(4 * math.pi)
        parts["time"].append(times)
        parts["tx"].append(field_("tx_TxPos", "pulse"))
        parts["hz"].append(hz)
        parts["pos"].append(field_("entry_pos") + field_("anchor"))
        parts["vel"].append(field_("velocity").astype(np.float64))
        parts["raw"].append(raw)
        parts["amp"].append(raw.astype(np.complex128) / aperture[:, None])
        order, instance = field_("bounce_order").reshape(-1), field_("instance_id").reshape(-1)
        parts["order"].append(np.broadcast_to(order, raw.shape))
        parts["inst"].append(np.broadcast_to(instance, raw.shape))
    return Rows(
        *(np.concatenate(parts[k]) for k in ("time", "tx", "hz")),
        np.concatenate(parts["pos"]).reshape(len(np.concatenate(parts["time"])), -1, 3),
        np.concatenate(parts["vel"]).reshape(len(np.concatenate(parts["time"])), -1, 3),
        *(np.concatenate(parts[k]) for k in ("amp", "raw", "order", "inst")),
    )


def sea_records(run) -> list[dict]:
    """The scene_sbr diagnostics records that carry the sea keys."""
    return [r for r in sbr_tests.diagnostics_records(run) if "surface_permittivity" in r]


def one_sea_record(run) -> dict:
    """The run's single scene_sbr diagnostics record with the sea keys."""
    records = sea_records(run)
    assert len(records) == 1, f"expected one diagnostics record with the sea keys, found {records}"
    return records[0]


# ---------------------------------------------------------------------------
# Image-theory classes of the calm cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetroClass:
    """A family of retro paths with one length L (image theory) and one closed-form field."""

    name: str
    half_length_m: float
    faces: tuple  # the reflection sequence (any order; the factor is order-independent here)
    aperture_m2: float


def grazing_rad(case: Case) -> float:
    """The case's grazing angle in radians."""
    return math.radians(case.grazing_deg)


def look_direction(case: Case) -> np.ndarray:
    """The unit direction from the radar toward the origin."""
    return ref.unit(-case.radar_m())


def calm_classes(shape: str, case: Case) -> list[RetroClass]:
    """The retro-reflection classes of a body shape over the calm sea."""
    radar, psi = case.radar_m(), grazing_rad(case)
    x_axis = (1.0, 0.0, 0.0)
    front = ("pec", (0.0, -1.0, 0.0))
    if shape == "wall":
        return [
            RetroClass(
                "wall-sea",
                ref.line_distance(radar, (0, 0, 0), x_axis),
                (front, ("sea", None)),
                ref.wall_aperture(WALL["width_m"], WALL["height_m"], psi),
            )
        ]
    if shape == "step":
        apertures = ref.step_apertures(
            STEP["width_m"], STEP["deck_m"], STEP["top_m"], STEP["setback_m"], psi
        )
        setback, deck = STEP["setback_m"], STEP["deck_m"]
        return [
            RetroClass(
                "f1-sea",
                ref.line_distance(radar, (0, 0, 0), x_axis),
                (front, ("sea", None)),
                apertures["f1_sea"],
            ),
            RetroClass(
                "f2-sea",
                ref.line_distance(radar, (0, setback, 0), x_axis),
                (front, ("sea", None)),
                apertures["f2_sea"],
            ),
            RetroClass(
                "f2-deck",
                ref.line_distance(radar, (0, setback, deck), x_axis),
                (front, ("pec", (0.0, 0.0, 1.0))),
                apertures["f2_deck"],
            ),
        ]
    assert shape == "corner"
    rotation = cs.rotation_matrix(yaw_quaternion(CORNER_YAW_DEG))
    wall_a, wall_b = rotation @ np.array([0.0, 1.0, 0.0]), rotation @ np.array([1.0, 0.0, 0.0])
    return [
        RetroClass(
            "corner-sea",
            float(np.linalg.norm(radar)),
            (("pec", tuple(wall_a)), ("pec", tuple(wall_b)), ("sea", None)),
            ref.corner_aperture(CORNER["arm_m"], CORNER["height_m"], psi),
        )
    ]


def class_factor(klass: RetroClass, case: Case, eps: complex | None = None) -> dict:
    """{hh, vv} factor of a class at the fold's grazing angle (sequence_factor)."""
    eps = ref.sea_water_permittivity(case.carrier_hz) if eps is None else eps
    gamma_h, gamma_v = ref.fresnel(eps, grazing_rad(case))
    return ref.sequence_factor(look_direction(case), klass.faces, gamma_h, gamma_v)


def class_reference(klass: RetroClass, case: Case) -> complex:
    """S = factor sqrt(4 pi) A / lambda (the complex_scene normalization)."""
    wavelength = C / case.carrier_hz
    return (
        class_factor(klass, case)[case.polarization]
        * math.sqrt(4 * math.pi)
        * klass.aperture_m2
        / wavelength
    )


def class_members(rows: Rows, row: int, classes) -> dict:
    """Lit path columns of a row by class: |range - L/2| <= PATH_RANGE_TOL_M; key None = none."""
    lit = np.flatnonzero(rows.paths(row))
    ranges = rows.ranges_m(row)[lit]
    out = {k.name: [] for k in classes} | {None: []}
    for column, distance in zip(lit, ranges, strict=True):
        hits = [k.name for k in classes if abs(distance - k.half_length_m) <= PATH_RANGE_TOL_M]
        assert len(hits) <= 1, (column, hits)
        out[hits[0] if hits else None].append(int(column))
    return out


def class_field(rows: Rows, row: int, columns, half_length_m: float) -> complex:
    """sum S_i exp(-j 2 k (|e_i - r| - L/2)): the class's coherent field at the radar."""
    if not columns:
        return 0j
    k = ref.wavenumber(rows.carrier_hz[row])
    ranges = rows.ranges_m(row)[columns]
    return complex(
        np.sum(rows.amplitude[row, columns] * np.exp(-2j * k * (ranges - half_length_m)))
    )


def row_field(rows: Rows, row: int) -> complex:
    """sum over the row's lit path carriers of S exp(-j 2 k |e - r|)."""
    columns = np.flatnonzero(rows.paths(row))
    k = ref.wavenumber(rows.carrier_hz[row])
    return complex(
        np.sum(rows.amplitude[row, columns] * np.exp(-2j * k * rows.ranges_m(row)[columns]))
    )


# ---------------------------------------------------------------------------
# Grazing spread of the sea points and the per-carrier ratio tolerance
# ---------------------------------------------------------------------------


def sea_region(shape: str, case: Case) -> np.ndarray:
    """Corners of the region holding every retro sea bounce (scene frame, z = 0)."""
    psi = grazing_rad(case)
    if shape in ("wall", "mc_wall", "anchor_wall"):
        dims = {"wall": WALL, "mc_wall": MC_WALL, "anchor_wall": ANCHOR_WALL}[shape]
        half, reach = dims["width_m"] / 2, dims["height_m"] / math.tan(psi)
        return np.array([[-half, -reach, 0], [half, -reach, 0], [-half, 0, 0], [half, 0, 0]])
    if shape == "step":
        half, reach = STEP["width_m"] / 2, STEP["top_m"] / math.tan(psi)
        return np.array([[-half, -reach, 0], [half, -reach, 0], [-half, 0, 0], [half, 0, 0]])
    half = math.sqrt(2.0) * CORNER["arm_m"] / 2
    reach = CORNER["height_m"] / math.tan(psi)
    return np.array(
        [[-half, -reach - half, 0], [half, -reach - half, 0], [-half, 0, 0], [half, 0, 0]]
    )


def grazing_spread_rad(shape: str, case: Case) -> float:
    """The spread of grazing angles over the shape's sea region, with SPREAD_MARGIN."""
    radar, psi0 = case.radar_m(), grazing_rad(case)
    psi = [
        math.asin((radar[2] - p[2]) / np.linalg.norm(radar - p)) for p in sea_region(shape, case)
    ]
    return SPREAD_MARGIN * max(abs(p - psi0) for p in psi)


def ratio_tolerance(function, psi0: float, spread: float) -> float:
    """max |f(psi) - f(psi0)| over psi0 +- spread, plus RATIO_FLOOR |f(psi0)|."""
    grid = np.linspace(psi0 - spread, psi0 + spread, 201)
    values = np.array([function(p) for p in grid])
    center = function(psi0)
    return float(np.max(np.abs(values - center)) + RATIO_FLOOR * abs(center))


def assert_slot_ratios(
    rows_a: Rows, rows_b: Rows, classes, expected: dict, tolerance: dict, label: str
):
    """Per lit path column of the expected classes: b / a within tolerance; lit sets equal.

    Discovery depends on the geometry only, so both runs hold the same candidate in each slot.
    expected/tolerance: class name -> value (class membership from rows_a's ranges).
    """
    assert rows_a.columns == rows_b.columns, (rows_a.columns, rows_b.columns)
    worst, checked = 0.0, 0
    for row in range(len(rows_a.time_s)):
        np.testing.assert_array_equal(rows_a.paths(row), rows_b.paths(row))
        for name, columns in class_members(rows_a, row, classes).items():
            if name not in expected or not columns:
                continue
            ratio = rows_b.amplitude[row, columns] / rows_a.amplitude[row, columns]
            error = float(np.max(np.abs(ratio - expected[name])))
            worst = max(worst, error / tolerance[name])
            checked += len(columns)
    print(f"{label}: {checked} carriers, worst ratio error {worst:.3f} x tolerance")
    assert checked > 0 and worst <= 1.0


# ---------------------------------------------------------------------------
# Extent rule and the diagnostics patches
# ---------------------------------------------------------------------------


def specular_rectangle(body_keys, case: Case) -> tuple:
    """(x0, y0, x1, y1): the calm-sea specular reach, footprint + z_top / tan(psi) toward the radar.

    Every point of a hull at height z above a flat sea has its radar-sea-point specular point on
    the horizontal ray toward the radar at z / tan(psi) (image theory). Any patch
    that keeps every calm-sea specular point contains this rectangle, whatever its own extent
    formula and margins (implementation-defined).
    """
    triangles = np.concatenate([BODIES[k]().scene_triangles() for k in body_keys])
    lo, hi = triangles.reshape(-1, 3).min(0), triangles.reshape(-1, 3).max(0)
    reach = max(hi[2], 0.0) / math.tan(grazing_rad(case))
    return (lo[0], lo[1] - reach, hi[0], hi[1])


def patch_rectangles(record: dict) -> list[tuple]:
    """surface_patches entries as (anchor, x0, y0, x1, y1)."""
    out = []
    for patch in record["surface_patches"]:
        out.append(
            (
                int(patch["anchor"]),
                *patch["x_m"][:1],
                patch["y_m"][0],
                patch["x_m"][1],
                patch["y_m"][1],
            )
        )
    return out


def assert_patch_contains(record: dict, rule: tuple, label: str) -> None:
    """Assert each anchor's surface patches contain the rule rectangle within EXTENT_TOL_M."""
    patches = patch_rectangles(record)
    assert patches, f"{label}: no surface_patches"
    for anchor in sorted({p[0] for p in patches}):
        mine = [p[1:] for p in patches if p[0] == anchor]
        ok = any(
            p[0] <= rule[0] + EXTENT_TOL_M
            and p[1] <= rule[1] + EXTENT_TOL_M
            and p[2] >= rule[2] - EXTENT_TOL_M
            and p[3] >= rule[3] - EXTENT_TOL_M
            for p in mine
        )
        sides = [(p[2] - p[0], p[3] - p[1]) for p in mine]
        print(
            f"{label}: anchor {anchor}: patches {np.round(mine, 3).tolist()} "
            f"sides {np.round(sides, 3).tolist()}; rule {np.round(rule, 3).tolist()}"
        )
        assert ok, f"{label}: anchor {anchor} patch does not contain the rule rectangle"


# ---------------------------------------------------------------------------
# Independent ray counting for the apertures (setup)
# ---------------------------------------------------------------------------


def trace_apertures(
    rectangles: list, look, cell_m: float, extent: tuple, max_bounces: int = 4
) -> dict:
    """Count retro rays of a grid of parallel rays along `look`.

    The rays are cell_m apart over `extent` (the plane through the origin normal to look:
    (u0, u1, v0, v1) on its H and V axes). Rectangles are
    (name, origin, axis_u, half_u, axis_v, half_v, normal); "sea" is the plane z = 0 (any point).
    Returns {sorted tuple of face names: aperture m^2} for rays that leave along -look.
    """
    look = ref.unit(look)
    h, v = ref.radar_basis(look)
    us = np.arange(extent[0] + cell_m / 2, extent[1], cell_m)
    vs = np.arange(extent[2] + cell_m / 2, extent[3], cell_m)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    origin = (uu.ravel()[:, None] * h + vv.ravel()[:, None] * v) - 1000.0 * look
    direction = np.broadcast_to(look, origin.shape).copy()
    names = [r[0] for r in rectangles] + ["sea"]
    sequence = np.full((origin.shape[0], max_bounces), -1, dtype=int)
    alive = np.ones(origin.shape[0], dtype=bool)
    last = np.full(origin.shape[0], -1)
    for bounce in range(max_bounces):
        best_t = np.full(origin.shape[0], np.inf)
        best = np.full(origin.shape[0], -1)
        for index, (_, center, axis_u, half_u, axis_v, half_v, normal) in enumerate(rectangles):
            denominator = direction @ np.asarray(normal)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((np.asarray(center) - origin) @ np.asarray(normal)) / denominator
            point = origin + t[:, None] * direction
            local = point - np.asarray(center)
            inside = (np.abs(local @ np.asarray(axis_u)) <= half_u) & (
                np.abs(local @ np.asarray(axis_v)) <= half_v
            )
            hit = alive & (denominator < 0) & (t > 1e-9) & inside & (last != index) & (t < best_t)
            best_t[hit], best[hit] = t[hit], index
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -origin[:, 2] / direction[:, 2]
        sea = len(rectangles)
        hit = alive & (direction[:, 2] < 0) & (t > 1e-9) & (last != sea) & (t < best_t)
        best_t[hit], best[hit] = t[hit], sea
        moving = alive & (best >= 0)
        alive &= moving
        if not np.any(alive):
            break
        normal = np.array(
            [
                (r[6] if i < len(rectangles) else (0.0, 0.0, 1.0))
                for i, r in enumerate([*rectangles, None])
            ],
            dtype=float,
        )[best[alive]]
        origin[alive] = origin[alive] + best_t[alive][:, None] * direction[alive]
        direction[alive] = (
            direction[alive] - 2 * np.einsum("ij,ij->i", direction[alive], normal)[:, None] * normal
        )
        sequence[alive, bounce] = best[alive]
        last = np.where(alive, best, last)
    retro = np.all(np.abs(direction + look) < 1e-9, axis=1) & (sequence[:, 0] >= 0)
    out: dict = {}
    for seq in sequence[retro]:
        key = tuple(sorted(names[i] for i in seq if i >= 0))
        out[key] = out.get(key, 0.0) + cell_m * cell_m
    return out


def rectangles_of(shape: str) -> list:
    """The faces that can take part in retro paths, as rectangles (scene frame)."""
    if shape == "wall":
        w, h = WALL["width_m"], WALL["height_m"]
        return [("front", (0, 0, h / 2), (1, 0, 0), w / 2, (0, 0, 1), h / 2, (0, -1, 0))]
    if shape == "step":
        w, s, deck, top, depth = (
            STEP["width_m"],
            STEP["setback_m"],
            STEP["deck_m"],
            STEP["top_m"],
            STEP["depth_m"],
        )
        return [
            ("f1", (0, 0, deck / 2), (1, 0, 0), w / 2, (0, 0, 1), deck / 2, (0, -1, 0)),
            ("deck", (0, s / 2, deck), (1, 0, 0), w / 2, (0, 1, 0), s / 2, (0, 0, 1)),
            (
                "f2",
                (0, s, (deck + top) / 2),
                (1, 0, 0),
                w / 2,
                (0, 0, 1),
                (top - deck) / 2,
                (0, -1, 0),
            ),
            (
                "top",
                (0, (s + depth) / 2, top),
                (1, 0, 0),
                w / 2,
                (0, 1, 0),
                (depth - s) / 2,
                (0, 0, 1),
            ),
        ]
    rotation = cs.rotation_matrix(yaw_quaternion(CORNER_YAW_DEG))
    arm, h = CORNER["arm_m"], CORNER["height_m"]
    a_center = rotation @ np.array([arm / 2, 0, h / 2])
    b_center = rotation @ np.array([0, arm / 2, h / 2])
    return [
        (
            "a",
            tuple(a_center),
            tuple(rotation @ [1, 0, 0]),
            arm / 2,
            (0, 0, 1),
            h / 2,
            tuple(rotation @ [0, 1, 0]),
        ),
        (
            "b",
            tuple(b_center),
            tuple(rotation @ [0, 1, 0]),
            arm / 2,
            (0, 0, 1),
            h / 2,
            tuple(rotation @ [1, 0, 0]),
        ),
    ]


TRACED_CLASS = {
    ("wall", ("front", "sea")): "wall-sea",
    ("step", ("f1", "sea")): "f1-sea",
    ("step", ("f2", "sea")): "f2-sea",
    ("step", ("deck", "f2")): "f2-deck",
    ("corner", ("a", "b", "sea")): "corner-sea",
}


# ---------------------------------------------------------------------------
# Finite-range PO leak of the VV/HH ratio
# ---------------------------------------------------------------------------

LEAK_LATERAL = 5  # samples across the 0.6 m width
LEAK_ALONG = 9  # samples along the exit region, ends included


def class_exit_regions(shape: str, name: str, case: Case) -> list:
    """[(face sequence, exit points)] of a class: every order and its lit exit region.

    Faces are sea_reference tuples (kind, outward normal, point); exit points sample the region
    where the class's carriers exit (lit heights of calm_classes; sea points from the strip).
    """
    tan_psi = math.tan(grazing_rad(case))
    sea = ("sea", None, (0.0, 0.0, 0.0))
    across = np.linspace(-0.3, 0.3, LEAK_LATERAL)

    def along(lo, hi):
        return np.linspace(lo + 1e-3, hi, LEAK_ALONG)

    def vertical(y, z_lo, z_hi):
        return [np.array([x, y, z]) for x in across for z in along(z_lo, z_hi)]

    def horizontal(z, y_hi, y_lo):
        return [np.array([x, y_hi - w, z]) for x in across for w in along(0.0, y_hi - y_lo)]

    if shape == "wall":
        wall = ("pec", (0.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        h = WALL["height_m"]
        return [
            ((sea, wall), vertical(0.0, 0.0, h)),
            ((wall, sea), horizontal(0.0, 0.0, -h / tan_psi)),
        ]
    if shape == "step":
        s, deck, top = STEP["setback_m"], STEP["deck_m"], STEP["top_m"]
        f1 = ("pec", (0.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        f2 = ("pec", (0.0, -1.0, 0.0), (0.0, s, 0.0))
        deck_face = ("pec", (0.0, 0.0, 1.0), (0.0, 0.0, deck))
        band = deck + s * tan_psi  # top of F2's deck-lit band
        return {
            "f1-sea": [
                ((sea, f1), vertical(0.0, 0.0, deck)),
                ((f1, sea), horizontal(0.0, 0.0, -deck / tan_psi)),
            ],
            "f2-sea": [
                ((sea, f2), vertical(s, band, top)),
                ((f2, sea), horizontal(0.0, s - band / tan_psi, s - top / tan_psi)),
            ],
            "f2-deck": [
                ((deck_face, f2), vertical(s, deck, band)),
                ((f2, deck_face), horizontal(deck, s, 0.0)),
            ],
        }[name]
    rotation = cs.rotation_matrix(yaw_quaternion(CORNER_YAW_DEG))
    faces = {
        "A": ("pec", tuple(rotation @ [0.0, 1.0, 0.0]), (0.0, 0.0, 0.0)),
        "B": ("pec", tuple(rotation @ [1.0, 0.0, 0.0]), (0.0, 0.0, 0.0)),
        "S": sea,
    }
    tangent = {"A": rotation @ [1.0, 0.0, 0.0], "B": rotation @ [0.0, 1.0, 0.0]}
    arm, height = CORNER["arm_m"], CORNER["height_m"]
    half = math.sqrt(2.0) * arm / 2
    regions = []
    for order in ("SAB", "SBA", "ASB", "BSA", "ABS", "BAS"):
        exit_ = order[-1]
        if exit_ == "S":
            points = [
                np.array([u, -w, 0.0])
                for u in np.linspace(-half, half, LEAK_LATERAL)
                for w in along(0.0, height / tan_psi + half)
            ]
        else:
            points = [
                a * tangent[exit_] + np.array([0.0, 0.0, z])
                for a in along(0.0, arm)
                for z in along(0.0, height)
            ]
        regions.append((tuple(faces[k] for k in order), points))
    return regions


def finite_range_leak(shape: str, name: str, case: Case) -> dict:
    """The class's PO leak: max over valid exit points of |r_radar / r_specular - 1| (FP64 PO).

    A finite range turns the direction toward the radar from an exit point off its specular
    exit direction by about 2 d / R (d the point's offset from the class's fold line or corner).
    PO radiates the projection of the exit currents transverse to that direction, so the part of
    the current along the specular direction (TM only, |J| sin(theta) for a PEC face) leaks
    into the received field: relative 2 d sin(theta) / R for a PEC exit face (theta the incidence
    angle there); a sea exit carries the incident field's current too and leaks more relative to
    its small Gamma_V. Returned with the largest offset d_max and c = leak / (2 d_max / R).
    """
    eps = ref.sea_water_permittivity(case.carrier_hz)
    radar = case.radar_m()
    leak, d_max = 0.0, 0.0
    for faces, points in class_exit_regions(shape, name, case):
        for point in points:
            try:
                at_radar, specular = ref.po_ratios(radar, faces, point, eps)
            except ValueError:  # no path of this order through the point
                continue
            leak = max(leak, abs(at_radar / specular - 1.0))
            d_max = max(d_max, class_offset_m(shape, name, point))
    return {"leak": leak, "d_max": d_max, "c": leak / (2.0 * d_max / RANGE_M)}


def class_offset_m(shape: str, name: str, point) -> float:
    """Distance of an exit point from its class's fold line (along x) or the corner point."""
    if shape == "corner":
        return float(np.linalg.norm(point))
    fold = {"wall-sea": (0.0, 0.0), "f1-sea": (0.0, 0.0), "f2-sea": (STEP["setback_m"], 0.0)}
    fold["f2-deck"] = (STEP["setback_m"], STEP["deck_m"])
    y, z = fold[name]
    return float(math.hypot(point[1] - y, point[2] - z))


# ---------------------------------------------------------------------------
# The motion bound and the Monte Carlo design (setup and pipeline checks)
# ---------------------------------------------------------------------------


def motion_bound(case: Case) -> float:
    """motion: per row, |E_linear - E_every| <= bound * sum |S| (exact run's carriers).

    One wave of amplitude a: the linear interpolant of a cos(w t + c) over steps h misses by at
    most dz = a (1 - cos(w h / 2)) and its slope by ds = a k (1 - cos(w h / 2)). A path through a
    sea point raised by dz is 2 dz sin(psi) longer; a slope error ds moves the radar's image in
    the sea by 2 ds |r - x_s| sideways, changing a leg of length l by 2 ds l; the lit height h_lit
    changes by dz. Bound = 1.5 (2 k_r dz sin psi + 2 k_r ds l_max + dz / h_lit_min) + 1e-5.
    """
    a, w = REGULAR["amplitude_m"], REGULAR["angular_frequency_rad_s"]
    k_wave = w * w / ref.G
    miss = 1.0 - math.cos(w * MOTION_UPDATE_S / 2)
    dz, ds = a * miss, a * k_wave * miss
    psi, k_r = grazing_rad(case), ref.wavenumber(case.carrier_hz)
    leg = (WALL["height_m"] + a) / math.sin(psi)
    first = 2 * k_r * dz * math.sin(psi) + 2 * k_r * ds * leg + dz / (WALL["height_m"] - a)
    return MOTION_MARGIN * first + MOTION_FLOOR


def montecarlo_design(name: str) -> dict:
    """The design of a Monte Carlo case: its sea, standard error, tolerance and expected factors."""
    carrier_hz, x, pol = MC_CASES[name]
    psi = math.radians(30.0)
    k_r = ref.wavenumber(carrier_hz)
    sigma = x / (k_r * math.sin(psi))
    sea = MC_SEA.scaled(sigma**2)
    se = ref.monte_carlo_standard_error(x, MC_SEEDS, MC_TIMES_S, sea)
    slope_rms = math.sqrt(float(np.sum(sea.power * sea.k**2)))
    # The wall-sea dihedral tilted by a slope s steers its lobe by 2 s: the aperture of height
    # D cos(psi) then carries a linear phase 2 k_r s D cos(psi) across it, and the projected
    # field falls by sinc(k_r s D cos psi), on average by (k_r s_rms D cos psi)^2 / 6.
    kappa = k_r * slope_rms * MC_WALL["height_m"] * math.cos(psi)
    return {
        "carrier_hz": carrier_hz,
        "x": x,
        "polarization": pol,
        "sigma_m": sigma,
        "sea": sea,
        "se": se,
        "tolerance": MC_SE_MULTIPLE * se + MC_DETERMINISTIC,
        "rho_ament": float(ref.ament(x)),
        "rho_mb": float(ref.miller_brown(x)),
        "slope_rms_rad": slope_rms,
        "slope_bias": float(ref.ament(x)) * kappa**2 / 6,
    }
