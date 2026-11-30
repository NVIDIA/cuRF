# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""curf.complex_scene.scene_sbr over an instance structure (ships only).

The checks are listed below. Every case runs the spotlight SAR FD pipeline of test_sar
(8 pulses at 3 kHz, blocks of 2) through curf-run, with the scatter stage's mechanism
replaced, and reads the carriers the block writer records. The geometry is the right
dihedral of complex_scene_variants (fold vertical at test_sar's target, bisector toward the
aperture center, 32 triangles per plate), written as OBJ files: the joined dihedral, and
its two plates as separate meshes. Discovery uses facet seeds only (4 per triangle, no
grid), so the candidate set follows from the geometry alone; test_setup_seed_discovery
traces the seeds in FP64 and finds 64 candidates (each triangle with its mirror on the
other plate, both orders) at every transmission, every landing point at least 1 mm inside
its triangle.

Checks (names are the ctest groups ship_sea.scene_sbr.<group>):
- setup: host-only guards of every case (geometry, configs, seeds, occlusion rows,
  Doppler references, anchor geometry); runs nothing.
- split: the two plates as two instances equal the joined dihedral through scene_sbr
  and through sbr: the lit carriers match one to one, raw IQ within 1e-5 of its peak.
- parity: one mesh through scene_sbr equals sbr, static and oscillating: the same 64
  lit paths per row, carriers within the split tolerance (raw IQ too when static).
- shadow: a box crossing the line of sight hides the whole dihedral at known rows
  (only the box's carriers remain) and none of it at others (the separate runs' union).
- doppler: with two plates in different motions, and with an oscillating dihedral,
  every path carrier's range rate equals half the exact image-source path-length rate.
- determinism: repeats byte-identical; 1 and 4 rows per block equal 2 per row.
- capacity: max_paths_per_row below the candidate count fails with the work limit.
- anchors: a rolling plate forces an anchor at every transmission; a static scene
  keeps the first (and at most the last).
- diagnostics: diagnostics false writes no diagnostics and changes nothing.

Runs and generated configs land under the ship–sea SAR example's data/output/.
"""

import copy
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import test_sar
import test_ship_motion as sm
import yaml
from conftest import Run, _runner_and_plugins

ROOT = curf_pipeline.ROOT
OUTPUT = Path("examples/simulation/scenarios/maritime/ship-sea-sar/data/output")
CONFIG_DIRECTORY = OUTPUT / "scene_sbr" / "configs"
MESH_DIRECTORY = OUTPUT / "scene_sbr" / "meshes"

SCENE_SBR = "curf.complex_scene.scene_sbr"
SBR = "curf.complex_scene.sbr"
SCHEDULE = "curf.simulation.stage.schedule"
C = cs.C
PULSES = 8
PRF_HZ = 3000.0
FD_SAMPLES = 33
FD_FREQUENCIES_HZ = test_sar.FD_FIRST_HZ + test_sar.FD_STEP_HZ * np.arange(FD_SAMPLES)
SAR_OVERRIDES = tuple(cs.SBR_DIHEDRAL_OVERRIDES)  # 5 km/s platform, fine grid, FD axis
EPOCH_GPS_NS = test_sar.load_models(test_sar.FD)["timing"]["params"]["epoch_gps_ns"]

# ---------------------------------------------------------------------------
# Frozen tolerances
# ---------------------------------------------------------------------------

# Split, parity: per lit carrier, |a - a_ref| <= RTOL |a_ref| + FLOOR max|a_ref|
AMPLITUDE_RTOL = 1e-6
AMPLITUDE_FLOOR = 1e-9
# Split, parity, shadow: matched carrier positions (tile centroids, equivalent points)
POSITION_TOL_M = 1e-9
IQ_TOL = 1e-5  # split, parity, shadow: raw IQ, of the reference run's peak
INCOHERENCE_MAX = 3.0  # premise of IQ_TOL: max row sum |a| over the largest coherent sum
F32_RELATIVE = 2.0**-23  # one float32 rounding of a velocity component
RANGE_RATE_TOL_MPS = 2e-3  # doppler: path carrier range rate against half the exact dL/dt
PATH_RANGE_TOL_M = 1e-4  # doppler: |e - r| against half the image-source path length
STEP_TOL_M = 1e-9  # doppler: tile displacement between rows against u dt
SEED_MARGIN_M = 1e-3  # setup: every seed lands at least this far inside its triangle
OCCLUSION_MARGIN_M = 1e-2  # setup: rows classified hidden or visible with this margin
ANCHOR_COVERAGE_RAD = 5e-4  # anchors: discovery.coverage_rad of the anchor runs
# capacity: the refusal's last line names the exceeded bound
CAPACITY_REFUSAL = r"more candidate face sequences than max_paths_per_row"

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

FOLD_M = np.array(test_sar.TARGET_M, dtype=float)  # dihedral mesh origin, on the fold
DIHEDRAL_ATTITUDE = cs.SBR_DIHEDRAL.attitude  # fold (mesh x) up, bisector toward the aperture
DIHEDRAL_ROTATION = cs.rotation_matrix(DIHEDRAL_ATTITUDE)
DIHEDRAL_TRIANGLES = np.array(cs.dihedral_obj_triangles())  # [64, 3, 3]: plate A, then plate B
PLATE_A = DIHEDRAL_TRIANGLES[:32]  # z = 0, normal +z (mesh frame)
PLATE_B = DIHEDRAL_TRIANGLES[32:]  # y = 0, normal +y
PLATE_NORMALS = {"a": np.array([0.0, 0.0, 1.0]), "b": np.array([0.0, 1.0, 0.0])}
CANDIDATES = 64  # every triangle with its mirror triangle, both orders (setup derives it)
MAX_PATHS = 2048  # path slots of the dihedral, 2 n_A n_B
MAX_TILE_M = cs.DIHEDRAL_MAX_TILE_M  # 0.15 m: no dihedral triangle splits
ID_JOINED, ID_A, ID_B, ID_BOX, ID_ROLLING = 1, 1, 2, 3, 4

SEED_DISCOVERY = {"grid": {"launch_nodes": 0}, "facet_seeds": {"rays": 4}, "from_receiver": True}
SEED_BARYCENTRICS = np.array(
    [[1 / 3, 1 / 3, 1 / 3], [0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]]
)

# Parity, doppler: a gentle oscillation of the whole dihedral (roll about the vertical fold), small
# enough that every seed still lands inside its mirror triangle.
OSCILLATION = {
    "roll": [{"amplitude_rad": 0.004, "period_s": 0.010, "phase_rad": 0.3}],
    "pitch": [{"amplitude_rad": 0.002, "period_s": 0.007, "phase_rad": 1.1}],
    "yaw": [{"amplitude_rad": 0.001, "period_s": 0.013, "phase_rad": 0.2}],
    "heave": [{"amplitude_m": 0.005, "period_s": 0.009, "phase_rad": 0.7}],
}

# Doppler: the two plates translate differently (scene frame, exact in float32).
PLATE_VELOCITY_MPS = {"a": (1.0, -0.5, 0.25), "b": (-0.75, 0.5, 0.5)}

# Shadow: a 1 x 1 x 0.6 m box turned 45 deg about z (no face near grazing), 53 m in front of the
# dihedral, crossing the line of sight at -600 m/s: rows 0-3 see the whole dihedral, row 4
# part of it, rows 5-7 none of it (test_setup_occlusion_rows).
BOX_SIZE_M = (1.0, 1.0, 0.6)
BOX_START_M = (8.49, 950.0, 0.0)
BOX_VELOCITY_MPS = (-600.0, 0.0, 0.0)
BOX_ATTITUDE = (math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8))
VISIBLE_ROWS, HIDDEN_ROWS = (0, 1, 2, 3), (5, 6, 7)

# Anchors: a plate rolling fast about its horizontal axis next to the static dihedral, with the
# canonical 50 m/s platform (look directions spread 0.12 mrad in the scene).
ROLLING_CENTER_M = (-5.0, 1003.0, 0.0)
ROLLING_PLATE = {"shape": "plate", "width_m": 0.3, "height_m": 0.24, "subdivisions": 3}
ROLLING_PERIOD_S = 0.016
ROLLING_PHASE_RAD = -2 * math.pi / ROLLING_PERIOD_S * (3.5 / PRF_HZ)  # zero crossing mid-collection
ROLL = {
    "roll": [{"amplitude_rad": 0.02, "period_s": ROLLING_PERIOD_S, "phase_rad": ROLLING_PHASE_RAD}],
    "pitch": [{"amplitude_rad": 0.0, "period_s": 0.01, "phase_rad": 0.0}],
    "yaw": [{"amplitude_rad": 0.0, "period_s": 0.01, "phase_rad": 0.0}],
    "heave": [{"amplitude_m": 0.0, "period_s": 0.01, "phase_rad": 0.0}],
}
CANONICAL_SPEED_MPS = 50.0


def box_triangles(size_m) -> np.ndarray:
    """Twelve triangles with the edge lengths of make_box (two per face); used for bounds."""
    sx, sy, sz = size_m
    faces = [(sx, sy), (sx, sy), (sy, sz), (sy, sz), (sx, sz), (sx, sz)]
    return np.array([t for w, h in faces for t in cs.plate_triangles(w, h, 1)])


def box_corners_mesh(size_m) -> np.ndarray:
    """The eight corners of a box centered on the mesh origin."""
    half = np.asarray(size_m) / 2
    return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half


# ---------------------------------------------------------------------------
# Bodies, kinematics and configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Body:
    """One mesh model of a case, its kinematics and its mesh-frame triangles."""

    name: str  # model body_<name>, kinematics body_<name>_motion
    mesh: dict  # the mesh source: {"obj": path} or {"procedural": {...}}
    mesh_id: int
    triangles: np.ndarray  # mesh frame, for the tile bound
    motion: dict  # the kinematics model
    base: dict | None = None  # the oscillation's base model


def linear_motion(entity_id, position_m, velocity_m_s=(0.0, 0.0, 0.0), attitude=None) -> dict:
    """An curf.simulation.platform.linear model referenced to the mesh epoch."""
    return {
        "type": "curf.simulation.platform.linear",
        "params": {
            "entity_id": entity_id,
            "reference_epoch_gps_ns": EPOCH_GPS_NS,
            "position_m": [float(v) for v in position_m],
            "velocity_m_s": [float(v) for v in velocity_m_s],
            "attitude": [float(v) for v in (attitude or DIHEDRAL_ATTITUDE)],
        },
    }


def oscillation_motion(entity_id, terms: dict) -> dict:
    """An curf.simulation.platform.oscillation model.

    Its base is bound when the config is built.
    """
    return {
        "type": "curf.simulation.platform.oscillation",
        "models": {"base": None},  # set when the config is built
        "params": {
            "entity_id": entity_id,
            "reference_epoch_gps_ns": EPOCH_GPS_NS,
            **copy.deepcopy(terms),
        },
    }


def write_obj(triangles: np.ndarray, name: str) -> str:
    """Write mesh-frame triangles as an OBJ (unshared vertices); return its absolute path."""
    path = ROOT / MESH_DIRECTORY / f"{name}.obj"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Generated by test_scene_sbr.py ({name}); do not edit."]
    for triangle in triangles:
        lines += ["v " + " ".join(repr(float(c)) for c in vertex) for vertex in triangle]
    lines += [f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}" for i in range(len(triangles))]
    text = "\n".join(lines) + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return str(path)


def dihedral_body(kind: str = "joined", motion: str = "static", entity_id: int = 101) -> Body:
    """The joined dihedral or one of its plates ("a", "b"), static, oscillating or translating."""
    triangles = {"joined": DIHEDRAL_TRIANGLES, "a": PLATE_A, "b": PLATE_B}[kind]
    mesh_id = {"joined": ID_JOINED, "a": ID_A, "b": ID_B}[kind]
    base = None
    if motion == "static":
        kinematics = linear_motion(entity_id, FOLD_M)
    elif motion == "translating":
        kinematics = linear_motion(entity_id, FOLD_M, PLATE_VELOCITY_MPS[kind])
    else:
        base = linear_motion(entity_id + 100, FOLD_M)
        kinematics = oscillation_motion(entity_id, OSCILLATION)
    return Body(
        name=f"dihedral_{kind}" if kind == "joined" else f"plate_{kind}",
        mesh={"obj": write_obj(triangles, f"dihedral-{kind}")},
        mesh_id=mesh_id,
        triangles=triangles,
        motion=kinematics,
        base=base,
    )


def box_body() -> Body:
    """The shadow box: procedural, turned 45 deg about z, crossing the line of sight."""
    size_x, size_y, size_z = BOX_SIZE_M
    return Body(
        name="box",
        mesh={
            "procedural": {
                "shape": "box",
                "size_x_m": size_x,
                "size_y_m": size_y,
                "size_z_m": size_z,
            }
        },
        mesh_id=ID_BOX,
        triangles=box_triangles(BOX_SIZE_M),
        motion=linear_motion(103, BOX_START_M, BOX_VELOCITY_MPS, BOX_ATTITUDE),
    )


def rolling_attitude() -> tuple:
    """Plate normal (mesh +z) toward the canonical aperture center, mesh x horizontal."""
    toward = canonical_radar_m().mean(axis=0) - np.asarray(ROLLING_CENTER_M)
    toward[2] = 0.0
    return cs.facing_attitude(toward)


def rolling_body(rolling: bool) -> Body:
    """The anchors plate: rolling about its horizontal x axis, or held on the same base pose."""
    triangles = np.array(
        cs.plate_triangles(
            ROLLING_PLATE["width_m"], ROLLING_PLATE["height_m"], ROLLING_PLATE["subdivisions"]
        )
    )
    base = linear_motion(204, ROLLING_CENTER_M, attitude=rolling_attitude())
    return Body(
        name="rolling_plate",
        mesh={"procedural": dict(ROLLING_PLATE)},
        mesh_id=ID_ROLLING,
        triangles=triangles,
        motion=oscillation_motion(104, ROLL) if rolling else base,
        base=base if rolling else None,
    )


def solver(max_paths: int = MAX_PATHS, **extra) -> dict:
    """The sbr parameters of the dihedral with seed-only discovery, plus `extra`."""
    return {
        "polarization": "hh",
        "max_tile_m": MAX_TILE_M,
        "shadowing": True,
        "max_bounces": 2,
        "max_paths_per_row": max_paths,
        "discovery": copy.deepcopy(SEED_DISCOVERY),
        **extra,
    }


def rebatch(config: dict, tx_per_block: int) -> None:
    """Split the 8 pulses into blocks of tx_per_block (the canonical config uses 2)."""
    execution = config["execution"]
    template = execution["blocks"][0]
    execution["blocks"] = [
        {
            **template,
            "block_index": index,
            "window_begin": template["window_begin"] + index * tx_per_block,
            "window_count": tx_per_block,
        }
        for index in range(PULSES // tx_per_block)
    ]
    execution["memory_plan"]["pulses_per_block"] = tx_per_block
    execution["memory_plan"]["maximum_windows"] = tx_per_block


def build_config(bodies, mechanism=SCENE_SBR, params=None, tx_per_block=None) -> dict:
    """The spotlight FD config with `bodies` behind one scene_sbr (or sbr) mechanism.

    Starts from complex_scene_variants' sbr dihedral variant (its writers, budgets and the
    schedule's timeline and platform) and replaces its mesh with `bodies`, each with its
    own kinematics. The work limits allow T * (sum of tile bounds + max_paths_per_row) rows.
    """
    config = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "sbr")
    models = config["models"]
    epoch = models[cs.MESH_MODEL]["params"]["epoch_gps_ns"]
    del models[cs.MESH_MODEL], models[cs.MESH_MOTION_MODEL]
    meshes = []
    for body in bodies:
        mesh, motion = f"body_{body.name}", f"body_{body.name}_motion"
        models[mesh] = {
            "type": "curf.complex_scene.mesh",
            "models": {"kinematics": [motion]},
            "params": {
                "epoch_gps_ns": epoch,
                "mesh": {**copy.deepcopy(body.mesh), "id": body.mesh_id},
            },
        }
        models[motion] = copy.deepcopy(body.motion)
        if body.base is not None:
            models[f"{motion}_base"] = copy.deepcopy(body.base)
            models[motion]["models"] = {"base": f"{motion}_base"}
        meshes.append(mesh)
    schedules = [
        stage["models"] for stage in config["stages"].values() if stage["type"] == SCHEDULE
    ]
    assert len(schedules) == 1
    slots = {"timeline": schedules[0]["timeline"], "platform": schedules[0]["platform"]}
    if mechanism == SBR:
        assert len(meshes) == 1, "sbr binds one mesh"
        slots = {"scene": meshes[0], **slots}
    else:
        slots = {"meshes": meshes, **slots}
    params = solver() if params is None else params
    models[cs.MECHANISM_MODEL] = {"type": mechanism, "models": slots, "params": params}
    if tx_per_block is not None:
        rebatch(config, tx_per_block)
    columns = sum(cs.midpoint_split_bound(list(b.triangles), MAX_TILE_M) for b in bodies)
    rows = cs.transmissions_per_block(config) * (columns + params["max_paths_per_row"])
    limits = config["execution"]["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], rows)
    limits["max_paths"] = max(limits["max_paths"], rows)
    return config


def write_config(config: dict, name: str) -> str:
    """Write a generated config beneath the example's data/output; return its repo path."""
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by test_scene_sbr.py from the spotlight FD config; do not edit.\n"
    body = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False, default_flow_style=False)
    (ROOT / path).write_text(header + body)
    return str(path)


def split_bodies(motion: str = "static") -> list[Body]:
    """The dihedral as two instances: plate a (id 1) and plate b (id 2)."""
    return [dihedral_body("a", motion, 101), dihedral_body("b", motion, 102)]


# Every run: name -> (config builder, overrides). Built lazily (OBJ files are written then).
RUNS = {
    "sbr-joined": (lambda: build_config([dihedral_body()], SBR), SAR_OVERRIDES),
    "scene-joined": (lambda: build_config([dihedral_body()]), SAR_OVERRIDES),
    "scene-split": (lambda: build_config(split_bodies()), SAR_OVERRIDES),
    "scene-split-diagnostics": (
        lambda: build_config(split_bodies(), params=solver(diagnostics=True)),
        SAR_OVERRIDES,
    ),
    "sbr-oscillating": (
        lambda: build_config([dihedral_body("joined", "oscillating")], SBR),
        SAR_OVERRIDES,
    ),
    "scene-oscillating": (
        lambda: build_config([dihedral_body("joined", "oscillating")]),
        SAR_OVERRIDES,
    ),
    "scene-translating": (lambda: build_config(split_bodies("translating")), SAR_OVERRIDES),
    "scene-box": (lambda: build_config([box_body()]), SAR_OVERRIDES),
    "scene-occluded": (lambda: build_config([*split_bodies(), box_body()]), SAR_OVERRIDES),
    "scene-occluded-repeat": (lambda: build_config([*split_bodies(), box_body()]), SAR_OVERRIDES),
    "scene-occluded-tx1": (
        lambda: build_config([*split_bodies(), box_body()], tx_per_block=1),
        SAR_OVERRIDES,
    ),
    "scene-occluded-tx4": (
        lambda: build_config([*split_bodies(), box_body()], tx_per_block=4),
        SAR_OVERRIDES,
    ),
    "scene-split-exact-capacity": (
        lambda: build_config(split_bodies(), params=solver(CANDIDATES)),
        SAR_OVERRIDES,
    ),
    # The canonical 50 m/s platform: no overrides.
    "anchors-rolling": (
        lambda: build_config([dihedral_body(), rolling_body(True)], params=anchor_solver()),
        (),
    ),
    "anchors-static": (
        lambda: build_config([dihedral_body(), rolling_body(False)], params=anchor_solver()),
        (),
    ),
}


def anchor_solver() -> dict:
    """solver() with diagnostics on and discovery.coverage_rad = ANCHOR_COVERAGE_RAD."""
    params = solver(diagnostics=True)
    params["discovery"]["coverage_rad"] = ANCHOR_COVERAGE_RAD
    return params


REFUSALS = {
    "scene-split-capacity-1": (
        lambda: build_config(split_bodies(), params=solver(1)),
        SAR_OVERRIDES,
    ),
    "scene-split-capacity-63": (
        lambda: build_config(split_bodies(), params=solver(CANDIDATES - 1)),
        SAR_OVERRIDES,
    ),
    "sbr-joined-capacity-1": (
        lambda: build_config([dihedral_body()], SBR, params=solver(1)),
        SAR_OVERRIDES,
    ),
}


@pytest.fixture(scope="module")
def runs(run_pipeline):
    """The RUNS by name, each run once per module; a failure is remembered and repeated."""
    cache: dict[str, object] = {}

    def get(name: str):
        if name not in cache:
            build, overrides = RUNS[name]
            try:
                config = write_config(build(), f"scene-sbr-{name}")
                cache[name] = run_pipeline(config, f"scene-sbr-{name}", list(overrides))
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


@pytest.fixture(scope="module")
def refused():
    """Run a REFUSALS config; return (exit code, stderr text, Run)."""
    runner, plugins = _runner_and_plugins()

    def execute(name: str):
        build, overrides = REFUSALS[name]
        config = ROOT / write_config(build(), f"scene-sbr-{name}")
        out = curf_pipeline.fresh_directory(config, "physics", f"scene-sbr-{name}")
        code = curf_pipeline.run(runner, plugins, config, out, overrides)
        return code, (out / "stderr.log").read_text(), Run(out)

    return execute


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


@dataclass
class Row:
    """One TX row of the written carriers (scene frame) and its pulse."""

    time_s: float
    tx_m: np.ndarray  # [3]
    carrier_hz: float
    position_m: np.ndarray  # [N, 3], anchor + entry_pos
    velocity_mps: np.ndarray  # [N, 3], as written (float32 values)
    amplitude: np.ndarray  # [N] complex128 of the written (projected) complex64
    order: np.ndarray  # [N] per-column bounce_order label
    instance: np.ndarray  # [N] per-column instance_id label


def collection_rows(run) -> list[Row]:
    """Every written TX row of a run, in collection order."""
    rows = []
    for block in cs.written_blocks(run):

        def field(name, record="carrier", block=block):
            return cs.written_carrier_field(run, block, name, record)

        anchor = field("anchor")
        positions = field("entry_pos") + anchor
        velocities = field("velocity").astype(np.float64)
        amplitudes = field("amplitude")[..., 0].astype(np.complex128)
        order, instance = field("bounce_order").reshape(-1), field("instance_id").reshape(-1)
        times, tx, hz = (
            field("tx_TxTime", "pulse"),
            field("tx_TxPos", "pulse"),
            field("tx_carrier_hz", "pulse"),
        )
        for r in range(len(times)):
            rows.append(
                Row(
                    float(times[r]),
                    np.asarray(tx[r], float),
                    float(hz[r]),
                    positions[r],
                    velocities[r],
                    amplitudes[r],
                    order,
                    instance,
                )
            )
    assert len(rows) == PULSES, f"{len(rows)} written rows in {run.directory}"
    return rows


@dataclass
class Carriers:
    """A set of carriers of one row (positions, velocities, amplitudes and labels)."""

    position_m: np.ndarray
    velocity_mps: np.ndarray
    amplitude: np.ndarray
    order: np.ndarray
    instance: np.ndarray

    def __len__(self) -> int:
        return len(self.amplitude)

    def paths(self) -> "Carriers":
        """The SBR path carriers (bounce order >= 2)."""
        return self.select(self.order >= 2)

    def tiles(self) -> "Carriers":
        """The PO tile carriers (bounce order 1)."""
        return self.select(self.order == 1)

    def select(self, mask) -> "Carriers":
        """The carriers where mask is true."""
        return Carriers(
            self.position_m[mask],
            self.velocity_mps[mask],
            self.amplitude[mask],
            self.order[mask],
            self.instance[mask],
        )

    def __add__(self, other: "Carriers") -> "Carriers":
        return Carriers(
            *(
                np.concatenate([a, b])
                for a, b in zip(
                    (self.position_m, self.velocity_mps, self.amplitude, self.order, self.instance),
                    (
                        other.position_m,
                        other.velocity_mps,
                        other.amplitude,
                        other.order,
                        other.instance,
                    ),
                    strict=True,
                )
            )
        )


def lit(row: Row) -> Carriers:
    """The row's carriers with nonzero amplitude (unused slots and unlit tiles carry 0)."""
    mask = row.amplitude != 0
    return Carriers(
        row.position_m[mask],
        row.velocity_mps[mask],
        row.amplitude[mask],
        row.order[mask],
        row.instance[mask],
    )


def match(actual: Carriers, expected: Carriers, velocity: str = "exact") -> tuple[float, float]:
    """Assert a one-to-one match by position; return the worst position (m) and amplitude ratio.

    Each actual carrier pairs with the expected carrier nearest it, within POSITION_TOL_M,
    no expected carrier twice; amplitudes agree within AMPLITUDE_RTOL |a| + AMPLITUDE_FLOOR
    max |a|, bounce orders are equal, and velocities are equal ("exact"), within one float32
    rounding of each ("f32"), or not compared (None). The ratio returned is the worst
    |delta a| over its bound.
    """
    assert len(actual) == len(expected), (len(actual), len(expected))
    if len(expected) == 0:
        return 0.0, 0.0
    distance = np.linalg.norm(
        actual.position_m[:, None, :] - expected.position_m[None, :, :], axis=2
    )
    nearest = distance.argmin(axis=1)
    worst_m = float(distance[np.arange(len(actual)), nearest].max())
    assert worst_m <= POSITION_TOL_M, f"position off by {worst_m:.3e} m"
    assert len(np.unique(nearest)) == len(nearest), "two carriers matched the same reference"
    reference = expected.amplitude[nearest]
    bound = AMPLITUDE_RTOL * np.abs(reference) + AMPLITUDE_FLOOR * np.max(
        np.abs(expected.amplitude)
    )
    ratio = float(np.max(np.abs(actual.amplitude - reference) / bound))
    assert ratio <= 1.0, f"amplitude off by {ratio:.3g} x its bound"
    np.testing.assert_array_equal(actual.order, expected.order[nearest])
    if velocity == "exact":
        np.testing.assert_array_equal(actual.velocity_mps, expected.velocity_mps[nearest])
    elif velocity == "f32":
        reference_v = expected.velocity_mps[nearest]
        scale = np.maximum(np.linalg.norm(reference_v, axis=1, keepdims=True), 1.0)
        assert np.all(np.abs(actual.velocity_mps - reference_v) <= 2 * F32_RELATIVE * scale)
    return worst_m, ratio


def raw_iq(run) -> np.ndarray:
    """The received signal [row, sample] (one receive channel, FD samples per row)."""
    blocks = run.blocks("signal-data.c64le")
    assert blocks, f"no block-*-signal-data.c64le in {run.directory}"
    signal = np.concatenate(blocks).astype(np.complex128)
    assert signal.size == PULSES * FD_SAMPLES, signal.size
    return signal.reshape(PULSES, FD_SAMPLES)


def coherent_sums(rows: list[Row]) -> np.ndarray:
    """|sum_i a_i exp(-j 4 pi f |e_i - r| / c)| per row and FD frequency (lit carriers)."""
    sums = np.zeros((len(rows), FD_SAMPLES))
    for index, row in enumerate(rows):
        carriers = lit(row)
        ranges_m = np.linalg.norm(carriers.position_m - row.tx_m, axis=1)
        phase = np.exp(-4j * np.pi * np.outer(FD_FREQUENCIES_HZ, ranges_m) / C)
        sums[index] = np.abs(phase @ carriers.amplitude)
    return sums


def incoherence(rows: list[Row], reference_rows: list[Row]) -> float:
    """Lambda: the largest row's sum |a_i| over the reference's largest coherent sum."""
    mass = max(float(np.sum(np.abs(lit(row).amplitude))) for row in rows)
    return mass / float(coherent_sums(reference_rows).max())


def assert_iq_close(actual, expected, scale, label):
    """Max |actual - expected| within IQ_TOL of `scale`."""
    error = float(np.max(np.abs(actual - expected)))
    print(f"{label}: raw IQ max |delta| / peak {error / scale:.3e} (tolerance {IQ_TOL:g})")
    assert error <= IQ_TOL * scale


DIAGNOSTICS_LINE = "complex_scene scene_sbr diagnostics "


def diagnostics_records(run) -> list[dict]:
    """scene_sbr diagnostics records: DIAGNOSTICS_LINE log lines, or *diagnostic*.json(l) files."""
    records = []
    for log in ("stderr.log", "stdout.log"):
        for line in (run.directory / log).read_text().splitlines():
            if DIAGNOSTICS_LINE in line:
                records.append(json.loads(line.split(DIAGNOSTICS_LINE, 1)[1]))
    for path in sorted(run.directory.rglob("*diagnostic*")):
        if path.suffix == ".json":
            data = json.loads(path.read_text())
            records += data if isinstance(data, list) else [data]
        elif path.suffix == ".jsonl":
            records += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return records


def diagnostics_traces(run) -> list[str]:
    """Every trace of scene_sbr diagnostics: log lines naming both, and files named *diagnostic*."""
    found = [str(p) for p in run.directory.rglob("*diagnostic*")]
    for log in ("stderr.log", "stdout.log"):
        found += [
            line
            for line in (run.directory / log).read_text().splitlines()
            if "scene_sbr" in line and "diagnostic" in line.lower()
        ]
    return found


def anchors_of(run) -> list[int]:
    """The anchors (transmission indices) of the run's one diagnostics record."""
    records = [record for record in diagnostics_records(run) if "anchors" in record]
    assert len(records) == 1, f"expected one diagnostics record with anchors, found {records}"
    return [int(index) for index in records[0]["anchors"]]


# ---------------------------------------------------------------------------
# Host references: poses, seeds, image-source path length, occlusion
# ---------------------------------------------------------------------------


def sar_radar_m() -> np.ndarray:
    """TX positions of the 8 pulses with the 5 km/s platform (test_sar)."""
    return test_sar.platform_positions_m(test_sar.load_models(test_sar.FD))


def canonical_radar_m() -> np.ndarray:
    """TX positions with the canonical 50 m/s platform (the anchor runs)."""
    models = test_sar.load_models(test_sar.FD)
    start = np.array(models["platform"]["params"]["position_m"], dtype=float)
    return start + np.outer(test_sar.pulse_times_s(models), [CANONICAL_SPEED_MPS, 0.0, 0.0])


def pulse_times_s() -> np.ndarray:
    """Transmit times of the 8 pulses, s since the epoch."""
    return test_sar.pulse_times_s(test_sar.load_models(test_sar.FD))


def oscillation_pose(base_position, base_attitude, terms, t):
    """(p, v, R, w) of curf.simulation.platform.oscillation on a static base."""
    p0, r0 = np.asarray(base_position, float), cs.rotation_matrix(base_attitude)
    heave, heave_rate = sm.sinusoids(terms["heave"], "amplitude_m", t)
    roll, roll_rate = sm.sinusoids(terms["roll"], "amplitude_rad", t)
    pitch, pitch_rate = sm.sinusoids(terms["pitch"], "amplitude_rad", t)
    yaw, yaw_rate = sm.sinusoids(terms["yaw"], "amplitude_rad", t)
    rz, ry = sm.axis_rotation(2, yaw), sm.axis_rotation(1, pitch)
    rotation = r0 @ rz @ ry @ sm.axis_rotation(0, roll)
    rate = (
        np.array([0.0, 0.0, yaw_rate])
        + rz @ [0.0, pitch_rate, 0.0]
        + rz @ ry @ [roll_rate, 0.0, 0.0]
    )
    return p0 + r0 @ [0, 0, heave], r0 @ [0, 0, heave_rate], rotation, r0 @ rate


def plate_poses(case: str, t: float) -> dict:
    """Scene pose (origin, rotation) of plates a and b at time t for a dihedral case."""
    if case == "static":
        return dict.fromkeys("ab", (FOLD_M, DIHEDRAL_ROTATION))
    if case == "translating":
        return {
            k: (FOLD_M + t * np.asarray(PLATE_VELOCITY_MPS[k]), DIHEDRAL_ROTATION) for k in "ab"
        }
    p, _, rotation, _ = oscillation_pose(FOLD_M, DIHEDRAL_ATTITUDE, OSCILLATION, t)
    return dict.fromkeys("ab", (p, rotation))


def posed(triangles: np.ndarray, origin, rotation) -> np.ndarray:
    """Mesh-frame triangles in the scene frame."""
    return triangles @ rotation.T + origin


def nearest_hit(origin, direction, triangles, skip=-1):
    """Moller-Trumbore, FP64: (index, distance, barycentrics) of the nearest hit, or (-1, ...)."""
    v0, e1, e2 = (
        triangles[:, 0],
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = 1.0 / det
        s = origin - v0
        u = np.einsum("ij,ij->i", s, p) * inverse
        q = np.cross(s, e1)
        v = (q @ direction) * inverse
        t = np.einsum("ij,ij->i", e2, q) * inverse
    hit = (np.abs(det) > 1e-18) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    if skip >= 0:
        hit[skip] = False
    if not np.any(hit):
        return -1, math.inf, None
    index = int(np.argmin(np.where(hit, t, np.inf)))
    return index, float(t[index]), np.array([1 - u[index] - v[index], u[index], v[index]])


def edge_margin_m(triangle: np.ndarray, barycentric: np.ndarray) -> float:
    """Distance from a point inside a triangle to its nearest edge."""
    area2 = np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]))
    heights = [
        area2 / np.linalg.norm(triangle[(k + 2) % 3] - triangle[(k + 1) % 3]) for k in range(3)
    ]
    return float(min(b * h for b, h in zip(barycentric, heights, strict=True)))


def reflect(direction, normal):
    """Specular reflection of a direction at a unit normal."""
    return direction - 2 * np.dot(direction, normal) * normal


def seed_candidates(radar_m, triangles: np.ndarray) -> tuple[set, float]:
    """Face sequences the facet seeds (4 per triangle) find, both orders; and the worst margin.

    Each seed ray leaves the radar for a seed point; it must hit that triangle first, then
    the reflected ray must hit one other triangle (its landing point at least the returned
    margin inside it) and the second reflection must leave the scene. from_receiver adds
    the reversed sequence.
    """
    found, worst = set(), math.inf
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    for k, triangle in enumerate(triangles):
        for barycentric in SEED_BARYCENTRICS:
            point = barycentric @ triangle
            direction = cs.unit(point - radar_m)
            first, _, _ = nearest_hit(radar_m, direction, triangles)
            assert first == k, f"seed of triangle {k} hits {first} first"
            outgoing = reflect(direction, normals[k])
            second, distance, weights = nearest_hit(point, outgoing, triangles, skip=k)
            assert second >= 0, f"seed of triangle {k} leaves after one bounce"
            worst = min(worst, edge_margin_m(triangles[second], weights))
            exit_point = point + distance * outgoing
            third, _, _ = nearest_hit(
                exit_point, reflect(outgoing, normals[second]), triangles, skip=second
            )
            assert third < 0, f"seed of triangle {k} bounces a third time"
            found |= {(k, second), (second, k)}
    return found, worst


def mirror_pairs() -> set:
    """(i, mirror(i)) and (mirror(i), i): plate B's triangle j is plate A's triangle j swapped."""
    return {(i, 32 + i) for i in range(32)} | {(32 + i, i) for i in range(32)}


def plane_image(radar_m, origin, normal):
    """The radar mirrored in the plane through origin with unit normal."""
    return radar_m - 2 * np.dot(radar_m - origin, normal) * normal


def image_path_length_m(radar_m, poses: dict) -> float:
    """|r_A - r_B|: the monostatic double bounce off planes A and B by image sources.

    r_X is the radar mirrored in plate X's plane; the unfolded path radar -> A -> B -> radar
    (or B -> A) is the segment between the two images, for any pair of planes.
    """
    images = [
        plane_image(radar_m, origin, rotation @ PLATE_NORMALS[k])
        for k, (origin, rotation) in poses.items()
    ]
    return float(np.linalg.norm(images[0] - images[1]))


def half_path_rate_mps(radar_m, case: str, t: float, step_s: float = 1e-5) -> float:
    """Half dL/dt with the radar held at radar_m: fourth-order central difference in FP64."""
    length = [
        image_path_length_m(radar_m, plate_poses(case, t + k * step_s)) for k in (-2, -1, 1, 2)
    ]
    return (length[0] - 8 * length[1] + 8 * length[2] - length[3]) / (12 * step_s) / 2


def fold_foot_offset_m(radar_m, case: str, t: float) -> float:
    """Along-fold offset, from plate a's mesh origin, of the foot of the radar's perpendicular.

    |r_A - r_B| = 2 dist(radar, fold line) is the length of the path through that foot. It
    stands for the paths the plates carry only while the foot lies on the plates (doppler).
    """
    origin, rotation = plate_poses(case, t)["a"]
    return float(np.dot(radar_m - origin, rotation @ np.array([1.0, 0.0, 0.0])))


def on_plate(key: str, local: np.ndarray, tolerance_m: float = 1e-6) -> bool:
    """Whether a mesh-frame point of a plate's plane lies within that plate's rectangle."""
    across = local[1] if key == "a" else local[2]
    return (
        abs(local[0]) <= cs.DIHEDRAL_FOLD_M / 2 + tolerance_m
        and -tolerance_m <= across <= cs.DIHEDRAL_WIDTH_M + tolerance_m
    )


def exit_material_point(radar_m, point_m, poses: dict) -> tuple[str, np.ndarray]:
    """(exit plate, mesh-frame point) where the ray from the radar toward point_m meets a plate.

    A path carrier's equivalent point lies on the ray from the radar through its exit point,
    so the exit point is the first plate the ray meets inside that plate's rectangle.
    """
    direction = cs.unit(point_m - radar_m)
    best = None
    for key, (origin, rotation) in poses.items():
        normal = rotation @ PLATE_NORMALS[key]
        if abs(direction @ normal) < 1e-12:
            continue
        distance = float((origin - radar_m) @ normal / (direction @ normal))
        local = rotation.T @ (radar_m + distance * direction - origin)
        if distance > 0 and on_plate(key, local) and (best is None or distance < best[0]):
            best = (distance, key, local)
    assert best is not None, f"no plate on the ray toward {point_m}"
    return best[1], best[2]


def carried_path_length_m(radar_m, case: str, t: float, exit_key: str, local) -> float:
    """Length of the double bounce entering the other plate and leaving at a material point.

    radar -> x1 (entry plate) -> x (the exit plate's material point `local`) -> radar. By
    image sources across the entry plane, |r_entry - x| + |x - r|; x1 is the specular point
    for those end points, so only the entry plane's motion and x's own motion change L.
    """
    poses = plate_poses(case, t)
    entry_key = "a" if exit_key == "b" else "b"
    entry_origin, entry_rotation = poses[entry_key]
    exit_origin, exit_rotation = poses[exit_key]
    point = exit_origin + exit_rotation @ local
    image = plane_image(radar_m, entry_origin, entry_rotation @ PLATE_NORMALS[entry_key])
    return float(np.linalg.norm(image - point) + np.linalg.norm(point - radar_m))


def carried_half_rate_mps(radar_m, case: str, t: float, exit_key: str, local) -> float:
    """Half dL/dt of carried_path_length_m, radar held: fourth-order central difference, FP64."""
    step_s = 1e-5
    length = [
        carried_path_length_m(radar_m, case, t + k * step_s, exit_key, local)
        for k in (-2, -1, 1, 2)
    ]
    return (length[0] - 8 * length[1] + 8 * length[2] - length[3]) / (12 * step_s) / 2


def dihedral_hull_m(case: str, t: float) -> np.ndarray:
    """The six corners of the posed dihedral (fold ends and the plates' outer corners)."""
    half = cs.DIHEDRAL_FOLD_M / 2
    width = cs.DIHEDRAL_WIDTH_M
    corners = {
        "a": [[-half, 0, 0], [half, 0, 0], [-half, width, 0], [half, width, 0]],
        "b": [[-half, 0, 0], [half, 0, 0], [-half, 0, width], [half, 0, width]],
    }
    poses = plate_poses(case, t)
    return np.array([poses[k][1] @ c + poses[k][0] for k in "ab" for c in corners[k]])


def box_corners_m(t: float) -> np.ndarray:
    """The box corners in the scene at time t."""
    rotation = cs.rotation_matrix(BOX_ATTITUDE)
    center = np.asarray(BOX_START_M) + t * np.asarray(BOX_VELOCITY_MPS)
    return box_corners_mesh(BOX_SIZE_M) @ rotation.T + center


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise hull of 2-D points (monotone chain)."""
    ordered = sorted(map(tuple, points))

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in ordered:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(ordered):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def inward_distances(hull: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Signed distance of each point inside a CCW hull (positive inside), the nearest edge."""
    edges = np.roll(hull, -1, axis=0) - hull
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)  # left of a CCW edge is inside
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = points[:, None, :] - hull[None, :, :]
    return np.min(np.einsum("pkj,kj->pk", offsets, normals), axis=1)


def separation(hull_a: np.ndarray, hull_b: np.ndarray) -> float:
    """Largest gap between two convex polygons along their edge normals (> 0: disjoint)."""
    best = -math.inf
    for hull in (hull_a, hull_b):
        edges = np.roll(hull, -1, axis=0) - hull
        for edge in edges:
            axis = cs.unit([-edge[1], edge[0]])
            a, b = hull_a @ axis, hull_b @ axis
            best = max(best, b.min() - a.max(), a.min() - b.max())
    return best


def occlusion_row(radar_m, t: float) -> tuple[str, float]:
    """("hidden" | "visible" | "partial", margin m): the dihedral seen past the box at time t.

    Points are projected from the radar onto the plane y = box center (the box lies wholly
    between the radar and the dihedral). Hidden: every dihedral hull corner lies inside the
    box's projected outline by at least the margin; visible: the outlines are disjoint.
    """
    plane_y = BOX_START_M[1]

    def project(points):
        scale = (plane_y - radar_m[1]) / (points[:, 1] - radar_m[1])
        projected = radar_m + (points - radar_m) * scale[:, None]
        return projected[:, [0, 2]]

    box = convex_hull(project(box_corners_m(t)))
    dihedral = project(dihedral_hull_m("static", t))
    inside = float(inward_distances(box, dihedral).min())
    if inside >= OCCLUSION_MARGIN_M:
        return "hidden", inside
    gap = separation(box, convex_hull(dihedral))
    if gap >= OCCLUSION_MARGIN_M:
        return "visible", gap
    return "partial", max(inside, gap)


def look_directions(radar_m, times_s, pose_at, center_mesh) -> np.ndarray:
    """Unit look directions in a mesh frame: Q^T (r - o) - m, m the mesh's box center."""
    directions = []
    for r, t in zip(radar_m, times_s, strict=True):
        origin, rotation = pose_at(t)
        directions.append(cs.unit(rotation.T @ (r - origin) - center_mesh))
    return np.array(directions)


def angles_rad(directions: np.ndarray) -> np.ndarray:
    """Pairwise angles atan2(|a x b|, a . b) between unit directions."""
    cross = np.linalg.norm(np.cross(directions[:, None, :], directions[None, :, :]), axis=2)
    return np.arctan2(cross, directions @ directions.T)


def anchor_frames(rolling: bool) -> list[np.ndarray]:
    """Pairwise look-direction angles of the anchor runs in the dihedral's and the plate's frame."""
    radar, times = canonical_radar_m(), pulse_times_s()
    dihedral_center = 0.5 * (
        DIHEDRAL_TRIANGLES.reshape(-1, 3).min(0) + DIHEDRAL_TRIANGLES.reshape(-1, 3).max(0)
    )
    attitude = rolling_attitude()

    def plate_pose(t):
        if rolling:
            p, _, rotation, _ = oscillation_pose(ROLLING_CENTER_M, attitude, ROLL, t)
            return p, rotation
        return np.asarray(ROLLING_CENTER_M, float), cs.rotation_matrix(attitude)

    dihedral = look_directions(radar, times, lambda t: (FOLD_M, DIHEDRAL_ROTATION), dihedral_center)
    plate = look_directions(radar, times, plate_pose, np.zeros(3))
    return [angles_rad(dihedral), angles_rad(plate)]


# ===========================================================================
# setup: host-only guards (run nothing)
# ===========================================================================


def test_setup_meshes():
    """The plates partition the joined dihedral; plate B is plate A mirrored in y = z."""
    assert DIHEDRAL_TRIANGLES.shape == (64, 3, 3)
    np.testing.assert_array_equal(np.concatenate([PLATE_A, PLATE_B]), DIHEDRAL_TRIANGLES)
    assert np.all(PLATE_A[..., 2] == 0) and np.all(PLATE_B[..., 1] == 0)
    swap = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
    np.testing.assert_array_equal(PLATE_B, (PLATE_A @ swap.T)[:, ::-1])
    for plate, key in ((PLATE_A, "a"), (PLATE_B, "b")):
        normals = np.cross(plate[:, 1] - plate[:, 0], plate[:, 2] - plate[:, 0])
        np.testing.assert_allclose(
            normals / np.linalg.norm(normals, axis=1, keepdims=True),
            np.broadcast_to(PLATE_NORMALS[key], normals.shape),
            atol=1e-15,
        )
    edges = np.linalg.norm(DIHEDRAL_TRIANGLES - np.roll(DIHEDRAL_TRIANGLES, 1, axis=1), axis=2)
    assert edges.max() < MAX_TILE_M, "no dihedral triangle may split into tiles"
    assert cs.midpoint_split_bound(list(DIHEDRAL_TRIANGLES), MAX_TILE_M) == 64
    for k in "ab":
        assert all(float(np.float32(v)) == v for v in PLATE_VELOCITY_MPS[k])
    assert all(float(np.float32(v)) == v for v in BOX_VELOCITY_MPS)


def all_configs() -> dict:
    """Every run and refusal config by name."""
    return {name: build() for name, (build, _) in {**RUNS, **REFUSALS}.items()}


def test_setup_configs():
    """Every config binds every model, round-trips through YAML and has the expected slots."""
    for name, config in all_configs().items():
        assert not cs.numeric_strings(config), (name, cs.numeric_strings(config))
        assert cs.bound_models(config) == set(config["models"]), name
        text = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False)
        assert yaml.load(text, Loader=cs._ConfigLoader) == config, name
        mechanism = config["models"][cs.MECHANISM_MODEL]
        stage = next(s for s in config["stages"].values() if s["type"] == cs.SCATTER)
        assert stage["models"]["mechanism"] == [cs.MECHANISM_MODEL], name
        if name.startswith("sbr"):
            assert mechanism["type"] == SBR and set(mechanism["models"]) == {
                "scene",
                "timeline",
                "platform",
            }
        else:
            assert mechanism["type"] == SCENE_SBR, name
            assert set(mechanism["models"]) == {"meshes", "timeline", "platform"}, name
            assert "surface" not in mechanism["models"]
            assert "anchor_max_s" not in mechanism["params"]
        assert set(mechanism["params"]) - {"diagnostics"} == set(solver()), name
    configs = all_configs()
    assert configs["scene-joined"]["models"][cs.MECHANISM_MODEL]["params"] == solver()
    assert configs["sbr-joined"]["models"][cs.MECHANISM_MODEL]["params"] == solver()
    for override in SAR_OVERRIDES:
        section, key = override.split("=", 1)[0].split(".")[:2]
        assert key in configs["scene-split"][section], override


@pytest.mark.parametrize("case", ["static", "oscillating", "translating"])
def test_setup_seed_discovery(case):
    """At every transmission the seeds find exactly the 64 mirror pairs, 1 mm inside.

    The plates are posed per transmission as each case moves them; the joined numbering
    (plate A 0-31, plate B 32-63) names the faces of either form.
    """
    radar, times = sar_radar_m(), pulse_times_s()
    worst = math.inf
    for r, t in zip(radar, times, strict=True):
        poses = plate_poses(case, t)
        scene = np.concatenate([posed(PLATE_A, *poses["a"]), posed(PLATE_B, *poses["b"])])
        found, margin = seed_candidates(r, scene)
        assert found == mirror_pairs(), (case, t, sorted(found ^ mirror_pairs()))
        worst = min(worst, margin)
    print(
        f"{case}: {len(mirror_pairs())} candidates at every transmission, "
        f"worst margin {worst * 1e3:.2f} mm"
    )
    assert len(mirror_pairs()) == CANDIDATES
    assert worst >= SEED_MARGIN_M


def test_setup_occlusion_rows():
    """The box hides the whole dihedral at rows 5-7 and none of it at rows 0-3 (1 cm margin)."""
    classes = []
    for row, (r, t) in enumerate(zip(sar_radar_m(), pulse_times_s(), strict=True)):
        kind, margin = occlusion_row(r, t)
        classes.append(kind)
        print(f"row {row}: {kind}, margin {margin * 100:+.1f} cm")
    assert [i for i, k in enumerate(classes) if k == "visible"] == list(VISIBLE_ROWS)
    assert [i for i, k in enumerate(classes) if k == "hidden"] == list(HIDDEN_ROWS)
    # the box stays inside the SAR support (+-150 m of the 1000 m SRP range)
    ranges = np.linalg.norm(box_corners_m(0.0) - sar_radar_m()[0], axis=1)
    assert np.all(np.abs(ranges - 1000.0) < 140.0)


def test_setup_doppler_reference():
    """The FD of |r_A - r_B| matches the closed form; exit-face Doppler is far off.

    The check separates the exact path-length rate from per-exit-face Doppler by far more
    than its tolerance.

    Translating plates: dr_X/dt = 2 (u_X . n_X) n_X, so dL/dt = w . (dr_A/dt - dr_B/dt),
    w = unit(r_A - r_B). A carrier given its exit plate's velocity would have range rate
    u_X . s (s the unit look vector), which differs from L'/2 by at least the printed amount.
    """
    worst_fd, separation_min, rates = 0.0, math.inf, []
    for r, t in zip(sar_radar_m(), pulse_times_s(), strict=True):
        poses = plate_poses("translating", t)
        images = {k: plane_image(r, o, rot @ PLATE_NORMALS[k]) for k, (o, rot) in poses.items()}
        w = cs.unit(images["a"] - images["b"])
        rate = {
            k: 2
            * np.dot(PLATE_VELOCITY_MPS[k], DIHEDRAL_ROTATION @ PLATE_NORMALS[k])
            * (DIHEDRAL_ROTATION @ PLATE_NORMALS[k])
            for k in "ab"
        }
        closed = float(w @ (rate["a"] - rate["b"])) / 2
        fd = half_path_rate_mps(r, "translating", t)
        worst_fd = max(worst_fd, abs(fd - closed))
        s = cs.unit(FOLD_M - r)
        naive = [float(np.dot(PLATE_VELOCITY_MPS[k], s)) for k in "ab"]
        separation_min = min(separation_min, max(abs(n - fd) for n in naive))
        rates.append(fd)
    osc = [
        half_path_rate_mps(r, "oscillating", t)
        for r, t in zip(sar_radar_m(), pulse_times_s(), strict=True)
    ]
    print(
        f"translating L'/2 {np.round(rates, 4).tolist()} m/s, FD error {worst_fd:.2e} m/s, "
        f"exit-face model off by >= {separation_min:.3f} m/s; "
        f"oscillating L'/2 {np.round(osc, 4).tolist()}"
    )
    assert worst_fd <= 1e-6
    assert separation_min >= 50 * RANGE_RATE_TOL_MPS


def test_setup_doppler_carried_reference():
    """Where each Doppler reference holds, and what the carried reference separates.

    Static and translating: the foot of the radar's perpendicular to the fold stays within
    1 cm of the fold center, inside the 0.36 m fold, so |r_A - r_B| is the carried paths'
    length within the near-field spread. Oscillating: pitch and yaw tilt the fold
    and the foot leaves the plates, so the image reference does not stand for any carried
    path; the per-carrier reference (exit material points at the triangle centroids here)
    differs from sbr's rigid-body velocity at e by far more than the tolerance.
    """
    radar, times = sar_radar_m(), pulse_times_s()
    for case in ("static", "translating"):
        feet = [abs(fold_foot_offset_m(r, case, t)) for r, t in zip(radar, times, strict=True)]
        assert max(feet) <= 0.01, (case, feet)
    centroids = {"a": PLATE_A.mean(axis=1), "b": PLATE_B.mean(axis=1)}
    feet, image_gap, separation = [], 0.0, 0.0
    for r, t in zip(radar, times, strict=True):
        feet.append(fold_foot_offset_m(r, "oscillating", t))
        p, v, rotation, w = oscillation_pose(FOLD_M, DIHEDRAL_ATTITUDE, OSCILLATION, t)
        image_rate = half_path_rate_mps(r, "oscillating", t)
        for key in "ab":
            for local in centroids[key]:
                length = carried_path_length_m(r, "oscillating", t, key, local)
                rate = carried_half_rate_mps(r, "oscillating", t, key, local)
                e = r + length / 2 * cs.unit(p + rotation @ local - r)
                rigid = float(cs.unit(e - r) @ (v + np.cross(w, e - p)))
                image_gap = max(image_gap, abs(image_rate - rate))
                separation = max(separation, abs(rigid - rate))
    print(
        f"oscillating: fold foot {np.round(feet, 3).tolist()} m; image reference off the carried "
        f"paths by up to {image_gap:.3f} m/s; sbr's rigid-body velocity at e by up to "
        f"{separation:.3f} m/s"
    )
    assert max(abs(f) for f in feet) > cs.DIHEDRAL_FOLD_M / 2
    assert separation >= 50 * RANGE_RATE_TOL_MPS


def test_setup_anchor_geometry():
    """Rolling: pairs differ by > 4 coverage_rad in the plate's frame; static: < coverage_rad / 2.

    Static: every look direction lies within coverage_rad / 2 of transmission 0's in both frames.
    """
    dihedral, plate = anchor_frames(rolling=True)
    off_diagonal = ~np.eye(PULSES, dtype=bool)
    print(
        f"rolling plate: closest pair {plate[off_diagonal].min() * 1e3:.3f} mrad; "
        f"dihedral spread {dihedral.max() * 1e3:.3f} mrad"
    )
    assert plate[off_diagonal].min() > 4 * ANCHOR_COVERAGE_RAD
    for frame in anchor_frames(rolling=False):
        assert frame[0].max() < ANCHOR_COVERAGE_RAD / 2


# ===========================================================================
# Split: two plates as two instances equal one mesh
# ===========================================================================


@pytest.mark.parametrize("reference", ["scene-joined", "sbr-joined"])
def test_split_carriers_equal_one_mesh(runs, reference):
    """Every row's lit carriers of the split dihedral match the joined dihedral's one to one.

    Each lit PO tile carries the id of the plate it lies on; every row has 64 lit paths.
    """
    split, joined = collection_rows(runs("scene-split")), collection_rows(runs(reference))
    worst_m = worst_ratio = 0.0
    for row, (a, b) in enumerate(zip(split, joined, strict=True)):
        carriers = lit(a)
        assert len(carriers.paths()) == CANDIDATES, (row, len(carriers.paths()))
        position_m, ratio = match(carriers, lit(b))
        worst_m, worst_ratio = max(worst_m, position_m), max(worst_ratio, ratio)
        tiles = carriers.tiles()
        local = (tiles.position_m - FOLD_M) @ DIHEDRAL_ROTATION
        on_a = np.abs(local[:, 2]) <= 1e-9
        assert np.all(tiles.instance[on_a] == ID_A) and np.all(tiles.instance[~on_a] == ID_B), row
        assert np.count_nonzero(on_a) == 32 and len(tiles) == 64, row
    print(
        f"split vs {reference}: worst position {worst_m:.2e} m, amplitude {worst_ratio:.3f} x bound"
    )


@pytest.mark.parametrize("reference", ["scene-joined", "sbr-joined"])
def test_split_raw_iq_equals_one_mesh(runs, reference):
    """Raw IQ of the split dihedral within 1e-5 of the joined run's peak (premise Lambda <= 3)."""
    split, joined = runs("scene-split"), runs(reference)
    premise = incoherence(collection_rows(split), collection_rows(joined))
    print(f"incoherence {premise:.3f}")
    assert premise <= INCOHERENCE_MAX
    expected = raw_iq(joined)
    assert_iq_close(raw_iq(split), expected, float(np.abs(expected).max()), f"split vs {reference}")


# ===========================================================================
# Parity: one mesh through scene_sbr equals sbr
# ===========================================================================


def test_parity_static_path_set_and_carriers(runs):
    """Same 64 lit paths per row, carriers within the split tolerance, raw IQ within 1e-5."""
    scene_run, sbr_run = runs("scene-joined"), runs("sbr-joined")
    scene, sbr = collection_rows(scene_run), collection_rows(sbr_run)
    for row, (a, b) in enumerate(zip(scene, sbr, strict=True)):
        assert len(lit(a).paths()) == len(lit(b).paths()) == CANDIDATES, row
        match(lit(a), lit(b))
    assert incoherence(scene, sbr) <= INCOHERENCE_MAX
    expected = raw_iq(sbr_run)
    assert_iq_close(raw_iq(scene_run), expected, float(np.abs(expected).max()), "scene_sbr vs sbr")


def test_parity_oscillating_path_set_and_carriers(runs):
    """Oscillating dihedral: same 64 lit paths per row, positions and amplitudes as sbr.

    PO tiles carry v + w x (s - p) in both (within one float32 rounding each). Path
    velocities follow the path-length rate in scene_sbr and are checked by the doppler checks
    (test_doppler_*), not here.
    """
    scene, sbr = (
        collection_rows(runs("scene-oscillating")),
        collection_rows(runs("sbr-oscillating")),
    )
    for row, (a, b) in enumerate(zip(scene, sbr, strict=True)):
        assert len(lit(a).paths()) == len(lit(b).paths()) == CANDIDATES, row
        match(lit(a).tiles(), lit(b).tiles(), velocity="f32")
        match(lit(a).paths(), lit(b).paths(), velocity=None)


# ===========================================================================
# Shadow: a box hides another instance at known rows
# ===========================================================================


def test_shadow_hidden_rows_keep_only_the_box(runs):
    """Rows 5-7: the lit carriers are exactly the box-alone run's; nothing of the dihedral."""
    occluded, box = collection_rows(runs("scene-occluded")), collection_rows(runs("scene-box"))
    for row in HIDDEN_ROWS:
        carriers = lit(occluded[row])
        assert not np.any(np.isin(carriers.instance[carriers.order == 1], [ID_A, ID_B])), row
        assert len(carriers.paths()) == 0, row
        match(carriers, lit(box[row]))


def test_shadow_visible_rows_equal_the_separate_runs(runs):
    """Rows 0-3: the lit carriers are the dihedral-alone run's plus the box-alone run's."""
    occluded = collection_rows(runs("scene-occluded"))
    dihedral, box = collection_rows(runs("scene-split")), collection_rows(runs("scene-box"))
    for row in VISIBLE_ROWS:
        assert len(lit(occluded[row]).paths()) == CANDIDATES, row
        match(lit(occluded[row]), lit(dihedral[row]) + lit(box[row]))
    partial = lit(occluded[4])
    print(f"row 4 (partly hidden): {len(partial.paths())} lit paths")
    assert len(partial.paths()) <= CANDIDATES


def test_shadow_raw_iq(runs):
    """Hidden rows equal the box alone, visible rows the sum of the two separate runs (1e-5)."""
    occluded_run, dihedral_run, box_run = (
        runs("scene-occluded"),
        runs("scene-split"),
        runs("scene-box"),
    )
    occluded = collection_rows(occluded_run)
    assert incoherence(occluded, collection_rows(dihedral_run)) <= INCOHERENCE_MAX
    iq, dihedral, box = raw_iq(occluded_run), raw_iq(dihedral_run), raw_iq(box_run)
    scale = float(np.abs(dihedral).max())
    hidden, visible = list(HIDDEN_ROWS), list(VISIBLE_ROWS)
    assert_iq_close(iq[hidden], box[hidden], scale, "hidden rows vs box alone")
    assert_iq_close(iq[visible], dihedral[visible] + box[visible], scale, "visible rows vs the sum")


# ===========================================================================
# Doppler: path range rate from the exact path-length rate
# ===========================================================================


def assert_path_doppler(rows: list[Row], case: str, reference: str = "image") -> None:
    """Every row: 64 lit paths, s . v = L'/2 and |e - r| = L/2 within the doppler tolerances.

    reference "image": L = |r_A - r_B|, one value per row (static and translating cases).
    reference "carried": L is the length of the path each carrier
    carries, through its exit material point (exit_material_point), per carrier.
    """
    worst_rate = worst_range = 0.0
    for row in rows:
        paths = lit(row).paths()
        assert len(paths) == CANDIDATES
        offset = paths.position_m - row.tx_m
        ranges = np.linalg.norm(offset, axis=1)
        rates = np.einsum("ij,ij->i", offset / ranges[:, None], paths.velocity_mps)
        if reference == "image":
            expected_rate = half_path_rate_mps(row.tx_m, case, row.time_s)
            expected_range = image_path_length_m(row.tx_m, plate_poses(case, row.time_s)) / 2
        else:
            poses = plate_poses(case, row.time_s)
            exits = [exit_material_point(row.tx_m, point, poses) for point in paths.position_m]
            expected_rate = np.array(
                [carried_half_rate_mps(row.tx_m, case, row.time_s, k, x) for k, x in exits]
            )
            expected_range = np.array(
                [carried_path_length_m(row.tx_m, case, row.time_s, k, x) / 2 for k, x in exits]
            )
        worst_rate = max(worst_rate, float(np.max(np.abs(rates - expected_rate))))
        worst_range = max(worst_range, float(np.max(np.abs(ranges - expected_range))))
    print(f"{case}: worst range rate error {worst_rate:.3e} m/s, range error {worst_range:.3e} m")
    assert worst_rate <= RANGE_RATE_TOL_MPS
    assert worst_range <= PATH_RANGE_TOL_M


def test_doppler_two_motions_path_range_rate(runs):
    """Plates translating differently: s . v = L'/2 for every path carrier (2e-3 m/s)."""
    assert_path_doppler(collection_rows(runs("scene-translating")), "translating")


def test_doppler_two_motions_tiles_follow_their_own_instance(runs):
    """Each plate's tiles carry exactly its own velocity and step by u dt between rows."""
    rows = collection_rows(runs("scene-translating"))
    velocity = {
        ID_A: np.float32(PLATE_VELOCITY_MPS["a"]),
        ID_B: np.float32(PLATE_VELOCITY_MPS["b"]),
    }
    worst = 0.0
    for previous, row in zip(rows[:-1], rows[1:], strict=True):
        tiles = (row.order == 1) & (row.amplitude != 0)  # every tile of both plates is lit
        assert np.count_nonzero(tiles) == 64 and np.all(previous.amplitude[tiles] != 0)
        for mesh_id, u in velocity.items():
            columns = tiles & (row.instance == mesh_id)
            assert np.count_nonzero(columns) == 32
            np.testing.assert_array_equal(row.velocity_mps[columns], np.broadcast_to(u, (32, 3)))
            step = row.position_m[columns] - previous.position_m[columns]
            expected = u.astype(np.float64) * (row.time_s - previous.time_s)
            worst = max(worst, float(np.max(np.abs(step - expected))))
    print(f"tile steps against u dt: worst {worst:.2e} m")
    assert worst <= STEP_TOL_M


def test_doppler_oscillating_dihedral_path_range_rate(runs):
    """A rigidly oscillating dihedral: s . v = L'/2 of the path each carrier carries (2e-3 m/s).

    Pitch and yaw tilt the fold, so the foot of the radar's perpendicular leaves the plates
    (up to 1.14 m off) and |r_A - r_B| is no carried path; each carrier is checked against
    its own path through its exit material point.
    """
    assert_path_doppler(collection_rows(runs("scene-oscillating")), "oscillating", "carried")


# ===========================================================================
# Determinism
# ===========================================================================


def test_determinism_repeat_is_byte_identical(runs):
    """The same config twice: every carrier, signal and image file byte for byte."""
    first, second = runs("scene-occluded"), runs("scene-occluded-repeat")
    files = 0
    for pattern in (
        "block-*-carrier-*le",
        "block-*-signal-data.c64le",
        "block-*-product-data.c64le",
    ):
        a, b = sorted(first.files(pattern)), sorted(second.files(pattern))
        assert a and [p.name for p in a] == [p.name for p in b], pattern
        for x, y in zip(a, b, strict=True):
            assert x.read_bytes() == y.read_bytes(), x.name
            files += 1
    print(f"{files} files identical")


@pytest.mark.parametrize("tx_per_block", [1, 4])
def test_determinism_block_sizes(runs, tx_per_block):
    """1 and 4 rows per block against 2, row by row.

    Amplitudes and velocities bit for bit; positions bit for bit when the blocks' anchors
    agree (else within 1e-9 m); the labels of every column a row uses; the raw IQ bitwise
    with equal anchors, else within 1e-6 of its peak.
    """
    reference, candidate = runs("scene-occluded"), runs(f"scene-occluded-tx{tx_per_block}")
    a_rows, b_rows = collection_rows(reference), collection_rows(candidate)

    def anchors(run):
        return {tuple(cs.written_carrier_field(run, b, "anchor")) for b in cs.written_blocks(run)}

    same_anchor = anchors(reference) == anchors(candidate) and len(anchors(reference)) == 1
    for row, (a, b) in enumerate(zip(a_rows, b_rows, strict=True)):
        assert a.amplitude.view(np.uint8).tobytes() == b.amplitude.view(np.uint8).tobytes(), row
        np.testing.assert_array_equal(a.velocity_mps, b.velocity_mps)
        if same_anchor:
            np.testing.assert_array_equal(a.position_m, b.position_m)
        else:
            assert np.max(np.abs(a.position_m - b.position_m)) <= POSITION_TOL_M, row
        used = a.amplitude != 0
        np.testing.assert_array_equal(a.order[used], b.order[used])
        np.testing.assert_array_equal(a.instance[used], b.instance[used])
    iq_a, iq_b = raw_iq(reference), raw_iq(candidate)
    if same_anchor:
        assert iq_a.astype(np.complex64).tobytes() == iq_b.astype(np.complex64).tobytes()
    else:
        assert np.max(np.abs(iq_a - iq_b)) <= 1e-6 * np.max(np.abs(iq_a))


# ===========================================================================
# Capacity
# ===========================================================================


@pytest.mark.parametrize("name", ["scene-split-capacity-1", "scene-split-capacity-63"])
def test_capacity_overflow_is_a_work_limit(refused, name):
    """Fewer slots than the 64 candidates: the run fails with the work limit, writes no signal."""
    code, stderr, run = refused(name)
    tail = stderr[-2000:]
    print(f"{name}: exit {code}: {tail.strip()[-300:]}")
    assert code in (1, 2), f"exit {code} (accepted, or not a clean failure): {run.directory}"
    assert re.search(CAPACITY_REFUSAL, stderr.strip().splitlines()[-1]), tail
    assert not (run.files("block-*-signal-*") + run.files("block-*.c64")), "signal written"


def test_capacity_exactly_enough_slots_runs(runs):
    """max_paths_per_row = 64 runs and fills every slot in every row (nothing truncated)."""
    for row in collection_rows(runs("scene-split-exact-capacity")):
        assert len(lit(row).paths()) == CANDIDATES


def test_capacity_sbr_control_reports_work_limit(refused):
    """Control: sbr's own overflow names the work limit the same way."""
    code, stderr, _ = refused("sbr-joined-capacity-1")
    last = stderr.strip().splitlines()[-1]
    assert code in (1, 2) and re.search(CAPACITY_REFUSAL, last), stderr[-2000:]


# ===========================================================================
# Anchors (diagnostics: true is the observable)
# ===========================================================================


def test_anchors_rolling_mesh_anchors_every_transmission(runs):
    """In the rolling plate's frame no two transmissions are within coverage_rad: all 8 anchor."""
    anchors = anchors_of(runs("anchors-rolling"))
    print(f"rolling: anchors {anchors}")
    assert anchors == list(range(PULSES))


def test_anchors_static_scene_keeps_first_and_last(runs):
    """No roll: every direction stays within coverage_rad of the first; anchors 0 (and 7)."""
    anchors = anchors_of(runs("anchors-static"))
    print(f"static: anchors {anchors}")
    assert anchors in ([0], [0, PULSES - 1])


# ===========================================================================
# Diagnostics
# ===========================================================================


def test_diagnostics_off_writes_none(runs):
    """diagnostics defaults to false: no diagnostics line and no diagnostics file."""
    run = runs("scene-split")
    assert diagnostics_traces(run) == []


def test_diagnostics_on_reports_and_changes_nothing(runs):
    """diagnostics: true reports the anchors; carriers, signal and image stay byte-identical."""
    quiet, verbose = runs("scene-split"), runs("scene-split-diagnostics")
    anchors = anchors_of(verbose)
    assert anchors and anchors[0] == 0 and anchors == sorted(set(anchors))
    assert all(0 <= a < PULSES for a in anchors)
    for pattern in (
        "block-*-carrier-*le",
        "block-*-signal-data.c64le",
        "block-*-product-data.c64le",
    ):
        a, b = sorted(quiet.files(pattern)), sorted(verbose.files(pattern))
        assert a and [p.name for p in a] == [p.name for p in b], pattern
        for x, y in zip(a, b, strict=True):
            assert x.read_bytes() == y.read_bytes(), x.name
