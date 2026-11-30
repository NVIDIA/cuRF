# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Variant configs, procedural meshes and carrier readers of the complex-scene checks.

The complex_scene/test_*.py modules, test_scatter_mechanisms.py, test_ship_motion.py and the
ship_sea tests build their configs here: a canonical example config with its point scatter
stage bound to an curf.complex_scene mechanism (points, po or sbr) over a mesh model; the
procedural PEC plates, spheres, dihedrals and trihedrals with their poses and tile counts; the
PO mesh cases; and readers of the carriers the writers record. Generated configs land under
the complex-scene example's data/output/physics. The models are described in
docs/explanation/simulation/physics/complex-scene-scattering.md and the parameters in
docs/reference/simulation/plugins/complex_scene.md.
"""

import copy
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import curf_pipeline  # on sys.path via conftest
import numpy as np
import test_pd  # target placements and readers of the PD checks
import test_sar  # target placement, grid and readers of the SAR checks
import yaml
from radar_physics import SPEED_OF_LIGHT_MPS

ROOT = curf_pipeline.ROOT
VARIANT_DIRECTORY = "examples/simulation/scenarios/sar/complex-scene/data/output/physics"

SCATTER = "curf.simulation.stage.scatter"
COMPLEX_MECHANISM = "curf.complex_scene."  # + points, po or sbr
SCHEDULE = "curf.simulation.stage.schedule"
MESH_MODEL = "complex_mesh"
MECHANISM_MODEL = "complex_mechanism"


# ---------------------------------------------------------------------------
# Config loading and the variant builder
# ---------------------------------------------------------------------------


class _ConfigLoader(yaml.SafeLoader):
    """SafeLoader that reads exponent-only floats such as 1e-06 as floats.

    PyYAML follows YAML 1.1, which reads `1e-06` (no dot) as a string; the
    SAR configs use that form for sar_toa1_s/sar_toa2_s. A round trip
    through plain SafeLoader would write them back as quoted strings.
    """


_ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


class _ConfigDumper(yaml.SafeDumper):
    """SafeDumper that writes shared lists in full instead of as YAML aliases."""

    def ignore_aliases(self, data):
        return True


NUMERIC_TEXT = re.compile(r"^[-+]?(?:[0-9][0-9_]*\.?[0-9_]*|\.[0-9_]+)(?:[eE][-+]?[0-9]+)?$")


def load_config(path: str) -> dict:
    """Load a config, relative to the repository root, with the config YAML loader."""
    return yaml.load((ROOT / path).read_text(), Loader=_ConfigLoader)


def numeric_strings(value, where: str = "$") -> list[str]:
    """Paths of string scalars that look like numbers (a YAML-1.1 misread)."""
    if isinstance(value, dict):
        return [p for key, item in value.items() for p in numeric_strings(item, f"{where}.{key}")]
    if isinstance(value, list):
        return [p for i, item in enumerate(value) for p in numeric_strings(item, f"{where}[{i}]")]
    return [where] if isinstance(value, str) and NUMERIC_TEXT.match(value) else []


def mechanism_type(config: dict, stage: dict) -> str:
    """The type of the mechanism a scatter stage binds."""
    return config["models"][stage["models"]["mechanism"][0]]["type"]


def point_scatter_stage(config: dict) -> str:
    """Name of the config's single scatter stage that binds no complex-scene mechanism."""
    names = [
        name
        for name, stage in config["stages"].items()
        if stage["type"] == SCATTER
        and not mechanism_type(config, stage).startswith(COMPLEX_MECHANISM)
    ]
    assert len(names) == 1, f"expected one point {SCATTER} stage, found {names}"
    return names[0]


def point_scene_model(config: dict) -> str:
    """Name of the curf.simulation.scene.points model bound to the point stage's mechanism."""
    mechanism = config["stages"][point_scatter_stage(config)]["models"]["mechanism"][0]
    return config["models"][mechanism]["models"]["scene"]


def mechanism_model(config: dict, solver: dict) -> dict:
    """Return the complex-scene mechanism model for `solver`.

    `solver` holds the mechanism's params plus "method" (points, po or sbr), which picks the
    type curf.complex_scene.<method>.

    Every method binds the mesh model as `scene`; sbr also binds the timeline and
    platform that the config's schedule stage places the pulses with (SBR discovers its
    candidates at anchor transmissions of that collection).
    """
    method = solver["method"]
    models = {"scene": MESH_MODEL}
    if method == "sbr":
        names = [name for name, stage in config["stages"].items() if stage["type"] == SCHEDULE]
        assert len(names) == 1, f"expected one {SCHEDULE} stage, found {names}"
        schedule = config["stages"][names[0]]["models"]
        models.update({"timeline": schedule["timeline"], "platform": schedule["platform"]})
    model = {"type": COMPLEX_MECHANISM + method, "models": models}
    params = {key: value for key, value in solver.items() if key != "method"}
    if params:
        model["params"] = params
    return model


def set_solver(config: dict, solver: dict) -> None:
    """Replace the config's complex-scene mechanism with the one for `solver`."""
    config["models"][MECHANISM_MODEL] = mechanism_model(config, solver)


def solver_params(config: dict) -> dict:
    """The complex-scene mechanism's params plus its "method" (the inverse of set_solver)."""
    model = config["models"][MECHANISM_MODEL]
    assert model["type"].startswith(COMPLEX_MECHANISM), model["type"]
    return {"method": model["type"][len(COMPLEX_MECHANISM) :], **model.get("params", {})}


MESH_MOTION_MODEL = f"{MESH_MODEL}_motion"


def bind_mesh_motion(config: dict, position_m, velocity_m_s, attitude, model: str = MESH_MODEL):
    """Bind the mesh model to a constant-velocity body motion referenced to its epoch.

    The motion is an curf.simulation.platform.linear model named <model>_motion; with no body
    transform the mesh sits at position_m + velocity_m_s * t, turned by attitude.
    """
    motion = f"{model}_motion"
    config["models"][motion] = {
        "type": "curf.simulation.platform.linear",
        "params": {
            "reference_epoch_gps_ns": config["models"][model]["params"]["epoch_gps_ns"],
            "position_m": [float(v) for v in position_m],
            "velocity_m_s": [float(v) for v in velocity_m_s],
            "attitude": [float(v) for v in attitude],
        },
    }
    config["models"][model]["models"] = {"kinematics": [motion]}


def bound_models(config: dict) -> set[str]:
    """Every model a stage binds, directly or through other models' bindings."""
    pending = []
    for stage in config["stages"].values():
        for value in stage.get("models", {}).values():
            pending += value if isinstance(value, list) else [value]
    bound = set()
    while pending:
        name = pending.pop()
        if name in bound:
            continue
        bound.add(name)
        for value in config["models"][name].get("models", {}).values():
            pending += value if isinstance(value, list) else [value]
    return bound


def build_variant(config: dict, targets: list[dict]) -> dict:
    """The canonical config with its point scatter stage bound to the complex mechanism.

    The stage keeps its name and every other binding, so every flow from
    <stage>.carrier (to synthesize and to any writer) is unchanged; only its
    mechanism becomes curf.complex_scene.points over a mesh model holding
    `targets`. The mechanism provides no truth, so any truth output and the flows
    and execution outputs that read it are removed. Models nothing binds any more
    are dropped, because the composer rejects unused models.
    """
    variant = copy.deepcopy(config)
    stage_name = point_scatter_stage(variant)
    point_scene = variant["models"][point_scene_model(variant)]["params"]

    variant["stages"][stage_name]["models"]["mechanism"] = [MECHANISM_MODEL]
    variant["models"][MESH_MODEL] = {
        "type": "curf.complex_scene.mesh",
        "params": {"epoch_gps_ns": point_scene["epoch_gps_ns"], "targets": copy.deepcopy(targets)},
    }
    set_solver(variant, {"method": "points"})

    truth = f"{stage_name}.truth"
    variant["flows"] = [flow for flow in variant["flows"] if flow[0] != truth]
    execution = variant["execution"]
    if "outputs" in execution:
        execution["outputs"] = [output for output in execution["outputs"] if output != truth]

    bound = bound_models(variant)
    variant["models"] = {name: model for name, model in variant["models"].items() if name in bound}
    return variant


def write_config(config: dict, name: str, source: str) -> str:
    """Write a generated config beneath complex-scene; return its repo path.

    The file is regenerated on every run; each run directory keeps its own
    copy of the config it ran, so nothing of an earlier run is lost.
    """
    path = Path(VARIANT_DIRECTORY) / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = f"# Generated by complex_scene_variants.py from {source}; do not edit.\n"
    body = yaml.dump(config, Dumper=_ConfigDumper, sort_keys=False, default_flow_style=False)
    (ROOT / path).write_text(header + body)
    return str(path)


# ---------------------------------------------------------------------------
# Point targets, overrides and readers
# ---------------------------------------------------------------------------


def flow_yaml(value) -> str:
    """A value as YAML flow text for a --set override; floats keep their repr."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {flow_yaml(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(flow_yaml(item) for item in value) + "]"
    return repr(value)


def point_target(position_m, velocity_m_s, rcs_m2: float, coefficient=(1, 0), target_id=1) -> dict:
    """One fixed-RCS target with the keys both scene models accept."""
    return {
        "id": target_id,
        "position_m": [float(v) for v in position_m],
        "velocity_m_s": [float(v) for v in velocity_m_s],
        "rcs_sqm": float(rcs_m2),
        "coefficient": list(coefficient),
    }


@dataclass(frozen=True)
class Case:
    """A point-parity case: one canonical config run with the same targets on both paths."""

    name: str
    product: str  # "sar" or "pd"
    config: str  # canonical config, relative to the repository root
    targets: tuple  # target dicts, the same for both runs
    overrides: tuple[str, ...]  # every override except the target list, both runs
    baseline_overrides: tuple[str, ...] = ()  # point-scene-only overrides


def without_sar_target(overrides: list[str]) -> tuple[str, ...]:
    """test_sar's overrides minus its own target, which each case replaces."""
    kept = tuple(o for o in overrides if not o.startswith("models.scene.params.targets="))
    assert len(kept) == len(overrides) - 1, "test_sar does not set models.scene.params.targets"
    return kept


def transmissions_per_block(config: dict) -> int:
    """T, the most transmissions any block of the config holds (no look-back: its windows)."""
    return max(block["window_count"] for block in config["execution"]["blocks"])


def work_limit_overrides(config: dict, carriers: int) -> tuple[str, ...]:
    """Raise the work limits to T * carriers rows, T the transmissions per block.

    Both scatter stages derive their carrier capacity [T, N] from their models
    (the point stage from its scene's target_capacity, the complex-scene stage from
    its targets or tiles), so only the work limits are sized here.
    """
    limits = config["execution"]["work_limits"]
    rows = transmissions_per_block(config) * carriers
    return (
        f"execution.work_limits.max_carriers={max(limits['max_carriers'], rows)}",
        f"execution.work_limits.max_paths={max(limits['max_paths'], rows)}",
    )


def processed_magnitude(run, case: Case) -> np.ndarray:
    """|final SAR image| [y, x] or |range-Doppler map| [Doppler, range]."""
    if case.product == "pd":
        rdm = test_pd.range_doppler_map(run, test_pd.Radar(test_pd.PD))
        return np.abs(rdm.astype(np.complex128))
    return test_sar.Image(run).magnitude


def peak(magnitude: np.ndarray) -> tuple[int, ...]:
    """Return the index of the largest element of `magnitude`."""
    return tuple(int(i) for i in np.unravel_index(int(magnitude.argmax()), magnitude.shape))


# The carrier tensors the SAR writer records from <scatter>.carrier, as
# block-<n>-carrier-<field>.<dtype>le. The PD configs do not write carriers.
CARRIER_FIELDS = (
    "anchor",
    "entry_pos",
    "velocity",
    "amplitude",
    "instance_id",
    "class_id",
    "bounce_order",
)


def written_carriers(run, field: str) -> dict[str, np.ndarray]:
    """Every block's written tensor of one carrier field, by file name."""
    return {
        path.name: curf_pipeline.tensor(path) for path in run.files(f"block-*-carrier-{field}.*")
    }


def written_columns(run) -> list[int]:
    """Per written block (written_blocks order), its carrier columns N.

    The header's n_carriers must equal the N of entry_pos [T, N, 3], velocity [T, N, 3],
    amplitude [T, N, 1] and the labels [N], with T the header's n_tx.
    """
    columns = []
    for block in written_blocks(run):
        path = run.files(f"block-{block}-carrier-metadata.json")[0]
        meta = json.loads(path.read_text())
        header = meta["header"]
        shapes = {t["name"]: t["shape"] for t in meta["tensors"] if t["present"]}
        rows, count = header["n_tx"], header["n_carriers"]
        for name, width in (("entry_pos", 3), ("velocity", 3), ("amplitude", 1)):
            assert shapes[name] == [rows, count, width], (path.name, name, shapes[name])
        for name in ("instance_id", "class_id", "bounce_order"):
            assert shapes[name] == [count], (path.name, name, shapes[name])
        columns.append(count)
    return columns


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

# The carrier capacity the complex stage derives for one target in the canonical FD
# config ([T, N] = [2, 1]), authored by hand.
AUTHORED_CARRIER_CAPACITY = {
    "outputs": {
        "carrier": {
            "tensors": {
                "arrays_anchor": {"dtype": "f64", "device": "cuda", "shape": [3]},
                "arrays_entry_pos": {"dtype": "f64", "device": "cuda", "shape": [2, 1, 3]},
                "arrays_velocity": {"dtype": "f32", "device": "cuda", "shape": [2, 1, 3]},
                "arrays_amplitude": {"dtype": "c64", "device": "cuda", "shape": [2, 1, 1]},
                "arrays_instance_id": {"dtype": "i64", "device": "cuda", "shape": [1]},
                "arrays_class_id": {"dtype": "u16", "device": "cuda", "shape": [1]},
                "arrays_bounce_order": {"dtype": "u8", "device": "cuda", "shape": [1]},
            }
        }
    }
}


def assert_refused(code: int, diagnostics: str, run, pattern: str) -> None:
    """Exit 1 (runtime) or 2 (configuration), a matching message and no signal."""
    tail = diagnostics[-2000:]
    assert code in (1, 2), f"curf-run exited {code} in {run.directory}; stderr:\n{tail}"
    assert re.search(pattern, diagnostics, re.IGNORECASE), (
        f"no message matching /{pattern}/i in {run.directory}; stderr:\n{tail}"
    )
    signal = run.files("block-*-signal-*") + run.files("block-*.c64")
    assert not signal, f"a refused run wrote signal files: {signal}"


# ===========================================================================
# PO mesh targets: procedural PEC plates and spheres (solver method po)
# ===========================================================================

C = SPEED_OF_LIGHT_MPS
MESH_ID = 1

PEAK_DB_TOLERANCE = 0.2  # mesh peak against the radar-equation reference, SAR FD, TD and PD

# PEC sphere: a = 0.1 m at 10 GHz
# (ka = 20.958) through mesh_po_amplitude_host, refinements 2..6 give +0.43,
# +0.06, +0.13, +0.17 and +0.18 dB over pi a^2 (smooth-sphere PO: +0.186 dB).
# Every sphere here has that ka and refinement 5. PO depends on the geometry
# only through ka, so the same ratio applies at 77 GHz with a scaled radius.
SPHERE_KA = 2 * math.pi * 0.1 * 1.0e10 / C
SPHERE_REFINEMENT = 5
SPHERE_PO_RATIO_DB = 0.17

# Level-0 icosahedron edge over the radius, 4 / sqrt(10 + 2 sqrt 5). A refined
# triangle lies inside its parent's spherical triangle, so no refined edge is
# longer; a max_tile_m above it splits nothing.
ICOSAHEDRON_EDGE_PER_RADIUS = 4 / math.sqrt(10 + 2 * math.sqrt(5))
POSITION_STEP_TOLERANCE_M = 1e-9  # row-to-row tile motion against v * dt

# Mesh variants evaluate PO per tile and row, far more work than one point.
MESH_DEVICE_BUDGET_BYTES = 1 << 30
MESH_HOST_BUDGET_BYTES = 64 << 20


# ---------------------------------------------------------------------------
# Geometry: attitude, tiles and closed-form PO
# ---------------------------------------------------------------------------


def unit(vector) -> np.ndarray:
    """Return `vector` scaled to unit length."""
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def rotation_matrix(attitude) -> np.ndarray:
    """Mesh-to-scene rotation of a unit quaternion [w, x, y, z]: v_scene = q v q*."""
    w, x, y, z = attitude
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quaternion_from_rotation(matrix) -> tuple[float, ...]:
    """[w, x, y, z] of a proper rotation matrix (Shepperd's method)."""
    m = np.asarray(matrix, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * math.sqrt(1 + trace)
        q = (s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = ((m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] >= m[2, 2]:
        s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s)
    else:
        s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4)
    return tuple(float(v) for v in q)


def facing_attitude(normal, roll_rad: float = 0.0) -> tuple[float, ...]:
    """Attitude turning mesh +z to a horizontal `normal`, rolled about it by roll_rad.

    With no roll, mesh +x is horizontal and mesh +y is scene +z; a roll turns
    mesh +x up toward scene +z.
    """
    z_axis = unit(normal)
    assert abs(z_axis[2]) < 1e-12, "every facing normal here is horizontal"
    up = np.array([0.0, 0.0, 1.0])
    level = np.cross(up, z_axis)
    x_axis = math.cos(roll_rad) * level + math.sin(roll_rad) * up
    y_axis = -math.sin(roll_rad) * level + math.cos(roll_rad) * up
    return quaternion_from_rotation(np.column_stack([x_axis, y_axis, z_axis]))


def plate_triangles(width_m: float, height_m: float, subdivisions: int) -> list:
    """make_plate's triangles: subdivisions^2 cells of two triangles in z = 0.

    Which diagonal a cell uses does not change any edge length.
    """
    step_x, step_y = width_m / subdivisions, height_m / subdivisions
    triangles = []
    for i in range(subdivisions):
        for j in range(subdivisions):
            x0, y0 = -width_m / 2 + i * step_x, -height_m / 2 + j * step_y
            x1, y1 = x0 + step_x, y0 + step_y
            a, b, c, d = (np.array(xy + (0.0,)) for xy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
            triangles += [(a, b, c), (a, c, d)]
    return triangles


def edge_lengths(triangle) -> list[float]:
    """|v1 - v0|, |v2 - v1|, |v0 - v2|: edge i joins vertex i and vertex i + 1."""
    return [float(np.linalg.norm(triangle[(i + 1) % 3] - triangle[i])) for i in range(3)]


def bisected_tile_count(triangles, max_edge_m: float) -> int:
    """Tile count under the assumed split rule, longest-edge midpoint bisection.

    A triangle with an edge longer than max_edge_m is cut from the midpoint of
    its longest edge to the opposite vertex, and both halves are split again,
    until every edge is at most max_edge_m. No edge may sit at the limit, where
    rounding would decide.
    """
    count, pending = 0, list(triangles)
    while pending:
        triangle = pending.pop()
        lengths = edge_lengths(triangle)
        assert all(abs(length - max_edge_m) > 1e-9 * max_edge_m for length in lengths), lengths
        longest = int(np.argmax(lengths))
        if lengths[longest] <= max_edge_m:
            count += 1
            continue
        start, end, opposite = (triangle[(longest + i) % 3] for i in range(3))
        middle = 0.5 * (start + end)
        pending += [(start, middle, opposite), (middle, end, opposite)]
    return count


def midpoint_split_bound(triangles, max_edge_m: float) -> int:
    """Tile count under four-way midpoint splitting, level by level until every edge fits.

    A triangle whose longest edge is L becomes 4^q tiles, q = ceil(log2(L / max)).
    plate_object asserts that it also bounds the bisection count.
    """
    total = 0
    for triangle in triangles:
        ratio = max(edge_lengths(triangle)) / max_edge_m
        total += 4 ** max(0, math.ceil(math.log2(ratio)))
    return total


@dataclass(frozen=True)
class MeshObject:
    """A procedural PEC object, its pose and solver settings, and its point reference."""

    shape: str  # "plate", "sphere" or "dihedral"
    procedural: dict  # the mesh.procedural parameters
    position_m: tuple  # mesh origin at the epoch, scene frame
    velocity_m_s: tuple
    attitude: tuple  # [w, x, y, z], mesh frame -> scene frame
    phase_center_m: tuple  # the point reference's position at the epoch
    max_tile_m: float
    polarization: str
    triangle_count: int  # procedural triangles, before splitting
    tile_count: int  # after longest-edge bisection, the assumed rule
    tile_bound: int  # upper bound on the tile count under both midpoint rules; sizes limits


def plate_object(
    center_m,
    toward_radar,
    width_m,
    height_m,
    subdivisions,
    max_tile_m,
    polarization,
    roll_rad=0.0,
    velocity_m_s=(0.0, 0.0, 0.0),
) -> MeshObject:
    """A PEC plate centered on center_m (its phase center) at the epoch, facing toward_radar.

    Width runs along mesh x and height along mesh y; roll_rad turns the plate
    about its normal (facing_attitude).
    """
    triangles = plate_triangles(width_m, height_m, subdivisions)
    tile_count = bisected_tile_count(triangles, max_tile_m)
    tile_bound = midpoint_split_bound(triangles, max_tile_m)
    assert len(triangles) <= tile_count <= tile_bound
    center = tuple(float(v) for v in center_m)
    return MeshObject(
        shape="plate",
        procedural={
            "shape": "plate",
            "width_m": width_m,
            "height_m": height_m,
            "subdivisions": subdivisions,
        },
        position_m=center,
        velocity_m_s=tuple(float(v) for v in velocity_m_s),
        attitude=facing_attitude(toward_radar, roll_rad),
        phase_center_m=center,
        max_tile_m=max_tile_m,
        polarization=polarization,
        triangle_count=len(triangles),
        tile_count=tile_count,
        tile_bound=tile_bound,
    )


def sphere_object(
    specular_m, toward_radar, radius_m, velocity_m_s, max_tile_m, polarization
) -> MeshObject:
    """A PEC icosphere whose specular point, nearest the radar, is specular_m.

    The center is radius_m behind that point. Every edge fits in max_tile_m, so
    no triangle is split and the tile count is 20 * 4^refinement under any rule.
    """
    assert ICOSAHEDRON_EDGE_PER_RADIUS * radius_m < max_tile_m
    center = np.asarray(specular_m, dtype=float) - radius_m * unit(toward_radar)
    triangle_count = 20 * 4**SPHERE_REFINEMENT
    return MeshObject(
        shape="sphere",
        procedural={
            "shape": "sphere",
            "radius_m": float(radius_m),
            "refinement": SPHERE_REFINEMENT,
        },
        position_m=tuple(float(v) for v in center),
        velocity_m_s=tuple(float(v) for v in velocity_m_s),
        attitude=(1.0, 0.0, 0.0, 0.0),
        phase_center_m=tuple(float(v) for v in specular_m),
        max_tile_m=max_tile_m,
        polarization=polarization,
        triangle_count=triangle_count,
        tile_count=triangle_count,
        tile_bound=triangle_count,
    )


# ---------------------------------------------------------------------------
# Mesh cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeshCase:
    """A PO mesh case: a canonical config with a mesh object and its predicted image peak."""

    name: str  # runs and configs are named mesh-<name>
    product: str  # "sar" or "pd"
    mode: str  # "fd", "td" or "pd"
    config: str  # canonical config, relative to the repository root
    mesh_object: MeshObject
    overrides: tuple[str, ...]  # shared by both runs; neither sets a target
    predicted_peak: tuple[int, int]  # SAR [y, x] pixel or PD [Doppler, range] bin


def build_mesh_cases() -> list[MeshCase]:
    """Return the SAR and PD mesh cases with their objects, overrides and predicted peaks."""
    # SAR: test_sar's 5 km/s platform and 61 x 61 grid of 0.05 m pixels. Both
    # phase centers sit on test_sar's target pixel, and both objects face the
    # aperture center, so the aspect spans +-5.8 mrad about broadside. The
    # 0.08 m plate needs three bisection levels under max_tile_m = 0.05 m.
    sar_models = test_sar.load_models(test_sar.FD)
    target_m = np.array(test_sar.TARGET_M)
    toward_aperture = np.mean(test_sar.platform_positions_m(sar_models), axis=0) - target_m
    sar_plate = plate_object(target_m, toward_aperture, 0.08, 0.08, 1, 0.05, "hh")
    sar_sphere = sphere_object(target_m, toward_aperture, 0.1, (0.0, 0.0, 0.0), 0.15, "hh")
    fd_overrides = without_sar_target(test_sar.fd_overrides(1.0))
    td_overrides = without_sar_target(test_sar.scene_overrides(1.0))
    pixel = (test_sar.TARGET_INDEX, test_sar.TARGET_INDEX)

    # PD: test_pd's range a quarter sample before sample 40, and TX loss 2.
    # The plate is stationary at 25 deg azimuth, facing the radar. The sphere's
    # specular point is on +x and closes on Doppler bin +3; ka = 20.958 at
    # 77 GHz gives a = 13 mm.
    radar = test_pd.Radar(test_pd.PD)
    range_m = radar.quarter_sample_early_range(test_pd.RANGE_SAMPLE)
    azimuth_rad = math.radians(25.0)
    plate_center_m = range_m * np.array([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0])
    pd_plate = plate_object(plate_center_m, -plate_center_m, 0.04, 0.04, 1, 0.05, "hh")
    sphere_radius_m = SPHERE_KA * radar.wavelength_m / (2 * math.pi)
    closing_mps = radar.radial_velocity_for_bin(3)
    pd_sphere = sphere_object(
        (range_m, 0.0, 0.0), (-1.0, 0.0, 0.0), sphere_radius_m, (closing_mps, 0.0, 0.0), 0.05, "vv"
    )
    pd_overrides = (f"models.pd_timing.params.tx_loss={test_pd.TX_LOSS!r}",)

    def pd_case(name, mesh_object, doppler_offset):
        return MeshCase(
            name,
            "pd",
            "pd",
            test_pd.PD,
            mesh_object,
            pd_overrides,
            (radar.doppler_zero_bin + doppler_offset, test_pd.RANGE_SAMPLE),
        )

    def sar_case(name, mode, mesh_object):
        config, overrides = {
            "fd": (test_sar.FD, fd_overrides),
            "td": (test_sar.TD, td_overrides),
        }[mode]
        return MeshCase(name, "sar", mode, config, mesh_object, overrides, pixel)

    return [
        sar_case("sar-fd-plate", "fd", sar_plate),
        sar_case("sar-td-plate", "td", sar_plate),
        sar_case("sar-fd-sphere", "fd", sar_sphere),
        sar_case("sar-td-sphere", "td", sar_sphere),
        pd_case("pd-plate", pd_plate, 0),
        pd_case("pd-sphere", pd_sphere, 3),
    ]


MESH_CASES = build_mesh_cases()
MESH_CASE = {case.name: case for case in MESH_CASES}


def finest_resolution_m(case: MeshCase) -> float:
    """Finest range or cross-range -3 dB resolution of the case's collection.

    SAR: test_sar's discrete widths, FD range (33 steps of 5 MHz, 0.805 m) and
    8-pulse cross-range (1.006 m). TD's 20 MHz chirp is coarser in range, so
    the FD value bounds both modes. PD: one 10 ns Barker chip, c dt / 2 = 1.5 m.
    """
    if case.product == "pd":
        return test_pd.Radar(case.config).range_bin_m
    models = test_sar.load_models(test_sar.FD)
    timing = models["timing"]["params"]
    pulses = timing["timing"]["pulse_count"]
    rectangular = test_sar.window_weights("rectangular", timing["sample_count"])
    range_m = test_sar.half_power_width_cycles(rectangular) * C / (2 * test_sar.FD_STEP_HZ)
    spacing_m = test_sar.SPEED_M_S / timing["timing"]["prf_hz"]
    mean_range_m = float(np.mean(test_sar.aperture_ranges_m(models)))
    cross_range_m = (
        test_sar.half_power_width_cycles(test_sar.window_weights("rectangular", pulses))
        * (C / timing["carrier_hz"])
        * mean_range_m
        / (2 * spacing_m)
    )
    return min(range_m, cross_range_m)


# ---------------------------------------------------------------------------
# Mesh variants and readers of the written carriers
# ---------------------------------------------------------------------------


def apply_overrides(config: dict, overrides) -> None:
    """Apply `path=value` override text to a config dictionary, as --set would."""
    for override in overrides:
        path, text = override.split("=", 1)
        *parents, leaf = path.split(".")
        node = config
        for key in parents:
            node = node[key]
        assert leaf in node, f"{override} names a missing entry"
        node[leaf] = yaml.load(text, Loader=_ConfigLoader)


def build_mesh_variant(config: dict, mesh_object: MeshObject, carriers: int | None = None) -> dict:
    """The canonical config with a PO mesh scene in place of its point scatter stage.

    build_variant's stage replacement, with the plug-in's mesh and solver
    parameters instead of a target list. The stage derives its carrier
    capacity [T, N] from the mesh; the work limits (T * carriers rows) are
    raised for `carriers` columns (default: the object's tile bound), and the
    memory budgets for the per-tile work.
    """
    variant = build_variant(config, [])
    epoch_gps_ns = variant["models"][MESH_MODEL]["params"]["epoch_gps_ns"]
    variant["models"][MESH_MODEL]["params"] = {
        "epoch_gps_ns": epoch_gps_ns,
        "mesh": {"procedural": dict(mesh_object.procedural), "id": MESH_ID},
    }
    bind_mesh_motion(
        variant, mesh_object.position_m, mesh_object.velocity_m_s, mesh_object.attitude
    )
    set_solver(
        variant,
        {
            "method": "po",
            "polarization": mesh_object.polarization,
            "max_tile_m": mesh_object.max_tile_m,
            "shadowing": True,
        },
    )

    columns = mesh_object.tile_bound if carriers is None else carriers
    apply_overrides(variant, work_limit_overrides(config, columns))
    execution = variant["execution"]
    limits = execution["work_limits"]
    execution["device_budget_bytes"] = max(
        execution["device_budget_bytes"], MESH_DEVICE_BUDGET_BYTES
    )
    limits["max_bytes"] = max(limits["max_bytes"], MESH_DEVICE_BUDGET_BYTES)
    for budget in ("pinned_budget_bytes", "host_budget_bytes"):
        execution[budget] = max(execution[budget], MESH_HOST_BUDGET_BYTES)
    return variant


def write_mesh_variant(case: MeshCase) -> str:
    """Write the mesh variant config of `case` and return its repository path."""
    variant = build_mesh_variant(load_config(case.config), case.mesh_object)
    return write_config(variant, f"mesh-{case.name}", case.config)


def decibels(ratio: float) -> float:
    """Return an amplitude ratio in decibels (20 log10)."""
    return 20 * math.log10(ratio)


def parabolic_offset(cut: np.ndarray, index: int) -> float:
    """Sub-pixel position of a peak from a parabola through it and its two neighbors."""
    before, center, after = cut[index - 1], cut[index], cut[index + 1]
    return 0.5 * (before - after) / (before - 2 * center + after)


def written_carrier_field(run, block: str, name: str, record: str = "carrier") -> np.ndarray:
    """One written tensor of a block record, laid out by its metadata shape and element strides.

    `record` is "carrier" or "pulse".
    """
    meta = json.loads(run.files(f"block-{block}-{record}-metadata.json")[0].read_text())
    entry = next(tensor for tensor in meta["tensors"] if tensor["name"] == name)
    flat = curf_pipeline.tensor(run.files(entry["file"])[0])
    shape, strides = entry["shape"], entry["element_strides"]
    index = np.zeros(shape, dtype=np.int64)
    for axis, (size, stride) in enumerate(zip(shape, strides, strict=True)):
        view = [1] * len(shape)
        view[axis] = size
        index = index + np.arange(size).reshape(view) * stride
    return flat[index]


def written_blocks(run) -> list[str]:
    """Block numbers with written carriers, in block order."""
    blocks = [path.name.split("-")[1] for path in run.files("block-*-carrier-metadata.json")]
    assert blocks, f"no carrier metadata in {run.directory}"
    return sorted(blocks, key=int)


def scattering_amplitude(run, block: str) -> np.ndarray:
    """A block's written carrier amplitudes [T, n] as scattering amplitudes (sqrt(m^2)).

    The scatter stage writes projected carriers: the mechanism's scattering amplitude
    times both antenna voltages, the receive aperture lambda / sqrt(4 pi) at the row's
    carrier, and the propagation factor. The SAR configs here use unit-gain isotropic
    antennas and vacuum, so dividing by the aperture recovers the mechanism's amplitude
    (to float32 rounding of the product).
    """
    projected = written_carrier_field(run, block, "amplitude")[..., 0].astype(np.complex128)
    carrier_hz = written_carrier_field(run, block, "tx_carrier_hz", "pulse")
    aperture_m = C / carrier_hz / math.sqrt(4 * math.pi)
    return projected / aperture_m[:, None]


def written_rows(run, block: str, case: MeshCase) -> dict:
    """Read one block's written rows in the scene frame.

    The rows are TxPos [T, 3], TxTime [T] (s since the mesh epoch), carrier frequency [T],
    tile positions anchor + entry_pos [T, n, 3] and scattering amplitudes [T, n].
    """
    header = json.loads(run.files(f"block-{block}-pulse-metadata.json")[0].read_text())["header"]
    canonical = load_config(case.config)
    mesh_epoch_gps_ns = canonical["models"][point_scene_model(canonical)]["params"]["epoch_gps_ns"]
    assert header["epoch"]["gps_ns"] == mesh_epoch_gps_ns, "TxTime is relative to the block epoch"
    anchor_m = written_carrier_field(run, block, "anchor")
    return {
        "tx_m": written_carrier_field(run, block, "tx_TxPos", "pulse"),
        "time_s": written_carrier_field(run, block, "tx_TxTime", "pulse"),
        "carrier_hz": written_carrier_field(run, block, "tx_carrier_hz", "pulse"),
        "tiles_m": written_carrier_field(run, block, "entry_pos") + anchor_m,
        "amplitude": scattering_amplitude(run, block),
    }


def mesh_origin_m(mesh_object: MeshObject, time_s: float) -> np.ndarray:
    """c(t) = position + velocity * tau."""
    return np.asarray(mesh_object.position_m) + time_s * np.asarray(mesh_object.velocity_m_s)


# ===========================================================================
# SBR corner reflectors: the dihedral and the trihedral (solver method sbr)
# ===========================================================================

DIHEDRAL_FOLD_M = 0.36  # a = 12 lambda at 10 GHz
DIHEDRAL_WIDTH_M = 0.30  # b = 10 lambda
DIHEDRAL_SUBDIVISIONS = 4  # edges 0.09, 0.075 and 0.117 m, all under max_tile_m: no splits
DIHEDRAL_MAX_TILE_M = 0.15  # <= res / 4 = 0.201 m
DIHEDRAL_MAX_BOUNCES = 2
DIHEDRAL_POLARIZATION = "hh"

# Mesh-frame basis of the dihedral: fold along +x, bisector (0, 1, 1) / sqrt 2.
FOLD_AXIS = np.array([1.0, 0.0, 0.0])
BISECTOR = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
ACROSS_BISECTOR = np.cross(FOLD_AXIS, BISECTOR)


def fold_up_attitude(toward_radar) -> tuple[float, ...]:
    """Attitude turning the mesh fold (+x) to scene +z and the bisector to `toward_radar`."""
    bisector_scene = unit(toward_radar)
    assert abs(bisector_scene[2]) < 1e-12, "the bisector must be horizontal"
    fold_scene = np.array([0.0, 0.0, 1.0])
    scene_basis = np.column_stack(
        [fold_scene, bisector_scene, np.cross(fold_scene, bisector_scene)]
    )
    mesh_basis = np.column_stack([FOLD_AXIS, BISECTOR, ACROSS_BISECTOR])
    return quaternion_from_rotation(scene_basis @ mesh_basis.T)


def build_dihedral_object() -> tuple[MeshObject, int]:
    """The posed dihedral and max_paths_per_row.

    Order-2 face sequences join a triangle of one plate to a triangle of the other (a
    ray leaving a plate cannot meet the same plane again), so 2 * n_A * n_B bounds them.
    """
    models = test_sar.load_models(test_sar.FD)
    fold_m = np.array(test_sar.TARGET_M)
    toward_aperture = np.mean(test_sar.platform_positions_m(models), axis=0) - fold_m
    # make_dihedral's faces are make_plate's s x s cells of two triangles (as dihedral_object).
    face = plate_triangles(DIHEDRAL_FOLD_M, DIHEDRAL_WIDTH_M, DIHEDRAL_SUBDIVISIONS)
    triangles = face + face  # the second face's edges are the same lengths
    tile_count = bisected_tile_count(triangles, DIHEDRAL_MAX_TILE_M)
    tile_bound = midpoint_split_bound(triangles, DIHEDRAL_MAX_TILE_M)
    mesh_object = MeshObject(
        shape="dihedral",
        procedural={
            "shape": "dihedral",
            "fold_length_m": DIHEDRAL_FOLD_M,
            "plate_width_m": DIHEDRAL_WIDTH_M,
            "subdivisions": DIHEDRAL_SUBDIVISIONS,
        },
        position_m=tuple(float(v) for v in fold_m),  # the mesh origin lies on the fold
        velocity_m_s=(0.0, 0.0, 0.0),
        attitude=fold_up_attitude(toward_aperture),
        phase_center_m=tuple(float(v) for v in fold_m),
        max_tile_m=DIHEDRAL_MAX_TILE_M,
        polarization=DIHEDRAL_POLARIZATION,
        triangle_count=len(triangles),
        tile_count=tile_count,
        tile_bound=tile_bound,
    )
    return mesh_object, 2 * len(face) * len(face)


SBR_DIHEDRAL, SBR_MAX_PATHS_PER_ROW = build_dihedral_object()
# The sbr stage's derived carrier columns: tiles plus max_paths_per_row (no tile splits).
SBR_DIHEDRAL_COLUMNS = SBR_DIHEDRAL.tile_count + SBR_MAX_PATHS_PER_ROW
SBR_DIHEDRAL_OVERRIDES = without_sar_target(test_sar.fd_overrides(1.0))
SBR_DIHEDRAL_PIXEL = (test_sar.TARGET_INDEX, test_sar.TARGET_INDEX)


def build_dihedral_variant(config: dict, method: str) -> dict:
    """The PO mesh variant of the dihedral; method sbr adds the SBR solver keys.

    Both methods size the work limits for tiles plus max_paths_per_row, so the two
    configs differ only in the solver parameters. The stage derives its carrier columns:
    the tiles (po), or the tiles plus max_paths_per_row (sbr).
    """
    variant = build_mesh_variant(config, SBR_DIHEDRAL, carriers=SBR_DIHEDRAL_COLUMNS)
    if method == "sbr":
        set_solver(
            variant,
            {
                **solver_params(variant),
                "method": "sbr",
                "max_bounces": DIHEDRAL_MAX_BOUNCES,
                "max_paths_per_row": SBR_MAX_PATHS_PER_ROW,
            },
        )
    return variant


TRIHEDRAL_EDGE_M = 0.30  # a = 10 lambda at 10 GHz
TRIHEDRAL_SUBDIVISIONS = 3  # edges 0.1, 0.1 and 0.141 m, under max_tile_m: no splits
TRIHEDRAL_MAX_TILE_M = 0.15
TRIHEDRAL_BORESIGHT = np.ones(3) / math.sqrt(3.0)


def sbr_solver_params(polarization: str, max_paths: int, max_bounces: int | None) -> dict:
    """The SBR solver block; max_bounces None leaves the default (3)."""
    params = {
        "method": "sbr",
        "polarization": polarization,
        "max_tile_m": DIHEDRAL_MAX_TILE_M,
        "shadowing": True,
        "max_paths_per_row": max_paths,
    }
    if max_bounces is not None:
        params["max_bounces"] = max_bounces
    return params


def dihedral_obj_triangles() -> list:
    """The dihedral as make_plate cells: plate A in z = 0 (normal +z), plate B in y = 0 (+y)."""
    shift = np.array([0.0, DIHEDRAL_WIDTH_M / 2, 0.0])
    face = [
        tuple(vertex + shift for vertex in triangle)
        for triangle in plate_triangles(DIHEDRAL_FOLD_M, DIHEDRAL_WIDTH_M, DIHEDRAL_SUBDIVISIONS)
    ]
    swap = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    # The y <-> z swap reverses orientation, so B's vertex order is reversed.
    plate_b = [tuple(swap @ vertex for vertex in reversed(triangle)) for triangle in face]
    return face + plate_b


def trihedral_attitude(toward_radar) -> tuple[float, ...]:
    """Attitude turning the mesh boresight (1,1,1)/sqrt 3 to a horizontal toward_radar.

    Mesh (1, 1, -2)/sqrt 6, normal to the boresight, goes to scene +z.
    """
    boresight_scene = unit(toward_radar)
    assert abs(boresight_scene[2]) < 1e-12
    up = np.array([0.0, 0.0, 1.0])
    mesh_up = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    scene_basis = np.column_stack([boresight_scene, up, np.cross(boresight_scene, up)])
    mesh_basis = np.column_stack(
        [TRIHEDRAL_BORESIGHT, mesh_up, np.cross(TRIHEDRAL_BORESIGHT, mesh_up)]
    )
    return quaternion_from_rotation(scene_basis @ mesh_basis.T)


def build_trihedral_object() -> tuple[MeshObject, int]:
    """The posed trihedral (corner on test_sar's target) and max_paths_per_row.

    A ray leaving a face of a trihedral moves away from that plane for good, so a
    sequence never repeats a face: order 2 has at most 6 n^2 sequences and order 3 at
    most 6 n^3, with n triangles per face.
    """
    models = test_sar.load_models(test_sar.FD)
    corner_m = np.array(test_sar.TARGET_M)
    toward_aperture = np.mean(test_sar.platform_positions_m(models), axis=0) - corner_m
    face = plate_triangles(TRIHEDRAL_EDGE_M, TRIHEDRAL_EDGE_M, TRIHEDRAL_SUBDIVISIONS)
    triangles = face + face + face
    count = len(face)
    mesh_object = MeshObject(
        shape="trihedral",
        procedural={
            "shape": "trihedral",
            "edge_m": TRIHEDRAL_EDGE_M,
            "subdivisions": TRIHEDRAL_SUBDIVISIONS,
        },
        position_m=tuple(float(v) for v in corner_m),
        velocity_m_s=(0.0, 0.0, 0.0),
        attitude=trihedral_attitude(toward_aperture),
        phase_center_m=tuple(float(v) for v in corner_m),
        max_tile_m=TRIHEDRAL_MAX_TILE_M,
        polarization="hh",
        triangle_count=len(triangles),
        tile_count=bisected_tile_count(triangles, TRIHEDRAL_MAX_TILE_M),
        tile_bound=midpoint_split_bound(triangles, TRIHEDRAL_MAX_TILE_M),
    )
    return mesh_object, 6 * count**2 + 6 * count**3


SBR_TRIHEDRAL, TRIHEDRAL_MAX_PATHS_PER_ROW = build_trihedral_object()
SBR_TRIHEDRAL_COLUMNS = SBR_TRIHEDRAL.tile_count + TRIHEDRAL_MAX_PATHS_PER_ROW


def trihedral_variant(method: str) -> dict:
    """The trihedral as a mesh variant; sbr leaves max_bounces at its default, 3."""
    variant = build_mesh_variant(
        load_config(test_sar.FD), SBR_TRIHEDRAL, carriers=SBR_TRIHEDRAL_COLUMNS
    )
    if method == "sbr":
        params = sbr_solver_params("hh", TRIHEDRAL_MAX_PATHS_PER_ROW, None)
        params["max_tile_m"] = TRIHEDRAL_MAX_TILE_M
        set_solver(variant, params)
    return variant


def mesh_case(mesh_object: MeshObject, name: str) -> MeshCase:
    """A MeshCase for written_rows (config, epoch) of an SBR run."""
    return MeshCase(
        name,
        "sar",
        "fd",
        test_sar.FD,
        mesh_object,
        SBR_DIHEDRAL_OVERRIDES,
        SBR_DIHEDRAL_PIXEL,
    )
