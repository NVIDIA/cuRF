# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ship meshes and point targets moving on IKinematics.

The models are described in docs/explanation/simulation/physics/ship-motion-and-ship-sea.md.
Moving meshes: the SBR dihedral of complex_scene_variants (SAR FD, 8 pulses at 3 kHz) is bound to
a moving body instead of a fixed pose:
- an curf.simulation.platform.oscillation (roll, pitch, yaw and heave) on its static linear
  pose; the periods are milliseconds so the attitude turns visibly over the 2.3 ms
  collection;
- an curf.simulation.platform.sampled table with attitudes, whose knot at t = 0 is pulse 0.
Discovery runs at every pulse, so no row falls outside the anchors' look span
(coverage placement has its own section below).

For every written carrier, PO tile and SBR path alike, the velocity must be
f32(v + w x (s - p)) with (p, v, w) from an independent numpy evaluation of the
motion and s the written position; the PO tiles must move rigidly,
s_r = p_r + R_r R_0^T (s_0 - p_0). A body transform must place the mesh exactly
as the equivalent pose without one.
"""

import copy
import json
import math
import subprocess
from pathlib import Path

import complex_scene_variants as cs
import conftest
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import test_kinematics as km
import test_sar
import yaml

BASE_MODEL = "complex_mesh_base"
OSCILLATION = {
    "roll": [{"amplitude_rad": 0.02, "period_s": 0.010, "phase_rad": 0.3}],
    "pitch": [{"amplitude_rad": 0.015, "period_s": 0.007, "phase_rad": 1.1}],
    "yaw": [{"amplitude_rad": 0.01, "period_s": 0.013, "phase_rad": 0.2}],
    "heave": [{"amplitude_m": 0.05, "period_s": 0.009, "phase_rad": 0.7}],
}
# Knot 1 is pulse 0 (t = 0); the others bracket the 2.3 ms collection.
SAMPLED_TIMES_S = [-0.001, 0.0, 0.0012, 0.004]
SAMPLED_OFFSETS_M = [[0.0, 0.0, 0.0], [0.02, -0.01, 0.03], [0.05, 0.01, 0.02], [0.09, 0.0, -0.01]]
SAMPLED_TURNS_RAD = [
    (0.0, 0.0, 0.0),
    (0.01, -0.02, 0.005),
    (0.025, -0.01, 0.015),
    (0.0, 0.02, 0.03),
]
F32_RELATIVE = 2.0**-23  # one f32 rounding of each velocity component, with margin
RIGID_M = 1e-6


def axis_rotation(axis: int, angle: float) -> np.ndarray:
    """Right-handed rotation by `angle` about axis 0 (x), 1 (y) or 2 (z)."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = np.eye(3)
    out[i, i] = out[j, j] = c
    out[i, j], out[j, i] = -s, s
    return out


def quaternion(rotation: np.ndarray) -> list[float]:
    """Return the quaternion of a rotation matrix as a list of floats."""
    return [float(v) for v in cs.quaternion_from_rotation(rotation)]


def sinusoids(terms: list[dict], key: str, t: float) -> tuple[float, float]:
    """Return the sum of sinusoid terms (amplitude `key`) and its time derivative at `t`."""
    value = rate = 0.0
    for term in terms:
        w = 2 * np.pi / term["period_s"]
        value += term[key] * np.sin(w * t + term["phase_rad"])
        rate += term[key] * w * np.cos(w * t + term["phase_rad"])
    return value, rate


def oscillation_pose(base: dict, t: float):
    """(p, v, R, w) of the oscillation on the static linear base pose."""
    p0 = np.asarray(base["position_m"], dtype=float)
    r0 = cs.rotation_matrix(base["attitude"])
    heave, heave_rate = sinusoids(OSCILLATION["heave"], "amplitude_m", t)
    roll, roll_rate = sinusoids(OSCILLATION["roll"], "amplitude_rad", t)
    pitch, pitch_rate = sinusoids(OSCILLATION["pitch"], "amplitude_rad", t)
    yaw, yaw_rate = sinusoids(OSCILLATION["yaw"], "amplitude_rad", t)
    rotation = r0 @ axis_rotation(2, yaw) @ axis_rotation(1, pitch) @ axis_rotation(0, roll)
    rate = (
        np.array([0.0, 0.0, yaw_rate])
        + axis_rotation(2, yaw) @ np.array([0.0, pitch_rate, 0.0])
        + axis_rotation(2, yaw) @ axis_rotation(1, pitch) @ np.array([roll_rate, 0.0, 0.0])
    )
    return p0 + r0 @ [0, 0, heave], r0 @ [0, 0, heave_rate], rotation, r0 @ rate


def sampled_rotations(base: dict) -> list[np.ndarray]:
    """Return the base attitude composed with each of SAMPLED_TURNS_RAD (roll, pitch, yaw)."""
    r0 = cs.rotation_matrix(base["attitude"])
    return [
        r0 @ axis_rotation(2, c) @ axis_rotation(1, b) @ axis_rotation(0, a)
        for a, b, c in SAMPLED_TURNS_RAD
    ]


def slerp(r_start: np.ndarray, r_end: np.ndarray, u: float):
    """Rotation at fraction u and the constant scene-frame rate per unit u."""
    relative = r_start.T @ r_end
    angle = np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))
    axis = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    ) / (2 * np.sin(angle))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    turn = np.eye(3) + np.sin(u * angle) * k + (1 - np.cos(u * angle)) * k @ k
    return r_start @ turn, r_start @ axis * angle


def sampled_pose(base: dict, t: float):
    """(p, v, R, w): Hermite with centered-difference velocities, slerp attitude."""
    times = np.array(SAMPLED_TIMES_S)
    positions = np.asarray(base["position_m"], dtype=float) + np.array(SAMPLED_OFFSETS_M)
    velocities = np.empty_like(positions)
    for i in range(len(times)):
        lo, hi = max(i - 1, 0), min(i + 1, len(times) - 1)
        velocities[i] = (positions[hi] - positions[lo]) / (times[hi] - times[lo])
    k = min(int(np.searchsorted(times, t, side="right")) - 1, len(times) - 2)
    h = times[k + 1] - times[k]
    u = (t - times[k]) / h
    d = positions[k + 1] - positions[k]
    p = (
        positions[k]
        + (-2 * u**3 + 3 * u**2) * d
        + (u**3 - 2 * u**2 + u) * h * velocities[k]
        + (u**3 - u**2) * h * velocities[k + 1]
    )
    v = (
        (-6 * u**2 + 6 * u) * d / h
        + (3 * u**2 - 4 * u + 1) * velocities[k]
        + (3 * u**2 - 2 * u) * velocities[k + 1]
    )
    rotations = sampled_rotations(base)
    rotation, rate = slerp(rotations[k], rotations[k + 1], u)
    return p, v, rotation, rate / h


# A rotation center off the mesh origin and a mesh-to-body turn, so the velocity lever
# s - p cannot be confused with s - (mesh origin).
BODY = {"rotation_center_m": [0.3, -0.2, 0.15]}


def moving_dihedral(kind: str) -> dict:
    """The SBR dihedral on an oscillating or sampled body, discovered at every pulse.

    "oscillation-body" adds a body transform: the mesh turns about BODY's rotation center.
    """
    variant = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "sbr")
    cs.set_solver(variant, {**cs.solver_params(variant), "discovery": {"anchors": 8}})
    base = copy.deepcopy(variant["models"][cs.MESH_MOTION_MODEL])
    if kind == "oscillation-body":
        variant["models"][cs.MESH_MODEL]["params"]["body"] = {
            "rotation_center_m": BODY["rotation_center_m"],
            "attitude": quaternion(axis_rotation(2, 0.2) @ axis_rotation(0, -0.15)),
        }
    if kind.startswith("oscillation"):
        variant["models"][BASE_MODEL] = base
        variant["models"][cs.MESH_MOTION_MODEL] = {
            "type": "curf.simulation.platform.oscillation",
            "models": {"base": BASE_MODEL},
            "params": {
                "reference_epoch_gps_ns": base["params"]["reference_epoch_gps_ns"],
                **copy.deepcopy(OSCILLATION),
            },
        }
    else:
        p = base["params"]
        variant["models"][cs.MESH_MOTION_MODEL] = {
            "type": "curf.simulation.platform.sampled",
            "params": {
                "epoch_gps_ns": p["reference_epoch_gps_ns"],
                "times_s": SAMPLED_TIMES_S,
                "positions_m": [
                    [float(a + b) for a, b in zip(p["position_m"], offset, strict=True)]
                    for offset in SAMPLED_OFFSETS_M
                ],
                "attitudes": [quaternion(r) for r in sampled_rotations(p)],
            },
        }
    return variant


@pytest.fixture(scope="module")
def motion_runs(run_pipeline):
    """Run the moving dihedral once per motion kind and return the cached run."""
    cache = {}

    def get(kind: str):
        if kind not in cache:
            config = cs.write_config(moving_dihedral(kind), f"moving-{kind}", test_sar.FD)
            cache[kind] = run_pipeline(config, f"moving-{kind}", list(cs.SBR_DIHEDRAL_OVERRIDES))
        return cache[kind]

    return get


@pytest.mark.parametrize("kind", ["oscillation", "oscillation-body", "sampled"])
def test_carriers_move_with_the_rigid_body(motion_runs, kind):
    """Every carrier moves at v + w x (s - p); the PO tiles move rigidly with R(t)."""
    run = motion_runs(kind)
    base = moving_dihedral(kind)["models"].get(BASE_MODEL, {}).get("params")
    if base is None:  # sampled: the knots are offsets from the original static pose
        base = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "sbr")["models"][
            cs.MESH_MOTION_MODEL
        ]["params"]
    pose_at = sampled_pose if kind == "sampled" else oscillation_pose
    tiles = cs.SBR_DIHEDRAL.tile_count
    first = None
    rows = paths = 0
    for block in cs.written_blocks(run):
        written = cs.written_rows(run, block, cs.mesh_case(cs.SBR_DIHEDRAL, f"moving-{kind}"))
        velocity = cs.written_carrier_field(run, block, "velocity").reshape(
            len(written["time_s"]), -1, 3
        )
        for row, t in enumerate(written["time_s"]):
            p, v, rotation, w = pose_at(base, float(t))
            s = written["tiles_m"][row]
            expected = v + np.cross(w, s - p)
            bound = F32_RELATIVE * np.maximum(np.linalg.norm(expected, axis=1), 1.0)
            error = np.max(np.abs(velocity[row] - expected), axis=1)
            assert np.all(error <= bound), (block, row, float(np.max(error / bound)))
            if first is None:
                first = (p, rotation, s[:tiles].copy())
            else:
                p0, r0, s0 = first
                rigid = p + (rotation @ r0.T @ (s0 - p0).T).T
                np.testing.assert_allclose(s[:tiles], rigid, rtol=0, atol=RIGID_M)
            used = written["amplitude"][row, tiles:] != 0
            paths += int(np.count_nonzero(used))
            rows += 1
    assert rows == 8
    assert paths > 0, "the dihedral's double-bounce paths must appear"


def body_transform_pair() -> tuple[dict, dict]:
    """The PO dihedral with a body transform, and the same placement without one."""
    variant = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "po")
    motion = variant["models"][cs.MESH_MOTION_MODEL]["params"]
    center_m = np.array([0.3, -0.2, 0.15])
    body_rotation = axis_rotation(2, 0.4) @ axis_rotation(0, -0.3)
    with_body = copy.deepcopy(variant)
    with_body["models"][cs.MESH_MODEL]["params"]["body"] = {
        "rotation_center_m": [float(v) for v in center_m],
        "attitude": quaternion(body_rotation),
    }
    # p + R R_mb (x - c) = (p - R R_mb c) + (R R_mb) x
    rotation = cs.rotation_matrix(motion["attitude"])
    without = copy.deepcopy(variant)
    placed = without["models"][cs.MESH_MOTION_MODEL]["params"]
    placed["position_m"] = [
        float(v) for v in np.asarray(motion["position_m"]) - rotation @ body_rotation @ center_m
    ]
    placed["attitude"] = quaternion(rotation @ body_rotation)
    return with_body, without


def test_body_transform_places_the_mesh(run_pipeline):
    """rotation_center_m and body.attitude act as p + R R_mb (x - c)."""
    with_body, without = body_transform_pair()
    runs = [
        run_pipeline(
            cs.write_config(config, f"moving-body-{name}", test_sar.FD),
            f"moving-body-{name}",
            list(cs.SBR_DIHEDRAL_OVERRIDES),
        )
        for name, config in (("transform", with_body), ("placed", without))
    ]
    case = cs.mesh_case(cs.SBR_DIHEDRAL, "moving-body")
    for block in cs.written_blocks(runs[0]):
        a = cs.written_rows(runs[0], block, case)["tiles_m"]
        b = cs.written_rows(runs[1], block, case)["tiles_m"]
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "change, message",
    [
        ("none", "complex scene mesh needs exactly one kinematics binding"),
        ("two", "complex scene mesh needs exactly one kinematics binding"),
        ("pose", "models.complex_mesh.params.pose: unknown YAML key"),
    ],
)
def test_mesh_motion_binding_errors(rejected_pipeline, change, message):
    """A mesh binds exactly one kinematics model; the old pose params are refused."""
    variant = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "po")
    mesh = variant["models"][cs.MESH_MODEL]
    if change == "none":
        del mesh["models"]
        del variant["models"][cs.MESH_MOTION_MODEL]
    elif change == "two":
        variant["models"]["second_motion"] = copy.deepcopy(variant["models"][cs.MESH_MOTION_MODEL])
        mesh["models"]["kinematics"].append("second_motion")
    else:
        mesh["params"]["pose"] = {"position_m": [0.0, 0.0, 0.0]}
    config = cs.write_config(variant, f"moving-error-{change}", test_sar.FD)
    stderr = rejected_pipeline(config, f"moving-error-{change}")
    assert message in stderr


STATIC_ROWS = (3, 7)


def test_each_row_uses_its_own_vertical(motion_runs, run_pipeline):
    """Path amplitudes of a rolling row equal a static run posed at that row's attitude.

    For row r of the oscillation run, a run with the mesh held still at that row's body
    pose (position and attitude) sees the same geometry at its own row r. Discovery at a
    still mesh finds other candidates than at a rolling one, so the paths both runs found
    are matched by their equivalent point (1e-9 m) and must have the same amplitude
    (relative 1e-6); they must carry at least 90% of the static row's path energy. H/V axes
    built from another row's vertical would differ by about 1e-3, since the roll changes by
    tens of mrad per row.
    """
    moving = motion_runs("oscillation")
    variant = moving_dihedral("oscillation")
    base = variant["models"][BASE_MODEL]["params"]
    tiles = cs.SBR_DIHEDRAL.tile_count
    case = cs.mesh_case(cs.SBR_DIHEDRAL, "moving-vertical")
    moving_rows = [
        (block, row)
        for block in cs.written_blocks(moving)
        for row in range(len(cs.written_rows(moving, block, case)["time_s"]))
    ]
    for index in STATIC_ROWS:
        block, row = moving_rows[index]
        written = cs.written_rows(moving, block, case)
        p, _, rotation, _ = oscillation_pose(base, float(written["time_s"][row]))
        static = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "sbr")
        cs.set_solver(static, {**cs.solver_params(static), "discovery": {"anchors": 8}})
        placed = static["models"][cs.MESH_MOTION_MODEL]["params"]
        placed["position_m"] = [float(v) for v in p]
        placed["attitude"] = quaternion(rotation)
        name = f"moving-static-row{index}"
        run = run_pipeline(
            cs.write_config(static, name, test_sar.FD),
            name,
            list(cs.SBR_DIHEDRAL_OVERRIDES),
        )
        held = cs.written_rows(run, block, case)
        moving_lit = written["amplitude"][row, tiles:] != 0
        held_lit = held["amplitude"][row, tiles:] != 0
        moving_points = written["tiles_m"][row, tiles:][moving_lit]
        moving_amplitudes = written["amplitude"][row, tiles:][moving_lit]
        held_points = held["tiles_m"][row, tiles:][held_lit]
        held_amplitudes = held["amplitude"][row, tiles:][held_lit]
        assert held_amplitudes.size > 0, "the static row must see the dihedral's paths"
        shared_energy = 0.0
        for point, amplitude in zip(held_points, held_amplitudes, strict=True):
            distance = np.linalg.norm(moving_points - point, axis=1)
            match = int(np.argmin(distance))
            if distance[match] > 1e-9:
                continue  # a candidate only the static discovery found
            shared_energy += abs(amplitude) ** 2
            assert abs(moving_amplitudes[match] - amplitude) <= 1e-6 * abs(amplitude), (
                index,
                moving_amplitudes[match],
                amplitude,
            )
        # The shared paths must carry most of the static row's path energy.
        assert shared_energy >= 0.9 * float(np.sum(np.abs(held_amplitudes) ** 2)), index


# ---------------------------------------------------------------------------
# Discovery anchors by look-direction coverage
# ---------------------------------------------------------------------------

DEFAULT_COVERAGE_RAD = 0.013089969389957471
TIGHT_COVERAGE_RAD = 0.002  # forces anchors between the first and the last pulse


def discovery_logs(run) -> list[dict]:
    """The complex_scene SBR discovery log lines of a run, as dicts."""
    import json

    text = (run.directory / "stderr.log").read_text()
    return [
        json.loads(line.split("complex_scene SBR discovery ", 1)[1])
        for line in text.splitlines()
        if "complex_scene SBR discovery " in line
    ]


@pytest.fixture(scope="module")
def coverage_runs(run_pipeline):
    """The oscillating dihedral with default coverage, 0.002 rad coverage and every pulse."""
    runs = {}
    for name, discovery in (
        ("coverage", {}),
        ("tight", {"coverage_rad": TIGHT_COVERAGE_RAD}),
        ("every", {"anchors": 8}),
    ):
        variant = moving_dihedral("oscillation")
        solver = cs.solver_params(variant)
        if discovery:
            solver["discovery"] = discovery
        else:
            solver.pop("discovery", None)
        cs.set_solver(variant, solver)
        label = f"coverage-{name}"
        runs[name] = run_pipeline(
            cs.write_config(variant, label, test_sar.FD),
            label,
            list(cs.SBR_DIHEDRAL_OVERRIDES),
        )
    return runs


@pytest.mark.parametrize(
    "name, limit_rad", [("coverage", DEFAULT_COVERAGE_RAD), ("tight", TIGHT_COVERAGE_RAD)]
)
def test_coverage_anchors_on_an_oscillating_ship(coverage_runs, name, limit_rad):
    """r <= the coverage angle, every row passes, shared paths equal the every-pulse run's."""
    (coverage,) = discovery_logs(coverage_runs[name])
    (every,) = discovery_logs(coverage_runs["every"])
    assert every["anchors"] == list(range(8)) and every["coverage_radius_rad"] == 0.0
    assert 2 <= coverage["anchor_count"] < 8, coverage
    assert coverage["anchors"][0] == 0 and coverage["anchors"][-1] == 7
    assert coverage["coverage_radius_rad"] <= limit_rad
    if name == "tight":
        assert coverage["anchor_count"] > 2, coverage
    tiles = cs.SBR_DIHEDRAL.tile_count
    case = cs.mesh_case(cs.SBR_DIHEDRAL, "coverage")
    shared = missing = 0
    missing_energy = total_energy = 0.0
    for block in cs.written_blocks(coverage_runs["every"]):
        dense = cs.written_rows(coverage_runs["every"], block, case)
        sparse = cs.written_rows(coverage_runs[name], block, case)
        np.testing.assert_array_equal(sparse["tiles_m"][:, :tiles], dense["tiles_m"][:, :tiles])
        for row in range(len(dense["time_s"])):
            lit = dense["amplitude"][row, tiles:] != 0
            sparse_lit = sparse["amplitude"][row, tiles:] != 0
            sparse_points = sparse["tiles_m"][row, tiles:][sparse_lit]
            sparse_amplitudes = sparse["amplitude"][row, tiles:][sparse_lit]
            for point, amplitude in zip(
                dense["tiles_m"][row, tiles:][lit],
                dense["amplitude"][row, tiles:][lit],
                strict=True,
            ):
                total_energy += abs(amplitude) ** 2
                distance = (
                    np.linalg.norm(sparse_points - point, axis=1) if sparse_points.size else []
                )
                if len(distance) and np.min(distance) <= 1e-9:
                    shared += 1
                    assert sparse_amplitudes[int(np.argmin(distance))] == amplitude
                else:
                    missing += 1
                    missing_energy += abs(amplitude) ** 2
    print(
        f"coverage anchors {coverage['anchors']} r {coverage['coverage_radius_rad']:.6g} rad; "
        f"paths shared {shared}, found only at every pulse {missing} "
        f"({100 * missing_energy / total_energy:.3f}% of the path energy)"
    )
    assert shared > 0


@pytest.mark.parametrize(
    "discovery, message",
    [
        ({"anchors": 4, "coverage_rad": 0.01}, "anchors or coverage_rad, not both"),
        ({"coverage_rad": 0.0}, "discovery.coverage_rad"),
        ({"anchors": 1}, "discovery.anchors"),
    ],
)
def test_discovery_anchor_settings_are_checked(rejected_pipeline, discovery, message):
    """Invalid SBR discovery anchors or coverage settings are refused with a named message."""
    variant = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "sbr")
    cs.set_solver(variant, {**cs.solver_params(variant), "discovery": discovery})
    label = "coverage-error-" + "-".join(discovery)
    stderr = rejected_pipeline(cs.write_config(variant, label, test_sar.FD), label)
    assert message in stderr


# ---------------------------------------------------------------------------
# Point targets on IKinematics
# ---------------------------------------------------------------------------


TRACK_ENTITY, BODY_ENTITY = 20, 21
BODY_TARGETS = [
    {"position_m": [5.0, 0.0, 2.0], "velocity_m_s": [0.0, 0.0, 0.0]},
    {"position_m": [-3.0, 1.0, 8.0], "velocity_m_s": [0.5, -0.25, 0.0]},  # walks on deck
    {"position_m": [0.0, -2.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0]},
]
SCENE_TARGET = {"position_m": [20.0, 1010.0, 3.0], "velocity_m_s": [1.0, 0.0, 0.0]}
SCENE_LEAD_S = 0.25  # the scene epoch is 0.25 s before the block epoch


def body_document() -> dict:
    """pd-polarized with a static radar and targets on an oscillation over a turning track."""
    document = km.document_with(
        {
            "platform": {
                "type": "curf.simulation.platform.linear",
                "params": {"entity_id": 7, "position_m": [0.0, 0.0, 0.0]},
            },
            "ship_track": {
                "type": "curf.simulation.platform.track",
                "params": {
                    **km.TURN["params"],
                    "entity_id": TRACK_ENTITY,
                    "position_m": [0.0, 1000.0, 0.0],
                },
            },
            "ship": {
                "type": "curf.simulation.platform.oscillation",
                "models": {"base": "ship_track"},
                "params": {**km.OSCILLATION, "entity_id": BODY_ENTITY},
            },
        }
    )
    scene = document["models"]["scene"]
    scene["models"] = {"kinematics": ["ship"]}
    scene["params"]["epoch_gps_ns"] = km.EPOCH_NS - int(SCENE_LEAD_S * 1e9)
    scene["params"]["target_capacity"] = len(BODY_TARGETS) + 1
    scene["params"]["targets"] = [
        {
            "id": i + 1,
            **target,
            "rcs_sqm": 1.0,
            "coefficient": [1, 0],
            "kinematics_entity": BODY_ENTITY,
        }
        for i, target in enumerate(BODY_TARGETS)
    ] + [{"id": 9, **SCENE_TARGET, "rcs_sqm": 1.0, "coefficient": [1, 0]}]
    rows = cs.transmissions_per_block(document) * (len(BODY_TARGETS) + 1)
    limits = document["execution"]["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], rows)
    limits["max_paths"] = max(limits["max_paths"], rows)
    return document


def body_pose(t_ref: float):
    """(p, v, R, w) of the oscillation on the turning track centered at (0, 1000, 0)."""
    shift = np.array([0.0, 1000.0, 0.0]) - np.array(km.TURN["params"]["position_m"])
    p, v, rotation = km.oscillated_pose(t_ref)
    _, _, base_rotation, base_rate = km.turn_pose(t_ref)
    s = t_ref + (km.REFERENCE_NS - km.OSCILLATION_REFERENCE_NS) * 1e-9
    roll, roll_rate = km.oscillation_value("roll", s)
    pitch, pitch_rate = km.oscillation_value("pitch", s)
    yaw, yaw_rate = km.oscillation_value("yaw", s)
    rate = base_rate + base_rotation @ (
        np.array([0.0, 0.0, yaw_rate])
        + km.axis_rotation(2, yaw) @ np.array([0.0, pitch_rate, 0.0])
        + km.axis_rotation(2, yaw) @ km.axis_rotation(1, pitch) @ np.array([roll_rate, 0.0, 0.0])
    )
    return p + shift, v, rotation, rate


def written_carriers(run):
    """Per TX row: time (s after the scene epoch), positions [N, 3] and velocities [N, 3]."""
    rows = []
    for block in cs.written_blocks(run):
        times = cs.written_carrier_field(run, block, "tx_TxTime", "pulse")
        positions = cs.written_carrier_field(run, block, "entry_pos") + cs.written_carrier_field(
            run, block, "anchor"
        )
        velocities = cs.written_carrier_field(run, block, "velocity").reshape(len(times), -1, 3)
        positions = positions.reshape(len(times), -1, 3)
        rows += [(float(t), positions[r], velocities[r]) for r, t in enumerate(times)]
    return rows


def test_point_targets_ride_their_body(run_pipeline):
    """p + R x(t) and v + w x (R x) + R u for body targets; scene-frame targets unchanged."""
    run = km.run_document(run_pipeline, body_document(), "body-targets")
    rows = written_carriers(run)
    assert len(rows) == km.PULSES
    for t, positions, velocities in rows:
        p, v, rotation, rate = body_pose(t + (km.EPOCH_NS - km.REFERENCE_NS) * 1e-9)
        for column, target in enumerate(BODY_TARGETS):
            elapsed = t + SCENE_LEAD_S
            x = np.asarray(target["position_m"]) + elapsed * np.asarray(target["velocity_m_s"])
            lever = rotation @ x
            want_p = p + lever
            want_v = v + np.cross(rate, lever) + rotation @ np.asarray(target["velocity_m_s"])
            np.testing.assert_allclose(positions[column], want_p, rtol=1e-9, atol=1e-9)
            bound = F32_RELATIVE * max(np.linalg.norm(want_v), 1.0)
            assert np.max(np.abs(velocities[column] - want_v)) <= bound, (t, column)
        scene = np.asarray(SCENE_TARGET["position_m"]) + (t + SCENE_LEAD_S) * np.asarray(
            SCENE_TARGET["velocity_m_s"]
        )
        np.testing.assert_allclose(positions[len(BODY_TARGETS)], scene, rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(
            velocities[len(BODY_TARGETS)], np.float32(SCENE_TARGET["velocity_m_s"])
        )


# Two body targets that walk on the rolling body (complex-scene targets with u0 != 0).
WALKERS = [
    {"position_m": [2.0, 1.0, 3.0], "velocity_m_s": [0.5, -0.3, 0.1]},
    {"position_m": [-4.0, 0.5, 6.0], "velocity_m_s": [-1.0, 0.0, 0.2]},
]


def complex_points_variant(local_m) -> dict:
    """Build the SBR dihedral case in complex-scene targets mode.

    The targets are points at local_m plus WALKERS, all on a copy of moving_dihedral's
    oscillating body (entity 1).
    """
    variant = moving_dihedral("oscillation")
    points = cs.build_variant(cs.load_config(test_sar.FD), [])
    points["models"][BASE_MODEL] = variant["models"][BASE_MODEL]
    points["models"]["complex_mesh_motion"] = variant["models"][cs.MESH_MOTION_MODEL]
    points["models"][cs.MESH_MODEL]["models"] = {"kinematics": ["complex_mesh_motion"]}
    points["models"][cs.MESH_MODEL]["params"]["targets"] = [
        {"id": i + 1, "position_m": [float(v) for v in x], "rcs_sqm": 1.0, "kinematics_entity": 1}
        for i, x in enumerate(local_m)
    ] + [
        {"id": 100 + i, **walker, "rcs_sqm": 1.0, "kinematics_entity": 1}
        for i, walker in enumerate(WALKERS)
    ]
    return points


def test_point_targets_match_the_rolling_mesh(motion_runs, run_pipeline):
    """Point targets on the rolling body move as the mesh's PO tile carriers.

    Points at the mesh's tile centroids, on the same body, move as its PO tile carriers;
    walking targets follow p + R x(t) and v + w x (R x) + R u.
    """
    mesh_run = motion_runs("oscillation")
    base = moving_dihedral("oscillation")["models"][BASE_MODEL]["params"]
    case = cs.mesh_case(cs.SBR_DIHEDRAL, "body-points")
    blocks = cs.written_blocks(mesh_run)
    first = cs.written_rows(mesh_run, blocks[0], case)
    p0, _, r0, _ = oscillation_pose(base, float(first["time_s"][0]))
    count = 24
    local = (r0.T @ (first["tiles_m"][0, :count] - p0).T).T  # mesh frame = body frame (c = 0)

    points = complex_points_variant(local)
    label = "body-points-on-mesh"
    run = run_pipeline(
        cs.write_config(points, label, test_sar.FD),
        label,
        [*cs.SBR_DIHEDRAL_OVERRIDES, *cs.work_limit_overrides(points, count + len(WALKERS))],
    )
    rows = written_carriers(run)
    mesh_rows = []
    for block in blocks:
        written = cs.written_rows(mesh_run, block, case)
        velocity = cs.written_carrier_field(mesh_run, block, "velocity").reshape(
            len(written["time_s"]), -1, 3
        )
        mesh_rows += [
            (written["tiles_m"][r, :count], velocity[r, :count]) for r in range(len(velocity))
        ]
    assert len(rows) == len(mesh_rows) == 8
    for (t, positions, velocities), (tiles, tile_velocities) in zip(rows, mesh_rows, strict=True):
        np.testing.assert_allclose(positions[:count], tiles, rtol=0, atol=1e-6)
        bound = F32_RELATIVE * np.maximum(np.linalg.norm(tile_velocities, axis=1), 1.0) * 2
        assert np.all(np.max(np.abs(velocities[:count] - tile_velocities), axis=1) <= bound)
        p, v, rotation, rate = oscillation_pose(base, t)
        for column, walker in enumerate(WALKERS, start=count):
            u = np.asarray(walker["velocity_m_s"])
            lever = rotation @ (np.asarray(walker["position_m"]) + t * u)
            np.testing.assert_allclose(positions[column], p + lever, rtol=0, atol=1e-6)
            want_v = v + np.cross(rate, lever) + rotation @ u
            assert (
                np.max(np.abs(velocities[column] - want_v))
                <= F32_RELATIVE * max(np.linalg.norm(want_v), 1.0) * 2
            ), (t, column)


@pytest.mark.parametrize(
    "change, message",
    [
        ("unknown", "kinematics_entity"),
        ("duplicate", "share an entity_id"),
        ("velocity_mps", "velocity_mps"),
    ],
)
def test_complex_scene_target_errors(rejected_pipeline, change, message):
    """Bad complex-scene target kinematics bindings or fields are refused with a message."""
    points = complex_points_variant([[0.0, 0.0, 0.0]])
    targets = points["models"][cs.MESH_MODEL]["params"]["targets"]
    if change == "unknown":
        targets[0]["kinematics_entity"] = 99
    elif change == "duplicate":
        points["models"][BASE_MODEL]["params"]["entity_id"] = 1
        points["models"][cs.MESH_MODEL]["models"] = {
            "kinematics": ["complex_mesh_motion", BASE_MODEL]
        }
    else:
        targets[1]["velocity_mps"] = targets[1].pop("velocity_m_s")
    label = f"body-complex-error-{change}"
    stderr = rejected_pipeline(
        cs.write_config(points, label, test_sar.FD),
        label,
        [*cs.SBR_DIHEDRAL_OVERRIDES, *cs.work_limit_overrides(points, 3)],
    )
    assert message in stderr, stderr[-1500:]


@pytest.mark.parametrize(
    "change, message",
    [
        ("unknown", "kinematics_entity matches no bound kinematics model"),
        ("duplicate", "kinematics bindings share an entity_id"),
        ("velocity_mps", "velocity_mps"),
        ("playback", "playback_file"),
        ("frames", "registered type was not found"),
    ],
)
def test_point_target_errors(rejected_pipeline, change, message):
    """Bad point-target kinematics bindings, fields or scene types are refused."""
    document = body_document()
    scene = document["models"]["scene"]
    if change == "unknown":
        scene["params"]["targets"][0]["kinematics_entity"] = 99
    elif change == "duplicate":
        document["models"]["ship_track"]["params"]["entity_id"] = BODY_ENTITY
        scene["models"] = {"kinematics": ["ship", "ship_track"]}
    elif change == "velocity_mps":
        scene["params"]["targets"][3]["velocity_mps"] = scene["params"]["targets"][3].pop(
            "velocity_m_s"
        )
    elif change == "playback":
        scene["params"]["playback_file"] = "/nonexistent.yaml"
    else:
        scene["type"] = "curf.simulation.scene.frames"
    directory = curf_pipeline.fresh_directory(
        ROOT_POLARIZED, "physics", f"body-target-error-{change}-config"
    )
    path = directory / f"{change}.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    stderr = rejected_pipeline(path, f"body-target-error-{change}")
    assert message in stderr


ROOT_POLARIZED = km.ROOT / km.POLARIZED
PD_SCENARIO = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml"


def test_scenario_kinematics_section(run_pipeline):
    """A scenario's kinematics models expand to bound bodies that targets name, and run."""
    scenario = yaml.safe_load((km.ROOT / PD_SCENARIO).read_text())
    scenario["kinematics"] = {
        "drift": {
            "type": "track",
            "kind": "constant_velocity",
            "position_m": [60.0, 0.0, 0.0],
            "heading_rad": 0.0,
            "speed_m_s": 4.0,
        },
        "roll": {
            "type": "oscillation",
            "base": "drift",
            "roll": [{"amplitude_rad": 0.05, "period_s": 0.01}],
        },
    }
    scenario["scene"]["targets"].append(
        {
            "id": 105,
            "position_m": [0.0, 0.0, 3.0],
            "kinematics": "roll",
            "fluctuation": "swerling_0",
        }
    )
    directory = curf_pipeline.fresh_directory(km.ROOT / PD_SCENARIO, "physics", "body-scenario")
    path = directory / "pd-scenario-kinematics.yaml"
    path.write_text(yaml.safe_dump(scenario, sort_keys=False))
    runner, plugins = conftest._runner_and_plugins()
    expanded = directory / "expanded.yaml"
    command = [
        str(runner),
        str(path),
        "--expand",
        str(expanded),
    ]
    for plugin in plugins:
        command += ["--plugin", str(plugin)]
    result = subprocess.run(command, capture_output=True, text=True, cwd=km.ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    models = yaml.safe_load(expanded.read_text())["models"]
    assert models["kinematics_drift"]["type"] == "curf.simulation.platform.track"
    assert models["kinematics_roll"]["type"] == "curf.simulation.platform.oscillation"
    assert models["kinematics_roll"]["models"] == {"base": "kinematics_drift"}
    entities = {models[n]["params"]["entity_id"] for n in ("kinematics_drift", "kinematics_roll")}
    assert entities == {2, 3}  # above the platform's entity 1
    assert models["scene"]["models"] == {"kinematics": ["kinematics_drift", "kinematics_roll"]}
    target = models["scene"]["params"]["targets"][-1]
    assert target["kinematics_entity"] == models["kinematics_roll"]["params"]["entity_id"]
    run = run_pipeline(path, "body-scenario-run")
    # Target 105 rides the drift (60 m + 4 m/s t from the scenario epoch, which the
    # kinematics models default to) with a 3 m roll lever: about 60.07 m, receding at 4 m/s.
    # Its range-Doppler peak sits at that cell, clear of the five scene targets.
    detections = Path(run.directory) / "out0" / "detections"
    frame = json.loads((detections / "frames.jsonl").read_text().splitlines()[0])
    power = np.fromfile(detections / frame["files"]["power"]["file"], dtype="<f4")
    power = power.reshape(frame["shape"][1:])  # [doppler, range]
    axes = frame["axes"]
    range_bins = (np.hypot(60.0, 3.0) - axes["range_m"]["start"]) / axes["range_m"]["step"]
    doppler_bins = (4.0 - axes["velocity_mps"]["start"]) / axes["velocity_mps"]["step"]
    low, high = int(range_bins) - 2, int(range_bins) + 3
    window = power[:, low:high]
    doppler_bin, range_bin = np.unravel_index(np.argmax(window), window.shape)
    assert abs(low + range_bin - range_bins) <= 1.0, (low + range_bin, range_bins)
    assert abs(doppler_bin - doppler_bins) <= 1.0, (doppler_bin, doppler_bins)


# ---------------------------------------------------------------------------
# A trihedral at height h on a rolling hull shifts and smears as predicted
# ---------------------------------------------------------------------------

MAST_M = 10.0  # h: the corner's height above the roll axis
BODY_ORIGIN_M = (test_sar.TARGET_M[0], test_sar.TARGET_M[1], 0.0)
SAR_MODELS = test_sar.load_models(test_sar.FD)
PULSE_TIMES_S = test_sar.pulse_times_s(SAR_MODELS)
MID_S = float(np.mean(PULSE_TIMES_S))
HALF_APERTURE_S = (PULSE_TIMES_S[-1] - PULSE_TIMES_S[0]) / 2
WAVELENGTH_M = test_sar.C / 10.0e9  # the FD grid is centered on 10 GHz
PLATFORM_VELOCITY = np.array([test_sar.SPEED_M_S, 0.0, 0.0])
# Case A: zero crossing at mid-aperture, h A w = 5 m/s toward the radar (about 1 m of shift).
SHIFT_ROLL = {"amplitude_rad": 0.05, "omega": 10.0, "at_mid": 0.0}
# Case B: roll extreme at mid-aperture; a_r = h A w^2 cos A gives pi/2 at the aperture edge.
SMEAR_AMPLITUDE_RAD = 0.1
SMEAR_ROLL = {
    "amplitude_rad": SMEAR_AMPLITUDE_RAD,
    "omega": math.sqrt(
        WAVELENGTH_M
        / (4 * HALF_APERTURE_S**2)
        / (MAST_M * SMEAR_AMPLITUDE_RAD * math.cos(SMEAR_AMPLITUDE_RAD))
    ),
    "at_mid": math.pi / 2,
}
SHIFT_TOLERANCE_M = 1e-3  # measured 2e-4 m (trihedral), 2e-5 m (point); the pixel is 0.05 m
SMEAR_RATIO_RTOL = 5e-3  # measured 6e-4 (trihedral), 2e-4 (point)
# The radial acceleration also adds (1/2) a_r t^2 to the range, on average 1.6 mm over the
# aperture, so the smeared focus may sit up to that far from the frozen one in range.
SMEAR_POSITION_TOLERANCE_M = 5e-3
MAST_BODY_ENTITY = 31


def check_epochs(config: dict, reference_ns: int) -> None:
    """Check that pulse times count from the body's reference epoch.

    The timeline and every block share it and the first pulse is at its time 0, as
    PULSE_TIMES_S and MID_S assume.
    """
    timing = config["models"]["timing"]["params"]
    assert timing["epoch_gps_ns"] == reference_ns
    assert timing["timing"]["start_time_s"] == 0.0
    assert {block["epoch_gps_ns"] for block in config["execution"]["blocks"]} == {reference_ns}


def roll_terms(roll: dict) -> list[dict]:
    """The oscillation roll term with phase `at_mid` (rad) at mid-aperture."""
    omega = roll["omega"]
    return [
        {
            "amplitude_rad": roll["amplitude_rad"],
            "period_s": 2 * math.pi / omega,
            "phase_rad": roll["at_mid"] - omega * MID_S,
        }
    ]


def corner_state(roll: dict, t: float):
    """Corner position, velocity and acceleration: O + R_x(phi) (0, 0, h)."""
    a, w = roll["amplitude_rad"], roll["omega"]
    s = w * (t - MID_S) + roll["at_mid"]
    phi, rate, accel = a * math.sin(s), a * w * math.cos(s), -a * w * w * math.sin(s)
    c, sn = math.cos(phi), math.sin(phi)
    position = np.array(BODY_ORIGIN_M) + MAST_M * np.array([0.0, -sn, c])
    velocity = MAST_M * np.array([0.0, -c * rate, -sn * rate])
    acceleration = MAST_M * np.array(
        [0.0, -c * accel + sn * rate * rate, -sn * accel - c * rate * rate]
    )
    return position, velocity, acceleration


def stationary_equivalent(position, velocity) -> np.ndarray:
    """The z = 0 point with the corner's mid-aperture range and range rate."""
    radar = test_sar.platform_positions_m(SAR_MODELS).mean(axis=0)
    offset = position - radar
    r = np.linalg.norm(offset)
    range_rate = offset @ (velocity - PLATFORM_VELOCITY) / r
    x = radar[0] - range_rate * r / test_sar.SPEED_M_S
    y = radar[1] + math.sqrt(r * r - (x - radar[0]) ** 2 - radar[2] ** 2)
    return np.array([x, y])


def predicted_peak_ratio(roll: dict) -> float:
    """|sum_p exp(i 2 pi a_r t_p^2 / lambda)| / P, t_p from mid-aperture."""
    position, velocity, acceleration = corner_state(roll, MID_S)
    radar = test_sar.platform_positions_m(SAR_MODELS).mean(axis=0)
    n = (position - radar) / np.linalg.norm(position - radar)
    radial = n @ acceleration
    t = PULSE_TIMES_S - MID_S
    return abs(np.sum(np.exp(2j * np.pi * radial * t * t / WAVELENGTH_M))) / len(t)


def peak_m(image) -> tuple[np.ndarray, float]:
    """Scene (x, y) of the image peak by 3-point parabolic interpolation, and its magnitude."""
    iy, ix = image.peak()
    m = image.magnitude
    center = image.scene_m[iy, ix, :2].copy()
    for axis, (lo, mid, hi) in enumerate(
        [(m[iy, ix - 1], m[iy, ix], m[iy, ix + 1]), (m[iy - 1, ix], m[iy, ix], m[iy + 1, ix])]
    ):
        center[axis] += 0.5 * (lo - hi) / (lo - 2 * mid + hi) * image.pixel_m[axis]
    return center, float(m[iy, ix])


def body_motion(roll: dict | None, frozen_rad: float, reference_ns: int, entity: int) -> dict:
    """Return {name: model} for the body.

    The body is a linear base (rolled by frozen_rad) and, with roll, an oscillation over it;
    the body model is named "body".
    """
    base = {
        "type": "curf.simulation.platform.linear",
        "params": {
            "reference_epoch_gps_ns": reference_ns,
            "position_m": [float(v) for v in BODY_ORIGIN_M],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "attitude": quaternion(axis_rotation(0, frozen_rad)),
        },
    }
    if roll is None:
        base["params"]["entity_id"] = entity
        return {"body": base}
    return {
        "body_base": base,
        "body": {
            "type": "curf.simulation.platform.oscillation",
            "models": {"base": "body_base"},
            "params": {
                "reference_epoch_gps_ns": reference_ns,
                "entity_id": entity,
                "roll": roll_terms(roll),
            },
        },
    }


def trihedral_on_body(roll: dict | None, frozen_rad: float = 0.0) -> dict:
    """The SBR trihedral with its corner at body (0, 0, h)."""
    variant = cs.trihedral_variant("sbr")
    mesh = variant["models"][cs.MESH_MODEL]
    mesh_to_body = cs.rotation_matrix(cs.SBR_TRIHEDRAL.attitude)
    mesh["params"]["body"] = {
        "rotation_center_m": [float(v) for v in mesh_to_body.T @ [0.0, 0.0, -MAST_M]],
        "attitude": [float(v) for v in cs.SBR_TRIHEDRAL.attitude],
    }
    reference_ns = variant["models"][cs.MESH_MOTION_MODEL]["params"]["reference_epoch_gps_ns"]
    check_epochs(variant, reference_ns)
    del variant["models"][cs.MESH_MOTION_MODEL]
    variant["models"].update(body_motion(roll, frozen_rad, reference_ns, 1))
    mesh["models"] = {"kinematics": ["body"]}
    return variant


def point_on_body(roll: dict | None, frozen_rad: float = 0.0) -> dict:
    """test_sar's FD scene with one point at body (0, 0, h), riding the body."""
    config = cs.load_config(test_sar.FD)
    scene = config["models"]["scene"]
    check_epochs(config, scene["params"]["epoch_gps_ns"])
    config["models"].update(
        body_motion(roll, frozen_rad, scene["params"]["epoch_gps_ns"], MAST_BODY_ENTITY)
    )
    scene["models"] = {**scene.get("models", {}), "kinematics": ["body"]}
    scene["params"]["targets"] = [
        {
            "id": 1,
            "position_m": [0.0, 0.0, MAST_M],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "rcs_sqm": 1.0,
            "coefficient": [1, 0],
            "kinematics_entity": MAST_BODY_ENTITY,
        }
    ]
    return config


SIGNATURE_CASES = {
    "static": (None, 0.0),
    "shift": (SHIFT_ROLL, 0.0),
    "smear": (SMEAR_ROLL, 0.0),
    "frozen": (None, SMEAR_AMPLITUDE_RAD),
}


@pytest.fixture(scope="module")
def signature_images(run_pipeline):
    """Run each body-mounted target and signature case once and return its SAR image."""
    cache = {}

    def get(target: str, case: str):
        key = (target, case)
        if key not in cache:
            build = trihedral_on_body if target == "trihedral" else point_on_body
            label = f"mast-{target}-{case}"
            config = cs.write_config(build(*SIGNATURE_CASES[case]), label, test_sar.FD)
            cache[key] = test_sar.Image(
                run_pipeline(config, label, list(cs.SBR_DIHEDRAL_OVERRIDES))
            )
        return cache[key]

    return get


@pytest.mark.parametrize("target", ["point", "trihedral"])
def test_rolling_mast_shifts_in_azimuth(signature_images, target):
    """Zero-crossing roll: the peak moves to x' = x - R v_r / V (about 1 m); static control."""
    for case, roll in (("static", None), ("shift", SHIFT_ROLL)):
        state = (
            corner_state(roll, MID_S)
            if roll
            else (np.array(BODY_ORIGIN_M) + [0.0, 0.0, MAST_M], np.zeros(3), None)
        )
        want = stationary_equivalent(state[0], state[1])
        got, _ = peak_m(signature_images(target, case))
        assert np.all(np.abs(got - want) <= SHIFT_TOLERANCE_M), (case, got, want)
    shift = stationary_equivalent(*corner_state(SHIFT_ROLL, MID_S)[:2])[0] - BODY_ORIGIN_M[0]
    assert 0.9 < shift < 1.1  # the case moves the peak by about one resolution cell


@pytest.mark.parametrize("target", ["point", "trihedral"])
def test_rolling_mast_smears_at_the_extreme(signature_images, target):
    """Roll extreme: the peak falls by the closed-form quadratic-phase loss, and stays put."""
    want = predicted_peak_ratio(SMEAR_ROLL)
    assert 0.75 < want < 0.9  # about pi/2 of quadratic phase at the aperture edge
    moving_m, moving_peak = peak_m(signature_images(target, "smear"))
    frozen_m, frozen_peak = peak_m(signature_images(target, "frozen"))
    assert moving_peak / frozen_peak == pytest.approx(want, rel=SMEAR_RATIO_RTOL)
    assert np.all(np.abs(moving_m - frozen_m) <= SMEAR_POSITION_TOLERANCE_M), (moving_m, frozen_m)
