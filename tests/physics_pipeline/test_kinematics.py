# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kinematics models through the pipeline.

The polarized PD example's radar platform is replaced by each new or changed
IKinematics model, and the block writer's TX poses (TxPos, TxVel, TxAtt) are
compared with an independent numpy evaluation of the laws in
docs/explanation/simulation/physics/ship-motion-and-ship-sea.md:
- curf.simulation.platform.track, constant turn rate: a circle about the center to port;
- curf.simulation.platform.oscillation on a turning track: R = R_track Rz Ry Rx and
  v = v_b + w_b x (R_b d) + R_b d';
- curf.simulation.platform.sampled without velocities_m_s: cubic Hermite with
  centered-difference knot velocities and slerp attitude.

Tolerances: positions 1e-9 m, velocities 1e-9 m/s, rotation matrices 1e-12.
The pulses are 0.25 s apart so the motion turns visibly over the collection.
"""

import copy

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml

ROOT = curf_pipeline.ROOT
POLARIZED = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-polarized.yaml"
EPOCH_NS = 1300000000000000000
REFERENCE_NS = EPOCH_NS + 125_000_000  # tracks referenced 0.125 s after the epoch
OSCILLATION_REFERENCE_NS = EPOCH_NS - 300_000_000  # the oscillation's own time origin
PRI_S = 0.25
PULSES = 8

TURN = {
    "type": "curf.simulation.platform.track",
    "params": {
        "entity_id": 7,
        "reference_epoch_gps_ns": REFERENCE_NS,
        "kind": "constant_turn_rate",
        "position_m": [10.0, 20.0, 30.0],
        "heading_rad": 0.3,
        "speed_m_s": 40.0,
        "turn_rate_rad_s": 0.5,
    },
}
OSCILLATION = {
    "entity_id": 7,
    "reference_epoch_gps_ns": OSCILLATION_REFERENCE_NS,
    "surge": [{"amplitude_m": 0.4, "period_s": 1.1, "phase_rad": 0.1}],
    "sway": [{"amplitude_m": 0.6, "period_s": 1.3, "phase_rad": 0.2}],
    "heave": [{"amplitude_m": 1.0, "period_s": 0.9, "phase_rad": 0.3}],
    "roll": [{"amplitude_rad": 0.09, "period_s": 1.0, "phase_rad": 0.4}],
    "pitch": [{"amplitude_rad": 0.035, "period_s": 0.8, "phase_rad": 0.5}],
    "yaw": [{"amplitude_rad": 0.02, "period_s": 1.5, "phase_rad": 0.6}],
}
# Knots 1 and 2 fall exactly on pulses (pulse k is at 0.25 k - 0.125 s).
SAMPLED_TIMES_S = [-0.5, 0.375, 1.125, 2.0]
SAMPLED_POSITIONS_M = [[0.0, 0.0, 0.0], [30.0, 4.0, 1.0], [51.0, 13.0, 1.5], [80.0, 30.0, 2.5]]


def axis_rotation(axis: int, angle: float) -> np.ndarray:
    """Right-handed rotation by `angle` about scene axis 0 (x), 1 (y) or 2 (z)."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = np.eye(3)
    out[i, i] = out[j, j] = c
    out[i, j], out[j, i] = -s, s
    return out


def quaternion_matrix(q) -> np.ndarray:
    """Return the rotation matrix of quaternion [w, x, y, z], normalized first."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def turn_pose(t: float):
    """Circle about the center to port: position, velocity, R and yaw rate."""
    p = TURN["params"]
    radius = p["speed_m_s"] / p["turn_rate_rad_s"]
    heading = p["heading_rad"]
    center = np.array(p["position_m"]) + radius * np.array([-np.sin(heading), np.cos(heading), 0])
    yaw = heading + p["turn_rate_rad_s"] * t
    position = center + radius * np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    velocity = p["speed_m_s"] * np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return position, velocity, axis_rotation(2, yaw), np.array([0, 0, p["turn_rate_rad_s"]])


def oscillation_value(name: str, t: float):
    """Return one OSCILLATION degree of freedom and its rate at time `t`."""
    value = rate = 0.0
    key = "amplitude_m" if name in ("surge", "sway", "heave") else "amplitude_rad"
    for term in OSCILLATION[name]:
        w = 2 * np.pi / term["period_s"]
        value += term[key] * np.sin(w * t + term["phase_rad"])
        rate += term[key] * w * np.cos(w * t + term["phase_rad"])
    return value, rate


def oscillated_pose(t: float):
    """t is seconds after REFERENCE_NS (the track's); the oscillation has its own origin."""
    base_p, base_v, base_r, base_w = turn_pose(t)
    s = t + (REFERENCE_NS - OSCILLATION_REFERENCE_NS) * 1e-9
    d = np.array([oscillation_value(n, s)[0] for n in ("surge", "sway", "heave")])
    d_rate = np.array([oscillation_value(n, s)[1] for n in ("surge", "sway", "heave")])
    roll, pitch, yaw = (oscillation_value(n, s)[0] for n in ("roll", "pitch", "yaw"))
    rotation = base_r @ axis_rotation(2, yaw) @ axis_rotation(1, pitch) @ axis_rotation(0, roll)
    offset = base_r @ d
    return base_p + offset, base_v + np.cross(base_w, offset) + base_r @ d_rate, rotation


def sampled_pose(t: float):
    """Cubic Hermite with centered-difference knot velocities, slerp attitude."""
    times = np.array(SAMPLED_TIMES_S)
    positions = np.array(SAMPLED_POSITIONS_M)
    velocities = np.empty_like(positions)
    for i in range(len(times)):
        before, after = max(i - 1, 0), min(i + 1, len(times) - 1)
        velocities[i] = (positions[after] - positions[before]) / (times[after] - times[before])
    k = int(np.searchsorted(times, t, side="right")) - 1
    k = min(max(k, 0), len(times) - 2)
    h = times[k + 1] - times[k]
    u = (t - times[k]) / h
    displacement = positions[k + 1] - positions[k]
    position = (
        positions[k]
        + (-2 * u**3 + 3 * u**2) * displacement
        + (u**3 - 2 * u**2 + u) * h * velocities[k]
        + (u**3 - u**2) * h * velocities[k + 1]
    )
    velocity = (
        (-6 * u**2 + 6 * u) * displacement / h
        + (3 * u**2 - 4 * u + 1) * velocities[k]
        + (3 * u**2 - 2 * u) * velocities[k + 1]
    )
    yaw = 0.2 + 0.3 * (k + u)  # the authored attitudes are yaw 0.2 + 0.3 i about z
    return position, velocity, axis_rotation(2, yaw)


def document_with(platform_models: dict) -> dict:
    """pd-polarized.yaml with PULSES pulses PRI_S apart and the given platform models."""
    document = yaml.safe_load((ROOT / POLARIZED).read_text())
    timing = document["models"]["timing"]["params"]
    timing["pulse_times_s"] = [k * PRI_S for k in range(PULSES)]
    document["models"].update(copy.deepcopy(platform_models))
    return document


def run_document(run_pipeline, document: dict, name: str):
    """Write `document` as a config beneath the polarized example's output and run it."""
    directory = curf_pipeline.fresh_directory(ROOT / POLARIZED, "physics", f"{name}-config")
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return run_pipeline(path, name)


def written_poses(run):
    """TX times (s after the reference epoch), positions, velocities and attitudes."""
    times = np.concatenate(run.blocks("pulse-tx_TxTime.f64le"))
    positions = np.concatenate(run.blocks("pulse-tx_TxPos.f64le")).reshape(-1, 3)
    velocities = np.concatenate(run.blocks("pulse-tx_TxVel.f64le")).reshape(-1, 3)
    attitudes = np.concatenate(run.blocks("pulse-tx_TxAtt.f64le")).reshape(-1, 4)
    # Every block of pd-polarized shares the collection epoch.
    return times + (EPOCH_NS - REFERENCE_NS) * 1e-9, positions, velocities, attitudes


@pytest.fixture(scope="module")
def turn_run(run_pipeline):
    """Run the platform on the turning track."""
    return run_document(run_pipeline, document_with({"platform": TURN}), "kinematics-turn")


@pytest.fixture(scope="module")
def oscillation_run(run_pipeline):
    """Run the platform as an oscillation over the turning track."""
    models = {
        "platform_track": TURN,
        "platform": {
            "type": "curf.simulation.platform.oscillation",
            "models": {"base": "platform_track"},
            "params": OSCILLATION,
        },
    }
    return run_document(run_pipeline, document_with(models), "kinematics-oscillation")


@pytest.fixture(scope="module")
def sampled_run(run_pipeline):
    """Run the platform on sampled positions and yaw attitudes."""
    platform = {
        "type": "curf.simulation.platform.sampled",
        "params": {
            "entity_id": 7,
            "epoch_gps_ns": REFERENCE_NS,
            "times_s": SAMPLED_TIMES_S,
            "positions_m": SAMPLED_POSITIONS_M,
            "attitudes": [
                [np.cos((0.2 + 0.3 * i) / 2), 0.0, 0.0, np.sin((0.2 + 0.3 * i) / 2)]
                for i in range(len(SAMPLED_TIMES_S))
            ],
        },
    }
    document = document_with({"platform": platform})
    document["models"]["platform"]["params"]["attitudes"] = [
        [float(v) for v in q] for q in platform["params"]["attitudes"]
    ]
    return run_document(run_pipeline, document, "kinematics-sampled")


def test_track_turn_poses(turn_run):
    """Every TX pose lies on the turning circle with the analytic velocity and yaw."""
    times, positions, velocities, attitudes = written_poses(turn_run)
    assert len(times) == PULSES
    for t, p, v, q in zip(times, positions, velocities, attitudes, strict=True):
        want_p, want_v, want_r, _ = turn_pose(t)
        np.testing.assert_allclose(p, want_p, rtol=0, atol=1e-9)
        np.testing.assert_allclose(v, want_v, rtol=0, atol=1e-9)
        np.testing.assert_allclose(quaternion_matrix(q), want_r, rtol=0, atol=1e-12)


def test_oscillation_on_turn_poses(oscillation_run):
    """Six-component oscillation composed on the turning track, as the stated law."""
    times, positions, velocities, attitudes = written_poses(oscillation_run)
    for t, p, v, q in zip(times, positions, velocities, attitudes, strict=True):
        want_p, want_v, want_r = oscillated_pose(t)
        np.testing.assert_allclose(p, want_p, rtol=0, atol=1e-9)
        np.testing.assert_allclose(v, want_v, rtol=0, atol=1e-9)
        np.testing.assert_allclose(quaternion_matrix(q), want_r, rtol=0, atol=1e-12)


def test_sampled_without_velocities(sampled_run):
    """Derived knot velocities feed the Hermite curve; attitude stays slerp; knots are exact."""
    times, positions, velocities, attitudes = written_poses(sampled_run)
    knots = 0
    for t, p, v, q in zip(times, positions, velocities, attitudes, strict=True):
        if t in SAMPLED_TIMES_S:
            knots += 1
            assert list(p) == SAMPLED_POSITIONS_M[SAMPLED_TIMES_S.index(t)]
        want_p, want_v, want_r = sampled_pose(t)
        np.testing.assert_allclose(p, want_p, rtol=0, atol=1e-9)
        np.testing.assert_allclose(v, want_v, rtol=0, atol=1e-9)
        np.testing.assert_allclose(quaternion_matrix(q), want_r, rtol=0, atol=1e-12)
    assert knots == 2


def test_sampled_query_outside_knots_is_rejected(rejected_pipeline):
    """A table that ends before the last pulse fails instead of extrapolating."""
    platform = {
        "type": "curf.simulation.platform.sampled",
        "params": {
            "entity_id": 7,
            "epoch_gps_ns": REFERENCE_NS,
            "times_s": SAMPLED_TIMES_S[:2],
            "positions_m": SAMPLED_POSITIONS_M[:2],
        },
    }
    document = document_with({"platform": platform})
    directory = curf_pipeline.fresh_directory(ROOT / POLARIZED, "physics", "kinematics-short")
    path = directory / "short.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    stderr = rejected_pipeline(path, "kinematics-short-rejected")
    assert "sampled motion query is outside coverage" in stderr
