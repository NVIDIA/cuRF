# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ship poses for the ship-sea review: read from a pose run, or the track at rest, and the
closed-form geometry that takes them as input: the G10 box and the hull points.

- `extract_pose_run(dir)` reads the four body targets per ship that the PD writer recorded
  and keeps them as dir/poses.npz, so the raw records can be deleted.
- `Poses` gives each ship's center of gravity p(t) and attitude R(t) on the pose times (s after
  the SAR epoch), with the mesh pose x -> p + R (x - c).
- `track_poses` is the same for a ship on its track without wave motion.
- `g10_box` is the Doppler and layover box of check G10.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "review" / "reference"))
import ss5  # noqa: E402

C0 = 299792458.0
ARM_M = 10.0


# --- writer records -------------------------------------------------------------------------------


def field(directory: Path, block: str, name: str, record: str = "carrier") -> np.ndarray:
    """One written tensor of a block record, laid out by its shape and element strides."""
    meta = json.loads((directory / f"block-{block}-{record}-metadata.json").read_text())
    entry = next(t for t in meta["tensors"] if t["name"] == name)
    encoding = entry["encoding"]
    dtype = {"f32le": np.float32, "f64le": np.float64, "c64le": np.complex64,
             "i64le": np.int64, "u16le": np.uint16, "u32le": np.uint32, "u8": np.uint8}[encoding]
    flat = np.fromfile(directory / entry["file"], dtype)
    shape, strides = entry["shape"], entry["element_strides"]
    index = np.zeros(shape, dtype=np.int64)
    for axis, (size, stride) in enumerate(zip(shape, strides)):
        view = [1] * len(shape)
        view[axis] = size
        index = index + np.arange(size).reshape(view) * stride
    return flat[index]


def extract_pose_run(directory: Path) -> Path:
    """Body-target positions and velocities per pulse -> directory/poses.npz."""
    case = json.loads((directory / "case.json").read_text())
    raw = directory / "raw"
    blocks = sorted({p.name.split("-")[1] for p in raw.glob("block-*-carrier-metadata.json")}, key=int)
    positions, velocities, tx_times = [], [], []
    for block in blocks:
        positions.append(field(raw, block, "entry_pos") + field(raw, block, "anchor"))
        velocities.append(field(raw, block, "velocity").astype(np.float64))
        tx_times.append(field(raw, block, "tx_TxTime", "pulse"))
    positions = np.concatenate(positions)
    velocities = np.concatenate(velocities)
    tx = np.concatenate(tx_times).astype(np.float64)
    times = np.array(case["pose_times_s"])
    if positions.shape[0] != times.size:
        raise RuntimeError(f"{directory}: {positions.shape[0]} written rows, {times.size} pose times")
    out = directory / "poses.npz"
    np.savez_compressed(out, times=times, tx_time=tx, positions=positions, velocities=velocities)
    return out


@dataclass
class ShipPose:
    """One ship's pose on a time grid (s after the SAR epoch)."""

    times: np.ndarray        # [N]
    cg: np.ndarray           # [N, 3] scene position of the center of gravity
    rotation: np.ndarray     # [N, 3, 3] mesh (= body) axes in the scene
    velocity: np.ndarray     # [N, 3] of the center of gravity
    omega: np.ndarray        # [N, 3] angular velocity (scene)
    cg_mesh: np.ndarray      # [3] the center of gravity in mesh coordinates

    def place(self, points_mesh: np.ndarray, rows=slice(None)) -> np.ndarray:
        """Scene positions [n_rows, n_points, 3] of mesh points."""
        lever = np.einsum("tij,pj->tpi", self.rotation[rows], points_mesh - self.cg_mesh)
        return self.cg[rows][:, None, :] + lever

    def point_velocity(self, points_mesh: np.ndarray, rows=slice(None)) -> np.ndarray:
        lever = np.einsum("tij,pj->tpi", self.rotation[rows], points_mesh - self.cg_mesh)
        return self.velocity[rows][:, None, :] + np.cross(self.omega[rows][:, None, :], lever)

    def select(self, mask: np.ndarray) -> "ShipPose":
        return ShipPose(self.times[mask], self.cg[mask], self.rotation[mask], self.velocity[mask],
                        self.omega[mask], self.cg_mesh)


def skew(x) -> np.ndarray:
    return np.array([[0.0, -x[2], x[1]], [x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])


def pose_run_ships(directory: Path, reference: dict) -> dict[str, ShipPose]:
    """Per ship of a pose run: its ShipPose from its four body targets."""
    case = json.loads((directory / "case.json").read_text())
    run = ss5.Run(**{k: (tuple(v) if k == "parts" else v) for k, v in case["run"].items()})
    data = np.load(directory / "poses.npz")
    times, positions, velocities = data["times"], data["positions"], data["velocities"]
    out = {}
    for s, ship in enumerate(ss5.ships_of(run)):
        p = positions[:, 4 * s: 4 * s + 4]
        v = velocities[:, 4 * s: 4 * s + 4]
        rotation = np.stack([(p[:, i] - p[:, 0]) / ARM_M for i in (1, 2, 3)], axis=-1)
        # Angular velocity: least squares of w x (R e_i ARM) = v_i - v_0 over the three arms.
        omega = np.empty((times.size, 3))
        for n in range(times.size):
            a = np.vstack([-skew(ARM_M * rotation[n, :, i - 1]) for i in (1, 2, 3)])
            b = np.concatenate([v[n, i] - v[n, 0] for i in (1, 2, 3)])
            omega[n] = np.linalg.lstsq(a, b, rcond=None)[0]
        cg = np.array(ss5.particulars(reference, ship)["center_of_gravity_m"])
        out[ship] = ShipPose(times, p[:, 0], rotation, v[:, 0], omega, cg)
    return out


def yaw_matrix(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def track_poses(common: dict, reference: dict, run: ss5.Run, times: np.ndarray) -> dict[str, ShipPose]:
    """Each ship on its track without wave motion: CG at rest height, heading 180 deg."""
    standard = ss5.collection(common, run.grazing)
    layout = ss5.ship_layout(common, reference, run)
    heading = float(common["ships"]["heading_rad"])
    out = {}
    for ship, entry in layout.items():
        speed = entry["speed_mps"]
        direction = np.array([math.cos(heading), math.sin(heading), 0.0])
        mid = np.array([entry["xy_mid_m"][0], entry["xy_mid_m"][1], entry["cg_m"][2]])
        cg = mid[None, :] + (times - standard["mid_time_s"])[:, None] * speed * direction[None, :]
        rotation = np.repeat(yaw_matrix(heading)[None], times.size, axis=0)
        out[ship] = ShipPose(times, cg, rotation, np.repeat((speed * direction)[None], times.size, 0),
                             np.zeros((times.size, 3)), np.array(entry["cg_m"]))
    return out


def aperture_times(geometry: dict, count: int | None = None) -> np.ndarray:
    """TX times of a collection, in s after the SAR epoch (its epoch shift included)."""
    times = np.arange(geometry["pulses"]) / geometry["prf_hz"] + geometry["epoch_shift_ns"] * 1e-9
    if count is not None:
        times = np.linspace(times[0], times[-1], count)
    return times


def platform_positions(geometry: dict, times_after_epoch: np.ndarray) -> np.ndarray:
    t = times_after_epoch - geometry["epoch_shift_ns"] * 1e-9
    x = geometry["platform_start_m"][0] + geometry["speed_mps"] * t
    return np.stack([x, np.zeros_like(x), np.full_like(x, geometry["altitude_m"])], 1)


def interpolate(pose: ShipPose, times: np.ndarray) -> ShipPose:
    """Linear interpolation of a pose table (the 100 Hz block: 10 ms against T_min >= 3 s),
    re-orthonormalized rotations."""
    def lerp(values):
        flat = values.reshape(values.shape[0], -1)
        return np.stack([np.interp(times, pose.times, flat[:, j]) for j in range(flat.shape[1])], 1).reshape(
            (times.size,) + values.shape[1:])
    rotation = lerp(pose.rotation)
    u, _, vt = np.linalg.svd(rotation)
    return ShipPose(times, lerp(pose.cg), u @ vt, lerp(pose.velocity), lerp(pose.omega), pose.cg_mesh)


def sea_sigmas(sea_name: str, grazing: float) -> dict:
    """sigma_eta and sigma_w of the resolved sea [k_min, 2 pi) (the 0.5 m lattice)."""
    import ss5_reference as R  # noqa: PLC0415  (study imports; container only)
    sea = R.sea_of(sea_name, 90.0)
    k_min, _ = R.sea_spectrum.band_limits(sea, R.SEA_SPACING_M)
    moments = R.sea_spectrum.band_moments(sea, [k_min, 2 * math.pi], 0.0, math.radians(90 - grazing), panels=200)[0]
    return {"sigma_eta_m": math.sqrt(R.roughness.band_variance(sea, k_min, 2 * math.pi)),
            "sigma_w_mps": math.sqrt(moments["velocity_vertical"])}


def g10_box(poses: dict[str, ShipPose], hull_points: dict[str, np.ndarray], geometry: dict, srp: np.ndarray,
            sea: dict | None, max_bounces: int, ship_speed: float) -> dict:
    """The G10 box, ground frame (X along the flight from the SRP, Y away from the radar).

    Azimuth: [min, max] over hull points p and aperture times t of x_p - R v_r / V with
    v_r = -u.V_p (u toward the radar) and -cos(psi) u_h.V_p,h; widened by (R/V) times (10 % of
    the v_r span + 0.05 m/s, + 4 sigma_w sin psi with a sea), by 3 m and by v_ship T_ap.
    Range: [y_min - z_top cot psi, y_max + (max_bounces - 1) D / 2] +- (3 m + 4 sigma_eta cot psi)."""
    psi = math.radians(geometry["grazing_deg"])
    speed = geometry["speed_mps"]
    a_lo, a_hi, v_lo, v_hi = math.inf, -math.inf, math.inf, -math.inf
    y_lo, y_hi, z_top = math.inf, -math.inf, -math.inf
    xy_lo, xy_hi = np.full(2, math.inf), np.full(2, -math.inf)
    r_over_v = geometry["r_over_v_s"]
    for ship, pose in poses.items():
        points = hull_points[ship]
        positions = pose.place(points)
        velocities = pose.point_velocity(points)
        radar = platform_positions(geometry, pose.times)
        to_radar = radar[:, None, :] - positions
        distance = np.linalg.norm(to_radar, axis=2)
        u = to_radar / distance[..., None]
        uh = u[..., :2] / np.linalg.norm(u[..., :2], axis=2)[..., None]
        v1 = -np.sum(u * velocities, axis=2)
        v2 = -math.cos(psi) * np.sum(uh * velocities[..., :2], axis=2)
        x = positions[..., 0] - srp[0]
        for v in (v1, v2):
            a = x - distance * v / speed
            a_lo, a_hi = min(a_lo, float(a.min())), max(a_hi, float(a.max()))
            v_lo, v_hi = min(v_lo, float(v.min())), max(v_hi, float(v.max()))
        y = positions[..., 1] - srp[1]
        y_lo, y_hi = min(y_lo, float(y.min())), max(y_hi, float(y.max()))
        z_top = max(z_top, float(positions[..., 2].max()))
        xy_lo = np.minimum(xy_lo, positions[..., :2].reshape(-1, 2).min(axis=0))
        xy_hi = np.maximum(xy_hi, positions[..., :2].reshape(-1, 2).max(axis=0))
    widen_v = 0.1 * (v_hi - v_lo) + 0.05
    if sea is not None:
        widen_v += 4.0 * sea["sigma_w_mps"] * math.sin(psi)
    duration = geometry["duration_s"]
    widen = r_over_v * widen_v + 3.0 + ship_speed * duration
    diagonal = float(np.linalg.norm(xy_hi - xy_lo))
    eta = sea["sigma_eta_m"] if sea is not None else 0.0
    margin = 3.0 + 4.0 * eta / math.tan(psi)
    return {
        "x_m": [a_lo - widen, a_hi + widen],
        "y_m": [y_lo - z_top / math.tan(psi) - margin, y_hi + (max_bounces - 1) * diagonal / 2.0 + margin],
        "unwidened_x_m": [a_lo, a_hi],
        "v_r_mps": [v_lo, v_hi],
        "widen_x_m": widen,
        "hull_y_m": [y_lo, y_hi],
        "z_top_m": z_top,
        "footprint_diagonal_m": diagonal,
    }


def hull_point_sets(common: dict, ships: list[str]) -> dict[str, np.ndarray]:
    """Convex-hull vertices of each mesh (every linear extreme of a rigid pose is among them)."""
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    out = {}
    for ship in ships:
        triangles = ss5.load_triangles(common["ships"]["meshes"][ship]["obj"])
        vertices = np.unique(triangles.reshape(-1, 3), axis=0)
        out[ship] = vertices[ConvexHull(vertices).vertices]
    return out
