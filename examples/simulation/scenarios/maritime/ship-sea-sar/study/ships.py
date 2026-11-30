# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ship mesh, its particulars and wave-driven poses for the ship-sea study.

The one ship is the container feeder (examples/simulation/assets/feeder). Its seakeeping
particulars are defined here, `FEEDER`, and nowhere else: review/reference/ss5_reference.py writes
them to ss5_reference.json "particulars", which the review and the tests copy.

- Measured from the mesh (`hydrostatics`; `particulars` checks each against the mesh): waterline
  length 86.03 m and beam 13.20 m (the z = 0 section, centered at x = -0.01 m, y = 0), draft
  5.00 m, displaced volume 3405 m^3 (block coefficient 0.60), waterplane area 789 m^2, center of
  buoyancy 2.27 m below the waterline (KB 2.73 m), transverse waterplane moment 8040 m^4
  (BM_T 2.36 m).
- Chosen: GM_T = 0.9 m (0.068 B). A loaded cargo ship has GM_T of about 0.06 B to 0.08 B.
- Derived: the center of gravity is at KG = KB + BM_T - GM_T = 2.73 + 2.36 - 0.90 = 4.19 m,
  0.81 m below the waterline, over the center of the waterline section (the wave follower's
  rectangle is centered there; the center of buoyancy is 1.29 m aft of it, which a model without
  trim does not use). The natural periods are the class formulas below with these numbers:
  heave 5.33 s, roll 9.77 s, pitch 4.62 s.
- Damping ratios 0.25, 0.08, 0.25 (heave, roll, pitch): the reference wave-follower model's,
  unchanged.
- Speed under way 7 m/s (ss0_common.SHIP_SPEED_MPS, config/common.yaml ships.speed_mps):
  Froude number 7 / sqrt(g 86.03) = 0.24, a feeder's service speed (14 kn).

- OBJ parsing as complex_scene load_obj does it (v and f records, fan-split polygons from the
  first vertex, v/vt/vn forms, negative indices counted back from the last vertex read).
- The waterline (z = 0) section, the convex hull's points (the extremes of any linear
  function of the posed vertices), and the hull particulars from the class formulas.
- The steady wave-follower response for a constant-velocity track (the reference wave-follower
  model), with the 64 x 16 explicit components. The poses it gives (for z_top, the footprint
  and the anchor triggers) are reported, not gated: the seakeeping checker's references are
  not used here.

Body frame: x bow, y port, z up, z = 0 the design waterline; R = Rz(yaw) Ry(pitch) Rx(roll).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from ss0_common import GRAVITY_MPS2, FEEDER_OBJ, WATER_DENSITY_KG_M3, sea_spectrum


@dataclass
class ObjMesh:
    vertices: np.ndarray       # (n, 3) float64, as parsed
    triangles: np.ndarray      # (m, 3) int64, 0-based, after fan-splitting
    polygon_faces: int         # f records read
    material_labels: list      # usemtl label per triangle index range: [(first_triangle, label)]


def load_obj(path: Path) -> ObjMesh:
    vertices, triangles, labels = [], [], []
    faces = 0
    with open(path, "r") as handle:
        for line in handle:
            if "#" in line:
                line = line.split("#", 1)[0]
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            if tag == "v":
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "f":
                faces += 1
                count = len(vertices)
                indices = []
                for token in parts[1:]:
                    index = int(token.split("/", 1)[0])
                    indices.append(index - 1 if index > 0 else count + index)
                first = indices[0]
                for second, third in zip(indices[1:-1], indices[2:]):
                    triangles.append((first, second, third))
            elif tag == "usemtl":
                labels.append((len(triangles), parts[1] if len(parts) > 1 else ""))
    return ObjMesh(np.array(vertices, dtype=np.float64), np.array(triangles, dtype=np.int64), faces, labels)


def waterline_section(mesh: ObjMesh, level_m: float = 0.0) -> np.ndarray:
    """Points where triangle edges cross z = level (the waterline section's polygon points)."""
    v = mesh.vertices
    points = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za = v[mesh.triangles[:, a], 2] - level_m
        zb = v[mesh.triangles[:, b], 2] - level_m
        crossing = (za * zb < 0.0)
        pa, pb = v[mesh.triangles[crossing, a]], v[mesh.triangles[crossing, b]]
        t = (za[crossing] / (za[crossing] - zb[crossing]))[:, None]
        points.append(pa + t * (pb - pa))
    on_level = v[np.abs(v[:, 2] - level_m) == 0.0]
    points.append(on_level)
    return np.concatenate(points)[:, :2]


def hull_points(vertices: np.ndarray) -> np.ndarray:
    """The convex hull's vertices: every linear extreme of a rigidly posed mesh is among them."""
    return vertices[ConvexHull(vertices).vertices]


@dataclass
class ShipParticulars:
    name: str
    obj: Path
    length_m: float          # L_wl
    beam_m: float            # B_wl
    draft_m: float           # T (the keel depth)
    block_coefficient: float
    gm_ratio: float          # GM_T / B
    pivot_m: np.ndarray      # waterline section center (x_c, y_c, 0)
    periods_s: np.ndarray    # T3, T4, T5
    damping: np.ndarray = None
    added_mass_fraction: float = 0.5
    hull: np.ndarray = None  # convex hull points
    bounds: np.ndarray = None

    def __post_init__(self):
        if self.damping is None:
            self.damping = np.array([0.25, 0.08, 0.25])


# The feeder's particulars (the module docstring): the mesh's own numbers rounded to 0.01, the chosen
# GM_T (0.9 m, as a ratio of the beam) and the center of gravity that follows from them.
FEEDER = {
    "length_m": 86.03,
    "beam_m": 13.20,
    "draft_m": 5.00,
    "block_coefficient": 0.60,
    "gm_ratio": 0.9 / 13.20,
    "center_of_gravity_m": (-0.01, 0.0, -0.81),
}
SHIP_OBJS = {"feeder": FEEDER_OBJ}


def hydrostatics(mesh: ObjMesh) -> dict:
    """Displaced volume, center of buoyancy and waterplane moments of a closed mesh floating at
    z = 0: exact surface integrals over the wetted triangles (the divergence theorem; the
    waterplane cap at z = 0 contributes nothing to them)."""
    wet = []
    for triangle in mesh.vertices[mesh.triangles]:
        polygon = []
        for i in range(3):
            a, b = triangle[i], triangle[(i + 1) % 3]
            if a[2] <= 0.0:
                polygon.append(a)
            if (a[2] <= 0.0) != (b[2] <= 0.0):
                polygon.append(a + (a[2] / (a[2] - b[2])) * (b - a))
        wet += [(polygon[0], polygon[k], polygon[k + 1]) for k in range(1, len(polygon) - 1)]
    wet = np.array(wet)
    nz = 0.5 * np.cross(wet[:, 1] - wet[:, 0], wet[:, 2] - wet[:, 0])[:, 2]   # n_z dA per triangle
    x, y, z = wet[:, :, 0], wet[:, :, 1], wet[:, :, 2]

    def mean_product(p, q):   # the triangle mean of p q for linear p, q
        return (np.sum(p * q, axis=1) + np.sum(p, axis=1) * np.sum(q, axis=1)) / 12.0

    sign = 1.0 if np.sum(z.mean(axis=1) * nz) > 0.0 else -1.0     # outward or inward normals
    nz = sign * nz
    volume = float(np.sum(z.mean(axis=1) * nz))
    area = -float(np.sum(nz))
    x_f = -float(np.sum(x.mean(axis=1) * nz)) / area
    y_f = -float(np.sum(y.mean(axis=1) * nz)) / area
    return {
        "volume_m3": volume,
        "buoyancy_center_m": [float(np.sum(mean_product(x, z) * nz)) / volume,
                              float(np.sum(mean_product(y, z) * nz)) / volume,
                              float(np.sum(0.5 * mean_product(z, z) * nz)) / volume],
        "waterplane_area_m2": area,
        "waterplane_center_m": [x_f, y_f],
        "transverse_moment_m4": -float(np.sum(mean_product(y, y) * nz)) - area * y_f ** 2,
        "longitudinal_moment_m4": -float(np.sum(mean_product(x, x) * nz)) - area * x_f ** 2,
    }


def class_periods(length_m, beam_m, draft_m, block_coefficient, gm_ratio) -> np.ndarray:
    """Class periods: T3 = 2 pi sqrt(C_b T/(0.425 g)),
    T4 = 2 pi 0.35 B / sqrt(gm_ratio g B), T5 = 2 pi sqrt(1.5 C_b T/(0.85 g))."""
    g = GRAVITY_MPS2
    return np.array([2 * math.pi * math.sqrt(block_coefficient * draft_m / (0.425 * g)),
                     2 * math.pi * 0.35 * beam_m / math.sqrt(gm_ratio * g * beam_m),
                     2 * math.pi * math.sqrt(1.5 * block_coefficient * draft_m / (0.85 * g))])


_PARTICULARS_CACHE: dict = {}


def particulars(vessel_class: str = "feeder") -> ShipParticulars:
    """The feeder's particulars (FEEDER), each checked against the mesh, with its convex hull."""
    if vessel_class in _PARTICULARS_CACHE:
        return _PARTICULARS_CACHE[vessel_class]
    mesh = load_obj(SHIP_OBJS[vessel_class])
    section = waterline_section(mesh)
    low, high = section.min(axis=0), section.max(axis=0)
    water = hydrostatics(mesh)
    length, beam, draft = FEEDER["length_m"], FEEDER["beam_m"], FEEDER["draft_m"]
    cb, gm = FEEDER["block_coefficient"], FEEDER["gm_ratio"]
    cg = np.array(FEEDER["center_of_gravity_m"])
    kg = (draft + water["buoyancy_center_m"][2] + water["transverse_moment_m4"] / water["volume_m3"]
          - gm * beam)
    measured = {"length_m": (float(high[0] - low[0]), length), "beam_m": (float(high[1] - low[1]), beam),
                "draft_m": (float(-mesh.vertices[:, 2].min()), draft),
                "block_coefficient": (water["volume_m3"] / (length * beam * draft), cb),
                "center x": (0.5 * float(low[0] + high[0]), cg[0]),
                "center y": (0.5 * float(low[1] + high[1]), cg[1]),
                "center of gravity z": (kg - draft, cg[2])}
    for name, (value, rounded) in measured.items():
        if abs(value - rounded) > 0.006:
            raise ValueError(f"{SHIP_OBJS[vessel_class]}: {name} {value:.4f} is not FEEDER's {rounded}")
    used = mesh.vertices[np.unique(mesh.triangles)]
    ship = ShipParticulars(name=vessel_class, obj=SHIP_OBJS[vessel_class], length_m=length, beam_m=beam,
                           draft_m=draft, block_coefficient=cb, gm_ratio=gm,
                           pivot_m=np.array([cg[0], cg[1], 0.0]),
                           periods_s=class_periods(length, beam, draft, cb, gm),
                           hull=hull_points(used), bounds=np.array([used.min(axis=0), used.max(axis=0)]))
    _PARTICULARS_CACHE[vessel_class] = ship
    return ship


# --- wave components and the steady wave-follower ----------------------------------------

@dataclass
class WaveComponents:
    k_xy: np.ndarray      # (n, 2) rad/m
    omega: np.ndarray     # (n,) rad/s
    c: np.ndarray         # (n,) complex amplitude, eta = Re sum c exp(j(k.x - omega t))


def components(sea, seed: int, frequencies: int = 64, directions: int = 16) -> WaveComponents:
    """Wave components: omega in 64 equal bins on [0.5, 5] omega_p and theta in
    16 equal bins over +-90 deg about the sea's direction, one jittered point per bin,
    a = sqrt(2 S D d_omega d_theta), uniform phase; PCG64(seed)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    omega_edges = np.linspace(0.5 * sea.peak_rad_s, 5.0 * sea.peak_rad_s, frequencies + 1)
    theta_edges = sea.direction_rad + np.linspace(-0.5 * math.pi, 0.5 * math.pi, directions + 1)
    d_omega, d_theta = np.diff(omega_edges)[0], np.diff(theta_edges)[0]
    omega = np.broadcast_to(omega_edges[:-1, None] + d_omega * rng.random((frequencies, 1)),
                            (frequencies, directions))
    theta = np.broadcast_to(theta_edges[None, :-1] + d_theta * rng.random((1, directions)),
                            (frequencies, directions))
    phase = 2.0 * math.pi * rng.random((frequencies, directions))
    density = sea_spectrum.frequency_spectrum(sea, omega) * sea_spectrum.spreading(sea, omega, theta)
    amplitude = np.sqrt(2.0 * density * d_omega * d_theta)
    k = omega ** 2 / GRAVITY_MPS2
    k_xy = np.stack([k * np.cos(theta), k * np.sin(theta)], axis=-1).reshape(-1, 2)
    return WaveComponents(k_xy, omega.ravel(), (amplitude * np.exp(1j * phase)).ravel())


def _sinc(u):
    return np.sinc(u / math.pi)


def _sinc_derivative(u):
    u = np.asarray(u, dtype=float)
    small = np.abs(u) < 1e-3
    safe = np.where(small, 1.0, u)
    exact = (np.cos(safe) * safe - np.sin(safe)) / safe ** 2
    series = -u / 3.0 + u ** 3 / 30.0 - u ** 5 / 840.0
    return np.where(small, series, exact)


def steady_response(ship: ShipParticulars, waves: WaveComponents, times_s: np.ndarray,
                    velocity_mps=(0.0, 0.0), heading_rad: float = 0.0, start_xy_m=(0.0, 0.0),
                    forcing_only: bool = False):
    """Heave (m, at the pivot), roll and pitch (rad) and their rates for a constant-velocity
    track: the exact frequency response at the encounter frequency (the reference wave-follower
    model's steady path). Returns (q, q_dot), each (3, len(times)). forcing_only: the forcing
    (the least-squares wave plane with the Smith factors) without the transfer functions."""
    cos_h, sin_h = math.cos(heading_rad), math.sin(heading_rad)
    kx, ky = waves.k_xy[:, 0], waves.k_xy[:, 1]
    k = np.hypot(kx, ky)
    k_long, k_trans = kx * cos_h + ky * sin_h, -kx * sin_h + ky * cos_h
    a, b = 0.5 * k_long * ship.length_m, 0.5 * k_trans * ship.beam_m
    draft = ship.draft_m
    weights = np.stack([
        _sinc(a) * _sinc(b) * np.exp(-k * draft),
        (-6j / ship.beam_m) * _sinc(a) * _sinc_derivative(b) * np.exp(-k * draft / 2.0),
        (6j / ship.length_m) * _sinc_derivative(a) * _sinc(b) * np.exp(-k * draft / 2.0)])
    velocity = np.asarray(velocity_mps, dtype=float)
    omega_e = waves.omega - (velocity[0] * kx + velocity[1] * ky)
    w = 2.0 * math.pi / ship.periods_s
    zeta = ship.damping
    alpha = ship.added_mass_fraction
    transfer = np.stack([
        (w[0] ** 2 - alpha * omega_e ** 2 - 2j * zeta[0] * w[0] * omega_e)
        / (w[0] ** 2 - omega_e ** 2 - 2j * zeta[0] * w[0] * omega_e),
        w[1] ** 2 / (w[1] ** 2 - omega_e ** 2 - 2j * zeta[1] * w[1] * omega_e),
        w[2] ** 2 / (w[2] ** 2 - omega_e ** 2 - 2j * zeta[2] * w[2] * omega_e)])
    pivot_xy = np.array([ship.pivot_m[0] * cos_h - ship.pivot_m[1] * sin_h,
                         ship.pivot_m[0] * sin_h + ship.pivot_m[1] * cos_h]) + np.asarray(start_xy_m)
    t = np.asarray(times_s, dtype=float)
    # Phase k.x_c(t) - omega t with x_c(t) = x_c(0) + V t: rate -omega_e.
    phase = np.exp(1j * ((kx * pivot_xy[0] + ky * pivot_xy[1])[None, :] - omega_e[None, :] * t[:, None]))
    if forcing_only:
        transfer = np.ones_like(transfer)
    modal = transfer * weights * waves.c[None, :]           # (3, n)
    q = np.real(phase @ modal.T).T                           # (3, T)
    q_dot = np.real(phase @ (modal * (-1j * omega_e)[None, :]).T).T
    return q, q_dot


def rotation_matrices(roll, pitch, yaw=0.0):
    """R = Rz(yaw) Ry(pitch) Rx(roll), shape (..., 3, 3)."""
    roll, pitch = np.asarray(roll, dtype=float), np.asarray(pitch, dtype=float)
    yaw = np.broadcast_to(np.asarray(yaw, dtype=float), roll.shape)
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    r = np.empty(roll.shape + (3, 3))
    r[..., 0, 0] = cy * cp
    r[..., 0, 1] = cy * sp * sr - sy * cr
    r[..., 0, 2] = cy * sp * cr + sy * sr
    r[..., 1, 0] = sy * cp
    r[..., 1, 1] = sy * sp * sr + cy * cr
    r[..., 1, 2] = sy * sp * cr - cy * sr
    r[..., 2, 0] = -sp
    r[..., 2, 1] = cp * sr
    r[..., 2, 2] = cp * cr
    return r


def posed_points(ship: ShipParticulars, q: np.ndarray, positions_xy: np.ndarray, points=None) -> np.ndarray:
    """Points (default: the convex hull) posed at each time: rotation about the waterline pivot,
    then heave, then the track position. Shape (T, n, 3)."""
    points = ship.hull if points is None else points
    rotation = rotation_matrices(q[1], q[2])                       # (T, 3, 3)
    local = points - ship.pivot_m
    posed = np.einsum("tij,nj->tni", rotation, local) + ship.pivot_m
    posed[..., 2] += q[0][:, None]
    posed[..., :2] += positions_xy[:, None, :]
    return posed


def displacement_kg(ship: ShipParticulars) -> float:
    return WATER_DENSITY_KG_M3 * ship.block_coefficient * ship.length_m * ship.beam_m * ship.draft_m
