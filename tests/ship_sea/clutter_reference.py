# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference geometry: which sea-clutter patch a hull masks or shadows (FP64, host only).

Used by test_clutter.py. Nothing here reads implementation code or C++ output. The hulls are
unions of axis-aligned grid cells in the mesh frame (written as OBJ by the tests through
sea_reference.grid_solid, so closed by construction), posed by a translation and a yaw that is a
multiple of 90 degrees, so every posed cell is again an axis-aligned box and the geometry is
exact:

- a patch is MASKED at a row when its test point (the grid center at z = 0: the sea is flat to
  +-2 mm) lies strictly inside a posed cell;
- otherwise SHADOWED when the segment from the test point to the radar meets a posed cell (slab
  test);
- otherwise CLEAR;
- AMBIGUOUS when the class with every cell grown by BAND_M differs from the class with every cell
  shrunk by BAND_M (union of shrunk cells is inside the eroded solid and union of grown cells
  covers the dilated one, so the band is conservative).
"""

import math
from dataclasses import dataclass

import numpy as np
import sea_reference as sea_ref

CLEAR, MASKED, SHADOWED, AMBIGUOUS = 0, 1, 2, 3
NAMES = {CLEAR: "clear", MASKED: "masked", SHADOWED: "shadowed", AMBIGUOUS: "ambiguous"}

BAND_M = 0.05  # hull grown / shrunk by 5 cm: f32 vertices and ray offsets, sea height +-2 mm
BREAKER_DRIFT_M = 2.5  # u_b T_b <= (1/4) sqrt(g / (k_wb / 100)) x 1 s = 1.74 m at X band, widened

GRAZING_DEG = 30.0
SLANT_RANGE_M = 2000.0
RADAR_M = SLANT_RANGE_M * np.array(
    [0.0, -math.cos(math.radians(GRAZING_DEG)), math.sin(math.radians(GRAZING_DEG))]
)

STATIC_TIMES = tuple(0.01 * k for k in range(8))
MOVING_TIMES = tuple(0.25 * k for k in range(8))  # the moving box advances 1 m per row
BREAKING_TIMES = tuple(0.5 + k for k in range(16))  # one row per 1 s breaker slot


@dataclass(frozen=True)
class Region:
    """The clutter's patch region: patch p = j nx + i at origin + ((i + 1/2) d, (j + 1/2) d)."""

    origin_m: tuple
    extent_m: tuple
    spacing_m: float = 1.0

    @property
    def shape(self) -> tuple[int, int]:
        """(nx, ny) = ceil(extent / spacing)."""
        return tuple(int(math.ceil(e / self.spacing_m - 1e-12)) for e in self.extent_m)

    @property
    def patches(self) -> int:
        """Patch count nx * ny."""
        nx, ny = self.shape
        return nx * ny

    def centers(self) -> np.ndarray:
        """[N, 2] patch centers in patch order."""
        nx, ny = self.shape
        i, j = np.meshgrid(np.arange(nx), np.arange(ny))
        x = self.origin_m[0] + (i.reshape(-1) + 0.5) * self.spacing_m
        y = self.origin_m[1] + (j.reshape(-1) + 0.5) * self.spacing_m
        return np.stack([x, y], axis=1)


STATIC_REGION = Region((-12.0, -8.0), (40.0, 24.0))
BREAKING_REGION = Region((-14.0, -10.0), (28.0, 30.0))


@dataclass(frozen=True)
class Hull:
    """A union of mesh-frame grid cells and its rigid motion: x -> p + v t + R(yaw) (x - c)."""

    name: str
    breaks: tuple  # (xs, ys, zs), mesh frame, ascending
    filled: frozenset  # cells (i, j, k)
    mesh_id: int
    position_m: tuple = (0.0, 0.0, 0.0)
    velocity_m_s: tuple = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0  # a multiple of 90
    rotation_center_m: tuple = (0.0, 0.0, 0.0)
    open_top: bool = False  # the top faces removed (a refused open hull)

    def triangles(self) -> np.ndarray:
        """[M, 3, 3] mesh-frame triangles, outward."""
        triangles = sea_ref.grid_solid(self.breaks, set(self.filled))
        if self.open_top:
            top = max(self.breaks[2])
            triangles = triangles[~np.all(triangles[:, :, 2] == top, axis=1)]
        return triangles

    def volume_m3(self) -> float:
        """Analytic volume of the filled cells."""
        b = self.breaks
        return float(
            sum(
                (b[0][i + 1] - b[0][i]) * (b[1][j + 1] - b[1][j]) * (b[2][k + 1] - b[2][k])
                for i, j, k in self.filled
            )
        )

    def attitude(self) -> tuple:
        """The kinematics attitude quaternion [w, x, y, z] of the yaw."""
        half = math.radians(self.yaw_deg) / 2
        return (math.cos(half), 0.0, 0.0, math.sin(half))

    def rotation(self) -> np.ndarray:
        """The exact rotation matrix of the yaw (a multiple of 90 deg)."""
        quarter = round(self.yaw_deg / 90.0)
        assert math.isclose(quarter * 90.0, self.yaw_deg), "yaw must be a multiple of 90 deg"
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarter % 4]
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)

    def scene_boxes(self, t: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each posed cell as (lo, hi) in the scene frame at time t (s after the epoch)."""
        rotation = self.rotation()
        origin = np.array(self.position_m) + np.array(self.velocity_m_s) * t
        center = np.array(self.rotation_center_m, dtype=float)
        boxes = []
        b = self.breaks
        for i, j, k in sorted(self.filled):
            lo = np.array([b[0][i], b[1][j], b[2][k]], dtype=float)
            hi = np.array([b[0][i + 1], b[1][j + 1], b[2][k + 1]], dtype=float)
            corners = np.array([lo, hi]) - center
            posed = origin + corners @ rotation.T
            boxes.append((posed.min(axis=0), posed.max(axis=0)))
        return boxes


def _box(name, half_x, half_y, bottom, top, mesh_id, **pose) -> Hull:
    return Hull(
        name,
        ((-half_x, half_x), (-half_y, half_y), (bottom, top)),
        frozenset({(0, 0, 0)}),
        mesh_id,
        **pose,
    )


HULLS = {
    # A: scene x in [-8, 0], y in [-3, 3], z in [-2, 2.9] (straddles the waterline)
    "box_a": _box("box_a", 4.0, 3.0, -2.0, 2.9, 41, position_m=(-4.0, 0.0, 0.0)),
    # B: an L in the waterplane, scene cells x[6,12] y[-4,2], x[6,12] y[2,6], x[12,18] y[2,6],
    # z in [-1.5, 2.3]; posed by yaw 90 deg about the rotation center (1, 2, 0) placed at
    # (12, 1, 0). The notch x[12,18] y[-4,2] opens toward the radar.
    "l_b": Hull(
        "l_b",
        ((-4.0, 2.0, 6.0), (-4.0, 2.0, 8.0), (-1.5, 2.3)),
        frozenset({(0, 1, 0), (1, 1, 0), (1, 0, 0)}),
        42,
        position_m=(12.0, 1.0, 0.0),
        yaw_deg=90.0,
        rotation_center_m=(1.0, 2.0, 0.0),
    ),
    # C: submerged, scene x in [20, 26], y in [-6, 0], z in [-3, -0.5]
    "submerged_c": _box("submerged_c", 3.0, 3.0, -3.0, -0.5, 43, position_m=(23.0, -3.0, 0.0)),
    # F: far behind the region, off every line of sight
    "far_f": _box("far_f", 4.0, 3.0, -2.0, 2.9, 44, position_m=(-40.0, 40.0, 0.0)),
    # A moving at 4 m/s along +x: scene x in [-8 + 4t, 4t]
    "moving_a": _box(
        "moving_a",
        4.0,
        3.0,
        -2.0,
        2.9,
        45,
        position_m=(-4.0, 0.0, 0.0),
        velocity_m_s=(4.0, 0.0, 0.0),
    ),
    # D (breakers): scene x in [-8, 8], y in [-6, 6], z in [-2, 2.9]
    "big_d": _box("big_d", 8.0, 6.0, -2.0, 2.9, 46),
    # A without its top faces, refused as open (4 open edges)
    "open_a": Hull(
        "open_a",
        ((-4.0, 4.0), (-3.0, 3.0), (-2.0, 2.9)),
        frozenset({(0, 0, 0)}),
        47,
        position_m=(-4.0, 0.0, 0.0),
        open_top=True,
    ),
}

INTENDED_SCENE_BOXES = {
    "box_a": [((-8, -3, -2), (0, 3, 2.9))],
    "l_b": [
        ((6, -4, -1.5), (12, 2, 2.3)),
        ((6, 2, -1.5), (12, 6, 2.3)),
        ((12, 2, -1.5), (18, 6, 2.3)),
    ],
    "submerged_c": [((20, -6, -3), (26, 0, -0.5))],
    "far_f": [((-44, 37, -2), (-36, 43, 2.9))],
    "big_d": [((-8, -6, -2), (8, 6, 2.9))],
}

# The static case's waterplane polygons (hulls A and B; C is below the water) as rectangles.
WATERPLANE_RECTANGLES = [((-8, -3), (0, 3)), ((6, -4), (12, 6)), ((12, 2), (18, 6))]
NOTCH_RECTANGLE = ((12.0, -4.0), (18.0, 2.0))
SUBMERGED_RECTANGLE = ((20.0, -6.0), (26.0, 0.0))
# Far-field shadow casters of the static case: (x range, back face y, height above water).
SHADOW_CASTERS = [((-8.0, 0.0), 3.0, 2.9), ((6.0, 18.0), 6.0, 2.3)]
STATIC_MASKED_PER_ROW = 8 * 6 + 6 * 6 + 6 * 4 + 6 * 4  # 132
STATIC_SHADOWED_PER_ROW = 8 * 5 + 12 * 4  # 88: 5 rows behind A (5.02 m), 4 behind B (3.98 m)


def _inside(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.all((points > lo) & (points < hi), axis=1)


def _segment_hits(points: np.ndarray, radar: np.ndarray, lo, hi) -> np.ndarray:
    """Does the segment from each point to the radar meet the closed box [lo, hi]? (slab test)"""
    if np.any(lo > hi):
        return np.zeros(len(points), dtype=bool)
    d = radar[None, :] - points
    enter = np.zeros(len(points))
    leave = np.ones(len(points))
    with np.errstate(divide="ignore", invalid="ignore"):
        for axis in range(3):
            parallel = d[:, axis] == 0
            t1 = (lo[axis] - points[:, axis]) / d[:, axis]
            t2 = (hi[axis] - points[:, axis]) / d[:, axis]
            near, far = np.minimum(t1, t2), np.maximum(t1, t2)
            outside = parallel & ((points[:, axis] < lo[axis]) | (points[:, axis] > hi[axis]))
            near = np.where(parallel, -np.inf, near)
            far = np.where(parallel, np.inf, far)
            enter = np.maximum(enter, near)
            leave = np.minimum(leave, far)
            leave = np.where(outside, -1.0, leave)
    return enter <= leave


def _classes(points, radar, boxes, grow: float) -> np.ndarray:
    """Exact class of each point for every box grown by `grow` (negative shrinks)."""
    masked = np.zeros(len(points), dtype=bool)
    shadowed = np.zeros(len(points), dtype=bool)
    for lo, hi in boxes:
        glo, ghi = lo - grow, hi + grow
        if np.any(glo >= ghi):
            continue
        masked |= _inside(points, glo, ghi)
        shadowed |= _segment_hits(points, radar, glo, ghi)
    return np.where(masked, MASKED, np.where(shadowed, SHADOWED, CLEAR))


def classify(points_xy: np.ndarray, boxes, radar=RADAR_M, band: float = BAND_M) -> np.ndarray:
    """Class of each test point (z = 0) against posed boxes; AMBIGUOUS inside the band."""
    points = np.column_stack([points_xy, np.zeros(len(points_xy))])
    small = _classes(points, radar, boxes, -band)
    large = _classes(points, radar, boxes, band)
    return np.where(small == large, small, AMBIGUOUS)


def classify_case(hulls, region: Region, times, band: float = BAND_M) -> np.ndarray:
    """[T, N] classes of every patch at every row of a case."""
    centers = region.centers()
    states = np.zeros((len(times), len(centers)), dtype=np.int8)
    for row, t in enumerate(times):
        boxes = [box for hull in hulls for box in hull.scene_boxes(t)]
        states[row] = classify(centers, boxes, band=band)
    return states


def classification_margin(hulls, region: Region, times) -> float:
    """The largest band (to 1 mm, at most 1 m) at which no patch-row of the case is ambiguous."""
    low, high = 0.0, 1.0
    if not np.any(classify_case(hulls, region, times, high) == AMBIGUOUS):
        return high
    while high - low > 1e-3:
        middle = (low + high) / 2
        if np.any(classify_case(hulls, region, times, middle) == AMBIGUOUS):
            high = middle
        else:
            low = middle
    return low


def core_points(points_xy: np.ndarray, flags: np.ndarray, centers: np.ndarray, radius: float):
    """For each point: some patch center lies within `radius` and every such center is flagged."""
    distance = np.linalg.norm(points_xy[:, None, :] - centers[None, :, :], axis=2)
    near = distance <= radius
    return np.any(near, axis=1) & np.all(~near | flags[None, :], axis=1)
