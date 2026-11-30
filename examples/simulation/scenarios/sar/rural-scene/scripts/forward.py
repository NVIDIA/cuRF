# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The terrain review's forward model, from a case's exported layers.

- Layers: the terrain surface layer format (layers.json, one raw little-endian file per layer,
  instances.bin), sampled by the surface's rules: bilinear elevation and soil with the edge
  band extended, nearest-cell class, template and canopy heights, slope the bilinear
  interpolation of the cell-centered central differences (one-sided on the border).
- Forward map: a point (x, y, z) images at (x, y'), y' = y_t + sqrt((y - y_t)^2 - 2 H z + z^2),
  exact for the straight level track; J = dy'/dy along a range line.
- March: from each carrier toward the aperture-center radar, horizontal step
  L/2, first sample at L/2; blocked when below the bilinear elevation minus 0.01 m; inside a
  crown (nearest cell, base < height above ground < top) the
  path accumulates per template; Tr = 0 if blocked, else exp(-2 sum kappa_t path_t). The march
  stops at the layer edge or when the ray is above an upper bound of every surface it can still
  reach (sliding maxima of the elevation + canopy top over 4, 16 and 64 m and the
  whole scene ahead, widened across range by the largest azimuth drift): an exact acceleration.
- Carriers: ground patches on the patch grid, canopy carriers (one seeded draw of the
  dithered position per carrier: a Monte Carlo of the expectation; power sigma_v V g with g the
  canopy_gain of the patch center's nearest cell), trunks with their stem lean (the off-specular
  length factor of the trunk-ground term), averaged over the aperture with the Hamming^2 pulse
  weights because the mechanism evaluates it per pulse.
- Expected image: mu = sum P h(x - x'), with h the separable Hamming |IPR|^2 of unit integral.
- Self-check K2: the march against the clutter's closed forms (cylinder far edge, slab Beer-Lambert,
  ridge shadow) on synthetic layers.

numpy and scipy only; the march runs in worker processes (REVIEW_WORKERS, default 16).
"""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

NO_TEMPLATE = 255
SELF_SHADOW_M = 0.01
SHADOWED = 1.0 - 1e-6
DTYPES = {"f32": "<f4", "f64": "<f8", "u8": "u1", "u16": "<u2", "u32": "<u4", "u64": "<u8", "i32": "<i4"}


# --- layers -------------------------------------------------------------------------------------


@dataclass
class Layers:
    x0: float
    y0: float
    spacing: float
    nx: int
    ny: int
    arrays: dict
    instances: np.ndarray | None = None
    manifest: dict = field(default_factory=dict)
    directory: Path | None = None

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        manifest = json.loads((directory / "layers.json").read_text())
        nx, ny = int(manifest["nx"]), int(manifest["ny"])
        arrays = {}
        for entry in manifest["layers"]:
            arrays[entry["name"]] = np.fromfile(directory / entry["file"], DTYPES[entry["dtype"]]).reshape(ny, nx)
        instances = None
        table = manifest.get("instances")
        if table and int(table["count"]) > 0:
            names, formats, offsets, offset = [], [], [], 0
            for column in table["columns"]:
                names.append(column["name"])
                formats.append(DTYPES[column["dtype"]])
                offsets.append(offset)
                offset += np.dtype(DTYPES[column["dtype"]]).itemsize
            dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": offset})
            instances = np.fromfile(directory / table["file"], dtype, count=int(table["count"]))
        origin = manifest["origin_m"]
        return cls(float(origin[0]), float(origin[1]), float(manifest["spacing_m"]), nx, ny, arrays, instances,
                   manifest, directory)

    def __getitem__(self, name):
        return self.arrays[name]

    @property
    def extent(self):
        return self.nx * self.spacing, self.ny * self.spacing

    def cell_centers(self):
        return (self.x0 + (np.arange(self.nx) + 0.5) * self.spacing,
                self.y0 + (np.arange(self.ny) + 0.5) * self.spacing)

    def nearest(self, x, y):
        i = np.clip(np.floor((np.asarray(x) - self.x0) / self.spacing), 0, self.nx - 1).astype(np.int64)
        j = np.clip(np.floor((np.asarray(y) - self.y0) / self.spacing), 0, self.ny - 1).astype(np.int64)
        return i, j

    def stencil(self, x, y):
        u = np.clip((np.asarray(x, float) - self.x0) / self.spacing - 0.5, 0.0, self.nx - 1.0)
        v = np.clip((np.asarray(y, float) - self.y0) / self.spacing - 0.5, 0.0, self.ny - 1.0)
        i0 = np.minimum(np.floor(u), self.nx - 2).astype(np.int64)
        j0 = np.minimum(np.floor(v), self.ny - 2).astype(np.int64)
        return i0, j0, u - i0, v - j0

    def bilinear(self, values, x, y):
        values = self.arrays[values] if isinstance(values, str) else values
        i0, j0, t, w = self.stencil(x, y)
        return ((1 - t) * (1 - w) * values[j0, i0] + t * (1 - w) * values[j0, i0 + 1]
                + (1 - t) * w * values[j0 + 1, i0] + t * w * values[j0 + 1, i0 + 1])

    def gradient(self):
        if "_gx" not in self.arrays:
            e = self.arrays["elevation"].astype(np.float64)
            gx = np.empty_like(e)
            gy = np.empty_like(e)
            gx[:, 1:-1] = (e[:, 2:] - e[:, :-2]) / (2 * self.spacing)
            gx[:, 0] = (e[:, 1] - e[:, 0]) / self.spacing
            gx[:, -1] = (e[:, -1] - e[:, -2]) / self.spacing
            gy[1:-1] = (e[2:] - e[:-2]) / (2 * self.spacing)
            gy[0] = (e[1] - e[0]) / self.spacing
            gy[-1] = (e[-1] - e[-2]) / self.spacing
            self.arrays["_gx"], self.arrays["_gy"] = gx, gy
        return self.arrays["_gx"], self.arrays["_gy"]

    def slope(self, x, y):
        gx, gy = self.gradient()
        return self.bilinear(gx, x, y), self.bilinear(gy, x, y)


# --- geometry -----------------------------------------------------------------------------------


@dataclass
class Collection:
    altitude: float
    track_y: float
    radar: np.ndarray        # aperture-center TX position
    theta: float             # incidence at the SRP (rad)
    rho: float
    rho_ground: float
    wavelength: float
    aperture_angle: float
    r_over_v: float

    @classmethod
    def from_case(cls, geometry):
        center = geometry["region_center_m"]
        radar = np.array([center[0], geometry["track_y_m"], geometry["altitude_m"]])
        return cls(geometry["altitude_m"], geometry["track_y_m"], radar, math.radians(geometry["incidence_deg"]),
                   geometry["rho_m"], geometry["rho_ground_m"], geometry["wavelength_m"],
                   geometry["aperture_angle_rad"], geometry["r_over_v_s"])

    def image_y(self, y, z):
        d = np.asarray(y, float) - self.track_y
        z = np.asarray(z, float)
        return self.track_y + np.sqrt(d * d - 2.0 * self.altitude * z + z * z)

    def jacobian(self, y, z, ey):
        d = np.asarray(y, float) - self.track_y
        return (d - (self.altitude - np.asarray(z)) * np.asarray(ey)) / (self.image_y(y, z) - self.track_y)

    def local_incidence(self, x, y, z, ex, ey):
        """Angle (rad) between the surface normal and the direction to the aperture-center radar."""
        dx, dy, dz = self.radar[0] - x, self.radar[1] - y, self.radar[2] - z
        norm = np.sqrt(dx * dx + dy * dy + dz * dz) * np.sqrt(1.0 + ex * ex + ey * ey)
        return np.arccos(np.clip((-ex * dx - ey * dy + dz) / norm, -1.0, 1.0))

    def incidence(self, x, y, z):
        """Incidence from the vertical of the line of sight."""
        dx, dy, dz = self.radar[0] - x, self.radar[1] - y, self.radar[2] - z
        return np.arccos(dz / np.sqrt(dx * dx + dy * dy + dz * dz))


# --- march --------------------------------------------------------------------------------------


@dataclass
class MarchFields:
    x0: float
    y0: float
    spacing: float
    nx: int
    ny: int
    elevation: np.ndarray
    template: np.ndarray     # u8, 255 where no crown (kappa 0)
    base: np.ndarray
    top: np.ndarray
    bounds: list             # [(horizon m or inf, max surface over the window)]


_FIELDS: MarchFields | None = None
_RAYS: dict | None = None


def march_fields(layers, drift_m=20.0):
    template = layers["canopy_template"].copy()
    top = layers["canopy_top"].astype(np.float32)
    base = layers["canopy_base"].astype(np.float32)
    template[~(top > base)] = NO_TEMPLATE
    elevation = layers["elevation"].astype(np.float64)
    # The bilinear elevation at a sample is at most the largest of its 3 x 3 cells, and a crown
    # sample lies below that elevation plus the nearest cell's top.
    surface = (ndimage.maximum_filter(elevation, 3, mode="nearest")
               + np.where(template != NO_TEMPLATE, top, 0.0)).astype(np.float32)
    columns = int(math.ceil(drift_m / layers.spacing)) + 2
    widened = ndimage.maximum_filter1d(surface, 2 * columns + 1, axis=1, mode="nearest")
    widened = ndimage.maximum_filter1d(widened, 3, axis=0, mode="nearest")
    bounds = []
    for horizon in (4.0, 16.0, 64.0):
        rows = int(math.ceil(horizon / layers.spacing)) + 1
        bounds.append((horizon, ndimage.maximum_filter1d(widened, 2 * rows + 1, axis=0, mode="nearest")))
    bounds.append((math.inf, np.maximum.accumulate(widened, axis=0)))  # rays travel toward -y
    return MarchFields(layers.x0, layers.y0, layers.spacing, layers.nx, layers.ny, elevation, template, base, top,
                       bounds)


def _march_range(bounds):
    lo, hi = bounds
    f, r = _FIELDS, _RAYS
    radar = r["radar"]
    x = r["x"][lo:hi].astype(np.float64)
    y = r["y"][lo:hi].astype(np.float64)
    z = r["z"][lo:hi].astype(np.float64)
    n = hi - lo
    dx, dy, dz = radar[0] - x, radar[1] - y, radar[2] - z
    dh = np.hypot(dx, dy)
    ux, uy, m = dx / dh, dy / dh, dz / dh
    step = 0.5 * f.spacing
    seg = step * np.sqrt(1.0 + m * m)
    blocked = np.zeros(n, np.uint8)        # 0 clear, 1 terrain
    path = np.zeros((n, 4), np.float32)
    crossings = np.zeros(n, np.uint16)
    index = np.arange(n)
    previous = np.zeros(n, bool)
    elevation = f.elevation.ravel()
    template, base, top = f.template.ravel(), f.base.ravel(), f.top.ravel()
    finite_horizons = [h for h, _ in f.bounds[:-1]]
    flat_bounds = [b.ravel() for _, b in f.bounds]
    px, py, pz = x.copy(), y.copy(), z.copy()
    while index.size:
        px += ux * step
        py += uy * step
        pz += m * step
        fi = (px - f.x0) / f.spacing
        fj = (py - f.y0) / f.spacing
        out = (fi < 0) | (fi > f.nx) | (fj < 0) | (fj > f.ny)
        ci = np.clip(fi.astype(np.int64), 0, f.nx - 1)
        cj = np.clip(fj.astype(np.int64), 0, f.ny - 1)
        cell = cj * f.nx + ci
        clear = pz > flat_bounds[0][cell]
        for k, horizon in enumerate(finite_horizons):
            clear &= pz + m * horizon > flat_bounds[k + 1][cell]
        u = np.clip(fi - 0.5, 0.0, f.nx - 1.0)
        v = np.clip(fj - 0.5, 0.0, f.ny - 1.0)
        i0 = np.minimum(u.astype(np.int64), f.nx - 2)
        j0 = np.minimum(v.astype(np.int64), f.ny - 2)
        t, w = u - i0, v - j0
        k00 = j0 * f.nx + i0
        e = ((1 - t) * (1 - w) * elevation[k00] + t * (1 - w) * elevation[k00 + 1]
             + (1 - t) * w * elevation[k00 + f.nx] + t * w * elevation[k00 + f.nx + 1])
        live = ~out & ~clear
        by_terrain = live & (pz < e - SELF_SHADOW_M)
        blocked[index[by_terrain]] = 1
        tpl = template[cell]
        height = pz - e
        inside = live & (tpl != NO_TEMPLATE) & (height > base[cell]) & (height < top[cell])
        path[index[inside], tpl[inside]] += seg[inside]
        crossings[index] += (inside != previous).astype(np.uint16)
        keep = live & ~by_terrain
        if not keep.all():
            index, px, py, pz, ux, uy, m, seg = (a[keep] for a in (index, px, py, pz, ux, uy, m, seg))
            previous = inside[keep]
        else:
            previous = inside
    return lo, blocked, path, crossings


def march(fields, x, y, z, radar, workers=None, chunk=200000):
    """Per ray: blocked (0 clear, 1 terrain), crown path per template (m), crown
    boundary crossings. The rays run toward radar; every ray must head toward -y."""
    global _FIELDS, _RAYS
    x, y, z = (np.ascontiguousarray(a, np.float64) for a in (x, y, z))
    n = x.size
    blocked = np.zeros(n, np.uint8)
    path = np.zeros((n, 4), np.float32)
    crossings = np.zeros(n, np.uint16)
    if n == 0:
        return blocked, path, crossings
    if not np.all(radar[1] < y):
        raise ValueError("the march assumes the radar on the -y side of every ray start")
    _FIELDS, _RAYS = fields, {"x": x, "y": y, "z": z, "radar": np.asarray(radar, float)}
    ranges = [(lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]
    workers = workers or int(os.environ.get("REVIEW_WORKERS", "16"))
    if workers <= 1 or len(ranges) == 1:
        results = map(_march_range, ranges)
        for lo, b, p, c in results:
            blocked[lo:lo + b.size], path[lo:lo + b.size], crossings[lo:lo + b.size] = b, p, c
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(ranges)), mp_context=get_context("fork")) as pool:
            for lo, b, p, c in pool.map(_march_range, ranges):
                blocked[lo:lo + b.size], path[lo:lo + b.size], crossings[lo:lo + b.size] = b, p, c
    _FIELDS = _RAYS = None
    return blocked, path, crossings


def transmissivity(blocked, path, kappa):
    """Two-way Tr from a march: 0 if blocked, else exp(-2 sum_t kappa_t path_t)."""
    return np.where(blocked > 0, 0.0, np.exp(-2.0 * (path.astype(np.float64) @ np.asarray(kappa, float))))


def drift_bound(layers, collection, region_origin, region_m):
    """The largest azimuth drift of a ray from the region before it rises above the scene's
    highest surface: (longest horizontal path to escape) x (largest |dx/dh|)."""
    e = layers["elevation"]
    highest = float(e.max()) + max(float(layers["canopy_top"].max()), 0.0)
    relief = highest - float(e.min())
    dx = max(abs(region_origin[0] - collection.radar[0]), abs(region_origin[0] + region_m - collection.radar[0]))
    near = region_origin[1] - collection.track_y
    far = math.hypot(dx, region_origin[1] + region_m - collection.track_y)
    slope_min = (collection.altitude - highest) / far
    return relief / slope_min * dx / near + 2.0 * layers.spacing


# --- carriers -----------------------------------------------------------------------------------


@dataclass
class Carriers:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    power: np.ndarray        # |S|^2 without Tr (m^2)
    component: np.ndarray    # 0 ground, 1 canopy, 2 trunk
    cls: np.ndarray          # land class of the cell
    tr_x: np.ndarray         # march start (trunks: mid-trunk)
    tr_y: np.ndarray
    tr_z: np.ndarray
    extra: dict


def ground_patches(layers, collection, region_origin, region_m, spacing):
    """Ground patch centers on the patch grid with their attributes."""
    n = int(round(region_m / spacing))
    centers = region_origin[0] + (np.arange(n) + 0.5) * spacing, region_origin[1] + (np.arange(n) + 0.5) * spacing
    gx, gy = np.meshgrid(*centers)
    x, y = gx.ravel(), gy.ravel()
    z = layers.bilinear("elevation", x, y)
    ex, ey = layers.slope(x, y)
    i, j = layers.nearest(x, y)
    attributes = {
        "x": x, "y": y, "z": z, "ex": ex, "ey": ey,
        "cls": layers["land_cover"][j, i],
        "mv": layers.bilinear("soil_moisture", x, y),
        "s": layers.bilinear("soil_rms_height", x, y),
        "template": layers["canopy_template"][j, i],
        "top": layers["canopy_top"][j, i].astype(np.float64),
        "base": layers["canopy_base"][j, i].astype(np.float64),
        "density": layers.bilinear("canopy_density", x, y),
        # The canopy brightness factor at the nearest cell.
        "gain": layers["canopy_gain"][j, i].astype(np.float64),
        "theta_l": collection.local_incidence(x, y, z, ex, ey),
        "area": spacing * spacing * np.sqrt(1.0 + ex * ex + ey * ey),
        "image_y": collection.image_y(y, z),
        "jacobian": collection.jacobian(y, z, ey),
    }
    return attributes


def canopy_carriers(layers, ground, spacing, layers_per_cell, seed=20261106):
    """Canopy carriers (one seeded draw each) for every patch with canopy."""
    has = (ground["template"] != NO_TEMPLATE) & (ground["top"] > ground["base"]) & (ground["density"] > 0)
    patch = np.repeat(np.nonzero(has)[0], layers_per_cell)
    layer = np.tile(np.arange(layers_per_cell), int(has.sum()))
    rng = np.random.default_rng(seed)
    x = ground["x"][patch] + (rng.random(patch.size) - 0.5) * spacing
    y = ground["y"][patch] + (rng.random(patch.size) - 0.5) * spacing
    t = ground["top"][patch] - ground["base"][patch]
    height = ground["base"][patch] + (layer + rng.random(patch.size)) * t / layers_per_cell
    z = layers.bilinear("elevation", x, y) + height
    volume = spacing * spacing * ground["density"][patch] * t / layers_per_cell
    return {"patch": patch, "layer": layer, "x": x, "y": y, "z": z, "template": ground["template"][patch],
            "volume": volume, "gain": ground["gain"][patch], "cls": ground["cls"][patch]}


def trunk_carriers(layers, region_origin, region_m):
    """Trunk carriers: broadleaf or conifer with a trunk, stem in the half-open region."""
    table = layers.instances
    if table is None:
        return {"x": np.zeros(0), "y": np.zeros(0), "z": np.zeros(0), "diameter": np.zeros(0), "crown_base": np.zeros(0),
                "template": np.zeros(0, np.uint8), "lean": np.zeros(0), "lean_azimuth": np.zeros(0)}
    x, y = table["x_m"].astype(np.float64), table["y_m"].astype(np.float64)
    keep = ((table["template_id"] <= 1) & (table["trunk_diameter_m"] > 0)
            & (x >= region_origin[0]) & (x < region_origin[0] + region_m)
            & (y >= region_origin[1]) & (y < region_origin[1] + region_m))
    rows = table[keep]
    return {"x": x[keep], "y": y[keep], "z": rows["ground_elevation_m"].astype(np.float64),
            "diameter": rows["trunk_diameter_m"].astype(np.float64), "crown_base": rows["crown_base_m"].astype(np.float64),
            "template": rows["template_id"].astype(np.uint8),
            # The stem axis enters the off-specular length factor.
            "lean": rows["lean_angle_rad"].astype(np.float64), "lean_azimuth": rows["lean_azimuth_rad"].astype(np.float64)}


APERTURE_SAMPLES = 64


def aperture_samples(geometry, count=APERTURE_SAMPLES):
    """`count` TX positions along the pulse track (midpoints of equal parts from the first to the
    last pulse) and their weights w^2 / sum w^2, w the pulse-domain Hamming window: the image
    energy of a static carrier whose |S|^2 varies over the pulses integrates sum_p w_p^2 |S_p|^2,
    and K_c normalizes it by sum_p w_p^2."""
    start = np.asarray(geometry["platform_start_m"], float)
    end = np.asarray(geometry["platform_end_m"], float)
    u = (np.arange(count) + 0.5) / count
    w = 0.54 - 0.46 * np.cos(2.0 * np.pi * u)
    return start + u[:, None] * (end - start), w * w / np.sum(w * w)


def trunk_power_aperture(band, pol, layers, trunks, geometry, count=APERTURE_SAMPLES):
    """Trunk-ground |S|^2 before Tr, averaged over the aperture. The
    off-specular lobe pi/(k h_b sin theta_l) (0.2-0.35 deg) is narrower than the aperture
    (0.9-3 deg), and the mechanism evaluates the factor per pulse."""
    import references as ref  # noqa: PLC0415 (references does not import this module)

    x, y, z = trunks["x"], trunks["y"], trunks["z"]
    ex, ey = layers.slope(x, y)
    mv = layers.bilinear("soil_moisture", x, y)
    rms = layers.bilinear("soil_rms_height", x, y)
    positions, weights = aperture_samples(geometry, count)
    power = np.zeros(x.size)
    for p, weight in zip(positions, weights):
        to_radar = np.stack([p[0] - x, p[1] - y, p[2] - z])
        power += weight * np.nan_to_num(ref.trunk_rcs(band, pol, to_radar, ex, ey, trunks["lean"], trunks["lean_azimuth"],
                                                      trunks["diameter"], trunks["crown_base"], mv, rms), nan=0.0)
    return power


# --- expected image -----------------------------------------------------------------------------


@dataclass
class ImageGrid:
    x: np.ndarray
    y: np.ndarray

    @property
    def pixel(self):
        return float(self.x[1] - self.x[0])

    @property
    def shape(self):
        return self.y.size, self.x.size

    def index(self, x, y):
        """Nearest pixel (row, column) and whether it is inside."""
        p = self.pixel
        c = np.rint((np.asarray(x) - self.x[0]) / p).astype(np.int64)
        r = np.rint((np.asarray(y) - self.y[0]) / p).astype(np.int64)
        inside = (c >= 0) & (c < self.x.size) & (r >= 0) & (r < self.y.size)
        return r, c, inside


def deposit(grid, x, y, weight):
    """Bilinear splat of weights at (x, y) onto the pixel grid, per unit area (weights / m^2)."""
    p = grid.pixel
    u = (np.asarray(x, float) - grid.x[0]) / p
    v = (np.asarray(y, float) - grid.y[0]) / p
    i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    t, w = u - i0, v - j0
    ny, nx = grid.shape
    total = np.zeros(ny * nx)
    weight = np.asarray(weight, float)
    for di, dj, share in ((0, 0, (1 - t) * (1 - w)), (1, 0, t * (1 - w)), (0, 1, (1 - t) * w), (1, 1, t * w)):
        i, j = i0 + di, j0 + dj
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        total += np.bincount(j[ok] * nx + i[ok], weights=(weight * share)[ok], minlength=ny * nx)
    return total.reshape(ny, nx) / (p * p)


def count_raster(grid, x, y, flags=None):
    """Number of points (or of flagged points) per pixel, nearest pixel."""
    r, c, inside = grid.index(x, y)
    if flags is not None:
        inside &= np.asarray(flags, bool)
    ny, nx = grid.shape
    return np.bincount(r[inside] * nx + c[inside], minlength=ny * nx).reshape(ny, nx)


def hamming_ipr(offsets_m, band_cycles_per_m, nodes=2048):
    """|IPR|^2 of a Hamming window over a spatial-frequency band (direct transform of the window)."""
    u = (np.arange(nodes) + 0.5) / nodes - 0.5
    weights = 0.54 + 0.46 * np.cos(2 * np.pi * u)
    phase = np.exp(2j * np.pi * np.outer(np.asarray(offsets_m), u * band_cycles_per_m))
    return np.abs(phase @ weights) ** 2


def ipr_kernels(collection, pixel, extent_cells=40):
    """Separable 1-D kernels (azimuth, ground range) on the pixel grid, each summing to 1."""
    kernels = []
    for width in (collection.rho, collection.rho_ground):
        half = int(math.ceil(extent_cells * width / pixel))
        offsets = np.arange(-half, half + 1) * pixel
        values = hamming_ipr(offsets, 1.0 / width)
        kernels.append(values / values.sum())
    return kernels


def blur(density, kernels):
    """Convolve with the separable IPR (columns: azimuth kernel, rows: range kernel)."""
    kx, ky = kernels
    out = signal.oaconvolve(density, kx[None, :], mode="same")
    return signal.oaconvolve(out, ky[:, None], mode="same")


def box_dilate(mask, half_rows, half_columns):
    """Every pixel whose box of half sizes (rows, columns) touches a True pixel."""
    out = ndimage.maximum_filter1d(mask.astype(np.uint8), 2 * half_columns + 1, axis=1, mode="constant")
    return ndimage.maximum_filter1d(out, 2 * half_rows + 1, axis=0, mode="constant").astype(bool)


def segments_raster(grid, x, y_from, y_to):
    """Mark every pixel along vertical image segments (x, [y_from, y_to])."""
    p = grid.pixel
    low, high = np.minimum(y_from, y_to), np.maximum(y_from, y_to)
    counts = np.maximum(np.ceil((high - low) / p).astype(np.int64) + 1, 1)
    ny, nx = grid.shape
    marks = np.zeros(ny * nx, bool)
    if x.size == 0:
        return marks.reshape(ny, nx)
    limit = 20_000_000  # marks per chunk
    cumulative = np.cumsum(counts)
    cuts = np.searchsorted(cumulative, np.arange(limit, int(cumulative[-1]), limit))
    bounds = np.unique(np.concatenate([[0], cuts, [x.size]]))
    for start, stop in zip(bounds[:-1], bounds[1:]):
        k = counts[start:stop]
        which = np.repeat(np.arange(start, stop), k)
        offset = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
        ys = low[which] + offset * p
        r, c, inside = grid.index(x[which], ys)
        marks[r[inside] * nx + c[inside]] = True
    return marks.reshape(ny, nx)


# --- self-check K2 ------------------------------------------------------------------------------


def _synthetic_layers(spacing, nx, ny, elevation, template, top, base):
    arrays = {"elevation": elevation.astype(np.float32), "canopy_template": template.astype(np.uint8),
              "canopy_top": top.astype(np.float32), "canopy_base": base.astype(np.float32)}
    return Layers(-0.5 * nx * spacing, -0.5 * ny * spacing, spacing, nx, ny, arrays)


def self_check(theta_degrees=(25.0, 40.0, 55.0)):
    """K2: the march against the clutter mechanism_reference closed forms. Returns check rows."""
    rows = []
    far = 1.0e7  # a radar this far away makes the rays parallel to 1e-6
    # Cylinder crown (radius R, base 0, top h) on flat ground, 0.02 m cells: the far edge of its
    # ground shadow along the look direction is h tan(theta) + R from the stem.
    spacing, radius, height, kappa = 0.02, 3.0, 12.0, 0.05
    nx, ny = 400, 1800
    xs = (np.arange(nx) + 0.5) * spacing - 0.5 * nx * spacing
    ys = (np.arange(ny) + 0.5) * spacing - 0.5 * ny * spacing
    gx, gy = np.meshgrid(xs, ys)
    stem_y = -10.0
    crown = gx**2 + (gy - stem_y) ** 2 <= radius**2
    layers = _synthetic_layers(spacing, nx, ny, np.zeros((ny, nx)), np.where(crown, 0, NO_TEMPLATE),
                               np.where(crown, height, 0.0), np.zeros((ny, nx)))
    fields = march_fields(layers, drift_m=1.0)
    for theta_deg in theta_degrees:
        theta = math.radians(theta_deg)
        radar = np.array([0.0, stem_y - far * math.tan(theta), far])
        ground_y = np.arange(stem_y + radius + 0.005, stem_y + height * math.tan(theta) + radius + 2.0, 0.005)
        blocked, path, _ = march(fields, np.zeros(ground_y.size), ground_y, np.zeros(ground_y.size), radar, workers=1)
        tr = transmissivity(blocked, path, [kappa, 0, 0, 0])
        shadowed = ground_y[tr < SHADOWED]
        measured = float(shadowed.max() - stem_y) if shadowed.size else 0.0
        expected = height * math.tan(theta) + radius
        tolerance = 0.02 * math.sqrt(2.0) + 0.01
        rows.append({"what": f"cylinder far edge {theta_deg:g} deg", "measured": measured, "expected": expected,
                     "tolerance": tolerance, "pass": abs(measured - expected) <= tolerance})
    # Uniform slab (base 0, top d, kappa) on flat ground, 0.5 m cells: -ln Tr / 2 = kappa L, L the
    # slant path to the top; the march places the exit to < delta s (one crossing): kappa E.
    spacing, depth, kappa = 0.5, 10.0, 0.08
    n = 400
    layers = _synthetic_layers(spacing, n, n, np.zeros((n, n)), np.zeros((n, n)), np.full((n, n), depth), np.zeros((n, n)))
    fields = march_fields(layers, drift_m=1.0)
    for theta_deg in theta_degrees:
        theta = math.radians(theta_deg)
        radar = np.array([0.0, -far * math.tan(theta), far])
        blocked, path, crossings = march(fields, np.zeros(1), np.array([60.0]), np.zeros(1), radar, workers=1)
        measured = float(-np.log(transmissivity(blocked, path, [kappa, 0, 0, 0])[0]) / 2.0)
        slope = 1.0 / math.tan(theta)
        expected = kappa * depth / math.cos(theta)
        tolerance = kappa * max(int(crossings[0]), 1) * 0.5 * spacing * math.sqrt(1 + slope * slope)
        rows.append({"what": f"slab Beer-Lambert {theta_deg:g} deg", "measured": measured, "expected": expected,
                     "tolerance": tolerance, "pass": abs(measured - expected) <= tolerance})
    # Ridge along x (gentle face toward the radar, steep back face) on flat ground, 0.5 m cells,
    # knots on cell centers so the bilinear surface is the profile itself: the terrain shadow
    # behind the crest ends H tan(theta) from it.
    ridge_h = 20.0
    ys = (np.arange(n) + 0.5) * spacing - 0.5 * n * spacing
    crest = -0.25
    profile = np.interp(ys, [-100.0, crest - 40.0, crest, crest + 2.0, 100.0], [0.0, 0.0, ridge_h, 0.0, 0.0])
    elevation = np.repeat(profile[:, None], n, axis=1)
    layers = _synthetic_layers(spacing, n, n, elevation, np.full((n, n), NO_TEMPLATE), np.zeros((n, n)), np.zeros((n, n)))
    fields = march_fields(layers, drift_m=1.0)
    for theta_deg in theta_degrees:
        theta = math.radians(theta_deg)
        radar = np.array([0.0, -far * math.tan(theta), far])
        ground_y = np.arange(crest + 2.5, crest + ridge_h * math.tan(theta) + 10.0, spacing)
        blocked, path, _ = march(fields, np.zeros(ground_y.size), ground_y, np.zeros(ground_y.size), radar, workers=1)
        shadowed = ground_y[blocked > 0]
        measured = float(shadowed.max() - crest) if shadowed.size else 0.0
        expected = ridge_h * math.tan(theta)
        rows.append({"what": f"ridge shadow {theta_deg:g} deg", "measured": measured, "expected": expected,
                     "tolerance": spacing, "pass": abs(measured - expected) <= spacing})
    return rows


if __name__ == "__main__":
    for row in self_check():
        print(f"K2 {row['what']}: {row['measured']:.4f} against {row['expected']:.4f} "
              f"(tol {row['tolerance']:.4f}) {'pass' if row['pass'] else 'FAIL'}")
