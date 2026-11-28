# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 references of the generic-surface checks of test_surfaces.py.

Closed forms only: the materials and their Fresnel values (sea_reference), the dihedral and
trihedral apertures and fields, the two-material ratios, finite-range leak, power and roughness
tolerances (materials), the translation bound (height), mirror-image specular points, the patch
plan formula, the plane rule and the horizon search (extent). No expected value comes from the
implementation's output.
"""

import math

import numpy as np
import sea_reference as ref

C0 = ref.C0
EPS_CONDUCTOR = complex(1.0, -1.0e12)  # "PEC" through the mixin
EPS_DIELECTRIC = complex(15.0, -3.0)  # a moist soil
SIGMA_ROUGH_M = 0.004  # materials: half-rough
RATIO_FLOOR = 2e-6  # materials: f32 storage of the per-carrier ratios
LEAK_MARGIN = 1.5  # materials: the finite-range PO leak, widened
TRANSLATION_FLOOR = 1e-6  # height: f32 amplitudes
F64_POSITION_DELTA_M = 1e-12  # height: an f64 entry_pos


# ---------------------------------------------------------------------------
# Dihedral and trihedral: apertures and fields
# ---------------------------------------------------------------------------


def fresnel(eps: complex, grazing_rad: float) -> tuple[complex, complex]:
    """(Gamma_H, Gamma_V) of a half-space eps at grazing psi (exp(+j omega t))."""
    return ref.fresnel(eps, grazing_rad)


def dihedral_aperture(width_m: float, height_m: float, grazing_rad: float) -> float:
    """A = 2 w h cos psi: a plate of w x h standing on the surface (image theory)."""
    return 2.0 * width_m * height_m * math.cos(grazing_rad)


def trihedral_aperture(arm_m: float, height_m: float, grazing_rad: float) -> float:
    """A = cos psi (2 h W - W^2 tan psi / 2), W = sqrt 2 arm (sea_reference.corner_aperture)."""
    width = math.sqrt(2.0) * arm_m
    return math.cos(grazing_rad) * (2.0 * height_m * width - width**2 * math.tan(grazing_rad) / 2.0)


def field(factor: complex, aperture_m2: float, frequency_hz: float) -> complex:
    """S = f sqrt(4 pi) A / lambda."""
    return factor * math.sqrt(4.0 * math.pi) * aperture_m2 / (C0 / frequency_hz)


def rcs_dbsm(factor: complex, aperture_m2: float, frequency_hz: float) -> float:
    """sigma = 4 pi A^2 |f|^2 / lambda^2 in dBsm."""
    wavelength = C0 / frequency_hz
    return 10.0 * math.log10(4.0 * math.pi * aperture_m2**2 * abs(factor) ** 2 / wavelength**2)


# ---------------------------------------------------------------------------
# Materials: two materials
# ---------------------------------------------------------------------------


def material_ratio(
    polarization: str, grazing_rad: float, eps_a: complex, eps_b: complex
) -> complex:
    """Gamma_p(eps_a) / Gamma_p(eps_b)."""
    index = 0 if polarization == "hh" else 1
    return fresnel(eps_a, grazing_rad)[index] / fresnel(eps_b, grazing_rad)[index]


def spread_tolerance(function, psi0: float, spread: float) -> float:
    """max |f(psi) - f(psi0)| over psi0 +- spread, plus RATIO_FLOOR |f(psi0)|."""
    grid = np.linspace(psi0 - spread, psi0 + spread, 201)
    center = function(psi0)
    return float(max(abs(function(p) - center) for p in grid) + RATIO_FLOOR * abs(center))


def material_leak(radar, regions, polarization: str, eps_a: complex, eps_b: complex) -> float:
    """L = max over the exit points of |r_radar / r_specular - 1|, r = PO(eps_a) / PO(eps_b).

    regions: [(faces, points)] (sea_reference.po_sequence faces, exit points). A point without
    a path of the order is skipped.
    """
    worst = 0.0
    for faces, points in regions:
        for point in points:
            try:
                ratios = [
                    ref.po_sequence(radar, faces, point, polarization, eps_a, observe)
                    / ref.po_sequence(radar, faces, point, polarization, eps_b, observe)
                    for observe in ("radar", "specular")
                ]
            except ValueError:
                continue
            worst = max(worst, abs(ratios[0] / ratios[1] - 1.0))
    return worst


def power_tolerance(relative: float, kappa: float) -> float:
    """(1 + kappa t)^2 - 1: a per-carrier relative tolerance t on a class power."""
    return (1.0 + kappa * relative) ** 2 - 1.0


def miller_brown_ratio(grazing_rad: float, sigma_h_m: float, frequency_hz: float) -> float:
    """rho_MB(x), x = k sigma_h sin psi."""
    return float(ref.miller_brown(ref.wavenumber(frequency_hz) * sigma_h_m * math.sin(grazing_rad)))


def ament_ratio(grazing_rad: float, sigma_h_m: float, frequency_hz: float) -> float:
    """rho_A(x), the Ament factor, x = k sigma_h sin psi."""
    return float(ref.ament(ref.wavenumber(frequency_hz) * sigma_h_m * math.sin(grazing_rad)))


# ---------------------------------------------------------------------------
# Height: translation
# ---------------------------------------------------------------------------


def position_delta_m(f64_positions: bool, max_position_m: float) -> float:
    """delta: 2^-24 sqrt 3 max|entry_pos| for f32 positions, 1e-12 m for f64."""
    return F64_POSITION_DELTA_M if f64_positions else 2.0**-24 * math.sqrt(3.0) * max_position_m


def translation_bound(frequency_hz: float, delta_a: float, delta_b: float, total: float) -> float:
    """T = [2 k (delta_a + delta_b) + 1e-6] sum |S|."""
    return (2.0 * ref.wavenumber(frequency_hz) * (delta_a + delta_b) + TRANSLATION_FLOOR) * total


# ---------------------------------------------------------------------------
# Extent: tilted planes
# ---------------------------------------------------------------------------


def plane_elevation(height_m: float, gradient, x_m, y_m):
    """The test model's elevation: FP64 height + a x + b y, rounded once to f32."""
    a, b = gradient
    return np.float32(height_m + a * x_m + b * y_m)


def mirror(point, height_m: float, gradient) -> np.ndarray:
    """The mirror image of a point in the plane z = height + a x + b y."""
    a, b = gradient
    normal = np.array([a, b, -1.0])
    point = np.asarray(point, float)
    distance = (normal @ point + height_m) / (normal @ normal)
    return point - 2.0 * distance * normal


def specular_point(radar, point, height_m: float, gradient) -> np.ndarray:
    """Where the line from the radar to the point's mirror image meets the plane."""
    a, b = gradient
    normal = np.array([a, b, -1.0])
    radar = np.asarray(radar, float)
    image = mirror(point, height_m, gradient)
    t = -(normal @ radar + height_m) / (normal @ (image - radar))
    return radar + t * (image - radar)


def plan_rectangle(
    footprint, z_top_m, heights, radars, spacing_m: float, max_extent_m: float = 2000.0
):
    """The patch rectangle (x0, y0, x1, y1) of one cluster for heights (h, s, g).

    footprint (x0, y0, x1, y1), radars the looks of the interval. Independent FP64 transcription
    of the plan's formula: grazing over h, rise (top - h) + s, margin 2 spacing + s,
    lateral 2 g rise, reach rise / tan(max(psi - 2 g, psi / 4)), cut to max_extent_m on the
    radar side (the calm check is the code's concern).
    """
    h, s, g = heights
    x0, y0, x1, y1 = footprint
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    psi, toward = math.inf, (0.0, 0.0)
    for radar in radars:
        dx, dy = radar[0] - cx, radar[1] - cy
        horizontal = math.hypot(dx, dy)
        grazing = math.atan2(radar[2] - h, horizontal)
        if grazing < psi and horizontal > 0.0:
            psi, toward = grazing, (dx / horizontal, dy / horizontal)
    assert psi > 0.0, "the radar must look down on the surface"
    top = max(z_top_m, h)
    rise = (top - h) + s
    lateral = 2.0 * g * rise
    margin = 2.0 * spacing_m + s
    grow_x = lateral * abs(toward[1]) + margin
    grow_y = lateral * abs(toward[0]) + margin
    reach = rise / math.tan(max(psi - 2.0 * g, 0.25 * psi))
    xs = (x0, x1, x0 + reach * toward[0], x1 + reach * toward[0])
    ys = (y0, y1, y0 + reach * toward[1], y1 + reach * toward[1])
    rect = [min(xs) - grow_x, min(ys) - grow_y, max(xs) + grow_x, max(ys) + grow_y]
    if rect[2] - rect[0] > max_extent_m:
        if toward[0] < 0.0:
            rect[0] = rect[2] - max_extent_m
        else:
            rect[2] = rect[0] + max_extent_m
    if rect[3] - rect[1] > max_extent_m:
        if toward[1] < 0.0:
            rect[1] = rect[3] - max_extent_m
        else:
            rect[3] = rect[1] + max_extent_m
    return tuple(rect)


def snapped(rect, spacing_m: float) -> tuple:
    """The rectangle snapped outward to the lattice."""
    return (
        math.floor(rect[0] / spacing_m) * spacing_m,
        math.floor(rect[1] / spacing_m) * spacing_m,
        math.ceil(rect[2] / spacing_m) * spacing_m,
        math.ceil(rect[3] / spacing_m) * spacing_m,
    )


# ---------------------------------------------------------------------------
# Extent: the plane rule and the horizon search
# ---------------------------------------------------------------------------


def horizontal_look(footprint, radars, height_m: float) -> tuple[float, tuple]:
    """The lowest horizontal grazing over height_m and the unit direction toward the radar."""
    x0, y0, x1, y1 = footprint
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    psi, toward = math.inf, (0.0, 0.0)
    for radar in radars:
        dx, dy = radar[0] - cx, radar[1] - cy
        horizontal = math.hypot(dx, dy)
        grazing = math.atan2(radar[2] - height_m, horizontal)
        if grazing < psi and horizontal > 0.0:
            psi, toward = grazing, (dx / horizontal, dy / horizontal)
    return psi, toward


def footprint_ground(footprint, elevation, spacing_m: float) -> float:
    """The ground: the highest elevation over the snapped footprint's lattice vertices.

    The snapped footprint covers at least one cell.
    """
    x0, y0, x1, y1 = footprint
    i0, j0 = math.floor(x0 / spacing_m), math.floor(y0 / spacing_m)
    i1 = math.ceil(max(x1, x0 + 0.5 * spacing_m) / spacing_m)
    j1 = math.ceil(max(y1, y0 + 0.5 * spacing_m) / spacing_m)
    i, j = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
    return float(np.max(np.asarray(elevation(i * spacing_m, j * spacing_m), np.float64)))


def horizon_reach(
    footprint, z_low_m, ground_m, radars, elevation, spacing_m, max_extent_m=2000.0
) -> float:
    """The horizon search: the horizon reach H of the footprint toward the radar.

    From the footprint's corners and edge points (ceil(edge / spacing) + 1 per edge), samples
    d = m spacing toward the radar (horizontal, over ground_m); one blocks when z > ground and
    z >= z_low + d tan psi_h - spacing tan psi_h. H = largest blocking d + spacing (at most
    max_extent_m), 0 when none. Points are rounded to f32 relative to the footprint's center,
    as the plan samples them; elevation(x, y) returns f32.
    """
    psi_h, (ux, uy) = horizontal_look(footprint, radars, ground_m)
    x0, y0, x1, y1 = footprint
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    nx = math.ceil((x1 - x0) / spacing_m) + 1
    ny = math.ceil((y1 - y0) / spacing_m) + 1

    def along(low, high, count):
        if count == 1:
            return np.array([low])
        return low + (high - low) * (np.arange(count) / (count - 1))

    xs = along(x0 - cx, x1 - cx, nx)
    ys = along(y0 - cy, y1 - cy, ny)
    starts = (
        [(x, y0 - cy) for x in xs]
        + [(x, y1 - cy) for x in xs]
        + [(x0 - cx, y) for y in ys]
        + [(x1 - cx, y) for y in ys]
    )
    steps = np.arange(1, math.floor(max_extent_m / spacing_m) + 1)
    d = steps.astype(np.float64) * spacing_m
    tan_h = math.tan(psi_h)
    largest = 0
    for sx, sy in starts:
        px = cx + np.float32(sx + d * ux).astype(np.float64)
        py = cy + np.float32(sy + d * uy).astype(np.float64)
        z = np.asarray(elevation(px, py), np.float32).astype(np.float64)
        with np.errstate(invalid="ignore"):
            block = (z > ground_m) & (z >= z_low_m + d * tan_h - spacing_m * tan_h)
        if block.any():
            largest = max(largest, int(steps[block].max()))
    return 0.0 if largest == 0 else min(largest * spacing_m + spacing_m, max_extent_m)


def plane_rule_rectangle(
    footprint,
    z_low_m,
    z_top_m,
    plane,
    residual_m,
    residual_slope,
    ground_m,
    radars,
    spacing_m,
    max_extent_m=2000.0,
) -> tuple:
    """The plane rule: the specular rectangle of one cluster against the fitted plane.

    plane = (z_mean, a, b, x_c, y_c); an independent FP64 transcription (mirror geometry: the
    specular point of a corner d above the plane is q - d n + d cot(psi_p) t). The horizon
    reach is united in separately, as occluder geometry (horizon_sweep).
    """
    zbar, a, b, xc, yc = plane
    x0, y0, x1, y1 = footprint
    norm = math.sqrt(1.0 + a * a + b * b)
    n = np.array([-a, -b, 1.0]) / norm

    def p(x, y):
        return zbar + a * (x - xc) + b * (y - yc)

    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    center = np.array([cx, cy, p(cx, cy)])
    sine, t = math.inf, None
    for radar in radars:
        w = np.asarray(radar, float) - center
        w = w / np.linalg.norm(w)
        s = float(n @ w)
        if s < sine:
            sine, t = s, w - s * n
    psi_p = math.asin(min(sine, 1.0))
    assert psi_p > 0.0, "the radar must look down on the fitted plane"
    t = t / math.cos(psi_p)
    txy = t[:2]
    u = txy / np.linalg.norm(txy)
    psi_h, uh = horizontal_look(footprint, radars, ground_m)
    d_top = max(0.0, max((z_top_m - p(x, y)) / norm for x in (x0, x1) for y in (y0, y1)))
    rise = d_top + residual_m
    margin = 2.0 * spacing_m + residual_m
    reach = rise / math.tan(max(psi_p - 2.0 * residual_slope, 0.25 * psi_p))
    bury = max(0.0, ground_m - z_low_m) / math.tan(max(psi_h - 2.0 * residual_slope, 0.25 * psi_h))
    xs, ys = [x0, x1], [y0, y1]
    for vx, vy in ((reach * txy[0], reach * txy[1]), (bury * uh[0], bury * uh[1])):
        xs += [x0 + vx, x1 + vx]
        ys += [y0 + vy, y1 + vy]
    foot = rise * math.hypot(a, b) / norm
    lateral = 2.0 * residual_slope * rise
    grow_x = lateral * abs(u[1]) + foot + margin
    grow_y = lateral * abs(u[0]) + foot + margin
    rect = [min(xs) - grow_x, min(ys) - grow_y, max(xs) + grow_x, max(ys) + grow_y]
    if rect[2] - rect[0] > max_extent_m:
        if u[0] < 0.0:
            rect[0] = rect[2] - max_extent_m
        else:
            rect[2] = rect[0] + max_extent_m
    if rect[3] - rect[1] > max_extent_m:
        if u[1] < 0.0:
            rect[1] = rect[3] - max_extent_m
        else:
            rect[3] = rect[1] + max_extent_m
    return tuple(rect)


def horizon_sweep(footprint, horizon_m, radars, ground_m, margin_m):
    """The horizon reach as occluder geometry; None for H = 0.

    The footprint is swept by H along the horizontal direction toward the radar (over
    ground_m) and grown by margin_m.
    """
    if not horizon_m > 0.0:
        return None
    _psi, (ux, uy) = horizontal_look(footprint, radars, ground_m)
    x0, y0, x1, y1 = footprint
    xs = (x0, x1, x0 + horizon_m * ux, x1 + horizon_m * ux)
    ys = (y0, y1, y0 + horizon_m * uy, y1 + horizon_m * uy)
    return (min(xs) - margin_m, min(ys) - margin_m, max(xs) + margin_m, max(ys) + margin_m)


def united(first, second) -> tuple:
    """The bounding rectangle of two rectangles (second may be None)."""
    if second is None:
        return tuple(first)
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )
