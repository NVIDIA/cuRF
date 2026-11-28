# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the terrain geometry studies (Studies 3, 4 and 5).

Holds the review geometry, the radar-to-scene geometry of the airborne and spaceborne
cases, the land-cover assumptions of the review cases, and the CSV/JSON/markdown writers.
Everything is numpy/scipy FP64 on the host; nothing here touches the GPU.

Review geometry:
  - primary: airborne X-band spotlight, 9.6 GHz, range bandwidth 500 MHz (0.3 m) and
    150 MHz (1 m), altitude 6 km, speed 120 m/s, straight and level, incidence 25 and 45 deg,
    scene up to 2 km x 2 km;
  - secondary: spaceborne, altitude 514 km, 7.6 km/s, the same bandwidths;
  - C band at 5.4 GHz for the C-band cases.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

SPEED_OF_LIGHT_MPS = 299_792_458.0   # exact (SI)
EARTH_RADIUS_M = 6_371_000.0         # mean spherical Earth for the spaceborne check

BAND_FREQUENCY_HZ = {"X": 9.6e9, "C": 5.4e9}       # the study's review geometry
RANGE_BANDWIDTHS_HZ = (500.0e6, 150.0e6)           # nominal 0.3 m and 1 m
INCIDENCES_DEG = (25.0, 45.0)
SCENE_SIDE_M = 2000.0
LAYER_SPACINGS_M = (0.25, 0.5, 1.0)                # layer spacing input range

AIRBORNE_ALTITUDE_M = 6000.0
AIRBORNE_SPEED_MPS = 120.0
SPACEBORNE_ALTITUDE_M = 514_000.0
SPACEBORNE_SPEED_MPS = 7600.0

# PRF assumptions, used only to convert tau into pulses per knot. Airborne: 3 kHz, the value of
# the repository's spotlight-sar configs (config/sar-td.yaml prf_hz: 3000); it exceeds the
# 2.3 kHz Doppler bandwidth of a 2 km scene at 25 deg. Spaceborne: 5 kHz, inside the
# 3-6.5 kHz of X-band spotlight satellites.
PRF_HZ = {"airborne": 3000.0, "spaceborne": 5000.0}


def wavelength_m(band: str) -> float:
    return SPEED_OF_LIGHT_MPS / BAND_FREQUENCY_HZ[band]


def range_resolution_m(bandwidth_hz: float) -> float:
    """c / (2 B_r): the inverse range spatial bandwidth of rule 5a."""
    return SPEED_OF_LIGHT_MPS / (2.0 * bandwidth_hz)


def aperture_angle_rad(band: str, azimuth_resolution_m: float) -> float:
    """Delta phi_a with lambda / (2 Delta phi_a) = the azimuth resolution (square pixels)."""
    return wavelength_m(band) / (2.0 * azimuth_resolution_m)


def patch_spacing_limit_m(band: str, bandwidth_hz: float, azimuth_resolution_m: float) -> float:
    """Rule 5a: Delta_max = min(c / (2 B_r), lambda / (2 Delta phi_a))."""
    dphi = aperture_angle_rad(band, azimuth_resolution_m)
    return min(range_resolution_m(bandwidth_hz), wavelength_m(band) / (2.0 * dphi))


def patch_spacing_m(layer_spacing_m: float, spacing_limit_m: float) -> float:
    """Rule 5a: Delta = L / ceil(L / Delta_max), an integer subdivision of the layer spacing."""
    return layer_spacing_m / math.ceil(layer_spacing_m / spacing_limit_m - 1e-12)


# --- radar geometry ----------------------------------------------------------------------

@dataclass(frozen=True)
class ApertureGeometry:
    """Radar-to-scene-center geometry over one spotlight aperture, in the scene's local ENU
    frame (up = the scene's normal; scene center at the origin, z = 0 the scene datum)."""

    platform: str
    band: str
    incidence_deg: float
    aperture_angle_rad: float
    slant_range_center_m: float
    aperture_time_s: float
    height_min_m: float          # lowest radar height above the scene datum over the aperture
    rho_max_m: float             # largest horizontal distance radar - scene center
    speed_horizontal_max_mps: float
    speed_vertical_max_mps: float


def airborne_geometry(band: str, incidence_deg: float, azimuth_resolution_m: float):
    """Straight, level flight at AIRBORNE_ALTITUDE_M: v_z = 0. The aperture is symmetric about
    broadside with the squint angles that subtend Delta phi_a at the scene center."""
    theta = math.radians(incidence_deg)
    height = AIRBORNE_ALTITUDE_M
    ground_range = height * math.tan(theta)
    slant = math.hypot(height, ground_range)
    dphi = aperture_angle_rad(band, azimuth_resolution_m)
    half_length = slant * math.tan(0.5 * dphi)
    return ApertureGeometry(
        platform="airborne", band=band, incidence_deg=incidence_deg, aperture_angle_rad=dphi,
        slant_range_center_m=slant, aperture_time_s=2.0 * half_length / AIRBORNE_SPEED_MPS,
        height_min_m=height, rho_max_m=math.hypot(ground_range, half_length),
        speed_horizontal_max_mps=AIRBORNE_SPEED_MPS, speed_vertical_max_mps=0.0)


def spaceborne_geometry(band: str, incidence_deg: float, azimuth_resolution_m: float):
    """Circular orbit at SPACEBORNE_ALTITUDE_M about a spherical, non-rotating Earth, speed
    SPACEBORNE_SPEED_MPS (as given; ignoring Earth rotation keeps the larger speed).

    Geocentric frame: scene at R_e e_z; orbit p(phi) = r [cos phi u + sin phi e_y] with
    u = (sin a, 0, cos a), a the central angle at closest approach from the incidence
    (sin(look) = R_e sin(theta) / r, a = theta - look). The scene's ENU is the geocentric frame
    shifted to the scene (up = e_z), so H_r = p_z - R_e, rho = |p_xy|, v_z and v_h follow from
    dp/dt. The aperture half angle phi_1 is solved so the two end lines of sight subtend
    Delta phi_a at the scene."""
    theta = math.radians(incidence_deg)
    r = EARTH_RADIUS_M + SPACEBORNE_ALTITUDE_M
    look = math.asin(EARTH_RADIUS_M * math.sin(theta) / r)
    central = theta - look
    u = np.array([math.sin(central), 0.0, math.cos(central)])
    ey = np.array([0.0, 1.0, 0.0])
    scene = np.array([0.0, 0.0, EARTH_RADIUS_M])
    omega = SPACEBORNE_SPEED_MPS / r

    def position(phi):
        return r * (math.cos(phi) * u + math.sin(phi) * ey)

    def subtended(phi1):
        a = position(-phi1) - scene
        b = position(phi1) - scene
        cosine = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        return math.acos(min(1.0, cosine))

    dphi = aperture_angle_rad(band, azimuth_resolution_m)
    phi1 = brentq(lambda p: subtended(p) - dphi, 1e-9, 0.2, xtol=1e-15)
    phis = np.linspace(-phi1, phi1, 2001)
    pos = r * (np.cos(phis)[:, None] * u[None, :] + np.sin(phis)[:, None] * ey[None, :])
    vel = r * omega * (-np.sin(phis)[:, None] * u[None, :] + np.cos(phis)[:, None] * ey[None, :])
    heights = pos[:, 2] - EARTH_RADIUS_M
    rho = np.hypot(pos[:, 0], pos[:, 1])
    return ApertureGeometry(
        platform="spaceborne", band=band, incidence_deg=incidence_deg, aperture_angle_rad=dphi,
        slant_range_center_m=float(np.linalg.norm(position(0.0) - scene)),
        aperture_time_s=2.0 * phi1 / omega,
        height_min_m=float(heights.min()), rho_max_m=float(rho.max()),
        speed_horizontal_max_mps=float(np.hypot(vel[:, 0], vel[:, 1]).max()),
        speed_vertical_max_mps=float(np.abs(vel[:, 2]).max()))


def aperture_geometry(platform: str, band: str, incidence_deg: float,
                      azimuth_resolution_m: float) -> ApertureGeometry:
    if platform == "airborne":
        return airborne_geometry(band, incidence_deg, azimuth_resolution_m)
    if platform == "spaceborne":
        return spaceborne_geometry(band, incidence_deg, azimuth_resolution_m)
    raise ValueError(f"unknown platform {platform}")


# --- review scenes: land-cover and template assumptions ------------------------------------
# These are the study's stated assumptions; each value is a design
# choice reported in summary.md, sized to typical temperate agricultural landscapes.

@dataclass(frozen=True)
class Template:
    name: str
    height_m: float            # nominal tree height
    max_height_m: float        # upper end of the instance height variation
    crown_diameter_m: float
    crown_depth_m: float       # height minus crown base at the nominal height
    stand_density_per_ha: float
    has_trunk: bool


TEMPLATES = {
    # Temperate broadleaf high forest: 300-500 stems/ha of mature trees; 400 assumed.
    "broadleaf": Template("broadleaf", 20.0, 30.0, 6.0, 12.0, 400.0, True),
    # Temperate conifer plantation: 500-1000 stems/ha at rotation age; 700 assumed.
    "conifer": Template("conifer", 25.0, 35.0, 4.5, 15.0, 700.0, True),
    # Shrub clumps: half-ellipsoids on the ground, no trunk carrier (Study 2a).
    "shrub": Template("shrub", 2.0, 4.0, 2.5, 2.0, 0.0, False),
    # Hedgerow segment: 2.5 m wide, 2.5 m high extruded half-ellipse (Defra condition range).
    "hedgerow": Template("hedgerow", 2.5, 4.0, 2.5, 2.5, 0.0, False),
}

STAND_CROWN_COVER = 0.85       # crown cover inside a stand (Poisson-disk spacing; design)
HEDGEROW_WIDTH_M = 2.5
HEDGEROW_TREE_SPACING_M = 25.0  # one broadleaf tree per 25 m of hedgerow
CANOPY_LAYERS_DEFAULT = 2


@dataclass(frozen=True)
class SceneCover:
    """Land cover of one review style (fractions of the scene area)."""

    style: str
    broadleaf_fraction: float
    conifer_fraction: float
    shrub_fraction: float
    hedgerow_m_per_ha: float
    isolated_trees_per_ha: float
    building: bool
    car: bool


SCENE_COVERS = {
    "flat": SceneCover("flat", 0.03, 0.00, 0.01, 50.0, 1.0, True, True),       # flat farmland
    "rolling": SceneCover("rolling", 0.15, 0.10, 0.05, 40.0, 2.0, True, True),  # rolling mixed
    "hilly": SceneCover("hilly", 0.30, 0.40, 0.05, 10.0, 2.0, True, True),     # hilly forest
}
STYLE_CASE_NAME = {"flat": "flat farmland", "rolling": "rolling mixed", "hilly": "hilly forest"}

# Objects of the "building and car" case (design assumptions).
BUILDING = {"length_m": 20.0, "width_m": 10.0, "height_m": 8.0}
CAR = {"length_m": 4.5, "width_m": 1.8, "height_m": 1.5}
MAX_OBJECT_HEIGHT_M = 15.0   # bound used for tau: a two-story farm building or a barn


# --- writers -------------------------------------------------------------------------------

def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(_plain(payload), indent=2, sort_keys=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _plain(v) for k, v in row.items()})


def fmt(value, digits: int = 4) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if v == 0.0:
            return "0"
        if not math.isfinite(v):
            return str(v)
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            return f"{v:.{max(digits - 1, 1)}e}"
        return f"{v:.{digits}g}"
    return str(value)


def markdown_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)
