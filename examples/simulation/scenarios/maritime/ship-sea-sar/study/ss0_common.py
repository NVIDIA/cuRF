# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the ship-sea study scripts: paths, constants, the radar and SAR geometry of
the review cases, and the check and output helpers.

The sea spectrum is the numpy port of the C++ ocean_surface plugin
(examples/simulation/scenarios/maritime/sea-clutter-sar/study/sea_spectrum.py), imported from there so that one
port serves both studies. Everything is FP64 numpy on the host unless a script says
otherwise.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[5]
REFERENCE_DIR = STUDY_DIR / "reference"
OUTPUT_ROOT = STUDY_DIR.parent / "data" / "output"
SEA_CLUTTER_STUDY_DIR = REPOSITORY_ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "sea-clutter-sar" / "study"
# The ship mesh of every case: the feeder (examples/simulation/assets/feeder).
ASSET_DIR = REPOSITORY_ROOT / "examples" / "simulation" / "assets"
FEEDER_OBJ = ASSET_DIR / "feeder" / "feeder.obj"

sys.path.insert(0, str(SEA_CLUTTER_STUDY_DIR))
import sea_spectrum  # noqa: E402  (the numpy port of the C++ spectrum)
from study_common import Checks, fmt, markdown_table, to_json, write_outputs  # noqa: E402,F401

SPEED_OF_LIGHT_MPS = 299_792_458.0
GRAVITY_MPS2 = sea_spectrum.GRAVITY_MPS2  # 9.80665, src/simulation/ocean_surface/spectrum/constants.hpp
WATER_DENSITY_KG_M3 = 1025.0

# Study frequencies and the review's operating frequencies (sea-clutter-sar common.yaml).
STUDY_BANDS_HZ = {"X": 9.6e9, "C": 5.4e9}
OPERATING_BANDS_HZ = {"X": 9.65e9, "C": 5.405e9}

# Review geometry assumed by the study: the sea-clutter-sar platform.
ALTITUDE_M = 4000.0
PLATFORM_SPEED_MPS = 150.0
HAMMING_BROADENING = 1.30
GROUND_RESOLUTION_M = 1.0
SS5_GRAZING_DEG = (30.0, 10.0)
SHIP_SPEED_MPS = 7.0     # the feeder under way: Froude number 0.24 (ships.py)
ALONGSIDE_GAP_M = 10.0    # between the waterline sides of the two feeders of the alongside case


def wavenumber_rad_m(frequency_hz: float) -> float:
    """k_r = 2 pi f / c0."""
    return 2.0 * math.pi * frequency_hz / SPEED_OF_LIGHT_MPS


def integration_angle_rad(frequency_hz: float = OPERATING_BANDS_HZ["X"]) -> float:
    """1.30 lambda / (2 rho): the azimuth integration angle of a 1 m Hamming-weighted image."""
    wavelength = SPEED_OF_LIGHT_MPS / frequency_hz
    return HAMMING_BROADENING * wavelength / (2.0 * GROUND_RESOLUTION_M)


def slant_range_m(grazing_deg: float) -> float:
    """Flat-earth slant range from the platform altitude at a grazing angle."""
    return ALTITUDE_M / math.sin(math.radians(grazing_deg))


def ground_range_m(grazing_deg: float) -> float:
    return ALTITUDE_M / math.tan(math.radians(grazing_deg))


def aperture_time_s(grazing_deg: float, frequency_hz: float = OPERATING_BANDS_HZ["X"]) -> float:
    """R * integration angle / V."""
    return slant_range_m(grazing_deg) * integration_angle_rad(frequency_hz) / PLATFORM_SPEED_MPS


def radar_positions_m(grazing_deg: float, count: int, center_xy_m=(0.0, 0.0),
                      frequency_hz: float = OPERATING_BANDS_HZ["X"]) -> np.ndarray:
    """count transmissions evenly spread in look angle over the integration angle, from a
    straight track at the platform altitude parallel to +x, broadside on the +y side of the
    scene point center_xy_m (the radar looks toward -y). Shape (count, 3)."""
    half = 0.5 * integration_angle_rad(frequency_hz)
    angles = np.linspace(-half, half, count)
    slant = slant_range_m(grazing_deg)
    ground = ground_range_m(grazing_deg)
    x = center_xy_m[0] + slant * np.tan(angles)
    return np.stack([x, np.full(count, center_xy_m[1] + ground), np.full(count, ALTITUDE_M)], axis=1)


def sea_preset(sea_state: int, direction_deg: float, **overrides):
    """The plugin's sea for a preset (sea_inputs.cpp), traveling toward direction_deg."""
    return sea_spectrum.sea_parameters(sea_state, direction_deg=direction_deg, **overrides)


def swell(direction_deg: float):
    """The sea-clutter study's swell: sea state 3 with T_p 14 s, gamma 7, s_max 75."""
    return sea_spectrum.sea_parameters(3, direction_deg=direction_deg, tp_s=14.0, gamma=7.0,
                                       spreading_s_max=75.0)


def run_directory(name: str) -> Path:
    """examples/simulation/scenarios/maritime/ship-sea-sar/data/output/<name>/, created if needed."""
    directory = OUTPUT_ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory
