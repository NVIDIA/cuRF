# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 references of the canonical ground-bounce checks of test_terrain.py.

Closed forms only:
- the terrain's radar materials: Dobson et al. (1985) for loam at 20 C with Stogryn's free
  water (an independent transcription of the terrain's soil model, checked against the printed
  DOBSON_TABLE), and the ITU-R P.2040 dry asphalt of road cells;
- the printed tables (Fresnel, Miller-Brown, apertures, fields and RCS) the setup check
  reproduces;
- the raised plate's class: image theory puts its double bounce at the foot line;
- a crafted terrain layer set in the terrain layer format
  (tests/terrain/mechanism_support.hpp write_scene): uniform elevation, one land class,
  moisture and rms everywhere, no canopy and an empty instance table, imported by
  curf.terrain.surface (layers_import).

No expected value comes from the implementation's output.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sea_reference as ref

C0 = ref.C0
EPS0_F_PER_M = 8.8541878128e-12  # CODATA 2018

# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

SAND, CLAY = 0.40, 0.20  # loam
BULK_DENSITY, SPECIFIC_DENSITY = 1.4, 2.66  # g/cm^3
SOIL_TEMPERATURE_C = 20.0
DOBSON_ALPHA = 0.65
WATER_EPS_INF = 4.9
ASPHALT_EPS, ASPHALT_SIGMA_S_PER_M = 5.0, 0.0534


def dobson(moisture: float, frequency_hz: float) -> complex:
    """eps' - j eps'' of loam at volumetric moisture m_v.

    Dobson et al. 1985; Ulaby and Long 2014 eq. 4.68:
    eps'^a = 1 + (rho_b / rho_s)(eps_s^a - 1) + m_v^b1 eps'_fw^a - m_v,
    eps'' = m_v^(b2 / a) eps''_fw, with Debye free water at 20 C (Stogryn's eps_w0 and 2 pi tau)
    and the effective conductivity term in eps''_fw.
    """
    t = SOIL_TEMPERATURE_C
    eps_w0 = 88.045 - 0.4147 * t + 6.295e-4 * t**2 + 1.075e-5 * t**3
    two_pi_tau = 1.1109e-10 - 3.824e-12 * t + 6.938e-14 * t**2 - 5.096e-16 * t**3
    beta_1 = 1.2748 - 0.519 * SAND - 0.152 * CLAY
    beta_2 = 1.33797 - 0.603 * SAND - 0.166 * CLAY
    sigma_eff = -1.645 + 1.939 * BULK_DENSITY - 2.25622 * SAND + 1.594 * CLAY
    eps_solid = (1.01 + 0.44 * SPECIFIC_DENSITY) ** 2 - 0.062
    x = frequency_hz * two_pi_tau
    water_real = WATER_EPS_INF + (eps_w0 - WATER_EPS_INF) / (1.0 + x * x)
    water_imag = x * (eps_w0 - WATER_EPS_INF) / (1.0 + x * x) + sigma_eff / (
        2.0 * math.pi * EPS0_F_PER_M * frequency_hz
    ) * (SPECIFIC_DENSITY - BULK_DENSITY) / (SPECIFIC_DENSITY * moisture)
    real_a = (
        1.0
        + BULK_DENSITY / SPECIFIC_DENSITY * (eps_solid**DOBSON_ALPHA - 1.0)
        + moisture**beta_1 * water_real**DOBSON_ALPHA
        - moisture
    )
    imaginary = moisture ** (beta_2 / DOBSON_ALPHA) * water_imag
    return complex(real_a ** (1.0 / DOBSON_ALPHA), -imaginary)


def asphalt(frequency_hz: float) -> complex:
    """5.0 - j 0.0534 / (2 pi f eps_0) (ITU-R P.2040 a = 5.0, c = 0.0534 S/m)."""
    loss = ASPHALT_SIGMA_S_PER_M / (2.0 * math.pi * EPS0_F_PER_M * frequency_hz)
    return complex(ASPHALT_EPS, -loss)


# (m_v, f GHz) -> eps, ten printed digits.
DOBSON_TABLE = {
    (0.09, 9.65): 5.49297386 - 0.7174332109j,
    (0.09, 5.405): 5.883768229 - 0.5844679685j,
    (0.09, 10.0): 5.457788447 - 0.7255602312j,
    (0.15, 9.65): 7.820958992 - 1.569464221j,
    (0.15, 5.405): 8.575151224 - 1.195608514j,
    (0.15, 10.0): 7.753364261 - 1.591203206j,
    (0.20, 9.65): 10.00525755 - 2.461623626j,
    (0.20, 5.405): 11.11567589 - 1.822712963j,
    (0.20, 10.0): 9.905993862 - 2.498227463j,
    (0.25, 9.65): 12.39583002 - 3.502065854j,
    (0.25, 5.405): 13.90693786 - 2.546749165j,
    (0.25, 10.0): 12.26100822 - 3.556353441j,
    (0.31, 9.65): 15.52090381 - 4.930670201j,
    (0.31, 5.405): 17.56745631 - 3.533968413j,
    (0.31, 10.0): 15.33862855 - 5.00956992j,
}
ASPHALT_TABLE = {9.65: 5.0 - 0.09946844885j, 5.405: 5.0 - 0.1775893675j, 10.0: 5.0 - 0.09598705314j}


def printed_digits_error(value: complex, printed: complex, digits: int = 10) -> bool:
    """True when each part of value rounds to the printed part at `digits` significant digits.

    The tolerance is half a unit in the last printed place, plus FP64 noise.
    """
    for got, want in ((value.real, printed.real), (value.imag, printed.imag)):
        if want == 0.0:
            if got != 0.0:
                return False
            continue
        place = 10.0 ** (math.floor(math.log10(abs(want))) - digits + 1)
        if abs(got - want) > 0.5 * place * (1.0 + 1e-6):
            return False
    return True


# ---------------------------------------------------------------------------
# Grounds at 10 GHz
# ---------------------------------------------------------------------------

LAND_BARE_SOIL, LAND_ROAD = 0, 7  # physics/terrain_ids.hpp LandClass
NO_TEMPLATE = 255
NOMINAL_CORRELATION_M = 0.055  # mechanism_support.hpp kNominalCorrelation
ROAD_MOISTURE = 0.16241  # the road state's m_v, not used by the asphalt


def f32(value: float) -> float:
    """value rounded to f32 and widened exactly (the layer storage)."""
    return float(np.float32(value))


GROUNDS = {
    # name: (land class, moisture, rms height) as written to the layers
    "asph": (LAND_ROAD, ROAD_MOISTURE, 0.0),
    "soil": (LAND_BARE_SOIL, 0.20, 0.0025),
    "soil13": (LAND_BARE_SOIL, 0.20, 0.0132),
}


def ground_permittivity(ground: str, frequency_hz: float) -> complex:
    """Return the complex permittivity of the ground class at the frequency."""
    land, moisture, _ = GROUNDS[ground]
    return asphalt(frequency_hz) if land == LAND_ROAD else dobson(f32(moisture), frequency_hz)


def ground_rms_m(ground: str) -> float:
    """Return the ground's rms height in meters, rounded to f32."""
    return f32(GROUNDS[ground][2])


def roughness_factor(ground: str, grazing_rad: float, frequency_hz: float) -> float:
    """rho_MB(k sigma_h sin psi); exactly 1 for a smooth ground (sequence_math.hpp face_scale)."""
    sigma = ground_rms_m(ground)
    if sigma == 0.0:
        return 1.0
    return float(ref.miller_brown(ref.wavenumber(frequency_hz) * sigma * math.sin(grazing_rad)))


# ---------------------------------------------------------------------------
# Printed tables (FP64)
# ---------------------------------------------------------------------------

# psi -> ground -> (Gamma_H, Gamma_V, rho_MB 2.5 mm, rho_MB 13.2 mm); six printed decimals.
FRESNEL_TABLE = {
    30: {
        "asph": (-0.609664 + 0.003547j, 0.096148 - 0.003916j, 1.0, 1.0),
        "soil": (-0.722262 + 0.031975j, 0.248335 - 0.053487j, 0.875848, 0.212080),
    },
    45: {
        "asph": (-0.500053 + 0.003999j, 0.250037 - 0.003999j, 1.0, 1.0),
        "soil": (-0.632041 + 0.039096j, 0.397947 - 0.049420j, 0.774312, 0.146762),
    },
}
PEC_GAMMA_TABLE = (-0.999999, 0.999997)  # Gamma_H, Gamma_V of the conductor (30 and 45 deg)
APERTURE_TABLE = {
    ("wall", 30): 0.623538,
    ("wall", 45): 0.509117,
    ("corner", 30): 1.142724,
    ("corner", 45): 0.825442,
}

# (body, ground, psi) -> ((S_HH, sigma_HH dBsm), (S_VV, sigma_VV dBsm)); S to five decimals.
FIELD_TABLE = {
    ("wall", "pec", 45): ((-60.20067, 35.592), (60.20061, 35.592)),
    ("wall", "asph", 30): ((-44.95085 + 0.26153j, 33.055), (7.08901 - 0.28870j, 17.019)),
    ("wall", "asph", 45): ((-30.10357 + 0.24072j, 29.573), (15.05243 - 0.24075j, 23.553)),
    ("wall", "soil", 30): ((-46.64131 + 2.06482j, 33.384), (16.03667 - 3.45400j, 24.299)),
    ("wall", "soil", 45): ((-29.46203 + 1.82240j, 29.402), (18.54996 - 2.30367j, 25.433)),
    ("wall", "soil13", 30): ((-11.29382 + 0.49998j, 21.065), (3.88315 - 0.83636j, 11.981)),
    ("wall", "soil13", 45): ((-5.58421 + 0.34542j, 14.956), (3.51594 - 0.43664j, 10.987)),
    ("corner", "pec", 45): ((-97.60456, 39.789), (-97.60447, 39.789)),
    ("corner", "asph", 30): ((-82.37897 + 0.47929j, 38.316), (-12.99164 + 0.52909j, 22.280)),
    ("corner", "asph", 45): ((-48.80753 + 0.39029j, 33.770), (-24.40481 + 0.39033j, 27.751)),
    ("corner", "soil", 30): ((-85.47697 + 3.78408j, 38.645), (-29.38953 + 6.32995j, 29.561)),
    ("corner", "soil", 45): ((-47.76738 + 2.95470j, 33.599), (-30.07542 + 3.73498j, 29.631)),
}

# Terrain-to-PEC ratios: (psi, ground) -> (r0 HH, r0 VV, |r0|^2 HH, |r0|^2 VV, spread/|r0| HH,
# VV at 1.1e-4 rad).
RATIO_TABLE = {
    (30, "asph"): (0.609664 - 0.003547j, 0.096148 - 0.003915j, 0.371703, 0.009260, 9.4e-5, 9.3e-4),
    (30, "soil"): (0.632592 - 0.028005j, 0.217505 - 0.046846j, 0.400957, 0.049503, 1.1e-4, 3.0e-4),
    (30, "soil13"): (
        0.153177 - 0.006781j,
        0.052667 - 0.011343j,
        0.023509,
        0.002902,
        2.7e-4,
        1.5e-4,
    ),
    (45, "asph"): (0.500054 - 0.003998j, 0.250038 - 0.003999j, 0.250070, 0.062535, 7.5e-5, 1.9e-4),
    (45, "soil"): (0.489397 - 0.030272j, 0.308136 - 0.038266j, 0.240426, 0.096412, 1.0e-4, 6.1e-5),
    (45, "soil13"): (
        0.092760 - 0.005738j,
        0.058404 - 0.007253j,
        0.008637,
        0.003464,
        1.7e-4,
        2.0e-5,
    ),
}
PRINTED_SPREAD_RAD = 1.1e-4


def rcs_dbsm(field: complex) -> float:
    """sigma in dBsm of a scattering amplitude S = f sqrt(4 pi) A / lambda (m).

    sigma = 4 pi A^2 |f|^2 / lambda^2 = |S|^2.
    """
    return 10.0 * math.log10(abs(field) ** 2)


# ---------------------------------------------------------------------------
# The raised plate (image theory)
# ---------------------------------------------------------------------------

PLATE = {"x_m": (-0.3, 0.3), "y_m": (0.0, 0.3), "z_m": (0.3, 0.9)}


def plate_solid() -> np.ndarray:
    """A closed box x +-0.3, y [0, 0.3], z [0.3, 0.9]: 0.3 m off the ground, 0.6 m tall."""
    return ref.grid_solid(tuple(PLATE.values()), {(0, 0, 0)})


def plate_ground_strip(grazing_rad: float) -> tuple[float, float]:
    """y of the ground points of the plate's double bounce: [-z1 / tan psi, -z0 / tan psi]."""
    z0, z1 = PLATE["z_m"]
    return -z1 / math.tan(grazing_rad), -z0 / math.tan(grazing_rad)


def foot_line_half_length(radar) -> float:
    """L / 2 of the plate-ground class: the distance from the radar to the foot line.

    The foot line (y = 0, z = 0) is where image theory folds the plate with its mirror image.
    """
    return ref.line_distance(radar, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


def plate_offset_m(radar) -> float:
    """How much nearer the radar the plate's mid-height range lies than the foot line."""
    z_mid = 0.5 * sum(PLATE["z_m"])
    mid = ref.line_distance(radar, (0.0, 0.0, z_mid), (1.0, 0.0, 0.0))
    return foot_line_half_length(radar) - mid


# ---------------------------------------------------------------------------
# Crafted terrain layers (the terrain layer format, mechanism_support.hpp write_scene)
# ---------------------------------------------------------------------------

LAYER_GRID = {"origin_m": (-64.25, -64.25), "spacing_m": 0.5, "nx": 256, "ny": 256}
GEOREFERENCE = {
    "latitude_deg": 47.25,
    "longitude_deg": -122.5,
    "height_m": 12.5,
    "crs": "EPSG:4326",
}
LAYERS = (  # name, dtype, units (layers/layer_catalog.hpp, LayerId order)
    ("elevation", "f32", "m"),
    ("land_cover", "u8", "class"),
    ("canopy_top", "f32", "m"),
    ("canopy_base", "f32", "m"),
    ("canopy_density", "f32", "1"),
    ("canopy_template", "u8", "template"),
    ("soil_moisture", "f32", "m3/m3"),
    ("soil_rms_height", "f32", "m"),
    ("soil_correlation_length", "f32", "m"),
    ("row_direction", "f32", "rad"),
    ("canopy_gain", "f32", "1"),
)
INSTANCE_COLUMNS = (
    ("x_m", "f64"),
    ("y_m", "f64"),
    ("ground_elevation_m", "f32"),
    ("height_m", "f32"),
    ("crown_semi_major_m", "f32"),
    ("crown_semi_minor_m", "f32"),
    ("crown_rotation_rad", "f32"),
    ("crown_base_m", "f32"),
    ("lean_azimuth_rad", "f32"),
    ("lean_angle_rad", "f32"),
    ("trunk_diameter_m", "f32"),
    ("template_id", "u8"),
    ("process_id", "u8"),
    ("instance_id", "u64"),
)


def write_layers(directory: Path, ground: str, elevation_m: float) -> Path:
    """Write a uniform ground's layers to directory.

    Every cell has the ground's class, moisture and rms, elevation h0, no canopy (template 255,
    heights and density 0), row_direction NaN, canopy_gain 1, the nominal correlation length,
    and an empty instance table.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    land, moisture, rms = GROUNDS[ground]
    shape = (LAYER_GRID["ny"], LAYER_GRID["nx"])
    values = {
        "elevation": np.full(shape, elevation_m, np.float32),
        "land_cover": np.full(shape, land, np.uint8),
        "canopy_top": np.zeros(shape, np.float32),
        "canopy_base": np.zeros(shape, np.float32),
        "canopy_density": np.zeros(shape, np.float32),
        "canopy_template": np.full(shape, NO_TEMPLATE, np.uint8),
        "soil_moisture": np.full(shape, moisture, np.float32),
        "soil_rms_height": np.full(shape, rms, np.float32),
        "soil_correlation_length": np.full(shape, NOMINAL_CORRELATION_M, np.float32),
        "row_direction": np.full(shape, np.nan, np.float32),
        "canopy_gain": np.ones(shape, np.float32),
    }
    entries = []
    for name, dtype, units in LAYERS:
        array = values[name]
        assert array.dtype == (np.uint8 if dtype == "u8" else np.float32), name
        array.astype(array.dtype.newbyteorder("<")).tofile(directory / f"{name}.bin")
        entries.append({"name": name, "dtype": dtype, "units": units, "file": f"{name}.bin"})
    (directory / "instances.bin").write_bytes(b"")
    manifest = {
        "format": "curf.terrain.layers",
        "version": 1,
        "georeference": GEOREFERENCE,
        "origin_m": list(LAYER_GRID["origin_m"]),
        "spacing_m": LAYER_GRID["spacing_m"],
        "nx": LAYER_GRID["nx"],
        "ny": LAYER_GRID["ny"],
        "layers": entries,
        "instances": {
            "file": "instances.bin",
            "count": 0,
            "columns": [{"name": n, "dtype": d} for n, d in INSTANCE_COLUMNS],
        },
        "generator": "imported",
    }
    (directory / "layers.json").write_text(json.dumps(manifest) + "\n")
    return directory


def surface_model(layers_directory: Path) -> dict:
    """curf.terrain.surface importing the crafted layers.

    It uses seed 1, flat_farmland, and the import's origin, extent and spacing.
    """
    spacing = LAYER_GRID["spacing_m"]
    return {
        "type": "curf.terrain.surface",
        "params": {
            "seed": 1,
            "georeference": dict(GEOREFERENCE),
            "origin_m": [float(v) for v in LAYER_GRID["origin_m"]],
            "extent_m": [LAYER_GRID["nx"] * spacing, LAYER_GRID["ny"] * spacing],
            "spacing_m": spacing,
            "preset": "flat_farmland",
            "layers_import": str(Path(layers_directory).resolve()),
        },
    }
