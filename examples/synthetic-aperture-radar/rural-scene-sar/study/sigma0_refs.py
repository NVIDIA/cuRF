# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Studies 1-2: constants, paths and loaders for the references R1, R2, R4 and R5.

Conventions:

- Bands: X 9.65 GHz (lambda = 3.1066 cm, k = 202.25 rad/m), C 5.405 GHz (lambda = 5.5466 cm,
  k = 113.28 rad/m), as in the sea-clutter constants.
- Grid: theta in {20, 25, ..., 60} deg wherever the reference exists.
- sigma0 is per unit horizontal area; gamma = sigma0 / cos(theta); dB = 10 log10 of power.
- Handbook means are means of dB values; every comparison with R1 uses the mean in dB.
- kappa is the one-way power extinction (Np/m); kappa[Np/m] = kappa[dB/m] / 4.343.
- 1b tolerance: T(theta) = 1.5 dB + e_ref(theta), e_ref = R1 error_db, R4 0 dB (HH) or
  0.2 dB (VV), R6 0 dB.

numpy only; no CUDA.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
EXAMPLE_DIR = STUDY_DIR.parent
REPO_ROOT = STUDY_DIR.parents[3]
REFERENCE_DIR = REPO_ROOT / "tests" / "terrain" / "references"
OUTPUT_DIR = EXAMPLE_DIR / "data" / "output" / "t0-study-sigma0"

SPEED_OF_LIGHT = 299_792_458.0
DB_PER_NEPER = 10.0 / math.log(10.0)  # 4.3429 dB per Np (power)
TOLERANCE_BASE_DB = 1.5  # 1b
R4_VV_EXTRA_ERROR_DB = 0.2  # 1a / 1b

BANDS = {
    "X": {"frequency_hz": 9.65e9},
    "C": {"frequency_hz": 5.405e9},
}
for _band in BANDS.values():
    _band["wavelength_m"] = SPEED_OF_LIGHT / _band["frequency_hz"]
    _band["k_rad_per_m"] = 2.0 * math.pi / _band["wavelength_m"]

THETA_GRID_DEG = np.arange(20.0, 60.0 + 0.1, 5.0)

# Expected soil-state prior (1c): uniform and independent.
PRIOR = {
    "s_cm": (0.25, 2.9),
    "l_cm": (1.3, 9.7),
    "mv": (0.09, 0.31),
}
# Nominal soil state used under vegetation, for roads' C-band report and for 2c: the prior center.
# Design choice (recorded in summary.md): the 1c/1d text asks for "the class's nominal soil state"
# without fixing it; the prior center is the neutral choice.
NOMINAL_SOIL = {
    "s_cm": 0.5 * (PRIOR["s_cm"][0] + PRIOR["s_cm"][1]),
    "l_cm": 0.5 * (PRIOR["l_cm"][0] + PRIOR["l_cm"][1]),
    "mv": 0.5 * (PRIOR["mv"][0] + PRIOR["mv"][1]),
}


def _read_csv(name: str) -> list[dict]:
    path = REFERENCE_DIR / name
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [line for line in handle if not line.lstrip().startswith("#")]
    return list(csv.DictReader(rows))


def load_r1() -> dict:
    """R1: handbook X-band mean sigma0 (dB), digitized from Salie (2016) Fig. 3.5.

    Returns {(handbook_class, pol): {"theta": array, "sigma0_db": array, "error_db": array}},
    sorted by incidence.
    """
    table: dict = {}
    for row in _read_csv("ulaby_dobson_x_band_salie2016.csv"):
        key = (row["handbook_class"], row["polarization"])
        table.setdefault(key, []).append(
            (float(row["incidence_deg"]), float(row["sigma0_db"]), float(row["error_db"]))
        )
    out = {}
    for key, values in table.items():
        values.sort()
        arr = np.array(values)
        out[key] = {"theta": arr[:, 0], "sigma0_db": arr[:, 1], "error_db": arr[:, 2]}
    return out


def load_r2() -> list[dict]:
    """R2: where a handbook regression exists (Salie 2016 Table 3.6)."""
    return _read_csv("ulaby_dobson_validity_salie2016.csv")


def load_r4() -> dict:
    """R4: Hawkins et al. (H99) C-band Amazon gamma.

    gamma is flat in theta (H99: "the range profiles are flat"), so sigma0_ref(theta) =
    gamma cos(theta). VV reuses the HH mean (qualitative "close to") with e_ref = 0.2 dB.
    """
    rows = {row["polarization"]: row for row in _read_csv("forest_c_band_hawkins.csv")}
    return {
        "HH": {"gamma_db": float(rows["HH"]["gamma_db"]), "spread_sd_db": float(rows["HH"]["spread_sd_db"]),
               "e_ref_db": 0.0},
        "VV": {"gamma_db": float(rows["VV"]["gamma_db"]), "spread_sd_db": float(rows["VV"]["spread_sd_db"]),
               "e_ref_db": R4_VV_EXTRA_ERROR_DB, "flag": "qualitative VV (H99: HH mean 'close to' ERS VV)"},
        "wcm_C_linear": float(rows["C_coefficient_linear"]["gamma_db"]),
        "wcm_D_per_t_ha": float(rows["D_coefficient_per_t_ha"]["gamma_db"]),
    }


def r4_reference(pol: str, theta_deg: np.ndarray) -> dict:
    r4 = load_r4()[pol]
    sigma0_db = r4["gamma_db"] + 10.0 * np.log10(np.cos(np.radians(theta_deg)))
    return {"theta": np.asarray(theta_deg, float), "sigma0_db": sigma0_db,
            "error_db": np.full_like(sigma0_db, r4["e_ref_db"])}


def load_r5() -> list[dict]:
    """R5: published canopy extinction (Ballester-Berman 2020 Tables 1-2), dB/m one-way."""
    rows = _read_csv("canopy_extinction_ballester_berman2020.csv")
    for row in rows:
        row["kappa_db_per_m_low"] = float(row["kappa_db_per_m_low"])
        row["kappa_db_per_m_high"] = float(row["kappa_db_per_m_high"])
    return rows


def tolerance_db(error_db: np.ndarray) -> np.ndarray:
    """1b: T = 1.5 dB + e_ref (added, not in quadrature)."""
    return TOLERANCE_BASE_DB + np.asarray(error_db, float)


def to_db(x):
    return 10.0 * np.log10(x)


def from_db(x_db):
    return 10.0 ** (np.asarray(x_db, float) / 10.0)
