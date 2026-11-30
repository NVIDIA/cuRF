# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 1d: water-cloud model (WCM) parameters per vegetated class and band.

Form (AU78; read restated in Baghdadi et al. 2017, eqs. (1)-(3), p. 4):
    sigma0 = A V1 cos(theta) (1 - tau^2) + tau^2 sigma0_soil(theta), tau^2 = exp(-2 B V2/cos(theta)),
    V1 = V2 = V. Attema & Ulaby, Radio Sci. 13(2) 357-364, 1978 (AU78) refused download (HTTP 403).

Transcribed literature values (the 1d source list):

| Class | Band | Source | Status |
|---|---|---|---|
| grass, crop | C | N. Baghdadi, M. El Hajj, M. Zribi, S. Bousbih, "Calibration of the Water Cloud Model at C-band
|  |  | for winter crop fields and grasslands", Remote Sens. 9(9) 969, 2017, Table 2, p. 5 (read): one fit
|  |  | for crops and grasslands together, V1 = V2 = NDVI, Sentinel-1 VV: A = 0.0950, B = 0.5513
|  |  | (R2 0.55, RMSE 1.55 dB, N = 160); VH: A = 0.0413, B = 1.1662 (reported only; HV not modeled) | read |
| grass | X | El Hajj et al., RSE 176, 202-218, 2016 | not accessible (publisher and HAL refused) |
| crop | C, X | Graham & Harris, Prog. Phys. Geog. 27(2) 217-229, 2003 | not accessible |
| shrub | C, X | not sourced: crop B used as analogue (flagged) | - |
| forest | C | H99 eq. (2): gamma = C (1 - exp(-D B/cos)), C = 0.23, D = 0.05 per t/ha (R4) | report |
| forest | C, X | Pulliainen et al. 1994 via BB20 Table 1: kappa = 0.08 dB/m (R5) | report |

Baghdadi 2017 fits only VV (and VH); its B is used for HH as well (flagged). It uses NDVI as V, so
the study keeps V = NDVI (1d: "unless the source uses another") and records the conversion to
vegetation water content at the class's nominal state: B_VWC = B_NDVI NDVI_nom/VWC_nom (same
optical depth tau = B V at the nominal state).

Nominal class states (design choices, recorded; no source in hand):
    grass NDVI 0.65 (VWC 0.5 kg/m^2), crop NDVI 0.75 (VWC 1.5 kg/m^2), shrub NDVI 0.75 (crop analogue).
    Baghdadi 2017 fitted NDVI < 0.8 only (p. 5), so every nominal NDVI is inside its data.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

BAGHDADI_2017 = {
    "reference": "Baghdadi, El Hajj, Zribi, Bousbih, Remote Sens. 9(9) 969, 2017, Table 2, p. 5",
    "descriptor": "NDVI",
    "VV": {"A": 0.0950, "B": 0.5513, "R2": 0.55, "rmse_db": 1.55, "bias_db": 0.18, "N": 160},
    "VH": {"A": 0.0413, "B": 1.1662, "R2": 0.63, "rmse_db": 1.30, "bias_db": -0.17, "N": 68},
}

NOMINAL_STATE = {
    "grass": {"ndvi": 0.65, "vwc_kg_m2": 0.5},
    "crop": {"ndvi": 0.75, "vwc_kg_m2": 1.5},
    "shrub": {"ndvi": 0.75, "vwc_kg_m2": 1.5},
}

# Literature B per (class, band): list of (value, source). Only C band is sourced.
LITERATURE_B = {
    ("grass", "C"): [(BAGHDADI_2017["VV"]["B"], "Baghdadi 2017 Table 2 (VV, NDVI)")],
    ("crop", "C"): [(BAGHDADI_2017["VV"]["B"], "Baghdadi 2017 Table 2 (VV, NDVI)")],
    ("grass", "X"): [],
    ("crop", "X"): [],
}
LITERATURE_A = {
    ("grass", "C"): [(BAGHDADI_2017["VV"]["A"], "Baghdadi 2017 Table 2 (VV, NDVI)")],
    ("crop", "C"): [(BAGHDADI_2017["VV"]["A"], "Baghdadi 2017 Table 2 (VV, NDVI)")],
    ("grass", "X"): [],
    ("crop", "X"): [],
}


def literature_b(cls: str, band: str):
    """Fixed rule: B = median of the transcribed values; shrub uses the crop B (flagged)."""
    source_cls = "crop" if cls == "shrub" else cls
    values = LITERATURE_B.get((source_cls, band), [])
    if not values:
        return None
    vals = np.array([v for v, _ in values])
    return {"B": float(np.median(vals)), "range": [float(vals.min()), float(vals.max())],
            "sources": [s for _, s in values], "analogue": cls == "shrub"}


def wcm_sigma0(a, b, v, theta, sigma_soil):
    tau2 = np.exp(-2.0 * b * v / np.cos(theta))
    return a * v * np.cos(theta) * (1.0 - tau2) + tau2 * sigma_soil, tau2


def fit_a(b, v, theta, sigma_soil, ref_db):
    """Least squares in dB over the grid for A (the only calibrated parameter, 1d)."""

    def cost(log_a):
        model, _ = wcm_sigma0(math.exp(log_a), b, v, theta, sigma_soil)
        return float(np.sum((10.0 * np.log10(model) - ref_db) ** 2))

    res = minimize_scalar(cost, bounds=(math.log(1e-5), math.log(10.0)), method="bounded",
                          options={"xatol": 1e-10})
    a = math.exp(res.x)
    model, tau2 = wcm_sigma0(a, b, v, theta, sigma_soil)
    return a, 10.0 * np.log10(model), tau2


def fit_ab_diagnostic(v, theta, sigma_soil, ref_db):
    """Diagnostic only (not the fixed rule): joint A, B least squares in dB."""
    best = None
    for b in np.exp(np.linspace(math.log(0.02), math.log(20.0), 241)):
        a, model_db, _ = fit_a(b, v, theta, sigma_soil, ref_db)
        cost = float(np.sum((model_db - ref_db) ** 2))
        if best is None or cost < best[0]:
            best = (cost, a, b, model_db)
    return {"A": best[1], "B": best[2], "rms_db": math.sqrt(best[0] / len(theta)),
            "max_abs_db": float(np.max(np.abs(best[3] - ref_db)))}
