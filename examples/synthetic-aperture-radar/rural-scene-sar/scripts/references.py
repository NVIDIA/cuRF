# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 reference sigma0 of the terrain review, in numpy.

Every model value of the review comes from here. The soil, water-cloud, water and reference
loaders are the study modules (study/sigma0_soil.py, sigma0_wcm.py, sigma0_water.py,
sigma0_refs.py), imported rather than re-transcribed. Added here:

- the calibration correction Delta(theta) (read from
  tests/terrain/references/x_band_calibration_delta.csv), with theta clamped to [20, 60] deg;
- the per-class sigma0 models per class and band: O92 with the D85 loam; the
  water-cloud model over O92 for grass, crop and shrub (A, B = 0.5513, V the class NDVI);
  O92 without Delta under the forests; water the azimuthal mean of the R6 forms at the
  scene wind, extended over its allowed range; road O92 at its fixed state;
- the canopy terms: the in-crown kappa per band (X 0.857, C 0.727
  dB/m, broadleaf and conifer), sigma_v = 2 kappa 10^(gamma_ref / 10) for the forests, 2 kappa
  A_crop V for shrub and hedgerow; the study's stand-averaged R5 kappa only to reproduce the
  calibration-study values;
- the trunk-ground term of the clutter model: 4 k a h_b^2 sqrt(|w|^2 -
  (u.w)^2) sinc^2(k h_b u.w) Gamma_p(theta_l), the off-specular length factor of a stem tilted
  from the ground normal, Gamma_p the soil's coherent reflectivity |R_p|^2 exp(-4 k^2 s^2
  cos^2 theta_l);
- the class means m_k(theta) of S2: bare soil the prior-mean quadrature, grass, crop and shrub
  the nominal state, road its state, water R6, the forests the closed slab at 12 m
  (broadleaf) and 14 m (conifer);
- the Billingsley motion r and beta (land_physics) for the motion erosion;
- self-check K0: the tabulated class means and offsets and every calibration-study value
  (tests/terrain/references/calibration_study_sigma0_values.csv) to 1e-3 dB.

numpy and scipy only.
"""

from __future__ import annotations

import csv
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
sys.path.insert(0, str(STUDY))
import sigma0_refs as refs  # noqa: E402
import sigma0_soil as soil  # noqa: E402
import sigma0_study1 as study1  # noqa: E402
import sigma0_water as water  # noqa: E402
import sigma0_wcm as wcm  # noqa: E402
import templates_study2 as study2  # noqa: E402

C0 = 299792458.0
DB_PER_NEPER = refs.DB_PER_NEPER

CLASSES = ["bare_soil", "grass", "crop", "shrub", "forest_broadleaf", "forest_conifer", "water", "road"]
CLASS_LABELS = ["bare soil", "grass", "crop", "shrub", "broadleaf forest", "conifer forest", "water", "road"]
OPEN_CLASSES = (0, 1, 2, 3, 6, 7)
FOREST_CLASSES = (4, 5)
STATIC_CLASSES = (0, 1, 6, 7)  # A1: no motion, speckle exactly CN
TEMPLATES = ["broadleaf", "conifer", "shrub", "hedgerow"]
NO_TEMPLATE = 255
HANDBOOK = {0: "soil_rock", 1: "grasses", 2: "shrubs", 3: "shrubs", 4: "trees", 5: "trees", 7: "roads"}

BANDS = {"x": 9.65e9, "c": 5.405e9}
ROAD_STATE = {"s_m": 0.0015108466342717866, "mv": 0.16240506329113924}
NOMINAL_SOIL = {"s_m": refs.NOMINAL_SOIL["s_cm"] / 100.0, "mv": refs.NOMINAL_SOIL["mv"]}  # 1.575 cm, 0.20
PRIOR_S_M = (0.0025, 0.029)
PRIOR_MV = (0.09, 0.31)
WCM_B = 0.5513
WCM_V = {1: 0.65, 2: 0.75, 3: 0.75}
WCM_A = {  # fitted water-cloud A per band, polarization and class
    ("x", "hh", 1): 0.08774069747944917, ("x", "vv", 1): 0.03029646161208866,
    ("x", "hh", 2): 0.19045103785287962, ("x", "vv", 2): 0.20083315545646419,
}
WCM_A_C = 0.0950
# The in-crown kappa, Weissberger 0.45 f_GHz^0.284 at 9.65 and 5.405 GHz.
KAPPA_DB_PER_M = {("x", 0): 0.857, ("c", 0): 0.727, ("x", 1): 0.857, ("c", 1): 0.727}
# The stand-averaged R5 kappa the study evaluated: only the reproduction of the
# calibration-study values uses it.
STUDY_KAPPA_DB_PER_M = {("x", 0): 0.21, ("c", 0): 0.36, ("x", 1): 0.2675, ("c", 1): 0.36}
SHRUB_KAPPA_NP = WCM_B * 0.75 / 2.0  # B V / d, 0.2067375 Np/m
CROWN_DEPTH_M = {4: 12.0, 5: 14.0}  # closed-slab crown depth
FOREST_TEMPLATE = {4: 0, 5: 1}
R4_GAMMA_DB = -6.47
MPH = 0.44704


def wavelength(band):
    return C0 / BANDS[band]


def wavenumber(band):
    return 2.0 * math.pi / wavelength(band)


# --- Delta --------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def delta_table():
    path = refs.REFERENCE_DIR / "x_band_calibration_delta.csv"
    rows = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    table = {}
    for row in csv.DictReader(rows):
        if int(row["applied"]):
            key = (int(row["class_id"]), row["band"].lower(), row["pol"].lower())
            table[key] = (float(row["a0_db"]), float(row["a1_db"]), float(row["a2_db"]))
    return table


def delta_db(cls, band, pol, theta_rad):
    coefficients = delta_table().get((cls, band, pol))
    theta = np.asarray(theta_rad, float)
    if coefficients is None:
        return np.zeros_like(theta)
    x = (np.clip(np.degrees(theta), 20.0, 60.0) - 40.0) / 20.0
    a0, a1, a2 = coefficients
    return a0 + a1 * x + a2 * x * x


# --- soil, water-cloud, water, road ---------------------------------------------------------------


def o92(band, theta, mv, s_m):
    """O92 (sigma_hh, sigma_vv), linear, per unit local area (the study's form)."""
    eps = soil.dobson85_permittivity(np.asarray(mv, float), BANDS[band])
    ks = wavenumber(band) * np.asarray(s_m, float)
    return soil.oh1992(eps, ks, np.asarray(theta, float))


def pol_index(pol):
    return 0 if pol == "hh" else 1


def wcm_a(band, pol, cls):
    if band == "c":
        return WCM_A_C
    return WCM_A[(band, pol, 1 if cls == 1 else 2)]


@lru_cache(maxsize=None)
def water_table(band, pol, wind_mps):
    """Water sigma0 (dB) on a 0.01 deg grid over the allowed range (NaN outside it): the R6
    closed form inside its box, linear in theta from the box edge with the edge slope outside."""
    box = {("x", "hh"): (20.0, 45.0), ("x", "vv"): (20.0, 45.0), ("c", "vv"): (18.0, 65.0), ("c", "hh"): (18.0, 43.0)}
    low, high = box[(band, pol)]
    grid = np.round(np.arange(0.0, 90.0 + 1e-9, 0.01), 2)

    def closed(theta_deg):
        return 10.0 * math.log10(water.water_sigma0(band.upper(), pol.upper(), wind_mps, float(theta_deg)))

    values = np.full(grid.size, np.nan)
    inside = (grid >= low) & (grid <= high)
    values[inside] = [closed(t) for t in grid[inside]]
    step = 0.005  # central difference of the closed form at the edge (step <= 0.01 deg)
    for edge, sign in ((low, -1.0), (high, 1.0)):
        slope = (closed(edge + step) - closed(edge - step)) / (2 * step)
        outside = (sign * (grid - edge) > 0) & (np.abs(grid - edge) <= 10.0 + 1e-9)
        values[outside] = closed(edge) + slope * (grid[outside] - edge)
    return grid, values


def water_db(band, pol, theta_rad, wind_mps):
    grid, values = water_table(band, pol, float(wind_mps))
    return np.interp(np.degrees(np.asarray(theta_rad, float)), grid, values, left=np.nan, right=np.nan)


def ground_sigma0(cls, band, pol, theta, mv, s_m, wind_mps):
    """Linear sigma0 per unit local area of one class (array inputs), Delta included, exactly 0
    back-facing, the 89 deg value on (89, 90], NaN for soil outside the prior (roads exempt)."""
    theta = np.abs(np.asarray(theta, float))
    mv = np.asarray(mv, float)
    s_m = np.asarray(s_m, float)
    back = theta > math.pi / 2
    effective = np.minimum(theta, math.radians(89.0))
    p = pol_index(pol)
    if cls == 7:
        value = o92(band, effective, ROAD_STATE["mv"], ROAD_STATE["s_m"])[p] * np.ones_like(effective)
    elif cls == 6:
        value = 10.0 ** (water_db(band, pol, effective, wind_mps) / 10.0)
    else:
        ground = o92(band, effective, mv, s_m)[p]
        if cls in WCM_V:
            v = WCM_V[cls]
            value = wcm.wcm_sigma0(wcm_a(band, pol, cls), WCM_B, v, effective, ground)[0]
        else:
            value = ground
        valid = (mv >= PRIOR_MV[0]) & (mv <= PRIOR_MV[1]) & (s_m >= PRIOR_S_M[0]) & (s_m <= PRIOR_S_M[1])
        value = np.where(valid, value, np.nan)
    value = value * 10.0 ** (delta_db(cls, band, pol, effective) / 10.0)
    return np.where(back, 0.0, value)


def ground_sigma0_classes(classes, band, pol, theta, mv, s_m, wind_mps):
    """ground_sigma0 for an array of class ids."""
    out = np.zeros(np.shape(classes), float)
    for cls in np.unique(classes):
        where = classes == cls
        out[where] = ground_sigma0(int(cls), band, pol, np.asarray(theta)[where], np.asarray(mv)[where],
                                   np.asarray(s_m)[where], wind_mps)
    return out


def coherent_reflectivity(band, pol, theta, mv, s_m):
    """Gamma_p = |R_p(theta, eps(mv))|^2 exp(-4 k^2 s^2 cos^2 theta)."""
    theta = np.abs(np.asarray(theta, float))
    eps = soil.dobson85_permittivity(np.asarray(mv, float), BANDS[band])
    r_v, r_h = soil.fresnel(eps, theta)
    r = r_h if pol == "hh" else r_v
    k = wavenumber(band)
    value = np.abs(r) ** 2 * np.exp(-4.0 * k * k * np.asarray(s_m, float) ** 2 * np.cos(theta) ** 2)
    return np.where(theta > math.pi / 2, 0.0, value)


def stem_axis(lean_rad, lean_azimuth_rad):
    """Unit stem axis (3, N) from the layer instance columns: horizontal offset per meter of height
    (tan(lean) cos(azimuth), tan(lean) sin(azimuth)), azimuth from +x toward +y."""
    t = np.tan(np.asarray(lean_rad, float))
    v = np.stack([t * np.cos(lean_azimuth_rad), t * np.sin(lean_azimuth_rad), np.ones_like(t)])
    return v / np.linalg.norm(v, axis=0)


def trunk_rcs(band, pol, to_radar, slope_x, slope_y, lean_rad, lean_azimuth_rad, diameter_m, crown_base_m, mv, s_m):
    """The trunk-ground term before the transmissivity:
    4 k a h_b^2 sqrt(|w|^2 - (u.w)^2) sinc^2(k h_b u.w) Gamma_p(theta_l), with r the unit vector
    from the junction to the radar (to_radar, shape (3, N)), n the upward normal of the layer slope
    at the stem, u the stem axis from the instance lean, w = r - (r.n) n (|w| = sin theta_l,
    u.w = sin theta_l sin delta_r) and Gamma_p at the local incidence theta_l; 0 back-facing.
    A vertical stem on flat ground gives 4 k a h_b^2 sin(theta) Gamma_p(theta)."""
    k = wavenumber(band)
    a = 0.5 * np.asarray(diameter_m, float)
    length = np.asarray(crown_base_m, float)
    r = np.asarray(to_radar, float)
    r = r / np.linalg.norm(r, axis=0)
    n = np.stack([-np.asarray(slope_x, float), -np.asarray(slope_y, float), np.ones(np.shape(slope_x))])
    n = n / np.linalg.norm(n, axis=0)
    u = stem_axis(lean_rad, lean_azimuth_rad)
    cos_local = np.sum(r * n, axis=0)
    w = r - cos_local * n
    along = np.sum(u * w, axis=0)
    across = np.sqrt(np.maximum(np.sum(w * w, axis=0) - along**2, 0.0))
    theta_l = np.arccos(np.clip(cos_local, -1.0, 1.0))
    factor = np.sinc(k * length * along / math.pi) ** 2  # numpy sinc(x) = sin(pi x)/(pi x)
    value = 4.0 * k * a * length**2 * across * factor * coherent_reflectivity(band, pol, theta_l, mv, s_m)
    return np.where(cos_local > 0.0, value, 0.0)


# --- canopy terms -------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def gamma_ref_db(band, pol):
    return study2.gamma_ref_db(band.upper(), pol.upper()) if band == "x" else R4_GAMMA_DB


def kappa_np(template, band, study=False):
    """kappa (Np/m); study=True: the study's R5 kappa (calibration-study reproduction only)."""
    if template in (0, 1):
        return (STUDY_KAPPA_DB_PER_M if study else KAPPA_DB_PER_M)[(band, template)] / DB_PER_NEPER
    return SHRUB_KAPPA_NP


def sigma_v(template, band, pol, study=False):
    """Volume backscatter per unit volume (m^2 / m^3)."""
    kappa = kappa_np(template, band, study)
    if template in (0, 1):
        return 2.0 * kappa * 10.0 ** (gamma_ref_db(band, pol) / 10.0)
    return 2.0 * kappa * wcm_a(band, pol, 2) * 0.75


def kappa_by_template(band):
    """kappa (Np/m) indexed by template id 0..3."""
    return np.array([kappa_np(t, band) for t in range(4)])


def sigma_v_by_template(band, pol):
    return np.array([sigma_v(t, band, pol) for t in range(4)])


def closed_slab(template, band, pol, theta, depth_m, study=False):
    """Closed slab: gamma_v cos(1 - e^(-2 kappa d / cos)) + e^(-2 kappa d / cos) sigma0_g(nominal),
    sigma0_tg = 0, the forest ground O92 without Delta; study=True at the study's kappa."""
    theta = np.asarray(theta, float)
    kappa = kappa_np(template, band, study)
    gamma_v = sigma_v(template, band, pol, study) / (2.0 * kappa)
    ground = o92(band, theta, NOMINAL_SOIL["mv"], NOMINAL_SOIL["s_m"])[pol_index(pol)]
    return study2.closed_canopy(gamma_v, kappa, depth_m, ground, 0.0, theta)[0]


# --- class means m_k (S2) -----------------------------------------------------------------------


@lru_cache(maxsize=None)
def soil_prior_mean_table(band, pol):
    """E_prior[sigma0_O92,dB] over the uniform prior (the study's quadrature) on a 0.25 deg grid."""
    s, l, m, w = study1.prior_quadrature(16, 1, 16)
    grid = np.arange(0.0, 89.0 + 1e-9, 0.25)
    values = np.empty(grid.size)
    for i, theta_deg in enumerate(grid):
        values[i] = float(np.sum(w * 10.0 * np.log10(o92(band, math.radians(theta_deg), m, s)[pol_index(pol)])))
    return grid, values


def class_mean_db(cls, band, pol, theta, wind_mps=4.0):
    """m_k(theta) in dB, Delta included (NaN where the class has no defined mean)."""
    theta = np.minimum(np.abs(np.asarray(theta, float)), math.radians(89.0))
    if cls == 0:
        grid, values = soil_prior_mean_table(band, pol)
        mean = np.interp(np.degrees(theta), grid, values)
        return mean + delta_db(cls, band, pol, theta)
    if cls in (1, 2, 3, 7):
        mv, s = (ROAD_STATE["mv"], ROAD_STATE["s_m"]) if cls == 7 else (NOMINAL_SOIL["mv"], NOMINAL_SOIL["s_m"])
        return 10.0 * np.log10(ground_sigma0(cls, band, pol, theta, np.full(theta.shape, mv), np.full(theta.shape, s),
                                             wind_mps))
    if cls == 6:
        return water_db(band, pol, theta, wind_mps)
    if cls in FOREST_CLASSES:
        return 10.0 * np.log10(closed_slab(FOREST_TEMPLATE[cls], band, pol, theta, CROWN_DEPTH_M[cls]))
    return np.full(theta.shape, np.nan)


@lru_cache(maxsize=None)
def r1():
    return refs.load_r1()


def r1_at(cls, band, pol, theta_deg):
    """R1 (X) or R4 (C forests) mean and tolerance T = 1.5 + e_ref at the grid angle nearest
    theta_deg; water: no R1, T = 1.5 dB (R6). Returns (reference_db or nan, T, gated)."""
    if cls == 6:
        return math.nan, 1.5, band == "x"
    if band == "c":
        if cls == 4:
            r4 = refs.load_r4()[pol.upper()]
            value = r4["gamma_db"] + 10.0 * math.log10(math.cos(math.radians(theta_deg)))
            return value, 1.5 + r4["e_ref_db"], True
        return math.nan, math.nan, False
    table = r1().get((HANDBOOK.get(cls, ""), pol.upper()))
    if table is None:
        return math.nan, math.nan, False
    index = int(np.argmin(np.abs(table["theta"] - theta_deg)))
    value = float(np.interp(theta_deg, table["theta"], table["sigma0_db"]))
    return value, 1.5 + float(table["error_db"][index]), True


# --- Billingsley motion (land_physics) ----------------------------------------------------------


def billingsley(wind_mps, carrier_hz):
    """(r, beta (m/s)^-1): r = 489.8 w^-1.55 f^-1.21, 1/beta = 0.1048 (log10 w + 0.4147), w mph."""
    w = wind_mps / MPH
    r = 489.8 * w**-1.55 * (carrier_hz / 1e9) ** -1.21
    beta = 1.0 / (0.1048 * (math.log10(w) + 0.4147))
    return r, beta


# --- self-check K0 ------------------------------------------------------------------------------

# Tabulated class means, X band at 25 / 45 deg (dB, 3-decimal copies).
SECTION6 = [
    (0, "hh", -5.133, -11.436), (0, "vv", -8.384, -10.897),
    (1, "hh", -8.005, -11.237), (1, "vv", -9.640, -14.086),
    (2, "hh", -7.153, -9.507), (2, "vv", -7.013, -9.304),
    (3, "hh", -7.153, -9.507), (3, "vv", -7.013, -9.304),
    (7, "hh", -17.858, -21.867), (7, "vv", -16.681, -18.963),
    (6, "hh", -11.422, -21.297), (6, "vv", -10.948, -20.219),
    # The forest closed slab at the in-crown kappa.
    (5, "hh", -10.423, -11.521), (5, "vv", -10.695, -11.795),
]
SECTION6_C45 = [(4, "hh", -7.979), (4, "vv", -7.978), (5, "hh", -7.977), (5, "vv", -7.976), (6, "vv", -23.636)]
SECTION6_DELTA = [(0, "hh", 1.2887, -1.7319), (0, "vv", -2.1728, -1.6331), (1, "vv", -1.1682, -1.8845)]


def d2_rows():
    path = refs.REFERENCE_DIR / "calibration_study_sigma0_values.csv"
    rows = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return list(csv.DictReader(rows))


def d2_value(row):
    quantity, band, pol = row["quantity"], row["band"].lower(), row["pol"].lower()
    if not row["theta_deg"]:
        if quantity == "closed_canopy_broadleaf_max_excess":
            theta = np.radians(refs.THETA_GRID_DEG)
            model = 10.0 * np.log10(closed_slab(0, band, pol, theta, CROWN_DEPTH_M[4], study=True))
            reference = r1()[("trees", pol.upper())]
            return float(np.max(np.abs(model - reference["sigma0_db"]) - refs.tolerance_db(reference["error_db"])))
        raise ValueError(quantity)
    theta = math.radians(float(row["theta_deg"]))
    p = pol_index(pol)
    nominal = (NOMINAL_SOIL["mv"], NOMINAL_SOIL["s_m"])
    if quantity == "soil_prior_mean":
        s, l, m, w = study1.prior_quadrature(16, 1, 16)
        return float(np.sum(w * 10.0 * np.log10(o92(band, theta, m, s)[p])))
    if quantity == "ground_nominal":
        return float(10.0 * np.log10(o92(band, theta, *nominal)[p]))
    if quantity == "road":
        return float(10.0 * np.log10(o92(band, theta, ROAD_STATE["mv"], ROAD_STATE["s_m"])[p]))
    if quantity.startswith("wcm_"):
        cls = {"wcm_grass": 1, "wcm_crop": 2, "wcm_shrub": 3}[quantity]
        ground = o92(band, theta, *nominal)[p]
        return float(10.0 * np.log10(wcm.wcm_sigma0(wcm_a(band, pol, cls), WCM_B, WCM_V[cls], theta, ground)[0]))
    if quantity in ("water_u4", "water_u6"):
        wind = 4.0 if quantity == "water_u4" else 6.0
        return 10.0 * math.log10(water.water_sigma0(band.upper(), pol.upper(), wind, math.degrees(theta)))
    if quantity.startswith("closed_canopy_"):
        template = 0 if quantity.endswith("broadleaf") else 1
        depth = CROWN_DEPTH_M[4 if template == 0 else 5]
        return float(10.0 * np.log10(closed_slab(template, band, pol, theta, depth, study=True)))
    raise ValueError(quantity)


def self_check(tolerance_db=1e-3):
    """K0: (rows, worst |difference| dB, pass). Each row: (what, expected, computed)."""
    rows = []
    for cls, pol, at25, at45 in SECTION6:
        for theta, value in ((25.0, at25), (45.0, at45)):
            computed = float(class_mean_db(cls, "x", pol, math.radians(theta)))
            rows.append((f"mean {CLASSES[cls]} X {pol.upper()} {theta:g} deg", value, computed))
    for cls, pol, value in SECTION6_C45:
        rows.append((f"mean {CLASSES[cls]} C {pol.upper()} 45 deg", value, float(class_mean_db(cls, "c", pol, math.radians(45.0)))))
    for cls, pol, at25, at45 in SECTION6_DELTA:
        for theta, value in ((25.0, at25), (45.0, at45)):
            rows.append((f"Delta {CLASSES[cls]} X {pol.upper()} {theta:g} deg", value,
                         float(delta_db(cls, "x", pol, math.radians(theta)))))
    for row in d2_rows():
        label = f"study {row['quantity']} {row['band']} {row['pol']} {row['theta_deg']}".strip()
        rows.append((label, float(row["value_db"]), d2_value(row)))
    # 3-decimal copies carry 5e-4 dB of rounding, 4-decimal ones 5e-5 dB.
    worst = max(abs(computed - expected) for _, expected, computed in rows)
    return rows, worst, worst <= tolerance_db


if __name__ == "__main__":
    checked, largest, ok = self_check()
    for what, expected, computed in checked:
        if abs(computed - expected) > 5e-4:
            print(f"{what}: expected {expected:.4f}, computed {computed:.4f}")
    print(f"K0: {len(checked)} values, worst {largest:.2e} dB, {'pass' if ok else 'FAIL'}")
