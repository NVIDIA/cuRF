# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the wake film, damping, bubble and parameter study (numpy FP64, host only).

This module holds:
  - water and film constants, the Langmuir equation of state and the Alpers-Huhnerfuss /
    Lucassen damping ratio y(k; E, theta);
  - the damped Kudryavtsev spectrum: the sea-clutter study's KHCC port
    (sea-clutter-sar/study/kudryavtsev.py) with D(k; E) = y multiplying the viscous term
    4 nu k^2 / omega of KHCC eq. (20), and the KHCC sigma0 composite on it (Bragg, specular,
    breaking), with the breaking fraction q = q_T;
  - the width law sigma(a), the film and bubble contents M_f(a), M_b(a);
  - the review ship (the feeder), the particulars-only calibration anchor, the run GPU's
    datasheet peaks and the output helpers.

Nothing here touches the GPU.
"""

from __future__ import annotations

import functools
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = STUDY_DIR.parents[5]
REFERENCE_DIR = STUDY_DIR / "reference"
OUTPUT_ROOT = STUDY_DIR.parent / "data" / "output" / "w0-film"
SEA_CLUTTER_STUDY_DIR = REPOSITORY_ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "sea-clutter-sar" / "study"
SHIP_SEA_STUDY_DIR = REPOSITORY_ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "ship-sea-sar" / "study"

# The review hull: the container feeder of the maritime examples
# (examples/simulation/assets/feeder).
FEEDER_OBJ = REPOSITORY_ROOT / "examples" / "simulation" / "assets" / "feeder" / "feeder.obj"

sys.path.insert(0, str(SEA_CLUTTER_STUDY_DIR))
import kudryavtsev as kd  # noqa: E402  (the sea-clutter study's KHCC port)
from study_common import (  # noqa: E402,F401
    Checks,
    fmt,
    markdown_table,
    radar_wavenumber_rad_m,
    split_polar_grid,
    to_json,
    write_outputs,
)

# --- water ------------------------------------------------------------------------------
GRAVITY_MPS2 = 9.80665
RHO_KG_M3 = 1025.0
NU_M2_S = 1.0e-6
ETA_PA_S = RHO_KG_M3 * NU_M2_S
SIGMA_OVER_RHO_M3_S2 = 7.4e-5
assert kd.GRAVITY_MPS2 == GRAVITY_MPS2 and kd.WATER_KINEMATIC_VISCOSITY_M2_S == NU_M2_S
assert kd.SURFACE_TENSION_M3_S2 == SIGMA_OVER_RHO_M3_S2

# --- film ---------------------------------------------------------------------------------
GAS_CONSTANT = 8.314462618
TEMPERATURE_K = 288.15
GAMMA_INF_MOL_M2 = 8.3027e-6
X_CAP = 0.99
RT_GAMMA_INF_N_M = GAS_CONSTANT * TEMPERATURE_K * GAMMA_INF_MOL_M2
E_CAP_N_M = RT_GAMMA_INF_N_M * X_CAP / (1.0 - X_CAP)

# --- width, content and fade rules --------------------------------------------------------
TAU_B_S = 150.0
X0_FILM = 0.5
PHI_S = 0.5
BETA_MAX = 0.64
FADE_THRESHOLD_DB = 0.2

BANDS = ("X", "C")
POLS = ("HH", "VV")
LOOKS = {"upwind": math.pi, "crosswind": 0.5 * math.pi, "downwind": 0.0}
INCIDENCES_DEG = (20.0, 30.0, 45.0, 60.0)

# Run GPU: nvidia-smi --query-gpu=name on the run's GPU reports "NVIDIA H100 NVL". Datasheet
# peaks (NVIDIA H100 NVL product brief, per GPU): FP32 60 TFLOPS, FP64 30 TFLOPS (the
# datasheet's ratio replaces the 1/32 default), HBM3 3.9 TB/s, 94 GB.
GPU = {"name": "NVIDIA H100 NVL", "fp32_flops": 60e12, "fp64_flops": 30e12, "bandwidth_bps": 3.9e12,
       "memory_bytes": 94e9}


# --- review ship and calibration anchor (reference/hull_particulars.json) -------------------

@dataclass(frozen=True)
class Ship:
    name: str
    length_m: float
    beam_m: float
    draft_m: float
    speeds_mps: tuple
    obj: Path | None       # None: a set of dimensions without a mesh


def _particulars() -> dict:
    return json.loads((REFERENCE_DIR / "hull_particulars.json").read_text())


def review_ships() -> dict[str, Ship]:
    """The review hull: the feeder at the review speeds, with the waterline length and beam
    and the draft measured from its OBJ."""
    feeder = _particulars()["review_hulls"]["fdr"]
    return {"fdr": Ship("fdr", feeder["L_wl_m"], feeder["B_wl_m"], feeder["T_m"], (7.0, 9.0), FEEDER_OBJ)}


def calibration_anchor() -> Ship:
    """The anchor of the film-lifetime calibration (params_study.REFERENCE_CASE): a length, a
    beam and a speed (147.2 m x 18.6 m at 8 m/s). It is a set of dimensions, not a mesh; the
    calibration uses nothing else of a hull. The dimensions are those of one of the earlier
    review hulls, kept so that the calibration returns the film_lifetime_s the model ships
    (params_study.py states the film model under which it does)."""
    anchor = _particulars()["calibration_anchor"]
    return Ship("anchor", anchor["L_m"], anchor["B_m"], math.nan, (anchor["speed_mps"],), None)


# --- film equation of state and damping ratio ---------------------------------------------

def langmuir_pressure(gamma_mol_m2):
    x = np.minimum(np.asarray(gamma_mol_m2, dtype=float) / GAMMA_INF_MOL_M2, X_CAP)
    return -RT_GAMMA_INF_N_M * np.log1p(-x)


def langmuir_modulus(gamma_mol_m2):
    """E = R T Gamma_inf x / (1 - x), x = Gamma / Gamma_inf <= 0.99."""
    x = np.minimum(np.asarray(gamma_mol_m2, dtype=float) / GAMMA_INF_MOL_M2, X_CAP)
    return RT_GAMMA_INF_N_M * x / (1.0 - x)


def gamma_from_modulus(modulus_n_m):
    """Inverse of the EOS: x = E / (R T Gamma_inf + E)."""
    e = np.asarray(modulus_n_m, dtype=float)
    return GAMMA_INF_MOL_M2 * e / (RT_GAMMA_INF_N_M + e)


def omega(k):
    k = np.asarray(k, dtype=float)
    return np.sqrt(GRAVITY_MPS2 * k + SIGMA_OVER_RHO_M3_S2 * k ** 3)


# "resonant" is Ermakov et al. (2018) eq. 6, (1 - X + XY)/(1 - 2X + 2X^2), i.e. C18 eq. (2) at
# pi - theta; "resonant_plus" is C18 eq. (2) at pi + theta (report only); "frozen_c18" is the
# earlier reading of C18 eq. (2) at theta, kept for comparison.
DAMPING_FORM = "resonant"
BREAKING_SUPPRESSION = False  # H16 breaking-crest suppression (variant V_ab)
SUPPRESSION_M = 20.0          # H16's m = k_m / k_b, as published


def damping_ratio(k, modulus_n_m, theta_rad=0.0, form=None):
    """The Marangoni damping ratio y(k; E, th), E = |E| exp(-i th). E = 0 returns exactly 1
    without evaluating the formula."""
    form = form or DAMPING_FORM
    k = np.asarray(k, dtype=float)
    e = np.asarray(modulus_n_m, dtype=float)
    w = omega(k)
    x = e * k ** 2 / np.sqrt(2.0 * ETA_PA_S * RHO_KG_M3 * w ** 3)
    y_ = e * k / (4.0 * ETA_PA_S * w)
    if form == "resonant" and theta_rad == 0.0:
        value = (1.0 - x + x * y_) / (1.0 - 2.0 * x + 2.0 * x ** 2)
    else:
        angle = {"frozen_c18": theta_rad, "resonant": math.pi - theta_rad, "resonant_plus": math.pi + theta_rad}[form]
        c, s = math.cos(angle), math.sin(angle)
        value = (1.0 + x * (c - s) + x * y_ - y_ * s) / (1.0 + 2.0 * x * (c - s) + 2.0 * x ** 2)
    return np.where(e == 0.0, 1.0, value)


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def breaking_suppression(k_b, modulus_n_m, nodes=None):
    """D_b(k_b; E) = ln(m) / int_{k_b}^{m k_b} y(k; E) d ln k (H16 eqs. 21-22), Gauss-Legendre in
    ln k (64 nodes by default)."""
    k_b = np.asarray(k_b, dtype=float)
    if nodes is None:
        x, w = _GL_NODES, _GL_WEIGHTS
    else:
        x, w = np.polynomial.legendre.leggauss(nodes)
    half = 0.5 * math.log(SUPPRESSION_M)
    lnk = np.log(k_b)[..., None] + half * (1.0 + x)
    integral = half * np.sum(w * damping_ratio(np.exp(lnk), modulus_n_m), axis=-1)
    return math.log(SUPPRESSION_M) / integral


def configure(c_tau: float = 0.0, damping_form: str = "resonant", suppression: bool = False,
              clean_sea: bool | None = None, levels: dict | None = None) -> None:
    """Process-pool initializer and script setter for the film model; clean_sea and levels (K)
    select the clean-sea model (None keeps the current setting)."""
    global C_TAU, DAMPING_FORM, BREAKING_SUPPRESSION, CLEAN_SEA
    C_TAU, DAMPING_FORM, BREAKING_SUPPRESSION = float(c_tau), damping_form, bool(suppression)
    if clean_sea is not None:
        CLEAN_SEA = bool(clean_sea)
    if levels is not None:
        set_breaking_level(levels)


MODELS = {"pre": ("frozen_c18", False), "V_a": ("resonant", False), "V_ab": ("resonant", True)}


def configure_model(name: str) -> None:
    form, suppression = MODELS[name]
    configure(0.0, form, suppression)


def configure_from_run(run_dir) -> dict:
    """damping_a12.json holds the chosen damping model; else damping_c4.json holds c_tau."""
    path = Path(run_dir) / "damping_a12.json"
    if path.exists():
        model = json.loads(path.read_text())["w4_model"]
        configure_model(model)
        return {"model": model, "c_tau": 0.0}
    configure(read_result(Path(run_dir), "damping_c4")["c_tau"], "frozen_c18", False)
    return {"model": "pre", "c_tau": C_TAU}


def inextensible_ratio(k):
    """sqrt(2 omega / nu) / (8 k): the E -> infinity limit at th = 0."""
    k = np.asarray(k, dtype=float)
    return np.sqrt(2.0 * omega(k) / NU_M2_S) / (8.0 * k)


# --- damped KHCC spectrum and composite ---------------------------------------------------

# --- the clean-sea model ----------------------------------------------------------------
# The K05 breaking source of short waves I_sw = N exp(-dphi^2) c_b omega^-1 J(k_m),
# J(K) = int_{k_lo}^{K} omega int (1/2)(B_r/alpha)^(n+1) dphi d ln k, k_m = min(k/10, k_wb),
# marched on a uniform ln k grid (400 steps per decade, 256 midpoint angles, trapezoid,
# Catmull-Rom between nodes), as the FP64 reference tests/sea_clutter/sigma0_reference.hpp.
# Damped spectra use the clean wind's J. The breaking fraction is q = K q_T with one K per band
# and sea state (the film does not change K); K comes from the reference's Calibration (the
# reference helper's JSON), not from this port.
CLEAN_SEA = True
SOURCE_LEVEL = 4.5e-3                     # c_b
SOURCE_RATIO = 0.1                        # k_m = min(k/10, k_wb)
SOURCE_STEPS_PER_DECADE = 400
SOURCE_ANGLES = 256
SOURCE_SHAPE = 2.0 * math.sqrt(math.pi) / math.erf(math.pi)  # N
K_WB = kd.K_BREAKING_RAD_M
K_LO = kd.BREAKER_LOWER_RATIO * K_WB
BREAKING_LEVEL: dict = {}


def radar_frequency_hz(band: str) -> float:
    from study_common import RADAR_BANDS_HZ
    return RADAR_BANDS_HZ[band]                 # {(band, U10): K}


def set_breaking_level(table: dict) -> None:
    """K per band and U10, from the reference helper's JSON ({"U10": {"X": K, "C": K}})."""
    BREAKING_LEVEL.clear()
    for speed, by_band in table.items():
        for band, value in by_band.items():
            BREAKING_LEVEL[(band, float(speed))] = float(value)


# K by the clean-sea rule itself: the FP64 reference Calibration's breaking_scale()
# (tests/sea_clutter/sigma0_reference.hpp) with the wake checker's sea state
# (c1_reference.cpp: U10 < 7.5 m/s H_s 0.35 m, T_p 3.5 s; < 12.5 m/s 1.75 m, 6.5 s; else 5 m,
# 10 s; gamma 3.3, s_max 10; join_k = 2 pi). A host-only helper is compiled once (g++, in the
# container) and its values are cached per (frequency, U10) in OUTPUT_ROOT/k_level.
K_HELPER_DIR = OUTPUT_ROOT / "k_level"
_K_HELPER_SOURCE = r"""// Generated by film_common.py: K of the clean-sea rule per (frequency, U10).
#include <cstdio>
#include <cstdlib>
#include "sigma0_reference.hpp"
int main(int argc, char** argv) {
  namespace scr = sea_clutter_test::reference;
  if (argc != 3) return 2;
  const double hz = std::atof(argv[1]), U = std::atof(argv[2]), join = 2.0 * scr::kPi;
  const scr::SeaState st = U < 7.5 ? scr::SeaState{0.35, 3.5, 3.3, 10.0}
                           : U < 12.5 ? scr::SeaState{1.75, 6.5, 3.3, 10.0} : scr::SeaState{5.0, 10.0, 3.3, 10.0};
  const scr::SeaSpectrum sea(st);
  std::printf("%.17g\n", scr::Calibration(hz, U, join, sea.moments(0.0, join)).breaking_scale());
  return 0;
}
"""


def _reference_level(frequency_hz: float, speed_mps: float) -> float:
    import fcntl
    import subprocess
    K_HELPER_DIR.mkdir(parents=True, exist_ok=True)
    with open(K_HELPER_DIR / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache_path = K_HELPER_DIR / "levels.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        key = f"{frequency_hz!r} {speed_mps!r}"
        if key in cache:
            return float(cache[key])
        source, binary = K_HELPER_DIR / "k_level.cpp", K_HELPER_DIR / "k_level"
        if not binary.exists() or not source.exists() or source.read_text() != _K_HELPER_SOURCE:
            source.write_text(_K_HELPER_SOURCE)
            root = REPOSITORY_ROOT
            subprocess.run(["g++", "-std=c++20", "-O2", "-I", str(root / "tests" / "wake"), "-I",
                            str(root / "tests" / "sea_clutter"), "-I", str(root / "include"), str(source),
                            "-o", str(binary)], check=True)
        out = subprocess.run([str(binary), repr(frequency_hz), repr(speed_mps)], check=True, capture_output=True, text=True)
        value = float(out.stdout.strip())
        cache[key] = value
        cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
        return value


def breaking_level(band: str, speed_mps: float) -> float:
    """K of the clean-sea rule for the band (X or C) and U10 (any wind): a table entry if set,
    else the reference Calibration through the cached host helper."""
    if not CLEAN_SEA:
        return 1.0
    key = (band, float(speed_mps))
    if key not in BREAKING_LEVEL:
        BREAKING_LEVEL[key] = _reference_level(float(radar_frequency_hz(band)), float(speed_mps))
    return BREAKING_LEVEL[key]


def solve_balance(beta, q, n):
    """x >= 0 with x^(n+1) = beta x + q (q >= 0), elementwise: the reference's solve_balance
    (Newton in y = ln x, safeguarded by its bisection bracket)."""
    beta, q, n = np.broadcast_arrays(np.asarray(beta, float), np.asarray(q, float), np.asarray(n, float))
    out = np.where(beta > 0.0, np.power(np.maximum(beta, 0.0), 1.0 / n), 0.0)
    active = q > 0.0
    if not np.any(active):
        return out
    b, qq, nn = beta[active], q[active], n[active]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pos = b >= 0.0
        low_p = np.log(qq) / (nn + 1.0)
        low_p = np.where(b > 0.0, np.maximum(low_p, np.log(np.where(b > 0.0, b, 1.0)) / nn), low_p)
        high_p = np.log(np.maximum(np.power(2.0 * np.maximum(b, 0.0), 1.0 / nn), np.power(2.0 * qq, 1.0 / (nn + 1.0))))
        negb = np.where(b < 0.0, -b, 1.0)
        low_n = np.log(np.minimum(np.power(0.5 * qq, 1.0 / (nn + 1.0)), 0.5 * qq / negb))
        high_n = np.minimum(np.log(qq) / (nn + 1.0), np.log(qq / negb))
        low = np.where(pos, low_p, low_n)
        high = np.where(pos, high_p, high_n)
        y = 0.5 * (low + high)
        result = np.empty_like(y)
        index = np.arange(y.size)
        for _ in range(200):
            arg = b * np.exp(y) + qq
            ok = arg > 0.0
            value = np.where(ok, (nn + 1.0) * y - np.log(np.where(ok, arg, 1.0)), np.inf)
            above = value > 0.0
            high = np.where(above, y, high)
            low = np.where(above, low, y)
            nxt = 0.5 * (low + high)
            newton = y - value / ((nn + 1.0) - b * np.exp(y) / np.where(ok, arg, 1.0))
            nxt = np.where(np.isfinite(value) & (newton > low) & (newton < high), newton, nxt)
            converged = (np.abs(nxt - y) <= 1e-15 * np.maximum(1.0, np.abs(y))) | (high - low <= 1e-15)
            result[index[converged]] = nxt[converged]
            keep = ~converged
            if not keep.any():
                break
            index, y, low, high, b, qq, nn = index[keep], nxt[keep], low[keep], high[keep], b[keep], qq[keep], nn[keep]
        else:
            result[index] = y
        y = result
    out[active] = np.exp(y)
    return out


class SourceTable:
    """The cumulative breaking-source integral J on the reference's source grid."""

    def __init__(self, spectrum):
        step = math.log(10.0) / SOURCE_STEPS_PER_DECADE
        start = math.log(K_LO)
        count = 2 * SOURCE_STEPS_PER_DECADE + 1
        self.step, self.start = step, start
        k = np.exp(start + np.arange(count) * step)
        phi = -math.pi + (np.arange(SOURCE_ANGLES) + 0.5) * 2.0 * math.pi / SOURCE_ANGLES
        self.cumulative = np.zeros(count)
        half = SOURCE_STEPS_PER_DECADE  # nodes 0..half have k_m <= k_lo: no source
        for block in (np.arange(0, half + 1), np.arange(half + 1, count)):
            kk = k[block][:, None]
            if block[0] == 0:
                source = np.zeros((len(block), 1))
            else:
                jm = self.cumulative[block - half][:, None]
                source = (SOURCE_SHAPE * np.exp(-kd.wrap_angle(phi[None, :]) ** 2) * SOURCE_LEVEL
                          / kd.angular_frequency(kk) * jm)
            a = spectrum.alpha(kk)
            n = 1.0 / kd.inverse_n(kk)
            b_r = a * solve_balance(spectrum.effective_growth(kk, phi[None, :]), source / a, n)
            integrand = kd.angular_frequency(k[block]) * np.sum(0.5 * (b_r / a) ** (n + 1.0), axis=1) \
                * 2.0 * math.pi / SOURCE_ANGLES
            for idx, node in enumerate(block):
                if node == 0:
                    self.cumulative[0] = 0.0
                    previous = integrand[0]
                    continue
                self.cumulative[node] = self.cumulative[node - 1] + 0.5 * step * (previous + integrand[idx])
                previous = integrand[idx]

    def integral(self, k):
        """J(k), Catmull-Rom on the uniform ln k table (0 below k_lo, constant above k_wb)."""
        k = np.asarray(k, float)
        last = len(self.cumulative) - 1
        with np.errstate(divide="ignore"):
            u = (np.log(np.where(k > 0, k, 1e-300)) - self.start) / self.step
        i = np.clip(np.floor(u).astype(int), 0, last)
        t = u - i
        at = lambda j: self.cumulative[np.clip(j, 0, last)]
        p0, p1, p2, p3 = at(i - 1), at(i), at(i + 1), at(i + 2)
        value = p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
        return np.where(~(u > 0.0), 0.0, np.where(u >= last, self.cumulative[-1], value))


@functools.lru_cache(maxsize=64)
def clean_source(speed_mps: float):
    """The clean wind's J (shared per U10)."""
    wind = kd.wind_from_speed(speed_mps)
    if wind.speed_mps <= 0.0:
        return None
    return SourceTable(DampedSpectrum(wind, 0.0, source=False))


class DampedSpectrum(kd.ShortWaveSpectrum):
    """B_K with beta_nu = C_beta (u*/c)^2 exp(-dphi^2) - 4 nu k^2 D(k; E) / omega, and
    (CLEAN_SEA) the clean wind's breaking source I_sw in the balance of KHCC eq. (13).

    With E = 0 the growth rate is the parent's term for term."""

    def __init__(self, wind, modulus_n_m: float, theta_rad: float = 0.0, source=True):
        super().__init__(wind)
        self.modulus = float(modulus_n_m)
        self.theta = float(theta_rad)
        self.source = None
        if CLEAN_SEA and source and wind.speed_mps > 0.0:
            self.source = clean_source(float(wind.speed_mps)) if source is True else source

    def effective_growth(self, k_rad_m, phi_rad):
        if self.modulus == 0.0:
            return super().effective_growth(k_rad_m, phi_rad)
        k = np.asarray(k_rad_m, dtype=float)
        wind_term = self.growth_parameter(k) * (self.wind.friction_velocity_mps / kd.phase_speed(k)) ** 2
        viscous = (4.0 * kd.WATER_KINEMATIC_VISCOSITY_M2_S * k ** 2 / kd.angular_frequency(k)
                   * damping_ratio(k, self.modulus, self.theta))
        return (wind_term - viscous) * np.exp(-kd.wrap_angle(np.asarray(phi_rad, dtype=float)) ** 2)

    def breaking_source(self, k_rad_m, phi_rad):
        """I_sw(k, phi) = N exp(-dphi^2) c_b omega^-1 J(k_m) of the clean wind."""
        if self.source is None:
            return 0.0
        k = np.asarray(k_rad_m, dtype=float)
        level = SOURCE_LEVEL / kd.angular_frequency(k) * self.source.integral(np.minimum(SOURCE_RATIO * k, K_WB))
        return SOURCE_SHAPE * np.exp(-kd.wrap_angle(np.asarray(phi_rad, dtype=float)) ** 2) * level

    def regular(self, k_rad_m, phi_rad):
        """B_r: the balance root with I_sw only."""
        k = np.asarray(k_rad_m, dtype=float)
        a = self.alpha(k)
        return a * solve_balance(self.effective_growth(k, phi_rad), self.breaking_source(k, phi_rad) / a,
                                 1.0 / kd.inverse_n(k))

    def parasitic_source(self, k_rad_m, phi_rad):
        """I_pc(k) = beta_nu+(k_g) B_r(k_g) phi(k/k_gamma) (B_r with I_sw under CLEAN_SEA);
        with breaking suppression: times D_b(k_g)^(2/3) (H16 eq. 25)."""
        if self.source is None:
            base = super().parasitic_source(k_rad_m, phi_rad)
        else:
            k = np.asarray(k_rad_m, dtype=float)
            generating = kd.K_GAMMA_RAD_M ** 2 / k
            beta = np.maximum(self.effective_growth(generating, phi_rad), 0.0)
            base = beta * self.regular(generating, phi_rad) * kd.capillary_filter(k / kd.K_GAMMA_RAD_M)
        if self.modulus == 0.0 or not BREAKING_SUPPRESSION:
            return base
        k = np.asarray(k_rad_m, dtype=float)
        return base * breaking_suppression(kd.K_GAMMA_RAD_M ** 2 / k, self.modulus) ** (2.0 / 3.0)

    def saturation(self, k_rad_m, phi_rad):
        if self.source is None:
            return super().saturation(k_rad_m, phi_rad)
        k = np.asarray(k_rad_m, dtype=float)
        a = self.alpha(k)
        sources = self.breaking_source(k, phi_rad) + self.parasitic_source(k, phi_rad)
        return a * solve_balance(self.effective_growth(k, phi_rad), sources / a, 1.0 / kd.inverse_n(k))

    @functools.cached_property
    def breakpoints(self):
        """The beta_nu roots, their parasitic images and (CLEAN_SEA) the source onsets root/0.1,
        10 k_lo and 10 k_wb; damped spectra add the clean spectrum's."""
        base = list(super().breakpoints)
        if self.source is None:
            return tuple(base)
        k = np.logspace(-3.0, 5.0, 8001)
        sign = np.sign(self.effective_growth(k, 0.0))
        roots = [math.sqrt(k[i] * k[i + 1]) for i in np.nonzero(sign[:-1] != sign[1:])[0]]
        extra = [r / SOURCE_RATIO for r in roots] + [K_LO / SOURCE_RATIO, K_WB / SOURCE_RATIO]
        if self.modulus != 0.0:
            extra += list(spectrum_for(self.wind.speed_mps, 0.0).breakpoints)
        return tuple(sorted(set(base + extra)))


# --- the film's reduction of wind input -----------------------------------------------------

# C_TAU is set by the scripts (configure); 0 makes the reduction inactive.
C_TAU = 0.0


def set_c_tau(value: float) -> None:
    """Process-pool initializer and script setter for c_tau."""
    global C_TAU
    C_TAU = float(value)


@functools.lru_cache(maxsize=4096)
def wave_stress(speed_mps: float, modulus_n_m: float, tolerance: float = 1e-4) -> float:
    """W(E) = (rho_w/rho_a) int int C_beta(k; u*, z0) exp(-dphi^2) cos(phi) B_K(k, phi; E) dphi dk/k
    with the damped spectrum at the clean u* and z0 (one pass, not iterated), over the
    port's k range where C_beta > 0 and B_K > 0; panels doubled until the change <= tolerance."""
    wind = kd.wind_from_speed(speed_mps)
    spectrum = kd.ShortWaveSpectrum(wind) if modulus_n_m == 0.0 else DampedSpectrum(wind, modulus_n_m)
    ratio = 1.0 / kd.AIR_WATER_DENSITY_RATIO

    def integral(panels):
        grid = split_polar_grid(kd.K_LOWER_RAD_M, kd.K_UPPER_RAD_M, spectrum.breakpoints, panels=panels)
        growth = spectrum.growth_parameter(grid.k)
        b = spectrum.saturation(grid.k, grid.angle)
        integrand = np.where((growth > 0) & (b > 0),
                             growth * np.exp(-kd.wrap_angle(grid.angle) ** 2) * np.cos(grid.angle) * b, 0.0)
        return ratio * float(np.sum(grid.weight * integrand))

    panels, value = 200, integral(200)
    while True:
        finer = integral(2 * panels)
        if abs(finer - value) <= tolerance * abs(finer) or panels >= 6400:
            return finer
        panels, value = 2 * panels, finer


def friction_ratio(speed_mps: float, modulus_n_m: float, c_tau: float | None = None) -> float:
    """u*_f / u* = exp(-(c_tau/2) [W(0) - W(E)]); exactly 1 at E = 0 (branch, no W computed)."""
    c = C_TAU if c_tau is None else c_tau
    if modulus_n_m == 0.0 or c == 0.0:
        return 1.0
    return math.exp(-0.5 * c * (wave_stress(speed_mps, 0.0) - wave_stress(speed_mps, modulus_n_m)))


def film_wind(speed_mps: float, modulus_n_m: float, ratio: float | None = None):
    """The wind of the slick's short-wave spectrum: U10 unchanged, u*_f and z0(u*_f). E = 0
    returns the clean wind object unchanged."""
    wind = kd.wind_from_speed(speed_mps)
    if modulus_n_m == 0.0:
        return wind
    r = friction_ratio(speed_mps, modulus_n_m) if ratio is None else ratio
    if r == 1.0:
        return wind
    friction = wind.friction_velocity_mps * r
    return kd.Wind(speed_mps, friction, kd.roughness_length(friction))


def spectrum_for(speed_mps: float, modulus_n_m: float, ratio: float | None = None):
    """The slick spectrum: the reduced u*_f, then Marangoni damping. E = 0 is the clean spectrum
    (bit-identical, C3). ratio overrides u*_f/u* (the production per-patch read from the E
    axis)."""
    if modulus_n_m == 0.0:
        return DampedSpectrum(kd.wind_from_speed(speed_mps), 0.0)
    return DampedSpectrum(film_wind(speed_mps, modulus_n_m, ratio), modulus_n_m)


def breaking_statistics(spectrum, k_upper: float, panels: int = 50, nodes: bool = False):
    """q_T and <cos>_Lambda of kudryavtsev.breaking_fraction / breaker_mean_cosine, on the given
    (possibly damped) spectrum (the port's cache is keyed by wind only). With nodes=True also the
    per-k sums L_k = sum over phi of Lambda w and the node wavenumbers k_i."""
    grid = split_polar_grid(kd.BREAKER_LOWER_RATIO * k_upper, k_upper, spectrum.breakpoints, panels=panels)
    b = spectrum.saturation(grid.k, grid.angle)
    n = 1.0 / kd.inverse_n(grid.k)
    lengths = 0.5 * (b / spectrum.alpha(grid.k)) ** (n + 1.0) * grid.weight
    total = float(np.sum(lengths))
    q_t = kd.BREAKING_CQ * total
    mean_cosine = float(np.sum(lengths * np.cos(grid.angle)) / total) if total > 0 else 0.0
    if not nodes:
        return q_t, mean_cosine
    return q_t, mean_cosine, grid.k[:, 0], lengths.sum(axis=1), (lengths * np.cos(grid.angle)).sum(axis=1)


@dataclass
class BandState:
    """Per (U10, E, band): the spectrum, tilt slopes over k < k_r/4 (B_K only, as the port's
    reference tables), the breaking fraction q = q_T and the breakers' mean cosine."""
    spectrum: object
    k_radar: float
    up: float
    cross: float
    q: float
    mean_cosine: float
    breaker_g: object = None   # D_b(k_i)^(2/3) per breaker node k_i (None: unsuppressed)
    breaker_l: object = None   # sum over phi of Lambda w at k_i
    breaking_scale: float = 1.0  # clean sea: K of the band and sea state (q = K q_T)


def band_state(speed_mps: float, modulus_n_m: float, band: str, q_variant: str = "q_T",
               k_radar: float | None = None) -> BandState:
    """band names X or C; k_radar overrides the band's radar wavenumber (other frequencies)."""
    spectrum = spectrum_for(speed_mps, modulus_n_m)
    return band_state_from(spectrum, band, q_variant, k_radar)


def band_state_from(spectrum, band: str, q_variant: str = "q_T", k_radar: float | None = None) -> BandState:
    k_radar = radar_wavenumber_rad_m(band) if k_radar is None else k_radar
    tilt = spectrum.slope_variances(kd.K_LOWER_RAD_M, kd.tilt_wavenumber(k_radar))
    modulus = getattr(spectrum, "modulus", 0.0)
    scale = breaking_level(band, spectrum.wind.speed_mps) if CLEAN_SEA and spectrum.wind.speed_mps > 0.0 else 1.0
    if BREAKING_SUPPRESSION and modulus > 0.0:
        # Suppressed: q_f = c_q sum g_i Lambda_i w_i, <cos>_f weighted by g_i (q_T convention).
        _, _, k_nodes, l_sum, c_sum = breaking_statistics(spectrum, kd.breaking_wavenumber_limit(k_radar), nodes=True)
        g = breaking_suppression(k_nodes, modulus) ** (2.0 / 3.0)
        weighted = float(np.sum(g * l_sum))
        q_t = kd.BREAKING_CQ * weighted
        cosine = float(np.sum(g * c_sum) / weighted) if weighted > 0 else 0.0
        q = scale * (q_t if q_variant == "q_T" else kd.breaking_fraction_scale() * q_t)
        return BandState(spectrum, k_radar, tilt["up"], tilt["cross"], q, cosine, g, l_sum, scale)
    q_t, cosine = breaking_statistics(spectrum, kd.breaking_wavenumber_limit(k_radar))
    q = q_t if q_variant == "q_T" else kd.breaking_fraction_scale() * q_t
    if scale != 1.0:
        q = scale * q
    return BandState(spectrum, k_radar, tilt["up"], tilt["cross"], q, cosine, breaking_scale=scale)


def suppressed_breaker_term(state: BandState, theta: float, phi_h: float) -> float:
    """Suppressed breakers: (q sigma_wb)_f = c_q sum_i g_i L_i sigma_wb0(theta; g_i s_wb^2)
    [1 + M_wb(theta; g_i s_wb^2) theta_wb <cos>_f cos(phi_h)] (KHCC eqs. 55, 60 with s_i^2)."""
    s2 = state.breaker_g * kd.BREAKER_MSS
    tangent, secant2 = math.tan(theta), 1.0 / math.cos(theta) ** 2
    specular = secant2 ** 2 * np.exp(-tangent ** 2 / s2)
    sigma_wb0 = (specular + kd.BREAKER_SIDE_EPSILON) / s2
    slope = specular * tangent * (4.0 - 2.0 * secant2 / s2) / (specular + kd.BREAKER_SIDE_EPSILON)
    azimuth = 1.0 + slope * kd.BREAKER_TILT_RAD * state.mean_cosine * math.cos(phi_h)
    return float(state.breaking_scale * kd.BREAKING_CQ * np.sum(state.breaker_g * state.breaker_l * sigma_wb0 * azimuth))


COMPONENTS = ("bragg", "specular", "breaking", "total")


BRAGG_TILT_FORM = "two_point"


def bragg_with_factor(spectrum, k_radar, incidence_rad, phi_h, pol, in_plane, factor=None, form=None):
    """The two-scale Bragg term sigma_br = sigma_br0 m (1 + g s_i^2) of KHCC eqs. (31)-(32), where m
    is an optional coefficient multiplier of the local incidence (the bubble rules).

    form "port": g from a central difference with step 1e-3 rad, as kudryavtsev.py.
    form "two_point" (the study's default): g from the central difference
    with step s_i, which makes eq. (31) the two-node Gauss-Hermite tilt average
    [sigma_br0(theta + s_i) + sigma_br0(theta - s_i)] / 2. Both agree to second order where
    sigma_br0 is smooth; the port's form fails where the damping moves the viscous cutoff
    k_0 (B_K ~ (k_0 - k)^(1/n)) across k_B: there g s_i^2 jumps to large positive or negative
    values (sigma spikes and negative sigma). The two-point form stays continuous and
    non-negative."""
    def pure(theta):
        value = kd.sigma0_bragg_pure(spectrum, k_radar, theta, phi_h, pol)
        return value * (factor(theta) if factor is not None else 1.0)
    form = form or BRAGG_TILT_FORM
    if form == "two_point":
        step = math.sqrt(in_plane)
        if step == 0.0:
            return pure(incidence_rad)
        return 0.5 * (pure(incidence_rad + step) + pure(incidence_rad - step))
    center = pure(incidence_rad)
    if center == 0.0:
        return 0.0
    step = 1e-3
    second = (pure(incidence_rad + step) - 2.0 * center + pure(incidence_rad - step)) / step ** 2
    return center * (1.0 + second / (2.0 * center) * in_plane)


def sigma0(state: BandState, incidence_deg: float, look: str, pol: str, form=None) -> dict:
    """The KHCC composite (J05 eq. 1) as the port's sigma0_components, returned as the effective
    linear components: Bragg (1 - q), specular (1 - q), breaking q, and the total."""
    theta = math.radians(incidence_deg)
    phi_h = LOOKS[look] if isinstance(look, str) else float(look)
    in_plane, cross = kd.project_slope_variances(state.up, state.cross, phi_h)
    bragg = bragg_with_factor(state.spectrum, state.k_radar, theta, phi_h, pol, in_plane, form=form)
    specular = kd.sigma0_specular(theta, in_plane, cross)
    q = state.q
    if state.breaker_g is not None:
        breaking = suppressed_breaker_term(state, theta, phi_h)
    else:
        breaking = float(kd.sigma0_breaker_azimuthal(theta, phi_h, state.mean_cosine)) * q
    out = {"bragg": bragg * (1.0 - q), "specular": specular * (1.0 - q), "breaking": breaking}
    out["total"] = out["bragg"] + out["specular"] + out["breaking"]
    return out


def sigma0_grid(speed_mps: float, modulus_n_m: float, bands=BANDS, incidences=INCIDENCES_DEG,
                looks=tuple(LOOKS), pols=POLS, q_variant="q_T") -> np.ndarray:
    """Array [band][incidence][look][pol][component] of linear sigma0."""
    out = np.zeros((len(bands), len(incidences), len(looks), len(pols), len(COMPONENTS)))
    for b, band in enumerate(bands):
        state = band_state(speed_mps, modulus_n_m, band, q_variant)
        for i, inc in enumerate(incidences):
            for j, look in enumerate(looks):
                for p, pol in enumerate(pols):
                    values = sigma0(state, inc, look, pol)
                    out[b, i, j, p] = [values[c] for c in COMPONENTS]
    return out


def db(ratio):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(ratio)


def bragg_contrast_db(speed_mps: float, modulus_n_m, band: str, incidence_deg: float = 30.0):
    """10 log10(B_K,clean / B_K,damped) at the band's Bragg wavenumber along the wind (phi = 0, as
    production's fade_horizon) (T_D). Without I_sw the ratio does not depend on
    direction where the parasitic source is zero (k_B < 1.5 k_gamma); with I_sw it does."""
    k_bragg = 2.0 * radar_wavenumber_rad_m(band) * math.sin(math.radians(incidence_deg))
    assert k_bragg < kd.FILTER_LOW * kd.K_GAMMA_RAD_M
    clean = float(spectrum_for(speed_mps, 0.0).saturation(k_bragg, 0.0))
    damped = float(spectrum_for(speed_mps, float(modulus_n_m)).saturation(k_bragg, 0.0))
    if clean == damped:
        return 0.0
    if damped == 0.0:
        return math.inf
    return float(db(clean / damped))


# --- width law and contents (sections 3 and 6) ---------------------------------------------

@dataclass(frozen=True)
class WidthLaw:
    """sigma(a) = sqrt(sigma0^2 + 2 K a) + w_e a with sigma0 = s0 B, K = kK U B^2 / L,
    w_e = ke U B / L."""
    s0: float
    kappa_k: float
    kappa_e: float

    def parameters(self, length_m, beam_m, speed_mps):
        return (self.s0 * beam_m, self.kappa_k * speed_mps * beam_m ** 2 / length_m,
                self.kappa_e * speed_mps * beam_m / length_m)

    def sigma(self, age_s, length_m, beam_m, speed_mps):
        sigma0, diffusivity, entrainment = self.parameters(length_m, beam_m, speed_mps)
        a = np.asarray(age_s, dtype=float)
        return np.sqrt(sigma0 ** 2 + 2.0 * diffusivity * a) + entrainment * a


def sigma_general(age_s, sigma0, diffusivity, entrainment):
    a = np.asarray(age_s, dtype=float)
    return np.sqrt(sigma0 ** 2 + 2.0 * diffusivity * a) + entrainment * a


def bubble_content(age_s, m_b0, tau_b=TAU_B_S):
    return m_b0 * np.exp(-np.asarray(age_s, dtype=float) / tau_b)


def film_content(age_s, m_f0, yield_times_mb0, tau_f, tau_b=TAU_B_S):
    """M_f(a), the solution of the frozen ODE dM_f/da = -M_f/tau_f + Y_s M_b/tau_b, M_f(0) = M_f0
    (tau_f = inf: M_f0 + Y_s M_b0 (1 - e^(-a/tau_b)), which the general form gives exactly):

        M_f(a) = M_f0 e^(-a/tau_f) + Y_s M_b0 (e^(-a/tau_b) - e^(-a/tau_f)) / (tau_b/tau_f - 1)

    A closed form with the two exponentials of the exchange term swapped makes the deposited
    film negative for every tau_b != tau_f; its tau_b = tau_f limit, (a/tau_b) e^(-a/tau_b),
    belongs to the form used here (film_study.py checks this form against the ODE)."""
    a = np.asarray(age_s, dtype=float)
    if tau_b == tau_f:
        exchange = yield_times_mb0 * (a / tau_b) * np.exp(-a / tau_b)
    else:
        exchange = yield_times_mb0 * (np.exp(-a / tau_b) - np.exp(-a / tau_f)) / (tau_b / tau_f - 1.0)
    return m_f0 * np.exp(-a / tau_f) + exchange


def film_content_as_printed(age_s, m_f0, yield_times_mb0, tau_f, tau_b=TAU_B_S):
    """The closed form with the exchange exponentials swapped (for the report)."""
    a = np.asarray(age_s, dtype=float)
    return m_f0 * np.exp(-a / tau_f) + yield_times_mb0 * (np.exp(-a / tau_f) - np.exp(-a / tau_b)) / (tau_b / tau_f - 1.0)


FOAM_DECAY_CAP_S = 10.4  # CDS12's longest individual whitecap decay (O13)


def foam_decay_time(beam_m, emission_speed_mps):
    """tau_foam = min(2B / (U_w ln 10), 10.4 s) at the emission speed."""
    if emission_speed_mps <= 0.0:
        return FOAM_DECAY_CAP_S
    return min(2.0 * beam_m / (emission_speed_mps * math.log(10.0)), FOAM_DECAY_CAP_S)


CALIBRATION_RULE = "A-6"  # "A-6": peak rule below; "a1" selects the superseded a1 rule


def film_calibration(width: WidthLaw, length_m, beam_m, speed_mps, tau_f, x0=X0_FILM, phi_s=PHI_S,
                     tau_b=TAU_B_S):
    """The peak rule (or the superseded a1 rule when CALIBRATION_RULE is "a1"): M_f0 and Y_s M_b0
    such that the maximum over age of the straight-track peak Gamma (slender form) is
    x0 Gamma_inf, with Y_s M_b0 / (M_f0 + Y_s M_b0) = phi_s. Given tau_f the shape is fixed, so
    the scale is closed-form; tau_f itself is solved outside (params)."""
    if CALIBRATION_RULE == "a1":
        return film_calibration_a1(width, length_m, beam_m, speed_mps, tau_f, x0, phi_s, tau_b)
    return dict(_calibration(width, float(length_m), float(beam_m), float(speed_mps), float(tau_f), float(x0),
                             float(phi_s), float(tau_b)))


def film_calibration_a1(width, length_m, beam_m, speed_mps, tau_f, x0=X0_FILM, phi_s=PHI_S, tau_b=TAU_B_S):
    """The superseded rule: M_f(a1) = x0 Gamma_inf sqrt(2 pi) sigma(a1), a1 = L/U, with the share
    phi_s of M_f(a1) from the exchange term."""
    a1 = length_m / speed_mps
    target = x0 * GAMMA_INF_MOL_M2 * math.sqrt(2.0 * math.pi) * float(width.sigma(a1, length_m, beam_m, speed_mps))
    m_f0 = (1.0 - phi_s) * target * math.exp(a1 / tau_f)
    unit = float(film_content(a1, 0.0, 1.0, tau_f, tau_b))
    return {"a1_s": a1, "target_mol_m": target, "m_f0_mol_m": m_f0,
            "yield_times_mb0_mol_m": phi_s * target / unit if phi_s > 0 else 0.0}


@functools.lru_cache(maxsize=4096)
def _calibration(width, length_m, beam_m, speed_mps, tau_f, x0, phi_s, tau_b):
    from scipy.optimize import minimize_scalar

    def shape(a):
        m = film_content(a, 1.0 - phi_s, phi_s, tau_f, tau_b)
        return m / (math.sqrt(2.0 * math.pi) * width.sigma(a, length_m, beam_m, speed_mps))

    horizon = 50.0 * (max(tau_f, tau_b) if math.isfinite(tau_f) else tau_b * 20.0)  # tau_f = inf
    ages = np.concatenate([[0.0], np.logspace(-3.0, math.log10(horizon), 6001)])
    values = shape(ages)
    i = int(np.argmax(values))
    peak_age, peak = float(ages[i]), float(values[i])
    if 0 < i < len(ages) - 1:
        fit = minimize_scalar(lambda a: -float(shape(a)), bounds=(ages[i - 1], ages[i + 1]), method="bounded",
                              options={"xatol": 1e-10 * ages[i + 1]})
        if -fit.fun > peak:
            peak_age, peak = float(fit.x), float(-fit.fun)
    scale = x0 * GAMMA_INF_MOL_M2 / peak
    return (("a1_s", length_m / speed_mps), ("a_peak_s", peak_age), ("target_mol_m", x0 * GAMMA_INF_MOL_M2),
            ("m_f0_mol_m", scale * (1.0 - phi_s)), ("yield_times_mb0_mol_m", scale * phi_s))


def peak_film(age_s, width: WidthLaw, length_m, beam_m, speed_mps, tau_f, **kwargs):
    """The straight-track centerline Gamma by the slender form A2."""
    cal = film_calibration(width, length_m, beam_m, speed_mps, tau_f, **kwargs)
    m = film_content(age_s, cal["m_f0_mol_m"], cal["yield_times_mb0_mol_m"], tau_f)
    return m / (math.sqrt(2.0 * math.pi) * width.sigma(age_s, length_m, beam_m, speed_mps))


# --- outputs ------------------------------------------------------------------------------

def run_directory(name: str) -> Path:
    path = OUTPUT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_result(run_dir: Path, stem: str) -> dict:
    path = run_dir / f"{stem}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run {stem} first (run_film.sh orders them)")
    return json.loads(path.read_text())


def write_csv(path: Path, header: list[str], rows) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; use a new run directory")
    lines = [",".join(header)] + [",".join(f"{v:.9g}" if isinstance(v, float) else str(v) for v in row)
                                  for row in rows]
    path.write_text("\n".join(lines) + "\n")
