# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Diagnosis of the elasticity-axis failure (KHCC model with film damping, before the u*_f/u*
# plane). Hypothesis: the failure near E ~ 1.5 N/m at U10 7 m/s is the opening of a new zero band of
# the damped growth rate beta_nu(k; E) inside the tilt/specular band k < d k_r, where
# B_K = alpha beta^(1/n) has an infinite-slope zero. Finds E_c(U10) where the band opens.
# Diagnostic only, not a study result.
import os as _os
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[7]
import math
import sys

import numpy as np

sys.path.insert(0, str(_ROOT / "examples/simulation/scenarios/maritime/sea-clutter-sar/study"))
import kudryavtsev as kh

RHO, NU, GAM = 1025.0, 1.0e-6, 7.4e-5
def y(k, E):
    om = np.sqrt(9.80665 * k + GAM * k**3); eta = RHO * NU
    X = E * k**2 / np.sqrt(2 * eta * RHO * om**3); Y = E * k / (4 * eta * om)
    return (1 + X + X * Y) / (1 + 2 * X + 2 * X**2)
def beta(spec, k, E):
    om = kh.angular_frequency(k)
    wind = spec.growth_parameter(k) * (spec.wind.friction_velocity_mps / kh.phase_speed(k))**2
    return wind - 4 * NU * k**2 * y(k, E) / om
k_r = 2 * math.pi * 9.65e9 / 299792458.0
k_d = kh.TILT_DIVIDING * k_r
k = np.logspace(-1.5, 3.5, 20000)
for U in (5.0, 7.0, 10.0):
    spec = kh.ShortWaveSpectrum(kh.wind_from_speed(U))
    print(f"U10 {U}: k_d {k_d:.1f}")
    for E in (0.0, 0.01, 0.05, 0.1, 0.3, 0.6, 1.0, 1.3, 1.47, 1.55, 1.61, 1.8, 1.97):
        b = beta(spec, k, E)
        sc = np.nonzero(np.diff(np.sign(b)) != 0)[0]
        zs = ", ".join(f"{k[i]:.2f}" for i in sc)
        print(f"   E {E:6.3f}  zero crossings of beta_nu at k = [{zs}]")
