# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Transcription checks of the film-study formulas (not study results).
import numpy as np

g = 9.80665; rho = 1025.0; nu = 1.0e-6; gam = 7.4e-5
eta = rho * nu
def y(k, E, theta=0.0):
    w = np.sqrt(g * k + gam * k**3)
    X = E * k**2 / np.sqrt(2.0 * eta * rho * w**3)
    Y = E * k / (4.0 * eta * w)
    c, s = np.cos(theta), np.sin(theta)
    return (1 + X * (c - s) + X * Y - Y * s) / (1 + 2 * X * (c - s) + 2 * X**2)
k = np.array([10.0, 30.0, 100.0, 200.0, 400.0])
for E in [1e-3, 5e-3, 1e-2, 2.5e-2, 1e-1, 1.0, 1e3]:
    print("E", E, "y", np.round(y(k, E), 3))
w = np.sqrt(g * k + gam * k**3)
print("inextensible limit sqrt(2w/nu)/(8k):", np.round(np.sqrt(2 * w / nu) / (8 * k), 3))
f = np.sqrt(g * k + gam * k**3) / (2 * np.pi)
print("f (Hz) at k:", np.round(f, 2))
R = 8.314462618; T = 288.15; NA = 6.02214076e23
G_inf = 1.0 / (NA * 0.20e-18)
print("Gamma_inf mol/m2", G_inf, "RT Gamma_inf mN/m", 1e3 * R * T * G_inf)
print("cusp deg", np.degrees(np.arctan(1 / (2 * np.sqrt(2)))), "cusp wave dir deg", np.degrees(np.arctan(1 / np.sqrt(2))))
def mg(eh, ei, f):
    return eh * (1 + 2 * f * (ei - eh) / (ei + 2 * eh)) / (1 - f * (ei - eh) / (ei + 2 * eh))
eps = 60.0 - 35.0j
for b in [1e-3, 1e-2, 0.1, 0.3]:
    e = mg(eps, 1.0, b)
    print("beta", b, "eps_eff", np.round(e, 4), "first-order", np.round(eps * (1 - 1.5 * b * (eps - 1) / (eps + 0.5)), 4))
