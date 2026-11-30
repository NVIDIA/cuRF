# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Transcription check of Michell's integral (independent check): parabolic Wigley, L = 1.
import numpy as np

g = 9.80665; L = 1.0; B = 0.1; T = 0.0625
def J(lam, k0):
    a = lam * k0; b = lam**2 * k0
    # x-integral of f_x sin(a x): f_x = (B/2)(-8x/L^2)(1 - z^2/T^2)
    ix = 2.0 * (np.sin(a*L/2)/a**2 - (L/2)*np.cos(a*L/2)/a)
    # z-integral of (1 - z^2/T^2) exp(-b z), z in [0, T]
    e = np.exp(-b*T)
    i0 = (1 - e)/b
    i2 = (2 - e*(b*b*T*T + 2*b*T + 2))/b**3
    iz = i0 - i2/T**2
    return (B/2)*(-8/L**2)*ix*iz
def wetted():
    x, wx = np.polynomial.legendre.leggauss(400); z, wz = np.polynomial.legendre.leggauss(400)
    x = x*L/2; wx = wx*L/2; z = (z+1)*T/2; wz = wz*T/2
    X, Z = np.meshgrid(x, z, indexing='ij')
    fx = (B/2)*(-8*X/L**2)*(1 - Z**2/T**2); fz = (B/2)*(1 - 4*X**2/L**2)*(-2*Z/T**2)
    return 2*np.einsum('i,j,ij->', wx, wz, np.sqrt(1 + fx**2 + fz**2))
S = wetted()
u = np.linspace(0.0, np.arccosh(4000.0), 400001)
lam = np.cosh(u); du = u[1]-u[0]
for fn in [0.20, 0.25, 0.266, 0.30, 0.31, 0.32, 0.35, 0.39, 0.45, 0.50, 0.52, 0.60, 0.76, 0.89]:
    U = fn*np.sqrt(g*L); k0 = g/U**2
    integrand = J(lam, k0)**2 * np.cosh(u)**2
    I = np.trapezoid(integrand, dx=du)
    R = 4*g**2/(np.pi*U**2) * I   # rho = 1
    print(f"Fn {fn:5.3f}  Cw {R/(0.5*U**2*S):.4e}")
print("S/L^2", S)
