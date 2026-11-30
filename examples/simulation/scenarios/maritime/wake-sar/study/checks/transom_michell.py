# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Transom reference: Michell's wave resistance of the parabolic Wigley truncated at a
# transom, in closed form in x and z (lambda by quadrature, as michell_check.py). Two independent forms:
#   derivative form:  I + iJ = int int dY/dx e^{lam^2 k0 z} e^{i lam k0 x} dx dz, with the step Y_T(z) delta(x - x_T)
#   Y form:           I + iJ = -i lam k0 int int Y e^{lam^2 k0 z} e^{i lam k0 x} dx dz      (integration by parts)
# They must agree to 1e-10 (checks the boundary term's sign and placement). Values are reference data for
# the exact-jump transom check T1, computed from closed forms only.
import json
import sys

import numpy as np

G, RHO = 9.80665, 1025.0
L, B, T = 100.0, 10.0, 6.25          # parent parabolic Wigley (w0_common), full scale
XT = -L / 4                           # transom station: hull is x in [XT, L/2], Y = 0 aft of XT
def poly_exp(p, a, x0, x1):
    """int_{x0}^{x1} p(x) e^{i a x} dx, p a numpy poly1d, closed form."""
    def anti(x):
        s, q, n = 0j, p, 0
        while True:
            s += (-1) ** n * q(x) / (1j * a) ** (n + 1)
            q = q.deriv(); n += 1
            if q.order == 0 and q.coeffs[0] == 0 or n > p.order:
                break
        return np.exp(1j * a * x) * s
    return anti(x1) - anti(x0)
X = np.poly1d([-4.0 / L**2, 0.0, 1.0])            # 1 - (2x/L)^2
def Iz(b):
    e = np.exp(-b * T)
    i0 = (1 - e) / b
    i2 = 2 / b**3 - e * (T**2 / b + 2 * T / b**2 + 2 / b**3)
    return i0 - i2 / T**2
def H_deriv(lam, k0, x0):
    a = lam * k0
    step = X(x0) * np.exp(1j * a * x0) if x0 > -L / 2 else 0.0
    return (B / 2) * Iz(lam**2 * k0) * (step + poly_exp(X.deriv(), a, x0, L / 2))
def H_yform(lam, k0, x0):
    a = lam * k0
    return (B / 2) * Iz(lam**2 * k0) * (-1j * a) * poly_exp(X, a, x0, L / 2)
def R(U, x0, form):
    k0 = G / U**2
    u = np.linspace(0.0, np.arccosh(4000.0), 200001)
    lam = np.cosh(u)
    h = np.array([form(l, k0, x0) for l in lam]) if False else form(lam, k0, x0)
    return 4 * RHO * G**2 / (np.pi * U**2) * np.trapezoid(np.abs(h)**2 * lam**2, u)
def wetted(x0):
    x, wx = np.polynomial.legendre.leggauss(400); z, wz = np.polynomial.legendre.leggauss(400)
    x = x0 + (x + 1) * (L / 2 - x0) / 2; wx = wx * (L / 2 - x0) / 2; z = -(z + 1) * T / 2; wz = wz * T / 2
    Xg, Zg = np.meshgrid(x, z, indexing="ij")
    fx = (B / 2) * (-8 * Xg / L**2) * (1 - Zg**2 / T**2); fz = (B / 2) * (1 - 4 * Xg**2 / L**2) * (-2 * Zg / T**2)
    return 2 * np.einsum("i,j,ij->", wx, wz, np.sqrt(1 + fx**2 + fz**2))
# vectorize poly_exp over lam arrays
_pe = poly_exp
def poly_exp(p, a, x0, x1):
    return _pe(p, np.asarray(a, dtype=complex), x0, x1)
def exp_int(c, x0, x1):
    """int_{x0}^{x1} e^{i c x} dx for real c (array), stable at c = 0."""
    d = x1 - x0
    return np.exp(1j * c * 0.5 * (x0 + x1)) * d * np.sinc(c * d / (2 * np.pi))
def closure_int(a, x0, ell):
    """int_{x0-ell}^{x0} w((x0-x)/ell) e^{i a x} dx, w(s) = (1 + cos(pi s))/2."""
    q = np.pi / ell
    # cos(q (x0 - x)) = (e^{i q x0} e^{-i q x} + e^{-i q x0} e^{i q x}) / 2
    return 0.5 * exp_int(a, x0 - ell, x0) + 0.25 * (np.exp(1j * q * x0) * exp_int(a - q, x0 - ell, x0)
                                                   + np.exp(-1j * q * x0) * exp_int(a + q, x0 - ell, x0))
def make_closure(ell):
    def H(lam, k0, x0):
        a = lam * k0
        return (B / 2) * Iz(lam**2 * k0) * (-1j * a) * (poly_exp(X, a, x0, L / 2) + X(x0) * closure_int(a, x0, ell))
    return H
def make_closure_deriv(ell, n=4000):
    # independent check of closure_int: Gauss-Legendre quadrature of the derivative form over the closure
    xg, wg = np.polynomial.legendre.leggauss(n)
    def H(lam, k0, x0):
        a = lam * k0
        xs = x0 - ell * (xg + 1) / 2; ws = wg * ell / 2
        s = (x0 - xs) / ell
        dw = -0.5 * np.pi * np.sin(np.pi * s) * (-1.0 / ell)   # d/dx of w((x0 - x)/ell)
        cl = (ws * X(x0) * dw) @ np.exp(1j * np.outer(xs, a))
        return (B / 2) * Iz(lam**2 * k0) * (cl + poly_exp(X.deriv(), a, x0, L / 2))
    return H
Lwl = L / 2 - XT
S = wetted(XT)
out = {"hull": "parabolic Wigley L 100 m, B 10 m, T 6.25 m, truncated at x_T = -25 m (transom); hull x in [-25, 50] m",
       "Y_T(z)": "0.75 (B/2)(1 - (z/T)^2), T_T = 6.25 m, B_T = 7.5 m, A_T = 31.25 m2",
       "S_sides_m2": S, "L_wl_m": Lwl, "rho": RHO, "g": G,
       "lambda_quadrature": "lambda = cosh u, u uniform on [0, arccosh 4000], 200001 trapezoid nodes",
       "cases": []}
worst = 0.0
for fn in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
    U = fn * np.sqrt(G * Lwl)
    r_d = R(U, XT, H_deriv); r_y = R(U, XT, H_yform)
    worst = max(worst, abs(r_d - r_y) / r_y)
    def H_nostep(lam, k0, x0):
        a = lam * k0
        return (B / 2) * Iz(lam**2 * k0) * poly_exp(X.deriv(), a, x0, L / 2)
    r_ns = R(U, XT, H_nostep)
    rec = {"Fn_wl": fn, "U_mps": U, "Fn_T": U / np.sqrt(G * T), "R_N": r_y, "Cw": r_y / (0.5 * RHO * U**2 * S),
           "R_without_step_term_N": r_ns}
    ell = 0.5 * np.pi * U**2 / G
    r_c = R(U, XT, make_closure(ell))
    rec["closure_length_m"] = ell
    rec["R_closure_N"] = r_c
    if fn in (0.30, 0.50):
        lam_t = np.cosh(np.linspace(0, np.arccosh(60.0), 7))
        k0 = G / U**2
        hc = make_closure(ell)(lam_t, k0, XT); hd = make_closure_deriv(ell)(lam_t, k0, XT)
        rec["closure_closed_vs_quadrature_max_rel"] = float(np.max(np.abs(hc - hd) / np.abs(hc)))
        print("   closure closed form vs Gauss quadrature:", rec["closure_closed_vs_quadrature_max_rel"])
    print(f"   closure ell = lambda/4 = {ell:.2f} m: R_closure/R_step {r_c/r_y:.3f}")
    out["cases"].append(rec)
    print(f"Fn_wl {fn:.2f} U {U:6.3f} Fn_T {rec['Fn_T']:.3f}  R {r_y:.6e} N  Cw {rec['Cw']:.5e}  "
          f"deriv-vs-Y {abs(r_d-r_y)/r_y:.1e}  R(no step term)/R {r_ns/r_y:.3f}")
print("max |R_deriv - R_Y|/R_Y =", worst, "(bound 1e-10)")
# parent (untruncated) sanity: must equal michell_check's parabolic Wigley at the same Fn on L
for fn in (0.25, 0.30):
    U = fn * np.sqrt(G * L)
    print(f"parent Fn_L {fn}: Cw {R(U, -L/2, H_yform)/(0.5*RHO*U**2*wetted(-L/2)):.4e}")
out["max_rel_diff_deriv_vs_Y"] = worst
json.dump(out, open(sys.argv[1], "w"), indent=1)
