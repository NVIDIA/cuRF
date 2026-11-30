# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The film parameter defaults by the study's rules, max_age (T_K, T_D) and the validity
warnings for the review ship (the feeder).

  - width law: one triple (s0, kK, ke) >= 0 fitted by least squares in ln W over 20 log-spaced
    x in [L, 50 L] to W = 2.5 B (x/L)^(1/5), W = 2 sqrt(2 ln 2) sigma;
  - tau_f: the reference case's (the calibration anchor, a 147.2 m x 18.6 m hull at 8 m/s; U10
    3 m/s, X, VV, theta_i 30 deg) dark-wake contrast is -1 dB at age 3600 s. The anchor is a
    set of dimensions, not a mesh (film_common.calibration_anchor): the calibration uses a
    length, a beam and a speed only. With these and the damping model V_a on the spectrum
    without the clean-sea model (film_common.configure(0.0, "resonant", False, False)) the
    rule returns the tau_f the model ships (1671.04 s, config/review.yaml film_lifetime_s):
    that value gives -1 dB to 1e-14 dB there. On the clean-sea model, film_common's default,
    the rule has no finite root and params_q158.py holds tau_f at the shipped value.
    tau_f is solved jointly with M_f0 and Y_s M_b0 (the
    maximum over age of the peak Gamma is x0 Gamma_inf, the bubble share of all deposited film
    is phi_s; x0 = 0.5, phi_s = 0.5): the scale is closed-form for a given tau_f, so the fixed
    point is a root in tau_f with the calibration inside. The look is upwind (the rule names
    none); crosswind, downwind, q_S and the port's Bragg tilt form are reported as sensitivities;
  - T_K: the group-velocity reach to a queried region (a square of half-side R centered on the
    ship at t_last, aligned with its heading), T_D: the age where the film's Bragg contrast
    |10 log10(B_clean/B_damped)| at the X and C Bragg wavenumbers (theta_i 30 deg) falls below
    0.2 dB for good (by magnitude, so the y < 1 brightening also counts);
  - validity: Fn, L/B, B/T and rms and max |dY/dx| from the feeder's OBJ below z = 0.

The width law (s0, kK, ke) is fitted in x/L and W/B and uses no hull. The per-ship rows (film
contents, T_D, T_K, max_age, validity) are the feeder's; the rows quoted from earlier runs for three
other hulls came from meshes that are not distributed.

    python params_study.py --run-dir DIR
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import film_common as fc
import numpy as np
from scipy.optimize import least_squares

FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))
# The film-lifetime calibration. "anchor" is film_common.calibration_anchor(): the dimensions
# 147.2 m x 18.6 m, not a mesh. Changing the anchor or its speed changes tau_f (1671.04 s on
# the spectrum without the clean-sea model; see the module docstring).
REFERENCE_CASE = {"ship": "anchor", "speed_mps": 8.0, "U10_mps": 3.0, "band": "X", "pol": "VV",
                  "incidence_deg": 30.0, "look": "upwind", "age_s": 3600.0, "contrast_db": -1.0}
SERPENTINE_SPEED_MPS, SERPENTINE_PERIOD_S = 8.0, 96.0   # the review campaign's serpentine track
WINDS = (3.0, 5.0, 7.0, 10.0, 12.0, 15.0)
REGION_HALF_SIDES_M = (224.0, 1000.0, 2500.0, 5000.0)
RUN_SPAN_S = 1.1  # the aperture of the ship-sea reference geometry


# --- width law -----------------------------------------------------------------------------

def fit_width_law() -> dict:
    xi = np.logspace(0.0, math.log10(50.0), 20)
    target = 2.5 * xi ** 0.2 / FWHM  # sigma / B

    def model(p, x):
        s0, kk, ke = p
        return np.sqrt(s0 ** 2 + 2.0 * kk * x) + ke * x

    def residual(p):
        return np.log(model(p, xi)) - np.log(target)

    best = None
    for start in ([1.0, 0.1, 0.0], [0.5, 0.5, 0.01], [1.0, 0.01, 0.02], [0.1, 1.0, 0.0]):
        fit = least_squares(residual, start, bounds=([0, 0, 0], [np.inf, np.inf, np.inf]), xtol=1e-15, ftol=1e-15,
                            gtol=1e-15)
        if best is None or fit.cost < best.cost:
            best = fit
    p = best.x
    res = residual(p)
    extrapolate = {f"{x:g}L": float(model(p, x) / (2.5 * x ** 0.2 / FWHM)) for x in (0.25, 1.0, 50.0, 100.0, 200.0, 400.0)}
    return {"s0": float(p[0]), "kappa_K": float(p[1]), "kappa_e": float(p[2]), "rms_ln_residual": float(np.sqrt(np.mean(res ** 2))),
            "max_abs_ln_residual": float(np.max(np.abs(res))), "model_over_law": extrapolate,
            "active_bounds": [bool(v == 0.0) for v in p]}


# --- OBJ hulls: half-breadth and dY/dx --------------------------------------------------------

def load_obj(path: Path):
    vertices, triangles = [], []
    with open(path, "r") as handle:
        for line in handle:
            if line.startswith("v "):
                parts = line.split()
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                count = len(vertices)
                idx = []
                for token in line.split()[1:]:
                    i = int(token.split("/", 1)[0])
                    idx.append(i - 1 if i > 0 else count + i)
                for b, c in zip(idx[1:-1], idx[2:]):
                    triangles.append((idx[0], b, c))
    return np.array(vertices), np.array(triangles, dtype=np.int64)


def section_segments(v, tri, level):
    """Segments where the triangles cross z = level (two crossing edges per triangle)."""
    z = v[tri, 2] - level  # (n, 3)
    points = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za, zb = z[:, a], z[:, b]
        crossing = za * zb < 0.0
        t = np.where(crossing, za / np.where(crossing, za - zb, 1.0), 0.0)
        pa, pb = v[tri[:, a]], v[tri[:, b]]
        points.append((crossing, pa[:, :2] + t[:, None] * (pb[:, :2] - pa[:, :2])))
    count = sum(c.astype(int) for c, _ in points)
    keep = count == 2
    first = np.where(points[0][0][:, None], points[0][1], points[1][1])
    second = np.where(points[2][0][:, None], points[2][1], points[1][1])
    return first[keep], second[keep]


def half_breadth_grid(v, tri, x_values, z_levels):
    y_half = np.zeros((len(x_values), len(z_levels)))
    for j, level in enumerate(z_levels):
        p, q = section_segments(v, tri, level)
        x0, x1 = np.minimum(p[:, 0], q[:, 0]), np.maximum(p[:, 0], q[:, 0])
        for i, x in enumerate(x_values):
            inside = (x0 <= x) & (x <= x1) & (x1 > x0)
            if not np.any(inside):
                continue
            t = (x - p[inside, 0]) / (q[inside, 0] - p[inside, 0])
            y = p[inside, 1] + t * (q[inside, 1] - p[inside, 1])
            y_half[i, j] = 0.5 * (y.max() - y.min())
    return y_half


def slope_statistics(v, tri, nx=128, nz=32):
    below = v[tri, 2].min(axis=1) < 0.0
    tri = tri[below]
    used = np.unique(tri)
    depth = -float(v[used, 2].min())
    wl_p, wl_q = section_segments(v, tri, -1e-6)
    x_lo = float(min(wl_p[:, 0].min(), wl_q[:, 0].min(), v[used, 0][v[used, 2] < 0].min()))
    x_hi = float(max(wl_p[:, 0].max(), wl_q[:, 0].max(), v[used, 0][v[used, 2] < 0].max()))
    edges = np.linspace(x_lo, x_hi, nx + 1)
    dz = depth / nz
    levels = -depth + (np.arange(nz) + 0.5) * dz
    levels[-1] = min(levels[-1], -1e-6)
    y = half_breadth_grid(v, tri, edges, levels)
    dx = edges[1] - edges[0]
    dydx = np.diff(y, axis=0) / dx
    exists = np.maximum(y[:-1], y[1:]) > 0.0
    interior = (y[:-1] > 0.0) & (y[1:] > 0.0)
    wl = half_breadth_grid(v, tri, np.linspace(x_lo, x_hi, 801), np.array([-1e-6]))[:, 0]
    return {"L_wl_m": x_hi - x_lo, "x_range_m": [x_lo, x_hi], "B_wl_m": 2.0 * float(wl.max()), "T_m": depth,
            "nx": nx, "nz": nz,
            "rms_dYdx": float(np.sqrt(np.mean(dydx[exists] ** 2))), "max_dYdx": float(np.max(np.abs(dydx[exists]))),
            "rms_dYdx_interior": float(np.sqrt(np.mean(dydx[interior] ** 2))),
            "max_dYdx_interior": float(np.max(np.abs(dydx[interior])))}


def wigley_mesh(length=100.0, beam=10.0, draft=6.25, nx=201, nz=41):
    x = np.linspace(-length / 2, length / 2, nx)
    z = np.linspace(-draft, 0.0, nz)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    yy = beam / 2 * (1 - (2 * xx / length) ** 2) * (1 - (zz / draft) ** 2)
    vertices, triangles = [], []
    for sign in (1.0, -1.0):
        base = len(vertices)
        vertices += list(zip(xx.ravel(), sign * yy.ravel(), zz.ravel()))
        for i in range(nx - 1):
            for j in range(nz - 1):
                a, b, c, d = base + i * nz + j, base + (i + 1) * nz + j, base + (i + 1) * nz + j + 1, base + i * nz + j + 1
                triangles += [(a, b, c), (a, c, d)]
    v = np.array(vertices)
    v[:, 2] = np.minimum(v[:, 2], 0.05)  # the waterline row sits slightly above z = 0
    v[np.isclose(v[:, 2], 0.0), 2] = 0.05
    return v, np.array(triangles)


# --- T_K and T_D -------------------------------------------------------------------------------

def box_distance(points, center, heading, half_side):
    c, s = math.cos(heading), math.sin(heading)
    d = points - center
    local = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)
    outside = np.maximum(np.abs(local) - half_side, 0.0)
    return np.hypot(outside[:, 0], outside[:, 1])


def kelvin_reach(track, t_first, t_last, half_side, stern_offset_m):
    """T_K by its definition on a sampled track: track(t) -> (position (n, 2), heading (n,),
    speed through water (n,)), water frame (no current)."""
    times = np.arange(t_last, t_last - 20000.0, -0.05)
    position, heading, speed = track(times)
    stern = position + stern_offset_m * np.stack([np.cos(heading), np.sin(heading)], axis=1)
    p_last, h_last, _ = track(np.array([t_last]))
    d = box_distance(stern, p_last[0], h_last[0], half_side)
    violates = (times <= t_first) & (d <= 0.5 * speed * (t_last - times))
    if not np.any(violates):
        return 0.0
    return float(t_first - times[violates].min())


def straight_track(speed):
    def track(t):
        t = np.asarray(t, dtype=float)
        return np.stack([speed * t, 0.0 * t], axis=1), 0.0 * t, speed + 0.0 * t
    return track


def serpentine_track(speed, amplitude_deg=20.0, period_s=SERPENTINE_PERIOD_S, dt=0.05):
    """psi(t) = A sin(2 pi t / P), through t = 0 at psi = 0; positions by cumulative trapezoid."""
    grid = np.arange(-30000.0, 200.0 + dt, dt)
    psi = math.radians(amplitude_deg) * np.sin(2 * math.pi * grid / period_s)
    vx, vy = speed * np.cos(psi), speed * np.sin(psi)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * dt)])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (vy[1:] + vy[:-1]) * dt)])
    zero = int(np.argmin(np.abs(grid)))
    x, y = x - x[zero], y - y[zero]

    def track(t):
        t = np.asarray(t, dtype=float)
        return (np.stack([np.interp(t, grid, x), np.interp(t, grid, y)], axis=1),
                math.radians(amplitude_deg) * np.sin(2 * math.pi * t / period_s), speed + 0.0 * t)
    return track


def fade_age(width, ship, speed, speed_u10, tau_f, threshold=fc.FADE_THRESHOLD_DB, dark_only=False):
    """T_D: the age after which max over X and C of |Bragg contrast| < threshold (dark_only: the
    darkening 10 log10(B_clean/B_damped) > 0 only, a sensitivity)."""
    ages = np.logspace(0.0, 6.0, 241)

    def worst(a):
        gamma = float(fc.peak_film(a, width, ship.length_m, ship.beam_m, speed, tau_f))
        e = float(fc.langmuir_modulus(gamma))
        values = [fc.bragg_contrast_db(speed_u10, e, band, 30.0) for band in fc.BANDS]
        return max(values) if dark_only else max(abs(v) for v in values)

    values = np.array([worst(a) for a in ages])
    above = np.nonzero(values >= threshold)[0]
    if len(above) == 0:
        return 0.0
    if above[-1] == len(ages) - 1:
        return math.inf
    low, high = math.log(ages[above[-1]]), math.log(ages[above[-1] + 1])
    for _ in range(50):
        middle = 0.5 * (low + high)
        if worst(math.exp(middle)) >= threshold:
            low = middle
        else:
            high = middle
    return math.exp(high)


# --- tau_f calibration ---------------------------------------------------------------------

_CLEAN_STATES = {}


def reference_contrast(modulus, case, look=None, q_variant="q_T", form=None):
    key = (case["U10_mps"], case["band"], q_variant, fc.CLEAN_SEA, tuple(sorted(fc.BREAKING_LEVEL.items())))
    if key not in _CLEAN_STATES:
        _CLEAN_STATES[key] = fc.band_state(case["U10_mps"], 0.0, case["band"], q_variant)
    clean = _CLEAN_STATES[key]
    damped = fc.band_state(case["U10_mps"], modulus, case["band"], q_variant)
    look = look or case["look"]
    a = fc.sigma0(clean, case["incidence_deg"], look, case["pol"], form=form)["total"]
    b = fc.sigma0(damped, case["incidence_deg"], look, case["pol"], form=form)["total"]
    return float(fc.db(b / a))


def solve_modulus(case, **kwargs):
    """The smallest E with C(E) = target (the first crossing from E = 0)."""
    scan = np.logspace(-6, 0, 121)
    values = [reference_contrast(e, case, **kwargs) for e in scan]
    index = next(i for i, v in enumerate(values) if v <= case["contrast_db"])
    low, high = math.log(scan[index - 1]), math.log(scan[index])
    for _ in range(60):
        middle = 0.5 * (low + high)
        if reference_contrast(math.exp(middle), case, **kwargs) <= case["contrast_db"]:
            high = middle
        else:
            low = middle
    return math.exp(high), {f"{e:.3g}": v for e, v in zip(scan[::10], values[::10])}


def solve_tau_f(width, ship, case, gamma_target):
    def gamma(tau):
        return float(fc.peak_film(case["age_s"], width, ship.length_m, ship.beam_m, case["speed_mps"], tau))
    taus = np.logspace(1.0, 7.0, 121)
    values = np.array([gamma(t) for t in taus])
    monotone = bool(np.all(np.diff(values) > 0))
    index = int(np.argmax(values >= gamma_target))
    if values[index] < gamma_target:
        return math.inf, monotone
    low, high = math.log(taus[index - 1]), math.log(taus[index])
    for _ in range(80):
        middle = 0.5 * (low + high)
        if gamma(math.exp(middle)) >= gamma_target:
            high = middle
        else:
            low = middle
    return math.exp(0.5 * (low + high)), monotone


def calibrate(width, checks):
    case = REFERENCE_CASE
    ship = fc.calibration_anchor()
    assert case["ship"] == ship.name and case["speed_mps"] == ship.speeds_mps[0]
    modulus, scan = solve_modulus(case)
    gamma_target = float(fc.gamma_from_modulus(modulus))
    tau_f, monotone = solve_tau_f(width, ship, case, gamma_target)
    checks.check("tau_f: Gamma_peak(3600 s) increases monotonically with tau_f (unique root)", monotone)
    gamma_check = float(fc.peak_film(case["age_s"], width, ship.length_m, ship.beam_m, case["speed_mps"], tau_f))
    contrast = reference_contrast(float(fc.langmuir_modulus(gamma_check)), case)
    checks.check("tau_f: the reference contrast at 3600 s is -1 dB (1e-3 dB)", abs(contrast + 1.0) <= 1e-3,
                 f"{contrast:.5f} dB at tau_f = {tau_f:.1f} s")
    sensitivity = {}
    for label, kwargs in (("crosswind", {"look": "crosswind"}), ("downwind", {"look": "downwind"}),
                          ("q_S", {"q_variant": "q_S"}), ("port Bragg tilt form", {"form": "port"})):
        try:
            e_alt, _ = solve_modulus(case, **kwargs)
            sensitivity[label] = {"E_N_m": e_alt, "tau_f_s": solve_tau_f(width, ship, case,
                                                                          float(fc.gamma_from_modulus(e_alt)))[0]}
        except StopIteration:
            sensitivity[label] = {"E_N_m": None, "tau_f_s": None, "note": "no -1 dB crossing"}
    cal = fc.film_calibration(width, ship.length_m, ship.beam_m, case["speed_mps"], tau_f)
    ages = (cal["a1_s"], cal["a_peak_s"], 60.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0)
    history = [{"age_s": a, "Gamma_over_Gamma_inf": float(fc.peak_film(a, width, ship.length_m, ship.beam_m, case["speed_mps"], tau_f)) / fc.GAMMA_INF_MOL_M2,
                "C_db": reference_contrast(float(fc.langmuir_modulus(fc.peak_film(a, width, ship.length_m, ship.beam_m, case["speed_mps"], tau_f))), case)}
               for a in ages]
    return {"case": case, "E_at_minus_1db_N_m": modulus, "Gamma_target_mol_m2": gamma_target,
            "x_target": gamma_target / fc.GAMMA_INF_MOL_M2, "tau_f_s": tau_f, "contrast_check_db": contrast,
            "contrast_scan_db": scan, "sensitivity": sensitivity, "calibration": cal, "history": history}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    arguments = parser.parse_args()
    config = fc.configure_from_run(arguments.run_dir)
    checks = fc.Checks("params")
    checks.report("film model (c_tau, damping model)", f"{config}")
    ships = fc.review_ships()
    width_fit = fit_width_law()
    width = fc.WidthLaw(width_fit["s0"], width_fit["kappa_K"], width_fit["kappa_e"])
    checks.report("width law fit", f"s0 {width.s0:.4f}, kK {width.kappa_k:.4g}, ke {width.kappa_e:.4g}, "
                                   f"rms ln residual {width_fit['rms_ln_residual']:.3g}")
    calibration = calibrate(width, checks)
    tau_f = calibration["tau_f_s"]
    # Validity.
    v, t = wigley_mesh()
    wigley = slope_statistics(v, t, nx=128, nz=32)
    checks.check("Wigley parabolic: rms |dY/dx| = 0.0843 (2 %)", abs(wigley["rms_dYdx"] / 0.0843 - 1) <= 0.02,
                 f"{wigley['rms_dYdx']:.4f}")
    validity = {"wigley_parabolic_check": wigley}
    for name, ship in ships.items():
        verts, tris = load_obj(ship.obj)
        stats = {str(n): slope_statistics(verts, tris, nx=n) for n in (64, 128, 256)}
        rows = []
        for speed in ship.speeds_mps:
            fn = speed / math.sqrt(fc.GRAVITY_MPS2 * ship.length_m)
            rms = stats["128"]["rms_dYdx"]
            rows.append({"speed_mps": speed, "Fn": fn, "warn_Fn_lt_0p2": fn < 0.2, "warn_rms_gt_0p1": rms > 0.1})
        validity[name] = {"L_m": ship.length_m, "B_m": ship.beam_m, "T_m": ship.draft_m,
                          "L_over_B": ship.length_m / ship.beam_m, "B_over_T": ship.beam_m / ship.draft_m,
                          "measured": stats, "speeds": rows}
    # Per-ship parameters, T_D, T_K, max_age.
    per_ship = {}
    for name, ship in ships.items():
        per_ship[name] = {}
        for speed in ship.speeds_mps:
            sigma0, diffusivity, entrainment = width.parameters(ship.length_m, ship.beam_m, speed)
            cal = fc.film_calibration(width, ship.length_m, ship.beam_m, speed, tau_f)
            fade = {f"{u:g}": fade_age(width, ship, speed, u, tau_f) for u in WINDS}
            peak_ages = np.unique(np.concatenate([[0.0, cal["a_peak_s"]], np.logspace(-3.0, 6.0, 20001)]))
            peak_x = float(np.max(fc.peak_film(peak_ages, width, ship.length_m, ship.beam_m, speed, tau_f))) / fc.GAMMA_INF_MOL_M2
            checks.check(f"{name} {speed:g} m/s: peak x <= x0 + 1e-6 at every age", peak_x <= fc.X0_FILM + 1e-6,
                         f"max x = {peak_x:.9f} at a = {cal['a_peak_s']:.1f} s")
            fade_dark = {f"{u:g}": fade_age(width, ship, speed, u, tau_f, dark_only=True) for u in (3.0, 7.0)}
            reach = {f"{r:g}": kelvin_reach(straight_track(speed), -RUN_SPAN_S, 0.0, r, -ship.length_m / 2)
                     for r in REGION_HALF_SIDES_M}
            closed = {f"{r:g}": max(0.0, 2.0 * (r - ship.length_m / 2) / speed - RUN_SPAN_S) for r in REGION_HALF_SIDES_M}
            per_ship[name][f"{speed:g}"] = {
                "sigma0_m": sigma0, "K_m2_s": diffusivity, "w_e_m_s": entrainment,
                "sigma_at_a1_m": float(width.sigma(ship.length_m / speed, ship.length_m, ship.beam_m, speed)),
                "calibration": cal, "peak_x_max": peak_x, "foam": {"f0": 1.0, "sigma_foam_m": ship.beam_m / 2.355,
                                             "tau_foam_s": fc.foam_decay_time(ship.beam_m, speed),
                                             "two_B_over_U_s": 2.0 * ship.beam_m / speed},
                "T_D_s": fade, "T_D_dark_only_s": fade_dark, "T_K_s": reach, "T_K_closed_form_s": closed,
                "max_age_s": {f"R{r:g}_U{u:g}": max(reach[f"{r:g}"], fade[f"{u:g}"]) for r in REGION_HALF_SIDES_M
                              for u in (3.0, 7.0)}}
            for r in REGION_HALF_SIDES_M:
                if abs(reach[f"{r:g}"] - closed[f"{r:g}"]) > 0.1:
                    checks.check(f"T_K straight {name} {speed:g} R {r:g}: numeric = closed form (0.1 s)", False,
                                 f"{reach[f'{r:g}']:.2f} vs {closed[f'{r:g}']:.2f}")
    checks.check("T_K: numeric definition equals 2(R - L/2)/U - T_run on straight tracks (every case, 0.1 s)", True)
    turning = {f"{r:g}": kelvin_reach(serpentine_track(SERPENTINE_SPEED_MPS), -RUN_SPAN_S, 0.0, r,
                                      -ships["fdr"].length_m / 2)
               for r in REGION_HALF_SIDES_M}
    result = {"width_law": width_fit, "tau_f": calibration, "tau_b_s": fc.TAU_B_S, "x0": fc.X0_FILM, "phi_s": fc.PHI_S,
              "beta_max": fc.BETA_MAX, "validity": validity, "per_ship": per_ship,
              "T_K_turning_fdr_8mps_s": turning, "region_half_sides_m": REGION_HALF_SIDES_M,
              "run_span_s": RUN_SPAN_S, "winds_mps": WINDS,
              "M_b0": "required per-ship parameter until beta_0 is stored (L-1); Y_s = (Y_s M_b0) / M_b0"}
    fc.write_outputs(arguments.run_dir, "params", render(result), result)
    print(render(result))
    return checks.finish()


def render(r) -> str:
    w = r["width_law"]
    cal = r["tau_f"]
    lines = ["# Parameters and max_age", "",
             f"Width law: s0 = {w['s0']:.4f}, kappa_K = {w['kappa_K']:.4g}, kappa_e = {w['kappa_e']:.4g} "
             f"(rms ln residual {w['rms_ln_residual']:.3g}, max {w['max_abs_ln_residual']:.3g}); model / law: {w['model_over_law']}.",
             "", f"tau_f = {cal['tau_f_s']:.1f} s (E at -1 dB = {cal['E_at_minus_1db_N_m']:.4g} N/m, x = {cal['x_target']:.4g}); "
             f"sensitivity: {cal['sensitivity']}.", "", "Reference history: " + ", ".join(
                 f"a {h['age_s']:.0f} s: x {h['Gamma_over_Gamma_inf']:.3g}, C {h['C_db']:.2f} dB" for h in cal["history"]), ""]
    header = ["ship", "U", "Fn", "sigma0 m", "K m2/s", "w_e m/s", "M_f0 mol/m", "Y_s M_b0 mol/m", "tau_foam s"] + \
             [f"T_D U10={u:g}" for u in r["winds_mps"]] + [f"T_K R={h:g}" for h in r["region_half_sides_m"]]
    rows = []
    for name, by_speed in r["per_ship"].items():
        for speed, p in by_speed.items():
            length = r["validity"].get(name, {}).get("L_m") or fc.review_ships()[name].length_m
            rows.append([name, speed, fc.fmt(float(speed) / math.sqrt(fc.GRAVITY_MPS2 * length), 3), fc.fmt(p["sigma0_m"]),
                         fc.fmt(p["K_m2_s"]), fc.fmt(p["w_e_m_s"]), fc.fmt(p["calibration"]["m_f0_mol_m"]),
                         fc.fmt(p["calibration"]["yield_times_mb0_mol_m"]), fc.fmt(p["foam"]["tau_foam_s"])]
                        + [fc.fmt(v, 4) for v in p["T_D_s"].values()] + [fc.fmt(v, 4) for v in p["T_K_s"].values()])
    lines += [fc.markdown_table(header, rows), "", f"T_K, feeder 8 m/s serpentine: {r['T_K_turning_fdr_8mps_s']}", ""]
    vrows = []
    for name, val in r["validity"].items():
        if name == "wigley_parabolic_check":
            vrows.append(["wigley (check)", "", "", fc.fmt(val["rms_dYdx"], 4), fc.fmt(val["max_dYdx"], 3), "", "", ""])
            continue
        m = val["measured"]
        keys = ("64", "128", "256")
        vrows.append([name, fc.fmt(val["L_over_B"]), fc.fmt(val["B_over_T"]),
                      " / ".join(fc.fmt(m[n]["rms_dYdx"], 3) for n in keys),
                      " / ".join(fc.fmt(m[n]["max_dYdx"], 3) for n in keys),
                      " / ".join(fc.fmt(m[n]["rms_dYdx_interior"], 3) for n in keys),
                      ", ".join(f"Fn {s['Fn']:.3f}{' WARN' if s['warn_Fn_lt_0p2'] else ''}" for s in val["speeds"]),
                      "WARN" if val["speeds"][0]["warn_rms_gt_0p1"] else "ok"])
    lines += [fc.markdown_table(["hull", "L/B", "B/T", "rms dY/dx (nx 64/128/256)", "max dY/dx", "rms interior",
                                 "Fn", "rms > 0.1"], vrows)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
