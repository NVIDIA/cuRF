# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Marangoni damping ratio, film equation of state, damped KHCC spectrum and the
sigma0 contrast; checks D1, D3 (report), C1-C3 (hard), D2 and C4 (when data are stored).

The E grid of the contrast is {0} U 32 log nodes from E_lo to E_hi: the E-axis node rule found
no feasible node count (eaxis.md), so the study uses this grid as its stand-in.

    python damping_study.py --run-dir DIR [--workers N]
"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import film_common as fc
import numpy as np

WINDS = (3.0, 5.0, 7.0, 10.0, 12.0, 15.0)
K_GRID = np.logspace(0.0, math.log10(2000.0), 61)
E_TABLE = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0)
THETAS_DEG = (0.0, 15.0, 30.0)
CONTRAST_NODES = 32


def damping_tables(run_dir: Path, checks: fc.Checks) -> dict:
    rows = []
    for theta in THETAS_DEG:
        for e in E_TABLE:
            y = fc.damping_ratio(K_GRID, e, math.radians(theta))
            rows += [[theta, e, float(k), float(v)] for k, v in zip(K_GRID, y)]
    fc.write_csv(run_dir / "damping_ratio.csv", ["theta_deg", "E_N_m", "k_rad_m", "y"], rows)
    # D1: limits.
    y0 = fc.damping_ratio(K_GRID, 0.0)
    checks.check("D1: y(E = 0) = 1 exactly", bool(np.all(y0 == 1.0)))
    small = fc.damping_ratio(K_GRID, 1e-12)
    d1_small = float(np.max(np.abs(small - 1.0)))
    checks.check("D1: y(E -> 0) -> 1 to 1e-6 (E = 1e-12 N/m)", d1_small <= 1e-6, f"max |y - 1| = {d1_small:.1e}")
    large = fc.damping_ratio(K_GRID, 1e12)
    d1_large = float(np.max(np.abs(large / fc.inextensible_ratio(K_GRID) - 1.0)))
    checks.check("D1: y(E -> inf, th = 0) -> sqrt(2 omega/nu)/(8k) to 1e-6 (E = 1e12 N/m)", d1_large <= 1e-6,
                 f"max relative {d1_large:.1e}")
    # D1 identity: y = 2 y_inext at X = 1, and y >= 1 on the grid (resonant form).
    if fc.DAMPING_FORM == "resonant":
        w = fc.omega(K_GRID)
        e_x1 = np.sqrt(2.0 * fc.ETA_PA_S * fc.RHO_KG_M3 * w ** 3) / K_GRID ** 2
        ident = float(np.max(np.abs(fc.damping_ratio(K_GRID, e_x1) / (2.0 * fc.inextensible_ratio(K_GRID)) - 1.0)))
        checks.check("D1: y = 2 y_inext at X = 1 (1e-12)", ident <= 1e-12, f"max relative {ident:.1e}")
        grid_y = fc.damping_ratio(K_GRID[:, None], np.logspace(-8, math.log10(fc.E_CAP_N_M), 401)[None, :])
        checks.check("D1: y >= 1 on the grid", bool(np.all(grid_y >= 1.0)), f"min y {grid_y.min():.12f}")
        db_err = float(np.max(np.abs(fc.breaking_suppression(K_GRID, 0.03, nodes=128) / fc.breaking_suppression(K_GRID, 0.03) - 1)))
        checks.check("D_b Gauss-Legendre converged to 1e-6 (64 vs 128 nodes)", db_err <= 1e-6, f"{db_err:.1e}")
    # Dip and peak over E at each k (theta = 0).
    e_scan = np.logspace(-8, math.log10(fc.E_CAP_N_M), 2001)
    y_scan = fc.damping_ratio(K_GRID[:, None], e_scan[None, :])
    dip = y_scan.min(axis=1)
    peak = y_scan.max(axis=1)
    peak_e = e_scan[np.argmax(y_scan, axis=1)]
    # D3: y at the cap against the inextensible limit.
    d3 = fc.damping_ratio(K_GRID, fc.E_CAP_N_M) / fc.inextensible_ratio(K_GRID)
    at = {k: int(np.argmin(np.abs(K_GRID - k))) for k in (10.0, 50.0, 100.0, 200.0, 400.0, 1000.0)}
    bragg = {f"{band} {inc:g}": 2 * fc.radar_wavenumber_rad_m(band) * math.sin(math.radians(inc))
             for band in fc.BANDS for inc in fc.INCIDENCES_DEG}
    bragg_rows = []
    for name, k in bragg.items():
        y = fc.damping_ratio(k, e_scan)
        row = {"case": name, "k_rad_m": k, "peak_y": float(y.max()), "E_at_peak_N_m": float(e_scan[np.argmax(y)]),
               "dip_y": float(y.min()), "E_at_dip_N_m": float(e_scan[np.argmin(y)]),
               "y_inextensible": float(fc.inextensible_ratio(k)),
               "y_at_cap": float(fc.damping_ratio(k, fc.E_CAP_N_M))}
        for theta in (15.0, 30.0):
            yt = fc.damping_ratio(k, e_scan, math.radians(theta))
            row[f"peak_y_theta{theta:g}"] = float(yt.max())
            if fc.DAMPING_FORM == "resonant":
                row[f"peak_y_theta{theta:g}_pi_plus"] = float(fc.damping_ratio(k, e_scan, math.radians(theta), form="resonant_plus").max())
        bragg_rows.append(row)
    return {"D1_small_max_abs": d1_small, "D1_large_max_rel": d1_large,
            "dip_min_over_k": float(dip.min()), "dip_k_rad_m": float(K_GRID[np.argmin(dip)]),
            "one_minus_1_over_72": 1.0 - 1.0 / 72.0,
            "peak_by_k": {f"{k:g}": {"peak_y": float(peak[i]), "E_N_m": float(peak_e[i]), "dip_y": float(dip[i]),
                                     "D3_ratio_cap_to_inextensible": float(d3[i])} for k, i in at.items()},
            "D3_ratio_range": [float(d3.min()), float(d3.max())], "bragg": bragg_rows}


def eos_checks(checks: fc.Checks) -> dict:
    checks.check("EOS: R T Gamma_inf = 19.89 mN/m at 15 C", round(fc.RT_GAMMA_INF_N_M * 1e3, 2) == 19.89,
                 f"{fc.RT_GAMMA_INF_N_M * 1e3:.4f} mN/m")
    gamma = 1e-6 * fc.GAMMA_INF_MOL_M2
    dilute = float(fc.langmuir_modulus(gamma)) / (fc.GAS_CONSTANT * fc.TEMPERATURE_K * gamma)
    checks.relative("EOS: dilute limit E = Pi = R T Gamma (x = 1e-6)", dilute, 1.0, 2e-6)
    pressure = float(fc.langmuir_pressure(gamma)) / (fc.GAS_CONSTANT * fc.TEMPERATURE_K * gamma)
    checks.relative("EOS: dilute limit Pi = R T Gamma (x = 1e-6)", pressure, 1.0, 2e-6)
    x = np.array([1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99])
    g = x * fc.GAMMA_INF_MOL_M2
    inside = x < fc.X_CAP
    numeric = g * (fc.langmuir_pressure(g * (1 + 1e-7)) - fc.langmuir_pressure(g * (1 - 1e-7))) / (2e-7 * g)
    checks.check("EOS: E = Gamma dPi/dGamma (central difference, 1e-6, below the cap)",
                 bool(np.allclose(numeric[inside], fc.langmuir_modulus(g)[inside], rtol=1e-6)))
    checks.relative("EOS: inverse Gamma(E) round trip", float(fc.gamma_from_modulus(fc.langmuir_modulus(0.3 * fc.GAMMA_INF_MOL_M2))),
                    0.3 * fc.GAMMA_INF_MOL_M2, 1e-12)
    return {"RT_Gamma_inf_N_m": fc.RT_GAMMA_INF_N_M, "E_cap_N_m": fc.E_CAP_N_M,
            "table": [{"x": float(a), "Pi_N_m": float(fc.langmuir_pressure(b)), "E_N_m": float(fc.langmuir_modulus(b))}
                      for a, b in zip(x, g)]}


def _grid(task):
    speed, modulus = task
    return fc.sigma0_grid(speed, modulus)


def _forced_zero(speed):
    """sigma0 through DampedSpectrum with E = 0 (the code path the consumers take)."""
    wind = fc.kd.wind_from_speed(speed)
    out = []
    for band in fc.BANDS:
        spectrum = fc.DampedSpectrum(wind, 0.0)
        k_radar = fc.radar_wavenumber_rad_m(band)
        tilt = spectrum.slope_variances(fc.kd.K_LOWER_RAD_M, fc.kd.tilt_wavenumber(k_radar))
        q, cosine = fc.breaking_statistics(spectrum, fc.kd.breaking_wavenumber_limit(k_radar))
        state = fc.BandState(spectrum, k_radar, tilt["up"], tilt["cross"], q, cosine)
        out.append([[[[fc.sigma0(state, inc, look, pol)[c] for c in fc.COMPONENTS] for pol in fc.POLS]
                     for look in fc.LOOKS] for inc in fc.INCIDENCES_DEG])
    return np.array(out)


def contrast_study(run_dir: Path, checks: fc.Checks, workers: int) -> dict:
    eaxis = fc.read_result(run_dir, "eaxis")
    e_lo, e_hi = eaxis["E_lo"]["E_lo_N_m"], eaxis["E_hi_N_m"]
    moduli = [0.0] + list(np.exp(np.linspace(math.log(e_lo), math.log(e_hi), CONTRAST_NODES)))
    with ProcessPoolExecutor(max_workers=workers, initializer=fc.configure,
                             initargs=(fc.C_TAU, fc.DAMPING_FORM, fc.BREAKING_SUPPRESSION)) as pool:
        flat = list(pool.map(_grid, [(s, e) for s in WINDS for e in moduli], chunksize=1))
        forced = list(pool.map(_forced_zero, WINDS))
    sigma = np.array(flat).reshape(len(WINDS), len(moduli), *flat[0].shape)  # [U][E][band][inc][look][pol][comp]
    clean = sigma[:, :1]
    with np.errstate(divide="ignore", invalid="ignore"):
        contrast = 10.0 * np.log10(sigma / clean)
    contrast = np.where((sigma == 0) & (clean == 0), 0.0, contrast)
    # C3: E = 0 through the damped code path is bit-identical.
    wind = fc.kd.wind_from_speed(7.0)
    k = np.logspace(-2, 4, 301)[:, None]
    phi = np.linspace(-math.pi, math.pi, 73)[None, :]
    same_spectrum = all(np.array_equal(fc.DampedSpectrum(fc.kd.wind_from_speed(s), 0.0).saturation(k, phi),
                                       fc.kd.ShortWaveSpectrum(fc.kd.wind_from_speed(s)).saturation(k, phi))
                        for s in WINDS)
    checks.check("C3: B_K bit-identical at E = 0 through the damped path (every U10)", same_spectrum)
    same_sigma = all(np.array_equal(forced[i], sigma[i, 0]) for i in range(len(WINDS)))
    checks.check("C3: sigma0 bit-identical at E = 0 (C = 0 exactly, every case)", same_sigma)
    # C1: |C_total| non-increasing in U10, every E > 0, band, incidence, look, pol.
    magnitude = np.abs(contrast[:, 1:, ..., -1])  # [U][E][band][inc][look][pol]
    increase = np.diff(magnitude, axis=0)
    increase = np.where(np.isnan(increase), 0.0, increase)  # inf - inf: both fully dark
    violations = increase > 1e-9
    worst_index = np.unravel_index(int(np.argmax(np.where(np.isfinite(increase), increase, -1))), increase.shape)
    c1 = {"cases": int(np.prod(magnitude.shape[1:])), "violating_cases": int(np.count_nonzero(violations.any(axis=0))),
          "violating_steps": int(np.count_nonzero(violations)), "worst_increase_db": float(np.max(np.where(np.isfinite(increase), increase, 0.0)))}
    if c1["violating_steps"]:
        u, e, b, i, j, p = worst_index
        c1["worst_case"] = {"U10_from_to": [WINDS[u], WINDS[u + 1]], "E_N_m": moduli[e + 1], "band": fc.BANDS[b],
                            "incidence_deg": fc.INCIDENCES_DEG[i], "look": list(fc.LOOKS)[j], "pol": fc.POLS[p],
                            "C_db": contrast[:, e + 1, b, i, j, p, -1].tolist()}
        # Where the violations sit: by E and by wind step.
        c1["violations_by_E_N_m"] = {f"{moduli[e + 1]:.3e}": int(np.count_nonzero(violations[:, e]))
                                     for e in range(len(moduli) - 1) if violations[:, e].any()}
        c1["violations_by_step"] = {f"{WINDS[u]:g}->{WINDS[u + 1]:g}": int(np.count_nonzero(violations[u]))
                                    for u in range(len(WINDS) - 1)}
        big = violations & (increase > 0.1)
        c1["violating_steps_over_0p1_db"] = int(np.count_nonzero(big))
        # Restricted to contrasts darker than -0.5 dB at the lower wind (visible wakes).
        visible = magnitude[:-1] >= 0.5
        c1["violating_steps_visible"] = int(np.count_nonzero(violations & visible))
    # Diagnosis: steps whose lower wind has a clean Bragg share < 1 % (the clean X-band Bragg wave
    # already beyond KHCC's viscous cutoff: nothing for the film to damp).
    bragg_share = sigma[:, 0, ..., 0] / sigma[:, 0, ..., -1]  # [U][band][inc][look][pol]
    degenerate = (bragg_share[:-1] < 0.01)[:, None]
    c1["violating_steps_clean_bragg_cut_off"] = int(np.count_nonzero(violations & degenerate))
    rest = violations & ~degenerate
    c1["violating_steps_other"] = int(np.count_nonzero(rest))
    if c1["violating_steps_other"]:
        c1["other_by_step"] = {f"{WINDS[u]:g}->{WINDS[u + 1]:g}": int(np.count_nonzero(rest[u])) for u in range(len(WINDS) - 1)}
        c1["other_worst_increase_db"] = float(np.max(np.where(rest & np.isfinite(increase), increase, 0.0)))
        c1["other_by_band"] = {band: int(np.count_nonzero(rest[:, :, b])) for b, band in enumerate(fc.BANDS)}
    c1["violating_steps_U10_ge_5"] = int(np.count_nonzero(violations[1:]))
    # The spectral form of C1: |10 log10(B_clean/B_damped)| at k_B non-increasing in U10.
    spectral = np.array([[[fc.bragg_contrast_db(u, e, band, inc) if e > 0 else 0.0 for inc in fc.INCIDENCES_DEG]
                          for band in fc.BANDS] for u in WINDS for e in moduli]).reshape(len(WINDS), len(moduli), 2, -1)
    finite_both = np.isfinite(spectral[:-1]) | np.isfinite(spectral[1:])
    spectral_increase = np.where(np.isfinite(spectral[1:]) & np.isfinite(spectral[:-1]),
                                 np.abs(spectral[1:]) - np.abs(spectral[:-1]),
                                 np.where(np.isinf(spectral[1:]) & np.isfinite(spectral[:-1]), np.inf, 0.0))
    c1["spectral_violating_steps"] = int(np.count_nonzero((spectral_increase > 1e-9) & finite_both))
    checks.report("C1 per-step form (report): |C| non-increasing in U10",
                  f"{c1['violating_steps']} violating steps in {c1['violating_cases']} of {c1['cases']} cases, "
                  f"worst +{c1['worst_increase_db']:.3g} dB")
    # C1 range form (hard): mean |C| over U10 {5, 7} >= mean |C| over {10, 12} where the clean
    # Bragg share is >= 1 % at every U10 used.
    w = {u: WINDS.index(u) for u in (5.0, 7.0, 10.0, 12.0)}
    share_ok = np.all(np.stack([bragg_share[w[u]] >= 0.01 for u in w]), axis=0)[None]  # [1][band][inc][look][pol]
    share_ok = np.broadcast_to(share_ok, magnitude.shape[1:])
    low = 0.5 * (magnitude[w[5.0]] + magnitude[w[7.0]])
    high = 0.5 * (magnitude[w[10.0]] + magnitude[w[12.0]])
    fail_range = share_ok & ~(low >= high)
    c1["range_applicable"] = int(np.count_nonzero(share_ok))
    c1["range_violations"] = int(np.count_nonzero(fail_range))
    margin = np.where(share_ok & np.isfinite(low) & np.isfinite(high), low - high, np.inf)
    e, b, i, j, p_ = np.unravel_index(int(np.argmin(margin)), margin.shape)
    c1["range_tightest_case"] = {"E_N_m": moduli[e + 1], "band": fc.BANDS[b], "incidence_deg": fc.INCIDENCES_DEG[i],
                                 "look": list(fc.LOOKS)[j], "pol": fc.POLS[p_], "mean_C_5_7_db": float(low[e, b, i, j, p_]),
                                 "mean_C_10_12_db": float(high[e, b, i, j, p_]), "margin_db": float(margin[e, b, i, j, p_])}
    checks.check("C1: mean |C| at U10 5-7 >= mean |C| at 10-12 where the clean Bragg share >= 1 % (every case)",
                 c1["range_violations"] == 0, f"{c1['range_violations']} of {c1['range_applicable']}; tightest margin "
                 f"{c1['range_tightest_case']['margin_db']:.3g} dB")
    # C2: |C_X| >= |C_C| where |C_X| >= 0.5 dB.
    cx, cc = np.abs(contrast[:, 1:, 0, ..., -1]), np.abs(contrast[:, 1:, 1, ..., -1])
    applies = cx >= 0.5
    fail = applies & (cx < cc)
    c2 = {"applicable": int(np.count_nonzero(applies)), "violations": int(np.count_nonzero(fail))}
    if c2["violations"]:
        deficit = np.where(fail, cc - cx, 0.0)
        u, e, i, j, p = np.unravel_index(int(np.argmax(np.where(np.isfinite(deficit), deficit, 0))), deficit.shape)
        c2["worst_case"] = {"U10": WINDS[u], "E_N_m": moduli[e + 1], "incidence_deg": fc.INCIDENCES_DEG[i],
                            "look": list(fc.LOOKS)[j], "pol": fc.POLS[p], "C_X_db": float(contrast[u, e + 1, 0, i, j, p, -1]),
                            "C_C_db": float(contrast[u, e + 1, 1, i, j, p, -1])}
        c2["violations_by_U10"] = {f"{WINDS[u]:g}": int(np.count_nonzero(fail[u])) for u in range(len(WINDS))}
        c2["violations_by_incidence"] = {f"{fc.INCIDENCES_DEG[i]:g}": int(np.count_nonzero(fail[:, :, i]))
                                         for i in range(len(fc.INCIDENCES_DEG))}
        # Diagnosis: the damped X Bragg share (the total at its specular-plus-breaking floor) and the
        # clean X Bragg share (cut off before any film).
        damped_share = sigma[:, 1:, 0, ..., 0] / np.where(sigma[:, 1:, 0, ..., -1] > 0, sigma[:, 1:, 0, ..., -1], 1.0)
        clean_share = np.broadcast_to((sigma[:, :1, 0, ..., 0] / sigma[:, :1, 0, ..., -1]), damped_share.shape)
        c2["violations_X_clean_bragg_cut_off"] = int(np.count_nonzero(fail & (clean_share < 0.01)))
        c2["violations_X_at_floor"] = int(np.count_nonzero(fail & (clean_share >= 0.01) & (damped_share < 0.1)))
        c2["violations_other"] = int(np.count_nonzero(fail & (clean_share >= 0.01) & (damped_share >= 0.1)))
    # The spectral form of G98r: 10 log10(B_clean/B_damped) at k_B larger at X than at C.
    sx, sc = spectral[:, 1:, 0], spectral[:, 1:, 1]
    applies_s = np.abs(sx) >= 0.5
    c2["spectral_applicable"] = int(np.count_nonzero(applies_s))
    c2["spectral_violations_abs_form"] = int(np.count_nonzero(applies_s & (np.abs(sx) < np.abs(sc))))
    checks.report("C2 total form (report): |C_X| >= |C_C| where |C_X| >= 0.5 dB",
                  f"{c2['violations']} of {c2['applicable']}")
    # C2 spectral form (hard): 10 log10(B_clean/B_damped) at X k_B >= at C k_B where the X value
    # >= 0.5 dB, same U10, theta_i, E (the ratio does not depend on pol or look below the parasitic range).
    # Hard outside the C-band resonance window |ln(E/E_res,C)| < ln 2, E_res,C solving
    # X(k_B,C; E) = 1; report-only inside.
    k_c = np.array([2.0 * fc.radar_wavenumber_rad_m("C") * math.sin(math.radians(i)) for i in fc.INCIDENCES_DEG])
    e_res = np.sqrt(2.0 * fc.ETA_PA_S * fc.RHO_KG_M3 * fc.omega(k_c) ** 3) / k_c ** 2  # [inc]
    window = np.abs(np.log(np.array(moduli[1:])[None, :, None] / e_res[None, None, :])) < math.log(2.0)
    window = np.broadcast_to(window, sx.shape)
    c2["E_res_C_N_m"] = dict(zip([f"{i:g}" for i in fc.INCIDENCES_DEG], e_res.tolist()))
    in_window_fail = (sx >= 0.5) & ~(sx >= sc) & window
    c2["A14_window_violations_report"] = int(np.count_nonzero(in_window_fail))
    c2["A14_window_applicable"] = int(np.count_nonzero((sx >= 0.5) & window))
    # Hard only where both damped Bragg spectra are nonzero (finite ratios); a zero spectrum
    # (an infinite ratio) is reported with its band.
    outside = (sx >= 0.5) & ~window
    c2["A16_zero_X_only"] = int(np.count_nonzero(outside & np.isinf(sx) & np.isfinite(sc)))
    c2["A16_zero_C_only"] = int(np.count_nonzero(outside & np.isinf(sc) & np.isfinite(sx)))
    c2["A16_zero_both"] = int(np.count_nonzero(outside & np.isinf(sx) & np.isinf(sc)))
    c2["A16_zero_C_only_list"] = [{"U10": WINDS[u], "E_N_m": moduli[e + 1], "incidence_deg": fc.INCIDENCES_DEG[i],
                                   "X_db": float(sx[u, e, i])}
                                  for u, e, i in zip(*np.nonzero(outside & np.isinf(sc) & np.isfinite(sx)))]
    applies_a4 = outside & np.isfinite(sx) & np.isfinite(sc)
    fail_a4 = applies_a4 & ~(sx >= sc)
    c2["A4_applicable"] = int(np.count_nonzero(applies_a4))
    c2["A4_violations"] = int(np.count_nonzero(fail_a4))
    c2["A4_violation_list"] = [{"U10": WINDS[u], "E_N_m": moduli[e + 1], "incidence_deg": fc.INCIDENCES_DEG[i],
                                "X_db": float(sx[u, e, i]), "C_db": float(sc[u, e, i]),
                                "ln_E_over_E_res_C": float(math.log(moduli[e + 1] / e_res[i])) }
                               for u, e, i in zip(*np.nonzero(fail_a4))]
    c2["A14_window_violation_list"] = [{"U10": WINDS[u], "E_N_m": moduli[e + 1], "incidence_deg": fc.INCIDENCES_DEG[i],
                                        "X_db": float(sx[u, e, i]), "C_db": float(sc[u, e, i])}
                                       for u, e, i in zip(*np.nonzero(in_window_fail))]
    margin = np.where(applies_a4 & np.isfinite(sx) & np.isfinite(sc), sx - sc, np.inf)
    u, e, i = np.unravel_index(int(np.argmin(margin)), margin.shape)
    c2["A4_tightest_case"] = {"U10": WINDS[u], "E_N_m": moduli[e + 1], "incidence_deg": fc.INCIDENCES_DEG[i],
                              "X_db": float(sx[u, e, i]), "C_db": float(sc[u, e, i]), "margin_db": float(margin[u, e, i])}
    c2["A4_infinite_X"] = int(np.count_nonzero(applies_a4 & np.isinf(sx)))
    checks.report("C2 inside the C-band resonance window (report)",
                  f"{c2['A14_window_violations_report']} of {c2['A14_window_applicable']}")
    checks.report("C2 zero-spectrum cases outside the resonance window (report)",
                  f"X zero only {c2['A16_zero_X_only']}, C zero only {c2['A16_zero_C_only']}, both zero {c2['A16_zero_both']}")
    checks.check("C2: Bragg damping 10 log10(B_c/B_d) at X >= at C where X >= 0.5 dB, outside the C-band "
                 "resonance window, both damped spectra nonzero (every U10, theta_i, E; pol- and look-independent)",
                 c2["A4_violations"] == 0,
                 f"{c2['A4_violations']} of {c2['A4_applicable']}; tightest margin {c2['A4_tightest_case']['margin_db']:.3g} dB")
    # Tables (the "figure" data): contrast per component.
    rows = []
    for u, speed in enumerate(WINDS):
        for e, modulus in enumerate(moduli):
            for b, band in enumerate(fc.BANDS):
                for i, inc in enumerate(fc.INCIDENCES_DEG):
                    for j, look in enumerate(fc.LOOKS):
                        for p, pol in enumerate(fc.POLS):
                            rows.append([speed, float(modulus), band, inc, look, pol]
                                        + [float(v) for v in sigma[u, e, b, i, j, p]]
                                        + [float(v) for v in contrast[u, e, b, i, j, p]])
    fc.write_csv(run_dir / "contrast.csv", ["U10_mps", "E_N_m", "band", "incidence_deg", "look", "pol"]
                 + [f"sigma0_{c}" for c in fc.COMPONENTS] + [f"C_{c}_db" for c in fc.COMPONENTS], rows)
    # A compact summary: total C at theta 30, VV, upwind for a few E.
    pick = [int(np.argmin(np.abs(np.array(moduli) - e))) for e in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0)]
    summary = {band: {f"{moduli[e]:.2e}": [float(contrast[u, e, b, 1, 0, 1, -1]) for u in range(len(WINDS))]
                      for e in pick} for b, band in enumerate(fc.BANDS)}
    positive = contrast[:, 1:, ..., -1] > 0
    return {"moduli_N_m": moduli, "C1": c1, "C2": c2, "summary_theta30_VV_upwind": summary,
            "brightening_entries": int(np.count_nonzero(positive)),
            "max_brightening_db": float(np.max(np.where(positive, contrast[:, 1:, ..., -1], 0.0)))}


def roughness_ratio(checks: fc.Checks) -> dict:
    """scene_sbr's r(k; E) = B_damped/B_clean averaged over direction at U10 = 7 (report)."""
    angle, w = fc.kd.angle_nodes()
    wind = fc.kd.wind_from_speed(7.0)
    clean = fc.kd.ShortWaveSpectrum(wind)
    k = np.array([1.0, 5.0, 10.0, 30.0, 100.0, 200.0, 400.0])
    out = {}
    for e in (0.0, 1e-3, 1e-2, 0.1, 1.0):
        damped = fc.spectrum_for(7.0, e)
        bc = np.sum(w[None, :] * clean.saturation(k[:, None], angle[None, :]), axis=1)
        bd = np.sum(w[None, :] * damped.saturation(k[:, None], angle[None, :]), axis=1)
        out[f"{e:g}"] = np.where(bc > 0, bd / np.where(bc > 0, bc, 1.0), 1.0).tolist()
    checks.check("roughness ratio: r(k; E = 0) = 1 exactly", all(v == 1.0 for v in out["0"]))
    return {"k_rad_m": k.tolist(), "r_by_E": out}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args()
    config = fc.configure_from_run(arguments.run_dir)
    checks = fc.Checks("damping")
    checks.report("film model (c_tau, damping model)", f"{config}, damping form {fc.DAMPING_FORM}, "
                                                  f"suppression {fc.BREAKING_SUPPRESSION}")
    tables = damping_tables(arguments.run_dir, checks)
    eos = eos_checks(checks)
    contrast = contrast_study(arguments.run_dir, checks, arguments.workers)
    rough = roughness_ratio(checks)
    data_present = sorted(p.name for p in fc.REFERENCE_DIR.iterdir())
    d2 = {"status": "not run: AH89 curves and Huhnerfuss et al. measured damping ratios are not stored in "
                    "study/reference", "reference_files": data_present}
    result = {"damping": tables, "eos": eos, "contrast": contrast, "roughness_ratio": rough, "D2_C4": d2}
    bragg_rows = [[r["case"], fc.fmt(r["k_rad_m"], 4), fc.fmt(r["peak_y"], 4), fc.fmt(r["E_at_peak_N_m"], 3),
                   fc.fmt(r["dip_y"], 5), fc.fmt(r["y_inextensible"], 4), fc.fmt(r["y_at_cap"], 4),
                   fc.fmt(r["peak_y_theta15"], 4), fc.fmt(r["peak_y_theta30"], 4)] for r in tables["bragg"]]
    summary_rows = [[band, e] + [fc.fmt(v, 3) for v in values]
                    for band, by_e in contrast["summary_theta30_VV_upwind"].items() for e, values in by_e.items()]
    markdown = (
        "# Damping ratio, EOS and sigma0 contrast\n\n"
        f"D1: max |y(1e-12) - 1| = {tables['D1_small_max_abs']:.1e}; max |y(1e12)/y_inext - 1| = "
        f"{tables['D1_large_max_rel']:.1e}. Dip: min y = {tables['dip_min_over_k']:.5f} at k = {tables['dip_k_rad_m']:.3g} "
        f"rad/m (1 - 1/72 = {1 - 1 / 72:.5f}). D3 (y(E_cap)/y_inext over k = 1..2000): "
        f"{tables['D3_ratio_range'][0]:.4f} to {tables['D3_ratio_range'][1]:.4f}.\n\n"
        "## y at the Bragg wavenumbers (theta = 0 unless noted)\n\n"
        + fc.markdown_table(["case", "k_B", "peak y", "E at peak", "dip y", "y_inext", "y(E_cap)", "peak y th 15",
                             "peak y th 30"], bragg_rows)
        + f"\n\n## Contrast C (dB), theta_i 30, VV, upwind; columns U10 = {WINDS}\n\n"
        + fc.markdown_table(["band", "E (N/m)"] + [f"{u:g}" for u in WINDS], summary_rows)
        + f"\n\nC1: {contrast['C1']}\n\nC2: {contrast['C2']}\n\nBrightening entries (C > 0): "
          f"{contrast['brightening_entries']}, max +{contrast['max_brightening_db']:.3g} dB.\n\n"
          f"D2/C4: {d2['status']}.\n")
    fc.write_outputs(arguments.run_dir, "damping", markdown, result)
    print(markdown)
    return checks.finish()


if __name__ == "__main__":
    sys.exit(main())
