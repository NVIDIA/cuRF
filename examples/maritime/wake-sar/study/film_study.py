# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Film and bubble transport references A1 and A2, conservation, the transport method choice
(P per point or G per block grid) by the 1 % bound and the cost model, and the film budget.

Study definitions:
  - Sample points (straight track at constant U, ship frame xi = x - U t, stern at xi = 0):
    60 ages log-spaced from a1 = L/U (one ship length aft, where RM02 places the smooth wake; the
    near wake is foam, and A1's log singularity at the source makes "max F_ref" undefined there)
    to a_end, where the reference's centerline falls to 1e-3 of its value at a1; 33 cross-track
    offsets y = q sigma(a), q in [-4, 4].
  - P: path sections bounded at equal increments r of N(a) = int_0^a U / sigma(a') da', i.e.
    sections r sigma long; per section, sigma and the content at the mid-age, the along-section
    Gaussian integral in closed form (erf). The sampling parameter is r.
  - G: a grid in the wake frame with along-track nodes at equal steps r_G of N(a) and cross-track
    nodes at equal steps dq of q = n / sigma(a); node values by P at r_P / 4; Catmull-Rom cubic
    interpolation in (N, q). The sampling parameters are (r_G, dq), halved together.
  - Halving: r from 4 down to 1/64; the chosen sampling is the coarsest with the metric <= 1 % in
    every case whose change to its half is <= 0.5 %.

  - Cases: A1 with three diffusivities and A2 (film and bubbles) on the review ship, the
    feeder, at 7 and 9 m/s. The sampling choices quoted from earlier runs (r of P and G) were made
    on cases of three other hulls, 81 m to 366 m long, whose particulars are kept in
    reference/hull_particulars.json as a record.

    python film_study.py --run-dir DIR
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import film_common as fc
import numpy as np
from scipy import integrate
from scipy.special import erf, k0e

BOUND = 0.01
N_AGES, Q_MAX_SAMPLE, N_Q = 60, 4.0, 33


# --- straight-track geometry ---------------------------------------------------------------

class Wake:
    """A straight constant-speed wake: sigma(a), contents M_k(a) (dict), speed U."""

    def __init__(self, speed, sigma0, diffusivity, entrainment, contents: dict):
        self.speed, self.sigma0, self.diffusivity, self.entrainment = speed, sigma0, diffusivity, entrainment
        self.contents = contents

    def sigma(self, a):
        return fc.sigma_general(a, self.sigma0, self.diffusivity, self.entrainment)

    def n_table(self, a_max):
        """N(a) = int_0^a U/sigma da on a = s^2 (finite at a = 0 when sigma0 = 0)."""
        s = np.linspace(0.0, math.sqrt(a_max), 400001)
        a = s ** 2
        sig = self.sigma(a)
        integrand = np.where(sig > 0, 2.0 * s * self.speed / np.where(sig > 0, sig, 1.0),
                             2.0 * self.speed / math.sqrt(2.0 * self.diffusivity) if self.sigma0 == 0 else 0.0)
        n = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(s))])
        return a, n

    def section_bounds(self, r, a_max):
        a, n = self.n_table(a_max)
        count = int(math.ceil(n[-1] / r))
        return np.unique(np.interp(np.arange(count + 1) * r, n, a))

    def age_of_n(self, values, table):
        a, n = table
        values = np.asarray(values, dtype=float)
        slope = self.sigma(0.0) / self.speed if self.sigma0 > 0 else 0.0
        return np.where(values < 0, values * slope, np.interp(values, n, a))


def evaluate_p(wake: Wake, bounds, xi, y, ages_for_culling=None):
    """Method P at points (xi, y): sum over sections [a_i, a_i+1] of M(a_mid) times the closed-form
    integral of G_sigma(a_mid) along the section. Sections farther than 12 sigma along the track
    from a point are skipped (their weight is below 1e-30)."""
    a0, a1 = bounds[:-1], bounds[1:]
    am = 0.5 * (a0 + a1)
    sm = wake.sigma(am)
    x0, x1 = -wake.speed * a1, -wake.speed * a0
    weights = {name: fn(am) for name, fn in wake.contents.items()}
    out = {name: np.zeros(len(xi)) for name in wake.contents}
    order = np.argsort(xi)
    for chunk in np.array_split(order, max(1, len(xi) // 64)):
        lo, hi = xi[chunk].min(), xi[chunk].max()
        reach = 12.0 * wake.sigma(max(0.0, -lo / wake.speed) * 1.5 + 10.0)
        keep = (x1 >= lo - reach) & (x0 <= hi + reach)
        s = sm[keep][None, :]
        cross = np.exp(-y[chunk, None] ** 2 / (2 * s ** 2)) / (math.sqrt(2 * math.pi) * s)
        along = 0.5 * (erf((xi[chunk, None] - x0[keep][None, :]) / (math.sqrt(2) * s))
                       - erf((xi[chunk, None] - x1[keep][None, :]) / (math.sqrt(2) * s)))
        w = cross * along
        for name in wake.contents:
            out[name][chunk] = w @ weights[name][keep]
    return out


def catmull_rom(t):
    t2, t3 = t * t, t * t * t
    return np.stack([(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2], axis=-1)


def evaluate_g(wake: Wake, r_g, dq, r_build, a_hist, ages, q):
    """Method G at points given by (age, q): node values by P (sections r_build) on demand."""
    table = wake.n_table(a_hist)
    n_points = np.interp(ages, table[0], table[1])
    i = np.floor(n_points / r_g).astype(int)
    t = n_points / r_g - i
    j = np.floor(q / dq).astype(int)
    u = q / dq - j
    nodes_i = np.unique((i[:, None] + np.arange(-1, 3)[None, :]).ravel())
    nodes_j = np.unique((j[:, None] + np.arange(-1, 3)[None, :]).ravel())
    node_age = wake.age_of_n(nodes_i * r_g, table)
    ii, jj = np.meshgrid(np.arange(len(nodes_i)), np.arange(len(nodes_j)), indexing="ij")
    xi = -wake.speed * node_age[ii.ravel()]
    yv = nodes_j[jj.ravel()] * dq * wake.sigma(np.maximum(node_age[ii.ravel()], 0.0))
    bounds = wake.section_bounds(r_build, a_hist)
    values = evaluate_p(wake, bounds, xi, yv)
    index_i = {v: k for k, v in enumerate(nodes_i)}
    index_j = {v: k for k, v in enumerate(nodes_j)}
    wi, wj = catmull_rom(t), catmull_rom(u)
    rows = np.array([[index_i[a + d] for d in range(-1, 3)] for a in i])
    cols = np.array([[index_j[b + d] for d in range(-1, 3)] for b in j])
    out = {}
    for name, v in values.items():
        grid = v.reshape(len(nodes_i), len(nodes_j))
        taps = grid[rows[:, :, None], cols[:, None, :]]
        out[name] = np.einsum("pa,pb,pab->p", wi, wj, taps)
    return out, len(nodes_i), len(nodes_j)


# --- references ------------------------------------------------------------------------------

def a1_exact(xi, y, speed, diffusivity, tau, rate):
    """A1: C = (q / 2 pi K) exp(-U xi / 2K) K0(lambda r), evaluated as k0e(lambda r) exp(-lambda r - U xi/2K)."""
    lam = math.sqrt(speed ** 2 / (4 * diffusivity ** 2) + 1.0 / (diffusivity * tau))
    r = np.hypot(xi, y)
    return rate / (2 * math.pi * diffusivity) * k0e(lam * r) * np.exp(-lam * r - speed * xi / (2 * diffusivity))


def age_integral(wake: Wake, name, xi, y, a_hist):
    """The exact 1D age integral int M(a) G_sigma(a)(xi + U a, y) U da by adaptive quadrature."""
    fn = wake.contents[name]
    out = np.zeros(len(xi))
    for k, (x, yy) in enumerate(zip(xi, y)):
        a_p = -x / wake.speed
        s_p = float(wake.sigma(a_p))
        w = 15.0 * s_p / wake.speed

        def integrand(a):
            s = float(wake.sigma(a))
            return float(fn(a)) * math.exp(-((x + wake.speed * a) ** 2 + yy ** 2) / (2 * s * s)) / (2 * math.pi * s * s) * wake.speed

        lo, hi = max(0.0, a_p - w), min(a_hist, a_p + w)
        out[k] = integrate.quad(integrand, lo, hi, points=[a_p] if lo < a_p < hi else None, epsabs=0.0,
                                epsrel=1e-11, limit=400)[0]
    return out


def sample_points(wake: Wake, a_first, a_end):
    ages = np.logspace(math.log10(a_first), math.log10(a_end), N_AGES)
    q = np.linspace(-Q_MAX_SAMPLE, Q_MAX_SAMPLE, N_Q)
    aa, qq = np.meshgrid(ages, q, indexing="ij")
    aa, qq = aa.ravel(), qq.ravel()
    return aa, qq, -wake.speed * aa, qq * wake.sigma(aa)


def metric(numeric, reference, mask=None):
    peak = float(np.max(reference if mask is None else reference[mask]))
    use = reference >= 1e-2 * peak
    if mask is not None:
        use &= mask
    return float(np.max(np.abs(numeric[use] - reference[use])) / peak)


# --- cases -----------------------------------------------------------------------------------

def build_cases(params):
    width = fc.WidthLaw(params["width_law"]["s0"], params["width_law"]["kappa_K"], params["width_law"]["kappa_e"])
    tau_f = params["tau_f"]["tau_f_s"]
    ships = fc.review_ships()
    feeder = ships["fdr"]
    cases = []
    for diffusivity in (0.01, 0.1, 1.0):
        speed, rate = 4.0, 1.0
        wake = Wake(speed, 0.0, diffusivity, 0.0, {"C": lambda a, t=tau_f: np.exp(-a / t)})
        a1 = feeder.length_m / speed
        # a_end: the behind-ship asymptote at 1e-3 of its value at a1.
        f = lambda a: np.exp(-a / tau_f) / np.sqrt(a)
        a_end = a1
        while f(a_end) > 1e-3 * f(a1):
            a_end *= 1.05
        cases.append({"name": f"A1 K={diffusivity:g}", "kind": "A1", "wake": wake, "a1": a1, "a_end": a_end,
                      "diffusivity": diffusivity, "tau": tau_f, "rate": rate, "field": "C"})
    for ship_name, speed in (("fdr", 7.0), ("fdr", 9.0)):
        ship = ships[ship_name]
        sigma0, diffusivity, entrainment = width.parameters(ship.length_m, ship.beam_m, speed)
        cal = fc.film_calibration(width, ship.length_m, ship.beam_m, speed, tau_f)
        m_b0 = math.sqrt(2 * math.pi) * sigma0  # beta_0 = 1: the metric is relative
        contents = {"Gamma": lambda a, c=cal: fc.film_content(a, c["m_f0_mol_m"], c["yield_times_mb0_mol_m"], tau_f),
                    "beta": lambda a, m=m_b0: fc.bubble_content(a, m)}
        wake = Wake(speed, sigma0, diffusivity, entrainment, contents)
        a1 = ship.length_m / speed
        for field, decay in (("Gamma", tau_f), ("beta", fc.TAU_B_S)):
            peak = lambda a, n=field: contents[n](a) / wake.sigma(a)
            a_end = a1
            top = max(peak(a) for a in np.linspace(a1, 20 * decay, 400))
            while peak(a_end) > 1e-3 * top or a_end < 2 * a1:
                a_end *= 1.05
            cases.append({"name": f"A2 {ship_name} {speed:g} {field}", "kind": "A2", "wake": wake, "a1": a1,
                          "a_end": a_end, "field": field})
    return cases


def reference_values(case):
    wake = case["wake"]
    ages, q, xi, y = sample_points(wake, case["a1"], case["a_end"])
    a_hist = case["a_end"] * 1.3 + 30.0 * float(wake.sigma(case["a_end"])) / wake.speed
    if case["kind"] == "A1":
        ref = a1_exact(xi, y, wake.speed, case["diffusivity"], case["tau"], case["rate"] * wake.speed)
        exact = age_integral(wake, "C", xi, y, a_hist) * case["rate"]
        mask = None
        a2_error = float(np.max(np.abs(exact - ref)) / np.max(ref))
    else:
        sig = wake.sigma(ages)
        ref = wake.contents[case["field"]](ages) * np.exp(-y ** 2 / (2 * sig ** 2)) / (math.sqrt(2 * math.pi) * sig)
        exact = age_integral(wake, case["field"], xi, y, a_hist)
        error = np.abs(ref - exact) / np.max(exact)
        mask = error < 1e-3
        a2_error = float(np.max(error))
    return {"ages": ages, "q": q, "xi": xi, "y": y, "ref": ref, "exact": exact, "mask": mask, "a_hist": a_hist,
            "reference_check": a2_error}


def scale_rate(case, values):
    """P and G sum M ds, so with M_f0 = 1 per unit length they give A1 with q = U M_f0."""
    return values * case.get("rate", 1.0)


def halving(cases, refs, checks):
    steps = [4.0 / 2 ** k for k in range(9)]  # 4 ... 1/64
    p_metric = {c["name"]: {} for c in cases}
    for case, ref in zip(cases, refs):
        for r in steps:
            bounds = case["wake"].section_bounds(r, ref["a_hist"])
            value = scale_rate(case, evaluate_p(case["wake"], bounds, ref["xi"], ref["y"])[case["field"]])
            p_metric[case["name"]][r] = (metric(value, ref["ref"], ref["mask"]), value)
    r_p = choose(p_metric, steps)
    g_metric = {c["name"]: {} for c in cases}
    g_steps = [(4.0 / 2 ** k, 1.0 / 2 ** k) for k in range(6)]
    nodes = {}
    for case, ref in zip(cases, refs):
        for r_g, dq in g_steps:
            values, n_i, n_j = evaluate_g(case["wake"], r_g, dq, (r_p or steps[-1]) / 4, ref["a_hist"], ref["ages"], ref["q"])
            value = scale_rate(case, values[case["field"]])
            g_metric[case["name"]][r_g] = (metric(value, ref["ref"], ref["mask"]), value)
            nodes[(case["name"], r_g)] = (n_i, n_j)
    r_g = choose(g_metric, [s[0] for s in g_steps])
    return p_metric, r_p, g_metric, r_g, dict(g_steps)


def choose(metrics, steps):
    """Coarsest step with metric <= bound in every case and change to its half <= bound/2."""
    for k, r in enumerate(steps[:-1]):
        half = steps[k + 1]
        ok = True
        for by_step in metrics.values():
            value, field = by_step[r]
            _, field_half = by_step[half]
            change = float(np.max(np.abs(field - field_half)) / np.max(np.abs(field_half)))
            if value > BOUND or change > BOUND / 2:
                ok = False
                break
        if ok:
            return r
    return None


# --- conservation ----------------------------------------------------------------------------

def conservation(params, checks):
    """A turning (serpentine) track with a current; elements as Gaussians on a 2D grid of spacing
    <= sigma_min/4 over a box holding 1 - 1e-9 of the mass; totals against the analytic contents."""
    width = fc.WidthLaw(params["width_law"]["s0"], params["width_law"]["kappa_K"], params["width_law"]["kappa_e"])
    tau_f = params["tau_f"]["tau_f_s"]
    ship = fc.review_ships()["fdr"]
    speed, current = 5.0, np.array([0.3, 0.2])    # the review serpentine: 5 m/s, 96 s, +-20 deg
    sigma0, diffusivity, entrainment = width.parameters(ship.length_m, ship.beam_m, speed)
    cal = fc.film_calibration(width, ship.length_m, ship.beam_m, speed, tau_f)
    m_b0 = math.sqrt(2 * math.pi) * sigma0 * 1e-3  # beta_0 = 1e-3
    history, t = 200.0, 0.0
    nodes, weights = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(t - history, t, 101)
    tau = (0.5 * (edges[1:] + edges[:-1])[:, None] + 0.5 * np.diff(edges)[:, None] * nodes[None, :]).ravel()
    w_tau = (0.5 * np.diff(edges)[:, None] * weights[None, :]).ravel()
    omega = 2 * math.pi / 96.0
    psi = math.radians(20.0) * np.sin(omega * tau)
    psi_dot = math.radians(20.0) * omega * np.cos(omega * tau)
    # Water-frame velocity U e(psi); ground velocity adds the current. Positions by integrating
    # on a fine grid.
    fine = np.linspace(t - history, t, 400001)
    psi_f = math.radians(20.0) * np.sin(omega * fine)
    vx, vy = speed * np.cos(psi_f) + current[0], speed * np.sin(psi_f) + current[1]
    px = np.concatenate([[0.0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * np.diff(fine))])
    py = np.concatenate([[0.0], np.cumsum(0.5 * (vy[1:] + vy[:-1]) * np.diff(fine))])
    pos = np.stack([np.interp(tau, fine, px), np.interp(tau, fine, py)], axis=1)
    stern = pos - ship.length_m / 2 * np.stack([np.cos(psi), np.sin(psi)], axis=1)
    age = t - tau
    center = stern + current[None, :] * age[:, None]
    ds = speed * w_tau  # |p_dot - u_c| = U
    sig = fc.sigma_general(age, sigma0, diffusivity, entrainment)
    m_f = fc.film_content(age, cal["m_f0_mol_m"], cal["yield_times_mb0_mol_m"], tau_f)  # scaled with m_b0
    m_b = fc.bubble_content(age, m_b0)
    pad = 6.6 * sig.max()
    spacing = sig.min() / 4.0
    gx = np.arange(center[:, 0].min() - pad, center[:, 0].max() + pad, spacing)
    gy = np.arange(center[:, 1].min() - pad, center[:, 1].max() + pad, spacing)
    total_f, total_b = 0.0, 0.0
    for k in range(len(tau)):
        ex = np.exp(-(gx - center[k, 0]) ** 2 / (2 * sig[k] ** 2))
        ey = np.exp(-(gy - center[k, 1]) ** 2 / (2 * sig[k] ** 2))
        mass = ex.sum() * ey.sum() * spacing ** 2 / (2 * math.pi * sig[k] ** 2)
        total_f += mass * m_f[k] * ds[k]
        total_b += mass * m_b[k] * ds[k]
    analytic_f = integrate.quad(lambda a: speed * float(fc.film_content(a, cal["m_f0_mol_m"], cal["yield_times_mb0_mol_m"], tau_f)),
                                0, history, epsabs=0, epsrel=1e-13)[0]
    analytic_b = integrate.quad(lambda a: speed * float(fc.bubble_content(a, m_b0)), 0, history, epsabs=0, epsrel=1e-13)[0]
    # The budget form: the film content from its ODE by direct convolution (independent of the
    # closed form): M_f(a) = M_f0 e^(-a/tau_f) + int_0^a (Y_s M_b(a')/tau_b) e^(-(a - a')/tau_f) da'.
    ys_mb0 = cal["yield_times_mb0_mol_m"]

    def budget(a):
        exchange = integrate.quad(lambda s: ys_mb0 / fc.TAU_B_S * math.exp(-s / fc.TAU_B_S) * math.exp(-(a - s) / tau_f),
                                  0, a, epsabs=0, epsrel=1e-13)[0]
        return cal["m_f0_mol_m"] * math.exp(-a / tau_f) + exchange
    analytic_budget = integrate.quad(lambda a: speed * budget(a), 0, history, epsabs=0, epsrel=1e-11)[0]
    rel_f, rel_b = abs(total_f / analytic_f - 1), abs(total_b / analytic_b - 1)
    rel_budget = abs(total_f / analytic_budget - 1)
    checks.check("Conservation: film total over the box = analytic (1e-4), exchange on, turning track with current",
                 rel_f <= 1e-4, f"{rel_f:.1e}")
    checks.check("Conservation: bubble total = analytic (1e-4)", rel_b <= 1e-4, f"{rel_b:.1e}")
    checks.check("Conservation: film total = the ODE budget by direct convolution (1e-4)", rel_budget <= 1e-4,
                 f"{rel_budget:.1e}")
    # beta = 0: the element content M_f0 e^(-a/tau_f) regardless of advection and spreading.
    m_f_only = fc.film_content(age, cal["m_f0_mol_m"], 0.0, tau_f)
    total_only = 0.0
    for k in range(len(tau)):
        ex = np.exp(-(gx - center[k, 0]) ** 2 / (2 * sig[k] ** 2))
        ey = np.exp(-(gy - center[k, 1]) ** 2 / (2 * sig[k] ** 2))
        total_only += ex.sum() * ey.sum() * spacing ** 2 / (2 * math.pi * sig[k] ** 2) * m_f_only[k] * ds[k]
    analytic_only = cal["m_f0_mol_m"] * speed * tau_f * (1 - math.exp(-history / tau_f))
    rel_only = abs(total_only / analytic_only - 1)
    checks.check("Conservation: beta = 0, film total = M_f0 U tau_f (1 - e^(-T/tau_f)) (1e-4)", rel_only <= 1e-4,
                 f"{rel_only:.1e}")
    return {"history_s": history, "current_mps": current.tolist(), "grid_spacing_m": spacing, "box_m": [len(gx) * spacing, len(gy) * spacing],
            "film_relative_error": rel_f, "bubble_relative_error": rel_b, "budget_relative_error": rel_budget,
            "film_only_relative_error": rel_only}


def content_checks(params, checks):
    tau_f = params["tau_f"]["tau_f_s"]
    from scipy.integrate import solve_ivp
    m_f0, ys = 2.0, 3.0
    sol = solve_ivp(lambda a, m: [-m[0] / tau_f + ys * math.exp(-a / fc.TAU_B_S) / fc.TAU_B_S], (0, 5000), [m_f0],
                    rtol=1e-12, atol=1e-14, dense_output=True)
    ages = np.array([10.0, 100.0, 500.0, 2000.0, 5000.0])
    ode = sol.sol(ages)[0]
    closed = fc.film_content(ages, m_f0, ys, tau_f)
    printed = fc.film_content_as_printed(ages, m_f0, ys, tau_f)
    err = float(np.max(np.abs(closed / ode - 1)))
    checks.check("M_f closed form (exponentials as the ODE requires) = ODE solution (1e-8)", err <= 1e-8, f"{err:.1e}")
    near = fc.film_content(ages, m_f0, ys, fc.TAU_B_S * (1 + 1e-7))
    limit = fc.film_content(ages, m_f0, ys, fc.TAU_B_S)
    checks.check("M_f: tau_b = tau_f limit continuous (1e-6)", bool(np.allclose(near, limit, rtol=1e-6)))
    return {"ages_s": ages.tolist(), "ode": ode.tolist(), "closed_form": closed.tolist(), "as_printed": printed.tolist(),
            "max_rel_error": err}


# --- cost model and the film budget -----------------------------------------------------------

C_SEC = 90       # flops per (point, section): projection, cross distance, 2 erf, exp, weights, 2 fields
C_READ = 180     # flops per (point, ship, time) for G: wake-frame mapping (bin + 4 chords), 2D Catmull-Rom weights, 16 taps x 2 fields
C_FOAM = 10 * 20  # nearest-track search over ~10 young sections, both methods
CULL = 12.0      # sections within +-6 sigma along the track contribute (erf tails < 1e-9)
Q_MAX_STORE = 5.0
BYTES_IO = 8 + 3 * 4  # per point and time: position in, three fields out


def method_costs(r_p, r_g, dq, n_sigma_lengths, n_pts, n_t, ships):
    """Flops and DRAM bytes per block for P (with per-block bins) and G.
    n_sigma_lengths: N(max_age) of each ship (the wake length in sigma units)."""
    out = {}
    sec = [n / r_p for n in n_sigma_lengths]
    p_eff = CULL / r_p + 2
    flops_p = n_pts * n_t * ships_sum(ships, lambda s: p_eff * C_SEC + C_FOAM) + sum(sec) * 50
    bytes_p = n_pts * n_t * BYTES_IO + sum(sec) * 32 * 2
    out["P"] = {"flops": flops_p, "bytes": bytes_p, "sections": sum(sec), "memory_bytes_per_ship": max(sec) * 32 * 2}
    build_r = r_p / 4
    nodes = [(n / r_g + 4) * (2 * Q_MAX_STORE / dq + 4) for n in n_sigma_lengths]
    flops_build = sum(nodes) * (CULL / build_r + 2) * C_SEC
    flops_g = n_pts * n_t * ships_sum(ships, lambda s: C_READ + C_FOAM) + flops_build
    bytes_g = n_pts * n_t * BYTES_IO + sum(nodes) * 2 * 4 * 2 + sum(n / build_r for n in n_sigma_lengths) * 32
    out["G"] = {"flops": flops_g, "bytes": bytes_g, "nodes": sum(nodes), "build_flops": flops_build,
                "memory_bytes_per_ship": max(nodes) * 2 * 4 + max(n / build_r for n in n_sigma_lengths) * 32}
    for m in out.values():
        m["time_s"] = max(m["flops"] / fc.GPU["fp32_flops"], m["bytes"] / fc.GPU["bandwidth_bps"])
    return out


def ships_sum(ships, fn):
    return sum(fn(s) for s in range(ships))


def wake_length_sigma(params, ship_name, speed, max_age):
    width = fc.WidthLaw(params["width_law"]["s0"], params["width_law"]["kappa_K"], params["width_law"]["kappa_e"])
    ship = fc.review_ships()[ship_name]
    sigma0, diffusivity, entrainment = width.parameters(ship.length_m, ship.beam_m, speed)
    wake = Wake(speed, sigma0, diffusivity, entrainment, {})
    a, n = wake.n_table(max_age)
    return float(n[-1])


def budgets(params, r_p, r_g, dq):
    """The budget cases for both methods; default max_age per ship = max(T_K(R = 2500 m), T_D(U10 3))
    of the most expensive review ship and speed (the largest N(max_age)), used for every ship."""
    candidates = []
    for name, by_speed in params["per_ship"].items():
        for speed, p in by_speed.items():
            max_age = p["max_age_s"]["R2500_U3"]
            candidates.append((wake_length_sigma(params, name, float(speed), max_age), name, float(speed), max_age))
    worst = max(candidates)
    rows = []
    for history_label in ("60 s", "default"):
        history = 60.0 if history_label == "60 s" else worst[3]
        n_sigma = wake_length_sigma(params, worst[1], worst[2], history)
        for ships in (1, 2, 5):
            for n_pts in (1e4, 1e6):
                for n_t in (1, 4, 64):
                    costs = method_costs(r_p, r_g, dq, [n_sigma] * ships, n_pts, n_t, ships)
                    rows.append({"history": history_label, "history_s": history, "ships": ships, "N_pts": n_pts, "N_t": n_t,
                                 **{f"{m}_{k}": v for m, c in costs.items() for k, v in c.items()}})
    scene = method_costs(r_p, r_g, dq, [wake_length_sigma(params, worst[1], worst[2], worst[3])], 1e6, 1, 1)
    return {"worst_ship": {"ship": worst[1], "speed_mps": worst[2], "max_age_s": worst[3], "N_sigma_lengths": worst[0]},
            "rows": rows, "scene_sbr_row_1e6_vertices": scene}


def decide(budget):
    pick = [r for r in budget["rows"] if r["history"] == "default" and r["ships"] == 5 and r["N_pts"] == 1e6 and r["N_t"] == 4][0]
    times = {"P": pick["P_time_s"], "G": pick["G_time_s"]}
    memory_ok = {m: pick[f"{m}_memory_bytes_per_ship"] * 5 <= 0.25 * fc.GPU["memory_bytes"] for m in times}
    ranked = sorted((t, m) for m, t in times.items() if memory_ok[m])
    chosen = ranked[0][1]
    tie = len(ranked) > 1 and ranked[1][0] <= 1.5 * ranked[0][0]
    if tie:
        small = [r for r in budget["rows"] if r["history"] == "default" and r["ships"] == 5 and r["N_pts"] == 1e4 and r["N_t"] == 4][0]
        chosen = min(("P", "G"), key=lambda m: small[f"{m}_time_s"])
    return {"times_s": times, "memory_ok": memory_ok, "tie_within_1p5": tie, "chosen": chosen}


def elasticity_read_cost(run_dir):
    plane = 891 * 180 * 4  # sea_clutter kIncidenceCount x kAzimuthCount floats
    return {"flops_per_patch": 30 + 2 * 16 * 2 * 6, "note": "EOS (log, divide) + ln-E weights ~30 flops; two E nodes x "
            "16 taps x 2 flops x 6 E-dependent planes (Bragg toward/away x pol, relaxation, forcing)",
            "table_bytes_per_E_node": 12 * plane}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    arguments = parser.parse_args()
    checks = fc.Checks("film")
    params = fc.read_result(arguments.run_dir, "params")
    content = content_checks(params, checks)
    cases = build_cases(params)
    refs = []
    for case in cases:
        ref = reference_values(case)
        refs.append(ref)
        if case["kind"] == "A1":
            checks.check(f"{case['name']}: the superposition (adaptive age quadrature) = the K0 closed form (1e-6)",
                         ref["reference_check"] <= 1e-6, f"{ref['reference_check']:.1e}")
        else:
            checks.report(f"{case['name']}: A2 against the exact age integral",
                          f"max {ref['reference_check']:.1e} of max; A2 used at {int(ref['mask'].sum())}/{len(ref['mask'])} points")
    p_metric, r_p, g_metric, r_g, g_steps = halving(cases, refs, checks)
    checks.check(f"method: P meets 1 % in every case (r_P = {r_p})", r_p is not None)
    checks.check(f"method: G meets 1 % in every case (r_G = {r_g}, dq = {g_steps.get(r_g)})", r_g is not None)
    conserve = conservation(params, checks)
    budget = budgets(params, r_p, r_g, g_steps[r_g])
    decision = decide(budget)
    result = {"content": content, "cases": [{"name": c["name"], "a1_s": c["a1"], "a_end_s": c["a_end"],
                                             "reference_check": rf["reference_check"]} for c, rf in zip(cases, refs)],
              "P_metric": {n: {str(r): v[0] for r, v in d.items()} for n, d in p_metric.items()},
              "G_metric": {n: {str(r): v[0] for r, v in d.items()} for n, d in g_metric.items()},
              "r_P": r_p, "r_G": r_g, "dq": g_steps[r_g], "conservation": conserve, "budget": budget,
              "decision": decision, "elasticity_read": elasticity_read_cost(arguments.run_dir),
              "cost_constants": {"C_SEC": C_SEC, "C_READ": C_READ, "C_FOAM": C_FOAM, "CULL": CULL, "BYTES_IO": BYTES_IO,
                                 "gpu": fc.GPU}}
    fc.write_outputs(arguments.run_dir, "film", render(result), result)
    print(render(result))
    return checks.finish()


def render(r):
    names = list(r["P_metric"])
    p_steps = list(next(iter(r["P_metric"].values())))
    g_steps = list(next(iter(r["G_metric"].values())))
    lines = ["# Film and bubble transport, transport method, film budget", "",
             f"Content closed form vs ODE: {r['content']['max_rel_error']:.1e}; the printed form gives "
             f"{r['content']['as_printed']} vs ODE {r['content']['ode']}.", "",
             "## Method P: metric (fraction of max) against A1/A2 by section length r (sigma units)", "",
             fc.markdown_table(["case"] + p_steps, [[n] + [f"{r['P_metric'][n][s]:.2e}" for s in p_steps] for n in names]), "",
             f"Chosen r_P = {r['r_P']}.", "", "## Method G: metric by grid step r_G (dq = r_G/4)", "",
             fc.markdown_table(["case"] + g_steps, [[n] + [f"{r['G_metric'][n][s]:.2e}" for s in g_steps] for n in names]), "",
             f"Chosen r_G = {r['r_G']}, dq = {r['dq']}.", "", f"Conservation: {r['conservation']}", "",
             f"Method choice: {r['decision']}", "", f"Budget worst ship: {r['budget']['worst_ship']}", ""]
    rows = [[b["history"], str(b["ships"]), f"{b['N_pts']:.0e}", str(b["N_t"]), f"{b['P_flops']:.3g}", f"{b['P_time_s'] * 1e6:.3g}",
             f"{b['G_flops']:.3g}", f"{b['G_bytes']:.3g}", f"{b['G_time_s'] * 1e6:.3g}",
             f"{b['G_time_s'] * 1e6 / (b['N_pts'] * b['N_t']) * 1e3:.3g}", f"{b['G_memory_bytes_per_ship'] / 1e6:.3g}"]
            for b in r["budget"]["rows"]]
    lines += [fc.markdown_table(["history", "ships", "N_pts", "N_t", "P flops", "P us", "G flops", "G bytes", "G us",
                                 "G ns/point-time", "G MB/ship"], rows), "",
              f"scene_sbr row (1e6 vertices, 1 time, 1 ship): {r['budget']['scene_sbr_row_1e6_vertices']}", "",
              f"Elasticity-axis read: {r['elasticity_read']}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
