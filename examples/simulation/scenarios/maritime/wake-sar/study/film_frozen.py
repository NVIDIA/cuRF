# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frozen option, film half: the frozen option against per-pulse evaluation for Gamma, beta and
the stern foam f, and the film term of the sigma0-weighted metric, on the three assumed cases.

  - The review ship (the feeder) on the tracks of the review campaign (config/cases.yaml).
    straight: 6 m/s; turning: 5 m/s on psi = 20 deg sin(2 pi t/96 s), t_ref at psi = 0 (the
    largest yaw rate); stopped: decelerating linearly from 4 m/s to 0 over 60 s, stopped 120 s
    before t_ref. No current. (Earlier runs used a 147.2 m hull at 15 and 10 m/s with a 120 s
    period and an 81.2 m hull stopping from 5 m/s; their meshes are not distributed, and this
    script reads dimensions only.)
  - Foam from emitting track points only, tau_foam at the emission speed, capped at 10.4 s; film
    contents by the peak calibration rule.
  - Per-ship transport parameters (sigma0, K, w_e, M_f0, Y_s M_b0, tau_foam) are those of the
    ship's nominal speed (6, 5, 4 m/s), constant along the track (the width and content
    rules are written for a constant speed). beta_0 = 1e-3; e_F of beta does not depend on it.
  - History: max_age = T_D at U10 = 3 m/s for the ship at its nominal speed (the longest fade).
  - Fields by method P (sections of one sigma) on curved tracks: chords between the element
    centers, the content of each section spread uniformly along its chord.
  - Sample points: along the per-pulse wake's center curve at steps of one sigma, 21 offsets
    q = n/sigma in [-5, 5], area weights ds dn; the foam on a 1 m grid around the stern.
  - The film term of the sigma0 metric: |C(Gamma_frozen) - C(Gamma_pp)|, C from the damped
    composite at X, VV, theta_i 30 deg, upwind, U10 3 and 7 m/s (interpolated in ln E on 241
    exact nodes), rms over the Gamma wake region.

    python film_frozen.py --run-dir DIR
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import film_common as fc
import numpy as np
from params_study import fade_age
from scipy.special import erf

OFFSETS_S = (0.55, 5.0, 30.0)
BETA0 = 1e-3
TURN_PERIOD_S = 96.0     # the review campaign's serpentine (8 m/s, yaw +-20 deg)


class Track:
    """Reference-point track p(t), heading psi(t) on a fine grid; stern at -L/2 on the axis."""

    def __init__(self, kind, speed, stern_offset, t_start, t_end, dt=0.02):
        self.kind, self.speed = kind, speed
        self.grid = np.arange(t_start, t_end + dt, dt)
        g = self.grid
        if kind == "turning":
            psi = math.radians(20.0) * np.sin(2 * math.pi * g / TURN_PERIOD_S)
            u = np.full_like(g, speed)
        elif kind == "stopped":
            psi = np.zeros_like(g)
            u = np.clip(speed * (-120.0 - g) / 60.0, 0.0, speed)
        else:
            psi = np.zeros_like(g)
            u = np.full_like(g, speed)
        vx, vy = u * np.cos(psi), u * np.sin(psi)
        x = np.concatenate([[0.0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * dt)])
        y = np.concatenate([[0.0], np.cumsum(0.5 * (vy[1:] + vy[:-1]) * dt)])
        zero = int(np.argmin(np.abs(g)))
        self.x, self.y, self.psi, self.u = x - x[zero], y - y[zero], psi, u
        s = np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * dt)])
        self.s = s  # water-relative track length
        self.stern_offset = stern_offset

    def pose(self, t):
        t = np.asarray(t, dtype=float)
        return (np.stack([np.interp(t, self.grid, self.x), np.interp(t, self.grid, self.y)], axis=-1),
                np.interp(t, self.grid, self.psi))

    def stern(self, t):
        p, psi = self.pose(t)
        return p + self.stern_offset * np.stack([np.cos(psi), np.sin(psi)], axis=-1)

    def length(self, t):
        return np.interp(np.asarray(t, dtype=float), self.grid, self.s)


class Transport:
    def __init__(self, width, ship, speed, tau_f):
        self.sigma0, self.diffusivity, self.entrainment = width.parameters(ship.length_m, ship.beam_m, speed)
        cal = fc.film_calibration(width, ship.length_m, ship.beam_m, speed, tau_f)
        self.m_f0, self.ys_mb0, self.tau_f = cal["m_f0_mol_m"], cal["yield_times_mb0_mol_m"], tau_f
        self.m_b0 = BETA0 * math.sqrt(2 * math.pi) * self.sigma0
        self.speed, self.beam = speed, ship.beam_m
        self.tau_foam = fc.foam_decay_time(ship.beam_m, speed)
        self.sigma_foam = ship.beam_m / 2.355

    def sigma(self, a):
        return fc.sigma_general(a, self.sigma0, self.diffusivity, self.entrainment)

    def contents(self, a):
        return {"Gamma": fc.film_content(a, self.m_f0, self.ys_mb0, self.tau_f), "beta": fc.bubble_content(a, self.m_b0)}

    def section_ages(self, max_age, r=1.0):
        a = np.linspace(0.0, max_age, 200001)
        n = np.concatenate([[0.0], np.cumsum(np.diff(a) * self.speed / self.sigma(0.5 * (a[1:] + a[:-1])))])
        return np.unique(np.interp(np.arange(int(math.ceil(n[-1] / r)) + 1) * r, n, a))


def fields_p(track: Track, transport: Transport, t, max_age, points):
    """Gamma and beta at points (m, 2) at time t by method P on the curved track."""
    ages = transport.section_ages(max_age)
    centers = track.stern(t - ages)
    a0, a1 = ages[:-1], ages[1:]
    am = 0.5 * (a0 + a1)
    sm = transport.sigma(am)
    weight_ds = track.length(t - a0) - track.length(t - a1)  # int ds over the section
    content = transport.contents(am)
    start, end = centers[1:], centers[:-1]  # older end first
    d = end - start
    length = np.hypot(d[:, 0], d[:, 1])
    unit = d / np.where(length > 1e-9, length, 1.0)[:, None]
    out = {k: np.zeros(len(points)) for k in content}
    for chunk in np.array_split(np.arange(len(points)), max(1, len(points) // 256)):
        rel = points[chunk, None, :] - start[None, :, :]
        along = rel[..., 0] * unit[None, :, 0] + rel[..., 1] * unit[None, :, 1]
        cross2 = np.maximum(rel[..., 0] ** 2 + rel[..., 1] ** 2 - along ** 2, 0.0)
        s = sm[None, :]
        moving = length[None, :] > 1e-9
        integral = np.where(moving, 0.5 * (erf((length[None, :] - along) / (math.sqrt(2) * s)) + erf(along / (math.sqrt(2) * s)))
                            / np.where(moving, length[None, :], 1.0),
                            np.exp(-along ** 2 / (2 * s * s)) / (math.sqrt(2 * math.pi) * s))
        w = integral * np.exp(-cross2 / (2 * s * s)) / (math.sqrt(2 * math.pi) * s) * weight_ds[None, :]
        for k in content:
            out[k][chunk] = w @ content[k]
    return out


def foam_field(track: Track, transport: Transport, t, points, horizon):
    """f = f0 exp(-a*/tau_foam) exp(-n*^2 / (2 sigma_foam^2)), (a*, n*) of the
    youngest nearest point of the emitting stern track (water-relative speed > 0), with
    tau_foam = min(2B / (U_w(tau*) ln 10), 10.4 s) at the emission speed. Searched over ages
    <= horizon."""
    ages = np.arange(0.0, horizon, 0.05)
    trail = track.stern(t - ages)
    speed = np.interp(t - ages, track.grid, track.u)
    emitting = (speed[:-1] > 0.0) & (speed[1:] > 0.0)
    seg_a, seg_b = trail[:-1][emitting], trail[1:][emitting]
    seg_age = ages[:-1][emitting]
    seg_tau = np.minimum(2.0 * transport.beam / (np.maximum(0.5 * (speed[:-1] + speed[1:])[emitting], 1e-12) * math.log(10.0)),
                         fc.FOAM_DECAY_CAP_S)
    out = np.zeros(len(points))
    if len(seg_a) == 0:
        return out
    d = seg_b - seg_a
    l2 = np.maximum((d ** 2).sum(axis=1), 1e-18)
    for chunk in np.array_split(np.arange(len(points)), max(1, len(points) // 512)):
        rel = points[chunk, None, :] - seg_a[None]
        u = np.clip((rel * d[None]).sum(axis=2) / l2[None], 0.0, 1.0)
        near = seg_a[None] + u[..., None] * d[None]
        dist2 = ((points[chunk, None, :] - near) ** 2).sum(axis=2)
        best = np.argmin(dist2, axis=1)  # first minimum = youngest
        rows = np.arange(len(chunk))
        age = seg_age[best] + u[rows, best] * 0.05
        out[chunk] = np.exp(-age / seg_tau[best]) * np.exp(-dist2[rows, best] / (2 * transport.sigma_foam ** 2))
    return out


def sample_points(track, transport, t, max_age):
    ages = transport.section_ages(max_age)
    centers = track.stern(t - ages)
    tangent = np.gradient(centers, axis=0)
    norm = np.hypot(tangent[:, 0], tangent[:, 1])
    _, psi = track.pose(t - ages)
    fallback = np.stack([-np.cos(psi), -np.sin(psi)], axis=1)
    tangent = np.where(norm[:, None] > 1e-9, tangent / np.where(norm > 1e-9, norm, 1.0)[:, None], fallback)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    ds = np.maximum(np.gradient(np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(centers, axis=0).T))])), 1e-3)
    q = np.linspace(-5, 5, 21)
    sig = transport.sigma(ages)
    pts = centers[:, None, :] + (q[None, :, None] * sig[:, None, None]) * normal[:, None, :]
    area = (ds * sig * (q[1] - q[0]))[:, None] * np.ones_like(q)[None, :]
    return pts.reshape(-1, 2), area.ravel()


def foam_points(track, transport, t):
    p, psi = track.pose(t)
    b = transport.beam
    xs = np.arange(-6 * b, 2 * b, 1.0)
    ys = np.arange(-5 * transport.sigma_foam, 5 * transport.sigma_foam, 1.0)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    c, s = math.cos(psi), math.sin(psi)
    stern = track.stern(t)
    pts = np.stack([stern[0] + c * xx - s * yy, stern[1] + s * xx + c * yy], axis=-1).reshape(-1, 2)
    return pts, np.full(len(pts), 1.0)


def frozen_map(track, t, t_ref, points):
    p, psi = track.pose(t)
    p0, psi0 = track.pose(t_ref)
    d = points - p
    c, s = math.cos(-psi), math.sin(-psi)
    body = np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], axis=1)
    c0, s0 = math.cos(psi0), math.sin(psi0)
    return np.stack([p0[0] + c0 * body[:, 0] - s0 * body[:, 1], p0[1] + s0 * body[:, 0] + c0 * body[:, 1]], axis=1)


def field_error(frozen, pp, area):
    region = np.abs(pp) >= 1e-3 * np.max(np.abs(pp))
    return float(np.sqrt(np.sum(area[region] * (frozen[region] - pp[region]) ** 2) / np.sum(area[region] * pp[region] ** 2)))


def contrast_tables():
    moduli = np.concatenate([[0.0], np.logspace(-7, math.log10(fc.E_CAP_N_M), 240)])
    tables = {}
    for wind in (3.0, 7.0):
        clean = fc.sigma0(fc.band_state(wind, 0.0, "X"), 30.0, "upwind", "VV")["total"]
        values = [0.0] + [float(fc.db(fc.sigma0(fc.band_state(wind, e, "X"), 30.0, "upwind", "VV")["total"] / clean))
                          for e in moduli[1:]]
        tables[wind] = (moduli, np.array(values))
    return tables


def contrast_of(gamma, table):
    moduli, values = table
    e = fc.langmuir_modulus(np.maximum(gamma, 0.0))
    floor = -60.0  # a fully damped (zero) sigma0 counts as -60 dB
    v = np.where(np.isfinite(values), values, floor)
    out = np.interp(np.log(np.maximum(e, 1e-12)), np.log(np.maximum(moduli, 1e-12)), v)
    return np.where(e < moduli[1], v[0] + (v[1] - v[0]) * e / moduli[1], out)


def _task(job):
    name, ship_name, speed, max_age, t, width_triple, tau_f, tables, calibration = job
    fc.CALIBRATION_RULE = calibration
    ship = fc.review_ships()[ship_name]
    width = fc.WidthLaw(*width_triple)
    transport = Transport(width, ship, speed, tau_f)
    track = Track(name, speed, -ship.length_m / 2, -max_age - 200.0, 100.0)
    horizon = min(max_age, 30.0 * fc.FOAM_DECAY_CAP_S)
    if t == 0.0:
        f_ref = foam_field(track, transport, 0.0, foam_points(track, transport, 0.0)[0], horizon)
        g = np.linspace(-0.55, 0.55, 1101)
        _, psi = track.pose(g)
        u = np.interp(g, track.grid, track.u)
        u_ref = float(np.interp(0.0, track.grid, track.u))
        diag = {"total_turn_deg": float(np.degrees(np.sum(np.abs(np.diff(psi))))),
                "net_turn_deg": float(np.degrees((psi[-1] - psi[0] + math.pi) % (2 * math.pi) - math.pi)),
                "speed_change": float(np.max(np.abs(u - u_ref)) / u_ref) if u_ref > 0 else "U(t_ref) = 0",
                "foam_max_at_t_ref": float(np.max(f_ref)), "tau_foam_s": transport.tau_foam}
        return name, t, diag
    pts, area = sample_points(track, transport, t, max_age)
    pp = fields_p(track, transport, t, max_age, pts)
    fr = fields_p(track, transport, 0.0, max_age, frozen_map(track, t, 0.0, pts))
    fpts, farea = foam_points(track, transport, t)
    f_pp = foam_field(track, transport, t, fpts, horizon)
    f_fr = foam_field(track, transport, 0.0, frozen_map(track, t, 0.0, fpts), horizon)
    entry = {"e_Gamma": field_error(fr["Gamma"], pp["Gamma"], area), "e_beta": field_error(fr["beta"], pp["beta"], area),
             "e_f": field_error(f_fr, f_pp, farea) if np.max(f_pp) > 0 else None, "points": len(pts)}
    region = pp["Gamma"] >= 1e-3 * pp["Gamma"].max()
    for wind, table in tables.items():
        diff = np.abs(contrast_of(fr["Gamma"], table) - contrast_of(pp["Gamma"], table))
        entry[f"eps_sigma_film_U{wind:g}_db"] = float(np.sqrt(np.sum(area[region] * diff[region] ** 2) / np.sum(area[region])))
    print(name, t, {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in entry.items()}, flush=True)
    return name, t, entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=19)
    parser.add_argument("--params-run", type=Path, help="read params.json from this run (default: --run-dir)")
    parser.add_argument("--calibration", choices=("A-6", "a1"), default="A-6",
                        help="film content rule; a1 selects the superseded a1 rule")
    arguments = parser.parse_args()
    fc.CALIBRATION_RULE = arguments.calibration
    config = fc.configure_from_run(arguments.run_dir)
    checks = fc.Checks("frozen")
    checks.report("film model (c_tau, damping model)", f"{config}")
    params = fc.read_result(arguments.params_run or arguments.run_dir, "params")
    triple = (params["width_law"]["s0"], params["width_law"]["kappa_K"], params["width_law"]["kappa_e"])
    width = fc.WidthLaw(*triple)
    tau_f = params["tau_f"]["tau_f_s"]
    ships = fc.review_ships()
    tables = contrast_tables()
    cases = {"straight": ("fdr", 9.0), "turning": ("fdr", 8.0), "stopped": ("fdr", 7.0)}
    max_ages = {name: fade_age(width, ships[s], u, 3.0, tau_f) for name, (s, u) in cases.items()}
    jobs = [(name, s, u, max_ages[name], t, triple, tau_f, tables, arguments.calibration) for name, (s, u) in cases.items()
            for t in [0.0] + [sign * o for sign in (-1.0, 1.0) for o in OFFSETS_S]]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        outputs = list(pool.map(_task, jobs))
    results = {name: {"ship": s, "speed_mps": u, "max_age_s": max_ages[name], "rows": {}} for name, (s, u) in cases.items()}
    for name, t, entry in outputs:
        if t == 0.0:
            results[name]["diagnostics"] = entry
        else:
            results[name]["rows"][f"{t:+g}"] = entry
    straight = results["straight"]["rows"]
    worst = max(max(v for k, v in row.items() if k.startswith("e_") and v is not None) for row in straight.values())
    checks.check("straight track: frozen = per-pulse for Gamma, beta, f (e_F <= 1e-9)", worst <= 1e-9, f"{worst:.1e}")
    stopped_f = results["stopped"]["diagnostics"]["foam_max_at_t_ref"]
    checks.check("foam cap: stopped feeder, max stern foam f at t_ref (120 s after stopping) <= exp(-120/10.4)",
                 stopped_f <= math.exp(-120.0 / fc.FOAM_DECAY_CAP_S) * (1 + 1e-9), f"max f = {stopped_f:.3e}")
    fc.write_outputs(arguments.run_dir, "frozen", render(results), results)
    print(render(results))
    return checks.finish()


def render(results):
    lines = ["# Frozen option, film half", ""]
    for name, r in results.items():
        lines += [f"## {name}: {r['ship']} at {r['speed_mps']:g} m/s, max_age {r['max_age_s']:.0f} s; diagnostics {r['diagnostics']}", ""]
        header = ["t - t_ref (s)", "e_Gamma", "e_beta", "e_f", "eps_sigma film U3 (dB)", "eps_sigma film U7 (dB)"]
        rows = [[k, f"{v['e_Gamma']:.3g}", f"{v['e_beta']:.3g}", "n/a" if v["e_f"] is None else f"{v['e_f']:.3g}",
                 f"{v['eps_sigma_film_U3_db']:.3g}", f"{v['eps_sigma_film_U7_db']:.3g}"] for k, v in r["rows"].items()]
        lines += [fc.markdown_table(header, rows), ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
