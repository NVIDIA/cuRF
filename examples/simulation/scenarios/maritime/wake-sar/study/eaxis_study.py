# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The elasticity axis of sea clutter's sigma0 tables, with the Bragg spectrum in closed form, an
adaptive node rule and the u*_f/u* plane (c_tau read from damping_c4.json).

Nodes {0} U a log grid from E_lo to E_hi:
  - E_lo, the largest E with max over the Bragg and tilt band of |y - 1| <= 1e-3; the band is
    [K_LOWER = 0.01, 2 k_r,X sin 60 deg] (|y - 1| grows with k there, so the upper end decides);
  - E_hi = E(x = 0.99).
The Bragg spectrum B_K(k_B) is evaluated in closed form per patch from the damped growth
rate; the E axis carries only the band statistics (tilt and specular slope variances up and
cross, the breaking fraction q and the breakers' mean cosine). Interpolation in ln E between log
nodes, linear or PCHIP (monotone cubic); linear in E on [0, E_lo]. Node count: the smallest N
(log nodes, E_lo and E_hi included) with the TOTAL sigma0 per (band, pol) within 0.05 dB of the
exact value at every interval midpoint where the exact total is >= -40 dB, over U10 {3, 5, 7,
10, 15}, X and C, HH and VV, theta_i {20, 30, 45, 60} deg and the three looks. N is tested at
{32, 64, 128, 256, 384, 512}; a method stops once it passes at N and at the next N.

The superseded per-component rule (variant A) is in run w0-film/run1 (eaxis.md there).

    python eaxis_study.py --run-dir DIR [--workers N]
"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import film_common as fc
import numpy as np

WINDS = (3.0, 5.0, 7.0, 10.0, 15.0)
BOUND_DB = 0.05
Y_TOLERANCE = 1e-3
SHARE_FLOOR = 0.01
COUNTS = (32, 64, 128, 256, 384, 512)
METHODS = ("linear", "pchip")
SIGMA0_FLOOR = 1e-4


def band_upper_k() -> float:
    return 2.0 * fc.radar_wavenumber_rad_m("X") * math.sin(math.radians(max(fc.INCIDENCES_DEG)))


def max_y_deviation(modulus: float, k: np.ndarray) -> float:
    return float(np.max(np.abs(fc.damping_ratio(k, modulus) - 1.0)))


def lower_node() -> tuple[float, dict]:
    k = np.logspace(math.log10(fc.kd.K_LOWER_RAD_M), math.log10(band_upper_k()), 4001)
    scan = np.logspace(-9, 0, 901)
    deviation = np.array([max_y_deviation(e, k) for e in scan])
    first_above = int(np.argmax(deviation > Y_TOLERANCE))
    monotone_below = bool(np.all(np.diff(deviation[:first_above + 1]) >= 0.0))
    low, high = math.log(scan[first_above - 1]), math.log(scan[first_above])
    for _ in range(200):
        middle = 0.5 * (low + high)
        if max_y_deviation(math.exp(middle), k) <= Y_TOLERANCE:
            low = middle
        else:
            high = middle
    e_lo = math.exp(low)
    worst_k = float(k[np.argmax(np.abs(fc.damping_ratio(k, e_lo) - 1.0))])
    return e_lo, {"E_lo_N_m": e_lo, "max_abs_y_minus_1": max_y_deviation(e_lo, k), "at_k_rad_m": worst_k,
                  "band_rad_m": [float(k[0]), float(k[-1])], "monotone_below_E_lo": monotone_below}


STAT_NAMES = ("up", "cross", "q", "mean_cosine")


def _exact(task):
    """Exact sigma0 grid [band][incidence][look][pol][component] and the band statistics
    [band][up, cross, q, mean cosine] at one (U10, E)."""
    speed, modulus = task
    grid = np.zeros((len(fc.BANDS), len(fc.INCIDENCES_DEG), len(fc.LOOKS), len(fc.POLS), len(fc.COMPONENTS)))
    stats = np.zeros((len(fc.BANDS), len(STAT_NAMES)))
    for b, band in enumerate(fc.BANDS):
        state = fc.band_state(speed, modulus, band)
        stats[b] = [state.up, state.cross, state.q, state.mean_cosine]
        grid[b] = _grid_from_state(state)
    return grid, stats


def _grid_from_state(state):
    out = np.zeros((len(fc.INCIDENCES_DEG), len(fc.LOOKS), len(fc.POLS), len(fc.COMPONENTS)))
    for i, inc in enumerate(fc.INCIDENCES_DEG):
        for j, look in enumerate(fc.LOOKS):
            for p, pol in enumerate(fc.POLS):
                values = fc.sigma0(state, inc, look, pol)
                out[i, j, p] = [values[c] for c in fc.COMPONENTS]
    return out


def _variant(task):
    """Variant B: the band statistics interpolated on the E axis, the Bragg spectrum at k_B in
    closed form at the exact E."""
    speed, modulus, stats = task
    grid = np.zeros((len(fc.BANDS), len(fc.INCIDENCES_DEG), len(fc.LOOKS), len(fc.POLS), len(fc.COMPONENTS)))
    spectrum = fc.spectrum_for(speed, modulus)
    for b, band in enumerate(fc.BANDS):
        state = fc.BandState(spectrum, fc.radar_wavenumber_rad_m(band), *stats[b])
        grid[b] = _grid_from_state(state)
    return grid


class Evaluator:
    """Caches the exact grids and statistics over the winds for each E (process pool)."""

    def __init__(self, workers: int):
        self.grid: dict[float, np.ndarray] = {}
        self.stats: dict[float, np.ndarray] = {}
        self.variant: dict[tuple, np.ndarray] = {}
        self.pool = ProcessPoolExecutor(max_workers=workers)

    def ensure(self, moduli):
        missing = sorted({float(e) for e in moduli} - set(self.grid))
        tasks = [(s, e) for e in missing for s in WINDS]
        results = list(self.pool.map(_exact, tasks, chunksize=1))
        for index, e in enumerate(missing):
            chunk = results[index * len(WINDS):(index + 1) * len(WINDS)]
            self.grid[e] = np.stack([r[0] for r in chunk])
            self.stats[e] = np.stack([r[1] for r in chunk])

    def ensure_variant(self, intervals):
        keys = [(a, b, m) for a, b, m in intervals if (a, b, m) not in self.variant]
        tasks = [(s, m, 0.5 * (self.stats[a][w] + self.stats[b][w])) for a, b, m in keys
                 for w, s in enumerate(WINDS)]
        results = list(self.pool.map(_variant, tasks, chunksize=1))
        for index, key in enumerate(keys):
            self.variant[key] = np.stack(results[index * len(WINDS):(index + 1) * len(WINDS)])

    def __getitem__(self, modulus):
        return self.grid[float(modulus)]


def interval_errors(exact: np.ndarray, interpolated: np.ndarray):
    """dB error per entry: masked (component share floor, total floor) and unmasked (total floor)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.abs(10.0 * np.log10(interpolated / exact))
    error = np.where((exact == 0.0) & (interpolated == 0.0), 0.0, error)
    error = np.where(np.isnan(error), np.inf, error)
    total = exact[..., -1:]
    share = exact / np.where(total > 0, total, 1.0)
    masked = np.where(share >= SHARE_FLOOR, error, 0.0)
    masked[..., -1] = error[..., -1]
    above = total >= SIGMA0_FLOOR
    masked = np.where(above, masked, 0.0)
    raw = np.where(above, error, 0.0)
    return masked, raw, int(np.count_nonzero(~above))


def test_nodes(evaluator: Evaluator, e_lo: float, e_hi: float, count: int, variant: str):
    """variant "A" (the per-component rule): every sigma0 component interpolated; "B": statistics
    interpolated, Bragg spectrum in closed form."""
    nodes = np.exp(np.linspace(math.log(e_lo), math.log(e_hi), count))
    midpoints = np.sqrt(nodes[:-1] * nodes[1:])
    evaluator.ensure([0.0, e_lo / 2.0, *nodes, *midpoints])
    intervals = [(0.0, e_lo, e_lo / 2.0)] + [(a, b, m) for a, b, m in zip(nodes[:-1], nodes[1:], midpoints)]
    if variant == "B":
        evaluator.ensure_variant(intervals)
    worst, worst_raw, worst_total, where, below = 0.0, 0.0, 0.0, None, 0
    for a, b, m in intervals:
        exact = evaluator[m]
        interpolated = 0.5 * (evaluator[a] + evaluator[b]) if variant == "A" else evaluator.variant[(a, b, m)]
        masked, raw, skipped = interval_errors(exact, interpolated)
        below += skipped
        worst_raw = max(worst_raw, float(np.max(raw)))
        worst_total = max(worst_total, float(np.max(masked[..., -1])))
        if float(np.max(masked)) > worst or where is None:
            worst = max(worst, float(np.max(masked)))
            index = np.unravel_index(int(np.argmax(masked)), masked.shape)
            where = {"E_mid_N_m": m, "U10_mps": WINDS[index[0]], "band": fc.BANDS[index[1]],
                     "incidence_deg": fc.INCIDENCES_DEG[index[2]], "look": list(fc.LOOKS)[index[3]],
                     "pol": fc.POLS[index[4]], "component": fc.COMPONENTS[index[5]],
                     "exact": exact[index[:-1]].tolist(), "interpolated": interpolated[index[:-1]].tolist()}
    return {"count": count, "variant": variant, "worst_db": worst, "worst_unmasked_db": worst_raw,
            "worst_total_db": worst_total, "passes_total": worst_total <= BOUND_DB,
            "worst_case": where, "passes": worst <= BOUND_DB, "below_floor_entries": below,
            "entries": len(intervals) * int(np.prod(evaluator[0.0].shape[:-1])), "nodes_N_m": nodes.tolist()}


def smallest_count(evaluator, e_lo, e_hi, variant, limit, key="passes", trials=None):
    trials = {} if trials is None else trials
    count = 2
    while True:
        if count not in trials:
            trials[count] = test_nodes(evaluator, e_lo, e_hi, count, variant)
        print(f"{variant} N = {count}: worst {trials[count]['worst_db']:.4f} dB, total {trials[count]['worst_total_db']:.4f} dB", flush=True)
        if trials[count][key]:
            break
        count *= 2
        if count > limit:
            return None, trials
    low, high = count // 2, count
    while high - low > 1:
        middle = (low + high) // 2
        if middle not in trials:
            trials[middle] = test_nodes(evaluator, e_lo, e_hi, middle, variant)
        print(f"{variant} N = {middle}: worst {trials[middle]['worst_db']:.4f} dB, total {trials[middle]['worst_total_db']:.4f} dB", flush=True)
        if trials[middle][key]:
            high = middle
        else:
            low = middle
    return high, trials


def cutoff_example():
    """The evidence for variant A's failure: the Bragg term across the moving viscous cutoff."""
    rows = []
    for e in np.exp(np.linspace(math.log(0.0130), math.log(0.0150), 9)):
        state = fc.band_state(3.0, float(e), "C")
        v = fc.sigma0(state, 20.0, "downwind", "VV")
        rows.append({"E_N_m": float(e), **{c: v[c] for c in fc.COMPONENTS}})
    k = 2.0 * fc.radar_wavenumber_rad_m("C") * math.sin(math.radians(20.0))
    return {"case": "U10 3 m/s, C, 20 deg, downwind, VV", "k_bragg_rad_m": k,
            "inverse_n_at_k_bragg": float(fc.kd.inverse_n(k)), "rows": rows}


def _exact_a7(task):
    """Exact grid [band][inc][look][pol][comp], statistics [band][4] and u*_f/u* at (U10, E)."""
    speed, modulus, c_tau = task
    fc.set_c_tau(c_tau)
    grid, stats = _exact((speed, modulus))
    return grid, stats, fc.friction_ratio(speed, modulus)


def _approx_a7(task):
    """The per-patch evaluation at E: statistics and u*_f/u* from the axis, Bragg B_K(k_B) in
    closed form at E with the interpolated u*_f."""
    speed, modulus, band, stats, ratio, c_tau = task
    fc.set_c_tau(c_tau)
    spectrum = fc.spectrum_for(speed, modulus, ratio=ratio)
    return _grid_from_state(fc.BandState(spectrum, fc.radar_wavenumber_rad_m(band), *stats))


REVIEW_WINDS = (3.0, 5.0, 7.0, 10.0, 15.0)
MAX_ROUNDS = 40


PROBES = (0.25, 0.5, 0.75)  # the midpoint and both quarter points (--rule midpoint: as run4)


def probe_energy(a, c, t):
    """The probe at fraction t of [a, c]: in ln E between log nodes, in E on [0, E_lo]."""
    return (1 - t) * a + t * c if a == 0.0 else math.exp((1 - t) * math.log(a) + t * math.log(c))


def adaptive_axis(pool, e_lo, e_hi, c_tau):
    """Per (U10, band, pol), start from {0} U 32 log nodes and bisect in ln E every
    interval whose midpoint or either quarter point has a total sigma0 error above 0.05 dB (exact
    total >= -40 dB); interpolation linear in ln E (linear in E on [0, E_lo])."""
    cache = {}

    def ensure(points):
        missing = sorted({p for p in points if p not in cache})
        for key, value in zip(missing, pool.map(_exact_a7, [(u, e, c_tau) for u, e in missing], chunksize=2)):
            cache[key] = value

    start = [0.0] + list(np.exp(np.linspace(math.log(e_lo), math.log(e_hi), 32)))
    cases = {(u, b, p): {"nodes": list(start), "open": [(start[i], start[i + 1]) for i in range(len(start) - 1)],
                         "worst": 0.0, "where": None, "unconverged": []}
             for u in REVIEW_WINDS for b in range(len(fc.BANDS)) for p in range(len(fc.POLS))}
    ensure([(u, e) for u in REVIEW_WINDS for e in start])
    for round_ in range(MAX_ROUNDS):
        work = {}
        for (u, b, p), case in cases.items():
            for a, c in case["open"]:
                for t in PROBES:
                    work.setdefault((u, b, a, c, t), probe_energy(a, c, t))
        if not work:
            break
        ensure([(u, e) for (u, b, a, c, t), e in work.items()])
        keys = list(work)
        tasks = []
        for (u, b, a, c, t) in keys:
            stats = (1 - t) * cache[(u, a)][1][b] + t * cache[(u, c)][1][b]
            ratio = (1 - t) * cache[(u, a)][2] + t * cache[(u, c)][2]
            tasks.append((u, work[(u, b, a, c, t)], fc.BANDS[b], stats, ratio, c_tau))
        approx = dict(zip(keys, pool.map(_approx_a7, tasks, chunksize=2)))
        for (u, b, p), case in cases.items():
            still = []
            for a, c in case["open"]:
                worst, where = 0.0, None
                for t in PROBES:
                    e = work[(u, b, a, c, t)]
                    exact = cache[(u, e)][0][b][..., p, -1]
                    interp = approx[(u, b, a, c, t)][..., p, -1]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        error = np.abs(10.0 * np.log10(interp / exact))
                    error = np.where(exact >= SIGMA0_FLOOR, np.where(np.isnan(error), np.inf, error), 0.0)
                    if float(np.max(error)) >= worst:
                        index = np.unravel_index(int(np.argmax(error)), error.shape)
                        worst, where = float(np.max(error)), {"E_N_m": e, "t": t, "incidence_deg": fc.INCIDENCES_DEG[index[0]],
                                                             "look": list(fc.LOOKS)[index[1]]}
                if worst > BOUND_DB:
                    if round_ == MAX_ROUNDS - 1:
                        case["unconverged"].append((a, c, worst))
                        continue
                    m = probe_energy(a, c, 0.5)
                    case["nodes"].append(m)
                    still += [(a, m), (m, c)]
                elif worst > case["worst"]:
                    case["worst"], case["where"] = worst, where
            case["open"] = still
        print(f"round {round_}: {sum(len(c['open']) for c in cases.values())} open intervals", flush=True)
    return cases, cache


def quarter_points(pool, cases, c_tau, cache):
    """The error at the quarter points of each case's own final intervals (linear weights 1/4, 3/4 in
    ln E, in E on [0, E_lo]); a report, and under the default rule (A-15) a confirmation."""
    jobs = {}
    owned = {}
    for (u, b, p), case in cases.items():
        nodes = sorted(set(case["nodes"]))
        owned[(u, b, p)] = []
        for a, c in zip(nodes[:-1], nodes[1:]):
            for t in (0.25, 0.75):
                jobs.setdefault((u, b, a, c, t), probe_energy(a, c, t))
                owned[(u, b, p)].append((u, b, a, c, t))
    missing = sorted({(u, e) for (u, b, a, c, t), e in jobs.items() if (u, e) not in cache})
    for key, value in zip(missing, pool.map(_exact_a7, [(u, e, c_tau) for u, e in missing], chunksize=4)):
        cache[key] = value
    keys = list(jobs)
    tasks = []
    for (u, b, a, c, t) in keys:
        stats = (1 - t) * cache[(u, a)][1][b] + t * cache[(u, c)][1][b]
        ratio = (1 - t) * cache[(u, a)][2] + t * cache[(u, c)][2]
        tasks.append((u, jobs[(u, b, a, c, t)], fc.BANDS[b], stats, ratio, c_tau))
    approx = dict(zip(keys, pool.map(_approx_a7, tasks, chunksize=4)))
    out = {}
    for (u, b, p), case in cases.items():
        worst, count, where = 0.0, 0, None
        for key in owned[(u, b, p)]:
            e = jobs[key]
            exact = cache[(u, e)][0][b][..., p, -1]
            interp = approx[key][..., p, -1]
            with np.errstate(divide="ignore", invalid="ignore"):
                error = np.abs(10.0 * np.log10(interp / exact))
            error = np.where(exact >= SIGMA0_FLOOR, np.where(np.isnan(error), np.inf, error), 0.0)
            if float(np.max(error)) > BOUND_DB:
                count += 1
            if float(np.max(error)) > worst:
                worst, where = float(np.max(error)), {"E_N_m": e}
        out[f"U{u:g} {fc.BANDS[b]} {fc.POLS[p]}"] = {"worst_db": worst, "points_over_bound": count, "where": where}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rule", choices=("A-15", "midpoint"), default="A-15")
    parser.add_argument("--stem", default="eaxis")
    arguments = parser.parse_args()
    global PROBES
    if arguments.rule == "midpoint":
        PROBES = (0.5,)
    config = fc.configure_from_run(arguments.run_dir)
    c_tau = fc.C_TAU
    checks = fc.Checks("eaxis")
    e_lo, lo_info = lower_node()
    e_hi = fc.E_CAP_N_M
    checks.check("E_hi = E(x = 0.99) = 1.97 N/m", abs(e_hi - 1.969) < 1e-3, f"{e_hi:.5f} N/m")
    with ProcessPoolExecutor(max_workers=arguments.workers, initializer=fc.configure,
                             initargs=(fc.C_TAU, fc.DAMPING_FORM, fc.BREAKING_SUPPRESSION)) as pool:
        cases, cache = adaptive_axis(pool, e_lo, e_hi, c_tau)
        quarter = quarter_points(pool, cases, c_tau, cache)
    evaluations = len(cache)
    rows, per_case = [], {}
    union = {}
    for (u, b, p), case in sorted(cases.items()):
        nodes = sorted(set(case["nodes"]))
        union.setdefault((u, b), set()).update(nodes)
        per_case[f"U{u:g} {fc.BANDS[b]} {fc.POLS[p]}"] = {"nodes": len(nodes), "worst_db": case["worst"], "where": case["where"],
                                                          "unconverged": case["unconverged"]}
        rows.append([f"{u:g}", fc.BANDS[b], fc.POLS[p], str(len(nodes)), fc.fmt(case["worst"], 4), str(len(case["unconverged"]))])
    converged = all(not c["unconverged"] for c in cases.values())
    checks.check("every review case converges to 0.05 dB within the round limit", converged)
    union_counts = {f"U{u:g} {fc.BANDS[b]}": len(v) for (u, b), v in sorted(union.items())}
    largest = max(union_counts.values())
    cap = 64 if largest <= 64 else 1 << (largest - 1).bit_length()  # 64 unless the need exceeds it
    memory = {"scalars_per_node": 2 * 4 + 1, "bytes_per_node_fp32": (2 * 4 + 1) * 4,
              "bytes_at_cap": cap * (2 * 4 + 1) * 4,
              "note": "per run sea (U10): four statistics per band and u*_f/u*; the Bragg term is closed-form per patch"}
    result = {"c_tau": c_tau, "E_lo": lo_info, "E_hi_N_m": e_hi, "bound_db": BOUND_DB, "sigma0_floor": SIGMA0_FLOOR,
              "start_nodes": 33, "per_case": per_case, "union_nodes_per_wind_band": union_counts,
              "node_cap_proposed": cap, "largest_union": largest, "memory": memory, "exact_evaluations": evaluations,
              "nodes_by_wind_band": {f"U{u:g} {fc.BANDS[b]}": sorted(v) for (u, b), v in union.items()},
              "quarter_points_Q84": quarter, "film_model": config}
    markdown = ("# Elasticity axis (adaptive); film model " + f"{config}, c_tau {c_tau:g}" + "\n\n"
                f"E_lo = {e_lo:.4e} N/m, E_hi = {e_hi:.4f} N/m; start {{0}} U 32 log nodes; bisection in ln E of every "
                "interval whose midpoint or quarter-point total sigma0 error exceeds 0.05 dB (exact total >= -40 dB); linear in ln E.\n\n"
                + fc.markdown_table(["U10", "band", "pol", "nodes", "worst dB (accepted intervals)", "unconverged"], rows)
                + "\n\nFinal-interval quarter points (the rule accepts only intervals whose three probes pass; worst dB, points over 0.05 dB): "
                + str({k: (round(v["worst_db"], 4), v["points_over_bound"]) for k, v in quarter.items()})
                + f"\n\nNodes per (U10, band), union over pol: {union_counts}. Proposed cap: {cap} "
                  f"(largest {largest}, rounded up to a power of two). Memory: {memory}.\n")
    result["rule"] = arguments.rule
    fc.write_outputs(arguments.run_dir, arguments.stem, markdown, result)
    print(markdown)
    return checks.finish()


if __name__ == "__main__":
    sys.exit(main())
