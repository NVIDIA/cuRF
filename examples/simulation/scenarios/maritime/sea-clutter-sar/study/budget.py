# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 3: the draft carrier budget of the sea-clutter review cases.

Per case and patch spacing Delta:
  N_p   = ceil(E_x / Delta) ceil(E_y / Delta), every patch every pulse;
  q     = max(q_T, q_S), the KHCC breaking fraction variants at the case's U10 and the
          radar's k_wb (kudryavtsev.py);
  C_wb  = the smallest c with P(Bin(N_p, q) > c) <= 1e-9, the breaker pool per row (by
          Hoeffding 1956 it bounds any patch-dependent p_i with mean q for c >= N_p q + 1);
  carriers per pulse = N_p (N_br + 1) + C_wb for N_br in {1, 2}, and their ratio.
Polarization does not change the count: HH and VV share one diagonal carrier.

    python budget.py --output-dir DIR
    python budget.py --smoke
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import kudryavtsev as kd
import numpy as np
import sea_spectrum as ss
from study_common import Checks, fmt, markdown_table, radar_wavenumber_rad_m, write_outputs

SPACINGS_M = (0.5, 1.0, 2.0, 4.0)
REGION_M = (2000.0, 2000.0)       # draft region, 2 km x 2 km
POOL_TAIL = 1e-9
# The swell review case: sea state 3 with its preset wind
# and these overrides. B_K, q and C_wb depend only on U10, so its budget equals the SS3 row's.
SWELL_SEA_STATE = 3
SWELL_OVERRIDES = {"tp_s": 14.0, "gamma": 7.0, "spreading_s_max": 75.0}


@dataclass(frozen=True)
class BudgetCase:
    name: str
    band: str
    sea_state: int
    incidence_deg: float
    look: str
    overrides: tuple = ()   # (name, value) pairs of sea_parameters overrides


def sc5_cases() -> list[BudgetCase]:
    """The review cases: X and C at 35 deg, sea states 3 and 5, upwind and crosswind; swell only;
    15 and 50 deg; a ship on sea state 3. The swell and incidence cases are X band, upwind,
    sea state 3 (swell) and 5 (incidence)."""
    cases = [BudgetCase(f"{band} SS{state} {look} 35", band, state, 35.0, look)
             for band in ("X", "C") for state in (3, 5) for look in ("upwind", "crosswind")]
    cases += [BudgetCase("X swell only 35", "X", SWELL_SEA_STATE, 35.0, "upwind",
                         tuple(SWELL_OVERRIDES.items())),
              BudgetCase("X SS5 upwind 15", "X", 5, 15.0, "upwind"),
              BudgetCase("X SS5 upwind 50", "X", 5, 50.0, "upwind"),
              BudgetCase("X ship on SS3 35 (sea only)", "X", 3, 35.0, "upwind")]
    return cases


_lgamma = np.vectorize(math.lgamma, otypes=[float])


def binomial_pool(count: int, probability: float, tail: float = POOL_TAIL) -> int:
    """The smallest c with P(Bin(count, probability) > c) <= tail, from the log pmf summed
    over the upper tail."""
    if probability <= 0.0 or count == 0:
        return 0
    if probability >= 1.0:
        return count
    mean = count * probability
    sigma = math.sqrt(count * probability * (1.0 - probability))
    low = max(0, int(math.floor(mean - 2.0 * sigma)))
    high = min(count, int(math.ceil(mean + 20.0 * sigma + 60.0)))
    k = np.arange(low, high + 1, dtype=float)
    log_pmf = (math.lgamma(count + 1.0) - _lgamma(k + 1.0) - _lgamma(count - k + 1.0)
               + k * math.log(probability) + (count - k) * math.log1p(-probability))
    pmf = np.exp(log_pmf)
    # upper[i] = P(X > k_i) = sum of pmf above k_i (the mass above `high` is far below 1e-300).
    upper = np.concatenate([np.cumsum(pmf[::-1])[::-1][1:], [0.0]])
    index = int(np.nonzero(upper <= tail)[0][0])
    return int(k[index])


def patch_count(region_m: tuple[float, float], spacing_m: float) -> int:
    return math.ceil(region_m[0] / spacing_m) * math.ceil(region_m[1] / spacing_m)


def run_study(cases=None, spacings_m=SPACINGS_M, region_m=REGION_M) -> dict:
    rows = []
    for case in cases or sc5_cases():
        sea = ss.sea_parameters(case.sea_state, **dict(case.overrides))
        wind = kd.wind_from_speed(sea.wind_speed_mps)
        k_wb = kd.breaking_wavenumber_limit(radar_wavenumber_rad_m(case.band))
        q_variants = {variant: kd.breaking_fraction_variant(wind, k_wb, variant) for variant in ("q_T", "q_S")}
        q = max(q_variants.values())  # the larger pool is the safe draft
        for spacing in spacings_m:
            patches = patch_count(region_m, spacing)
            pool = binomial_pool(patches, q)
            one, two = patches * 2 + pool, patches * 3 + pool
            rows.append({"case": case.name, "band": case.band, "sea_state": case.sea_state,
                         "overrides": dict(case.overrides), "hs_m": sea.hs_m, "tp_s": sea.tp_s,
                         "wind_speed_mps": sea.wind_speed_mps, "incidence_deg": case.incidence_deg,
                         "look": case.look, "region_m": list(region_m), "spacing_m": spacing,
                         "patches": patches, "breaking_fraction_variants": q_variants, "breaking_fraction": q,
                         "breaker_pool": pool, "carriers_one_bragg": one, "carriers_two_bragg": two,
                         "ratio": two / one})
    return {"rows": rows, "pool_tail": POOL_TAIL,
            "notes": ["q = max(q_T, q_S) at the case's U10 and the radar's k_wb",
                      f"swell only: sea state {SWELL_SEA_STATE}, preset wind, overrides "
                      + ", ".join(f"{name} {value:g}" for name, value in SWELL_OVERRIDES.items()),
                      "ship case: sea carriers only; the ship's carriers are not counted"]}


def render(result: dict) -> str:
    rows = [[r["case"], fmt(r["spacing_m"]), f"{r['patches']:,}", fmt(r["breaking_fraction"]),
             f"{r['breaker_pool']:,}", f"{r['carriers_one_bragg']:,}", f"{r['carriers_two_bragg']:,}",
             fmt(r["ratio"], 4)] for r in result["rows"]]
    return "\n".join(["# Study 3: draft carrier budget per pulse", "",
                      f"Region {result['rows'][0]['region_m'][0]:g} m x {result['rows'][0]['region_m'][1]:g} m. "
                      f"Pool: P(Bin(N_p, q) > C_wb) <= {result['pool_tail']:g}. "
                      + " ".join(f"Note: {note}." for note in result["notes"]), "",
                      markdown_table(["Case", "Delta (m)", "N_p", "q", "C_wb", "Carriers (1 Bragg)",
                                      "Carriers (2 Bragg)", "Ratio"], rows)])


def smoke() -> int:
    checks = Checks("budget")
    for count, probability in ((200, 0.05), (1000, 0.3), (50, 0.9)):
        pool = binomial_pool(count, probability)
        k = np.arange(count + 1, dtype=float)
        pmf = np.exp(math.lgamma(count + 1.0) - _lgamma(k + 1.0) - _lgamma(count - k + 1.0)
                     + k * math.log(probability) + (count - k) * math.log1p(-probability))
        tail_at_pool, tail_below = float(np.sum(pmf[pool + 1:])), float(np.sum(pmf[pool:]))
        checks.check(f"pool for Bin({count}, {probability}) is the smallest c with tail <= 1e-9 (brute force)",
                     tail_at_pool <= POOL_TAIL and (pool == 0 or tail_below > POOL_TAIL))
    checks.check("pool is 0 for q = 0", binomial_pool(10 ** 6, 0.0) == 0)
    large = binomial_pool(16_000_000, 0.02)
    checks.check("pool for a 16e6-patch region lies between the mean and mean + 7 sigma",
                 16_000_000 * 0.02 < large < 16_000_000 * 0.02 + 7 * math.sqrt(16_000_000 * 0.02 * 0.98))
    checks.check("N_p = ceil(E/Delta)^2", patch_count((2000.0, 2000.0), 0.5) == 16_000_000
                 and patch_count((1000.0, 10.0), 3.0) == 334 * 4)
    result = run_study(cases=[sc5_cases()[0], sc5_cases()[8]], spacings_m=(4.0,))
    row, swell = result["rows"]
    checks.check("q = max(q_T, q_S)", row["breaking_fraction"] == max(row["breaking_fraction_variants"].values()))
    checks.check("swell case: SS3 preset wind with Tp 14 s, gamma 7, s_max 75; budget equals the SS3 row",
                 swell["wind_speed_mps"] == 6.5 and swell["tp_s"] == 14.0
                 and swell["overrides"] == {"tp_s": 14.0, "gamma": 7.0, "spreading_s_max": 75.0}
                 and swell["breaker_pool"] == row["breaker_pool"]
                 and swell["carriers_two_bragg"] == row["carriers_two_bragg"])
    checks.check("carriers = N_p (N_br + 1) + C_wb",
                 row["carriers_one_bragg"] == 2 * row["patches"] + row["breaker_pool"]
                 and row["carriers_two_bragg"] == 3 * row["patches"] + row["breaker_pool"])
    checks.check("study pipeline runs and renders", bool(render(result)))
    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, help="write budget.md and .json here")
    parser.add_argument("--smoke", action="store_true", help="internal-consistency checks only")
    arguments = parser.parse_args()
    if arguments.smoke:
        return smoke()
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    result = run_study()
    write_outputs(arguments.output_dir, "budget", render(result), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
