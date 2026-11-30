# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks P2 to P6 of the low-rank correction (study stage 3) from the
meta.json files of lowrank_realizations.sh. Usage:

  python lowrank_checks.py RUN_DIR
"""

import json
import math
import sys
from pathlib import Path

# P3 expected skewness: the exact second-order skewness (stage 1) times the stage 1b ratio.
EXPECTED_SKEWNESS = {"10km-sea5": 0.1287, "2km-sea5": 0.1287, "20km-sea3": 0.0931,
                     "10km-sea1": 0.0434}


def mean_and_error(values):
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def main():
    run = Path(sys.argv[1])
    metas = {}
    for path in sorted(run.glob("*/meta.json")):
        name, seed = path.parent.name.rsplit("-seed", 1)
        metas.setdefault(name, {})[int(seed)] = json.loads(path.read_text())

    print("| Check | Case | Measured | Expected | Tolerance | Pass |")
    print("|---|---|---|---|---|---|")
    worst = {"residual": 0.0, "orthogonality": 0.0, "nystrom": 0.0}
    for name, by_seed in metas.items():
        for meta in by_seed.values():
            # The diagnostics sit under "low_rank" or directly in the second_order block.
            second_order = meta["second_order"]
            low_rank = second_order.get("low_rank", second_order)
            if "max_residual_ratio" in low_rank:
                worst["residual"] = max(worst["residual"], low_rank["max_residual_ratio"])
                worst["orthogonality"] = max(worst["orthogonality"], low_rank["max_orthogonality_error"])
            if "max_nystrom_error" in low_rank:
                worst["nystrom"] = max(worst["nystrom"], low_rank["max_nystrom_error"])
            else:
                worst["nystrom"] = None
    for key, tolerance in (("residual", 1e-8), ("orthogonality", 1e-10), ("nystrom", 1e-8)):
        if worst[key] is None:
            print(f"| P2 {key} | all | not reported (tested in ocean_surface.low_rank.expansion) | | | |")
            continue
        print(f"| P2 {key} | all | {worst[key]:.1e} | 0 | {tolerance:g} | "
              f"{'yes' if worst[key] <= tolerance else 'NO'} |")

    for case, expected in EXPECTED_SKEWNESS.items():
        rank8 = metas.get(f"{case}-rank8", {})
        off = metas.get(f"{case}-off", {})
        if not rank8:
            continue
        moments = {s: m["frames"][0]["moments"] for s, m in rank8.items()}
        skew, skew_error = mean_and_error([m["elevation"]["skewness"] for m in moments.values()])
        tolerance = 3 * skew_error + 0.005
        print(f"| P3 skewness | {case} | {skew:.4f} ± {skew_error:.4f} | {expected:.4f} | "
              f"{tolerance:.4f} | {'yes' if abs(skew - expected) <= tolerance else 'NO'} |")
        level, level_error = mean_and_error([m["elevation"]["mean"] for m in moments.values()])
        tolerance = 3 * level_error + 0.002
        print(f"| P4 mean level (m) | {case} | {level:.5f} ± {level_error:.5f} | 0 | "
              f"{tolerance:.5f} | {'yes' if abs(level) <= tolerance else 'NO'} |")
        ratios = []
        for seed, meta in rank8.items():
            if seed not in off:
                continue
            mss = moments[seed]["slope_x"]["variance"] + moments[seed]["slope_y"]["variance"]
            reference = off[seed]["frames"][0]["moments"]
            ratios.append(mss / (reference["slope_x"]["variance"] + reference["slope_y"]["variance"]))
        if ratios:
            worst_ratio = max(ratios, key=lambda r: abs(r - 1.0))
            print(f"| P5 mean-square slope / off | {case} | {worst_ratio:.4f} (worst of {len(ratios)}) "
                  f"| 1 | ±0.05 | {'yes' if abs(worst_ratio - 1.0) <= 0.05 else 'NO'} |")
        if off:
            off_skew, off_error = mean_and_error(
                [m["frames"][0]["moments"]["elevation"]["skewness"] for m in off.values()])
            print(f"| (reference) skewness, second order off | {case} | {off_skew:.4f} ± "
                  f"{off_error:.4f} | 0 | | |")

    print()
    print("| Configuration | Create (s) | Evaluate one time step (s) | Device memory after run (MiB) | Points |")
    print("|---|---|---|---|---|")
    for name, by_seed in metas.items():
        meta = by_seed[min(by_seed)]
        points = meta["raster"]["nx"] * meta["raster"]["ny"]
        create = sorted(m["timings_s"]["create"] for m in by_seed.values())[len(by_seed) // 2]
        evaluate = sorted(m["frames"][0]["timings_s"]["evaluate"] for m in by_seed.values())[len(by_seed) // 2]
        print(f"| {name} | {create:.2f} | {evaluate:.4f} | "
              f"{meta['device_bytes']['after_run'] / 2**20:.0f} | {points} |")


if __name__ == "__main__":
    main()
