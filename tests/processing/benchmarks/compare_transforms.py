# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare matching transform sweeps without treating diagnostic timings as pass/fail gates."""

import argparse
import csv
import statistics
from pathlib import Path

KEY = ("points", "rank", "layout", "input_bits", "output_bits", "operation", "direction", "data")


def read(path):
    """Refuse duplicate rows instead of silently dropping benchmark cases."""
    with path.open() as source:
        rows = list(csv.DictReader(line for line in source if not line.startswith("#")))
    indexed = {tuple(row[field] for field in KEY): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate case in {path}")
    return indexed


def main():
    """Run the compare transforms qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline, candidate = read(args.baseline), read(args.candidate)
    if baseline.keys() != candidate.keys():
        raise ValueError("Benchmark case sets differ")
    for field in ["graph_us", "eager_enqueue_us", "eager_complete_us"]:
        ratios = [
            (key, float(baseline[key][field]) / float(row[field])) for key, row in candidate.items()
        ]
        print(f"{field}: median speedup={statistics.median(ratio for _, ratio in ratios):.3f}x")
        if field == "graph_us":
            for points in ["1", "512", "65536", "1048576"]:
                keys = [key for key in candidate if key[0] == points and key[-1] == "clean"]
                before = statistics.median(float(baseline[key][field]) for key in keys)
                after = statistics.median(float(candidate[key][field]) for key in keys)
                speedup = statistics.median(
                    float(baseline[key][field]) / float(candidate[key][field]) for key in keys
                )
                print(
                    f"  {points} points: {before:.3f} -> {after:.3f} us; median paired "
                    f"{speedup:.3f}x"
                )
            print("  Ten lowest paired speedups (including launch/noise-dominated cases):")
            for key, ratio in sorted(ratios, key=lambda pair: pair[1])[:10]:
                print(f"    {key}: {ratio:.3f}x")


if __name__ == "__main__":
    main()
