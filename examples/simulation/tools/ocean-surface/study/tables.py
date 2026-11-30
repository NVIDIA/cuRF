# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Markdown tables of the stage 1 budget (budget.json) and, when given, the stage 2a
realizations. Usage:

  python tables.py BUDGET_JSON [REALIZATIONS_DIR]
"""

import json
import math
import sys
from pathlib import Path

CASES = [f"{scene}-sea{n}" for scene in ("2km", "10km", "20km") for n in (1, 3, 5, 7)]
MODE_LIMITS = ["32768", "65536", "131072", "262144", "1048576"]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def budget_tables(report):
    cases = report["cases"]
    out = []
    rows = []
    for name in CASES:
        base = cases[name]["base"]
        exact = base["by_mode_limit"]["32768"]["exact"]
        rows.append([name, f"{base['coarse_share_of_sigma2']:.2f}",
                     f"{base['by_mode_limit']['32768']['expected_captured_fraction']:.2f}",
                     f"{exact['skewness']:.3f}", f"{100 * exact['rms_eta2_over_sigma']:.1f}",
                     f"{100 * exact['rms_eta2_r4_over_sigma']:.1f}"])
    out.append("**The exact second order.** Coarse share: the share of σ² in the coarse tile. "
               "Captured: the pair set's share of the coarse energy at 32768 modes.\n\n" +
               table(["Case", "Coarse share", "Captured", "Exact skewness",
                      "RMS η₂ / σ (%)", "RMS η₂, ratio ≤ 4 (%)"], rows))

    rows = []
    for name in CASES:
        by = cases[name]["base"]["by_mode_limit"]
        options = by["32768"]["options"]
        rows.append([name] + [f"{options[o]['skewness_over_exact']:.2f}" for o in
                              ("choppy_only", "pair_set")] +
                    [f"{by[m]['options']['pair_set']['skewness_over_exact']:.2f}"
                     for m in MODE_LIMITS[1:]] +
                    [f"{by[m]['options']['pair_set_padded']['skewness_over_exact']:.2f}"
                     for m in ("32768", "262144", "1048576")])
    out.append("**Skewness captured, as a share of the exact skewness.**\n\n" +
               table(["Case", "Choppy only", "Now (32768)", "65536", "2¹⁷", "2¹⁸", "2²⁰",
                      "Padded 32768", "Padded 2¹⁸", "Padded 2²⁰"], rows))

    option_names = ["pair_set", "pair_set_padded", "difference_coarse", "hybrid_coarse",
                    "fft_coarse", "block_coarse_0.2", "block_coarse_0.1", "block_coarse_0.05"]
    for metric, label in (("skewness_over_exact", "Skewness / exact"),
                          ("rms_error_r4_over_rms_eta2_r4",
                           "RMS η₂ error / RMS exact η₂, pairs of ratio ≤ 4"),
                          ("rms_slope_error_r4_over_rms_slope1",
                           "RMS η₂ slope error / RMS first-order slope (%), pairs of ratio ≤ 4")):
        rows = []
        for name in CASES:
            options = cases[name]["base"]["by_mode_limit"]["32768"]["options"]
            cells = [options["choppy_only"][metric]] + [options[o][metric] for o in option_names]
            if metric.startswith("rms_slope"):
                rows.append([name] + [f"{100 * c:.2f}" for c in cells])
            else:
                rows.append([name] + [f"{c:.2f}" for c in cells])
        out.append(f"**{label}, 32768 modes.**\n\n" +
                   table(["Case", "Choppy only", "Now", "Padded", "Difference FFT", "Hybrid FFT",
                          "FFT only", "Blocks 0.2", "Blocks 0.1", "Blocks 0.05"], rows))
    return "\n\n".join(out)


def realization_table(report, directory):
    groups = {}
    for meta_path in sorted(Path(directory).glob("*/meta.json")):
        name = meta_path.parent.name
        configuration = name.rsplit("-seed", 1)[0]
        meta = json.loads(meta_path.read_text())
        groups.setdefault(configuration, []).append(
            meta["frames"][0]["moments"]["elevation"]["skewness"])
    rows = []
    for configuration, values in groups.items():
        n = len(values)
        mean = sum(values) / n
        error = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
        rows.append([configuration, str(n), f"{mean:.4f}", f"{error:.4f}"])
    return "**Realized skewness (mean over seeds, standard error of the mean).**\n\n" + \
        table(["Configuration", "Seeds", "Mean skewness", "Standard error"], rows)


def main():
    report = json.loads(Path(sys.argv[1]).read_text())
    print(budget_tables(report))
    if len(sys.argv) > 2:
        print()
        print(realization_table(report, sys.argv[2]))


if __name__ == "__main__":
    main()
