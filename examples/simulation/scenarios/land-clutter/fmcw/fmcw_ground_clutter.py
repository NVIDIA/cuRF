# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the short-range FMCW land-clutter example and write its metrics and figures.

The scenario (fmcw-ground-clutter.yaml) puts four targets on log-normal ground
clutter in front of a 77 GHz radar 0.5 m above the road and runs the scenario's
FMCW chain: range FFT, Doppler FFT and CA-CFAR. The script reports, per target,
whether CFAR detected it at its range and Doppler, its power over the
zero-Doppler clutter in its range bin, and where the clutter false alarms fall.

Usage, from the repository root inside the development container::

    python examples/simulation/scenarios/land-clutter/fmcw/fmcw_ground_clutter.py --sdk SDK_PREFIX --run RUN

The scenario runs through ``SDK_PREFIX/bin/curf-run`` with every installed
plugin (``libcurf_land_clutter_plugin.so`` included) into
``data/output/RUN/`` beneath this directory, which then holds the raw and
detection outputs, ``metrics.json`` and the SVG figures. With
``--analyze-only`` an existing run directory is analyzed again.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402
import svg_figure as svg  # noqa: E402

SCENARIO = HERE / "fmcw-ground-clutter.yaml"


def db(value):
    """10 log10 of a power, NaN for nonpositive values."""
    value = np.asarray(value, float)
    return np.where(value > 0, 10 * np.log10(np.where(value > 0, value, 1)), np.nan)


def target_geometry(doc):
    """Range (m) and radial velocity (m/s, positive receding) of each target."""
    radar = np.array(doc["platform"]["position_m"], float)
    result = []
    for target in doc["scene"]["targets"]:
        offset = np.array(target["position_m"], float) - radar
        distance = float(np.linalg.norm(offset))
        velocity = np.array(target.get("velocity_m_s", [0, 0, 0]), float)
        result.append((target["id"], distance, float(velocity @ offset / distance)))
    return result


def analyze(out, doc):
    """Detection and clutter metrics; writes the range-Doppler and range-profile figures."""
    block = pipeline.detection_block(out / "detections")
    power, detections, axes = block["power"], block["detections"], block["axes"]
    range_m, velocity = axes["range_m"], axes["velocity_mps"]
    zero = block["doppler_zero_bin"]
    hits = np.argwhere(detections != 0)
    range_step = range_m[1] - range_m[0]

    targets = []
    for ident, distance, radial in target_geometry(doc):
        range_bin = int(round((distance - range_m[0]) / range_step))
        doppler_bin = int(np.argmin(np.abs(velocity - radial)))
        near = (np.abs(hits[:, 1] - range_bin) <= 2) & (np.abs(hits[:, 0] - doppler_bin) <= 1)
        clutter = float(power[zero, range_bin])
        peak = float(power[doppler_bin, range_bin])
        targets.append(
            {
                "id": ident,
                "range_m": distance,
                "radial_velocity_mps": radial,
                "range_bin": range_bin,
                "doppler_bin": doppler_bin,
                "detected": bool(near.any()),
                "power_over_zero_doppler_clutter_db": float(10 * np.log10(peak / clutter))
                if doppler_bin != zero
                else None,
            }
        )
    # Every detection is assigned to the first matching cause: a target (within 2
    # range bins and 1 Doppler bin), the zero-Doppler clutter (within the Hamming
    # window's main lobe, 2 bins), a target's Doppler sidelobes (its range bin,
    # +/-1, any Doppler) or a target's range sidelobes (its Doppler bin, +/-1,
    # any range), or noise beyond the scene (past the farthest clutter ring and
    # target by more than 2 range bins: only receiver noise is there). What is
    # left is unexplained.
    causes = np.full(len(hits), "unexplained", dtype=object)
    rules = [
        (
            "target",
            lambda t: (
                (np.abs(hits[:, 1] - t["range_bin"]) <= 2)
                & (np.abs(hits[:, 0] - t["doppler_bin"]) <= 1)
            ),
        ),
        ("zero_doppler_clutter", lambda t: np.abs(hits[:, 0] - zero) <= 2),
        ("target_doppler_sidelobe", lambda t: np.abs(hits[:, 1] - t["range_bin"]) <= 1),
        ("target_range_sidelobe", lambda t: np.abs(hits[:, 0] - t["doppler_bin"]) <= 1),
    ]
    for cause, rule in rules:
        for target in targets:
            causes[(causes == "unexplained") & rule(target)] = cause
    scene_m = max(
        doc["clutter"]["regions"][0]["shape"]["annulus"]["range_m"][1],
        max(t["range_m"] for t in targets),
    )
    noise_bins = range_m > scene_m + 2 * range_step
    causes[(causes == "unexplained") & noise_bins[hits[:, 1]]] = "noise_beyond_scene"
    counts = {cause: int(np.sum(causes == cause)) for cause, _ in rules}
    counts["noise_beyond_scene"] = int(np.sum(causes == "noise_beyond_scene"))
    noise_cells = int(np.sum(noise_bins)) * power.shape[0]
    counts["unexplained"] = int(np.sum(causes == "unexplained"))
    unexplained = [
        {"range_m": float(range_m[h[1]]), "velocity_mps": float(velocity[h[0]])}
        for h in hits[causes == "unexplained"]
    ]

    power_db = db(power)
    top = float(np.nanmax(power_db))
    shown = range_m <= 80.0
    svg.heat_map(
        out / "range_doppler.svg",
        "FMCW range-Doppler power with CFAR detections (pipeline output)",
        "range (m)",
        "radial velocity (m/s, + receding)",
        power_db[:, shown],
        (
            float(range_m[0] - range_step / 2),
            float(range_m[shown][-1] + range_step / 2),
            float(velocity[0] - abs(velocity[1] - velocity[0]) / 2),
            float(velocity[-1] + abs(velocity[1] - velocity[0]) / 2),
        ),
        (top - 80.0, top),
        "dB",
        markers=(
            range_m[hits[:, 1]][range_m[hits[:, 1]] <= 80.0],
            velocity[hits[:, 0]][range_m[hits[:, 1]] <= 80.0],
        ),
    )
    moving = power[np.abs(np.arange(power.shape[0]) - zero) > 3]
    floor = float(np.nanmin(db(np.median(moving, axis=0))[shown]))
    svg.line_chart(
        out / "range_profile.svg",
        "Zero-Doppler clutter against range",
        "range (m)",
        "power (dB)",
        [
            (
                "zero-Doppler bin (clutter and the stationary car)",
                range_m[shown],
                power_db[zero, shown],
            ),
            (
                "CFAR noise estimate, zero-Doppler bin",
                range_m[shown],
                db(block["noise"][zero, shown]),
            ),
            (
                "median over moving Doppler bins",
                range_m[shown],
                db(np.median(moving, axis=0))[shown],
            ),
        ],
        ylim=(floor - 5.0, top + 25.0),
    )
    return {
        "targets": targets,
        "detections": int(len(hits)),
        "detections_by_cause": counts,
        "noise_only_cells": noise_cells,
        # Zero-Doppler power over the moving bins' median (the noise floor), in
        # 10 m range bands (5-point running mean in range).
        "zero_doppler_over_noise_db": {
            f"{lo}-{lo + 10} m": float(
                10
                * np.log10(
                    np.mean(power[zero, (range_m >= lo) & (range_m < lo + 10)])
                    / np.median(power[np.abs(np.arange(power.shape[0]) - zero) > 3])
                )
            )
            for lo in range(0, 80, 10)
        },
        "noise_false_alarm_rate": counts["noise_beyond_scene"] / noise_cells,
        "unexplained_detections": unexplained,
        "range_bin_m": float(range_step),
        "velocity_bin_mps": float(abs(velocity[1] - velocity[0])),
    }


def main():
    """Run (unless --analyze-only) and analyze the example; print its metrics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args, out = pipeline.example_arguments(parser, HERE)
    if not args.analyze_only:
        pipeline.run_example(args.sdk, SCENARIO, out, SCENARIO.name)
    metrics = analyze(out, pipeline.load_yaml(SCENARIO))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
