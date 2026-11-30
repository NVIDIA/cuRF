# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the receiver hardware example and write its metrics and figures.

Three variants of one pulse-Doppler scene, a strong near target and a weak far
target:

- ``ideal`` (ideal.yaml): thermal noise only.
- ``adc`` (adc.yaml): adds ``adc: {}``. The near target exceeds full scale and
  clips, which spreads its power into spurious Doppler lines.
- ``hardware`` (hardware.yaml): STC, the receiver filter and the ADC. STC holds
  the near target below full scale; the far target is unchanged.

Usage, from the repository root inside the development container::

    python examples/simulation/scenarios/pulse-doppler/receiver-hardware/receiver_hardware.py \\
        --sdk SDK_PREFIX --run RUN_NAME

Each variant runs through ``SDK_PREFIX/bin/curf-run`` with every installed
plugin (``libcurf_receiver_hw_plugin.so`` included) into
``data/output/RUN_NAME/<variant>/`` beneath this directory, which then also
holds ``metrics.json`` and one range-Doppler SVG per variant. With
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

VARIANTS = ("ideal", "adc", "hardware")
# Doppler bins on each side of a target's peak that belong to its mainlobe.
MAINLOBE_BINS = 3


def rail_counts(out, bits):
    """Clipped I and Q components (ADC output on a rail code) and samples, per channel."""
    data, _ = pipeline.signal_block(out / "raw")
    frame = pipeline.writer_frame(out / "raw")
    step = frame["signal_description"]["quantization_step"]
    if step == 0:
        return None
    low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    counts = []
    for channel in data:
        codes_i = np.rint(channel.real / step)
        codes_q = np.rint(channel.imag / step)
        counts.append(
            {
                "clipped_i": int(np.count_nonzero((codes_i == low) | (codes_i == high))),
                "clipped_q": int(np.count_nonzero((codes_q == low) | (codes_q == high))),
                "samples": int(channel.size),
            }
        )
    return {"lsb_sqrt_w": step, "channels": counts}


def target_metrics(block, range_m):
    """Peak power over the noise floor and the strongest Doppler spur of the target at range_m."""
    power = block["power"]
    floor = float(np.median(power))
    column = int(np.argmin(np.abs(block["axes"]["range_m"] - range_m)))
    window = slice(max(column - 2, 0), column + 3)
    cut = power[:, window].max(axis=1)
    peak_bin = int(np.argmax(cut))
    peak = float(cut[peak_bin])
    offsets = (np.arange(cut.size) - peak_bin + cut.size // 2) % cut.size - cut.size // 2
    spur = float(cut[np.abs(offsets) > MAINLOBE_BINS].max())
    return {
        "peak_over_noise_db": 10 * np.log10(peak / floor),
        "doppler_hz": float(block["axes"]["doppler_hz"][peak_bin]),
        "worst_spur_dbc": 10 * np.log10(spur / peak),
    }


def analyze(run):
    """Write metrics.json and the figures for every variant in `run`."""
    metrics = {}
    for name in VARIANTS:
        out = run / name
        doc = pipeline.load_yaml(HERE / f"{name}.yaml")
        targets = doc["scene"]["targets"]
        adc = doc["radar"]["receiver"].get("adc")
        block = pipeline.detection_block(out / "detections")
        near, far = (float(np.hypot(*t["position_m"][:2])) for t in targets)
        metrics[name] = {
            "near_target": target_metrics(block, near),
            "far_target": target_metrics(block, far),
            "detections": int(np.count_nonzero(block["detections"])),
            "adc": None if adc is None else rail_counts(out, adc.get("bits", 14)),
        }
        floor = float(np.median(block["power"]))
        ranges, doppler = block["axes"]["range_m"], block["axes"]["doppler_hz"]
        order = np.argsort(doppler)
        svg.heat_map(
            run / f"{name}-range-doppler.svg",
            f"Range-Doppler power, {name}",
            "range (km)",
            "Doppler (kHz)",
            10 * np.log10(block["power"][order] / floor),
            (ranges[0] / 1e3, ranges[-1] / 1e3, doppler[order][0] / 1e3, doppler[order][-1] / 1e3),
            (0, 100),
            "dB over noise",
        )
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def report(metrics):
    """Print the comparison table."""
    print(f"{'variant':10} {'near dB':>8} {'near spur dBc':>14} {'far dB':>7} {'clipped I/Q':>14}")
    for name, value in metrics.items():
        near, far = value["near_target"], value["far_target"]
        clipped = "-"
        if value["adc"]:
            channel = value["adc"]["channels"][0]
            clipped = f"{channel['clipped_i']}/{channel['clipped_q']}"
        print(
            f"{name:10} {near['peak_over_noise_db']:8.1f} {near['worst_spur_dbc']:14.1f} "
            f"{far['peak_over_noise_db']:7.1f} {clipped:>14}"
        )


def main():
    """Run the variants (unless --analyze-only), analyze them and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    args, run = pipeline.example_arguments(parser, HERE)
    if not args.analyze_only:
        for name in VARIANTS:
            pipeline.run_example(args.sdk, HERE / f"{name}.yaml", run / name, name)
    report(analyze(run))


if __name__ == "__main__":
    main()
