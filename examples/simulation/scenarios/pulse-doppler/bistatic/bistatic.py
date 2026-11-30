# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the bistatic pulse-Doppler example and compare its detections with truth.

Three variants of one X-band scene, a static transmitter and a receiver on its
own platform 2.06 km away, with three Swerling-0 targets on the bistatic grid:

- ``static-receiver`` (static-receiver.yaml): the receiver is at rest.
- ``moving-receiver`` (moving-receiver.yaml): the receiver flies at 20 m/s.
- ``moving-direct-path`` (moving-direct-path.yaml): as moving-receiver, plus the
  direct TX-to-RX signal.
- ``forward-scatter`` (forward-scatter.yaml): three identical targets with a
  forward-scatter lobe at bistatic angles of 179, 175 and 150 degrees, and
  ``forward-scatter-off``, the same scene without the forward_scatter keys
  (written to the run directory as forward-scatter-off.yaml).

Bistatic maps are range sum R_t + R_r by range-rate sum -lambda f_D. The truth
is evaluated here in FP64 from the scenario: each target at the first pulse
(stop-and-hop: target and transmitter at the transmit time, receiver at the
window's receive time, which is the same instant for the first window), the
range sum, the range-rate sum dR_t/dt + dR_r/dt, the bistatic angle and the
received power P_t G_t G_r lambda^2 sigma / ((4 pi)^3 R_t^2 R_r^2). For each
target the script finds the map peak near its truth cell, the strongest CFAR
detection within two bins of it, and reports the detection's coordinates
against truth (errors in bins) and its peak power relative to target 1 against
the truth power ratio. The direct path is reported the same way, against the
baseline L, dL/dt and the free-space power P_t G_t G_r lambda^2 / (4 pi L)^2.
A target with forward_scatter has the mean RCS sigma_mono + sigma_FS F(x); the
script reports each one's measured enhancement, its map peak power with forward
scatter over its peak without, against the predicted sigma(beta) / sigma_mono.

Usage, from the repository root inside the development container::

    python examples/simulation/scenarios/pulse-doppler/bistatic/bistatic.py --sdk SDK_PREFIX --run RUN_NAME

Each variant runs through ``SDK_PREFIX/bin/curf-run`` with every installed
plugin into ``data/output/RUN_NAME/<variant>/`` beneath this directory, which
then also holds ``metrics.json`` and one range-sum/Doppler SVG per variant.
With ``--analyze-only`` an existing run directory is analyzed again.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402
import svg_figure as svg  # noqa: E402

VARIANTS = (
    "static-receiver",
    "moving-receiver",
    "moving-direct-path",
    "forward-scatter",
    "forward-scatter-off",
)
# Written to the run directory: forward-scatter.yaml without its forward_scatter keys.
DERIVED = {"forward-scatter-off": "forward-scatter"}
SPEED_OF_LIGHT_MPS = 299792458.0
# Cells around a truth cell searched for its map peak and its detections.
PEAK_BINS = 3
DETECTION_BINS = 2


def platform_state(doc, role):
    """Position and velocity (m, m/s) of a radar role's platform at the scenario epoch."""
    name = role["platform"]
    platform = doc["platforms"][name]
    return (
        np.asarray(platform.get("position_m", [0, 0, 0]), float),
        np.asarray(platform.get("velocity_m_s", [0, 0, 0]), float),
    )


def scenario(run, name):
    """The scenario file of a variant: authored here, or derived into the run directory."""
    return run / f"{name}.yaml" if name in DERIVED else HERE / f"{name}.yaml"


def write_derived(run):
    """Write each derived variant's scenario: its source without forward_scatter keys."""
    for name, source in DERIVED.items():
        doc = pipeline.load_yaml(HERE / f"{source}.yaml")
        for target in doc["scene"]["targets"]:
            target.pop("forward_scatter", None)
        doc["output"]["dir"] = str((run / name).relative_to(HERE.parents[4]))
        run.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=100)
        (run / f"{name}.yaml").write_text(
            f"# {source}.yaml without its forward_scatter keys (written by bistatic.py).\n" + text
        )


def bessel_j1(x):
    """J1(x) by Bessel's integral (1 / 2 pi) int cos(t - x sin t) dt, 4096-point trapezoid."""
    t = 2 * np.pi * np.arange(4096) / 4096
    return float(np.mean(np.cos(t - x * np.sin(t))))


def forward_scatter_rcs(sigma_mono, area, wavelength, tx_leg, rx_leg):
    """Mean RCS sigma_mono + (4 pi A^2 / lambda^2) [2 J1(x) / x]^2, x = k a (pi - beta)."""
    beta = math.atan2(np.linalg.norm(np.cross(tx_leg, rx_leg)), float(tx_leg @ rx_leg))
    x = 2 * math.pi / wavelength * math.sqrt(area / math.pi) * (math.pi - beta)
    lobe = 1.0 if x == 0 else (2 * bessel_j1(x) / x) ** 2
    return sigma_mono + 4 * math.pi * area**2 / wavelength**2 * lobe


def cpi_rcs(doc, target):
    """A forward-scatter target's RCS seen by the CPI: (mean over pulses of sqrt(sigma))^2.

    sigma at each pulse time p / PRF from the moving geometry, the coherent sum's
    amplitude average with uniform weights.
    """
    radar = doc["radar"]
    wavelength = SPEED_OF_LIGHT_MPS / float(radar["carrier_hz"])
    tx, tx_velocity = platform_state(doc, radar["transmitter"])
    rx, rx_velocity = platform_state(doc, radar["receivers"][0])
    position = np.asarray(target["position_m"], float)
    velocity = np.asarray(target.get("velocity_m_s", [0, 0, 0]), float)
    amplitudes = []
    for pulse in range(int(radar["pulses"])):
        t = pulse / float(radar["prf_hz"])
        here = position + t * velocity
        sigma = forward_scatter_rcs(
            float(target.get("rcs_sqm", 1)),
            float(target["forward_scatter"]["silhouette_area_m2"]),
            wavelength,
            here - (tx + t * tx_velocity),
            here - (rx + t * rx_velocity),
        )
        amplitudes.append(math.sqrt(sigma))
    return float(np.mean(amplitudes)) ** 2


def truth(doc):
    """FP64 truth of every target, and of the direct path when the scenario adds it.

    Returns a list of dicts with ``id``, ``range_sum_m``, ``range_rate_sum_m_s``,
    ``doppler_hz``, ``bistatic_angle_deg``, ``rcs_sqm`` (the mean RCS, with any
    forward-scatter lobe) and ``power_w`` (at the receiver input).
    """
    radar = doc["radar"]
    wavelength = SPEED_OF_LIGHT_MPS / float(radar["carrier_hz"])
    power = float(radar.get("peak_power_w", 1))
    gain = float(radar["antenna"]["power_gain"])
    tx, tx_velocity = platform_state(doc, radar["transmitter"])
    rx, rx_velocity = platform_state(doc, radar["receivers"][0])
    rows = []
    for target in doc["scene"]["targets"]:
        position = np.asarray(target["position_m"], float)
        velocity = np.asarray(target.get("velocity_m_s", [0, 0, 0]), float)
        tx_leg, rx_leg = position - tx, position - rx
        tx_range, rx_range = np.linalg.norm(tx_leg), np.linalg.norm(rx_leg)
        rate = (
            tx_leg @ (velocity - tx_velocity) / tx_range
            + rx_leg @ (velocity - rx_velocity) / rx_range
        )
        sigma = float(target.get("rcs_sqm", 1))
        if "forward_scatter" in target:
            area = float(target["forward_scatter"]["silhouette_area_m2"])
            sigma = forward_scatter_rcs(sigma, area, wavelength, tx_leg, rx_leg)
        rows.append(
            {
                "id": int(target["id"]),
                "range_sum_m": float(tx_range + rx_range),
                "range_rate_sum_m_s": float(rate),
                "doppler_hz": float(-rate / wavelength),
                "bistatic_angle_deg": math.degrees(
                    math.atan2(np.linalg.norm(np.cross(tx_leg, rx_leg)), float(tx_leg @ rx_leg))
                ),
                "rcs_sqm": sigma,
                "power_w": power
                * gain
                * gain
                * wavelength**2
                * sigma
                / ((4 * math.pi) ** 3 * tx_range**2 * rx_range**2),
            }
        )
    if radar.get("synthesis", {}).get("direct_path"):
        baseline = rx - tx
        length = np.linalg.norm(baseline)
        rate = baseline @ (rx_velocity - tx_velocity) / length
        rows.append(
            {
                "id": "direct",
                "range_sum_m": float(length),
                "range_rate_sum_m_s": float(rate),
                "doppler_hz": float(-rate / wavelength),
                "bistatic_angle_deg": 180.0,
                "power_w": power * gain * gain * (wavelength / (4 * math.pi * length)) ** 2,
            }
        )
    return rows


def nearest(axis, value):
    """Index of the bin center of `axis` nearest to `value`."""
    return int(np.argmin(np.abs(axis - value)))


def measure(block, row):
    """The map peak and the strongest detection near one truth row, in bins and physical units."""
    axes = block["axes"]
    ranges, doppler, rates = axes["range_sum_m"], axes["doppler_hz"], axes["range_rate_sum_m_s"]
    power, detections = block["power"], block["detections"]
    truth_range = nearest(ranges, row["range_sum_m"])
    truth_doppler = nearest(doppler, row["doppler_hz"])
    range_step = float(ranges[1] - ranges[0])
    rate_step = float(abs(rates[1] - rates[0]))

    def window(center, size, count):
        return slice(max(center - size, 0), min(center + size + 1, count))

    rows, cols = (
        window(truth_doppler, PEAK_BINS, power.shape[0]),
        window(truth_range, PEAK_BINS, power.shape[1]),
    )
    patch = power[rows, cols]
    peak_doppler, peak_range = np.unravel_index(int(np.argmax(patch)), patch.shape)
    peak_doppler += rows.start
    peak_range += cols.start

    rows, cols = (
        window(truth_doppler, DETECTION_BINS, power.shape[0]),
        window(truth_range, DETECTION_BINS, power.shape[1]),
    )
    detected = np.where(detections[rows, cols] != 0, power[rows, cols], -np.inf)
    found = bool(np.isfinite(detected).any())
    result = {
        "truth_range_bin": truth_range,
        "truth_doppler_bin": truth_doppler,
        "peak_range_bin": int(peak_range),
        "peak_doppler_bin": int(peak_doppler),
        "peak_power": float(power[peak_doppler, peak_range]),
        "cell_power": float(power[truth_doppler, truth_range]),
        "peak_over_noise_db": float(
            10 * np.log10(power[peak_doppler, peak_range] / np.median(power))
        ),
        "detected": found,
    }
    if found:
        d, r = np.unravel_index(int(np.argmax(detected)), detected.shape)
        d += rows.start
        r += cols.start
        result.update(
            {
                "range_sum_m": float(ranges[r]),
                "range_rate_sum_m_s": float(rates[d]),
                "doppler_hz": float(doppler[d]),
                "range_error_bins": float((ranges[r] - row["range_sum_m"]) / range_step),
                "rate_error_bins": float((rates[d] - row["range_rate_sum_m_s"]) / rate_step),
            }
        )
    return result


def analyze(run):
    """Write metrics.json and the figures for every variant in `run`; return the metrics."""
    metrics = {}
    for name in VARIANTS:
        doc = pipeline.load_yaml(scenario(run, name))
        block = pipeline.detection_block(run / name / "detections")
        rows = truth(doc)
        variant = []
        for row in rows:
            variant.append({"truth": row, "measured": measure(block, row)})
        reference = variant[0]
        for entry in variant:
            entry["measured"]["power_vs_target_1_db"] = float(
                10 * np.log10(entry["measured"]["peak_power"] / reference["measured"]["peak_power"])
            )
            entry["truth"]["power_vs_target_1_db"] = float(
                10 * np.log10(entry["truth"]["power_w"] / reference["truth"]["power_w"])
            )
        metrics[name] = {
            "targets": variant,
            "detections": int(np.count_nonzero(block["detections"])),
        }

        axes = block["axes"]
        ranges, rates = axes["range_sum_m"], axes["range_rate_sum_m_s"]
        order = np.argsort(rates)
        floor = float(np.median(block["power"]))
        half_range = (ranges[1] - ranges[0]) / 2
        half_rate = abs(rates[1] - rates[0]) / 2
        svg.heat_map(
            run / f"{name}-range-sum-doppler.svg",
            f"Range sum / range-rate sum power, {name}",
            "range sum R_t + R_r (km)",
            "range-rate sum (m/s)",
            10 * np.log10(block["power"][order] / floor),
            (
                (ranges[0] - half_range) / 1e3,
                (ranges[-1] + half_range) / 1e3,
                rates[order][0] - half_rate,
                rates[order][-1] + half_rate,
            ),
            (0, 100),
            "dB over noise",
            markers=(
                np.array([row["range_sum_m"] / 1e3 for row in rows]),
                np.array([row["range_rate_sum_m_s"] for row in rows]),
            ),
        )
    metrics["forward_scatter_enhancement"] = enhancement(metrics)
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def enhancement(metrics):
    """Per target of each derived pair: measured and predicted forward-scatter gain (dB).

    Measured: the map power at the target's truth cell with forward scatter over the power
    there without (the same geometry, noise and cell). Predicted: sigma(beta) / sigma_mono
    at the first pulse, and over the CPI (cpi_rcs).
    """
    rows = []
    for plain, lobe in DERIVED.items():
        doc = pipeline.load_yaml(HERE / f"{lobe}.yaml")
        targets = {t["id"]: t for t in doc["scene"]["targets"]}
        for on, off in zip(metrics[lobe]["targets"], metrics[plain]["targets"], strict=True):
            assert on["truth"]["id"] == off["truth"]["id"]
            target = targets[on["truth"]["id"]]
            rows.append(
                {
                    "variant": lobe,
                    "id": on["truth"]["id"],
                    "bistatic_angle_deg": on["truth"]["bistatic_angle_deg"],
                    "rcs_sqm": on["truth"]["rcs_sqm"],
                    "predicted_db": float(
                        10 * np.log10(on["truth"]["rcs_sqm"] / off["truth"]["rcs_sqm"])
                    ),
                    "predicted_cpi_db": float(
                        10 * np.log10(cpi_rcs(doc, target) / off["truth"]["rcs_sqm"])
                    ),
                    "measured_db": float(
                        10 * np.log10(on["measured"]["cell_power"] / off["measured"]["cell_power"])
                    ),
                }
            )
    return rows


def report(metrics):
    """Print one row per target and variant."""
    print(
        f"{'variant':19} {'target':>6} {'beta':>6} {'R sum truth':>11} {'meas':>9} {'err':>5} "
        f"{'rate truth':>10} {'meas':>7} {'err':>5} {'P rel truth':>11} {'meas':>6} {'SNR':>5}"
    )
    for name in VARIANTS:
        for entry in metrics[name]["targets"]:
            row, found = entry["truth"], entry["measured"]
            if not found["detected"]:
                print(f"{name:19} {row['id']!s:>6} not detected")
                continue
            print(
                f"{name:19} {row['id']!s:>6} {row['bistatic_angle_deg']:6.1f} "
                f"{row['range_sum_m']:11.1f} {found['range_sum_m']:9.1f} "
                f"{found['range_error_bins']:5.2f} {row['range_rate_sum_m_s']:10.2f} "
                f"{found['range_rate_sum_m_s']:7.2f} {found['rate_error_bins']:5.2f} "
                f"{row['power_vs_target_1_db']:11.2f} {found['power_vs_target_1_db']:6.2f} "
                f"{found['peak_over_noise_db']:5.1f}"
            )

    print(
        f"\n{'variant':19} {'target':>6} {'beta':>6} {'sigma (m^2)':>11} "
        f"{'predicted (dB)':>14} {'over CPI (dB)':>13} {'measured (dB)':>13}"
    )
    for row in metrics["forward_scatter_enhancement"]:
        print(
            f"{row['variant']:19} {row['id']!s:>6} {row['bistatic_angle_deg']:6.1f} "
            f"{row['rcs_sqm']:11.1f} {row['predicted_db']:14.2f} "
            f"{row['predicted_cpi_db']:13.2f} {row['measured_db']:13.2f}"
        )


def main():
    """Run the variants (unless --analyze-only), analyze them and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    args, run = pipeline.example_arguments(parser, HERE)
    if not args.analyze_only:
        write_derived(run)
        for name in VARIANTS:
            pipeline.run_example(args.sdk, scenario(run, name), run / name, name)
    report(analyze(run))


if __name__ == "__main__":
    main()
