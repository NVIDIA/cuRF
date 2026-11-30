# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline check of the land-clutter surveillance example through its scenario.

The test runs examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml (a
target-free scenario with a `clutter` section) through curf-run with every
installed plug-in, into that example's data/output/physics/. CURF_SDK names the
installed SDK (ctest sets it).

- The clutter power of the incident signal, divided per sample by the
  radar-equation integral over the patches (an enumeration of the ground grid in
  the example script) and averaged over all pulses and lit samples, is within
  0.5 dB of one.
- The receiver noise (raw minus incident) is within 2 % of k T F B.
- Example (b) uses the smallest radar.history_pulses that hears its farthest
  clutter (an echo of delay d is heard when d + pulse length - first sample time
  <= the look-back of (N + 1 - 1e-6) PRIs); it runs, and its clutter power exceeds
  the run with no history by the folded far clutter.
- pipeline.load_yaml types plain scalars as the C++ reader does (no GPU).

Two further end-to-end checks:

- Example (a): the clutter attenuation of the two- and three-pulse MTI cancellers is
  within 0.5 dB of the value the Billingsley spectrum predicts.
- Example (b): the power-weighted clutter ridge slope is within 3 % of 2 v / lambda, the
  range-Doppler map peaks at 0 Hz, and the clutter beyond the ridge edge is at least
  25 dB below the sidelobe clutter inside it.
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402

EXAMPLE = (
    pipeline.ROOT / "examples/simulation/scenarios/land-clutter/pulse-doppler/ground_clutter.py"
)
TOLERANCE_DB = 0.5
NOISE_TOLERANCE = 0.02
MTI_TOLERANCE_DB = 0.5
RIDGE_TOLERANCE = 0.03
RIDGE_EDGE_DB = 25.0


def _example():
    """The example script as a module (its scenarios and radar-equation helpers)."""
    spec = importlib.util.spec_from_file_location("ground_clutter_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def surveillance():
    """The surveillance example's run directory, scenario and example module."""
    sdk = pipeline.sdk()
    example = _example()
    config = example.SCENARIOS["surveillance"]
    out = pipeline.fresh_directory(config, "physics", "surveillance")
    out.rmdir()
    pipeline.run_example(sdk, config, out, "surveillance")
    return out, example.scenario("surveillance"), example


def test_expected_clutter_power_respects_echo_support():
    """No echo can arrive outside the annulus delay bounds and pulse duration."""
    example = _example()
    doc = example.scenario("surveillance")
    expected, patches = example.expected_clutter_power(doc)
    radar = doc["radar"]
    inner, outer = doc["clutter"]["regions"][0]["shape"]["annulus"]["range_m"]
    height = doc["platform"]["position_m"][2]
    earliest = 2 * math.hypot(inner, height) / example.C
    latest = 2 * math.hypot(outer, height) / example.C + radar["waveform"]["duration"]
    times = np.arange(radar["samples"]) / radar["sample_rate_hz"]
    outside = (times < earliest) | (times >= latest)
    assert patches > 20000
    assert outside.any() and (~outside).any()
    assert np.any(expected[~outside] > 0)
    np.testing.assert_array_equal(expected[outside], 0.0)


def test_expected_clutter_power_outside_receive_window():
    """A receive window starting after all echoes has exactly zero clutter power."""
    example = _example()
    doc = example.scenario("surveillance")
    doc["radar"]["sample_delay_s"] = 1.0e-3
    expected, _ = example.expected_clutter_power(doc)
    np.testing.assert_array_equal(expected, 0.0)


def test_clutter_power_matches_radar_equation(surveillance):
    """Mean over pulses and lit samples of |y|^2 / E(n) is within 0.5 dB of one."""
    out, doc, example = surveillance
    incident, _ = pipeline.signal_block(out / "incident")
    incident = incident[0]
    expected, patches = example.expected_clutter_power(doc)
    lit = expected > 0
    ratio = np.mean(np.abs(incident[:, lit]) ** 2, axis=0) / expected[lit]
    q = float(ratio.mean())
    batches = [b.mean() for b in np.array_split(ratio, 16)]
    standard_error = float(np.std(batches, ddof=1) / math.sqrt(len(batches)))
    print(
        f"{patches} patches, {lit.sum()} lit samples x {incident.shape[0]} pulses: "
        f"q = {q:.5f} ({10 * math.log10(q):+.3f} dB), batch-means se {standard_error:.4f}"
    )
    assert patches > 20000
    assert abs(10 * math.log10(q)) <= TOLERANCE_DB


def test_receiver_noise_power(surveillance):
    """The mean of |raw - incident|^2 is within 2 % of k T F B."""
    out, doc, _ = surveillance
    raw, _ = pipeline.signal_block(out / "raw")
    incident, _ = pipeline.signal_block(out / "incident")
    noise = doc["radar"]["receiver"]["noise"]
    expected = 1.380649e-23 * noise["temperature_k"] * noise["noise_factor"] * noise["bandwidth_hz"]
    measured = float(np.mean(np.abs(raw - incident) ** 2))
    print(f"noise {measured:.4e} W, expected {expected:.4e} W, ratio {measured / expected:.5f}")
    assert abs(measured / expected - 1) <= NOISE_TOLERANCE


def test_load_yaml_matches_cpp_reader():
    """`off` and `010` stay strings, 2.0e7 is a real, only true/false are booleans."""
    document = pipeline.load_yaml_text(
        "wind_mps: off\nseed: 010\nrate: 2.0e7\nflag: true\nword: yes\nn: -3\nnothing: ~\n"
    )
    assert document == {
        "wind_mps": "off",
        "seed": "010",
        "rate": 2.0e7,
        "flag": True,
        "word": "yes",
        "n": -3,
        "nothing": None,
    }
    region = _example().scenario("airborne")["clutter"]["regions"][0]
    assert region["wind_mps"] == "off"


def minimal_history_pulses(doc):
    """Smallest N with every clutter echo heard: d + tau - axis0 <= (N + 1 - 1e-6) PRI."""
    radar = doc["radar"]
    annulus = doc["clutter"]["regions"][0]["shape"]["annulus"]
    height = doc["platform"]["position_m"][2]
    slant = math.hypot(annulus["range_m"][1], height)
    age = 2 * slant / 299792458.0 + radar["waveform"]["duration"] - radar["sample_delay_s"]
    return max(0, math.ceil(age * radar["prf_hz"] - 1 + 1e-6))


@pytest.fixture(scope="module")
def airborne():
    """Example (b) run with the minimal history_pulses (as authored) and with none."""
    sdk = pipeline.sdk()
    example = _example()
    doc = example.scenario("airborne")
    minimal = minimal_history_pulses(doc)
    config = example.SCENARIOS["airborne"]
    runs = {}
    for pulses in (minimal, 0):
        out = pipeline.fresh_directory(config, "physics", f"airborne-history-{pulses}")
        code = pipeline.run(
            sdk / "bin/curf-run",
            pipeline.plugins_from_sdk(sdk),
            config,
            out,
            [f"output.dir={out}", f"radar.history_pulses={pulses}"],
        )
        runs[pulses] = pipeline.finished(code, out, f"airborne history {pulses}")
    return runs, doc, minimal, example


def test_airborne_runs_with_minimal_history(airborne):
    """Example (b) runs with the minimal history_pulses and hears its folded clutter."""
    runs, doc, minimal, _ = airborne
    assert doc["radar"]["history_pulses"] == minimal == 1
    power = {}
    for pulses, out in runs.items():
        incident, _ = pipeline.signal_block(out / "incident")
        power[pulses] = float(np.mean(np.abs(incident) ** 2))
    ratio = power[minimal] / power[0]
    print(f"history_pulses {minimal}: clutter power {ratio:.4f} x the run without history")
    assert ratio > 1.2


def test_mti_clutter_attenuation_matches_billingsley(surveillance):
    """Two- and three-pulse MTI clutter attenuation is within 0.5 dB of Billingsley's."""
    out, doc, example = surveillance
    metrics = example.surveillance_metrics(out, doc)
    assert set(metrics["mti"]) == {"two-pulse", "three-pulse"}
    for label, values in metrics["mti"].items():
        measured = values["clutter_attenuation_db"]
        expected = values["expected_attenuation_db"]
        print(f"{label}: attenuation {measured:.3f} dB, Billingsley {expected:.3f} dB")
        assert abs(measured - expected) <= MTI_TOLERANCE_DB


def test_airborne_clutter_ridge(airborne):
    """The clutter ridge has slope 2 v / lambda, mainlobe clutter at 0 Hz, and an edge."""
    runs, doc, minimal, example = airborne
    metrics = example.airborne_metrics(runs[minimal], doc)
    edge_db = metrics["sidelobe_clutter_level_db"] - metrics["clutter_beyond_ridge_level_db"]
    print(
        f"ridge slope {metrics['ridge_slope_hz']:.1f} Hz against "
        f"{metrics['expected_ridge_slope_hz']:.1f} Hz (ratio {metrics['ridge_slope_ratio']:.4f}); "
        f"mainlobe peak {metrics['mainlobe_peak_doppler_hz']} Hz; "
        f"sidelobe clutter {metrics['sidelobe_clutter_level_db']:.1f} dB, beyond the edge "
        f"{metrics['clutter_beyond_ridge_level_db']:.1f} dB ({edge_db:.1f} dB lower)"
    )
    assert abs(metrics["ridge_slope_ratio"] - 1) <= RIDGE_TOLERANCE
    assert metrics["mainlobe_peak_doppler_hz"] == 0.0
    assert edge_db >= RIDGE_EDGE_DB
