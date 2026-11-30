# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Receiver-effect checks with the out-of-tree example plug-in's ADC quantizer.

A PD and a SAR TD pipeline run with only receiver noise in the window (the
target is moved beyond it): once with hardware thermal noise alone and once
with example.receiver.adc after it. Both runs draw the same noise (same RNG
key, transmission IDs, channels and samples), so the per-sample difference is
exactly the quantization error.

ADC: 8 bits per rail, full scale 2e-5 sqrt(W), so Delta = 2 * 2e-5 / 256 =
1.5625e-7 sqrt(W). Thermal noise k T F B with T = 290 K, F = 2, B = 1e8 Hz is
sigma^2 = 8.0e-13 W, a per-rail deviation of 6.3e-7 = 4 Delta, and the full
scale is 32 deviations, so the uniform quantization-noise model holds
(characteristic-function error ~exp(-2 pi^2 16)) and nothing clips.

Tolerances, from the sample count n (5 sigma):
- Output power mean |y|^2 estimates sigma^2 + Delta^2/6 with relative standard
  deviation 1/sqrt(n) (complex Gaussian), so the tolerance is 5/sqrt(n).
- The quantization error e = y - x is uniform on each rail: E|e|^2 = Delta^2/6
  and Var|e|^2 = Delta^4/90, a relative deviation sqrt(0.4) per sample, so the
  tolerance on its mean is 5 sqrt(0.4/n).
- The headers carry the described noise power exactly: the thermal header plus
  Delta^2/6 (relative 1e-12).
"""

import json
import math

import numpy as np
import pytest
from radar_physics import BOLTZMANN_J_PER_K

PD = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml"
SAR_TD = "examples/simulation/scenarios/sar/spotlight/config/sar-td.yaml"

TEMPERATURE_K = 290.0
NOISE_FACTOR = 2.0
BANDWIDTH_HZ = 1.0e8
SIGMA2_W = BOLTZMANN_J_PER_K * TEMPERATURE_K * NOISE_FACTOR * BANDWIDTH_HZ
BITS = 8
FULL_SCALE_SQRT_W = 2.0e-5
DELTA_SQRT_W = 2 * FULL_SCALE_SQRT_W / 2**BITS
QUANTIZATION_W = DELTA_SQRT_W**2 / 6

NOISE = (
    "{type: curf.simulation.receiver.thermal_noise, params: {noise: {mode: hardware, "
    f"temperature_k: {TEMPERATURE_K!r}, noise_factor: {NOISE_FACTOR!r}, "
    f"noise_bandwidth_hz: {BANDWIDTH_HZ!r}}}}}}}"
)
ADC = f"{{type: example.receiver.adc, params: {{bits: {BITS}, full_scale: {FULL_SCALE_SQRT_W!r}}}}}"


def pd_runs(run_with_example):
    """PD raw IQ and frame header with thermal noise only, and with the ADC after it."""
    far = (
        "models.scene.params.targets=[{id: 1, position_m: [5000.0, 0, 0], "
        "velocity_m_s: [0, 0, 0], rcs_sqm: 2.0, coefficient: [1, 0]}]"
    )
    runs = {}
    for name, effects in (("thermal", "[pd_noise]"), ("adc", "[pd_noise, adc]")):
        overrides = [far, f"models.pd_noise={NOISE}", f"stages.pd_receive.models.effects={effects}"]
        if name == "adc":
            overrides.append(f"models.adc={ADC}")
        run = run_with_example(PD, f"receiver-pd-{name}", overrides)
        header = json.loads(run.files("frames.jsonl")[0].read_text().splitlines()[0])
        runs[name] = (run.tensor("block-0.c64").astype(np.complex128), header["signal_header"])
    return runs


def sar_runs(run_with_example):
    """SAR TD receiver output (all blocks) and its noise power, without and with the ADC."""
    # 2 km is a 13.3 us delay, after the 6..8.56 us receive window.
    far = (
        "models.scene.params.targets=[{id: 1, position_m: [0, 2000.0, 0], "
        "velocity_m_s: [0, 0, 0], rcs_sqm: 1.0, coefficient: [1, 0]}]"
    )
    runs = {}
    for name, effects in (("thermal", "[noise]"), ("adc", "[noise, adc]")):
        overrides = [far, f"models.noise={NOISE}", f"stages.receive.models.effects={effects}"]
        if name == "adc":
            overrides.append(f"models.adc={ADC}")
        run = run_with_example(SAR_TD, f"receiver-sar-td-{name}", overrides)
        iq = np.concatenate([b.astype(np.complex128) for b in run.blocks("signal-data.c64le")])
        meta = json.loads(run.files("block-0-signal-metadata.json")[0].read_text())
        runs[name] = (iq, meta["header"])
    return runs


def check_adc(runs):
    """Check that the ADC run adds uniform quantization noise to the thermal run."""
    thermal_iq, thermal_header = runs["thermal"]
    adc_iq, adc_header = runs["adc"]
    n = adc_iq.size
    assert thermal_iq.size == n and n >= 1024

    # The thermal header is the k T F B variance of the rounded f32 coefficient.
    assert thermal_header["noise_power"] == pytest.approx(SIGMA2_W, rel=1e-6)
    expected = thermal_header["noise_power"] + QUANTIZATION_W
    assert adc_header["noise_power"] == pytest.approx(expected, rel=1e-12)

    # Every output sample is a quantizer level on both rails.
    for rail in (adc_iq.real, adc_iq.imag):
        levels = rail / DELTA_SQRT_W - 0.5
        assert np.max(np.abs(levels - np.round(levels))) < 1e-3

    measured = np.mean(np.abs(adc_iq) ** 2)
    assert measured == pytest.approx(SIGMA2_W + QUANTIZATION_W, rel=5 / math.sqrt(n))
    error = np.mean(np.abs(adc_iq - thermal_iq) ** 2)
    assert error == pytest.approx(QUANTIZATION_W, rel=5 * math.sqrt(0.4 / n))


def test_pd_adc_adds_uniform_quantization_noise(run_with_example):
    """PD fast time: output noise sigma^2 + Delta^2/6 and the described header."""
    check_adc(pd_runs(run_with_example))


def test_sar_td_adc_adds_uniform_quantization_noise(run_with_example):
    """SAR TD fast time, through the image stage's noisy-TD admission."""
    check_adc(sar_runs(run_with_example))


def test_phase_error_generated_ids_equal_listed(run_pipeline):
    """A phase error over generated transmission IDs equals one over the same IDs listed.

    A polynomial phase error over first_transmission_id and transmission_count writes the
    same bytes as one over the same 32 IDs listed, and differs from a zero phase error.
    The phase error replaces the example's receiver noise (the pd_noise effect slot).
    """
    listed = "transmission_ids: [" + ", ".join(str(i) for i in range(1, 33)) + "]"
    generated = "first_transmission_id: 1, transmission_count: 32"
    forms = {
        "listed": (listed, 0.7, -0.4),
        "generated": (generated, 0.7, -0.4),
        "zero": (generated, 0.0, 0.0),
    }
    outputs = {}
    for name, (ids, quadratic, cubic) in forms.items():
        model = (
            "{type: curf.simulation.receiver.phase_error, params: "
            f"{{mode: polynomial, {ids}, quadratic_rad: {quadratic!r}, cubic_rad: {cubic!r}}}}}"
        )
        run = run_pipeline(PD, f"receiver-phase-{name}", [f"models.pd_noise={model}"])
        outputs[name] = run.tensor("block-0.c64").tobytes()
    assert outputs["generated"] == outputs["listed"]
    assert outputs["generated"] != outputs["zero"]
