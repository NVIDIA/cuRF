# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Antenna and propagation plug points with the out-of-tree example plug-in.

example.antenna.cos_power has power gain G0 cos(theta)^n in front of its
boresight; example.propagation.range_loss loses 10^(-alpha R_km / 10) of the
power on each leg. Both replace cuRF's own models in an unchanged PD and
SAR TD pipeline (noise off), through the scatter stage's per-carrier step.

PD: one stationary Swerling-0 target on +x at a quarter sample before sample
40 (as in test_pd), radar static at the origin with the identity attitude.
- cos^n on TX and RX, boresight on the target: every echo sample has the
  radar-equation voltage with Gt = Gr = G0.
- Boresight turned by theta from the target: Gt = Gr = G0 cos(theta)^n, so the
  received power is cos(theta)^(2n) of the boresight run.
- Range loss alpha: the radar-equation voltage times 10^(-alpha 2 R_km / 20),
  power times 10^(-alpha 2 R_km / 10).
- cuRF's constant_loss with one-way ratio L: the radar-equation voltage over
  L, power over L^2 (both legs).

SAR TD: the spotlight example (target 1 km off the +x track, stop-and-hop,
TX and RX coincide) run with cuRF's isotropic gain-1 vacuum models and
then with the example models; the raw echo ratio per pulse p is
G0 cos(theta_p)^n (cos^n with a boresight 30 deg from the target) or
10^(-alpha 2 R_p,km / 20) (range loss), from the platform position at p.

Tolerances: rtol 1e-5 on every echo amplitude, ratio
and power ratio (float32 storage gives ~1e-7; the antenna factor and the loss
are evaluated in float64). The echo phase must not change (ratio imaginary
part below 1e-5 of its magnitude).
"""

import math

import numpy as np
import pytest
from test_pd import (
    BARKER13,
    PD,
    RANGE_SAMPLE,
    RCS_M2,
    TX_LOSS,
    Radar,
    raw_iq,
    target_override,
)
from test_sar import load_models, pulse_times_s

SAR_TD = "examples/synthetic-aperture-radar/spotlight-sar/config/sar-td.yaml"

RTOL = 1e-5
PEAK_GAIN = 10.0
EXPONENT = 4.0
THETA_RAD = math.radians(25.0)
PD_ALPHA_DB_PER_KM = 100.0
SAR_ALPHA_DB_PER_KM = 2.0


def cos_power(boresight=None) -> str:
    """Model override value for example.antenna.cos_power."""
    params = f"peak_gain: {PEAK_GAIN!r}, exponent: {EXPONENT!r}"
    if boresight is not None:
        params += ", boresight: [" + ", ".join(repr(float(v)) for v in boresight) + "]"
    return f"{{type: example.antenna.cos_power, params: {{{params}}}}}"


def range_loss(alpha_db_per_km: float) -> str:
    """Return the inline YAML of a range-loss propagation model with `alpha_db_per_km`."""
    return (
        "{type: example.propagation.range_loss, "
        f"params: {{alpha_db_per_km: {alpha_db_per_km!r}}}}}"
    )


# --------------------------------------------------------------------------
# PD
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def radar() -> Radar:
    """Return the PD example's radar parameters."""
    return Radar(PD)


def pd_echo(run_with_example, radar, name, overrides):
    """|echo| samples [pulse, chip] and the target range of a static PD run."""
    range_m = radar.quarter_sample_early_range(RANGE_SAMPLE)
    run = run_with_example(
        PD,
        f"antenna-loss-pd-{name}",
        [
            target_override([range_m, 0, 0], [0, 0, 0]),
            f"models.pd_timing.params.tx_loss={TX_LOSS!r}",
            *overrides,
        ],
    )
    iq = raw_iq(run, radar)[0]
    echo = iq[:, RANGE_SAMPLE : RANGE_SAMPLE + radar.chips]
    # Noise is off: nothing outside the echo.
    outside = np.delete(iq, np.s_[RANGE_SAMPLE : RANGE_SAMPLE + radar.chips], axis=1)
    assert np.max(np.abs(outside)) <= 1e-6 * np.max(np.abs(echo))
    # Chip signs survive: echo / chip has one phase across the pulse.
    ratio = echo / BARKER13
    assert np.all(np.real(ratio * np.conj(ratio[:, :1])) > 0)
    return np.abs(echo), range_m


def expected_pd(range_m, gain):
    """Radar-equation voltage with TX and RX power gain `gain`."""
    radar = Radar(PD)
    radar.tx_gain = radar.rx_gain = gain
    return radar.echo_voltage(range_m, range_m, RCS_M2, TX_LOSS)


def test_pd_cos_power_on_boresight(run_with_example, radar):
    """Boresight on the target: the radar equation with Gt = Gr = G0."""
    pattern = cos_power()
    echo, range_m = pd_echo(
        run_with_example,
        radar,
        "boresight",
        [f"models.pd_tx_pattern={pattern}", f"models.pd_rx_pattern={pattern}"],
    )
    np.testing.assert_allclose(echo, expected_pd(range_m, PEAK_GAIN), rtol=RTOL)


def test_pd_cos_power_off_boresight(run_with_example, radar):
    """Boresight theta off the target: power cos(theta)^(2n) of the boresight run."""
    boresight = [math.cos(THETA_RAD), -math.sin(THETA_RAD), 0.0]
    off = cos_power(boresight)
    on = cos_power()
    off_echo, range_m = pd_echo(
        run_with_example,
        radar,
        "off-boresight",
        [f"models.pd_tx_pattern={off}", f"models.pd_rx_pattern={off}"],
    )
    on_echo, _ = pd_echo(
        run_with_example,
        radar,
        "on-boresight",
        [f"models.pd_tx_pattern={on}", f"models.pd_rx_pattern={on}"],
    )
    gain = PEAK_GAIN * math.cos(THETA_RAD) ** EXPONENT
    np.testing.assert_allclose(off_echo, expected_pd(range_m, gain), rtol=RTOL)
    power_ratio = (off_echo / on_echo) ** 2
    np.testing.assert_allclose(power_ratio, math.cos(THETA_RAD) ** (2 * EXPONENT), rtol=RTOL)


def test_pd_range_loss(run_with_example, radar):
    """The radar-equation voltage times 10^(-alpha 2 R_km / 20)."""
    echo, range_m = pd_echo(
        run_with_example,
        radar,
        "range-loss",
        [f"models.pd_propagation={range_loss(PD_ALPHA_DB_PER_KM)}"],
    )
    loss_db = PD_ALPHA_DB_PER_KM * 2 * range_m / 1000
    lossless = radar.echo_voltage(range_m, range_m, RCS_M2, TX_LOSS)
    np.testing.assert_allclose(echo, lossless * 10 ** (-loss_db / 20), rtol=RTOL)
    np.testing.assert_allclose((echo / lossless) ** 2, 10 ** (-loss_db / 10), rtol=RTOL)


CONSTANT_LOSS = 2.0


def test_pd_constant_loss(run_with_example, radar):
    """constant_loss is one-way on each leg: the radar-equation voltage over L, power over L^2.

    L = 2 is 3 dB each way, so the monostatic echo loses 6.02 dB.
    """
    model = (
        "{type: curf.simulation.propagation.constant_loss, "
        f"params: {{one_way_power_loss: {CONSTANT_LOSS!r}}}}}"
    )
    echo, range_m = pd_echo(
        run_with_example, radar, "constant-loss", [f"models.pd_propagation={model}"]
    )
    lossless = radar.echo_voltage(range_m, range_m, RCS_M2, TX_LOSS)
    np.testing.assert_allclose(echo, lossless / CONSTANT_LOSS, rtol=RTOL)
    np.testing.assert_allclose((echo / lossless) ** 2, CONSTANT_LOSS**-2, rtol=RTOL)


# --------------------------------------------------------------------------
# SAR TD
# --------------------------------------------------------------------------


def sar_geometry():
    """The config's target and the platform position at each pulse (m)."""
    models = load_models(SAR_TD)
    platform = models["platform"]["params"]
    start = np.array(platform["position_m"], dtype=float)
    velocity = np.array(platform["velocity_m_s"], dtype=float)
    positions = start + np.outer(pulse_times_s(models), velocity)
    target = np.array(models["scene"]["params"]["targets"][0]["position_m"], dtype=float)
    return target, positions


def sar_raw(run_with_example, name, overrides):
    """Raw receiver output [pulse, sample] of a noise-free SAR TD run."""
    run = run_with_example(SAR_TD, f"antenna-loss-sar-td-{name}", overrides)
    models = load_models(SAR_TD)
    pulses = models["timing"]["params"]["timing"]["pulse_count"]
    iq = np.concatenate([b.astype(np.complex128) for b in run.blocks("signal-data.c64le")])
    return iq.reshape(pulses, -1)


@pytest.fixture(scope="module")
def sar_reference(run_with_example):
    """The example with cuRF's isotropic gain-1 antennas and vacuum."""
    return sar_raw(run_with_example, "reference", [])


def check_sar_ratio(reference, run, expected_per_pulse):
    """Per pulse, every echo sample of `run` is `expected` times the reference."""
    for pulse, expected in enumerate(expected_per_pulse):
        echo = np.abs(reference[pulse]) > 1e-3 * np.max(np.abs(reference[pulse]))
        assert np.count_nonzero(echo) > 10
        ratio = run[pulse, echo] / reference[pulse, echo]
        np.testing.assert_allclose(np.real(ratio), expected, rtol=RTOL)
        assert np.max(np.abs(np.imag(ratio))) <= RTOL * expected
        # Outside the echo both runs are silent.
        assert np.max(np.abs(run[pulse, ~echo])) <= 1e-2 * expected * np.max(
            np.abs(reference[pulse])
        )


def test_sar_td_cos_power(run_with_example, sar_reference):
    """Echo ratio G0 cos(theta_p)^n, theta_p from a boresight 30 deg off the target."""
    models = load_models(SAR_TD)
    assert models["tx_pattern"]["params"]["power_gain"] == 1
    assert models["rx_pattern"]["params"]["power_gain"] == 1
    tilt = math.radians(30.0)
    boresight = np.array([math.sin(tilt), math.cos(tilt), 0.0])
    pattern = cos_power(boresight)
    run = sar_raw(
        run_with_example,
        "cos-power",
        [f"models.tx_pattern={pattern}", f"models.rx_pattern={pattern}"],
    )
    target, positions = sar_geometry()
    looks = target - positions
    cosines = looks @ boresight / np.linalg.norm(looks, axis=1)
    check_sar_ratio(sar_reference, run, PEAK_GAIN * cosines**EXPONENT)


def test_sar_td_range_loss(run_with_example, sar_reference):
    """Echo ratio 10^(-alpha 2 R_p,km / 20) at each pulse's range R_p."""
    run = sar_raw(
        run_with_example,
        "range-loss",
        [f"models.propagation={range_loss(SAR_ALPHA_DB_PER_KM)}"],
    )
    target, positions = sar_geometry()
    ranges_km = np.linalg.norm(target - positions, axis=1) / 1000
    check_sar_ratio(sar_reference, run, 10 ** (-SAR_ALPHA_DB_PER_KM * 2 * ranges_km / 20))
