# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Timeline plug point with the out-of-tree example plug-in.

example.timeline.staggered sends pulse k at t_k, with t_0 = 0 and
t_(k+1) = t_k + pri_s[k mod n]: a repeating staggered PRI pattern. Its
describe() reports uniform_pri = false. Each pulse has one receive window
starting at its transmission, with the sampling of the config it replaces.

PD (static radar at the origin, as in test_pd), pulses alternating 50 and
60 us: one Swerling-0 target on +x at R(t) = R0 + v t, sampled at each pulse
time (stop and hop between pulses). Pulse p's echo
- starts at sample ceil((2 R(t_p) / c - axis0) / dt) and holds the 13
  Barker chips, each with the radar-equation voltage of R(t_p);
- has phase -2 pi (fc tau_p + f_D (axis0 + n dt)) at sample n, with
  tau_p = 2 R(t_p) / c and f_D = 2 v fc / c (intra-pulse motion), so the
  pulse-to-pulse phase follows the actual, staggered pulse times. The same
  phase model on a uniform grid of the mean PRI misses by far more than the
  tolerance.
Composing the staggered timeline with PD range-Doppler fails at composition
with a $.stages.doppler error naming uniform_pri; pulse compression alone
accepts it.

SAR TD (the spotlight geometry of test_sar on a constant-velocity platform),
pulses alternating 300 and 360 us: backprojection needs no uniform PRI, so the
image peaks at the target pixel with the radar-equation amplitude averaged
over the actual pulse ranges times test_sar's finite TD sampling gain, here
evaluated at the actual pulse delays.

Tolerances (the float32 storage bounds of test_pd and
test_sar): PD echo amplitude rtol 1e-5; PD echo phase atol 1e-4 rad (float32
phase is ~1e-7 rad); no signal outside the echoes (<= 1e-6 of the peak); SAR
peak rel 1e-6.
"""

import math

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml
from conftest import Run, _runner_and_plugins, example_plugin
from radar_physics import SPEED_OF_LIGHT_MPS, received_amplitude_sqrt_w
from test_pd import BARKER13, PD, RANGE_SAMPLE, TX_LOSS, Radar
from test_sar import GRID_SIZE, TARGET_INDEX, TARGET_M, TD, Image, scene_overrides, zoh_spectrum

ROOT = curf_pipeline.ROOT
C = SPEED_OF_LIGHT_MPS

PD_PRI_S = [5.0e-5, 6.0e-5]
SAR_PRI_S = [3.0e-4, 3.6e-4]
SAR_SPEED_M_S = 5000.0  # test_sar's platform speed
RCS_M2 = 2.0
RADIAL_VELOCITY_MPS = 5.0  # 9 mm over the CPI: a 0.08 rad phase difference between pulse grids

AMPLITUDE_RTOL = 1e-5
PHASE_ATOL_RAD = 1e-4
OUTSIDE_RATIO = 1e-6
SAR_PEAK_RTOL = 1e-6


def pulse_times_s(count: int, pri_s) -> np.ndarray:
    """t_0 = 0 and t_(k+1) = t_k + pri_s[k mod n], summed as the model does."""
    times = [0.0]
    for k in range(1, count):
        times.append(times[-1] + pri_s[(k - 1) % len(pri_s)])
    return np.array(times)


def staggered_model(timeline: dict, pulse_count: int, pri_s, first_id: int) -> dict:
    """example.timeline.staggered with the sampling and identity of a fast-time timeline."""
    keys = (
        "collection_id",
        "first_window",
        "epoch_gps_ns",
        "carrier_hz",
        "peak_power_w",
        "tx_loss",
        "sample_count",
        "axis0",
        "axis_step",
        "receiver_id",
        "transmitter_id",
        "tx_phase_ref_id",
        "rx_phase_ref_id",
    )
    params = {key: timeline[key] for key in keys}
    params.update(pulse_count=pulse_count, pri_s=list(pri_s), first_transmission_id=first_id)
    return {"type": "example.timeline.staggered", "params": params}


def write_config(base: str, document: dict, name: str):
    """A derived config beneath the example's data/output."""
    directory = curf_pipeline.fresh_directory(ROOT / base, "physics", f"{name}-config")
    path = directory / (ROOT / base).name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def pd_staggered_document(processing: bool) -> dict:
    """pd.yaml with the staggered timeline; without processing, only the raw writer."""
    document = curf_pipeline.load_yaml(ROOT / PD)
    timeline = document["models"]["pd_timing"]["params"]
    pulses = len(timeline["pulse_times_s"])
    document["models"]["pd_timing"] = staggered_model(
        timeline, pulses, PD_PRI_S, timeline["transmission_ids"][0]
    )
    if not processing:
        for stage in ("compress", "doppler", "cfar", "detections"):
            del document["stages"][stage]
        kept = {"pd_schedule", "pd_scatter", "pd_synthesize", "pd_receive", "pd_output"}
        document["flows"] = [
            flow for flow in document["flows"] if all(end.split(".")[0] in kept for end in flow)
        ]
    return document


def target_override(range_m: float, velocity_m_s: float) -> str:
    """Return the override that sets one Swerling 0 target on +x moving along x."""
    return (
        f"models.scene.params.targets=[{{id: 1, position_m: [{range_m!r}, 0.0, 0.0], "
        f"velocity_m_s: [{velocity_m_s!r}, 0.0, 0.0], rcs_sqm: {RCS_M2!r}, "
        "fluctuation_model: swerling_0}]"
    )


# --------------------------------------------------------------------------
# PD
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def radar() -> Radar:
    """Return the PD example's radar parameters."""
    return Radar(PD)


@pytest.fixture(scope="module")
def pd_staggered(run_with_example, radar):
    """Raw IQ of one moving target with the staggered timeline, and its pulse times."""
    range_m = radar.quarter_sample_early_range(RANGE_SAMPLE)
    config = write_config(PD, pd_staggered_document(False), "timeline-pd-staggered")
    run = run_with_example(
        config,
        "timeline-pd-staggered",
        [
            target_override(range_m, RADIAL_VELOCITY_MPS),
            f"models.pd_timing.params.tx_loss={TX_LOSS!r}",
        ],
    )
    times = pulse_times_s(radar.pulses, PD_PRI_S)
    iq = run.tensor("block-0.c64").reshape(radar.pulses, radar.samples).astype(np.complex128)
    return iq, times, range_m + RADIAL_VELOCITY_MPS * times


def echo_phase_rad(radar: Radar, ranges_m, samples) -> np.ndarray:
    """-2 pi (fc tau_p + f_D (axis0 + n dt)) at sample n of each pulse p."""
    tau = 2 * ranges_m / C
    doppler_hz = 2 * RADIAL_VELOCITY_MPS * radar.carrier_hz / C
    time_s = radar.axis0_s + samples * radar.sample_step_s
    return -2 * np.pi * (radar.carrier_hz * tau + doppler_hz * time_s)


def wrapped(phase_rad):
    """Return a phase wrapped to (-pi, pi]."""
    return np.angle(np.exp(1j * phase_rad))


def test_pd_echo_at_round_trip_delay_with_radar_equation(pd_staggered, radar):
    """Each pulse's 13 chips start at ceil(2 R(t_p) / c / dt) with the radar-equation voltage."""
    iq, _, ranges_m = pd_staggered
    starts = np.ceil((2 * ranges_m / C - radar.axis0_s) / radar.sample_step_s).astype(int)
    assert starts[0] == RANGE_SAMPLE
    voltage = radar.echo_voltage(ranges_m, ranges_m, RCS_M2, TX_LOSS)
    for pulse, start in enumerate(starts):
        echo = iq[pulse, start : start + radar.chips]
        np.testing.assert_allclose(np.abs(echo), voltage[pulse], rtol=AMPLITUDE_RTOL)
        outside = np.delete(iq[pulse], np.s_[start : start + radar.chips])
        assert np.max(np.abs(outside)) <= OUTSIDE_RATIO * voltage.max()


def test_pd_echo_phase_follows_actual_pulse_times(pd_staggered, radar):
    """The echo phase is -2 pi (fc tau_p + f_D t) for the staggered t_p, not a uniform grid."""
    iq, times, ranges_m = pd_staggered
    starts = np.ceil((2 * ranges_m / C - radar.axis0_s) / radar.sample_step_s).astype(int)
    measured = np.array([iq[p, s] / BARKER13[0] for p, s in enumerate(starts)])
    expected = echo_phase_rad(radar, ranges_m, starts)
    error = wrapped(np.angle(measured) - expected)
    print(f"staggered PD phase error: max {np.max(np.abs(error)):.2e} rad")
    np.testing.assert_allclose(error, 0, atol=PHASE_ATOL_RAD)

    # The same model on a uniform grid of the mean PRI is far off.
    uniform_times = np.arange(radar.pulses) * np.mean(PD_PRI_S)
    uniform_ranges = ranges_m - RADIAL_VELOCITY_MPS * (times - uniform_times)
    uniform_error = wrapped(np.angle(measured) - echo_phase_rad(radar, uniform_ranges, starts))
    assert np.max(np.abs(uniform_error)) > 100 * PHASE_ATOL_RAD


def test_pd_range_doppler_rejects_staggered_timeline(radar):
    """Composition rejects PD range-Doppler on the staggered timeline, naming uniform_pri."""
    runner, plugins = _runner_and_plugins()
    config = write_config(PD, pd_staggered_document(True), "timeline-pd-doppler")
    out = curf_pipeline.fresh_directory(config, "physics", "timeline-pd-doppler")
    range_m = radar.quarter_sample_early_range(RANGE_SAMPLE)
    code = curf_pipeline.run(
        runner,
        [*plugins, example_plugin()],
        config,
        out,
        [target_override(range_m, 0.0)],
    )
    stderr = (out / "stderr.log").read_text()
    print(stderr[-1000:])
    assert code != 0
    assert "$.stages.doppler" in stderr and "uniform_pri" in stderr
    assert not Run(out).files("block-*")


# --------------------------------------------------------------------------
# SAR TD
# --------------------------------------------------------------------------


def sar_staggered_document() -> dict:
    """sar-td.yaml with the staggered timeline and test_sar's speed on a linear platform."""
    document = curf_pipeline.load_yaml(ROOT / TD)
    models = document["models"]
    timeline = models["timing"]["params"]
    pulses = timeline["timing"]["pulse_count"]
    models["timing"] = staggered_model(timeline, pulses, SAR_PRI_S, timeline["transmission_ids"][0])
    models["platform"]["params"]["velocity_m_s"] = [SAR_SPEED_M_S, 0.0, 0.0]
    return document


def test_sar_td_staggered_focuses_with_radar_equation(run_with_example):
    """Peak at the target pixel = mean received amplitude x the finite TD sampling gain."""
    document = sar_staggered_document()
    config = write_config(TD, document, "timeline-sar-td-staggered")
    # test_sar's scene and grid; the platform speed is already in the config.
    overrides = [o for o in scene_overrides(1.0) if not o.startswith("models.platform.")]
    picture = Image(run_with_example(config, "timeline-sar-td-staggered", overrides))
    assert picture.magnitude.shape == (GRID_SIZE, GRID_SIZE)
    assert picture.peak() == (TARGET_INDEX, TARGET_INDEX)

    models = document["models"]
    timeline = models["timing"]["params"]
    times = pulse_times_s(timeline["pulse_count"], SAR_PRI_S)
    start = np.array(models["platform"]["params"]["position_m"], dtype=float)
    positions = start + np.outer(times, [SAR_SPEED_M_S, 0.0, 0.0])
    ranges_m = np.linalg.norm(np.array(TARGET_M) - positions, axis=1)
    amplitude = received_amplitude_sqrt_w(
        timeline["peak_power_w"],
        models["tx_pattern"]["params"]["power_gain"],
        models["rx_pattern"]["params"]["power_gain"],
        1.0,
        C / timeline["carrier_hz"],
        ranges_m,
        ranges_m,
        models["timing"]["params"]["tx_loss"],
    )

    # test_sar's finite TD law at the actual pulse delays.
    waveform = models["waveform"]["params"]
    duration_s, bandwidth_hz = waveform["duration"], waveform["bandwidth"]
    dt, t0 = timeline["axis_step"], timeline["axis0"]

    def pulse(t):
        inside = (t >= 0) & (t < duration_s)
        cycles = 0.5 * (bandwidth_hz / duration_s) * t * t - 0.5 * bandwidth_hz * t
        return np.where(inside, np.exp(2j * np.pi * cycles), 0)

    reference_params = models["reference"]["params"]
    reference = zoh_spectrum(pulse(np.arange(round(duration_s / dt)) * dt), 0.0, models)
    nu = (reference_params["first_bin"] + np.arange(reference_params["frequency_count"])) / (
        reference_params["fft_length"] * dt
    )
    gains = []
    for delay_s in 2 * ranges_m / C:
        samples_s = t0 + np.arange(timeline["sample_count"]) * dt - delay_s
        spectrum = zoh_spectrum(pulse(samples_s), t0, models)
        matched = np.sum(np.conj(reference) * spectrum * np.exp(2j * np.pi * nu * delay_s))
        gains.append(matched / np.sum(np.abs(reference) ** 2))
    expected = float(np.mean(amplitude)) * float(abs(np.mean(gains)))
    measured = picture.magnitude[picture.peak()]
    print(f"staggered SAR TD peak: measured {measured:.7e}, expected {expected:.7e}")
    assert measured == pytest.approx(expected, rel=SAR_PEAK_RTOL)
    assert math.isfinite(measured)
