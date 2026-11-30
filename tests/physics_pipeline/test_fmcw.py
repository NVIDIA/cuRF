# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FMCW physics checks against closed-form dechirp, FFT and array physics.

Every run puts one Swerling-0 point target in front of a stationary radar at
the scene origin (identity attitude, TX at the origin, RX element 0 at the
origin, the other elements along body +y), so each echo has known two-leg
geometry. Expected values come from the run's own config plus these overrides.

Conventions under test (README of examples/simulation/scenarios/fmcw/point-target):
the synthesizer writes LO * conj(RX), so a ramp of signed slope S and start
frequency f0 gives, for a two-way delay tau frozen at the ramp start,

    x(u) = A * exp(+i*2*pi*(f0*tau + S*tau*u - S*tau**2/2))

at LO-local ADC time u (a triangle down ramp adds B*tau and uses slope -S).
The beat is therefore +S*tau: positive for up ramps, negative for down ramps,
and an opening range advances the chirp-to-chirp phase (positive Doppler bins).
A is the two-leg radar equation in receiver-input sqrt(W) with the ramp's RF
frequency at the middle ADC sample as its field wavelength.
"""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml
from cfar_reference import ca_cfar, ulps
from radar_physics import SPEED_OF_LIGHT_MPS, received_amplitude_sqrt_w

C = SPEED_OF_LIGHT_MPS
ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = "examples/simulation/scenarios/fmcw/point-target"
PHYSICAL = f"{EXAMPLE}/pipeline-physical.yaml"
RDM = f"{EXAMPLE}/pipeline-rdm.yaml"

# Target direction: the RDM example steers its beam here (30 deg azimuth).
AZIMUTH_RAD = math.radians(30.0)
LOOK = np.array([math.cos(AZIMUTH_RAD), math.sin(AZIMUTH_RAD), 0.0])

# Link values that differ from the example, so each factor of the radar
# equation is exercised by a non-unit value.
PEAK_POWER_W = 2.0
TX_LOSS = 1.6
RCS_M2 = 3.0

# float32 output: each component carries a relative rounding of <= 2**-24, so
# a sample's phase and relative magnitude are good to ~1e-7. The limits below
# allow about three times that.
PHASE_TOLERANCE_RAD = 3e-7
AMPLITUDE_TOLERANCE = 3e-7
# The phase-increment beat estimator averages 63 increments of <= 2e-7 rad
# error over 2*pi*axis_step: < 1e-3 Hz; 0.01 Hz leaves margin.
BEAT_TOLERANCE_HZ = 0.01


@dataclass(frozen=True)
class Timeline:
    """The dechirped timeline and array of a config (SI units)."""

    carrier_hz: float
    slope_hz_per_s: float
    ramp_duration_s: float
    interval_s: float
    axis0_s: float
    step_s: float
    samples: int
    ramps: int
    tx_gain: float
    rx_gain: float
    rx_offsets_m: np.ndarray

    @property
    def adc_times_s(self):
        """Return the ADC sample times within a ramp, in seconds."""
        return self.axis0_s + np.arange(self.samples) * self.step_s

    @property
    def mid_adc_s(self):
        """Return the time of the middle of the ADC window within a ramp, in seconds."""
        return self.axis0_s + (self.samples - 1) * self.step_s / 2


def read_timeline(config, slope_hz_per_s=None):
    """The timeline, ramp law, gains and RX offsets from a config, optionally with a new slope."""
    models = curf_pipeline.load_yaml(ROOT / config)["models"]
    params = models["timeline"]["params"]
    fmcw = params["fmcw"]
    chirp = models["waveform"]["params"]
    return Timeline(
        carrier_hz=float(params["carrier_hz"]),
        slope_hz_per_s=float(chirp["slope_hz_per_s"] if slope_hz_per_s is None else slope_hz_per_s),
        ramp_duration_s=float(chirp["ramp_duration_s"]),
        interval_s=float(fmcw["interval_s"]),
        axis0_s=float(params["axis0"]),
        step_s=float(params["axis_step"]),
        samples=int(params["sample_count"]),
        ramps=int(fmcw["ramp_count"]),
        tx_gain=float(models["tx_pattern"]["params"]["power_gain"]),
        rx_gain=float(models["rx_pattern"]["params"]["power_gain"]),
        rx_offsets_m=np.array(models["array"]["params"]["rx_offsets_body_m"], dtype=float),
    )


def number(value):
    """A YAML scalar for --set (plain Python float repr)."""
    return repr(float(value))


def scene_overrides(position_m, velocity_m_s):
    """Radar at rest at the origin and one Swerling-0 target, with the link values above."""
    position = ", ".join(number(v) for v in position_m)
    velocity = ", ".join(number(v) for v in velocity_m_s)
    return [
        "models.platform.params.position_m=[0, 0, 0]",
        "models.platform.params.velocity_m_s=[0, 0, 0]",
        "models.platform.params.attitude=[1, 0, 0, 0]",
        "models.array.params.tx_offsets_body_m=[[0, 0, 0]]",
        f"models.timeline.params.peak_power_w={number(PEAK_POWER_W)}",
        f"models.timeline.params.tx_loss={number(TX_LOSS)}",
        f"models.scene.params.targets=[{{id: 1, position_m: [{position}], "
        f"velocity_m_s: [{velocity}], rcs_sqm: {number(RCS_M2)}, coefficient: [1, 0], "
        "fluctuation_model: swerling_0}]",
    ]


def target_track(range_m, range_rate_mps):
    """Position and velocity of a target moving radially along LOOK."""
    return range_m * LOOK, range_rate_mps * LOOK


def delays_s(timeline, position_m, velocity_m_s, ramp_starts_s):
    """Two-way delay [element, ramp] with geometry frozen at each ramp start.

    TX and RX element 0 are at the origin; element n is at rx_offsets_m[n],
    rounded to float32 as in the schedule's cached element displacements
    (device_rx_phase_center is f32). Unrounded offsets would shift the outer
    elements' phase by up to 2 pi f0/c * 2**-31 m ~ 8e-7 rad.
    """
    offsets = timeline.rx_offsets_m.astype(np.float32).astype(np.float64)
    target = position_m[None, :] + np.outer(ramp_starts_s, velocity_m_s)  # [ramp, 3]
    tx_leg = np.linalg.norm(target, axis=1)
    rx_leg = np.linalg.norm(target[None, :, :] - offsets[:, None, :], axis=2)
    return (tx_leg[None, :] + rx_leg) / C, tx_leg, rx_leg


def radar_equation_sqrt_w(timeline, wavelength_m, tx_range_m, rx_range_m):
    """Two-leg received amplitude sqrt(Pt*Gt*Gr*sigma*lambda^2 / ((4 pi)^3 Rt^2 Rr^2 L))."""
    return received_amplitude_sqrt_w(
        PEAK_POWER_W,
        timeline.tx_gain,
        timeline.rx_gain,
        RCS_M2,
        wavelength_m,
        tx_range_m,
        rx_range_m,
        TX_LOSS,
    )


def beat_frequency_hz(samples, step_s):
    """Single-tone frequency from the mean sample-to-sample phase increment.

    Exact for a noise-free tone below Nyquist, so it measures the beat without
    FFT bin quantization.
    """
    increment = np.sum(samples[..., 1:] * np.conj(samples[..., :-1]), axis=-1)
    return np.angle(increment) / (2 * math.pi * step_s)


def wrapped(phase_rad):
    """Return a phase wrapped to (-pi, pi]."""
    return np.angle(np.exp(1j * phase_rad))


def raw_iq(run, timeline, receiver_output=False):
    """The synthesized dechirped IQ [element, chirp, ADC] as complex128.

    The receiver writer adds receive_controls to its frames; the plain signal
    writer (synthesizer output) does not.
    """
    for path in run.files("block-0.c64"):
        if ("receive_controls" in curf_pipeline.writer_frame(path.parent)) == receiver_output:
            data, _ = curf_pipeline.signal_block(path.parent)
            assert data.shape == (len(timeline.rx_offsets_m), timeline.ramps, timeline.samples)
            return data
    raise AssertionError("no matching dechirped IQ output")


def hamming(length):
    """The FFT stages' default window: symmetric float32 Hamming, applied as given."""
    return np.hamming(length).astype(np.float32).astype(np.float64)


def hamming_coherent_gain(length):
    """sum(w) / L of the symmetric Hamming window: 0.54 - 0.46 / L.

    w[n] = 0.54 - 0.46 cos(2 pi n / (L - 1)), and the cosine sums to one over n = 0..L-1
    (a whole period plus the n = L - 1 endpoint).
    """
    return 0.54 - 0.46 / length


# ---------------------------------------------------------------------------
# 1 and 5: beat frequency, dechirp phase and amplitude of a stationary target
# ---------------------------------------------------------------------------

STATIONARY_RANGE_M = 23.7  # deliberately off a range-bin center


@pytest.fixture(scope="module", params=["up", "down"])
def stationary(request, run_pipeline):
    """Run a stationary target with an up or down sweep; return its timeline, IQ and delays."""
    sweep = request.param
    base = read_timeline(PHYSICAL)
    slope = abs(base.slope_hz_per_s) * (1 if sweep == "up" else -1)
    timeline = read_timeline(PHYSICAL, slope)
    position, velocity = target_track(STATIONARY_RANGE_M, 0.0)
    run = run_pipeline(
        PHYSICAL,
        f"fmcw-stationary-{sweep}",
        scene_overrides(position, velocity)
        + [
            f"models.waveform.params.sweep={sweep}",
            f"models.waveform.params.slope_hz_per_s={number(slope)}",
        ],
    )
    starts = np.arange(timeline.ramps) * timeline.interval_s
    tau, tx_leg, rx_leg = delays_s(timeline, position, velocity, starts)
    return timeline, raw_iq(run, timeline), tau, tx_leg, rx_leg


def test_beat_frequency_is_slope_times_delay(stationary):
    """f_b = S * tau = 2 R S / c per element: + for up ramps, - for down ramps."""
    timeline, iq, tau, _, _ = stationary
    measured = beat_frequency_hz(iq, timeline.step_s)
    expected = timeline.slope_hz_per_s * tau
    assert np.all(np.sign(measured) == np.sign(timeline.slope_hz_per_s))
    np.testing.assert_allclose(measured, expected, rtol=0, atol=BEAT_TOLERANCE_HZ)
    # Element 0 is co-located with the TX, so its beat is exactly 2 R S / c.
    two_way = 2 * STATIONARY_RANGE_M * timeline.slope_hz_per_s / C
    np.testing.assert_allclose(measured[0], two_way, rtol=0, atol=BEAT_TOLERANCE_HZ)


def test_dechirped_phase_follows_lo_times_conj_rx(stationary):
    """Every sample's phase is 2 pi (f0 tau + S tau u - S tau^2 / 2)."""
    timeline, iq, tau, _, _ = stationary
    u = timeline.adc_times_s
    tau = tau[:, :, None]
    S = timeline.slope_hz_per_s
    model = 2 * math.pi * (timeline.carrier_hz * tau + S * tau * u - S * tau**2 / 2)
    residual = np.angle(iq * np.exp(-1j * model))
    assert np.max(np.abs(residual)) < PHASE_TOLERANCE_RAD


def test_amplitude_matches_radar_equation(stationary):
    """|x| = sqrt(Pt Gt Gr sigma lambda^2 / ((4 pi)^3 Rt^2 Rr^2 L)) in sqrt(W).

    lambda = c / f_mid, where f_mid = f0 + S * (middle ADC time) is the ramp's
    documented field frequency. Using f0 instead would be off by S*u_mid/f0
    (3.5e-4 here), a thousand times the float32 tolerance.
    """
    timeline, iq, _, tx_leg, rx_leg = stationary
    wavelength = C / (timeline.carrier_hz + timeline.slope_hz_per_s * timeline.mid_adc_s)
    expected = radar_equation_sqrt_w(timeline, wavelength, tx_leg[None, :], rx_leg)
    measured = np.abs(iq)
    # The frozen geometry makes the magnitude constant over each ramp.
    np.testing.assert_allclose(
        measured,
        np.broadcast_to(expected[:, :, None], measured.shape),
        rtol=AMPLITUDE_TOLERANCE,
        atol=0,
    )


# ---------------------------------------------------------------------------
# Carrier-parallel synthesis: a large batch equals the sum of two small ones
# ---------------------------------------------------------------------------

# A batch of at least 1024 carriers splits each sample's carriers over a thread
# block (synthesis_kernels.cu, kSplitCarriers); half of it stays below that and
# keeps one thread per sample.
MANY_CARRIERS = 1100


def many_target_config(name, first, count):
    """PHYSICAL with Swerling-0 stationary targets `first`..`first + count - 1`.

    Ranges 15..30 m (beats well inside the +-2 MHz complex band), azimuths
    spread over 20..40 deg and RCS 0.5..2.3 m^2, so every carrier is distinct
    and a skipped or repeated carrier changes the sum. The targets are too many
    for one --set argument (128 KiB), so the config is written beneath the
    example's data/output and regenerated on every run; returns its repo path.
    """
    config = curf_pipeline.load_yaml(ROOT / PHYSICAL)
    scene = config["models"]["scene"]["params"]
    scene["targets"] = []
    for k in range(first, first + count):
        range_m = 15.0 + 15.0 * k / MANY_CARRIERS
        azimuth = math.radians(30.0 + 20.0 * ((k * 0.6180339887) % 1.0 - 0.5))
        scene["targets"].append(
            {
                "id": k + 1,
                "position_m": [range_m * math.cos(azimuth), range_m * math.sin(azimuth), 0.0],
                "velocity_m_s": [0.0, 0.0, 0.0],
                "rcs_sqm": 0.5 + 0.3 * (k % 7),
                "coefficient": [1, 0],
                "fluctuation_model": "swerling_0",
            }
        )
    scene["target_capacity"] = count
    path = f"{EXAMPLE}/data/output/physics/generated/{name}.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = f"# Generated by test_fmcw.py from {PHYSICAL}; do not edit.\n"
    (ROOT / path).write_text(header + yaml.safe_dump(config, sort_keys=False))
    return path


def test_split_carrier_sum_matches_sum_of_unsplit_batches(run_pipeline):
    """Dechirped IQ of 1100 targets (split) equals that of targets 0..549 plus 550..1099.

    Each carrier's contribution is the same arithmetic in every run; only the
    summation order differs, in double precision with compensated sums. Each
    run rounds its sum s to float32 once, |fl(s) - s| <= 2**-24 |s|, so
    |A - (B1 + B2)| <= 2**-24 (|s_A| + |s_B1| + |s_B2|) <= 2**-23 (|s_B1| + |s_B2|),
    using |s_A| <= |s_B1| + |s_B2|. The double-precision summation error
    (~2**-52 of the same) is covered by the 1% margin.
    """
    timeline = read_timeline(PHYSICAL)
    link = [
        override
        for override in scene_overrides(*target_track(STATIONARY_RANGE_M, 0.0))
        if not override.startswith("models.scene.params.targets=")
    ]
    limits = [
        "execution.work_limits.max_carriers=1048576",
        "execution.work_limits.max_paths=1048576",
    ]
    half = MANY_CARRIERS // 2
    whole, first, second = (
        raw_iq(
            run_pipeline(many_target_config(name, begin, count), name, link + limits),
            timeline,
        )
        for name, begin, count in (
            ("fmcw-many-all", 0, MANY_CARRIERS),
            ("fmcw-many-first", 0, half),
            ("fmcw-many-second", half, MANY_CARRIERS - half),
        )
    )
    bound = 1.01 * 2.0**-23 * (np.abs(first) + np.abs(second))
    assert np.all(np.abs(whole - (first + second)) <= bound)


# ---------------------------------------------------------------------------
# 2, 3 and 6: range FFT, Doppler FFT and beamforming in pipeline-rdm.yaml
# ---------------------------------------------------------------------------

RANGE_BIN = 10


def rdm_axes(config):
    """Range and Doppler FFT sizes from the RDM config."""
    stages = curf_pipeline.load_yaml(ROOT / config)["stages"]
    return int(stages["range"]["params"]["fft_size"]), int(stages["doppler"]["params"]["fft_size"])


def bin_center_range_m(timeline, range_fft, bin_index):
    """Range whose beat 2 R S / c lands on bin k: R = k c / (2 S N dt)."""
    return bin_index * C / (2 * timeline.slope_hz_per_s * range_fft * timeline.step_s)


def doppler_frequency_hz(timeline, tau_s):
    """Field frequency that maps range rate to chirp-to-chirp phase at the middle ADC sample.

    d(phase)/d(tau) = f0 + S*(u - tau), the TX frequency at the echo's source time.
    """
    return timeline.carrier_hz + timeline.slope_hz_per_s * (timeline.mid_adc_s - tau_s)


def clean_receiver(config):
    """Overrides for a transparent dechirped receiver: no loss, noise, phase, IQ, DC or controls.

    The example's receiver effects deliberately add impairments that would hide
    the physics checked here, so each becomes a noise-off thermal-noise model
    without loss, which passes the signal through unchanged.
    """
    models = curf_pipeline.load_yaml(ROOT / config)["models"]
    identity = "{type: curf.simulation.receiver.thermal_noise, params: {noise: {mode: 'off'}}}"
    return [
        f"models.{name}={identity}"
        for name, model in models.items()
        if model["type"].startswith("curf.simulation.receiver.")
    ]


def rdm_run(run_pipeline, name, doppler_bins_offset, steer_rad):
    """Run pipeline-rdm.yaml with a target on range bin RANGE_BIN and on a Doppler bin center.

    The range rate is chosen so 2 v / lambda = offset / (M T): an exact
    number of Doppler bins away from zero Doppler.
    """
    timeline = read_timeline(RDM)
    range_fft, doppler_fft = rdm_axes(RDM)
    range_m = bin_center_range_m(timeline, range_fft, RANGE_BIN)
    doppler_step_hz = 1 / (doppler_fft * timeline.interval_s)
    lam = C / doppler_frequency_hz(timeline, 2 * range_m / C)
    range_rate = doppler_bins_offset * doppler_step_hz * lam / 2
    position, velocity = target_track(range_m, range_rate)
    run = run_pipeline(
        RDM,
        name,
        scene_overrides(position, velocity)
        + clean_receiver(RDM)
        + [f"stages.beam.params.azimuth_rad={number(steer_rad)}"],
    )
    # The detection writer's frame carries the physical RDM axes.
    block = curf_pipeline.detection_block(
        curf_pipeline.detection_directory([p.parent for p in run.files("frames.jsonl")])
    )
    rdmap, frame = block["rdmap"], block["frame"]
    assert rdmap.shape == (doppler_fft, range_fft)
    return {
        "timeline": timeline,
        "range_fft": range_fft,
        "doppler_fft": doppler_fft,
        "range_m": range_m,
        "range_rate": range_rate,
        "position": position,
        "velocity": velocity,
        "rdmap": rdmap,
        "axes": frame["axes"],
        "incident": raw_iq(run, timeline),
    }


@pytest.fixture(scope="module", params=[+1, -2], ids=["receding", "approaching"])
def moving(request, run_pipeline):
    """Run the RDM config with a receding or approaching target; return it and its bin offset."""
    offset = request.param
    return rdm_run(run_pipeline, f"fmcw-rdm-doppler{offset:+d}", offset, AZIMUTH_RAD), offset


def test_range_fft_peak_is_beat_bin(moving):
    """Peak range bin k = f_b * N * dt with f_b = 2 R S / c; the axis step is c / (2 S N dt)."""
    result, _ = moving
    timeline = result["timeline"]
    N = result["range_fft"]
    peak = np.unravel_index(np.argmax(np.abs(result["rdmap"])), result["rdmap"].shape)
    beat_hz = 2 * result["range_m"] * timeline.slope_hz_per_s / C
    assert peak[1] == round(beat_hz * N * timeline.step_s) == RANGE_BIN
    # The written range axis, which the range FFT publishes, must use the same physics.
    axis = result["axes"]["range_m"]
    assert axis["step"] == pytest.approx(
        C / (2 * timeline.slope_hz_per_s * N * timeline.step_s), rel=1e-12
    )
    assert axis["start"] + peak[1] * axis["step"] == pytest.approx(result["range_m"], rel=1e-12)


def test_chirp_to_chirp_phase_gives_doppler(moving):
    """Phase advance per chirp is 2 pi * 2 v T / lambda (positive for an opening range).

    Exactly, the advance at sample n is 2 pi dtau (f0 + S u_n - S (tau_k + tau_k+1) / 2),
    with dtau = 2 v T / c from the ramp-start geometry; averaged over the
    symmetric ADC grid this is 2 pi f_d T with f_d = 2 v / lambda and
    lambda = c / (f0 + S (u_mid - tau_mid)).
    """
    result, _ = moving
    timeline = result["timeline"]
    iq = result["incident"]
    starts = np.arange(timeline.ramps) * timeline.interval_s
    tau, _, _ = delays_s(timeline, result["position"], result["velocity"], starts)
    S = timeline.slope_hz_per_s
    u = timeline.adc_times_s
    advance = np.angle(iq[:, 1:, :] * np.conj(iq[:, :-1, :]))
    dtau = np.diff(tau, axis=1)[:, :, None]
    tau_mid = (tau[:, 1:] + tau[:, :-1])[:, :, None] / 2
    expected = 2 * math.pi * dtau * (timeline.carrier_hz + S * u - S * tau_mid)
    assert np.max(np.abs(wrapped(advance - expected))) < 2 * PHASE_TOLERANCE_RAD

    # Element 0 (co-located with TX): mean advance -> f_d = 2 v / lambda.
    measured_hz = np.mean(advance[0]) / (2 * math.pi * timeline.interval_s)
    lam = C / doppler_frequency_hz(timeline, np.mean(tau[0]))
    # float32 phase (~1e-7 rad) on a ~0.8 rad advance, averaged over 7 pairs.
    assert measured_hz == pytest.approx(2 * result["range_rate"] / lam, rel=1e-7)
    assert np.sign(measured_hz) == np.sign(result["range_rate"])


def test_doppler_fft_peak_bin_and_sign(moving):
    """Doppler bin = M/2 + f_d M T after fftshift; opening range -> bins above zero Doppler."""
    result, offset = moving
    timeline = result["timeline"]
    M = result["doppler_fft"]
    peak = np.unravel_index(np.argmax(np.abs(result["rdmap"])), result["rdmap"].shape)
    f_d = 2 * result["range_rate"] * doppler_frequency_hz(timeline, 2 * result["range_m"] / C) / C
    assert peak[0] == M // 2 + round(f_d * M * timeline.interval_s) == M // 2 + offset
    axes = result["axes"]
    doppler_hz = axes["doppler_hz"]["start"] + peak[0] * axes["doppler_hz"]["step"]
    assert doppler_hz == pytest.approx(f_d, rel=1e-6)
    # The written velocity axis is the range rate (positive = receding). It
    # converts with lambda at f0 + S u_mid, without the -S tau term used for
    # the target's range rate: S tau / f ~ 8e-6 relative.
    velocity = axes["velocity_mps"]["start"] + peak[0] * axes["velocity_mps"]["step"]
    assert velocity == pytest.approx(result["range_rate"], rel=2e-5)


# Off-target steering angles probe the main lobe on both sides and a sidelobe region.
STEERING_DEG = [20.0, 27.0, 30.0, 33.0, 40.0]


@pytest.fixture(scope="module")
def steered():
    """Collect the beam peak and result of each steering angle across tests."""
    return {}


def expected_beam_peak(result, steer_rad):
    """|RDM peak| for a target on range and Doppler bin centers.

    Range FFT: an on-bin tone of amplitude a gives a * sum(w)/sqrt(N) = a sqrt(N) g_N,
    with the orthonormal FFT and the unnormalized Hamming window of coherent gain
    g_N = sum(w) / N = 0.54 - 0.46 / N. Doppler FFT: sum_k w_k a_k / sqrt(M), likewise
    ~ sqrt(M) g_M a.
    Beam: unit_noise weights exp(+i 2 pi f/c u_s . r_n) / sqrt(E) applied to
    element phases exp(+i 2 pi f (Rr_n - Rr_0) / c) (dechirp sign), i.e. a
    coherent gain of sqrt(E) when u_s points at the target.
    """
    timeline = result["timeline"]
    N, M = result["range_fft"], result["doppler_fft"]
    E = len(timeline.rx_offsets_m)
    starts = np.arange(timeline.ramps) * timeline.interval_s
    tau, tx_leg, rx_leg = delays_s(timeline, result["position"], result["velocity"], starts)
    f_field = timeline.carrier_hz + timeline.slope_hz_per_s * timeline.mid_adc_s
    amplitude = radar_equation_sqrt_w(timeline, C / f_field, tx_leg[None, :], rx_leg)  # [E, ramp]
    element_phase = np.exp(2j * math.pi * f_field * (rx_leg - rx_leg[:1]) / C)
    steer = np.array([math.cos(steer_rad), math.sin(steer_rad), 0.0])
    weights = np.exp(2j * math.pi * f_field / C * timeline.rx_offsets_m @ steer) / math.sqrt(E)
    beam = np.sum(weights[:, None] * amplitude * element_phase, axis=0)  # [ramp]
    range_gain = math.sqrt(N) * hamming_coherent_gain(N)
    return range_gain * abs(np.sum(hamming(M) * beam)) / math.sqrt(M)


@pytest.mark.parametrize("steer_deg", STEERING_DEG)
def test_beam_output_matches_array_factor(run_pipeline, steered, steer_deg):
    """The beam peak equals the closed-form array response at every steering angle.

    Tolerance 1e-4: the model steers with one frequency and plane wave, while
    each element's echo carries its own beat (S * dtau_n, < 1e-3 bin) and the
    phase frequency varies over the ramp (f0 + S u, symmetric about f_mid);
    both leave second-order magnitude errors near 1e-5, plus float32 FFT and
    GEMM rounding.
    """
    result = rdm_run(run_pipeline, f"fmcw-rdm-steer{steer_deg:g}", 1, math.radians(steer_deg))
    peak = np.max(np.abs(result["rdmap"]))
    steered[steer_deg] = (peak, result)
    assert peak == pytest.approx(expected_beam_peak(result, math.radians(steer_deg)), rel=1e-4)


def test_steering_at_target_maximizes_beam_with_coherent_gain(steered):
    """Matched steering gives the largest output and |peak| ~ sqrt(E N M) g_N g_M a.

    E is the beam's power gain and g_N, g_M the range and Doppler windows' coherent gains.
    """
    if set(steered) != set(STEERING_DEG):
        pytest.skip("needs every steering run of test_beam_output_matches_array_factor")
    peaks = {angle: peak for angle, (peak, _) in steered.items()}
    assert max(peaks, key=peaks.get) == 30.0
    peak, result = steered[30.0]
    timeline = result["timeline"]
    E = len(timeline.rx_offsets_m)
    N, M = result["range_fft"], result["doppler_fft"]
    f_field = timeline.carrier_hz + timeline.slope_hz_per_s * timeline.mid_adc_s
    single = radar_equation_sqrt_w(timeline, C / f_field, result["range_m"], result["range_m"])
    # `single` uses the first ramp's range; the receding target's mean range
    # over the CPI is v T (M-1)/2 ~ 0.85 mm farther, lowering the two-leg
    # amplitude by ~5.4e-5 relative.
    gains = hamming_coherent_gain(N) * hamming_coherent_gain(M)
    assert peak == pytest.approx(math.sqrt(E * N * M) * gains * single, rel=1e-4)


# ---------------------------------------------------------------------------
# 4: triangle sweep
# ---------------------------------------------------------------------------

TRIANGLE_RANGE_M = 23.7
TRIANGLE_RANGE_RATE = 10.0  # m/s; keeps 2 v / lambda * pair period < 1/2 (no aliasing)
AUTHOR_RATE_HZ = 200e6  # from the fmcw-triangle regression variant


@pytest.fixture(scope="module")
def triangle(run_pipeline):
    """Run a moving target with a triangle sweep; return its timeline, beats and element-0 IQ."""
    timeline = read_timeline(PHYSICAL)
    position, velocity = target_track(TRIANGLE_RANGE_M, TRIANGLE_RANGE_RATE)
    run = run_pipeline(
        PHYSICAL,
        "fmcw-triangle",
        scene_overrides(position, velocity)
        + [
            "models.waveform.params.sweep=triangle",
            # Let the delay grow within each ramp so the beat carries the Doppler shift.
            "stages.synthesize.params={motion: intra_pulse_velocity}",
            f"models.waveform.params.author_sample_rate_hz={number(AUTHOR_RATE_HZ)}",
        ],
    )
    # Ramps alternate up (even index) and down with no idle; the authoring grid
    # makes each ramp round(T fs) / fs long.
    ramp_s = round(timeline.ramp_duration_s * AUTHOR_RATE_HZ) / AUTHOR_RATE_HZ
    starts = np.arange(timeline.ramps) * ramp_s
    tau, _, _ = delays_s(timeline, position, velocity, starts)
    iq = raw_iq(run, timeline)[0]  # element 0, co-located with the TX
    return timeline, ramp_s, tau[0], beat_frequency_hz(iq, timeline.step_s), iq


def triangle_model_beats_hz(timeline, ramp_s, tau_start_s):
    """Beat of each ramp predicted from the exact dechirp phase, in Hz.

    With in-ramp motion the delay grows as tau(u) = tau_k + tau_rate u at ADC
    time u, tau_rate = 2 v / c. Up ramps have phase f0 tau + S tau u - S tau^2 / 2
    and down ramps (f0 + B) tau - S tau u + S tau^2 / 2 cycles, B = S T_r. The
    model is measured with the same mean-increment estimator as the data.
    """
    u = timeline.adc_times_s
    S, f0 = timeline.slope_hz_per_s, timeline.carrier_hz
    bandwidth = S * ramp_s
    tau_rate = 2 * TRIANGLE_RANGE_RATE / C
    beats = []
    for ramp, tau_k in enumerate(tau_start_s):
        tau = tau_k + tau_rate * u
        if ramp % 2 == 0:
            cycles = f0 * tau + S * tau * u - S * tau**2 / 2
        else:
            cycles = (f0 + bandwidth) * tau - S * tau * u + S * tau**2 / 2
        beats.append(beat_frequency_hz(np.exp(2j * math.pi * cycles), timeline.step_s))
    return np.array(beats)


def test_triangle_range_from_up_down_difference(triangle):
    """(f_up - f_down) / 2 is the range term S tau, evaluated as the ramp's delay grows.

    The Doppler shift is common to both ramps and cancels. The growing delay
    adds 2 S tau_rate u_mean - B tau_rate / 2 (a few Hz here), which the exact
    phase model includes.
    """
    timeline, ramp_s, tau, beats, _ = triangle
    up, down = beats[0::2], beats[1::2]
    assert np.all(up > 0) and np.all(down < 0)
    model = triangle_model_beats_hz(timeline, ramp_s, tau)
    np.testing.assert_allclose(
        (up - down) / 2, (model[0::2] - model[1::2]) / 2, rtol=0, atol=BEAT_TOLERANCE_HZ
    )


def test_triangle_doppler_from_pair_period_phase(triangle):
    """Same-direction ramps one pair apart advance by 2 pi * 2 v (2 T_r) / lambda_ramp.

    lambda_ramp uses the ramp's TX frequency at the middle ADC sample's source
    time: f0 + S (u_mid - tau) on up ramps, f0 + B - S (u_mid - tau) on down
    ramps (B = S T_r).
    """
    timeline, ramp_s, tau, _, iq = triangle
    S, f0 = timeline.slope_hz_per_s, timeline.carrier_hz
    bandwidth = S * ramp_s
    pair_s = 2 * ramp_s
    for first, field_hz in (
        (0, lambda t: f0 + S * (timeline.mid_adc_s - t)),
        (1, lambda t: f0 + bandwidth - S * (timeline.mid_adc_s - t)),
    ):
        rows = iq[first::2]
        advance = np.mean(np.angle(rows[1:] * np.conj(rows[:-1])))
        measured_hz = advance / (2 * math.pi * pair_s)
        expected_hz = 2 * TRIANGLE_RANGE_RATE * field_hz(np.mean(tau[first::2])) / C
        assert measured_hz == pytest.approx(expected_hz, rel=1e-7)


def test_triangle_beat_mean_is_doppler(triangle):
    """The beat inside a ramp includes f_d = 2 v / lambda: f_up = f_r + f_d, f_down = -f_r + f_d.

    So (f_up + f_down) / 2 = f_d. Against 2 v f0 / c the tolerance is 1e-3
    relative (the field frequency varies across the ramp by S T_r / f0 < 1e-3);
    against the exact phase model it is the beat tolerance.
    """
    timeline, ramp_s, tau, beats, _ = triangle
    measured = (beats[0::2] + beats[1::2]) / 2
    f_d = 2 * TRIANGLE_RANGE_RATE * timeline.carrier_hz / C
    np.testing.assert_allclose(measured, f_d, rtol=1e-3)
    model = triangle_model_beats_hz(timeline, ramp_s, tau)
    np.testing.assert_allclose(
        measured, (model[0::2] + model[1::2]) / 2, rtol=0, atol=BEAT_TOLERANCE_HZ
    )


# ---------------------------------------------------------------------------
# 7: scenario detection axes follow the Doppler stage's chirp stride
# ---------------------------------------------------------------------------

SCENARIO = f"{EXAMPLE}/fmcw-scenario.yaml"
STRIDE_PULSES = 16
STRIDE_RANGE_M = 31.2  # about range bin 10 of the scenario's 3.12 m bins


@pytest.mark.parametrize(
    ("num_tx", "block_size", "expected_windows"),
    [(2, 3, [3, 3, 2]), (24, None, [42, 22])],
    ids=["explicit", "auto-capped"],
)
def test_ddm_scenario_captures_short_final_block(
    run_pipeline, num_tx, block_size, expected_windows
):
    """Run the full scenario graph and read every raw frame, including the short block."""
    tx_offsets = [[tx * 0.001, 0, 0] for tx in range(num_tx)]
    doppler_offsets = [tx / num_tx for tx in range(num_tx)]
    overrides = [
        "scene.targets=[{id: 1, position_m: [25, 0, 0], rcs_sqm: 2}]",
        "radar.receiver={}",
        "radar.first_window=9",
        f"radar.pulses={sum(expected_windows)}",
        f"radar.array={{tx_offsets_body_m: {tx_offsets}, rx_offsets_body_m: [[0, 0, 0]]}}",
        f"radar.ramp.ddm={{num_tx: {num_tx}, doppler_offsets: {doppler_offsets}}}",
        "processing={}",
        "output.incident=false",
    ]
    if block_size is not None:
        overrides.append(f"execution={{pulses_per_block: {block_size}}}")
    run = run_pipeline(SCENARIO, f"fmcw-ddm-short-final-{num_tx}-tx", overrides)

    raw = run.directory / "out0" / "raw"
    frames = curf_pipeline.writer_frames(raw)
    assert [frame["block_header"]["window_count"] for frame in frames] == expected_windows
    first = 9
    for block, (frame, windows) in enumerate(zip(frames, expected_windows, strict=True)):
        assert frame["block_header"]["window_begin"] == first
        assert frame["ddm_metadata"] == "ddm-collection.json"
        samples, _ = curf_pipeline.signal_block(raw, block)
        assert samples.shape == (1, windows, 64)
        assert np.any(samples)
        first += windows

    metadata = json.loads((raw / "ddm-collection.json").read_text())
    assert metadata["initial_phase_rad"] == []


@pytest.mark.parametrize(
    ("sweep", "doppler", "prf_hz"),
    [
        ("up", "{}", 20000),
        ("down", "{}", 20000),
        ("down", "{reverse_range_bins: false}", 20000),
        ("triangle", "{first_chirp: 0, chirp_stride: 2}", 50000),
        ("triangle", "{first_chirp: 1, chirp_stride: 2}", 50000),
        ("triangle", "{first_chirp: 0, chirp_stride: 2}", 25000),
    ],
    ids=["up", "down-default", "down-explicit", "triangle-up", "triangle-down", "triangle-paced"],
)
def test_scenario_sweep_detection(run_pipeline, request, sweep, doppler, prf_hz):
    """Each supported sweep selection locates a moving point on the physical axes.

    prf_hz is the ramp rate: a triangle at 50 kHz (1 / duration) runs its pairs back to back,
    one at 25 kHz starts a pair every 2 / prf_hz = 80 us with idle time after it. The Doppler
    axis of the selected direction must then use the 80 us pair interval.
    """
    slope = "-3.0e12" if sweep == "down" else "3.0e12"
    author_rate = ", author_sample_rate_hz: 2.0e8" if sweep == "triangle" else ""
    run = run_pipeline(
        SCENARIO,
        f"fmcw-sweep-{request.node.callspec.id}",
        [
            "scene.targets=[{id: 17, position_m: [25, 0, 0], velocity_m_s: [5, 0, 0], rcs_sqm: 2}]",
            "platform={position_m: [0, 0, 0]}",
            "radar.pulses=32",
            f"radar.prf_hz={prf_hz}",
            f"radar.ramp={{duration_s: 2.0e-5, slope_hz_per_s: {slope}, "
            f"sweep: {sweep}{author_rate}}}",
            "radar.array={rx_offsets_body_m: [[0, 0, 0]], tx_offsets_body_m: [[0, 0, 0]]}",
            "radar.receiver={}",
            f"processing={{doppler: {doppler}}}",
        ],
    )
    path = next(path for path in run.files("frames.jsonl") if path.parent.name == "detections")
    block = curf_pipeline.detection_block(path.parent)
    slow, fast = np.unravel_index(np.argmax(np.abs(block["rdmap"])), block["rdmap"].shape)
    assert block["detections"][slow, fast] != 0
    for axis, index, expected in (("range_m", fast, 25), ("velocity_mps", slow, 5)):
        step = block["frame"]["axes"][axis]["step"]
        assert block["axes"][axis][index] == pytest.approx(expected, abs=step / 2)
    if sweep == "triangle":
        # One Doppler sample per pair, each 2 / prf_hz apart, in an F-point FFT.
        effective_hz, _ = scenario_axes()
        pair_s = 2 / prf_hz
        fft_size = len(block["axes"]["velocity_mps"])
        expected_step = 0.5 * (C / effective_hz) / (fft_size * pair_s)
        assert block["frame"]["axes"]["velocity_mps"]["step"] == pytest.approx(
            expected_step, rel=1e-3
        )


def scenario_axes():
    """Carrier, slope, mid-ADC time and PRF of fmcw-scenario.yaml (SI units)."""
    radar = curf_pipeline.load_yaml(ROOT / SCENARIO)["radar"]
    step_s = 1 / float(radar["sample_rate_hz"])
    mid_adc_s = float(radar["sample_delay_s"]) + (int(radar["samples"]) - 1) * step_s / 2
    effective_hz = float(radar["carrier_hz"]) + float(radar["ramp"]["slope_hz_per_s"]) * mid_adc_s
    return effective_hz, float(radar["prf_hz"])


def stride_velocity_step_mps(stride):
    """Velocity bin of a STRIDE_PULSES-point Doppler FFT over every `stride`-th ramp."""
    effective_hz, prf_hz = scenario_axes()
    return 0.5 * (C / effective_hz) * prf_hz / (stride * STRIDE_PULSES)


# Three stride-2 bins: inside the stride-2 unambiguous span (+-8 bins) and
# 1.5 bins at stride 1, so the stride-1 peak may fall on either neighbor.
STRIDE_RANGE_RATE = 3 * stride_velocity_step_mps(2)


@pytest.fixture(scope="module", params=[1, 2], ids=["stride1", "stride2"])
def strided(request, run_pipeline):
    """fmcw-scenario.yaml with one receding target, a clean receiver and a chirp stride.

    Returns the stride, the detection frame's axes and the strongest detected cell.
    """
    stride = request.param
    position, velocity = target_track(STRIDE_RANGE_M, STRIDE_RANGE_RATE)
    target = (
        f"{{id: 1, position_m: [{', '.join(number(v) for v in position)}], "
        f"velocity_m_s: [{', '.join(number(v) for v in velocity)}], rcs_sqm: 3.0, "
        "coefficient: [1, 0], fluctuation: swerling_0}"
    )
    run = run_pipeline(
        SCENARIO,
        f"fmcw-scenario-stride{stride}",
        [
            f"scene.targets=[{target}]",
            "platform={position_m: [0, 0, 0]}",
            f"radar.pulses={STRIDE_PULSES}",
            "radar.array.tx_offsets_body_m=[[0, 0, 0]]",
            "radar.receiver={}",
            f"processing.doppler={{chirp_stride: {stride}}}",
        ],
    )
    path = next(p for p in run.files("frames.jsonl") if p.parent.name == "detections")
    block = curf_pipeline.detection_block(path.parent)
    frame, power, detects = block["frame"], block["power"], block["detections"]
    assert np.any(detects != 0), "CFAR detected nothing"
    cell = np.unravel_index(np.argmax(np.where(detects != 0, power, -np.inf)), power.shape)
    return stride, frame["axes"], frame["doppler_zero_bin"], cell


def test_scenario_detection_velocity_follows_chirp_stride(strided):
    """The detection's velocity is within one velocity bin of the true range rate.

    The writer's Doppler spacing is 1 / (M * chirp_stride / PRF). With the old
    spacing 1 / (M / PRF) the stride-2 detection would read twice the range
    rate, off by more than one (old, wider) bin.
    """
    stride, axes, zero_bin, (doppler_bin, _) = strided
    effective_hz, prf_hz = scenario_axes()
    step = axes["velocity_mps"]["step"]
    assert axes["doppler_hz"]["step"] == pytest.approx(prf_hz / (stride * STRIDE_PULSES), rel=1e-12)
    assert step == pytest.approx(stride_velocity_step_mps(stride), rel=1e-12)
    velocity = axes["velocity_mps"]["start"] + doppler_bin * step
    assert abs(velocity - STRIDE_RANGE_RATE) <= step

    old_step = 0.5 * (C / effective_hz) * prf_hz / STRIDE_PULSES
    old_velocity = (doppler_bin - zero_bin) * old_step
    if stride == 2:
        assert abs(old_velocity - STRIDE_RANGE_RATE) > old_step


# ---------------------------------------------------------------------------
# 7b: a collection split into blocks forms one Doppler map over all its ramps
# ---------------------------------------------------------------------------

CPI_PULSES = 64
CPI_RANGE_RATE = 3 * stride_velocity_step_mps(1) * STRIDE_PULSES / CPI_PULSES


@pytest.fixture(scope="module")
def cpi_maps(run_pipeline):
    """fmcw-scenario.yaml with CPI_PULSES ramps, one target and a clean receiver.

    Keyed by (block size or None for one block, chirp stride, sweep): the
    detection writer's frames and its one map.
    """
    position, velocity = target_track(STRIDE_RANGE_M, CPI_RANGE_RATE)
    target = (
        f"{{id: 1, position_m: [{', '.join(number(v) for v in position)}], "
        f"velocity_m_s: [{', '.join(number(v) for v in velocity)}], rcs_sqm: 3.0, "
        "coefficient: [1, 0], fluctuation: swerling_0}"
    )
    maps = {}
    cases = [(None, 1, "up"), (16, 1, "up"), (24, 1, "up"), (None, 2, "up"), (24, 2, "up")]
    cases += [(None, 1, "down"), (24, 1, "down")]
    for block, stride, sweep in cases:
        overrides = [
            f"scene.targets=[{target}]",
            "platform={position_m: [0, 0, 0]}",
            f"radar.pulses={CPI_PULSES}",
            "radar.array.tx_offsets_body_m=[[0, 0, 0]]",
            "radar.receiver={}",
            f"processing.doppler={{chirp_stride: {stride}}}",
        ]
        if sweep == "down":
            overrides.append("radar.ramp.slope_hz_per_s=-3.0e12")
        if block:
            overrides.append(f"execution={{pulses_per_block: {block}}}")
        name = f"fmcw-cpi-{block or 'one'}-stride{stride}-{sweep}"
        run = run_pipeline(SCENARIO, name, overrides)
        path = next(p for p in run.files("frames.jsonl") if p.parent.name == "detections")
        maps[block, stride, sweep] = (
            curf_pipeline.writer_frames(path.parent),
            curf_pipeline.detection_block(path.parent),
        )
    return maps


@pytest.mark.parametrize(
    "block, stride, sweep", [(16, 1, "up"), (24, 1, "up"), (24, 2, "up"), (24, 1, "down")]
)
def test_split_collection_forms_one_map_over_every_ramp(cpi_maps, block, stride, sweep):
    """Blocks of 16 or 24 (24, 24, 16: a short last block) give the one-block map.

    The down sweep also puts a short range block's down-ramp bins in range order.

    The Doppler stage gathers every block of the collection and publishes one
    map on the last block, so the map, its Doppler spacing (PRF over the
    collection's ramps and the stride) and the detection match a single block.
    """
    frames, split = cpi_maps[block, stride, sweep]
    _, whole = cpi_maps[None, stride, sweep]
    last = -(-CPI_PULSES // block) - 1
    assert [f["block_header"]["block_index"] for f in frames] == [last]
    _, prf_hz = scenario_axes()
    step = split["frame"]["axes"]["doppler_hz"]["step"]
    assert step == pytest.approx(prf_hz / (stride * CPI_PULSES), rel=1e-12)
    assert step == whole["frame"]["axes"]["doppler_hz"]["step"]
    scale = np.max(np.abs(whole["rdmap"]))
    assert np.max(np.abs(split["rdmap"] - whole["rdmap"])) <= 1e-5 * scale
    assert np.array_equal(split["detections"] != 0, whole["detections"] != 0)
    assert np.any(split["detections"] != 0), "CFAR detected nothing"


# ---------------------------------------------------------------------------
# 8: a hand-written pipeline's detection axes follow its Doppler chirp stride
# ---------------------------------------------------------------------------

RDM_STRIDE = 2
# Three stride-2 bins: inside the stride-2 unambiguous span (+-4 of 8 bins).
RDM_STRIDE_BINS = 3


def rdm_stride_steps():
    """Doppler and velocity steps of pipeline-rdm.yaml's Doppler FFT over every RDM_STRIDE-th ramp.

    Slow time steps RDM_STRIDE ramp intervals, and Doppler maps to velocity at
    the RF frequency the ADC sees at the middle sample.
    """
    timeline = read_timeline(RDM)
    _, doppler_fft = rdm_axes(RDM)
    doppler_step_hz = 1 / (doppler_fft * RDM_STRIDE * timeline.interval_s)
    effective_hz = timeline.carrier_hz + timeline.slope_hz_per_s * timeline.mid_adc_s
    return doppler_step_hz, 0.5 * (C / effective_hz) * doppler_step_hz


@pytest.fixture(scope="module")
def rdm_strided(run_pipeline):
    """pipeline-rdm.yaml with chirp_stride 2 and one receding target RDM_STRIDE_BINS bins out.

    The config carries no axis params: the range and Doppler FFTs publish the
    axes the detection writer records. Returns the detection frame, the RDM
    peak cell and the true range rate.
    """
    timeline = read_timeline(RDM)
    range_fft, doppler_fft = rdm_axes(RDM)
    range_m = bin_center_range_m(timeline, range_fft, RANGE_BIN)
    doppler_step_hz, _ = rdm_stride_steps()
    lam = C / doppler_frequency_hz(timeline, 2 * range_m / C)
    range_rate = RDM_STRIDE_BINS * doppler_step_hz * lam / 2
    position, velocity = target_track(range_m, range_rate)
    run = run_pipeline(
        RDM,
        f"fmcw-rdm-stride{RDM_STRIDE}",
        scene_overrides(position, velocity)
        + clean_receiver(RDM)
        + [f"stages.doppler.params.chirp_stride={RDM_STRIDE}"],
    )
    # The detection writer's frame is the one that carries the physical RDM axes.
    block = curf_pipeline.detection_block(
        curf_pipeline.detection_directory([p.parent for p in run.files("frames.jsonl")])
    )
    rdmap = block["rdmap"]
    assert rdmap.shape == (doppler_fft, range_fft)
    peak = np.unravel_index(np.argmax(np.abs(rdmap)), rdmap.shape)
    return block, peak, range_rate


def test_pipeline_detection_velocity_follows_chirp_stride(rdm_strided):
    """The written velocity of the RDM peak is within one velocity bin of the true range rate.

    The Doppler spacing is 1 / (M * chirp_stride * T). A stride-blind spacing
    1 / (M * T) would read twice the range rate, off by more than one of its
    (wider) bins.
    """
    block, (doppler_bin, range_bin), range_rate = rdm_strided
    frame = block["frame"]
    doppler_step_hz, velocity_step_mps = rdm_stride_steps()
    axes, zero_bin = frame["axes"], frame["doppler_zero_bin"]
    step = axes["velocity_mps"]["step"]
    assert range_bin == RANGE_BIN
    assert zero_bin == rdm_axes(RDM)[1] // 2
    assert axes["doppler_hz"]["step"] == pytest.approx(doppler_step_hz, rel=1e-12)
    assert step == pytest.approx(velocity_step_mps, rel=1e-12)
    velocity = axes["velocity_mps"]["start"] + doppler_bin * step
    assert abs(velocity - range_rate) <= step

    stride_blind_step = RDM_STRIDE * step
    assert abs((doppler_bin - zero_bin) * stride_blind_step - range_rate) > stride_blind_step


def test_pipeline_cfar_matches_reference(rdm_strided):
    """Verify the FMCW example's complete CFAR maps against the clipped-ring oracle."""
    block, _, _ = rdm_strided
    params = yaml.safe_load((ROOT / RDM).read_text())["stages"]["cfar"]["params"]
    pfa = params.pop("fa_prob")
    power, noise, metric = block["power"], block["noise"], block["detections"]
    np.testing.assert_allclose(power, np.abs(block["rdmap"]) ** 2, rtol=1e-6, atol=0)
    expected_noise, expected_ratio, _ = ca_cfar(power, pfa=pfa, **params)
    np.testing.assert_array_equal(noise, expected_noise)
    np.testing.assert_array_equal(np.isnan(metric), np.isnan(expected_ratio))
    np.testing.assert_array_equal(metric != 0, ~(expected_ratio <= 1))
    finite_hits = (metric > 0) & np.isfinite(metric)
    assert np.any(finite_hits)
    assert ulps(metric[finite_hits], expected_ratio[finite_hits]).max() <= 1


def test_pipeline_cfar_with_no_training_cells(run_pipeline):
    """A guard-only stencil keeps zero noise and NaN metrics in the written frame."""
    run = run_pipeline(
        RDM,
        "fmcw-cfar-no-training",
        clean_receiver(RDM)
        + ["stages.cfar.params.doppler_train=0", "stages.cfar.params.range_train=0"],
    )
    block = curf_pipeline.detection_block(
        curf_pipeline.detection_directory([p.parent for p in run.files("frames.jsonl")])
    )
    assert np.any(block["power"] > 0)
    assert np.all(block["noise"] == 0)
    assert np.all(np.isnan(block["detections"]))


# ---------------------------------------------------------------------------
# 9: a triangle's down-ramp Doppler map uses the down ramp's frequency
# ---------------------------------------------------------------------------


def test_pipeline_down_ramp_velocity_axis(run_pipeline):
    """Doppler rows on the triangle's down ramps map to velocity at the down ramp's frequency.

    pipeline-rdm.yaml's ADC window is centered at u_c = 8.875 us on a 20 us ramp,
    away from the ramp midpoint. The down law starts at B = S T_r and falls at
    S, so the RF frequency at u_c is f0 + B - S u_c. Using the up law there,
    f0 + S u_c, misstates the velocity scale by (B - 2 S u_c) / f0 ~ 8.8e-5.
    """
    timeline = read_timeline(RDM)
    _, doppler_fft = rdm_axes(RDM)
    run = run_pipeline(
        RDM,
        "fmcw-rdm-down-ramp",
        clean_receiver(RDM)
        + [
            "models.waveform.params.sweep=triangle",
            f"models.waveform.params.author_sample_rate_hz={number(AUTHOR_RATE_HZ)}",
            "stages.doppler.params.first_chirp=1",
            "stages.doppler.params.chirp_stride=2",
        ],
    )
    frames = ((p, json.loads(p.read_text().splitlines()[0])) for p in run.files("frames.jsonl"))
    frame = next(frame for _, frame in frames if "axes" in frame)
    ramp_s = round(timeline.ramp_duration_s * AUTHOR_RATE_HZ) / AUTHOR_RATE_HZ
    S, f0, u_c = timeline.slope_hz_per_s, timeline.carrier_hz, timeline.mid_adc_s
    # A triangle's ramps run back to back (no idle), so every second ramp is
    # one pair period 2 T_r apart.
    doppler_step_hz = 1 / (doppler_fft * 2 * ramp_s)
    down_hz = f0 + S * ramp_s - S * u_c
    assert abs(S * ramp_s - 2 * S * u_c) / f0 > 1e-5  # the window is off the ramp midpoint
    axes = frame["axes"]
    assert axes["doppler_hz"]["step"] == pytest.approx(doppler_step_hz, rel=1e-12)
    assert axes["velocity_mps"]["step"] == pytest.approx(
        0.5 * (C / down_hz) * doppler_step_hz, rel=1e-12
    )


# ---------------------------------------------------------------------------
# 10: the public range FFT output agrees with its range axis for every sweep
# ---------------------------------------------------------------------------

# A stationary target about three range bins out (3.12 m bins in pipeline-rdm.yaml).
PROBE_RANGE_M = 9.37


def array_probe():
    """The installed test.array_probe plug-in (tests/physics_pipeline/array_probe.cu)."""
    path = os.environ.get("CURF_ARRAY_PROBE")
    if not path:
        pytest.skip("set CURF_ARRAY_PROBE to the installed test.array_probe plug-in")
    assert Path(path).exists(), f"array probe is not installed: {path}"
    return Path(path)


def range_probe_config(name):
    """pipeline-rdm.yaml cut after the range FFT, whose range.array feeds test.array_probe.

    range.array stays a reported output, as in the example and the FMCW scenario;
    the run has no memory plan. Written beneath the example's data/output.
    """
    document = curf_pipeline.load_yaml(ROOT / RDM)
    removed = {"beam", "doppler", "cfar", "detections"}
    for stage in removed:
        del document["stages"][stage]
    document["stages"]["probe"] = {
        "type": "test.array_probe",
        "params": {"output_dir": "/REPLACE_WITH_FRESH_OUTPUT_PATH/probe"},
    }
    document["flows"] = [
        flow
        for flow in document["flows"]
        if not any(port.split(".")[0] in removed for port in flow)
    ] + [["range.array", "probe.array"]]
    document["execution"]["outputs"] = ["range.array"]
    # The probe has no memory planning contract, so the run is unplanned.
    del document["execution"]["memory_plan"]
    directory = curf_pipeline.fresh_directory(ROOT / RDM, "physics", f"{name}-config")
    path = directory / (ROOT / RDM).name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


@pytest.mark.parametrize("sweep", ["up", "down", "triangle"])
def test_range_output_peaks_at_target_range_on_its_axis(run_pipeline, sweep):
    """Every chirp of range.array peaks where its published axis gives the target's range.

    A down ramp's beat is negative, so its raw FFT peak is at bin (-k) mod N;
    the range FFT must put those bins in range order. The Doppler stage used to
    do that reversal, which hid a mirrored range.array from the detection
    checks. Each case reads range.array itself, before any Doppler stage: up
    and down sawtooth ramps and a triangle (up and down chirps in one block).
    """
    probe = array_probe()
    timeline = read_timeline(RDM)
    range_fft, _ = rdm_axes(RDM)
    position, velocity = target_track(PROBE_RANGE_M, 0.0)
    overrides = scene_overrides(position, velocity) + clean_receiver(RDM)
    if sweep == "down":
        overrides += [
            "models.waveform.params.sweep=down",
            f"models.waveform.params.slope_hz_per_s={number(-timeline.slope_hz_per_s)}",
        ]
    elif sweep == "triangle":
        overrides += [
            "models.waveform.params.sweep=triangle",
            f"models.waveform.params.author_sample_rate_hz={number(AUTHOR_RATE_HZ)}",
        ]
    name = f"fmcw-range-output-{sweep}"
    run = run_pipeline(range_probe_config(name), name, overrides, extra_plugins=[probe])

    (record,) = run.files("axes.json")
    written = json.loads(record.read_text())
    channels, chirps, bins = written["shape"]
    assert bins == range_fft
    axis = written["axes"]["range_m"]
    step = C / (2 * abs(timeline.slope_hz_per_s) * range_fft * timeline.step_s)
    assert axis["start"] == 0
    assert axis["step"] == pytest.approx(step, rel=1e-12)

    (block,) = run.files("block-*-array.c64")
    array = curf_pipeline.tensor(block).reshape(channels, chirps, bins)
    peaks = np.argmax(np.abs(array), axis=2)
    expected_bin = round(PROBE_RANGE_M / step)
    assert np.all(peaks == expected_bin), peaks
    ranges_m = axis["start"] + peaks * axis["step"]
    assert np.all(np.abs(ranges_m - PROBE_RANGE_M) <= axis["step"] / 2), ranges_m


# ---------------------------------------------------------------------------
# Receive combining under a memory plan
# ---------------------------------------------------------------------------


def combine_config(name, planned):
    """pipeline-rdm.yaml with curf.dsp_fmcw_fft.rx_combine in place of the beamformer.

    The Doppler FFT maps every receive element and rx_combine combines them
    before CFAR. The receiver models become transparent (as in clean_receiver),
    so no model needs runtime-planned memory and the config also runs without
    a plan; `planned` keeps the example's execution.memory_plan. Written
    beneath the example's data/output.
    """
    document = curf_pipeline.load_yaml(ROOT / RDM)
    identity = {
        "type": "curf.simulation.receiver.thermal_noise",
        "params": {"noise": {"mode": "off"}},
    }
    for model in document["models"].values():
        if model["type"].startswith("curf.simulation.receiver."):
            model.clear()
            model.update(identity)
    del document["stages"]["beam"]
    document["stages"]["combine"] = {"type": "curf.dsp_fmcw_fft.rx_combine", "params": {}}
    replaced = {
        ("range.array", "beam.array_in"): ["range.array", "doppler.array"],
        ("beam.array_out", "doppler.array"): ["doppler.rdmap", "combine.rdmap"],
        ("doppler.rdmap", "cfar.array_in"): ["combine.rdmap", "cfar.array_in"],
    }
    document["flows"] = [replaced.get(tuple(flow), flow) for flow in document["flows"]]
    execution = document["execution"]
    execution["outputs"] = ["range.array"]
    if not planned:
        del execution["memory_plan"]
    directory = curf_pipeline.fresh_directory(ROOT / RDM, "physics", f"{name}-config")
    path = directory / (ROOT / RDM).name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def test_rx_combine_under_memory_plan_matches_unplanned(run_pipeline):
    """A planned FMCW pipeline with rx_combine runs and writes the unplanned run's map.

    Both runs put the target of the RDM checks on range bin RANGE_BIN; the
    combined map is the noncoherent magnitude over the eight receive elements,
    so it is real and nonnegative.
    """
    timeline = read_timeline(RDM)
    range_fft, doppler_fft = rdm_axes(RDM)
    range_m = bin_center_range_m(timeline, range_fft, RANGE_BIN)
    position, velocity = target_track(range_m, 0.0)
    blocks = {}
    for planned in (False, True):
        name = f"fmcw-rx-combine-{'planned' if planned else 'unplanned'}"
        run = run_pipeline(combine_config(name, planned), name, scene_overrides(position, velocity))
        blocks[planned] = curf_pipeline.detection_block(
            curf_pipeline.detection_directory([p.parent for p in run.files("frames.jsonl")])
        )
    unplanned, planned = blocks[False], blocks[True]
    rdmap = unplanned["rdmap"]
    assert rdmap.shape == (doppler_fft, range_fft)
    assert np.all(rdmap.imag == 0) and np.all(rdmap.real >= 0)
    assert np.argmax(np.abs(rdmap)) % range_fft == RANGE_BIN
    for role in ("rdmap", "power", "noise", "detections"):
        assert np.array_equal(planned[role], unplanned[role]), role
    assert planned["frame"]["axes"] == unplanned["frame"]["axes"]


# ---------------------------------------------------------------------------
# Polarized H antennas give the scalar antennas' detections
# ---------------------------------------------------------------------------


def polarized_h(gain):
    """A polarized isotropic H antenna of the given power gain."""
    return f"{{type: polarized, family: isotropic, power_gain: {gain}, polarization: {{kind: H}}}}"


def test_polarized_h_antennas_match_scalar_detections(run_pipeline):
    """fmcw-scenario.yaml with polarized H antennas detects the cells of its scalar antennas.

    The scenario derives the dechirped timeline's nominal receive reference (H)
    from the polarized antennas. Each point target's scalar coefficient then
    scales r . t, the dot product of the scene-frame TX and RX H fields: 1 when
    both legs see the target from the same direction. The TX and receive
    elements sit at most 3.1 cm apart and the nearest target is 12 m away, so
    the two H fields differ by under 3e-3 rad and the dot product departs from 1
    by under 5e-6, a factor the scalar path does not apply. The maps therefore
    agree to 1e-5 of their peak and the detected cells are the same.
    """
    blocks = {}
    for name, sets in (
        ("fmcw-scenario-scalar", []),
        (
            "fmcw-scenario-polarized-h",
            [f"radar.tx_antenna={polarized_h(16.0)}", f"radar.rx_antenna={polarized_h(9.0)}"],
        ),
    ):
        run = run_pipeline(SCENARIO, name, sets)
        path = next(p for p in run.files("frames.jsonl") if p.parent.name == "detections")
        blocks[name] = curf_pipeline.detection_block(path.parent)
    scalar, polarized = blocks["fmcw-scenario-scalar"], blocks["fmcw-scenario-polarized-h"]
    assert np.any(scalar["detections"] != 0), "CFAR detected nothing"
    assert np.array_equal(scalar["detections"] != 0, polarized["detections"] != 0)
    for role in ("rdmap", "power"):
        peak = np.max(np.abs(scalar[role]))
        assert np.max(np.abs(polarized[role] - scalar[role])) <= 1e-5 * peak, role
    assert polarized["frame"]["axes"] == scalar["frame"]["axes"]


# ---------------------------------------------------------------------------
# Table antennas sampled from a Gaussian pattern give the analytic pattern's map
# ---------------------------------------------------------------------------

TABLE_AZ_BEAMWIDTH_RAD = 1.5
TABLE_EL_BEAMWIDTH_RAD = 1.0


def gaussian_h(gain):
    """A polarized Gaussian H antenna of the given power gain."""
    return (
        f"{{type: polarized, family: gaussian, power_gain: {gain}, "
        f"az_beamwidth_rad: {TABLE_AZ_BEAMWIDTH_RAD}, el_beamwidth_rad: {TABLE_EL_BEAMWIDTH_RAD}, "
        "polarization: {kind: H}}"
    )


def gaussian_table(gain, azimuth_nodes=48, elevation_nodes=24, path=None):
    """A table antenna whose H field samples the Gaussian voltage of gaussian_h.

    Both axes are uneven (denser toward boresight) and neither has a node at 0,
    so a target at elevation 0 is interpolated on both axes. The field is 0
    outside the grid, as the analytic pattern is behind the antenna. With
    `path` the grid is written there as a curf.antenna_table file and the
    antenna names it as table_path; otherwise the grid is inline.
    """

    def axis(limit, count):
        u = np.linspace(-1.0, 1.0, count)
        return limit * np.sign(u) * np.abs(u) ** 1.3

    azimuth, elevation = axis(1.4, azimuth_nodes), axis(0.6, elevation_nodes)
    assert not np.any(azimuth == 0) and not np.any(elevation == 0)
    shape = np.exp(
        -2
        * math.log(2.0)
        * (
            (azimuth[None, :] / TABLE_AZ_BEAMWIDTH_RAD) ** 2
            + (elevation[:, None] / TABLE_EL_BEAMWIDTH_RAD) ** 2
        )
    )

    def numbers(values):
        return "[" + ", ".join(f"{value:.9g}" for value in values) + "]"

    def grid(values):
        rows = ("[" + ", ".join(f"[{value:.9g}, 0]" for value in row) + "]" for row in values)
        return "[" + ", ".join(rows) + "]"

    if path is None:
        source = (
            f"azimuth_rad: {numbers(azimuth)}, elevation_rad: {numbers(elevation)}, "
            f"field_h: {grid(shape)}, field_v: {grid(np.zeros_like(shape))}"
        )
    else:
        source = f"table_path: {path}"
        path.write_text(
            '{"format": "curf.antenna_table", "version": 1, '
            f'"azimuth_rad": {numbers(azimuth)}, "elevation_rad": {numbers(elevation)}, '
            f'"field_h": {grid(shape)}, "field_v": {grid(np.zeros_like(shape))}}}'
        )
    return (
        "{type: table, reference_frequency_hz: 77.0e9, coordinate_system: az_el, "
        f"field_unit: sqrt_gain, phase_center_body_m: [0, 0, 0], power_gain: {gain}, {source}, "
        "outside: {kind: constant, h: [0, 0], v: [0, 0]}}"
    )


def test_table_antennas_match_sampled_gaussian(run_pipeline, tmp_path):
    """fmcw-scenario.yaml with table antennas gives its Gaussian antennas' map.

    The tables sample the polarized Gaussian H pattern (1.5 rad by 1.0 rad
    beamwidths) on uneven grids. The field interpolates bilinearly, with an
    error of at most h^2 / 8 times the second derivative: the Gaussian's is at
    most 4 ln 2 / w^2 of its peak and the widest cells near the targets
    (azimuth 0.2 to 0.4 rad, elevation 0) span under 0.07 rad, so each one-way
    field is within 1.5e-3 and the two-way map within 5e-3 of its peak for the
    inline 48 by 24 tables. An isotropic pattern would differ by 12 %, and a
    table read with the wrong row stride or cell by more.

    The same pattern on 180 by 90 nodes, read from curf.antenna_table files,
    is more grid points than an inline table can hold. Its cells near the
    targets span under 0.025 rad, so the map is within 1e-3 of the peak.
    """
    blocks = {}
    for name, sets in (
        (
            "fmcw-scenario-gaussian-h",
            [f"radar.tx_antenna={gaussian_h(16.0)}", f"radar.rx_antenna={gaussian_h(9.0)}"],
        ),
        (
            "fmcw-scenario-gaussian-table",
            [
                f"radar.tx_antenna={gaussian_table(16.0)}",
                f"radar.rx_antenna={gaussian_table(9.0)}",
                "radar.nominal_rx_jones=[[1, 0], [0, 0]]",
            ],
        ),
        (
            "fmcw-scenario-gaussian-table-file",
            [
                f"radar.tx_antenna={gaussian_table(16.0, 180, 90, tmp_path / 'tx.json')}",
                f"radar.rx_antenna={gaussian_table(9.0, 180, 90, tmp_path / 'rx.json')}",
                "radar.nominal_rx_jones=[[1, 0], [0, 0]]",
            ],
        ),
    ):
        run = run_pipeline(SCENARIO, name, sets)
        path = next(p for p in run.files("frames.jsonl") if p.parent.name == "detections")
        blocks[name] = curf_pipeline.detection_block(path.parent)
    analytic = blocks["fmcw-scenario-gaussian-h"]
    assert np.any(analytic["detections"] != 0), "CFAR detected nothing"
    peak = np.max(np.abs(analytic["rdmap"]))
    for name, tolerance in (
        ("fmcw-scenario-gaussian-table", 5e-3),
        ("fmcw-scenario-gaussian-table-file", 1e-3),
    ):
        table = blocks[name]
        assert np.max(np.abs(table["rdmap"] - analytic["rdmap"])) <= tolerance * peak, name
        assert table["frame"]["axes"] == analytic["frame"]["axes"]


def test_table_antenna_file_refusals(rejected_pipeline, tmp_path):
    """A table antenna refuses a grid given twice, a missing file and a file of another format."""
    good = gaussian_table(16.0, 4, 2, tmp_path / "good.json")
    inline = gaussian_table(16.0, 4, 2)
    both = good[:-1] + ", " + inline[inline.index("azimuth_rad") : inline.index(", outside")] + "}"
    wrong = tmp_path / "wrong.json"
    wrong.write_text((tmp_path / "good.json").read_text().replace("antenna_table", "rao"))
    for name, antenna, message in (
        ("fmcw-table-both", both, "table_path excludes inline"),
        (
            "fmcw-table-missing",
            good.replace("good.json", "absent.json"),
            "table_path cannot be read",
        ),
        (
            "fmcw-table-format",
            good.replace("good.json", "wrong.json"),
            "format must be curf.antenna_table",
        ),
        (
            "fmcw-table-neither",
            good.replace(f"table_path: {tmp_path / 'good.json'}, ", ""),
            "needs table_path or inline",
        ),
    ):
        stderr = rejected_pipeline(
            SCENARIO,
            name,
            [f"radar.tx_antenna={antenna}", "radar.nominal_rx_jones=[[1, 0], [0, 0]]"],
        )
        assert message in stderr, (name, stderr[-500:])


# ---------------------------------------------------------------------------
# Time-division transmit antennas: one of several TX antennas per ramp
# ---------------------------------------------------------------------------

# Body offsets (m) of up to three transmit antennas; none at the origin, so a
# ramp placed with the wrong antenna (or with none) fails the phase check.
TDM_TX_OFFSETS_M = [[0.02, -0.01, 0.0], [0.02, 0.0056, 0.0], [-0.03, 0.02, 0.01]]
TDM_RANGE_M = 23.7
TDM_RANGE_RATE_MPS = 4.0


def tdm_config(name, tx_offsets, sequence, ramps, position_m, velocity_m_s=(0, 0, 0), history=0):
    """Write pipeline-physical.yaml as a time-division run with a block writer; return its path.

    The radar is at rest at the scene origin with identity attitude, so antenna
    `a` transmits from tx_offsets[a]. `sequence` None leaves fmcw.tx_sequence
    unset. One Swerling-0 target with the link values of scene_overrides.
    """
    doc = curf_pipeline.load_yaml(ROOT / PHYSICAL)
    models = doc["models"]
    models["platform"]["params"].update(
        {"position_m": [0, 0, 0], "velocity_m_s": [0, 0, 0], "attitude": [1, 0, 0, 0]}
    )
    models["array"]["params"]["tx_offsets_body_m"] = [list(map(float, t)) for t in tx_offsets]
    timeline = models["timeline"]["params"]
    timeline.update({"peak_power_w": PEAK_POWER_W, "tx_loss": TX_LOSS})
    timeline["fmcw"].update({"ramp_count": ramps, "history_ramps": history})
    if sequence is not None:
        timeline["fmcw"]["tx_sequence"] = list(sequence)
    models["scene"]["params"]["targets"] = [
        {
            "id": 1,
            "position_m": [float(v) for v in position_m],
            "velocity_m_s": [float(v) for v in velocity_m_s],
            "rcs_sqm": RCS_M2,
            "coefficient": [1, 0],
            "fluctuation_model": "swerling_0",
        }
    ]
    models["scene"]["params"]["target_capacity"] = 1
    doc["stages"]["write"] = {
        "type": "curf.simulation.io.block_writer",
        "params": {"output_dir": "/REPLACE_WITH_FRESH_OUTPUT_PATH/blocks", "overwrite": False},
        "models": {"waveform": "waveform", "timeline": "timeline"},
    }
    doc["flows"] += [
        ["schedule.pulse", "write.pulse"],
        ["scatter.carrier", "write.carrier"],
        ["synthesize.signal", "write.signal"],
        ["scatter.truth", "write.truth"],
    ]
    doc["execution"]["truth_enabled"] = True
    block = doc["execution"]["blocks"][0]
    block.update({"window_count": ramps})
    # One c64 frame of [element, ramp, ADC] samples.
    elements = len(models["array"]["params"]["rx_offsets_body_m"])
    doc["stages"]["raw"]["params"]["max_frame_bytes"] = (
        elements * ramps * int(timeline["sample_count"]) * 8
    )
    directory = curf_pipeline.fresh_directory(ROOT / PHYSICAL, "physics", f"{name}-config")
    path = directory / "pipeline.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def pulse_rows(run, field, width=1):
    """A block writer pulse tensor of block 0 as [row] or [row, width]."""
    (path,) = run.files(f"block-0-pulse-{field}.*")
    data = curf_pipeline.tensor(path)
    return data if width == 1 else data.reshape(-1, width)


def tdm_delays_s(timeline, tx_offsets, antennas, position_m, velocity_m_s=(0, 0, 0)):
    """Two-way delay [element, ramp] when ramp k transmits from tx_offsets[antennas[k]].

    Geometry frozen at each ramp start; receive offsets rounded to float32 as
    in delays_s. Transmit offsets enter TxPos in f64 and are not rounded.
    """
    starts = np.arange(len(antennas)) * timeline.interval_s
    target = np.asarray(position_m, float)[None, :] + np.outer(starts, velocity_m_s)
    tx = np.asarray(tx_offsets, float)[np.asarray(antennas)]
    rx = timeline.rx_offsets_m.astype(np.float32).astype(np.float64)
    tx_leg = np.linalg.norm(target - tx, axis=1)
    rx_leg = np.linalg.norm(target[None, :, :] - rx[:, None, :], axis=2)
    return (tx_leg[None, :] + rx_leg) / C


def dechirp_phase_rad(timeline, tau_s):
    """2 pi (f0 tau + S tau u - S tau^2 / 2) for delays [..., ramp], as [..., ramp, ADC]."""
    tau = np.asarray(tau_s)[..., None]
    S = timeline.slope_hz_per_s
    u = timeline.adc_times_s
    return 2 * math.pi * (timeline.carrier_hz * tau + S * tau * u - S * tau**2 / 2)


def tdm_timeline(ramps):
    """The physical example's timeline with `ramps` ramps."""
    base = read_timeline(PHYSICAL)
    return Timeline(**{**base.__dict__, "ramps": ramps})


TDM_CASES = {
    # name: (transmit antennas, tx_sequence, ramps)
    "cyclic": (2, [0, 1], 8),
    "noncyclic": (3, [0, 2, 1, 2], 8),
    "three": (3, [0, 1, 2], 9),
}


@pytest.fixture(scope="module", params=list(TDM_CASES))
def tdm(request, run_pipeline):
    """A moving target seen by a time-division array; returns the run and its expected rows."""
    antennas, sequence, ramps = TDM_CASES[request.param]
    offsets = TDM_TX_OFFSETS_M[:antennas]
    position, velocity = target_track(TDM_RANGE_M, TDM_RANGE_RATE_MPS)
    name = f"fmcw-tdm-{request.param}"
    config = tdm_config(name, offsets, sequence, ramps, position, velocity)
    run = run_pipeline(config, name)
    timeline = tdm_timeline(ramps)
    order = [sequence[k % len(sequence)] for k in range(ramps)]
    tau = tdm_delays_s(timeline, offsets, order, position, velocity)
    return run, timeline, np.asarray(offsets), sequence, order, tau


def test_tdm_written_tx_config_follows_the_sequence(tdm):
    """Ramp k carries tx_config_id tx_sequence[k mod len] and is placed at that antenna."""
    run, timeline, offsets, sequence, order, _ = tdm
    np.testing.assert_array_equal(pulse_rows(run, "tx_transmission_id"), 1 + np.arange(len(order)))
    np.testing.assert_array_equal(pulse_rows(run, "tx_tx_config_id"), order)
    # Radar at the origin with identity attitude: TxPos is the antenna's body offset.
    np.testing.assert_array_equal(pulse_rows(run, "tx_TxPos", 3), offsets[order])
    # Switching antennas leaves the ramp timing alone.
    np.testing.assert_allclose(
        pulse_rows(run, "tx_TxTime"), np.arange(len(order)) * timeline.interval_s, rtol=0, atol=0
    )
    # The pulse sidecar lists the transmit antennas that tx_config_id indexes, next to
    # the receive channels.
    (sidecar,) = run.files("block-0-pulse-metadata.json")
    record = json.loads(sidecar.read_text())
    assert [row["phase_center_body_m"] for row in record["tx_antennas"]] == offsets.tolist()
    assert [row["phase_center_body_m"] for row in record["channels"]] == (
        timeline.rx_offsets_m.tolist()
    )
    # The schedule reports the resolved array once, with one repetition of the order.
    log = (run.directory / "stderr.log").read_text()
    assert (
        f"array: {len(timeline.rx_offsets_m)} receive elements, {len(offsets)} transmit "
        f"antennas, order {','.join(map(str, sequence))}" in log
    )


def test_tdm_chirps_keep_physical_order(tdm):
    """Chirp k of the output is ramp k in time, dechirped with its own antenna's delay.

    The target moves, so every ramp has its own delay; the model uses antenna
    order[k] at ramp start k * interval for chirp k. A reordered or regrouped
    output (all chirps of antenna 0 first) would not match.
    """
    run, timeline, _, _, _, tau = tdm
    iq = raw_iq(run, timeline)
    S = timeline.slope_hz_per_s
    u = timeline.adc_times_s
    advance = np.angle(iq[:, 1:, :] * np.conj(iq[:, :-1, :]))
    dtau = np.diff(tau, axis=1)[:, :, None]
    tau_mid = (tau[:, 1:] + tau[:, :-1])[:, :, None] / 2
    expected = 2 * math.pi * dtau * (timeline.carrier_hz + S * u - S * tau_mid)
    assert np.max(np.abs(wrapped(advance - expected))) < 2 * PHASE_TOLERANCE_RAD


@pytest.fixture(scope="module")
def tdm_static(run_pipeline):
    """A stationary target and two transmit antennas alternating over 8 ramps."""
    offsets = TDM_TX_OFFSETS_M[:2]
    position, _ = target_track(TDM_RANGE_M, 0.0)
    config = tdm_config("fmcw-tdm-static", offsets, [0, 1], 8, position)
    run = run_pipeline(config, "fmcw-tdm-static")
    timeline = tdm_timeline(8)
    order = [0, 1] * 4
    return timeline, raw_iq(run, timeline), np.asarray(offsets), position, order


def test_tdm_phase_between_antennas_is_the_path_difference(tdm_static):
    """Between the two antennas' chirps the phase moves by the transmit path difference.

    With a static scene only the transmit leg changes from chirp to chirp:
    dtau = (|P - t_b| - |P - t_a|) / c, and the dechirped phase moves by
    2 pi dtau (f0 + S u - S (tau_a + tau_b) / 2) on every receive element.
    """
    timeline, iq, offsets, position, order = tdm_static
    tau = tdm_delays_s(timeline, offsets, order, position)
    legs = np.linalg.norm(position[None, :] - offsets, axis=1)
    path_difference_m = legs[1] - legs[0]
    assert abs(path_difference_m) > 0.005  # more than a wavelength: the check is not vacuous
    S = timeline.slope_hz_per_s
    u = timeline.adc_times_s
    step = np.angle(iq[:, 1::2, :] * np.conj(iq[:, 0::2, :]))  # antenna 1 against antenna 0
    tau_mid = (tau[:, 1::2] + tau[:, 0::2])[:, :, None] / 2
    expected = 2 * math.pi * (path_difference_m / C) * (timeline.carrier_hz + S * u - S * tau_mid)
    assert np.max(np.abs(wrapped(step - expected))) < 2 * PHASE_TOLERANCE_RAD
    # Chirps of one antenna are identical: nothing else changes in a static scene.
    np.testing.assert_array_equal(iq[:, 0, :], iq[:, 2, :])
    np.testing.assert_array_equal(iq[:, 1, :], iq[:, 3, :])
    # And every sample has the absolute dechirp phase of its own antenna's delay.
    residual = np.angle(iq * np.exp(-1j * dechirp_phase_rad(timeline, tau)))
    assert np.max(np.abs(residual)) < PHASE_TOLERANCE_RAD


def test_tdm_history_ramp_echo_uses_the_earlier_antenna(run_pipeline):
    """With history_ramps 1, the echo heard one ramp late was sent by the earlier antenna.

    The target's delay (48 us) is longer than the ADC window, so window k holds
    no echo of its own ramp and all of ramp k - 1's, which started one interval
    T earlier from antenna order[k - 1]. Dechirped by ramp k's LO it has the
    phase of delay tau - T (f0 T is a whole number of cycles here). Window 0
    has no earlier ramp and is empty.
    """
    offsets = np.asarray(TDM_TX_OFFSETS_M[:2])
    timeline = tdm_timeline(8)
    delay_s = 48e-6
    assert timeline.adc_times_s[-1] < delay_s - timeline.interval_s + timeline.ramp_duration_s
    assert delay_s - timeline.interval_s < timeline.adc_times_s[0] < delay_s
    assert (timeline.carrier_hz * timeline.interval_s) % 1 == 0
    position = (delay_s * C / 2) * LOOK
    config = tdm_config("fmcw-tdm-history", offsets, [0, 1], 8, position, history=1)
    run = run_pipeline(config, "fmcw-tdm-history")
    order = [0, 1] * 4
    np.testing.assert_array_equal(pulse_rows(run, "tx_tx_config_id"), order)
    np.testing.assert_array_equal(pulse_rows(run, "tx_TxPos", 3), offsets[order])

    iq = raw_iq(run, timeline)
    assert not np.any(iq[:, 0, :])
    tau = tdm_delays_s(timeline, offsets, order, position)[:, :-1] - timeline.interval_s
    heard = iq[:, 1:, :]
    assert np.all(np.abs(heard) > 0)
    residual = np.angle(heard * np.exp(-1j * dechirp_phase_rad(timeline, tau)))
    assert np.max(np.abs(residual)) < PHASE_TOLERANCE_RAD
    # The two antennas' echoes differ by many times the tolerance, so the pairing matters.
    other = [1 - antenna for antenna in order]
    tau_other = tdm_delays_s(timeline, offsets, other, position)[:, :-1] - timeline.interval_s
    swapped = np.angle(heard * np.exp(-1j * dechirp_phase_rad(timeline, tau_other)))
    assert np.min(np.abs(swapped)) > 1000 * PHASE_TOLERANCE_RAD


def test_tdm_refusals(rejected_pipeline):
    """A sequence the array cannot honor is refused before the first block."""
    position, _ = target_track(TDM_RANGE_M, 0.0)
    two = TDM_TX_OFFSETS_M[:2]

    def refused(name, offsets, sequence, ramps):
        config = tdm_config(name, offsets, sequence, ramps, position)
        return rejected_pipeline(config, name)

    # An index the array does not have.
    log = refused("fmcw-tdm-refuse-index", two, [0, 2], 8)
    assert "names transmit antenna 2, but the array has 2" in log
    # Antennas that never transmit: the default sequence [0] with three antennas.
    log = refused("fmcw-tdm-refuse-unused", TDM_TX_OFFSETS_M, None, 8)
    assert "transmit antenna 1, 2 of the array's 3 never transmits" in log
    log = refused("fmcw-tdm-refuse-unused-one", TDM_TX_OFFSETS_M, [0, 2], 8)
    assert "transmit antenna 1 of the array's 3 never transmits" in log
    # A ramp count that is not a whole number of repetitions.
    log = refused("fmcw-tdm-refuse-partial", TDM_TX_OFFSETS_M, [0, 1, 2], 8)
    assert "whole number of repetitions of fmcw.tx_sequence" in log
    # Several transmit antennas on a fast-time (pulse-Doppler) timeline.
    offsets = ", ".join(str(offset) for offset in two)
    log = rejected_pipeline(
        "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array.yaml",
        "fmcw-tdm-refuse-pd",
        [f"models.array.params.tx_offsets_body_m=[{offsets}]"],
    )
    assert "several transmit antennas needs a dechirped (FMCW) timeline" in log


SCENARIO = f"{EXAMPLE}/fmcw-scenario.yaml"


@pytest.mark.parametrize(
    ("config", "override", "message"),
    [
        (PHYSICAL, "models.timeline.params.axis0=-1.0e-6", "axis0: value below minimum"),
        (PHYSICAL, "models.timeline.params.axis0=5.0e-6", "dechirped ADC samples must end"),
        (SCENARIO, "radar.sample_delay_s=-1.0e-6", "must be at or after the ramp start"),
        (SCENARIO, "radar.sample_delay_s=5.0e-6", "dechirped ADC samples must end"),
    ],
    ids=[
        "pipeline-before-ramp",
        "pipeline-past-ramp",
        "scenario-before-ramp",
        "scenario-past-ramp",
    ],
)
def test_adc_window_outside_the_ramp_is_refused(
    rejected_pipeline, request, config, override, message
):
    """Every ADC sample lies within its ramp [0, L) (P033).

    The example samples 64 points 0.25 us apart from 1 us of a 20 us ramp. A first sample before
    the ramp start would hold no echo of it; from 5 us the last sample (20.75 us) falls after the
    ramp's end, where the LO law would be extrapolated. The pipeline and the scenario both refuse
    them before the first block.
    """
    name = "fmcw-adc-" + request.node.callspec.id
    log = rejected_pipeline(config, name, [override])
    assert message in log


# The runnable example: two transmit antennas, four receive elements, three targets.
TDM_EXAMPLE = "examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml"


def test_tdm_example_matches_closed_form_echoes(run_pipeline):
    """Every sample of the example is the sum of its three targets' dechirped echoes.

    Chirp k on element n holds, for each target, amplitude sqrt(sigma) lambda /
    (R_tx R_rx) (up to the common link factor) and the dechirp phase of the
    delay (R_tx + R_rx) / c, with R_tx measured from antenna tx_sequence[k mod 2]
    and the geometry frozen at the start of ramp k. The ratio of the written
    signal to that sum must be one positive real number for all samples.
    """
    scenario = curf_pipeline.load_yaml(ROOT / TDM_EXAMPLE)
    radar = scenario["radar"]
    run = run_pipeline(TDM_EXAMPLE, "fmcw-tdm-example")
    log = (run.directory / "stderr.log").read_text()
    assert "array: 4 receive elements, 2 transmit antennas, order 0,1" in log

    (path,) = [p for p in run.files("block-0.c64") if p.parent.name == "raw"]
    iq, _ = curf_pipeline.signal_block(path.parent)
    rx = np.array(radar["array"]["rx_offsets_body_m"], dtype=float)
    tx = np.array(radar["array"]["tx_offsets_body_m"], dtype=float)
    sequence = radar["ramp"]["tx_sequence"]
    ramps, samples = int(radar["pulses"]), int(radar["samples"])
    assert (len(rx), len(tx), sequence) == (4, 2, [0, 1])
    assert iq.shape == (len(rx), ramps, samples)

    timeline = Timeline(
        carrier_hz=float(radar["carrier_hz"]),
        slope_hz_per_s=float(radar["ramp"]["slope_hz_per_s"]),
        ramp_duration_s=float(radar["ramp"]["duration_s"]),
        interval_s=1 / float(radar["prf_hz"]),
        axis0_s=float(radar["sample_delay_s"]),
        step_s=1 / float(radar["sample_rate_hz"]),
        samples=samples,
        ramps=ramps,
        tx_gain=float(radar["tx_antenna"]["power_gain"]),
        rx_gain=float(radar["rx_antenna"]["power_gain"]),
        rx_offsets_m=rx,
    )
    assert scenario["platform"] == {"position_m": [0.0, 0.0, 0.0]}  # at rest at the origin
    order = [sequence[k % len(sequence)] for k in range(ramps)]
    starts = np.arange(ramps) * timeline.interval_s
    wavelength = C / (timeline.carrier_hz + timeline.slope_hz_per_s * timeline.mid_adc_s)
    rx32 = rx.astype(np.float32).astype(np.float64)
    model = np.zeros(iq.shape, dtype=complex)
    for target in scenario["scene"]["targets"]:
        velocity = np.array(target.get("velocity_m_s", [0, 0, 0]), dtype=float)
        position = np.array(target["position_m"], dtype=float)[None, :] + np.outer(starts, velocity)
        tx_leg = np.linalg.norm(position - tx[order], axis=1)  # [ramp]
        rx_leg = np.linalg.norm(position[None, :, :] - rx32[:, None, :], axis=2)  # [element, ramp]
        tau = (tx_leg[None, :] + rx_leg) / C
        amplitude = math.sqrt(float(target["rcs_sqm"])) * wavelength / (tx_leg[None, :] * rx_leg)
        model += amplitude[:, :, None] * np.exp(1j * dechirp_phase_rad(timeline, tau))
    ratio = iq / model
    scale = np.mean(np.abs(ratio))
    assert scale > 0
    # Three echoes add with float32 rounding each; allow a few times one sample's rounding.
    assert np.max(np.abs(ratio / scale - 1)) < 2e-6


def test_tdm_scenario_refuses_processing_that_is_not_tdm_aware(rejected_pipeline):
    """With several transmit antennas a scenario refuses beam, Doppler and CFAR."""
    for step in ("beam", "doppler", "cfar"):
        log = rejected_pipeline(
            TDM_EXAMPLE,
            f"fmcw-tdm-refuse-{step}",
            [f"processing={{{step}: {{}}}}", "output.dir=/REPLACE_WITH_FRESH_OUTPUT_PATH"],
        )
        assert f"$.processing.{step}: the built-in FMCW chain is not TDM-aware" in log
    # The sequence checks apply to a scenario as to a pipeline.
    log = rejected_pipeline(
        TDM_EXAMPLE,
        "fmcw-tdm-refuse-scenario-index",
        ["radar.ramp.tx_sequence=[0, 2]", "output.dir=/REPLACE_WITH_FRESH_OUTPUT_PATH"],
    )
    assert "names transmit antenna 2, but the array has 2" in log
    log = rejected_pipeline(
        TDM_EXAMPLE,
        "fmcw-tdm-refuse-scenario-unused",
        ["radar.ramp.tx_sequence=[0]", "output.dir=/REPLACE_WITH_FRESH_OUTPUT_PATH"],
    )
    assert "transmit antenna 1 of the array's 2 never transmits" in log
