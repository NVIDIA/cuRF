# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pulse-Doppler physics checks against closed-form radar physics.

Each run places one Swerling-0 point target on the +x axis (or at a known
azimuth for the array) and compares the written raw IQ and range-Doppler map
with the radar equation, the round-trip delay, the Doppler shift and the known
processing gains. Every expected value comes from the config's own parameters.

Geometry is chosen so the answer is clean:
- The round-trip delay sits a quarter sample before an integer sample n0. The
  Barker chips are sampled exactly (half-open chip support), so samples
  n0..n0+12 each hold one full chip, and the sub-centimeter target motion over
  the CPI never moves a chip edge across a sample.
- The radial velocity puts the Doppler tone exactly on an FFT bin center, so
  there is no scalloping loss.
"""

import json
import math

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
from radar_physics import BOLTZMANN_J_PER_K, SPEED_OF_LIGHT_MPS, received_amplitude_sqrt_w

ROOT = curf_pipeline.ROOT

PD = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml"
PD_ARRAY = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array.yaml"
PD_SCENARIO = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml"

C = SPEED_OF_LIGHT_MPS

# Fixed scale of the pulse compression (after the 1/F inverse FFT).
COMPRESSION_SCALE = 0.8739
BARKER13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=float)

# Overrides used by every deterministic run: a nontrivial TX loss so the radar
# equation check covers it, and RCS 2 m^2 so RCS is not silently ignored.
TX_LOSS = 2.0
RCS_M2 = 2.0


class Radar:
    """Radar parameters read from a pipeline config (models.pd_* params)."""

    def __init__(self, config: str):
        models = curf_pipeline.load_yaml(ROOT / config)["models"]
        timing = models["pd_timing"]["params"]
        self.carrier_hz = float(timing["carrier_hz"])
        self.wavelength_m = C / self.carrier_hz
        self.peak_power_w = float(timing["peak_power_w"])
        self.sample_step_s = float(timing["axis_step"])
        self.axis0_s = float(timing["axis0"])
        self.samples = int(timing["sample_count"])
        self.pulse_times_s = np.asarray(timing["pulse_times_s"], dtype=float)
        self.pulses = len(self.pulse_times_s)
        self.prf_hz = 1 / (self.pulse_times_s[1] - self.pulse_times_s[0])
        waveform = models["pd_waveform"]["params"]
        assert waveform["family"] == "barker13"
        assert float(waveform["chip_duration"]) == self.sample_step_s, "one sample per chip"
        self.support_origin_s = float(waveform["support_origin"])
        self.tx_gain = float(models["pd_tx_pattern"]["params"]["power_gain"])
        self.rx_gain = float(models["pd_rx_pattern"]["params"]["power_gain"])
        self.chips = len(BARKER13)
        self.compressed_samples = self.samples - self.chips + 1
        # Doppler FFT: power-of-two padding, fftshift, crop to the pulse count.
        self.doppler_fft = 1 << (self.pulses - 1).bit_length()
        self.doppler_zero_bin = self.doppler_fft // 2 - (self.doppler_fft - self.pulses) // 2
        self.doppler_bin_hz = self.prf_hz / self.doppler_fft
        # Same axes as pd_processing_profile.
        self.range_origin_m = (self.axis0_s - self.support_origin_s) * C / 2
        self.range_bin_m = self.sample_step_s * C / 2
        array = models.get("array")
        self.rx_offsets_m = (
            np.asarray(array["params"]["rx_offsets_body_m"], dtype=float)
            if array
            else np.zeros((1, 3))
        )

    def quarter_sample_early_range(self, sample: int) -> float:
        """Range whose round-trip delay is sample - 1/4 samples after axis0."""
        return self.range_origin_m + (sample - 0.25) * self.range_bin_m

    def radial_velocity_for_bin(self, doppler_offset_bins: int) -> float:
        """v_r on a Doppler bin center. f_D = -2 v_r / lambda (receding is negative)."""
        return -doppler_offset_bins * self.doppler_bin_hz * self.wavelength_m / 2

    def echo_voltage(self, tx_range_m, rx_range_m, rcs_m2: float, tx_loss: float):
        """Return the radar equation as receiver-input voltage sqrt(W).

        sqrt(Pt Gt Gr lambda^2 sigma / ((4 pi)^3 Rt^2 Rr^2 L_tx)).
        """
        return received_amplitude_sqrt_w(
            self.peak_power_w,
            self.tx_gain,
            self.rx_gain,
            rcs_m2,
            self.wavelength_m,
            tx_range_m,
            rx_range_m,
            tx_loss,
        )

    def hamming(self) -> np.ndarray:
        """Symmetric, unnormalized Hamming window over the pulses."""
        return np.hamming(self.pulses)


def target_override(position_m, velocity_m_s, rcs_m2: float = RCS_M2) -> str:
    """Return the override that sets one Swerling 0 target with this position and velocity."""
    position = ", ".join(repr(float(v)) for v in position_m)
    velocity = ", ".join(repr(float(v)) for v in velocity_m_s)
    return (
        f"models.scene.params.targets=[{{id: 1, position_m: [{position}], "
        f"velocity_m_s: [{velocity}], rcs_sqm: {rcs_m2!r}, fluctuation_model: swerling_0}}]"
    )


def raw_iq(run, radar: Radar, channels: int = 1) -> np.ndarray:
    """Receiver output [channel, pulse, sample] (sqrt(W))."""
    return run.tensor("block-0.c64").reshape(channels, radar.pulses, radar.samples)


def range_doppler_map(run, radar: Radar) -> np.ndarray:
    """One-beam RDM [Doppler, range]."""
    return run.tensor("block-0-rdmap.c64").reshape(radar.pulses, radar.compressed_samples)


def detection_frame(run) -> dict:
    """The detection writer's frame record (one block): axes and zero-Doppler bin."""
    directories = [path.parent for path in run.files("frames.jsonl")]
    return curf_pipeline.detection_block(curf_pipeline.detection_directory(directories))["frame"]


# --------------------------------------------------------------------------
# Single-channel PD: range, Doppler and amplitude
# --------------------------------------------------------------------------

RANGE_SAMPLE = 40
# Approaching (positive Doppler) and receding (negative Doppler) targets.
DOPPLER_OFFSETS = [3, -5]


@pytest.fixture(scope="module")
def radar() -> Radar:
    """Return the PD example's radar parameters."""
    return Radar(PD)


@pytest.fixture(scope="module", params=DOPPLER_OFFSETS, ids=lambda m: f"doppler{m:+d}")
def moving_target(request, run_pipeline, radar):
    """One run with a target at RANGE_SAMPLE - 1/4 and on Doppler bin offset m."""
    offset = request.param
    range_m = radar.quarter_sample_early_range(RANGE_SAMPLE)
    velocity = radar.radial_velocity_for_bin(offset)
    run = run_pipeline(
        PD,
        f"pd-target-doppler{offset:+d}",
        [
            target_override([range_m, 0, 0], [velocity, 0, 0]),
            f"models.pd_timing.params.tx_loss={TX_LOSS!r}",
        ],
    )
    # Target on +x from a static radar at the origin: range at pulse p is
    # R0 + v t_p (epochs of the scene and timeline coincide).
    ranges_m = range_m + velocity * radar.pulse_times_s
    return run, offset, range_m, velocity, ranges_m


def test_range_peak_at_round_trip_delay(moving_target, radar):
    """The RDM peak lies at the range bin of the round-trip delay 2R/c."""
    run, offset, range_m, _, _ = moving_target
    rdm = np.abs(range_doppler_map(run, radar))
    _, range_bin = np.unravel_index(np.argmax(rdm), rdm.shape)

    # Echo starts at sample ceil((2R/c - axis0 + support_origin) / dt); the
    # sliced matched-filter output index equals that start sample.
    delay_samples = (2 * range_m / C - radar.axis0_s + radar.support_origin_s) / radar.sample_step_s
    assert range_bin == math.ceil(delay_samples) == RANGE_SAMPLE
    # Bin quantization: the bin's range is within half a bin of the target.
    bin_range_m = radar.range_origin_m + range_bin * radar.range_bin_m
    assert abs(bin_range_m - range_m) <= radar.range_bin_m / 2

    # The writer's axes use the same definition.
    axes = detection_frame(run)["axes"]
    assert axes["range_m"]["start"] == pytest.approx(radar.range_origin_m, abs=1e-12)
    assert axes["range_m"]["step"] == pytest.approx(radar.range_bin_m, rel=1e-12)
    assert axes["range_m"]["count"] == radar.compressed_samples


def test_writers_mark_a_clean_run_complete(moving_target):
    """The signal and detection writers each publish manifest.json, complete."""
    run = moving_target[0]
    manifests = run.files("manifest.json")
    assert len(manifests) == 2, manifests
    for path in manifests:
        assert json.loads(path.read_text()) == {"format_version": 1, "complete": True}
    assert not run.files("manifest.partial")


def test_doppler_peak_at_two_v_over_lambda(moving_target, radar):
    """The RDM peak lies at f_D = -2 v_r / lambda on the shifted, cropped axis."""
    run, offset, _, velocity, _ = moving_target
    rdm = np.abs(range_doppler_map(run, radar))
    doppler_bin, _ = np.unravel_index(np.argmax(rdm), rdm.shape)

    doppler_hz = -2 * velocity / radar.wavelength_m
    expected_bin = radar.doppler_zero_bin + round(doppler_hz / radar.doppler_bin_hz)
    assert expected_bin == radar.doppler_zero_bin + offset
    assert doppler_bin == expected_bin

    axes = detection_frame(run)["axes"]
    assert detection_frame(run)["doppler_zero_bin"] == radar.doppler_zero_bin
    doppler_axis = axes["doppler_hz"]
    assert doppler_axis["start"] == pytest.approx(-radar.doppler_zero_bin * radar.doppler_bin_hz)
    assert doppler_axis["step"] == pytest.approx(radar.doppler_bin_hz, rel=1e-12)
    velocity_axis = axes["velocity_mps"]
    measured_velocity = velocity_axis["start"] + doppler_bin * velocity_axis["step"]
    assert measured_velocity == pytest.approx(velocity, rel=1e-9)

    # Raw pulse-to-pulse carrier phase: exp(-i 2 pi fc 2 R_p / c) advances by
    # 2 pi f_D PRI per pulse. float32 phase error is ~1e-7 rad.
    iq = raw_iq(run, radar)[0]
    step = np.angle(iq[1:, RANGE_SAMPLE] * np.conj(iq[:-1, RANGE_SAMPLE]))
    expected_step = 2 * np.pi * doppler_hz / radar.prf_hz
    expected_step = (expected_step + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(step, expected_step, atol=1e-4)


def test_intra_pulse_doppler_phase_ramp(moving_target, radar):
    """Within one pulse the echo phase advances at f_D (intra_pulse_velocity motion)."""
    run, _, _, velocity, _ = moving_target
    iq = raw_iq(run, radar)[0, 0, RANGE_SAMPLE : RANGE_SAMPLE + radar.chips] / BARKER13
    slope_rad = np.angle(iq[1:] * np.conj(iq[:-1]))
    expected_rad = 2 * np.pi * (-2 * velocity / radar.wavelength_m) * radar.sample_step_s
    # The ramp is ~1e-4 rad per sample; float32 phase resolution is ~1e-7 rad.
    np.testing.assert_allclose(slope_rad, expected_rad, rtol=2e-3, atol=1e-6)


def test_raw_echo_matches_radar_equation(moving_target, radar):
    """Each raw echo sample has the radar-equation voltage, times the chip sign."""
    run, _, _, _, ranges_m = moving_target
    iq = raw_iq(run, radar)[0]
    expected = radar.echo_voltage(ranges_m, ranges_m, RCS_M2, TX_LOSS)  # per pulse
    echo = iq[:, RANGE_SAMPLE : RANGE_SAMPLE + radar.chips]
    # float32 storage: relative error ~1e-7; 1e-5 leaves room for summation order.
    np.testing.assert_allclose(
        np.abs(echo), np.broadcast_to(expected[:, None], echo.shape), rtol=1e-5
    )
    # Chip signs: echo / chip has a nearly constant phase across the pulse.
    ratio = echo / BARKER13
    assert np.all(np.real(ratio * np.conj(ratio[:, :1])) > 0)
    # No signal outside the echo (noise is off).
    outside = np.delete(iq, np.s_[RANGE_SAMPLE : RANGE_SAMPLE + radar.chips], axis=1)
    assert np.max(np.abs(outside)) <= 1e-6 * expected.max()


def test_zadoff_chu_pulsed_setup(run_pipeline, rejected_pipeline, radar):
    """Raw IQ preserves the authored code, and setup rejects a non-coprime root."""
    length = 13
    root = -5

    def model(sequence_index):
        return (
            "models.pd_waveform.params={family: polyphase, code: zadoff_chu, "
            f"chip_count: {length}, sequence_index: {sequence_index}, "
            f"chip_duration: {radar.sample_step_s!r}, support_origin: 0.0}}"
        )

    range_m = radar.quarter_sample_early_range(RANGE_SAMPLE)
    target = target_override([range_m, 0, 0], [0, 0, 0])
    run = run_pipeline(PD, "pd-zadoff-chu", [model(root), target])
    echo = raw_iq(run, radar)[0, 0, RANGE_SAMPLE : RANGE_SAMPLE + length]
    residue = np.array([(root * k * (k + 1)) % (2 * length) for k in range(length)])
    expected = np.exp(-1j * np.pi * residue / length)
    assert abs(echo[0]) > 0
    np.testing.assert_allclose(echo / echo[0], expected, rtol=1e-5, atol=1e-6)
    diagnostic = rejected_pipeline(PD, "pd-zadoff-chu-noncoprime", [model(length), target])
    assert "coprime" in diagnostic.lower()


def test_processed_peak_matches_processing_gains(moving_target, radar):
    """RDM peak = 0.8739 * sum|chip|^2 * sum_p w_p A_p (on-bin, so no scalloping)."""
    run, offset, _, _, ranges_m = moving_target
    rdm = range_doppler_map(run, radar)
    peak = abs(rdm[radar.doppler_zero_bin + offset, RANGE_SAMPLE])

    amplitudes = radar.echo_voltage(ranges_m, ranges_m, RCS_M2, TX_LOSS)
    # Matched filter: conj-reversed unit chips, 1/F inverse FFT, then 0.8739.
    compressed = COMPRESSION_SCALE * np.sum(BARKER13**2) * amplitudes
    # Unnormalized Doppler FFT of an on-bin tone: Hamming coherent sum.
    expected = np.sum(radar.hamming() * compressed)
    # Intra-pulse Doppler ramp loss is < 1e-7; float32 FFTs over 128 and 32
    # points accumulate ~1e-6 relative error.
    assert peak == pytest.approx(expected, rel=1e-5)


# --------------------------------------------------------------------------
# Receiver noise
# --------------------------------------------------------------------------

FAR_RANGE_M = 5000.0  # delay far beyond the 1.28 us receive window


@pytest.mark.parametrize(
    "name, noise_override, temperature_k, noise_factor, bandwidth_hz",
    [
        (
            "lossy",
            "models.pd_noise={type: curf.simulation.receiver.thermal_noise, "
            "params: {system_loss: 3, "
            "noise: {mode: hardware, temperature_k: 290, noise_factor: 2, "
            "noise_bandwidth_hz: 7.3e7}}}",
            290.0,
            2.0,
            73e6,
        ),
        (
            "chain",
            "models.pd_noise={type: curf.simulation.receiver.thermal_noise, params: {noise: "
            "{mode: hardware, temperature_k: 400, noise_factor: 4, noise_bandwidth_hz: 1.0e8}}}",
            400.0,
            4.0,
            1e8,
        ),
    ],
    ids=["lossy", "chain"],
)
def test_receiver_noise_variance_is_ktfb(
    run_pipeline, radar, name, noise_override, temperature_k, noise_factor, bandwidth_hz
):
    """With no echo in the window, the complex sample variance is k T F B.

    The samples sit after the system loss L, which scales only the echo
    (test_system_loss_scales_echo_once), so the SNR falls by L, not L^2.
    """
    run = run_pipeline(
        PD,
        f"pd-noise-{name}",
        [target_override([FAR_RANGE_M, 0, 0], [0, 0, 0]), noise_override],
    )
    iq = raw_iq(run, radar).ravel().astype(np.complex128)
    expected = BOLTZMANN_J_PER_K * temperature_k * noise_factor * bandwidth_hz

    # Mean of |n|^2 over n = 4096 complex Gaussian samples has relative std
    # 1/sqrt(n) = 1.6%; 5 sigma bounds the (seeded) estimate.
    n = iq.size
    tolerance = 5 / math.sqrt(n)
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(expected, rel=tolerance)
    # Circular: I and Q each carry half (relative std sqrt(2/n) each).
    assert np.var(iq.real) == pytest.approx(expected / 2, rel=5 * math.sqrt(2 / n))
    assert np.var(iq.imag) == pytest.approx(expected / 2, rel=5 * math.sqrt(2 / n))
    # Zero mean: std of the complex mean is sqrt(expected / n).
    assert abs(np.mean(iq)) <= 5 * math.sqrt(expected / n)

    # The signal header reports the same added variance.
    header = curf_pipeline.writer_frame(run.files("frames.jsonl")[0].parent)
    assert header["signal_header"]["noise_power"] == pytest.approx(expected, rel=1e-6)


# --------------------------------------------------------------------------
# Point-target device checks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, position_m, message, cause",
    [
        (
            "at-radar",
            [0.0, 0.0, 0.0],
            "point physical legs must be positive finite",
            "it is at the transmit or a receive position",
        ),
        (
            "beyond-f32",
            [1e39, 0.0, 0.0],
            "point carrier position or velocity is not representable",
            "does not fit f32",
        ),
    ],
)
def test_point_device_checks_fail_the_run(rejected_pipeline, name, position_m, message, cause):
    """The device carrier checks fail the run with the host reference's error.

    The states are checked on the device, which sets a mapped fault record; the
    single block's fault is reported after the run drains (drained_status). The
    log names the first faulting target, its TX time and what it failed.
    """
    stderr = rejected_pipeline(
        PD, f"pd-point-check-{name}", [target_override(position_m, [0, 0, 0])]
    )
    assert message in stderr, stderr[-2000:]
    assert "point target 1 at " in stderr and " s after the first block (GPS " in stderr, stderr[
        -2000:
    ]
    assert cause in stderr, stderr[-2000:]


# --------------------------------------------------------------------------
# Budget and limit refusals of a scaled-up run name what to change
# --------------------------------------------------------------------------


def test_unset_frame_caps_follow_the_collection(run_pipeline):
    """Without max_frame_bytes, the writers cap at what their input can carry.

    32768 pulses of 128 samples make an 84 MB detection map, above the 64 MiB
    the writers used to apply by default. The scenario sets no cap, so the map
    is written whole: a run the plan admits is not refused by a writer.
    """
    pulses, samples = 32768, 128
    run = run_pipeline(
        PD_SCENARIO,
        "pd-frame-cap-from-input",
        [
            f"radar.pulses={pulses}",
            f"radar.samples={samples}",
            "execution={device_budget_bytes: 2000000000, pinned_budget_bytes: 400000000}",
        ],
    )
    directories = [p.parent for p in run.files("frames.jsonl") if p.parent.name == "detections"]
    assert len(directories) == 1, run.files("frames.jsonl")
    total = sum(p.stat().st_size for p in directories[0].iterdir() if p.suffix in (".c64", ".f32"))
    assert total > 64 * 1024 * 1024, total


@pytest.mark.parametrize(
    "name, overrides, expected",
    [
        (
            "pinned-budget",
            ["execution.memory_plan={}", "execution.pinned_budget_bytes=4096"],
            [
                "minimum working set does not fit the checked plan budgets: the pinned budget is "
                "4096 bytes",
                "raise execution.pinned_budget_bytes",
            ],
        ),
        (
            "device-budget",
            ["execution.memory_plan={}", "execution.device_budget_bytes=65536"],
            ["the device budget is 65536 bytes", "raise execution.device_budget_bytes"],
        ),
        (
            "work-limit",
            ["execution.work_limits={max_carriers: 0, max_paths: 1024, max_bytes: 33554432}"],
            [
                "limits max_carriers 0, max_paths 1024, max_bytes 33554432",
                "carriers above max_carriers (execution.work_limits.max_carriers)",
            ],
        ),
        (
            "signal-frame",
            ["stages.pd_output.params.max_frame_bytes=1024"],
            [
                "the signal writer's max_frame_bytes is 1024",
                "signal frame exceeds writer byte limit: raise the signal writer's "
                "max_frame_bytes stage parameter",
            ],
        ),
        (
            "detection-frame",
            ["stages.detections.params.max_frame_bytes=1024"],
            [
                "the detection writer's max_frame_bytes is 1024",
                "detection frame byte limit exceeded: raise the detection writer's "
                "max_frame_bytes stage parameter, or leave it out to size it from the input",
            ],
        ),
    ],
)
def test_scaling_refusals_name_the_limit(rejected_pipeline, name, overrides, expected):
    """Each refusal a larger collection meets names the budget or limit and its key."""
    stderr = rejected_pipeline(PD, f"pd-refusal-{name}", overrides)
    for text in expected:
        assert text in stderr, stderr[-2000:]


def test_system_loss_scales_echo_once(run_pipeline, radar):
    """System loss L divides the echo power by L.

    With the noise at k T F B (test_receiver_noise_variance_is_ktfb) the SNR falls by L.
    """
    loss = 3.0
    range_m = radar.quarter_sample_early_range(RANGE_SAMPLE)
    run = run_pipeline(
        PD,
        "pd-system-loss",
        [
            target_override([range_m, 0, 0], [0, 0, 0]),
            f"models.pd_timing.params.tx_loss={TX_LOSS!r}",
            "models.pd_noise={type: curf.simulation.receiver.thermal_noise, params: "
            "{system_loss: 3, noise: {mode: 'off'}}}",
        ],
    )
    echo = raw_iq(run, radar)[0][:, RANGE_SAMPLE : RANGE_SAMPLE + radar.chips]
    expected = radar.echo_voltage(range_m, range_m, RCS_M2, TX_LOSS) / math.sqrt(loss)
    # float32 storage and the f32 loss scale: relative error ~1e-7.
    np.testing.assert_allclose(np.abs(echo), expected, rtol=1e-5)


# --------------------------------------------------------------------------
# Receive array: beam steering and coherent gain
# --------------------------------------------------------------------------

ARRAY_RANGE_SAMPLE = 60
TARGET_AZIMUTH_DEG = 30.0
# -30 deg is a null for four half-wavelength elements and target at +30 deg:
# it catches a steering phase sign error, which would put the peak there.
STEER_AZIMUTHS_DEG = [-30.0, 0.0, 15.0, 30.0, 45.0]


@pytest.fixture(scope="module")
def array_radar() -> Radar:
    """Return the PD array example's radar parameters."""
    return Radar(PD_ARRAY)


@pytest.fixture(scope="module")
def array_scan(run_pipeline, array_radar):
    """Beam peaks for a static target at 30 deg, steered at each STEER_AZIMUTHS_DEG."""
    radar = array_radar
    range_m = radar.quarter_sample_early_range(ARRAY_RANGE_SAMPLE)
    azimuth = math.radians(TARGET_AZIMUTH_DEG)
    position = np.array([range_m * math.cos(azimuth), range_m * math.sin(azimuth), 0.0])
    peaks = {}
    for steer_deg in STEER_AZIMUTHS_DEG:
        run = run_pipeline(
            PD_ARRAY,
            f"pd-array-steer{steer_deg:+.0f}",
            [
                target_override(position, [0, 0, 0]),
                f"models.pd_timing.params.tx_loss={TX_LOSS!r}",
                f"stages.beamform.params.azimuth_rad={math.radians(steer_deg)!r}",
            ],
        )
        rdm = np.abs(range_doppler_map(run, radar))
        peak_index = np.unravel_index(np.argmax(rdm), rdm.shape)
        peaks[steer_deg] = (rdm[radar.doppler_zero_bin, ARRAY_RANGE_SAMPLE], peak_index, run)
    return position, peaks


def expected_beam_peak(radar: Radar, position: np.ndarray, steer_deg: float) -> float:
    """Expected RDM peak for one receive beam (unit_noise weights, 1/sqrt(E)).

    Element e receives A_e exp(-i 2 pi fc (R_tx + R_e) / c); the beamformer
    multiplies by exp(-i k u_s . r_e) / sqrt(E) and sums. Exact element ranges
    keep near-field and per-element amplitude terms.
    """
    k = 2 * np.pi / radar.wavelength_m
    tx_range = np.linalg.norm(position)
    rx_ranges = np.linalg.norm(position[None, :] - radar.rx_offsets_m, axis=1)
    element_voltage = radar.echo_voltage(tx_range, rx_ranges, RCS_M2, TX_LOSS)
    element_phase = -k * (tx_range + rx_ranges)
    steer = math.radians(steer_deg)
    look = np.array([math.cos(steer), math.sin(steer), 0.0])
    weights = np.exp(-1j * k * radar.rx_offsets_m @ look) / math.sqrt(len(radar.rx_offsets_m))
    beam = abs(np.sum(weights * element_voltage * np.exp(1j * element_phase)))
    return COMPRESSION_SCALE * np.sum(BARKER13**2) * np.sum(radar.hamming()) * beam


def test_array_beam_peaks_at_target_azimuth(array_scan, array_radar):
    """The steered beam is strongest when pointed at the target, at its range and zero Doppler."""
    _, peaks = array_scan
    best = max(peaks, key=lambda steer: peaks[steer][0])
    assert best == TARGET_AZIMUTH_DEG
    _, peak_index, _ = peaks[TARGET_AZIMUTH_DEG]
    assert tuple(peak_index) == (array_radar.doppler_zero_bin, ARRAY_RANGE_SAMPLE)


def test_array_coherent_gain_over_one_element(array_scan, array_radar):
    """On target, unit_noise beamforming gives sqrt(E) times one element's peak."""
    position, peaks = array_scan
    radar = array_radar
    elements = len(radar.rx_offsets_m)
    tx_range = np.linalg.norm(position)
    one_element = (
        COMPRESSION_SCALE
        * np.sum(BARKER13**2)
        * np.sum(radar.hamming())
        * radar.echo_voltage(tx_range, tx_range, RCS_M2, TX_LOSS)
    )
    on_target = peaks[TARGET_AZIMUTH_DEG][0]
    # Element-to-element range differences (< 6 mm at 90 m) change the
    # amplitude by < 1e-4 and the steering phase match by < 1e-6 rad.
    assert on_target / one_element == pytest.approx(math.sqrt(elements), rel=2e-4)


@pytest.mark.parametrize("steer_deg", STEER_AZIMUTHS_DEG)
def test_array_beam_pattern(array_scan, array_radar, steer_deg):
    """Every steered peak matches the closed-form array factor."""
    position, peaks = array_scan
    expected = expected_beam_peak(array_radar, position, steer_deg)
    on_target = expected_beam_peak(array_radar, position, TARGET_AZIMUTH_DEG)
    # float32 weights and samples: ~1e-6 relative to the on-target peak.
    assert peaks[steer_deg][0] == pytest.approx(expected, abs=1e-4 * on_target)
