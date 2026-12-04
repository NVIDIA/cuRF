# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bistatic pulse-Doppler checks (docs/explanation/simulation/physics/bistatic.md).

test_pd's pipeline (pd.yaml: 77 GHz, Barker-13 sampled one sample per chip,
32 pulses at 20 kHz, noise off, TX loss 2) with a `receiver_platform` model
bound to the schedule stage and the timeline's `geometry: bistatic`, compared
with FP64 host evaluations of the two-leg radar equation (radar_physics):

- Coincident receiver: a receiver platform with the transmitter's pose gives
  raw IQ, maps and detections bitwise equal to the monostatic run; the
  bistatic axes are the monostatic ones times two (range sum, range-rate sum);
  monostatic truth has tx_range_m = rx_range_m = range_m and a zero bistatic
  angle, and the coincident run's truth is the monostatic truth.
- Two legs and moving platforms: transmitter turned 40 degrees, at rest or
  moving, moving receiver turned 150 degrees, Gaussian TX and RX patterns, two
  moving Swerling-0 targets with bistatic angles of 146 and 72 degrees,
  stop-and-hop synthesis. Every echo sample equals
  sqrt(P_t G_t G_r lambda^2 sigma / ((4 pi)^3 R_t^2 R_r^2 L)) * chip *
  exp(-i 2 pi f_c (R_t + R_r) / c), G_t along the TX leg in the TX attitude and
  G_r along the RX leg in the RX attitude, the target and transmitter at the
  transmit time and the receiver at each window's receive time; the truth rows
  (Doppler from all three velocities) match the same evaluation.
- In-pulse Doppler: the same two-leg scenes with motion: intra_pulse_velocity
  add exp(-i 2 pi f_D t) to every sample, f_D from each leg's rate relative
  to its endpoint (target minus transmitter, target minus receiver); the
  target-only rate is shown to miss by more than 100 times the phase tolerance.
- Non-linear motion: the same targets and patterns with a
  transmitter on curf.simulation.platform.track (constant turn rate: heading and body
  yaw turn 2.2 degrees over the CPI) and a receiver on curf.simulation.platform.sampled
  with one knot per window receive time (plus one before and after) on a
  climbing arc, velocity and yaw (3.6 degrees over the CPI) changing every
  pulse. The written RX poses equal the knots bitwise; the TX poses equal an
  independent FP64 evaluation of the circular track (center form, not the
  engine's chord form) to 1e-12 (m, m/s, quaternion components); echo samples
  and truth match the reference from those per-pulse poses at the echo and
  truth tolerances below.
- constant_loss: the moving-transmitter scene with a one-way loss L = 2 on each
  leg: every echo sample is the vacuum closed form over L, phase unchanged.
- Direct path: the same scene with direct_path: the added signal is the direct
  TX-to-RX pulse at delay L / c with sqrt(P_t / L) lambda / (4 pi L) H_t H_r. With
  motion: intra_pulse_velocity it also has exp(-i 2 pi f_D t), f_D from the baseline's
  rate (receiver minus transmitter velocity along the TX-to-RX direction); the
  stop-and-hop pulse is shown to miss by more than 10 times the phase tolerance.
- Receive array: test_pd's 4-element array on a static receiver turned 90
  degrees: the written receive phase centers are the body offsets rotated by
  RcvAtt, and the beam peaks at the target's body azimuth, at its range-sum bin.
- Refusals: the schedule, scatter, STC and timeline refusals.
- The example's processed output: the bistatic example's static-receiver
  scenario: every target's map peak is at the bin of its range sum and Doppler
  shift, and its detection within one bin of the truth range sum and
  range-rate sum.

Tolerances: those of test_pd's point-target synthesis
check (rtol 1e-5 on echo amplitudes) for every echo and direct-path sample,
with the phase checked to 1e-4 rad as test_pd's pulse-to-pulse phase; truth
ranges rtol 1e-12, angles 1e-12 rad, Doppler rtol 1e-9 and signal power rtol
1e-5 (an f32 coefficient), there being no earlier truth-value test.

Forward-scatter RCS, against
the closed form mean sigma = sigma_mono + (4 pi A^2 / lambda^2) [2 J1(x) / x]^2,
x = (2 pi / lambda) sqrt(A / pi) (pi - beta), beta = atan2(|t x r|, t . r),
with J1 from its own power series in decimal arithmetic carried 40 digits
beyond its largest term:

- Two legs: a static transmitter, a static receiver 200 m away and
  isotropic antennas; Swerling-0 targets with forward_scatter (A = 0.01 m^2,
  first null 2.4 deg off forward at 77 GHz) at beta near 179, 175 and 150 deg,
  a Swerling-2 one near 178 deg and a plain Swerling-0 one near 179.5 deg, all
  moving, direct path off. Truth rcs_sqm equals the closed form at each pulse's
  geometry (rtol 1e-9), the plain target's equals its rcs_sqm exactly, every
  echo sample equals echo_reference with the truth sigma (the echo tolerances
  above; the Swerling-2 echo so checks the device draws against the host
  truth) and signal_power_w is the reference power with that sigma (rtol 1e-5).
- Monostatic scene: pd.yaml's monostatic scene with forward_scatter on its
  Swerling-0 target and on an ID no target has: that target's truth rcs_sqm is
  the closed form at beta = 0 (rtol 1e-9); every other target's truth equals
  the monostatic run's bitwise.
- Receive history: the example's forward-scatter scenario with moving,
  turned platforms, a TX offset and a two-element receive array, 75 kHz PRF
  and history_pulses 1, so every echo lands in the window after its pulse.
  Truth rcs_sqm of each window's nominal source equals the closed form from
  the written TxPos of that source row and the window's RcvPos (rtol 1e-9).
- Refusals: the model's refusals of a malformed targets list (including a
  duplicate ID) and a missing base,
  through the composer.
"""

import decimal
import math
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml
from conftest import _runner_and_plugins, example_plugin
from radar_physics import SPEED_OF_LIGHT_MPS, received_amplitude_sqrt_w
from test_pd import BARKER13, PD, PD_ARRAY, Radar

ROOT = curf_pipeline.ROOT
sys.path.insert(0, str(ROOT / "examples/simulation/scenarios/pulse-doppler/bistatic"))
import bistatic as example  # noqa: E402

C = SPEED_OF_LIGHT_MPS
TX_LOSS = 2.0
RCS_M2 = 2.0
RTOL = 1e-5
PHASE_RAD = 1e-4
FMCW = "examples/simulation/scenarios/fmcw/point-target/pipeline-rdm.yaml"
SAR_FD = "examples/simulation/scenarios/sar/spotlight/config/sar-fd.yaml"
EXAMPLE = "examples/simulation/scenarios/pulse-doppler/bistatic/static-receiver.yaml"


# --------------------------------------------------------------------------
# FP64 host geometry
# --------------------------------------------------------------------------


def yaw(degrees: float) -> list:
    """Body-to-scene quaternion [w, x, y, z] of a turn about +z."""
    half = math.radians(degrees) / 2
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def rotate(q, v) -> np.ndarray:
    """Active rotation of v by the unit quaternion q (as radio::scalar::rotate)."""
    w, axis = q[0], np.asarray(q[1:], float)
    a = np.cross(axis, v)
    return np.asarray(v, float) + 2 * (w * a + np.cross(axis, a))


def to_body(q, v) -> np.ndarray:
    """A scene-frame vector in the body frame of attitude q."""
    return rotate([q[0], -q[1], -q[2], -q[3]], v)


class Gaussian:
    """curf.simulation.antenna.analytic, family gaussian, in an identity mount."""

    def __init__(self, power_gain: float, beamwidth_rad: float):
        self.power_gain, self.beamwidth = power_gain, beamwidth_rad

    def model(self) -> dict:
        """The model definition for a pipeline config."""
        return {
            "type": "curf.simulation.antenna.analytic",
            "params": {
                "family": "gaussian",
                "az_beamwidth_rad": self.beamwidth,
                "el_beamwidth_rad": self.beamwidth,
                "power_gain": self.power_gain,
            },
        }

    def voltage(self, attitude, direction) -> float:
        """Voltage gain toward a scene-frame direction from a body of `attitude`."""
        d = to_body(attitude, direction)
        if d[0] <= 0:
            return 0.0
        az, el = math.atan2(d[1], d[0]), math.atan2(d[2], math.hypot(d[0], d[1]))
        shape = math.exp(
            -2 * math.log(2) * ((az / self.beamwidth) ** 2 + (el / self.beamwidth) ** 2)
        )
        return math.sqrt(self.power_gain) * shape


def chips(delay_s: float, radar: Radar) -> np.ndarray:
    """Barker chip value of every receive sample for a pulse delayed by delay_s (0 outside)."""
    t = radar.axis0_s + np.arange(radar.samples) * radar.sample_step_s - delay_s
    index = np.floor(t / radar.sample_step_s).astype(int)
    inside = (t >= 0) & (index < radar.chips)
    values = np.zeros(radar.samples)
    values[inside] = BARKER13[index[inside]]
    return values


def chip_margin(delay_s: float, radar: Radar) -> float:
    """Distance, in samples, from the nearest sample to a chip edge (0.5 is the most)."""
    fraction = ((delay_s - radar.axis0_s) / radar.sample_step_s) % 1
    return min(fraction, 1 - fraction)


def place_on_range_sum(origin, direction, receiver, range_sum_m) -> np.ndarray:
    """The point origin + d * direction whose |p - origin| + |p - receiver| is range_sum_m."""
    low, high = 0.0, range_sum_m
    for _ in range(200):
        d = (low + high) / 2
        total = d + np.linalg.norm(origin + d * direction - receiver)
        low, high = (d, high) if total < range_sum_m else (low, d)
    return origin + d * direction


# --------------------------------------------------------------------------
# Configs and runs
# --------------------------------------------------------------------------


def bound_models(document: dict) -> set:
    """Every model a stage binds, directly or through other models."""
    pending = []
    for stage in document["stages"].values():
        for value in stage.get("models", {}).values():
            pending += value if isinstance(value, list) else [value]
    bound = set()
    while pending:
        name = pending.pop()
        if name not in bound:
            bound.add(name)
            for value in document["models"][name].get("models", {}).values():
                pending += value if isinstance(value, list) else [value]
    return bound


def config(
    name,
    *,
    base=PD,
    targets=None,
    platform=None,
    receiver=None,
    geometry="bistatic",
    antennas=None,
    direct=False,
    truth=True,
    edit=None,
):
    """`base` with a receiver platform, timeline geometry, antennas and truth; returns its path.

    `receiver` holds curf.simulation.platform.linear params of the schedule's
    receiver_platform (entity 2, referenced to the scene epoch, as the
    scenario expansion writes it); `geometry` None leaves the timeline
    monostatic. With truth the scatter stage's truth, the pulse block and the
    signal go to a block writer. `edit` may change the document last. Unbound
    models are dropped (the composer rejects them).
    """
    doc = curf_pipeline.load_yaml(ROOT / base)
    models, stages = doc["models"], doc["stages"]
    models["pd_timing"]["params"]["tx_loss"] = TX_LOSS
    if targets is not None:
        models["scene"]["params"]["targets"] = targets
        models["scene"]["params"]["target_capacity"] = len(targets)
    if platform:
        models["platform"]["params"].update(
            {"reference_epoch_gps_ns": models["scene"]["params"]["epoch_gps_ns"], **platform}
        )
    if receiver is not None:
        models["receiver_platform"] = {
            "type": "curf.simulation.platform.linear",
            "params": {
                "entity_id": 2,
                "reference_epoch_gps_ns": models["scene"]["params"]["epoch_gps_ns"],
                **receiver,
            },
        }
        stages["pd_schedule"]["models"]["receiver_platform"] = "receiver_platform"
    if geometry:
        models["pd_timing"]["params"]["geometry"] = geometry
    if antennas:
        models["pd_tx_pattern"], models["pd_rx_pattern"] = antennas[0].model(), antennas[1].model()
    if direct:
        stages["pd_synthesize"]["params"]["direct_path"] = True
        stages["pd_synthesize"]["models"].update(
            {"tx_pattern": "pd_tx_pattern", "rx_pattern": "pd_rx_pattern"}
        )
    if truth:
        stages["write"] = {
            "type": "curf.simulation.io.block_writer",
            "params": {"output_dir": "/REPLACE_WITH_FRESH_OUTPUT_PATH/raw", "overwrite": False},
            "models": {"waveform": "pd_waveform", "timeline": "pd_timing"},
        }
        doc["flows"] += [
            ["pd_schedule.pulse", "write.pulse"],
            ["pd_scatter.carrier", "write.carrier"],
            ["pd_receive.signal", "write.signal"],
            ["pd_scatter.truth", "write.truth"],
        ]
        doc["execution"]["truth_enabled"] = True
    if edit:
        edit(doc)
    doc["models"] = {k: v for k, v in doc["models"].items() if k in bound_models(doc)}
    directory = curf_pipeline.fresh_directory(ROOT / base, "physics", f"{name}-config")
    path = directory / (ROOT / base).name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def point(target_id, position_m, velocity_m_s=(0, 0, 0)) -> dict:
    """A Swerling-0 scene target of RCS_M2."""
    return {
        "id": target_id,
        "position_m": [float(v) for v in position_m],
        "velocity_m_s": [float(v) for v in velocity_m_s],
        "rcs_sqm": RCS_M2,
        "fluctuation_model": "swerling_0",
    }


def written(run, record: str, field: str) -> np.ndarray:
    """A block writer tensor of block 0, flat."""
    (path,) = run.files(f"block-0-{record}-{field}.*")
    return curf_pipeline.tensor(path)


def detection_frame(run) -> dict:
    """The detection writer's block of a run (maps, axes and frame record)."""
    directories = [path.parent for path in run.files("frames.jsonl")]
    return curf_pipeline.detection_block(curf_pipeline.detection_directory(directories))


@pytest.fixture(scope="module")
def radar() -> Radar:
    """test_pd's radar parameters."""
    return Radar(PD)


# --------------------------------------------------------------------------
# A coincident receiver is the monostatic radar, bit for bit
# --------------------------------------------------------------------------

MAP_FILES = (
    "block-0.c64",
    "block-0-rdmap.c64",
    "block-0-power.f32",
    "block-0-noise_estimate.f32",
    "block-0-rdmap_detects.f32",
)


@pytest.fixture(scope="module")
def coincident(run_pipeline):
    """pd.yaml's five Swerling targets, monostatic and with a coincident receiver platform."""
    monostatic = run_pipeline(config("bistatic-v1-mono", geometry=None), "bistatic-v1-mono")
    receiver = {"position_m": [0, 0, 0]}
    bistatic = run_pipeline(
        config("bistatic-v1-coincident", receiver=receiver), "bistatic-v1-coincident"
    )
    return monostatic, bistatic


def test_coincident_receiver_is_bitwise_monostatic(coincident):
    """Raw IQ, the range-Doppler map, power, noise and detections are bitwise equal."""
    monostatic, bistatic = coincident
    for name in MAP_FILES:
        (a,), (b,) = monostatic.files(name), bistatic.files(name)
        assert a.read_bytes() == b.read_bytes(), name
    assert np.count_nonzero(monostatic.tensor("block-0-rdmap_detects.f32")) > 0


def test_bistatic_axes_are_range_sums(coincident, radar):
    """Monostatic axes are c tau / 2 and -lambda f_D / 2, bistatic c tau and -lambda f_D."""
    monostatic, bistatic = (detection_frame(run)["frame"]["axes"] for run in coincident)
    assert set(monostatic) == {"range_m", "doppler_hz", "velocity_mps"}
    assert set(bistatic) == {"range_sum_m", "doppler_hz", "range_rate_sum_m_s"}
    assert monostatic["range_m"]["step"] == pytest.approx(radar.sample_step_s * C / 2, rel=1e-15)
    assert bistatic["range_sum_m"]["step"] == pytest.approx(radar.sample_step_s * C, rel=1e-15)
    assert bistatic["range_sum_m"]["start"] == 2 * monostatic["range_m"]["start"]
    assert bistatic["range_sum_m"]["count"] == monostatic["range_m"]["count"]
    assert bistatic["doppler_hz"] == monostatic["doppler_hz"]
    step = monostatic["velocity_mps"]["step"]
    assert step == pytest.approx(-radar.wavelength_m * radar.doppler_bin_hz / 2, rel=1e-15)
    assert bistatic["range_rate_sum_m_s"]["step"] == pytest.approx(2 * step, rel=1e-15)


def test_monostatic_truth_legs(coincident):
    """Monostatic truth has equal legs and a zero bistatic angle.

    range_m equals each leg, and the coincident receiver's truth is the monostatic truth.
    """
    monostatic, bistatic = coincident
    range_m = written(monostatic, "truth", "point_targets_range_m")
    assert range_m.size >= 32 * 5
    np.testing.assert_array_equal(written(monostatic, "truth", "point_targets_tx_range_m"), range_m)
    np.testing.assert_array_equal(written(monostatic, "truth", "point_targets_rx_range_m"), range_m)
    assert np.all(written(monostatic, "truth", "point_targets_bistatic_angle_rad") == 0)
    for field in (
        "range_m",
        "doppler_hz",
        "azimuth_rad",
        "elevation_rad",
        "signal_power_w",
        "tx_range_m",
        "rx_range_m",
        "bistatic_angle_rad",
        "rcs_sqm",
    ):
        np.testing.assert_array_equal(
            written(bistatic, "truth", f"point_targets_{field}"),
            written(monostatic, "truth", f"point_targets_{field}"),
            field,
        )


# --------------------------------------------------------------------------
# Two legs, two attitudes, moving platforms and targets
# --------------------------------------------------------------------------

TX_ATTITUDE = yaw(40.0)
RX_ATTITUDE = yaw(150.0)
RX_POSITION = np.array([200.0, 0.0, 5.0])
RX_VELOCITY = np.array([-15.0, 5.0, 0.0])
TX_ANTENNA = Gaussian(100.0, 1.6)
RX_ANTENNA = Gaussian(50.0, 1.6)
# Bistatic angles 146.5 and 72 degrees and range sums 208.9 and 308.0 m at the first pulse;
# both targets move.
TARGETS = {
    1: (np.array([100.0, 30.0, 0.0]), np.array([5.0, -12.0, 0.0])),
    2: (np.array([20.0, 100.0, 0.0]), np.array([-9.0, 4.0, 1.0])),
}
# The transmitter's velocity: at rest, or moving too.
TX_VELOCITIES = {"static-tx": np.zeros(3), "moving-tx": np.array([8.0, -6.0, 0.0])}


class Poses(NamedTuple):
    """Per-pulse poses [pulse, 3 or 4].

    The transmitter at each transmit time and the receiver at each window's receive time
    (the same instants, the pulse times, here).
    """

    tx_pos: np.ndarray
    tx_vel: np.ndarray
    tx_att: np.ndarray
    rx_pos: np.ndarray
    rx_vel: np.ndarray
    rx_att: np.ndarray


def linear_poses(radar: Radar, tx_velocity) -> Poses:
    """Two-leg linear motion: the transmitter from the origin, the receiver from RX_POSITION."""
    times, pulses = radar.pulse_times_s, radar.pulses
    return Poses(
        np.outer(times, tx_velocity),
        np.tile(tx_velocity, (pulses, 1)),
        np.tile(TX_ATTITUDE, (pulses, 1)),
        RX_POSITION + np.outer(times, RX_VELOCITY),
        np.tile(RX_VELOCITY, (pulses, 1)),
        np.tile(RX_ATTITUDE, (pulses, 1)),
    )


def two_leg_scene(name, platform, receiver, direct=False, motion="stop_and_hop", loss=None):
    """The two-leg scene's config with these platform and receiver params, optionally direct path.

    Stop-and-hop synthesis by default: every pulse sees each pose at its own instant, so every
    sample has a closed form; intra_pulse_velocity adds echo_reference's in-pulse ramp. `loss`
    replaces vacuum with constant_loss of that one-way power ratio.
    """

    def stop_and_hop(doc):
        doc["stages"]["pd_synthesize"]["params"]["motion"] = motion
        if loss is not None:
            doc["models"]["pd_propagation"] = {
                "type": "curf.simulation.propagation.constant_loss",
                "params": {"one_way_power_loss": loss},
            }

    return config(
        name,
        targets=[point(i, p, v) for i, (p, v) in TARGETS.items()],
        platform=platform,
        receiver=receiver,
        antennas=(TX_ANTENNA, RX_ANTENNA),
        direct=direct,
        edit=stop_and_hop,
    )


def linear_scene(name, tx_velocity, direct=False, motion="stop_and_hop", loss=None):
    """The two-leg scene: linear transmitter and receiver."""
    return two_leg_scene(
        name,
        {"attitude": TX_ATTITUDE, "velocity_m_s": tx_velocity.tolist()},
        {
            "position_m": RX_POSITION.tolist(),
            "velocity_m_s": RX_VELOCITY.tolist(),
            "attitude": RX_ATTITUDE,
        },
        direct,
        motion,
        loss,
    )


@pytest.fixture(scope="module", params=list(TX_VELOCITIES), ids=list(TX_VELOCITIES))
def two_leg(request, run_pipeline, radar):
    """The two-leg run for one transmitter velocity: (case, scene factory, poses, run)."""
    case = request.param
    velocity = TX_VELOCITIES[case]
    name = f"bistatic-v2-{case}"
    run = run_pipeline(linear_scene(name, velocity), name)
    return (
        case,
        lambda n, direct: linear_scene(n, velocity, direct),
        linear_poses(radar, velocity),
        run,
    )


def echo_reference(
    radar: Radar, poses: Poses, targets=None, antennas=None, sigma=None, intra_pulse=None
) -> tuple[np.ndarray, dict]:
    """FP64 echo of the targets [pulse, sample] and per-target legs [pulse].

    Stop-and-hop: the target and the transmitter at the transmit time, the receiver at the
    window's receive time, each gain along its leg in that pulse's attitude. Each row holds
    the TX and RX legs (target minus platform), their ranges, the received voltage and the
    range-rate sum. `targets` maps an ID to (start, velocity) (default TARGETS), `antennas`
    is the (TX, RX) pair (default TX_ANTENNA, RX_ANTENNA) and
    `sigma(target_id, pulse, tx_leg, rx_leg)` the RCS in m^2 (default RCS_M2).

    `intra_pulse` adds the in-pulse Doppler of motion: intra_pulse_velocity
    (signal-synthesis.md "In-pulse Doppler"): the phase -2 pi f_D t at sample time t after the
    transmission, f_D = f_c / c times the range-rate sum. "relative" takes each leg's rate
    relative to its endpoint (target minus transmitter, target minus receiver); "target" the
    target's velocity alone (the earlier model), for the negative control.
    """
    sample_time_s = radar.axis0_s + np.arange(radar.samples) * radar.sample_step_s
    targets = TARGETS if targets is None else targets
    tx_antenna, rx_antenna = antennas or (TX_ANTENNA, RX_ANTENNA)
    expected = np.zeros((radar.pulses, radar.samples), complex)
    legs = {}
    for target_id, (start, velocity) in targets.items():
        rows = []
        for p in range(radar.pulses):
            position = start + radar.pulse_times_s[p] * velocity
            tx_leg, rx_leg = position - poses.tx_pos[p], position - poses.rx_pos[p]
            tx_range, rx_range = np.linalg.norm(tx_leg), np.linalg.norm(rx_leg)
            gain_t = tx_antenna.voltage(poses.tx_att[p], tx_leg) ** 2
            gain_r = rx_antenna.voltage(poses.rx_att[p], rx_leg) ** 2
            amplitude = received_amplitude_sqrt_w(
                radar.peak_power_w,
                gain_t,
                gain_r,
                RCS_M2 if sigma is None else sigma(target_id, p, tx_leg, rx_leg),
                radar.wavelength_m,
                tx_range,
                rx_range,
                TX_LOSS,
            )
            rate = (
                tx_leg @ (velocity - poses.tx_vel[p]) / tx_range
                + rx_leg @ (velocity - poses.rx_vel[p]) / rx_range
            )
            delay = (tx_range + rx_range) / C
            assert chip_margin(delay, radar) > 0.1
            ramp = 1.0
            if intra_pulse:
                in_pulse_rate = (
                    rate
                    if intra_pulse == "relative"
                    else tx_leg @ velocity / tx_range + rx_leg @ velocity / rx_range
                )
                doppler_hz = radar.carrier_hz / C * in_pulse_rate
                ramp = np.exp(-2j * np.pi * doppler_hz * sample_time_s)
            expected[p] += (
                amplitude
                * chips(delay, radar)
                * np.exp(-2j * np.pi * radar.carrier_hz * delay)
                * ramp
            )
            rows.append((tx_leg, rx_leg, tx_range, rx_range, amplitude, rate))
        legs[target_id] = rows
    return expected, legs


def assert_samples(measured, expected, label):
    """Check every nonzero expected sample to RTOL in magnitude and PHASE_RAD in phase.

    Elsewhere the measured samples are zero to RTOL of the largest expected sample.
    """
    support = expected != 0
    np.testing.assert_allclose(
        np.abs(measured[support]), np.abs(expected[support]), rtol=RTOL, err_msg=label
    )
    phase = np.angle(measured[support] * np.conj(expected[support]))
    assert np.max(np.abs(phase)) <= PHASE_RAD, f"{label}: phase error {np.max(np.abs(phase)):.2e}"
    assert np.max(np.abs(measured[~support])) <= RTOL * np.max(np.abs(expected)), label


def assert_echo(run, radar: Radar, poses: Poses, label: str, **reference) -> None:
    """Every written echo sample against echo_reference (with `reference`'s arguments)."""
    expected, _ = echo_reference(radar, poses, **reference)
    measured = run.tensor("block-0.c64").reshape(radar.pulses, radar.samples)
    assert_samples(measured, expected, label)


POSE_FIELDS = {
    "tx_pos": "tx_TxPos",
    "tx_vel": "tx_TxVel",
    "tx_att": "tx_TxAtt",
    "rx_pos": "windows_RcvPos",
    "rx_vel": "windows_RcvVel",
    "rx_att": "windows_RcvAtt",
}


def assert_poses(run, poses: Poses, tolerances: dict) -> None:
    """The written pulse-block poses against `poses`; a field's tolerance 0 means bitwise."""
    for field, name in POSE_FIELDS.items():
        expected = getattr(poses, field)
        measured = written(run, "pulse", name).reshape(expected.shape)
        if tolerances[field] == 0:
            np.testing.assert_array_equal(measured, expected, field)
        else:
            np.testing.assert_allclose(
                measured, expected, rtol=0, atol=tolerances[field], err_msg=field
            )


def assert_truth(run, radar: Radar, poses: Poses) -> None:
    """Truth rows against echo_reference's legs.

    Leg ranges, bistatic angle, range, Doppler (from the target, TX and RX velocities),
    RX-leg angles and signal power.
    """
    _, legs = echo_reference(radar, poses)
    ids = written(run, "truth", "point_targets_instance_id").reshape(radar.pulses, -1)
    fields = {
        name: written(run, "truth", f"point_targets_{name}").reshape(radar.pulses, -1)
        for name in (
            "tx_range_m",
            "rx_range_m",
            "range_m",
            "bistatic_angle_rad",
            "doppler_hz",
            "azimuth_rad",
            "elevation_rad",
            "signal_power_w",
        )
    }
    betas = []
    for column, target_id in enumerate(ids[0]):
        rows = legs[int(target_id)]
        tx_leg = np.array([r[0] for r in rows])
        rx_leg = np.array([r[1] for r in rows])
        tx_range = np.array([r[2] for r in rows])
        rx_range = np.array([r[3] for r in rows])
        cosine = np.sum(tx_leg * rx_leg, axis=1) / (tx_range * rx_range)
        beta = np.arccos(cosine)
        betas.append(beta[0])
        # f_D = -f_c (dR_t/dt + dR_r/dt) / c, with the TX, RX and target velocities.
        doppler = -radar.carrier_hz / C * np.array([r[5] for r in rows])
        np.testing.assert_allclose(fields["tx_range_m"][:, column], tx_range, rtol=1e-12)
        np.testing.assert_allclose(fields["rx_range_m"][:, column], rx_range, rtol=1e-12)
        np.testing.assert_allclose(
            fields["range_m"][:, column], (tx_range + rx_range) / 2, rtol=1e-12
        )
        np.testing.assert_allclose(
            fields["bistatic_angle_rad"][:, column], beta, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(fields["doppler_hz"][:, column], doppler, rtol=1e-9)
        np.testing.assert_allclose(
            fields["azimuth_rad"][:, column],
            np.arctan2(rx_leg[:, 1], rx_leg[:, 0]),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            fields["elevation_rad"][:, column],
            np.arctan2(rx_leg[:, 2], np.hypot(rx_leg[:, 0], rx_leg[:, 1])),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            fields["signal_power_w"][:, column], np.array([r[4] for r in rows]) ** 2, rtol=RTOL
        )
    assert max(betas) > math.radians(90) > min(betas)


def test_two_leg_echo_samples(two_leg, radar):
    """Every echo sample is the two-leg radar equation.

    Per-leg gains in each attitude, the carrier phase of the range sum, the target and the
    transmitter at the transmit time and the receiver at each window's receive time, so the
    pulse-to-pulse phase follows both legs' range change.
    """
    case, _, poses, run = two_leg
    assert_echo(run, radar, poses, f"two-leg echo, {case}")


def test_two_leg_constant_loss(run_pipeline, radar):
    """constant_loss is a one-way loss on each leg.

    Every two-leg echo sample is the vacuum closed form divided by L in amplitude (L^2 in
    power), phase unchanged, at test_two_leg_echo_samples' tolerances.
    """
    loss = 2.0
    velocity = TX_VELOCITIES["moving-tx"]
    name = "bistatic-constant-loss"
    run = run_pipeline(linear_scene(name, velocity, loss=loss), name)
    poses = linear_poses(radar, velocity)
    expected, _ = echo_reference(radar, poses)
    measured = run.tensor("block-0.c64").reshape(radar.pulses, radar.samples)
    assert_samples(measured, expected / loss, "two-leg echo, constant_loss")


@pytest.mark.parametrize("case", list(TX_VELOCITIES))
def test_two_leg_intra_pulse_doppler(run_pipeline, radar, case):
    """In-pulse Doppler uses each leg's rate relative to its endpoint.

    The two-leg scene with motion: intra_pulse_velocity: every echo sample is the stop-and-hop
    sample times exp(-i 2 pi f_D t), f_D = f_c / c [(v - v_tx) . u_t + (v - v_rx) . u_r], at
    test_two_leg_echo_samples' tolerances. Negative control: the target-only rate is off by
    more than 100 PHASE_RAD on the same samples, so the check tells the two apart.
    """
    velocity = TX_VELOCITIES[case]
    name = f"bistatic-intra-pulse-{case}"
    run = run_pipeline(linear_scene(name, velocity, motion="intra_pulse_velocity"), name)
    poses = linear_poses(radar, velocity)
    assert_echo(run, radar, poses, f"two-leg in-pulse echo, {case}", intra_pulse="relative")
    relative, _ = echo_reference(radar, poses, intra_pulse="relative")
    target_only, _ = echo_reference(radar, poses, intra_pulse="target")
    support = relative != 0
    gap = np.abs(np.angle(relative[support] * np.conj(target_only[support])))
    assert np.max(gap) > 100 * PHASE_RAD, f"{case}: models differ by only {np.max(gap):.2e} rad"


def test_poses_come_from_their_platforms(two_leg):
    """TX poses from the platform, RX poses (position, velocity, attitude) from the receiver."""
    _, _, poses, run = two_leg
    exact = dict.fromkeys(POSE_FIELDS, 0)
    assert_poses(run, poses, {**exact, "tx_pos": 1e-12, "rx_pos": 1e-12})


def test_two_leg_truth(two_leg, radar):
    """Leg ranges, bistatic angle, range, Doppler, RX-leg angles and signal power."""
    _, _, poses, run = two_leg
    assert_truth(run, radar, poses)


# --------------------------------------------------------------------------
# Non-linear motion: a turning transmitter and a sampled, curving receiver
# --------------------------------------------------------------------------

# Transmitter: curf.simulation.platform.track, constant_turn_rate from the origin, heading (and
# body yaw) 40 degrees at the epoch, turning 2.2 degrees over the CPI.
TX_HEADING_RAD = math.radians(40.0)
TX_SPEED_M_S = 12.0
TX_TURN_RATE_RAD_S = 25.0
# Receiver: curf.simulation.platform.sampled, one knot per window receive time plus one on each
# side, on an arc of radius 0.4 m (16 m/s) climbing at 3 m/s, its yaw turning with the
# path from 150 degrees, 3.6 degrees over the CPI.
RX_ARC_RADIUS_M = 0.4
RX_ARC_RATE_RAD_S = -40.0
RX_CLIMB_M_S = 3.0


def turning_transmitter(radar: Radar) -> tuple:
    """The track law's poses at each transmit time, evaluated independently in FP64.

    A circle about its center (not the engine's chord form): position
    p0 + (s / w) [sin h - sin h0, cos h0 - cos h, 0], velocity s [cos h, sin h, 0] and the
    yaw h = h0 + w t as [cos(h / 2), 0, 0, sin(h / 2)].
    """
    t = radar.pulse_times_s
    heading = TX_HEADING_RAD + TX_TURN_RATE_RAD_S * t
    radius = TX_SPEED_M_S / TX_TURN_RATE_RAD_S
    position = np.stack(
        [
            radius * (np.sin(heading) - math.sin(TX_HEADING_RAD)),
            radius * (math.cos(TX_HEADING_RAD) - np.cos(heading)),
            np.zeros_like(t),
        ],
        axis=1,
    )
    velocity = TX_SPEED_M_S * np.stack([np.cos(heading), np.sin(heading), np.zeros_like(t)], 1)
    zeros = np.zeros_like(t)
    attitude = np.stack([np.cos(heading / 2), zeros, zeros, np.sin(heading / 2)], axis=1)
    return position, velocity, attitude


def curving_receiver(times) -> tuple:
    """The receiver's knots at `times`: arc position, its derivative and the turning yaw."""
    angle = RX_ARC_RATE_RAD_S * times
    center = RX_POSITION - np.array([RX_ARC_RADIUS_M, 0.0, 0.0])
    position = center + np.stack(
        [RX_ARC_RADIUS_M * np.cos(angle), RX_ARC_RADIUS_M * np.sin(angle), RX_CLIMB_M_S * times], 1
    )
    speed = RX_ARC_RADIUS_M * RX_ARC_RATE_RAD_S
    velocity = np.stack(
        [-speed * np.sin(angle), speed * np.cos(angle), np.full_like(times, RX_CLIMB_M_S)], 1
    )
    attitude = np.array([yaw(150.0 + math.degrees(a)) for a in angle])
    return position, velocity, attitude


def nonlinear_models(radar: Radar, epoch_gps_ns: int) -> tuple[dict, dict]:
    """The track transmitter and the sampled receiver as model definitions."""
    platform = {
        "type": "curf.simulation.platform.track",
        "params": {
            "reference_epoch_gps_ns": epoch_gps_ns,
            "kind": "constant_turn_rate",
            "position_m": [0.0, 0.0, 0.0],
            "heading_rad": TX_HEADING_RAD,
            "speed_m_s": TX_SPEED_M_S,
            "turn_rate_rad_s": TX_TURN_RATE_RAD_S,
        },
    }
    pri = radar.pulse_times_s[1] - radar.pulse_times_s[0]
    times = np.concatenate(
        [[radar.pulse_times_s[0] - pri], radar.pulse_times_s, [radar.pulse_times_s[-1] + pri]]
    )
    position, velocity, attitude = curving_receiver(times)
    receiver = {
        "type": "curf.simulation.platform.sampled",
        "params": {
            "entity_id": 2,
            "epoch_gps_ns": epoch_gps_ns,
            "times_s": times.tolist(),
            "positions_m": position.tolist(),
            "velocities_m_s": velocity.tolist(),
            "attitudes": attitude.tolist(),
        },
    }
    return platform, receiver


@pytest.fixture(scope="module")
def nonlinear(run_pipeline, radar):
    """The two-leg scene with the turning transmitter and the sampled receiver: (poses, run)."""
    epoch = curf_pipeline.load_yaml(ROOT / PD)["models"]["scene"]["params"]["epoch_gps_ns"]
    platform, receiver = nonlinear_models(radar, epoch)

    def models(doc):
        doc["models"]["platform"] = platform
        doc["models"]["receiver_platform"] = receiver
        doc["stages"]["pd_synthesize"]["params"]["motion"] = "stop_and_hop"

    name = "bistatic-v2-nonlinear"
    path = config(
        name,
        targets=[point(i, p, v) for i, (p, v) in TARGETS.items()],
        receiver={},
        antennas=(TX_ANTENNA, RX_ANTENNA),
        edit=models,
    )
    tx_pos, tx_vel, tx_att = turning_transmitter(radar)
    rx_pos, rx_vel, rx_att = curving_receiver(radar.pulse_times_s)
    knots = receiver["params"]
    # The knots at the window receive times are exactly the reference's receiver rows.
    np.testing.assert_array_equal(np.array(knots["positions_m"])[1:-1], rx_pos)
    poses = Poses(tx_pos, tx_vel, tx_att, rx_pos, rx_vel, rx_att)
    return poses, run_pipeline(path, name)


def test_nonlinear_motion_is_not_trivial(nonlinear):
    """Both platforms turn by far more than every tolerance, and their velocities change."""
    poses, _ = nonlinear

    def yaw_deg(q):
        return math.degrees(2 * math.atan2(q[3], q[0]))

    assert abs(yaw_deg(poses.tx_att[-1]) - yaw_deg(poses.tx_att[0])) > 2.0
    assert abs(yaw_deg(poses.rx_att[-1]) - yaw_deg(poses.rx_att[0])) > 3.0
    assert np.linalg.norm(poses.tx_vel[-1] - poses.tx_vel[0]) > 0.4
    assert np.linalg.norm(poses.rx_vel[-1] - poses.rx_vel[0]) > 0.9
    # Neither path is a straight line: the midpoint leaves the chord by over 10 um (the
    # sagittas are 90 and 190 um), far above the 1e-12 m pose tolerance.
    for path in (poses.tx_pos, poses.rx_pos):
        middle = path[len(path) // 2]
        chord = path[-1] - path[0]
        offset = middle - path[0]
        assert np.linalg.norm(np.cross(offset, chord)) / np.linalg.norm(chord) > 1e-5


def test_nonlinear_poses(nonlinear):
    """RX poses are the sampled knots bitwise; TX poses are the track law to 1e-12."""
    poses, run = nonlinear
    exact = dict.fromkeys(("rx_pos", "rx_vel", "rx_att"), 0)
    assert_poses(run, poses, {**exact, "tx_pos": 1e-12, "tx_vel": 1e-12, "tx_att": 1e-12})


def test_nonlinear_echo_samples(nonlinear, radar):
    """Under non-linear motion, every echo sample from the per-pulse poses."""
    poses, run = nonlinear
    assert_echo(run, radar, poses, "two-leg echo, non-linear motion")


def test_nonlinear_truth(nonlinear, radar):
    """Truth rows under non-linear motion."""
    poses, run = nonlinear
    assert_truth(run, radar, poses)


# --------------------------------------------------------------------------
# The direct path between separate platforms
# --------------------------------------------------------------------------


def direct_reference(radar: Radar, poses: Poses, intra_pulse=False) -> np.ndarray:
    """FP64 direct TX-to-RX pulse [pulse, sample] at delay L / c.

    Its voltage is sqrt(P_t / L) lambda / (4 pi L) H_t H_r, the gains along the baseline in
    each attitude, L between the transmitter at the transmit time and the receiver at the
    receive time. `intra_pulse` adds the in-pulse Doppler of motion: intra_pulse_velocity, the
    phase -2 pi f_D t with f_D = f_c / c (v_rx - v_tx) . u, u the TX-to-RX direction.
    """
    sample_time_s = radar.axis0_s + np.arange(radar.samples) * radar.sample_step_s
    expected = np.zeros((radar.pulses, radar.samples), complex)
    for p in range(radar.pulses):
        baseline = poses.rx_pos[p] - poses.tx_pos[p]
        length = np.linalg.norm(baseline)
        delay = length / C
        assert chip_margin(delay, radar) > 0.1
        voltage = TX_ANTENNA.voltage(poses.tx_att[p], baseline) * RX_ANTENNA.voltage(
            poses.rx_att[p], -baseline
        )
        amplitude = (
            math.sqrt(radar.peak_power_w / TX_LOSS)
            * radar.wavelength_m
            / (4 * math.pi * length)
            * voltage
        )
        assert amplitude > 0
        ramp = 1.0
        if intra_pulse:
            rate = baseline @ (poses.rx_vel[p] - poses.tx_vel[p]) / length
            ramp = np.exp(-2j * np.pi * radar.carrier_hz / C * rate * sample_time_s)
        expected[p] = (
            amplitude * chips(delay, radar) * np.exp(-2j * np.pi * radar.carrier_hz * delay) * ramp
        )
    return expected


def test_direct_path_between_platforms(run_pipeline, two_leg, radar):
    """With direct_path the added signal is direct_reference's stop-and-hop pulse."""
    case, scene, poses, echo_run = two_leg
    name = f"bistatic-v4-{case}"
    run = run_pipeline(scene(name, True), name)
    shape = (radar.pulses, radar.samples)
    measured = run.tensor("block-0.c64").reshape(shape).astype(complex)
    echo = echo_run.tensor("block-0.c64").reshape(shape).astype(complex)
    assert_samples(measured - echo, direct_reference(radar, poses), f"direct path, {case}")


@pytest.mark.parametrize("case", list(TX_VELOCITIES))
def test_direct_path_intra_pulse_doppler(run_pipeline, radar, case):
    """With motion: intra_pulse_velocity the direct path has the baseline's in-pulse Doppler.

    The two-leg scene with direct_path and intra_pulse_velocity, minus the same scene without
    direct_path: every sample is direct_reference's pulse times exp(-i 2 pi f_D t),
    f_D = f_c / c (v_rx - v_tx) . u. Negative control: the stop-and-hop direct pulse is off
    by more than 10 PHASE_RAD on the same samples.
    """
    velocity = TX_VELOCITIES[case]
    name = f"bistatic-direct-intra-pulse-{case}"
    run = run_pipeline(linear_scene(name, velocity, True, "intra_pulse_velocity"), name)
    echo_name = f"bistatic-direct-intra-pulse-echo-{case}"
    echo_run = run_pipeline(
        linear_scene(echo_name, velocity, motion="intra_pulse_velocity"), echo_name
    )
    shape = (radar.pulses, radar.samples)
    measured = run.tensor("block-0.c64").reshape(shape).astype(complex)
    echo = echo_run.tensor("block-0.c64").reshape(shape).astype(complex)
    poses = linear_poses(radar, velocity)
    expected = direct_reference(radar, poses, intra_pulse=True)
    assert_samples(measured - echo, expected, f"direct path in-pulse, {case}")
    stop_and_hop = direct_reference(radar, poses)
    support = expected != 0
    gap = np.abs(np.angle(expected[support] * np.conj(stop_and_hop[support])))
    assert np.max(gap) > 10 * PHASE_RAD, f"{case}: models differ by only {np.max(gap):.2e} rad"


# --------------------------------------------------------------------------
# A receive array on its own platform
# --------------------------------------------------------------------------

ARRAY_RECEIVER = np.array([40.0, -30.0, 0.0])
ARRAY_YAW_DEG = 90.0
ARRAY_SAMPLE = 60
TARGET_BODY_AZIMUTH_DEG = 30.0
STEER_DEG = [-30.0, 0.0, 30.0, 45.0]


@pytest.fixture(scope="module")
def array_runs(run_pipeline):
    """A static target at body azimuth 30 deg of a receiver turned 90 deg, steered per STEER_DEG."""
    radar = Radar(PD_ARRAY)
    scene_azimuth = math.radians(ARRAY_YAW_DEG + TARGET_BODY_AZIMUTH_DEG)
    direction = np.array([math.cos(scene_azimuth), math.sin(scene_azimuth), 0.0])
    # The range sum a quarter sample before sample ARRAY_SAMPLE (pulse origin zero).
    range_sum = (ARRAY_SAMPLE - 0.25) * radar.sample_step_s * C
    target = place_on_range_sum(ARRAY_RECEIVER, direction, np.zeros(3), range_sum)
    runs = {}
    for steer in STEER_DEG:
        path = config(
            f"bistatic-v5-steer{steer:+.0f}",
            base=PD_ARRAY,
            targets=[point(1, target)],
            receiver={"position_m": ARRAY_RECEIVER.tolist(), "attitude": yaw(ARRAY_YAW_DEG)},
            truth=steer == STEER_DEG[0],
            edit=lambda doc, s=steer: doc["stages"]["beamform"]["params"].update(
                {"azimuth_rad": math.radians(s)}
            ),
        )
        runs[steer] = run_pipeline(path, f"bistatic-v5-steer{steer:+.0f}")
    return radar, runs


def test_array_phase_centers_follow_receive_attitude(array_runs):
    """Per-element receive phase centers are the body offsets rotated by RcvAtt."""
    radar, runs = array_runs
    centers = written(runs[STEER_DEG[0]], "pulse", "device_rx_phase_center").reshape(
        len(radar.rx_offsets_m), radar.pulses, 3
    )
    expected = np.array([rotate(yaw(ARRAY_YAW_DEG), offset) for offset in radar.rx_offsets_m])
    for window in range(radar.pulses):
        np.testing.assert_allclose(centers[:, window], expected, rtol=0, atol=1e-9)
    assert np.ptp(expected[:, 0]) > 0.005 and np.ptp(expected[:, 1]) < 1e-9


def test_array_beam_peaks_at_target(array_runs):
    """The beam steered at the target's body azimuth is the strongest, at its range-sum bin."""
    radar, runs = array_runs
    peaks = {}
    for steer, run in runs.items():
        rdm = np.abs(
            run.tensor("block-0-rdmap.c64").reshape(radar.pulses, radar.compressed_samples)
        )
        peaks[steer] = (rdm.max(), np.unravel_index(np.argmax(rdm), rdm.shape))
    # Beamforming forwards the bistatic axes to range-Doppler, CFAR and the writer.
    axes = detection_frame(runs[TARGET_BODY_AZIMUTH_DEG])["frame"]["axes"]
    assert set(axes) == {"range_sum_m", "doppler_hz", "range_rate_sum_m_s"}
    best = max(peaks, key=lambda s: peaks[s][0])
    assert best == TARGET_BODY_AZIMUTH_DEG
    assert tuple(peaks[best][1]) == (radar.doppler_zero_bin, ARRAY_SAMPLE)
    # -30 deg is a null of four half-wavelength elements steered away from +30 deg.
    assert peaks[-30.0][0] < 1e-2 * peaks[best][0]


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------

RECEIVER = {"position_m": [100, 50, 0]}


def stc_effect(doc):
    """Put the receiver hardware STC before the noise."""
    doc["models"]["pd_stc"] = {"type": "curf.receiver_hw.stc", "params": {"range_m": 100}}
    doc["stages"]["pd_receive"]["models"]["effects"] = ["pd_stc", "pd_noise"]


def polarized_tx(doc):
    """Make the TX antenna polarized, with no authored receive reference.

    The bistatic refusal comes before the monostatic one that would ask for it.
    """
    doc["models"]["pd_tx_pattern"] = {
        "type": "curf.simulation.antenna.polarized",
        "params": {
            "family": "gaussian",
            "power_gain": 9,
            "az_beamwidth_rad": 0.6,
            "el_beamwidth_rad": 0.8,
            "polarization": {"kind": "H"},
        },
    }


@pytest.mark.parametrize(
    "name, receiver, geometry, edit, message",
    [
        (
            "p3-no-receiver",
            None,
            "bistatic",
            None,
            "a bistatic timeline needs the schedule's receiver_platform bound",
        ),
        (
            "p3-monostatic",
            RECEIVER,
            None,
            None,
            "schedule binds a receiver_platform, so its timeline needs geometry: bistatic",
        ),
        ("p4-stc", RECEIVER, "bistatic", stc_effect, "bistatic geometry does not support stc yet"),
        (
            "p4-polarized",
            RECEIVER,
            "bistatic",
            polarized_tx,
            "bistatic geometry does not support a polarized tx_antenna or rx_antenna yet",
        ),
    ],
)
def test_pipeline_refusals(rejected_pipeline, name, receiver, geometry, edit, message):
    """Each mismatch fails composition with its message."""
    path = config(f"bistatic-{name}", receiver=receiver, geometry=geometry, truth=False, edit=edit)
    stderr = rejected_pipeline(path, f"bistatic-{name}")
    assert message in stderr


def test_non_point_mechanism_refused(rejected_pipeline):
    """The scatter stage refuses a mechanism other than curf.simulation.scattering.points."""

    def static_points(doc):
        doc["models"]["extra"] = {
            "type": "example.scattering.static_points",
            "params": {"points": [{"position_m": [50.0, 0.0, 0.0], "amplitude": [1.0, 0.0]}]},
        }
        doc["stages"]["pd_scatter"]["models"]["mechanism"] = ["extra"]

    path = config("bistatic-p4-mechanism", receiver=RECEIVER, truth=False, edit=static_points)
    stderr = rejected_pipeline(path, "bistatic-p4-mechanism", extra_plugins=[example_plugin()])
    assert (
        "bistatic geometry supports only point targets (curf.simulation.scattering.points) yet"
        in stderr
    )


@pytest.mark.parametrize(
    "name, base, timeline",
    [("fmcw", FMCW, "timeline"), ("fd", SAR_FD, "timing")],
)
def test_bistatic_timeline_refused_outside_fast_time(rejected_pipeline, name, base, timeline):
    """Dechirped (FMCW) and stepped-FD timelines refuse geometry: bistatic."""
    stderr = rejected_pipeline(
        base, f"bistatic-p4-{name}", [f"models.{timeline}.params.geometry=bistatic"]
    )
    assert f"$.models.{timeline}.params.geometry: value is not in enum" in stderr


# --------------------------------------------------------------------------
# The example's processed output
# --------------------------------------------------------------------------


def test_example_detections_on_the_bistatic_grid(run_pipeline):
    """Each on-grid target's map peak is at the bins of its range sum and Doppler shift.

    Its detection is within one bin of the truth range sum and range-rate sum.
    """
    run = run_pipeline(EXAMPLE, "bistatic-v3-example")
    block = curf_pipeline.detection_block(run.directory / "out0/detections")
    doc = curf_pipeline.load_yaml(ROOT / EXAMPLE)
    radar = doc["radar"]
    axes = block["frame"]["axes"]
    assert axes["range_sum_m"]["start"] == 0
    assert axes["range_sum_m"]["step"] == pytest.approx(C / radar["sample_rate_hz"], rel=1e-15)
    doppler_step = radar["prf_hz"] / radar["pulses"]
    assert axes["range_rate_sum_m_s"]["step"] == pytest.approx(
        -C / radar["carrier_hz"] * doppler_step, rel=1e-15
    )
    for row in example.truth(doc):
        found = example.measure(block, row)
        assert found["detected"], row
        assert (found["peak_range_bin"], found["peak_doppler_bin"]) == (
            found["truth_range_bin"],
            found["truth_doppler_bin"],
        ), row
        assert abs(found["range_error_bins"]) <= 1 and abs(found["rate_error_bins"]) <= 1, found


# --------------------------------------------------------------------------
# Forward-scatter RCS: two legs, the monostatic scene and refusals
# --------------------------------------------------------------------------

FS_AREA_M2 = 0.01
FS_BASELINE = np.array([200.0, 0.0, 0.0])


def j1_series(x: float) -> float:
    """J1(x) from its power series sum (-1)^m (x/2)^(2m+1) / (m! (m+1)!) in decimal arithmetic.

    The precision covers the largest term (about e^x) plus 40 digits.
    """
    context = decimal.Context(prec=40 + int(0.45 * x) + 1)
    half = context.divide(decimal.Decimal(x), 2)
    square = context.multiply(half, half)
    term = half
    total = term
    m = 0
    while True:
        m += 1
        term = context.divide(context.multiply(term, square), -m * (m + 1))
        total = context.add(total, term)
        if m > x and abs(term) < decimal.Decimal(10) ** -40:
            return float(total)


def forward_scatter_mean(sigma_mono, area, wavelength, tx_look, rx_look) -> float:
    """Closed-form mean sigma(beta) = sigma_mono + 4 pi A^2 / lambda^2 [2 J1(x) / x]^2."""
    beta = math.atan2(np.linalg.norm(np.cross(tx_look, rx_look)), np.dot(tx_look, rx_look))
    x = 2 * math.pi / wavelength * math.sqrt(area / math.pi) * (math.pi - beta)
    lobe = 1.0 if x == 0 else (2 * j1_series(x) / x) ** 2
    return sigma_mono + 4 * math.pi * area**2 / wavelength**2 * lobe


def forward_scatter_rcs(doc, forward):
    """Bind curf.simulation.rcs.forward_scatter on the config's Swerling model.

    `forward` maps target IDs to silhouette areas.
    """
    models = doc["models"]
    models["rcs_swerling"] = models["rcs"]
    models["rcs"] = {
        "type": "curf.simulation.rcs.forward_scatter",
        "params": {
            "targets": [{"id": i, "silhouette_area_m2": area} for i, area in forward.items()]
        },
        "models": {"base": "rcs_swerling"},
    }


def on_ellipse(range_sum_m: float, beta_deg: float) -> np.ndarray:
    """The point (y > 0) of range sum R_t + R_r between the origin and FS_BASELINE at angle beta."""
    half = FS_BASELINE / 2
    major = range_sum_m / 2
    minor = math.sqrt(major**2 - (np.linalg.norm(half)) ** 2)

    def angle(phi):
        p = half + np.array([major * math.cos(phi), minor * math.sin(phi), 0.0])
        t, r = -p, FS_BASELINE - p
        return math.degrees(math.atan2(np.linalg.norm(np.cross(t, r)), np.dot(t, r)))

    low, high = 0.0, math.pi / 2
    assert angle(high) >= beta_deg, "beta is beyond this range sum's ellipse"
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if angle(middle) < beta_deg else (low, middle)
    return half + np.array([major * math.cos(low), minor * math.sin(low), 0.0])


# ID: (range sum m, beta deg, Swerling model, forward scatter, velocity m/s). The range
# sums sit 0.29 samples (1, 2, 4, 5) and 0.45 samples (3) from a chip edge.
FS_TARGETS = {
    1: (200.005, 179.0, "swerling_0", True, (0.3, 0.0, 0.0)),
    2: (200.15, 175.0, "swerling_0", True, (-0.2, 0.5, 0.0)),
    3: (205.5, 150.0, "swerling_0", True, (0.4, -0.3, 0.1)),
    4: (200.02, 178.0, "swerling_2", True, (0.0, 0.2, 0.0)),
    5: (200.001, 179.5, "swerling_0", False, (0.1, 0.0, 0.0)),
}


class Isotropic:
    """An isotropic antenna of `power_gain` (pd.yaml's patterns)."""

    def __init__(self, power_gain: float):
        self.amplitude = math.sqrt(power_gain)

    def voltage(self, attitude, direction) -> float:
        """The same voltage gain in every direction."""
        return self.amplitude


@pytest.fixture(scope="module")
def forward_scatter_run(run_pipeline, radar):
    """FS_TARGETS seen by a static transmitter and receiver: (targets, poses, run)."""
    targets = {
        i: (on_ellipse(total, beta), np.array(velocity, float))
        for i, (total, beta, _, _, velocity) in FS_TARGETS.items()
    }
    scene = []
    for i, (start, velocity) in targets.items():
        row = point(i, start, velocity)
        row["fluctuation_model"] = FS_TARGETS[i][2]
        scene.append(row)
    forward = {i: FS_AREA_M2 for i, entry in FS_TARGETS.items() if entry[3]}

    def edit(doc):
        doc["stages"]["pd_synthesize"]["params"]["motion"] = "stop_and_hop"
        forward_scatter_rcs(doc, forward)

    name = "bistatic-fs-v2"
    path = config(name, targets=scene, receiver={"position_m": FS_BASELINE.tolist()}, edit=edit)
    pulses = radar.pulses
    poses = Poses(
        np.zeros((pulses, 3)),
        np.zeros((pulses, 3)),
        np.tile([1.0, 0.0, 0.0, 0.0], (pulses, 1)),
        np.tile(FS_BASELINE, (pulses, 1)),
        np.zeros((pulses, 3)),
        np.tile([1.0, 0.0, 0.0, 0.0], (pulses, 1)),
    )
    return targets, poses, run_pipeline(path, name)


def truth_by_target(run, radar, field) -> dict:
    """A truth field [pulse] per target ID."""
    ids = written(run, "truth", "point_targets_instance_id").reshape(radar.pulses, -1)
    values = written(run, "truth", f"point_targets_{field}").reshape(radar.pulses, -1)
    return {int(target): values[:, column] for column, target in enumerate(ids[0])}


def test_forward_scatter_truth_rcs(forward_scatter_run, radar):
    """Truth rcs_sqm is the closed form at each pulse's two-leg geometry.

    rtol 1e-9 for the Swerling-0 targets with forward_scatter; exactly rcs_sqm for the
    plain one. The bistatic angles are those intended (0.05 deg).
    """
    targets, poses, run = forward_scatter_run
    rcs = truth_by_target(run, radar, "rcs_sqm")
    beta = truth_by_target(run, radar, "bistatic_angle_rad")
    for i, (_, beta_deg, model, forward, _) in FS_TARGETS.items():
        assert abs(math.degrees(beta[i][0]) - beta_deg) < 0.05, i
        if not forward:
            assert np.all(rcs[i] == RCS_M2), i
            continue
        start, velocity = targets[i]
        mean = np.array(
            [
                forward_scatter_mean(
                    RCS_M2,
                    FS_AREA_M2,
                    radar.wavelength_m,
                    poses.tx_pos[p] - (start + radar.pulse_times_s[p] * velocity),
                    poses.rx_pos[p] - (start + radar.pulse_times_s[p] * velocity),
                )
                for p in range(radar.pulses)
            ]
        )
        if model == "swerling_0":
            np.testing.assert_allclose(rcs[i], mean, rtol=1e-9, err_msg=str(i))
        else:
            # Fluctuating: a unit-mean draw times the mean, different every pulse.
            assert np.ptp(rcs[i] / mean) > 0.1, i
    # The lobe: forward-scatter enhancement over sigma_mono falls with the angle off forward.
    gains = [rcs[i][0] / RCS_M2 for i in (1, 2, 3)]
    assert gains[0] > 10 > gains[1] > gains[2] > 1, gains


def test_forward_scatter_echo_samples(forward_scatter_run, radar):
    """Every echo sample is the two-leg reference evaluated with the truth sigma.

    signal_power_w is the reference power with that sigma (rtol 1e-5).
    """
    targets, poses, run = forward_scatter_run
    rcs = truth_by_target(run, radar, "rcs_sqm")
    reference = {
        "targets": targets,
        "antennas": (Isotropic(radar.tx_gain), Isotropic(radar.rx_gain)),
        "sigma": lambda i, p, tx_leg, rx_leg: rcs[i][p],
    }
    assert_echo(run, radar, poses, "forward-scatter echo", **reference)
    _, legs = echo_reference(radar, poses, **reference)
    power = truth_by_target(run, radar, "signal_power_w")
    for i, rows in legs.items():
        np.testing.assert_allclose(
            power[i], np.array([row[4] for row in rows]) ** 2, rtol=RTOL, err_msg=str(i)
        )


def test_forward_scatter_monostatic(run_pipeline, coincident, radar):
    """Monostatic truth rcs_sqm is the closed form at beta = 0 (rtol 1e-9).

    pd.yaml's Swerling-0 target 100 has forward_scatter, as does ID 999, which no target
    has (never queried); the fluctuating targets' truth equals the monostatic run's bitwise.
    """
    area = 0.5

    def edit(doc):
        forward_scatter_rcs(doc, {100: area, 999: 1.0})

    name = "bistatic-fs-v3-mono"
    run = run_pipeline(config(name, geometry=None, edit=edit), name)
    monostatic, _ = coincident
    rcs = truth_by_target(run, radar, "rcs_sqm")
    plain = truth_by_target(monostatic, radar, "rcs_sqm")
    beta = truth_by_target(run, radar, "bistatic_angle_rad")
    scene = curf_pipeline.load_yaml(ROOT / PD)["models"]["scene"]["params"]["targets"]
    for target in scene:
        i = int(target["id"])
        if i != 100:
            np.testing.assert_array_equal(rcs[i], plain[i], str(i))
            continue
        assert target["fluctuation_model"] == "swerling_0" and np.all(beta[i] == 0)
        look = np.array([1.0, 0.0, 0.0])
        mean = forward_scatter_mean(target["rcs_sqm"], area, radar.wavelength_m, look, look)
        # The wrapper applied: the plain run's truth is the nominal RCS exactly.
        assert np.all(plain[i] == target["rcs_sqm"]) and np.all(rcs[i] != plain[i])
        np.testing.assert_allclose(rcs[i], mean, rtol=1e-9)


@pytest.mark.parametrize(
    "name, forward, message",
    [
        (
            "duplicate",
            {
                "targets": [
                    {"id": 3, "silhouette_area_m2": 1.0},
                    {"id": 3, "silhouette_area_m2": 2.0},
                ]
            },
            "forward_scatter target ids must be unique",
        ),
        (
            "area",
            {"targets": [{"id": 1, "silhouette_area_m2": 0.0}]},
            "silhouette_area_m2: value must be greater than the minimum",
        ),
        ("empty", {"targets": []}, "list length outside bounds"),
    ],
)
def test_forward_scatter_refusals(rejected_pipeline, name, forward, message):
    """The composer reports the model's refusal of a malformed targets list."""

    def edit(doc):
        forward_scatter_rcs(doc, {1: 1.0})
        doc["models"]["rcs"]["params"] = forward

    path = config(f"bistatic-fs-{name}", geometry=None, truth=False, edit=edit)
    assert message in rejected_pipeline(path, f"bistatic-fs-{name}")


def test_forward_scatter_needs_base(rejected_pipeline):
    """A forward-scatter model without its base binding is refused by the composer."""

    def edit(doc):
        forward_scatter_rcs(doc, {1: 1.0})
        del doc["models"]["rcs"]["models"]

    path = config("bistatic-fs-base", geometry=None, truth=False, edit=edit)
    stderr = rejected_pipeline(path, "bistatic-fs-base")
    assert "$.models.rcs.models.base: required model slot is missing" in stderr, stderr[-500:]


FS_EXAMPLE = ROOT / "examples/simulation/scenarios/pulse-doppler/bistatic/forward-scatter.yaml"


def expanded_pipeline(scenario: dict, name: str, pulses_per_block=None) -> Path:
    """The path of `scenario` expanded by curf-run, with a block writer added.

    The writer takes the pulse block, carriers, signal and truth; `pulses_per_block` sets the
    memory plan's block size.
    """
    directory = curf_pipeline.fresh_directory(FS_EXAMPLE, "physics", f"{name}-config")
    source = directory / "scenario.yaml"
    source.write_text(yaml.safe_dump(scenario, sort_keys=False))
    runner, plugins = _runner_and_plugins()
    expanded = directory / "expanded.yaml"
    command = [str(runner), str(source)]
    command += ["--expand", str(expanded)]
    for plugin in plugins:
        command += ["--plugin", str(plugin)]
    result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr[-2000:]
    doc = yaml.safe_load(expanded.read_text())
    doc["stages"]["write"] = {
        "type": "curf.simulation.io.block_writer",
        "params": {"output_dir": "/REPLACE_WITH_FRESH_OUTPUT_PATH/raw", "overwrite": False},
        "models": {"waveform": "waveform", "timeline": "timeline"},
    }
    doc["flows"] += [
        ["schedule.pulse", "write.pulse"],
        ["scatter.carrier", "write.carrier"],
        ["receive.signal", "write.signal"],
        ["scatter.truth", "write.truth"],
    ]
    doc["execution"]["truth_enabled"] = True
    if pulses_per_block is not None:
        plan = doc["execution"].get("memory_plan") or {}
        doc["execution"]["memory_plan"] = {**plan, "pulses_per_block": pulses_per_block}
    path = directory / "pipeline.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def test_forward_scatter_receive_history(run_pipeline):
    """Truth rcs_sqm uses the source row's TxPos and its window's RcvPos (rtol 1e-9).

    Moving, turned platforms, a TX offset, two receive elements and history_pulses 1 at
    75 kHz PRF (the 5 km range sums are 1.25 PRIs, so each echo is heard in the window
    after its pulse); static targets, so each target position is exact.
    """
    scenario = curf_pipeline.load_yaml(FS_EXAMPLE)
    for target in scenario["scene"]["targets"]:
        target.pop("velocity_m_s", None)
    scenario["platforms"]["tx_site"].update(
        {"velocity_m_s": [5.0, -3.0, 0.0], "attitude": yaw(30.0)}
    )
    scenario["platforms"]["rx_site"].update(
        {"velocity_m_s": [-40.0, 25.0, 0.0], "attitude": yaw(150.0)}
    )
    radar = scenario["radar"]
    radar.update({"prf_hz": 75000, "pulses": 16, "samples": 260, "history_pulses": 1})
    radar["array"] = {
        "tx_offsets_body_m": [[0.4, 0.2, 0.0]],
        "rx_offsets_body_m": [[0.0, 0.0, 0.0], [0.0, 0.015, 0.0]],
    }
    path = expanded_pipeline(scenario, "bistatic-fs-history")
    run = run_pipeline(path, "bistatic-fs-history")

    wavelength = C / float(radar["carrier_hz"])
    targets = {int(t["id"]): t for t in scenario["scene"]["targets"]}
    blocks = sorted(
        {Path(f).name.split("-")[1] for f in run.files("block-*-truth-point_targets_rcs_sqm.*")}
    )
    rows = 0
    for block in blocks:

        def field(record, name, b=block):
            (file,) = run.files(f"block-{b}-{record}-{name}.*")
            return curf_pipeline.tensor(file)

        ids = field("pulse", "tx_transmission_id")
        tx_pos = field("pulse", "tx_TxPos").reshape(-1, 3)
        rx_pos = field("pulse", "windows_RcvPos").reshape(-1, 3)
        nominal = field("pulse", "windows_NominalTx")
        windows = len(nominal)
        assert len(ids) > windows, "the block carries history transmissions"
        instance = field("truth", "point_targets_instance_id").reshape(windows, -1)
        rcs = field("truth", "point_targets_rcs_sqm").reshape(windows, -1)
        for w in range(windows):
            (source_row,) = np.flatnonzero(ids == nominal[w])
            for column, target_id in enumerate(instance[w]):
                target = targets[int(target_id)]
                position = np.asarray(target["position_m"], float)
                mean = forward_scatter_mean(
                    float(target["rcs_sqm"]),
                    float(target["forward_scatter"]["silhouette_area_m2"]),
                    wavelength,
                    tx_pos[source_row] - position,
                    rx_pos[w] - position,
                )
                np.testing.assert_allclose(rcs[w, column], mean, rtol=1e-9)
                rows += 1
    assert rows >= 16 * 3
    # The receiver moves between windows, so the pairing matters: RcvPos differs per window.
    assert np.ptp(rx_pos[:, 0]) > 0


# A direct path heard one window after its pulse (5 km baseline at 75 kHz PRF), the receiver
# crossing the line of sight at 1% of c so that one PRI of its motion turns the baseline by
# about 8 mrad in a 50 mrad beam. It crosses boresight at pulse 2, so windows 3 and 4 see
# the transmitter about 8 and 16 mrad off it (an RX voltage ratio near 0.9).
CROSSING_PULSES = 8
CROSSING_PRF_HZ = 75000.0
CROSSING_SPEED_M_S = 3.0e6
CROSSING_BEAM_RAD = 0.05
CROSSING_GAIN = 1000.0


def crossing_scenario(direct: bool, motion: str) -> dict:
    """FS_EXAMPLE's 5 km baseline with the receiver crossing it, with or without direct_path.

    One static target, synthesis `motion`, look-back of one pulse and Gaussian antennas
    facing each other.
    """
    scenario = curf_pipeline.load_yaml(FS_EXAMPLE)
    scenario["scene"]["targets"] = [
        {"id": 1, "position_m": [2500.0, 800.0, 10.0], "rcs_sqm": 1, "fluctuation": "swerling_0"}
    ]
    receiver = scenario["platforms"]["rx_site"]
    receiver["position_m"][1] = -CROSSING_SPEED_M_S * 2 / CROSSING_PRF_HZ
    receiver.update({"velocity_m_s": [0.0, CROSSING_SPEED_M_S, 0.0], "attitude": yaw(180.0)})
    radar = scenario["radar"]
    radar.pop("receiver", None)
    radar.update(
        {
            "prf_hz": CROSSING_PRF_HZ,
            "pulses": CROSSING_PULSES,
            "samples": 260,
            "history_pulses": 1,
            "antenna": {
                "type": "analytic",
                "family": "gaussian",
                "az_beamwidth_rad": CROSSING_BEAM_RAD,
                "el_beamwidth_rad": CROSSING_BEAM_RAD,
                "power_gain": CROSSING_GAIN,
            },
            "synthesis": {"motion": motion, "direct_path": direct},
        }
    )
    return scenario


def crossing_signal(run_pipeline, direct: bool, motion: str, pulses_per_block: int):
    """The crossing scene's signal [window, sample] over all blocks, and its run."""
    kind = "direct" if direct else "echo"
    name = f"bistatic-direct-crossing-{motion}-{kind}-{pulses_per_block}"
    scenario = crossing_scenario(direct, motion)
    run = run_pipeline(expanded_pipeline(scenario, name, pulses_per_block), name)
    files = [f for f in run.files("block-*.c64") if f.name.split(".")[0][6:].isdigit()]
    files.sort(key=lambda f: int(f.name.split(".")[0][6:]))
    assert len(files) == CROSSING_PULSES // pulses_per_block
    signal = np.concatenate([curf_pipeline.tensor(f).astype(complex) for f in files])
    return signal.reshape(CROSSING_PULSES, -1), run


@pytest.mark.parametrize("motion", ["intra_pulse_velocity", "stop_and_hop"])
def test_direct_path_gain_across_block_boundary(run_pipeline, motion):
    """A look-back pulse's direct path across a block boundary, in each motion.

    The crossing scene as one block of 8 windows and as two of 4, each minus the same scene
    without direct_path. Window 4 hears pulse 3's direct path (and only it): in two blocks,
    pulse 3's row in the second block pairs with window 4 for its antenna gains, in one block
    with window 3. Each window's range is the same in both.

    intra_pulse_velocity: the gains' receive end is the paired receiver moved back to pulse
    3's transmit instant, where the range puts it, so both runs agree to
    test_two_leg_echo_samples' tolerances.

    stop_and_hop pins the existing pairing: every window agrees except window 4, which in two
    blocks is window 4's one-block samples times the ratio of the TX x RX voltages at the
    unmoved receivers of windows 4 and 3 (the gains follow the paired window; the attitude is
    constant). That ratio differs from 1 by more than 100 RTOL, the negative control for the
    intra_pulse_velocity case.
    """
    whole, run = crossing_signal(run_pipeline, True, motion, 8)
    whole_echo, _ = crossing_signal(run_pipeline, False, motion, 8)
    split, _ = crossing_signal(run_pipeline, True, motion, 4)
    split_echo, _ = crossing_signal(run_pipeline, False, motion, 4)
    one_block, two_blocks = whole - whole_echo, split - split_echo
    assert np.max(np.abs(one_block[4])) > 0, "window 4 hears the direct path"

    tx_pos = run.tensor("block-0-pulse-tx_TxPos.*").reshape(-1, 3)
    tx_att = run.tensor("block-0-pulse-tx_TxAtt.*").reshape(-1, 4)
    ids = run.tensor("block-0-pulse-tx_transmission_id.*")
    rx_pos = run.tensor("block-0-pulse-windows_RcvPos.*").reshape(-1, 3)
    rx_att = run.tensor("block-0-pulse-windows_RcvAtt.*").reshape(-1, 4)
    nominal = run.tensor("block-0-pulse-windows_NominalTx.*")
    (row,) = np.flatnonzero(ids == nominal[3])
    antenna = Gaussian(CROSSING_GAIN, CROSSING_BEAM_RAD)

    def voltage(window):
        baseline = rx_pos[window] - tx_pos[row]
        return antenna.voltage(tx_att[row], baseline) * antenna.voltage(rx_att[window], -baseline)

    ratio = voltage(4) / voltage(3)
    assert abs(ratio - 1) > 100 * RTOL, ratio

    expected = one_block.copy()
    if motion == "stop_and_hop":
        expected[4] *= ratio
    support = np.abs(expected) > RTOL * np.max(np.abs(expected))
    np.testing.assert_allclose(
        np.abs(two_blocks[support]), np.abs(expected[support]), rtol=RTOL, err_msg=motion
    )
    phase = np.angle(two_blocks[support] * np.conj(expected[support]))
    assert np.max(np.abs(phase)) <= PHASE_RAD, f"{motion}: phase error {np.max(np.abs(phase)):.2e}"
