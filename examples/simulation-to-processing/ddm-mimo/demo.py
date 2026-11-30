# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulate, capture and independently verify a moving FMCW DDM point target."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

C = 299792458.0
FC = 77e9
SLOPE = 3e12
RATE = 4e6
PRI = 50e-6
DELAY = 1e-6
D = N = 64
BEAT = 8
WAVELENGTH = C / FC


def run(sdk, executable, output, family, triangle=False, physical_bin=None, guard=3):
    """Replay one authored code family and compare it against analytic bistatic echoes."""
    output.mkdir(parents=True, exist_ok=False)
    chirps = np.arange(D)
    nonlinear = family == "nonlinear"
    if physical_bin is None:
        physical_bin = -3 if nonlinear else 3
    target_range = C * BEAT * RATE / (2 * SLOPE * N)
    velocity = -C * physical_bin / (2 * FC * PRI * D)
    direction = np.array([0.8, 0.6, 0.0])
    tx = np.array([[0, 0, 0], [0, WAVELENGTH, 0]])
    rx = np.array([[0, 0, 0], [0, WAVELENGTH / 2, 0]])
    offsets, initial = [0.0, 0.5], [0.38, -0.94]
    if nonlinear:
        phases = -np.pi * np.array([1.0, 3.0])[:, None] * chirps**2 / D
        authored = {"phase_codes_rad": phases.ravel().tolist()}
    else:
        phases = np.array(initial)[:, None] + 2 * np.pi * np.array(offsets)[:, None] * chirps
        authored = {"doppler_offsets": offsets, "initial_phase_rad": initial}
    radar = {
        "pulses": D,
        "prf_hz": 1 / PRI,
        "carrier_hz": FC,
        "samples": N,
        "sample_rate_hz": RATE,
        "sample_delay_s": DELAY,
        "peak_power_w": 1.0,
        "array": {"tx_offsets_body_m": tx.tolist(), "rx_offsets_body_m": rx.tolist()},
        "ramp": {"duration_s": 20e-6, "slope_hz_per_s": SLOPE, "ddm": {"num_tx": 2, **authored}},
    }
    if triangle:
        # prf_hz is the ramp rate: one up/down pair every 2 / prf_hz = PRI.
        radar["pulses"] = 2 * D
        radar["prf_hz"] = 2 / PRI
        radar["ramp"].update(sweep="triangle", author_sample_rate_hz=2e8)
    config = {
        "curf": {"scenario": 1},
        "mode": "fmcw",
        "epoch_gps_ns": 1400000000000000000,
        "radar": radar,
        "platform": {"position_m": [0, 0, 0]},
        "scene": {
            "targets": [
                {
                    "id": 1,
                    "position_m": (target_range * direction).tolist(),
                    "velocity_m_s": (velocity * direction).tolist(),
                    "rcs_sqm": 2,
                }
            ],
        },
        "execution": {"pulses_per_block": 15 if triangle else 16},
        "output": {"dir": str(output / "capture")},
    }
    scenario = output / "scenario.yaml"
    scenario.write_text(json.dumps(config, indent=2))
    command = [str(sdk / "bin/curf-run"), str(scenario)]
    for plugin in ("simulation", "dsp_fmcw_fft", "signal_io"):
        command += ["--plugin", str(sdk / f"lib/curf/plugins/libcurf_{plugin}_plugin.so")]
    subprocess.run(command, check=True)

    raw = output / "capture/raw"
    frames = [json.loads(line) for line in (raw / "frames.jsonl").read_text().splitlines()]
    frames.sort(key=lambda frame: frame["block_header"]["window_begin"])
    metadata = json.loads((raw / frames[0]["ddm_metadata"]).read_text())
    cadence = 2 if triangle else 1
    assert metadata["native_code_phase_sign"] == -1 and metadata["ramps_per_code"] == cadence
    assert metadata["mode"] == family and metadata["ramps"] == D * cadence
    assert len({frame["ddm_metadata"] for frame in frames}) == 1
    iq = np.concatenate(
        [np.fromfile(raw / frame["file"], dtype="<c8").reshape(frame["shape"]) for frame in frames],
        axis=1,
    )
    expected_window = metadata["first_ramp_id"]
    for frame in frames:
        assert frame["block_header"]["window_begin"] == expected_window
        expected_window += frame["shape"][1]
    assert iq.shape[1] == D * cadence
    iq = iq[:, ::cadence, :]
    if nonlinear:
        table = metadata["phase_codes_rad"]
        code_phase = np.fromfile(raw / table["file"], dtype=table["dtype"]).reshape(table["shape"])
        np.testing.assert_array_equal(code_phase, phases)
    else:
        assert metadata["doppler_offsets"] == offsets and metadata["initial_phase_rad"] == initial
        code_phase = metadata["initial_phase_rad"]
    codes = np.exp(1j * np.asarray(code_phase))
    inputs = output / "replay.txt"
    slow_time_interval = (2 if triangle else 1) / radar["prf_hz"]
    fields = [
        family,
        metadata["num_tx"],
        len(metadata["rx_offsets_body_m"]),
        D,
        radar["samples"],
        guard,
        radar["carrier_hz"],
        radar["ramp"]["slope_hz_per_s"],
        radar["sample_rate_hz"],
        slow_time_interval,
        *np.ravel(metadata["tx_offsets_body_m"]),
        *np.ravel(metadata["rx_offsets_body_m"]),
        *metadata.get("doppler_offsets", []),
    ]
    inputs.write_text(" ".join(map(str, fields)))
    iq_path, code_path = output / "collection.c64", output / "codes.c64"
    iq.astype("<c8").tofile(iq_path)
    codes.astype("<c8").tofile(code_path)
    text = subprocess.check_output([str(executable), inputs, iq_path, code_path], text=True)
    doppler, beat, measured_range, measured_v = map(float, text.splitlines()[0].split())
    values = np.array([complex(*map(float, line.split())) for line in text.splitlines()[1:]])

    # Closed-form bistatic legs and IF phase, computed from the authored target and array.
    position = (target_range + chirps * PRI * velocity)[:, None] * direction
    rt = np.linalg.norm(position[None] - tx[:, None], axis=-1)
    rr = np.linalg.norm(position[None] - rx[:, None], axis=-1)
    delay = (rt[:, None] + rr[None]) / C
    sample_time = DELAY + np.arange(N) / RATE
    carrier_at_adc_mid = FC + SLOPE * (DELAY + (N - 1) / (2 * RATE))
    voltage = np.sqrt(2 / (4 * np.pi) ** 3) * C / carrier_at_adc_mid / (rt[:, None] * rr[None])
    phase = 2 * np.pi * delay[..., None] * (FC + SLOPE * (sample_time - delay[..., None] / 2))
    canonical = np.sum(voltage[..., None] * np.exp(1j * (phases[:, None, :, None] - phase)), axis=0)
    iq_error = np.max(np.abs(iq.conj() - canonical)) / np.max(np.abs(canonical))
    assert iq_error < 2e-5, iq_error
    spectrum = np.fft.fftshift(np.fft.fft(np.fft.fft(canonical, axis=2), axis=1), axes=1)
    if nonlinear:
        weights = np.conj(codes[:, (-np.arange(D)) % D])
        separated = np.fft.ifft(
            np.fft.fft(spectrum, axis=1)[None] * weights[:, None, :, None], axis=2
        )
    else:
        width = D // 2 - guard
        indices = np.arange(width) - width // 2
        separated = np.stack(
            [
                spectrum[:, (indices + int(offset * D) + D // 2) % D, :] * codes[m].conj()
                for m, offset in enumerate(offsets)
            ]
        )
    expected_bin = separated.shape[2] // 2 + physical_bin
    expected_beat = N - BEAT
    assert (int(doppler), int(beat)) == (expected_bin, expected_beat)
    expected = separated[:, :, expected_bin, expected_beat].ravel()
    np.testing.assert_allclose(values, expected, rtol=3e-5, atol=1e-10)
    np.testing.assert_allclose([measured_range, measured_v], [target_range, velocity], rtol=2e-8)
    label = "nonlinear triangle up" if triangle else family
    print(f"{label}: expected/measured range {target_range:.5f}/{measured_range:.5f} m")
    print(f"{label}: expected/measured velocity {velocity:.5f}/{measured_v:.5f} m/s")
    print(f"{label}: expected virtual channels {expected / expected[0]}")
    print(f"{label}: measured virtual channels {values / values[0]}")
    print(f"{label}: maximum relative IQ error {iq_error:.3g}")


def run_suite(sdk, replay, output, triangle):
    """Run both code families and optionally the selected direction of a triangle capture."""
    for mode in ("linear", "nonlinear"):
        run(sdk, replay, output / mode, mode)
    for bin_index, guards in ((-2, 3), (-6, 3), (-6, 0)):
        run(
            sdk,
            replay,
            output / f"receding-{abs(bin_index)}-guard-{guards}",
            "linear",
            physical_bin=bin_index,
            guard=guards,
        )
    if triangle:
        run(sdk, replay, output / "triangle", "nonlinear", triangle=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="keep scenarios and captures at this path")
    parser.add_argument(
        "--triangle", action="store_true", help="also replay the up ramps of a triangle"
    )
    args = parser.parse_args()
    if args.output:
        run_suite(args.sdk.resolve(), args.replay.resolve(), args.output.resolve(), args.triangle)
    else:
        with tempfile.TemporaryDirectory(prefix="curf-ddm-") as temporary:
            run_suite(args.sdk.resolve(), args.replay.resolve(), Path(temporary), args.triangle)
