# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One CPI spanning several blocks, through curf-run on generated PD scenarios.

Modes:

- ``equivalence``: with receiver noise on, CPIs of 64, 256 and 512 pulses run as one block
  and as several (64: 32; 256: 32 and 64; 512: 64 and 96) give byte-identical maps and CFAR
  outputs. So do a four-element array CPI of 256 pulses through the beamformer (blocks of
  48 and 64) and a 256-pulse CPI with a two-pulse look-back halo (blocks of 64 and 96).
  Blocks of 96 and 48 leave a shorter last block.
- ``reference``: CPIs of 1024 and 4096 pulses in blocks of 64 and 512, 1000 in blocks of
  64 and 1200 in blocks of 512 match an FP64 NumPy reference built from the written raw IQ
  (relative L2 <= 1e-5), and each point target peaks at its expected range bin and within
  one Doppler bin of its expected Doppler.
- ``errors``: range-Doppler refuses, as invalid_argument, a block that repeats, skips or
  reverses windows, a block past the CPI's end and a run that stops before the CPI ends;
  a CPI that does not fit the device budget fails at planning, naming its length and bytes.

Runs write beneath the pulse-Doppler point-target example's data/output and are deleted on success.

Usage: check_cpi.py SDK_PREFIX REPOSITORY_ROOT MODE
"""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

C = 299792458.0
CARRIER_HZ = 77.0e9
PRF_HZ = 20000.0
SAMPLES = 128
SAMPLE_RATE_HZ = 1.0e8
BARKER13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=complex)
COMPRESSION_SCALE = 0.8739
EXAMPLE_OUTPUT = "examples/simulation/scenarios/pulse-doppler/point-target/data/output"
DETECTION_ROLES = ("rdmap", "power", "noise_estimate", "rdmap_detects")

# Swerling-0 point targets on +x. Each round-trip delay stays inside one sample interval
# (d in (n0 - 1, n0)) over a 4096-pulse CPI, so the compressed peak sits at sample n0.
TARGETS = [
    {"id": 1, "x_m": 29.475, "v_m_s": -2.0},  # approaching: delay 19.65 -> 19.38 samples
    {"id": 2, "x_m": 58.65, "v_m_s": 1.5},  # receding: 39.10 -> 39.31 samples
    {"id": 3, "x_m": 89.625, "v_m_s": 0.0},  # stationary: 59.75 samples
]


def check(condition, message):
    """Raise AssertionError with `message` unless `condition` holds."""
    if not condition:
        raise AssertionError(message)


# pd-array-scenario.yaml's four-element receive array (half-wavelength spacing).
ARRAY_OFFSETS_M = [[0, 0.0019467042727272727 * k, 0] for k in range(4)]


def scenario(pulses, block, out_dir, noise=False, budget=None, array=False, history=0):
    """A PD scenario with `pulses` pulses per CPI, cut into blocks of `block`.

    `history` > 0 makes each window hear that many earlier pulses: every block then has
    a look-back halo (more transmit rows than windows), which the memory plan reserves.
    """
    radar = {
        "carrier_hz": CARRIER_HZ,
        "pulses": pulses,
        "prf_hz": PRF_HZ,
        "samples": SAMPLES,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "waveform": {"family": "barker13", "chip_duration": 1.0e-8, "support_origin": 0},
        "antenna": {"power_gain": 1000},
        "synthesis": {"motion": "intra_pulse_velocity"},
    }
    if noise:
        radar["receiver"] = {
            "noise": {"temperature_k": 290, "noise_factor": 2, "bandwidth_hz": SAMPLE_RATE_HZ}
        }
    if array:
        radar["array"] = {"rx_offsets_body_m": ARRAY_OFFSETS_M}
    execution = {"pulses_per_block": block}
    if history:
        radar["history_pulses"] = history
        # Each target is a carrier per window and heard row: 3 x 256 x 258 for one block.
        execution["work_limits"] = {"max_carriers": 1000000}
    if budget:
        execution["device_budget_bytes"] = budget
    document = {
        "curf": {"scenario": 1},
        "mode": "pd",
        "domain": "td",
        "epoch_gps_ns": 1400000000000000000,
        "scene": {
            "target_capacity": len(TARGETS),
            "targets": [
                {
                    "id": t["id"],
                    "position_m": [t["x_m"], 0, 0],
                    "velocity_m_s": [t["v_m_s"], 0, 0],
                    "rcs_sqm": 10,
                    "fluctuation": "swerling_0",
                }
                for t in TARGETS
            ],
        },
        "platform": {"position_m": [0, 0, 0]},
        "radar": radar,
        "output": {"dir": str(out_dir)},
        "execution": execution,
    }
    if array:
        document["processing"] = {"beam": {"azimuth_rad": 0.3}}
    return document


class Runner:
    """Runs curf-run with every installed plug-in."""

    def __init__(self, sdk, work):
        self.sdk, self.work = sdk, work
        self.plugins = sorted((sdk / "lib" / "curf" / "plugins").glob("*.so"))

    def run(self, config, name, extra=()):
        """Run one scenario or pipeline file; return (exit code, stderr)."""
        command = [str(self.sdk / "bin" / "curf-run"), str(config), *extra]
        for plugin in self.plugins:
            command += ["--plugin", str(plugin)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        (self.work / f"{name}.stderr.log").write_text(result.stderr)
        (self.work / f"{name}.stdout.log").write_text(result.stdout)
        return result.returncode, result.stderr

    def scenario_run(self, pulses, block, name, noise=False, array=False, history=0):
        """Run a generated scenario; return its output directory."""
        out = self.work / name
        config = self.work / f"{name}.yaml"
        document = scenario(pulses, block, out, noise, array=array, history=history)
        config.write_text(json.dumps(document))
        code, stderr = self.run(config, name)
        check(code == 0, f"{name}: curf-run exit {code}\n{stderr[-2000:]}")
        return out


def frames(directory):
    """Every frames.jsonl row of a writer directory."""
    return [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]


def map_record(out, pulses, block):
    """The detection writer's one map: written on the CPI's last block only."""
    rows = frames(out / "detections")
    last = (pulses + block - 1) // block - 1
    check(
        [r["block_header"]["block_index"] for r in rows] == [last],
        f"{out}: detection frames for blocks {[r['block_header']['block_index'] for r in rows]}, "
        f"expected only the last block {last}",
    )
    return rows[0]


def raw_iq(out):
    """The signal writer's IQ for the whole CPI, [channel, pulse, sample] in block order."""
    rows = sorted(frames(out / "raw"), key=lambda r: r["block_header"]["window_begin"])
    blocks = [np.fromfile(out / "raw" / r["file"], np.complex64).reshape(r["shape"]) for r in rows]
    return np.concatenate(blocks, axis=1).astype(np.complex128)


def equivalence(runner):
    """Multi-block maps and CFAR outputs are byte-identical to one-block runs."""
    # (pulses, block sizes, array, history pulses). Blocks of 96 and 48 leave a shorter
    # last block; history 2 gives every block a two-pulse look-back halo.
    cases = (
        (64, (32,), False, 0),
        (256, (32, 64), False, 0),
        (512, (64, 96), False, 0),
        (256, (48, 64), True, 0),
        (256, (64, 96), False, 2),
    )
    for pulses, blocks, array, history in cases:
        kind = ("array-" if array else "") + (f"history{history}-" if history else "")
        options = {"noise": True, "array": array, "history": history}
        whole = runner.scenario_run(pulses, pulses, f"eq-{kind}{pulses}", **options)
        whole_map = map_record(whole, pulses, pulses)
        whole_raw = raw_iq(whole)
        for block in blocks:
            name = f"eq-{kind}{pulses}-{block}"
            split = runner.scenario_run(pulses, block, name, **options)
            split_map = map_record(split, pulses, block)
            # Synthesis already splits identically; any map difference is then processing's.
            check(
                np.array_equal(raw_iq(split), whole_raw),
                f"{pulses} pulses in blocks of {block}: raw IQ differs from one block",
            )
            for role in DETECTION_ROLES:
                a = (whole / "detections" / whole_map["files"][role]["file"]).read_bytes()
                b = (split / "detections" / split_map["files"][role]["file"]).read_bytes()
                check(a == b, f"{pulses} pulses in blocks of {block}: {role} bytes differ")
            check(
                split_map["axes"] == whole_map["axes"]
                and split_map["doppler_zero_bin"] == whole_map["doppler_zero_bin"]
                and split_map["shape"] == whole_map["shape"],
                f"{pulses} pulses in blocks of {block}: map axes or shape differ",
            )
            print(f"equivalence: {kind}{pulses} pulses, blocks of {block}: identical", flush=True)
            shutil.rmtree(split)
        shutil.rmtree(whole)


def next_pow2(n):
    """The smallest power of two >= n."""
    return 1 << (int(n) - 1).bit_length()


def reference_map(raw):
    """Today's PD processing in FP64: matched filter, scale, crop, Hamming, Doppler FFT."""
    pulses, samples = raw.shape
    taps = len(BARKER13)
    fft_length = next_pow2(max(taps, samples))
    matched = np.fft.fft(np.conj(BARKER13[::-1]), fft_length)
    compressed = np.fft.ifft(np.fft.fft(raw, fft_length, axis=1) * matched, axis=1)
    compressed = compressed[:, taps - 1 : samples] * COMPRESSION_SCALE
    i = np.arange(pulses)
    window = 0.54 - 0.46 * np.cos(2 * np.pi * i / (pulses - 1))
    doppler_length = next_pow2(pulses)
    spectrum = np.fft.fftshift(
        np.fft.fft(compressed * window[:, None], doppler_length, axis=0), axes=0
    )
    begin = (doppler_length - pulses) // 2
    return spectrum[begin : begin + pulses]


def check_peaks(rdmap, record, pulses, label):
    """Each target peaks at its expected range bin and within one Doppler bin."""
    axes = record["axes"]
    range_start, range_step = axes["range_m"]["start"], axes["range_m"]["step"]
    doppler = axes["doppler_hz"]["start"] + axes["doppler_hz"]["step"] * np.arange(pulses)
    duration = pulses / PRF_HZ
    wavelength = C / CARRIER_HZ
    power = np.abs(rdmap)
    for target in TARGETS:
        delays = [
            2 * (target["x_m"] + target["v_m_s"] * t) / C * SAMPLE_RATE_HZ for t in (0.0, duration)
        ]
        check(
            math.ceil(delays[0]) == math.ceil(delays[1]),
            f"{label}: target {target['id']} crosses a sample during the CPI",
        )
        range_bin = math.ceil(delays[0]) - round(range_start / range_step)
        # Receding (positive radial velocity) is negative Doppler.
        expected_hz = -2 * target["v_m_s"] / wavelength
        doppler_bin = int(np.argmin(np.abs(doppler - expected_hz)))
        peak_doppler = int(np.argmax(power[:, range_bin]))
        check(
            abs(peak_doppler - doppler_bin) <= 1,
            f"{label}: target {target['id']} Doppler peak at bin {peak_doppler}, "
            f"expected {doppler_bin} +-1",
        )
        lo, hi = range_bin - 6, range_bin + 7
        peak_range = lo + int(np.argmax(power[peak_doppler, lo:hi]))
        check(
            peak_range == range_bin,
            f"{label}: target {target['id']} range peak at bin {peak_range}, expected {range_bin}",
        )


def reference(runner):
    """Long CPIs match the FP64 reference, with targets in their bins."""
    # 1000 = 15 x 64 + 40 and 1200 = 2 x 512 + 176 end on a shorter block and pad the
    # Doppler FFT from a non-power-of-two CPI.
    cases = ((1024, 64), (1024, 512), (4096, 64), (4096, 512), (1000, 64), (1200, 512))
    for pulses, block in cases:
        name = f"ref-{pulses}-{block}"
        out = runner.scenario_run(pulses, block, name)
        record = map_record(out, pulses, block)
        shape = record["shape"]
        check(shape[1] == pulses, f"{name}: map shape {shape}")
        rdmap = np.fromfile(
            out / "detections" / record["files"]["rdmap"]["file"], np.complex64
        ).reshape(shape[1:])
        expected = reference_map(raw_iq(out)[0])
        check(expected.shape == rdmap.shape, f"{name}: reference shape {expected.shape}")
        error = np.linalg.norm(rdmap - expected) / np.linalg.norm(expected)
        print(f"reference: {pulses} pulses, blocks of {block}: rel L2 {error:.3e}", flush=True)
        check(error <= 1e-5, f"{name}: relative L2 {error:.3e} exceeds 1e-5")
        check_peaks(rdmap.astype(np.complex128), record, pulses, name)
        shutil.rmtree(out)


def errors(runner):
    """Out-of-order, past-the-end and unfinished CPIs fail; so does an oversized CPI.

    The first three are refused as invalid_argument; the last fails planning with its size.
    """

    pulses, block = 256, 64
    name = "err-expand"
    config = runner.work / f"{name}.yaml"
    out = runner.work / name
    config.write_text(json.dumps(scenario(pulses, block, out)))
    expanded = runner.work / f"{name}-pipeline.yaml"
    code, stderr = runner.run(config, name, ["--expand", str(expanded)])
    check(code == 0, f"expand: exit {code}\n{stderr}")
    pipeline = yaml.safe_load(expanded.read_text())
    blocks = pipeline["execution"]["blocks"]
    check(len(blocks) == 4, f"expand: {len(blocks)} blocks")
    # Authored blocks, without the planner's repartition, so the order reaches the stages.
    del pipeline["execution"]["memory_plan"]

    def refused(label, authored, message):
        """Run `authored` blocks; the run must fail with `message` as its last line."""
        pipeline["execution"]["blocks"] = authored
        path = runner.work / f"err-{label}.yaml"
        # Each run writes into its own directory; writers refuse an existing one.
        path.write_text(json.dumps(pipeline).replace(str(out), f"{out}-{label}"))
        code, stderr = runner.run(path, f"err-{label}")
        spans = [(b["window_begin"], b["window_count"]) for b in authored]
        check(code != 0, f"{label}: curf-run accepted blocks {spans}")
        check(message in stderr, f"{label}: unexpected failure\n{stderr[-2000:]}")
        # The last line carries the stage's own refusal.
        last = stderr.strip().splitlines()[-1] if stderr.strip() else ""
        check(message in last, f"{label}: the last line is not the refusal\n{stderr[-2000:]}")
        print(f"errors: {label} blocks {spans} refused: {message}", flush=True)

    def chosen(indices):
        """The expanded blocks `indices`, renumbered in run order."""
        return [dict(blocks[i], block_index=index) for index, i in enumerate(indices)]

    order = "PD range-Doppler block does not continue its CPI in order"
    refused("repeat", chosen([0, 0]), order)
    refused("skip", chosen([0, 2]), order)
    refused("reverse", chosen([1, 0]), order)
    # A run that stops part way through the CPI has no map; finish reports it.
    refused("incomplete", chosen([0, 1]), "PD range-Doppler CPI ended after 128 of 256 windows")
    # Blocks 0-2, then 96 windows from 192: in order, but past the CPI's 256 windows. The
    # composer refuses it when it asks the timeline for the block's transmit rows, so PC/RD's
    # own "outside its configured CPI" check is not reachable through a composed pipeline.
    overrun = chosen([0, 1, 2, 3])
    overrun[3].update(window_count=96)
    refused("beyond", overrun, "timeline history span exceeds the timeline")

    # 16384 pulses of 116 range bins: the range-Doppler buffer, FFT roles and map need
    # about 76 MB alone, more than a 64 MiB device budget.
    pulses, block = 16384, 64
    name = "err-budget"
    config = runner.work / f"{name}.yaml"
    config.write_text(json.dumps(scenario(pulses, block, runner.work / name, budget=64 << 20)))
    code, stderr = runner.run(config, name)
    check(code != 0, "budget: an oversized CPI was planned")
    prefix = f"PD range-Doppler: a CPI of {pulses} pulses needs "
    check(prefix in stderr, f"budget: unexpected failure\n{stderr[-2000:]}")
    needed = int(stderr.split(prefix, 1)[1].split()[0])
    check(
        needed >= 5 * pulses * (SAMPLES - len(BARKER13) + 1) * 8,
        f"budget: {needed} bytes is less than the buffer, FFT roles and map",
    )
    print(f"errors: a {pulses}-pulse CPI fails planning, needing {needed} bytes", flush=True)


def main():
    """Run one mode in a fresh work directory; delete it on success."""
    sdk, root = (Path(argument).resolve() for argument in sys.argv[1:3])
    mode = sys.argv[3]
    work = root / EXAMPLE_OUTPUT / f"cpi-blocks-{mode}-{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    runner = Runner(sdk, work)
    {"equivalence": equivalence, "reference": reference, "errors": errors}[mode](runner)
    # Delete the evidence on success; a failure keeps it for inspection.
    shutil.rmtree(work, ignore_errors=True)
    print(f"multi-block CPI {mode}: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
