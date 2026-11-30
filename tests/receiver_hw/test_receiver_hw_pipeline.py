# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Receiver hardware effects end to end (docs/explanation/simulation/physics/receiver-hardware.md).

The PD example scenario runs through this build's installed curf-run with the
radar.receiver keys stc, filter and adc:
- With thermal noise, the filter and the default ADC, the writer's frames.jsonl
  records the stream's description: the sample rate, the filter's equivalent noise
  bandwidth, the resolved step (s_q / 4 of the filtered noise) and the noise power
  with the quantization noise; every written component is a code.
- STC, noise, filter and ADC give bitwise identical IQ in two runs and in
  blocks of 32 and of 8 pulses.
- Without the plug-in, composition fails and names curf_receiver_hw_plugin.
- Through the receive stage, STC in the FMCW (dechirped) scenario is refused with the
  effect's own message.
Run directories go beneath the example's data/output/physics/ and are removed when a
test passes. CURF_SDK names the installed SDK (ctest sets it).
"""

import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402

ROOT = pipeline.ROOT
SCENARIO = ROOT / "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml"
FMCW_SCENARIO = ROOT / "examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml"
PLUGIN = "libcurf_receiver_hw_plugin.so"
SAMPLE_RATE_HZ = 1.0e8
BOLTZMANN = 1.380649e-23


def run(name, receiver, overrides=(), with_plugin=True, scenario=SCENARIO):
    """Run a scenario with `receiver` as radar.receiver; return (code, directory)."""
    prefix = pipeline.sdk()
    plugins = pipeline.plugins_from_sdk(prefix)
    assert any(p.name == PLUGIN for p in plugins), f"{PLUGIN} is not installed in {prefix}"
    if not with_plugin:
        plugins = [p for p in plugins if p.name != PLUGIN]
    out = pipeline.fresh_directory(scenario, "physics", name)
    sets = [f"radar.receiver={receiver}", f"output.dir={out}/out0", *overrides]
    code = pipeline.run(prefix / "bin/curf-run", plugins, scenario, out, sets)
    return code, out


def finished(name, receiver, overrides=()):
    """Run the PD scenario and fail the test unless curf-run succeeded; return its directory."""
    code, out = run(name, receiver, overrides)
    return pipeline.finished(code, out, name)


def raw_frames(out):
    """The raw writer's frame rows and IQ blocks ([channel, window, sample]), in block order."""
    (raw,) = sorted(out.glob("out0/**/raw"))
    rows = pipeline.writer_frames(raw)
    blocks = [pipeline.signal_block(raw, row["block_header"]["block_index"])[0] for row in rows]
    return rows, blocks


def test_record_and_codes():
    """The sidecar carries the resolved description; outputs are codes."""
    out = finished("receiver-hw-record", "{noise: {temperature_k: 290}, filter: {}, adc: {}}")
    rows, blocks = raw_frames(out)
    description = rows[0]["signal_description"]
    fs = description["sample_rate_hz"]
    enbw = description["noise_bandwidth_hz"]
    step = description["quantization_step"]
    noise = description["noise_power"]
    assert fs == SAMPLE_RATE_HZ
    assert 0.3 * fs < enbw < fs, "the filter's equivalent noise bandwidth"
    assert step > 0
    filtered = noise - step * step / 6
    # Thermal noise k T B with B = fs (no bandwidth authored), then the filter's power gain.
    assert abs(filtered / enbw / (BOLTZMANN * 290) - 1) < 1e-6
    # Default ranging: 4 LSB of the per-quadrature deviation at the ADC input.
    assert abs(step / (math.sqrt(filtered / 2) / 4) - 1) < 1e-12
    for row in rows:
        assert row["signal_description"] == description
        assert row["signal_header"]["noise_power"] == noise
    rails = 0
    for data in blocks:
        for part in (data.real, data.imag):
            codes = part.astype(np.float64) / step
            nearest = np.rint(codes)
            assert np.max(np.abs(codes - nearest)) < 1e-3, "every component is a code"
            assert nearest.min() >= -8192 and nearest.max() <= 8191
            rails += int(np.count_nonzero((nearest == -8192) | (nearest == 8191)))
    print(f"rail components: {rails}")
    shutil.rmtree(out)


def test_block_split_determinism():
    """Two runs and different block splits are bitwise identical."""
    receiver = "{stc: {range_m: 100}, noise: {temperature_k: 290}, filter: {}, adc: {}}"
    outputs = []
    for name, overrides in (
        ("receiver-hw-whole-a", ()),
        ("receiver-hw-whole-b", ()),
        ("receiver-hw-split", ("execution={pulses_per_block: 8}",)),
    ):
        out = finished(name, receiver, overrides)
        rows, blocks = raw_frames(out)
        outputs.append((len(blocks), np.concatenate(blocks, axis=1)))
        shutil.rmtree(out)
    assert outputs[0][0] == 1 and outputs[2][0] == 4
    assert outputs[0][1].tobytes() == outputs[1][1].tobytes(), "two runs differ"
    assert outputs[0][1].tobytes() == outputs[2][1].tobytes(), "the block split changes the IQ"


def test_missing_plugin():
    """Without the plug-in, composition fails and names it."""
    code, out = run("receiver-hw-missing", "{adc: {}}", with_plugin=False)
    assert code != 0, "the scenario ran without the receiver hardware plug-in"
    message = (out / "stderr.log").read_text()
    assert "curf_receiver_hw_plugin" in message, message[-2000:]
    shutil.rmtree(out)


def test_stc_refused_on_dechirped():
    """The receive stage passes the dechirped stream to STC, which refuses it by name."""
    code, out = run("receiver-hw-stc-fmcw", "{stc: {range_m: 100}}", scenario=FMCW_SCENARIO)
    assert code != 0, "STC ran on dechirped samples"
    message = (out / "stderr.log").read_text()
    assert "stc: dechirped samples" in message, message[-2000:]
    shutil.rmtree(out)
