# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One CPI longer than a block through the whole PD chain, end to end.

A 2048-pulse CPI in blocks of 64, with the cpi_blocks targets
(tests/cpi_blocks/check_cpi.py) and K-distributed land clutter, runs through
curf-run: schedule, scatter, synthesize, receive, raw writer, pulse compression,
range-Doppler, CFAR and the detection writer. Receiver noise is off.

Expected:
- curf-run exits 0, and the raw writer writes all 32 blocks;
- the range-Doppler map and the CFAR result are published once, on block 31, and the
  detection writer writes one frame there, with 2048 Doppler bins;
- that map matches the FP64 NumPy reference built from the written raw IQ within relative
  L2 1e-5, and each target peaks in its range bin and within one Doppler bin;
- CFAR matches a NumPy CA-CFAR over the same map exactly: the same detections (count and
  positions) and the same noise estimate bit for bit;
- with a Taylor Doppler window, the frame record carries the window and taper records (as
  every row does, the default Hamming/none pair included), and the map matches FP64.

The CFAR reference follows the stage's own precision order (src/signal/detection/cfar.cu)
from the stage's stored f32 power |x|^2, which is checked against the map separately:
- the training sum adds the f64 power over the mask in the kernel's row-major order, with
  zero padding at the map's edges (no wrap in Doppler), so it is bit-identical;
- that sum is stored as the f32 noise estimate;
- alpha = Pfa^(-1/N) - 1 in f64 from the per-cell training count N;
- the ratio power / (noise * alpha) is formed in f64 and stored as f32;
- a cell is a detection unless its stored ratio is <= 1 (NaN stays a detection).
The reference uses the power formula for alpha, and the stage uses expm1(-log(Pfa) / N).
The test allows one f32 ulp in the stored ratio and reports the closest f64 ratio to the
threshold to show how far every decision is from it.

Runs write beneath the pulse-Doppler point-target example's data/output/physics and are deleted when
every test passes.
"""

import json
import math
import os
import shutil
import sys
from pathlib import Path

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
from cfar_reference import ca_cfar, ulps

# Reuse the cpi_blocks scenario, runner and FP64 references without leaving bytecode behind.
sys.dont_write_bytecode = True
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS / "cpi_blocks"))
sys.path.insert(0, str(TESTS / "cpi_windows"))
import check_cpi as cpi  # noqa: E402
import check_windows as windows  # noqa: E402

ROOT = curf_pipeline.ROOT
PULSES, BLOCK = 2048, 64
LAST = PULSES // BLOCK - 1
COMPRESSED_BINS = cpi.SAMPLES - len(cpi.BARKER13) + 1
OUTPUTS = ["doppler.frame_out", "cfar.frame_out"]
# The PD scenario's CFAR defaults (src/simulator/scenario/src/pd.cpp).
CFAR = {"doppler_train": 2, "doppler_guard": 1, "range_train": 4, "range_guard": 1, "pfa": 1e-4}
TAYLOR = {"family": "taylor", "nbar": 5, "sidelobe_db": 40.0}
HEIGHT_M = 10.0


def scenario(out, processing=None):
    """The cpi_blocks scenario at 2048 pulses in blocks of 64, with land clutter.

    The radar and the targets sit 10 m above flat ground, so the targets keep their ranges
    and bins. About 670 K-distributed, windless patches cover 20 to 180 m over a sector
    away from the targets' azimuth; they fill every range bin the targets use. Denser clutter
    here (above about 900 patches) fails prepare's memory-plan check even in a single
    64-pulse block.
    """
    document = cpi.scenario(PULSES, BLOCK, out)
    document["platform"]["position_m"] = [0, 0, HEIGHT_M]
    for target in document["scene"]["targets"]:
        target["position_m"][2] = HEIGHT_M
    document["clutter"] = {
        "max_patches": 1000,
        "regions": [
            {
                "shape": {
                    "annulus": {
                        "center_m": [0, 0],
                        "range_m": [20.0, 180.0],
                        "azimuth_deg": [20.0, 80.0],
                    }
                },
                "terrain": {"gamma_db": -20},
                "distribution": {"family": "k", "shape": 1.0},
                # Billingsley internal motion is defined up to 12 GHz; the radar is 77 GHz.
                "wind_mps": 0,
                "patch_spacing_m": 5.0,
                "seed": 11,
            }
        ],
    }
    if processing:
        document["processing"] = processing
    return document


@pytest.fixture(scope="module")
def runner(request):
    """A check_cpi Runner on the installed SDK, in a fresh work directory."""
    if "CURF_SDK" not in os.environ:
        pytest.skip("set CURF_SDK to the installed SDK")
    work = ROOT / cpi.EXAMPLE_OUTPUT / "physics" / f"cpi-end-to-end-{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    yield cpi.Runner(Path(os.environ["CURF_SDK"]).resolve(), work)
    # Delete the evidence when every test passed; a failure keeps it for inspection.
    if request.session.testsfailed == 0:
        shutil.rmtree(work, ignore_errors=True)


@pytest.fixture(scope="module")
def default_run(runner):
    """The expanded scenario run with the map and CFAR outputs printed per block.

    Returns the output directory and the printed (block index, output) pairs.
    """
    out = runner.work / "default"
    config = runner.work / "default-scenario.yaml"
    config.write_text(json.dumps(scenario(out)))
    expanded = runner.work / "default-pipeline.yaml"
    code, stderr = runner.run(config, "default-expand", ["--expand", str(expanded)])
    assert code == 0, f"expand: exit {code}\n{stderr[-2000:]}"
    pipeline = curf_pipeline.load_yaml(expanded)
    # curf-run prints one line per published output of every block.
    pipeline["execution"]["outputs"] = OUTPUTS
    config = runner.work / "default-run.yaml"
    config.write_text(json.dumps(pipeline))
    code, stderr = runner.run(config, "default")
    assert code == 0, f"curf-run exit {code}\n{stderr[-2000:]}"
    stdout = (runner.work / "default.stdout.log").read_text()
    printed = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    return out, [(row["block_index"], row["output"]) for row in printed]


@pytest.fixture(scope="module")
def default_map(default_run):
    """The one detection frame: maps, record and the FP64 reference from the raw IQ."""
    out, _ = default_run
    detections = curf_pipeline.detection_block(out / "detections", LAST)
    detections["reference"] = cpi.reference_map(cpi.raw_iq(out)[0])
    return detections


def test_raw_iq_for_every_block(default_run):
    """The raw writer writes every block of the CPI, in order."""
    out, _ = default_run
    rows = curf_pipeline.writer_frames(out / "raw")
    assert [r["block_header"]["block_index"] for r in rows] == list(range(LAST + 1))
    for index, row in enumerate(rows):
        header = row["block_header"]
        assert (header["window_begin"], header["window_count"]) == (index * BLOCK, BLOCK)
        assert row["shape"] == [1, BLOCK, cpi.SAMPLES]


def test_one_map_and_cfar_result_on_the_last_block(default_run):
    """The map and the CFAR result exist only on the CPI's last block, with its axes."""
    out, printed = default_run
    assert printed == [(LAST, output) for output in OUTPUTS]
    rows = curf_pipeline.writer_frames(out / "detections")
    assert [r["block_header"]["block_index"] for r in rows] == [LAST]
    record = rows[0]
    assert record["shape"] == [1, PULSES, COMPRESSED_BINS]
    # The CPI's axes: 2048 Doppler bins of PRF / 2048, zero Doppler at the fftshift center.
    doppler = record["axes"]["doppler_hz"]
    assert doppler["count"] == PULSES
    assert doppler["step"] == pytest.approx(cpi.PRF_HZ / PULSES, rel=1e-12)
    assert record["doppler_zero_bin"] == PULSES // 2
    # Every row carries the windows, the defaults included.
    assert record["doppler_window"]["family"] == "hamming"
    assert record["range_taper"]["family"] == "none"


def test_map_matches_fp64_reference(default_map):
    """The map matches FP64 processing of the written raw IQ, which holds clutter."""
    rdmap, expected = default_map["rdmap"], default_map["reference"]
    assert rdmap.shape == expected.shape == (PULSES, COMPRESSED_BINS)
    error = np.linalg.norm(rdmap - expected) / np.linalg.norm(expected)
    print(f"map against FP64: rel L2 {error:.3e}")
    assert error <= 1e-5
    cpi.check_peaks(rdmap, default_map["frame"], PULSES, "clutter")
    # Beyond the targets' compressed extent (about 108 m) only clutter echoes; without it,
    # and with receiver noise off, those bins would be exactly zero.
    ranges = default_map["axes"]["range_m"]
    clutter_only = np.abs(rdmap[:, (ranges > 120) & (ranges < 170)]) ** 2
    print(
        f"clutter-only bins: peak power {clutter_only.max() / np.max(np.abs(rdmap) ** 2):.2e} "
        "of the map's peak"
    )
    assert clutter_only.max() > 1e-6 * np.max(np.abs(rdmap) ** 2)


def test_cfar_matches_numpy_ca_cfar(default_map):
    """CFAR's detections and noise estimate match the NumPy CA-CFAR exactly."""
    power, noise, metric = default_map["power"], default_map["noise"], default_map["detections"]
    rdmap = default_map["rdmap"]
    # The stage's stored power is |x|^2 of the map it copied (f32 hypot, then squared).
    magnitude = np.abs(rdmap) ** 2
    assert np.max(np.abs(power - magnitude) / np.maximum(magnitude, 1e-30)) <= 1e-6

    expected_noise, expected_ratio, ratio = ca_cfar(power, **CFAR)
    assert np.array_equal(noise.view(np.uint32), expected_noise.view(np.uint32)), (
        "noise estimate differs from the f64 training sum stored as f32"
    )
    expected_detect = ~(expected_ratio <= 1)  # NaN (0/0) stays a detection, as on the GPU
    detected = metric != 0
    assert np.array_equal(np.isnan(metric), np.isnan(expected_ratio))
    # Clutter and sidelobes leave no cell empty, so no 0/0 ratio arises in this scenario.
    assert np.count_nonzero(np.isnan(metric)) == 0
    hits, expected_hits = np.argwhere(detected), np.argwhere(expected_detect)
    print(
        f"CFAR: {len(hits)} detections ({np.count_nonzero(np.isnan(metric))} NaN), "
        f"reference {len(expected_hits)}; closest f64 ratio to the threshold differs from 1 by "
        f"{np.nanmin(np.abs(ratio - 1.0)):.3e}"
    )
    assert len(hits) == len(expected_hits)
    assert np.array_equal(hits, expected_hits)
    # Above the threshold the stored ratios agree to within alpha's few-ulp difference.
    kept = detected & ~np.isnan(metric)
    worst = int(ulps(metric[kept], expected_ratio[kept]).max(initial=0))
    print(f"CFAR: detected ratios within {worst} f32 ulp of the reference")
    assert worst <= 1
    # The targets' cells are detections.
    record = default_map["frame"]
    range_m = record["axes"]["range_m"]
    doppler = default_map["axes"]["doppler_hz"]
    wavelength = cpi.C / cpi.CARRIER_HZ
    for target in cpi.TARGETS:
        delay = 2 * target["x_m"] / cpi.C * cpi.SAMPLE_RATE_HZ
        range_bin = math.ceil(delay) - round(range_m["start"] / range_m["step"])
        doppler_bin = int(np.argmin(np.abs(doppler + 2 * target["v_m_s"] / wavelength)))
        assert detected[doppler_bin, range_bin], f"target {target['id']} is not detected"


def test_taylor_window_record_and_map(runner):
    """A non-default Doppler window reaches the frame record and the map."""
    out = runner.work / "taylor"
    config = runner.work / "taylor.yaml"
    config.write_text(json.dumps(scenario(out, {"doppler_window": TAYLOR})))
    code, stderr = runner.run(config, "taylor")
    assert code == 0, f"curf-run exit {code}\n{stderr[-2000:]}"
    record = cpi.map_record(out, PULSES, BLOCK)
    assert record["shape"] == [1, PULSES, COMPRESSED_BINS]
    assert record["axes"]["doppler_hz"]["count"] == PULSES
    taylor = windows.reference("taylor", PULSES, TAYLOR["nbar"], TAYLOR["sidelobe_db"])
    gain = windows.check_record(
        record["doppler_window"], "taylor", taylor, "Taylor", TAYLOR["nbar"], TAYLOR["sidelobe_db"]
    )
    gain = max(gain, windows.check_record(record["range_taper"], "none", np.ones(13), "taper"))
    rdmap = windows.map_of(out, record)
    expected = windows.doppler(windows.compressed(cpi.raw_iq(out)[0], np.ones(13)), taylor)
    error = windows.rel_l2(rdmap, expected)
    print(f"Taylor map against FP64: rel L2 {error:.3e}; record gains within {gain:.1e}")
    assert error <= 1e-5
