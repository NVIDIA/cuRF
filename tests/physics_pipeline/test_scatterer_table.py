# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scattering-center tables through curf-run.

- truck: the checked-in table of the scatterer-table example puts the truck's return at its
  slant range and nearest Doppler bin (physics.pipeline.scatterer_table);
- transport: the example's comparison bakes the generic transport at its pass's range and runs
  each dwell with SBR and with the table: dwells at bin centres must meet the tolerances of
  the example's compare.py dwell by dwell and per sector, and dwells between bin centres in
  their mean RCS and fluctuation (physics.pipeline.scatterer_table_validation, slow: the full
  tier).
"""

import importlib.util
import json
import math

import curf_pipeline as pipeline
import numpy as np

EXAMPLE = pipeline.ROOT / "examples/simulation/scenarios/pulse-doppler/scatterer-table"
SPEED_OF_LIGHT = 299792458.0
CARRIER_HZ = 1.0e10
PULSES = 16


def detection_axes(run):
    """Range and Doppler axes of the detection writer's frame."""
    directories = [p.parent for p in run.files("frames.jsonl") if p.parent.name == "detections"]
    assert len(directories) == 1, run.files("frames.jsonl")
    return pipeline.writer_frame(directories[0])["axes"]


def test_truck_table_at_its_range_and_doppler(run_pipeline):
    """The truck from the checked-in table: peak at its slant range and radial velocity."""
    run = run_pipeline(EXAMPLE / "config/truck-table.yaml", "scatterer-table-truck")
    assert np.sum(np.abs(run.tensor("block-0.c64")) ** 2) > 0, "the truck returns no signal"

    axes = detection_axes(run)
    power = np.abs(run.tensor("block-0-rdmap.c64").reshape(PULSES, -1)) ** 2
    doppler_bin, range_bin = np.unravel_index(np.argmax(power), power.shape)

    radar = np.array([0.0, 0.0, 20.0])
    truck = np.array([0.0, 3200.0, 0.0])
    velocity = np.array([-10.6066, -10.6066, 0.0])
    slant_m = float(np.linalg.norm(truck - radar))
    closing_m_s = float(velocity @ (radar - truck) / slant_m)

    range_axis = axes["range_m"]
    expected_range_bin = (slant_m - range_axis["start"]) / range_axis["step"]
    # The truck spans about 8 m (three bins): its strongest center may sit a bin or two off.
    assert abs(range_bin - expected_range_bin) <= 3, (range_bin, expected_range_bin)

    doppler_axis = axes["doppler_hz"]
    expected_doppler_hz = 2 * closing_m_s * CARRIER_HZ / SPEED_OF_LIGHT
    expected_doppler_bin = round(
        (expected_doppler_hz - doppler_axis["start"]) / doppler_axis["step"]
    )
    assert doppler_bin == expected_doppler_bin, (doppler_bin, expected_doppler_bin)


def load_compare():
    """The example's compare.py as a module."""
    spec = importlib.util.spec_from_file_location(
        "scatterer_table_compare", EXAMPLE / "scripts/compare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_transport_table_matches_sbr():
    """The baked transport against SBR over its pass, at the example's test size."""
    sdk = pipeline.sdk()
    compare = load_compare()
    directory = pipeline.fresh_directory(compare.TABLE_CONFIG, "physics", "transport-compare")
    data = compare.run_study(sdk, directory / "study", "test")
    summary = compare.analyze(data)
    summary["worst_dwell_maps"] = [
        str(p) for p in compare.worst_dwell_maps(data, summary, directory / "study")
    ]
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    failed = [name for name, passed in summary["checks"].items() if not passed]
    assert not failed, f"failed checks {failed}; summary in {directory / 'summary.json'}"
    assert math.isfinite(summary["mean_seconds_per_dwell"]["table"])
