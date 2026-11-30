# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mesh physical optics in FMCW with time-division transmit antennas.

The FMCW point-target pipeline (examples/simulation/scenarios/fmcw/point-target/
pipeline-physical.yaml) with a procedural PEC plate (method po) in place of its
point targets, a static platform and no receive history. With a static scene
the echo of ramp k depends on the transmit position of ramp k alone, so a run
whose two transmit antennas take turns must reproduce, ramp by ramp, the
single-antenna run whose transmit offset is that ramp's antenna.
"""

import math

import curf_pipeline
import numpy as np
import pytest
from complex_scene_variants import (
    build_mesh_variant,
    load_config,
    plate_object,
    write_config,
)

FMCW = "examples/simulation/scenarios/fmcw/point-target/pipeline-physical.yaml"

# Two transmit antennas a few wavelengths apart at 77 GHz (lambda = 3.9 mm).
TX_OFFSETS_M = [[0.01, -0.004, 0.0], [0.03, 0.0078, -0.01]]
SEQUENCE = [0, 1, 1, 0]
RAMPS = 8
# A 4 cm plate 20 m away at 25 degrees azimuth, facing the radar at the origin.
PLATE_RANGE_M = 20.0
PLATE_AZIMUTH_RAD = math.radians(25.0)


def variant(name, tx_offsets, sequence, ddm=None):
    """Write the mesh variant with the given transmit antennas; return its repository path."""
    center = PLATE_RANGE_M * np.array(
        [math.cos(PLATE_AZIMUTH_RAD), math.sin(PLATE_AZIMUTH_RAD), 0.0]
    )
    plate = plate_object(center, -center, 0.04, 0.04, 1, 0.05, "hh")
    config = build_mesh_variant(load_config(FMCW), plate)
    models = config["models"]
    models["platform"]["params"].update(
        {"position_m": [0.0, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0], "attitude": [1, 0, 0, 0]}
    )
    models["array"]["params"]["tx_offsets_body_m"] = tx_offsets
    fmcw = models["timeline"]["params"]["fmcw"]
    assert fmcw["history_ramps"] == 0 and fmcw["ramp_count"] == RAMPS
    if sequence is not None:
        fmcw["tx_sequence"] = sequence
    if ddm is not None:
        fmcw["ddm"] = ddm
    return write_config(config, name, FMCW)


@pytest.fixture(scope="module")
def runs(run_pipeline):
    """Raw IQ [element, ramp, ADC] of the time-division run and of each single-antenna run."""

    def raw(name, tx_offsets, sequence):
        run = run_pipeline(variant(name, tx_offsets, sequence), name)
        (path,) = run.files("block-0.c64")
        data, _ = curf_pipeline.signal_block(path.parent)
        assert data.shape[1] == RAMPS
        return data

    tdm = raw("fmcw-tdm-mesh", TX_OFFSETS_M, SEQUENCE)
    single = [
        raw(f"fmcw-tdm-mesh-antenna{antenna}", [offset], None)
        for antenna, offset in enumerate(TX_OFFSETS_M)
    ]
    return tdm, single


def test_tdm_mesh_ramps_match_single_antenna_runs(runs):
    """Each ramp of the TDM run equals that ramp of the run transmitting from its antenna."""
    tdm, single = runs
    peak = np.max(np.abs(tdm))
    assert peak > 0
    # The antennas give different signals, so matching the wrong one would fail.
    assert np.max(np.abs(single[0] - single[1])) > 1e-2 * peak
    for ramp in range(RAMPS):
        antenna = SEQUENCE[ramp % len(SEQUENCE)]
        np.testing.assert_array_equal(
            tdm[:, ramp, :], single[antenna][:, ramp, :], err_msg=f"ramp {ramp}"
        )


def test_ddm_mesh_is_the_coded_sum_of_single_antenna_runs(run_pipeline, runs):
    """Build complex PO returns from distinct phase centers before receiving the sum."""
    _, single = runs
    ddm = {"num_tx": 2, "doppler_offsets": [0.0, 0.5], "initial_phase_rad": [0.2, -0.4]}
    name = "fmcw-ddm-mesh"
    run = run_pipeline(variant(name, TX_OFFSETS_M, None, ddm), name)
    (path,) = run.files("block-0.c64")
    data, _ = curf_pipeline.signal_block(path.parent)
    phase = np.array(ddm["initial_phase_rad"])[:, None] + 2 * np.pi * np.array(
        ddm["doppler_offsets"]
    )[:, None] * np.arange(RAMPS)
    expected = sum(
        samples * np.exp(-1j * phase[tx])[None, :, None] for tx, samples in enumerate(single)
    )
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(data, expected, rtol=0, atol=peak * 2e-6)
