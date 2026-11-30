# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block writer layout for a long collection.

The block writer records the collection timeline (every transmission's pulse
time, ID and SRP) once per run, as payload files described by
collection-timeline-metadata.json, and each block's sidecar names that file.
So a sidecar's size does not grow with the collection length.

The run is the polarized PD example (block writer, default 256 KiB metadata
limit) stretched to 16384 pulses in blocks of 512, on a static linear
platform. Writing its pulse times and transmission IDs inline as JSON, as the
earlier layout did in every sidecar, would by itself exceed 256 KiB; the test
computes that size to show the case is long enough.

Expected:
- the run succeeds and publishes a complete manifest;
- every block sidecar is under 32 KiB and names the timeline sidecar, with no
  per-window timeline arrays of its own;
- the timeline files hold exactly the configured pulse times (bitwise f64)
  and transmission IDs, and the SRP rows are absent for PD;
- the manifest lists the timeline sidecar and both payload files.
"""

import copy
import json

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml

ROOT = curf_pipeline.ROOT
POLARIZED = "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-polarized.yaml"

PULSES = 16384
PULSES_PER_BLOCK = 512  # the memory plan's largest block
PRI_S = 1.0e-3
FIRST_ID = 7000000001
METADATA_LIMIT_BYTES = 262144
SIDECAR_BOUND_BYTES = 32768
TIMELINE_SIDECAR = "collection-timeline-metadata.json"


def test_output_directory_for_external_config(tmp_path):
    """External configs write beside their input."""
    assert curf_pipeline.example_output(tmp_path / "pipeline.yaml") == tmp_path / "data/output"


def test_output_directory_for_config_under_scripts():
    """The scripts README does not take ownership of an example's outputs."""
    example = ROOT / "examples/simulation/scenarios/sar/complex-scene"
    config = example / "scripts/pipeline.yaml"
    assert curf_pipeline.example_output(config) == example / "data/output"


def long_collection() -> tuple[dict, list[float], list[int]]:
    """pd-polarized.yaml with PULSES pulses, blocks of PULSES_PER_BLOCK and a static platform."""
    document = curf_pipeline.load_yaml(ROOT / POLARIZED)
    times = [k * PRI_S for k in range(PULSES)]
    ids = [FIRST_ID + k for k in range(PULSES)]
    timing = document["models"]["timing"]["params"]
    timing["pulse_times_s"] = times
    timing["transmission_ids"] = ids
    document["models"]["platform"] = {
        "type": "curf.simulation.platform.linear",
        "params": {"entity_id": 7, "position_m": [0, 0, 0]},
    }
    execution = document["execution"]
    template = execution["blocks"][0]
    execution["blocks"] = []
    for index in range(PULSES // PULSES_PER_BLOCK):
        block = copy.deepcopy(template)
        block.update(
            block_index=index,
            window_begin=index * PULSES_PER_BLOCK,
            window_count=PULSES_PER_BLOCK,
        )
        execution["blocks"].append(block)
    execution["memory_plan"] = {
        "pulses_per_block": PULSES_PER_BLOCK,
        "maximum_windows": PULSES_PER_BLOCK,
    }
    for budget in ("device_budget_bytes", "pinned_budget_bytes", "host_budget_bytes"):
        execution[budget] = 268435456
    execution["work_limits"].update(
        max_carriers=PULSES_PER_BLOCK, max_paths=PULSES_PER_BLOCK, max_bytes=268435456
    )
    assert document["stages"]["write"]["params"]["metadata_limit_bytes"] == METADATA_LIMIT_BYTES
    return document, times, ids


@pytest.fixture(scope="module")
def long_run(run_pipeline):
    """Run the long collection once; returns the run, pulse times and IDs."""
    document, times, ids = long_collection()
    directory = curf_pipeline.fresh_directory(ROOT / POLARIZED, "physics", "writer-long-config")
    path = directory / "pd-polarized-long.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return run_pipeline(path, "writer-long"), times, ids


def test_inline_timeline_would_exceed_metadata_limit():
    """The pulse times and IDs alone, written inline as before, exceed 256 KiB."""
    _, times, ids = long_collection()
    inline_bytes = len(json.dumps(times)) + len(json.dumps(ids))
    assert inline_bytes > METADATA_LIMIT_BYTES


def test_long_collection_publishes_complete_manifest(long_run):
    """The run completes and its manifest lists the timeline files."""
    run, _, _ = long_run
    (manifest_path,) = run.files("manifest.json")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["complete"] is True
    names = {entry["file"] for entry in manifest["files"]}
    assert {
        TIMELINE_SIDECAR,
        "collection-timeline-pulse_times_s.f64le",
        "collection-timeline-transmission_ids.i64le",
    } <= names


def test_block_sidecars_stay_bounded_and_name_the_timeline(long_run):
    """Every block sidecar is small and refers to the timeline sidecar."""
    run, _, _ = long_run
    sidecars = run.files("block-*-metadata.json")
    assert len(sidecars) >= PULSES // PULSES_PER_BLOCK
    for path in sidecars:
        assert path.stat().st_size < SIDECAR_BOUND_BYTES, path.name
        execution = json.loads(path.read_text())["execution"]
        assert execution["timeline_metadata"] == TIMELINE_SIDECAR
        assert execution["planned_windows"] == PULSES
        for key in ("pulse_times_s", "transmission_ids", "srp_scene_m"):
            assert key not in execution, (path.name, key)
    # This pipeline has no array, so its pulse blocks carry no transmit antenna table.
    pulses = run.files("block-*-pulse-metadata.json")
    assert pulses
    for path in pulses:
        record = json.loads(path.read_text())
        assert "channels" in record and "tx_antennas" not in record, path.name


def test_timeline_files_hold_the_configured_rows(long_run):
    """The timeline files hold the configured pulse times and IDs exactly."""
    run, times, ids = long_run
    (sidecar_path,) = run.files(TIMELINE_SIDECAR)
    sidecar = json.loads(sidecar_path.read_text())
    assert sidecar["record"] == "collection_timeline"
    assert sidecar["planned_windows"] == PULSES
    tensors = {tensor["name"]: tensor for tensor in sidecar["tensors"]}
    assert tensors["pulse_times_s"]["shape"] == [PULSES]
    assert tensors["transmission_ids"]["shape"] == [PULSES]
    assert tensors["srp_scene_m"] == {"name": "srp_scene_m", "present": False}
    pulse_times = run.tensor(tensors["pulse_times_s"]["file"])
    transmission_ids = run.tensor(tensors["transmission_ids"]["file"])
    np.testing.assert_array_equal(pulse_times.view(np.uint64), np.asarray(times).view(np.uint64))
    np.testing.assert_array_equal(transmission_ids, np.asarray(ids, dtype=np.int64))
