# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Absent per-block outputs through CFAR, the detection writer and curf-run.

test.sparse_map publishes a range-Doppler map only on odd blocks. Over four blocks, in the
one-block-at-a-time and the --overlap mode, curf-run must exit 0 and print only the published
outputs (blocks 1 and 3), CFAR must detect each published map's bright cell, and the writer's
files and frames.jsonl rows must exist only for blocks 1 and 3.

Usage: check_run.py SDK_PREFIX SPARSE_MAP_PLUGIN WORK_DIR
"""

import array
import json
import shutil
import subprocess
import sys
from pathlib import Path

DOPPLER_BINS, RANGE_BINS = 16, 32
BLOCKS = range(4)
PUBLISHED = [1, 3]
OUTPUTS = ["map.frame_out", "cfar.frame_out"]
ROLES = {"rdmap": ".c64", "power": ".f32", "noise_estimate": ".f32", "rdmap_detects": ".f32"}


def pipeline(detections: Path, overlap: bool) -> str:
    """The pipeline YAML of the sparse-map, CFAR and detection-writer run."""
    blocks = "".join(
        f"  - {{block_index: {i}, window_begin: {8 * i}, window_count: 8, "
        f"epoch_gps_ns: {1400000000000000000 + 1000000 * i}}}\n"
        for i in BLOCKS
    )
    return (
        "curf: {schema: 1}\n"
        "stages:\n"
        "  map:\n"
        "    type: test.sparse_map\n"
        "  cfar:\n"
        "    type: curf.dsp_cfar.cfar\n"
        "    params: {doppler_train: 2, doppler_guard: 1, range_train: 4, range_guard: 1,\n"
        "      fa_prob: 0.0001}\n"
        "  detections:\n"
        "    type: curf.signal_io.detection_writer\n"
        f"    params: {{output_dir: {json.dumps(str(detections))}, max_frame_bytes: 1048576}}\n"
        "flows:\n"
        "- [map.frame_out, cfar.array_in]\n"
        "- [cfar.frame_out, detections.frame]\n"
        "execution:\n"
        "  run_id: 101\n"
        "  devices: [0]\n"
        "  stream_capacity: 8\n"
        "  device_budget_bytes: 16777216\n"
        "  pinned_budget_bytes: 8388608\n"
        "  host_budget_bytes: 8388608\n"
        f"  outputs: [{', '.join(OUTPUTS)}]\n"
        + (
            "  blocks_in_flight: 2\n  host_queue_depth: 2\n  completed_queue_depth: 2\n"
            "  host_memory_budget: 8388608\n"
            if overlap
            else ""
        )
        + "  blocks:\n"
        + blocks
    )


def check(condition: bool, message: str) -> None:
    """Raise AssertionError with message when condition is false."""
    if not condition:
        raise AssertionError(message)


def run(sdk: Path, plugin: Path, work: Path, mode: str, extra: list[str]) -> None:
    """Run curf-run in one mode and check that only the published blocks are written."""
    case = work / mode
    detections = case / "detections"
    case.mkdir(parents=True)
    config = case / "pipeline.yaml"
    config.write_text(pipeline(detections, "--overlap" in extra))
    plugins = sorted((sdk / "lib" / "curf" / "plugins").glob("*.so")) + [plugin]
    command = [str(sdk / "bin" / "curf-run"), str(config), *extra]
    for path in plugins:
        command += ["--plugin", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    (case / "stdout.log").write_text(result.stdout)
    (case / "stderr.log").write_text(result.stderr)
    check(result.returncode == 0, f"{mode}: exit {result.returncode}\n{result.stderr}")

    printed = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    expected = [(block, output) for block in PUBLISHED for output in OUTPUTS]
    check(
        [(row["block_index"], row["output"]) for row in printed] == expected,
        f"{mode}: printed outputs {printed}, expected {expected}",
    )

    rows = [json.loads(line) for line in (detections / "frames.jsonl").read_text().splitlines()]
    check(
        [row["block_header"]["block_index"] for row in rows] == PUBLISHED,
        f"{mode}: frames.jsonl rows {rows}",
    )
    names = sorted(
        path.name
        for path in detections.iterdir()
        if path.name not in ("frames.jsonl", "manifest.json")
    )
    expected_names = sorted(
        f"block-{block}-{role}{suffix}" for block in PUBLISHED for role, suffix in ROLES.items()
    )
    check(names == expected_names, f"{mode}: files {names}, expected {expected_names}")

    # CFAR ran on each published map: only its bright cell is a detection.
    for block in PUBLISHED:
        detects = array.array("f")
        detects.frombytes((detections / f"block-{block}-rdmap_detects.f32").read_bytes())
        check(len(detects) == DOPPLER_BINS * RANGE_BINS, f"{mode}: block {block} detect shape")
        bright = (6 + block % 4) * RANGE_BINS + RANGE_BINS // 2
        hits = [i for i, value in enumerate(detects) if value == value and value != 0]
        check(hits == [bright], f"{mode}: block {block} detections at {hits}, expected [{bright}]")


def main() -> int:
    """Check the one-slot and overlapped runs; the work directory is kept only on failure."""
    sdk, plugin, work = (Path(argument).resolve() for argument in sys.argv[1:4])
    shutil.rmtree(work, ignore_errors=True)
    run(sdk, plugin, work, "one_slot", [])
    run(sdk, plugin, work, "overlap", ["--overlap"])
    # Delete the evidence on success; a failure keeps it for inspection.
    shutil.rmtree(work, ignore_errors=True)
    print("absent per-block outputs through CFAR, the detection writer and curf-run: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
