# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write one review run's pipeline into its run directory.

    python build_run.py NAME OUT_DIR --runner SDK/bin/curf-run --run-dir RUN [--paths N]

NAME is a run of ss5.matrix() or a wide-collection helper run (cal5-<group>, cal1-<group>,
c-<group>-nohull-wide). RUN is the review's run directory: its collections.json (written by
size_collections.py after the pose runs) gives each run's collection, and its mesh_stats.json
caches the tile counts. Writes OUT_DIR/{case.json, scenario.yaml, pipeline.yaml}.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ss5  # noqa: E402


def collections_of(run_dir: Path) -> dict:
    path = run_dir / "collections.json"
    return json.loads(path.read_text()) if path.exists() else {"groups": {}, "runs": {}}


def resolve(name: str, run_dir: Path) -> tuple[ss5.Run, dict]:
    """The run and its collection geometry (standard, or its group's wide collection)."""
    common = ss5.load_common()
    collections = collections_of(run_dir)
    runs = ss5.runs_by_name()
    wide_helpers = {}
    for group, entry in collections["groups"].items():
        grazing = entry["grazing"]
        base = runs[f"c-{group}-nohull"] if f"c-{group}-nohull" in runs else None
        wide_helpers[f"cal5-{group}"] = ss5.Run(f"cal5-{group}", "cal5", grazing, group=group)
        wide_helpers[f"cal1-{group}"] = ss5.Run(f"cal1-{group}", "cal1", grazing, group=group)
        if base is not None:
            wide_helpers[f"c-{group}-nohull-wide"] = replace(base, name=f"c-{group}-nohull-wide",
                                                             note="no-hull clutter in the wide collection (G7)")
    if name in runs:
        run = runs[name]
    elif name in wide_helpers:
        run = wide_helpers[name]
    else:
        raise SystemExit(f"unknown run {name}")
    wide = collections["runs"].get(name)
    if wide is None and name in wide_helpers:
        wide = run.group
    if wide is not None:
        entry = collections["groups"][wide]
        geometry = ss5.wide_collection(common, run.grazing, entry["envelope_half_m"], f"wide-{wide}")
        run = replace(run, collection=f"wide-{wide}")
    else:
        geometry = ss5.collection(common, run.grazing)
    return run, geometry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--paths", type=int, default=None, help="scene_sbr max_paths_per_row")
    parser.add_argument("--rows", type=int, default=None,
                        help="TX rows per block (the pulse count stays the standard collection's)")
    args = parser.parse_args()

    common = ss5.load_common()
    reference = ss5.load_reference()
    run, geometry = resolve(args.name, args.run_dir)
    if args.rows:
        if geometry["pulses"] % args.rows:
            raise SystemExit(f"{geometry['pulses']} pulses are not a multiple of {args.rows} rows")
        geometry["pulses_per_block"] = args.rows
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"run": run.to_json(), "geometry": geometry, "paths_per_row": None}
    if run.kind == "pose":
        pipeline, times = ss5.pose_pipeline(common, reference, run)
        pipeline["stages"]["write"]["params"]["output_dir"] = str((args.out / "raw").resolve())
        record["pose_times_s"] = times.tolist()
    else:
        stats = ss5.mesh_stats(common, args.run_dir / "mesh_stats.json")
        paths = None
        if run.kind in ("ship", "combined"):
            if ss5.paths_class(run) is not None:
                paths = args.paths or int(common["scene_sbr"]["nosea_paths_per_row"])
            record["paths_per_row"] = paths
            record["max_tile_m"] = ss5.max_tile_m(common, stats, run)
        (args.out / "image").mkdir(exist_ok=True)
        pipeline = ss5.sar_pipeline(common, reference, run, geometry, args.out, args.runner, stats, paths)
    record["model_blocks"] = ss5.model_blocks(pipeline)
    (args.out / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))
    (args.out / "case.json").write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
