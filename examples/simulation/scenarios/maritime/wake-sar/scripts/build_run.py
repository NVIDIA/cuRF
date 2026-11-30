# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write one wake review run's pipeline into its run directory.

    python build_run.py NAME OUT_DIR --runner SDK/bin/curf-run [--rows N]

Reads config/cases/NAME.yaml (make_configs.py), expands the run's FD spotlight with
`curf-run --expand` (a text transform; nothing runs on the device), adds the config's models,
and writes OUT_DIR/{scenario.yaml, pipeline.yaml, case.json}.

--rows halves the TX rows per block after a device-budget refusal (the pulses stay).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w5  # noqa: E402


def mesh_tiles(obj: Path, max_tile_m: float, cache: Path) -> int:
    """scene_sbr's PO tile count of a mesh (ship-sea-sar's tile_bound), cached in the run dir."""
    table = json.loads(cache.read_text()) if cache.exists() else {}
    key = f"{obj.name}@{max_tile_m:g}"
    if key not in table:
        sys.path.insert(0, str(w5.ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "ship-sea-sar" / "scripts"))
        import ss5  # noqa: PLC0415

        table[key] = ss5.tile_bound(ss5.load_triangles(str(obj)), max_tile_m)
        cache.write_text(json.dumps(table, indent=1) + "\n")
    return int(table[key])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=None)
    args = parser.parse_args()

    config = w5.load_config(args.name)
    args.out.mkdir(parents=True, exist_ok=True)
    tiles = 0
    if w5.SBR in config.get("mechanisms", []):
        review = w5.load_review()
        for ship in config["ships"]:
            tiles += mesh_tiles(w5.resolve_asset(ship["obj"]), float(review["scene_sbr"]["max_tile_m"]),
                                args.out.parent / "mesh_tiles.json")
    pipeline = w5.pipeline(config, args.out, args.runner, args.rows, tiles)
    (args.out / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))
    record = dict(config, rows_per_block=args.rows or config["geometry"]["pulses_per_block"], tiles=tiles,
                  built_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  work_limits=pipeline["execution"]["work_limits"])
    (args.out / "case.json").write_text(json.dumps(w5.to_json(record), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
