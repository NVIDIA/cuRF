# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the case directory of the terrain clutter benchmark.

    python scripts/bench_case.py CASE OUT

CASE names config/CASE.yaml (or config/smoke/CASE.yaml), or is a case file path. OUT receives:

- surface.yaml: the curf.terrain.surface params that sar_case.py gives the case's pipeline,
  without `layers_export` (it only writes the layers out; the generated surface is the same);
- clutter.yaml: the curf.terrain.clutter params of the case's pipeline, including its
  max_block_rows (the review's block-row rule);
- collection.txt: one `key value` line each for carrier_hz, waveform_bandwidth_hz, altitude_m,
  speed_mps, track_y_m, platform_start_m (x y z), pulses, prf_hz and block_rows.

Everything comes from sar_case.settings_of, derive and terrain_settings, so the benchmark sees
the review's track, PRF, pulse count, region, seeds and components; the patch spacing and the
visibility interval stay automatic, as in the review. CPU only; run it inside the container.
"""

from __future__ import annotations

import argparse
import numbers
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sar_case  # noqa: E402

COLLECTION_KEYS = ("carrier_hz", "waveform_bandwidth_hz", "altitude_m", "speed_mps", "track_y_m",
                   "platform_start_m", "pulses", "prf_hz")


def case_file(name):
    """config/NAME.yaml or config/smoke/NAME.yaml (run_review.sh's lookup), or a path."""
    path = Path(name)
    if path.suffix in (".yaml", ".yml") and path.is_file():
        return path
    for candidate in (sar_case.EXAMPLE / "config" / f"{name}.yaml",
                      sar_case.EXAMPLE / "config" / "smoke" / f"{name}.yaml"):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"no config for case {name}")


def value_text(value):
    """Plain decimal text (numpy scalars included); reals in their shortest round-trip form."""
    if isinstance(value, (list, tuple)):
        return " ".join(value_text(v) for v in value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    return repr(float(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", help="case name (config/CASE.yaml) or case file")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    case, common = sar_case.settings_of(case_file(args.case))
    geometry = sar_case.derive(case, common)
    terrain = sar_case.terrain_settings(case, common, geometry, layers_dir=None)
    surface = dict(terrain["surface"])
    surface.pop("layers_export")

    collection = {key: geometry[key] for key in COLLECTION_KEYS}
    collection["block_rows"] = geometry["pulses_per_block"]
    if terrain["clutter"]["max_block_rows"] != collection["block_rows"]:
        raise SystemExit("clutter max_block_rows differs from the case's block rows")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "surface.yaml").write_text(yaml.safe_dump(surface, sort_keys=False))
    (args.out / "clutter.yaml").write_text(yaml.safe_dump(terrain["clutter"], sort_keys=False))
    (args.out / "collection.txt").write_text("".join(f"{key} {value_text(value)}\n"
                                                     for key, value in collection.items()))
    print(f"bench case {args.case}: {geometry['pulses']} pulses, {collection['block_rows']} rows per block, "
          f"region {geometry['region_m']:g} m, written to {args.out}")


if __name__ == "__main__":
    main()
