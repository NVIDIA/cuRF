# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One case of the sea-clutter SAR example as the example's own pipeline and as a sea scenario.

The sea-clutter SAR example expands a point-target scenario and edits the
expansion in scripts/sar_case.py: it adds the sea, the clutter mechanism and polarized antennas.
This script runs the same steps with the example's own functions (sar_case.derive, scenario,
expand and sea_pipeline, as sar_case.main does without --calibration) and writes:

- OUT/case.json, OUT/scenario.yaml and OUT/pipeline.yaml, as sar_case.py writes them;
- OUT/sea-scenario.yaml: the same collection as a scenario with a `sea` section. It is
  scenario.yaml without its scene (the example's one point target only shapes its expansion,
  and the example drops it), with the polarized
  antennas as radar.antenna (or tx_antenna and rx_antenna), and with the sea's and the
  clutter's params of pipeline.yaml as sea.surface and sea.clutter, less the keys the scenario
  derives (the surface's epoch_gps_ns, the clutter's frequency_hz and max_block_rows, each
  checked against what the scenario derives).

--region-m sets the case's patch region (a smaller, faster case); --image-margin-m sets
common.yaml's image margin, which a region of 64 m or less needs (the image is the region less
the margin on each side) and which only image formation reads. --output-dir sets output.dir of
both scenarios (default: OUT/image).

Usage (from the repository root):

    python tests/scenario/sea_example_case.py CASE.yaml OUT --runner SDK/bin/curf-run \\
        [--region-m 32 --image-margin-m 8] [--output-dir DIR]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "sea-clutter-sar"
sys.path.insert(0, str(EXAMPLE / "scripts"))
import sar_case  # noqa: E402  (the example's own script)

ANTENNA = {"h": "H", "v": "V"}


def antenna(letter):
    """A polarized isotropic antenna of polarization letter `letter` (h or v)."""
    return {
        "type": "polarized",
        "family": "isotropic",
        "power_gain": 1.0,
        "polarization": {"kind": ANTENNA[letter]},
    }


def sea_scenario(document, pipeline, case, geometry):
    """The point-target scenario `document` with the sea of `pipeline` as its `sea` section."""
    sea = copy.deepcopy(document)
    del sea["scene"]
    polarization = case["polarization"]
    if polarization[0] == polarization[1]:
        sea["radar"]["antenna"] = antenna(polarization[0])
    else:
        sea["radar"]["tx_antenna"] = antenna(polarization[0])
        sea["radar"]["rx_antenna"] = antenna(polarization[1])
    models = pipeline["models"]
    surface = copy.deepcopy(models["sea"]["params"])
    clutter = copy.deepcopy(models["ocean"]["params"])
    if surface.pop("epoch_gps_ns") != document["epoch_gps_ns"]:
        raise ValueError("the sea's epoch is not the scenario's")
    if clutter.pop("frequency_hz") != geometry["carrier_hz"]:
        raise ValueError("the clutter's frequency is not the carrier")
    if clutter.pop("max_block_rows") != document["execution"]["pulses_per_block"]:
        raise ValueError("the clutter's max_block_rows is not the block size")
    sea["sea"] = {"surface": surface, "clutter": clutter}
    return sea


def main():
    """Write the case's pipeline and its sea scenario (see the module docstring)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("case", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--region-m", type=float)
    parser.add_argument("--image-margin-m", type=float)
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    common = sar_case.load_yaml(sar_case.COMMON)
    case = sar_case.load_yaml(args.case)
    if args.region_m is not None:
        case["region_m"] = args.region_m
    if args.image_margin_m is not None:
        common["image"]["margin_m"] = args.image_margin_m
    if case.get("ship") or not case.get("clutter", True):
        raise ValueError("a sea scenario has the clutter and no ship")
    geometry = sar_case.derive(case, common)
    args.out.mkdir(parents=True, exist_ok=True)
    image_dir = (args.out / "image").resolve()
    image_dir.mkdir(exist_ok=True)
    output_dir = args.output_dir or str(image_dir)

    # As sar_case.main without --calibration.
    targets = [{"id": 1, "position_m": geometry["srp_m"], "coefficient": [1, 0]}]
    document = sar_case.scenario(geometry, common, targets, output_dir)
    scenario_path = args.out / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(document, sort_keys=False))
    pipeline_path = args.out / "pipeline.yaml"
    pipeline = sar_case.expand(args.runner, scenario_path, pipeline_path)
    pipeline["models"]["reference"]["params"]["setup_work_limits"] = {
        "max_carriers": 0,
        "max_paths": 1 << 34,
        "max_bytes": 1 << 34,
    }
    sar_case.sea_pipeline(pipeline, case, geometry, common)
    pipeline_path.write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))
    record = {
        "case": args.case.stem,
        "case_file": str(args.case),
        "settings": case,
        "geometry": geometry,
        "wind_direction_deg": sar_case.LOOK_TO_WIND_DEG[case.get("look", "upwind")],
        "common": common,
    }
    (args.out / "case.json").write_text(json.dumps(record, indent=2))

    sea = sea_scenario(document, pipeline, case, geometry)
    (args.out / "sea-scenario.yaml").write_text(
        yaml.safe_dump(sea, sort_keys=False, default_flow_style=None, width=100)
    )


if __name__ == "__main__":
    main()
