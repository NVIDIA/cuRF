# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One case of the wake SAR example as the example's own pipeline and as a wake scenario.

The wake SAR example builds each run's pipeline in scripts/w5.py: it expands
sea-clutter-sar's point-target FD spotlight scenario and adds the sea, each ship's track and hull
mesh, the wake over the sea and the sea clutter on the wake. This script runs the same steps
with the example's own functions (w5.load_config and w5.pipeline, as scripts/build_run.py does)
and writes:

- OUT/scenario.yaml and OUT/pipeline.yaml, as build_run.py writes them, and OUT/case.json (the
  case's config);
- OUT/wake-scenario.yaml: the same collection as a scenario with `sea`, `kinematics`, `meshes`
  and `wakes` sections. It is scenario.yaml without its scene (the example's one point target
  only shapes its expansion, and the example drops it), with the polarized antennas as
  radar.antenna (or tx_antenna and rx_antenna), the sea's and the clutter's params of
  pipeline.yaml as sea.surface and sea.clutter less the keys the scenario derives (each checked
  against what the scenario derives), each ship's track as a `kinematics` model of its name less
  its entity_id (which the scenario assigns), each hull mesh as a `meshes` entry of its name on
  that track, less its epoch_gps_ns (the scenario epoch, checked), and the wake's params as
  `wakes` with each vessel naming its mesh in place of its mesh_id.

--region-m sets the case's patch region (a square of that side around the scene reference point,
the sea's region the example's margin wider): a smaller, faster case. The hull OBJ path is the
example's resolved one (w5.resolve_asset: the feeder of this checkout).

Usage (from the repository root):

    python tests/scenario/wake_example_case.py fdr7-u7-xvv30 OUT --runner SDK/bin/curf-run \\
        [--region-m 96]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "wake-sar"
sys.path.insert(0, str(EXAMPLE / "scripts"))
import w5  # noqa: E402  (the example's own script)

ANTENNA = {"h": "H", "v": "V"}


def antenna(letter):
    """A polarized isotropic antenna of polarization letter `letter` (h or v)."""
    return {
        "type": "polarized",
        "family": "isotropic",
        "power_gain": 1.0,
        "polarization": {"kind": ANTENNA[letter]},
    }


def reduce_region(config, region_m):
    """The case with a square patch region of side region_m around the scene reference point."""
    geometry = config["geometry"]
    spacing = float(geometry["patch_spacing_m"])
    cells = int(round(region_m / spacing))
    if abs(cells * spacing - region_m) > 1e-9:
        raise SystemExit(f"--region-m {region_m} is not a whole number of {spacing} m patches")
    geometry["region_m"] = [region_m, region_m]
    geometry["cells"] = [cells, cells]
    margin = float(w5.load_cases()["common"]["sea"]["region_margin_m"])
    models = config["models"]
    models["sea"]["params"]["region"]["extent_m"] = [region_m + 2 * margin] * 2
    srp = geometry["srp_m"]
    models["ocean"]["params"]["region"] = {
        "origin_m": [srp[0] - region_m / 2, srp[1] - region_m / 2],
        "extent_m": [region_m, region_m],
    }


def wake_scenario(document, pipeline, config):
    """The point-target scenario `document` with the sea, the ships and the wake of `pipeline`."""
    result = copy.deepcopy(document)
    del result["scene"]
    polarization = config["polarization"]
    if polarization[0] == polarization[1]:
        result["radar"]["antenna"] = antenna(polarization[0])
    else:
        result["radar"]["tx_antenna"] = antenna(polarization[0])
        result["radar"]["rx_antenna"] = antenna(polarization[1])
    models = pipeline["models"]
    epoch = document["epoch_gps_ns"]
    surface = copy.deepcopy(models["sea"]["params"])
    clutter = copy.deepcopy(models["ocean"]["params"])
    if surface.pop("epoch_gps_ns") != epoch:
        raise ValueError("the sea's epoch is not the scenario's")
    if clutter.pop("frequency_hz") != config["geometry"]["carrier_hz"]:
        raise ValueError("the clutter's frequency is not the carrier")
    if clutter.pop("max_block_rows") != document["execution"]["pulses_per_block"]:
        raise ValueError("the clutter's max_block_rows is not the block size")
    if models["ocean"]["models"]["sea"] != "wake":
        raise ValueError("the clutter's sea is not the wake")
    result["sea"] = {"surface": surface, "clutter": clutter}
    wake = models["wake"]
    kinematics, meshes, names = {}, {}, {}
    for mesh_name in wake["models"].get("vessels", []):
        mesh = models[mesh_name]
        params = copy.deepcopy(mesh["params"])
        if params.pop("epoch_gps_ns") != epoch:
            raise ValueError(f"{mesh_name}: the mesh's epoch is not the scenario's")
        (track_name,) = mesh["models"]["kinematics"]
        track = models[track_name]
        kind = track["type"].rsplit(".", 1)[1]
        body = {"type": kind}
        body.update({k: v for k, v in track["params"].items() if k != "entity_id"})
        kinematics[track_name] = body
        entry = {"mesh": params.pop("mesh")}
        if "body" in params:
            entry["body"] = params.pop("body")
        if params:
            raise ValueError(f"{mesh_name}: mesh params the scenario does not take: {params}")
        entry["kinematics"] = track_name
        meshes[mesh_name] = entry
        names[entry["mesh"].get("id", 0)] = mesh_name
    result["kinematics"] = kinematics
    result["meshes"] = meshes
    wakes = {k: v for k, v in wake["params"].items() if k != "vessels"}
    vessels = []
    for vessel in wake["params"].get("vessels", []):
        entry = {"mesh": names[vessel["mesh_id"]]}
        entry.update({k: v for k, v in vessel.items() if k != "mesh_id"})
        vessels.append(entry)
    wakes["vessels"] = vessels
    result["wakes"] = wakes
    return result


def main():
    """Write the case's pipeline and its wake scenario (see the module docstring)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--region-m", type=float)
    args = parser.parse_args()

    config = w5.load_config(args.name)
    if config["kind"] != "wake":
        raise SystemExit(f"{args.name} is a {config['kind']} run, not a wake run")
    if args.region_m is not None:
        reduce_region(config, args.region_m)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve()
    # A missing plug-in also exits nonzero. Only the expected diagnostic can
    # complete the refusal case or let a retry skip it.
    refusal = w5.cases_by_name()["near-refused"]["expect"]
    stderr = out / "refusal-test.log"
    stderr.write_text("registered type was not found\n")
    assert not w5.case_passed(refusal, 2, stderr)
    stderr.write_text(f"{refusal['message_contains']}\n")
    assert w5.case_passed(refusal, 2, stderr)
    assert not w5.case_passed(refusal, 0, stderr)
    assert not w5.case_passed(refusal, 124, stderr)

    # As build_run.py.
    pipeline = w5.pipeline(config, out, args.runner)
    (out / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))
    (out / "case.json").write_text(json.dumps(w5.to_json(config), indent=1) + "\n")
    document = yaml.safe_load((out / "scenario.yaml").read_text())
    scenario = wake_scenario(document, pipeline, config)
    (out / "wake-scenario.yaml").write_text(
        yaml.safe_dump(scenario, sort_keys=False, default_flow_style=None, width=100)
    )


if __name__ == "__main__":
    main()
