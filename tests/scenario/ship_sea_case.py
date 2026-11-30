# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs of the ship-sea SAR example as the example's own pipelines, for the Simulator's tests.

The ship–sea SAR example builds each run's pipeline in scripts/ss5.py. This
script runs the same steps with the example's own functions (ss5.pose_pipeline and
ss5.sar_pipeline, as scripts/build_run.py does) and writes OUT/pipeline.yaml and OUT/case.json.

- pose RUN OUT [--record-s S]: a pose run (pd-polarized.yaml with a static radar, explicit pulse
  times, the group's sea, the ships' tracks and seakeeping models, four body targets per ship).
  --record-s shortens the 10 Hz record around the aperture (common.yaml pose.record_s, 1800 s):
  a smaller, faster run with the same models; --epoch-lead-s (pose.epoch_lead_s, 950 s) moves
  the timeline's epoch with it, so that the first pulse stays within the seakeeping table's
  spin-up of the epoch (the point scene reads the poses there too). No runner and no asset are
  needed.
- sar RUN OUT --runner SDK/bin/curf-run [--region-m R]: a SAR run (the stepped-frequency
  spotlight of sea-clutter-sar with the run's sea, ships and mechanisms). --region-m sets the
  clutter's patch region (common.yaml patches.region_m, 512 m). Also writes
  OUT/ship-sea-scenario.yaml: the same collection as a scenario with `sea`, `kinematics` and
  `meshes` (and `sea.hulls`), less the keys the scenario derives (each checked against what it
  derives). The hull is the feeder (examples/simulation/assets/feeder), which the
  example's common.yaml names relative to the repository root; ss5.load_common resolves it.

Usage (from the repository root):

    python tests/scenario/ship_sea_case.py pose p-ss3-30-up OUT [--record-s 20 --epoch-lead-s 10]
    python tests/scenario/ship_sea_case.py sar c-ss3-30-up-rest OUT --runner SDK/bin/curf-run \\
        [--region-m 128]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(
    0, str(ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "ship-sea-sar" / "scripts")
)
import ss5  # noqa: E402  (the example's own script)

ANTENNA = {"hh": "H", "vv": "V"}


def resolved_common(region_m=None, record_s=None, epoch_lead_s=None):
    """The example's common.yaml (its hull paths resolved) with the optional reductions."""
    common = ss5.load_common()
    if region_m is not None:
        common["patches"]["region_m"] = float(region_m)
    if record_s is not None:
        common["pose"]["record_s"] = float(record_s)
    if epoch_lead_s is not None:
        common["pose"]["epoch_lead_s"] = int(epoch_lead_s)
    return common


def ship_sea_scenario(document, pipeline, run, geometry):
    """The point-target scenario `document` with the sea and ships of `pipeline`.

    The ships are their tracks, seakeeping models and hull meshes; no mechanism but the sea
    clutter.
    """
    result = copy.deepcopy(document)
    del result["scene"]
    result["radar"]["antenna"] = {
        "type": "polarized",
        "family": "isotropic",
        "power_gain": 1.0,
        "polarization": {"kind": ANTENNA[run.polarization]},
    }
    models = pipeline["models"]
    epoch = document["epoch_gps_ns"]
    surface = copy.deepcopy(models[ss5.SEA_MODEL]["params"])
    if surface.pop("epoch_gps_ns") != epoch:
        raise ValueError("the sea's epoch is not the scenario's")
    sea = {"surface": surface}
    if ss5.CLUTTER_MODEL in models:
        clutter = copy.deepcopy(models[ss5.CLUTTER_MODEL]["params"])
        if clutter.pop("frequency_hz") != geometry["carrier_hz"]:
            raise ValueError("the clutter's frequency is not the carrier")
        if clutter.pop("max_block_rows") != document["execution"]["pulses_per_block"]:
            raise ValueError("the clutter's max_block_rows is not the block size")
        sea["clutter"] = clutter
        hulls = models[ss5.CLUTTER_MODEL]["models"].get("hulls")
        if hulls:
            sea["hulls"] = list(hulls)
    kinematics, meshes = {}, {}
    for name, model in models.items():
        kind = model["type"].rsplit(".", 1)[1]
        if (
            model["type"]
            in ("curf.simulation.platform.track", "curf.simulation.platform.seakeeping")
            and name != "platform"
        ):
            body = {"type": kind}
            for slot in ("base",):
                if slot in model.get("models", {}):
                    body[slot] = model["models"][slot]
            body.update({k: v for k, v in model["params"].items() if k != "entity_id"})
            kinematics[name] = body
        if model["type"] == "curf.complex_scene.mesh":
            params = copy.deepcopy(model["params"])
            if params.pop("epoch_gps_ns") != epoch:
                raise ValueError(f"{name}: the mesh's epoch is not the scenario's")
            entry = {"mesh": params.pop("mesh")}
            if "body" in params:
                entry["body"] = params.pop("body")
            if params:
                raise ValueError(f"{name}: mesh params the scenario does not take: {params}")
            (entry["kinematics"],) = model["models"]["kinematics"]
            meshes[name] = entry
    result["kinematics"] = kinematics
    result["meshes"] = meshes
    result["sea"] = sea
    return result


def main():
    """Write the run's pipeline (and for sar its scenario; see the module docstring)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=("pose", "sar"))
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--region-m", type=float)
    parser.add_argument("--record-s", type=float)
    parser.add_argument("--epoch-lead-s", type=int)
    args = parser.parse_args()

    run = ss5.runs_by_name()[args.name]
    reference = ss5.load_reference()
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve()
    record = {"run": run.to_json()}
    if args.kind == "pose":
        if run.kind != "pose":
            raise SystemExit(f"{args.name} is a {run.kind} run, not a pose run")
        common = resolved_common(record_s=args.record_s, epoch_lead_s=args.epoch_lead_s)
        pipeline, times = ss5.pose_pipeline(common, reference, run)
        pipeline["stages"]["write"]["params"]["output_dir"] = str(out / "raw")
        record["pose_times_s"] = times.tolist()
    else:
        if run.kind not in ("clutter", "ship") or run.motion or args.runner is None:
            raise SystemExit("sar: a clutter or ship run without motion, with --runner")
        common = resolved_common(region_m=args.region_m)
        geometry = ss5.collection(common, run.grazing)
        (out / "image").mkdir(exist_ok=True)
        pipeline = ss5.sar_pipeline(common, reference, run, geometry, out, args.runner, {}, None)
        record["geometry"] = geometry
        document = yaml.safe_load((out / "scenario.yaml").read_text())
        scenario = ship_sea_scenario(document, pipeline, run, geometry)
        (out / "ship-sea-scenario.yaml").write_text(
            yaml.safe_dump(scenario, sort_keys=False, default_flow_style=None, width=100)
        )
    (out / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))
    (out / "case.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
