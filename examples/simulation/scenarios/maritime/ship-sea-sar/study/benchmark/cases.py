# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The benchmark cases B1-B5, built from the review builders.

Every case is a review run of scripts/ss5.py, resolved through scripts/build_run.py, or is
derived from one by these edits:

- B1 `b1-a-nosea`: the alongside pair with no sea and on its track, max_paths_per_row given
  (the smallest power of two from 2^17 that the run accepts, found once in the baseline);
- B5 `-track` twins: every seakeeping model replaced by its base track.

The pipeline variants are the timed simulation chain (the SAR image stage removed, diagnostics
off), the diagnostics-on chain (M9) and the full review pipeline with diagnostics off (M8).
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1]
sys.path.insert(0, str(EXAMPLE / "scripts"))
import build_run  # noqa: E402
import poses  # noqa: E402
import ss5  # noqa: E402

# The review run whose mesh_stats.json and collections.json the cases use.
SS5_REVIEW = EXAMPLE / "data/output/20261121-feeder-review"

SCENE_SBR = "curf.complex_scene.scene_sbr"
SEAKEEPING = "curf.simulation.platform.seakeeping"
CLUTTER = "curf.sea_clutter.ocean"
WRITER = "curf.simulation.io.block_writer"
SEA = "curf.ocean_surface.sea"
DIAGNOSTIC_TYPES = (SCENE_SBR, SEAKEEPING, CLUTTER)
IMAGE_STAGE = "process"
SAR_REFERENCE_SLOT = "reference"

# B1: max_paths_per_row starts here and doubles after a work_limit refusal (run_review.sh).
B1_FIRST_PATHS = 1 << 17
B1_LAST_PATHS = 1 << 24
WORK_LIMIT_MESSAGES = ("more candidates than max_candidates",
                       "more candidate face sequences than max_paths_per_row")


@dataclass(frozen=True)
class Config:
    """One benchmarked pipeline: a case or one half of its pair."""

    key: str                   # e.g. B4-moving
    case: str                  # B1 .. B5
    run: str                   # the review run name, or the derived run's name
    kind: str                  # sar | pose
    twin_of: str | None = None  # B5: the pose run whose seakeeping becomes its track

    @property
    def has_image(self) -> bool:
        return self.kind == "sar"


CONFIGS = (
    Config("B1", "B1", "b1-a-nosea", "sar"),
    Config("B2", "B2", "t-ss3-30-up-both", "sar"),
    Config("B3", "B3", "t-ss5-10-cross-both", "sar"),
    Config("B4-moving", "B4", "c-a-moving", "sar"),
    Config("B4-nohull", "B4", "c-a-nohull", "sar"),
    Config("B5-p-a", "B5", "p-a", "pose"),
    Config("B5-p-a-track", "B5", "p-a-track", "pose", twin_of="p-a"),
    Config("B5-p-ss5-10-cross", "B5", "p-ss5-10-cross", "pose"),
    Config("B5-p-ss5-10-cross-track", "B5", "p-ss5-10-cross-track", "pose", twin_of="p-ss5-10-cross"),
)
CONFIG_BY_KEY = {config.key: config for config in CONFIGS}


def select(keys: str | None) -> list[Config]:
    """Configs by key or case ("B2,B4" or "B5-p-a"); every config when keys is empty."""
    if not keys:
        return list(CONFIGS)
    wanted = [k.strip() for k in keys.split(",") if k.strip()]
    chosen = [c for c in CONFIGS if c.key in wanted or c.case in wanted]
    unknown = [k for k in wanted if k not in CONFIG_BY_KEY and k not in {c.case for c in CONFIGS}]
    if unknown:
        raise SystemExit(f"unknown cases {unknown}; choose from {[c.key for c in CONFIGS]}")
    return chosen


def copy_inputs(inputs: Path, source: Path = SS5_REVIEW) -> None:
    """The review's tile counts and collections, so every case matches it."""
    inputs.mkdir(parents=True, exist_ok=True)
    for name in ("mesh_stats.json", "collections.json"):
        target = inputs / name
        if not target.exists() and (source / name).exists():
            shutil.copy2(source / name, target)


def ss5_run(config: Config, inputs: Path) -> tuple[ss5.Run, dict]:
    """The review run (or the derived one) and its collection geometry."""
    if config.key == "B1":
        # B1: no sea model, motion off, the alongside scene (two feeders) at 30 deg, nosea
        # discovery from common.yaml.
        common = ss5.load_common()
        return ss5.Run(config.run, "ship", grazing=30, scene="alongside"), ss5.collection(common, 30)
    return build_run.resolve(config.twin_of or config.run, inputs)


def build(config: Config, out: Path, runner: Path, inputs: Path, paths: int | None = None) -> dict:
    """Write out/{case.json, scenario.yaml, pipeline.yaml}: the review pipeline as built, as
    build_run.main writes it. Returns case.json's record."""
    common = ss5.load_common()
    reference = ss5.load_reference()
    run, geometry = ss5_run(config, inputs)
    out.mkdir(parents=True, exist_ok=True)
    record = {"run": run.to_json(), "geometry": geometry, "paths_per_row": None, "config": config.key}
    if run.kind == "pose":
        pipeline, times = ss5.pose_pipeline(common, reference, run)
        record["pose_times_s"] = times.tolist()
        if config.twin_of:
            track_twin(pipeline)
            record["run"]["name"] = config.run
    else:
        stats = ss5.mesh_stats(common, inputs / "mesh_stats.json")
        if run.kind in ("ship", "combined"):
            if ss5.paths_class(run) is not None:
                paths = paths or int(common["scene_sbr"]["nosea_paths_per_row"])
            else:
                paths = None
            record["paths_per_row"] = paths
            record["max_tile_m"] = ss5.max_tile_m(common, stats, run)
        (out / "image").mkdir(exist_ok=True)
        pipeline = ss5.sar_pipeline(common, reference, run, geometry, out, runner, stats, paths)
    record["model_blocks"] = ss5.model_blocks(pipeline)
    record["blocks"] = len(pipeline["execution"]["blocks"])
    record["tiles"] = tile_counts(config, record, inputs)
    write_yaml(out / "pipeline.yaml", pipeline)
    (out / "case.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def tile_counts(config: Config, record: dict, inputs: Path) -> dict:
    """PO tiles per ship mesh at the run's max_tile_m (mesh_stats.json; ship runs only)."""
    if "max_tile_m" not in record:
        return {}
    stats = json.loads((inputs / "mesh_stats.json").read_text())
    run = ss5.Run(**{k: v for k, v in record["run"].items() if k != "parts"})
    return {ship: stats[ship]["tiles"][f"{record['max_tile_m']:g}"] for ship in ss5.ships_of(run)}


def track_twin(pipeline: dict) -> None:
    """B5: every seakeeping model replaced by its base track. The scene's kinematics
    binding and each target's kinematics_entity switch to the track; nothing else changes."""
    models = pipeline["models"]
    for name in [n for n, m in models.items() if m["type"] == SEAKEEPING]:
        motion = models.pop(name)
        track = motion["models"]["base"]
        old_entity = motion["params"]["entity_id"]
        new_entity = models[track]["params"]["entity_id"]
        for owner in models.values():
            slots = owner.get("models") or {}
            for slot, value in slots.items():
                if value == name:
                    slots[slot] = track
                elif isinstance(value, list):
                    slots[slot] = [track if v == name else v for v in value]
            for target in (owner.get("params") or {}).get("targets", []):
                if target.get("kinematics_entity") == old_entity:
                    target["kinematics_entity"] = new_entity
    # The runner refuses a model nothing binds: the sea goes with its last seakeeping user, so
    # the twin's setup also lacks the sea's prepare (M6 then bounds seakeeping and sea together).
    bound = set()
    for owner in list(models.values()) + list(pipeline.get("stages", {}).values()):
        for value in (owner.get("models") or {}).values():
            bound.update(value if isinstance(value, list) else [value])
    for name in [n for n, m in models.items() if m["type"] == SEA and n not in bound]:
        del models[name]


# --- pipeline variants ---------------------------------------------------------------------------


def set_diagnostics(pipeline: dict, enabled: bool) -> None:
    for model in pipeline["models"].values():
        if model["type"] in DIAGNOSTIC_TYPES:
            model.setdefault("params", {})["diagnostics"] = bool(enabled)


def simulation_chain(pipeline: dict) -> None:
    """The SAR image stage, its three flows and its output removed."""
    stages = pipeline["stages"]
    if IMAGE_STAGE not in stages:
        return
    del stages[IMAGE_STAGE]
    prefix = IMAGE_STAGE + "."
    pipeline["flows"] = [f for f in pipeline["flows"] if not any(end.startswith(prefix) for end in f)]
    outputs = pipeline["execution"]["outputs"]
    pipeline["execution"]["outputs"] = [o for o in outputs if not o.startswith(prefix)]
    # The SAR reference serves the image stage only; the writer's slot for it is optional and
    # the runner refuses a reference that no stage prepares.
    for stage in stages.values():
        stage.get("models", {}).pop(SAR_REFERENCE_SLOT, None)
    pipeline["models"].pop(SAR_REFERENCE_SLOT, None)


def writer_stage(pipeline: dict) -> str:
    names = [n for n, s in pipeline["stages"].items() if s["type"] == WRITER]
    if len(names) != 1:
        raise RuntimeError(f"expected one block writer, found {names}")
    return names[0]


def variant(base: dict, kind: str, raw_dir: Path) -> dict:
    """timed: the simulation chain, diagnostics off; diagnostics: the chain, diagnostics on;
    end_to_end: the full review pipeline, diagnostics off. The writer goes to raw_dir."""
    pipeline = copy.deepcopy(base)
    if kind in ("timed", "diagnostics"):
        simulation_chain(pipeline)
    set_diagnostics(pipeline, kind == "diagnostics")
    pipeline["stages"][writer_stage(pipeline)]["params"]["output_dir"] = str(raw_dir.resolve())
    return pipeline


def block_marker(pipeline: dict) -> str:
    """The last output record of a block on stdout (the timing stamp of M1)."""
    return pipeline["execution"]["outputs"][-1]


def write_yaml(path: Path, document: dict) -> None:
    path.write_text(yaml.safe_dump(document, sort_keys=False, width=120))


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def work_limited(stderr_text: str) -> bool:
    return any(message in stderr_text for message in WORK_LIMIT_MESSAGES)


def extract_poses(run_dir: Path, case_json: Path) -> Path:
    """poses.extract_pose_run on a pose run directory (it reads case.json and raw/)."""
    if not (run_dir / "case.json").exists():
        shutil.copy2(case_json, run_dir / "case.json")
    return poses.extract_pose_run(run_dir)
