#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Add a checked plug-in to the user's own scenario or pipeline, as a new file.

Usage:
  insert.py --project <project> --input <scenario or pipeline .yaml> --out <new .yaml>
            [--params <case-format file>] [--stage <stage name>]
            [--replace]                       scatterer plug-ins only
            [--after <effect> | --before <effect>]   receiver plug-ins only
            [--sdk <prefix>]

The input file is never changed. A scenario is first expanded to a pipeline
with curf-run --expand, because scenario files can name shipped types only.

A scatterer plug-in's model is added to the scatter stage's mechanism list,
next to the mechanisms already there; --replace makes it the only mechanism
and removes the models that are then unused. A receiver plug-in's model is
added to the receive stage's effects list: at the end, or right after or
before the effect named by --after or --before.

The result is validated with curf-run --validate and the full run command
is printed.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import _common as common

SCATTER = "curf.simulation.stage.scatter"
RECEIVE = "curf.simulation.stage.receive"


def referenced(document):
    """Names of the models a stage binds, directly or through another model."""
    models = document.get("models", {})

    def names(node):
        bound = (node or {}).get("models") or {}
        for value in bound.values():
            yield from (value if isinstance(value, list) else [value])

    seen, queue = set(), [n for stage in document["stages"].values() for n in names(stage)]
    while queue:
        name = queue.pop()
        if name in seen or name not in models:
            continue
        seen.add(name)
        queue += list(names(models[name]))
    return seen


def main():
    """Write the new pipeline and validate it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--params",
        default=None,
        help="'name: value' file of the plug-in's parameters "
        "(default: the project's check/case.yaml)",
    )
    parser.add_argument("--stage", default=None)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--after", default=None)
    parser.add_argument("--before", default=None)
    parser.add_argument("--sdk", default=None)
    args = parser.parse_args()
    try:
        project = common.load_project(args.project)
        sdk = common.find_sdk(args.sdk)
        plugin = common.installed_plugin(project)
        source, out = Path(args.input).resolve(), Path(args.out).resolve()
        if out.exists():
            raise common.StepError(f"{out} exists; choose a new file name")
        runner = str(sdk / "bin/curf-run")
        shipped = sorted((sdk / "lib/curf/plugins").glob("*.so"))
        plugin_arguments = [a for path in [*shipped, plugin] for a in ("--plugin", str(path))]

        document = common.load_yaml(source)
        if "scenario" in (document.get("curf") or {}):
            expanded = out.with_suffix(".expanded.yaml")
            common.run_logged(
                [runner, str(source), "--expand", str(expanded), *plugin_arguments],
                out.with_suffix(".expand.log"),
            )
            document = common.load_yaml(expanded)
            print(f"expanded the scenario to {expanded}")

        receiver = project["track"].startswith("receiver")
        if receiver and args.replace:
            raise common.StepError("--replace is for scatterer plug-ins")
        if not receiver and (args.after or args.before):
            raise common.StepError("--after and --before are for receiver plug-ins")
        if args.after and args.before:
            raise common.StepError("give --after or --before, not both")
        kind, wanted = ("receive", RECEIVE) if receiver else ("scatter", SCATTER)
        stages = [name for name, stage in document["stages"].items() if stage.get("type") == wanted]
        if args.stage:
            if args.stage not in stages:
                raise common.StepError(
                    f"--stage {args.stage} is not a {kind} stage; the file has: "
                    f"{', '.join(stages) or 'none'}"
                )
            stages = [args.stage]
        if len(stages) != 1:
            raise common.StepError(
                f"the file has several {kind} stages ({', '.join(stages)}); name one with --stage"
                if stages
                else f"the file has no {kind} stage"
            )
        stage = document["stages"][stages[0]]

        name = project["type_name"].split(".")[-1]
        while name in document["models"]:
            name += "_plugin"
        params = common.read_case(args.params or project["root"] / "check/case.yaml")
        document["models"][name] = {"type": project["type_name"], "params": params}
        slot = "effects" if receiver else "mechanism"
        current = stage.setdefault("models", {}).get(slot) or []
        current = current if isinstance(current, list) else [current]
        notes = []
        if receiver:
            anchor = args.after or args.before
            if anchor and anchor not in current:
                raise common.StepError(
                    f"'{anchor}' is not in the {stages[0]} stage's effects: "
                    f"{', '.join(current) or 'none'}"
                )
            position = len(current)
            if anchor:
                position = current.index(anchor) + (1 if args.after else 0)
            stage["models"][slot] = [*current[:position], name, *current[position:]]
            notes.append("effects now run in this order: " + ", ".join(stage["models"][slot]))
        elif args.replace:
            stage["models"][slot] = [name]
            keep = referenced(document)
            removed = [model for model in list(document["models"]) if model not in keep]
            for model in removed:
                del document["models"][model]
            notes.append(f"removed the models that are no longer bound: {', '.join(removed)}")
            if document.get("execution", {}).get("truth_enabled", False):
                document["execution"]["truth_enabled"] = False
                notes.append(
                    "set execution.truth_enabled to false: the plug-in provides no truth output"
                )
        else:
            stage["models"][slot] = [*current, name]
            notes.append(f"added '{name}' after the existing mechanisms: {', '.join(current)}")
        common.dump_yaml(document, out)

        command = [runner, str(out), *plugin_arguments]
        result = subprocess.run([*command, "--validate"], capture_output=True, text=True)
        if result.returncode != 0:
            raise common.StepError(
                f"wrote {out}, but curf-run --validate refuses it:\n{result.stderr.strip()}\n"
                "Scatterer plug-in: if the message is about carrier capacity or a work "
                "limit, raise execution.work_limits.max_carriers in the new file or lower "
                "max_scatterers. Receiver plug-in: if the message comes from another effect, "
                "that effect refuses the signal at this position; see the order table in "
                "references/receiver.md and choose another --after or --before."
            )
    except common.StepError as failure:
        common.fail(str(failure))
    print(f"wrote {out} (the input file is unchanged)")
    for note in notes:
        print(f"  - {note}")
    print(f"  - the plug-in's parameters are under models.{name}.params; edit them there")
    print(
        "validated. Run it with:\n  "
        + " \\\n    ".join(
            [
                f"{runner} {out}",
                *(f"--plugin {path}" for path in [*shipped, plugin]),
            ]
        )
    )
    print(
        "--validate does not prepare the models; errors of memory budgets and capacity "
        "appear only in the run."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
