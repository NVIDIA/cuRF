#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Create a plug-in project from a template of the curf-plugin skill, or repair one.

Usage:
  new_project.py --track TRACK --type-name acme.scattering.clutter_patch \
      --description "Clutter patch from the ACME model." --dest /abs/path/clutter-patch
  new_project.py --repair /abs/path/clutter-patch

TRACK is scatterer-host (the default), scatterer-kernel or receiver-sample.

The new project builds and passes every check as it is, with the template's
placeholder model. Nothing outside --dest is written. It prints the files that
are yours to write; every other file must stay as it is.

--repair puts back every file of a project that must not be edited, from the
template. Your own files, original/, check/tolerances.yaml and build/ are not
touched.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import _common as common
import _project as project_files


def repair(path):
    """Restore the locked files of the project at `path`."""
    try:
        project = common.load_project(path)
        restored = project_files.restore(project)
    except common.StepError as failure:
        common.fail(str(failure))
    if restored:
        print("restored from the template:\n  " + "\n  ".join(restored))
    else:
        print("nothing to restore: every locked file matches the template")
    print(
        "your files (write these whole):\n  "
        + "\n  ".join(project_files.USER_FILES[project["track"]])
    )
    return 0


def main():
    """Copy the template to --dest and set its names, or repair a project."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--track", choices=sorted(project_files.TRACK_LAYERS), default="scatterer-host"
    )
    parser.add_argument(
        "--type-name", help="model type name used in pipeline files, e.g. acme.scattering.patch"
    )
    parser.add_argument(
        "--description", default=None, help="one sentence shown by curf-run --describe"
    )
    parser.add_argument("--dest", help="absolute path of the new project")
    parser.add_argument(
        "--repair", metavar="PROJECT", help="restore the files of PROJECT that must not be edited"
    )
    args = parser.parse_args()
    if args.repair:
        return repair(args.repair)
    if not args.type_name or not args.dest:
        parser.error("--type-name and --dest are required")

    name = args.type_name
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+", name):
        common.fail(
            "--type-name must be dot-separated words of letters, digits and '_', "
            "such as acme.scattering.clutter_patch"
        )
    if name.split(".")[0] in ("curf", "template", "example"):
        common.fail("--type-name must start with your own prefix, not curf, template or example")
    description = args.description or f"{name}: a user model."
    if '"' in description or "\\" in description or "\n" in description:
        common.fail("--description must be one line without quotes or backslashes")

    dest = Path(args.dest)
    problems = common.path_problems(dest.parent / dest.name)
    if problems:
        common.fail(
            "the plug-in loader would refuse a plug-in built here:\n  "
            + "\n  ".join(problems)
            + "\nChoose a directory that only you can write and that is not reached "
            "through a symbolic link."
        )
    if dest.exists() and any(dest.iterdir()):
        common.fail(f"{dest} exists and is not empty")

    identifier = re.sub(r"[^A-Za-z0-9]", "_", name)
    names = {
        "type_name": name,
        "target": f"{identifier}_plugin",
        "identifier": identifier,
        "description": description,
    }
    try:
        files = project_files.template_files(args.track, names)
    except common.StepError as failure:
        common.fail(str(failure))
    for path, data in files.items():
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (dest / common.PROJECT_FILE).write_text(
        json.dumps(
            {
                "track": args.track,
                "type_name": name,
                "description": description,
                "target": names["target"],
                "library": f"lib{names['target']}.so",
            },
            indent=2,
        )
        + "\n"
    )

    print(f"created {dest}")
    print(f"  model type name : {name}")
    print(
        f"  plug-in library : build/install/lib/curf/plugins/lib{names['target']}.so "
        "(after build.py)"
    )
    print(
        "Your files (write these whole; they hold the template's placeholder now):\n  "
        + "\n  ".join(project_files.USER_FILES[args.track])
    )
    print("Also yours: anything in original/. The user's: check/tolerances.yaml.")
    print(
        "If the original code is C++: write original/cpp_harness/harness.cpp in place "
        "of original/call_original.py, and put\n  bash original/cpp_harness/run.sh\n"
        "in check/harness.txt."
    )
    print("Every other file must stay as it is.")
    print("Next: build.py, original/harness.py and check.py on the unchanged project.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
