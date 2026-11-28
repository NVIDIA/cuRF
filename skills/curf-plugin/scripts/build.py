#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a plug-in project: the plug-in against the installed SDK, and the check tool.

Usage: build.py --project <project> [--sdk <prefix>] [--deps <prefix>]

Everything is written beneath <project>/build:
  build/install/lib/curf/plugins/<library>   the plug-in
  build/model_dump/model_dump                   the model alone, for check.py
  build/logs/*.log                              the full output of each step
A failed step prints where to look, then the end of its log, and exits 1.
"""

import argparse
import os
import re
import shutil
import sys

import _common as common
import _project as project_files

# GCC writes file:line:col: error: text; nvcc writes file(line): error: text.
ERROR = re.compile(
    r"^(?P<file>[^\s:(]+)(?::(?P<line>\d+):(?:\d+:)?|\((?P<nvcc_line>\d+)\):)"
    r" (?:fatal )?error(?: #\d+-D)?: (?P<text>.*)$"
)
HOST_CALL = "__host__ function"
# What a compile error inside a locked file usually means.
GENERATED_FROM_PARAMETERS = (
    "parameters.hpp",
    "plugin_params.hpp",
    "case_reader.hpp",
    "dump_support.hpp",
)


def where_to_look(project, log):
    """Advice for a failed compile: which of the agent's files to open, from the log's errors."""
    root = project["root"]
    yours = project_files.USER_FILES[project["track"]]
    errors = []
    for line in log.read_text(errors="replace").splitlines():
        match = ERROR.match(line.strip())
        if match:
            errors.append(match)
    if not errors:
        return ""
    in_yours, in_locked = [], []
    for match in errors:
        path = match["file"]
        try:
            relative = os.path.relpath(os.path.realpath(path), root)
        except ValueError:
            relative = path
        entry = f"{relative}:{match['line'] or match['nvcc_line']}: {match['text']}"
        (in_yours if relative in yours or relative.startswith("original/") else in_locked).append(
            (relative, entry)
        )
    lines = ["WHERE TO LOOK"]
    if in_yours:
        lines.append("The compiler reports errors in your files. Fix the first one first:")
        lines += [f"  {entry}" for _, entry in in_yours[:4]]
        if any(HOST_CALL in entry for _, entry in in_yours):
            lines.append(
                "Code that runs on the GPU calls a function that exists only on the host. "
                "std::min, std::max, std::clamp, std::abs and most of the C++ standard "
                "library are host-only. Use the C math functions instead: fmin, fmax, "
                "fabs, round, floor, sqrt, cos, sin, exp, tanh, atan2 (or their float "
                "forms with an f suffix), and plain comparisons for integers."
            )
        if any(relative == "src/parameters.def" for relative, _ in in_yours):
            lines.append(
                "For src/parameters.def the message is often indirect. Check that line "
                'against the form PARAM(kind, name, dimension, "description", default, '
                "minimum, maximum): the kind is real, integer or text; all seven fields are "
                "there; the name is not a C++ keyword, not used twice, and not 'seed' or "
                "'max_scatterers', which already exist."
            )
    locked_names = {os.path.basename(relative) for relative, _ in in_locked}
    if in_locked and not in_yours:
        lines.append("The compiler reports errors only in files you must not edit:")
        lines += [f"  {entry}" for _, entry in in_locked[:3]]
        if locked_names & set(GENERATED_FROM_PARAMETERS):
            lines.append(
                "Those files are generated from src/parameters.def, so the cause is a PARAM "
                "line there: a wrong kind (use real, integer or text), a missing comma or "
                "quote, seven fields not given, a name that is a C++ keyword or is used "
                "twice, or 'seed' or 'max_scatterers' listed although they already exist."
            )
        else:
            lines.append(
                "The cause is in one of your files: a function that model.hpp declares is "
                "missing or has other arguments, or a type has another name. Compare your "
                "source with the declarations in src/model.hpp."
            )
    elif in_locked:
        lines.append("(Errors in files you must not edit follow from those and will go away.)")
    lines.append("Do not edit any other file. Your files are: " + ", ".join(yours))
    return "\n".join(lines)


def run_step(project, command, log, env):
    """Run one build step; on failure print where to look before the log's tail."""
    try:
        common.run_logged(command, log, env=env)
    except common.StepError as failure:
        advice = where_to_look(project, log)
        raise common.StepError((advice + "\n\n" if advice else "") + str(failure)) from None


def main():
    """Configure, build and install the plug-in, then build the check tool."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--sdk", default=None)
    parser.add_argument(
        "--deps", default=None, help="prefix of CCCL and MatX when they are not in the SDK prefix"
    )
    args = parser.parse_args()
    try:
        project = common.load_project(args.project)
        sdk = common.find_sdk(args.sdk)
        deps = common.find_deps(args.deps)
        root = project["root"]
        problems = common.path_problems(root)
        if problems:
            raise common.StepError(
                "the plug-in loader would refuse this project's plug-in:\n  "
                + "\n  ".join(problems)
            )
        project_files.require_intact(project)
        cmake = common.tool("cmake")
        build, logs = root / "build", root / "build/logs"

        env = dict(os.environ)
        prefixes = [str(sdk), *(str(path) for path in deps)]
        if env.get("CMAKE_PREFIX_PATH"):
            prefixes.append(env["CMAKE_PREFIX_PATH"])
        env["CMAKE_PREFIX_PATH"] = ":".join(prefixes)
        generator = ["-G", "Ninja"] if shutil.which("ninja") else []
        # The SDK is built with GCC 13; use it when it is installed under that name.
        compiler = shutil.which("g++-13")
        compilers = [f"-DCMAKE_CXX_COMPILER={compiler}"] if compiler else []
        cuda_host = [f"-DCMAKE_CUDA_HOST_COMPILER={compiler}"] if compiler else []

        print("building the plug-in ...", flush=True)
        run_step(
            project,
            [
                cmake,
                "-S",
                str(root),
                "-B",
                str(build / "plugin"),
                *generator,
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_INSTALL_PREFIX={build / 'install'}",
                *compilers,
                *cuda_host,
            ],
            logs / "plugin-configure.log",
            env,
        )
        run_step(
            project,
            [cmake, "--build", str(build / "plugin"), "--parallel", "8"],
            logs / "plugin-build.log",
            env,
        )
        run_step(
            project, [cmake, "--install", str(build / "plugin")], logs / "plugin-install.log", env
        )
        plugin = common.installed_plugin(project)

        print("building the check tool ...", flush=True)
        run_step(
            project,
            [
                cmake,
                "-S",
                str(root / "tests"),
                "-B",
                str(build / "model_dump"),
                *generator,
                "-DCMAKE_BUILD_TYPE=Release",
                *compilers,
                *cuda_host,
            ],
            logs / "model_dump-configure.log",
            env,
        )
        run_step(
            project,
            [cmake, "--build", str(build / "model_dump"), "--parallel", "8"],
            logs / "model_dump-build.log",
            env,
        )
    except common.StepError as failure:
        common.fail(str(failure))
    print(f"BUILD PASSED\n  plug-in: {plugin}\nNext: check.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
