# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a plug-in project is made of: the files the agent owns and the files it must not edit.

A project is the template files of its track. A few are the agent's to write
whole (USER_FILES); `original/` is free; `build/` and the reference file are
generated; `check/tolerances.yaml` is the user's. Every other template file is
locked: check.py and build.py refuse a project in which one differs, and
new_project.py --repair restores them.
"""

import time

import _common as common

# The template folders a track's project is assembled from, in copy order.
TRACK_LAYERS = {
    "scatterer-host": ["common", "scatterer-common", "scatterer-host"],
    "scatterer-kernel": ["common", "scatterer-common", "scatterer-kernel"],
    "receiver-sample": ["common", "receiver-sample"],
}
# The files the agent writes, whole. Paths are relative to the project.
USER_FILES = {
    "scatterer-host": [
        "src/parameters.def",
        "src/state.hpp",
        "src/model.cpp",
        "original/call_original.py",
        "check/case.yaml",
        "check/harness.txt",
        "cmake/user_sources.cmake",
        "README.md",
    ],
    "scatterer-kernel": [
        "src/parameters.def",
        "src/state.hpp",
        "src/model.cu",
        "original/call_original.py",
        "check/case.yaml",
        "check/harness.txt",
        "cmake/user_sources.cmake",
        "README.md",
    ],
    "receiver-sample": [
        "src/parameters.def",
        "src/effect.hpp",
        "src/model.cpp",
        "original/call_original.py",
        "check/case.yaml",
        "check/signal.yaml",
        "check/harness.txt",
        "cmake/user_sources.cmake",
        "README.md",
    ],
}
# Template files that are neither the agent's nor locked.
USER_OWNED = ("check/tolerances.yaml",)
FREE_PREFIXES = ("original/", "build/")
GAPS_FILE = "gaps.md"
GAPS_MARKER = "<!-- TRACK GAPS -->\n"

TEMPLATE_TYPE = "template.scattering.host_points"
TEMPLATE_PLUGIN = "template.scatterer"
TEMPLATE_TARGET = "template_scatterer_plugin"
TEMPLATE_PROJECT = "template_scatterer"
TEMPLATE_DESCRIPTION = "Scatterers from the model in model.hpp."


def template_files(track, names):
    """Every file of a track's template as {relative path: bytes}, with the project's names.

    `names` holds type_name, target, identifier and description.
    """
    files = {}
    for layer in TRACK_LAYERS[track]:
        root = common.SKILL / "templates" / layer
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    gaps = files.pop(GAPS_FILE, b"").decode()
    if "README.md" in files:
        files["README.md"] = files["README.md"].decode().replace(GAPS_MARKER, gaps).encode()
    replacements = {
        "CMakeLists.txt": [
            (TEMPLATE_TARGET, names["target"]),
            (TEMPLATE_PROJECT, names["identifier"]),
            (TEMPLATE_PLUGIN, names["type_name"]),
        ],
        "src/names.hpp": [
            (TEMPLATE_TYPE, names["type_name"]),
            (TEMPLATE_DESCRIPTION, names["description"]),
        ],
    }
    for path, pairs in replacements.items():
        text = files[path].decode()
        for old, new in pairs:
            if old not in text:
                raise common.StepError(f"template file {path} has no '{old}'")
            text = text.replace(old, new)
        files[path] = text.encode()
    # The fixed check inputs are generated, not stored in the template.
    if track.startswith("receiver"):
        samples, layout = common.receiver_fixture()
        files["check/input.c64"] = samples.astype("<c8").tobytes()
        files["check/input.txt"] = common.layout_text(layout).encode()
    else:
        files["check/transmissions.csv"] = common.transmissions_csv().encode()
    return files


def locked_files(track, names):
    """The template files of a track that a project must keep as they are."""
    return {
        path: data
        for path, data in template_files(track, names).items()
        if path not in USER_FILES[track]
        and path not in USER_OWNED
        and not path.startswith(FREE_PREFIXES)
    }


def names_of(project):
    """The names a project was created with."""
    identifier = project["target"].removesuffix("_plugin")
    return {
        "type_name": project["type_name"],
        "target": project["target"],
        "identifier": identifier,
        "description": project.get("description", f"{project['type_name']}: a user model."),
    }


def locked_problems(project):
    """Locked files of a project that are missing or changed, as relative paths."""
    root = project["root"]
    changed = []
    for path, data in locked_files(project["track"], names_of(project)).items():
        target = root / path
        if not target.is_file() or target.read_bytes() != data:
            changed.append(path)
    return changed


def require_intact(project):
    """Raise StepError naming the locked files that were changed."""
    changed = locked_problems(project)
    if changed:
        raise common.StepError(
            "these files must not be edited and differ from the template:\n  "
            + "\n  ".join(changed)
            + "\nRestore them with:\n  python3 "
            + str(common.SKILL / "scripts/new_project.py")
            + f" --repair {root_of(project)}\nThen make your change in one of your own files:\n  "
            + "\n  ".join(USER_FILES[project["track"]])
        )


def root_of(project):
    """The project directory as text."""
    return str(project["root"])


def restore(project):
    """Rewrite every changed locked file from the template; returns their paths."""
    root = project["root"]
    names = names_of(project)
    locked = locked_files(project["track"], names)
    changed = locked_problems(project)
    for path in changed:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(locked[path])
    return changed


def user_sources(project):
    """The agent's and the user's source files whose change requires a rebuild."""
    root = project["root"]
    files = [
        root / path for path in USER_FILES[project["track"]] if path.startswith(("src/", "cmake/"))
    ]
    files += [path for path in (root / "src").rglob("*") if path.is_file()]
    return sorted({path for path in files if path.is_file()})


def project_step(project):
    """The first check step: locked files intact, and the build newer than every source."""
    require_intact(project)
    root = project["root"]
    common.installed_plugin(project)
    # The library in the build tree, not the installed copy: installing rounds
    # the time down to a whole second, which can fall before the source's.
    library = root / "build/plugin" / project["library"]
    dump = root / "build/model_dump/model_dump"
    for path in (library, dump):
        if not path.is_file():
            raise common.StepError(f"{path} does not exist; run build.py first")
    built = min(library.stat().st_mtime, dump.stat().st_mtime)
    newer = [
        str(path.relative_to(root))
        for path in user_sources(project)
        if path.stat().st_mtime > built
    ]
    if newer:
        raise common.StepError(
            "these sources changed after the last build, so the plug-in is not what they "
            "say:\n  " + "\n  ".join(newer) + "\nRun build.py, then check.py again."
        )
    return {"plugin_built": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(built))}
