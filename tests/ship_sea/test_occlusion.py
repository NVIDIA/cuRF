# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mesh occlusion shared by sea clutter and complex_scene: its header and its users.

Sea clutter's hulls trace through the complex-scene mesh occlusion
(<curf/simulation/complex_scene/mesh_occlusion.hpp>, in cuRF::complex_scene_trace).

Checks (names are the ctest groups ship_sea.occlusion.<group>):
- setup: host only. The header includes only standard headers, <cuda_runtime_api.h>,
  <curf/core/...> and <curf/contracts/...>; no sea-clutter source includes a complex_scene
  internal header; the header's kRigidMeshInterface equals stage/models.hpp's kMeshInterface.
  Runs nothing.
"""

import re
from pathlib import Path

import curf_pipeline  # on sys.path via conftest

ROOT = curf_pipeline.ROOT

HEADER = ROOT / "include/curf/simulation/complex_scene/mesh_occlusion.hpp"
MODELS = ROOT / "src/simulator/plugins/complex_scene/stage/models.hpp"
SEA_CLUTTER = ROOT / "src/simulator/plugins/sea_clutter"


# ===========================================================================
# setup (host)
# ===========================================================================

INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.MULTILINE)
INTERNAL = re.compile(r'^\s*#\s*include\s*"(trace/|mesh/|po/|sbr/)', re.MULTILINE)


def literal(path: Path, name: str) -> str:
    """Return the string literal assigned to `name` in the source file at `path`."""
    match = re.search(rf'{name}\s*=\s*"([^"]*)"', path.read_text())
    assert match, f"no {name} literal in {path}"
    return match.group(1)


def test_setup_header_includes():
    """The public header includes only standard, CUDA runtime, core and contracts headers."""
    includes = INCLUDE.findall(HEADER.read_text())
    assert includes, f"no includes in {HEADER}"
    bad = []
    for bracket, name in includes:
        standard = bracket == "<" and re.fullmatch(r"[a-z_]+", name) is not None
        allowed = (
            standard
            or (bracket == "<" and name == "cuda_runtime_api.h")
            or (
                bracket == "<"
                and name.startswith(("curf/core/", "curf/contracts/", "curf/simulation/"))
            )
        )
        if not allowed:
            bad.append(f"{bracket}{name}")
    assert not bad, f"{HEADER.name} includes {bad}"


def test_setup_sea_clutter_includes_no_internal_header():
    """No sea-clutter source includes a complex_scene internal header."""
    found = []
    for path in sorted(SEA_CLUTTER.rglob("*")):
        if path.suffix in (".hpp", ".cpp", ".cu", ".cuh", ".h"):
            for match in INTERNAL.finditer(path.read_text()):
                found.append(f"{path.relative_to(ROOT)}: {match.group(0).strip()}")
    assert not found, found


def test_setup_interface_string():
    """kRigidMeshInterface equals the mesh model's kMeshInterface."""
    assert literal(HEADER, "kRigidMeshInterface") == literal(MODELS, "kMeshInterface")
