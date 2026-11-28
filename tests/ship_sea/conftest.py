# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the ship-sea pipeline tests: the physics pipeline fixtures, reused.

The ship-sea tests run curf-run like tests/physics_pipeline and reuse its
helpers (complex_scene_variants, test_sar, test_ship_motion). This file loads that
directory's conftest by path and re-exports its names (run_pipeline,
rejected_pipeline, Run, _runner_and_plugins, ...), so pytest registers the same
fixtures here under either import mode. CURF_SDK names the installed SDK
(ctest sets it).
"""

import importlib.util
import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[1]
for _directory in (_TESTS.parent / "examples" / "common" / "pipeline", _TESTS / "physics_pipeline"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

_SPEC = importlib.util.spec_from_file_location(
    "curf_physics_pipeline_conftest", _TESTS / "physics_pipeline" / "conftest.py"
)
_PHYSICS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PHYSICS)

globals().update(
    {name: value for name, value in vars(_PHYSICS).items() if not name.startswith("__")}
)
