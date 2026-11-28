# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session hooks shared by every Python test under tests/.

Pipeline runs write beneath the examples' data/output directories and can take tens of
gigabytes per session. When every test of the session passed, the run directories that
curf_pipeline.fresh_directory created are removed. After a failure they stay for
inspection; set CURF_KEEP_RUNS=1 to keep them after a passing session too.
"""

import os
import sys


def pytest_sessionfinish(session, exitstatus):
    """Remove the session's pipeline runs when it passed, unless CURF_KEEP_RUNS is set."""
    pipeline = sys.modules.get("curf_pipeline")
    if pipeline is None or exitstatus != 0 or os.environ.get("CURF_KEEP_RUNS"):
        return
    pipeline.remove_runs()
