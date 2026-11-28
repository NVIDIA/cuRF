# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the physics pipeline tests.

Each test runs a canonical example pipeline through curf-run with --set
overrides that place a target at a known position, then compares the written
tensors with closed-form radar physics. CURF_SDK names the installed SDK
(ctest sets it); CURF_RUN plus ':'-separated CURF_PLUGINS also work.
CURF_EXAMPLE_PLUGINS names the installed out-of-tree example plug-in
directory for the tests that load it.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/common/pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "complex_scene"))  # complex_scene_*
sys.path.insert(0, str(Path(__file__).resolve().parent))  # radar_physics
import curf_pipeline as pipeline  # noqa: E402

ROOT = pipeline.ROOT

# The exit status when tests were collected and every one of them skipped. A CTest entry that
# can skip all its cases sets SKIP_RETURN_CODE 77, so CTest reports it as Skipped, not Passed.
ALL_SKIPPED_EXIT = 77


def pytest_sessionfinish(session, exitstatus):
    """Exit ALL_SKIPPED_EXIT instead of 0 when no collected test ran."""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if exitstatus != 0 or reporter is None or session.testscollected == 0:
        return
    outcomes = ("passed", "failed", "error", "xfailed", "xpassed")
    ran = sum(len(reporter.stats.get(key, ())) for key in outcomes)
    if ran == 0 and reporter.stats.get("skipped"):
        session.exitstatus = ALL_SKIPPED_EXIT


def _runner_and_plugins():
    if "CURF_SDK" in os.environ:
        sdk = Path(os.environ["CURF_SDK"])
        return sdk / "bin/curf-run", pipeline.plugins_from_sdk(sdk)
    runner = os.environ.get("CURF_RUN")
    plugins = os.environ.get("CURF_PLUGINS", "")
    if not runner:
        pytest.skip("set CURF_RUN and CURF_PLUGINS, or CURF_SDK")
    return Path(runner), [Path(p) for p in plugins.split(":") if p]


class Run:
    """One finished pipeline run and the tensors it wrote."""

    def __init__(self, directory):
        self.directory = directory

    def files(self, pattern):
        """Every written file matching a glob, across all writer outputs, sorted."""
        return sorted(self.directory.glob(f"out*/**/{pattern}"))

    def tensor(self, pattern):
        """The single tensor matching `pattern`, as a flat numpy array."""
        matches = self.files(pattern)
        assert len(matches) == 1, f"expected one file for {pattern}, found {matches}"
        return pipeline.tensor(matches[0])

    def blocks(self, field):
        """Per-block tensors named block-<n>-<field>, in block order."""
        found = {}
        for path in self.files(f"block-*-{field}"):
            index = int(path.name.split("-")[1])
            found[index] = pipeline.tensor(path)
        return [found[index] for index in sorted(found)]


@pytest.fixture(scope="session")
def run_pipeline():
    """Run a config or scenario with overrides and any extra plug-ins; returns a Run.

    A scenario writes beneath out/out0 (its writers use subdirectories).
    Fails with the stderr tail.
    """
    runner, plugins = _runner_and_plugins()

    def execute(config, name, overrides=(), extra_plugins=()):
        config = ROOT / config
        out = pipeline.fresh_directory(config, "physics", name)
        if "scenario" in (pipeline.load_yaml(config).get("curf") or {}):
            overrides = [*overrides, f"output.dir={out}/out0"]
        code = pipeline.run(runner, [*plugins, *extra_plugins], config, out, overrides)
        if code != 0:
            tail = (out / "stderr.log").read_text()[-2000:]
            tail += (out / "stdout.log").read_text()[-2000:]
            pytest.fail(f"curf-run exited {code} for {name}:\n{tail}")
        return Run(out)

    return execute


@pytest.fixture(scope="session")
def rejected_pipeline():
    """Run a config that must fail; returns its stderr. Fails if the run succeeds."""
    runner, plugins = _runner_and_plugins()

    def execute(config, name, overrides=(), extra_plugins=()):
        config = ROOT / config
        out = pipeline.fresh_directory(config, "physics", name)
        code = pipeline.run(runner, [*plugins, *extra_plugins], config, out, overrides)
        if code == 0:
            pytest.fail(f"curf-run accepted {name}")
        return (out / "stderr.log").read_text()

    return execute


@pytest.fixture(scope="module")
def run_refused():
    """Run a config expected to fail; returns (exit code, diagnostics, Run).

    Unlike run_pipeline, a non-zero exit is the expected outcome here. The
    diagnostics are stderr without the runner's JSON report lines.
    """
    runner, plugins = _runner_and_plugins()

    def execute(config: str, name: str):
        out = pipeline.fresh_directory(ROOT / config, "physics", name)
        code = pipeline.run(runner, plugins, ROOT / config, out)
        lines = (out / "stderr.log").read_text().splitlines()
        diagnostics = "\n".join(line for line in lines if not line.lstrip().startswith("{"))
        return code, diagnostics, Run(out)

    return execute


def example_plugin() -> Path:
    """The installed example radar-effects plug-in; ctest builds it out of tree first."""
    directory = os.environ.get("CURF_EXAMPLE_PLUGINS")
    if not directory:
        pytest.skip("set CURF_EXAMPLE_PLUGINS to the example plugin directory")
    plugin = Path(directory) / "libradar_effects_plugin.so"
    assert plugin.exists(), f"example plugin is not installed: {plugin}"
    return plugin


@pytest.fixture(scope="session")
def run_with_example(run_pipeline):
    """run_pipeline with the example plug-in loaded next to the SDK's plug-ins."""
    plugin = example_plugin()

    def execute(config, name, overrides):
        return run_pipeline(config, name, overrides, extra_plugins=[plugin])

    return execute


@pytest.fixture(scope="session")
def rejected_with_example(rejected_pipeline):
    """rejected_pipeline with the example plug-in loaded next to the SDK's plug-ins."""
    plugin = example_plugin()

    def execute(config, name, overrides=()):
        return rejected_pipeline(config, name, overrides, extra_plugins=[plugin])

    return execute
