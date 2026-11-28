#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check a scatterer plug-in project against the original code.

Usage: check.py --project <project> [--sdk <prefix>] [--step STEP]

Steps, in order (--step runs one; the default runs all and stops at the first failure):
  reference  check/reference.csv exists, is well formed and newer than check/case.yaml
  model      the model alone (build/model_dump) matches the reference
  describe   curf-run --describe shows the type with every parameter of the case
  iq         the plug-in runs in the base pipeline and its raw IQ equals that of the
             shipped point mechanism fed the same scatterers

Tolerances come from check/tolerances.yaml, which only the user may change.
A step that fails three times in a row prints STOP: report to the user then,
with the output of this script, and make no further edits.
Results are written to build/check/result.json.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import _common as common
import _project as project_files
import numpy as np
from _receiver import ReceiverCheck

STEPS = ("project", "reference", "model", "describe", "iq")
SPEED_OF_LIGHT = 299792458.0
MAX_ATTEMPTS = 3
# Limits of the base pipeline (base/pipeline.yaml).
MAX_RANGE_M = 5000.0  # echoes must return before the next pulse (PRI 50 microseconds)
MAX_SAMPLES = 65536
MAX_IQ_SCATTERERS = 4096
STATISTICAL_MINIMUM = 100


# --------------------------------------------------------------------------
# Scatterer tables
# --------------------------------------------------------------------------


def read_scatterers(path, transmissions):
    """A scatterer CSV as position [T, C, 3], velocity [T, C, 3] and complex amplitude [T, C]."""
    path = Path(path)
    if not path.is_file():
        raise common.StepError(f"{path} does not exist")
    with path.open() as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header != common.SCATTERER_COLUMNS:
            raise common.StepError(
                f"{path}: the first line must be\n  {','.join(common.SCATTERER_COLUMNS)}"
            )
        rows = [row for row in reader if row]
    try:
        table = np.array([[float(cell) for cell in row] for row in rows], dtype=np.float64)
    except ValueError as error:
        raise common.StepError(f"{path}: a cell is not a number ({error})") from None
    if table.size == 0:
        raise common.StepError(f"{path} has no scatterers; the check needs at least one")
    if table.shape[1] != len(common.SCATTERER_COLUMNS):
        raise common.StepError(f"{path}: every row needs {len(common.SCATTERER_COLUMNS)} columns")
    if not np.all(np.isfinite(table)):
        raise common.StepError(
            f"{path} holds a value that is not finite: a row that was never written, or a "
            "division by zero"
        )
    count = len(table) // transmissions
    expected_t = np.repeat(np.arange(transmissions), count)
    expected_i = np.tile(np.arange(count), transmissions)
    if (
        count * transmissions != len(table)
        or not np.array_equal(table[:, 0], expected_t)
        or not np.array_equal(table[:, 1], expected_i)
    ):
        raise common.StepError(
            f"{path}: expected {transmissions} transmissions (0 to {transmissions - 1}), each "
            "with the same scatterers numbered from 0, in order: all of transmission 0, then "
            "all of transmission 1, and so on"
        )
    table = table.reshape(transmissions, count, -1)
    return table[:, :, 2:5], table[:, :, 5:8], table[:, :, 8] + 1j * table[:, :, 9]


def hints(reference, port):
    """Likely causes of a mismatch, from the pattern of the differences."""
    (ref_p, _, ref_a), (port_p, _, port_a) = reference, port
    found = []
    offset = port_p - ref_p
    spread = np.ptp(offset.reshape(-1, 3), axis=0)
    scale = max(1.0, float(np.max(np.abs(ref_p))))
    if np.max(np.abs(offset)) > 1e-6 * scale and np.all(spread < 1e-9 * scale):
        found.append(
            "every position differs by the same vector "
            f"{offset.reshape(-1, 3)[0].tolist()}: a frame origin (scene frame against "
            "a platform or local frame)."
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = (port_p / ref_p)[np.abs(ref_p) > 1e-6 * scale]
    if ratios.size and np.ptp(ratios) < 1e-9 and abs(float(ratios.flat[0]) - 1.0) > 1e-6:
        found.append(
            f"every position is {float(ratios.flat[0]):.6g} times the reference: a "
            "unit (m, km, ft) or a missing scale factor."
        )
    if np.allclose(np.abs(port_p), np.abs(ref_p), rtol=1e-9, atol=1e-9) and not np.allclose(
        port_p, ref_p, rtol=1e-9, atol=1e-9
    ):
        found.append(
            "positions match up to sign: an axis direction (for example z up "
            "against z down, or a left-handed frame)."
        )
    ref_m, port_m = np.abs(ref_a), np.abs(port_a)
    if not np.allclose(port_m, ref_m, rtol=1e-6, atol=0):
        if np.allclose(port_m, ref_m**2, rtol=1e-6, atol=0):
            found.append(
                "|amplitude| is the reference squared: the port returns RCS in m^2; "
                "the amplitude is its square root."
            )
        elif np.allclose(port_m**2, ref_m, rtol=1e-6, atol=0):
            found.append(
                "|amplitude| is the square root of the reference: the reference "
                "holds RCS in m^2 where it should hold sqrt(RCS)."
            )
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = (port_m / ref_m)[ref_m > 0]
            if gain.size and np.ptp(gain) < 1e-6 * float(np.max(gain)):
                found.append(
                    f"every |amplitude| is {float(gain.flat[0]):.6g} times the "
                    "reference: a constant factor (dB against linear, power against "
                    "voltage, a 4 pi or wavelength term)."
                )
    elif np.allclose(port_a, np.conj(ref_a), rtol=1e-6, atol=1e-12) and not np.allclose(
        port_a, ref_a, rtol=1e-6, atol=1e-12
    ):
        found.append("amplitudes are complex conjugates: the sign of the phase.")
    elif not np.allclose(port_a, ref_a, rtol=1e-6, atol=1e-12):
        found.append(
            "|amplitude| matches but the phase does not: the random numbers differ "
            "(seed, generator, or the order of the draws), or a phase term is missing."
        )
    if np.allclose(port_p[0], ref_p[0], rtol=1e-9, atol=1e-9) and not np.allclose(
        port_p, ref_p, rtol=1e-9, atol=1e-9
    ):
        found.append(
            "the first transmission matches and later ones do not: the time "
            "dependence (time since the block epoch, velocity, or the platform motion)."
        )
    return found


def compare_exact(reference, port, tolerances):
    """Scatterer-by-scatterer comparison; returns the measured differences."""
    (ref_p, ref_v, ref_a), (port_p, port_v, port_a) = reference, port
    if ref_p.shape != port_p.shape:
        raise common.StepError(
            f"the reference has {ref_p.shape[1]} scatterers per transmission and the port "
            f"{port_p.shape[1]}"
        )
    peak = float(np.max(np.abs(ref_a)))
    measured = {
        "position_m": float(np.max(np.abs(port_p - ref_p))),
        "velocity_m_s": float(np.max(np.abs(port_v - ref_v))),
        "amplitude_relative": float(np.max(np.abs(port_a - ref_a)) / peak)
        if peak > 0
        else float(np.max(np.abs(port_a))),
    }
    failed = [name for name, value in measured.items() if value > float(tolerances[name])]
    if failed:
        lines = [
            f"  {name}: measured {measured[name]:.3e}, allowed {float(tolerances[name]):.3e}"
            for name in failed
        ]
        difference = np.abs(port_p - ref_p).max(axis=2) + np.abs(port_a - ref_a)
        t, i = np.unravel_index(int(np.argmax(difference)), difference.shape)
        lines.append(f"  worst row: transmission {t}, scatterer {i}")
        lines.append(f"    reference position {ref_p[t, i].tolist()} amplitude {ref_a[t, i]}")
        lines.append(f"    port      position {port_p[t, i].tolist()} amplitude {port_a[t, i]}")
        causes = hints(reference, port)
        if causes:
            lines.append("  likely cause:")
            lines += [f"    - {cause}" for cause in causes]
        raise common.StepError("the model does not match the original code:\n" + "\n".join(lines))
    return measured


def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic."""
    a, b = np.sort(a), np.sort(b)
    both = np.concatenate([a, b])
    return float(
        np.max(
            np.abs(
                np.searchsorted(a, both, side="right") / a.size
                - np.searchsorted(b, both, side="right") / b.size
            )
        )
    )


RANDOM_QUANTITIES = ("position", "velocity", "magnitude", "phase")


def compare_statistical(reference, port, tolerances):
    """Comparison for models whose random numbers differ from the original's.

    The quantities named in the tolerances' random_quantities are compared by
    distribution (two-sample Kolmogorov-Smirnov at the first and last
    transmission); the others scatterer by scatterer, as in an exact comparison.
    """
    (ref_p, ref_v, ref_a), (port_p, port_v, port_a) = reference, port
    random = tolerances.get("random_quantities") or []
    unknown = [name for name in random if name not in RANDOM_QUANTITIES]
    if not random or unknown:
        raise common.StepError(
            "check/tolerances.yaml: with comparison: statistical, random_quantities must list "
            "the quantities the model draws at random, from: "
            + ", ".join(RANDOM_QUANTITIES)
            + ". The other quantities are still compared scatterer by scatterer. Only the user "
            "may edit that file: ask them which quantities are random."
        )
    n, m = ref_p.shape[1], port_p.shape[1]
    if min(n, m) < STATISTICAL_MINIMUM:
        raise common.StepError(
            f"a statistical comparison needs at least {STATISTICAL_MINIMUM} scatterers per "
            f"transmission (reference {n}, port {m}); enlarge the check case"
        )
    exact = [name for name in RANDOM_QUANTITIES if name not in random]
    if n != m and (exact or abs(n - m) > 0.1 * n):
        raise common.StepError(
            f"the reference has {n} scatterers per transmission and the port {m}"
            + ("" if exact else ": more than 10 % apart")
        )

    measured, lines = {}, []

    def check_exact(name, value, allowed):
        measured[name] = float(value)
        if value > allowed:
            lines.append(f"  {name}: measured {value:.3e}, allowed {allowed:.3e}")

    if "position" in exact:
        check_exact("position_m", np.max(np.abs(port_p - ref_p)), float(tolerances["position_m"]))
    if "velocity" in exact:
        check_exact(
            "velocity_m_s", np.max(np.abs(port_v - ref_v)), float(tolerances["velocity_m_s"])
        )
    peak = float(np.max(np.abs(ref_a)))
    if "magnitude" in exact:
        difference = np.max(np.abs(np.abs(port_a) - np.abs(ref_a)))
        check_exact(
            "magnitude_relative",
            difference / peak if peak > 0 else difference,
            float(tolerances["amplitude_relative"]),
        )
    if "phase" in exact:
        both = (np.abs(ref_a) > 0) & (np.abs(port_a) > 0)
        difference = np.abs(port_a[both] / np.abs(port_a[both]) - ref_a[both] / np.abs(ref_a[both]))
        check_exact(
            "phase_rad",
            np.max(difference) if difference.size else 0.0,
            float(tolerances["amplitude_relative"]),
        )
    if lines:
        lines.insert(0, "these quantities are not random and must match scatterer by scatterer:")
        causes = hints(reference, port) if "position" in exact else []
        if causes:
            lines.append("  likely cause:")
            lines += [f"    - {cause}" for cause in causes]
        raise common.StepError("the model does not match the original code:\n" + "\n".join(lines))

    allowed = float(tolerances["ks_factor"]) * np.sqrt((n + m) / (n * m))
    failed = {}
    for t in (0, ref_p.shape[0] - 1):
        quantities = {}
        if "position" in random:
            for axis, label in enumerate(("x_m", "y_m", "z_m")):
                quantities[label] = (ref_p[t, :, axis], port_p[t, :, axis])
        if "velocity" in random:
            quantities["speed_m_s"] = (
                np.linalg.norm(ref_v[t], axis=1),
                np.linalg.norm(port_v[t], axis=1),
            )
        if "magnitude" in random:
            quantities["magnitude"] = (np.abs(ref_a[t]), np.abs(port_a[t]))
        if "phase" in random:
            quantities["phase_rad"] = (np.angle(ref_a[t]), np.angle(port_a[t]))
        for name, (first, second) in quantities.items():
            value = ks_statistic(first, second)
            measured[f"ks_{name}@transmission{t}"] = value
            if value > allowed:
                failed[f"{name} at transmission {t}"] = value
    if failed:
        lines = [
            f"  {name}: KS statistic {value:.4f}, allowed {allowed:.4f}"
            for name, value in failed.items()
        ]
        raise common.StepError(
            "the model's distributions do not match the original code's:\n" + "\n".join(lines)
        )
    measured["ks_allowed"] = float(allowed)
    measured["compared_by_distribution"] = list(random)
    return measured


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------


class Check:
    """One check run on a project."""

    def __init__(self, project, sdk):
        self.project = project
        self.root = project["root"]
        self.sdk = sdk
        self.out = self.root / "build/check"
        self.out.mkdir(parents=True, exist_ok=True)
        self.case_file = self.root / "check/case.yaml"
        self.case = common.read_case(self.case_file)
        self.tolerances = common.load_yaml(self.root / "check/tolerances.yaml")
        self.transmissions = common.base_transmissions()
        self.reference = None
        self.port = None

    def step_project(self):
        """No locked file was edited, and the build is newer than every source."""
        return project_files.project_step(self.project)

    def step_reference(self):
        """The reference file is present, well formed and current."""
        expected = common.transmissions_csv()
        if (self.root / "check/transmissions.csv").read_text() != expected:
            raise common.StepError(
                "check/transmissions.csv was changed. It is the base pipeline's "
                "transmissions and must stay as new_project.py wrote it."
            )
        if "max_scatterers" not in self.case:
            raise common.StepError("check/case.yaml has no max_scatterers")
        reference = self.root / "check/reference.csv"
        if not reference.is_file():
            raise common.StepError(
                "check/reference.csv does not exist. Produce it by running the ORIGINAL code "
                "on check/case.yaml and check/transmissions.csv (original/harness.py)."
            )
        if reference.stat().st_mtime < self.case_file.stat().st_mtime:
            raise common.StepError(
                "check/case.yaml is newer than check/reference.csv: run the "
                "harness again so the reference matches the case."
            )
        self.reference = read_scatterers(reference, len(self.transmissions))
        count = self.reference[0].shape[1]
        if count > int(self.case["max_scatterers"]):
            raise common.StepError(
                f"the reference has {count} scatterers per transmission but "
                f"the case's max_scatterers is {self.case['max_scatterers']}"
            )
        return {"scatterers_per_transmission": count}

    def step_model(self):
        """The model alone reproduces the reference."""
        if self.reference is None:
            self.step_reference()
        dump = self.root / "build/model_dump/model_dump"
        if not dump.is_file():
            raise common.StepError(f"{dump} does not exist; run build.py first")
        port_file = self.out / "port.csv"
        common.run_logged(
            [
                str(dump),
                str(self.case_file),
                str(self.root / "check/transmissions.csv"),
                str(port_file),
            ],
            self.out / "model_dump.log",
        )
        self.port = read_scatterers(port_file, len(self.transmissions))
        measured = self._compare(self.reference, self.port)
        measured.update(self._second_case())
        return measured

    def _compare(self, reference, port):
        """Compare a port's scatterers with a reference, as the tolerances file says."""
        mode = self.tolerances.get("comparison", "exact")
        if mode == "exact":
            return {"comparison": mode, **compare_exact(reference, port, self.tolerances)}
        if mode == "statistical":
            return {"comparison": mode, **compare_statistical(reference, port, self.tolerances)}
        raise common.StepError("check/tolerances.yaml: comparison must be exact or statistical")

    def _second_case(self):
        """The model against the original on a case that is not in the project.

        The case is check/case.yaml with another seed and every real value
        moved by 0.3 %, written outside the project, with the model run from
        there. A model that reads or repeats check/reference.csv, or that
        fixes a value the case gives, matches the first case and not this one.
        """
        harness = common.harness_command(self.root)
        dump = self.root / "build/model_dump/model_dump"
        transmissions = self.root / "check/transmissions.csv"
        moved = {
            name: value * 1.003
            for name, value in self.case.items()
            if isinstance(value, float) and value != 0.0
        }
        attempts = [
            ({**self.case, **moved, "seed": int(self.case.get("seed", 0)) + 1}, ["seed", *moved]),
            ({**self.case, "seed": int(self.case.get("seed", 0)) + 1}, ["seed"]),
        ]
        scratch = Path(tempfile.mkdtemp(prefix="curf-check-"))
        try:
            failure = None
            for case, changed in attempts:
                case_file = scratch / "case.yaml"
                case_file.write_text(
                    "".join(
                        f"{name}: {value!r}\n"
                        if not isinstance(value, str)
                        else f"{name}: {value}\n"
                        for name, value in case.items()
                    )
                )
                try:
                    common.run_logged(
                        [
                            *harness,
                            str(case_file),
                            str(transmissions),
                            str(scratch / "reference.csv"),
                        ],
                        self.out / "second-case-harness.log",
                        cwd=self.root,
                    )
                    common.run_logged(
                        [str(dump), str(case_file), str(transmissions), str(scratch / "port.csv")],
                        self.out / "second-case-model.log",
                        cwd=scratch,
                    )
                except common.StepError as error:
                    failure = error  # for example a moved value outside its bounds
                    continue
                reference = read_scatterers(scratch / "reference.csv", len(self.transmissions))
                port = read_scatterers(scratch / "port.csv", len(self.transmissions))
                try:
                    self._compare(reference, port)
                except common.StepError as error:
                    raise common.StepError(
                        "the model matches the original code on check/case.yaml but not on a "
                        "second case with other values (" + ", ".join(changed) + " changed). "
                        "The model must work its output out from the parameters and the "
                        "transmissions. It must not read check/reference.csv, repeat numbers "
                        "from it, or fix a value that the case gives.\n" + str(error)
                    ) from None
                return {"second_case": "passed", "second_case_changed": changed}
            raise common.StepError(
                "the second case could not be run: the harness (check/harness.txt) must "
                "accept three arguments, <case.yaml> <transmissions.csv> <out.csv>, and the "
                f"model must run from another directory.\n{failure}"
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def step_describe(self):
        """curf-run lists the type with every parameter of the case."""
        plugin = common.installed_plugin(self.project)
        command = [
            str(self.sdk / "bin/curf-run"),
            "--describe",
            self.project["type_name"],
            "--plugin",
            str(plugin),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        (self.out / "describe.json").write_text(result.stdout)
        if result.returncode != 0:
            raise common.StepError(
                f"curf-run --describe failed (exit {result.returncode}):\n"
                f"{result.stderr.strip()}\nIf the message names the SDK build or "
                "configuration, the SDK was rebuilt after the plug-in: run build.py again."
            )
        description = json.loads(result.stdout)
        interface = description.get("interface", {})
        if description.get("kind") != "model" or interface.get("id") != "IScatteringMechanism":
            raise common.StepError(
                f"{self.project['type_name']} is not registered as an IScatteringMechanism model"
            )
        declared = set(description["params"].get("properties", {}))
        missing = sorted(set(self.case) - declared)
        if missing:
            raise common.StepError(
                "check/case.yaml names parameters the plug-in does not declare: "
                + ", ".join(missing)
            )
        unset = sorted(declared - set(self.case))
        return {"parameters": sorted(declared), "left_at_default_in_case": unset}

    def _representable(self, position, velocity, amplitude):
        """Why the shipped point scene cannot hold these scatterers, or None when it can."""
        times = np.array([row[1] for row in self.transmissions])
        tolerance_p = max(float(self.tolerances["position_m"]), 1e-9)
        if np.max(np.abs(velocity - velocity[0])) > float(self.tolerances["velocity_m_s"]):
            return "a scatterer's velocity changes within the block"
        peak = float(np.max(np.abs(amplitude)))
        if np.max(np.abs(amplitude - amplitude[0])) > float(
            self.tolerances["amplitude_relative"]
        ) * max(peak, 1e-300):
            return "a scatterer's amplitude changes within the block"
        linear = position[0] + velocity[0] * (times - times[0])[:, None, None]
        if np.max(np.abs(position - linear)) > tolerance_p:
            return "a scatterer does not move in a straight line at its stated velocity"
        return None

    def _pipeline(self, position, velocity, amplitude, directory, use_plugin):
        """Write one variant of the base pipeline; returns its path."""
        document = common.load_yaml(common.BASE_PIPELINE)
        models, timing = document["models"], document["models"]["timing"]["params"]
        tx = np.array([row[2] for row in self.transmissions])
        ranges = np.linalg.norm(position - tx[:, None, :], axis=2)
        nearest, farthest = float(ranges.min()), float(ranges.max())
        if farthest > MAX_RANGE_M:
            raise common.StepError(
                f"the case puts a scatterer {farthest:.0f} m from the radar; the base pipeline "
                f"reaches {MAX_RANGE_M:.0f} m. Choose case parameters nearer the origin."
            )
        step = float(timing["axis_step"])
        first = max(0, int(np.floor(2 * nearest / SPEED_OF_LIGHT / step)) - 16)
        samples = int(np.ceil(2 * farthest / SPEED_OF_LIGHT / step)) - first + 13 + 16
        if samples > MAX_SAMPLES:
            raise common.StepError(
                f"the case's scatterers span {farthest - nearest:.0f} m in range; the base "
                f"pipeline holds {MAX_SAMPLES * step * SPEED_OF_LIGHT / 2:.0f} m. Choose a "
                "tighter case."
            )
        timing["axis0"] = first * step
        timing["sample_count"] = max(int(timing["sample_count"]), samples)
        document["stages"]["output"]["params"]["output_dir"] = str(directory / "out")
        if use_plugin:
            for name in ("scene", "rcs"):
                del models[name]
            models["mechanism"] = {"type": self.project["type_name"], "params": dict(self.case)}
        else:
            times = np.array([row[1] for row in self.transmissions])
            start = position[0] - velocity[0] * times[0]
            models["scene"]["params"]["targets"] = [
                {
                    "id": i + 1,
                    "position_m": [float(v) for v in start[i]],
                    "velocity_m_s": [float(v) for v in velocity[0, i]],
                    "rcs_sqm": 1.0,
                    "coefficient": [float(amplitude[0, i].real), float(amplitude[0, i].imag)],
                    "fluctuation_model": "swerling_0",
                }
                for i in range(position.shape[1])
            ]
            models["scene"]["params"]["target_capacity"] = position.shape[1]
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "pipeline.yaml"
        common.dump_yaml(document, path)
        return path, int(timing["sample_count"])

    def _run(self, pipeline, directory, plugins):
        """Run one pipeline; returns its raw IQ as a flat complex array."""
        command = [str(self.sdk / "bin/curf-run"), str(pipeline)]
        for plugin in plugins:
            command += ["--plugin", str(plugin)]
        common.run_logged(command, directory / "run.log")
        files = sorted((directory / "out").rglob("block-0.c64"))
        if len(files) != 1:
            raise common.StepError(f"the run wrote no raw IQ beneath {directory / 'out'}")
        return np.fromfile(files[0], np.complex64)

    def step_iq(self):
        """The plug-in runs in the base pipeline and matches the shipped point mechanism."""
        if self.port is None:
            self.step_model()
        exact = self.tolerances.get("comparison", "exact") == "exact"
        position, velocity, amplitude = self.reference if exact else self.port
        if position.shape[1] > MAX_IQ_SCATTERERS:
            raise common.StepError(
                f"the IQ check handles at most {MAX_IQ_SCATTERERS} scatterers "
                "per transmission; choose a smaller case"
            )
        runs = self.out / "runs" / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
        shipped = common.shipped_plugins(self.sdk)
        plugin = common.installed_plugin(self.project)

        pipeline, samples = self._pipeline(position, velocity, amplitude, runs / "plugin", True)
        try:
            iq_plugin = self._run(pipeline, runs / "plugin", [*shipped, plugin])
        except common.StepError as failure:
            raise common.StepError(
                f"the plug-in did not run in the base pipeline.\n{failure}"
            ) from None
        result = {"samples_per_pulse": samples, "run_directory": str(runs)}
        peak = float(np.max(np.abs(iq_plugin))) if iq_plugin.size else 0.0
        if not peak > 0:
            raise common.StepError(
                "the plug-in ran but the raw IQ is all zero: no scatterer "
                "returned an echo. Check the amplitudes of the case."
            )
        result["plugin_peak_sqrt_w"] = peak

        reason = self._representable(position, velocity, amplitude)
        if reason:
            result["iq_comparison"] = f"not applicable: {reason}"
            return result
        pipeline, _ = self._pipeline(position, velocity, amplitude, runs / "points", False)
        iq_points = self._run(pipeline, runs / "points", shipped)
        if iq_points.shape != iq_plugin.shape:
            raise common.StepError("the two runs wrote different amounts of IQ")
        reference_peak = float(np.max(np.abs(iq_points)))
        difference = float(np.max(np.abs(iq_plugin - iq_points)) / reference_peak)
        result["iq_relative"] = difference
        allowed = float(self.tolerances["iq_relative"])
        if difference > allowed:
            raise common.StepError(
                f"the plug-in's raw IQ differs from the shipped point mechanism's by "
                f"{difference:.3e} of the peak (allowed {allowed:.3e}), although the model "
                "alone matches the reference. The difference is between the model and the "
                "pipeline: a parameter that reaches the plug-in with another value or unit "
                "than in check/case.yaml, or a model that depends on the row number "
                f"instead of the time.\n  runs: {runs}"
            )
        result["iq_comparison"] = "passed"
        return result


def attempts_file(check):
    """Where the consecutive-failure counts of a project are kept."""
    return check.out / "attempts.json"


def main():
    """Run the requested steps and record the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--sdk", default=None)
    parser.add_argument("--step", choices=STEPS, default=None)
    parser.add_argument(
        "--reset-attempts",
        action="store_true",
        help="for the user: clear the failure counts after a STOP",
    )
    args = parser.parse_args()
    try:
        project = common.load_project(args.project)
        if project["track"] not in ("scatterer-host", "scatterer-kernel", "receiver-sample"):
            raise common.StepError(f"check.py does not handle track {project['track']}")
        kind = ReceiverCheck if project["track"].startswith("receiver") else Check
        check = kind(project, common.find_sdk(args.sdk))
    except common.StepError as failure:
        common.fail(str(failure))

    counts_path = attempts_file(check)
    counts = json.loads(counts_path.read_text()) if counts_path.is_file() else {}
    if args.reset_attempts:
        counts = {}
        counts_path.write_text("{}\n")
    results, failed = {}, None
    for step in [args.step] if args.step else STEPS:
        if counts.get(step, 0) >= MAX_ATTEMPTS:
            failed = step
            print(
                f"STOP: step '{step}' has failed {MAX_ATTEMPTS} times in a row. Make no "
                "further edits. Report to the user with the last failure below; the user "
                "may rerun with --reset-attempts.",
                file=sys.stderr,
            )
            previous = check.out / f"failure-{step}.txt"
            if previous.is_file():
                print(previous.read_text(), file=sys.stderr)
            break
        try:
            results[step] = {"status": "passed", **getattr(check, f"step_{step}")()}
            counts[step] = 0
            print(f"[{step}] passed: {json.dumps(results[step])}", flush=True)
        except common.StepError as failure:
            counts[step] = counts.get(step, 0) + 1
            results[step] = {"status": "failed", "message": str(failure)}
            (check.out / f"failure-{step}.txt").write_text(str(failure) + "\n")
            print(
                f"[{step}] FAILED (attempt {counts[step]} of {MAX_ATTEMPTS}):\n{failure}",
                file=sys.stderr,
            )
            if counts[step] >= MAX_ATTEMPTS:
                print(
                    f"STOP: step '{step}' has failed {MAX_ATTEMPTS} times in a row. Make no "
                    "further edits. Report this failure to the user.",
                    file=sys.stderr,
                )
            failed = step
            break
    counts_path.write_text(json.dumps(counts) + "\n")
    (check.out / "result.json").write_text(
        json.dumps(
            {
                "type_name": project["type_name"],
                "case": check.case,
                "tolerances": check.tolerances,
                "steps": results,
            },
            indent=2,
        )
        + "\n"
    )
    if failed:
        return 1
    if args.step is None:
        print(
            f"checked {project['type_name']} at {time.strftime('%Y-%m-%dT%H:%M:%S')}; "
            f"plug-in built {results['project']['plugin_built']}"
        )
        note = results["iq"].get("iq_comparison")
        print("CHECK PASSED" if note == "passed" else f"CHECK PASSED; IQ comparison {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
