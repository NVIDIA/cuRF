# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the curf-plugin skill's scripts."""

import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import yaml

SKILL = Path(__file__).resolve().parents[1]
BASE_PIPELINE = SKILL / "base/pipeline.yaml"
PROJECT_FILE = "plugin.json"
TRANSMISSION_COLUMNS = ["epoch_gps_ns", "time_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"]
SCATTERER_COLUMNS = [
    "transmission",
    "scatterer",
    "x_m",
    "y_m",
    "z_m",
    "vx_m_s",
    "vy_m_s",
    "vz_m_s",
    "amplitude_re",
    "amplitude_im",
]


class StepError(Exception):
    """A check or step that did not pass; the text is shown to the user."""


def fail(message):
    """Print `message` and exit 1."""
    print(f"FAILED: {message}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------
# Locations
# --------------------------------------------------------------------------


def find_sdk(argument):
    """The installed SDK prefix: --sdk, CURF_SDK, or the prefix this skill is installed in."""
    candidates = [argument, os.environ.get("CURF_SDK")]
    # Installed layout: <prefix>/share/curf/skills/curf-plugin.
    candidates.append(SKILL.parents[3] if len(SKILL.parents) > 3 else None)
    for candidate in candidates:
        if candidate and (Path(candidate) / "bin/curf-run").is_file():
            return Path(candidate).resolve()
    raise StepError(
        "no installed cuRF SDK found. Pass --sdk <prefix> or set CURF_SDK to the "
        "directory that contains bin/curf-run. This skill does not build the SDK; see the "
        "SDK's getting-started guide."
    )


def find_deps(argument):
    """Prefixes of the third-party dependencies (CCCL, MatX) outside the SDK prefix.

    --deps or CURF_DEPS may name several prefixes separated by ':'.
    """
    for candidate in (argument, os.environ.get("CURF_DEPS"), "/opt/curf/deps"):
        if not candidate:
            continue
        paths = [Path(part) for part in str(candidate).split(":") if part]
        if paths and all(path.is_dir() for path in paths):
            return [path.resolve() for path in paths]
    return []


def shipped_plugins(sdk, names=("simulation", "signal_io")):
    """Paths of shipped plug-ins by short name."""
    paths = [sdk / f"lib/curf/plugins/libcurf_{name}_plugin.so" for name in names]
    for path in paths:
        if not path.is_file():
            raise StepError(f"the SDK has no plug-in {path}")
    return paths


def path_problems(path):
    """Why the plug-in loader would refuse a file beneath `path`; empty when it would not."""
    path = Path(path)
    problems = []
    if not path.is_absolute():
        return [f"{path} is not an absolute path"]
    if any(part in (".", "..") for part in path.parts):
        problems.append(f"{path} has a '.' or '..' component")
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.is_symlink():
            problems.append(f"{current} is a symbolic link")
        elif current.is_dir() and current.stat().st_mode & stat.S_IWOTH:
            problems.append(f"{current} is writable by every user")
    return problems


def load_project(project):
    """The project's plugin.json as a dict, with `root` set to the project directory."""
    root = Path(project).resolve()
    file = root / PROJECT_FILE
    if not file.is_file():
        raise StepError(
            f"{root} is not a plug-in project made by new_project.py (no {PROJECT_FILE})"
        )
    data = json.loads(file.read_text())
    data["root"] = root
    return data


def installed_plugin(project):
    """The built and installed plug-in library of a project."""
    path = project["root"] / "build/install/lib/curf/plugins" / project["library"]
    if not path.is_file():
        raise StepError(f"{path} does not exist; run build.py first")
    return path


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def run_logged(command, log, cwd=None, env=None):
    """Run a command with its output in `log`; raise StepError with the log's tail if it fails."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    if code.returncode != 0:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-40:])
        raise StepError(
            f"command failed (exit {code.returncode}): {' '.join(map(str, command))}\n"
            f"full log: {log}\n--- last lines ---\n{tail}"
        )


def tool(name):
    """The path of a required program."""
    path = shutil.which(name)
    if not path:
        raise StepError(f"'{name}' is not on PATH")
    return path


# --------------------------------------------------------------------------
# YAML typed as cuRF's reader types it
# --------------------------------------------------------------------------


class _Loader(yaml.SafeLoader):
    """Safe loader with cuRF's scalar rules.

    Only true and false are booleans; a number is JSON-style decimal; ~, null
    and empty are null; everything else is text (off, yes, 010, +1, 0x10).
    """


_Loader.yaml_implicit_resolvers = {}
for _tag, _pattern, _first in (
    ("tag:yaml.org,2002:null", r"^(?:~|null|Null|NULL|)$", ["~", "n", "N", ""]),
    ("tag:yaml.org,2002:bool", r"^(?:true|false)$", ["t", "f"]),
    ("tag:yaml.org,2002:int", r"^-?(?:0|[1-9][0-9]*)$", list("-0123456789")),
    (
        "tag:yaml.org,2002:float",
        r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][-+]?[0-9]+)?|[eE][-+]?[0-9]+)$",
        list("-0123456789"),
    ),
):
    _Loader.add_implicit_resolver(_tag, re.compile(_pattern), _first)


def load_yaml(path):
    """Parse a pipeline, scenario or settings file with cuRF's scalar typing."""
    return yaml.load(Path(path).read_text(), Loader=_Loader)


def dump_yaml(document, path):
    """Write a pipeline file."""
    Path(path).write_text(yaml.safe_dump(document, sort_keys=False, default_flow_style=None))


def read_case(path):
    """A check case: 'name: value' lines as typed values (int, float or text)."""
    values = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, colon, value = line.partition(":")
        if not colon or not name.strip():
            raise StepError(f"{path}:{number}: expected 'name: value', found: {line}")
        text = value.strip()
        if text[:1] in "\"'" and text[-1:] == text[:1] and len(text) >= 2:
            values[name.strip()] = text[1:-1]
            continue
        if re.fullmatch(r"-?(0|[1-9][0-9]*)", text):
            values[name.strip()] = int(text)
        else:
            try:
                values[name.strip()] = float(text)
            except ValueError:
                values[name.strip()] = text
    return values


# --------------------------------------------------------------------------
# The base pipeline's transmissions
# --------------------------------------------------------------------------


def base_transmissions():
    """Rows (epoch_gps_ns, time_s, position_m, velocity_m_s) of the base pipeline's one block."""
    document = load_yaml(BASE_PIPELINE)
    timing = document["models"]["timing"]["params"]
    platform = document["models"]["platform"]["params"]
    epoch = int(timing["epoch_gps_ns"])
    offset_s = (epoch - int(platform["reference_epoch_gps_ns"])) * 1.0e-9
    position = [float(value) for value in platform["position_m"]]
    velocity = [float(value) for value in platform["velocity_m_s"]]
    rows = []
    for time_s in timing["pulse_times_s"]:
        elapsed = offset_s + float(time_s)
        rows.append(
            (
                epoch,
                float(time_s),
                [p + v * elapsed for p, v in zip(position, velocity, strict=True)],
                velocity,
            )
        )
    return rows


def transmissions_csv():
    """The text of check/transmissions.csv for the base pipeline."""
    lines = [",".join(TRANSMISSION_COLUMNS)]
    for epoch, time_s, position, velocity in base_transmissions():
        cells = [
            str(epoch),
            repr(time_s),
            *(repr(v) for v in position),
            *(repr(v) for v in velocity),
        ]
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"


def run_pipeline(sdk, pipeline, directory, plugins):
    """Run curf-run on a pipeline made from the base pipeline; the log is directory/run.log."""
    command = [str(sdk / "bin/curf-run"), str(pipeline)]
    for plugin in plugins:
        command += ["--plugin", str(plugin)]
    run_logged(command, Path(directory) / "run.log")


# --------------------------------------------------------------------------
# The receiver track's fixed test samples
# --------------------------------------------------------------------------

LAYOUT_KEYS = ("n_ch", "n_pulse", "n_samp", "first_pulse", "axis0_s", "sample_rate_hz")


def layout_text(layout):
    """The text of a sample file's layout file (input.txt)."""
    return "".join(f"{key}: {layout[key]!r}\n" for key in LAYOUT_KEYS)


def _uniform(count, stream):
    """`count` reproducible uniform numbers in [0, 1) (SplitMix64 of the index)."""
    import numpy as np

    with np.errstate(over="ignore"):
        value = np.arange(count, dtype=np.uint64) + np.uint64(stream) * np.uint64(1000003)
        value = value + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        value = value ^ (value >> np.uint64(31))
    return (value >> np.uint64(11)).astype(np.float64) * 2.0**-53


def receiver_fixture():
    """The fixed samples of the receiver check and their layout.

    One channel, 12 pulses of 256 samples. Pulse p is scaled by 10^(p - 8), so
    the samples span 1e-8 to 1e3 sqrt(W) and cross any threshold an effect
    has. Each pulse holds a complex tone, opposed I and Q ramps through zero,
    complex Gaussian noise, and an impulse among exact zeros.
    """
    import numpy as np

    pulses, count = 12, 256
    k = np.arange(64)
    tone = np.exp(2j * np.pi * 5 * k / 64)
    ramp = np.linspace(-1.0, 1.0, 64) + 1j * np.linspace(1.0, -1.0, 64)
    radius = np.sqrt(-2.0 * np.log(1.0 - _uniform(64, 1)))
    noise = 0.5 * radius * np.exp(2j * np.pi * _uniform(64, 2))
    impulse = np.zeros(64, dtype=np.complex128)
    impulse[[8, 9, 24, 40]] = [1.0, -1.0, 1.0j, 0.5 - 0.5j]
    unit = np.concatenate([tone, ramp, noise, impulse])
    scales = 10.0 ** (np.arange(pulses) - 8.0)
    samples = (scales[:, None] * unit[None, :]).reshape(1, pulses, count).astype(np.complex64)
    layout = {
        "n_ch": 1,
        "n_pulse": pulses,
        "n_samp": count,
        "first_pulse": 0,
        "axis0_s": 0.0,
        "sample_rate_hz": 100000000.0,
    }
    return samples, layout


def harness_command(root):
    """The command that runs the original code, from check/harness.txt, as a list."""
    path = Path(root) / "check/harness.txt"
    lines = [line.strip() for line in path.read_text().splitlines()] if path.is_file() else []
    lines = [line for line in lines if line and not line.startswith("#")]
    if len(lines) != 1:
        raise StepError(
            "check/harness.txt must hold one line: the command that runs the original code, "
            "for example: python3 original/harness.py"
        )
    return shlex.split(lines[0])
