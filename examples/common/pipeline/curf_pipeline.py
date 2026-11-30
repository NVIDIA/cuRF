# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one example pipeline through curf-run and load what it wrote.

Shared by the example scripts and the pipeline tests. A run copies the
config into a fresh directory beneath the example's own data/output, points
every output_directory there, applies --set overrides, and runs curf-run
with the given plug-ins. Run directories are recorded; tests/conftest.py removes
them when the pytest session passes.
"""

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]

# Every run directory fresh_directory created in this process, oldest first.
RUN_DIRECTORIES: list[Path] = []

# Writers name tensors <role>-<field>.<dtype>[le].
DTYPES = {
    "c64": np.complex64,
    "c128": np.complex128,
    "f32": np.float32,
    "f64": np.float64,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "u64": np.uint64,
}
OUTPUT = re.compile(r'("?output_dir(?:ectory)?"?\s*:\s*)"?[^",\n]+"?')


def example_output(config):
    """The owning example's data/output directory for a config path."""
    # Keep the checkout path when an ignored output directory is backed by scratch storage.
    path = Path(os.path.abspath(config))
    if not path.is_relative_to(ROOT):
        path = path.resolve()
    examples = ROOT / "examples"
    if path.is_relative_to(examples):
        for directory in path.parents:
            if directory == examples:
                break
            subdirectories = directory.relative_to(examples).parts
            if {"data", "study", "benchmark", "scripts"}.isdisjoint(subdirectories) and (
                directory / "README.md"
            ).is_file():
                return directory / "data" / "output"
    return path.parent / "data" / "output"


def fresh_directory(config, group, name):
    """A new, unused run directory beneath the example's data/output/<group>/."""
    stamp = time.strftime("%Y%m%dT%H%M%S")
    directory = example_output(config) / group / f"{name}-{stamp}-{os.getpid()}"
    directory.mkdir(parents=True, exist_ok=False)
    RUN_DIRECTORIES.append(directory)
    return directory


def remove_runs():
    """Delete every run directory fresh_directory created in this process."""
    while RUN_DIRECTORIES:
        shutil.rmtree(RUN_DIRECTORIES.pop(), ignore_errors=True)


def run(runner, plugins, config, out, overrides=(), arguments=()):
    """Run one config into `out`; return the exit code. Logs go to out/*.log.

    Every output_directory in the config is rewritten to out/out<N>. `arguments` are
    extra curf-run options (for example --memory-plan).
    """
    config = Path(config)
    counter = iter(range(1000))
    text = OUTPUT.sub(lambda m: f'{m.group(1)}"{out}/out{next(counter)}"', config.read_text())
    pipeline = out / config.name
    pipeline.write_text(text)

    command = [str(runner), str(pipeline)]
    for plugin in plugins:
        command += ["--plugin", str(plugin)]
    for override in overrides:
        command += ["--set", override]
    command += list(arguments)

    with (out / "stdout.log").open("w") as stdout, (out / "stderr.log").open("w") as stderr:
        return subprocess.run(command, stdout=stdout, stderr=stderr, cwd=ROOT).returncode


def run_example(sdk, config, out, label):
    """Run an example scenario through the SDK's curf-run with every installed plug-in.

    `out` is a new directory that receives the outputs (``output.dir`` points there)
    and the logs. Raises RuntimeError with the stderr tail when the run fails.
    """
    sdk = Path(sdk).resolve()
    out.mkdir(parents=True, exist_ok=False)
    code = run(
        sdk / "bin/curf-run",
        plugins_from_sdk(sdk),
        config,
        out,
        [f"output.dir={out}"],
    )
    if code != 0:
        tail = (out / "stderr.log").read_text()[-3000:]
        raise RuntimeError(f"curf-run exited {code} for {label}:\n{tail}")


def example_arguments(parser, here):
    """Add --sdk, --run and --analyze-only to an example's parser and parse them.

    Returns the parsed arguments and the run directory ``here/data/output/<run>``;
    --sdk is required unless --analyze-only.
    """
    parser.add_argument("--sdk", type=Path, help="installed cuRF SDK prefix")
    parser.add_argument("--run", required=True, help="run name beneath data/output")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if not args.analyze_only and args.sdk is None:
        parser.error("--sdk is required unless --analyze-only")
    return args, Path(here) / "data/output" / args.run


def sdk():
    """The installed SDK that CURF_SDK names; skips the calling pytest test without it."""
    import pytest

    if "CURF_SDK" not in os.environ:
        pytest.skip("set CURF_SDK to the installed SDK")
    return Path(os.environ["CURF_SDK"])


def finished(code, out, name):
    """Fail the calling pytest test with the stderr tail unless curf-run exited 0."""
    import pytest

    if code != 0:
        tail = (Path(out) / "stderr.log").read_text()[-3000:]
        pytest.fail(f"curf-run exited {code} for {name}:\n{tail}")
    return out


def tensor(path):
    """Load one writer tensor as a flat array, or None for non-tensor files."""
    path = Path(path)
    suffix = path.suffix.lstrip(".")
    kind = suffix[:-2] if suffix.endswith("le") else suffix
    return np.fromfile(path, DTYPES[kind]) if kind in DTYPES else None


def plugins_from_sdk(sdk):
    """Every plug-in installed in an SDK prefix."""
    return sorted((Path(sdk) / "lib/curf/plugins").glob("*.so"))


class _Loader(yaml.SafeLoader):
    """Safe loader that types plain scalars as the C++ config reader does.

    config/src/schema.cpp (yaml_tree, number_form): only ``true`` and
    ``false`` are booleans; a number is JSON-style decimal (optional ``-``,
    ``0`` or a nonzero leading digit, optional fraction and exponent), an
    integer without a fraction or exponent; ``~``, ``null`` and empty are null
    (yaml-cpp). Everything else is a string: ``off``, ``yes``, ``010``,
    ``+1``, ``0x10``, ``.inf``. PyYAML's YAML 1.1 resolvers would read
    ``off`` as false, ``010`` as octal 8 and ``2.0e7`` as text.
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
    """Parse a config or scenario file with the C++ reader's scalar typing."""
    return yaml.load(Path(path).read_text(), Loader=_Loader)


def load_yaml_text(text):
    """Parse YAML text with the C++ reader's scalar typing."""
    return yaml.load(text, Loader=_Loader)


def writer_frames(directory):
    """Every frame record (frames.jsonl line) of a signal or detection writer, in order."""
    lines = (Path(directory) / "frames.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def writer_frame(directory, block=None):
    """The frame record of block index `block` of a signal or detection writer.

    Rows are matched by ``block_header.block_index``, not by line: a writer skips a
    block whose input was not published (for example a map before a CPI's last block).
    Without `block`, the first row written.
    """
    frames = writer_frames(directory)
    if block is None:
        return frames[0]
    rows = [r for r in frames if r["block_header"]["block_index"] == block]
    assert len(rows) == 1, f"{directory}: {len(rows)} frames for block {block}"
    return rows[0]


def signal_block(directory, block=None):
    """A signal writer's block as a [channel, window, sample] complex128 array and its header.

    `block` is a block index; without it, the first block written.
    """
    directory = Path(directory)
    frame = writer_frame(directory, block)
    data = tensor(directory / frame["file"]).astype(np.complex128)
    return data.reshape(frame["shape"]), frame["signal_header"]


def detection_block(directory, block=None):
    """A detection writer's block: maps [doppler, range], axes and its frame record.

    `block` is a block index; without it, the first map written (a multi-block CPI
    writes one map, on its last block).

    Returns a dict with ``power``, ``noise``, ``detections`` (nonzero at a
    detection), ``rdmap`` (complex128), ``axes`` (``range_m``, ``doppler_hz`` and
    ``velocity_mps`` bin centers; a bistatic map has ``range_sum_m`` and
    ``range_rate_sum_m_s`` instead of the first and last), ``doppler_zero_bin``
    and ``frame``.
    """
    directory = Path(directory)
    frame = writer_frame(directory, block)
    shape = tuple(frame["shape"][1:])
    files = frame["files"]

    def load(role):
        return tensor(directory / files[role]["file"]).reshape(shape)

    axes = {
        key: value["start"] + value["step"] * np.arange(value["count"])
        for key, value in frame["axes"].items()
    }
    return {
        "power": load("power"),
        "noise": load("noise_estimate"),
        "detections": load("rdmap_detects"),
        "rdmap": load("rdmap").astype(np.complex128),
        "axes": axes,
        "doppler_zero_bin": frame["doppler_zero_bin"],
        "frame": frame,
    }


def detection_directory(directories):
    """The one detection writer directory (its frames carry axes) among `directories`."""
    found = [d for d in directories if "axes" in writer_frame(d)]
    assert len(found) == 1, f"expected one detection writer, found {found}"
    return found[0]
