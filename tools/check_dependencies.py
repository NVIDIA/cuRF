# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report changes to cuRF's tracked dependency declarations and enforce approval."""

import argparse
import json
import posixpath
import re
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlsplit

import tomllib
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

_POLICY = "tools/dependency_approvals.toml"
_SOURCES = "container/sources.lock.tsv"
_CONTRACT = "cmake/core/dependencies.json"
_LEGACY_CONTRACT = "cmake/processing/dependencies.json"
_DOCS_LOCK = "docs/requirements.lock"
_DOCS_INPUT = "docs/requirements.in"
_RAPIDS = "container/rapids-override.json"
_NATIVE_NAME = re.compile(r"[a-z0-9_][a-z0-9_.+-]*", re.IGNORECASE | re.ASCII)
_REQUIREMENTS_NAME = re.compile(r"(?:.+[-_])?requirements.*\.(?:txt|in|lock)")
_PIP_INCLUDES = {"-r", "--requirement", "-c", "--constraint"}
_PIP_OPTIONS = {
    "--only-binary",
    "--no-binary",
    "--require-hashes",
    "-i",
    "--index-url",
    "--extra-index-url",
    "--no-index",
    "-f",
    "--find-links",
    "--trusted-host",
    "--pre",
    "--prefer-binary",
    "--use-feature",
}
_PIP_INLINE_OPTION = re.compile(r"\s+--(?:hash|config-settings|no-binary|only-binary)(?=\s|=)")
_PIP_HASH = re.compile(r"(?:^|\s)--hash(?:=|\s+)(sha256:[0-9a-fA-F]{64})(?=\s|$)")
_CMAKE_COMMANDS = {"find_package", "find_dependency", "fetchcontent_declare", "externalproject_add"}
_CMAKE_LEX = re.compile(
    r"(?P<comment>\#\[(?P<c>=*)\[.*?\](?P=c)\]|\#[^\n]*)"
    r'|\[(?P<b>=*)\[.*?\](?P=b)\]|"(?:\\.|[^"\\])*"|[()]|(?:\\.|[^\s()"#\\])+',
    re.S,
)


def _git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True)


def _file_kind(path, *, historical=False):
    name = PurePosixPath(path).name
    if path == _SOURCES:
        return "sources"
    if path == _CONTRACT or (historical and path == _LEGACY_CONTRACT):
        return "contract"
    if path == _RAPIDS:
        return "rapids"
    if name == "pyproject.toml":
        return "project"
    if _REQUIREMENTS_NAME.fullmatch(name):
        return "requirements"
    if name == "CMakeLists.txt" or name.endswith((".cmake", ".cmake.in")):
        return "cmake"
    return None


def _requirements(path, contents):
    content = re.sub(r"\\\r?\n", " ", contents[path])
    for line in content.splitlines():
        line = re.split(r"\s+#", line.strip(), maxsplit=1)[0]
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            option, *values = shlex.split(line)
            option, separator, value = option.partition("=")
            if separator:
                values.insert(0, value)
            elif option[:2] in {"-r", "-c", "-e", "-i", "-f"} and not option.startswith("--"):
                if option[2:]:
                    values.insert(0, option[2:])
                option = option[:2]

            if option in _PIP_INCLUDES:
                if len(values) != 1:
                    raise ValueError(f"{option} needs one local requirements file")
                target = posixpath.normpath(posixpath.join(posixpath.dirname(path), values[0]))
                if target not in contents or _file_kind(target) != "requirements":
                    raise ValueError(
                        f"{option} must reference a tracked requirements file: {values[0]}"
                    )
                continue
            if option in _PIP_OPTIONS:
                continue
            if option not in {"-e", "--editable"}:
                raise ValueError(f"unsupported pip requirements option: {option}")
            line = " ".join(values)
            url = urlsplit(line)
            if len(values) == 1 and "+" in url.scheme:
                eggs = parse_qs(url.fragment).get("egg", [])
                if len(eggs) == 1:
                    line = f"{eggs[0]} @ {line}"

        option = _PIP_INLINE_OPTION.search(line)
        spec = line[: option.start()] if option else line
        try:
            requirement = Requirement(spec)
        except InvalidRequirement as error:
            raise ValueError(f"use a named PEP 508 requirement: {spec}") from error
        yield requirement, bool(option and _PIP_HASH.search(line[option.start() :]))


def _project_requirements(content):
    data = tomllib.loads(content)
    project = data.get("project", {})
    groups = (
        project.get("dependencies", []),
        *project.get("optional-dependencies", {}).values(),
        data.get("build-system", {}).get("requires", []),
    )
    for group in groups:
        yield from map(Requirement, group)
    for group in data.get("dependency-groups", {}).values():
        for entry in group:
            # Every group is visited, including the target of any group include.
            if isinstance(entry, dict) and set(entry) == {"include-group"}:
                continue
            yield Requirement(entry)


def _python_entries(requirements):
    for req in requirements:
        yield "pypi", canonicalize_name(req.name), str(req)[len(req.name) :] or "(unpinned)"


def _source_pins(content):
    pins = {}
    for line in content.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, version, commit, sha256, url = line.split("\t")
        name = name.lower()
        if name in pins:
            raise ValueError(f"duplicate source pin for {name}")
        pins[name] = {"version": version, "commit": commit, "sha256": sha256, "url": url}
    return pins


def _native_pins(content, kind):
    if kind == "sources":
        return _source_pins(content)
    data = json.loads(content)
    if kind == "contract":
        if "schema" not in data:
            raise ValueError("missing schema")
        del data["schema"]
    else:
        data = data["packages"]
    pins = {}
    for name, pin in data.items():
        name = name.lower()
        if name in pins or not isinstance(pin, dict):
            raise ValueError(f"invalid or duplicate pin for {name}")
        pins[name] = pin
    return pins


def _cmake_commands(content):
    # Consume complete calls so embedded examples, comments and URL parentheses
    # cannot be mistaken for commands or argument boundaries.
    tokens = (match[0] for match in _CMAKE_LEX.finditer(content) if match["comment"] is None)
    for name in tokens:
        if re.fullmatch(r"@\w+@", name):
            continue
        if next(tokens, None) != "(":
            raise ValueError(f"expected '(' after CMake command {name!r}")
        depth = 1
        arguments = []
        for token in tokens:
            depth += (token == "(") - (token == ")")
            if not depth:
                break
            arguments.append(token)
        else:
            raise ValueError(f"unterminated CMake command {name!r}")
        yield name.lower(), arguments


def _cmake_value(token):
    if token.startswith('"'):
        return token[1:-1]
    bracket = re.fullmatch(r"\[(=*)\[(.*)\]\1\]", token, re.S)
    return bracket[2] if bracket else token


def _cmake_pins(commands):
    pins = {}
    for command, arguments in commands:
        if command != "set" or len(arguments) < 2:
            continue
        if len(arguments) != 2 and arguments[2] != "CACHE":
            continue
        name, value = arguments[:2]
        value = _cmake_value(value)
        if re.fullmatch(r"[\w.+/-]+", value):
            pins[name] = value
    return pins


def _cmake_entries(commands, global_pins):
    pins = global_pins | _cmake_pins(commands)
    for command, arguments in commands:
        if command not in _CMAKE_COMMANDS or not arguments:
            continue
        name = _cmake_value(arguments[0]).lower()
        if name == "curf" or not _NATIVE_NAME.fullmatch(name):
            continue
        specification = re.sub(
            r"\$\{(\w+)\}|@(\w+)@",
            lambda match: pins.get(match[1] or match[2], match[0]),
            " ".join(arguments[1:]),
        )
        yield "native", name, specification or "(unpinned)"


def _snapshot(root, revision=None):
    if revision is None:
        paths = _git(root, "ls-files", "-z").split("\0")
        contents = {
            path: (root / path).read_text(encoding="utf-8")
            for path in paths
            if (_file_kind(path) or path == _POLICY) and (root / path).is_file()
        }
    else:
        paths = _git(root, "ls-tree", "-r", "--name-only", "-z", revision).split("\0")
        contents = {
            path: _git(root, "show", f"{revision}:{path}")
            for path in paths
            if _file_kind(path, historical=True) or path == _POLICY
        }
    inventory = defaultdict(set)
    try:
        global_pins = _cmake_pins(list(_cmake_commands(contents.get("CMakeLists.txt", ""))))
    except ValueError as error:
        raise ValueError(f"CMakeLists.txt: {error}") from error
    for path, content in contents.items():
        try:
            kind = _file_kind(path, historical=revision is not None)
            if kind == "cmake":
                entries = _cmake_entries(list(_cmake_commands(content)), global_pins)
            elif kind == "requirements":
                entries = _python_entries(req for req, _ in _requirements(path, contents))
            elif kind == "project":
                entries = _python_entries(_project_requirements(content))
            elif kind in {"sources", "contract", "rapids"}:
                pins = _native_pins(content, kind)
                entries = (
                    ("native", name.lower(), json.dumps(pin, sort_keys=True))
                    for name, pin in pins.items()
                )
            else:
                continue
            for ecosystem, name, spec in entries:
                inventory[path, ecosystem, name].add(spec)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
    return contents, inventory


def _package_names(inventory):
    return {(ecosystem, name) for _, ecosystem, name in inventory}


def _policy(content):
    data = tomllib.loads(content)
    entries = data.get("approved", [])
    baseline_groups = data.get("baseline")
    if not isinstance(baseline_groups, dict) or not isinstance(entries, list):
        raise ValueError(f"{_POLICY}: expected a baseline table and an array of approval tables")
    baseline = set()
    approved = {}
    for ecosystem, names in baseline_groups.items():
        if not isinstance(names, list) or ecosystem not in {"native", "pypi"}:
            raise ValueError(f"{_POLICY}: expected an array of package names for {ecosystem!r}")
        for name in names:
            baseline.add(_package_key(ecosystem, name))
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{_POLICY}: expected an approval table")
        key = _package_key(entry.get("ecosystem"), entry.get("name"))
        if key in approved or key in baseline:
            raise ValueError(f"{_POLICY}: duplicate approval for {key[0]}:{key[1]}")
        issue, reason = entry.get("issue"), entry.get("reason")
        if type(issue) is not int or issue < 1 or not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{_POLICY}: {key[0]}:{key[1]} needs an issue number and a reason")
        approved[key] = issue, reason.strip()
    return baseline, approved


def _package_key(ecosystem, name):
    if not isinstance(ecosystem, str) or ecosystem not in {"native", "pypi"}:
        raise ValueError(f"{_POLICY}: unknown ecosystem {ecosystem!r}")
    if isinstance(name, str):
        if ecosystem == "native" and name == name.lower() and _NATIVE_NAME.fullmatch(name):
            return ecosystem, name
        if ecosystem == "pypi" and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
            return ecosystem, name
    raise ValueError(f"{_POLICY}: use a canonical name for {ecosystem}:{name}")


def _report_changes(previous, current):
    for key in sorted(previous.keys() | current.keys()):
        before, after = previous.get(key), current.get(key)
        if before == after:
            continue
        path, ecosystem, name = key
        before_specs = ", ".join(sorted(before)) if before else "(absent)"
        after_specs = ", ".join(sorted(after)) if after else "(absent)"
        action = "Added" if before is None else "Removed" if after is None else "Changed"
        print(f"{action} {ecosystem}:{name} in {path}: {before_specs} -> {after_specs}")


def _docs_lock_errors(contents):
    if _DOCS_INPUT not in contents and _DOCS_LOCK not in contents:
        return []
    errors = []
    locked = defaultdict(list)
    if _DOCS_INPUT not in contents or _DOCS_LOCK not in contents:
        return [f"{_DOCS_INPUT} and {_DOCS_LOCK} must both be tracked"]
    for req, hashed in _requirements(_DOCS_LOCK, contents):
        specs = list(req.specifier)
        exact_pin = len(specs) == 1 and specs[0].operator == "==" and "*" not in specs[0].version
        if not exact_pin or not hashed:
            errors.append(f"{_DOCS_LOCK} needs an exact version and SHA-256 hash for {req}")
        if exact_pin and (req.marker is None or req.marker.evaluate()):
            locked[canonicalize_name(req.name)].append(specs[0].version)

    for req, _ in _requirements(_DOCS_INPUT, contents):
        if req.marker is not None and not req.marker.evaluate():
            continue
        versions = locked[canonicalize_name(req.name)]
        if not versions or any(
            not req.specifier.contains(v, prereleases=bool(req.specifier.prereleases))
            for v in versions
        ):
            errors.append(f"{_DOCS_LOCK} does not pin a version satisfying {req}")
    return errors


def _native_lock_errors(contents):
    errors = []
    sources = _native_pins(contents[_SOURCES], "sources") if _SOURCES in contents else {}
    contract = _native_pins(contents[_CONTRACT], "contract") if _CONTRACT in contents else {}
    rapids = _native_pins(contents[_RAPIDS], "rapids") if _RAPIDS in contents else {}
    shared_sdk = ({"cccl", "matx", "tinyxml2"} & (sources.keys() | contract.keys())) | (
        sources.keys() & contract.keys()
    )
    for name in sorted(shared_sdk):
        source = sources.get(name, {})
        pin = contract.get(name, {})
        expected = {
            "version": pin.get("version"),
            "url": pin.get("archive_url", pin.get("archive")),
            "sha256": pin.get("archive_sha256", pin.get("sha256")),
        }
        if "commit" in pin:
            expected["commit"] = pin["commit"]
        if any(value is None or source.get(field) != value for field, value in expected.items()):
            errors.append(f"Source pin for {name} differs between {_SOURCES} and {_CONTRACT}")

    shared_rapids = sources.keys() & rapids.keys()
    if "cccl" in sources or "cccl" in rapids:
        shared_rapids.add("cccl")
    for name in sorted(shared_rapids):
        source, override = sources.get(name, {}), rapids.get(name, {})
        if (source.get("version"), source.get("commit")) != (
            override.get("version"),
            override.get("git_tag"),
        ):
            errors.append(f"Source pin for {name} differs between {_SOURCES} and {_RAPIDS}")
    return errors


def _check(root, base):
    contents, inventory = _snapshot(root)
    if _POLICY not in contents:
        raise ValueError(f"missing tracked approval file {_POLICY}")
    baseline, approved = _policy(contents[_POLICY])
    errors = _docs_lock_errors(contents) + _native_lock_errors(contents)
    if base:
        previous, previous_inventory = _snapshot(root, base)
        _report_changes(previous_inventory, inventory)
        if _POLICY in previous:
            old_baseline, old_approved = _policy(previous[_POLICY])
        else:
            # Bootstrap against the packages already present at the MR base.
            old_baseline, old_approved = _package_names(previous_inventory), {}
        for ecosystem, name in sorted(baseline - old_baseline):
            errors.append(
                f"Frozen baseline grew with {ecosystem}:{name}. Record an approval instead."
            )
        for (ecosystem, name), (issue, reason) in sorted(approved.items()):
            if old_approved.get((ecosystem, name)) != (issue, reason):
                print(f"Approval for {ecosystem}:{name} cites issue #{issue}. Reason: {reason}")
    for ecosystem, name in sorted(_package_names(inventory) - baseline - approved.keys()):
        paths = ", ".join(
            path for path, kind, dep in sorted(inventory) if (kind, dep) == (ecosystem, name)
        )
        errors.append(
            f"Unapproved dependency {ecosystem}:{name} in {paths}. "
            f"Record the approval issue and reason in {_POLICY}. "
            "See CONTRIBUTING.md#dependency-approval."
        )
    return errors


def main():
    """Check the tracked working tree, optionally comparing it with the MR diff base."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="merge request diff base commit")
    args = parser.parse_args()
    try:
        root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
        base = None
        if args.base:
            base = _git(
                root, "rev-parse", "--verify", "--end-of-options", f"{args.base}^{{commit}}"
            ).strip()
        errors = _check(root, base)
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Dependency check failed: {error}\n")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Dependency approval and lock checks passed.")


if __name__ == "__main__":
    main()
