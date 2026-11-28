# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks that no stage depends on a concrete model class.

Rules, over the C++ and CUDA sources of every plug-in directory given:

1. A stage source (one that registers a stage with ``add_stage(`` or defines
   a class deriving from ``IStage``) may ``dynamic_cast`` only to an ``I*``
   contract interface, and may ``static_cast`` or ``reinterpret_cast`` a model
   binding (an operand naming ``bindings`` or ``models``) only to one.
2. Any other source may cast to a concrete class only when that class is
   defined in the same file: a model implementation may cast an ``IModel&``
   to its own class (``SarReference`` in ``matched_reference.cpp``).

Comments and string literals are ignored. The checker first runs on planted
violations and fails if it misses one, then scans the tree. Exit status 0
means the tree passes.
"""

import argparse
import re
import sys
from pathlib import Path

SUFFIXES = {".cpp", ".cu", ".hpp", ".cuh", ".h"}
CAST = re.compile(r"\b(dynamic|static|reinterpret)_cast\s*<")
INTERFACE = re.compile(r"^(?:const\s+)?(?:curf::)?I[A-Z]\w*\s*[*&]$")
CLASS_TARGET = re.compile(r"^(?:const\s+)?(?:[\w:]+::)?([A-Za-z_]\w*)\s*[*&]$")
BINDING = re.compile(r"\b(bindings|models)\b")
STAGE = re.compile(r"\badd_stage\s*\(|\bpublic\s+IStage\b")


def strip_comments_and_strings(text):
    """The source with comments and string/char literals blanked, newlines kept."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:end]))
            i = end
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(c + " " * max(0, min(j, n) - i - 1) + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def matching(text, start, open_char, close_char):
    """Index just past the bracket that closes the one at `start`."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_char:
            depth += 1
        elif text[i] == close_char:
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def casts(code):
    """(kind, target type, operand, line) for every named cast in `code`."""
    for match in CAST.finditer(code):
        type_start = match.end() - 1
        type_end = matching(code, type_start, "<", ">")
        target = " ".join(code[type_start + 1 : type_end - 1].split())
        rest = code[type_end:].lstrip()
        operand = ""
        if rest.startswith("("):
            open_at = code.index("(", type_end)
            operand = code[open_at : matching(code, open_at, "(", ")")]
        yield match.group(1), target, operand, code.count("\n", 0, match.start()) + 1


def violations(name, text):
    """Rule violations in one source file, as `name:line: message` strings."""
    code = strip_comments_and_strings(text)
    stage = bool(STAGE.search(code))
    found = []
    for kind, target, operand, line in casts(code):
        pointer_or_reference = target.endswith("*") or target.endswith("&")
        if not pointer_or_reference or INTERFACE.match(target):
            continue
        if kind != "dynamic" and not BINDING.search(operand):
            continue
        if stage:
            found.append(
                f"{name}:{line}: stage source casts a model to {target}; "
                "use its I* contract interface"
            )
            continue
        own = CLASS_TARGET.match(target)
        if kind == "dynamic" and own:
            defined = re.search(rf"\b(class|struct)\s+{re.escape(own.group(1))}\b[^;{{]*{{", code)
            if defined:
                continue
        found.append(
            f"{name}:{line}: casts to {target}, which is neither an I* interface "
            "nor a class defined in this file"
        )
    return found


PLANTED = [
    (
        "stage_dynamic.cpp",
        "Status register(Registry& r) { return r.add_stage({}); }\n"
        "void f(const ModelBindings& bindings) { "
        "dynamic_cast<const Synthesizer*>(bindings.at(0)); }\n",
    ),
    (
        "stage_static.cu",
        "class S final : public IStage {};\n"
        "void f(const ModelBindings& bindings) { static_cast<Points*>(bindings.at(1)); }\n",
    ),
    ("helper.hpp", "inline void f(IModel& model) { dynamic_cast<Antenna&>(model); }\n"),
]
ALLOWED = [
    (
        "stage_ok.cpp",
        "Status register(Registry& r) { return r.add_stage({}); }\n"
        "// dynamic_cast<Synthesizer*>(bindings.at(0)) in a comment\n"
        "void f(const ModelBindings& bindings, double x) {\n"
        "  dynamic_cast<const IWaveform*>(bindings.at(0));\n"
        "  static_cast<std::int64_t>(x);\n"
        "}\n",
    ),
    (
        "own_model.cpp",
        "class Reference final : public IModel { int x; };\n"
        "void f(IModel& model) { dynamic_cast<Reference*>(&model); }\n",
    ),
]


def self_test():
    """True when every planted violation is caught and no allowed sample is."""
    ok = True
    for name, text in PLANTED:
        if not violations(name, text):
            print(f"self-test: planted violation {name} was not detected", file=sys.stderr)
            ok = False
    for name, text in ALLOWED:
        for problem in violations(name, text):
            print(f"self-test: false positive {problem}", file=sys.stderr)
            ok = False
    return ok


def main():
    """Self-test the scanner, then report concrete model casts under the given roots."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="+", type=Path, help="plugin source directories")
    args = parser.parse_args()
    if not self_test():
        return 1

    problems, scanned = [], 0
    for root in args.roots:
        if not root.is_dir():
            print(f"missing source directory {root}", file=sys.stderr)
            return 1
        for path in sorted(root.rglob("*")):
            if path.suffix not in SUFFIXES or "data" in path.relative_to(root).parts:
                continue
            scanned += 1
            problems += violations(str(path), path.read_text(encoding="utf-8"))
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{scanned} plugin sources scanned, {len(problems)} concrete model casts")
    return 1 if problems or not scanned else 0


if __name__ == "__main__":
    sys.exit(main())
