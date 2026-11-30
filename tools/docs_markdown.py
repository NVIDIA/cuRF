# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize prose and inline links in repository Markdown."""

import re
from collections.abc import Iterator

FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
VERBATIM = {
    "{code}",
    "{code-block}",
    "{sourcecode}",
    "{literalinclude}",
    "{parsed-literal}",
    "{math}",
}
LINK = re.compile(r'(!?\[[^\[\]]*\]\()(<[^>\n]+>|[^\s)]+)((?:\s+"[^"\n]*")?\))')
BLOCK_TICKS = re.compile(r"(?m)^ {0,3}`{3,}")
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(?:(?!\n[ \t]*\n).)*?(?<!`)\1(?!`)", re.S)


def chunks(text: str) -> Iterator[tuple[bool, str]]:
    """Yield Markdown chunks, marking literal fenced blocks as non-prose."""
    prose, literal, directives = [], [], []
    delimiter = None
    for line in text.splitlines(keepends=True):
        fence = FENCE.match(line)
        if delimiter is not None:
            literal.append(line)
            if fence and fence[1].startswith(delimiter) and not fence[2].strip():
                yield False, "".join(literal)
                literal, delimiter = [], None
            continue
        if not fence:
            prose.append(line)
            continue
        info = fence[2].strip()
        if directives and fence[1].startswith(directives[-1]) and not info:
            directives.pop()
        elif info.startswith("{") and info.split(maxsplit=1)[0] not in VERBATIM:
            directives.append(fence[1])
        else:
            yield True, "".join(prose)
            prose, literal, delimiter = [], [line], fence[1]
            continue
        prose.append(line)
    if literal:
        yield False, "".join(literal)
    if prose:
        yield True, "".join(prose)


def outside_code(text: str, pattern: re.Pattern[str]) -> Iterator[re.Match[str]]:
    """Find matches outside inline code, retaining offsets into the original text."""
    masked = BLOCK_TICKS.sub(lambda fence: " " * len(fence[0]), text)
    spans = iter(CODE_SPAN.finditer(masked))
    span = next(spans, None)
    for match in pattern.finditer(text):
        while span is not None and span.end() <= match.start():
            span = next(spans, None)
        if span is None or span.start() > match.start():
            yield match


def inline_links(text: str) -> Iterator[re.Match[str]]:
    """Find links outside code spans, while allowing inline code in link labels."""
    return outside_code(text, LINK)


INTERNAL_TRACKER = re.compile(
    r"gitlab-master|(?<![\w&/`\"(#])#\d{1,3}\b|(?<!\w)!\d{1,3}\b"
    r"|\bM\d{1,2}[a-z]?\b|\bMR\b|[Mm]erge request|\bGitLab\b|\b[Ii]ssues? \d"
    r"|\b[Pp]ipelines? \d{5,}"
)
# Commit hashes: 7-40 hex digits with letters, not a decimal mantissa such as 380649e.
# A line naming a public upstream project may cite that project's commits.
UPSTREAM_PROJECT = re.compile(r"\b(MatX|CCCL|TinyXML2|tinyxml2)\b")
COMMIT_HASH = re.compile(r"(?<![\w.-])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,40}(?![\w.-])")


def internal_reference(line):
    """Return an internal tracker item or commit hash named on a published line."""
    found = INTERNAL_TRACKER.search(line)
    if found:
        return found.group(0)
    if UPSTREAM_PROJECT.search(line):
        return None
    for found in COMMIT_HASH.finditer(line):
        if not re.fullmatch(r"\d+e\d*", found.group(0)):
            return found.group(0)
    return None


def publication_errors(text: str) -> Iterator[tuple[int, str]]:
    """Report repository-only identifiers in user-facing source Markdown."""
    public = re.sub(r"\[[^\]\n]*\]\(https://(?!gitlab-master)[^)\s]+\)", "", text)
    for index, line in enumerate(public.splitlines(), start=1):
        if found := internal_reference(line):
            yield index, found
