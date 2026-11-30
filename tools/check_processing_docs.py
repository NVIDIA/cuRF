# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check maintained Markdown links and public C declarations for checked exports."""

from __future__ import annotations

import argparse
import html
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

from docs_inventory import release_pages
from docs_markdown import chunks, inline_links, publication_errors


def prose(text: str) -> str:
    """Remove fenced examples before checking authored links and heading anchors."""
    text = re.sub(r"(?s)<!--.*?-->", "", text)
    return "".join(part if authored else "\n" for authored, part in chunks(text))


def anchors(text: str) -> set[str]:
    """Collect GitHub-style heading IDs, including deterministic duplicate suffixes."""
    seen: Counter[str] = Counter()
    result = set(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)', text))
    for heading in re.findall(r"(?m)^#{1,6}\s+(.+?)\s*#*\s*$", prose(text)):
        value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", heading)
        value = re.sub(r"<[^>]+>", "", html.unescape(value)).lower()
        value = "".join(c for c in value if c.isalnum() or c in "_ -")
        slug = value.replace(" ", "-")
        count = seen[slug]
        seen[slug] += 1
        result.add(f"{slug}-{count}" if count else slug)
    return result


def link_errors(path: Path) -> list[str]:
    """Check local file and Markdown-anchor targets without fetching optional evidence."""
    errors = []
    for match in inline_links(prose(path.read_text())):
        target = html.unescape(match[2].removeprefix("<").removesuffix(">"))
        parts = urlsplit(target)
        if parts.scheme or parts.netloc:
            continue
        file = (path.parent / unquote(parts.path)).resolve() if parts.path else path
        if not file.exists():
            errors.append(f"{path}: missing target {target}")
        elif parts.fragment and file.suffix == ".md":
            fragment = unquote(parts.fragment)
            if fragment not in anchors(file.read_text()):
                errors.append(f"{path}: missing anchor {target}")
    return errors


def inventory_errors(root: Path) -> list[str]:
    """Check checked export maps against the installed public header sources."""
    errors = []
    expected = []
    for name in ("exports.map", "io_exports.map", "sicd_exports.map"):
        path = root / "cmake/core" / name
        if not path.is_file():
            errors.append(f"Missing source export map: {path}")
            continue
        expected.extend(re.findall(r"(?m)^\s*(curf_\w+);", path.read_text()))
    headers = "\n".join(path.read_text() for path in (root / "include/curf").rglob("*.h"))
    undeclared = sorted(name for name in set(expected) if not re.search(rf"\b{name}\s*\(", headers))
    duplicates = sorted(name for name, count in Counter(expected).items() if count > 1)
    if undeclared:
        errors.append(f"Checked C exports without public C declarations: {undeclared}")
    if duplicates:
        errors.append(f"Duplicate checked C exports: {duplicates}")
    if not expected:
        errors.append("No checked C exports found")
    return errors


def main() -> int:
    """Audit source or installed Markdown. The installed tree lacks source export maps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--links-only", action="store_true")
    parser.add_argument("--published", action="store_true", help="also check release-facing text")
    args = parser.parse_args()
    root = args.root.resolve()
    paths = [root / "README.md"]
    for directory in ("docs", "examples"):
        paths.extend(sorted((root / directory).rglob("*.md")))
    if not args.links_only:
        paths.extend(root / name for name in ("CONTRIBUTING.md", "SECURITY.md"))
        for directory in ("container", "skills", "src", "tests", "tools"):
            paths.extend(sorted((root / directory).rglob("*.md")))
    if any(not path.is_file() for path in paths) or not (root / "docs/README.md").is_file():
        parser.error("Expected an SDK source or installed documentation root")
    errors = [error for path in paths for error in link_errors(path)]
    if args.published:
        if args.links_only:
            published = sorted(root.rglob("*.md"))
            for path in published:
                relative = path.relative_to(root).as_posix()
                if relative == "docs/style-guide.md" or relative.startswith(
                    ("docs/internal/", "docs/validation/")
                ):
                    errors.append(f"{path}: maintainer documentation in installed SDK")
        else:
            source_pages = release_pages(root) | {
                "README.md",
                "docs/README.md",
                "examples/README.md",
            }
            published = [
                path for path in paths if path.relative_to(root).as_posix() in source_pages
            ]
        errors.extend(
            f"{path}:{line}: internal reference {value}"
            for path in published
            for line, value in publication_errors(path.read_text())
        )
    if not args.links_only:
        errors += inventory_errors(root)
    for error in errors:
        print(error)
    print(f"Checked {len(paths)} Markdown pages; {len(errors)} errors")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
