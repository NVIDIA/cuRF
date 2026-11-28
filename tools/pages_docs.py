# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt repository-relative Markdown links for the rendered Pages site."""

import os
import posixpath
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor
from mkdocs.exceptions import PluginError


class PagesLinks(Treeprocessor):
    """Preserve heading fragments and resolve links to the repository."""

    def __init__(self, md, page, config):
        super().__init__(md)
        self.page = page
        self.docs = Path(config.docs_dir)
        self.repo = Path(config.config_file_path).parent
        self.source_url = os.environ["DOCS_SOURCE_URL"].rstrip("/")
        self.revision = os.environ["DOCS_SOURCE_REVISION"]

    def run(self, root):
        """Adapt headings and links before MkDocs resolves page URLs."""
        used_ids = {element.get("id") for element in root.iter() if "id" in element.attrib}
        for element in root.iter():
            if re.fullmatch(r"h[1-6]", element.tag) and "id" not in element.attrib:
                # Preserve GitHub-style fragments already used by the Markdown.
                title = "".join(element.itertext()).strip().lower()
                base = re.sub(r"[^\w -]", "", title).replace(" ", "-")
                anchor = base
                suffix = 1
                while anchor in used_ids:
                    anchor = f"{base}-{suffix}"
                    suffix += 1
                element.set("id", anchor)
                used_ids.add(anchor)

            if element.tag != "a" or not (url := element.get("href")):
                continue
            parts = urlsplit(url)
            if parts.scheme or parts.netloc or not parts.path or parts.path.startswith("/"):
                continue
            target = posixpath.normpath(
                posixpath.join(
                    posixpath.dirname(self.page.file.src_uri),
                    unquote(parts.path),
                )
            )
            if target == ".." or target.startswith("../"):
                resolved = (self.docs / target).resolve()
                if not resolved.is_relative_to(self.repo) or not resolved.exists():
                    raise PluginError(f"{self.page.file.src_uri}: invalid repository link {url}")
                path = quote(resolved.relative_to(self.repo).as_posix())
                kind = "tree" if resolved.is_dir() else "blob"
                path = f"/{kind}/{self.revision}/{path}"
                link = urlunsplit(("", "", path, parts.query, parts.fragment))
                element.set("href", self.source_url + link)


class PagesExtension(Extension):
    """Register the cuRF Markdown tree processor for this page."""

    def __init__(self, page, config):
        super().__init__()
        self.page = page
        self.config = config

    def extendMarkdown(self, md):  # noqa: N802
        """Register the processor after Markdown has parsed inline links."""
        md.treeprocessors.register(PagesLinks(md, self.page, self.config), "curf_pages", 15)


def on_page_markdown(markdown, *, page, config, **kwargs):
    """Install the extension with the current page context."""
    config.markdown_extensions.append(PagesExtension(page, config))


def on_page_content(html, *, page, config, **kwargs):
    """Remove the page-specific extension after rendering."""
    config.markdown_extensions.pop()
