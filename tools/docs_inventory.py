# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select Markdown pages for the source release checks."""

from pathlib import Path

SECTIONS = ("tutorials", "how-to", "reference", "explanation")

# Example READMEs that receive the release diagnostics. Studies and benchmark data
# stay in the repository.
EXAMPLES = (
    "core",
    "core/pulse-doppler",
    "core/fmcw-range-doppler",
    "simulation",
    "simulation/scenarios",
    "simulation/scenarios/fmcw",
    "simulation/scenarios/pulse-doppler",
    "simulation/scenarios/land-clutter",
    "simulation/scenarios/sar",
    "simulation/scenarios/maritime",
    "simulation/pipelines",
    "simulation/plugins",
    "simulation/tools",
    "simulation-to-processing",
    "simulation/scenarios/land-clutter/fmcw",
    "simulation/scenarios/fmcw/point-target",
    "simulation/scenarios/fmcw/tdm-mimo",
    "simulation-to-processing/ddm-mimo",
    "simulation/scenarios/pulse-doppler/point-target",
    "simulation/scenarios/pulse-doppler/receiver-hardware",
    "simulation/scenarios/pulse-doppler/bistatic",
    "simulation/scenarios/land-clutter/pulse-doppler",
    "simulation/pipelines/dwell-timing",
    "simulation/scenarios/sar/spotlight",
    "simulation/scenarios/sar/complex-scene",
    "simulation/scenarios/sar/rural-scene",
    "simulation/tools/ocean-surface",
    "simulation/scenarios/maritime/sea-clutter-sar",
    "simulation/scenarios/maritime/ship-sea-sar",
    "simulation/scenarios/maritime/wake-sar",
    "simulation/embedded",
    "simulation-to-processing/pulse-doppler",
    "simulation/embedded/bistatic",
    "simulation/embedded/fmcw-mimo",
    "simulation/embedded/sar",
    "simulation/embedded/motion-models",
    "simulation/embedded/land-clutter",
    "simulation/embedded/terrain-sar",
    "simulation/embedded/sea-clutter",
    "simulation/embedded/meshes",
    "simulation/embedded/vessel-wake",
    "simulation/embedded/ship-motion",
    "simulation/embedded/closed-loop",
    "core/sar",
    "core/sicd",
    "simulation/plugins/custom-cfar",
    "simulation/plugins/radar-effects",
)


def release_pages(root: Path) -> set[str]:
    """List the repository Markdown pages that receive release checks."""
    pages = {"docs/index.md"}
    docs = root / "docs"
    for section in SECTIONS:
        for path in sorted((docs / section).rglob("*.md")):
            pages.add(path.relative_to(root).as_posix())
    for example in EXAMPLES:
        readme = root / "examples" / example / "README.md"
        if not readme.is_file():
            raise SystemExit(f"EXAMPLES names {example}, which has no README.md")
        pages.add(readme.relative_to(root).as_posix())
    return pages
