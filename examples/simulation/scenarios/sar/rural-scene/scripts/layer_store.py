# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record a case's layer export and keep one export per surface (check D2).

    python scripts/layer_store.py RUN_DIR CASE

Writes RUN_DIR/CASE/layers.sha256.json with the SHA-256 of every file of CASE/layers (the layer
files, instances.bin and layers.json). When an earlier case of the run with the same surface
parameters kept its export and every hash matches, this case's layer files are deleted (the
record names that case as `source`; the review reads the layers there). A difference keeps both
exports, and check D2 reports it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            hasher.update(block)
    return hasher.hexdigest()


def surface_of(directory):
    record = json.loads((directory / "case.json").read_text())
    surface = dict((record.get("terrain") or {}).get("surface") or {})
    surface.pop("layers_export", None)
    return json.dumps(surface, sort_keys=True)


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    run, name = Path(argv[1]), argv[2]
    directory = run / name
    layers = directory / "layers"
    if not (layers / "layers.json").exists():
        print(f"{name}: no layer export")
        return 0
    files = {p.name: digest(p) for p in sorted(layers.iterdir()) if p.is_file()}
    record = {"files": files, "source": None}
    surface = surface_of(directory)
    for other in sorted(run.glob("*/layers.sha256.json")):
        if other.parent == directory:
            continue
        kept = json.loads(other.read_text())
        if kept.get("source") is None and surface_of(other.parent) == surface and kept["files"] == files:
            record["source"] = other.parent.name
            for path in layers.iterdir():
                if path.is_file() and path.name != "layers.json":
                    path.unlink()
            break
    (directory / "layers.sha256.json").write_text(json.dumps(record, indent=2))
    print(f"{name}: {len(files)} layer files" + (f", identical to {record['source']} (removed)" if record["source"] else ", kept"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
