# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject the previous project name in tracked paths and file contents."""

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    """Return a failing status if a tracked path or file uses the previous name."""
    top_level = subprocess.check_output(["git", "rev-parse", "--show-toplevel"])
    root = Path(os.fsdecode(top_level.removesuffix(b"\n")))
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).split(b"\0")
    # Keep the forbidden spelling out of the source tree.
    forbidden = b"cu" + b"radar"
    failed = False
    for name in filter(None, paths):
        path = root / os.fsdecode(name)
        if forbidden in name.lower():
            print(f"Previous project name in path: {os.fsdecode(name)}", file=sys.stderr)
            failed = True
        if path.is_symlink():
            data = os.fsencode(os.readlink(path))
        elif path.is_dir():
            continue  # Gitlinks are checked by the linked repository.
        else:
            data = path.read_bytes()
        if forbidden in data.lower():
            print(f"Previous project name in contents: {os.fsdecode(name)}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
