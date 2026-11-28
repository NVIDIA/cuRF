# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a SICD writer probe with a fresh destination."""

import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

if __name__ == "__main__":
    Path(sys.argv[1]).unlink(missing_ok=True)
    subprocess.run(sys.argv[2:], check=True)

    if Path(sys.argv[1]).stem == "rectangle-crop":
        data = Path(sys.argv[1]).read_bytes()
        xml = ElementTree.fromstring(data[data.index(b"<SICD") :])
        points = xml.findall("{*}ImageData/{*}ValidData/{*}Vertex")
        assert [(p.findtext("{*}Row"), p.findtext("{*}Col")) for p in points] == [
            ("0", "0"),
            ("0", "19"),
            ("19", "19"),
            ("19", "0"),
        ]
