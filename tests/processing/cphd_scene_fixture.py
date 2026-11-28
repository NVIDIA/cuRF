# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent point-target phase history in a structural CPHD fixture, not an authoring profile."""

import cmath
import math
import pathlib
import struct
import sys
import xml.etree.ElementTree as ET

NAMESPACE = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"
FIELDS = (
    ("SC0", 0, 1, "F8"),
    ("SCSS", 1, 1, "F8"),
    ("TxPos", 2, 3, "X=F8;Y=F8;Z=F8;"),
    ("RcvPos", 5, 3, "X=F8;Y=F8;Z=F8;"),
    ("SRPPos", 8, 3, "X=F8;Y=F8;Z=F8;"),
    ("AmpSF", 11, 1, "F8"),
    ("SIGNAL", 12, 1, "I8"),
)


def write(path, mode=""):
    """Use direct propagation and independent BE packing, including an off-center target."""
    pulses, samples, stride = 9, 31, 104
    root = ET.Element("CPHD", {"xmlns": NAMESPACE})
    data = ET.SubElement(root, "Data")
    for name, value in (
        ("SignalArrayFormat", "CF8"),
        ("NumBytesPVP", stride),
        ("NumCPHDChannels", 1),
    ):
        ET.SubElement(data, name).text = str(value)
    channel = ET.SubElement(data, "Channel")
    for name, value in (
        ("Identifier", "point-target"),
        ("NumVectors", pulses),
        ("NumSamples", samples),
        ("SignalArrayByteOffset", 0),
        ("PVPArrayByteOffset", 0),
    ):
        ET.SubElement(channel, name).text = str(value)
    global_node = ET.SubElement(root, "Global")
    ET.SubElement(global_node, "DomainType").text = "TOA" if mode == "toa" else "FX"
    ET.SubElement(global_node, "SGN").text = "1" if mode == "positive" else "-1"
    pvp = ET.SubElement(root, "PVP")
    for name, offset, size, fmt in FIELDS:
        node = ET.SubElement(pvp, name)
        for key, value in (("Offset", offset), ("Size", size), ("Format", fmt)):
            ET.SubElement(node, key).text = str(value)
    xml = ET.tostring(root)
    header = (
        f"CPHD/1.1.0\nXML_BLOCK_SIZE := {len(xml)}\nXML_BLOCK_BYTE_OFFSET := 1024\n"
        f"PVP_BLOCK_SIZE := {pulses * stride}\nPVP_BLOCK_BYTE_OFFSET := 4096\n"
        f"SIGNAL_BLOCK_SIZE := {pulses * samples * 8}\nSIGNAL_BLOCK_BYTE_OFFSET := 8192\n\f\n"
    ).encode()
    reference = (6378137.0, 0.0, 0.0)
    target = (6378137.0, 2.0, -2.0)  # Grid row 2, column 0.
    assert len(xml) < 3070
    with path.open("wb") as stream:
        stream.write(header)
        stream.seek(1024)
        stream.write(xml + b"\f\n")
        for pulse in range(pulses):
            position = (6438137.0, 120000.0 + 50 * (pulse - 4), 40000.0)
            first = 9.45e9 + pulse * (1e6 if mode == "axis" else 0.001)
            step = 10e6 + pulse * 0.00001
            receive = position
            if mode == "separate":
                receive = (position[0], position[1] + 60_000, -40_000.0)
                first, step = 9.45e9, 10e6
            amp = (0.5, 2.0, 1.0)[pulse % 3]
            valid = 0 if mode == "invalid" and pulse == 4 else 1
            stream.seek(4096 + pulse * stride)
            stream.write(
                struct.pack(">12dq", first, step, *position, *receive, *reference, amp, valid)
            )
            path_difference = sum(
                math.dist(sensor, target) - math.dist(sensor, reference)
                for sensor in (position, receive)
            )
            stream.seek(8192 + pulse * samples * 8)
            for sample in range(samples):
                value = (
                    cmath.exp(-2j * math.pi * (first + sample * step) * path_difference / 299792458)
                    / amp
                )
                stream.write(struct.pack(">ff", value.real, value.imag))


def main():
    """Run the cphd scene fixture qualification."""
    directory = pathlib.Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    for mode in ("", "axis", "positive", "invalid", "toa", "separate"):
        write(directory / ("scene" + ("_" + mode if mode else "") + ".cphd"), mode)
    (directory / "scene.grid").write_text("3 3\n6378137 -2 -2\n0 2 0\n0 0 2\n")


if __name__ == "__main__":
    main()
