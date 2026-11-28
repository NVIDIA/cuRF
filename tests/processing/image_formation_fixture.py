# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent CPHD phase-error scenes for the installed image-formation application."""

import cmath
import math
import pathlib
import struct
import xml.etree.ElementTree as ET

from cphd_scene_fixture import FIELDS, NAMESPACE

PULSES, SAMPLES = 128, 64
LIGHT_SPEED = 299792458.0


def phase_error(pulse, pulses=PULSES):
    """Independent non-affine phase error, with no library phase-application call."""
    x = pulse / pulses
    return 2 * math.cos(2 * math.pi * x + math.pi / 4) + 0.25 * (x - 0.5) ** 2


def write(path, mode, pulses=PULSES):
    """Pack structural CPHD directly; this test fixture is not full schema certification."""
    root = ET.Element("CPHD", {"xmlns": NAMESPACE})
    data = ET.SubElement(root, "Data")
    for key, value in (("SignalArrayFormat", "CF8"), ("NumBytesPVP", 104), ("NumCPHDChannels", 1)):
        ET.SubElement(data, key).text = str(value)
    channel = ET.SubElement(data, "Channel")
    for key, value in (
        ("Identifier", "autofocus-targets"),
        ("NumVectors", pulses),
        ("NumSamples", SAMPLES),
        ("SignalArrayByteOffset", 0),
        ("PVPArrayByteOffset", 0),
    ):
        ET.SubElement(channel, key).text = str(value)
    global_node = ET.SubElement(root, "Global")
    ET.SubElement(global_node, "DomainType").text = "FX"
    ET.SubElement(global_node, "SGN").text = "1" if mode == "positive" else "-1"
    pvp = ET.SubElement(root, "PVP")
    for name, offset, size, fmt in FIELDS:
        node = ET.SubElement(pvp, name)
        for key, value in (("Offset", offset), ("Size", size), ("Format", fmt)):
            ET.SubElement(node, key).text = str(value)
    xml = ET.tostring(root)
    assert len(xml) < 3000
    header = (
        f"CPHD/1.1.0\nXML_BLOCK_SIZE := {len(xml)}\nXML_BLOCK_BYTE_OFFSET := 1024\n"
        f"PVP_BLOCK_SIZE := {pulses * 104}\nPVP_BLOCK_BYTE_OFFSET := 4096\n"
        f"SIGNAL_BLOCK_SIZE := {pulses * SAMPLES * 8}\nSIGNAL_BLOCK_BYTE_OFFSET := 65536\n\f\n"
    ).encode()
    reference = (6378137.0, 0.0, 0.0)
    # Independent closed-form WGS84 h=0 ellipsoid intersection at the equatorial centre.
    # The fixture does not call cuRF's inverse/projection or reuse its Newton solver.
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    targets = []
    for row, column in ((40, 40), (52, 52), (64, 64), (77, 77), (90, 90)):
        y, z = (column - 63.5) * 16, (row - 63.5) * 16
        targets.append((a * math.sqrt(1 - y * y / (a * a) - z * z / (b * b)), y, z))
    first_hz, step_hz = LIGHT_SPEED / 0.03 - (SAMPLES // 2) * 1e5, 1e5
    half_baseline = 100000.0 if mode == "midpoint" else 19.5
    with pathlib.Path(path).open("wb") as output:
        output.write(header)
        output.seek(1024)
        output.write(xml + b"\f\n")
        for pulse in range(pulses):
            along = (pulse - (pulses - 1) // 2) * 2
            if mode == "nonuniform" and pulse == 64:
                along += 0.5
            position = (reference[0] + 600000.0, along, 800000.0)
            transmit = (position[0], along - half_baseline, position[2])
            receive = (position[0], along + half_baseline, position[2])
            hz = first_hz + (1e6 if mode == "axis" and pulse == 64 else 0)
            native_step = step_hz
            if mode == "drift":
                hz += 0.001 * pulse
                native_step -= 0.002 * pulse / (SAMPLES - 1)
            amp = (0.5, 2.0, 1.0)[pulse % 3]
            output.seek(4096 + pulse * 104)
            output.write(
                struct.pack(">12dq", hz, native_step, *transmit, *receive, *reference, amp, 1)
            )
            differences = [
                0.5
                * (
                    math.dist(transmit, target)
                    + math.dist(receive, target)
                    - math.dist(transmit, reference)
                    - math.dist(receive, reference)
                )
                for target in targets
            ]
            output.seek(65536 + pulse * SAMPLES * 8)
            error = phase_error(pulse, pulses) if mode == "corrupt" else 0
            for sample in range(SAMPLES):
                value = (
                    sum(
                        (1 + 0.17 * index)
                        * cmath.exp(
                            1j
                            * (
                                0.1 * index
                                - 4 * math.pi * (hz + sample * native_step) * delta / LIGHT_SPEED
                                + error
                            )
                        )
                        for index, delta in enumerate(differences)
                    )
                    / amp
                )
                output.write(struct.pack(">ff", value.real, value.imag))
