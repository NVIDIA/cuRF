# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack independent SAR PVP records with displaced fields, holes and unequal channels."""

import struct
import xml.etree.ElementTree as ET


def write_sar_metadata(path, mode="valid"):
    """Use 128-byte records; the large channel crosses the helper's 1 MiB staging boundary."""
    root = ET.Element("CPHD", {"xmlns": "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"})

    def item(parent, name, value):
        ET.SubElement(parent, name).text = str(value)

    vectors = (1, 1) if mode == "large_record" else (2, 1) if mode == "wide_record" else (12000, 5)
    record_bytes = (
        (64 << 20) + 8 if mode == "large_record" else (2 << 20) if mode == "wide_record" else 128
    )
    data = ET.SubElement(root, "Data")
    for key, value in (
        ("SignalArrayFormat", "CF8"),
        ("NumBytesPVP", record_bytes),
        ("NumCPHDChannels", 2),
    ):
        item(data, key, value)
    for channel, count in enumerate(vectors):
        node = ET.SubElement(data, "Channel")
        for key, value in (
            ("Identifier", f"channel-{channel}"),
            ("NumVectors", count),
            ("NumSamples", 2),
            ("PVPArrayByteOffset", sum(vectors[:channel]) * record_bytes),
            ("SignalArrayByteOffset", sum(vectors[:channel]) * 16),
        ):
            item(node, key, value)
    global_node = ET.SubElement(root, "Global")
    item(global_node, "DomainType", "FX")
    item(global_node, "SGN", 1)  # Native metadata extraction must not impose a processing sign.
    pvp = ET.SubElement(root, "PVP")
    for name, offset, size, fmt in (
        ("SCSS", 0, 1, "F8"),
        ("SIGNAL", 1, 1, "I8"),
        ("SC0", 3, 1, "F8"),
        ("TxPos", 6, 3, "X=F8;Y=F8;Z=F8;"),
        ("SRPPos", 10, 3, "X=F8;Y=F8;Z=F8;"),
        ("RcvPos", 13, 3, "X=F8;Y=F8;Z=F8;"),
    ):
        if (mode == "no_signal" and name == "SIGNAL") or (
            mode == "missing_srp" and name == "SRPPos"
        ):
            continue
        if mode == "wrong_order" and name == "TxPos":
            fmt = "Z=F8;Y=F8;X=F8;"
        if mode == "wrong_scalar" and name == "SC0":
            fmt = "I8"
        node = ET.SubElement(pvp, name)
        for key, value in (("Offset", offset), ("Size", size), ("Format", fmt)):
            item(node, key, value)
    xml = ET.tostring(root)
    assert len(xml) < 3000
    pvp_bytes = sum(vectors) * record_bytes
    signal_offset = ((4096 + pvp_bytes + 4095) // 4096) * 4096
    header = (
        f"CPHD/1.1.0\nXML_BLOCK_SIZE := {len(xml)}\nXML_BLOCK_BYTE_OFFSET := 1024\n"
        f"PVP_BLOCK_SIZE := {pvp_bytes}\nPVP_BLOCK_BYTE_OFFSET := 4096\n"
        f"SIGNAL_BLOCK_SIZE := {sum(vectors) * 16}\nSIGNAL_BLOCK_BYTE_OFFSET := "
        f"{signal_offset}\n\f\n"
    ).encode()
    with path.open("wb") as output:
        output.write(header)
        output.seek(1024)
        output.write(xml + b"\f\n")
        output.seek(4096)
        for channel, count in enumerate(vectors):
            for pulse in range(count):
                words = [42.0] * 16
                words[0] = 1e5 + pulse * 0.25
                words[3] = 9.6e9 + channel * 1e6 + pulse * 7
                words[6:9] = [6378137.125 + channel * 100000 + pulse, pulse + 0.25, -pulse - 2.0]
                words[10:13] = [6378137.0, pulse * 0.5, -20.0]
                words[13:16] = [words[6] + 100, words[7] + 1.5, words[8] + 3.5]
                if mode == "nonfinite" and pulse == 1:
                    words[6] = float("nan")
                record = bytearray(struct.pack(">16d", *words))
                struct.pack_into(">q", record, 8, pulse % 3)
                output.seek(4096 + (sum(vectors[:channel]) + pulse) * record_bytes)
                output.write(record)
        output.truncate(signal_offset + sum(vectors) * 16)
