# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independently pack bounded schema-valid CPHD authoring inputs from a third-party example."""

import copy
import pathlib
import struct
import sys
import xml.etree.ElementTree as ET

NS = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"
ET.register_namespace("", NS)


def tag(name):
    """Qualify an XML element name with the CPHD namespace."""
    return f"{{{NS}}}{name}"


def set_value(node, path, value):
    """Set the text of one existing namespaced metadata element."""
    node.find("/".join(tag(part) for part in path.split("/"))).text = str(value)


def quoted(value):
    """Escape a string as a C++ fixture literal."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def metadata_entries(root, path):
    """Write plain owned values; C++ test construction does not use cuRF XML import."""
    entries = []

    def visit(node, parent):
        index = len(entries)
        entries.append((parent, 0, node.tag.removeprefix(f"{{{NS}}}"), ""))
        if parent == 2**64 - 1:
            entries.append((index, 1, "xmlns", NS))
        for name, value in node.attrib.items():
            entries.append((index, 1, name, value))
        if node.text and node.text.strip():
            entries.append((index, 2, "", node.text))
        for child in node:
            visit(child, index)
            if child.tail and child.tail.strip():
                entries.append((index, 2, "", child.tail))

    visit(root, 2**64 - 1)
    with path.open("w") as stream:
        stream.write(f"{len(entries)}\n")
        for parent, kind, name, value in entries:
            stream.write(f"{parent} {kind} {quoted(name)} {quoted(value)}\n")


def generate(directory):
    """Write independent CPHD authoring and metadata fixtures."""
    source = pathlib.Path(__file__).parent / "fixtures/cphd/example-1.1.0.xml"
    for encoding in ("CF8", "CI4", "CI2"):
        for domain in ("FX", "TOA"):
            for sign in (-1, 1):
                root = ET.parse(source).getroot()
                set_value(root, "Global/DomainType", domain)
                set_value(root, "Global/SGN", sign)
                data = root.find(tag("Data"))
                set_value(data, "SignalArrayFormat", encoding)
                set_value(data, "NumCPHDChannels", 2)
                first_channel = data.find(tag("Channel"))
                second = copy.deepcopy(first_channel)
                set_value(second, "Identifier", "2")
                data.insert(list(data).index(first_channel) + 1, second)
                channels = data.findall(tag("Channel"))
                vectors, samples = (3, 2), (5, 7)
                # Native AmpSF is added at the end of each record, independently of XML order.
                record_bytes = int(data.findtext(tag("NumBytesPVP")))
                pvp = root.find(tag("PVP"))
                amp = ET.Element(tag("AmpSF"))
                for name, value in (("Offset", record_bytes // 8), ("Size", 1), ("Format", "F8")):
                    ET.SubElement(amp, tag(name)).text = str(value)
                pvp.insert(list(pvp).index(pvp.find(tag("SRPPos"))) + 1, amp)
                record_bytes += 8
                set_value(data, "NumBytesPVP", record_bytes)
                channel_meta = root.find(tag("Channel"))
                parameters = channel_meta.find(tag("Parameters"))
                other = copy.deepcopy(parameters)
                set_value(other, "Identifier", "2")
                channel_meta.append(other)
                native_signal, native_pvp = bytearray(), bytearray()
                for ch, node in enumerate(channels):
                    for name, value in (
                        ("NumVectors", vectors[ch]),
                        ("NumSamples", samples[ch]),
                        ("SignalArrayByteOffset", len(native_signal)),
                        ("PVPArrayByteOffset", len(native_pvp)),
                    ):
                        set_value(node, name, value)
                    for row in range(vectors[ch]):
                        record = bytearray(record_bytes)
                        struct.pack_into(">d", record, record_bytes - 8, (0.5, 2, -1)[row])
                        native_pvp.extend(record)
                        for col in range(samples[ch]):
                            if encoding == "CF8":
                                pair = (ch * 10 + row + col / 4, -ch * 10 - row - col / 2)
                            else:
                                limit = 32768 if encoding == "CI4" else 128
                                pair = (
                                    -limit + ch * 10 + row + col,
                                    limit - 1 - ch * 10 - row - col,
                                )
                            native_signal.extend(
                                struct.pack(
                                    {"CF8": ">ff", "CI4": ">hh", "CI2": ">bb"}[encoding], *pair
                                )
                            )
                support = bytearray()
                for node in data.findall(tag("SupportArray")):
                    set_value(node, "NumRows", 2)
                    set_value(node, "NumCols", 3)
                    set_value(node, "ArrayByteOffset", len(support))
                    support.extend(struct.pack(">12f", *[x / 4 for x in range(12)]))
                xml = ET.tostring(root, encoding="utf-8")
                name = f"author_{encoding}_{domain}_{sign}"
                metadata_entries(root, directory / f"{name}.metadata")
                # Deliberate padding separates blocks and verifies recomputed output layout.
                xml_offset = 4096
                support_offset = ((xml_offset + len(xml) + 65) // 64) * 64
                pvp_offset = support_offset + len(support) + 64
                signal_offset = pvp_offset + len(native_pvp) + 64
                header = (
                    "CPHD/1.1.0\n"
                    f"XML_BLOCK_SIZE := {len(xml)}\nXML_BLOCK_BYTE_OFFSET := {xml_offset}\n"
                    f"SUPPORT_BLOCK_SIZE := {len(support)}\nSUPPORT_BLOCK_BYTE_OFFSET := "
                    f"{support_offset}\n"
                    f"PVP_BLOCK_SIZE := {len(native_pvp)}\nPVP_BLOCK_BYTE_OFFSET := {pvp_offset}\n"
                    f"SIGNAL_BLOCK_SIZE := {len(native_signal)}\nSIGNAL_BLOCK_BYTE_OFFSET := "
                    f"{signal_offset}\n"
                    "CLASSIFICATION := UNCLASSIFIED\nRELEASE_INFO := UNRESTRICTED\n\f\n"
                ).encode()
                with (directory / f"{name}.cphd").open("wb") as stream:
                    stream.write(header)
                    for offset, payload in (
                        (xml_offset, xml + b"\f\n"),
                        (support_offset, support),
                        (pvp_offset, native_pvp),
                        (signal_offset, native_signal),
                    ):
                        stream.seek(offset)
                        stream.write(payload)


if __name__ == "__main__":
    directory = pathlib.Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    generate(directory)
