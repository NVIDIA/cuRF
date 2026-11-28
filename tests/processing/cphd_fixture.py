# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent struct-packed structural fixtures; these are not full schema-valid products."""

import pathlib
import struct
import sys
import xml.etree.ElementTree as ET

from cphd_authoring_fixture import generate as generate_authoring
from cphd_sar_metadata_fixture import write_sar_metadata

NAMESPACE = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"


def write(
    path,
    *,
    sign=-1,
    encoding="CF8",
    domain="FX",
    malformed="",
    prefix=False,
    character_reference="",
):
    """Serialize bytes independently of cuRF, including extreme native integer values."""
    root = ET.Element("CPHD", {"xmlns": NAMESPACE})

    def item(parent, name, value):
        ET.SubElement(parent, name).text = (
            f"+{value}"
            if malformed == "plus" and isinstance(value, int) and value >= 0
            else str(value)
        )

    record_bytes = 104 if malformed == "nested" else 40
    vectors = [3, 2] if malformed == "unequal" else [3, 3]
    samples = [3, 4] if malformed == "unequal" else [3, 3]
    width = {"CF8": 8, "CI4": 4, "CI2": 2}[encoding]
    signal_bytes = sum(v * s * width for v, s in zip(vectors, samples, strict=False))
    pvp_bytes = sum(vectors) * record_bytes
    data = ET.SubElement(root, "Data")
    item(data, "SignalArrayFormat", encoding)
    item(data, "NumBytesPVP", record_bytes)
    item(data, "NumCPHDChannels", 2)
    for i in range(2):
        node = ET.SubElement(data, "Channel")
        for name, value in (
            ("Identifier", f"channel-{i}"),
            ("NumVectors", vectors[i]),
            ("NumSamples", samples[i]),
            (
                "SignalArrayByteOffset",
                sum(v * s * width for v, s in zip(vectors[:i], samples[:i], strict=False)),
            ),
            ("PVPArrayByteOffset", sum(vectors[:i]) * record_bytes),
        ):
            if malformed == "negative" and name == "NumVectors":
                value = -1
            if malformed == "channel_overlap" and name == "PVPArrayByteOffset":
                value = 0
            item(node, name, value)
    global_node = ET.SubElement(root, "Global")
    item(global_node, "DomainType", domain)
    item(global_node, "SGN", sign)
    pvp = ET.SubElement(root, "PVP")
    for name, offset, size, fmt in (
        ("AmpSF", 0, 1, "F8"),
        ("Id", 1, 1, "U8"),
        ("Signed", 2, 1, "I8"),
        ("Pair", 3, 2, "X=F8;Y=F8;"),
    ):
        node = ET.SubElement(
            pvp, "AmpSF" if name == "AmpSF" and malformed != "shadow_amp" else "AddedPVP"
        )
        if name != "AmpSF" or malformed == "shadow_amp":
            item(node, "Name", name)
        if name != "AmpSF" or malformed != "missing_offset":
            item(node, "Offset", 1000 if malformed == "field" and name == "Id" else offset)
        if name != "AmpSF" or malformed != "missing_size":
            item(node, "Size", size)
        if name != "AmpSF" or malformed != "missing_format":
            item(node, "Format", "F4" if malformed == "unknown" and name == "Pair" else fmt)
    if malformed == "empty_field":
        ET.SubElement(pvp, "TxTime")
    if malformed == "empty_container":
        ET.SubElement(ET.SubElement(pvp, "TxAntenna"), "uACX")
    if malformed == "nested_missing_offset":
        node = ET.SubElement(ET.SubElement(pvp, "TxAntenna"), "uACX")
        item(node, "Size", 3)
        item(node, "Format", "X=F8;Y=F8;Z=F8;")
    if malformed == "nested":
        for name, offset in (("TxAntenna", 5), ("RcvAntenna", 8)):
            node = ET.SubElement(ET.SubElement(pvp, name), "uACX")
            for key, value in (("Offset", offset), ("Size", 3), ("Format", "X=F8;Y=F8;Z=F8;")):
                item(node, key, value)
        for name, offset in (("TxAntenna/uACX", 11), ("AmpSF", 12)):
            node = ET.SubElement(pvp, "AddedPVP")
            for key, value in (("Name", name), ("Offset", offset), ("Size", 1), ("Format", "F8")):
                item(node, key, value)
    xml = ET.tostring(root)
    if character_reference:
        # Insert raw references after serialization so ElementTree does not escape them.
        xml = xml.replace(b"channel-0", b"channel-" + character_reference.encode("ascii"), 1)
    if prefix:
        xml = xml.replace(b'<CPHD xmlns="', b'<c:CPHD xmlns:c="')
        # Prefix every element while leaving attribute/value bytes alone.
        import re

        xml = re.sub(rb"<(\/?)((?!c:)[A-Za-z][A-Za-z0-9]*)", rb"<\1c:\2", xml)
    if malformed == "namespace":
        xml = xml.replace(NAMESPACE.encode(), b"urn:wrong-namespace")
    if malformed == "duplicate":
        xml = xml.replace(b"<SGN>-1</SGN>", b"<SGN>-1</SGN><SGN>1</SGN>")
    xml_offset, pvp_offset, signal_offset = 1024, 4096, 8192
    header = (
        "CPHD/1.1.0\n"
        f"XML_BLOCK_SIZE := {18446744073709551615 if malformed == 'overflow' else len(xml)}\n"
        f"XML_BLOCK_BYTE_OFFSET := {xml_offset}\n"
        f"PVP_BLOCK_SIZE := {pvp_bytes - 1 if malformed == 'extent' else pvp_bytes}\n"
        f"PVP_BLOCK_BYTE_OFFSET := {pvp_offset}\n"
        f"SIGNAL_BLOCK_SIZE := {signal_bytes}\nSIGNAL_BLOCK_BYTE_OFFSET := {signal_offset}\n\f\n"
    ).encode()
    with path.open("wb") as stream:
        stream.write(header)
        stream.seek(xml_offset)
        stream.write(xml + b"\f\n")
        stream.seek(pvp_offset)
        for channel in range(2):
            for vector in range(vectors[channel]):
                stream.write(
                    struct.pack(
                        ">dQqdd",
                        (
                            float("nan")
                            if malformed == "nan_amp" and vector == 0
                            else (
                                1e300
                                if malformed == "huge_amp" and vector == 0
                                else [0.5, 2.0, -1.0][vector]
                            )
                        ),
                        2**64 - 1 - vector - channel * 10,
                        -(2**63) + vector + channel * 10,
                        vector + 0.25,
                        channel + 0.75,
                    )
                )
                if malformed == "nested":
                    stream.write(struct.pack(">8d", 1, 2, 3, 4, 5, 6, 7, 8))
        stream.seek(signal_offset)
        for channel in range(2):
            for vector in range(vectors[channel]):
                for sample in range(samples[channel]):
                    if encoding == "CF8":
                        value = (
                            10 * channel + vector + sample / 4,
                            -10 * channel - vector - sample / 2,
                        )
                    else:
                        limit = 32768 if encoding == "CI4" else 128
                        value = (
                            -limit + channel * 10 + vector + sample,
                            limit - 1 - channel * 10 - vector - sample,
                        )
                    stream.write(
                        struct.pack({"CF8": ">ff", "CI4": ">hh", "CI2": ">bb"}[encoding], *value)
                    )
    if malformed == "truncated":
        with path.open("r+b") as stream:
            stream.truncate(signal_offset + 143)


def main():
    """Run the cphd fixture qualification."""
    directory = pathlib.Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    generate_authoring(directory)
    for mode in (
        "valid",
        "no_signal",
        "missing_srp",
        "wrong_order",
        "wrong_scalar",
        "nonfinite",
        "wide_record",
        "large_record",
    ):
        write_sar_metadata(directory / f"sar_{mode}.cphd", mode)
    write(directory / "valid.cphd")
    # CVE-2024-50614/50615: exercise both multiplier and digit overflow, as well
    # as valid references with many leading zeros, through the public CPHD reader.
    for name, reference in (
        ("hex_padded", "&#x000000000000000041;"),
        ("decimal_padded", "&#000000000000000065;"),
        ("hex_range", "&#xffffffff;"),
        ("decimal_range", "&#5000000000;"),
        ("decimal_wrap", "&#4294967361;"),
    ):
        write(directory / f"charref_{name}.cphd", character_reference=reference)
    write(directory / "positive.cphd", sign=1)
    write(directory / "positive_lexical.cphd", sign="+01", malformed="plus")
    write(directory / "prefixed.cphd", prefix=True)
    base = (directory / "valid.cphd").read_bytes()
    (directory / "version.cphd").write_bytes(base.replace(b"CPHD/1.1.0", b"CPHD/1.0.1"))
    for malformed in (
        "nested",
        "unequal",
        "negative",
        "overflow",
        "channel_overlap",
        "shadow_amp",
        "nan_amp",
        "huge_amp",
        "missing_offset",
        "missing_size",
        "missing_format",
        "empty_field",
        "empty_container",
        "nested_missing_offset",
    ):
        write(directory / f"{malformed}.cphd", malformed=malformed)
    for encoding in ("CF8", "CI4", "CI2"):
        for domain in ("FX", "TOA"):
            for sign in (-1, 1):
                write(
                    directory / f"matrix_{encoding}_{domain}_{sign}.cphd",
                    encoding=encoding,
                    domain=domain,
                    sign=sign,
                )
    write(directory / "ci4.cphd", encoding="CI4")
    write(directory / "toa.cphd", domain="TOA")
    for name in ("namespace", "duplicate", "field", "extent", "truncated", "unknown"):
        write(directory / f"{name}.cphd", malformed=name)


if __name__ == "__main__":
    main()
