# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify CPHD authoring against SARkit and the normative XSD; tools are test-only."""

import argparse
import copy
import pathlib
import shutil
import subprocess
import sys
import tempfile

import lxml.etree as etree
import numpy as np
import sarkit.cphd as cphd
from sarkit.verification import CphdConsistency

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools/cphd"))
from cphd_compat import schema_path  # noqa: E402

CONTAINER_CHECKS = (
    "check_data_num_bytes_pvp_accommodates_pvps",
    "check_data_num_bytes_pvp_is_valid",
    "check_data_num_support_arrays",
    "check_file_type_header",
    "check_first_pvp_zero_offset",
    "check_gaps_between_pvps",
    "check_header_kvp_list",
    "check_overlapping_pvps",
    "check_pad_after_pvp",
    "check_pad_after_support",
    "check_pad_after_xml",
    "check_pad_header_xml",
    "check_pvp_block_size",
    "check_signal_block_size_and_packing",
    "check_support_arrays_have_data",
    "check_optional_pvps_fx",
    "check_optional_pvps_toa",
)


def compare(reference, actual, schema):
    """Compare native product values with the independent reader and schema."""
    with actual.open("rb") as stream:
        consistency = CphdConsistency.from_file(stream)
        consistency.check(CONTAINER_CHECKS)
        assert not consistency.failures(), consistency.failures()

    with (
        reference.open("rb") as source,
        actual.open("rb") as output,
        cphd.Reader(source) as a,
        cphd.Reader(output) as b,
    ):
        schema.assertValid(b.metadata.xmltree)
        for node in a.metadata.xmltree.findall("./{*}Data/{*}Channel"):
            identifier = node.findtext("{*}Identifier")
            np.testing.assert_array_equal(a.read_signal(identifier), b.read_signal(identifier))
            np.testing.assert_array_equal(a.read_pvps(identifier), b.read_pvps(identifier))
        for node in a.metadata.xmltree.findall("./{*}Data/{*}SupportArray"):
            identifier = node.findtext("{*}Identifier")
            np.testing.assert_array_equal(
                a.read_support_array(identifier), b.read_support_array(identifier)
            )


def external_copy(source, destination):
    """Independent writer supplies a second container/layout for cuRF to read."""
    with source.open("rb") as stream, cphd.Reader(stream) as reader:
        metadata = copy.deepcopy(reader.metadata)
        with destination.open("wb") as output, cphd.Writer(output, metadata) as writer:
            for node in metadata.xmltree.findall("./{*}Data/{*}Channel"):
                identifier = node.findtext("{*}Identifier")
                writer.write_pvp(identifier, reader.read_pvps(identifier))
                writer.write_signal(identifier, reader.read_signal(identifier))
            for node in metadata.xmltree.findall("./{*}Data/{*}SupportArray"):
                identifier = node.findtext("{*}Identifier")
                writer.write_support_array(identifier, reader.read_support_array(identifier))


def main():
    """Run the qualify cphd authoring qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=pathlib.Path, required=True)
    parser.add_argument("--executable", type=pathlib.Path, required=True)
    args = parser.parse_args()
    namespace = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"
    schema = etree.XMLSchema(etree.parse(str(schema_path(namespace))))
    with tempfile.TemporaryDirectory(prefix="curf-cphd-interop-") as temporary:
        directory = pathlib.Path(temporary)
        originals = sorted(args.fixtures.glob("author_*.metadata"))
        assert len(originals) == 12, "The complete encoding/domain/sign matrix is required"
        for metadata in originals:
            shutil.copy2(metadata, directory / metadata.name)
            shutil.copy2(
                metadata.with_suffix(".cphd"), directory / metadata.with_suffix(".cphd").name
            )
        subprocess.run([str(args.executable), str(directory)], check=True)
        with (directory / "unscaled.cphd").open("rb") as stream, cphd.Reader(stream) as reader:
            schema.assertValid(reader.metadata.xmltree)
            assert reader.metadata.xmltree.find("./{*}PVP/{*}AmpSF") is None
            np.testing.assert_array_equal(reader.read_signal("1"), np.full((3, 5), 1 + 2j))
        for metadata in originals:
            source = directory / metadata.with_suffix(".cphd").name
            base = source.with_suffix("")
            for suffix in (".written.cphd", ".written-float.cphd", ".copied.cphd"):
                compare(source, pathlib.Path(str(base) + suffix), schema)
            external_copy(source, pathlib.Path(str(base) + ".external.cphd"))
        source = directory / "author_CF8_FX_-1.cphd"
        for suffix in (".release-empty.cphd", ".release-no-text.cphd"):
            output = directory / ("author_CF8_FX_-1" + suffix)
            compare(source, output, schema)
            with output.open("rb") as stream, cphd.Reader(stream) as reader:
                node = reader.metadata.xmltree.find("./{*}CollectionID/{*}ReleaseInfo")
                assert node is not None and not node.text, "Empty release metadata changed"
        subprocess.run([str(args.executable), str(directory), "--external"], check=True)
    print(
        "CPHD interoperability: all 12 profiles, both writer/reader directions, XSD and native "
        "payloads pass"
    )


if __name__ == "__main__":
    main()
