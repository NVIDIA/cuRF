# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contained checker qualification: generated synthetic products only, no external datasets."""

import argparse
import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import lxml.etree as etree
import numpy as np
import sarkit.cphd as cphd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools/cphd"))
import cphd_compat as checker  # noqa: E402

OPTIONS = None


def rewrite(source, output, change=lambda root: None):
    """Independently rewrite small synthetic fixtures; no library under test creates inputs."""
    with source.open("rb") as stream, cphd.Reader(stream) as reader:
        metadata = copy.deepcopy(reader.metadata)
        change(metadata.xmltree.getroot())
        root = metadata.xmltree.getroot()
        signal_offset = pvp_offset = 0
        for channel in root.findall("./{*}Data/{*}Channel"):
            channel.find("{*}SignalArrayByteOffset").text = str(signal_offset)
            channel.find("{*}PVPArrayByteOffset").text = str(pvp_offset)
            vectors = int(checker.text(channel, "NumVectors"))
            signal_offset += (
                vectors
                * int(checker.text(channel, "NumSamples"))
                * {"CF8": 8, "CI4": 4, "CI2": 2}[checker.text(root, "Data/SignalArrayFormat")]
            )
            pvp_offset += vectors * int(checker.text(root, "Data/NumBytesPVP"))
        with output.open("xb") as destination, cphd.Writer(destination, metadata) as writer:
            for channel in metadata.xmltree.findall("./{*}Data/{*}Channel"):
                identifier = checker.text(channel, "Identifier")
                vectors = int(checker.text(channel, "NumVectors"))
                original = np.resize(reader.read_pvps(identifier), vectors)
                pvps = np.zeros(vectors, dtype=cphd.get_pvp_dtype(metadata.xmltree))
                for name in pvps.dtype.names:
                    pvps[name] = original[name]
                if "AmpSF" in pvps.dtype.names:
                    pvps["AmpSF"] = np.resize([1 + 2**-24, 1 / 3, 0.1], len(pvps))
                writer.write_pvp(identifier, pvps)
                signal = np.resize(
                    reader.read_signal(identifier),
                    (vectors, int(checker.text(channel, "NumSamples"))),
                )
                if checker.text(metadata.xmltree.getroot(), "Data/SignalCompressionID"):
                    signal = np.frombuffer(signal.tobytes(), dtype=np.uint8)
                writer.write_signal(identifier, signal)
            for support in metadata.xmltree.findall("./{*}Data/{*}SupportArray"):
                identifier = checker.text(support, "Identifier")
                writer.write_support_array(identifier, reader.read_support_array(identifier))


def fix_support(root):
    # The authoring ingredients deliberately shrink arrays without changing their domain grid.
    # This checker fixture also qualifies metadata consistency, so supply a consistent grid.
    """Restore consistent support-array metadata after a fixture edit."""
    for node in root.findall("./{*}SupportArray/*/{*}YSS"):
        node.text = "0.25"


class CheckerTest(unittest.TestCase):
    """Exercise bounded CPHD validation and round-trip refusal behavior."""

    def setUp(self):
        """Create an isolated product and checker configuration for each test."""
        self.temporary = tempfile.TemporaryDirectory(prefix="curf-cphd-checker-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = pathlib.Path(self.temporary.name)
        self.source = self.directory / "source.cphd"
        rewrite(OPTIONS.fixtures / "author_CF8_FX_-1.cphd", self.source, fix_support)
        self.args = argparse.Namespace(
            file=self.source,
            library=OPTIONS.library,
            contract=OPTIONS.contract,
            vectors=1,
            max_bytes=1 << 20,
            roundtrip=None,
        )

    def run_cli(self, *extra):
        """Invoke the checker CLI with this test product and requested overrides."""
        report = self.directory / "report.json"
        process = subprocess.run(
            [
                sys.executable,
                str(pathlib.Path(checker.__file__)),
                "--file",
                str(self.source),
                "--library",
                str(OPTIONS.library),
                "--contract",
                str(OPTIONS.contract),
                "--report",
                str(report),
                *map(str, extra),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return process, (
            json.loads(report.read_text()) if report.exists() and process.returncode != 2 else None
        )

    def test_read_only_and_report(self):
        """Check read only and report."""
        original = self.source.read_bytes()
        process, report = self.run_cli("--vectors", 1)
        self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
        self.assertEqual(report["exit_status"], 0)
        self.assertEqual(report["output"]["status"], "not_requested")
        self.assertEqual(report["comparison"]["status"], "passed")
        self.assertGreater(report["comparison"]["native_field_comparisons"], 0)
        self.assertIn("Source: passed", process.stdout)
        self.assertEqual(original, self.source.read_bytes())
        self.assertEqual(
            sorted(p.name for p in self.directory.iterdir()), ["report.json", "source.cphd"]
        )

    def test_all_profiles_roundtrip(self):
        """Check all profiles roundtrip."""
        for metadata in sorted(OPTIONS.fixtures.glob("author_*.metadata")):
            source = metadata.with_suffix(".cphd")
            with self.subTest(source=source.name):
                file = self.directory / source.name
                rewrite(source, file, fix_support)
                self.args.file = file
                self.args.roundtrip = file.with_suffix(".copy.cphd")
                report, status = checker.qualify(self.args)
                self.assertEqual(status, 0, report)
                self.assertEqual(report["output"]["status"], "preserved")
                root, header = checker.inspect(file, self.args.max_bytes)
                expected_bytes = sum(
                    rows * stride for _, _, rows, stride, _ in checker.regions(root, header)
                )
                self.assertEqual(report["output"]["native_bytes"], expected_bytes)

    def test_bounded_chunks(self):
        """Check bounded chunks."""
        source = self.directory / "larger.cphd"

        def expand(root):
            for node in root.findall("./{*}Data/{*}Channel/{*}NumVectors"):
                node.text = "1025"

        rewrite(self.source, source, expand)
        self.args.file = source
        self.args.max_bytes = 65536
        self.args.roundtrip = self.directory / "larger-copy.cphd"
        original = checker.Native.raw
        sizes = []

        def measured(native, kind, index, first, count, size):
            sizes.append(size)
            return original(native, kind, index, first, count, size)

        with mock.patch.object(checker.Native, "raw", measured):
            report, status = checker.qualify(self.args)
        self.assertEqual(status, 0, report)
        self.assertGreater(report["output"]["native_bytes"], self.args.max_bytes * 4)
        self.assertLessEqual(max(sizes), self.args.max_bytes)
        self.assertGreater(len(sizes), 20)

    def test_absent_amp_sf(self):
        """Check absent amp sf."""
        source = self.directory / "no-amp.cphd"

        def remove_amp(root):
            pvp = root.find("{*}PVP")
            pvp.remove(pvp.find("{*}AmpSF"))
            root.find("./{*}Data/{*}NumBytesPVP").text = "352"

        rewrite(self.source, source, remove_amp)
        self.args.file = source
        report, status = checker.qualify(self.args)
        self.assertEqual(status, 0, report)
        self.assertFalse(report["profile"]["declared_amp_sf"])
        self.assertEqual(report["comparison"]["status"], "passed")

    def test_empty_release(self):
        """Check empty release."""
        for content in (None, ""):
            with self.subTest(content=content):
                source = self.directory / f"empty-{content is None}.cphd"
                rewrite(
                    self.source,
                    source,
                    lambda root, value=content: setattr(
                        root.find("./{*}CollectionID/{*}ReleaseInfo"), "text", value
                    ),
                )
                self.args.file = source
                self.args.roundtrip = source.with_suffix(".copy.cphd")
                report, status = checker.qualify(self.args)
                self.assertEqual(status, 0, report)
                self.assertEqual(report["output"]["new_defects"], [])

    def test_source_defects_remain_source_defects(self):
        """Check source defects remain source defects."""
        source = self.directory / "negative-time.cphd"
        rewrite(
            self.source,
            source,
            lambda root: setattr(root.find("./{*}Global/{*}Timeline/{*}TxTime1"), "text", "-0.01"),
        )
        self.args.file = source
        self.args.roundtrip = self.directory / "preserved.cphd"
        report, status = checker.qualify(self.args)
        self.assertEqual(status, 3, report)
        self.assertFalse(report["source"]["schema_valid"])
        self.assertEqual(report["output"]["status"], "preserved")
        self.assertTrue(report["output"]["preserved_source_defects"])
        self.assertEqual(report["output"]["new_defects"], [])

    def test_unsupported_version(self):
        """Check unsupported version."""
        data = self.source.read_bytes().replace(b"CPHD/1.1.0", b"CPHD/1.0.1", 1)
        self.source.write_bytes(data)
        report, status = checker.qualify(self.args)
        self.assertEqual(report["profile"]["status"], "unsupported")
        # The mismatched XML version is also a source validation defect, which takes precedence.
        self.assertEqual(status, 3)

    def test_unsupported_exit(self):
        """Check unsupported exit."""
        source = self.directory / "compressed.cphd"

        def compressed(root):
            data = root.find("{*}Data")
            namespace = etree.QName(data).namespace
            node = etree.Element(f"{{{namespace}}}SignalCompressionID")
            node.text = "synthetic-opaque-codec"
            data.insert(3, node)
            for channel in data.findall("{*}Channel"):
                size = (
                    int(checker.text(channel, "NumVectors"))
                    * int(checker.text(channel, "NumSamples"))
                    * 8
                )
                etree.SubElement(channel, f"{{{namespace}}}CompressedSignalSize").text = str(size)

        rewrite(self.source, source, compressed)
        self.source = source
        process, report = self.run_cli()
        self.assertEqual(process.returncode, 4, process.stdout + process.stderr + str(report))
        self.assertEqual(report["profile"]["native_status"], 2)
        self.assertEqual(report["comparison"]["status"], "not_run")

    def test_malformed_and_truncated(self):
        """Check malformed and truncated."""
        for content in (b"not CPHD", self.source.read_bytes()[:-20]):
            with self.subTest(size=len(content)):
                self.source.write_bytes(content)
                process, report = self.run_cli()
                self.assertEqual(process.returncode, 3, report)
                self.assertEqual(report["exit_status"], 3)
                (self.directory / "report.json").unlink()

    def test_overwrite_and_alias_protection(self):
        """Check overwrite and alias protection."""
        output = self.directory / "output.cphd"
        output.write_bytes(b"preserve")
        process, report = self.run_cli("--roundtrip", output)
        self.assertEqual(process.returncode, 2)
        self.assertIsNone(report)
        self.assertEqual(output.read_bytes(), b"preserve")
        process, _ = self.run_cli("--roundtrip", self.source)
        self.assertEqual(process.returncode, 2)
        (self.directory / "report.json").write_text("preserve report")
        process, _ = self.run_cli()
        self.assertEqual(process.returncode, 2)
        self.assertEqual((self.directory / "report.json").read_text(), "preserve report")

    def test_corrupted_output(self):
        """Check corrupted output."""
        original = checker.Native.copy

        def corrupt(native, destination, payloads, budget):
            original(native, destination, payloads, budget)
            root, header = checker.inspect(destination, budget)
            offset = checker.regions(root, header)[0][4]
            with destination.open("r+b") as stream:
                stream.seek(offset)
                value = stream.read(1)
                stream.seek(offset)
                stream.write(bytes([value[0] ^ 1]))

        self.args.roundtrip = self.directory / "corrupted.cphd"
        with mock.patch.object(checker.Native, "copy", corrupt):
            report, status = checker.qualify(self.args)
        self.assertEqual(status, 5, report)
        self.assertEqual(report["source"]["status"], "passed")
        self.assertEqual(report["output"]["status"], "failure")

    def test_output_header_version(self):
        """Check output header version."""
        original = checker.Native.copy

        def corrupt_version(native, destination, payloads, budget):
            original(native, destination, payloads, budget)
            with destination.open("r+b") as stream:
                stream.write(b"CPHD/1.0.1")

        self.args.roundtrip = self.directory / "wrong-version.cphd"
        with mock.patch.object(checker.Native, "copy", corrupt_version):
            report, status = checker.qualify(self.args)
        self.assertEqual(status, 5, report)
        self.assertEqual(report["source"]["status"], "passed")
        self.assertTrue(report["output"]["new_defects"])
        self.assertIn("File type/version", report["output"]["error"])

    def test_new_schema_defect(self):
        # Preserve payloads but alter scientific metadata: semantic comparison must also fail.
        """Check new schema defect."""
        output = self.directory / "changed.cphd"
        rewrite(
            self.source, output, lambda root: setattr(root.find("./{*}Global/{*}SGN"), "text", "2")
        )
        with mock.patch.object(checker.Native, "copy"):
            self.args.roundtrip = output
            report, status = checker.qualify(self.args)
        self.assertEqual(status, 5, report)
        self.assertTrue(report["output"]["new_defects"])
        self.assertEqual(report["output"]["status"], "failure")
        self.assertIn("Semantic metadata", report["output"]["error"])

    def test_limits_and_contract_mismatch(self):
        """Check limits and contract mismatch."""
        self.args.max_bytes = 8
        report, status = checker.qualify(self.args)
        self.assertEqual(status, 4, report)
        self.args.max_bytes = 1 << 20
        contract = self.directory / "contract.h"
        contract.write_text('#define CURF_CONTRACT_DIGEST "' + "0" * 64 + '"')
        self.args.contract = contract
        report, status = checker.qualify(self.args)
        self.assertEqual(status, 5, report)
        self.assertEqual(report["profile"]["status"], "tool_failure")
        process, report = self.run_cli("--contract", contract)
        self.assertEqual(process.returncode, 5, report)
        self.assertEqual(report["exit_status"], 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=pathlib.Path, required=True)
    parser.add_argument("--library", type=pathlib.Path, required=True)
    parser.add_argument("--contract", type=pathlib.Path, required=True)
    OPTIONS, remaining = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *remaining])
