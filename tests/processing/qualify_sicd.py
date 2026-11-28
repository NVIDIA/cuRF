# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify windowed native SICD I/O against pinned independent tools."""

import argparse
import hashlib
import importlib.metadata
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from lxml import etree
from sarkit import sicd, wgs84
from sarkit.verification import SicdConsistency


def author(xml, path):
    """Generate a domain-valid reference image using SARkit."""
    tree = etree.ElementTree(etree.fromstring(xml))
    uri = etree.QName(tree.getroot()).namespace
    schema = etree.XMLSchema(file=sicd.VERSION_INFO[uri]["schema"])
    schema.assertValid(tree)
    metadata = sicd.NitfMetadata(
        xmltree=tree,
        file_header_part={"ostaid": "QUALIFY", "security": {"clas": "U"}},
        im_subheader_part={"isorce": "Qualification", "security": {"clas": "U"}},
        de_subheader_part={"security": {"clas": "U"}},
    )
    rows, cols = (
        int(tree.findtext(f"{{*}}ImageData/{{*}}{key}")) for key in ("NumRows", "NumCols")
    )
    y = np.arange(rows, dtype=np.float32)[:, None]
    x = np.arange(cols, dtype=np.float32)[None, :]
    image = (y / 8 + 1j * (-x / 16)).astype(np.complex64)
    image[25, 31] = 3.25 - 2.5j
    with path.open("wb") as stream, sicd.NitfWriter(stream, metadata) as writer:
        writer.write_image(image)
    return rows, cols


def qualify(path, output, rows, cols, check_sarpy):
    """Compare pixels and selected metadata from independent readers."""
    with output.open("rb") as stream:
        consistency = SicdConsistency.from_file(stream)
    consistency.check()
    failures = consistency.failures()
    if failures:
        # Some upstream fixtures already carry optional projection advisories.
        with path.open("rb") as stream:
            baseline = SicdConsistency.from_file(stream)
        baseline.check()
        assert set(failures).issubset(baseline.failures()), failures
    with (
        path.open("rb") as src,
        output.open("rb") as dst,
        sicd.NitfReader(src) as original,
        sicd.NitfReader(dst) as written,
    ):
        for row in range(0, rows, 64):
            end = min(row + 64, rows)
            a, _ = original.read_sub_image(row, 0, end, cols)
            b, _ = written.read_sub_image(row, 0, end, cols)
            np.testing.assert_array_equal(a, b)
        for subpath in ("CollectionInfo", "Grid", "SCPCOA", "ImageData", "GeoData"):
            a = original.metadata.xmltree.find(f"{{*}}{subpath}")
            b = written.metadata.xmltree.find(f"{{*}}{subpath}")
            for av, bv in zip(a.iter(), b.iter(), strict=True):
                assert av.tag == bv.tag and av.attrib == bv.attrib
                assert (av.text or "").strip() == (bv.text or "").strip()
    if check_sarpy:
        from sarpy.io.complex.sicd import SICDReader

        with SICDReader(str(output)) as reader:
            np.testing.assert_array_equal(reader[25:26, 31:32], [[3.25 - 2.5j]])


def qualify_sarpy_authoring(xml, source, output, host):
    """Read and reauthor a product emitted by SarPy."""
    from sarpy.io.complex.sicd import SICDWriter
    from sarpy.io.complex.sicd_elements.SICD import SICDType

    metadata = SICDType.from_xml_file(xml)
    rows = metadata.ImageData.NumRows
    columns = metadata.ImageData.NumCols
    image = np.zeros((rows, columns), dtype=np.complex64)
    image[25, 31] = 3.25 - 2.5j
    with SICDWriter(str(source), sicd_meta=metadata) as writer:
        writer.write(image)
    subprocess.run([host, source, output, "1"], check=True)
    qualify(source, output, rows, columns, True)


def qualify_crop(source, destination, rows, cols, example):
    """Check a nonzero crop using independently projected corners."""
    with source.open("rb") as stream, sicd.NitfReader(stream) as reader:
        tree = reader.metadata.xmltree
        image_rc = [[1, 1], [1, cols - 2], [rows - 2, cols - 2], [rows - 2, 1]]
        locations = sicd.rowcol_to_xrowycol(tree, image_rc)
        hae = float(tree.findtext("{*}GeoData/{*}SCP/{*}LLH/{*}HAE"))
        ecef, _, converged = sicd.image_to_constant_hae_surface(tree, locations, hae)
        assert converged
        corners = wgs84.cartesian_to_geodetic(ecef)[:, :2]
        subprocess.run(
            [
                example,
                source,
                destination,
                "1",
                "1",
                str(rows - 2),
                str(cols - 2),
                *(str(value) for value in corners.flat),
            ],
            check=True,
        )
        with destination.open("rb") as dest, sicd.NitfReader(dest) as cropped:
            crop_tree = cropped.metadata.xmltree
            uri = etree.QName(crop_tree.getroot()).namespace
            etree.XMLSchema(file=sicd.VERSION_INFO[uri]["schema"]).assertValid(crop_tree)

            def get(name):
                return int(crop_tree.findtext(f"{{*}}ImageData/{{*}}{name}"))

            assert (get("FirstRow"), get("FirstCol"), get("NumRows"), get("NumCols")) == (
                1,
                1,
                rows - 2,
                cols - 2,
            )
            a, _ = reader.read_sub_image(25, 31, 26, 32)
            b, _ = cropped.read_sub_image(24, 30, 25, 31)
            np.testing.assert_array_equal(a, b)
            fields = ("{*}ImageData/{*}ValidData/{*}Vertex", "{*}GeoData/{*}ValidData/{*}Vertex")
            for field, axes, subtract in (
                (fields[0], ("Row", "Col"), 1),
                (fields[1], ("Lat", "Lon"), 0),
            ):
                original = tree.findall(field)
                translated = crop_tree.findall(field)
                for before, after in zip(original, translated, strict=True):
                    for axis in axes:
                        assert float(after.findtext(f"{{*}}{axis}")) == (
                            float(before.findtext(f"{{*}}{axis}")) - subtract
                        )
            for corner, ref in zip(
                crop_tree.findall("{*}GeoData/{*}ImageCorners/{*}ICP"), corners, strict=True
            ):
                np.testing.assert_allclose(
                    [float(corner.findtext("{*}Lat")), float(corner.findtext("{*}Lon"))],
                    ref,
                    rtol=0,
                    atol=1e-12,
                )
        refused = subprocess.run(
            [
                example,
                source,
                destination.with_suffix(".refused"),
                "0",
                "0",
                "2",
                "2",
                *(str(value) for value in corners.flat),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert refused.returncode and "cannot be clipped exactly" in refused.stderr


def fingerprint_file(stream):
    """Hash the stored product with bounded reads."""
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(256 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def qualify_large(xml, root, host):
    """Check that independently authored wide images round-trip with zero NPPBH."""
    for columns in (9000, 10000):
        tree = etree.fromstring(xml)
        for path in ("{*}ImageData/{*}NumCols", "{*}ImageData/{*}FullImage/{*}NumCols"):
            tree.find(path).text = str(columns)
        source = root / f"wide-input-{columns}.nitf"
        output = root / f"wide-output-{columns}.nitf"
        rows, _ = author(etree.tostring(tree), source)
        subprocess.run([host, source, output, "1"], check=True)
        with output.open("rb") as stream, sicd.NitfReader(stream) as reader:
            header = reader.jbp["ImageSegments"][0]["subheader"]
            assert header["NPPBH"].value == 0
            assert header["NCOLS"].value == columns and header["NROWS"].value == rows
            sample, _ = reader.read_sub_image(25, 31, 26, 32)
            np.testing.assert_array_equal(sample, [[3.25 - 2.5j]])


def main():
    """Run independent qualification across the three SICD profiles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mono-xml", type=Path, required=True)
    parser.add_argument("--bistatic-xml", type=Path, required=True)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--device", type=Path)
    parser.add_argument("--example", type=Path)
    parser.add_argument("--matx", type=Path)
    parser.add_argument("--sarpy", action="store_true")
    args = parser.parse_args()
    print(f"SARkit {importlib.metadata.version('sarkit')}", flush=True)
    if args.sarpy:
        print(f"SarPy {importlib.metadata.version('sarpy')}", flush=True)
    mono = args.mono_xml.read_bytes()
    with tempfile.TemporaryDirectory(prefix="curf-sicd-") as temporary:
        root = Path(temporary)
        profiles = (
            (1, mono),
            (2, mono.replace(b"urn:SICD:1.3.0", b"urn:SICD:1.4.0")),
            (3, args.bistatic_xml.read_bytes()),
        )
        for profile, xml in profiles:
            source = root / f"reference-{profile}.nitf"
            destination = root / f"output-{profile}.nitf"
            rows, cols = author(xml, source)
            result = subprocess.check_output(
                [args.host, source, destination, str(profile)],
                text=True,
            )
            corners = np.array([float(value) for value in result.split()[2:]]).reshape(4, 2)
            xyz = np.array([[6378137, 0, 0], [6378137, 40, 0], [6378137, 40, 20], [6378137, 0, 20]])
            np.testing.assert_allclose(
                corners,
                wgs84.cartesian_to_geodetic(xyz)[:, :2],
                rtol=0,
                atol=1e-11,
            )
            qualify(source, destination, rows, cols, args.sarpy and profile == 1)
            if args.matx:
                subprocess.run([args.matx, source], check=True)
            if args.example:
                qualify_crop(source, root / f"crop-{profile}.nitf", rows, cols, args.example)
            if profile == 1:
                with destination.open("rb") as existing:
                    fingerprint = fingerprint_file(existing)
                refused = subprocess.run(
                    [args.host, source, destination, "1"],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                assert refused.returncode and "Publishing exclusive SICD failed" in refused.stderr
                with destination.open("rb") as existing:
                    assert fingerprint_file(existing) == fingerprint
                subprocess.run([args.host, source, destination, "1", "replace"], check=True)
                qualify(source, destination, rows, cols, False)
                raw = source.read_bytes()
                for name, mutated, status in (
                    ("truncated", raw[:-1], 6),
                    ("segments", raw[:360] + b"002" + raw[363:], 2),
                    ("bad-length", raw[:363] + b"ABCDEF" + raw[369:], 6),
                ):
                    malformed = root / f"{name}.nitf"
                    malformed.write_bytes(mutated)
                    result = subprocess.run(
                        [args.host, malformed, root / "refused.nitf", "1"],
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    assert (
                        result.returncode
                        and f"curf_sicd_open(path, &file, &error): {status} " in result.stderr
                    )
            if args.device:
                device_output = root / f"device-{profile}.nitf"
                subprocess.run([args.device, source, device_output], check=True)
                qualify(source, device_output, rows, cols, False)
        qualify_large(mono, root, args.host)
        if args.sarpy:
            qualify_sarpy_authoring(
                args.mono_xml, root / "sarpy-in.nitf", root / "sarpy-out.nitf", args.host
            )


if __name__ == "__main__":
    main()
