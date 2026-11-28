# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify slant-plane CPHD formation with independent point-target phase histories."""

import argparse
import cmath
import math
import pathlib
import struct
import subprocess
import xml.etree.ElementTree as ET

from cphd_scene_fixture import FIELDS, NAMESPACE

C = 299_792_458.0
PULSES, SAMPLES, BINS = 128, 64, 65
SCP = (6378137.0, 0.0, 0.0)
ROW_SPACING, COLUMN_SPACING = 0.85, 1.0
F0, DF = 9.5e9, 2e6
FIRST_VALID, LAST_VALID = 1, SAMPLES - 2


def geometry(look):
    """Exact central line of sight, perpendicular cross-range and plane normal."""
    return (-0.6, 0, -look * 0.8), (0, look, 0), (0.8, 0, -look * 0.6)


def plane_point(row_m, col_m, height, look):
    """Evaluate the independently defined affine plane plus an optional normal offset."""
    row, col, normal = geometry(look)
    return tuple(
        s + row_m * r + col_m * c + height * n
        for s, r, c, n in zip(SCP, row, col, normal, strict=True)
    )


def differential(tx, rx, point):
    """Return the reference-subtracted two-leg path in metres."""
    return sum(math.dist(sensor, point) - math.dist(sensor, SCP) for sensor in (tx, rx))


def fixture(
    path,
    target,
    look,
    fixed="true",
    *,
    center_time=0.5,
    span=0.5,
    delay=0.00003,
    speed=160,
    curvature=0,
    prefixed=False,
):
    """Pack minimal CPHD metadata and an exact negative-sign point-target history."""
    root = ET.Element("CPHD", {"xmlns": NAMESPACE})
    collection = ET.SubElement(root, "CollectionID")
    for key, value in (
        ("CollectorName", "Synthetic"),
        ("CoreName", "SLANT-PLANE-REFERENCE"),
        ("CollectType", "MONOSTATIC"),
        ("Classification", "UNCLASSIFIED"),
    ):
        ET.SubElement(collection, key).text = value
    ET.SubElement(ET.SubElement(collection, "RadarMode"), "ModeType").text = "SPOTLIGHT"
    global_node = ET.SubElement(root, "Global")
    ET.SubElement(global_node, "DomainType").text = "FX"
    ET.SubElement(global_node, "SGN").text = "-1"
    timeline = ET.SubElement(global_node, "Timeline")
    ET.SubElement(timeline, "CollectionStart").text = "2026-01-01T00:00:00Z"
    ET.SubElement(timeline, "TxTime2").text = f" +{center_time + span / 2 - delay:.17g} "
    band = ET.SubElement(global_node, "FxBand")
    ET.SubElement(band, "FxMin").text = str(F0)
    ET.SubElement(band, "FxMax").text = str(F0 + (SAMPLES - 1) * DF)
    data = ET.SubElement(root, "Data")
    fields = (
        *FIELDS,
        *((name, i, 1, "F8") for i, name in enumerate(("TxTime", "RcvTime", "FX1", "FX2"), 13)),
        ("TxVel", 17, 3, "X=F8;Y=F8;Z=F8;"),
        ("RcvVel", 20, 3, "X=F8;Y=F8;Z=F8;"),
    )
    stride = 8 * 23
    for key, value in (
        ("SignalArrayFormat", "CF8"),
        ("NumBytesPVP", stride),
        ("NumCPHDChannels", 1),
    ):
        ET.SubElement(data, key).text = str(value)
    channel = ET.SubElement(data, "Channel")
    for key, value in (
        ("Identifier", "test"),
        ("NumVectors", PULSES),
        ("NumSamples", SAMPLES),
        ("SignalArrayByteOffset", 0),
        ("PVPArrayByteOffset", 0),
    ):
        ET.SubElement(channel, key).text = str(value)
    parameters = ET.SubElement(ET.SubElement(root, "Channel"), "Parameters")
    ET.SubElement(parameters, "Identifier").text = "test"
    ET.SubElement(parameters, "SRPFixed").text = fixed
    pol = ET.SubElement(parameters, "Polarization")
    ET.SubElement(pol, "TxPol").text = "H"
    ET.SubElement(pol, "RcvPol").text = "H"
    geometry_node = ET.SubElement(root, "ReferenceGeometry")
    xyz = ET.SubElement(ET.SubElement(geometry_node, "SRP"), "ECF")
    for key, value in zip("XYZ", SCP, strict=True):
        ET.SubElement(xyz, key).text = f" +{value} "
    pvp = ET.SubElement(root, "PVP")
    for name, offset, size, fmt in fields:
        item = ET.SubElement(pvp, name)
        for key, value in (("Offset", offset), ("Size", size), ("Format", fmt)):
            ET.SubElement(item, key).text = str(value)
    if prefixed:
        collection.find("Classification").text = "  UN"
        comment = ET.Comment("Classification is split across a comment")
        comment.tail = "CLASSIFIED  "
        collection.find("Classification").append(comment)
        root.attrib["xmlns:cphd"] = root.attrib.pop("xmlns")
        for node in root.iter():
            if isinstance(node.tag, str):
                node.tag = "cphd:" + node.tag
    xml = ET.tostring(root)
    pvp_offset, signal_offset = 8192, 65536
    assert pvp_offset >= len(xml) + 1026
    header = (
        f"CPHD/1.1.0\nXML_BLOCK_SIZE := {len(xml)}\nXML_BLOCK_BYTE_OFFSET := 1024\n"
        f"PVP_BLOCK_SIZE := {PULSES * stride}\nPVP_BLOCK_BYTE_OFFSET := {pvp_offset}\n"
        f"SIGNAL_BLOCK_SIZE := {PULSES * SAMPLES * 8}\n"
        f"SIGNAL_BLOCK_BYTE_OFFSET := {signal_offset}\n"
        "\f\n"
    ).encode()
    pulses = []
    with path.open("wb") as file:
        file.write(header)
        file.seek(1024)
        file.write(xml + b"\f\n")
        for p in range(PULSES):
            offset = span * (p / (PULSES - 1) - 0.5)
            t = center_time + offset
            y = speed * offset
            tx = (SCP[0] + 6000 + curvature * offset**2, y - 0.005, look * 8000)
            rx = (tx[0], y + 0.005, tx[2])
            amp = (0.5, 2, 1)[p % 3]
            file.seek(pvp_offset + p * stride)
            file.write(
                struct.pack(
                    ">12dq10d",
                    F0,
                    DF,
                    *tx,
                    *rx,
                    *SCP,
                    amp,
                    1,
                    t - delay,
                    t + delay,
                    F0 + FIRST_VALID * DF,
                    F0 + LAST_VALID * DF,
                    2 * curvature * offset,
                    speed,
                    0,
                    2 * curvature * offset,
                    speed,
                    0,
                )
            )
            file.seek(signal_offset + p * SAMPLES * 8)
            delta = differential(tx, rx, target)
            samples = []
            for s in range(SAMPLES):
                value = (
                    cmath.exp(-2j * math.pi * (F0 + s * DF) * delta / C) / amp
                    if FIRST_VALID <= s <= LAST_VALID
                    else 7 + 11j
                )
                encoded = struct.pack(">ff", value.real, value.imag)
                file.write(encoded)
                samples.append(
                    amp * complex(*struct.unpack(">ff", encoded))
                    if FIRST_VALID <= s <= LAST_VALID
                    else 0j
                )
            pulses.append((tx, rx, samples))
    return pulses


def raw_sicd(path, size, columns=None):
    """Independently read the single-image and single-DES directory from NITF."""
    columns = size if columns is None else columns
    raw = path.read_bytes()
    assert raw.startswith(b"NITF02.10") and raw[360:363] == b"001"
    header = int(raw[354:360])
    subheader, image_size = int(raw[363:369]), int(raw[369:379])
    assert image_size == size * columns * 8
    pixels = raw[header + subheader : header + subheader + image_size]
    tree = ET.fromstring(raw[raw.index(b"<SICD", header + subheader + image_size) :])
    assert tree.findtext("./{*}Grid/{*}Type") == "PLANE"
    assert tree.findtext("./{*}Grid/{*}ImagePlane") == "SLANT"
    assert tree.findtext("./{*}ImageFormation/{*}ImageFormAlgo") == "OTHER"
    assert int(tree.findtext("./{*}ImageData/{*}SCPPixel/{*}Row")) == size // 2
    assert int(tree.findtext("./{*}ImageData/{*}SCPPixel/{*}Col")) == columns // 2
    return [complex(*x) for x in struct.iter_unpack(">ff", pixels)], tree


def dft_reference(pulses, tree, size, look, pixels):
    """Independent double-precision range compression/interpolation and direct two-leg sum."""
    row_k = float(tree.findtext("./{*}Grid/{*}Row/{*}KCtr"))
    col_k = float(tree.findtext("./{*}Grid/{*}Col/{*}KCtr"))
    basis = [
        [
            cmath.exp(2j * math.pi * (s - SAMPLES // 2) * (k - BINS // 2) / BINS) / BINS
            for s in range(SAMPLES)
        ]
        for k in range(BINS)
    ]
    values, offsets = [0j] * len(pixels), []
    for row, col in pixels:
        row_m = (row - size // 2) * ROW_SPACING
        col_m = (col - size // 2) * COLUMN_SPACING
        offsets.append(
            (
                plane_point(row_m, col_m, 0, look),
                cmath.exp(-2j * math.pi * (row_k * row_m + col_k * col_m)),
            )
        )
    for tx, rx, history in pulses:
        profiles = [sum(x * b for x, b in zip(history, row, strict=True)) for row in basis]
        for i, (point, deramp) in enumerate(offsets):
            path = differential(tx, rx, point)
            sample = path * BINS * DF / C + BINS // 2
            low = math.floor(sample)
            if 0 <= low < BINS - 1:
                fraction = sample - low
                value = profiles[low] * (1 - fraction) + profiles[low + 1] * fraction
                values[i] += (
                    value * cmath.exp(2j * math.pi * (F0 + SAMPLES // 2 * DF) * path / C) * deramp
                )
    return values


def oracle(path, image, size, target=None, *, columns=None):
    """Verify XSD, SARkit consistency/projection and a separate SarPy payload decoder."""
    import numpy as np
    from lxml import etree
    from sarkit import sicd, wgs84
    from sarkit.verification import SicdConsistency
    from sarpy.io.complex.sicd import SICDReader

    columns = size if columns is None else columns
    with path.open("rb") as stream, sicd.NitfReader(stream) as reader:
        tree = reader.metadata.xmltree
        consistency = SicdConsistency.from_file(stream)
    schema = sicd.VERSION_INFO[etree.QName(tree.getroot()).namespace]["schema"]
    etree.XMLSchema(etree.parse(schema)).assertValid(tree)
    consistency.check()
    failures = consistency.failures(omit_passed_sub=True)
    assert not {
        k: v for k, v in failures.items() if any(d["severity"] == "Error" for d in v["details"])
    }, failures
    if target == SCP:
        values = np.asarray(image).reshape(size, columns)
        spectral_energy = abs(np.fft.fftshift(np.fft.fft2(values))) ** 2
        for axis, name in enumerate(("Row", "Col")):
            dimension = tree.find(f"./{{*}}Grid/{{*}}{name}")
            spacing = float(dimension.findtext("{*}SS"))
            low, high = (float(dimension.findtext(f"{{*}}DeltaK{i}")) for i in (1, 2))
            assert dimension.findtext("{*}Sgn") == "-1"
            k = np.fft.fftshift(np.fft.fftfreq(values.shape[axis], spacing))
            energy = spectral_energy.sum(axis=1 - axis)
            energy /= energy.sum()
            bin_width = 1 / (values.shape[axis] * spacing)
            assert abs(k @ energy) < bin_width / 2
            within = (k >= low - bin_width) & (k <= high + bin_width)
            assert energy[within].sum() > 0.94
            # Within the declared band, neither axis is consistent with just a DC tone.
            assert np.sqrt((k**2) @ energy) > (high - low) / 6
    with SICDReader(str(path)) as reader:
        np.testing.assert_array_equal(
            reader[:, :], np.asarray(image, np.complex64).reshape(size, columns)
        )
    row = np.array([0, 0, size - 1, size - 1])
    col = np.array([0, columns - 1, columns - 1, 0])
    height = float(tree.findtext("./{*}GeoData/{*}SCP/{*}LLH/{*}HAE"))
    projected, _, ok = sicd.image_to_constant_hae_surface(
        tree,
        sicd.rowcol_to_xrowycol(tree, np.stack((row, col), axis=-1)),
        height,
        delta_hae_max=1e-5,
        nlim=8,
    )
    assert ok
    corners = [
        [float(n.findtext("{*}Lat")), float(n.findtext("{*}Lon")), height]
        for n in tree.findall("./{*}GeoData/{*}ImageCorners/{*}ICP")
    ]
    np.testing.assert_allclose(wgs84.geodetic_to_cartesian(corners), projected, rtol=0, atol=2e-4)
    if target is not None:
        location, _, ok = sicd.scene_to_image(tree, target)
        assert ok
        expected = sicd.xrowycol_to_rowcol(tree, location)
        values = abs(np.asarray(image).reshape(size, columns))
        peak = np.asarray(np.unravel_index(values.argmax(), values.shape))
        for axis in range(2):
            left, right = peak.copy(), peak.copy()
            left[axis] -= 1
            right[axis] += 1
            left_value, right_value = values[tuple(left)], values[tuple(right)]
            center = values[tuple(peak)]
            offset = 0.5 * (left_value - right_value) / (left_value - 2 * center + right_value)
            assert abs(peak[axis] + offset - expected[axis]) < 0.05, (peak, offset, expected)


def timing_and_rectangular(formation, work, check_oracle):
    """Qualify the collection time origin, lowest viable polynomial and explicit overwrite."""
    cases = (
        ("late", {"center_time": 100.0, "curvature": 32.0, "prefixed": True}, 2),
        ("high-prf", {"span": 0.001, "delay": 0.004, "speed": 7600}, 1),
    )
    for name, controls, order in cases:
        source = work / f"{name}.cphd"
        prefix = work / "rectangular-output" / name
        path = prefix.with_suffix(".nitf")
        path.unlink(missing_ok=True)
        pulses = fixture(source, SCP, 1, **controls)
        command = [
            str(formation),
            "--input",
            str(source),
            "--output",
            str(prefix),
            "--output-format",
            "sicd",
            "--pulses",
            str(PULSES),
            "--rows",
            "31",
            "--columns",
            "37",
            "--row-spacing",
            str(ROW_SPACING),
            "--column-spacing",
            str(COLUMN_SPACING),
        ]
        subprocess.run(command, check=True, timeout=60)
        image, tree = raw_sicd(path, 31, 37)
        if check_oracle:
            oracle(path, image, 31, columns=37)
        time = float(tree.findtext("./{*}SCPCOA/{*}SCPTime"))
        start = float(tree.findtext("./{*}ImageFormation/{*}TStartProc"))
        end = float(tree.findtext("./{*}ImageFormation/{*}TEndProc"))
        duration = float(tree.findtext("./{*}Timeline/{*}CollectDuration"))
        span = controls.get("span", 0.5)
        delay = controls.get("delay", 0.00003)
        center = controls.get("center_time", 0.5)
        assert start < time < end <= duration
        assert abs(time - center) < 1e-8
        assert abs(duration - (center + span / 2 + delay)) < 1e-10
        assert end > center + span / 2 - delay
        polynomial = tree.find("./{*}Position/{*}ARPPoly")
        assert all(int(axis.get("order1")) == order for axis in polynomial)
        for pulse, (tx, rx, _) in enumerate(pulses):
            nominal = center + span * (pulse / (PULSES - 1) - 0.5)
            begin, finish = nominal - delay, nominal + delay
            tx_range, rx_range = math.dist(tx, SCP), math.dist(rx, SCP)
            ref_time = begin + (finish - begin) * tx_range / (tx_range + rx_range)
            for axis, tpos, rpos in zip(polynomial, tx, rx, strict=True):
                predicted = sum(
                    float(coef.text) * ref_time ** int(coef.get("exponent1")) for coef in axis
                )
                assert abs(predicted - (tpos + rpos) / 2) < 1e-5
        if name == "late":
            original = path.read_bytes()
            refused = subprocess.run(command, capture_output=True, timeout=60)
            assert refused.returncode != 0 and path.read_bytes() == original
            subprocess.run(command + ["--overwrite"], check=True, timeout=60)
            raw_sicd(path, 31, 37)
            # A shorter selection must preserve the collection-level receive extent.
            command[command.index("--pulses") + 1] = str(PULSES // 2)
            subprocess.run(command + ["--overwrite"], check=True, timeout=60)
            _, subset = raw_sicd(path, 31, 37)
            assert float(subset.findtext("./{*}Timeline/{*}CollectDuration")) == duration


def main():
    """Run native tests everywhere and independent readers when requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formation", type=pathlib.Path)
    parser.add_argument("--fixture-only", action="store_true")
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--real-cphd", type=pathlib.Path)
    args = parser.parse_args()
    if args.fixture_only:
        args.work.mkdir(parents=True, exist_ok=True)
        fixture(args.work / "late.cphd", SCP, 1, center_time=100.0, curvature=32.0, prefixed=True)
        return
    if args.formation is None:
        parser.error("--formation is required unless --fixture-only is set")

    args.work.mkdir(parents=True, exist_ok=True)
    for name, size, row, col, height, look in (
        ("center", 32, 0, 0, 0, 1),
        ("edge", 33, -12, 0, 0, -1),
        ("corner", 32, 11, -12, 0, 1),
        ("off-plane", 33, 4, 5, 15, -1),
    ):
        target = plane_point(row * ROW_SPACING, col * COLUMN_SPACING, height, look)
        source = args.work / (name + ".cphd")
        pulses = fixture(source, target, look)
        reference = None
        for backend in ("explicit_tx_rx", "direct_fp64", "block_taylor_fast"):
            prefix = args.work / (name + "-" + backend)
            output = prefix.with_suffix(".nitf")
            output.unlink(missing_ok=True)
            command = [
                str(args.formation),
                "--input",
                str(source),
                "--output",
                str(prefix),
                "--output-format",
                "sicd",
                "--pulses",
                str(PULSES),
                "--size",
                str(size),
                "--row-spacing",
                str(ROW_SPACING),
                "--column-spacing",
                str(COLUMN_SPACING),
            ]
            command += (
                ["--propagation", backend]
                if backend == "explicit_tx_rx"
                else ["--backend", backend]
            )
            subprocess.run(command, check=True, timeout=60)
            image, tree = raw_sicd(output, size)
            selected = [
                (size // 2 + row, size // 2 + col),
                (0, 0),
                (size - 1, size - 1),
                (size // 2, size // 2),
            ]
            if reference is None:
                reference = image
                for (r, c), expected in zip(
                    selected, dft_reference(pulses, tree, size, look, selected), strict=True
                ):
                    assert abs(image[r * size + c] - expected) < 2e-4, (
                        r,
                        c,
                        expected,
                        image[r * size + c],
                    )
            else:
                error = math.sqrt(
                    sum(abs(a - b) ** 2 for a, b in zip(image, reference, strict=True))
                    / sum(abs(b) ** 2 for b in reference)
                )
                assert error < 0.001, (backend, error)
                bright = [
                    i
                    for i, value in enumerate(reference)
                    if abs(value) > 0.9 * max(map(abs, reference))
                ]
                assert max(abs(cmath.phase(image[i] / reference[i])) for i in bright) < 0.002
            if args.oracle:
                oracle(output, image, size, target)
            assert not prefix.with_suffix(".npy").exists()
        if name == "center":
            source = args.work / "moving.cphd"
            fixture(source, target, look, fixed="false")
            command[command.index("--input") + 1] = str(source)
            refused = subprocess.run(command, capture_output=True, text=True, timeout=60)
            assert refused.returncode != 0 and "fixed SRP" in refused.stderr, refused.stderr
    timing_and_rectangular(args.formation, args.work, args.oracle)
    if args.real_cphd:
        prefix = args.work / "kourou"
        output = prefix.with_suffix(".nitf")
        output.unlink(missing_ok=True)
        subprocess.run(
            [
                str(args.formation),
                "--input",
                str(args.real_cphd),
                "--output",
                str(prefix),
                "--output-format",
                "sicd",
                "--size",
                "128",
                "--row-spacing",
                "0.2",
                "--column-spacing",
                "10",
            ],
            check=True,
            timeout=120,
        )
        image, _ = raw_sicd(output, 128)
        if args.oracle:
            oracle(output, image, 128)


if __name__ == "__main__":
    main()
