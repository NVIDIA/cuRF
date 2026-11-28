# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check installed C/C++ CPHD images against selected independent DFT/interpolation sums."""

import argparse
import cmath
import json
import math
import pathlib
import struct
import subprocess
import xml.etree.ElementTree as ET

NAMESPACE = {"c": "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"}


def float32(value):
    """Round a value through an IEEE binary32 representation."""
    return struct.unpack("=f", struct.pack("=f", value))[0]


def native_subset(path, channel, first, count):
    """Read selected bytes and native fields independently of the cuRF parser/codec."""
    with path.open("rb") as stream:
        assert stream.readline().strip() == b"CPHD/1.1.0"
        header = {}
        while True:
            line = stream.readline()
            assert line, "Missing header terminator"
            if line == b"\f\n":
                break
            name, value = line.split(b":=", 1)
            key = name.strip().decode()
            try:
                header[key] = int(value)
            except ValueError:
                header[key] = value.strip().decode()
        stream.seek(header["XML_BLOCK_BYTE_OFFSET"])
        root = ET.fromstring(stream.read(header["XML_BLOCK_SIZE"]))
        data = root.find("c:Data", NAMESPACE)
        info = data.findall("c:Channel", NAMESPACE)[channel]
        samples = int(info.findtext("c:NumSamples", namespaces=NAMESPACE))
        stride = int(data.findtext("c:NumBytesPVP", namespaces=NAMESPACE))
        assert 0 < count * samples * 8 <= 64 << 20
        stream.seek(
            header["PVP_BLOCK_BYTE_OFFSET"]
            + int(info.findtext("c:PVPArrayByteOffset", namespaces=NAMESPACE))
            + first * stride
        )
        records = stream.read(count * stride)
        stream.seek(
            header["SIGNAL_BLOCK_BYTE_OFFSET"]
            + int(info.findtext("c:SignalArrayByteOffset", namespaces=NAMESPACE))
            + first * samples * 8
        )
        signal = stream.read(count * samples * 8)
        assert len(records) == count * stride and len(signal) == count * samples * 8
    fields = {}
    for node in root.find("c:PVP", NAMESPACE).iter():
        offset = node.findtext("c:Offset", namespaces=NAMESPACE)
        if offset is None:
            continue
        name = node.findtext("c:Name", namespaces=NAMESPACE) or node.tag.split("}")[-1]
        size = int(node.findtext("c:Size", namespaces=NAMESPACE))
        fmt = node.findtext("c:Format", namespaces=NAMESPACE)
        if fmt == "F8" or (fmt.count("=F8;") == size and size > 1):
            fields[name] = [
                struct.unpack_from(">" + "d" * size, records, p * stride + int(offset) * 8)
                for p in range(count)
            ]
    history = []
    for pulse in range(count):
        scale = fields.get("AmpSF", [(1.0,)] * count)[pulse][0]
        row = []
        for sample in range(samples):
            re, im = struct.unpack_from(">ff", signal, (pulse * samples + sample) * 8)
            row.append(complex(float32(re * float32(scale)), float32(im * float32(scale))))
        history.append(row)
    return fields, history


def reference_pixel(fields, history, point, length, explicit_tx_rx):
    """Use direct DFT values at the two required bins, without FFT/backend implementation reuse."""
    n = len(history[0])
    step, first = fields["SCSS"][0][0], fields["SC0"][0][0]
    spacing = 299792458 / (2 * length * step)
    carrier = first + (n // 2) * step
    center = (length - 1) / 2
    total = 0j
    for pulse, row in enumerate(history):
        tx, rx, reference = (fields[key][pulse] for key in ("TxPos", "RcvPos", "SRPPos"))
        if explicit_tx_rx:
            dr = sum(math.dist(leg, point) - math.dist(leg, reference) for leg in (tx, rx)) / 2
        else:
            position = tuple((a + b) / 2 for a, b in zip(tx, rx, strict=True))
            dr = math.dist(position, point) - math.dist(position, reference)
        index = dr / spacing + center
        if not 0 <= index < length - 1:
            continue
        lower = math.floor(index)

        def profile(bin_index, values=row):
            return (
                sum(
                    value * cmath.exp(2j * math.pi * (j - n // 2) * (bin_index - center) / length)
                    for j, value in enumerate(values)
                )
                / length
            )

        interpolated = profile(lower) * (1 - (index - lower)) + profile(lower + 1) * (index - lower)
        total += interpolated * cmath.exp(4j * math.pi * carrier * dr / 299792458)
    return total


def main():
    """Run the qualify cphd image qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-executable", required=True)
    parser.add_argument("--cpp-executable", required=True)
    parser.add_argument("--file", required=True, type=pathlib.Path)
    parser.add_argument("--grid", required=True, type=pathlib.Path)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=9)
    parser.add_argument("--fft-length", type=int, default=63)
    parser.add_argument(
        "--backend",
        choices=("direct_fp64", "block_taylor_fast", "block_taylor_two_leg_fp64"),
        default="direct_fp64",
    )
    parser.add_argument("--explicit-tx-rx", action="store_true")
    parser.add_argument("--fixture-refusals", action="store_true")
    args = parser.parse_args()
    assert args.backend in (
        ("direct_fp64", "block_taylor_two_leg_fp64")
        if args.explicit_tx_rx
        else ("direct_fp64", "block_taylor_fast")
    )
    anchored = args.backend == "block_taylor_two_leg_fp64"
    policy = "--explicit-tx-rx" if args.explicit_tx_rx else "--holoscan-common-axis-midpoint"
    arguments = [
        str(args.file),
        str(args.channel),
        str(args.first),
        str(args.count),
        str(args.fft_length),
        args.backend,
        str(args.grid),
        policy,
    ]
    if anchored:
        arguments.extend(("--minimum-leg-range-m", "10000"))
    images = []
    for executable in (args.c_executable, args.cpp_executable):
        process = subprocess.run(
            [executable, *arguments], check=True, text=True, capture_output=True
        )
        pixels = {}
        for line in process.stdout.splitlines():
            row, col, re, im = line.split()
            pixels[int(row), int(col)] = complex(float(re), float(im))
        images.append(pixels)
        if args.fixture_refusals:
            refusals = {
                "scene_axis.cphd": "identical native SC0 and SCSS"
                if args.explicit_tx_rx
                else "common-axis policy",
                "scene_positive.cphd": "SGN=-1",
                "scene_invalid.cphd": "SIGNAL=1",
                "scene_toa.cphd": "FX-domain",
            }
            if args.explicit_tx_rx:
                refusals["scene.cphd"] = "identical native SC0 and SCSS"
            for filename, diagnostic in refusals.items():
                refused = subprocess.run(
                    [executable, str(args.file.with_name(filename)), *arguments[1:]],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert (
                    refused.returncode != 0 and diagnostic in refused.stderr and not refused.stdout
                ), refused.stderr
            refused = subprocess.run([executable, *arguments[:7]], capture_output=True, check=False)
            assert refused.returncode != 0, "Policy must be explicit"
            if args.explicit_tx_rx:
                controls = ["block_taylor_fast", arguments[6], policy]
                refused = subprocess.run(
                    [executable, *arguments[:5], *controls],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert (
                    refused.returncode != 0 and "Unsupported propagation/backend" in refused.stderr
                )
            if anchored:
                refused = subprocess.run(
                    [executable, *arguments[:8]], capture_output=True, text=True, check=False
                )
                assert (
                    refused.returncode != 0 and "requires --minimum-leg-range-m" in refused.stderr
                )
    assert images[0] == images[1], "C and C++ images differ"
    grid = args.grid.read_text().split()
    rows, cols = map(int, grid[:2])
    origin, row_step, col_step = (
        [float(x) for x in grid[start : start + 3]] for start in (2, 5, 8)
    )
    assert len(images[0]) == rows * cols
    fields, history = native_subset(args.file, args.channel, args.first, args.count)
    # Independent complex sums at corners and centre; all pixels are compared between languages.
    checks = (
        {(r, c) for r in range(rows) for c in range(cols)}
        if rows * cols <= 64
        else {(0, 0), (rows // 2, cols // 2), (rows - 1, cols - 1)}
    )
    mass = sum(abs(value) for row in history for value in row) / args.fft_length
    relative_budget = 7e-5 if anchored else 3e-7 if args.explicit_tx_rx else 5e-5
    budget = relative_budget * max(1, mass)
    worst = 0.0
    midpoint_error = 0.0
    for row, col in checks:
        point = tuple(origin[i] + row * row_step[i] + col * col_step[i] for i in range(3))
        expected = reference_pixel(fields, history, point, args.fft_length, args.explicit_tx_rx)
        worst = max(worst, abs(images[0][row, col] - expected))
        if args.explicit_tx_rx:
            midpoint = reference_pixel(fields, history, point, args.fft_length, False)
            midpoint_error = max(midpoint_error, abs(midpoint - expected))
    assert worst <= budget, (worst, budget)
    if args.fixture_refusals:
        if args.explicit_tx_rx:
            assert midpoint_error > 10 * budget, "Fixture cannot detect a midpoint substitution"
        assert max(images[0], key=lambda index: abs(images[0][index])) == (
            2,
            0,
        ), "Off-center target moved"
    print(
        json.dumps(
            {
                "file": args.file.name,
                "backend": args.backend,
                "propagation": "explicit_tx_rx" if args.explicit_tx_rx else "effective_center",
                "max_midpoint_substitution_error": midpoint_error if args.explicit_tx_rx else None,
                "first": args.first,
                "vectors": args.count,
                "samples": len(history[0]),
                "pixels": rows * cols,
                "independent_pixels": len(checks),
                "max_complex_error": worst,
                "absolute_error_budget": budget,
                "c_cpp_images_match": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
