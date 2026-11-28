# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the public CPHD/autofocus executable against independently packed physical scenes."""

import argparse
import ast
import cmath
import json
import math
import pathlib
import struct
import subprocess

from image_formation_fixture import LIGHT_SPEED, PULSES, SAMPLES, phase_error, write


def read_image(path):
    """Read NPY independently with the standard library and validate its exact payload length."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x93NUMPY\x01\x00"
    size = struct.unpack_from("<H", raw, 8)[0]
    header = ast.literal_eval(raw[10 : 10 + size].decode())
    assert header == {"descr": "<c8", "fortran_order": False, "shape": (128, 128)}
    payload = raw[10 + size :]
    assert len(payload) == 128 * 128 * 8
    values = [complex(*pair) for pair in struct.iter_unpack("<ff", payload)]
    assert all(math.isfinite(item.real) and math.isfinite(item.imag) for item in values)
    assert max(map(abs, values)) > 0
    return values


def residual(errors):
    """Remove only PGA's documented affine ambiguity using an independent least-squares fit."""
    n = len(errors)
    mean_x, mean_y = (n - 1) / 2, sum(errors) / n
    slope = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(errors)) / sum(
        (i - mean_x) ** 2 for i in range(n)
    )
    return math.sqrt(
        sum((y - mean_y - slope * (i - mean_x)) ** 2 for i, y in enumerate(errors)) / n
    )


def check_two_leg_product(path, image):
    """Build profiles by summing the DFT and independently form a few curved-grid pixels."""
    packed = path.read_bytes()
    bins = SAMPLES + 1
    phasors = [
        [
            cmath.exp(2j * math.pi * (s - SAMPLES // 2) * (k - bins // 2) / bins)
            for s in range(SAMPLES)
        ]
        for k in range(bins)
    ]
    pixels = [(40, 40), (64, 64), (90, 90), (6, 116), (104, 17)]
    expected = [0j] * len(pixels)
    masses = [0.0] * len(pixels)
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    first, step = struct.unpack_from(">2d", packed, 4096)
    carrier = first + (SAMPLES // 2) * step
    spacing = LIGHT_SPEED / (2 * bins * step)
    for pulse in range(PULSES):
        axis = struct.unpack_from(">12dq", packed, 4096 + pulse * 104)
        tx, rx, srp, amp = axis[2:5], axis[5:8], axis[8:11], axis[11]
        native = struct.unpack_from(f">{2 * SAMPLES}f", packed, 65536 + pulse * SAMPLES * 8)
        history = [amp * complex(native[i], native[i + 1]) for i in range(0, len(native), 2)]
        for i, (row, col) in enumerate(pixels):
            y, z = (col - 63.5) * 16, (row - 63.5) * 16
            point = (a * math.sqrt(1 - y * y / (a * a) - z * z / (b * b)), y, z)
            delta = sum(math.dist(sensor, point) - math.dist(sensor, srp) for sensor in (tx, rx))
            sample = 0.5 * delta / spacing + bins // 2
            if not 0 <= sample < bins - 1:
                continue
            low = math.floor(sample)
            fraction = sample - low
            coefficients = [
                sum(v * factor for v, factor in zip(history, phasors[k], strict=True)) / bins
                for k in (low, low + 1)
            ]
            value = (1 - fraction) * coefficients[0] + fraction * coefficients[1]
            expected[i] += value * cmath.exp(2j * math.pi * carrier * delta / LIGHT_SPEED)
            masses[i] += abs(value)
    for (row, col), value, mass in zip(pixels, expected, masses, strict=True):
        error = abs(image[row * 128 + col] - value) / max(1.0, mass)
        assert error < 3e-6, (row, col, image[row * 128 + col], value, error)


def check_product(executable, work):
    """Run both propagation models and verify product admission is independent of PGA."""
    for mode, explicit, accepted in (
        ("clean", False, True),
        ("clean", True, True),
        ("nonuniform", False, True),
        ("midpoint", False, False),
        ("midpoint", True, True),
        ("drift", True, True),
        ("axis", True, False),
    ):
        path = work / f"{mode}.cphd"
        if mode == "drift":
            write(path, mode)
        prefix = work / f"product-{mode}-{'two-leg' if explicit else 'midpoint'}"
        result = subprocess.run(
            [
                str(executable),
                "--input",
                str(path),
                "--output",
                str(prefix),
                "--pulses",
                str(PULSES),
                "--size",
                "128",
                "--spacing",
                "16",
                *(["--propagation", "explicit_tx_rx"] if explicit else []),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert (result.returncode == 0) == accepted, (mode, explicit, result.stderr)
        if not accepted:
            expected = "common-axis phase bound" if explicit else "--propagation explicit_tx_rx"
            assert expected in result.stderr, result.stderr
            assert not prefix.with_suffix(".npy").exists()
            continue
        metadata = json.loads(prefix.with_suffix(".json").read_text())
        assert metadata["backend_id"] == ("direct_fp64" if explicit else "block_taylor_fast")
        assert metadata["propagation_model"] == (
            "explicit_tx_rx" if explicit else "effective_center"
        )
        assert "pga_termination" not in metadata
        assert ("midpoint_phase_bound_rad" in metadata) == (not explicit)
        image = read_image(prefix.with_suffix(".npy"))
        if mode in {"midpoint", "drift"}:
            check_two_leg_product(path, image)
        if mode == "drift":
            assert 0 < metadata["common_axis_phase_bound_rad"] < 0.02
            assert metadata["common_axis_phase_bound_rad"] == metadata["combined_phase_bound_rad"]

    refused = subprocess.run(
        [str(executable), "--propagation", "explicit_tx_rx", "--backend", "block_taylor_fast"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert refused.returncode != 0 and "requires direct_fp64" in refused.stderr


def main():
    """Run the qualify image formation qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=pathlib.Path, required=True)
    parser.add_argument("--formation", type=pathlib.Path, required=True)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    help_result = subprocess.run(
        [str(args.executable), "--help"], check=True, capture_output=True, text=True
    )
    assert "--input" in help_result.stdout
    assert "Both passes: block_taylor_fast (default)" in help_result.stdout
    midpoint_warning = "midpoint backprojection accuracy could not be certified"
    for pulses in (PULSES, PULSES - 1):
        clean_focus = {}
        for mode in (
            ("clean", "corrupt", "positive", "nonuniform", "axis", "midpoint")
            if pulses == PULSES
            else ("clean", "corrupt")
        ):
            suffix = "" if pulses == PULSES else f"-{pulses}"
            path = args.work / (mode + suffix + ".cphd")
            write(path, mode, pulses)
            selections = (
                ("direct_fp64", "block_taylor_fast", None)
                if mode == "corrupt"
                else ("direct_fp64", "block_taylor_fast")
                if mode == "clean"
                else ("direct_fp64",)
            )
            taylor_image = None
            for selection in selections:
                backend_id = "block_taylor_fast" if selection is None else selection
                tag = "default" if selection is None else backend_id
                prefix = args.work / f"{mode}{suffix}-{tag}"
                result = subprocess.run(
                    [
                        str(args.executable),
                        "--input",
                        str(path),
                        "--output",
                        str(prefix),
                        "--pulses",
                        str(pulses),
                        "--size",
                        "128",
                        "--spacing",
                        "16",
                        "--auxiliary-rows",
                        "64",
                        "--scatterers",
                        "5",
                        *(["--backend", backend_id] if selection is not None else []),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if mode in {"positive", "nonuniform", "axis", "midpoint"}:
                    assert result.returncode != 0, (mode, result.stderr)
                    expected = {
                        "positive": "SGN=-1",
                        "nonuniform": "refusal_flags=2",
                        "axis": "refusal_flags=1",
                        "midpoint": "refusal_flags=1",
                    }
                    assert expected[mode] in result.stderr, result.stderr
                    warn_expected = mode == "midpoint"
                    assert (midpoint_warning in result.stderr) == warn_expected, result.stderr
                    if mode == "midpoint":
                        assert "--propagation explicit_tx_rx" in result.stderr, result.stderr
                    assert not prefix.with_suffix(".npy").exists()
                    continue
                assert result.returncode == 0, result.stderr
                assert midpoint_warning not in result.stderr, result.stderr
                image = read_image(prefix.with_suffix(".npy"))
                if mode == "corrupt" and selection == "block_taylor_fast":
                    taylor_image = image
                elif selection is None:
                    assert image == taylor_image, "Default and explicit TaylorFast images differ"
                metadata = json.loads(prefix.with_suffix(".json").read_text())
                assert metadata["pulse_count"] == pulses and metadata["fft_length"] == 65
                assert metadata["surface"] == "WGS84 constant ellipsoidal height"
                assert metadata["frame"] == "ECEF" and metadata["processing_frame"] == "ENU"
                assert metadata["backend_id"] == backend_id
                assert len(metadata["processing_anchor"]) == 3
                assert metadata["processing_origin_ecef_m"] == metadata["surface_center_m"]
                assert metadata["height_source"] == "selected SRP"
                assert abs(metadata["ellipsoidal_height_m"]) < 1e-6
                assert metadata["setup_refusal_flags"] == 0
                assert metadata["midpoint_phase_bound_rad"] > 0
                assert metadata["combined_phase_bound_rad"] <= 0.02
                assert metadata["source_origin_m"] == metadata["pulse_origin_m"]
                assert metadata["source_step_m"] == metadata["pulse_step_m"]
                pgm = prefix.with_suffix(".pgm").read_bytes()
                assert pgm.startswith(b"P5\n128 128\n255\n")
                assert len(pgm) == len(b"P5\n128 128\n255\n") + 128 * 128
                focus = sum(abs(value) ** 4 for value in image)
                if mode == "clean":
                    clean_focus[backend_id] = focus
                else:
                    assert metadata["pga_accepted_iterations"] > 0
                    phase = metadata["pulse_phase_error_rad"]
                    assert len(phase) == pulses
                    rms = residual([phase[p] - phase_error(p, pulses) for p in range(pulses)])
                    assert rms < 0.05, (backend_id, rms)
                    assert focus > 0.95 * clean_focus[backend_id], (
                        backend_id,
                        focus / clean_focus[backend_id],
                    )
                    print(
                        f"backend {backend_id}: phase RMS {rms:.8g} rad; focus "
                        f"{focus / clean_focus[backend_id]:.8g}"
                    )

    check_product(args.formation, args.work)


if __name__ == "__main__":
    main()
