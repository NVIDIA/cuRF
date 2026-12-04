#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the custom-cfar example runs against the scene's geometry.

Usage: check.py RUN_ROOT [--all]

RUN_ROOT holds one directory per run (baseline, swap, swap-gate, swap-planned, override,
noise-only, swap-gate-split), each with the detection writer's output in `detections/`
(`frames.jsonl` plus raw `block-<n>-<role>.c64` and `.f32` files). A check is skipped
only when its run directories are absent, and --all turns an absent run into a
failure; the exit status is nonzero when any check that ran fails. Only numpy is needed.

Expected target cells are derived here from the scene geometry, never read
from the output; see README.md ("Expected cells").
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

# Scene: the five targets of config/*.yaml, as (id, range m, range rate m/s).
# The platform is at the origin and every target moves along the line of sight.
TARGETS = [(100, 30.0, -12.0), (101, 55.0, -6.0), (102, 80.0, 0.0), (103, 105.0, 6.0),
           (104, 130.0, 12.0)]
LIGHT = 299792458.0
CARRIER_HZ = 77.0e9
AXIS_STEP_S = 1.0e-8  # fast-time sample period of the timeline
PULSES = 32
PRI_S = 50.0e-6

# Link budget of the configuration: peak power, transmit and receive power gain,
# loss, and the receiver noise (complex RMS in sqrt(W)). Target 100's RCS is 1 m^2
# and the others scale with range^4, so every target returns the same power.
PEAK_POWER_W = 1.0
TX_GAIN = RX_GAIN = 1000.0
NOISE_RMS_SQRT_W = 9.3e-5
BARKER_CHIPS = 13  # one sample per chip: pulse-compression gain of a Barker-13 code
SNR_LIMITS_DB = (20.0, 30.0)

# CFAR window of the base configuration (training + guard cells per side).
DOPPLER_EXTENT = 2 + 1
RANGE_EXTENT = 4 + 1

# Gate of the swap-gate run (inclusive bins); encloses targets 100-102 only.
GATE_RANGE = (18, 57)
GATE_DOPPLER = (14, 28)


def expected_cells():
    """Return {id: (doppler bin, range bin)} from the geometry alone."""
    wavelength = LIGHT / CARRIER_HZ
    cells = {}
    for ident, distance, rate in TARGETS:
        # This is the simulator's sampling convention, not something derived
        # from radar theory and not documented in any installed file: the
        # matched-filter peak lands on the first sample at or after the two-way
        # delay, so the bin is the ceiling, not the rounded value. It was
        # confirmed with a noise-free run (peaks at bins 21, 37, 54, 71, 87).
        range_bin = math.ceil(2.0 * distance / LIGHT / AXIS_STEP_S)
        # Approaching targets (negative range rate) have a positive Doppler
        # shift f = -2 rate / lambda; bin zero of the shifted spectrum is N/2.
        doppler_hz = -2.0 * rate / wavelength
        doppler_bin = PULSES // 2 + round(doppler_hz * PULSES * PRI_S)
        cells[ident] = (doppler_bin, range_bin)
    return cells


def computed_snr_db():
    """Expected peak-cell SNR (dB) per target: radar equation, then processing gain.

    The received power per sample is Pt Gt Gr lambda^2 rcs / ((4 pi)^3 R^4) in
    watts. The matched filter and the Doppler window each add (sum of weights)^2
    over the sum of squared weights for white noise, whatever their scaling:
    13 for the Barker-13 code, and N / ENBW for the Doppler window. The window is
    the Hamming window the Doppler stage applies by default.
    """
    wavelength = LIGHT / CARRIER_HZ
    window = np.hamming(PULSES)
    doppler_gain = window.sum() ** 2 / (window ** 2).sum()
    values = {}
    for ident, distance, _ in TARGETS:
        rcs = (distance / TARGETS[0][1]) ** 4
        received = (PEAK_POWER_W * TX_GAIN * RX_GAIN * wavelength ** 2 * rcs /
                    ((4 * math.pi) ** 3 * distance ** 4))
        snr = received / NOISE_RMS_SQRT_W ** 2 * BARKER_CHIPS * doppler_gain
        values[ident] = 10.0 * math.log10(snr)
    return values


def load(run_dir):
    """Read the first record of a detection writer directory as float arrays."""
    directory = Path(run_dir) / "detections"
    rows = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    assert len(rows) == 1, f"{directory}: expected one frame, found {len(rows)}"
    row = rows[0]
    shape = tuple(row["shape"])
    maps = {}
    for role, entry in row["files"].items():
        maps[role] = np.fromfile(directory / entry["file"], dtype=np.dtype(entry["dtype"])).reshape(
            shape)[0]
    return maps


def detections(maps):
    """Detected (Doppler, range) cells: rdmap_detects > 0."""
    return {(int(d), int(r)) for d, r in zip(*np.nonzero(maps["rdmap_detects"] > 0))}


def near(cells, target, tolerance=1):
    return any(abs(d - target[0]) <= tolerance and abs(r - target[1]) <= tolerance
               for d, r in cells)


def check_targets(name, cells, expected):
    missed = [i for i, e in expected.items() if not near(cells, e)]
    print(f"  {name}: detected {len(expected) - len(missed)}/{len(expected)} targets"
          + (f", missed {missed}" if missed else ""))
    return not missed


def main(root, require_all=False):
    root = Path(root)
    expected = expected_cells()
    print("expected (Doppler, range) cells:", expected)
    results = {}
    have = {p.name for p in root.iterdir() if (p / "detections" / "frames.jsonl").exists()}

    if "swap" in have:
        swap = load(root / "swap")
        found = detections(swap)
        print("check 1: targets, swap")
        results[1] = check_targets("swap", found, expected)
        print("check 2: false alarms outside the exclusion regions, swap")
        # Around each target: range +/-13 bins on the Doppler rows within +/-1 of
        # the target's, and every Doppler row on the range bins within +/-1.
        excluded = np.zeros(swap["rdmap_detects"].shape, dtype=bool)
        for d, r in expected.values():
            excluded[max(d - 1, 0):d + 2, max(r - 13, 0):r + 14] = True
            excluded[:, max(r - 1, 0):r + 2] = True
        stray = [(d, r) for d, r in found if not excluded[d, r]]
        print(f"  {int((~excluded).sum())} of {excluded.size} cells counted; "
              f"{len(stray)} detections in them (limit 5), {len(found)} detections in total")
        results[2] = len(stray) <= 5

    if "noise-only" in have:
        noise = load(root / "noise-only")
        print("check 3: false-alarm fraction, noise-only")
        flags = noise["rdmap_detects"] > 0
        interior = flags[DOPPLER_EXTENT:flags.shape[0] - DOPPLER_EXTENT,
                         RANGE_EXTENT:flags.shape[1] - RANGE_EXTENT]
        fraction = float(interior.mean())
        print(f"  fraction {fraction:.5f} over {interior.size} interior cells "
              "(allowed 0.005 to 0.02, nominal 0.01)")
        results[3] = 0.005 <= fraction <= 0.02

    if "baseline" in have and "swap" in have:
        print("check 4: shipped detector, baseline")
        results[4] = check_targets("baseline", detections(load(root / "baseline")), expected)

    if "swap" in have and "noise-only" in have:
        print("check 8: signal-to-noise ratio in the peak cells, swap")
        # The noise floor is the mean power of the noise-only run: same noise
        # level, targets too weak to matter.
        floor = float(noise["power"].mean())
        expected_snr = computed_snr_db()
        ok = True
        for ident, (d, r) in expected.items():
            peak = float(swap["power"][max(d - 1, 0):d + 2, max(r - 1, 0):r + 2].max())
            measured = 10.0 * math.log10(peak / floor)
            computed = expected_snr[ident]
            within = SNR_LIMITS_DB[0] <= measured <= SNR_LIMITS_DB[1]
            note = "" if abs(measured - computed) <= 1.0 else "  NOTE: computed and measured differ by more than 1 dB"
            print(f"  target {ident}: computed {computed:.2f} dB, measured {measured:.2f} dB{note}")
            ok = ok and within
        print(f"  measured values required between {SNR_LIMITS_DB[0]:.0f} and {SNR_LIMITS_DB[1]:.0f} dB")
        results[8] = ok

    if "swap-gate" in have and "swap" in have:
        print("check 5: gate, swap-gate")
        gated = load(root / "swap-gate")
        found = detections(gated)
        first_three = {i: expected[i] for i in (100, 101, 102)}
        ok = check_targets("swap-gate", found, first_three)
        outside = [(d, r) for d, r in found
                   if not (GATE_DOPPLER[0] <= d <= GATE_DOPPLER[1] and
                           GATE_RANGE[0] <= r <= GATE_RANGE[1])]
        print(f"  {len(outside)} detections outside the gate")
        same = all(np.array_equal(gated[k], swap[k]) for k in ("rdmap", "power", "noise_estimate"))
        print(f"  rdmap, power and noise_estimate identical to swap: {same}")
        results[5] = ok and not outside and same

    if "override" in have and "swap" in have:
        print("check 6: override")
        same = np.array_equal(load(root / "override")["rdmap_detects"], swap["rdmap_detects"])
        print(f"  rdmap_detects identical to swap: {same}")
        results[6] = same

    if "swap-planned" in have and "swap" in have:
        print("check 7: memory-planned run (execution.memory_plan), swap-planned")
        planned = load(root / "swap-planned")
        same = all(np.array_equal(planned[k], swap[k]) for k in swap)
        print(f"  all four maps identical to swap: {same}")
        results[7] = same

    if "swap-gate-split" in have and "swap-gate" in have:
        print("check 9: absent first block (16 pulses per block), swap-gate-split")
        rows = [json.loads(line) for line in
                (root / "swap-gate-split" / "detections" / "frames.jsonl").read_text().splitlines()]
        blocks = [row["block_header"]["block_index"] for row in rows]
        split = load(root / "swap-gate-split")
        unsplit = load(root / "swap-gate")
        same = all(np.array_equal(split[k], unsplit[k]) for k in unsplit)
        print(f"  frames written for blocks {blocks} (block 0 had no map); "
              f"all four maps identical to swap-gate: {same}")
        results[9] = blocks == [1] and same

    print("summary:", {k: ("pass" if v else "FAIL") for k, v in sorted(results.items())})
    missing = [k for k in range(1, 10) if k not in results] if require_all else []
    if missing:
        print("missing checks (run directories absent):", missing)
    return 0 if results and all(results.values()) and not missing else 1


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--all"):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], len(sys.argv) == 3))
