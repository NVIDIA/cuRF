#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare a baked scattering-center table with full SBR, dwell by dwell.

Bakes the generic transport over the aspects of its pass (curf-bake-scatterers), then runs
config/transport-sbr.yaml and config/transport-table.yaml at each dwell position.

A table bin reproduces SBR exactly only for the radar it was baked with: at the bin's centre
direction and at the bake distance. The pass is far inside the transport's far-field distance
(2 D^2 / lambda, about 64 km for its 31 m at 10 GHz), so the table is baked with its radar at the
pass's closest range (BAKE_RANGE_M) rather than at the baker's far-field default. Across a bin
the baker's voxel merge allows up to pi/4 of phase error at the bin's edge, so a single dwell
between centres can still differ from SBR by a few dB. The study therefore has two groups:

- sweep: one dwell per sampled aspect of the pass, placed where the table is exact: the radar
  along the centre direction of the bin that holds the aspect, BAKE_RANGE_M from the mesh's
  bounding-box centre (the baker's origin). These check the bake and the runtime dwell by dwell:
  - mean RCS per 10-degree aspect sector, in dB: each dwell's received energy times R^4 (its
    propagation loss undone) before the sector mean, so near and far dwells count alike; the
    mean received energy is reported beside it;
  - the range-profile peak (range bin of the largest Doppler-summed power);
  - the range-Doppler peak power per sector, in dB, compensated the same way;
  - the strongest range-Doppler cell of every dwell, which must sit in the same Doppler bin and
    range bin as SBR's within one bin; the dwell with the largest disagreement is reported and
    its two maps are saved (worst-dwell-*.npy, and a .png with matplotlib);
- dense: dwells on the pass at broadside (3.16 to 3.18 km), at whatever aspect inside their bins
  they fall. These check what a table promises between bin centres:
  - mean RCS over the dense dwells, compensated, in dB;
  - the dwell-to-dwell fluctuation (two-sample KS), compensated;
  - the per-dwell RCS and peak-cell differences (reported only);
- wall time per dwell of each method (reported only).

Writes <run>/summary.json (and plots when matplotlib is installed). From the repository root:

    python3 examples/simulation/scenarios/pulse-doppler/scatterer-table/scripts/compare.py \\
        --sdk "$SDK" --run study [--size test|full]
"""

import argparse
import json
import math
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[3] / "common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402

ROOT = pipeline.ROOT
TRANSPORT_OBJ = ROOT / "examples/simulation/assets/generic-transport/generic-transport.obj"
SBR_CONFIG = HERE / "config/transport-sbr.yaml"
TABLE_CONFIG = HERE / "config/transport-table.yaml"

ABEAM_M = 3000.0  # the pass's closest horizontal distance (+y)
ALTITUDE_M = 1000.0
# The radar's position (both configs: platform at the scene origin, monostatic).
RADAR_M = (0.0, 0.0, 0.0)
PULSES = 16
SECTOR_DEG = 10.0

# The pass's closest range: the bake distance, and the sweep dwells' range.
BAKE_RANGE_M = math.hypot(ABEAM_M, ALTITUDE_M)

# Dwell counts: the sweep spans aspects -50..-130 deg (each moved to its bin's centre), the dense
# set -85..-95 deg (on the pass).
SIZES = {"test": {"sweep": 33, "dense": 50}, "full": {"sweep": 81, "dense": 100}}

# The bake covers the pass with a margin: the radar seen from the transport's body frame sits at
# azimuth -45..-135 deg and elevation -13..-19 deg.
BAKE = {
    "--frequency-hz": "1.0e10",
    "--max-bandwidth-hz": "2.0e7",
    "--step-deg": "1",
    "--azimuth-min-deg": "-140",
    "--azimuth-span-deg": "100",
    "--elevation-min-deg": "-20",
    "--elevation-max-deg": "-10",
    "--max-bounces": "3",
    "--far-field-m": repr(BAKE_RANGE_M),
}

# Starting tolerances.
MEAN_RCS_DB = 1.0
RD_PEAK_DB = 1.0
RANGE_BINS = 1
PEAK_CELL_BINS = 1  # the strongest cell may move this far in Doppler and in range
KS_ALPHA_COEFFICIENT = 1.358  # c(alpha) of the two-sample KS test at alpha = 0.05


def along_track_m(azimuth_deg):
    """Position x of the transport at which the radar is at body azimuth `azimuth_deg`.

    The transport flies +x with an identity attitude, so the body-frame vector toward the radar is
    (-x, -ABEAM, -ALTITUDE) and azimuth = atan2(-ABEAM, -x).
    """
    a = math.radians(azimuth_deg)
    return ABEAM_M * math.cos(a) / math.sin(a)


def pass_position_m(azimuth_deg):
    """The transport's position on the pass where the radar is at body azimuth `azimuth_deg`."""
    return [along_track_m(azimuth_deg), ABEAM_M, ALTITUDE_M]


def aspect_deg(position_m):
    """Body azimuth and elevation of the radar (at the scene origin) from the transport."""
    x, y, z = (-v for v in position_m)
    return math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y)))


def mesh_center_m():
    """Centre of the transport's bounding box: the origin of the baker's radar positions."""
    vertices = np.array(
        [
            [float(v) for v in line.split()[1:4]]
            for line in TRANSPORT_OBJ.read_text().splitlines()
            if line.startswith("v ")
        ]
    )
    return 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))


def bake_radar_position_m(center_m, azimuth_deg, elevation_deg):
    """The transport's position that puts the radar where the baker put it for this direction.

    The baker's radar is BAKE_RANGE_M from the mesh's bounding-box centre along the bin's look
    direction (body frame). With an identity attitude and the radar at the scene origin, the
    body-frame vector to the radar is minus the position.
    """
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    look = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    return [float(v) for v in -(center_m + BAKE_RANGE_M * look)]


def table_grid(table):
    """A scatterer table's grid, from its JSON metadata (offset and size at bytes 16 and 24)."""
    with open(table, "rb") as f:
        offset, size = struct.unpack_from("<QQ", f.read(32), 16)
        f.seek(offset)
        return json.loads(f.read(size))["grid"]


def bin_center_deg(grid, azimuth_deg, elevation_deg):
    """Centre (azimuth, elevation) of the bin holding a look direction.

    The runtime's lookup (scatterer_table::locate and bin_center): rows of equal height from
    elevation_min_deg, row r split into azimuth_counts[r] equal columns from azimuth_min_deg.
    """
    counts = grid["azimuth_counts"]
    height = (grid["elevation_max_deg"] - grid["elevation_min_deg"]) / len(counts)
    row = math.floor((elevation_deg - grid["elevation_min_deg"]) / height)
    row = min(max(row, 0), len(counts) - 1)
    width = grid["azimuth_span_deg"] / counts[row]
    column = math.floor(((azimuth_deg - grid["azimuth_min_deg"]) % 360.0) / width)
    column = min(max(column, 0), counts[row] - 1)
    azimuth = (grid["azimuth_min_deg"] + (column + 0.5) * width + 180.0) % 360.0 - 180.0
    return azimuth, grid["elevation_min_deg"] + (row + 0.5) * height


def bake(sdk, table):
    """Bake the transport's table with the SDK's curf-bake-scatterers; return its summary."""
    command = [
        str(sdk / "bin/curf-bake-scatterers"),
        "--obj",
        str(TRANSPORT_OBJ),
        "--output",
        str(table),
    ]
    for flag, value in BAKE.items():
        command += [flag, value]
    command.append("--quiet")
    start = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"curf-bake-scatterers failed:\n{result.stderr[-3000:]}")
    summary = json.loads(result.stdout.strip().splitlines()[-1])
    summary["wall_s"] = time.perf_counter() - start
    return summary


def only(out, pattern):
    """The one tensor file matching `pattern` beneath `out`, as a flat array."""
    matches = sorted(out.glob(f"**/{pattern}"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one {pattern} under {out}, found {matches}")
    return pipeline.tensor(matches[0])


def dwell(sdk, plugins, config, out, position_m, table=None):
    """Run one dwell; return its energy, range-peak bin, RD peak power and cell, and wall time."""
    out.mkdir(parents=True)
    x, y, z = (float(v) for v in position_m)
    overrides = [
        f"output.dir={out}",
        f"meshes.transport.position_m=[{x!r}, {y!r}, {z!r}]",
    ]
    if table is not None:
        overrides.append(f"meshes.transport.mesh.table={table}")
    start = time.perf_counter()
    code = pipeline.run(sdk / "bin/curf-run", plugins, config, out, overrides)
    seconds = time.perf_counter() - start
    if code != 0:
        raise RuntimeError(
            f"curf-run exited {code} for {out.name}:\n{(out / 'stderr.log').read_text()[-3000:]}"
        )
    iq = only(out, "block-0.c64").astype(np.complex128)
    rd = only(out, "block-0-rdmap.c64").astype(np.complex128).reshape(PULSES, -1)
    power = np.abs(rd) ** 2
    doppler_bin, range_bin = np.unravel_index(int(np.argmax(power)), power.shape)
    return {
        "energy": float(np.sum(np.abs(iq) ** 2)),
        "range_bin": int(np.argmax(power.sum(axis=0))),
        "rd_peak": float(power.max()),
        # The strongest cell [Doppler bin, range bin]: where the map puts the target.
        "peak_cell": [int(doppler_bin), int(range_bin)],
        "run": out.name,
        "seconds": seconds,
    }


def range_doppler_power(run_dir, run):
    """One dwell's range-Doppler power map [Doppler, range], reloaded from its run directory."""
    rd = only(run_dir / run, "block-0-rdmap.c64").astype(np.complex128).reshape(PULSES, -1)
    return np.abs(rd) ** 2


def run_study(sdk, run_dir, size):
    """Bake, run every dwell with both methods and write dwells.json; return its content."""
    sdk = Path(sdk).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    table = run_dir / "transport.curfsct"
    baked = bake(sdk, table)
    plugins = pipeline.plugins_from_sdk(sdk)
    grid = table_grid(table)
    center_m = mesh_center_m()
    counts = SIZES[size]
    aspects = [("sweep", a) for a in np.linspace(-50.0, -130.0, counts["sweep"])]
    aspects += [("dense", a) for a in np.linspace(-85.0, -95.0, counts["dense"])]
    dwells = []
    for index, (group, azimuth) in enumerate(aspects):
        position = pass_position_m(float(azimuth))
        azimuth_deg, elevation_deg = aspect_deg(position)
        if group == "sweep":
            azimuth_deg, elevation_deg = bin_center_deg(grid, azimuth_deg, elevation_deg)
            position = bake_radar_position_m(center_m, azimuth_deg, elevation_deg)
        record = {
            "group": group,
            "azimuth_deg": azimuth_deg,
            "elevation_deg": elevation_deg,
            "position_m": position,
        }
        record["sbr"] = dwell(sdk, plugins, SBR_CONFIG, run_dir / f"sbr-{index:03d}", position)
        record["table"] = dwell(
            sdk, plugins, TABLE_CONFIG, run_dir / f"table-{index:03d}", position, table
        )
        dwells.append(record)
    data = {"size": size, "bake": baked, "dwells": dwells}
    (run_dir / "dwells.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between the empirical CDFs."""
    a, b = np.sort(a), np.sort(b)
    values = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, values, side="right") / a.size
    cdf_b = np.searchsorted(b, values, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def db(ratio):
    """A power ratio in dB (minus infinity for zero)."""
    return 10.0 * math.log10(ratio) if ratio > 0 else -math.inf


def slant_range_m(dwell_record):
    """Radar to the transport's body origin at a dwell (m)."""
    return math.dist(RADAR_M, dwell_record["position_m"])


def rcs_scale(dwell_record):
    """The factor that turns a dwell's received power into one proportional to RCS.

    Received power goes as sigma / (R_tx^2 R_rx^2) = sigma / R^4 for this monostatic radar with
    an isotropic antenna; everything else (power, gains, wavelength) is the same at every dwell.
    Relative to the closest approach, so the values stay near the received ones.
    """
    closest_m = math.hypot(ABEAM_M, ALTITUDE_M)
    return (slant_range_m(dwell_record) / closest_m) ** 4


def analyze(data):
    """Per-sector and per-dwell comparisons; returns the summary with a pass flag per check."""
    sweep = [d for d in data["dwells"] if d["group"] == "sweep"]
    dense = [d for d in data["dwells"] if d["group"] == "dense"]
    sectors = {}
    for d in sweep:
        sectors.setdefault(math.floor(d["azimuth_deg"] / SECTOR_DEG) * SECTOR_DEG, []).append(d)

    def sector_mean(members, method, key, compensate):
        return np.mean([d[method][key] * (rcs_scale(d) if compensate else 1.0) for d in members])

    sector_rows = []
    for start in sorted(sectors):
        members = sectors[start]
        rows = {}
        for name, key, compensate in (
            ("mean_rcs_db", "energy", True),
            ("mean_energy_db", "energy", False),
            ("rd_peak_db", "rd_peak", True),
            ("rd_peak_received_db", "rd_peak", False),
        ):
            table = sector_mean(members, "table", key, compensate)
            sbr = sector_mean(members, "sbr", key, compensate)
            rows[name] = db(table / sbr)
        ranges = [slant_range_m(d) for d in members]
        sector_rows.append(
            {
                "sector_deg": [start, start + SECTOR_DEG],
                "dwells": len(members),
                "range_m": [min(ranges), max(ranges)],
                **rows,
            }
        )
    range_offsets = [abs(d["table"]["range_bin"] - d["sbr"]["range_bin"]) for d in sweep]

    # Where each map puts the target, dwell by dwell: the strongest cell must sit in the same
    # Doppler bin (the axis wraps) and range bin, within PEAK_CELL_BINS. A sector mean of the
    # peak power cannot see a return in the wrong Doppler bin, nor one bad aspect.
    def cell_offsets(d):
        (sbr_doppler, sbr_range), (table_doppler, table_range) = (
            d["sbr"]["peak_cell"],
            d["table"]["peak_cell"],
        )
        doppler = abs(table_doppler - sbr_doppler) % PULSES
        return min(doppler, PULSES - doppler), abs(table_range - sbr_range)

    def dwell_row(index, d):
        doppler_offset, range_offset = cell_offsets(d)
        return {
            "dwell": index,
            "azimuth_deg": d["azimuth_deg"],
            "sbr_peak_cell": d["sbr"]["peak_cell"],
            "table_peak_cell": d["table"]["peak_cell"],
            "doppler_offset_bins": doppler_offset,
            "range_offset_bins": range_offset,
            # Same geometry in both runs, so the propagation loss cancels here.
            "rd_peak_db": db(d["table"]["rd_peak"] / d["sbr"]["rd_peak"]),
        }

    def cell_offset(row):
        return max(row["doppler_offset_bins"], row["range_offset_bins"])

    dwell_rows = [dwell_row(i, d) for i, d in enumerate(data["dwells"])]
    per_dwell = [
        r for r, d in zip(dwell_rows, data["dwells"], strict=True) if d["group"] == "sweep"
    ]
    in_bin = [r for r, d in zip(dwell_rows, data["dwells"], strict=True) if d["group"] == "dense"]
    worst_location = max(per_dwell, key=cell_offset)
    worst_peak = max(per_dwell, key=lambda r: abs(r["rd_peak_db"]))

    def normalized(method):
        rcs = np.array([d[method]["energy"] * rcs_scale(d) for d in dense])
        return rcs / rcs.mean()

    ks = ks_statistic(normalized("sbr"), normalized("table"))
    critical = KS_ALPHA_COEFFICIENT * math.sqrt(2.0 / len(dense))
    dense_rcs_db = db(
        sector_mean(dense, "table", "energy", True) / sector_mean(dense, "sbr", "energy", True)
    )
    dense_dwell_db = [db(d["table"]["energy"] / d["sbr"]["energy"]) for d in dense]
    seconds = {
        m: float(np.mean([d[m]["seconds"] for d in data["dwells"]])) for m in ("sbr", "table")
    }

    checks = {
        "mean_rcs_per_sector": all(abs(r["mean_rcs_db"]) <= MEAN_RCS_DB for r in sector_rows),
        "mean_rcs_dense": abs(dense_rcs_db) <= MEAN_RCS_DB,
        "range_peak_within_one_bin": max(range_offsets) <= RANGE_BINS,
        "rd_peak_per_sector": all(abs(r["rd_peak_db"]) <= RD_PEAK_DB for r in sector_rows),
        "rd_peak_cell_per_dwell": all(
            r["doppler_offset_bins"] <= PEAK_CELL_BINS and r["range_offset_bins"] <= PEAK_CELL_BINS
            for r in per_dwell
        ),
        "fluctuation_ks": ks <= critical,
    }
    return {
        "size": data["size"],
        "bake": data["bake"],
        "sectors": sector_rows,
        "largest_range_offset_bins": max(range_offsets),
        # The dwell whose strongest cells are farthest apart, and the one whose peak powers
        # differ most (reported, not checked: single dwells fluctuate more than sector means).
        "worst_peak_cell": worst_location,
        "worst_peak_power": worst_peak,
        # Between bin centres (reported, apart from the mean RCS and the KS test): how far single
        # dwells stray from SBR where the table's merged centers are only approximate.
        "dense": {
            "dwells": len(dense),
            "mean_rcs_db": dense_rcs_db,
            "rcs_db_rms": float(np.sqrt(np.mean(np.square(dense_dwell_db)))),
            "largest_rcs_db": max(dense_dwell_db, key=abs),
            "largest_peak_cell_offset_bins": max(cell_offset(r) for r in in_bin),
        },
        "fluctuation": {"dwells": len(dense), "ks_statistic": ks, "critical_5pct": critical},
        "mean_seconds_per_dwell": seconds,
        "checks": checks,
        "passed": all(checks.values()),
    }


def plot(data, run_dir):
    """RCS against aspect and the fluctuation CDFs, when matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    sweep = sorted(
        (d for d in data["dwells"] if d["group"] == "sweep"), key=lambda d: d["azimuth_deg"]
    )
    dense = [d for d in data["dwells"] if d["group"] == "dense"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for method in ("sbr", "table"):
        left.plot(
            [d["azimuth_deg"] for d in sweep],
            [10 * math.log10(d[method]["energy"] * rcs_scale(d)) for d in sweep],
            label=method,
        )
        rcs = np.sort([d[method]["energy"] * rcs_scale(d) for d in dense])
        right.step(
            rcs / rcs.mean(),
            np.arange(1, rcs.size + 1) / rcs.size,
            label=method,
        )
    left.set_xlabel("body azimuth of the radar (deg)")
    left.set_ylabel("RCS (energy x R^4, dB, relative)")
    right.set_xlabel("dwell RCS / mean (dense sector)")
    right.set_ylabel("CDF")
    for axis in (left, right):
        axis.legend()
        axis.grid(alpha=0.3)
    path = run_dir / "comparison.png"
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    return path


def worst_dwell_maps(data, summary, run_dir):
    """Both methods' range-Doppler maps of the dwell with the largest disagreement.

    That is the dwell whose strongest cells are farthest apart, or, when every dwell's cells
    agree, the one whose peak powers differ most. Saves both power maps as .npy files in run_dir
    and, when matplotlib is installed, plots them side by side on one dB scale with each peak
    marked. Returns the paths written.
    """
    location = summary["worst_peak_cell"]
    moved = max(location["doppler_offset_bins"], location["range_offset_bins"]) > 0
    worst = location if moved else summary["worst_peak_power"]
    record = data["dwells"][worst["dwell"]]
    maps = {m: range_doppler_power(run_dir, record[m]["run"]) for m in ("sbr", "table")}
    stem = f"worst-dwell-{worst['dwell']:03d}"
    paths = []
    for method, power in maps.items():
        path = run_dir / f"{stem}-{method}.npy"
        np.save(path, power)
        paths.append(path)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return paths
    top = max(float(power.max()) for power in maps.values())
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for axis, (method, power) in zip(axes, maps.items(), strict=True):
        image = axis.imshow(
            10 * np.log10(np.maximum(power, top * 1e-6) / top),
            aspect="auto",
            origin="lower",
            vmin=-40,
            vmax=0,
            interpolation="nearest",
        )
        doppler_bin, range_bin = record[method]["peak_cell"]
        axis.plot(range_bin, doppler_bin, "r+", markersize=12)
        axis.set_title(f"{method}: peak at Doppler {doppler_bin}, range {range_bin}")
        axis.set_xlabel("range bin")
    axes[0].set_ylabel("Doppler bin")
    figure.colorbar(image, ax=axes, label="dB re the larger peak")
    figure.suptitle(
        f"dwell {worst['dwell']}, body azimuth {worst['azimuth_deg']:.1f} deg: "
        f"peak power {worst['rd_peak_db']:+.2f} dB"
    )
    path = run_dir / f"{stem}.png"
    figure.savefig(path, dpi=120)
    paths.append(path)
    return paths


def main():
    """Run or reload the study, write summary.json and return 1 when a check fails."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--size", choices=sorted(SIZES), default="full")
    args, run_dir = pipeline.example_arguments(parser, HERE)
    if args.analyze_only:
        data = json.loads((run_dir / "dwells.json").read_text())
    else:
        data = run_study(args.sdk, run_dir, args.size)
    summary = analyze(data)
    summary["worst_dwell_maps"] = [str(p) for p in worst_dwell_maps(data, summary, run_dir)]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure = plot(data, run_dir)
    print(json.dumps(summary, indent=2))
    if figure:
        print(f"plot: {figure}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
