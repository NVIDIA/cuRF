# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the feeder's wave-follower reference outputs.

The outputs are irregular_feeder_*.csv, regular_feeder.csv and their entries in provenance.json.

    python generate_feeder.py [--check]

The linear response is study/ships.py steady_response (FP64 numpy), on the stored components
(components_<sea>.csv) with the feeder's particulars (study/ships.py FEEDER). That function reproduces
the stored Wigley outputs, which an implementation outside this repository wrote, to 1e-13
relative; this script checks that before it writes anything. No value comes from cuRF output
or from tests/ship_sea/test_seakeeping.py.

--check writes nothing and fails when a stored file differs from what this script would write.

Run inside the development container (numpy and scipy).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import ships  # noqa: E402
from ss0_common import GRAVITY_MPS2, SHIP_SPEED_MPS  # noqa: E402

HEADING_DEG = 30.0  # provenance.json ship_heading_deg
START_XY_M = (0.0, 1000.0)  # provenance.json reference_position_m
TIMES_S = 0.0137 + np.arange(300.0)  # provenance.json pulse_times_s
CASES = {  # case: (sea, speed m/s)
    "feeder_ss3_head": ("ss3_head", SHIP_SPEED_MPS),
    "feeder_ss3_beam": ("ss3_beam", SHIP_SPEED_MPS),
    "feeder_ss5_head": ("ss5_head", SHIP_SPEED_MPS),
    "feeder_ss5_beam": ("ss5_beam", SHIP_SPEED_MPS),
    "feeder_swell_moored": ("swell_beam", 0.0),
}
REGULAR_SPEEDS_MPS = (0.0, SHIP_SPEED_MPS)
REGULAR_MU_DEG = (0.0, 45.0, 90.0, 135.0, 180.0)
REGULAR_LAMBDA_OVER_L = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
REGULAR_AMPLITUDE_M = 0.5
WIGLEY_AGREEMENT = 1.0e-12  # steady_response against the stored Wigley outputs


def read_csv(path: Path) -> dict:
    """Read a comma-separated table into column name -> values, skipping # comments."""
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    names = lines[0].split(",")
    values = np.array([[float(v) for v in line.split(",")] for line in lines[1:]])
    return {name: values[:, i] for i, name in enumerate(names)}


def csv_text(names: list[str], columns: list[np.ndarray]) -> str:
    """Return the table as text: a header line and one row of repr(float) values per entry."""
    rows = [",".join(repr(float(v)) for v in row) for row in zip(*columns, strict=True)]
    return "\n".join([",".join(names), *rows]) + "\n"


def sea_components(record: dict, sea: str) -> ships.WaveComponents:
    """Read the stored components of a sea of provenance.json."""
    table = read_csv(HERE / record["seas"][sea]["file"])
    return ships.WaveComponents(
        np.stack([table["kx_rad_m"], table["ky_rad_m"]], axis=1),
        table["angular_frequency_rad_s"],
        table["re_c_m"] + 1j * table["im_c_m"],
    )


def hull_of(entry: dict) -> ships.ShipParticulars:
    """Return a provenance.json hull as the study's particulars.

    The pivot is at the body origin: the cases' body frame has its origin over the center of
    the waterline section.
    """
    return ships.ShipParticulars(
        name=entry["name"],
        obj=None,
        length_m=entry["length_m"],
        beam_m=entry["beam_m"],
        draft_m=entry["draft_m"],
        block_coefficient=0.0,
        gm_ratio=0.0,
        pivot_m=np.zeros(3),
        periods_s=np.array(entry["natural_periods_s"]),
        damping=np.array(entry["damping_ratio"]),
    )


def response(
    hull: ships.ShipParticulars,
    waves: ships.WaveComponents,
    speed_mps: float,
    times_s,
    forcing_only: bool = False,
):
    """Return steady_response on the cases' track: heading 30 deg from START_XY_M."""
    heading = math.radians(HEADING_DEG)
    velocity = (speed_mps * math.cos(heading), speed_mps * math.sin(heading))
    return ships.steady_response(hull, waves, times_s, velocity, heading, START_XY_M, forcing_only)


def check_wigley(record: dict) -> float:
    """Return the largest relative difference of steady_response from the stored Wigley outputs."""
    worst = 0.0
    hull = hull_of(record["hulls"]["wigley_full"])
    for entry in record["cases"].values():
        if entry["hull"] != "wigley_full":
            continue
        stored = read_csv(HERE / entry["file"])
        q, q_dot = response(
            hull, sea_components(record, entry["sea"]), entry["speed_mps"], stored["time_s"]
        )
        for values, names in (
            (q, ("heave_m", "roll_rad", "pitch_rad")),
            (q_dot, ("heave_rate_mps", "roll_rate_rad_s", "pitch_rate_rad_s")),
        ):
            for row, name in zip(values, names, strict=True):
                worst = max(
                    worst, float(np.abs(row - stored[name]).max() / np.abs(stored[name]).max())
                )
    return worst


def feeder_entry() -> dict:
    """Return the feeder's hull entry of provenance.json, from study/ships.py."""
    feeder = ships.particulars("feeder")
    mesh = ships.load_obj(feeder.obj)
    section = ships.waterline_section(mesh)
    low, high = section.min(axis=0), section.max(axis=0)
    return {
        "name": "feeder",
        "length_m": feeder.length_m,
        "beam_m": feeder.beam_m,
        "draft_m": feeder.draft_m,
        "displacement_kg": ships.displacement_kg(feeder),
        "natural_periods_s": feeder.periods_s.tolist(),
        "damping_ratio": feeder.damping.tolist(),
        "center_of_gravity_m": list(ships.FEEDER["center_of_gravity_m"]),
        "waterline_section_m": {
            "x": [float(low[0]), float(high[0])],
            "y": [float(low[1]), float(high[1])],
            "center_x": float(0.5 * (low[0] + high[0])),
            "center_y": float(0.5 * (low[1] + high[1])),
            "points": int(len(section)),
        },
        "mesh_sha256": hashlib.sha256(Path(feeder.obj).read_bytes()).hexdigest(),
        "source": "examples/simulation/assets/feeder/feeder.obj; particulars of "
        "study/ships.py FEEDER (measured L_wl, B_wl, T and Cb 0.60; GM_T = 0.9 m; class formulas "
        "for the periods); "
        "center_of_gravity_m is in mesh coordinates, over the center of the z = 0 section; the "
        "body frame of the cases has its origin there",
    }


def irregular(record: dict, hull: ships.ShipParticulars, case: str) -> tuple[str, dict]:
    """Return an irregular case's CSV text and its provenance.json entry."""
    sea, speed = CASES[case]
    waves = sea_components(record, sea)
    q, q_dot = response(hull, waves, speed, TIMES_S)
    forcing, _ = response(hull, waves, speed, TIMES_S, forcing_only=True)
    names = [
        "time_s",
        "heave_m",
        "roll_rad",
        "pitch_rad",
        "heave_rate_mps",
        "roll_rate_rad_s",
        "pitch_rate_rad_s",
        "forcing_heave_m",
        "forcing_roll_rad",
        "forcing_pitch_rad",
    ]
    text = csv_text(names, [TIMES_S, *q, *q_dot, *forcing])
    dense, _ = response(hull, waves, speed, np.arange(0.0, 300.0 + 1e-9, 0.05))
    entry = {
        "hull": "feeder",
        "sea": sea,
        "speed_mps": speed,
        "course_deg": HEADING_DEG,
        "file": f"irregular_{case}.csv",
        "modal_sums": "numpy (study/ships.py steady_response)",
        "peak_linear_angle_deg_0_300s_at_0p05s": float(np.degrees(np.abs(dense[1:]).max())),
        "peak_heave_m_0_300s_at_0p05s": float(np.abs(dense[0]).max()),
    }
    return text, entry


def regular(hull: ships.ShipParticulars) -> tuple[str, float]:
    """Return the regular-wave table's CSV text and its worst fit residual.

    Heave / zeta_a, roll and pitch / (k zeta_a) and their phases for one regular wave: a
    least-squares fit of A in q(t) = Re(A exp(-i omega_e t)) to the steady response (ship along
    +x at the origin, the wave's phase zero there).
    """
    names = [
        "froude",
        "speed_mps",
        "mu_deg",
        "lambda_over_L",
        "omega_rad_s",
        "k_rad_m",
        "omega_e_rad_s",
        "heave_amp",
        "heave_phase_deg",
        "roll_amp",
        "roll_phase_deg",
        "pitch_amp",
        "pitch_phase_deg",
        "fit_residual_relative",
    ]
    rows, worst = [], 0.0
    for speed in REGULAR_SPEEDS_MPS:
        for mu in REGULAR_MU_DEG:
            for ratio in REGULAR_LAMBDA_OVER_L:
                k = 2.0 * math.pi / (ratio * hull.length_m)
                omega = math.sqrt(GRAVITY_MPS2 * k)
                direction = math.radians(mu)
                waves = ships.WaveComponents(
                    np.array([[k * math.cos(direction), k * math.sin(direction)]]),
                    np.array([omega]),
                    np.array([REGULAR_AMPLITUDE_M + 0.0j]),
                )
                omega_e = omega - speed * k * math.cos(direction)
                times = np.linspace(0.0, 2.0 * math.pi / abs(omega_e), 64, endpoint=False)
                q, _ = ships.steady_response(hull, waves, times, (speed, 0.0), 0.0, (0.0, 0.0))
                basis = np.stack([np.cos(omega_e * times), np.sin(omega_e * times)], axis=1)
                fit, *_ = np.linalg.lstsq(basis, q.T, rcond=None)  # q = a cos + b sin, A = a + i b
                residual = float(np.abs(basis @ fit - q.T).max() / max(np.abs(q).max(), 1e-300))
                worst = max(worst, residual)
                row = [
                    speed / math.sqrt(GRAVITY_MPS2 * hull.length_m),
                    speed,
                    mu,
                    ratio,
                    omega,
                    k,
                    omega_e,
                ]
                for m, norm in enumerate(
                    (REGULAR_AMPLITUDE_M, k * REGULAR_AMPLITUDE_M, k * REGULAR_AMPLITUDE_M)
                ):
                    amplitude = complex(fit[0, m], fit[1, m]) / norm
                    row += [
                        abs(amplitude),
                        math.degrees(math.atan2(amplitude.imag, amplitude.real)),
                    ]
                rows.append([*row, residual])
    return csv_text(names, list(np.array(rows).T)), worst


def main() -> int:
    """Check steady_response against the Wigley outputs, then write or check the feeder files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "provenance.json"
    record = json.loads(path.read_text())
    wigley = check_wigley(record)
    print(f"steady_response against the stored Wigley outputs: {wigley:.2e} relative")
    if wigley > WIGLEY_AGREEMENT:
        raise SystemExit("steady_response does not reproduce the stored Wigley outputs")

    record["hulls"]["feeder"] = feeder_entry()
    hull = hull_of(record["hulls"]["feeder"])
    files = {}
    for case in CASES:
        text, entry = irregular(record, hull, case)
        record["cases"][case] = entry
        files[entry["file"]] = text
    text, residual = regular(hull)
    files["regular_feeder.csv"] = text
    for name, text in files.items():
        entry = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
        if name == "regular_feeder.csv":
            entry = {
                "hull": "feeder",
                "wave_amplitude_m": REGULAR_AMPLITUDE_M,
                "worst_fit_residual_relative": residual,
                "normalization": record["files"]["regular_wigley_model.csv"]["normalization"],
                **entry,
            }
        record["files"][name] = entry
    record["feeder_generator"] = {
        "script": "generate_feeder.py (study/ships.py steady_response, FP64 numpy on the host)",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "steady_response_minus_stored_wigley_max_relative": wigley,
        "note": "The Wigley files and the components are the outputs of the implementation "
        "outside this repository (the versions at the top of this file are its versions); the "
        "feeder files are this script's.",
    }
    record["files"] = dict(sorted(record["files"].items()))
    new_record = json.dumps(record, indent=2) + "\n"
    if args.check:
        stale = [
            name
            for name, text in files.items()
            if not (HERE / name).exists() or (HERE / name).read_text() != text
        ]
        if path.read_text() != new_record:
            stale.append("provenance.json")
        print("stale: " + ", ".join(stale) if stale else "every feeder file is current")
        return 1 if stale else 0
    for name, text in files.items():
        (HERE / name).write_text(text)
    path.write_text(new_record)
    print(f"wrote {len(files)} files and provenance.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
