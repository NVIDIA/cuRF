# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Choose the wide collections from the pose runs.

    python size_collections.py RUN_DIR

For every pose group (p-<group> in RUN_DIR), the G10 azimuth box of its moving runs (the
"both" variant: poses over the standard aperture at 100 Hz, the sea widening included) plus 30 m
gives the envelope half-width about the SRP. A group whose envelope exceeds 0.4 X_u (307 m) gets
a wide collection for its moving runs (motion, both, the moving-hull clutter): X_u = 2.5 x the
envelope half-width rounded up to 256 m, the image widened in azimuth to the envelope +- 30 m.
Writes RUN_DIR/collections.json and prints the helper runs (wide calibrations and the wide
no-hull clutter) for run_review.sh to run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poses  # noqa: E402
import ss5  # noqa: E402


def main() -> int:
    run_dir = Path(sys.argv[1])
    common = ss5.load_common()
    reference = ss5.load_reference()
    wide = common["collection"]["wide"]
    runs = ss5.runs_by_name()
    hulls = poses.hull_point_sets(common, list(common["ships"]["meshes"]))
    out = {"groups": {}, "runs": {}, "evaluated": {}}
    helpers = []
    for name, run in runs.items():
        if run.kind != "pose" or not (run_dir / name / "poses.npz").exists():
            continue
        geometry = ss5.collection(common, run.grazing)
        ships = poses.pose_run_ships(run_dir / name, reference)
        times = poses.aperture_times(geometry)
        dense = {s: poses.interpolate(p, times) for s, p in ships.items()}
        sea = poses.sea_sigmas(run.sea, run.grazing)
        box = poses.g10_box(dense, hulls, geometry, np.array(geometry["srp_m"]), sea,
                            int(common["scene_sbr"]["max_bounces"]), ss5.ship_layout(common, reference, run)[
                                ss5.ships_of(run)[0]]["speed_mps"])
        half = max(abs(box["x_m"][0]), abs(box["x_m"][1])) + float(wide["envelope_margin_m"])
        limit = float(wide["trigger_fraction"]) * geometry["unambiguous_azimuth_m"]
        entry = {"grazing": run.grazing, "envelope_half_m": half, "limit_m": limit, "box": box,
                 "wide": bool(half > limit)}
        out["evaluated"][run.group] = entry
        if entry["wide"]:
            w = ss5.wide_collection(common, run.grazing, half, f"wide-{run.group}")
            entry.update({"unambiguous_azimuth_m": w["unambiguous_azimuth_m"], "pulses": w["pulses"],
                          "image_x_m": w["image_x_m"], "epoch_shift_ns": w["epoch_shift_ns"]})
            out["groups"][run.group] = entry
            for member in ss5.wide_runs(run.group):
                out["runs"][member] = run.group
            helpers += [f"cal5-{run.group}", f"cal1-{run.group}"]
            if f"c-{run.group}-nohull" in runs:
                helpers.append(f"c-{run.group}-nohull-wide")
        print(f"# {run.group}: envelope half-width {half:.1f} m (limit {limit:.1f} m): "
              f"{'wide' if entry['wide'] else 'standard'}", file=sys.stderr)
    (run_dir / "collections.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(helpers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
