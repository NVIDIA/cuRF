# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each consumer (sea clutter, scene_sbr) over curf.wake.vessels with Kelvin on.

A Kelvin wake refuses reserve_samples with an unbounded region, so each consumer must declare
the region it samples in EnvSampleCapacity. These runs are the "wake-control" pipelines of
test_wake_one_sea.py (the scene_sbr pair of test_sea.py and the sea-clutter pair of
test_clutter.py, the hull on sea A, the consumer on wake(A)) with the wake's Kelvin
component and diagnostics switched on, a short Kelvin history (kelvin_history_s 30 s) and a
coarse Kelvin band (kelvin_k_max_rad_m pi/8), so each run stays well under 2 minutes. The hulls
ride a stationary base track, so the Kelvin field is that of a ship at rest; what is checked is
the consumers' declared region:

- the run succeeds, so every reserve_samples of the wake succeeded;
- the wake's last reserve_samples record has a bounded region (no null);
- that region contains the consumer's declared region: sea clutter's `region` (origin_m,
  extent_m), and every rectangle of scene_sbr's surface_patches diagnostics;
- it is bounded: within REGION_MARGIN_M of that declared region on every side (the consumer adds
  at most its patches' horizontal displacement, meters in these seas).

ctest: wake.kelvin_consumers.sea_clutter and wake.kelvin_consumers.scene_sbr. Outputs under
examples/simulation/scenarios/maritime/wake-sar/data/output/.
"""

import json
import math
import sys
from pathlib import Path

import pytest

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_scene_sbr as sbr_tests  # noqa: E402
import test_wake_one_sea as one_sea  # noqa: E402

WAKE_LINE = "curf.wake.vessels diagnostics "
KELVIN_HISTORY_S = 30.0
KELVIN_K_MAX_RAD_M = math.pi / 8.0
REGION_MARGIN_M = 100.0


def build(consumer: str) -> dict:
    """The wake-control config of test_wake_one_sea.py with Kelvin and the diagnostics on."""
    config = one_sea.build(one_sea.CONSUMERS[consumer], "wake-control")
    params = config["models"][one_sea.WAKE_INNER]["params"]
    params["components"] = {**one_sea.COMPONENTS_OFF, "kelvin": True}
    params["kelvin_history_s"] = KELVIN_HISTORY_S
    params["kelvin_k_max_rad_m"] = KELVIN_K_MAX_RAD_M
    params["diagnostics"] = True
    if consumer == "scene_sbr":
        config["models"][one_sea.CONSUMERS[consumer].model].setdefault("params", {})[
            "diagnostics"
        ] = True
    return config


def wake_records(run, event: str) -> list[dict]:
    """Return the wake log records of the given event from the run's stderr and stdout logs."""
    records = []
    for log in ("stderr.log", "stdout.log"):
        path = run.directory / log
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if WAKE_LINE in line:
                record = json.loads(line.split(WAKE_LINE, 1)[1])
                if record.get("event") == event:
                    records.append(record)
    return records


def declared_region(consumer: str, config: dict, run) -> tuple:
    """(x0, y0, x1, y1) of what the consumer samples."""
    if consumer == "sea_clutter":
        region = config["models"][one_sea.CONSUMERS[consumer].model]["params"]["region"]
        (x0, y0), (dx, dy) = region["origin_m"], region["extent_m"]
        return (x0, y0, x0 + dx, y0 + dy)
    rectangles = []
    for record in sbr_tests.diagnostics_records(run):
        for patch in record.get("surface_patches", []):
            rectangles.append((patch["x_m"][0], patch["y_m"][0], patch["x_m"][1], patch["y_m"][1]))
    assert rectangles, "scene_sbr diagnostics carry no surface_patches"
    return (
        min(r[0] for r in rectangles),
        min(r[1] for r in rectangles),
        max(r[2] for r in rectangles),
        max(r[3] for r in rectangles),
    )


@pytest.mark.parametrize("consumer", ["sea_clutter", "scene_sbr"])
def test_kelvin_wake(run_pipeline, consumer):
    """The Kelvin wake's sampled region contains the consumer's region within a margin."""
    config = build(consumer)
    name = f"wake-kelvin-{consumer}"
    run = run_pipeline(one_sea.write_config(config, name), name)
    records = wake_records(run, "reserve_samples")
    assert records, f"{consumer}: no reserve_samples record of the wake"
    last = records[-1]
    low, high = last.get("region_min_m"), last.get("region_max_m")
    assert low is not None and high is not None, (
        f"{consumer}: the wake's region is unbounded: {last}"
    )
    assert all(math.isfinite(v) for v in (*low, *high)), (
        f"{consumer}: nonfinite region {low} {high}"
    )
    x0, y0, x1, y1 = declared_region(consumer, config, run)
    print(f"{consumer}: wake region {low} - {high}; declared {(x0, y0)} - {(x1, y1)}")
    assert low[0] <= x0 and low[1] <= y0 and high[0] >= x1 and high[1] >= y1, (
        f"{consumer}: the wake's region does not contain the declared region"
    )
    assert (
        low[0] >= x0 - REGION_MARGIN_M
        and low[1] >= y0 - REGION_MARGIN_M
        and high[0] <= x1 + REGION_MARGIN_M
        and high[1] <= y1 + REGION_MARGIN_M
    ), f"{consumer}: the wake's region exceeds the declared region by more than {REGION_MARGIN_M} m"
