# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn one sea-clutter review case into a curf-run pipeline config.

A case file (config/<case>.yaml) names the band, incidence, polarization, sea state, look
direction, sea overrides, component switches and whether a ship is present. Together with
config/common.yaml it fixes a stepped-frequency (FD) spotlight collection:

- the platform flies along +x at y = 0 and looks along +y; the scene reference point (SRP) is
  on the sea surface at the case's incidence;
- the bandwidth and aperture give the common ground resolution with Hamming windows;
- the pulse spacing keeps an azimuth extent of 1.5 patch regions unambiguous, so velocity
  bunching does not fold;
- the frequency step keeps the delay support (region, curvature over the aperture and a
  margin) unambiguous.

The spotlight skeleton (timeline, SRP Doppler, delay support, back-projection image, blocks)
comes from the scenario expander (`curf-run --expand`). The expanded pipeline then gets the
sea (`curf.ocean_surface.sea`), the clutter mechanism (`curf.sea_clutter.ocean`), polarized
isotropic antennas and optionally the complex-scene ship, all in a scatter stage `sea_scatter`
that feeds synthesis; the scenario's one point target, which only shapes the expansion, is
dropped and the block writer records no carriers (see scatter_for_synthesis). The calibration
pipeline is the same collection with five unit-RCS points instead of the sea.

Usage (inside the container, from the repository root):

    python scripts/sar_case.py CASE.yaml OUT_DIR --runner SDK/bin/curf-run

writes OUT_DIR/{case.json, scenario.yaml, pipeline.yaml}; with --calibration the pipeline is the
point-target calibration of the case's geometry.
"""

import argparse
import copy
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import yaml

C0 = 299792458.0
EXAMPLE = Path(__file__).resolve().parents[1]
COMMON = EXAMPLE / "config" / "common.yaml"

# Wind (and wave) direction, counterclockwise from +x, for a +y look. The mechanism's azimuth is
# look - wind: 0 looks downwind, pi upwind (src/simulation/sea_clutter/physics/sigma0_tables.hpp).
LOOK_TO_WIND_DEG = {"upwind": 270.0, "crosswind": 0.0, "downwind": 90.0}
POLARIZATION = {"h": ({"kind": "H"}, [[1.0, 0.0], [0.0, 0.0]]),
                "v": ({"kind": "V"}, [[0.0, 0.0], [1.0, 0.0]])}


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def merged(base, update):
    """A deep merge of update into a copy of base (mappings merge, everything else replaces)."""
    result = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def derive(case, common):
    """The collection geometry of a case: every number the configs and the review use."""
    geometry = common["geometry"]
    band = common["bands"][case["band"]]
    carrier_hz = float(band["carrier_hz"])
    wavelength_m = C0 / carrier_hz
    theta = math.radians(float(case["incidence_deg"]))
    altitude_m = float(geometry["altitude_m"])
    speed_mps = float(geometry["speed_mps"])
    resolution_m = float(geometry["ground_resolution_m"])
    broadening = float(geometry["hamming_broadening"])
    region_m = float(case.get("region_m", common["patches"]["region_m"]))

    ground_range_m = altitude_m * math.tan(theta)
    slant_range_m = altitude_m / math.cos(theta)
    srp = np.array([0.0, ground_range_m, 0.0])

    # Hamming -3 dB widths: range k c / (2 B sin theta), azimuth k lambda R / (2 L).
    bandwidth_hz = broadening * C0 / (2.0 * resolution_m * math.sin(theta))
    aperture_m = broadening * wavelength_m * slant_range_m / (2.0 * resolution_m)
    azimuth_extent_m = float(geometry["azimuth_extent_factor"]) * region_m
    pulse_spacing_m = wavelength_m * slant_range_m / (2.0 * azimuth_extent_m)
    block = int(common["execution"]["pulses_per_block"])
    pulses = int(math.ceil(aperture_m / pulse_spacing_m / block)) * block
    prf_hz = speed_mps / pulse_spacing_m
    duration_s = pulses / prf_hz

    # Pulse k at k / PRF; the aperture is centered on x = 0.
    times = np.arange(pulses) / prf_hz
    start_x = -0.5 * (pulses - 1) / prf_hz * speed_mps
    platform = np.stack([start_x + speed_mps * times, np.zeros(pulses), np.full(pulses, altitude_m)], 1)

    # Delay support: the region's corners and edges at z in +-margin, against the SRP, for every
    # pulse (two-way path difference), widened by the margin.
    margin_m = float(geometry["delay_margin_m"])
    half = 0.5 * region_m
    grid = np.linspace(-half, half, 33)
    xs, ys = np.meshgrid(grid, grid)
    points = np.stack([xs.ravel(), ys.ravel() + ground_range_m, np.zeros(xs.size)], 1)
    to_srp = np.linalg.norm(platform - srp, axis=1)
    difference = np.linalg.norm(platform[:, None, :] - points[None, :, :], axis=2) - to_srp[:, None]
    support_m = (float(difference.min()) - margin_m, float(difference.max()) + margin_m)
    delay_support_s = [2.0 * support_m[0] / C0, 2.0 * support_m[1] / C0]
    span_s = delay_support_s[1] - delay_support_s[0]
    max_step_hz = 1.0 / (float(geometry["delay_guard"]) * span_s)
    samples = int(math.ceil(bandwidth_hz / max_step_hz)) + 1
    samples += 1 - samples % 2  # odd: a sample at the carrier
    step_hz = bandwidth_hz / (samples - 1)

    image_m = region_m - 2.0 * float(common["image"]["margin_m"])
    pixel_m = float(common["image"]["pixel_m"])
    pixels = int(round(image_m / pixel_m))

    incidences = np.degrees(np.arctan2(ground_range_m + np.array([-half, half]), altitude_m))
    return {
        "band": case["band"],
        "carrier_hz": carrier_hz,
        "wavelength_m": wavelength_m,
        "incidence_deg": float(case["incidence_deg"]),
        "incidence_span_deg": [float(incidences[0]), float(incidences[1])],
        "altitude_m": altitude_m,
        "speed_mps": speed_mps,
        "ground_range_m": ground_range_m,
        "slant_range_m": slant_range_m,
        "r_over_v_s": slant_range_m / speed_mps,
        "srp_m": srp.tolist(),
        "bandwidth_hz": bandwidth_hz,
        "aperture_m": aperture_m,
        "pulse_spacing_m": pulse_spacing_m,
        "pulses": pulses,
        "prf_hz": prf_hz,
        "duration_s": duration_s,
        "platform_start_m": platform[0].tolist(),
        "delay_support_s": delay_support_s,
        "samples": samples,
        "frequency_step_hz": step_hz,
        "region_m": region_m,
        "patch_spacing_m": float(common["patches"]["spacing_m"]),
        "image_m": image_m,
        "pixel_m": pixel_m,
        "pixels": pixels,
        "pulses_per_block": block,
    }


def scenario(geometry, common, targets, output_dir):
    """The point-target FD spotlight scenario whose expansion is the pipeline skeleton."""
    execution = common["execution"]
    first_window = 1000000
    return {
        "curf": {"scenario": 1},
        "mode": "sar",
        "domain": "fd",
        "epoch_gps_ns": int(execution["epoch_gps_ns"]),
        "scene": {"rcs_seed": 1, "targets": targets},
        "platform": {
            "entity_id": 7,
            "position_m": geometry["platform_start_m"],
            "velocity_m_s": [geometry["speed_mps"], 0.0, 0.0],
        },
        "radar": {
            "collection_id": 282195190,
            "first_window": first_window,
            "transmission_ids": [7000000001 + 11 * k for k in range(geometry["pulses"])],
            "carrier_hz": geometry["carrier_hz"],
            "pulses": geometry["pulses"],
            "prf_hz": geometry["prf_hz"],
            "samples": geometry["samples"],
            "frequency_step_hz": geometry["frequency_step_hz"],
            # A long LFM wider than the sampled band, so its spectrum is flat over the samples.
            "waveform": {
                "family": "lfm",
                "duration": 1.0e-5,
                "bandwidth": 1.1 * geometry["bandwidth_hz"],
                "phase_policy": "reset",
            },
        },
        "processing": {
            "image": {
                "center_m": geometry["srp_m"],
                "nx": geometry["pixels"],
                "ny": geometry["pixels"],
                "dx_m": geometry["pixel_m"],
                "dy_m": geometry["pixel_m"],
                "delay_support_s": geometry["delay_support_s"],
                "frequency_window": {"family": common["geometry"]["window"]},
                "pulse_window": {"family": common["geometry"]["window"]},
                "normalization_id": "phy00_physical_image",
                "method": "backprojection",
                "backprojection": {"range_oversample": int(common["image"]["range_oversample"])},
            }
        },
        "output": {"dir": str(output_dir)},
        "execution": {
            "pulses_per_block": geometry["pulses_per_block"],
            "rng": list(execution["rng"]),
            "provenance_hash": int(execution["provenance_hash"]),
            "device_budget_bytes": int(execution["device_budget_bytes"]),
            "pinned_budget_bytes": int(execution["pinned_budget_bytes"]),
            "host_budget_bytes": int(execution["host_budget_bytes"]),
        },
    }


def expand(runner, scenario_path, pipeline_path):
    subprocess.run(
        [str(runner), str(scenario_path), "--expand", str(pipeline_path)],
        check=True,
    )
    return load_yaml(pipeline_path)


def scatter_for_synthesis(pipeline, mechanisms):
    """Bind `mechanisms` in the scatter stage, renamed `sea_scatter`, that feeds synthesis.

    The expanded point-target scenario's one target only shapes the expansion: its models
    (points, scene, rcs) are dropped and its scatter stage becomes `sea_scatter`, as a scenario
    with a `sea` section expands. The block writer gets no carrier input, so the run directory
    holds no carrier records: the sea's ~10^6 carriers per pulse go from `sea_scatter` to
    synthesis and are never copied to the host. The writer's scene_contents names them.
    """
    stages = pipeline["stages"]
    sea_scatter = stages.pop("scatter")
    sea_scatter["models"]["mechanism"] = list(mechanisms)
    stages["sea_scatter"] = sea_scatter
    for name in ("points", "scene", "rcs"):
        pipeline["models"].pop(name, None)
    flows = []
    for producer, consumer in pipeline["flows"]:
        if producer == "scatter.carrier" and not consumer.startswith("synthesize."):
            continue  # the block writer's carrier input
        flows.append([p.replace("scatter.", "sea_scatter.", 1) if p.startswith("scatter.") else p
                      for p in (producer, consumer)])
    pipeline["flows"] = flows


def polarize(pipeline, polarization):
    """Polarized isotropic TX and RX antennas, e.g. "vv": V transmit, V receive."""
    for key, letter in (("tx_antenna", polarization[0]), ("rx_antenna", polarization[1])):
        pipeline["models"][key] = {
            "type": "curf.simulation.antenna.polarized",
            "params": {"family": "isotropic", "power_gain": 1.0, "polarization": POLARIZATION[letter][0]},
        }
    pipeline["models"]["timeline"]["params"]["nominal_rx_jones"] = POLARIZATION[polarization[1]][1]


def quaternion_z(angle_deg):
    half = math.radians(angle_deg) / 2.0
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def ship_settings(case, common):
    """The case's ship settings: common.yaml's ship, updated by the case's `ship` mapping (if any)."""
    return merged(common["ship"], case["ship"] if isinstance(case.get("ship"), dict) else {})


def sea_pipeline(pipeline, case, geometry, common):
    """Replace the point scene with the sea and its clutter (and the ship, if any).

    `clutter: false` in a case leaves the sea out (a ship-only diagnostic, not a review case)."""
    models = pipeline["models"]
    epoch = models["timeline"]["params"]["epoch_gps_ns"]
    sea = common["sea"]
    region_m = geometry["region_m"]
    srp = geometry["srp_m"]
    sea_extent = region_m + 2.0 * float(sea["region_margin_m"])
    look = case.get("look", "upwind")
    mechanisms = []
    ship_carriers = 0
    if case.get("ship"):
        ship = ship_settings(case, common)
        # The mesh binds one kinematics model, its body motion: here a ship at rest.
        models["ship_motion"] = {
            "type": "curf.simulation.platform.linear",
            "params": {
                "reference_epoch_gps_ns": epoch,
                "position_m": [srp[0], srp[1], 0.0],
                "velocity_m_s": [0.0, 0.0, 0.0],
                "attitude": quaternion_z(float(ship["heading_deg"])),
            },
        }
        models["ship_mesh"] = {
            "type": "curf.complex_scene.mesh",
            "models": {"kinematics": ["ship_motion"]},
            "params": {"epoch_gps_ns": epoch, "mesh": {"obj": ship["obj"], "id": 1}},
        }
        method = ship["method"]
        params = {
            "polarization": case["polarization"],
            "max_tile_m": float(ship["max_tile_m"]),
            "shadowing": bool(ship["shadowing"]),
        }
        bound = {"scene": "ship_mesh"}
        if method == "sbr":
            # SBR discovers its paths at prepare from the platform positions of the timeline.
            bound.update({"timeline": "timeline", "platform": "platform"})
            params.update(copy.deepcopy(ship["sbr"]))
            ship_carriers += int(ship["sbr"]["max_paths_per_row"])
        elif method != "po":
            raise ValueError(f"ship method must be po or sbr, not {method!r}")
        ship_carriers += int(ship["max_tiles"])
        models["ship"] = {"type": f"curf.complex_scene.{method}", "models": bound, "params": params}
        mechanisms.append("ship")

    if case.get("clutter", True):
        models["sea"] = {
            "type": "curf.ocean_surface.sea",
            "params": {
                "epoch_gps_ns": epoch,
                "seed": int(sea["seed"]),
                "sea_state": int(case["sea_state"]),
                "direction_deg": LOOK_TO_WIND_DEG[look],
                "current_mps": [0.0, 0.0],
                "choppiness": float(sea["choppiness"]),
                "mean_level_m": 0.0,
                "overrides": dict(case.get("sea_overrides") or {}),
                "region": {"center_m": srp[:2], "extent_m": [sea_extent, sea_extent], "spacing_m": float(sea["spacing_m"])},
                "second_order": dict(sea["second_order"]),
            },
        }
        clutter = {
            "seed": int(common["patches"]["seed"]),
            "region": {"origin_m": [srp[0] - region_m / 2, srp[1] - region_m / 2], "extent_m": [region_m, region_m]},
            "patch_spacing_m": geometry["patch_spacing_m"],
            "frequency_hz": geometry["carrier_hz"],
            # The mechanism sizes its block scratch for this many TX rows.
            "max_block_rows": geometry["pulses_per_block"],
        }
        if case.get("components"):
            clutter["components"] = dict(case["components"])
        models["ocean"] = {"type": "curf.sea_clutter.ocean", "models": {"sea": "sea"}, "params": clutter}
        mechanisms.append("ocean")
    if not mechanisms:
        raise ValueError("a case needs the clutter or a ship")
    scatter_for_synthesis(pipeline, mechanisms)

    pipeline["execution"]["work_limits"] = work_limits(geometry, region_m if case.get("clutter", True) else 0.0, ship_carriers)
    polarize(pipeline, case["polarization"])


def work_limits(geometry, region_m, ship_carriers=0):
    """Per-block work limits: about 3.3 carriers per patch (two Bragg, specular, breaker pool),
    the ship's tiles and SBR path slots, and 2e5 more per TX row (the calibration needs that
    headroom); synthesis paths are carriers x frequency samples."""
    patches = int(round(region_m / geometry["patch_spacing_m"])) ** 2
    carriers = geometry["pulses_per_block"] * (4 * patches + ship_carriers + 200000)
    return {
        "max_carriers": carriers,
        "max_paths": carriers * (geometry["samples"] + 1),
        "max_bytes": 32 * 1024**3,
    }


def calibration_targets(geometry, common):
    offset = float(common["calibration"]["offset_fraction"]) * geometry["region_m"]
    rcs = float(common["calibration"]["rcs_m2"])
    srp = np.array(geometry["srp_m"])
    offsets = [(0, 0), (offset, 0), (-offset, 0), (0, offset), (0, -offset)]
    return [
        {"id": index + 1, "position_m": (srp + [dx, dy, 0.0]).tolist(), "rcs_sqm": rcs, "coefficient": [1, 0]}
        for index, (dx, dy) in enumerate(offsets)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--calibration", action="store_true", help="the point-target calibration run")
    args = parser.parse_args()

    common = load_yaml(COMMON)
    case = load_yaml(args.case)
    geometry = derive(case, common)
    args.out.mkdir(parents=True, exist_ok=True)
    image_dir = (args.out / "image").resolve()
    image_dir.mkdir(exist_ok=True)  # the block writer creates its raw/ directory inside

    if args.calibration:
        targets = calibration_targets(geometry, common)
    else:
        targets = [{"id": 1, "position_m": geometry["srp_m"], "coefficient": [1, 0]}]
    document = scenario(geometry, common, targets, image_dir)
    scenario_path = args.out / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(document, sort_keys=False))
    pipeline_path = args.out / "pipeline.yaml"
    pipeline = expand(args.runner, scenario_path, pipeline_path)
    # The matched FD reference tabulates every pulse and frequency at setup.
    pipeline["models"]["reference"]["params"]["setup_work_limits"] = {
        "max_carriers": 0,
        "max_paths": 1 << 34,
        "max_bytes": 1 << 34,
    }
    if args.calibration:
        polarize(pipeline, "vv")
        pipeline["execution"]["work_limits"] = work_limits(geometry, 0.0)
    else:
        sea_pipeline(pipeline, case, geometry, common)
    pipeline_path.write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))

    record = {
        "case": args.case.stem,
        "case_file": str(args.case),
        "settings": case,
        "calibration": args.calibration,
        "calibration_targets": targets if args.calibration else [],
        "geometry": geometry,
        "wind_direction_deg": None if args.calibration else LOOK_TO_WIND_DEG[case.get("look", "upwind")],
        "ship": ship_settings(case, common) if case.get("ship") and not args.calibration else None,
    }
    (args.out / "case.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
