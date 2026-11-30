# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn one terrain review case into a curf-run pipeline config.

A case file (config/<case>.yaml) names the preset, band, polarization, incidence, resolution,
and component switches; its `overrides` mapping is merged over config/common.yaml.
Together they fix a stepped-frequency (FD) spotlight collection:

- the platform flies straight and level along +x at altitude H, on the track y = y_c - H tan
  theta, and looks along +y; the scene reference point (SRP) is the region center on z = 0;
- the bandwidth B = c / (2 rho) and the aperture angle lambda / (2 rho) give square nominal
  cells; the Hamming windows widen them to 1.30 rho (-3 dB);
- the pulse spacing lambda R / (2 X_u) keeps X_u = 1.1 S unambiguous in azimuth (S the region
  side); the pulse count is rounded up to a multiple of 16;
- the frequency step keeps the delay support unambiguous: the region's 33 x 33 grid at every
  height from its lowest elevation to its highest + 40 m, over every pulse, against the SRP,
  widened by 20 m on each side, with a guard of 1.25.

The spotlight skeleton (timeline, SRP Doppler, delay support, back-projection image, blocks) and
the terrain models come from the scenario expander (`curf-run --expand`) with the scenario's
`terrain: {surface, clutter}` keys. The expanded pipeline then moves the terrain
clutter into a scatter stage `terrain_scatter` that feeds synthesis, and sets polarized
isotropic antennas and the work limits. The scenario's one point target only shapes the
expansion: it is dropped, and the block writer records no carriers (see scatter_for_synthesis). The
calibration pipeline is the same collection with five unit-RCS points instead of the terrain.

Usage (inside the container, from the repository root):

    python scripts/sar_case.py CASE.yaml OUT_DIR --runner SDK/bin/curf-run
        [--calibration] [--region-m S --region-center-m X Y]

writes OUT_DIR/{case.json, scenario.yaml, pipeline.yaml}. `python scripts/sar_case.py --key
CASE.yaml [--region-m S]` prints the case's calibration name.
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
REPO = EXAMPLE.parents[4]
COMMON = EXAMPLE / "config" / "common.yaml"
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


def settings_of(case_path, region_m=None, region_center_m=None):
    """The case file and common.yaml with the case's overrides (and an optional region)."""
    case = load_yaml(case_path)
    common = merged(load_yaml(COMMON), case.get("overrides"))
    if region_m is not None:
        common["clutter"]["region_m"] = float(region_m)
    if region_center_m is not None:
        common["clutter"]["region_center_m"] = [float(v) for v in region_center_m]
    return case, common


def calibration_key(case, common):
    """cal-<band>-<resolution>-<incidence>, with -<S>m when the region is not 1 km (the pulse
    count, and so the aperture, depends on the region side)."""
    key = f"cal-{case['band']}-{case['resolution']}-{int(round(float(case['incidence_deg'])))}"
    region_m = float(common["clutter"]["region_m"])
    center = [float(v) for v in common["clutter"]["region_center_m"]]
    if region_m != 1000.0:
        key += f"-{region_m:g}m"
    if center != [0.0, 0.0]:
        key += f"-at{center[0]:g}_{center[1]:g}"
    return key


MAX_TILE_CARRIERS = 4194304  # curf.terrain.clutter max_tile_carriers default


def clutter_capacity(common, region_m, spacing_m):
    """The terrain clutter's bind-time capacity per TX row (clutter_mechanism.cpp
    bind): every patch as a ground carrier and as canopy_layers canopy carriers, plus the trunk
    capacity ceil(area / 4 m^2); tiles of max_tile_carriers. It is taken with every component
    on, a bound for the controls too, so a control pair's pipelines differ only in `components`
    (check D3)."""
    patches = int(round(region_m / spacing_m)) ** 2
    layers = int(common["clutter"]["canopy_layers"])
    upper = patches + patches * layers + int(math.ceil(region_m * region_m / 4.0))
    tile = min(MAX_TILE_CARRIERS, upper)
    tiles = -(-upper // tile)
    return {"upper": upper, "tile": tile, "tiles": tiles, "carriers_per_row": tile * tiles}


def derive(case, common):
    """The collection geometry of a case: every number the configs and the review use."""
    g = common["geometry"]
    carrier_hz = float(common["bands"][case["band"]]["carrier_hz"])
    wavelength_m = C0 / carrier_hz
    resolution = common["resolutions"][case["resolution"]]
    bandwidth_hz = float(resolution["bandwidth_hz"])
    rho_m = C0 / (2.0 * bandwidth_hz)
    theta = math.radians(float(case["incidence_deg"]))
    altitude_m = float(g["altitude_m"])
    speed_mps = float(g["speed_mps"])
    region_m = float(common["clutter"]["region_m"])
    center = np.array([float(v) for v in common["clutter"]["region_center_m"]])
    preset = common["terrain"]["presets"][case["preset"]]
    elevation_range_m = float(preset["elevation_range_m"])

    ground_range_m = altitude_m * math.tan(theta)
    slant_range_m = altitude_m / math.cos(theta)
    srp = np.array([center[0], center[1], 0.0])
    track_y_m = center[1] - ground_range_m

    aperture_angle_rad = wavelength_m / (2.0 * rho_m)
    aperture_m = slant_range_m * aperture_angle_rad
    azimuth_extent_m = float(g["azimuth_extent_factor"]) * region_m
    pulse_spacing_m = wavelength_m * slant_range_m / (2.0 * azimuth_extent_m)
    multiple = int(g["pulse_multiple"])
    pulses = int(math.ceil(math.ceil(aperture_m / pulse_spacing_m) / multiple)) * multiple
    prf_hz = speed_mps / pulse_spacing_m
    duration_s = pulses / prf_hz

    # Pulse k at k / PRF; the aperture is centered on x = x_c.
    times = np.arange(pulses) / prf_hz
    start_x = center[0] - 0.5 * (pulses - 1) / prf_hz * speed_mps
    platform = np.stack([start_x + speed_mps * times, np.full(pulses, track_y_m), np.full(pulses, altitude_m)], 1)

    # Delay support: the region's 33 x 33 grid from its lowest elevation to its highest + 40 m
    # (the range is monotone in z below the platform, so the two heights bound it), over every
    # pulse, against the SRP, widened by the margin on each side.
    half = 0.5 * region_m
    grid = np.linspace(-half, half, 33)
    xs, ys = np.meshgrid(grid + center[0], grid + center[1])
    z_low = -0.5 * elevation_range_m
    z_high = 0.5 * elevation_range_m + float(g["height_margin_m"])
    to_srp = np.linalg.norm(platform - srp, axis=1)
    low, high = math.inf, -math.inf
    for z in (z_low, z_high):
        points = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], 1)
        difference = np.linalg.norm(platform[:, None, :] - points[None, :, :], axis=2) - to_srp[:, None]
        low, high = min(low, float(difference.min())), max(high, float(difference.max()))
    margin_m = float(g["delay_margin_m"])
    support_m = (low - margin_m, high + margin_m)
    delay_support_s = [2.0 * support_m[0] / C0, 2.0 * support_m[1] / C0]
    span_s = delay_support_s[1] - delay_support_s[0]
    max_step_hz = 1.0 / (float(g["delay_guard"]) * span_s)
    samples = int(math.ceil(bandwidth_hz / max_step_hz)) + 1
    samples += 1 - samples % 2  # odd: a sample at the carrier
    step_hz = bandwidth_hz / (samples - 1)

    image_m = region_m - 2.0 * float(common["image"]["margin_m"])
    pixel_m = float(resolution["pixel_m"])
    pixels = int(round(image_m / pixel_m))

    # Block rows: the largest of {16, 8, 4, 2, 1} with carriers x rows x 64 B within
    # execution.block_budget_bytes.
    # The scatter stage sizes its carrier buffers by the mechanism's bind-time capacity,
    # not by the carriers the terrain will hold, so the rule applies to that capacity.
    execution = common["execution"]
    spacing_m = float(resolution["patch_spacing_m"])
    per_km2 = float(common["clutter"]["carriers_per_km2"][case["preset"]])
    carriers_estimate = per_km2 * (region_m / 1000.0) ** 2 * (0.5 / spacing_m) ** 2
    capacity = clutter_capacity(common, region_m, spacing_m)
    row_bytes = capacity["carriers_per_row"] * float(execution["block_bytes_per_carrier"])
    rows = [int(r) for r in execution["block_rows"]]
    block_rows = next((r for r in rows if r * row_bytes <= float(execution["block_budget_bytes"])), rows[-1])
    if pulses % block_rows:
        raise ValueError(f"{pulses} pulses are not a multiple of {block_rows} block rows")

    incidences = np.degrees(np.arctan2(ground_range_m + np.array([-half, half]), altitude_m))
    return {
        "band": case["band"],
        "carrier_hz": carrier_hz,
        "wavelength_m": wavelength_m,
        "incidence_deg": float(case["incidence_deg"]),
        "incidence_span_deg": [float(incidences[0]), float(incidences[1])],
        "resolution": case["resolution"],
        "rho_m": rho_m,
        "rho_ground_m": rho_m / math.sin(theta),
        "bandwidth_hz": bandwidth_hz,
        "waveform_bandwidth_hz": 1.1 * bandwidth_hz,
        "broadening": float(g["hamming_broadening"]),
        "altitude_m": altitude_m,
        "speed_mps": speed_mps,
        "ground_range_m": ground_range_m,
        "slant_range_m": slant_range_m,
        "r_over_v_s": slant_range_m / speed_mps,
        "track_y_m": track_y_m,
        "srp_m": srp.tolist(),
        "aperture_angle_rad": aperture_angle_rad,
        "aperture_m": aperture_m,
        "azimuth_extent_m": azimuth_extent_m,
        "pulse_spacing_m": pulse_spacing_m,
        "pulses": pulses,
        "prf_hz": prf_hz,
        "duration_s": duration_s,
        "platform_start_m": platform[0].tolist(),
        "platform_end_m": platform[-1].tolist(),
        "elevation_range_assumed_m": [z_low, 0.5 * elevation_range_m],
        "delay_support_s": delay_support_s,
        "samples": samples,
        "frequency_step_hz": step_hz,
        "region_m": region_m,
        "region_center_m": center.tolist(),
        "region_origin_m": (center - half).tolist(),
        "expected_patch_spacing_m": spacing_m,
        "carriers_per_row_estimate": carriers_estimate,
        "clutter_capacity": capacity,
        "image_m": image_m,
        "pixel_m": pixel_m,
        "pixels": pixels,
        "pulses_per_block": block_rows,
    }


def scenario(geometry, common, targets, output_dir, terrain=None):
    """The point-target FD spotlight scenario whose expansion is the pipeline skeleton."""
    execution = common["execution"]
    document = {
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
            "first_window": 1000000,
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
                "bandwidth": geometry["waveform_bandwidth_hz"],
                "phase_policy": "reset",
            },
            # Diagonal terrain carriers need polarized antennas; polarize() sets the case's.
            "antenna": {"type": "polarized", "family": "isotropic", "power_gain": 1.0, "polarization": {"kind": "V"}},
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
                "normalization_id": common["image"]["normalization_id"],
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
    if terrain is not None:
        document["terrain"] = terrain
    return document


def terrain_settings(case, common, geometry, layers_dir):
    """The scenario's `terrain: {surface, clutter}`. The patch spacing, the visibility
    interval and the trunk capacity are left out: automatic."""
    t = common["terrain"]
    preset = t["presets"][case["preset"]]
    surface = {
        "seed": int(preset["seed"]),
        "origin_m": [float(v) for v in t["origin_m"]],
        "extent_m": [float(v) for v in t["extent_m"]],
        "spacing_m": float(t["spacing_m"]),
        "preset": case["preset"],
        "layers_export": str(layers_dir),
    }
    if t.get("templates"):
        # crown_scale and foliage_variation, passed through as authored.
        surface["templates"] = copy.deepcopy(t["templates"])
    c = common["clutter"]
    clutter = {
        "seed": int(c["seed"]),
        "region": {"origin_m": geometry["region_origin_m"], "extent_m": [geometry["region_m"]] * 2},
        "canopy_layers": int(c["canopy_layers"]),
        "wind_mps": float(c["wind_mps"]),
        "max_block_rows": geometry["pulses_per_block"],
    }
    if case.get("components"):
        clutter["components"] = {k: bool(v) for k, v in case["components"].items()}
    return {"surface": surface, "clutter": clutter}


def expand(runner, scenario_path, pipeline_path):
    subprocess.run(
        [str(runner), str(scenario_path), "--expand", str(pipeline_path)],
        check=True,
    )
    return load_yaml(pipeline_path)


def scatter_for_synthesis(pipeline, mechanisms):
    """Bind `mechanisms` in the scatter stage, renamed `terrain_scatter`, that feeds synthesis.

    The expanded scenario's one point target only shapes the expansion: its models (points,
    scene, rcs) are dropped and its scatter stage becomes `terrain_scatter`. The block writer
    gets no carrier input, so the run directory holds no carrier records: the terrain's millions
    of carriers per pulse go from `terrain_scatter` to synthesis and are never copied to the
    host. The writer's scene_contents names them.
    """
    stages = pipeline["stages"]
    terrain_scatter = stages.pop("scatter")
    terrain_scatter["models"]["mechanism"] = list(mechanisms)
    stages["terrain_scatter"] = terrain_scatter
    for name in ("points", "scene", "rcs"):
        pipeline["models"].pop(name, None)
    if ["scatter.carrier", "synthesize.carrier"] not in pipeline["flows"]:
        raise RuntimeError("the expanded pipeline has no scatter.carrier -> synthesize.carrier flow")
    flows = []
    for producer, consumer in pipeline["flows"]:
        if producer == "scatter.carrier" and not consumer.startswith("synthesize."):
            continue  # the block writer's carrier input
        flows.append([p.replace("scatter.", "terrain_scatter.", 1) if p.startswith("scatter.") else p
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


def work_limits(geometry, common):
    """Per-block work limits: the terrain clutter's capacity per row and 2e5 more per TX row;
    synthesis paths are carriers x frequency samples."""
    rows = geometry["pulses_per_block"]
    capacity = geometry["clutter_capacity"]["carriers_per_row"]
    carriers = rows * (capacity + 200000)
    return {
        "max_carriers": carriers,
        "max_paths": carriers * (geometry["samples"] + 1),
        "max_bytes": int(common["execution"]["device_budget_bytes"]),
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
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--calibration", action="store_true", help="the point-target calibration run")
    parser.add_argument("--key", action="store_true", help="print the case's calibration name and exit")
    parser.add_argument("--region-m", type=float, help="region side (default: clutter.region_m)")
    parser.add_argument("--region-center-m", type=float, nargs=2, help="region center")
    args = parser.parse_args()

    case, common = settings_of(args.case, args.region_m, args.region_center_m)
    if args.key:
        print(calibration_key(case, common))
        return
    if args.out is None or args.runner is None:
        parser.error("OUT_DIR and --runner are required")
    geometry = derive(case, common)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve()
    image_dir = out / "image"
    image_dir.mkdir(exist_ok=True)  # the block writer creates its raw/ directory inside

    if args.calibration:
        targets = calibration_targets(geometry, common)
        terrain = None
    else:
        targets = [{"id": 1, "position_m": geometry["srp_m"], "coefficient": [1, 0]}]
        terrain = terrain_settings(case, common, geometry, out / "layers")
    document = scenario(geometry, common, targets, image_dir, terrain)
    scenario_path = out / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(document, sort_keys=False))
    pipeline_path = out / "pipeline.yaml"
    pipeline = expand(args.runner, scenario_path, pipeline_path)
    # The matched FD reference tabulates every pulse and frequency at setup.
    pipeline["models"]["reference"]["params"]["setup_work_limits"] = {
        "max_carriers": 0,
        "max_paths": 1 << 34,
        "max_bytes": 1 << 34,
    }
    if args.calibration:
        polarize(pipeline, "vv")
        # The same limits as the terrain cases it calibrates: the image stage's
        # per-block work at 0.3 m exceeds a points-only budget.
        pipeline["execution"]["work_limits"] = work_limits(geometry, common)
    else:
        scatter_for_synthesis(pipeline, ["terrain_clutter"])
        polarize(pipeline, case["polarization"])
        pipeline["execution"]["work_limits"] = work_limits(geometry, common)
    pipeline_path.write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))

    record = {
        "case": out.name,
        "case_file": str(args.case),
        "settings": {k: v for k, v in case.items() if k != "overrides"},
        "overrides": case.get("overrides") or {},
        "calibration": args.calibration,
        "calibration_key": calibration_key(case, common),
        "calibration_targets": targets if args.calibration else [],
        "geometry": geometry,
        "terrain": terrain,
        "common": common,
    }
    (out / "case.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
