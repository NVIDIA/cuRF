# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write a ship-motion review scene: the tug, a static copy and a moving copy.

Usage:
    ship_motion_review.py write <run-dir> <config-out> [<obj> [<material-map> <materials>]]
    ship_motion_review.py render <run-dir> <config>

<obj> defaults to the tug of the repository
(examples/simulation/assets/boat/boat.obj). Without a material map and catalog the
mesh is a perfect conductor, as the tug's one material is. The image grid and the motion are
the tug's (HULL below), so another OBJ must have about its size.

Geometry (the fleet study's): X band (10 GHz), 500 MHz 1 us LFM, 35 deg grazing, 10 km slant
range to the scene reference point (SRP) at ground range 8192 m. The platform flies +x at
200 m/s, PRF 4400 Hz, 11,008 pulses (500 m, 2.5 s, about 0.3 m cross-range resolution),
realistic power, antenna gain and thermal noise.

Both copies head 30 deg counterclockwise from +x. The static copy sits 200 m nearer the radar
than the SRP, the moving copy's mid-aperture position 200 m farther. The moving copy runs a
constant-velocity track along its heading (body +x) under an oscillation of roll, pitch and
heave. Its radial velocity v_r displaces its image in azimuth by -R v_r / V, and the image grid
covers that.

`render` writes <run-dir>/review.png (60 dB below the 99.99th percentile, +y up) and prints
the pixel positions of the static ship, the moving ship's true mid-aperture position and its
predicted displaced position (the hull's azimuth displacement only; the 1-2 m range shift of a
moving target is not marked).
"""

import glob
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import yaml

C = 299792458.0
FC = 10.0e9
GRAZING = math.radians(35.0)
SLANT_M = 10000.0
SRP = [0.0, SLANT_M * math.cos(GRAZING), 0.0]
HEIGHT_M = SLANT_M * math.sin(GRAZING)
SPEED = 200.0
PRF = 4400.0
PULSES = 11008
WINDOWS_PER_BLOCK = 8
SAMPLES = 16384
STEP_S = 1.25e-9
PIXEL_LIMIT_BYTES = 64 * 1024 * 1024  # the block writer's file limit
EPOCH_NS = 1300000000000000000
MID_S = (PULSES - 1) / PRF / 2
RANGE_OFFSET_M = 200.0  # static copy at SRP - 200 m in y, moving copy at SRP + 200 m
NOISE_FACTOR = 10**0.5

# The tug: 30 m long, 21 m from the waterline to its top, 3 m draft
# (examples/simulation/assets/boat).
TUG_OBJ = Path(__file__).resolve().parents[6] / "examples/simulation/assets/boat/boat.obj"

# length and top height above the waterline (m), heading (rad), speed (m/s), roll / pitch
# (amplitude rad, period s), heave (m, s), SBR slots, discovery launch nodes.
# - Speed: 5 m/s (10 kn), a tug running free; Froude number 0.32 on the 24.4 m waterline.
# - Roll: a tug is stiff, and this hull is broad for its length. With its 12.1 m waterline
#   beam, an assumed roll gyradius of 0.4 beam and an assumed metacentric height of 4 m,
#   T = 2 pi k / sqrt(g GM) is about 5 s.
# - Pitch and heave: both resonate near the period of a wave as long as the waterline,
#   sqrt(2 pi L / g) = 3.9 s; a short full hull pitches a little faster than it heaves.
# - Amplitudes are those of moderate seas for a hull this small: a few degrees of roll and
#   pitch, and a heave well inside the 3 m draft.
# - Launch nodes: 2^20 over the 30 m hull is a spacing under 4 cm. The slots hold the
#   candidate union: 78,771 candidates for the static copy and 177,856 for the moving copy,
#   whose anchors see more paths as it rolls. Prepare refuses a union that exceeds the slots.
HULL = {
    "length": 30.0,
    "top": 21.0,
    "heading": math.radians(30.0),
    "speed": 5.0,
    "roll": (math.radians(6.0), 5.0),
    "pitch": (math.radians(3.0), 3.0),
    "heave": (0.4, 3.5),
    "slots": 1 << 19,
    "launch": 1 << 20,
}


class NoAlias(yaml.SafeDumper):
    """Write repeated values in full, without YAML anchors."""

    def ignore_aliases(self, data):
        """Never alias."""
        return True


def radar_mid_m() -> np.ndarray:
    """The platform position at mid-aperture."""
    return np.array([0.0, 0.0, HEIGHT_M])


def positions() -> dict:
    """Static copy, moving copy (true, mid-aperture) and its predicted displaced image."""
    spec = HULL
    static = np.array([SRP[0], SRP[1] - RANGE_OFFSET_M, 0.0])
    moving = np.array([SRP[0], SRP[1] + RANGE_OFFSET_M, 0.0])
    heading = spec["heading"]
    velocity = spec["speed"] * np.array([math.cos(heading), math.sin(heading), 0.0])
    line = moving - radar_mid_m()
    r = float(np.linalg.norm(line))
    v_r = float(line @ velocity) / r
    displaced = moving - np.array([r * v_r / SPEED, 0.0, 0.0])
    return {
        "static": static,
        "moving": moving,
        "displaced": displaced,
        "v_r": v_r,
        "r": r,
        "velocity": velocity,
    }


def oscillation_speed_bound() -> float:
    """A bound on the oscillation's radial velocity at any point of the ship (m/s).

    Roll moves the top (height `top`) sideways, pitch the bow and stern vertically and heave
    the whole hull vertically; each is projected on the line of sight at its largest.
    """
    spec, where = HULL, positions()
    line = where["moving"] - radar_mid_m()
    n = line / np.linalg.norm(line)
    port = np.array([-math.sin(spec["heading"]), math.cos(spec["heading"]), 0.0])
    rate = {k: spec[k][0] * 2 * math.pi / spec[k][1] for k in ("roll", "pitch", "heave")}
    return (
        rate["roll"] * spec["top"] * abs(n @ port)
        + rate["pitch"] * spec["length"] / 2 * abs(n[2])
        + rate["heave"] * abs(n[2])
    )


def grid() -> tuple[list[float], int, int, float]:
    """Image origin, size and pixel covering both copies, 60 m margin.

    The x margin adds the azimuth spread R v / V of the oscillation's radial velocity bound;
    the near-range side adds the layover of the ship's top, top / tan(grazing). The pixel is
    the finest of 0.3, 0.35 and 0.4 m whose image fits one writer file.
    """
    spec, where = HULL, positions()
    half_x = spec["length"] / 2 * abs(math.cos(spec["heading"])) + 30.0 + 60.0
    half_y = spec["length"] / 2 * abs(math.sin(spec["heading"])) + 30.0 + 60.0
    spread = where["r"] * oscillation_speed_bound() / SPEED
    xs = [where[k][0] for k in ("static", "moving", "displaced")]
    ys = [where[k][1] for k in ("static", "moving")]
    x0, x1 = min(xs) - half_x - spread, max(xs) + half_x + spread
    y0, y1 = min(ys) - half_y - spec["top"] / math.tan(GRAZING), max(ys) + half_y
    for pixel in (0.3, 0.35, 0.4):
        nx, ny = int(math.ceil((x1 - x0) / pixel)), int(math.ceil((y1 - y0) / pixel))
        if nx * ny * 8 <= PIXEL_LIMIT_BYTES:
            return [float(x0), float(y0), 0.0], nx, ny, pixel
    raise ValueError("the image does not fit one writer file")


def sinusoid(amplitude_key: str, value: tuple[float, float], phase: float) -> list[dict]:
    """One oscillation term from (amplitude, period)."""
    return [{amplitude_key: value[0], "period_s": value[1], "phase_rad": phase}]


def write(
    run_dir: str,
    out: str,
    obj: str = str(TUG_OBJ),
    material_map: str | None = None,
    materials: str | None = None,
):
    """Write the scene config to `out`; its image goes beneath `run_dir`, which is created.

    `material_map` and `materials` are given together or not at all; without them every face
    is a perfect conductor.
    """
    if (material_map is None) != (materials is None):
        raise SystemExit("give the material map and the material catalog together")
    # The writer refuses a relative output directory, so the config carries the absolute one.
    run_dir = os.path.abspath(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    spec, where = HULL, positions()
    ids = [7000000001 + 11 * k for k in range(PULSES)]
    timing = {"mode": "fixed_prf", "pulse_count": PULSES, "start_time_s": 0.0, "prf_hz": PRF}
    aperture_m = (PULSES - 1) * SPEED / PRF
    origin, nx, ny, pixel = grid()
    corners = [(origin[0], origin[1]), (origin[0] + nx * pixel, origin[1] + ny * pixel)]
    near = min(math.hypot(y, HEIGHT_M) for _, y in corners)
    far = max(math.sqrt((abs(x) + aperture_m / 2) ** 2 + y * y + HEIGHT_M**2) for x, y in corners)
    axis0 = 2 * near / C - 1.1e-6
    assert axis0 + SAMPLES * STEP_S > 2 * far / C + 1.1e-6
    count = round(1961 / (4096 * 1e-9) * SAMPLES * STEP_S) | 1
    heading = spec["heading"]
    yaw = [math.cos(heading / 2), 0.0, 0.0, math.sin(heading / 2)]
    mid_ns = EPOCH_NS + round(MID_S * 1e9)
    link = {
        "tx_antenna": "tx_pattern",
        "rx_antenna": "rx_pattern",
        "propagation": "propagation",
        "timeline": "timing",
    }
    models = {
        "timing": {
            "type": "curf.simulation.timeline",
            "params": {
                "domain": "fast_time",
                "collection_id": 282195190,
                "first_window": 1000000,
                "epoch_gps_ns": EPOCH_NS,
                "transmission_ids": ids,
                "carrier_hz": int(FC),
                "peak_power_w": 2000.0,
                "tx_loss": 10**0.2,
                "sample_count": SAMPLES,
                "axis0": axis0,
                "axis_step": STEP_S,
                "receiver_id": 7,
                "transmitter_id": 7,
                "tx_phase_ref_id": 1,
                "rx_phase_ref_id": 1,
                "timing": timing,
            },
        },
        "platform": {
            "type": "curf.simulation.platform.linear",
            "params": {
                "entity_id": 7,
                "reference_epoch_gps_ns": EPOCH_NS,
                "position_m": [-aperture_m / 2, 0.0, HEIGHT_M],
                "velocity_m_s": [SPEED, 0.0, 0.0],
                "attitude": [1, 0, 0, 0],
            },
        },
        "waveform": {
            "type": "curf.simulation.waveform.pulsed",
            "params": {
                "family": "lfm",
                "duration": 1.0e-6,
                "bandwidth": 5.0e8,
                "phase_policy": "reset",
            },
        },
        "tx_pattern": {
            "type": "curf.simulation.antenna.isotropic",
            "params": {"power_gain": 10**2.4},
        },
        "rx_pattern": {
            "type": "curf.simulation.antenna.isotropic",
            "params": {"power_gain": 10**2.4},
        },
        "propagation": {"type": "curf.simulation.propagation.vacuum", "params": {}},
        "noise": {
            "type": "curf.simulation.receiver.thermal_noise",
            "params": {
                "noise": {
                    "mode": "hardware",
                    "temperature_k": 290.0,
                    "noise_factor": NOISE_FACTOR,
                    "noise_bandwidth_hz": 1.0 / STEP_S,
                }
            },
        },
        "reference": {
            "type": "curf.simulation.sar.matched_td",
            "params": {
                "setup_work_limits": {
                    "max_carriers": 0,
                    "max_paths": 1125899906842624,
                    "max_bytes": 1073741824,
                },
                "fft_length": SAMPLES,
                "first_bin": -(count // 2),
                "frequency_count": count,
                "processing_srp_scene_m": [SRP],
            },
        },
        # One stationary point at the SRP feeds the writer's carrier input.
        "marker_scene": {
            "type": "curf.simulation.scene.points",
            "params": {
                "epoch_gps_ns": EPOCH_NS,
                "target_capacity": 1,
                "targets": [
                    {
                        "id": 1,
                        "position_m": SRP,
                        "velocity_m_s": [0, 0, 0],
                        "rcs_sqm": 1,
                        "coefficient": [1, 0],
                    }
                ],
            },
        },
        "marker_rcs": {"type": "curf.simulation.rcs.swerling", "params": {"seed": 1}},
        "marker": {
            "type": "curf.simulation.scattering.points",
            "models": {"scene": "marker_scene", "rcs": "marker_rcs"},
        },
        # Static copy: at rest, turned to the heading.
        "motion_static": {
            "type": "curf.simulation.platform.linear",
            "params": {
                "entity_id": 101,
                "reference_epoch_gps_ns": EPOCH_NS,
                "position_m": [float(v) for v in where["static"]],
                "velocity_m_s": [0.0, 0.0, 0.0],
                "attitude": yaw,
            },
        },
        # Moving copy: a track along the heading through its mid-aperture position, rolled,
        # pitched and heaved about it. The roll is near a zero crossing mid-aperture, so its rate,
        # and the azimuth spread of the superstructure, is near its largest.
        "motion_track": {
            "type": "curf.simulation.platform.track",
            "params": {
                "entity_id": 102,
                "reference_epoch_gps_ns": mid_ns,
                "kind": "constant_velocity",
                "position_m": [float(v) for v in where["moving"]],
                "heading_rad": heading,
                "speed_m_s": spec["speed"],
            },
        },
        "motion_moving": {
            "type": "curf.simulation.platform.oscillation",
            "models": {"base": "motion_track"},
            "params": {
                "entity_id": 103,
                "reference_epoch_gps_ns": mid_ns,
                "roll": sinusoid("amplitude_rad", spec["roll"], 0.4),
                "pitch": sinusoid("amplitude_rad", spec["pitch"], 1.3),
                "heave": sinusoid("amplitude_m", spec["heave"], 2.1),
            },
        },
    }
    stages = {
        "schedule": {
            "type": "curf.simulation.stage.schedule",
            "models": {"timeline": "timing", "platform": "platform"},
        }
    }
    flows = []
    for k, copy in enumerate(("static", "moving")):
        mesh = {"obj": obj, "id": k + 1}
        if materials is not None:
            mesh.update(
                {"materials": materials, "material_map": material_map, "material_frequency_hz": FC}
            )
        models[f"mesh_{copy}"] = {
            "type": "curf.complex_scene.mesh",
            "models": {"kinematics": [f"motion_{copy}"]},
            "params": {"epoch_gps_ns": EPOCH_NS, "mesh": mesh},
        }
        models[f"ship_{copy}"] = {
            "type": "curf.complex_scene.sbr",
            "models": {"scene": f"mesh_{copy}", "timeline": "timing", "platform": "platform"},
            "params": {
                "polarization": "hh",
                "max_tile_m": 3.01,
                "shadowing": True,
                "max_bounces": 3,
                "diffuse": {"enabled": True, "density_per_m2": 16.0, "seed": k + 1},
                "max_paths_per_row": spec["slots"],
                "discovery": {"grid": {"launch_nodes": spec["launch"], "refinement_levels": 0}},
            },
        }
        stages[f"scatter_{copy}"] = {
            "type": "curf.simulation.stage.scatter",
            "models": {"mechanism": [f"ship_{copy}"], **link},
        }
        flows.append(["schedule.pulse", f"scatter_{copy}.pulse"])
    stages["synthesize"] = {
        "type": "curf.simulation.stage.synthesize",
        "models": {"waveform": "waveform", "timeline": "timing"},
        "params": {},
    }
    flows += [
        ["schedule.pulse", "synthesize.pulse"],
        ["scatter_static.carrier", "synthesize.carrier"],
        ["scatter_moving.carrier", "synthesize.carrier_1"],
    ]
    stages["receive"] = {
        "type": "curf.simulation.stage.receive",
        "models": {"effects": ["noise"]},
    }
    flows += [["schedule.pulse", "receive.pulse"], ["synthesize.signal", "receive.signal"]]
    stages["marker"] = {
        "type": "curf.simulation.stage.scatter",
        "models": {"mechanism": ["marker"], **link},
    }
    flows.append(["schedule.pulse", "marker.pulse"])
    stages["image"] = {
        "type": "curf.simulation.sar.image_td",
        "models": {"timeline": "timing", "waveform": "waveform", "reference": "reference"},
        "params": {
            "nx": nx,
            "ny": ny,
            "dx": pixel,
            "dy": pixel,
            "grid_origin_m": origin,
            "grid_x_direction": [1, 0, 0],
            "grid_y_direction": [0, 1, 0],
            "frequency_window": {"family": "hamming"},
            "pulse_window": {"family": "hamming"},
            "normalization_id": "phy00_physical_image",
            "method": "backprojection",
            "backprojection": {"range_oversample": 16},
        },
    }
    stages["write"] = {
        "type": "curf.simulation.io.block_writer",
        "models": {"waveform": "waveform", "timeline": "timing", "reference": "reference"},
        "params": {
            "output_dir": f"{run_dir}/image",
            "file_limit_bytes": 67108864,
            "metadata_limit_bytes": 262144,
            "chunk_bytes": 65536,
            "overwrite": False,
        },
    }
    flows += [
        ["schedule.pulse", "image.pulse"],
        ["receive.signal", "image.signal"],
        ["schedule.pulse", "write.pulse"],
        ["marker.carrier", "write.carrier"],
        ["receive.signal", "write.signal"],
        ["image.product", "write.product"],
    ]
    blocks = [
        {
            "block_index": b,
            "window_begin": 1000000 + b * WINDOWS_PER_BLOCK,
            "window_count": WINDOWS_PER_BLOCK,
            "epoch_gps_ns": EPOCH_NS,
            "scenario_id": 991,
            "receiver_id": 7,
            "presence": 0,
            "scene_version": 17,
            "provenance_hash": 9007199254740993,
        }
        for b in range(PULSES // WINDOWS_PER_BLOCK)
    ]
    config = {
        "curf": {"schema": 1},
        "plugins": [],
        "models": models,
        "stages": stages,
        "flows": flows,
        "execution": {
            "run_id": 997016010,
            "devices": [0],
            "stream_capacity": 1,
            "device_budget_bytes": 85899345920,
            "pinned_budget_bytes": 17179869184,
            "host_budget_bytes": 17179869184,
            "work_limits": {
                "max_carriers": 600000000,
                "max_paths": 1125899906842624,
                "max_bytes": 85899345920,
            },
            "rng": ["0xc5d8c32abc74eca3", "0xfbf577f43cf3541c"],
            "outputs": ["schedule.pulse", "receive.signal", "image.product"],
            "truth_enabled": False,
            "blocks_in_flight": 1,
            "memory_plan": {
                "pulses_per_block": WINDOWS_PER_BLOCK,
                "maximum_windows": WINDOWS_PER_BLOCK,
            },
            "blocks": blocks,
        },
    }
    with open(out, "w") as f:
        f.write("# Ship-motion review scene; generated by ship_motion_review.py\n")
        yaml.dump(config, f, Dumper=NoAlias, sort_keys=False)
    print(
        f"{out}: {nx} x {ny} pixels, v_r {where['v_r']:.2f} m/s, "
        f"azimuth displacement {where['displaced'][0] - where['moving'][0]:.1f} m"
    )


def write_png(path, rgb):
    """An 8-bit RGB PNG, numpy and zlib only (the container has no imaging library)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(kind, data):
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def render(run_dir: str, config_path: str):
    """Write <run-dir>/review.png with the static, true and displaced positions marked."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    params = config["stages"]["image"]["params"]
    nx, ny, pixel = params["nx"], params["ny"], params["dx"]
    origin = params["grid_origin_m"]
    products = sorted(
        glob.glob(f"{run_dir}/image/block-*-product-data.c64le"),
        key=lambda p: int(os.path.basename(p).split("-")[1]),
    )
    with open(products[-1].replace("product-data.c64le", "product-metadata.json")) as f:
        meta = json.load(f)
    assert meta["complete"]
    image = np.abs(np.fromfile(products[-1], dtype=np.complex64).reshape(ny, nx))
    white = float(np.percentile(image, 99.99))
    db = 20 * np.log10(np.maximum(image, white * 1e-6) / white)
    gray = np.clip((db + 60.0) / 60.0 * 255, 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    where = positions()
    marks = {"moving": (255, 64, 64), "displaced": (64, 160, 255), "static": (64, 255, 64)}
    for key, color in marks.items():  # 25 m crosshair, 3 px wide, gap at the center
        cx = int(round((where[key][0] - origin[0]) / pixel))
        cy = int(round((where[key][1] - origin[1]) / pixel))
        arm, gap = int(25 / pixel), int(8 / pixel)
        for d in range(gap, arm):
            for s in (-1, 1):
                for t in (-1, 0, 1):
                    for x, y in ((cx + s * d, cy + t), (cx + t, cy + s * d)):
                        if 0 <= x < nx and 0 <= y < ny:
                            rgb[y, x] = color
        print(f"{key}: scene ({where[key][0]:.1f}, {where[key][1]:.1f}) m, pixel ({cx}, {cy})")
    write_png(f"{run_dir}/review.png", np.ascontiguousarray(rgb[::-1]))
    print(
        f"{run_dir}/review.png: {nx} x {ny} at {pixel} m; white {white:.3g}; "
        f"v_r {where['v_r']:.2f} m/s"
    )


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(*sys.argv[2:7])
    elif sys.argv[1] == "render":
        render(*sys.argv[2:4])
    else:
        raise SystemExit(__doc__)
