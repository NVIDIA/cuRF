# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Dwell-timing scenarios: PD, time-domain synthesis, phase-coded pulses, point targets
and statistical land clutter, expanded to a simulation-only pipeline (raw IQ out, no
DSP and no writers).

A sweep point fixes four things:
- ``pulses``: pulses per dwell (one dwell is one block);
- ``chip_s``: the phase code's chip duration; the sample rate is one sample per chip;
- ``targets``: point targets, spread over the clutter sector;
- ``patches``: land-clutter patches per transmission (0 = no clutter).

The geometry is the stationary land-clutter benchmark's: an X-band radar on a 20 m mast over a
90 degree sector, K clutter (nu = 1) in a 10 m/s wind, gamma = -20 dB. The receive
window covers 0 to ``WINDOW_S`` (6 km two-way) at every chip size, so the samples per
pulse scale as 1 / chip.
"""

import copy
import math
import random

CARRIER_HZ = 9.5e9
PRF_HZ = 2000.0
WINDOW_S = 40e-6  # 6 km two-way
SECTOR_RANGE_M = (500.0, 5800.0)
TARGET_RANGE_M = (1000.0, SECTOR_RANGE_M[1] - 200.0)  # where `targets` places them
SECTOR_AZIMUTH_DEG = (-45.0, 45.0)
SECTOR_AREA_M2 = (
    0.5
    * math.radians(SECTOR_AZIMUTH_DEG[1] - SECTOR_AZIMUTH_DEG[0])
    * (SECTOR_RANGE_M[1] ** 2 - SECTOR_RANGE_M[0] ** 2)
)


def samples_per_pulse(chip_s):
    """Samples over the receive window at one sample per chip."""
    return int(math.ceil(WINDOW_S / chip_s))


def waveform(code, chip_s, chips):
    """The pulsed waveform entry for a code family."""
    if code == "barker13":
        return {"family": "barker13", "chip_duration": chip_s, "support_origin": 0}
    if code == "lfm":  # comparison: same pulse length and bandwidth as `chips` chips
        return {"family": "lfm", "duration": chips * chip_s, "bandwidth": 1.0 / chip_s}
    return {
        "family": "polyphase",
        "code": code,
        "chip_count": chips,
        "chip_duration": chip_s,
        "support_origin": 0,
    }


def targets(count, seed=7):
    """`count` Swerling-1 targets spread over the sector, radial speeds within +-30 m/s."""
    rng = random.Random(seed)
    rows = []
    for k in range(count):
        r = rng.uniform(*TARGET_RANGE_M)
        az = math.radians(rng.uniform(-40.0, 40.0))
        speed = rng.uniform(-30.0, 30.0)
        rows.append(
            {
                "id": 1000 + k,
                "position_m": [round(r * math.cos(az), 1), round(r * math.sin(az), 1), 0.0],
                "velocity_m_s": [round(speed * math.cos(az), 2), round(speed * math.sin(az), 2), 0],
                "rcs_sqm": 10.0,
                "fluctuation": "swerling_1",
            }
        )
    return rows


def scenario(pulses, chip_s, n_targets, patches, dwells, out_dir, code="barker13", chips=13):
    """The scenario document for one sweep point, `dwells` blocks of `pulses` pulses."""
    doc = {
        "curf": {"scenario": 1},
        "mode": "pd",
        "domain": "td",
        "epoch_gps_ns": 1400000000000000000,
        "platform": {"position_m": [0, 0, 20]},
        "radar": {
            "carrier_hz": CARRIER_HZ,
            "peak_power_w": 10000,
            "pulses": pulses * dwells,
            "prf_hz": PRF_HZ,
            "samples": samples_per_pulse(chip_s),
            "sample_rate_hz": 1.0 / chip_s,
            "waveform": waveform(code, chip_s, chips),
            "antenna": {"power_gain": 1000},
            "receiver": {
                "noise": {"temperature_k": 290, "noise_factor": 2, "bandwidth_hz": 1.0 / chip_s}
            },
        },
        "output": {"dir": str(out_dir)},
        "execution": {"pulses_per_block": pulses, "device_budget_bytes": 80 << 30},
    }
    if n_targets:
        doc["scene"] = {"target_capacity": n_targets, "targets": targets(n_targets)}
    if patches:
        spacing = math.sqrt(SECTOR_AREA_M2 / patches)
        doc["clutter"] = {
            "max_patches": int(math.ceil(1.03 * patches)) + 100,
            "regions": [
                {
                    "shape": {
                        "annulus": {
                            "center_m": [0, 0],
                            "range_m": list(SECTOR_RANGE_M),
                            "azimuth_deg": list(SECTOR_AZIMUTH_DEG),
                        }
                    },
                    "terrain": {"gamma_db": -20},
                    "distribution": {"family": "k", "shape": 1.0},
                    "wind_mps": 10,
                    "patch_spacing_m": spacing,
                    "seed": 11,
                }
            ],
        }
    return doc


def cpi_scenario(cpi, block, chip_s, n_targets, patches, out_dir):
    """One CPI of `cpi` pulses in blocks of `block`; the last block may be shorter."""
    doc = scenario(block, chip_s, n_targets, patches, 1, out_dir)
    doc["radar"]["pulses"] = cpi
    return doc


DROPPED_PREFIXES = (
    "curf.dsp_pc_rd.",
    "curf.dsp_cfar.",
    "curf.dsp_mti.",
    "curf.dsp_beamforming.",
    "curf.dsp_cluster.",
    "curf.signal_io.",
    "curf.simulation.io.",
)
WRITER_PREFIXES = ("curf.signal_io.", "curf.simulation.io.")


def simulation_only(expanded, blocks_in_flight=1, cuda_graphs=False, min_carriers=0):
    """Drop the PD processing and writer stages and their flows.

    The expansion's `execution.memory_plan` is kept: without it the synthesize stage has
    no planned scratch rows and falls back from the sample recurrence to the direct
    per-sample sum (about 10x slower with clutter). A Session needs
    `execution.host_memory_budget`; the overlap settings are set here.
    """
    return _without(expanded, DROPPED_PREFIXES, blocks_in_flight, cuda_graphs, min_carriers)


def processing_only(expanded, blocks_in_flight=1, cuda_graphs=False, min_carriers=0):
    """Drop only the writer stages: the CPI mode's full processing chain, writing no files.

    Everything else is as `simulation_only` sets it.
    """
    return _without(expanded, WRITER_PREFIXES, blocks_in_flight, cuda_graphs, min_carriers)


def _without(expanded, prefixes, blocks_in_flight, cuda_graphs, min_carriers):
    """Drop the stages whose type starts with one of `prefixes`, and their flows."""
    execution = expanded["execution"]
    execution["host_memory_budget"] = 4 << 30
    # Without clutter the expansion keeps the default max_carriers (4096), below
    # targets x pulses per block; raise it to `min_carriers`.
    limits = execution["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], min_carriers)
    execution["blocks_in_flight"] = blocks_in_flight
    execution["cuda_graphs"] = cuda_graphs
    stages = expanded["stages"]
    dropped = [n for n, s in stages.items() if s["type"].startswith(prefixes)]
    for name in dropped:
        del stages[name]
    expanded["flows"] = [
        flow
        for flow in expanded["flows"]
        if not any(endpoint.split(".")[0] in dropped for endpoint in flow)
    ]
    return expanded, dropped


# ------------------------------------------------------------------ closed-loop dwells
# One prepared Session re-armed for each next dwell. These mirror
# tests/session_rearm/check_rearm.py.


def collection_duration_ns(pipeline):
    """The collection duration re-arm uses: the nominal end of the last window of the
    expanded scenario's generated fixed-PRF timing, in ns from the epoch."""
    timing = pipeline["models"]["timeline"]["params"]["timing"]
    end_s = timing["start_time_s"] + float(timing["pulse_count"]) * (1 / timing["prf_hz"])
    return int(math.floor(end_s * 1e9 + 0.5))


def offset_ids(timeline, k):
    """Dwell k's transmission IDs T + k max(T): the listed IDs, or the generated rule's
    (window j is F + j, the fills follow), whose largest ID is F + pulses + fills - 1."""
    if "transmission_ids" in timeline:
        ids = timeline["transmission_ids"]
        timeline["transmission_ids"] = [t + k * max(ids) for t in ids]
        return
    timing = timeline["timing"]
    first = timing["first_transmission_id"]
    largest = first + timing["pulse_count"] + timing.get("fill_count", 0) - 1
    timing["first_transmission_id"] = first + k * largest


def swerling_model(row):
    """A scene row's fluctuation model as dwell_bench takes it: 0 (fixed) to 4."""
    name = row.get("fluctuation_model", "swerling_0")
    return int(name.removeprefix("swerling_"))


def targets_text(pipeline):
    """dwell_bench --targets: the scene's epoch, count and range band, then one row per
    target ("ID MODEL X Y Z VX VY VZ RCS") at round-trip precision."""
    scene = pipeline["models"]["scene"]["params"]
    rows = scene["targets"]
    lines = [f"{scene['epoch_gps_ns']} {len(rows)} {TARGET_RANGE_M[0]!r} {TARGET_RANGE_M[1]!r}"]
    for i, row in enumerate(rows):
        values = (*row["position_m"], *row.get("velocity_m_s", (0, 0, 0)), row["rcs_sqm"])
        lines.append(" ".join([str(row.get("id", i)), str(swerling_model(row))]
                              + [repr(float(v)) for v in values]))
    return "\n".join(lines) + "\n"


def fresh_dwell(pipeline, dwell):
    """Dwell k of a closed loop as a fresh one-dwell pipeline.

    `dwell` is one entry of dwell_bench's dwells.json (--dump): its index k, epoch E_k,
    target anchor and rows, and the code in effect (null: as configured). The original
    pipeline changes only in its collection: the timeline epoch E_k, collection_id + k and
    transmission IDs T + k max(T); the block epochs E_k; the scene epoch and targets (same
    capacity); a replaced code as an authored phase_code. The motion anchors stay at
    E_0: the platform reference is already explicit, and the land-clutter motion reference
    is pinned to it.
    """
    document = copy.deepcopy(pipeline)
    models = document["models"]
    timeline = models["timeline"]["params"]
    epoch0 = timeline["epoch_gps_ns"]
    k, epoch = dwell["dwell"], dwell["epoch_gps_ns"]
    timeline["epoch_gps_ns"] = epoch
    timeline["collection_id"] += k
    offset_ids(timeline, k)
    for block in document["execution"]["blocks"]:
        block["epoch_gps_ns"] = epoch
    scene = models["scene"]["params"]
    scene["epoch_gps_ns"] = dwell["anchor_gps_ns"]
    scene["targets"] = [
        {"id": int(row[0]), "position_m": [float(v) for v in row[2:5]],
         "velocity_m_s": [float(v) for v in row[5:8]], "rcs_sqm": float(row[8]),
         "fluctuation_model": f"swerling_{int(row[1])}"}
        for row in dwell["targets"]
    ]
    if dwell["code"] is not None:
        waveform = models["waveform"]["params"]
        models["waveform"]["params"] = {
            **{key: waveform[key] for key in ("chip_duration", "support_origin", "phase_policy")
               if key in waveform},
            "family": "phase_code",
            "chips": [[float(re), float(im)] for re, im in dwell["code"]],
        }
    if models["platform"]["params"]["reference_epoch_gps_ns"] != epoch0:
        raise ValueError("the platform reference is not pinned in the expansion")
    if "clutter" in models:
        models["clutter"]["params"]["motion_reference_epoch_gps_ns"] = epoch0
    return document
