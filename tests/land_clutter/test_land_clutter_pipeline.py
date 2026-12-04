# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline checks of curf.land_clutter.clutter through curf-run.

Every config is derived from examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml
and written beneath that example's data/output/physics/: noise off, the processing
stages removed, a static platform at (0, 0, 20 m), isotropic gains of 1000 and
Barker-13 with 10 ns chips. CURF_SDK names the installed SDK (ctest sets it).

- The scatter stage binds [pd_points, clutter]: the signal is finite and equals the
  sum of the [pd_points] and [clutter] runs within 1e-6 of their peak magnitude.
- The clutter-only received power of one pulse matches the radar-equation sum over
  the patches (an independent Python enumeration of the ground grid) within five
  standard deviations of the speckle, computed exactly for Rayleigh statistics.
- Generated PD timing with fill pulses and look-back: one block of eight windows and
  two blocks of four give bitwise equal raw IQ.
- Composition refusals carry $.models.clutter.params... paths.
- PD receive history: a large point batch summed by recurrence once per look-back
  source equals the direct sum of its two halves within the SAR large-batch bound.
- FMCW with time-division transmit antennas (the short-range FMCW land-clutter scenario,
  clutter only, static): every ramp equals that ramp of a single-antenna run whose
  transmit offset is the ramp's antenna, bitwise.
"""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/common/pipeline"))
import curf_pipeline as pipeline  # noqa: E402

ROOT = pipeline.ROOT
BASE = ROOT / "examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml"

C = 299792458.0
CARRIER_HZ = 10.0e9
HEIGHT_M = 20.0
GAIN = 1000.0
CHIP_S = 1e-8
BARKER13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=float)
SAMPLES = 2048
PULSES = 4

CLUTTER = {
    "shape": {"annulus": {"center_m": [0, 0], "range_m": [200, 2800], "azimuth_deg": [-10, 10]}},
    "terrain": {"gamma_db": -15},
    "distribution": {"family": "rayleigh"},
    "wind_mps": 0,
    "patch_spacing_m": 4,
    "seed": 7,
}
TARGET = {
    "id": 1,
    "position_m": [0.0, 1500.0, 0.0],
    "velocity_m_s": [0.0, 0.0, 0.0],
    "rcs_sqm": 1.0,
    "fluctuation_model": "swerling_0",
}
PROCESSING = ("compress", "doppler", "cfar", "detections")
# Region constants and tables of one region, the 256-byte alignment of five arrays and
# the pool's rounding of one allocation.
FIELD_SLACK_BYTES = 64 << 10


def _runner_and_plugins():
    """curf-run and every plug-in of the installed SDK."""
    sdk = pipeline.sdk()
    return sdk / "bin/curf-run", pipeline.plugins_from_sdk(sdk)


def derived(name, mechanisms, regions=(CLUTTER,), clutter_params=None, timing=None):
    """The PD config with the given mechanism list; returns (document, path)."""
    document = pipeline.load_yaml(BASE)
    models = document["models"]
    models["platform"]["params"]["position_m"] = [0.0, 0.0, HEIGHT_M]
    params = models["pd_timing"]["params"]
    params["carrier_hz"] = CARRIER_HZ
    params["sample_count"] = SAMPLES
    params["axis0"] = 0.0
    params["axis_step"] = CHIP_S
    params["pulse_times_s"] = [k * 5.0e-5 for k in range(PULSES)]
    params["transmission_ids"] = list(range(1, PULSES + 1))
    if timing is not None:
        del params["pulse_times_s"]
        params.update(timing)
    models["scene"]["params"]["targets"] = [TARGET]
    if "clutter" in mechanisms:
        models["clutter"] = {
            "type": "curf.land_clutter.clutter",
            "models": {"timeline": "pd_timing", "waveform": "pd_waveform"},
            "params": {"max_patches": 200000, "regions": [copy.deepcopy(r) for r in regions]},
        }
        models["clutter"]["params"].update(clutter_params or {})
    if "pd_points" not in mechanisms:
        for unused in ("pd_points", "scene", "rcs"):
            del models[unused]
    stages = document["stages"]
    for stage in PROCESSING:
        del stages[stage]
    document["flows"] = [
        f for f in document["flows"] if not any(s in f[0] or s in f[1] for s in PROCESSING)
    ]
    stages["pd_scatter"]["models"]["mechanism"] = list(mechanisms)
    execution = document["execution"]
    execution["work_limits"] = {"max_carriers": 1 << 26, "max_paths": 1 << 40, "max_bytes": 1 << 33}
    execution["device_budget_bytes"] = 2 << 30
    execution["pinned_budget_bytes"] = 1 << 29
    execution["host_budget_bytes"] = 1 << 29
    block = execution["blocks"][0]
    block.update({"window_count": PULSES})
    directory = pipeline.fresh_directory(BASE, "physics", f"{name}-config")
    path = directory / BASE.name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return document, path


def run(path, name, expect_success=True, arguments=()):
    """Run a derived config; return (output directory, exit code)."""
    runner, plugins = _runner_and_plugins()
    out = pipeline.fresh_directory(BASE, "physics", name)
    code = pipeline.run(runner, plugins, path, out, arguments=arguments)
    if expect_success:
        pipeline.finished(code, out, name)
    return out, code


def raw_iq(out, blocks=1, pulses=PULSES, samples=SAMPLES):
    """Receiver output [pulse, sample] of all blocks, in block order."""
    parts = []
    for block in range(blocks):
        (path,) = sorted(out.glob(f"out*/**/block-{block}.c64"))
        parts.append(pipeline.tensor(path))
    return np.concatenate(parts).reshape(pulses, samples)


def grid(region, spacing_m):
    """Patch centers of an annulus region, rows j then i."""
    annulus = region["shape"]["annulus"]
    (cx, cy), (rmin, rmax) = annulus["center_m"], annulus["range_m"]
    az_min, az_max = annulus["azimuth_deg"]
    low_j = math.floor((cy - rmax) / spacing_m) - 2
    high_j = math.ceil((cy + rmax) / spacing_m) + 2
    low_i = math.floor((cx - rmax) / spacing_m) - 2
    high_i = math.ceil((cx + rmax) / spacing_m) + 2
    j, i = np.meshgrid(np.arange(low_j, high_j + 1), np.arange(low_i, high_i + 1), indexing="ij")
    x = (i.astype(float) + 0.5) * spacing_m
    y = (j.astype(float) + 0.5) * spacing_m
    dx, dy = x - cx, y - cy
    squared = dx * dx + dy * dy
    relative = np.fmod(np.arctan2(dy, dx) * (180.0 / np.pi) - az_min, 360.0)
    relative = np.where(relative < 0, relative + 360.0, relative)
    inside = (squared >= rmin * rmin) & (squared <= rmax * rmax) & (relative <= az_max - az_min)
    return x[inside], y[inside]


@pytest.fixture(scope="module")
def compose_runs():
    """The [pd_points, clutter], [pd_points] and [clutter] runs of the compose config."""
    runs = {}
    for key, mechanisms in (
        ("both", ["pd_points", "clutter"]),
        ("points", ["pd_points"]),
        ("clutter", ["clutter"]),
    ):
        _, path = derived(f"clutter-{key}", mechanisms)
        out, _ = run(path, f"clutter-{key}")
        runs[key] = raw_iq(out)
    return runs


def test_points_and_clutter_compose(compose_runs):
    """[pd_points, clutter] is finite and equals the sum of the separate runs."""
    both, points, clutter = compose_runs["both"], compose_runs["points"], compose_runs["clutter"]
    assert np.all(np.isfinite(both))
    assert np.max(np.abs(clutter)) > 0 and np.max(np.abs(points)) > 0
    scale = np.max(np.abs(points) + np.abs(clutter))
    error = np.max(np.abs(both - (points + clutter)))
    print(f"max |both - (points + clutter)| = {error:.3e} of {scale:.3e}")
    assert error <= 1e-6 * scale


def test_clutter_power_matches_radar_equation(compose_runs):
    """Pulse 0's power, weighted per sample by 1 / E|y_n|^2, is within 5 sd of its expectation."""
    clutter = compose_runs["clutter"]
    x, y = grid(CLUTTER, CLUTTER["patch_spacing_m"])
    ground = np.hypot(x, y)
    slant = np.sqrt(ground * ground + HEIGHT_M * HEIGHT_M)
    grazing = np.arctan2(HEIGHT_M, ground)
    wavelength = C / CARRIER_HZ
    sigma0 = 10 ** (CLUTTER["terrain"]["gamma_db"] / 10) * np.sin(grazing)
    area = CLUTTER["patch_spacing_m"] ** 2
    power = GAIN * GAIN * wavelength**2 * sigma0 * area / ((4 * np.pi) ** 3 * slant**4)

    # Each patch's echo occupies samples n0 .. n0 + 12, chip k at sample n0 + k.
    delay_samples = 2 * slant / C / CHIP_S
    first = np.ceil(delay_samples).astype(int)
    taps = len(BARKER13)
    band = np.zeros((SAMPLES + taps, 2 * taps - 1))
    for k in range(taps):
        for m in range(taps):
            np.add.at(band[:, m - k + taps - 1], first + k, power * BARKER13[k] * BARKER13[m])
    band = band[:SAMPLES]
    # Weight each sample by 1 / E|y_n|^2 so near and far range count equally:
    # T = sum_n w_n |y_n|^2, E[T] = sum_n w_n C_nn, Var(T) = sum_nm w_n w_m C_nm^2.
    diagonal = band[:, taps - 1]
    weight = np.where(diagonal > 0, 1.0 / np.where(diagonal > 0, diagonal, 1.0), 0.0)
    padded = np.concatenate([np.zeros(taps - 1), weight, np.zeros(taps - 1)])
    pair = np.stack([weight * padded[o : o + SAMPLES] for o in range(2 * taps - 1)], axis=1)
    expected = float(np.sum(weight * diagonal))
    variance = float(np.sum(pair * band * band))
    dof = expected * expected / variance
    measured = float(np.sum(weight * np.abs(clutter[0].astype(np.complex128)) ** 2))
    sd = math.sqrt(variance)
    print(f"{len(x)} patches; T = {measured:.6e}, E[T] = {expected:.6e}, sd = {sd:.3e}")
    print(f"effective degrees of freedom {dof:.0f}")
    print(f"T / E[T] = {measured / expected:.4f} ({(measured - expected) / sd:+.2f} sd)")
    assert dof >= 100
    assert abs(measured - expected) <= 5 * sd


def test_block_split_is_bitwise():
    """One block of 8 windows and two blocks of 4 (fill rows evaluated twice) agree bitwise."""
    timing = {
        "timing": {
            "mode": "fixed_prf",
            "pulse_count": 8,
            "start_time_s": 0.0,
            "prf_hz": 1.0e5,
            "fill_count": 3,
            "lookback_s": 2.5e-5,
        },
        "transmission_ids": list(range(1, 12)),
        "sample_count": 256,
    }
    region = {
        "shape": {"annulus": {"center_m": [0, 0], "range_m": [100, 3500], "azimuth_deg": [0, 2]}},
        "terrain": {"gamma_db": -10},
        "distribution": {"family": "k", "shape": 2.0},
        "wind_mps": 5.0,
        "patch_spacing_m": 10,
        "seed": 3,
    }
    results = []
    for name, blocks in (
        ("clutter-one-block", [(0, 8, 10)]),
        ("clutter-two-blocks", [(0, 4, 6), (4, 4, 6)]),
    ):
        document, path = derived(name, ["clutter"], regions=(region,), timing=timing)
        template = document["execution"]["blocks"][0]
        document["execution"]["blocks"] = [
            {
                **template,
                "block_index": index,
                "window_begin": begin,
                "window_count": count,
            }
            for index, (begin, count, rows) in enumerate(blocks)
        ]
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        out, _ = run(path, name)
        results.append(raw_iq(out, blocks=len(blocks), pulses=8, samples=256))
    one, two = results
    assert np.max(np.abs(one)) > 0
    assert np.array_equal(one.view(np.uint32), two.view(np.uint32))


HISTORY_TIMING = {
    "timing": {
        "mode": "fixed_prf",
        "pulse_count": 8,
        "start_time_s": 0.0,
        "prf_hz": 1.0e5,
        "fill_count": 3,
        "lookback_s": 2.5e-5,
    },
    "transmission_ids": list(range(1, 12)),
    "sample_count": 256,
}


def history_run(name, region, clutter_params=None, axis0=0.0, velocity=(0.0, 0.0, 0.0)):
    """Raw IQ [8, 256] of the history config: one block of 8 windows (10 TX rows)."""
    timing = {**HISTORY_TIMING, "axis0": axis0}
    document, path = derived(
        name, ["clutter"], regions=(region,), clutter_params=clutter_params, timing=timing
    )
    platform = document["models"]["platform"]["params"]
    platform["velocity_m_s"] = list(velocity)
    platform["reference_epoch_gps_ns"] = 1400000000000000000
    document["execution"]["blocks"][0].update({"window_count": 8})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    out, _ = run(path, name)
    return raw_iq(out, pulses=8, samples=256)


def test_annulus_past_lookback_runs_and_culls():
    """Clutter beyond the look-back range runs, and its far patches are culled.

    The device history check counts only carriers with a nonzero amplitude.
    """
    lookback, support_end, step = 2.5e-5, 13 * CHIP_S, CHIP_S
    upper = lookback - support_end - (2 * step + 10.0 / C)  # axis0 0, static platform
    cut_m = math.sqrt((C * upper / 2) ** 2 - HEIGHT_M**2)
    region = {
        "shape": {"annulus": {"center_m": [0, 0], "range_m": [100, 6000], "azimuth_deg": [0, 2]}},
        "terrain": {"gamma_db": -10},
        "distribution": {"family": "rayleigh"},
        "patch_spacing_m": 10,
        "seed": 5,
    }
    x, y = grid(region, 10)
    beyond = int(np.sum(np.hypot(x, y) > cut_m))
    assert beyond > 0
    far = history_run("history-past-lookback", region)
    near_region = copy.deepcopy(region)
    near_region["shape"]["annulus"]["range_m"] = [100, cut_m]
    near = history_run("history-inside-lookback", near_region, {"receive_span": "unbounded"})
    error = np.max(np.abs(far - near))
    scale = np.max(np.abs(near))
    print(f"{beyond} patches beyond {cut_m:.3f} m; max |far - near| = {error:.3e} of {scale:.3e}")
    assert scale > 0
    assert error <= 1e-6 * scale


def test_unculled_carriers_past_lookback_are_refused():
    """The device history check still refuses heard carriers beyond the look-back.

    With receive_span: unbounded the far patches keep their amplitude, so the run must
    fail with the synthesis look-back work_limit, reported at finish without a per-block
    host wait.
    """
    region = {
        "shape": {"annulus": {"center_m": [0, 0], "range_m": [100, 6000], "azimuth_deg": [0, 2]}},
        "terrain": {"gamma_db": -10},
        "distribution": {"family": "rayleigh"},
        "patch_spacing_m": 10,
        "seed": 5,
    }
    timing = {**HISTORY_TIMING, "axis0": 0.0}
    document, path = derived(
        "history-unculled",
        ["clutter"],
        regions=(region,),
        clutter_params={"receive_span": "unbounded"},
        timing=timing,
    )
    document["execution"]["blocks"][0].update({"window_count": 8})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    out, code = run(path, "history-unculled", expect_success=False)
    stderr = (out / "stderr.log").read_text()
    print(stderr[-400:])
    assert code != 0
    assert "PD look-back must cover propagation delay and full pulse duration" in stderr


def test_culling_removes_nothing_heard():
    """With PD look-back and a moving platform, culling removes nothing that is heard.

    The signal with the default culling equals the signal with receive_span: unbounded within
    the synthesis rounding bound.
    """
    region = {
        "shape": {"annulus": {"center_m": [0, 0], "range_m": [100, 3000], "azimuth_deg": [-5, 5]}},
        "terrain": {"gamma_db": -12},
        "distribution": {"family": "k", "shape": 2.0},
        "wind_mps": 5.0,
        "patch_spacing_m": 10,
        "seed": 6,
    }
    kwargs = {"axis0": 3.0e-6, "velocity": (60.0, 5.0, 0.0)}
    culled = history_run("history-hull", region, None, **kwargs)
    unbounded = history_run("history-unbounded", region, {"receive_span": "unbounded"}, **kwargs)
    error = np.max(np.abs(culled - unbounded))
    scale = np.max(np.abs(unbounded))
    print(f"max |hull - unbounded| = {error:.3e} of {scale:.3e}")
    assert scale > 0
    assert error <= 1e-6 * scale


# History recurrence: a fast-time batch of at least 64 point targets
# (kTdRecurrenceCarriers) sums by recurrence once per look-back source, a smaller one
# keeps the direct sum. With the history timing (PRI 10 us, look-back 25 us, 256 samples of 10 ns) a
# window hears three sources, S = 3, and targets cycle through echo delays of 0, 1 and 2
# PRIs plus 0.15..1.3 us, so every pass carries echoes into the windows.
HISTORY_TARGETS = 1100
HISTORY_PASSES = 3
HISTORY_PULSES = {
    "barker13": None,
    "lfm": {"family": "lfm", "duration": 1.0e-6, "bandwidth": 2.0e7},
}
# The SAR large-batch allowance (test_sar.py RECURRENCE_ALLOWANCE): a few hundred ulps
# of each term.
RECURRENCE_ALLOWANCE = 1e-12


def history_targets(first, count):
    """Targets first..first+count-1 at ground level: id, position, RCS, delay 0..2 PRIs."""
    targets = []
    for j in range(first, first + count):
        fraction = (j * 0.6180339887498949) % 1.0
        delay_s = (j % 3) * 1.0e-5 + 0.15e-6 + 1.15e-6 * fraction
        slant_m = C * delay_s / 2
        ground_m = math.sqrt(slant_m**2 - HEIGHT_M**2)
        azimuth = -0.5 + ((j * 0.7548776662466927) % 1.0)
        targets.append(
            {
                "id": j + 1,
                "position_m": [ground_m * math.sin(azimuth), ground_m * math.cos(azimuth), 0.0],
                "velocity_m_s": [0.0, 0.0, 0.0],
                "rcs_sqm": 0.5 + 1.8 * fraction,
                "fluctuation_model": "swerling_0",
            }
        )
    return targets


def history_points_run(name, targets, pulse, velocity, capacity=None, budget=None):
    """Raw IQ [8, 256] (complex128) of `targets` under the history timing.

    `capacity` sets the scene's target capacity (default: the target count) and
    `budget` the device budget in bytes.
    """
    timing = {**HISTORY_TIMING, "axis0": 0.0}
    document, path = derived(name, ["pd_points"], timing=timing)
    models = document["models"]
    models["scene"]["params"]["targets"] = targets
    models["scene"]["params"]["target_capacity"] = capacity or len(targets)
    if budget:
        document["execution"]["device_budget_bytes"] = budget
    if HISTORY_PULSES[pulse]:
        models["pd_waveform"]["params"] = dict(HISTORY_PULSES[pulse])
    platform = models["platform"]["params"]
    platform["velocity_m_s"] = list(velocity)
    platform["reference_epoch_gps_ns"] = 1400000000000000000
    document["execution"]["blocks"][0].update({"window_count": 8})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    out, _ = run(path, name)
    return raw_iq(out, pulses=8, samples=256).astype(np.complex128)


# The chunked cases run (targets, capacity) under a device budget whose eighth (the
# history scratch's share) holds 2 MiB. The stage sizes its scratch for the capacity
# and the engine fits a chunk of the batch's windows in every buffer; the fast-time
# partials scale with the carrier groups, so a batch much smaller than the capacity
# would fit every window at once.
# - 3,072 in 4,096: the stage holds 5 windows (rows, 32 carrier groups of partials and
#   the history sums, bins and sort storage: about 365 KB per window); the batch's 24
#   groups and its rows and bins fit 6 of its windows, so the chunks are 6 and 2.
# - 3,456 in 4,097: the stage holds 5 windows (33 groups, about 369 KB per window); the
#   batch's 27 groups fit 6 windows in the partials but its rows and bins only 5, so the
#   chunks are 5 and 3 (a chunk sized by the partials alone overruns the rows).
CHUNKED_BUDGET_BYTES = 16 << 20
CHUNKED = {"chunked": (3072, 4096), "chunked-groups": (3456, 4097)}


@pytest.mark.parametrize(
    "pulse,velocity,chunked",
    [
        ("barker13", (0.0, 0.0, 0.0), None),
        ("lfm", (0.0, 0.0, 0.0), None),
        ("barker13", (60.0, 5.0, 0.0), None),
        ("lfm", (60.0, 5.0, 0.0), None),
        ("lfm", (60.0, 5.0, 0.0), "chunked"),
        ("lfm", (60.0, 5.0, 0.0), "chunked-groups"),
    ],
    ids=[
        "barker13-static",
        "lfm-static",
        "barker13-moving",
        "lfm-moving",
        "lfm-moving-chunked",
        "lfm-moving-chunked-groups",
    ],
)
def test_history_recurrence_sums_over_batches(pulse, velocity, chunked):
    """With receive history, 1,100 targets equal 0..549 plus 550..1099 (all by recurrence).

    test_history_recurrence_matches_direct_sum compares the recurrence with the direct
    sum. Bound per sample: the three c64 roundings, 2^-23 (|B1| + |B2|), plus
    RECURRENCE_ALLOWANCE of sum_j A_j once per pass on each side (the halves' sums add
    to the whole's), A_j the radar-equation amplitude of target j (static range; the
    moving platform travels under 5 mm in the block).
    The chunked cases (CHUNKED) run more targets in a larger scene capacity (the batch
    holds fewer carriers than the scratch is sized for) under a small device budget, so
    the recurrence runs the block's windows in chunks.
    """
    tag = f"{pulse}-{'moving' if any(velocity) else 'static'}{f'-{chunked}' if chunked else ''}"
    count_all, capacity = CHUNKED[chunked] if chunked else (HISTORY_TARGETS, None)
    half = count_all // 2
    extra = {"capacity": capacity, "budget": CHUNKED_BUDGET_BYTES} if chunked else {}
    whole, first, second = (
        history_points_run(
            f"hr-{tag}-{label}",
            history_targets(begin, count),
            pulse,
            velocity,
            **(extra if label == "all" else {}),
        )
        for label, begin, count in (
            ("all", 0, count_all),
            ("first", 0, half),
            ("second", half, count_all - half),
        )
    )
    platform = np.array([0.0, 0.0, HEIGHT_M])
    wavelength = C / CARRIER_HZ
    amplitudes = 0.0
    for target in history_targets(0, count_all):
        r = np.linalg.norm(np.array(target["position_m"]) - platform)
        amplitudes += math.sqrt(
            GAIN * GAIN * target["rcs_sqm"] * wavelength**2 / ((4 * math.pi) ** 3 * r**4)
        )
    bound = 1.01 * (
        2.0**-23 * (np.abs(first) + np.abs(second))
        + 2 * RECURRENCE_ALLOWANCE * HISTORY_PASSES * amplitudes
    )
    error = np.abs(whole - (first + second))
    lit = np.abs(whole) > 0
    print(
        f"{tag}: max error / bound {np.max(error / bound):.3e}, "
        f"max error {np.max(error):.3e} of peak {np.max(np.abs(whole)):.3e}, "
        f"{np.count_nonzero(lit)} of {whole.size} samples lit"
    )
    # Echoes of all three sources fill a large part of every window.
    assert np.count_nonzero(lit) > 0.3 * whole.size
    assert np.all(error <= bound)


# The smallest batch that sums by recurrence (kTdRecurrenceCarriers) and two halves
# below it, which keep the direct sum.
THRESHOLD_TARGETS = 64


@pytest.mark.parametrize("pulse", list(HISTORY_PULSES))
def test_history_recurrence_matches_direct_sum(pulse):
    """With receive history, 64 targets (recurrence) equal 0..31 plus 32..63 (direct).

    The bound is test_history_recurrence_sums_over_batches' with the allowance once:
    only the whole run sums by recurrence.
    """
    half = THRESHOLD_TARGETS // 2
    whole, first, second = (
        history_points_run(
            f"hd-{pulse}-{label}", history_targets(begin, count), pulse, (0.0, 0.0, 0.0)
        )
        for label, begin, count in (
            ("all", 0, THRESHOLD_TARGETS),
            ("first", 0, half),
            ("second", half, THRESHOLD_TARGETS - half),
        )
    )
    platform = np.array([0.0, 0.0, HEIGHT_M])
    wavelength = C / CARRIER_HZ
    amplitudes = 0.0
    for target in history_targets(0, THRESHOLD_TARGETS):
        r = np.linalg.norm(np.array(target["position_m"]) - platform)
        amplitudes += math.sqrt(
            GAIN * GAIN * target["rcs_sqm"] * wavelength**2 / ((4 * math.pi) ** 3 * r**4)
        )
    bound = 1.01 * (
        2.0**-23 * (np.abs(first) + np.abs(second))
        + RECURRENCE_ALLOWANCE * HISTORY_PASSES * amplitudes
    )
    error = np.abs(whole - (first + second))
    print(f"{pulse}: max error / bound {np.max(error / bound):.3e}")
    assert np.count_nonzero(np.abs(whole) > 0) > 0.1 * whole.size
    assert np.all(error <= bound)


# A receive window longer than the recurrence's launch grid holds: 65,536 tiles of 16
# samples (kMaximumRecurrenceTiles is 65,535). Synthesis keeps the direct sum there.
LONG_WINDOW_SAMPLES = 1 << 20


def test_long_window_keeps_direct_sum():
    """64 targets in one 1,048,576-sample window: planned equals unplanned, bitwise.

    Under a memory plan a 64-carrier fast-time batch would sum by recurrence, whose grid
    cannot hold the window's tiles; it keeps the direct sum, as the unplanned run does.
    """
    timing = {"pulse_times_s": [0.0], "transmission_ids": [1], "sample_count": LONG_WINDOW_SAMPLES}
    iq = []
    for label, planned in (("planned", True), ("unplanned", False)):
        name = f"long-window-{label}"
        document, path = derived(name, ["pd_points"], timing=timing)
        models = document["models"]
        models["scene"]["params"]["targets"] = history_targets(0, THRESHOLD_TARGETS)
        models["scene"]["params"]["target_capacity"] = THRESHOLD_TARGETS
        document["execution"]["blocks"][0].update({"window_count": 1})
        # One 8 MiB frame: the writer sizes its frames from the input.
        document["stages"]["pd_output"]["params"].pop("max_frame_bytes", None)
        if planned:
            document["execution"]["memory_plan"] = {"pulses_per_block": 1}
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        out, _ = run(path, name)
        iq.append(raw_iq(out, pulses=1, samples=LONG_WINDOW_SAMPLES))
    planned_iq, unplanned_iq = iq
    assert np.count_nonzero(np.abs(unplanned_iq) > 0) > 0
    assert np.array_equal(planned_iq, unplanned_iq)


def test_long_block_moving_platform_runs():
    """An airborne-like block of 512 windows: only the windows that read a source count.

    PRF 2 kHz, 400 us look-back (each window hears only its own pulse), platform moving
    at 200 m/s toward an annulus that reaches past the cull edge (about 59.9 km). Over
    the block the receiver moves 51 m; judged against every window of the block, patches
    just inside the edge would be refused. The run succeeds, and its IQ equals that of
    the annulus cut at the first row's edge with culling off.
    """
    lookback, support_end, step, samples = 4.0e-4, 13 * CHIP_S, CHIP_S, 64
    timing = {
        "timing": {
            "mode": "fixed_prf",
            "pulse_count": 512,
            "start_time_s": 0.0,
            "prf_hz": 2000.0,
            "fill_count": 1,
            "lookback_s": lookback,
        },
        "transmission_ids": list(range(1, 514)),
        "sample_count": samples,
        "axis0": 0.0,
    }
    speed = 200.0
    margin = 2 * step + (speed * (lookback + samples * step) + 10.0) / C
    cut_m = math.sqrt((C * (lookback - support_end - margin) / 2) ** 2 - HEIGHT_M**2)
    region = {
        "shape": {
            "annulus": {"center_m": [0, 0], "range_m": [59800, 60100], "azimuth_deg": [-0.5, 0.5]}
        },
        "terrain": {"gamma_db": -10},
        "distribution": {"family": "rayleigh"},
        "patch_spacing_m": 10,
        "seed": 8,
    }
    # A near region inside every gate gives the compared signal its content.
    near = {
        "shape": {"annulus": {"center_m": [0, 0], "range_m": [40, 90], "azimuth_deg": [-30, 30]}},
        "terrain": {"gamma_db": -10},
        "distribution": {"family": "rayleigh"},
        "patch_spacing_m": 2,
        "seed": 9,
    }
    results = []
    for name, shape_max, params in (
        ("history-long-hull", 60100, None),
        ("history-long-unbounded", cut_m, {"receive_span": "unbounded"}),
    ):
        current = copy.deepcopy(region)
        current["shape"]["annulus"]["range_m"] = [59800, shape_max]
        document, path = derived(
            name, ["clutter"], regions=(current, near), clutter_params=params, timing=timing
        )
        platform = document["models"]["platform"]["params"]
        platform["velocity_m_s"] = [speed, 0.0, 0.0]
        platform["reference_epoch_gps_ns"] = 1400000000000000000
        document["execution"]["blocks"][0].update({"window_count": 512})
        document["stages"]["pd_output"]["params"]["max_frame_bytes"] = 1 << 22
        # History work counts every source against every window: an allowance, not memory.
        document["execution"]["work_limits"] = {
            "max_carriers": 1 << 40,
            "max_paths": 1 << 50,
            "max_bytes": 1 << 50,
        }
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        out, _ = run(path, name)
        results.append(raw_iq(out, pulses=512, samples=samples))
    hull, unbounded = results
    scale = np.max(np.abs(unbounded))
    error = np.max(np.abs(hull - unbounded))
    print(f"cut {cut_m:.3f} m; max |hull - unbounded| = {error:.3e} of {scale:.3e}")
    assert scale > 0
    assert error <= 1e-6 * scale


def test_last_block_violation_publishes_no_manifest():
    """A look-back violation found only after the last block drains fails the run.

    A point target receding at 2e5 m/s crosses the look-back range only during the
    second (last) block. The block writer must not publish manifest.json.
    """
    lookback, support_end = 2.5e-5, 13 * CHIP_S
    limit_m = math.sqrt((C * (lookback - support_end) / 2) ** 2 - HEIGHT_M**2)
    target = {
        "id": 9,
        "position_m": [limit_m - 10.0, 0.0, 0.0],
        "velocity_m_s": [2.0e5, 0.0, 0.0],
        "rcs_sqm": 1.0,
        "fluctuation_model": "swerling_0",
    }
    timing = {**HISTORY_TIMING, "axis0": 0.0}
    document, path = derived("history-last-block", ["pd_points"], timing=timing)
    document["models"]["scene"]["params"]["targets"] = [target]
    document["models"]["scene"]["params"]["epoch_gps_ns"] = 1400000000000000000
    template = document["execution"]["blocks"][0]
    document["execution"]["blocks"] = [
        {**template, "block_index": 0, "window_begin": 0, "window_count": 4},
        {**template, "block_index": 1, "window_begin": 4, "window_count": 4},
    ]
    document["stages"]["write"] = {
        "type": "curf.simulation.io.block_writer",
        "params": {"output_dir": "/REPLACE/raw", "overwrite": False},
        "models": {"waveform": "pd_waveform", "timeline": "pd_timing"},
    }
    document["flows"] += [
        ["pd_schedule.pulse", "write.pulse"],
        ["pd_scatter.carrier", "write.carrier"],
        ["pd_receive.signal", "write.signal"],
    ]
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    out, code = run(path, "history-last-block", expect_success=False)
    stderr = (out / "stderr.log").read_text()
    print(stderr[-600:])
    assert code != 0
    assert "PD look-back must cover propagation delay and full pulse duration" in stderr
    partial = sorted(out.glob("out*/**/manifest.partial"))
    assert partial, "the block writer opened no raw directory"
    assert not sorted(out.glob("out*/**/manifest.json"))
    assert '"complete":false' in partial[0].read_text()


def test_auto_spacing_count():
    """Auto spacing c / (2 B): the over-limit refusal names the Python count at that spacing."""
    region = {k: v for k, v in CLUTTER.items() if k != "patch_spacing_m"}
    _, path = derived(
        "clutter-auto-spacing", ["clutter"], regions=(region,), clutter_params={"max_patches": 1}
    )
    out, code = run(path, "clutter-auto-spacing", expect_success=False)
    assert code != 0
    stderr = (out / "stderr.log").read_text()
    x, _ = grid(region, C / (2 * 1e8))
    expected = f"patch count {len(x)} brings the total to {len(x)}, above max_patches 1"
    print(stderr[-600:])
    assert "$.models.clutter.params.regions[0]" in stderr
    assert expected in stderr


@pytest.mark.parametrize(
    "case",
    ["bowtie", "band", "over-limit", "truth-without-provider"],
)
def test_composition_refusals(case):
    """Composition refusals carry the model-relative $.models.clutter.params paths."""
    regions, params, expected, carrier = (CLUTTER,), None, None, CARRIER_HZ
    if case == "bowtie":
        regions = ({**CLUTTER, "shape": {"polygon": [[100, 0], [200, 100], [200, 0], [100, 100]]}},)
        expected = "$.models.clutter.params.regions[0].shape.polygon"
    elif case == "band":
        regions = ({**CLUTTER, "terrain": {"preset": "urban"}},)
        carrier, expected = 77.0e9, "$.models.clutter.params.regions[0].terrain"
    elif case == "over-limit":
        small = {**CLUTTER, "shape": {"polygon": [[100, 0], [140, 0], [140, 40], [100, 40]]}}
        regions, params = (small, small), {"max_patches": 150}
        expected = "$.models.clutter.params.regions[1]"
    else:
        expected = "truth is enabled but no bound mechanism provides truth"
    document, path = derived(
        f"clutter-refuse-{case}", ["clutter"], regions=regions, clutter_params=params
    )
    document["models"]["pd_timing"]["params"]["carrier_hz"] = carrier
    if case == "truth-without-provider":
        document["execution"]["truth_enabled"] = True
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    out, code = run(path, f"clutter-refuse-{case}", expect_success=False)
    stderr = (out / "stderr.log").read_text()
    print(stderr[-600:])
    assert code != 0
    assert expected in stderr


def test_field_storage_is_planned():
    """The field's device storage is the clutter model's resident row of the memory plan.

    With a memory plan, exactly one model contribution holds at
    least the field's bytes (24 per patch plus the region data) and at most that plus the
    pool's rounding, and the planned device storage fits the budget.
    """
    document, path = derived("clutter-storage", ["clutter"])
    document["execution"]["memory_plan"] = {"pulses_per_block": PULSES, "maximum_windows": PULSES}
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    out, _ = run(path, "clutter-storage", arguments=["--memory-plan"])
    (line,) = [
        text for text in (out / "stderr.log").read_text().splitlines() if '"memory_plan"' in text
    ]
    plan = json.loads(line)["memory_plan"]
    patches = grid(CLUTTER, CLUTTER["patch_spacing_m"])[0].size
    field = 24 * patches
    rows = [
        row
        for row in plan["contributions"]
        if row["model"] is not None and row["resident_device"] >= field
    ]
    print(
        f"{patches} patches, field >= {field} B; clutter row {rows}; "
        f"device required {plan['device_required']}, reserved {plan['device_reserved']}, "
        f"budget {plan['device_budget']}"
    )
    assert len(rows) == 1
    assert rows[0]["resident_device"] <= field + FIELD_SLACK_BYTES
    assert plan["device_reserved"] <= plan["device_required"] <= plan["device_budget"]


# ---------------------------------------------------------------------------
# FMCW with time-division transmit antennas
# ---------------------------------------------------------------------------

FMCW_CLUTTER = ROOT / "examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml"
# Two transmit antennas a few wavelengths apart at 77 GHz (lambda = 3.9 mm), and two
# receive elements half a wavelength apart.
TDM_TX_OFFSETS_M = [[0.01, -0.004, 0.0], [0.03, 0.0078, -0.01]]
TDM_RX_OFFSETS_M = [[0.0, 0.0, 0.0], [0.0, 0.0019467042727272727, 0.0]]
TDM_SEQUENCE = [0, 1, 1, 0]
TDM_RAMPS = 8


def fmcw_clutter_run(name, tx_offsets, sequence, ddm=None):
    """The FMCW ground-clutter scenario with an array; returns raw IQ [element, ramp, ADC].

    Clutter only (no point targets), a static platform, the receiver noise off
    and TDM_RAMPS ramps. `sequence` None leaves radar.ramp.tx_sequence unset
    (one transmit antenna).
    """
    scenario = pipeline.load_yaml(FMCW_CLUTTER)
    scenario["scene"]["targets"] = []
    assert scenario["clutter"]["regions"][0]["wind_mps"] == "off"  # a static scene
    assert set(scenario["platform"]) == {"position_m"}  # at rest
    radar = scenario["radar"]
    radar["pulses"] = TDM_RAMPS
    del radar["receiver"]
    radar["array"] = {"rx_offsets_body_m": TDM_RX_OFFSETS_M, "tx_offsets_body_m": tx_offsets}
    if sequence is not None:
        radar["ramp"]["tx_sequence"] = sequence
    if ddm is not None:
        radar["ramp"]["ddm"] = ddm
    directory = pipeline.fresh_directory(FMCW_CLUTTER, "physics", f"{name}-config")
    path = directory / "scenario.yaml"
    path.write_text(yaml.safe_dump(scenario, sort_keys=False))
    runner, plugins = _runner_and_plugins()
    out = pipeline.fresh_directory(FMCW_CLUTTER, "physics", name)
    code = pipeline.run(runner, plugins, path, out, [f"output.dir={out}/out0"])
    pipeline.finished(code, out, name)
    data, _ = pipeline.signal_block(out / "out0" / "raw")
    assert data.shape == (len(TDM_RX_OFFSETS_M), TDM_RAMPS, int(radar["samples"]))
    if ddm is not None:
        raw = out / "out0" / "raw"
        frame = pipeline.writer_frame(raw)
        metadata = json.loads((raw / frame["ddm_metadata"]).read_text())
        np.testing.assert_array_equal(metadata["tx_offsets_body_m"], tx_offsets)
        np.testing.assert_array_equal(metadata["rx_offsets_body_m"], TDM_RX_OFFSETS_M)
        assert metadata["num_tx"] == len(tx_offsets) and metadata["ramps"] == TDM_RAMPS
        assert metadata["ramps_per_code"] == 1 and metadata["native_code_phase_sign"] == -1
        if "doppler_offsets" in ddm:
            assert metadata["mode"] == "linear"
            assert metadata["doppler_offsets"] == ddm["doppler_offsets"]
            assert metadata["initial_phase_rad"] == ddm["initial_phase_rad"]
        else:
            assert metadata["mode"] == "nonlinear"
            table = metadata["phase_codes_rad"]
            assert table["shape"] == [len(tx_offsets), TDM_RAMPS]
            np.testing.assert_array_equal(
                np.fromfile(raw / table["file"], dtype=table["dtype"]), ddm["phase_codes_rad"]
            )
    return data


def test_fmcw_tdm_ramps_match_single_antenna_runs():
    """Each ramp of a TDM run is that ramp of a run transmitting from its antenna only.

    With a static platform and scene, the clutter echo of ramp k depends on
    the transmit position of ramp k alone. So the time-division run
    (two transmit antennas in the order TDM_SEQUENCE) must reproduce, ramp by
    ramp, the single-antenna run whose transmit offset is that ramp's antenna.
    """
    tdm = fmcw_clutter_run("fmcw-tdm-clutter", TDM_TX_OFFSETS_M, TDM_SEQUENCE)
    single = [
        fmcw_clutter_run(f"fmcw-tdm-clutter-antenna{antenna}", [offset], None)
        for antenna, offset in enumerate(TDM_TX_OFFSETS_M)
    ]
    peak = np.max(np.abs(tdm))
    assert peak > 0
    # The antennas give different signals, so matching the wrong one would fail.
    assert np.max(np.abs(single[0] - single[1])) > 1e-2 * peak
    for ramp in range(TDM_RAMPS):
        antenna = TDM_SEQUENCE[ramp % len(TDM_SEQUENCE)]
        np.testing.assert_array_equal(
            tdm[:, ramp, :], single[antenna][:, ramp, :], err_msg=f"ramp {ramp}"
        )


@pytest.mark.parametrize("nonlinear", [False, True])
def test_fmcw_ddm_land_clutter_is_the_coded_sum_of_single_antenna_runs(nonlinear):
    """The scenario sums the two coded clutter fields with independent TX geometry."""
    ramps = np.arange(TDM_RAMPS)
    if nonlinear:
        phase = -np.pi * np.array([1.0, 3.0])[:, None] * ramps**2 / TDM_RAMPS
        ddm = {"num_tx": 2, "phase_codes_rad": phase.ravel().tolist()}
    else:
        ddm = {"num_tx": 2, "doppler_offsets": [0.0, 0.5], "initial_phase_rad": [0.2, -0.4]}
        phase = (
            np.array(ddm["initial_phase_rad"])[:, None]
            + 2 * np.pi * np.array(ddm["doppler_offsets"])[:, None] * ramps
        )
    name = "fmcw-ddm-clutter-nonlinear" if nonlinear else "fmcw-ddm-clutter-linear"
    data = fmcw_clutter_run(name, TDM_TX_OFFSETS_M, None, ddm)
    single = [
        fmcw_clutter_run(f"{name}-antenna{antenna}", [offset], None)
        for antenna, offset in enumerate(TDM_TX_OFFSETS_M)
    ]
    expected = sum(
        samples * np.exp(-1j * phase[tx])[None, :, None] for tx, samples in enumerate(single)
    )
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(data, expected, rtol=0, atol=peak * 2e-6)


def test_fmcw_ddm_triangle_capture_across_one_ramp_blocks():
    """Capture refers to a shared pair-cadence sidecar for every single-ramp block."""
    scenario = pipeline.load_yaml(FMCW_CLUTTER)
    scenario.pop("clutter")
    radar = scenario["radar"]
    radar.update(pulses=4, first_window=9, prf_hz=40000)  # pairs every 2 / prf_hz = 50 us
    radar["ramp"].update(
        sweep="triangle",
        slope_hz_per_s=3.0e12,
        author_sample_rate_hz=2.0e8,
        ddm={"num_tx": 1, "doppler_offsets": [0.25]},
    )
    scenario["execution"] = {"pulses_per_block": 1}
    name = "fmcw-ddm-triangle-ramp-capture"
    directory = pipeline.fresh_directory(FMCW_CLUTTER, "physics", f"{name}-config")
    path = directory / "scenario.yaml"
    path.write_text(yaml.safe_dump(scenario, sort_keys=False))
    runner, plugins = _runner_and_plugins()
    out = pipeline.fresh_directory(FMCW_CLUTTER, "physics", name)
    code = pipeline.run(runner, plugins, path, out, [f"output.dir={out}/out0"])
    pipeline.finished(code, out, name)

    raw = out / "out0" / "raw"
    frames = pipeline.writer_frames(raw)
    assert len(frames) == 4
    assert {frame["ddm_metadata"] for frame in frames} == {"ddm-collection.json"}
    metadata = json.loads((raw / frames[0]["ddm_metadata"]).read_text())
    assert metadata["mode"] == "linear" and metadata["doppler_offsets"] == [0.25]
    assert metadata["num_tx"] == 1 and metadata["first_ramp_id"] == 9
    assert metadata["ramps"] == 4 and metadata["ramps_per_code"] == 2
    assert metadata["initial_phase_rad"] == []
    assert metadata["tx_offsets_body_m"] == metadata["rx_offsets_body_m"] == [[0, 0, 0]]


def fmcw_ddm_points_pipeline(tmp_path, num_tx):
    """Expand a four-ramp point scene to exercise the direct pipeline contracts."""
    scenario = pipeline.load_yaml(FMCW_CLUTTER)
    scenario.pop("clutter")
    scenario["scene"]["targets"] = [
        {"id": 1, "position_m": [15, 0, 0.5], "rcs_sqm": 4, "fluctuation": "swerling_2"},
        {"id": 2, "position_m": [30, 2, 0.5], "rcs_sqm": 6, "fluctuation": "swerling_4"},
    ]
    radar = scenario["radar"]
    radar.update(pulses=4, first_window=9)
    radar.pop("receiver")
    radar["array"] = {
        "tx_offsets_body_m": TDM_TX_OFFSETS_M[:num_tx],
        "rx_offsets_body_m": [[0, 0, 0]],
    }
    radar["ramp"]["ddm"] = {"num_tx": num_tx, "doppler_offsets": [0, 0.5][:num_tx]}
    source = tmp_path / f"points-{num_tx}.yaml"
    source.write_text(yaml.safe_dump(scenario, sort_keys=False))
    expanded = tmp_path / f"points-{num_tx}-expanded.yaml"
    out = tmp_path / f"expand-{num_tx}"
    out.mkdir()
    runner, plugins = _runner_and_plugins()
    code = pipeline.run(runner, plugins, source, out, arguments=["--expand", str(expanded)])
    pipeline.finished(code, out, "expand DDM point pipeline")
    doc = pipeline.load_yaml(expanded)
    doc["stages"]["raw"]["params"]["output_dir"] = "/REPLACE_WITH_FRESH_OUTPUT_PATH/raw"
    return doc


def test_fmcw_ddm_ramp_swerling_truth_matches_single_tx(tmp_path):
    """Compare captured Swerling 2/4 truth at identical ramp IDs across TX counts."""
    truth = []
    for num_tx in (1, 2):
        doc = fmcw_ddm_points_pipeline(tmp_path, num_tx)
        doc["execution"]["truth_enabled"] = True
        doc["stages"]["write"] = {
            "type": "curf.simulation.io.block_writer",
            "models": {"waveform": "waveform", "timeline": "timeline"},
            "params": {"output_dir": "/REPLACE_WITH_FRESH_OUTPUT_PATH/raw"},
        }
        doc["flows"] += [
            ["schedule.pulse", "write.pulse"],
            ["scatter.carrier", "write.carrier"],
            ["receive.signal", "write.signal"],
            ["scatter.truth", "write.truth"],
        ]
        source = tmp_path / f"truth-{num_tx}.yaml"
        source.write_text(yaml.safe_dump(doc, sort_keys=False))
        out = tmp_path / f"truth-{num_tx}"
        out.mkdir()
        runner, plugins = _runner_and_plugins()
        code = pipeline.run(runner, plugins, source, out)
        pipeline.finished(code, out, "capture DDM point truth")
        (record,) = out.glob("out*/block-*-truth-point_targets_rcs_sqm.*")
        truth.append(pipeline.tensor(record).reshape(4, 2))
    np.testing.assert_array_equal(*truth)
    assert np.all(np.ptp(truth[0], axis=0) > 0)


def test_fmcw_ddm_ramp_work_limit_counts_all_carrier_batches(tmp_path):
    """Each batch fits alone, but both batches together exceed the propagation path limit."""
    doc = fmcw_ddm_points_pipeline(tmp_path, 2)
    doc["flows"].append(["scatter.carrier", "synthesize.carrier_1"])
    doc["execution"]["work_limits"]["max_paths"] = 16
    source = tmp_path / "work-limit.yaml"
    source.write_text(yaml.safe_dump(doc, sort_keys=False))
    out = tmp_path / "work-limit"
    out.mkdir()
    runner, plugins = _runner_and_plugins()
    code = pipeline.run(runner, plugins, source, out)
    assert code != 0
    stderr = (out / "stderr.log").read_text()
    assert "needs 32 carriers, 32 paths" in stderr and "paths above max_paths" in stderr, stderr
