# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ncu results by block and kernel group (M3 and the item shares).

The ncu run writes one CSV row per kernel launch (--page raw --csv --print-units base) with
gpu__time_duration.sum and sm__cycles_elapsed.avg.per_second. Launches are in profiling order;
with blocks_in_flight 1 and ncu's serialization this is the launch order.

- Blocks: block k starts at the k-th run of schedule-stage kernels (cache_row, cache_array).
  The launches before block 0 are the setup phase.
- Groups: by kernel name, with OptiX ray launches, cub and thrust kernels and OptiX internal
  builds placed by their context (the previous named kernel), and blockage refinement found
  by the state of the SBR pass (select_kernel ... summed_kernel; the first mixed-cell
  compaction starts the refinement). Every distinct kernel name with its group goes to
  benchmark.json, so the map can be checked.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DURATION = "gpu__time_duration.sum"
CLOCK = "sm__cycles_elapsed.avg.per_second"
METRICS = f"{DURATION},{CLOCK}"

UNIT_SCALE = {
    "nsecond": 1e-9, "ns": 1e-9, "usecond": 1e-6, "us": 1e-6, "msecond": 1e-3, "ms": 1e-3,
    "second": 1.0, "s": 1.0,
    "cycle/second": 1.0, "cycle/usecond": 1e6, "cycle/nsecond": 1e9, "cycle/msecond": 1e3,
    "hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9,
}

# Groups inside the ship-sea boundary and outside it.
INSIDE = ("sbr_eval", "sbr_refine", "po_tiles", "path_carriers", "as_build", "surface_patch",
          "discovery", "seakeeping", "clutter_hull")
OUTSIDE = ("synthesis", "receive", "ocean_sampling", "clutter", "schedule", "waveform", "sar_image",
           "other", "unmapped")

SCHEDULE = {"cache_row", "cache_array"}
SBR_EVAL = {"count_kernel", "select_kernel", "cell_kernel", "classify_kernel", "summed_kernel",
            "accumulate_kernel", "finalize_kernel", "unused_slots_kernel", "reset_summaries_kernel"}
SBR_REFINE = {"expand_kernel", "combine_kernel"}
DISCOVERY = {"grid_samples_kernel", "seed_samples_kernel", "refinement_samples_kernel",
             "split_cells_kernel", "boundary_cells_kernel", "emit_prefixes_kernel",
             "launch_rays_kernel", "reflect_rays_kernel", "directions_kernel", "nearest_kernel"}
PO_TILES = {"po_tile_requests_kernel", "pose_shadow_rays_kernel", "triangle_po_amplitudes_kernel",
            "po_tile_rows_kernel", "diffuse_rows_kernel", "diffuse_backscatter_kernel",
            "equivalent_point_rows_kernel"}
PATH_CARRIERS = {"scene_path_rows_kernel", "sbr_path_rows_kernel"}
SURFACE_BUILD = {"surface_vertices_kernel", "surface_indices_kernel"}
# In curf::complex_scene; the last two run for a static surface only.
SURFACE_PATCH = {"sample_points_kernel", "row_vertices_kernel", "patch_extent_kernel",
                 "cell_points_kernel"}
CLUTTER_HULL = {"segment_rays_kernel", "reset_crossings_kernel", "advance_crossings_kernel",
                "tally_classes_kernel"}
SEAKEEPING = {"hull_response_kernel", "wave_coefficients_kernel"}
# ocean_surface's wave_sum.cu (the components query); its other kernels have other names.
COMPONENTS = {"grid_kernel", "moments_kernel", "sample_kernel"}
RECEIVE = {"blank_kernel", "correction_kernel", "dc_kernel", "gain_kernel", "gate_kernel",
           "iq_kernel", "phase_kernel", "thermal_kernel"}
SYNTHESIS = {"sum_kernel", "sum_rows", "fd_recurrence", "td_recurrence", "add_kernel",
             "direct_kernel", "fd_finish", "history_bound_kernel", "history_check_kernel",
             "prepare_carriers", "td_bin_keys", "td_bin_offsets", "td_finish",
             "direct_direction_kernel", "direct_gain_kernel", "direction_kernel",
             "projection_kernel", "points_kernel", "truth_kernel", "field_kernel", "loss_kernel"}
WAVEFORM = {"fmcw_phase_kernel", "grid_frequency_kernel", "scale_kernel", "spectrum_kernel",
            "uniform_spectrum_kernel", "sample_kernel"}
SAR_IMAGE = {"refocus", "compress_rows", "center_profile", "pack_range_history",
             "center_range_profiles", "backproject_anchored", "backproject",
             "map_zoh", "pack_spectrum_rows"}
# OptiX ray launches and acceleration-structure builds, as ncu 2025.3 names them
# (optixLaunch; optixAccelBuild and optixAccelCompact, refits included).
RAYGEN = re.compile(r"raygen|optixLaunch", re.IGNORECASE)
OPTIX_BUILD = re.compile(r"optixAccel")
# ncu drops the outer namespaces (curf::, cub::CUB_..._NS::), so library kernels show as
# merge_sort::, scan::, select:: and so on.
LIBRARY = re.compile(r"^(void )?(cub|thrust|merge_sort|scan|select|reduce|transform|for_each|core|radix_sort|"
                     r"histogram|segmented_sort|detail)::")
FFT = re.compile(r"(?i)fft")  # cuFFT kernels: the FFT ocean's evolution
COMPACTION = re.compile(r"DeviceSelect|DeviceCompact|SelectSweep|CompactInit")
# Groups whose context an OptiX launch or a library kernel inherits.
CONTEXT_GROUPS = {"sbr_eval", "sbr_refine", "po_tiles", "discovery", "clutter_hull", "clutter",
                  "synthesis", "ocean_sampling", "seakeeping", "surface_patch"}


@dataclass
class Launch:
    """One profiled kernel launch."""

    index: int
    name: str           # demangled, as ncu prints it
    short: str          # function name without scope, template or parameters
    seconds: float
    sm_hz: float
    group: str = "unmapped"
    block: int = -1     # -1: setup phase


def short_name(name: str) -> str:
    """cell_kernel from curf::complex_scene::sbr_detail::(anon)::cell_kernel<...>(...)."""
    text = name.replace("(anonymous namespace)", "anonymous")
    depth = 0
    out = []
    for ch in text:  # drop template arguments
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(depth - 1, 0)
        elif depth == 0:
            out.append(ch)
    words = "".join(out).split("(")[0].split("::")[-1].split()
    return words[-1] if words else name


def read_csv_text(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as handle:
        return "".join(line for line in handle if line.startswith('"'))


def parse(path: Path) -> list[Launch]:
    """One Launch per kernel row of an ncu --page raw --csv log (==PROF== lines skipped)."""
    rows = list(csv.reader(io.StringIO(read_csv_text(path))))
    if len(rows) < 2:
        return []
    header, units = rows[0], rows[1]
    column = {name: i for i, name in enumerate(header)}
    for needed in ("ID", "Kernel Name", DURATION, CLOCK):
        if needed not in column:
            raise RuntimeError(f"{path}: no column {needed}")

    def value(row, name):
        text = row[column[name]].replace(",", "").strip()
        unit = units[column[name]].strip().lower()
        return float(text) * UNIT_SCALE.get(unit, 1.0) if text else 0.0

    launches = []
    for row in rows[2:]:
        if len(row) != len(header):
            continue
        name = row[column["Kernel Name"]]
        launches.append(Launch(int(row[column["ID"]]), name, short_name(name),
                               value(row, DURATION), value(row, CLOCK)))
    launches.sort(key=lambda launch: launch.index)
    return launches


def named_group(launch: Launch) -> str | None:
    """The group of a kernel known by name; None for one placed by context."""
    name, short = launch.name, launch.short
    # Nsight Compute may trim the shared SAR kernels to the detail:: namespace.
    if short in SAR_IMAGE:
        return "sar_image"
    if LIBRARY.search(name):
        return None
    if short in SCHEDULE:
        return "schedule"
    if any(scope in name for scope in ("complex_scene", "sbr_detail", "trace_detail")):
        if short in CLUTTER_HULL:
            return "clutter_hull"
        if short in SBR_EVAL:
            return "sbr_eval"
        if short in SBR_REFINE:
            return "sbr_refine"
        if short in DISCOVERY:
            return "discovery"
        if short in PO_TILES:
            return "po_tiles"
        if short in PATH_CARRIERS:
            return "path_carriers"
        if short in SURFACE_BUILD:
            return "as_build"
        if short in SURFACE_PATCH:
            return "surface_patch"
        return "other"
    if "sea_clutter" in name:
        return "clutter_hull" if short in CLUTTER_HULL else "clutter"
    if "ocean_surface" in name:
        return "seakeeping" if short in COMPONENTS else "ocean_sampling"
    if short in SEAKEEPING:
        return "seakeeping"
    if short in RECEIVE:
        return "receive"
    if short in SYNTHESIS:
        return "synthesis"
    if short in WAVEFORM:
        return "waveform"
    if "backprojection" in name:
        return "sar_image"
    return None


def classify(launches: list[Launch], expected_blocks: int) -> dict:
    """Assigns every launch its block and group. Returns the block starts found and whether
    they match the expected block count."""
    starts = []
    previous_schedule = False
    for position, launch in enumerate(launches):
        is_schedule = launch.short in SCHEDULE
        if is_schedule and not previous_schedule:
            starts.append(position)
        previous_schedule = is_schedule
    # Loading the plug-ins launches every kernel once (a warm-up, schedule kernels included)
    # before the run: surplus leading starts belong to the setup phase.
    found_starts = len(starts)
    if expected_blocks > 0 and len(starts) > expected_blocks:
        starts = starts[len(starts) - expected_blocks:]
    block = -1
    start_set = {position: k for k, position in enumerate(starts)}
    context = "other"
    refine_state = None  # None | "pass" | "refine"
    for position, launch in enumerate(launches):
        if position in start_set:
            block = start_set[position]
        launch.block = block
        group = named_group(launch)
        short = launch.short
        if group == "sbr_eval" and short == "select_kernel":
            refine_state = "pass"
        elif group == "sbr_eval" and short == "summed_kernel":
            refine_state = None
        elif group == "sbr_refine":
            refine_state = "refine" if refine_state else refine_state
        if group is None:
            if RAYGEN.search(launch.name) or LIBRARY.search(launch.name):
                if refine_state == "pass" and LIBRARY.search(launch.name) and COMPACTION.search(launch.name):
                    refine_state = "refine"
                group = context if context in CONTEXT_GROUPS else "other"
            elif FFT.search(launch.name):
                group = "ocean_sampling"
            elif OPTIX_BUILD.search(launch.name):
                group = "as_build"
            else:
                group = "unmapped"
        if refine_state == "refine" and group in ("sbr_eval", "sbr_refine") and short != "summed_kernel":
            group = "sbr_refine"
        launch.group = group
        if group in CONTEXT_GROUPS:
            context = group
    return {"block_starts": len(starts), "schedule_runs": found_starts,
            "blocks_match": len(starts) == expected_blocks}


def summarize(launches: list[Launch], expected_blocks: int, limit_blocks: int | None = None) -> dict:
    """M3: setup-phase totals and, over blocks 1 .. B-1, the mean GPU time per block in total,
    by group and by kernel; the duration-weighted mean SM clock f_ncu of the evaluate phase.
    limit_blocks (a profile stopped after that many blocks) drops the launches of the
    partial block after them, so M3 is the mean over blocks 1 .. limit_blocks-1."""
    found = classify(launches, expected_blocks)
    blocks = found["block_starts"]
    if limit_blocks is not None:
        launches = [launch for launch in launches if launch.block < limit_blocks]
        blocks = min(blocks, limit_blocks)
        found["profiled_blocks"] = blocks
    steady = [launch for launch in launches if launch.block >= 1]
    setup = [launch for launch in launches if launch.block < 0]
    evaluate = [launch for launch in launches if launch.block >= 0]
    steady_blocks = max(blocks - 1, 1)

    def by(items, key):
        out = defaultdict(lambda: [0, 0.0])
        for launch in items:
            out[key(launch)][0] += 1
            out[key(launch)][1] += launch.seconds
        return out

    def weighted_clock(items):
        total = sum(launch.seconds for launch in items)
        return sum(launch.seconds * launch.sm_hz for launch in items) / total if total else 0.0

    groups = by(steady, lambda launch: launch.group)
    kernels = by(steady, lambda launch: (launch.short, launch.group))
    setup_groups = by(setup, lambda launch: launch.group)
    names = {}
    for launch in launches:
        names.setdefault(launch.name, {"short": launch.short, "group": launch.group, "launches": 0})
        names[launch.name]["launches"] += 1
    per_block_total = [0.0] * blocks
    for launch in evaluate:
        per_block_total[launch.block] += launch.seconds
    return {
        **found,
        "expected_blocks": expected_blocks,
        "launches": len(launches),
        "f_ncu_hz": weighted_clock(evaluate),
        "f_ncu_mean_hz": (sum(launch.sm_hz for launch in evaluate) / len(evaluate)) if evaluate else 0.0,
        "gpu_per_block_s": sum(launch.seconds for launch in steady) / steady_blocks,
        "evaluate_total_s": sum(launch.seconds for launch in evaluate),
        "per_block_total_s": per_block_total,
        "groups_per_block_s": {g: v[1] / steady_blocks for g, v in sorted(groups.items())},
        "kernels": sorted(({"kernel": k[0], "group": k[1], "launches_per_block": v[0] / steady_blocks,
                            "s_per_block": v[1] / steady_blocks} for k, v in kernels.items()),
                          key=lambda row: -row["s_per_block"]),
        "setup_s": sum(launch.seconds for launch in setup),
        "setup_groups_s": {g: v[1] for g, v in sorted(setup_groups.items())},
        "setup_launches_by_group": {g: v[0] for g, v in sorted(setup_groups.items())},
        "names": names,
    }


def launch_counts_per_block(launches: list[Launch], short: str, group: str | None = None) -> float:
    """Mean launches per steady block of one kernel (for the M5 event counts)."""
    blocks = {launch.block for launch in launches if launch.block >= 1}
    count = sum(1 for launch in launches
                if launch.block >= 1 and launch.short == short and (group is None or launch.group == group))
    return count / max(len(blocks), 1)


def steady_count(launches: list[Launch], predicate) -> float:
    """Mean launches per steady block (blocks 1 .. B-1) that satisfy predicate."""
    blocks = {launch.block for launch in launches if launch.block >= 1}
    return sum(1 for launch in launches if launch.block >= 1 and predicate(launch)) / max(len(blocks), 1)


def full_summary(launches: list[Launch], expected_blocks: int, limit_blocks: int | None = None) -> dict:
    """summarize() plus the per-block events of the M5 enumeration."""
    summary = summarize(launches, expected_blocks, limit_blocks)
    if limit_blocks is not None:
        launches = [launch for launch in launches if launch.block < limit_blocks]
    summary["events"] = {
        "passes": launch_counts_per_block(launches, "select_kernel"),
        "refinement_groups": launch_counts_per_block(launches, "expand_kernel"),
        "compactions": steady_count(launches, lambda launch: launch.group == "sbr_refine"
                                    and "Init" in launch.name and COMPACTION.search(launch.name)),
        "ray_launches": steady_count(launches, lambda launch: RAYGEN.search(launch.name)
                                     and launch.group in ("sbr_eval", "sbr_refine", "po_tiles")),
        "hull_ray_launches": steady_count(launches, lambda launch: RAYGEN.search(launch.name)
                                          and launch.group == "clutter_hull"),
    }
    return summary


def save(launches: list[Launch], path: Path) -> None:
    names = sorted({launch.name for launch in launches})
    index = {name: i for i, name in enumerate(names)}
    np.savez_compressed(path, names=np.array(names, dtype=object),
                        name_index=np.array([index[launch.name] for launch in launches], dtype=np.int32),
                        seconds=np.array([launch.seconds for launch in launches]),
                        sm_hz=np.array([launch.sm_hz for launch in launches], dtype=np.float32))


def load(path: Path) -> list[Launch]:
    with np.load(path, allow_pickle=True) as data:
        names = [str(name) for name in data["names"]]
        return [Launch(i, names[k], short_name(names[k]), float(t), float(f))
                for i, (k, t, f) in enumerate(zip(data["name_index"], data["seconds"], data["sm_hz"], strict=True))]
