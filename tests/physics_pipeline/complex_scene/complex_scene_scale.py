# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scale collection and the boat mesh of the complex-scene checks.

The boat is the tug, the small ship mesh of the complex-scene checks. This module holds the coarse
spotlight FD collection the mesh checks image it with, the OBJ reader and tile counts, the
declared memory budgets, the scale case, and runs measured for per-block wall time and peak
device memory.
"""

import functools
import json
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import conftest  # runner and plug-in discovery, Run
import curf_pipeline  # on sys.path via conftest
import numpy as np
import test_sar  # target placement, grid and readers of the SAR checks
from complex_scene_variants import ROOT, VARIANT_DIRECTORY, C, rotation_matrix

# The boat is the tug, which is in the repository (examples/simulation/assets/boat).
BOAT_OBJ_PATH = "examples/simulation/assets/boat/boat.obj"  # from the repository root
BOAT_OBJ = ROOT / BOAT_OBJ_PATH
# The "metal" entry of this catalog is a perfect conductor by name.
METAL_CATALOG = "tests/data/complex_scene/materials.json"

# The scale collection: test_sar's FD spotlight geometry (SRP (0, 1000, 0), platform on the
# scene x axis at y = z = 0, 8 pulses at 3 kHz, 33 frequencies, rectangular windows) with a
# slower platform and a finer frequency step, so one image is unambiguous over the boat:
# - cross range: pulse spacing d = v / PRF = 1/3 m, unambiguous lambda R / (2 d) = 45.0 m,
#   resolution (8-pulse discrete -3 dB width) 5.0 m;
# - range: step 0.8 MHz, unambiguous c / (2 df) = 187.4 m, resolution 5.03 m.
SCALE_SPEED_MPS = 1000.0
SCALE_STEP_HZ = 0.8e6
SCALE_FIRST_HZ = 1.0e10 - 16 * SCALE_STEP_HZ  # the 17th of 33 frequencies is the 10 GHz carrier
SRP_M = np.array([0.0, 1000.0, 0.0])
SCALE_PIXEL_M = 1.0
SCALE_GRID_SHAPE = (160, 43)  # (ny, nx): 159 m of range, 42 m of cross range
SCALE_GRID_ORIGIN_M = (-21.0, 945.0, 0.0)
SCALE_TX_PER_BLOCK = 2  # the canonical 4 blocks of 2 pulses
SCALE_PULSES = 8

# Bow (mesh +x) toward the radar (scene -y): a -90 deg turn about scene +z, mesh +z up.
BOW_TOWARD_RADAR = (math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5))
# <= a quarter of the 5.0 m resolution, and no edge of the boat (or of any bisected tile)
# lies within 1e-9 relative of it, so the tile count does not depend on rounding.
SCALE_MAX_TILE_M = 1.17
SCALE_POLARIZATION = "hh"

# SBR. Discovery runs once at the 3 default anchors: the grid with refinement_levels
# 2 (at most 4^2 = 16 rays per launch node), one facet seed per triangle, and the receiver's
# launches reversed. The candidate union is not bounded per row by the grid, so the
# slot counts below are generous powers of two; prepare refuses a union that exceeds them.
RAYS_PER_LAUNCH_NODE = 16
SBR_REFINEMENT_LEVELS = 2
BOAT_LAUNCH_NODES = 4096
BOAT_MAX_PATHS_PER_ROW = RAYS_PER_LAUNCH_NODE * BOAT_LAUNCH_NODES
SCALE_MAX_BOUNCES = 2

WRITER_FILE_LIMIT_BYTES = 64 << 20  # the canonical curf.simulation.io.block_writer file_limit_bytes

# Image checks.
ENERGY_FRACTION_MINIMUM = 0.8  # of the grid's image energy, inside the footprint +- 1 cell

# TOA support of the spotlight timeline: residual delay within +-1 us, +-149.9 m of range.
TOA_HALF_RANGE_M = C * 1e-6 / 2
TOA_INSIDE_RESIDUAL_M = 90.0  # boat center; sphere edge <= 143.5 m for any centroid sphere
TOA_STRADDLE_RESIDUAL_M = 150.0  # boat center on the support edge: its far half is outside

# Declared-budget allowances (upper estimates per item, not measurements; the planner's own
# requirement is recorded and must fit inside the declared budget).
CARRIER_ROW_BYTES = 24 + 12 + 8  # entry_pos f64 x 3, velocity f32 x 3, amplitude c64, per row
CARRIER_LABEL_BYTES = 8 + 2 + 1  # instance_id, class_id, bounce_order, per column
SLOT_ALLOWANCE = 4  # carrier copies in flight (blocks_in_flight 1 plus queues)
TILE_DEVICE_BYTES = 768  # tile template <= 256 B and GAS share <= 512 B per tile
CHUNK_ENTRY_BYTES = 256  # per (row, tile) entry of one device chunk
PATH_SLOT_BYTES = 256  # per (row, path slot)
SYNTHESIS_ENTRY_BYTES = 64  # per (row, carrier) of synthesis work
PIPELINE_DEVICE_BYTES = 32 << 20  # the canonical FD pipeline's own device budget
PIPELINE_HOST_BYTES = 8 << 20
SBR_HOST_BYTES = 4 << 30  # host allowance of an SBR run
# SBR device memory beyond the per (row, slot) bytes: the solver's mesh, trace
# pass and candidate arrays, the evaluation's cell pass, and discovery's transient peak,
# as SbrPathSlots::add_allocations declares them.
SBR_PASS_RAYS = 1 << 20
SBR_RAY_HIT_BYTES = 56 + 24
SBR_SEQUENCE_BYTES = 32
SBR_LAUNCH_SAMPLE_BYTES = 16
SBR_LAUNCH_CELL_BYTES = 152
SBR_SURFACE_BYTES = 32
SBR_CELL_BYTES = 64 + 1 + 8
SBR_LEG_BYTES = 56 + 1
SBR_CELLS_PER_PASS = 1 << 18
SBR_MAXIMUM_REFINEMENT_RAYS = 1 << 26
DEFAULT_CHUNK_ENTRIES = 1 << 20


# ---------------------------------------------------------------------------
# The mesh: OBJ triangles and tiles
# ---------------------------------------------------------------------------


@functools.cache
def obj_triangles(path: str) -> tuple[np.ndarray, tuple[str, ...]]:
    """Triangles [n, 3, 3] (mesh frame, m) and the usemtl label of each, as load_obj reads them.

    Polygons are fan-split from their first vertex; v/vt/vn forms keep the vertex index.
    """
    vertices, faces, labels, label = [], [], [], ""
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(token) for token in line.split()[1:4]])
        elif line.startswith("f "):
            corners = [int(token.split("/")[0]) - 1 for token in line.split()[1:]]
            for k in range(1, len(corners) - 1):
                faces.append([corners[0], corners[k], corners[k + 1]])
                labels.append(label)
        elif line.startswith("usemtl"):
            label = line.split()[1]
    return np.asarray(vertices)[np.asarray(faces)], tuple(labels)


def edge_length_array(triangles: np.ndarray) -> np.ndarray:
    """[n, 3] edge lengths; edge i joins vertex i and vertex i + 1."""
    return np.stack(
        [np.linalg.norm(triangles[:, (i + 1) % 3] - triangles[:, i], axis=1) for i in range(3)],
        axis=1,
    )


def bisected_tile_array_count(triangles: np.ndarray, max_edge_m: float) -> int:
    """bisected_tile_count for many triangles at once (longest-edge midpoint bisection).

    Asserts that no edge, original or split, lies within 1e-9 relative of max_edge_m.
    """
    count, pending = 0, np.asarray(triangles, dtype=float)
    while len(pending):
        lengths = edge_length_array(pending)
        assert not np.any(np.abs(lengths - max_edge_m) <= 1e-9 * max_edge_m), "edge at the limit"
        done = lengths.max(axis=1) <= max_edge_m
        count += int(np.count_nonzero(done))
        pending, lengths = pending[~done], lengths[~done]
        if not len(pending):
            break
        longest = np.argmax(lengths, axis=1)
        rows = np.arange(len(pending))
        start = pending[rows, longest]
        end = pending[rows, (longest + 1) % 3]
        opposite = pending[rows, (longest + 2) % 3]
        middle = 0.5 * (start + end)
        pending = np.concatenate(
            [np.stack([start, middle, opposite], axis=1), np.stack([middle, end, opposite], axis=1)]
        )
    return count


def tile_bound_for(triangles: np.ndarray, max_edge_m: float) -> tuple[int, int]:
    """(bisection tile count, tile bound).

    The bound, which sizes work limits and budgets, is the smaller of the four-way
    midpoint bound (midpoint_split_bound) and the bisection count plus 1 % and 64, a
    margin for another tie-break between equal longest edges.
    """
    count = bisected_tile_array_count(triangles, max_edge_m)
    levels = np.maximum(0, np.ceil(np.log2(edge_length_array(triangles).max(axis=1) / max_edge_m)))
    bound = int(np.sum(4 ** levels.astype(np.int64)))
    return count, min(bound, math.ceil(1.01 * count) + 64)


@dataclass
class ObjGeometry:
    """An OBJ's faces and its tiles under a largest tile edge (mesh frame)."""

    triangles: np.ndarray  # faces [n, 3, 3]
    tile_count: int
    tile_bound: int
    centroid_radius_m: float  # tile-centroid sphere about the bounding-box center
    diameter_m: float  # bounding-box diagonal, >= any chord of the mesh


def obj_geometry(path: Path, max_tile_m: float) -> ObjGeometry:
    """The OBJ's faces and their tiles with edges of at most max_tile_m."""
    triangles, _ = obj_triangles(str(path))
    count, bound = tile_bound_for(triangles, max_tile_m)
    corners = triangles.reshape(-1, 3)
    low, high = corners.min(axis=0), corners.max(axis=0)
    centroids = triangles.mean(axis=1)  # every tile centroid lies inside its parent triangle
    radius_m = float(np.max(np.linalg.norm(centroids - 0.5 * (low + high), axis=1)))
    diameter_m = float(np.linalg.norm(high - low))
    return ObjGeometry(triangles, count, bound, radius_m, diameter_m)


@functools.cache
def boat_geometry(max_tile_m: float = SCALE_MAX_TILE_M) -> ObjGeometry:
    """The tug, every face (one material, a perfect conductor)."""
    return obj_geometry(BOAT_OBJ, max_tile_m)


def posed_points_m(points_mesh: np.ndarray, position_m) -> np.ndarray:
    """Mesh-frame points [..., 3] posed with BOW_TOWARD_RADAR at position_m (scene frame)."""
    return points_mesh @ rotation_matrix(BOW_TOWARD_RADAR).T + np.asarray(position_m, dtype=float)


def image_xy_m(points_m: np.ndarray) -> np.ndarray:
    """Where a scene point focuses on the z = 0 grid: (x, sqrt(y^2 + z^2)).

    The platform track is the scene x axis, so a point and its image must have the same
    range to every point of the track: same x, same distance from the axis.
    """
    points_m = np.asarray(points_m, dtype=float).reshape(-1, 3)
    return np.column_stack([points_m[:, 0], np.hypot(points_m[:, 1], points_m[:, 2])])


# ---------------------------------------------------------------------------
# The scale collection
# ---------------------------------------------------------------------------


def scale_models() -> dict:
    """The canonical FD models the scale collection starts from."""
    models = test_sar.load_models(test_sar.FD)
    assert models["timing"]["params"]["timing"]["pulse_count"] == SCALE_PULSES
    return models


def scale_platform_positions_m() -> np.ndarray:
    """Phase-center position at each pulse with the scale collection's platform speed."""
    models = scale_models()
    start = np.array(models["platform"]["params"]["position_m"], dtype=float)
    return start + np.outer(test_sar.pulse_times_s(models), [SCALE_SPEED_MPS, 0.0, 0.0])


def scale_srp_doppler() -> list[float]:
    """test_sar.srp_doppler with the scale collection's platform speed (the same arithmetic)."""
    models = scale_models()
    rates = []
    for position, srp in zip(
        scale_platform_positions_m(), models["timing"]["params"]["srp_scene_m"], strict=True
    ):
        delta = [float(position[i]) - srp[i] for i in range(3)]
        norm = math.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
        leg = (SCALE_SPEED_MPS * delta[0]) / norm
        rates.append(-(leg + leg) / C + 0.0)
    return rates


def scale_resolution_m() -> tuple[float, float]:
    """(range, cross-range) -3 dB widths of the scale collection (as finest_resolution_m)."""
    models = scale_models()
    timing = models["timing"]["params"]
    samples, pulses = timing["sample_count"], timing["timing"]["pulse_count"]
    range_m = test_sar.half_power_width_cycles(np.ones(samples)) * C / (2 * SCALE_STEP_HZ)
    spacing_m = SCALE_SPEED_MPS / timing["timing"]["prf_hz"]
    mean_range_m = float(np.mean(np.linalg.norm(scale_platform_positions_m() - SRP_M, axis=1)))
    cross_range_m = (
        test_sar.half_power_width_cycles(np.ones(pulses))
        * (C / timing["carrier_hz"])
        * mean_range_m
        / (2 * spacing_m)
    )
    return range_m, cross_range_m


def scale_unambiguous_m() -> tuple[float, float]:
    """(range, cross-range) extents over which the image does not alias: c / 2df, lambda R / 2d."""
    timing = scale_models()["timing"]["params"]
    spacing_m = SCALE_SPEED_MPS / timing["timing"]["prf_hz"]
    mean_range_m = float(np.mean(np.linalg.norm(scale_platform_positions_m() - SRP_M, axis=1)))
    return C / (2 * SCALE_STEP_HZ), (C / timing["carrier_hz"]) * mean_range_m / (2 * spacing_m)


def scale_grid_axes_m() -> tuple[np.ndarray, np.ndarray]:
    """Pixel-center x and y of the scale collection's image grid (scene frame, z = 0)."""
    ny, nx = SCALE_GRID_SHAPE
    return (
        SCALE_GRID_ORIGIN_M[0] + SCALE_PIXEL_M * np.arange(nx),
        SCALE_GRID_ORIGIN_M[1] + SCALE_PIXEL_M * np.arange(ny),
    )


def apply_scale_collection(config: dict) -> None:
    """Platform speed, frequency grid, Doppler and image grid of the scale collection."""
    models, stages = config["models"], config["stages"]
    models["platform"]["params"]["velocity_m_s"] = [SCALE_SPEED_MPS, 0.0, 0.0]
    timing = models["timing"]["params"]
    timing["axis0"] = SCALE_FIRST_HZ
    timing["axis_step"] = SCALE_STEP_HZ
    timing["sar_afdop"] = scale_srp_doppler()

    ny, nx = SCALE_GRID_SHAPE
    process = stages["process"]
    process["params"].update(
        {
            "nx": nx,
            "ny": ny,
            "dx": SCALE_PIXEL_M,
            "dy": SCALE_PIXEL_M,
            "grid_origin_m": list(SCALE_GRID_ORIGIN_M),
            "frequency_window": {"family": "rectangular"},
            "pulse_window": {"family": "rectangular"},
        }
    )
    stages["write"]["params"]["chunk_bytes"] = 65536  # the writer's largest I/O chunk


def round_up(value: int, step: int) -> int:
    """The smallest multiple of step at or above value."""
    return -(-value // step) * step


def sbr_device_bytes(
    triangles: int, path_slots: int, max_bounces: int, launch_nodes: int, refinement_levels: int
) -> int:
    """SBR device bytes beyond the per (row, slot) bytes, as the stage declares them."""
    key = SBR_SEQUENCE_BYTES + 1
    staged = SBR_PASS_RAYS * 2 * (max_bounces - 1)
    solver = (
        3 * triangles * 24  # vertices, at most three per triangle
        + triangles * (12 + SBR_SURFACE_BYTES)
        + SBR_PASS_RAYS * SBR_RAY_HIT_BYTES
        + path_slots * key
    )
    evaluation = SBR_CELLS_PER_PASS * (SBR_CELL_BYTES + (max_bounces + 1) * SBR_LEG_BYTES) + (
        2 << 20
    )
    discovery = (
        SBR_PASS_RAYS * (SBR_LAUNCH_SAMPLE_BYTES + SBR_SEQUENCE_BYTES)
        + staged * key
        + path_slots * key
        + 3 * (path_slots + staged) * key
        + (1 << 20)
    )
    if refinement_levels > 0:
        cells = min(launch_nodes, SBR_MAXIMUM_REFINEMENT_RAYS // 5)
        discovery += launch_nodes * SBR_SEQUENCE_BYTES + 5 * cells * SBR_LAUNCH_CELL_BYTES
    return solver + evaluation + discovery


def declared_budgets(
    tiles: int,
    columns: int,
    tx_per_block: int,
    chunk_entries: int,
    path_slots: int,
    sbr: bool,
    sbr_device: int = 0,
) -> dict:
    """Device, pinned and host budgets from the tile count, carrier columns and slots.

    Device: the canonical pipeline, SLOT_ALLOWANCE copies of the carrier output, tile
    templates and GAS, one chunk's scratch, the path slots and synthesis work, and
    sbr_device (sbr_device_bytes). Pinned: the writer's carrier host copies in
    SLOT_ALLOWANCE slots. Host: the same, or the SBR allowance.
    """
    carrier_bytes = tx_per_block * columns * CARRIER_ROW_BYTES + columns * CARRIER_LABEL_BYTES
    device = (
        PIPELINE_DEVICE_BYTES
        + SLOT_ALLOWANCE * carrier_bytes
        + tiles * TILE_DEVICE_BYTES
        + chunk_entries * CHUNK_ENTRY_BYTES
        + tx_per_block * path_slots * PATH_SLOT_BYTES
        + tx_per_block * columns * SYNTHESIS_ENTRY_BYTES
        + sbr_device
    )
    pinned = PIPELINE_HOST_BYTES + SLOT_ALLOWANCE * carrier_bytes
    return {
        "device": round_up(device, 256 << 20),
        "pinned": round_up(pinned, 64 << 20),
        "host": round_up(max(pinned, SBR_HOST_BYTES if sbr else pinned), 64 << 20),
    }


def set_budgets(variant: dict, budgets: dict) -> None:
    """Write the device, pinned and host budgets; work_limits.max_bytes follows the device."""
    execution = variant["execution"]
    execution["device_budget_bytes"] = budgets["device"]
    execution["pinned_budget_bytes"] = budgets["pinned"]
    execution["host_budget_bytes"] = budgets["host"]
    execution["work_limits"]["max_bytes"] = budgets["device"]


@dataclass(frozen=True)
class ScaleCase:
    """One scale run: mesh, pose, solver and blocks."""

    name: str  # runs and configs are named scale-<name>
    mesh: str  # "boat", the tug
    method: str  # "po" or "sbr"
    max_tile_m: float = SCALE_MAX_TILE_M
    residual_m: float = 0.0  # mesh origin beyond the SRP in range (scene +y)
    tx_per_block: int = SCALE_TX_PER_BLOCK
    chunk_entries: int | None = None  # None leaves max_chunk_entries at its default
    launch_nodes: int | None = None
    expect: str = "run"  # "run" or a refusal pattern

    def geometry(self) -> ObjGeometry:
        """The case's mesh with its tiles."""
        assert self.mesh == "boat", self.mesh
        return boat_geometry(self.max_tile_m)

    def path_slots(self) -> int:
        """max_paths_per_row (0 for po)."""
        return 0 if self.method == "po" else BOAT_MAX_PATHS_PER_ROW

    def carrier_columns(self) -> int:
        """Bound on the stage's derived carrier columns: tile bound plus path slots."""
        return self.geometry().tile_bound + self.path_slots()

    def position_m(self) -> np.ndarray:
        """Mesh origin at the epoch, scene frame."""
        return SRP_M + np.array([0.0, self.residual_m, 0.0])


def write_scale_json(name: str, value: dict) -> str:
    """Write a derived JSON input under the physics output directory; return its path."""
    path = ROOT / VARIANT_DIRECTORY / "scale-inputs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    return str(path)


def sbr_discovery(launch_nodes: int) -> dict:
    """Return the solver's discovery block.

    The block is the grid at launch_nodes with two refinement levels, and the default
    anchors, facet seeds and receiver launches.
    """
    return {"grid": {"launch_nodes": launch_nodes, "refinement_levels": SBR_REFINEMENT_LEVELS}}


# ---------------------------------------------------------------------------
# Measured runs: per-block wall time, the memory plan and peak device memory
# ---------------------------------------------------------------------------


def nvidia_smi(*arguments: str) -> list[str] | None:
    """nvidia-smi CSV rows (no header, no units), or None when it cannot be queried."""
    try:
        result = subprocess.run(
            ["nvidia-smi", *arguments, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def masked_gpu_id() -> str | None:
    """nvidia-smi -i id of logical CUDA device 0 under this process's mask.

    With CUDA_DEVICE_ORDER=PCI_BUS_ID a numeric entry is a PCI-ordered index, which is
    nvidia-smi's own order; a GPU-... entry is a UUID.
    """
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if mask.startswith(("GPU-", "MIG-")):
        return mask
    if mask.isdigit() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        return mask
    return None


class GpuMemorySampler:
    """Samples the masked GPU every 0.1 s while a run is alive.

    Two numbers are kept: the run's own compute-app memory, matched by PID (empty when the
    container's PID namespace hides it), and the device's used memory minus the value
    before launch (valid because ctest runs the GPU tests one at a time).
    """

    def __init__(self):
        self.gpu = masked_gpu_id()
        self.baseline_mib = self.device_used_mib()
        self.peak_process_mib: float | None = None
        self.peak_device_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def device_used_mib(self) -> float | None:
        """Used memory of the whole masked GPU."""
        if self.gpu is None:
            return None
        rows = nvidia_smi("-i", self.gpu, "--query-gpu=memory.used")
        return float(rows[0]) if rows else None

    def process_used_mib(self, pid: int) -> float | None:
        """Memory of the compute app with this PID, if nvidia-smi sees it."""
        if self.gpu is None:
            return None
        rows = nvidia_smi("-i", self.gpu, "--query-compute-apps=pid,used_memory") or []
        used = [float(row.split(",")[1]) for row in rows if row.split(",")[0].strip() == str(pid)]
        return max(used) if used else None

    def start(self, pid: int) -> None:
        """Sample in a background thread until stop()."""

        def sample() -> None:
            while not self._stop.is_set():
                for name, value in (
                    ("peak_process_mib", self.process_used_mib(pid)),
                    ("peak_device_mib", self.device_used_mib()),
                ):
                    if value is not None:
                        setattr(self, name, max(value, getattr(self, name) or 0.0))
                self._stop.wait(0.1)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        """Stop sampling; return the peaks and which one is valid (peak_method)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        delta = None
        if self.peak_device_mib is not None and self.baseline_mib is not None:
            delta = self.peak_device_mib - self.baseline_mib
        method = "pid" if self.peak_process_mib is not None else "device-delta"
        if self.peak_process_mib is None and delta is None:
            method = "unavailable"
        return {
            "nvidia_smi_gpu": self.gpu,
            "peak_method": method,
            "peak_process_mib": self.peak_process_mib,
            "peak_device_delta_mib": delta,
            "baseline_device_mib": self.baseline_mib,
        }


def memory_plan(stderr_text: str) -> dict | None:
    """The {"memory_plan": ...} line curf-run --memory-plan writes to stderr."""
    for line in stderr_text.splitlines():
        if line.startswith('{"memory_plan"'):
            return json.loads(line)["memory_plan"]
    return None


def block_wall_seconds(out: Path, start_s: float) -> list[float]:
    """Per-block wall time from the written files: block b ends with its last file.

    Block 0 includes prepare (mesh load, tiling, GAS build); block b > 0 runs from the end
    of block b - 1 to its own last file, writing included.
    """
    ends: dict[int, float] = {}
    for path in out.glob("out*/block-*"):
        block = int(path.name.split("-")[1])
        ends[block] = max(ends.get(block, 0.0), path.stat().st_mtime_ns * 1e-9)
    seconds, previous = [], start_s
    for block in sorted(ends):
        seconds.append(ends[block] - previous)
        previous = ends[block]
    return seconds


@dataclass
class MeasuredRun:
    """A run's exit code, outputs, diagnostics and measurements.json content."""

    code: int
    run: object  # conftest.Run
    diagnostics: str  # stderr without JSON lines
    measurement: dict


def run_measured(config: str, name: str) -> MeasuredRun:
    """curf_pipeline.run with --memory-plan, timing and GPU memory sampling.

    The output rewrite and plug-in list are curf_pipeline.run's. The
    measurements go to <run>/measurements.json.
    """
    runner, plugins = conftest._runner_and_plugins()
    source = ROOT / config
    out = curf_pipeline.fresh_directory(source, "physics", name)
    counter = iter(range(1000))
    text = curf_pipeline.OUTPUT.sub(
        lambda m: f'{m.group(1)}"{out}/out{next(counter)}"', source.read_text()
    )
    pipeline = out / source.name
    pipeline.write_text(text)
    command = [str(runner), str(pipeline)]
    for plugin in plugins:
        command += ["--plugin", str(plugin)]
    command.append("--memory-plan")

    with (out / "stdout.log").open("w") as stdout, (out / "stderr.log").open("w") as stderr:
        sampler = GpuMemorySampler()
        start_s = time.time()
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=ROOT)
        sampler.start(process.pid)
        code = process.wait()
        wall_s = time.time() - start_s
        gpu = sampler.stop()

    stderr_text = (out / "stderr.log").read_text()
    plan = memory_plan(stderr_text)
    plan_summary = None
    if plan is not None:
        plan_summary = {key: value for key, value in plan.items() if not isinstance(value, list)}
        plan_summary["contributions"] = plan.get("contributions", [])
    measurement = {
        "run": name,
        "command": command,
        "exit_code": code,
        "wall_s": wall_s,
        "block_wall_s": block_wall_seconds(out, start_s),
        "block_0_includes_prepare": True,
        **gpu,
        "memory_plan": plan_summary,
    }
    (out / "measurements.json").write_text(json.dumps(measurement, indent=2) + "\n")
    diagnostics = "\n".join(
        line for line in stderr_text.splitlines() if not line.lstrip().startswith("{")
    )
    return MeasuredRun(code, conftest.Run(out), diagnostics, measurement)


def describe(measured: MeasuredRun) -> str:
    """One line: exit, wall time, per-block times, peak memory and the planned device bytes."""
    m = measured.measurement
    blocks = ", ".join(f"{s:.2f}" for s in m["block_wall_s"])
    plan = m["memory_plan"] or {}
    peak = m["peak_process_mib"] if m["peak_method"] == "pid" else m["peak_device_delta_mib"]
    return (
        f"{m['run']}: exit {m['exit_code']}, wall {m['wall_s']:.2f} s, blocks [{blocks}] s, "
        f"peak device {peak} MiB ({m['peak_method']}), plan device required "
        f"{plan.get('device_required')} / reserved {plan.get('device_reserved')} / budget "
        f"{plan.get('device_budget')} B"
    )


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def run_signal(run) -> np.ndarray:
    """The received signal of every block in order, flat complex128."""
    blocks = run.blocks("signal-data.c64le")
    assert blocks, f"no block-*-signal-data.c64le in {run.directory}"
    return np.concatenate(blocks).astype(np.complex128)


def footprint_box_m(case: ScaleCase) -> np.ndarray:
    """[[x_min, y_min], [x_max, y_max]] where the case's carriers can focus (image_xy_m).

    PO: the posed vertices. SBR adds the order-2 equivalent points e = p + (L/2) u:
    L/2 = (R_1 + |x_1 - x_2| + R_2) / 2 lies between the nearest and
    the farthest vertex range plus half the mesh diameter, and e_x - p_x scales x_2 - p_x
    by (L/2) / R_2 in [1, (R_far + D/2) / R_near].
    """
    geometry = case.geometry()
    vertices_m = posed_points_m(geometry.triangles.reshape(-1, 3), case.position_m())
    xy = image_xy_m(vertices_m)
    box = np.array([xy.min(axis=0), xy.max(axis=0)])
    if case.method == "po":
        return box
    radar_m = scale_platform_positions_m()
    ranges_m = np.linalg.norm(vertices_m[None, :, :] - radar_m[:, None, :], axis=2)
    near_m, far_m = float(ranges_m.min()), float(ranges_m.max()) + geometry.diameter_m / 2
    corners = [
        p_x + scale * (x_m - p_x)
        for p_x in radar_m[:, 0]
        for scale in (1.0, far_m / near_m)
        for x_m in box[:, 0]
    ]
    return np.array([[min(corners), box[0, 1]], [max(corners), far_m]])


def energy_fraction_inside(picture, box_m: np.ndarray, margin_m: tuple[float, float]) -> float:
    """Share of the grid's image energy on pixels inside the box widened by margin_m (x, y)."""
    x_m, y_m = picture.scene_m[..., 0], picture.scene_m[..., 1]
    inside = (
        (x_m >= box_m[0, 0] - margin_m[0])
        & (x_m <= box_m[1, 0] + margin_m[0])
        & (y_m >= box_m[0, 1] - margin_m[1])
        & (y_m <= box_m[1, 1] + margin_m[1])
    )
    energy = picture.magnitude**2
    return float(energy[inside].sum() / energy.sum())
