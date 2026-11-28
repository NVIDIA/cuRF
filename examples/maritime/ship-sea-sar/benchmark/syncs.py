# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M5: host waits in the per-block path, enumerated from the code.

Host waits are stream, event and device synchronizations, synchronous copies, copies to
pageable memory, and cudaMalloc/cudaFree in evaluate. Each entry
names its source, its trigger and whether it runs only with diagnostics. Entries that are not
waits but are worth counting (per-launch stream-ordered allocations, staged pageable
uploads) are listed with waits = 0 so the table shows them.

The count per block is the enumeration evaluated with the case's per-block event counts:
rows and anchors from the M9 diagnostics record, passes, compactions and ray launches from the
ncu kernel list (see event_counts).
"""

from __future__ import annotations

from dataclasses import dataclass

CS = "src/simulator/plugins/complex_scene/"


@dataclass(frozen=True)
class Wait:
    """One host wait (or a listed non-wait) of the per-block path."""

    source: str        # file:line
    call: str          # the API call
    trigger: str       # key of event_counts
    waits: int         # host waits per trigger event (0: listed, not a wait)
    diagnostics_only: bool
    path: str          # scene_sbr | seakeeping | clutter_hull | ocean (outside the boundary)
    note: str = ""


INVENTORY = (
    # scene_sbr: SceneMechanism::evaluate -> SceneCarriers::compute_poses, compute_paths,
    # check_geometry (host), write.
    Wait(CS + "stage/scene_carriers.cpp:501", "cudaEventSynchronize(rows_ready_)", "block", 1, False,
         "scene_sbr", "pinned rows reused once the previous block's uploads read them"),
    Wait(CS + "stage/mesh_carrier_scene.cpp:328", "cudaEventSynchronize(upload_done_)", "mesh", 1, False,
         "scene_sbr", "per mesh: the previous block's pose upload"),
    Wait(CS + "stage/scene_carriers.cpp:589-605", "cudaMemcpyAsync H2D (pinned) x3", "block", 0, False,
         "scene_sbr", "rows, poses, extents; asynchronous"),
    Wait(CS + "stage/surface_patches.cpp:889,895", "cudaMemcpyAsync H2D (pageable, staged)", "sea_sample", 0, False,
         "scene_sbr", "per sampled patch and anchor: patch anchor and key times; staged, no device wait"),
    Wait(CS + "stage/surface_patches.cpp:980-982,883-885", "DeviceBuffer::reserve (cudaMalloc/cudaFree)", "growth", 1,
         False, "scene_sbr", "only when a block needs more sample or vertex memory than any before"),
    Wait(CS + "stage/scene_carriers.cpp:630", "cudaMemcpyAsync H2D (pinned)", "block", 0, False, "scene_sbr",
         "the rows' surface patch records"),
    Wait(CS + "trace/scene_tracer.cpp:575", "cudaEventSynchronize(poses_uploaded)", "block", 1, False,
         "scene_sbr", "set_frames: the previous call's pinned pose upload"),
    Wait(CS + "trace/scene_tracer.cpp:350,352,383", "DeviceBuffer::reserve (cudaMalloc/cudaFree)", "growth", 1,
         False, "scene_sbr", "surface GAS storage when a patch's shape grows"),
    Wait(CS + "trace/scene_tracer.cpp:386", "cudaStreamSynchronize(build_stream)", "growth", 1, False, "scene_sbr",
         "before the surface build scratch grows"),
    Wait(CS + "sbr/scene_sbr.cpp:356,362", "cudaMemcpyAsync H2D (pageable, staged)", "window_change", 0, False,
         "scene_sbr", "the window's candidates and slots; staged"),
    Wait(CS + "sbr/scene_sbr.cpp:367", "cudaStreamSynchronize", "window_change", 1, False, "scene_sbr",
         "use_window: the uploads finish before the host vectors go"),
    Wait(CS + "sbr/evaluate.cu:934-986", "DeviceBuffer::reserve (cudaMalloc/cudaFree)", "growth", 1, False,
         "scene_sbr", "evaluation scratch grown to the largest rows x candidates seen"),
    Wait(CS + "sbr/evaluate.cu:1031", "cudaMemcpyAsync D2H to pageable (cell total)", "evaluate_call", 1, False,
         "scene_sbr", "returns when the copy is done"),
    Wait(CS + "sbr/evaluate.cu:1049", "cudaStreamSynchronize", "evaluate_call", 1, False, "scene_sbr",
         "the cell total and the active entries before the passes"),
    Wait(CS + "sbr/evaluate.cu:801", "cudaMemcpyAsync D2H to pageable (mixed count)", "compaction", 1, False,
         "scene_sbr", "compact_mixed: per pass and per refinement group above the last level (sea only)"),
    Wait(CS + "sbr/evaluate.cu:806", "cudaStreamSynchronize", "compaction", 1, False, "scene_sbr",
         "compact_mixed"),
    Wait(CS + "sbr/evaluate.cu:1108,1114", "cudaMemcpyAsync D2H to pageable (counters, summaries)", "evaluate_call",
         2, False, "scene_sbr", "the flags and the row summaries for check_geometry"),
    Wait(CS + "sbr/evaluate.cu:1119", "cudaStreamSynchronize", "evaluate_call", 1, False, "scene_sbr", ""),
    Wait(CS + "trace/optix_support.hpp:222,225,236", "cudaMallocAsync + pageable H2D + cudaFreeAsync",
         "ray_launch", 0, False, "scene_sbr",
         "per occlusion call (SBR cells, refinement, PO shadow chunks): stream-ordered, no host wait"),
    Wait(CS + "stage/scene_mechanism.cpp:469", "cudaMemcpyAsync D2D", "block", 0, False, "scene_sbr", ""),
    # seakeeping: SeakeepingMotion::pose is host arithmetic over the prepared table.
    Wait("src/simulator/plugins/simulation/radio/seakeeping.cpp:1023-1068", "none (host Hermite interpolation)", "block", 0,
         False, "seakeeping", "no CUDA call in pose()"),
    # sea clutter with hulls: OceanMechanism::evaluate -> HullMasks::classify -> MeshOcclusion
    # (the shared mesh occlusion in the trace library).
    Wait(CS + "trace/scene_tracer.cpp:575", "cudaEventSynchronize(poses_uploaded)", "hull_block", 1, False,
         "clutter_hull", "set_frames: the previous block's pose upload (a known limit)"),
    Wait(CS + "trace/optix_support.hpp:222,225,236", "cudaMallocAsync + pageable H2D + cudaFreeAsync",
         "hull_ray_launch", 0, False, "clutter_hull", "per occlusion chunk (a known limit: per-launch parameters)"),
    Wait(CS + "trace/mesh_occlusion.cpp:291", "cudaMemcpyAsync H2D (pinned)", "hull_block", 0, True,
         "clutter_hull", "rotations for the masked/shadowed split"),
    Wait(CS + "trace/mesh_occlusion.cpp:351", "cudaMemcpyAsync D2H to pageable (class counts)", "hull_block", 1,
         True, "clutter_hull", "log_diagnostics"),
    Wait(CS + "trace/mesh_occlusion.cpp:352", "cudaStreamSynchronize", "hull_block", 1, True, "clutter_hull",
         "log_diagnostics"),
    # Outside the boundary, called from scene_sbr's per-block sea sampling.
    Wait("src/simulation/ocean_surface/sampling/sea_surface.cu:824-829", "D2H to pageable + cudaStreamSynchronize",
         "statistics", 2, False, "ocean", "only when the caller asks for folding statistics (scene_sbr does not)"),
)


def window_events(anchors: list[int], rows_per_block: int, blocks: int, sea: bool) -> list[dict]:
    """Per block: evaluate calls (runs of rows on one anchor window; one without a sea) and
    window changes (a run whose window differs from the one uploaded before)."""
    out = []
    current = None
    for block in range(blocks):
        looks = range(block * rows_per_block, (block + 1) * rows_per_block)
        if not sea:
            out.append({"evaluate_call": 1, "window_change": 0})
            continue
        windows = []
        for look in looks:
            window = max((i for i, a in enumerate(anchors) if a <= look), default=0)
            if not windows or windows[-1] != window:
                windows.append(window)
        changes = 0
        for window in windows:
            if window != current:
                changes += 1
                current = window
        out.append({"evaluate_call": len(windows), "window_change": changes})
    return out


def per_block_counts(events: dict[str, float]) -> list[dict]:
    """Each inventory entry's host waits per block for the given per-block event counts."""
    rows = []
    for wait in INVENTORY:
        count = events.get(wait.trigger)
        rows.append({"source": wait.source, "call": wait.call, "trigger": wait.trigger,
                     "diagnostics_only": wait.diagnostics_only, "path": wait.path, "note": wait.note,
                     "events_per_block": count,
                     "waits_per_block": None if count is None else wait.waits * count})
    return rows


def total_per_block(rows: list[dict], diagnostics: bool) -> float:
    return sum(r["waits_per_block"] or 0 for r in rows if diagnostics or not r["diagnostics_only"])
