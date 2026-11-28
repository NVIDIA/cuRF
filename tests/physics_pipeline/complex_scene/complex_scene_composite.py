# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The boat-and-reflectors scene of the complex-scene end-to-end example.

Three point reflectors on the canonical point scatter stage and the tug on a second
scatter stage bound to an curf.complex_scene mechanism, imaged by the scale collection in
FD or TD with method sbr or po. test_composite_scene.py runs these configs, and
test_example_configs.py checks the committed example configs against them.
"""

import copy

import test_sar  # target placement, grid and readers of the SAR checks
from complex_scene_scale import (
    BOAT_OBJ,
    BOAT_OBJ_PATH,
    BOW_TOWARD_RADAR,
    DEFAULT_CHUNK_ENTRIES,
    RAYS_PER_LAUNCH_NODE,
    SBR_REFINEMENT_LEVELS,
    SCALE_MAX_TILE_M,
    SCALE_POLARIZATION,
    SCALE_TX_PER_BLOCK,
    SRP_M,
    apply_scale_collection,
    boat_geometry,
    declared_budgets,
    sbr_device_bytes,
    sbr_discovery,
    set_budgets,
)
from complex_scene_variants import (
    MECHANISM_MODEL,
    MESH_ID,
    MESH_MODEL,
    apply_overrides,
    bind_mesh_motion,
    load_config,
    point_scatter_stage,
    point_scene_model,
    point_target,
    set_solver,
    transmissions_per_block,
    work_limit_overrides,
)

COMPOSITE_CONFIGS = {"fd": test_sar.FD, "td": test_sar.TD}
COMPOSITE_MODES = ("fd", "td")
COMPOSITE_METHODS = ("sbr", "po")
COMPLEX_STAGE = "complex"  # the composite's mesh stage; the point stage keeps its name

# Three trihedral-class reflectors (34.0 to 36.2 dBsm; square trihedrals of edge 0.82 to 0.93 m
# at 10 GHz) on pixel centers of the scale grid, in the boat's clear image regions. The layout
# maximizes the smallest pairwise sidelobe suppression (range and cross-range envelopes, both
# modes) among pixels where the boat's sidelobes stay below -21 dBsm-equivalent. The RCS grows
# about as R^4, so the three image peaks agree within 0.15 dB (34.7 to 34.9 dBsm-equivalent).
REFLECTORS_M = ((-18.0, 950.0, 0.0), (12.0, 1057.0, 0.0), (-6.0, 1088.0, 0.0))
REFLECTOR_RCS_M2 = (20000.0, 28000.0, 33600.0)
REFLECTOR_IDS = (11, 12, 13)
REFLECTOR_WINDOW_PX = 2  # the local peak is sought in a 5 x 5 window about the predicted pixel
REFLECTOR_FOOTPRINT_GAP_CELLS = 3  # range gap from the boat's SBR footprint, in resolution cells

# SBR: max_bounces 2 and automatic spacing over at most 2^16 launch nodes (about 4 cm on the
# boat) with refinement_levels 2, at the default discovery anchors; 2^20 path slots
# per row hold the candidate union.
COMPOSITE_MAX_BOUNCES = 2
COMPOSITE_LAUNCH_NODES = 2**16
COMPOSITE_MAX_PATHS_PER_ROW = RAYS_PER_LAUNCH_NODE * COMPOSITE_LAUNCH_NODES


# ---------------------------------------------------------------------------
# Scene and configs
# ---------------------------------------------------------------------------


def require_boat() -> None:
    """The boat mesh is in the repository."""
    assert BOAT_OBJ.is_file(), BOAT_OBJ


def reflector_targets() -> list[dict]:
    """The reflectors as fixed-RCS point targets (coefficient 1)."""
    return [
        point_target(position_m, [0.0, 0.0, 0.0], rcs_m2, target_id=target_id)
        for position_m, rcs_m2, target_id in zip(
            REFLECTORS_M, REFLECTOR_RCS_M2, REFLECTOR_IDS, strict=True
        )
    ]


def composite_mesh_params(epoch_gps_ns: int) -> dict:
    """The boat's mesh model: every face PEC (no materials); composite_bind_motion places it."""
    return {"epoch_gps_ns": epoch_gps_ns, "mesh": {"obj": BOAT_OBJ_PATH, "id": MESH_ID}}


def composite_bind_motion(config: dict) -> None:
    """The boat at the SRP, static, bow toward the radar."""
    bind_mesh_motion(config, SRP_M, [0.0, 0.0, 0.0], BOW_TOWARD_RADAR)


def composite_solver_params(method: str) -> dict:
    """The solver: HH, the scale tiles; sbr adds max_bounces 2 and the launch-node budget."""
    solver = {
        "method": method,
        "polarization": SCALE_POLARIZATION,
        "max_tile_m": SCALE_MAX_TILE_M,
        "shadowing": True,
    }
    if method == "sbr":
        solver.update(
            {
                "max_bounces": COMPOSITE_MAX_BOUNCES,
                "max_paths_per_row": COMPOSITE_MAX_PATHS_PER_ROW,
                "discovery": sbr_discovery(COMPOSITE_LAUNCH_NODES),
            }
        )
    return solver


def composite_path_slots(method: str) -> int:
    """max_paths_per_row (0 for po)."""
    return COMPOSITE_MAX_PATHS_PER_ROW if method == "sbr" else 0


def composite_mesh_columns(method: str) -> int:
    """Bound on the mesh stage's derived carrier columns: boat tile bound plus path slots."""
    return boat_geometry().tile_bound + composite_path_slots(method)


def composite_budgets(method: str | None, carriers: int) -> dict:
    """Declared budgets (as declared_budgets) for `carriers` columns; method None is no mesh."""
    if method is None:
        return declared_budgets(0, carriers, SCALE_TX_PER_BLOCK, 0, 0, False)
    return declared_budgets(
        boat_geometry().tile_bound,
        carriers,
        SCALE_TX_PER_BLOCK,
        DEFAULT_CHUNK_ENTRIES,
        composite_path_slots(method),
        method == "sbr",
        sbr_device_bytes(
            len(boat_geometry().triangles),
            composite_path_slots(method),
            COMPOSITE_MAX_BOUNCES,
            COMPOSITE_LAUNCH_NODES,
            SBR_REFINEMENT_LEVELS,
        )
        if method == "sbr"
        else 0,
    )


def composite_collection_config(mode: str) -> dict:
    """The spotlight FD or TD config with the scale collection.

    TD keeps its own fast-time timeline (no frequency grid, SAR Doppler or TOA tables); the
    platform speed, image grid, windows and writer chunk follow the scale collection in both modes.
    """
    config = load_config(COMPOSITE_CONFIGS[mode])
    timing = copy.deepcopy(config["models"]["timing"]["params"])
    apply_scale_collection(config)
    if mode == "td":
        config["models"]["timing"]["params"] = timing
    return config


def build_points_config(mode: str) -> dict:
    """The reflectors alone, in the canonical point scatter stage (no mesh)."""
    config = composite_collection_config(mode)
    scene = config["models"][point_scene_model(config)]["params"]
    scene["targets"] = reflector_targets()
    scene["target_capacity"] = len(REFLECTORS_M)
    apply_overrides(config, work_limit_overrides(config, len(REFLECTORS_M)))
    set_budgets(config, composite_budgets(None, len(REFLECTORS_M)))
    return config


def build_composite_config(mode: str, method: str) -> dict:
    """The complex-scene-cpp example: point reflectors plus a boat mesh in one SAR scene.

    The scale collection: spotlight SAR, SRP (0, 1000, 0) m, platform on the scene x axis at
    1000 m/s, 8 pulses at 3 kHz, 10 GHz, rectangular windows; FD (`mode` "fd") steps 33
    frequencies by 0.8 MHz, TD (`mode` "td") images the 20 MHz LFM fast-time echo. The image
    is 43 x 160 pixels of 1 m, x -21..21 m and y 945..1104 m on z = 0, inside both
    unambiguous extents.

    Scene:
    - point scatter stage `scatter` (curf.simulation.stage.scatter, its scene model): three fixed
      reflectors of 20,000, 28,000 and 33,600 m^2 at (-18, 950, 0), (12, 1057, 0) and
      (-6, 1088, 0) m, ids 11..13, wired scatter.carrier -> synthesize.carrier;
    - complex-scene stage `complex` (curf.simulation.stage.scatter with mechanism
      curf.complex_scene.<method>): the tug
      boat.obj (16,000 faces, every face PEC), origin at the SRP, bow
      (mesh +x) toward the radar (attitude [sqrt 1/2, 0, 0, -sqrt 1/2]), stationary,
      `method` "sbr" (max_bounces 2, PO tiles plus order-2 paths) or "po", HH,
      max_tile_m 1.17 m; wired complex.carrier -> synthesize.carrier_1.

    schedule.pulse feeds both scatter stages. Each scatter stage derives its own carrier
    capacity (the point stage from target_capacity 3, the complex stage from the boat's
    tiles and path slots); the work limits and the declared device, pinned and host
    budgets follow the scale section's budget formulas for all carriers.
    """
    assert mode in COMPOSITE_MODES and method in COMPOSITE_METHODS, (mode, method)
    config = build_points_config(mode)
    point_stage = point_scatter_stage(config)
    stages = config["stages"]
    columns = composite_mesh_columns(method)
    epoch_gps_ns = config["models"][point_scene_model(config)]["params"]["epoch_gps_ns"]
    mesh_stage = copy.deepcopy(stages[point_stage])
    mesh_stage["models"]["mechanism"] = [MECHANISM_MODEL]
    config["stages"] = {}
    for name, stage in stages.items():
        config["stages"][name] = stage
        if name == point_stage:
            config["stages"][COMPLEX_STAGE] = mesh_stage

    config["models"][MESH_MODEL] = {
        "type": "curf.complex_scene.mesh",
        "params": composite_mesh_params(epoch_gps_ns),
    }
    composite_bind_motion(config)
    set_solver(config, composite_solver_params(method))

    flows = []
    for flow in config["flows"]:
        flows.append(flow)
        if flow == [f"{point_stage}.carrier", "synthesize.carrier"]:
            flows.append(["schedule.pulse", f"{COMPLEX_STAGE}.pulse"])
            flows.append([f"{COMPLEX_STAGE}.carrier", "synthesize.carrier_1"])
    assert len(flows) == len(config["flows"]) + 2, "no scatter.carrier -> synthesize.carrier flow"
    config["flows"] = flows

    execution = config["execution"]
    rows = transmissions_per_block(config) * (len(REFLECTORS_M) + columns)
    for limit in ("max_carriers", "max_paths"):
        execution["work_limits"][limit] = max(execution["work_limits"][limit], rows)
    set_budgets(config, composite_budgets(method, columns + len(REFLECTORS_M)))
    return config
