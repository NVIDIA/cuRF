# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Work chunking, memory budgets and TOA support of the complex-scene stage on the boat mesh.

The boat is the tug (16,000 triangles), imaged by a coarse spotlight FD collection
(8 pulses, 33 frequencies, about 5 m resolution in both axes). Work chunking
(max_chunk_entries) and block size change no output beyond 1e-6 relative, and no written
carrier at all, for po and sbr. A device budget that covers a finer tiling's carriers but not
its private allocations is refused at planning. The mesh runs inside the TOA support and is
refused when it straddles the support's edge.
"""

import json

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import test_sar  # target placement, grid and readers of the SAR checks
import yaml
from complex_scene_composite import require_boat
from complex_scene_scale import (
    BOAT_LAUNCH_NODES,
    BOAT_OBJ,
    BOW_TOWARD_RADAR,
    CARRIER_LABEL_BYTES,
    CARRIER_ROW_BYTES,
    DEFAULT_CHUNK_ENTRIES,
    SBR_REFINEMENT_LEVELS,
    SCALE_MAX_BOUNCES,
    SCALE_MAX_TILE_M,
    SCALE_POLARIZATION,
    SCALE_PULSES,
    SCALE_TX_PER_BLOCK,
    SRP_M,
    TOA_HALF_RANGE_M,
    TOA_INSIDE_RESIDUAL_M,
    TOA_STRADDLE_RESIDUAL_M,
    WRITER_FILE_LIMIT_BYTES,
    MeasuredRun,
    ScaleCase,
    apply_scale_collection,
    boat_geometry,
    declared_budgets,
    describe,
    posed_points_m,
    run_measured,
    run_signal,
    sbr_device_bytes,
    sbr_discovery,
    scale_grid_axes_m,
    scale_platform_positions_m,
    scale_resolution_m,
    scale_unambiguous_m,
    set_budgets,
)
from complex_scene_variants import (
    CARRIER_FIELDS,
    MESH_ID,
    MESH_MODEL,
    _ConfigDumper,
    _ConfigLoader,
    apply_overrides,
    assert_refused,
    bind_mesh_motion,
    build_variant,
    load_config,
    numeric_strings,
    scattering_amplitude,
    set_solver,
    transmissions_per_block,
    work_limit_overrides,
    write_config,
    written_blocks,
    written_carrier_field,
    written_carriers,
    written_columns,
)

# Tiled against untiled, max |a - b| / max |a|.
TILING_RTOL = 1e-6
# Lower bound on the device bytes a tile needs: three u32 vertex indices (or more).
TILE_INDEX_BYTES = 12
BOAT_TRIANGLES = 16_000  # the tug as checked in


# ---------------------------------------------------------------------------
# Scale cases and their variant configs
# ---------------------------------------------------------------------------


def rebatch(config: dict, tx_per_block: int) -> None:
    """Split the 8 pulses into blocks of tx_per_block (the canonical config uses 2).

    The stages derive their capacities from the memory plan's pulses per block, so only
    the blocks and the plan change.
    """
    assert SCALE_PULSES % tx_per_block == 0
    execution = config["execution"]
    assert transmissions_per_block(config) == SCALE_TX_PER_BLOCK

    template = execution["blocks"][0]
    first_window = template["window_begin"]
    execution["blocks"] = [
        {
            **template,
            "block_index": index,
            "window_begin": first_window + index * tx_per_block,
            "window_count": tx_per_block,
        }
        for index in range(SCALE_PULSES // tx_per_block)
    ]
    execution["memory_plan"]["pulses_per_block"] = tx_per_block
    execution["memory_plan"]["maximum_windows"] = tx_per_block


def scale_variant(case: ScaleCase, budgets: dict | None = None) -> dict:
    """The FD config with the scale collection and the case's OBJ scene in its scatter stage."""
    config = load_config(test_sar.FD)
    apply_scale_collection(config)
    if case.tx_per_block != SCALE_TX_PER_BLOCK:
        rebatch(config, case.tx_per_block)
    variant = build_variant(config, [])

    mesh = {"obj": str(BOAT_OBJ), "id": MESH_ID}
    epoch_gps_ns = variant["models"][MESH_MODEL]["params"]["epoch_gps_ns"]
    variant["models"][MESH_MODEL]["params"] = {"epoch_gps_ns": epoch_gps_ns, "mesh": mesh}
    bind_mesh_motion(variant, case.position_m(), [0.0, 0.0, 0.0], BOW_TOWARD_RADAR)
    solver = {
        "method": case.method,
        "polarization": SCALE_POLARIZATION,
        "max_tile_m": case.max_tile_m,
        "shadowing": True,
    }
    if case.chunk_entries is not None:
        solver["max_chunk_entries"] = case.chunk_entries
    if case.method == "sbr":
        solver["max_bounces"] = SCALE_MAX_BOUNCES
        solver["max_paths_per_row"] = case.path_slots()
        if case.launch_nodes is not None:
            solver["discovery"] = sbr_discovery(case.launch_nodes)
    set_solver(variant, solver)

    columns = case.carrier_columns()
    apply_overrides(variant, work_limit_overrides(config, columns))
    if budgets is None:
        budgets = declared_budgets(
            case.geometry().tile_bound,
            columns,
            case.tx_per_block,
            case.chunk_entries or DEFAULT_CHUNK_ENTRIES,
            case.path_slots(),
            case.method == "sbr",
            sbr_device_bytes(
                len(case.geometry().triangles),
                case.path_slots(),
                SCALE_MAX_BOUNCES,
                case.launch_nodes or 0,
                SBR_REFINEMENT_LEVELS,
            )
            if case.method == "sbr"
            else 0,
        )
    set_budgets(variant, budgets)
    return variant


def write_scale_variant(case: ScaleCase, budgets: dict | None = None, suffix: str = "") -> str:
    """Write the case's variant config; return its repository path."""
    return write_config(scale_variant(case, budgets), f"scale-{case.name}{suffix}", test_sar.FD)


def boat_case(method: str, variant: str) -> ScaleCase:
    """The boat at the SRP: reference (4 blocks, default chunk), chunk sizes or one block."""
    extra = {
        "reference": {},
        "chunk256": {"chunk_entries": 256},
        "one-block": {"tx_per_block": SCALE_PULSES},
    }[variant]
    sbr = {"launch_nodes": BOAT_LAUNCH_NODES} if method == "sbr" else {}
    return ScaleCase(f"boat-{method}-{variant}", "boat", method, **sbr, **extra)


TILING_VARIANTS = ("chunk256", "one-block")
TILING_CASES = [
    boat_case(method, variant)
    for method in ("po", "sbr")
    for variant in ("reference", *TILING_VARIANTS)
]

TOA_CASES = [
    ScaleCase("boat-po-toa-inside", "boat", "po", residual_m=TOA_INSIDE_RESIDUAL_M),
    ScaleCase(
        "refuse-boat-po-toa-straddle",
        "boat",
        "po",
        residual_m=TOA_STRADDLE_RESIDUAL_M,
        expect=r"support|toa",
    ),
    ScaleCase(
        "refuse-boat-sbr-toa-straddle",
        "boat",
        "sbr",
        residual_m=TOA_STRADDLE_RESIDUAL_M,
        launch_nodes=BOAT_LAUNCH_NODES,
        expect=r"support|toa",
    ),
]

SCALE_CASES = {case.name: case for case in [*TILING_CASES, *TOA_CASES]}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scale_runs():
    """Scale runs by case name, each run once per module; a failed expected run is remembered."""
    cache: dict[str, object] = {}

    def get(name: str) -> MeasuredRun:
        require_boat()
        if name not in cache:
            case = SCALE_CASES[name]
            measured = run_measured(write_scale_variant(case), f"scale-{case.name}")
            print(describe(measured))
            if case.expect == "run" and measured.code != 0:
                tail = (measured.run.directory / "stderr.log").read_text()[-2000:]
                cache[name] = AssertionError(
                    f"curf-run exited {measured.code} for scale-{name}:\n{tail}"
                )
            else:
                cache[name] = measured
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def run_carriers(run) -> dict:
    """Every block's written carriers, rows concatenated in pulse order.

    amplitude [P, N] complex128 scattering amplitudes (scattering_amplitude), position
    anchor + entry_pos [P, N, 3], order [P, N] (the block's per-column bounce_order), and
    n_carriers per block.
    """
    amplitudes, positions, orders, counts = [], [], [], []
    for block in written_blocks(run):
        header = json.loads(run.files(f"block-{block}-carrier-metadata.json")[0].read_text())
        counts.append(int(header["header"]["n_carriers"]))
        anchor_m = written_carrier_field(run, block, "anchor")
        amplitude = scattering_amplitude(run, block)
        amplitudes.append(amplitude)
        positions.append(written_carrier_field(run, block, "entry_pos") + anchor_m)
        order = written_carrier_field(run, block, "bounce_order").reshape(-1)
        orders.append(np.broadcast_to(order, amplitude.shape))
    return {
        "amplitude": np.concatenate(amplitudes),
        "position": np.concatenate(positions),
        "order": np.concatenate(orders),
        "counts": counts,
    }


def relative_difference(reference: np.ndarray, value: np.ndarray) -> float:
    """max |value - reference| / max |reference|."""
    scale = float(np.max(np.abs(reference)))
    assert scale > 0, "the reference is all zero"
    return float(np.max(np.abs(value - reference))) / scale


# ---------------------------------------------------------------------------
# Setup (host only; runs nothing)
# ---------------------------------------------------------------------------


def test_scale_case_setup():
    """Guards the scale cases: mesh size, tiles, collection, grid, TOA and file limits."""
    require_boat()
    boat = boat_geometry()
    assert len(boat.triangles) == BOAT_TRIANGLES
    print(f"boat: {len(boat.triangles)} faces, tiles {boat.tile_count} (bound {boat.tile_bound})")

    range_m, cross_range_m = scale_resolution_m()
    assert min(range_m, cross_range_m) / 4 >= SCALE_MAX_TILE_M, (range_m, cross_range_m)
    unambiguous_range_m, unambiguous_cross_m = scale_unambiguous_m()
    x_m, y_m = scale_grid_axes_m()
    assert x_m[-1] - x_m[0] < unambiguous_cross_m and y_m[-1] - y_m[0] < unambiguous_range_m
    print(
        f"scale collection: resolution {range_m:.3f} m (range) x {cross_range_m:.3f} m, "
        f"unambiguous {unambiguous_range_m:.1f} x {unambiguous_cross_m:.2f} m, grid "
        f"{x_m[-1] - x_m[0]:.0f} x {y_m[-1] - y_m[0]:.0f} m"
    )

    # TOA support: the stage checks a bounding sphere of the tile centroids (center delay
    # +-2r/c). Any such sphere has its center within r of the bounding-box center (r the
    # centroid radius about it) and a radius of at most 2r, so 3r bounds its far edge.
    radar_m = scale_platform_positions_m()
    srp_range_m = np.linalg.norm(radar_m - SRP_M, axis=1)
    for case in [TILING_CASES[0], *TOA_CASES]:
        geometry = case.geometry()
        corners = geometry.triangles.reshape(-1, 3)
        box_center_m = 0.5 * (corners.min(axis=0) + corners.max(axis=0))
        center_m = posed_points_m(box_center_m, case.position_m())
        residual_m = np.linalg.norm(radar_m - center_m, axis=1) - srp_range_m
        if case.residual_m == TOA_STRADDLE_RESIDUAL_M:
            # Posed face centroids (every tile lies inside its face) on both sides of the edge.
            centroids_m = posed_points_m(geometry.triangles.mean(axis=1), case.position_m())
            ranges_m = np.linalg.norm(centroids_m[None] - radar_m[:, None], axis=2)
            residuals_m = ranges_m - srp_range_m[:, None]
            assert np.all(residuals_m.max(axis=1) > TOA_HALF_RANGE_M + 1.0), case.name
            assert np.all(residuals_m.min(axis=1) < TOA_HALF_RANGE_M - 1.0), case.name
        else:
            worst_m = float(np.max(np.abs(residual_m))) + 3 * geometry.centroid_radius_m
            assert worst_m < TOA_HALF_RANGE_M, (case.name, worst_m)

    # Every run's carrier entry_pos file (f64, 24 B per row and column) fits the writer limit.
    for case in [*SCALE_CASES.values(), *BUDGET_CASES.values()]:
        variant = scale_variant(case)
        assert not numeric_strings(variant), numeric_strings(variant)
        assert case.tx_per_block * case.carrier_columns() * 24 <= WRITER_FILE_LIMIT_BYTES, case
        text = yaml.dump(variant, Dumper=_ConfigDumper, sort_keys=False)
        assert yaml.load(text, Loader=_ConfigLoader) == variant
        execution = variant["execution"]
        assert len(execution["blocks"]) == SCALE_PULSES // case.tx_per_block


# ---------------------------------------------------------------------------
# Tiling exactness (1e-6 relative)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["po", "sbr"])
@pytest.mark.parametrize("variant", TILING_VARIANTS)
def test_tiled_and_untiled_results_agree(scale_runs, method, variant):
    """Chunk size or block size changes no output beyond 1e-6 relative.

    Received signal and written carriers (amplitude, anchor + entry_pos) against the
    reference run (4 blocks, default max_chunk_entries 2^20, one chunk per block), each as
    max |a - b| / max |a|. Labels are equal on every column a row uses.
    """
    reference = scale_runs(boat_case(method, "reference").name).run
    candidate = scale_runs(boat_case(method, variant).name).run
    signal_rel = relative_difference(run_signal(reference), run_signal(candidate))
    expected, actual = run_carriers(reference), run_carriers(candidate)
    assert expected["amplitude"].shape == actual["amplitude"].shape
    amplitude_rel = relative_difference(expected["amplitude"], actual["amplitude"])
    position_rel = relative_difference(expected["position"], actual["position"])
    position_abs_m = float(np.max(np.abs(expected["position"] - actual["position"])))
    used = expected["amplitude"] != 0
    np.testing.assert_array_equal(expected["order"][used], actual["order"][used])
    print(
        f"boat {method} {variant}: signal {signal_rel:.3e}, amplitude {amplitude_rel:.3e}, "
        f"position {position_rel:.3e} ({position_abs_m:.3e} m)"
    )
    assert signal_rel <= TILING_RTOL
    assert amplitude_rel <= TILING_RTOL
    assert position_rel <= TILING_RTOL


# ---------------------------------------------------------------------------
# Declared memory: a budget below the declared allocations is refused at planning
# ---------------------------------------------------------------------------


# curf::PlanResource::device, the plan's failure_resource when the device budget fails.
PLAN_RESOURCE_DEVICE = 1
# The fine tiling of the budget check: about half the scale tile edge and 2.8 times the tiles.
# No edge of the boat (or of any bisected tile) lies within 1e-9 relative of it.
FINE_MAX_TILE_M = 0.59
BUDGET_CASES = {
    "coarse": ScaleCase("budget-boat", "boat", "po"),
    "fine": ScaleCase("budget-boat-fine", "boat", "po", max_tile_m=FINE_MAX_TILE_M),
}


def budget_variant(tiling: str, device_budget_bytes: int | None) -> dict:
    """The budget case with the fine tiling's work limits and pinned and host budgets for both.

    Only the device budget differs between the runs: the fine tiling's generous declared
    budget when device_budget_bytes is None, else the given one. work_limits.max_bytes stays
    the fine tiling's generous device budget, so only the budget is tight.
    """
    fine = BUDGET_CASES["fine"]
    generous = scale_variant(fine)["execution"]
    variant = scale_variant(
        BUDGET_CASES[tiling],
        {
            "device": device_budget_bytes or generous["device_budget_bytes"],
            "pinned": generous["pinned_budget_bytes"],
            "host": generous["host_budget_bytes"],
        },
    )
    apply_overrides(variant, work_limit_overrides(variant, fine.carrier_columns()))
    variant["execution"]["work_limits"]["max_bytes"] = generous["device_budget_bytes"]
    assert variant["execution"]["blocks_in_flight"] == 1
    return variant


def test_budget_below_declared_allocations_is_refused_at_planning():
    """The stage's private allocations are declared: a budget for the carriers alone is refused.

    The boat with the scale tiles (coarse) against the boat with tiles half that size (fine).
    A device budget that fits the coarse run's need plus the fine run's larger carrier
    tensors must still refuse the fine run:

    1. The coarse run with the generous budget. curf-run (Composition, one block at a
       time, blocks_in_flight 1) plans one slot, the least any budget allows, so its plan
       gives the minimum need R = device_required - sum(scratch_chosen - scratch_min).
    2. The stage derives its carrier columns, one per tile, so the fine run's carrier output
       holds G = (T * CARRIER_ROW_BYTES + CARRIER_LABEL_BYTES) more device bytes per extra
       tile. With device_budget_bytes = R + G + delta the coarse run still runs.
    3. The fine run needs at least 12 B more per extra tile beyond its carriers
       (TILE_INDEX_BYTES); delta is half of that, so it must be refused on the device
       budget before any block: non-zero exit, a budget message, no block file written.
    """
    require_boat()
    first = run_measured(
        write_config(budget_variant("coarse", None), "scale-budget-boat", test_sar.FD),
        "scale-budget-boat",
    )
    print(describe(first))
    assert first.code == 0, first.diagnostics[-2000:]
    plan = first.measurement["memory_plan"]
    assert plan["slots"] == 1, f"R is the one-slot need only if the plan has one slot: {plan}"
    slack = sum(max(0, row["scratch_chosen"] - row["scratch_min"]) for row in plan["contributions"])
    minimum = plan["device_required"] - slack
    # The stage's tiles are the bisection's: the coarse run's written columns are its count,
    # so the fine run's columns are taken from its bisection count.
    coarse, fine = (BUDGET_CASES[tiling].geometry() for tiling in ("coarse", "fine"))
    assert set(written_columns(first.run)) == {coarse.tile_count}
    extra_tiles = fine.tile_count - coarse.tile_count
    carrier_growth = (SCALE_TX_PER_BLOCK * CARRIER_ROW_BYTES + CARRIER_LABEL_BYTES) * extra_tiles
    delta = TILE_INDEX_BYTES * extra_tiles // 2
    budget = minimum + carrier_growth + delta
    print(
        f"budget: R {minimum} B, {extra_tiles} extra tiles, carrier growth {carrier_growth} B, "
        f"delta {delta} B"
    )

    tight = run_measured(
        write_config(budget_variant("coarse", budget), "scale-budget-boat-tight", test_sar.FD),
        "scale-budget-boat-tight",
    )
    print(describe(tight))
    assert tight.code == 0, f"the coarse run must fit R + G + delta:\n{tight.diagnostics[-2000:]}"
    assert tight.measurement["memory_plan"]["slots"] == 1

    refused = run_measured(
        write_config(budget_variant("fine", budget), "scale-refuse-budget-boat-fine", test_sar.FD),
        "scale-refuse-budget-boat-fine",
    )
    print(f"{describe(refused)}\n{refused.diagnostics.strip()[-300:]}")
    assert_refused(
        refused.code, refused.diagnostics, refused.run, r"budget|memory|exceed|insufficient"
    )
    assert not refused.run.files("block-*"), "refused after a block started"
    refused_plan = refused.measurement["memory_plan"]
    assert refused_plan is not None, "curf-run --memory-plan wrote no plan"
    assert refused_plan["failure_resource"] == PLAN_RESOURCE_DEVICE, refused_plan


# ---------------------------------------------------------------------------
# TOA support with O(T) host checks
# ---------------------------------------------------------------------------


def test_mesh_inside_the_toa_support_runs(scale_runs):
    """The boat 90 m beyond the SRP, its centroid sphere inside the +-149.9 m support, runs."""
    run = scale_runs("boat-po-toa-inside").run
    assert np.any(run_signal(run) != 0)
    assert len(written_blocks(run)) == SCALE_PULSES // SCALE_TX_PER_BLOCK


@pytest.mark.parametrize("name", [case.name for case in TOA_CASES if case.expect != "run"])
def test_mesh_partly_outside_the_toa_support_is_refused(scale_runs, name):
    """The boat centered on the support edge (half its tiles beyond it) is refused, po and sbr."""
    measured = scale_runs(name)
    print(f"{name}: exit {measured.code}: {measured.diagnostics.strip()[-300:]}")
    assert_refused(measured.code, measured.diagnostics, measured.run, SCALE_CASES[name].expect)


# ---------------------------------------------------------------------------
# Written carriers, bit for bit
# ---------------------------------------------------------------------------


def raw_written_field(run, block: str, name: str) -> np.ndarray:
    """One written carrier tensor laid out by its metadata."""
    meta = json.loads(run.files(f"block-{block}-carrier-metadata.json")[0].read_text())
    entry = next(tensor for tensor in meta["tensors"] if tensor["name"] == name)
    flat = curf_pipeline.tensor(run.files(entry["file"])[0])
    shape, strides = entry["shape"], entry["element_strides"]
    index = np.zeros(shape, dtype=np.int64)
    for axis, (size, stride) in enumerate(zip(shape, strides, strict=True)):
        view = [1] * len(shape)
        view[axis] = size
        index = index + np.arange(size).reshape(view) * stride
    return flat[index]


ROW_FIELDS = ("entry_pos", "velocity", "amplitude")
LABEL_FIELDS = ("instance_id", "class_id", "bounce_order")


@pytest.mark.parametrize("method", ["po", "sbr"])
@pytest.mark.parametrize("variant", TILING_VARIANTS)
def test_tiled_and_untiled_carriers_are_bit_identical(scale_runs, method, variant):
    """The written carrier tensors do not depend on chunk or block size, bit for bit.

    Chunk sizes keep the blocks, so every written file must be equal. One block of 8
    rows against 4 of 2: the row tensors concatenated in pulse order and every block's
    anchor and labels must be equal. bounce_order is the one exception for sbr across
    block splits (a column's label comes from the first row of its block
    that fills it), so it is compared on the columns each row uses.
    """
    reference = scale_runs(boat_case(method, "reference").name).run
    candidate = scale_runs(boat_case(method, variant).name).run
    if variant != "one-block":
        for name in CARRIER_FIELDS:
            expected, actual = written_carriers(reference, name), written_carriers(candidate, name)
            assert expected and sorted(actual) == sorted(expected), name
            for file_name, values in expected.items():
                np.testing.assert_array_equal(actual[file_name], values, err_msg=file_name)
        return

    reference_blocks, candidate_blocks = written_blocks(reference), written_blocks(candidate)
    anchor = raw_written_field(reference, reference_blocks[0], "anchor")
    for run, blocks in ((reference, reference_blocks), (candidate, candidate_blocks)):
        for block in blocks:
            np.testing.assert_array_equal(raw_written_field(run, block, "anchor"), anchor)
    for name in ROW_FIELDS:
        expected = np.concatenate([raw_written_field(reference, b, name) for b in reference_blocks])
        actual = np.concatenate([raw_written_field(candidate, b, name) for b in candidate_blocks])
        np.testing.assert_array_equal(actual, expected, err_msg=name)
    for name in LABEL_FIELDS:
        labels = raw_written_field(candidate, candidate_blocks[0], name)
        for block in reference_blocks:
            expected = raw_written_field(reference, block, name)
            if name == "bounce_order" and method == "sbr":
                rows = raw_written_field(reference, block, "amplitude")[..., 0]
                used = np.any(rows != 0, axis=0)
                np.testing.assert_array_equal(labels[used], expected[used], err_msg=block)
            else:
                np.testing.assert_array_equal(labels, expected, err_msg=f"{name} {block}")
