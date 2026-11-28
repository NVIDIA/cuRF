# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SBR corner reflectors in the pipeline: a dihedral's double bounce, a trihedral's triple.

A PEC right dihedral (procedural, fold a = 0.36 m, plate width b = 0.30 m) stands with
its fold vertical through test_sar's target point and its bisector toward the aperture
center. The spotlight FD collection runs twice with the same grid: solver method sbr
(PO tiles plus order-2 paths) and method po (PO tiles only). The pipeline is linear in
its carriers, so the complex difference of the two images is the double bounce alone.
It must peak on the fold line's pixel, not on the plates' (2 pixels nearer in range),
with the radar-equation amplitude of sigma = 16 pi (ab)^2 sin^2(45 deg - |alpha_p|) /
lambda^2 per pulse. The PO image has no such peak.

Further checks: the path carriers' polarization sign, a moving dihedral, unused path slots,
a far mesh origin, a trihedral at the default max_bounces 3, and the refusals of invalid SBR
settings.
"""

import copy
import json
import math

import numpy as np
import pytest
import test_sar  # target placement, grid and readers of the SAR checks
import yaml
from complex_scene_variants import (
    ACROSS_BISECTOR,
    BISECTOR,
    DIHEDRAL_FOLD_M,
    DIHEDRAL_MAX_BOUNCES,
    DIHEDRAL_WIDTH_M,
    FOLD_AXIS,
    MECHANISM_MODEL,
    MESH_CASE,
    MESH_ID,
    MESH_MODEL,
    MESH_MOTION_MODEL,
    POSITION_STEP_TOLERANCE_M,
    ROOT,
    SBR_DIHEDRAL,
    SBR_DIHEDRAL_COLUMNS,
    SBR_DIHEDRAL_OVERRIDES,
    SBR_DIHEDRAL_PIXEL,
    SBR_MAX_PATHS_PER_ROW,
    SBR_TRIHEDRAL,
    SBR_TRIHEDRAL_COLUMNS,
    TRIHEDRAL_BORESIGHT,
    TRIHEDRAL_EDGE_M,
    TRIHEDRAL_MAX_PATHS_PER_ROW,
    TRIHEDRAL_MAX_TILE_M,
    VARIANT_DIRECTORY,
    C,
    MeshObject,
    _ConfigDumper,
    _ConfigLoader,
    apply_overrides,
    assert_refused,
    build_dihedral_variant,
    build_mesh_variant,
    decibels,
    dihedral_obj_triangles,
    finest_resolution_m,
    load_config,
    mesh_case,
    mesh_origin_m,
    numeric_strings,
    parabolic_offset,
    point_scatter_stage,
    rotation_matrix,
    sbr_solver_params,
    set_solver,
    solver_params,
    transmissions_per_block,
    trihedral_variant,
    unit,
    write_config,
    written_blocks,
    written_carrier_field,
    written_columns,
    written_rows,
)
from radar_physics import received_amplitude_sqrt_w

# ---------------------------------------------------------------------------
# The double bounce of a dihedral
# ---------------------------------------------------------------------------

DOUBLE_BOUNCE_DB_TOLERANCE = 0.5  # double-bounce image peak against the radar equation

# The PO-only image must stay this far below the expected double-bounce peak. PO of a
# plate seen 45 deg off its normal is two edge terms of a cot(45 deg) / sqrt(4 pi) =
# 0.10 sqrt(m^2) each against 18.06 sqrt(m^2): four edges sum to at most -33 dB.
PO_SUPPRESSION_DB = 20.0

SBR_SOLVER_KEYS = {
    "method",
    "polarization",
    "max_tile_m",
    "shadowing",
    "max_bounces",
    "max_paths_per_row",
}


def dihedral_aspects_rad(radar_m) -> np.ndarray:
    """Rotation alpha of each radar direction about the fold, from the bisector (mesh frame)."""
    rotation = rotation_matrix(SBR_DIHEDRAL.attitude)
    toward = np.asarray(radar_m, dtype=float) - np.asarray(SBR_DIHEDRAL.position_m)
    local = (toward / np.linalg.norm(toward, axis=1, keepdims=True)) @ rotation  # rows R^T s
    assert np.max(np.abs(local @ FOLD_AXIS)) < 1e-12, "every radar position is normal to the fold"
    return np.arctan2(local @ ACROSS_BISECTOR, local @ BISECTOR)


def dihedral_amplitudes_sqrt_m2(radar_m, wavelength_m: float) -> np.ndarray:
    """|S| = 4 sqrt(pi) a b sin(45 deg - |alpha|) / lambda, the double bounce alone.

    Each plate's double-bounce aperture projected on the line of sight is
    a b sin(45 deg - |alpha|), and the two orders add in phase, so A_eff is twice that
    and sigma = 4 pi A_eff^2 / lambda^2 (8 pi (ab)^2 / lambda^2 on the bisector).
    """
    alpha_rad = np.abs(dihedral_aspects_rad(radar_m))
    aperture_m2 = 2 * DIHEDRAL_FOLD_M * DIHEDRAL_WIDTH_M * np.sin(math.pi / 4 - alpha_rad)
    return math.sqrt(4 * math.pi) * aperture_m2 / wavelength_m


def dihedral_expected_peak_sqrt_w() -> float:
    """Closed-form FD peak of the double bounce: mean_p A_p |S_p| (as radar_equation_peak).

    A_p is the received amplitude for sigma = 1 at the range of the fold line, the
    double-bounce path length over two.
    """
    models = test_sar.load_models(test_sar.FD)
    timing = models["timing"]["params"]
    wavelength_m = C / timing["carrier_hz"]
    radar_m = test_sar.platform_positions_m(models)
    ranges_m = np.linalg.norm(radar_m - np.asarray(SBR_DIHEDRAL.position_m), axis=1)
    received = received_amplitude_sqrt_w(
        timing["peak_power_w"],
        models["tx_pattern"]["params"]["power_gain"],
        models["rx_pattern"]["params"]["power_gain"],
        1.0,
        wavelength_m,
        ranges_m,
        ranges_m,
        timing["tx_loss"],
    )
    return float(np.mean(received * dihedral_amplitudes_sqrt_m2(radar_m, wavelength_m)))


def plate_center_offsets_m() -> np.ndarray:
    """Scene offsets of the two plate centers from the fold, on the radar's level."""
    rotation = rotation_matrix(SBR_DIHEDRAL.attitude)
    half = DIHEDRAL_WIDTH_M / 2
    return np.array([rotation @ np.array([0.0, half, 0.0]), rotation @ np.array([0.0, 0.0, half])])


def test_dihedral_case_setup():
    """Guards the dihedral case: pose, aspects, tiles, columns and both variants."""
    models = test_sar.load_models(test_sar.FD)
    radar_m = test_sar.platform_positions_m(models)
    rotation = rotation_matrix(SBR_DIHEDRAL.attitude)
    assert abs(np.linalg.norm(SBR_DIHEDRAL.attitude) - 1) < 1e-12
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(rotation @ FOLD_AXIS, [0.0, 0.0, 1.0], atol=1e-12)
    toward_mean = unit(np.mean(radar_m, axis=0) - np.asarray(SBR_DIHEDRAL.position_m))
    assert rotation @ BISECTOR @ toward_mean > 1 - 1e-12
    assert SBR_DIHEDRAL.phase_center_m == tuple(test_sar.TARGET_M)

    alpha_rad = dihedral_aspects_rad(radar_m)
    assert np.max(np.abs(alpha_rad)) < math.radians(20.0)
    wavelength_m = C / models["timing"]["params"]["carrier_hz"]
    amplitudes = dihedral_amplitudes_sqrt_m2(radar_m, wavelength_m)
    sigma_m2 = float(np.mean(amplitudes) ** 2)
    bisector_m2 = 8 * math.pi * (DIHEDRAL_FOLD_M * DIHEDRAL_WIDTH_M) ** 2 / wavelength_m**2
    assert np.max(amplitudes) ** 2 <= bisector_m2 * (1 + 1e-12)

    resolution_m = finest_resolution_m(MESH_CASE["sar-fd-plate"])
    assert SBR_DIHEDRAL.max_tile_m <= resolution_m / 4
    assert SBR_DIHEDRAL.triangle_count == SBR_DIHEDRAL.tile_count == SBR_DIHEDRAL.tile_bound == 64
    assert SBR_MAX_PATHS_PER_ROW == 2048

    # The plate centers sit 0.106 m nearer in range: a peak there is two pixels off.
    offsets_px = plate_center_offsets_m()[:, :2] / test_sar.PIXEL_M
    assert np.all(np.max(np.abs(offsets_px), axis=1) > 1.0), offsets_px

    for method, keys in (
        ("sbr", SBR_SOLVER_KEYS),
        ("po", SBR_SOLVER_KEYS - {"max_bounces", "max_paths_per_row"}),
    ):
        variant = build_dihedral_variant(load_config(test_sar.FD), method)
        assert not numeric_strings(variant), numeric_strings(variant)
        solver = solver_params(variant)
        assert set(solver) == keys and solver["method"] == method
        mesh = variant["models"][MESH_MODEL]["params"]["mesh"]
        assert mesh["procedural"] == SBR_DIHEDRAL.procedural
        stage = variant["stages"][point_scatter_stage(load_config(test_sar.FD))]
        assert "capacity" not in stage, "the complex stage derives its capacity"
        rows = transmissions_per_block(variant) * SBR_DIHEDRAL_COLUMNS
        assert variant["execution"]["work_limits"]["max_carriers"] >= rows
        text = yaml.dump(variant, Dumper=_ConfigDumper, sort_keys=False)
        assert yaml.load(text, Loader=_ConfigLoader) == variant
    for override in SBR_DIHEDRAL_OVERRIDES:
        section, name = override.split("=", 1)[0].split(".")[:2]
        assert name in variant[section], f"{override} names a missing {section} entry"

    print(
        f"dihedral: alpha {np.degrees(alpha_rad.min()):+.4f}..{np.degrees(alpha_rad.max()):+.4f} "
        f"deg, sigma {sigma_m2:.6g} m^2 ({10 * math.log10(sigma_m2):+.3f} dBsm; bisector "
        f"{10 * math.log10(bisector_m2):+.3f} dBsm), tiles {SBR_DIHEDRAL.tile_count}, "
        f"max_paths_per_row {SBR_MAX_PATHS_PER_ROW}, sbr columns {SBR_DIHEDRAL_COLUMNS}, "
        f"plate centers at {np.round(offsets_px, 2).tolist()} px from the fold"
    )


@pytest.fixture(scope="module")
def dihedral_runs(run_pipeline):
    """The runs of CORNER_RUNS by name, each run once per module; failures are remembered."""
    cache: dict[str, object] = {}

    def get(name: str):
        if name not in cache:
            try:
                label = CORNER_RUN_LABELS.get(name, f"dihedral-{name}")
                config = write_config(CORNER_RUNS[name](), f"corner-{label}", test_sar.FD)
                cache[name] = run_pipeline(
                    config,
                    f"corner-sar-fd-{label}",
                    list(SBR_DIHEDRAL_OVERRIDES),
                )
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


def test_dihedral_double_bounce_at_fold_pixel(dihedral_runs):
    """The sbr image peaks on the fold line's pixel (+-0.5 pixel), not on the plates'."""
    picture = test_sar.Image(dihedral_runs("sbr"))
    iy, ix = picture.peak()
    position = picture.scene_m[iy, ix]
    fold = SBR_DIHEDRAL.phase_center_m
    offsets = (
        parabolic_offset(picture.magnitude[:, ix], iy),
        parabolic_offset(picture.magnitude[iy, :], ix),
    )
    print(f"dihedral sbr: peak {(iy, ix)}, sub-pixel (y, x) {offsets[0]:+.3f} {offsets[1]:+.3f}")
    assert abs(position[0] - fold[0]) < 0.5 * picture.pixel_m[0], (position, fold)
    assert abs(position[1] - fold[1]) < 0.5 * picture.pixel_m[1], (position, fold)
    assert (iy, ix) == SBR_DIHEDRAL_PIXEL


def test_dihedral_double_bounce_matches_radar_equation(dihedral_runs):
    """|sbr image - po image| at the fold pixel against the radar equation, within 0.5 dB."""
    sbr_picture = test_sar.Image(dihedral_runs("sbr"))
    po_picture = test_sar.Image(dihedral_runs("po"))
    assert sbr_picture.values.shape == po_picture.values.shape
    np.testing.assert_array_equal(sbr_picture.scene_m, po_picture.scene_m)
    double_bounce = sbr_picture.values.astype(np.complex128) - po_picture.values.astype(
        np.complex128
    )
    measured = float(np.abs(double_bounce[SBR_DIHEDRAL_PIXEL]))
    expected = dihedral_expected_peak_sqrt_w()
    difference_db = decibels(measured / expected)
    total_db = decibels(float(sbr_picture.magnitude[SBR_DIHEDRAL_PIXEL]) / expected)
    po_db = decibels(float(po_picture.magnitude[SBR_DIHEDRAL_PIXEL]) / expected)
    print(
        f"dihedral: double bounce {measured:.7e}, equation {expected:.7e}, "
        f"{difference_db:+.4f} dB; sbr image {total_db:+.4f} dB, po image {po_db:+.2f} dB "
        "at the fold pixel"
    )
    assert abs(difference_db) <= DOUBLE_BOUNCE_DB_TOLERANCE, f"{difference_db:+.4f} dB"


def test_po_dihedral_lacks_double_bounce_peak(dihedral_runs):
    """The po image of the same mesh stays 20 dB below the expected double bounce everywhere."""
    po_picture = test_sar.Image(dihedral_runs("po"))
    expected = dihedral_expected_peak_sqrt_w()
    peak_db = decibels(float(po_picture.magnitude.max()) / expected)
    print(f"dihedral po: image peak {po_picture.peak()} at {peak_db:+.2f} dB re the double bounce")
    assert po_picture.magnitude.max() > 0, "the po image is all zero"
    assert peak_db <= -PO_SUPPRESSION_DB, f"{peak_db:+.2f} dB"


@pytest.mark.parametrize("method", ["sbr", "po"])
def test_dihedral_carriers_carry_bounce_order(dihedral_runs, method):
    """Nonzero carriers are labeled with the mesh id and bounce order 1 (po) or 1 and 2 (sbr).

    Every block holds the stage's derived columns: the 64 tiles (po), or the tiles plus
    max_paths_per_row (sbr).
    """
    run = dihedral_runs(method)
    expected_columns = SBR_DIHEDRAL_COLUMNS if method == "sbr" else SBR_DIHEDRAL.tile_count
    orders_seen: set[int] = set()
    for block, count in zip(written_blocks(run), written_columns(run), strict=True):
        assert count == expected_columns, (block, count, expected_columns)
        orders = written_carrier_field(run, block, "bounce_order").reshape(-1)
        identities = written_carrier_field(run, block, "instance_id").reshape(-1)
        amplitude = written_carrier_field(run, block, "amplitude").reshape(-1, orders.size)
        active = np.any(amplitude != 0, axis=0)
        assert np.all(identities[active] == MESH_ID)
        orders_seen |= {int(order) for order in orders[active]}
        print(
            f"dihedral {method} block {block}: {count} carriers, {np.count_nonzero(active)} nonzero"
        )
    assert orders_seen == ({1, 2} if method == "sbr" else {1}), orders_seen


# ---------------------------------------------------------------------------
# SBR: polarization sign, motion, unused slots, a far mesh
# origin, the default max_bounces 3 (trihedral) and refusals
# ---------------------------------------------------------------------------

PATH_SUM_PHASE_TOLERANCE_RAD = 0.05  # row sum of path carriers against the dihedral's sign
MOVING_PATH_RANGE_TOLERANCE_M = 1e-4  # |e - p| against the moving fold's range
SLOT_POSITION_TOLERANCE_M = 1e-9  # unused slot against tile 0's centroid
FAR_ORIGIN_DB_TOLERANCE = 0.05  # far-origin OBJ against the procedural dihedral image

# (2, -1, 0.5) m/s is exact in float32 (as the posed plate): the radial component,
# about 1 m/s, moves the fold 0.33 mm per row and 2.3 mm over the 8-pulse aperture.
MOVING_VELOCITY_MPS = (2.0, -1.0, 0.5)

# Mesh-frame offset of the far-origin OBJ's geometry from its origin (|d| = 412 m, past
# the +-150 m TOA support of the spotlight scene).
FAR_ORIGIN_OFFSET_M = np.array([300.0, -200.0, 200.0])
# GO samples across the trihedral's projected aperture for each pulse direction.
TRIHEDRAL_GO_SAMPLES = 1200

CORNER_RUN_LABELS = {"trihedral-sbr": "trihedral-sbr", "trihedral-po": "trihedral-po"}


def dihedral_variant_with(polarization="hh", velocity_m_s=(0.0, 0.0, 0.0)) -> dict:
    """The sbr dihedral variant with another polarization or a pose velocity."""
    variant = build_dihedral_variant(load_config(test_sar.FD), "sbr")
    set_solver(variant, {**solver_params(variant), "polarization": polarization})
    variant["models"][MESH_MOTION_MODEL]["params"]["velocity_m_s"] = list(velocity_m_s)
    return variant


def write_far_origin_obj() -> str:
    """Write the dihedral, offset by FAR_ORIGIN_OFFSET_M from its origin, as an OBJ; return it."""
    path = ROOT / VARIANT_DIRECTORY / "corner-dihedral-far-origin" / "dihedral-far-origin.obj"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Generated by test_sbr_corners.py (far mesh origin); do not edit."]
    triangles = dihedral_obj_triangles()
    for triangle in triangles:
        # repr(float) is the shortest exact decimal; numpy scalars would print as np.float64(...).
        lines += [
            "v " + " ".join(repr(float(c)) for c in vertex + FAR_ORIGIN_OFFSET_M)
            for vertex in triangle
        ]
    lines += [f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}" for i in range(len(triangles))]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def far_origin_pose_m() -> np.ndarray:
    """Mesh origin that puts the offset geometry's fold back on test_sar's target."""
    rotation = rotation_matrix(SBR_DIHEDRAL.attitude)
    return np.asarray(SBR_DIHEDRAL.position_m) - rotation @ FAR_ORIGIN_OFFSET_M


def far_origin_variant() -> dict:
    """The sbr dihedral from an OBJ whose origin lies 412 m from its geometry."""
    variant = build_dihedral_variant(load_config(test_sar.FD), "sbr")
    params = variant["models"][MESH_MODEL]["params"]
    params["mesh"] = {"obj": write_far_origin_obj(), "id": MESH_ID}
    variant["models"][MESH_MOTION_MODEL]["params"]["position_m"] = [
        float(v) for v in far_origin_pose_m()
    ]
    return variant


CORNER_RUNS = {
    "sbr": lambda: build_dihedral_variant(load_config(test_sar.FD), "sbr"),
    "po": lambda: build_dihedral_variant(load_config(test_sar.FD), "po"),
    "sbr-vv": lambda: dihedral_variant_with(polarization="vv"),
    "sbr-moving": lambda: dihedral_variant_with(velocity_m_s=MOVING_VELOCITY_MPS),
    "sbr-far-origin": far_origin_variant,
    "trihedral-sbr": lambda: trihedral_variant("sbr"),
    "trihedral-po": lambda: trihedral_variant("po"),
}


def trihedral_triple_area_m2(toward_radar_mesh, edge_m: float, samples: int) -> float:
    """GO effective aperture of the square trihedral's triple bounce, by ray counting.

    Parallel rays along -s fill a samples x samples grid over the projected
    aperture; each is traced against the three squares (planes x, y, z = 0, sides in
    [0, a]) and counted when it leaves after exactly three reflections. Every such
    ray returns along +s with the same path length, so sigma = 4 pi A^2 / lambda^2.
    """
    toward = unit(toward_radar_mesh)
    helper = np.array([0.0, 0.0, 1.0]) if abs(toward[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    first = unit(np.cross(toward, helper))
    second = np.cross(toward, first)
    corners = edge_m * np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=float
    )
    u_range = (corners @ first).min(), (corners @ first).max()
    v_range = (corners @ second).min(), (corners @ second).max()
    du = (u_range[1] - u_range[0]) / samples
    dv = (v_range[1] - v_range[0]) / samples
    u = u_range[0] + (np.arange(samples) + 0.5) * du
    v = v_range[0] + (np.arange(samples) + 0.5) * dv
    uu, vv = np.meshgrid(u, v, indexing="ij")
    position = 3 * edge_m * toward + uu.reshape(-1, 1) * first + vv.reshape(-1, 1) * second
    direction = np.broadcast_to(-toward, position.shape).copy()
    bounces = np.zeros(len(position), dtype=int)
    last = np.full(len(position), -1)
    active = np.ones(len(position), dtype=bool)
    for _ in range(4):
        best_t = np.full(len(position), np.inf)
        best_face = np.full(len(position), -1)
        for face in range(3):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = -position[:, face] / direction[:, face]
            hit = position + t[:, None] * direction
            others = [axis for axis in range(3) if axis != face]
            inside = np.all((hit[:, others] >= 0) & (hit[:, others] <= edge_m), axis=1)
            valid = active & (last != face) & (t > 1e-12) & inside & (t < best_t)
            best_t = np.where(valid, t, best_t)
            best_face = np.where(valid, face, best_face)
        hit_any = best_face >= 0
        rows = np.flatnonzero(hit_any)
        position[rows] += best_t[rows, None] * direction[rows]
        direction[rows, best_face[rows]] *= -1
        bounces += hit_any
        last = np.where(hit_any, best_face, last)
        active = hit_any
    escaped_after_three = (bounces == 3) & ~active
    return float(np.count_nonzero(escaped_after_three)) * du * dv


def trihedral_amplitudes_sqrt_m2(radar_m, wavelength_m: float) -> np.ndarray:
    """|S| = sqrt(4 pi) A_eff / lambda of the triple bounce for each radar position."""
    rotation = rotation_matrix(SBR_TRIHEDRAL.attitude)
    toward = np.asarray(radar_m, dtype=float) - np.asarray(SBR_TRIHEDRAL.position_m)
    areas = [
        trihedral_triple_area_m2(rotation.T @ row, TRIHEDRAL_EDGE_M, TRIHEDRAL_GO_SAMPLES)
        for row in toward
    ]
    return math.sqrt(4 * math.pi) * np.asarray(areas) / wavelength_m


def expected_peak_sqrt_w(phase_center_m, amplitudes_sqrt_m2) -> float:
    """mean_p A_p |S_p|, A_p the received amplitude for sigma = 1 at the phase center."""
    models = test_sar.load_models(test_sar.FD)
    timing = models["timing"]["params"]
    radar_m = test_sar.platform_positions_m(models)
    ranges_m = np.linalg.norm(radar_m - np.asarray(phase_center_m), axis=1)
    received = received_amplitude_sqrt_w(
        timing["peak_power_w"],
        models["tx_pattern"]["params"]["power_gain"],
        models["rx_pattern"]["params"]["power_gain"],
        1.0,
        C / timing["carrier_hz"],
        ranges_m,
        ranges_m,
        timing["tx_loss"],
    )
    return float(np.mean(received * amplitudes_sqrt_m2))


def trihedral_expected_peak_sqrt_w() -> float:
    """Closed-form FD peak of the trihedral's triple bounce at its corner."""
    models = test_sar.load_models(test_sar.FD)
    radar_m = test_sar.platform_positions_m(models)
    wavelength_m = C / models["timing"]["params"]["carrier_hz"]
    amplitudes = trihedral_amplitudes_sqrt_m2(radar_m, wavelength_m)
    return expected_peak_sqrt_w(SBR_TRIHEDRAL.phase_center_m, amplitudes)


def test_corner_reflector_case_setup():
    """Host-only guards: GO counter, trihedral pose, OBJ geometry and variant keys."""
    # The GO counter reproduces the closed-form boresight aperture sqrt(3) a^2.
    area_m2 = trihedral_triple_area_m2(TRIHEDRAL_BORESIGHT, TRIHEDRAL_EDGE_M, TRIHEDRAL_GO_SAMPLES)
    assert area_m2 == pytest.approx(math.sqrt(3) * TRIHEDRAL_EDGE_M**2, rel=5e-3), area_m2

    models = test_sar.load_models(test_sar.FD)
    radar_m = test_sar.platform_positions_m(models)
    rotation = rotation_matrix(SBR_TRIHEDRAL.attitude)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)
    toward_mean = unit(np.mean(radar_m, axis=0) - np.asarray(SBR_TRIHEDRAL.position_m))
    assert rotation @ TRIHEDRAL_BORESIGHT @ toward_mean > 1 - 1e-12
    assert SBR_TRIHEDRAL.triangle_count == SBR_TRIHEDRAL.tile_count == 54
    assert SBR_TRIHEDRAL.tile_bound == 54
    assert TRIHEDRAL_MAX_PATHS_PER_ROW == 36936
    resolution_m = finest_resolution_m(MESH_CASE["sar-fd-plate"])
    assert resolution_m / 4 >= TRIHEDRAL_MAX_TILE_M
    wavelength_m = C / models["timing"]["params"]["carrier_hz"]
    amplitudes = trihedral_amplitudes_sqrt_m2(radar_m, wavelength_m)
    boresight = math.sqrt(12 * math.pi) * TRIHEDRAL_EDGE_M**2 / wavelength_m
    print(
        f"trihedral: |S_p| / boresight {decibels(amplitudes.min() / boresight):+.4f}.."
        f"{decibels(amplitudes.max() / boresight):+.4f} dB, max_paths_per_row "
        f"{TRIHEDRAL_MAX_PATHS_PER_ROW}, sbr columns {SBR_TRIHEDRAL_COLUMNS}"
    )

    # The OBJ dihedral: the make_plate cells of both plates with outward normals.
    triangles = dihedral_obj_triangles()
    normals = [unit(np.cross(b - a, c - a)) for a, b, c in triangles]
    half = len(triangles) // 2
    np.testing.assert_allclose(normals[:half], [[0.0, 0.0, 1.0]] * half, atol=1e-12)
    np.testing.assert_allclose(normals[half:], [[0.0, 1.0, 0.0]] * half, atol=1e-12)
    # The far origin is outside the TOA support (+-150 m of range), the fold is not.
    assert np.linalg.norm(far_origin_pose_m() - np.asarray(SBR_DIHEDRAL.position_m)) > 400.0
    np.testing.assert_allclose(
        far_origin_pose_m() + rotation_matrix(SBR_DIHEDRAL.attitude) @ FAR_ORIGIN_OFFSET_M,
        SBR_DIHEDRAL.position_m,
        atol=1e-9,
    )

    for name in ("sbr-vv", "sbr-moving", "trihedral-sbr", "trihedral-po"):
        variant = CORNER_RUNS[name]()
        assert not numeric_strings(variant), numeric_strings(variant)
        text = yaml.dump(variant, Dumper=_ConfigDumper, sort_keys=False)
        assert yaml.load(text, Loader=_ConfigLoader) == variant
    solver = solver_params(CORNER_RUNS["trihedral-sbr"]())
    assert "max_bounces" not in solver and solver["method"] == "sbr"
    assert all(float(np.float32(v)) == v for v in MOVING_VELOCITY_MPS)


def path_rows(run, mesh_object: MeshObject, name: str):
    """Per block: written rows and the per-column bounce_order labels."""
    case = mesh_case(mesh_object, name)
    for block in written_blocks(run):
        orders = written_carrier_field(run, block, "bounce_order").reshape(-1)
        yield written_rows(run, block, case), orders


@pytest.mark.parametrize("polarization", ["hh", "vv"])
def test_dihedral_path_carriers_have_the_polarization_sign(dihedral_runs, polarization):
    """Per row, sum_i A_i exp(-j 2k (|p - x_i| - R_fold)) over the order-2 carriers.

    x_i are the written path carriers (equivalent points, |p - x_i| = L_i / 2), so the
    sum is the coherent double bounce referenced to twice the fold range: real, of
    magnitude 4 sqrt(pi) a b sin(45 deg - |alpha_p|) / lambda, positive for scene HH
    (E horizontal, normal to the vertical fold, as a plate) and negative for VV (E
    along the fold). Tolerances 0.05 rad and 0.5 dB.
    """
    run = dihedral_runs("sbr" if polarization == "hh" else "sbr-vv")
    fold_m = np.asarray(SBR_DIHEDRAL.position_m)
    expected_rad = 0.0 if polarization == "hh" else math.pi
    worst_rad, worst_db, rows = 0.0, 0.0, 0
    for written, orders in path_rows(run, SBR_DIHEDRAL, f"dihedral-{polarization}"):
        paths = orders >= 2
        assert np.any(paths), "no order-2 carriers written"
        for row in range(len(written["time_s"])):
            radar_m = written["tx_m"][row]
            wavenumber = 2 * math.pi * written["carrier_hz"][row] / C
            fold_range_m = float(np.linalg.norm(radar_m - fold_m))
            ranges_m = np.linalg.norm(written["tiles_m"][row][paths] - radar_m, axis=1)
            total = complex(
                np.sum(
                    written["amplitude"][row][paths]
                    * np.exp(-2j * wavenumber * (ranges_m - fold_range_m))
                )
            )
            expected = float(
                dihedral_amplitudes_sqrt_m2(radar_m[None, :], C / written["carrier_hz"][row])[0]
            )
            phase_rad = abs(
                math.remainder(math.atan2(total.imag, total.real) - expected_rad, 2 * math.pi)
            )
            worst_rad = max(worst_rad, phase_rad)
            worst_db = max(worst_db, abs(decibels(abs(total) / expected)))
            rows += 1
    print(
        f"dihedral {polarization}: {rows} rows, worst phase {worst_rad:.3e} rad, "
        f"|dB| {worst_db:.3f}"
    )
    assert rows > 0
    assert worst_rad <= PATH_SUM_PHASE_TOLERANCE_RAD
    assert worst_db <= DOUBLE_BOUNCE_DB_TOLERANCE


def test_moving_dihedral_carriers_follow_the_pose(dihedral_runs):
    """Tiles step by v dt between rows; path carriers sit at the moving fold's range.

    Tile carriers are mesh-fixed centroids, so they move by exactly v (t_r+1 - t_r)
    (tolerance 1e-9 m). A path carrier's equivalent point depends on the radar,
    so it does not move rigidly; its range |e - p| = L / 2 equals the range from p to
    the fold line at c(t) within the path spread |x_t|^2 / (2R) <= 3.8e-5 m (tolerance
    1e-4 m; a fold left at its epoch pose is off by up to 2.3 mm). Every used carrier
    carries the pose velocity.
    """
    run = dihedral_runs("sbr-moving")
    moving = MeshObject(**{**SBR_DIHEDRAL.__dict__, "velocity_m_s": MOVING_VELOCITY_MPS})
    velocity = np.asarray(MOVING_VELOCITY_MPS)
    tiles = SBR_DIHEDRAL.tile_count
    worst_step_m, worst_range_m, steps = 0.0, 0.0, 0
    for block in written_blocks(run):
        written = written_rows(run, block, mesh_case(moving, "dihedral-moving"))
        orders = written_carrier_field(run, block, "bounce_order").reshape(-1)
        assert np.all(orders[:tiles] == 1), "the first tile_count columns are the PO tiles"
        written_velocity = written_carrier_field(run, block, "velocity").reshape(
            len(written["time_s"]), len(orders), 3
        )
        for row, time_s in enumerate(written["time_s"]):
            used = written["amplitude"][row] != 0
            if row > 0:
                step_m = written["tiles_m"][row, :tiles] - written["tiles_m"][row - 1, :tiles]
                expected_m = velocity * (time_s - written["time_s"][row - 1])
                worst_step_m = max(worst_step_m, float(np.max(np.abs(step_m - expected_m))))
                steps += 1
            radar_m = written["tx_m"][row]
            fold_m = mesh_origin_m(moving, time_s)
            fold_range_m = float(np.linalg.norm((radar_m - fold_m)[:2]))
            path_columns = used & (np.arange(len(orders)) >= tiles)
            ranges_m = np.linalg.norm(written["tiles_m"][row][path_columns] - radar_m, axis=1)
            assert ranges_m.size > 0
            worst_range_m = max(worst_range_m, float(np.max(np.abs(ranges_m - fold_range_m))))
            used_velocity = written_velocity[row][used]
            np.testing.assert_array_equal(
                used_velocity, np.broadcast_to(velocity, used_velocity.shape)
            )
    print(
        f"moving dihedral: worst tile step {worst_step_m:.3e} m, path range {worst_range_m:.3e} m"
    )
    assert steps > 0
    assert worst_step_m <= POSITION_STEP_TOLERANCE_M
    assert worst_range_m <= MOVING_PATH_RANGE_TOLERANCE_M


def test_unused_slots_are_zero_at_tile_zero(dihedral_runs):
    """Slots a row does not use: amplitude exactly 0 at tile 0's centroid.

    Columns after the tiles are path slots. In each row the slots with amplitude 0
    must sit at the position of column 0 (tile 0) within 1e-9 m; every position is
    finite; a row uses at most max_paths_per_row slots, and some stay unused.
    """
    run = dihedral_runs("sbr")
    tiles = SBR_DIHEDRAL.tile_count
    unused_total, worst_m = 0, 0.0
    for written, orders in path_rows(run, SBR_DIHEDRAL, "dihedral-hh"):
        assert np.all(orders[:tiles] == 1), "the first tile_count columns are the PO tiles"
        assert np.all(np.isfinite(written["tiles_m"]))
        for row in range(len(written["time_s"])):
            slots = written["amplitude"][row][tiles:]
            positions_m = written["tiles_m"][row][tiles:]
            unused = slots == 0
            assert np.count_nonzero(~unused) <= SBR_MAX_PATHS_PER_ROW
            if np.any(unused):
                offsets_m = positions_m[unused] - written["tiles_m"][row][0]
                worst_m = max(worst_m, float(np.max(np.abs(offsets_m))))
            unused_total += int(np.count_nonzero(unused))
    print(f"unused slots: {unused_total} (row, slot) pairs, worst offset {worst_m:.3e} m")
    assert unused_total > 0
    assert worst_m <= SLOT_POSITION_TOLERANCE_M


def test_far_mesh_origin_runs_and_matches_the_procedural_dihedral(dihedral_runs):
    """An OBJ with its origin 412 m from its geometry runs like the procedural dihedral.

    It must run, peak on the fold pixel, and give the procedural dihedral's fold-pixel
    value within 0.05 dB.

    The posed geometry is the same; only the triangulation differs, and GO/PO and the
    PO tile sum do not depend on it (tessellation invariance).
    """
    far = test_sar.Image(dihedral_runs("sbr-far-origin"))
    procedural = test_sar.Image(dihedral_runs("sbr"))
    assert far.peak() == SBR_DIHEDRAL_PIXEL
    difference_db = decibels(
        float(far.magnitude[SBR_DIHEDRAL_PIXEL]) / float(procedural.magnitude[SBR_DIHEDRAL_PIXEL])
    )
    print(f"far origin / procedural at the fold pixel: {difference_db:+.4f} dB")
    assert abs(difference_db) <= FAR_ORIGIN_DB_TOLERANCE


def test_trihedral_triple_bounce_at_corner_pixel(dihedral_runs):
    """max_bounces 3 (the default): the sbr image peaks on the corner's pixel (+-0.5 pixel)."""
    picture = test_sar.Image(dihedral_runs("trihedral-sbr"))
    iy, ix = picture.peak()
    position = picture.scene_m[iy, ix]
    corner = SBR_TRIHEDRAL.phase_center_m
    print(f"trihedral sbr: peak {(iy, ix)}")
    assert abs(position[0] - corner[0]) < 0.5 * picture.pixel_m[0], (position, corner)
    assert abs(position[1] - corner[1]) < 0.5 * picture.pixel_m[1], (position, corner)
    assert (iy, ix) == SBR_DIHEDRAL_PIXEL


def test_trihedral_triple_bounce_matches_radar_equation(dihedral_runs):
    """|sbr image - po image| at the corner pixel against the GO triple bounce, 0.5 dB.

    sigma_p = 4 pi A_eff(s_p)^2 / lambda^2 with A_eff counted by GO for each pulse
    (sqrt(3) a^2 at boresight: 12 pi a^4 / lambda^2); the aperture spans +-5.8 mrad.
    """
    sbr_picture = test_sar.Image(dihedral_runs("trihedral-sbr"))
    po_picture = test_sar.Image(dihedral_runs("trihedral-po"))
    multiple = sbr_picture.values.astype(np.complex128) - po_picture.values.astype(np.complex128)
    measured = float(np.abs(multiple[SBR_DIHEDRAL_PIXEL]))
    expected = trihedral_expected_peak_sqrt_w()
    difference_db = decibels(measured / expected)
    print(
        f"trihedral: multi-bounce {measured:.7e}, equation {expected:.7e}, {difference_db:+.4f} dB"
    )
    assert abs(difference_db) <= DOUBLE_BOUNCE_DB_TOLERANCE


def sbr_refusal_variant(name: str) -> dict:
    """The dihedral sbr variant (test_sar FD overrides applied) with one invalid setting."""
    canonical = load_config(test_sar.FD)
    variant = build_mesh_variant(canonical, SBR_DIHEDRAL, carriers=SBR_DIHEDRAL_COLUMNS)
    params = sbr_solver_params("hh", SBR_MAX_PATHS_PER_ROW, DIHEDRAL_MAX_BOUNCES)
    if name == "sbr-path-overflow":
        params["max_paths_per_row"] = 1  # the dihedral has hundreds of order-2 paths
    elif name == "sbr-missing-max-paths":
        del params["max_paths_per_row"]
    elif name == "po-with-sbr-keys":
        params["method"] = "po"
    elif name.startswith("anchors-"):
        params["discovery"] = {"anchors": int(name.rsplit("-", 1)[1])}
    set_solver(variant, params)
    complex_models = variant["models"][MECHANISM_MODEL]["models"]
    if name == "sbr-missing-platform":
        del complex_models["platform"]
    elif name == "sbr-mismatched-platform":
        # A second platform, 2 km along track from the one the schedule stage flies: the
        # stage discovers at its anchors, so the first block's looks lie outside them.
        offset = copy.deepcopy(variant["models"][complex_models["platform"]])
        offset["params"]["entity_id"] = offset["params"]["entity_id"] + 1
        offset["params"]["position_m"][0] += 2000.0
        variant["models"]["offset_platform"] = offset
        complex_models["platform"] = "offset_platform"
    apply_overrides(variant, SBR_DIHEDRAL_OVERRIDES)
    return variant


SBR_REFUSALS = {
    "sbr-path-overflow": r"work_?limit|max_paths_per_row|exceed",
    "sbr-missing-max-paths": r"max_paths_per_row|required|missing",
    "po-with-sbr-keys": r"max_bounces|max_paths_per_row|unknown|not allowed|sbr",
    "sbr-missing-platform": r"platform|slot|bind|missing",
    "sbr-mismatched-platform": r"look span|anchors",
}


@pytest.mark.parametrize("name", list(SBR_REFUSALS))
def test_complex_stage_refuses_sbr_settings(run_refused, name):
    """Invalid sbr settings are refused, never truncated or ignored."""
    config = write_config(sbr_refusal_variant(name), f"corner-refuse-{name}", test_sar.FD)
    code, diagnostics, run = run_refused(config, f"corner-refuse-{name}")
    print(f"{name}: exit {code}: {diagnostics.strip()[-300:]}")
    assert_refused(code, diagnostics, run, SBR_REFUSALS[name])


@pytest.mark.parametrize("anchors, expected", [(3, [0, 4, 7]), (100, list(range(8)))])
def test_discovery_anchors_span_the_collection(run_refused, anchors, expected):
    """A count places anchors by look-direction coverage, first and last included.

    The 8-pulse dihedral collection on a straight pass: after transmissions 0 and 7, the
    look direction farthest from both is transmission 4's, and an anchor count at or above
    the transmission count uses every one. The discovery log line carries the indices; the
    candidates fit the slots.
    """
    name = f"anchors-{anchors}"
    config = write_config(sbr_refusal_variant(name), f"discovery-{name}", test_sar.FD)
    code, diagnostics, run = run_refused(config, f"discovery-{name}")
    assert code == 0, f"curf-run exited {code} in {run.directory}:\n{diagnostics[-2000:]}"
    lines = [line for line in diagnostics.splitlines() if "complex_scene SBR discovery" in line]
    assert len(lines) == 1, diagnostics[-2000:]
    report = json.loads(lines[0].split("complex_scene SBR discovery ", 1)[1])
    print(f"{name}: {report}")
    assert report["anchors"] == expected
    assert 0 < report["candidates"] <= report["slots"] == SBR_MAX_PATHS_PER_ROW
