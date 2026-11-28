# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PO mesh targets in the pipeline: procedural PEC plates and spheres (method po).

A procedural PEC plate or sphere (the `mesh` parameters, solver method po)
replaces the point target. Each case runs twice with the same overrides: the
mesh variant, and the canonical point path with one point of RCS sigma_PO at
the object's phase center. sigma_PO is closed-form PO for the plate and the
fixed SPHERE_PO_RATIO_DB for the sphere, never the stage's output. Each mesh
image or range-Doppler map must peak at the predicted pixel or bin, with the
amplitude of the point reference (within 0.2 dB), and the FD and TD mesh peaks
must agree within 0.1 dB.

Writer-only cases check the written tiles' phase, shadowing, attitude and
motion; the tile-count refusals check that the stage never truncates its tiles.
"""

import copy
import math

import numpy as np
import pytest
import test_pd  # target placements and readers of the PD checks
import test_sar  # target placement, grid and readers of the SAR checks
import yaml
from complex_scene_variants import (
    AUTHORED_CARRIER_CAPACITY,
    MESH_CASE,
    MESH_CASES,
    MESH_ID,
    MESH_MODEL,
    MESH_MOTION_MODEL,
    PEAK_DB_TOLERANCE,
    POSITION_STEP_TOLERANCE_M,
    SPHERE_KA,
    SPHERE_PO_RATIO_DB,
    C,
    MeshCase,
    MeshObject,
    _ConfigDumper,
    _ConfigLoader,
    assert_refused,
    build_mesh_variant,
    decibels,
    edge_lengths,
    finest_resolution_m,
    flow_yaml,
    load_config,
    mesh_origin_m,
    numeric_strings,
    parabolic_offset,
    peak,
    plate_object,
    plate_triangles,
    point_scatter_stage,
    point_scene_model,
    point_target,
    processed_magnitude,
    quaternion_from_rotation,
    rotation_matrix,
    solver_params,
    transmissions_per_block,
    unit,
    without_sar_target,
    write_config,
    write_mesh_variant,
    written_blocks,
    written_carrier_field,
    written_columns,
    written_rows,
)
from radar_physics import received_amplitude_sqrt_w

FD_TD_DB_TOLERANCE = 0.1  # mesh FD peak against mesh TD peak

# The plate's PO amplitude may change over the SAR aperture by at most this.
PLATE_ASPECT_VARIATION_DB = 0.02

# Phase, shadowing, attitude and motion checks.
PEAK_PHASE_TOLERANCE_RAD = 1e-2  # SAR plate image phase against the point reference
CARRIER_SUM_PHASE_TOLERANCE_RAD = 1e-3  # sum of written plate tiles against closed-form S_p
CARRIER_SUM_DB_TOLERANCE = 0.01
SHADOW_MARGIN_M = 1e-4  # tiles whose shadow ray passes this close to a plate edge are excluded

# The posed plate: rolled about its normal and moving; the velocity components
# are exact in float32, so the f32 carrier velocity carries them unchanged.
POSED_PLATE_ROLL_RAD = math.radians(30.0)
POSED_PLATE_VELOCITY_MPS = (2.0, -1.0, 0.5)

# The radar direction in the dihedral frame: behind the y = 0 plate (s_y < 0)
# and above the z = 0 plate (s_z > 0), so the z = 0 tiles with y < w/2 are hidden.
DIHEDRAL_VIEW = np.array([0.0, -1.0, 2.0]) / math.sqrt(5)


# ---------------------------------------------------------------------------
# Geometry: the shadowing dihedral and closed-form PO
# ---------------------------------------------------------------------------


def dihedral_attitude(toward_radar) -> tuple[float, ...]:
    """Attitude that shows the dihedral-frame direction DIHEDRAL_VIEW to a horizontal toward_radar.

    Local (0, -1, 2)/sqrt 5 maps to the radar direction u and local
    (0, 2, 1)/sqrt 5 to scene +z, so local y maps to (-u + 2 up)/sqrt 5, local
    z to (2u + up)/sqrt 5, and the fold (local x) to up x u, horizontal.
    """
    u = unit(toward_radar)
    assert abs(u[2]) < 1e-12
    up = np.array([0.0, 0.0, 1.0])
    y_axis = (-u + 2 * up) / math.sqrt(5)
    z_axis = (2 * u + up) / math.sqrt(5)
    return quaternion_from_rotation(np.column_stack([np.cross(y_axis, z_axis), y_axis, z_axis]))


def dihedral_object(
    fold_center_m,
    toward_radar,
    fold_length_m,
    plate_width_m,
    subdivisions,
    max_tile_m,
    polarization,
) -> MeshObject:
    """A stationary PEC right dihedral (make_dihedral) seen along DIHEDRAL_VIEW.

    Each face is subdivisions^2 cells of two triangles, all within max_tile_m,
    so nothing splits and N = 2 faces x 2 subdivisions^2 under any rule.
    """
    face = plate_triangles(fold_length_m, plate_width_m, subdivisions)
    assert max(max(edge_lengths(triangle)) for triangle in face) < max_tile_m
    triangle_count = 2 * len(face)
    position = tuple(float(v) for v in fold_center_m)
    return MeshObject(
        shape="dihedral",
        procedural={
            "shape": "dihedral",
            "fold_length_m": fold_length_m,
            "plate_width_m": plate_width_m,
            "subdivisions": subdivisions,
        },
        position_m=position,
        velocity_m_s=(0.0, 0.0, 0.0),
        attitude=dihedral_attitude(toward_radar),
        phase_center_m=position,
        max_tile_m=max_tile_m,
        polarization=polarization,
        triangle_count=triangle_count,
        tile_count=triangle_count,
        tile_bound=triangle_count,
    )


def po_amplitudes_sqrt_m2(
    mesh_object: MeshObject, radar_m, times_s, wavelength_m: float
) -> np.ndarray:
    """Closed-form monostatic PO amplitude |S| of the object for each radar position.

    Plate, side a along mesh x and b along mesh y, normal +z, with s the unit
    vector from its center toward the radar in the mesh frame:
        S = sqrt(4 pi) / lambda * a b * s_z * sinc(k a s_x) * sinc(k b s_y),  sinc u = sin u / u
    (the plate pattern on both axes; far field, D^2 / lambda << R here).
    Sphere: S = sqrt(pi a^2 * 10^(ratio / 10)) with SPHERE_PO_RATIO_DB, for every aspect.
    """
    if mesh_object.shape == "sphere":
        radius_m = mesh_object.procedural["radius_m"]
        sigma_m2 = math.pi * radius_m**2 * 10 ** (SPHERE_PO_RATIO_DB / 10)
        return np.full(len(times_s), math.sqrt(sigma_m2))

    width_m, height_m = mesh_object.procedural["width_m"], mesh_object.procedural["height_m"]
    wavenumber = 2 * math.pi / wavelength_m
    centers_m = np.asarray(mesh_object.position_m) + np.outer(times_s, mesh_object.velocity_m_s)
    toward = np.asarray(radar_m, dtype=float) - centers_m
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    local = toward @ rotation_matrix(mesh_object.attitude)  # each row is R^T s
    return (
        math.sqrt(4 * math.pi)
        / wavelength_m
        * width_m
        * height_m
        * local[:, 2]
        * np.sinc(wavenumber * width_m * local[:, 0] / math.pi)
        * np.sinc(wavenumber * height_m * local[:, 1] / math.pi)
    )


def phase_center_ranges_m(mesh_object: MeshObject, radar_m, times_s) -> np.ndarray:
    """Monostatic range from each radar position to the moving phase center."""
    centers_m = np.asarray(mesh_object.phase_center_m) + np.outer(times_s, mesh_object.velocity_m_s)
    return np.linalg.norm(np.asarray(radar_m, dtype=float) - centers_m, axis=1)


# ---------------------------------------------------------------------------
# Mesh cases
# ---------------------------------------------------------------------------

SAR_MESH_CASES = [case for case in MESH_CASES if case.product == "sar"]
PD_MESH_CASES = [case for case in MESH_CASES if case.product == "pd"]


def build_diagnostic_cases() -> list[MeshCase]:
    """Writer-only SAR FD cases, checked from the written carriers; no point reference.

    - sar-fd-plate-posed: a 0.08 x 0.04 m plate on test_sar's target, facing
      the aperture center, rolled 30 deg about its normal and moving at
      (2, -1, 0.5) m/s. Bisection gives 6 tiles; the midpoint bound is 8.
    - sar-fd-dihedral-shadow: a 0.2 x 0.2 m dihedral, 8 x 8 cells per face
      (256 tiles), fold center on the target, seen along DIHEDRAL_VIEW.

    predicted_peak is not checked for these cases.
    """
    sar_models = test_sar.load_models(test_sar.FD)
    target_m = np.array(test_sar.TARGET_M)
    toward_aperture = np.mean(test_sar.platform_positions_m(sar_models), axis=0) - target_m
    posed_plate = plate_object(
        target_m,
        toward_aperture,
        0.08,
        0.04,
        1,
        0.05,
        "hh",
        roll_rad=POSED_PLATE_ROLL_RAD,
        velocity_m_s=POSED_PLATE_VELOCITY_MPS,
    )
    dihedral = dihedral_object(target_m, toward_aperture, 0.2, 0.2, 8, 0.05, "hh")
    overrides = without_sar_target(test_sar.fd_overrides(1.0))
    pixel = (test_sar.TARGET_INDEX, test_sar.TARGET_INDEX)
    return [
        MeshCase(name, "sar", "fd", test_sar.FD, mesh_object, overrides, pixel)
        for name, mesh_object in (
            ("sar-fd-plate-posed", posed_plate),
            ("sar-fd-dihedral-shadow", dihedral),
        )
    ]


DIAGNOSTIC_CASES = build_diagnostic_cases()
DIAGNOSTIC_CASE = {case.name: case for case in DIAGNOSTIC_CASES}
PLATE_CARRIER_CASES = [MESH_CASE["sar-fd-plate"], MESH_CASE["sar-td-plate"]] + [
    DIAGNOSTIC_CASE["sar-fd-plate-posed"]
]


def collection(case: MeshCase) -> tuple[np.ndarray, np.ndarray, float]:
    """(radar position per pulse [P, 3], pulse times since the epoch [P], wavelength) of a case."""
    if case.product == "sar":
        models = test_sar.load_models(case.config)
        wavelength_m = C / models["timing"]["params"]["carrier_hz"]
        return test_sar.platform_positions_m(models), test_sar.pulse_times_s(models), wavelength_m
    radar = test_pd.Radar(case.config)
    platform = load_config(case.config)["models"]["platform"]
    # A linear platform without velocity_m_s is static (curf.simulation.platform.linear).
    assert platform["type"] == "curf.simulation.platform.linear"
    assert not any(platform["params"].get("velocity_m_s", [0.0, 0.0, 0.0])), platform
    radar_m = np.tile(np.asarray(platform["params"]["position_m"], dtype=float), (radar.pulses, 1))
    return radar_m, radar.pulse_times_s, radar.wavelength_m


def reference_rcs_m2(case: MeshCase) -> float:
    """sigma_PO of the point reference: the square of the collection-mean PO amplitude."""
    radar_m, times_s, wavelength_m = collection(case)
    amplitudes = po_amplitudes_sqrt_m2(case.mesh_object, radar_m, times_s, wavelength_m)
    return float(np.mean(amplitudes) ** 2)


def point_reference_overrides(case: MeshCase) -> list[str]:
    """The case's overrides plus one point of sigma_PO at the phase center, on the point scene."""
    mesh_object = case.mesh_object
    target = point_target(
        mesh_object.phase_center_m, mesh_object.velocity_m_s, reference_rcs_m2(case)
    )
    scene = point_scene_model(load_config(case.config))
    return [*case.overrides, f"models.{scene}.params.targets={flow_yaml([target])}"]


def radar_equation_peak(case: MeshCase) -> float:
    """Closed-form peak of the mesh product, from the radar equation and the PO amplitudes.

    SAR (test_sar.expected_peak_sqrt_w): the pulse mean of the received
    amplitude sqrt(Pt Gt Gr lambda^2 / ((4 pi)^3 R_p^4 L_tx)) |S_p|, times the
    finite TD sampling gain for TD. PD (test_pd processing gains):
    0.8739 * sum(chip^2) * sum_p hamming_p A_p, with A_p the same received amplitude.
    """
    radar_m, times_s, wavelength_m = collection(case)
    ranges_m = phase_center_ranges_m(case.mesh_object, radar_m, times_s)
    amplitudes = np.abs(po_amplitudes_sqrt_m2(case.mesh_object, radar_m, times_s, wavelength_m))
    if case.product == "pd":
        radar = test_pd.Radar(case.config)
        received = radar.echo_voltage(ranges_m, ranges_m, 1.0, test_pd.TX_LOSS) * amplitudes
        compression = test_pd.COMPRESSION_SCALE * np.sum(test_pd.BARKER13**2)
        return float(compression * np.sum(radar.hamming() * received))

    models = test_sar.load_models(case.config)
    timing = models["timing"]["params"]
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
    peak_sqrt_w = float(np.mean(received * amplitudes))
    return peak_sqrt_w * test_sar.td_sampling_gain(models) if case.mode == "td" else peak_sqrt_w


# ---------------------------------------------------------------------------
# Mesh case setup (host only; runs nothing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", MESH_CASES, ids=lambda case: case.name)
def test_mesh_case_setup(case):
    """Guards the mesh cases themselves: pose, tiles, sigma_PO and the variant.

    The attitude turns the plate's normal to the mean radar position; the
    sphere's specular point is the phase center at SPHERE_KA; tiles are at
    most a quarter of the finest resolution; the plate's PO
    amplitude changes by < 0.02 dB over the collection; SAR phase centers are
    test_sar's target, which its closed forms assume; and the variant config
    holds the mesh and solver parameters and every override path.
    """
    mesh_object = case.mesh_object
    radar_m, times_s, wavelength_m = collection(case)
    mean_radar_m = np.mean(radar_m, axis=0)
    rotation = rotation_matrix(mesh_object.attitude)
    assert abs(np.linalg.norm(mesh_object.attitude) - 1) < 1e-12
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)

    position_m = np.asarray(mesh_object.position_m)
    if mesh_object.shape == "plate":
        assert rotation[:, 2] @ unit(mean_radar_m - position_m) > 1 - 1e-12
        assert mesh_object.phase_center_m == mesh_object.position_m
    else:
        radius_m = mesh_object.procedural["radius_m"]
        assert 2 * math.pi / wavelength_m * radius_m == pytest.approx(SPHERE_KA, rel=1e-12)
        specular_m = position_m + radius_m * unit(mean_radar_m - position_m)
        np.testing.assert_allclose(specular_m, mesh_object.phase_center_m, rtol=0, atol=1e-9)
    if case.product == "sar":
        assert mesh_object.phase_center_m == tuple(test_sar.TARGET_M)

    resolution_m = finest_resolution_m(case)
    assert mesh_object.max_tile_m <= resolution_m / 4, (mesh_object.max_tile_m, resolution_m)

    amplitudes = po_amplitudes_sqrt_m2(mesh_object, radar_m, times_s, wavelength_m)
    assert np.all(amplitudes > 0)
    variation_db = 20 * math.log10(amplitudes.max() / amplitudes.min())
    assert variation_db < PLATE_ASPECT_VARIATION_DB
    toward = radar_m - (position_m + np.outer(times_s, mesh_object.velocity_m_s))
    local = (toward / np.linalg.norm(toward, axis=1, keepdims=True)) @ rotation
    aspect_mrad = 1e3 * np.arcsin(local[:, 0])  # plate: off broadside in its width direction
    sigma_m2 = reference_rcs_m2(case)
    aspect = ""
    if mesh_object.shape == "plate":
        aspect = f"aspect {aspect_mrad.min():+.3f}..{aspect_mrad.max():+.3f} mrad, "
    print(
        f"{case.name}: sigma_PO {sigma_m2:.6g} m^2 ({10 * math.log10(sigma_m2):+.3f} dBsm), "
        f"{aspect}PO variation {variation_db:.4f} dB, tiles {mesh_object.tile_count} "
        f"(bound {mesh_object.tile_bound}), max_tile_m {mesh_object.max_tile_m} "
        f"<= {resolution_m / 4:.4f} m"
    )

    canonical = load_config(case.config)
    variant = build_mesh_variant(canonical, mesh_object)
    assert not numeric_strings(variant), numeric_strings(variant)
    params = variant["models"][MESH_MODEL]["params"]
    assert set(params) == {"epoch_gps_ns", "mesh"}
    assert variant["models"][MESH_MODEL]["models"] == {"kinematics": [MESH_MOTION_MODEL]}
    point_scene = canonical["models"][point_scene_model(canonical)]["params"]
    assert params["epoch_gps_ns"] == point_scene["epoch_gps_ns"]
    solver = solver_params(variant)
    assert set(solver) == {"method", "polarization", "max_tile_m", "shadowing"}
    stage = variant["stages"][point_scatter_stage(canonical)]
    assert "capacity" not in stage, "the complex stage derives its capacity"
    rows = transmissions_per_block(canonical) * mesh_object.tile_bound
    assert variant["execution"]["work_limits"]["max_carriers"] >= rows
    for override in case.overrides:
        section, name = override.split("=", 1)[0].split(".")[:2]
        assert name in variant[section], f"{override} names a missing {section} entry"
    for override in point_reference_overrides(case):
        section, name = override.split("=", 1)[0].split(".")[:2]
        assert name in canonical[section], f"{override} names a missing {section} entry"
    text = yaml.dump(variant, Dumper=_ConfigDumper, sort_keys=False)
    assert yaml.load(text, Loader=_ConfigLoader) == variant


# ---------------------------------------------------------------------------
# Mesh runs and checks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mesh_runs(run_pipeline):
    """(point reference, mesh) runs of a case, each run once per module; failures are remembered."""
    cache: dict[str, object] = {}

    def get(case: MeshCase):
        if case.name not in cache:
            try:
                point = run_pipeline(
                    case.config,
                    f"mesh-point-{case.name}",
                    point_reference_overrides(case),
                )
                mesh = run_pipeline(
                    write_mesh_variant(case),
                    f"mesh-{case.name}",
                    list(case.overrides),
                )
                cache[case.name] = (point, mesh)
            except pytest.fail.Exception as error:
                cache[case.name] = error
        result = cache[case.name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


def product_peak(run, case) -> tuple[tuple[int, ...], float]:
    """(index, magnitude) of the peak of |SAR image| [y, x] or |RD map| [Doppler, range]."""
    magnitude = processed_magnitude(run, case)
    index = peak(magnitude)
    return index, float(magnitude[index])


@pytest.mark.parametrize("case", SAR_MESH_CASES, ids=lambda case: case.name)
def test_sar_mesh_peak_at_predicted_pixel(mesh_runs, case):
    """The mesh image peaks on the phase center's pixel (+-0.5 pixel), as the point reference does.

    The phase center lies on a pixel center, so the brightest pixel's scene
    position must be within half a pixel of it in x and y.
    """
    point_run, mesh_run = mesh_runs(case)
    picture = test_sar.Image(mesh_run)
    iy, ix = picture.peak()
    position = picture.scene_m[iy, ix]
    center = case.mesh_object.phase_center_m
    offsets = (
        parabolic_offset(picture.magnitude[:, ix], iy),
        parabolic_offset(picture.magnitude[iy, :], ix),
    )
    print(f"{case.name}: peak {(iy, ix)}, sub-pixel (y, x) {offsets[0]:+.3f} {offsets[1]:+.3f}")
    assert abs(position[0] - center[0]) < 0.5 * picture.pixel_m[0], (position, center)
    assert abs(position[1] - center[1]) < 0.5 * picture.pixel_m[1], (position, center)
    assert (iy, ix) == case.predicted_peak
    assert (iy, ix) == test_sar.Image(point_run).peak()


@pytest.mark.parametrize("case", PD_MESH_CASES, ids=lambda case: case.name)
def test_pd_mesh_peak_at_predicted_bin(mesh_runs, case):
    """The mesh range-Doppler map peaks on the phase center's range sample and Doppler bin."""
    point_run, mesh_run = mesh_runs(case)
    mesh_index, _ = product_peak(mesh_run, case)
    point_index, _ = product_peak(point_run, case)
    assert mesh_index == case.predicted_peak, (mesh_index, case.predicted_peak)
    assert point_index == case.predicted_peak, (point_index, case.predicted_peak)


@pytest.mark.parametrize("case", MESH_CASES, ids=lambda case: case.name)
def test_mesh_peak_matches_point_reference(mesh_runs, case):
    """|20 log10(mesh peak / point peak)| <= 0.2 dB, with sigma_PO at the phase center."""
    point_run, mesh_run = mesh_runs(case)
    _, point_value = product_peak(point_run, case)
    _, mesh_value = product_peak(mesh_run, case)
    assert point_value > 0, f"point reference product is all zero in {point_run.directory}"
    assert mesh_value > 0, f"mesh product is all zero in {mesh_run.directory}"
    difference_db = decibels(mesh_value / point_value)
    print(f"{case.name}: mesh {mesh_value:.7e}, point {point_value:.7e}, {difference_db:+.4f} dB")
    assert abs(difference_db) <= PEAK_DB_TOLERANCE, (
        f"{case.name}: mesh peak {difference_db:+.4f} dB from the point reference "
        f"(mesh {mesh_run.directory}, point {point_run.directory})"
    )


@pytest.mark.parametrize("case", MESH_CASES, ids=lambda case: case.name)
def test_mesh_peak_matches_radar_equation(mesh_runs, case):
    """|20 log10(mesh peak / closed-form peak)| <= 0.2 dB, from received_amplitude_sqrt_w."""
    _, mesh_run = mesh_runs(case)
    _, mesh_value = product_peak(mesh_run, case)
    expected = radar_equation_peak(case)
    assert mesh_value > 0, f"mesh product is all zero in {mesh_run.directory}"
    difference_db = decibels(mesh_value / expected)
    print(f"{case.name}: mesh {mesh_value:.7e}, equation {expected:.7e}, {difference_db:+.4f} dB")
    assert abs(difference_db) <= PEAK_DB_TOLERANCE, f"{case.name}: {difference_db:+.4f} dB"


@pytest.mark.parametrize("shape", ["plate", "sphere"])
def test_mesh_fd_and_td_peaks_agree(mesh_runs, shape):
    """Same object, same grid: the same pixel, and TD / (FD * TD sampling gain) within 0.1 dB.

    test_sar's finite TD sampling gain (about -0.02 dB here) is the documented
    TD/FD ratio of a point; it is divided out.
    """
    fd_case, td_case = MESH_CASE[f"sar-fd-{shape}"], MESH_CASE[f"sar-td-{shape}"]
    fd_index, fd_value = product_peak(mesh_runs(fd_case)[1], fd_case)
    td_index, td_value = product_peak(mesh_runs(td_case)[1], td_case)
    gain = test_sar.td_sampling_gain(test_sar.load_models(test_sar.TD))
    difference_db = decibels(td_value / (fd_value * gain))
    raw_db = decibels(td_value / fd_value)
    print(f"{shape}: TD/FD {raw_db:+.4f} dB, after the TD sampling gain {difference_db:+.4f} dB")
    assert td_index == fd_index
    assert abs(difference_db) <= FD_TD_DB_TOLERANCE


@pytest.mark.parametrize("case", SAR_MESH_CASES, ids=lambda case: case.name)
def test_written_tiles_lie_on_the_mesh(mesh_runs, case):
    """The carriers the SAR writer records: one per tile, labeled as the mesh, on the posed surface.

    Independent of the split rule: the count lies between the procedural
    triangle count and the four-way midpoint bound (longest-edge bisection
    predicts tile_count; printed), and every written tensor holds exactly that
    many columns, the stage's derived capacity. Labels are the mesh's
    (instance_id, class 0, bounce order 1), velocity is the pose velocity, and
    anchor + entry_pos lies in the
    plate's plane inside its outline, or within 1 % inside the sphere. Every
    plate tile is lit; about half the sphere's are (n.s > 0), the rest carry 0.
    """
    _, mesh_run = mesh_runs(case)
    mesh_object = case.mesh_object
    rotation = rotation_matrix(mesh_object.attitude)
    center_m = np.asarray(mesh_object.position_m)  # SAR objects are stationary
    columns = written_columns(mesh_run)
    for block, count in zip(written_blocks(mesh_run), columns, strict=True):
        print(f"{case.name} block {block}: {count} carriers, bisection {mesh_object.tile_count}")
        assert mesh_object.triangle_count <= count <= mesh_object.tile_bound

        assert np.all(written_carrier_field(mesh_run, block, "instance_id") == MESH_ID)
        assert np.all(written_carrier_field(mesh_run, block, "class_id") == 0)
        assert np.all(written_carrier_field(mesh_run, block, "bounce_order") == 1)
        velocity = written_carrier_field(mesh_run, block, "velocity").reshape(-1, 3)
        pose_velocity = np.broadcast_to(mesh_object.velocity_m_s, velocity.shape)
        np.testing.assert_array_equal(velocity, pose_velocity)

        anchor_m = written_carrier_field(mesh_run, block, "anchor")
        entry_m = written_carrier_field(mesh_run, block, "entry_pos").reshape(-1, 3)
        offsets_m = entry_m + anchor_m - center_m
        local_m = offsets_m @ rotation  # each row is R^T (position - center)
        amplitude = written_carrier_field(mesh_run, block, "amplitude").reshape(-1)
        lit = np.count_nonzero(amplitude) / amplitude.size
        if mesh_object.shape == "plate":
            half_width_m = mesh_object.procedural["width_m"] / 2
            half_height_m = mesh_object.procedural["height_m"] / 2
            assert np.max(np.abs(local_m[:, 2])) <= 1e-6
            assert np.max(np.abs(local_m[:, 0])) <= half_width_m + 1e-6
            assert np.max(np.abs(local_m[:, 1])) <= half_height_m + 1e-6
            assert lit == 1.0
        else:
            radius_m = mesh_object.procedural["radius_m"]
            distance_m = np.linalg.norm(local_m, axis=1)
            assert np.all((distance_m >= 0.99 * radius_m) & (distance_m <= radius_m + 1e-6))
            assert 0.45 <= lit <= 0.55, lit


# ---------------------------------------------------------------------------
# Phase, shadowing, attitude and motion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", DIAGNOSTIC_CASES, ids=lambda case: case.name)
def test_mesh_diagnostic_case_setup(case):
    """Host-only guards on the writer-only cases: pose, view direction, tiles and variant."""
    mesh_object = case.mesh_object
    rotation = rotation_matrix(mesh_object.attitude)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)
    radar_m, _, _ = collection(case)
    view = unit(np.mean(radar_m, axis=0) - np.asarray(mesh_object.position_m)) @ rotation
    if mesh_object.shape == "plate":
        np.testing.assert_allclose(view, [0.0, 0.0, 1.0], atol=1e-12)
        assert math.asin(rotation[2, 0]) == pytest.approx(POSED_PLATE_ROLL_RAD, abs=1e-12)
        assert all(float(np.float32(v)) == v for v in mesh_object.velocity_m_s)
    else:
        np.testing.assert_allclose(view, DIHEDRAL_VIEW, atol=1e-12)
    assert mesh_object.max_tile_m <= finest_resolution_m(case) / 4
    variant = build_mesh_variant(load_config(case.config), mesh_object)
    assert variant["models"][MESH_MODEL]["params"]["mesh"]["procedural"] == mesh_object.procedural
    text = yaml.dump(variant, Dumper=_ConfigDumper, sort_keys=False)
    assert yaml.load(text, Loader=_ConfigLoader) == variant


@pytest.fixture(scope="module")
def mesh_only_runs(run_pipeline, mesh_runs):
    """The mesh run of a case: from mesh_runs for the reference cases, else run once alone."""
    cache: dict[str, object] = {}

    def get(case: MeshCase):
        if case.name in MESH_CASE:
            return mesh_runs(case)[1]
        if case.name not in cache:
            try:
                cache[case.name] = run_pipeline(
                    write_mesh_variant(case),
                    f"mesh-{case.name}",
                    list(case.overrides),
                )
            except pytest.fail.Exception as error:
                cache[case.name] = error
        result = cache[case.name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


@pytest.mark.parametrize("case", PLATE_CARRIER_CASES[:2], ids=lambda case: case.name)
def test_mesh_plate_peak_phase_matches_point_reference(mesh_runs, case):
    """The complex image at the plate's pixel has the point reference's phase, within 1e-2 rad.

    Both carry a real positive amplitude at the same phase center
    (S = +sqrt(4 pi) A / lambda at broadside), so the same processing gives the
    same phase. The expected difference is below 1e-3 rad.
    """
    point_run, mesh_run = mesh_runs(case)
    iy, ix = case.predicted_peak
    mesh_value = complex(test_sar.Image(mesh_run).values[iy, ix])
    point_value = complex(test_sar.Image(point_run).values[iy, ix])
    difference_rad = float(np.angle(mesh_value * np.conj(point_value)))
    print(f"{case.name}: image phase mesh - point {difference_rad:+.3e} rad")
    assert abs(difference_rad) <= PEAK_PHASE_TOLERANCE_RAD


@pytest.mark.parametrize("case", PLATE_CARRIER_CASES, ids=lambda case: case.name)
def test_mesh_plate_carrier_sum_matches_closed_form(mesh_only_runs, case):
    """Per row, sum_i A_i exp(-j 2k (|p - x_i| - |p - x_0|)) = S_p, real positive.

    x_i are the written tile positions, x_0 = c(t) the plate center, p the
    row's TxPos and k from its carrier frequency. S_p is the closed-form plate
    amplitude for that row (po_amplitudes_sqrt_m2). Tolerances 1e-3 rad and
    0.01 dB; the plate's near-field phase k (a^2 + b^2) / (12 R) is asserted
    below a quarter of the phase tolerance.
    """
    run = mesh_only_runs(case)
    mesh_object = case.mesh_object
    width_m, height_m = mesh_object.procedural["width_m"], mesh_object.procedural["height_m"]
    worst_phase_rad, worst_db, rows = 0.0, 0.0, 0
    for block in written_blocks(run):
        written = written_rows(run, block, case)
        for row, time_s in enumerate(written["time_s"]):
            radar_m = written["tx_m"][row]
            center_m = mesh_origin_m(mesh_object, time_s)
            wavenumber = 2 * math.pi * written["carrier_hz"][row] / C
            center_range_m = float(np.linalg.norm(radar_m - center_m))
            near_field_rad = wavenumber * (width_m**2 + height_m**2) / (12 * center_range_m)
            assert near_field_rad <= CARRIER_SUM_PHASE_TOLERANCE_RAD / 4

            ranges_m = np.linalg.norm(radar_m - written["tiles_m"][row], axis=1)
            phases = np.exp(-2j * wavenumber * (ranges_m - center_range_m))
            total = complex(np.sum(written["amplitude"][row] * phases))
            expected = float(
                po_amplitudes_sqrt_m2(
                    mesh_object, radar_m[None, :], [time_s], C / written["carrier_hz"][row]
                )[0]
            )
            worst_phase_rad = max(worst_phase_rad, abs(math.atan2(total.imag, total.real)))
            worst_db = max(worst_db, abs(decibels(abs(total) / expected)))
            rows += 1
    print(f"{case.name}: {rows} rows, worst phase {worst_phase_rad:.3e} rad, |dB| {worst_db:.2e}")
    assert rows > 0
    assert worst_phase_rad <= CARRIER_SUM_PHASE_TOLERANCE_RAD
    assert worst_db <= CARRIER_SUM_DB_TOLERANCE


def test_mesh_posed_plate_tiles_lie_in_the_rectangle(mesh_only_runs):
    """Every tile centroid of the rolled, moving plate lies inside the posed rectangle.

    For each row, R^T (x_i - c(t)) has |x| <= a/2, |y| <= b/2 and |z| <= 1e-6 m
    (mesh frame), with c(t) = position + v tau. A wrong roll, a swapped width
    and height or an inverse quaternion puts centroids outside.
    """
    case = DIAGNOSTIC_CASE["sar-fd-plate-posed"]
    run = mesh_only_runs(case)
    mesh_object = case.mesh_object
    rotation = rotation_matrix(mesh_object.attitude)
    half_sides_m = np.array(
        [mesh_object.procedural["width_m"] / 2, mesh_object.procedural["height_m"] / 2]
    )
    for block in written_blocks(run):
        written = written_rows(run, block, case)
        for row, time_s in enumerate(written["time_s"]):
            local_m = (written["tiles_m"][row] - mesh_origin_m(mesh_object, time_s)) @ rotation
            assert np.max(np.abs(local_m[:, 2])) <= 1e-6, (block, row)
            assert np.all(np.abs(local_m[:, :2]) <= half_sides_m + 1e-6), (block, row, local_m)


def test_mesh_moving_plate_tiles_step_by_velocity(mesh_only_runs):
    """Between consecutive rows of a block, every tile moves by v (TxTime_t+1 - TxTime_t).

    Each f64 position is within |x| 2^-53 = 1.1e-13 m at 1003 m, so a step is
    within 2.2e-13 m; the stage's double pose arithmetic adds about 1e-13 m.
    The tolerance, 1e-9 m, is over 100 times that; one step is |v| dt = 0.76 mm.
    """
    case = DIAGNOSTIC_CASE["sar-fd-plate-posed"]
    run = mesh_only_runs(case)
    velocity = np.asarray(case.mesh_object.velocity_m_s)
    worst_m, steps = 0.0, 0
    for block in written_blocks(run):
        written = written_rows(run, block, case)
        for row in range(1, len(written["time_s"])):
            step_m = written["tiles_m"][row] - written["tiles_m"][row - 1]
            expected_m = velocity * (written["time_s"][row] - written["time_s"][row - 1])
            worst_m = max(worst_m, float(np.max(np.abs(step_m - expected_m))))
            steps += 1
    print(f"moving plate: {steps} row steps, worst deviation {worst_m:.3e} m")
    assert steps > 0
    assert worst_m <= POSITION_STEP_TOLERANCE_M


def test_mesh_dihedral_zero_tiles_are_back_facing_or_shadowed(mesh_only_runs):
    """A tile carries zero amplitude exactly when it faces away or its centroid is shadowed.

    Per row, in the dihedral frame, from the written centroids and TxPos: every
    y = 0 tile faces away (s_y < 0) and must be zero. A z = 0 tile faces the
    radar and must be zero exactly when its centroid-to-radar segment crosses
    the y = 0 plate (0 <= z <= w and |x| <= L/2 where it meets y = 0). Tiles
    whose crossing lies within 0.1 mm of that plate's edges are excluded and
    counted. Both shadowed and lit tiles must be present.
    """
    case = DIAGNOSTIC_CASE["sar-fd-dihedral-shadow"]
    run = mesh_only_runs(case)
    mesh_object = case.mesh_object
    rotation = rotation_matrix(mesh_object.attitude)
    half_fold_m = mesh_object.procedural["fold_length_m"] / 2
    width_m = mesh_object.procedural["plate_width_m"]
    counts = {"back": 0, "shadowed": 0, "lit": 0, "excluded": 0}
    for block in written_blocks(run):
        written = written_rows(run, block, case)
        for row, time_s in enumerate(written["time_s"]):
            origin_m = mesh_origin_m(mesh_object, time_s)
            radar_local_m = (written["tx_m"][row] - origin_m) @ rotation
            local_m = (written["tiles_m"][row] - origin_m) @ rotation
            zero = written["amplitude"][row] == 0
            on_back_plate = np.abs(local_m[:, 1]) <= 1e-6  # y = 0, normal +y
            on_front_plate = np.abs(local_m[:, 2]) <= 1e-6  # z = 0, normal +z
            assert np.all(on_back_plate ^ on_front_plate), (block, row)
            toward_m = radar_local_m - local_m
            assert np.all(toward_m[on_back_plate, 1] < 0)
            assert np.all(toward_m[on_front_plate, 2] > 0)
            assert np.all(zero[on_back_plate]), (block, row)

            tiles_m, direction_m = local_m[on_front_plate], toward_m[on_front_plate]
            fraction = -tiles_m[:, 1] / direction_m[:, 1]
            crossing_m = tiles_m + fraction[:, None] * direction_m
            shadowed = (
                (fraction > 0)
                & (fraction < 1)
                & (crossing_m[:, 2] >= 0)
                & (crossing_m[:, 2] <= width_m)
                & (np.abs(crossing_m[:, 0]) <= half_fold_m)
            )
            edge_distance_m = np.minimum.reduce(
                [
                    np.abs(crossing_m[:, 2]),
                    np.abs(crossing_m[:, 2] - width_m),
                    np.abs(np.abs(crossing_m[:, 0]) - half_fold_m),
                ]
            )
            clear = edge_distance_m > SHADOW_MARGIN_M
            front_zero = zero[on_front_plate]
            mismatched = np.flatnonzero(clear & (front_zero != shadowed))
            assert mismatched.size == 0, (block, row, tiles_m[mismatched], shadowed[mismatched])
            counts["back"] += int(np.count_nonzero(on_back_plate))
            counts["shadowed"] += int(np.count_nonzero(clear & shadowed))
            counts["lit"] += int(np.count_nonzero(clear & ~shadowed))
            counts["excluded"] += int(np.count_nonzero(~clear))
    print(f"dihedral tiles over all rows: {counts}")
    front = counts["shadowed"] + counts["lit"] + counts["excluded"]
    assert front > 0
    assert counts["shadowed"] >= 0.25 * front and counts["lit"] >= 0.25 * front
    assert counts["excluded"] <= 0.05 * front


# ---------------------------------------------------------------------------
# Tile-count refusals
# ---------------------------------------------------------------------------


def tile_refusal_variant(name: str) -> dict:
    """A canonical-FD plate variant of 32 tiles that breaks one rule.

    The 0.08 m plate with 4 subdivisions has 32 triangles with edges of at most
    0.028 m, under max_tile_m = 0.05 m, so N = 32 under any split rule. It sits
    at the SRP facing the radar (-y).
    """
    plate = plate_object((0.0, 1000.0, 0.0), (0.0, -1.0, 0.0), 0.08, 0.08, 4, 0.05, "hh")
    assert plate.triangle_count == plate.tile_bound == 32
    canonical = load_config(test_sar.FD)
    variant = build_mesh_variant(canonical, plate)
    if name == "tile-authored-capacity":
        # The [T, 32] carrier capacity the stage would derive, authored: refused.
        capacity = copy.deepcopy(AUTHORED_CARRIER_CAPACITY)
        tensors = capacity["outputs"]["carrier"]["tensors"]
        for tensor in ("arrays_entry_pos", "arrays_velocity", "arrays_amplitude"):
            tensors[tensor]["shape"][1] = plate.tile_count
        for tensor in ("arrays_instance_id", "arrays_class_id", "arrays_bounce_order"):
            tensors[tensor]["shape"] = [plate.tile_count]
        variant["stages"][point_scatter_stage(canonical)]["capacity"] = capacity
        return variant
    if name == "tile-work-limit":
        # max_carriers below both N and T * N.
        variant["execution"]["work_limits"]["max_carriers"] = 31
        return variant
    raise ValueError(name)


TILE_REFUSALS = {
    "tile-authored-capacity": r"derives its own capacities",
    "tile-work-limit": r"capacity|exceed|limit|max_carriers",
}


@pytest.mark.parametrize("name", list(TILE_REFUSALS))
def test_complex_stage_refuses_tile_overflow(run_refused, name):
    """More tiles than the work limit, or an authored capacity: refused, never truncated."""
    config = write_config(tile_refusal_variant(name), f"mesh-refuse-{name}", test_sar.FD)
    code, diagnostics, run = run_refused(config, f"mesh-refuse-{name}")
    print(f"{name}: exit {code}: {diagnostics.strip()[-300:]}")
    assert_refused(code, diagnostics, run, TILE_REFUSALS[name])
