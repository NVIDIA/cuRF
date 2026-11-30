# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generic complex_scene surfaces (the sea's outputs stay byte-identical).

Every case is the pipeline of sea_cases.build_config (pd-polarized.yaml, 10 GHz, isotropic
unit antennas, explicit pulse times, a stationary radar 20 km from the scene at grazing psi
toward -y) with the `surface` slot bound to a test surface of the out-of-tree plug-in
tests/ship_sea/surface_plugin (test.surface.plane, test.surface.reflective_plane;
CURF_TEST_SURFACE_PLUGINS names its directory). Expected values come from surfaces_reference.py
and sea_reference.py.

Checks (names are the ctest groups ship_sea.surfaces.<group>):
- setup: host only. The reference values of the dihedral, trihedral, materials and extent
  checks. Runs nothing.
- still: a static flat surface, with and without the materials mixin, writes the still sea's
  carrier and signal files byte for byte.
- dihedral: a wall on a conductor and a dielectric plane against image theory.
- trihedral: a vertical-fold dihedral on the conductor plane against the trihedral.
- materials: two walls on a two-material surface: bitwise lookup, Fresnel ratio, power
  ratio and the mixin's roughness.
- height: the dihedral dielectric case translated to z = 37.5 m; the radar below it is refused.
- extent: tilted planes: specular containment, self-consistent heights, the fixed point.
- velocity: zero surface velocity; a moving wall's range rate.
- ownership: a box under the static plane writes nothing.
- refusals: every refusal case with its control.
- calls: the mixin is called at prepare only.

Runs land under the ship–sea SAR example's data/output/physics/surfaces-*, configs under
.../data/output/surfaces/configs.
"""

import math
import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import test_kinematics as km
import yaml
from conftest import Run, _runner_and_plugins

# This directory's modules (the references and the other tests' helpers), under any import mode.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import sea_cases as sea_tests  # noqa: E402
import sea_reference as ref  # noqa: E402
import surfaces_reference as oref  # noqa: E402
import test_clutter as clutter_tests  # noqa: E402
import test_scene_sbr as sbr_tests  # noqa: E402

ROOT = curf_pipeline.ROOT
OUTPUT = Path("examples/simulation/scenarios/maritime/ship-sea-sar/data/output")
CONFIG_DIRECTORY = OUTPUT / "surfaces" / "configs"
PLUGIN_ENV = "CURF_TEST_SURFACE_PLUGINS"
PLUGIN_FILE = "libcurf_ship_sea_test_surfaces.so"
PLANE, REFLECTIVE = "test.surface.plane", "test.surface.reflective_plane"
SURFACE_MODEL = (
    sea_tests.SEA_MODEL
)  # the model name sea_tests.build_config binds to the `surface` slot
CARRIER_HZ = sea_tests.CARRIER_HZ
SPACING_M = sea_tests.SPACING_M
TIMING_EPOCH_NS = km.EPOCH_NS

# ---------------------------------------------------------------------------
# Frozen tolerances
# ---------------------------------------------------------------------------

FIELD_RTOL = 1e-2  # dihedral, trihedral: |E_class - S| / |S|
OUTSIDE_SHARE_MAX = 1e-3  # dihedral: sum |S| outside the class
SLIVER_SHARE = 3e-3  # height: added when per-row path counts differ (a discovery flip)
CONTAINMENT_TOL_M = 1e-6  # extent
RANGE_RATE_TOL_M_S = 1e-3  # velocity
REFUSAL_EXIT = (1, 2)
HEIGHT_M = 37.5  # height
TILT_HEIGHT_M = 2.0  # extent
GRADIENTS = ((0.08, 0.05), (-0.08, -0.05))  # extent
# Extent: each patch side (x, y) at most its printed size (g0-30 3 x 4, g0-10 3 x 5.5, g1-30
# 3 x 4.5, g1-10 3 x 8 m) + 2 spacings = 1 m; the cases run with the default budget, so a
# patch grown to the max_extent_m cap fails.
EXTENT_SIDES_M = {
    (0, 30): (4.0, 5.0),
    (0, 10): (4.0, 6.5),
    (1, 30): (4.0, 5.5),
    (1, 10): (4.0, 9.0),
}
WALL_X_M = {"a": -1.0, "b": 1.0}  # materials
MOVING_VELOCITY = (0.0, 2.0, 0.0)  # velocity
EVERYWHERE = (-1.0e6, 1.0e6)

# ---------------------------------------------------------------------------
# Bodies: the solids of sea_cases.py, posed by their kinematics (materials needs two distinct walls)
# ---------------------------------------------------------------------------

sea_tests.BODIES.setdefault(
    "wall_a", lambda: sea_tests.Body("wall_a", sea_tests.wall_solid(**sea_tests.WALL), 11)
)
sea_tests.BODIES.setdefault(
    "wall_b", lambda: sea_tests.Body("wall_b", sea_tests.wall_solid(**sea_tests.WALL), 12)
)
WALL_A_ID, WALL_B_ID = 11, 12


# ---------------------------------------------------------------------------
# Surfaces and cases
# ---------------------------------------------------------------------------


def material(x_m, eps: complex, rms_height_m: float = 0.0) -> dict:
    """A reflective-plane material over the x interval x_m."""
    return {
        "x_m": [float(x_m[0]), float(x_m[1])],
        "permittivity": [float(eps.real), float(eps.imag)],
        "rms_height_m": float(rms_height_m),
    }


def plane(height_m=0.0, gradient=(0.0, 0.0), area=None, fields=None, moments=None) -> dict:
    """A test plane that requires every call to anchor at z = 0.

    Plan, horizon search and compute alike must anchor at z = 0, or the plane's rows are NaN.
    """
    params = {
        "height_m": float(height_m),
        "gradient": [float(gradient[0]), float(gradient[1])],
        "require_anchor_z": 0.0,
    }
    if area is not None:
        params["area_m"] = {"x": [float(v) for v in area[0]], "y": [float(v) for v in area[1]]}
    if fields is not None:
        params["fields"] = list(fields)
    if moments is not None:
        params["moments"] = moments
    return {"type": PLANE, "params": params}


def reflective(materials, height_m=0.0, gradient=(0.0, 0.0), area=None, fields=None, moments=None):
    """A test reflective plane: the test plane with the given materials."""
    model = plane(height_m, gradient, area, fields, moments)
    model["type"] = REFLECTIVE
    model["params"]["materials"] = list(materials)
    return model


def uniform(eps: complex, rms_height_m: float = 0.0, height_m: float = 0.0) -> dict:
    """A reflective plane of one material everywhere."""
    return reflective([material(EVERYWHERE, eps, rms_height_m)], height_m)


def half_and_half(rms_height_m: float = 0.0) -> dict:
    """The conductor for x < 0, the dielectric for x >= 0 (first match: [-inf, -tiny])."""
    return reflective(
        [
            material((EVERYWHERE[0], -1e-9), oref.EPS_CONDUCTOR),
            material((0.0, EVERYWHERE[1]), oref.EPS_DIELECTRIC, rms_height_m),
        ]
    )


@dataclass
class Case:
    """One run: a sea_cases case plus poses, the radar's offset and the hull's velocity."""

    base: sea_tests.Case
    positions: tuple = ()  # per body, scene position (m) of the mesh frame
    velocity: tuple | None = None  # the first body's velocity (m/s), referenced to the timing
    radar_offset: tuple = (0.0, 0.0, 0.0)
    radar: tuple | None = None  # an explicit radar position (m)
    transform: object = None  # config -> config, applied last (refusal cases)

    def radar_m(self) -> np.ndarray:
        """The explicit radar position, or the base case's radar plus the offset."""
        if self.radar is not None:
            return np.asarray(self.radar, float)
        return self.base.radar_m() + np.asarray(self.radar_offset, float)


def wall_case(surface, grazing, pol, **extra) -> Case:
    """The calm wall case on the given surface, with optional poses and radar offset."""
    positions = extra.pop("positions", ())
    radar_offset = extra.pop("radar_offset", (0.0, 0.0, 0.0))
    base = sea_tests.calm(["wall"], grazing, pol, diagnostics=True, **extra)
    return Case(replace(base, sea=surface), positions=positions, radar_offset=radar_offset)


def build_config(case: Case) -> dict:
    """The sea_cases config of the base case with the case's poses, velocity and radar."""
    config = sea_tests.build_config(case.base)
    models = config["models"]
    for index, key in enumerate(case.base.bodies):
        motion = models[f"body_{sea_tests.BODIES[key]().name}_motion"]["params"]
        if index < len(case.positions):
            motion["position_m"] = [float(v) for v in case.positions[index]]
        if index == 0 and case.velocity is not None:
            motion["velocity_m_s"] = [float(v) for v in case.velocity]
            motion["reference_epoch_gps_ns"] = TIMING_EPOCH_NS
    models["platform"]["params"]["position_m"] = [float(v) for v in case.radar_m()]
    if case.transform is not None:
        config = case.transform(config)
    return config


def write_config(config: dict, name: str) -> str:
    """Write the config under CONFIG_DIRECTORY/name and return its repository-relative path."""
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by test_surfaces.py from pd-polarized.yaml; do not edit.\n"
    body = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False, default_flow_style=False)
    (ROOT / path).write_text(header + body)
    return str(path)


def surface_plugin() -> Path:
    """The installed test surface plug-in; ctest builds it out of tree first."""
    directory = os.environ.get(PLUGIN_ENV, "")
    if not directory:
        pytest.skip(f"set {PLUGIN_ENV} to the test surface plug-in directory")
    path = Path(directory) / PLUGIN_FILE
    assert path.exists(), f"no {PLUGIN_FILE} under {directory}"
    return path


@pytest.fixture(scope="module")
def run_case(run_pipeline):
    """run(name, case) -> Run; each name once per module, a failure remembered and repeated."""
    cache: dict[str, object] = {}

    def run(name: str, case: Case):
        if name not in cache:
            try:
                config = write_config(build_config(case), f"surfaces-{name}")
                cache[name] = run_pipeline(
                    config, f"surfaces-{name}", extra_plugins=[surface_plugin()]
                )
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return run


@pytest.fixture(scope="module")
def refuse():
    """refuse(name, case) -> (exit code, stderr, Run) of a run expected to fail."""
    runner, plugins = _runner_and_plugins()

    def execute(name: str, case: Case):
        config = ROOT / write_config(build_config(case), f"surfaces-refused-{name}")
        out = curf_pipeline.fresh_directory(config, "physics", f"surfaces-refused-{name}")
        code = curf_pipeline.run(runner, [*plugins, surface_plugin()], config, out)
        return code, (out / "stderr.log").read_text(), Run(out)

    return execute


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def surface_records(run) -> list[dict]:
    """The scene_sbr diagnostics records that carry the surface keys."""
    return [r for r in sbr_tests.diagnostics_records(run) if "surface_static" in r]


def one_record(run) -> dict:
    """The run's single scene_sbr diagnostics record with a surface."""
    records = surface_records(run)
    assert len(records) == 1, f"expected one diagnostics record with a surface, found {records}"
    return records[0]


def wall_class(case: Case, origin=(0.0, 0.0, 0.0)) -> sea_tests.RetroClass:
    """The wall-ground retro class of a wall whose fold runs along x through origin."""
    psi = math.radians(case.base.grazing_deg)
    return sea_tests.RetroClass(
        "wall-ground",
        ref.line_distance(case.radar_m(), origin, (1.0, 0.0, 0.0)),
        (("pec", (0.0, -1.0, 0.0)), ("sea", None)),
        oref.dihedral_aperture(sea_tests.WALL["width_m"], sea_tests.WALL["height_m"], psi),
    )


def corner_class(case: Case) -> sea_tests.RetroClass:
    """The corner-ground retro class with the trihedral aperture."""
    klass = sea_tests.calm_classes("corner", case.base)[0]
    psi = math.radians(case.base.grazing_deg)
    return replace(
        klass,
        name="corner-ground",
        aperture_m2=oref.trihedral_aperture(
            sea_tests.CORNER["arm_m"], sea_tests.CORNER["height_m"], psi
        ),
    )


def class_reference(klass: sea_tests.RetroClass, case: Case, eps: complex) -> complex:
    """The closed-form class field S on a ground of permittivity eps."""
    psi = math.radians(case.base.grazing_deg)
    gamma_h, gamma_v = oref.fresnel(eps, psi)
    factor = ref.sequence_factor(ref.unit(-case.radar_m()), klass.faces, gamma_h, gamma_v)
    return oref.field(factor[case.base.polarization], klass.aperture_m2, CARRIER_HZ)


def labeled(rows, row: int, columns, mesh_id: int) -> list[int]:
    """The columns of the row whose carriers belong to the mesh instance."""
    return [c for c in columns if rows.instance[row, c] == mesh_id]


# ===========================================================================
# setup: host only (runs nothing)
# ===========================================================================


def test_setup_reference_values():
    """The dihedral, trihedral, materials and extent references match their printed values."""
    for psi_deg in (10.0, 20.0, 30.0):
        gh, gv = oref.fresnel(oref.EPS_CONDUCTOR, math.radians(psi_deg))
        assert abs(gh + 1.0) <= 1.0e-6 and abs(gv - 1.0) <= 1.2e-5, (psi_deg, gh, gv)
    table = {  # dihedral: psi -> (A, sigma conductor, sigma dielectric HH, VV, f HH, f VV)
        30: (0.623538, 37.353, 35.077, 27.919, -0.76915 + 0.02124j, 0.33494 - 0.04161j),
        10: (0.709062, 38.469, 37.677, 23.648, -0.91275 + 0.00882j, -0.17594 - 0.04464j),
    }
    for psi_deg, (area, conductor, hh, vv, f_hh, f_vv) in table.items():
        psi = math.radians(psi_deg)
        a = oref.dihedral_aperture(0.6, 0.6, psi)
        gh, gv = oref.fresnel(oref.EPS_DIELECTRIC, psi)
        assert abs(a - area) <= 5e-7
        assert abs(oref.rcs_dbsm(1.0, a, CARRIER_HZ) - conductor) <= 5e-4
        assert abs(oref.rcs_dbsm(gh, a, CARRIER_HZ) - hh) <= 5e-4
        assert abs(oref.rcs_dbsm(gv, a, CARRIER_HZ) - vv) <= 5e-4
        for got, printed in ((gh, f_hh), (gv, f_vv)):  # five printed decimals per part
            assert abs(got.real - printed.real) <= 5e-6 and abs(got.imag - printed.imag) <= 5e-6
    for psi_deg, area, sigma in ((30, 1.142724, 42.615), (10, 1.441633, 44.633)):  # trihedral
        a = oref.trihedral_aperture(0.6, 0.9, math.radians(psi_deg))
        assert abs(a - area) <= 5e-7 and abs(oref.rcs_dbsm(1.0, a, CARRIER_HZ) - sigma) <= 5e-4
    psi = math.radians(30.0)
    r_hh = oref.material_ratio("hh", psi, oref.EPS_DIELECTRIC, oref.EPS_CONDUCTOR)
    r_vv = oref.material_ratio("vv", psi, oref.EPS_DIELECTRIC, oref.EPS_CONDUCTOR)
    # Five printed decimals per part: |error| <= sqrt 2 x 5e-6.
    assert abs(r_hh - (0.76916 - 0.02124j)) <= 7.1e-6 and abs(r_vv - (0.33494 - 0.04161j)) <= 7.1e-6
    # The printed power ratios (0.59213, 0.11398) exceed |r0|^2 (0.59205, 0.11392) by 1.3e-4 and
    # 5.6e-4 relative, within the power-ratio bounds (1 + t)^2 - 1 (1.5e-4, 7.6e-4); the test
    # checks the formula |r0|^2.
    for r0, printed, t in ((r_hh, 0.59213, 7.3e-5), (r_vv, 0.11398, 3.8e-4)):
        assert abs(printed / abs(r0) ** 2 - 1.0) <= oref.power_tolerance(t, 1.0), (r0, printed)
    case = materials_case("half", "hh")
    for pol, leak, tolerance in (("hh", 1.35e-5, 7.3e-5), ("vv", 8.88e-5, 3.8e-4)):
        mine = material_leak(replace(case, base=replace(case.base, polarization=pol)))
        assert abs(mine - leak) <= 0.02 * leak, (pol, mine)
        relative = material_tolerance(case, pol, PRINTED_SPREAD_RAD) / abs(
            r_hh if pol == "hh" else r_vv
        )
        assert abs(relative - tolerance) <= 0.05 * tolerance, (pol, relative)
    rho = oref.miller_brown_ratio(psi, oref.SIGMA_ROUGH_M, CARRIER_HZ)
    assert abs(rho - 0.72559) <= 5e-6
    assert abs(oref.ament_ratio(psi, oref.SIGMA_ROUGH_M, CARRIER_HZ) - 0.70370) <= 5e-6
    assert abs(roughness_tolerance(case, PRINTED_SPREAD_RAD) - 8.3e-5) <= 0.05 * 8.3e-5
    # Extent: specular points of the (0.08, 0.05) plane's wall corners, and the flat reach.
    for psi_deg, y_range in ((30, (-0.933, -0.539)), (10, (-2.696, -2.124))):
        case = extent_case(GRADIENTS[0], psi_deg)
        points = np.array(extent_specular_points(case))
        assert abs(points[:, 0].min() + 0.203) <= 1e-3 and abs(points[:, 0].max() - 0.391) <= 1e-3
        assert abs(points[:, 1].min() - y_range[0]) <= 1e-3
        assert abs(points[:, 1].max() - y_range[1]) <= 1e-3
    assert abs(0.6 / math.tan(math.radians(30)) - 1.039) <= 5e-4
    assert abs(0.6 / math.tan(math.radians(10)) - 3.403) <= 5e-4


# ===========================================================================
# Still: a static flat surface equals the still sea, bitwise
# ===========================================================================


@pytest.mark.parametrize("grazing", [30, 10])
def test_still_static_flat_equals_still_sea(run_case, grazing):
    """A static flat surface is byte-identical to the still sea.

    (a) the empty components sea, (b) test.surface.plane at 0, (c) the reflective plane with
    (a)'s reported sea water and sigma_h 0: (b) and (c) byte-identical to (a).
    """
    sea = run_case(f"still-{grazing}-sea", wall_case(sea_tests.CALM, grazing, "hh"))
    record = sea_tests.one_sea_record(sea)
    eps = complex(*record["surface_permittivity"])
    assert float(record["surface_sigma_h_m"]) == 0.0
    flat = run_case(f"still-{grazing}-plane", wall_case(plane(), grazing, "hh"))
    table = run_case(f"still-{grazing}-reflective", wall_case(uniform(eps), grazing, "hh"))
    for run, label in ((flat, "plane"), (table, "reflective")):
        clutter_tests.assert_byte_identical(sea, run, f"still {grazing} {label}")
        record = one_record(run)
        assert record["surface_static"] is True and float(record["surface_update_s"]) == 0.0
    assert one_record(table)["surface_material_count"] == 1
    print(f"still {grazing}: plane and reflective plane byte-identical to the still sea")


# ===========================================================================
# Dihedral, trihedral
# ===========================================================================

MATERIALS = {"conductor": oref.EPS_CONDUCTOR, "dielectric": oref.EPS_DIELECTRIC}
DIHEDRAL_KEYS = [(m, g, p) for m in MATERIALS for g in (30, 10) for p in ("hh", "vv")]


def dihedral_name(name, grazing, pol) -> str:
    """The run name of the dihedral case."""
    return f"dihedral-{name}-{grazing}-{pol}"


def dihedral_case(name, grazing, pol) -> Case:
    """The wall case on a uniform plane of the named material."""
    return wall_case(uniform(MATERIALS[name]), grazing, pol)


def assert_class_field(rows, case: Case, klass, eps, label: str, check_outside: bool) -> None:
    """Assert each row's class field matches its closed form within FIELD_RTOL."""
    expected = class_reference(klass, case, eps)
    for row in range(len(rows.time_s)):
        members = sea_tests.class_members(rows, row, [klass])
        lit = np.flatnonzero(rows.paths(row))
        total = float(np.sum(np.abs(rows.amplitude[row, lit])))
        outside = float(np.sum(np.abs(rows.amplitude[row, members[None]])))
        got = sea_tests.class_field(rows, row, members[klass.name], klass.half_length_m)
        error = abs(got - expected) / abs(expected)
        if row == 0:
            print(
                f"{label}: {len(members[klass.name])} carriers, field {got:.5f}, closed form "
                f"{expected:.5f}, error {error:.2e}; outside {outside / max(total, 1e-300):.2e}"
            )
        assert error <= FIELD_RTOL, (row, error)
        if check_outside:
            assert outside <= OUTSIDE_SHARE_MAX * total, (row, outside / total)


@pytest.mark.parametrize(
    "name,grazing,pol", DIHEDRAL_KEYS, ids=[f"{m}-{g}-{p}" for m, g, p in DIHEDRAL_KEYS]
)
def test_dihedral_closed_form(run_case, name, grazing, pol):
    """The dihedral on a uniform plane matches its closed form.

    One class, S = Gamma_p(eps, psi) sqrt(4 pi) 2 w h cos psi / lambda within 1e-2 |S|;
    outside the class sum |S| <= 1e-3 sum |S|.
    """
    case = dihedral_case(name, grazing, pol)
    rows = sea_tests.read_rows(run_case(dihedral_name(name, grazing, pol), case))
    assert_class_field(
        rows, case, wall_class(case), MATERIALS[name], f"dihedral {name} {grazing} {pol}", True
    )


TRIHEDRAL_KEYS = [(g, p) for g in (30, 10) for p in ("hh", "vv")]


@pytest.mark.parametrize("grazing,pol", TRIHEDRAL_KEYS, ids=[f"{g}-{p}" for g, p in TRIHEDRAL_KEYS])
def test_trihedral_closed_form(run_case, grazing, pol):
    """The corner on the conductor plane closes a trihedral that matches its closed form.

    A = cos psi (2 h W - W^2 tan psi / 2), f_HH = Gamma_H, f_VV = -Gamma_V, within 1e-2 |S|
    (outside the class: reported).
    """
    base = sea_tests.calm(["corner"], grazing, pol, diagnostics=True)
    case = Case(replace(base, sea=uniform(oref.EPS_CONDUCTOR)))
    rows = sea_tests.read_rows(run_case(f"trihedral-{grazing}-{pol}", case))
    assert_class_field(
        rows, case, corner_class(case), oref.EPS_CONDUCTOR, f"trihedral {grazing} {pol}", False
    )


# ===========================================================================
# Materials: two materials in one surface
# ===========================================================================

MATERIAL_SURFACES = {
    "conductor": lambda: uniform(oref.EPS_CONDUCTOR),
    "dielectric": lambda: uniform(oref.EPS_DIELECTRIC),
    "half": lambda: half_and_half(),
    "half-rough": lambda: half_and_half(oref.SIGMA_ROUGH_M),
}


def materials_case(surface: str, pol: str, **extra) -> Case:
    """Walls A and B at x = -1 and +1 m on the named material surface, at 30 deg."""
    base = sea_tests.Case(
        ("wall_a", "wall_b"),
        30,
        MATERIAL_SURFACES[surface](),
        pol,
        max_bounces=2,
        max_paths=8192,
        diagnostics=True,
        **extra,
    )
    return Case(base, positions=((WALL_X_M["a"], 0.0, 0.0), (WALL_X_M["b"], 0.0, 0.0)))


def materials_run(run_case, surface: str, pol: str):
    """The rows of the materials run on the named surface."""
    return sea_tests.read_rows(run_case(f"materials-{surface}-{pol}", materials_case(surface, pol)))


def materials_record(run_case, surface: str, pol: str) -> dict:
    """The surface diagnostics record of the materials run on the named surface."""
    return one_record(run_case(f"materials-{surface}-{pol}", materials_case(surface, pol)))


def material_regions(case: Case) -> list:
    """Wall B's exit regions (5 x 9 points per order), sea_cases' wall regions at x = +1."""
    shifted = []
    for faces, points in sea_tests.class_exit_regions("wall", "wall-sea", case.base):
        shifted.append((faces, [p + np.array([WALL_X_M["b"], 0.0, 0.0]) for p in points]))
    return shifted


def material_leak(case: Case) -> float:
    """The finite-range leak of the dielectric-to-conductor ratio over wall B's exit regions."""
    return oref.material_leak(
        case.radar_m(),
        material_regions(case),
        case.base.polarization,
        oref.EPS_DIELECTRIC,
        oref.EPS_CONDUCTOR,
    )


PRINTED_SPREAD_RAD = 1.1e-4  # materials: the delta psi of the printed values (setup)


def material_spread(case: Case, record: dict) -> float:
    """1.5 x the grazing spread over the corners of the run's patches at z = 0.

    The rule follows sea_cases.grazing_spread_rad.
    """
    radar, psi0 = case.radar_m(), math.radians(case.base.grazing_deg)
    corners = [
        np.array([x, y, 0.0])
        for patch in record["surface_patches"]
        for x in patch["x_m"]
        for y in patch["y_m"]
    ]
    spread = max(
        abs(math.asin((radar[2] - p[2]) / np.linalg.norm(radar - p)) - psi0) for p in corners
    )
    return sea_tests.SPREAD_MARGIN * spread


def material_tolerance(case: Case, pol: str, spread_rad: float) -> float:
    """The per-carrier tolerance on the material ratio: the spread term plus the leak term."""
    psi0 = math.radians(case.base.grazing_deg)
    r0 = oref.material_ratio(pol, psi0, oref.EPS_DIELECTRIC, oref.EPS_CONDUCTOR)
    leak = material_leak(replace(case, base=replace(case.base, polarization=pol)))
    spread = oref.spread_tolerance(
        lambda p: oref.material_ratio(pol, p, oref.EPS_DIELECTRIC, oref.EPS_CONDUCTOR),
        psi0,
        spread_rad,
    )
    return spread + oref.LEAK_MARGIN * leak * abs(r0)


def roughness_tolerance(case: Case, spread_rad: float) -> float:
    """The spread term of the Miller-Brown factor over the grazing spread."""
    return oref.spread_tolerance(
        lambda p: oref.miller_brown_ratio(p, oref.SIGMA_ROUGH_M, CARRIER_HZ),
        math.radians(case.base.grazing_deg),
        spread_rad,
    )


def carriers_equal(a, b, row: int, columns) -> bool:
    """Amplitude bits, position, velocity and labels of the columns equal in both runs."""
    return (
        np.array_equal(a.raw[row, columns].view(np.uint32), b.raw[row, columns].view(np.uint32))
        and np.array_equal(a.position_m[row, columns], b.position_m[row, columns])
        and np.array_equal(a.velocity_mps[row, columns], b.velocity_mps[row, columns])
        and np.array_equal(a.instance[row, columns], b.instance[row, columns])
        and np.array_equal(a.order[row, columns], b.order[row, columns])
    )


@pytest.mark.parametrize("pol", ["hh", "vv"])
def test_materials_lookup_bitwise(run_case, pol):
    """Each wall's carriers equal the matching uniform-material run's, bitwise.

    In half, carriers labeled A equal all-conductor's and B all-dielectric's, bitwise;
    in half-rough, A equals half.
    """
    conductor, dielectric = (
        materials_run(run_case, "conductor", pol),
        materials_run(run_case, "dielectric", pol),
    )
    half, rough = materials_run(run_case, "half", pol), materials_run(run_case, "half-rough", pol)
    assert conductor.columns == half.columns == dielectric.columns == rough.columns
    counted = {"A": 0, "B": 0}
    for row in range(len(half.time_s)):
        paths = np.flatnonzero(half.order[row] >= 2)
        a = labeled(half, row, paths, WALL_A_ID)
        b = labeled(half, row, paths, WALL_B_ID)
        assert carriers_equal(half, conductor, row, a), row
        assert carriers_equal(half, dielectric, row, b), row
        assert carriers_equal(half, rough, row, a), row
        counted["A"] += np.count_nonzero(half.amplitude[row, a])
        counted["B"] += np.count_nonzero(half.amplitude[row, b])
    print(f"materials {pol}: lit carriers A {counted['A']}, B {counted['B']}; lookups bitwise")
    assert counted["A"] > 0 and counted["B"] > 0


def b_class_columns(rows, row: int, case: Case) -> list[int]:
    """The row's wall-ground class columns that belong to wall B."""
    klass = wall_class(case)
    members = sea_tests.class_members(rows, row, [klass])[klass.name]
    return labeled(rows, row, members, WALL_B_ID)


def a_class_columns(rows, row: int, case: Case) -> list[int]:
    """The row's wall-ground class columns that belong to wall A."""
    klass = wall_class(case)
    members = sea_tests.class_members(rows, row, [klass])[klass.name]
    return labeled(rows, row, members, WALL_A_ID)


@pytest.mark.parametrize("pol", ["hh", "vv"])
def test_materials_fresnel_and_power_ratio(run_case, pol):
    """Wall B's carriers carry the dielectric-to-conductor Fresnel ratio.

    Every lit B carrier, half / conductor = Gamma_p(eps_d) / Gamma_p(eps_c) within
    material_tolerance; the B class power ratio |r0|^2 within (1 + kappa t)^2 - 1, A's 1.
    """
    case = materials_case("half", pol)
    conductor, half = (
        materials_run(run_case, "conductor", pol),
        materials_run(run_case, "half", pol),
    )
    klass = wall_class(case)
    psi0 = math.radians(30.0)
    r0 = oref.material_ratio(pol, psi0, oref.EPS_DIELECTRIC, oref.EPS_CONDUCTOR)
    spread = material_spread(case, materials_record(run_case, "half", pol))
    tolerance = material_tolerance(case, pol, spread)
    relative = tolerance / abs(r0)
    worst, checked = 0.0, 0
    for row in range(len(half.time_s)):
        np.testing.assert_array_equal(conductor.paths(row), half.paths(row))
        b = b_class_columns(conductor, row, case)
        ratio = half.amplitude[row, b] / conductor.amplitude[row, b]
        if len(b):
            worst = max(worst, float(np.max(np.abs(ratio - r0))) / tolerance)
        checked += len(b)
        field_c = sea_tests.class_field(conductor, row, b, klass.half_length_m)
        field_h = sea_tests.class_field(half, row, b, klass.half_length_m)
        kappa = float(np.sum(np.abs(conductor.amplitude[row, b])) / abs(field_c))
        power = abs(field_h) ** 2 / abs(field_c) ** 2
        bound = oref.power_tolerance(relative, kappa)
        error = abs(power / abs(r0) ** 2 - 1.0)
        a = a_class_columns(conductor, row, case)
        power_a = (
            abs(sea_tests.class_field(half, row, a, klass.half_length_m)) ** 2
            / abs(sea_tests.class_field(conductor, row, a, klass.half_length_m)) ** 2
        )
        if row == 0:
            print(
                f"materials {pol}: delta psi {spread:.2e} rad, r0 {r0:.5f} "
                f"tolerance {relative:.2e} (relative); power ratio "
                f"{power:.5f} against {abs(r0) ** 2:.5f} (error {error:.2e}, bound {bound:.2e}, "
                f"kappa {kappa:.4f}); A power ratio {power_a!r}"
            )
        assert error <= bound, (row, error, bound)
        assert power_a == 1.0, (row, power_a)
    print(f"materials {pol}: {checked} B carriers, worst ratio error {worst:.3f} x tolerance")
    assert checked > 0 and worst <= 1.0


@pytest.mark.parametrize("pol", ["hh", "vv"])
def test_materials_roughness_from_mixin(run_case, pol):
    """Every lit B carrier, half-rough / half = rho_MB(k sigma_h sin psi) within 8.3e-5."""
    case = materials_case("half", pol)
    half, rough = materials_run(run_case, "half", pol), materials_run(run_case, "half-rough", pol)
    rho = oref.miller_brown_ratio(math.radians(30.0), oref.SIGMA_ROUGH_M, CARRIER_HZ)
    tolerance = roughness_tolerance(
        case, material_spread(case, materials_record(run_case, "half", pol))
    )
    worst, checked = 0.0, 0
    for row in range(len(half.time_s)):
        b = b_class_columns(half, row, case)
        ratio = rough.amplitude[row, b] / half.amplitude[row, b]
        if len(b):
            worst = max(worst, float(np.max(np.abs(ratio - rho))) / tolerance)
        checked += len(b)
    print(
        f"roughness {pol}: rho {rho:.5f}, {checked} B carriers, worst {worst:.3f} x tolerance "
        f"{tolerance:.2e}"
    )
    assert checked > 0 and worst <= 1.0


# ===========================================================================
# Height: a flat static surface at z = +37.5 m
# ===========================================================================


def height_case(grazing) -> Case:
    """The VV wall case with the dielectric surface, wall and radar raised by HEIGHT_M."""
    surface = uniform(oref.EPS_DIELECTRIC, height_m=HEIGHT_M)
    return wall_case(
        surface, grazing, "vv", positions=((0.0, 0.0, HEIGHT_M),), radar_offset=(0.0, 0.0, HEIGHT_M)
    )


@pytest.mark.parametrize("grazing", [30, 10])
def test_height_closed_form_and_translation(run_case, grazing):
    """The dihedral closed form; per row |E_37.5 - E_0| <= T; tiles; diagnostics."""
    case = height_case(grazing)
    low_case = dihedral_case("dielectric", grazing, "vv")
    high_run = run_case(f"height-{grazing}", case)
    low_run = run_case(dihedral_name("dielectric", grazing, "vv"), low_case)
    high, low = sea_tests.read_rows(high_run), sea_tests.read_rows(low_run)
    klass = wall_class(case, (0.0, 0.0, HEIGHT_M))
    assert_class_field(high, case, klass, oref.EPS_DIELECTRIC, f"height {grazing}", True)

    assert high.columns == low.columns
    f64_positions = bool(high_run.files("block-*-carrier-entry_pos.f64le"))
    delta_high = oref.position_delta_m(f64_positions, float(np.max(np.abs(high.position_m))))
    delta_low = oref.position_delta_m(f64_positions, float(np.max(np.abs(low.position_m))))
    for row in range(len(high.time_s)):
        lit = np.flatnonzero(low.paths(row))
        total = float(np.sum(np.abs(low.amplitude[row, lit])))
        bound = oref.translation_bound(CARRIER_HZ, delta_low, delta_high, total)
        counts = (np.count_nonzero(high.paths(row)), lit.size)
        if counts[0] != counts[1]:
            print(f"height {grazing} row {row}: path counts differ {counts}; sliver budget added")
            bound += SLIVER_SHARE * total
        difference = abs(sea_tests.row_field(high, row) - sea_tests.row_field(low, row))
        if row == 0:
            print(
                f"height {grazing}: |dE| {difference:.3e}, bound {bound:.3e}, sum |S| {total:.3e}"
            )
        assert difference <= bound, (row, difference, bound)

        tiles = np.flatnonzero(low.order[row] == 1)
        zero_high = tiles[high.amplitude[row, tiles] == 0]
        zero_low = tiles[low.amplitude[row, tiles] == 0]
        np.testing.assert_array_equal(zero_high, zero_low)
        assert zero_low.size > 0, "no hidden wall tile"
        others = tiles[low.amplitude[row, tiles] != 0]
        reference = low.amplitude[row, others]
        rho = sbr_tests.AMPLITUDE_RTOL * np.abs(reference) + sbr_tests.AMPLITUDE_FLOOR * np.max(
            np.abs(reference)
        )
        assert np.all(np.abs(high.amplitude[row, others] - reference) <= rho), row
        moved = high.position_m[row, others] - low.position_m[row, others] - [0.0, 0.0, HEIGHT_M]
        assert np.max(np.abs(moved)) <= delta_low + delta_high + 1e-12, row

    high_record, low_record = one_record(high_run), one_record(low_run)
    assert [p["x_m"] for p in high_record["surface_patches"]] == [
        p["x_m"] for p in low_record["surface_patches"]
    ]
    assert [p["y_m"] for p in high_record["surface_patches"]] == [
        p["y_m"] for p in low_record["surface_patches"]
    ]
    for patch in high_record["surface_patches"]:
        assert patch["z_m"] == [HEIGHT_M, HEIGHT_M] and patch["slope_bound"] == 0.0
    assert high_record["surface_static"] is True


def test_height_radar_below_refused(refuse, run_case):
    """A radar below the surface is refused (look down).

    The radar is 30 m high at 20 km under a surface at 37.5 m; the 10 deg run is the control.
    """
    case = replace(height_case(10), radar=(0.0, -20000.0, 30.0))
    code, stderr, run = refuse("look-down", case)
    print(f"look-down: exit {code}: {stderr.strip()[-300:]}")
    assert code in REFUSAL_EXIT and re.search("look down", stderr, re.IGNORECASE)
    assert not run.files("block-*-signal-*")
    assert run_case("height-10", height_case(10)).files("block-*-signal-*")


# ===========================================================================
# Extent: tilted static planes
# ===========================================================================


def extent_case(gradient, grazing) -> Case:
    """The HH wall case on a tilted plane, the wall raised to TILT_HEIGHT_M."""
    surface = plane(TILT_HEIGHT_M, gradient)
    return wall_case(surface, grazing, "hh", positions=((0.0, 0.0, TILT_HEIGHT_M),))


def wall_box_corners(case: Case) -> list[np.ndarray]:
    """The posed wall's bounding-box corners (the wall is static)."""
    triangles = sea_tests.BODIES["wall"]().scene_triangles().reshape(-1, 3) + np.asarray(
        case.positions[0]
    )
    lo, hi = triangles.min(0), triangles.max(0)
    return [
        np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])
    ]


def extent_specular_points(case: Case) -> list[np.ndarray]:
    """The specular points of the wall box corners above the tilted plane."""
    gradient = (case.base.sea["params"]["gradient"][0], case.base.sea["params"]["gradient"][1])
    height = case.base.sea["params"]["height_m"]
    points = []
    for q in wall_box_corners(case):
        if q[2] > height + gradient[0] * q[0] + gradient[1] * q[1]:
            points.append(oref.specular_point(case.radar_m(), q, height, gradient))
    return points


EXTENT_KEYS = [(g, p) for g in range(len(GRADIENTS)) for p in (30, 10)]


@pytest.mark.parametrize("gradient,grazing", EXTENT_KEYS, ids=[f"g{g}-{p}" for g, p in EXTENT_KEYS])
def test_extent_containment_and_self_consistency(run_case, gradient, grazing):
    """Tilted-plane patches contain the specular points and match the model's geometry.

    Every specular point of a wall box corner lies in the patch (1e-6 m); z_m are the
    model's exact f32 extremes over the patch's vertices, slope_bound sqrt(a^2 + b^2) within
    2 sqrt 2 ulp_f32 / spacing, the plane's (a, b) within 1e-6 of the model's, residual_m <=
    4 ulp_f32 and residual_slope <= 2 sqrt 2 ulp_f32 / spacing + 1e-6; the plane rule from the
    reported plane and residuals with the reference horizon reach, snapped and shrunk by one
    spacing, lies inside the patch, and each side is at most its printed size + 2 spacings.
    """
    a, b = GRADIENTS[gradient]
    case = extent_case(GRADIENTS[gradient], grazing)
    run = run_case(f"extent-g{gradient}-{grazing}", case)
    record = one_record(run)
    assert record["surface_static"] is True
    patches = record["surface_patches"]
    anchors = sorted({int(p["anchor"]) for p in patches})
    points = extent_specular_points(case)
    assert points
    for anchor in anchors:
        mine = [p for p in patches if int(p["anchor"]) == anchor]
        for point in points:
            inside = any(
                p["x_m"][0] - CONTAINMENT_TOL_M <= point[0] <= p["x_m"][1] + CONTAINMENT_TOL_M
                and p["y_m"][0] - CONTAINMENT_TOL_M <= point[1] <= p["y_m"][1] + CONTAINMENT_TOL_M
                for p in mine
            )
            assert inside, (anchor, point.tolist(), [(p["x_m"], p["y_m"]) for p in mine])
    for patch in patches:
        i = np.arange(round(patch["x_m"][0] / SPACING_M), round(patch["x_m"][1] / SPACING_M) + 1)
        j = np.arange(round(patch["y_m"][0] / SPACING_M), round(patch["y_m"][1] / SPACING_M) + 1)
        x, y = np.meshgrid(i * SPACING_M, j * SPACING_M, indexing="ij")
        z = oref.plane_elevation(TILT_HEIGHT_M, (a, b), x, y).astype(np.float64)
        assert patch["z_m"] == [float(z.min()), float(z.max())], (patch["z_m"], z.min(), z.max())
        ulp = float(np.spacing(np.float32(np.max(np.abs(z)))))
        slope_tol = 2.0 * math.sqrt(2.0) * ulp / SPACING_M
        assert abs(patch["slope_bound"] - math.hypot(a, b)) <= slope_tol, patch["slope_bound"]
        zbar, fit_a, fit_b = patch["plane"]
        assert abs(fit_a - a) <= 1e-6 and abs(fit_b - b) <= 1e-6, patch["plane"]
        assert patch["residual_m"] <= 4.0 * ulp, patch["residual_m"]
        assert patch["residual_slope"] <= slope_tol + 1e-6, patch["residual_slope"]
        corners = wall_box_corners(case)
        footprint = (
            min(c[0] for c in corners),
            min(c[1] for c in corners),
            max(c[0] for c in corners),
            max(c[1] for c in corners),
        )
        z_low = min(c[2] for c in corners)
        z_top = max(c[2] for c in corners)
        radars = [case.radar_m()]

        def elevation(x, y):
            return oref.plane_elevation(TILT_HEIGHT_M, (a, b), x, y)

        ground = oref.footprint_ground(footprint, elevation, SPACING_M)
        horizon = oref.horizon_reach(footprint, z_low, ground, radars, elevation, SPACING_M)
        assert abs(patch["horizon_m"] - horizon) <= SPACING_M, (patch["horizon_m"], horizon)
        specular = oref.plane_rule_rectangle(
            footprint,
            z_low,
            z_top,
            (zbar, fit_a, fit_b, *patch["plane_center_m"]),
            patch["residual_m"],
            patch["residual_slope"],
            ground,
            radars,
            SPACING_M,
        )
        # The horizon reach joins as occluder geometry, grown by the margin 2 spacing + s_r.
        sweep = oref.horizon_sweep(
            footprint, horizon, radars, ground, 2.0 * SPACING_M + patch["residual_m"]
        )
        rect = oref.united(
            oref.snapped(specular, SPACING_M),
            None if sweep is None else oref.snapped(sweep, SPACING_M),
        )
        shrunk = (
            rect[0] + SPACING_M,
            rect[1] + SPACING_M,
            rect[2] - SPACING_M,
            rect[3] - SPACING_M,
        )
        assert (
            patch["x_m"][0] <= shrunk[0] + 1e-9
            and patch["y_m"][0] <= shrunk[1] + 1e-9
            and patch["x_m"][1] >= shrunk[2] - 1e-9
            and patch["y_m"][1] >= shrunk[3] - 1e-9
        ), (patch, rect)
        side_x, side_y = EXTENT_SIDES_M[(gradient, grazing)]
        sides = (patch["x_m"][1] - patch["x_m"][0], patch["y_m"][1] - patch["y_m"][0])
        assert sides[0] <= side_x + 1e-9 and sides[1] <= side_y + 1e-9, (sides, (side_x, side_y))
    print(
        f"extent g{gradient} {grazing}: patches "
        f"{[(p['x_m'], p['y_m'], p['z_m'], p['horizon_m']) for p in patches]}; "
        f"specular x {min(p[0] for p in points):.3f}..{max(p[0] for p in points):.3f}, "
        f"y {min(p[1] for p in points):.3f}..{max(p[1] for p in points):.3f}"
    )


# ===========================================================================
# Velocity, ownership
# ===========================================================================

VELOCITY_TIMES = tuple(0.01 * p for p in range(16))


def velocity_case(moving: bool) -> Case:
    """The wall case on the conductor plane over VELOCITY_TIMES, moving or static."""
    base = sea_tests.calm(
        ["wall"], 30, "hh", diagnostics=True, times=VELOCITY_TIMES, tx_per_block=4
    )
    case = Case(replace(base, sea=uniform(oref.EPS_CONDUCTOR)))
    return replace(case, velocity=MOVING_VELOCITY) if moving else case


def test_velocity_static_surface_and_moving_wall(run_case):
    """A static surface gives static carriers; a moving wall gives its range rate.

    Static hull: every path carrier's velocity is exactly 0, anchors the first and last
    look only, anchor_max_s 0, surface_update_s 0. Moving hull: the wall-ground class's range
    rate is v_y cos psi (1e-3).
    """
    static_run = run_case("velocity-static", velocity_case(False))
    rows = sea_tests.read_rows(static_run)
    for row in range(len(rows.time_s)):
        paths = np.flatnonzero(rows.order[row] >= 2)
        assert np.all(rows.velocity_mps[row, paths] == 0.0), row
    record = one_record(static_run)
    # The aspect coverage always starts with the first and the last look
    # (sbr/anchor_coverage.hpp), so a static scene has [0, last] and no time-rule anchor
    # between them (the still sea has [0, 3] in sea_cases.py).
    print(f"velocity static: anchors {record['anchors']}, anchor_max_s {record['anchor_max_s']}")
    assert record["anchors"] == [0, len(VELOCITY_TIMES) - 1]
    assert float(record["anchor_max_s"]) == 0.0
    assert float(record["surface_update_s"]) == 0.0

    case = velocity_case(True)
    rows = sea_tests.read_rows(run_case("velocity-moving", case))
    psi = math.radians(30.0)
    expected = MOVING_VELOCITY[1] * math.cos(psi)
    worst, checked = 0.0, 0
    for row in range(len(rows.time_s)):
        offset = np.asarray(MOVING_VELOCITY) * float(rows.time_s[row])
        klass = wall_class(case, tuple(offset))
        columns = sea_tests.class_members(rows, row, [klass])[klass.name]
        assert columns, f"row {row}: no wall-ground carrier"
        line = rows.position_m[row, columns] - rows.tx_m[row]
        rate = np.sum(rows.velocity_mps[row, columns] * line, axis=1) / np.linalg.norm(line, axis=1)
        worst = max(worst, float(np.max(np.abs(rate - expected))))
        checked += len(columns)
    print(f"velocity moving: {checked} carriers, worst |range rate - v_y cos psi| {worst:.2e} m/s")
    assert worst <= RANGE_RATE_TOL_M_S


def test_ownership_submerged_box(run_case):
    """A box under the static conductor plane at 60 deg returns nothing.

    Every carrier of every row is 0, and the column count equals the run without a surface.
    """
    base = replace(sea_tests.RUNS["submerged-steep"], sea=uniform(oref.EPS_CONDUCTOR))
    rows = sea_tests.read_rows(run_case("ownership-submerged", Case(base)))
    dry = sea_tests.read_rows(
        run_case("ownership-submerged-nosurface", Case(sea_tests.RUNS["submerged-nosea"]))
    )
    assert rows.columns == dry.columns
    assert np.all(rows.raw == 0), "a carrier under the surface is not 0"
    assert np.count_nonzero(dry.amplitude) > 0
    print(
        f"ownership: {rows.columns} columns, all 0; {np.count_nonzero(dry.amplitude)} lit "
        "without a surface"
    )


# ===========================================================================
# Refusals
# ===========================================================================


def rename_slot(config: dict) -> dict:
    """Rename the mechanism's surface slot to sea."""
    mechanism = config["models"][cs.MECHANISM_MODEL]
    mechanism["models"] = {
        ("sea" if k == "surface" else k): v for k, v in mechanism["models"].items()
    }
    return config


def rename_block(config: dict) -> dict:
    """Rename the mechanism's surface_patch block to sea_patch."""
    params = config["models"][cs.MECHANISM_MODEL]["params"]
    params["sea_patch"] = params.pop("surface_patch")
    return config


def drop_surface(config: dict) -> dict:
    """Remove the mechanism's surface slot and the surface model."""
    mechanism = config["models"][cs.MECHANISM_MODEL]
    mechanism["models"].pop("surface")
    config["models"].pop(SURFACE_MODEL, None)
    return config


def static_wall(surface=None, **extra) -> Case:
    """The HH wall case at 30 deg on the surface (the uniform dielectric by default)."""
    return wall_case(surface or uniform(oref.EPS_DIELECTRIC), 30, "hh", **extra)


def two_seas_case(surface: dict) -> Case:
    """A seakeeping hull riding sea B; the scene's surface is `surface`."""
    base = replace(
        sea_tests.REFUSALS["two-seas"][0],
        sea=surface,
        diagnostics=True,
        seakeeping_sea=sea_tests.SEA_MODEL_B,
    )
    return Case(base)


def refusal_cases() -> dict:
    """name -> (Case, stderr pattern, control Case or None)."""
    partial_area = ((-0.5, 0.5), (-0.5, 0.5))
    covering_area = ((-50.0, 50.0), (-50.0, 50.0))
    return {
        "no-elevation": (static_wall(plane(fields=["displacement"])), r"elevation", None),
        "outside-area": (
            static_wall(plane(area=partial_area)),
            r"outside|area|NaN|not finite",
            static_wall(plane(area=covering_area)),
        ),
        "update-s": (
            static_wall(plane(), surface_patch={"update_s": 0.05}),
            r"update_s|static",
            None,
        ),
        "every-pulse": (
            static_wall(plane(), surface_patch={"sample_every_pulse": True}),
            r"sample_every_pulse|static",
            None,
        ),
        "moments-no-velocity": (static_wall(plane(moments="zero")), r"orbital|velocity", None),
        "velocity-no-moments": (
            static_wall(plane(fields=["elevation", "orbital_velocity"])),
            r"spectral|moments|static",
            None,
        ),
        "material-nan": (
            static_wall(reflective([material((-0.1, 0.1), oref.EPS_DIELECTRIC)])),
            r"material|reflectivity|permittivity",
            static_wall(uniform(oref.EPS_DIELECTRIC)),
        ),
        "active": (
            static_wall(uniform(complex(15.0, 3.0))),
            r"permittivity|passive|imaginary",
            static_wall(uniform(oref.EPS_DIELECTRIC)),
        ),
        "negative-rms": (
            static_wall(uniform(oref.EPS_DIELECTRIC, -0.001)),
            r"rms|sigma|rough",
            static_wall(uniform(oref.EPS_DIELECTRIC, 0.0)),
        ),
        "open-mesh": (
            Case(replace(sea_tests.calm(["open_plate"], 30, "hh"), sea=plane())),
            clutter_tests.CLOSED_PATTERN,
            None,
        ),
        "block-without-slot": (
            replace(static_wall(plane(), surface_patch={"spacing_m": 0.5}), transform=drop_surface),
            r"surface_patch|surface slot",
            None,
        ),
        "sea-slot": (
            replace(static_wall(plane()), transform=rename_slot),
            r"(\bsea\b.*\b(unknown|not|slot|key)\b)|(\b(unknown|not|slot|key)\b.*\bsea\b)",
            static_wall(plane()),
        ),
        "sea-block": (
            replace(static_wall(plane(), surface_patch={"spacing_m": 0.5}), transform=rename_block),
            r"(sea_patch.*\b(unknown|not|slot|key)\b)|(\b(unknown|not|slot|key)\b.*sea_patch)",
            static_wall(plane(), surface_patch={"spacing_m": 0.5}),
        ),
        "two-environments": (
            two_seas_case(plane()),
            clutter_tests.TWO_SEAS_PATTERN,
            Case(replace(sea_tests.RUNS["two-seas-control"], diagnostics=True)),
        ),
        "sea-water-keys": (
            static_wall(uniform(oref.EPS_DIELECTRIC), surface_patch={"sea_temperature_c": 5.0}),
            r"sea_temperature_c|salinity_psu|default material",
            static_wall(uniform(oref.EPS_DIELECTRIC)),
        ),
        "mixin-on-spectral": (
            static_wall(
                reflective(
                    [material(EVERYWHERE, oref.EPS_DIELECTRIC)],
                    fields=["elevation", "orbital_velocity"],
                    moments="zero",
                )
            ),
            r"ISurfaceReflectivity|spectral|moving",
            static_wall(plane(fields=["elevation", "orbital_velocity"], moments="zero")),
        ),
    }


REFUSAL_NAMES = list(refusal_cases())


@pytest.mark.parametrize("name", REFUSAL_NAMES)
def test_refusals_refused_with_control(refuse, run_case, name):
    """Exit 1 or 2, its pattern on stderr, no signal file; the control runs and is finite."""
    case, pattern, control = refusal_cases()[name]
    code, stderr, run = refuse(name, case)
    print(f"{name}: exit {code}: {stderr.strip()[-400:]}")
    assert code in REFUSAL_EXIT, code
    assert re.search(pattern, stderr, re.IGNORECASE), stderr[-2000:]
    assert not run.files("block-*-signal-*")
    if control is not None:
        rows = sea_tests.read_rows(run_case(f"control-{name}", control))
        assert np.all(np.isfinite(rows.amplitude)) and np.all(np.isfinite(rows.position_m))


# ===========================================================================
# Calls: the mixin at prepare only
# ===========================================================================

CALLS_LINE = re.compile(r"test\.surface\.reflective_plane reflectivity: (\d+) points")


def test_calls_at_prepare_only(run_case):
    """The reflectivity mixin is called at prepare only.

    The materials half run with 4 blocks of 4 rows: 1 <= calls <= the distinct planned patches,
    and the points cover every covered lattice cell.
    """
    times = tuple(0.0137 + 0.0613 * p for p in range(16))
    case = materials_case("half", "hh", times=times, tx_per_block=4)
    run = run_case("calls-half-4x4", case)
    counts = []
    for log in ("stderr.log", "stdout.log"):
        counts += [int(m.group(1)) for m in CALLS_LINE.finditer((run.directory / log).read_text())]
    record = one_record(run)
    patches = {(tuple(p["x_m"]), tuple(p["y_m"])) for p in record["surface_patches"]}
    cells = set()
    for (x0, x1), (y0, y1) in patches:
        for i in range(round(x0 / SPACING_M), round(x1 / SPACING_M)):
            for j in range(round(y0 / SPACING_M), round(y1 / SPACING_M)):
                cells.add((i, j))
    print(
        f"calls: {len(counts)} calls of {counts} points; {len(patches)} patches, {len(cells)} cells"
    )
    assert 1 <= len(counts) <= len(patches)
    assert sum(counts) >= len(cells)
    assert len(sea_tests.read_rows(run).time_s) == 16
