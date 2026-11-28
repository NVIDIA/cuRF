# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonical checks of scene_sbr's ground bounces on the terrain.

Every case is the pipeline of test_surfaces.build_config (pd-polarized.yaml, 10 GHz,
isotropic unit antennas, a static radar 20 km from the scene at grazing psi toward -y,
max_tile_m 0.15, diagnostics) with the `surface` slot bound to curf.terrain.surface
importing crafted layers (terrain_reference write_layers: 256 x 256 cells at 0.5 m from
(-64.25, -64.25), one land class, uniform moisture, rms and elevation, no canopy). The PEC
reference is the test plug-in's test.surface.reflective_plane with the conductor
(CURF_TEST_SURFACE_PLUGINS names the test plug-in's directory). Expected values come from
terrain_reference.py, surfaces_reference.py and sea_reference.py.

Grounds at the carrier (10 GHz): `asph` (road class, rms 0: the smooth Fresnel ground the
terrain can express), `soil` (bare soil, m_v 0.20, rms 2.5 mm) and `soil13` (rms 13.2 mm).

Checks (names are the ctest groups ship_sea.terrain.<group>):
- setup: host only. Dobson and asphalt against their printed values, the printed tables,
  the plate strip.
- dihedral: the wall on asph and soil, 30 and 45 deg, HH and VV: the class field against
  Gamma_p rho_MB sqrt(4 pi) A / lambda within 1e-2 |S|, outside the class <= 1e-3.
- trihedral: the corner on asph and soil: f_HH = Gamma_H rho, f_VV = -Gamma_V rho.
- image: a raised PEC plate (z 0.3-0.9 m) on asph and on the PEC plane: the double bounce
  at the empty foot line equals the touching wall's closed form.
- fresnel: terrain against the PEC plane per carrier: bitwise carrier geometry,
  a_terrain / a_PEC = Gamma_p(eps) rho / Gamma_p(PEC) per lit class carrier, the class power
  ratio.
- placement: soil at 37.5 m with the wall posed by curf.terrain.placement.
The diagnostics are asserted on every terrain run.

Runs land under examples/maritime/ship-sea-sar/data/output/physics/terrain-*, configs under
.../data/output/terrain/configs and the crafted layers under .../data/output/terrain/layers.
"""

import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

# This directory's modules (the references and the other tests' helpers), under any import mode.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import sea_cases as sea_tests  # noqa: E402
import surfaces_reference as oref  # noqa: E402
import terrain_reference as tref  # noqa: E402
import test_surfaces as surface_tests  # noqa: E402

ROOT = surface_tests.ROOT
OUTPUT = surface_tests.OUTPUT
CONFIG_DIRECTORY = OUTPUT / "terrain" / "configs"
LAYER_DIRECTORY = OUTPUT / "terrain" / "layers"
CARRIER_HZ = sea_tests.CARRIER_HZ
LAYER_SPACING_M = tref.LAYER_GRID["spacing_m"]
HEIGHT_M = 37.5  # placement
REFLECTIVITY_LINE = re.compile(
    r"curf\.terrain\.surface reflectivity: (\d+) points at ([0-9.eE+-]+) Hz"
)

# ---------------------------------------------------------------------------
# Frozen tolerances
# ---------------------------------------------------------------------------

FIELD_RTOL = 1e-2  # dihedral, trihedral, image, placement: |E_class - S| / |S|
OUTSIDE_SHARE_MAX = 1e-3  # dihedral: sum |S| outside the class

# ---------------------------------------------------------------------------
# Bodies: the wall and corner of sea_cases.py, and the raised plate
# ---------------------------------------------------------------------------

PLATE_ID = 21
sea_tests.BODIES.setdefault(
    "raised_plate", lambda: sea_tests.Body("raised_plate", tref.plate_solid(), PLATE_ID)
)

# ---------------------------------------------------------------------------
# Surfaces and cases
# ---------------------------------------------------------------------------

GROUND_KEYS = ("asph", "soil")
_WRITTEN: set = set()


def terrain(ground: str, elevation_m: float = 0.0) -> dict:
    """curf.terrain.surface on the crafted layers of `ground` at uniform elevation."""
    name = f"{ground}-h{elevation_m:g}"
    directory = ROOT / LAYER_DIRECTORY / name
    if name not in _WRITTEN:
        tref.write_layers(directory, ground, elevation_m)
        _WRITTEN.add(name)
    return tref.surface_model(directory)


def pec() -> dict:
    """The PEC reference: the test plug-in's reflective plane with the conductor."""
    return surface_tests.uniform(oref.EPS_CONDUCTOR)


def eps_of(ground: str) -> complex:
    """The ground's complex permittivity at the carrier; the conductor for "pec"."""
    return oref.EPS_CONDUCTOR if ground == "pec" else tref.ground_permittivity(ground, CARRIER_HZ)


def rho_of(ground: str, grazing_rad: float) -> float:
    """The ground's roughness factor at the grazing angle; 1 for "pec"."""
    return 1.0 if ground == "pec" else tref.roughness_factor(ground, grazing_rad, CARRIER_HZ)


def surface_of(ground: str, elevation_m: float = 0.0) -> dict:
    """The surface model of the ground: the PEC plane or the terrain at the elevation."""
    return pec() if ground == "pec" else terrain(ground, elevation_m)


def body_case(body: str, ground: str, grazing, pol) -> surface_tests.Case:
    """The sea_cases calm case of one body (max_bounces 3 for the corner) on a ground."""
    base = sea_tests.calm([body], grazing, pol, diagnostics=True)
    return surface_tests.Case(replace(base, sea=surface_of(ground)))


def placed_wall(config: dict) -> dict:
    """Set the wall's kinematics to curf.terrain.placement on the scene's surface.

    The wall is upright at the origin, heading 0, footprint 0.6 x 0.6, height 0.6.
    """
    motion = config["models"]["body_wall_motion"]
    config["models"]["body_wall_motion"] = {
        "type": "curf.terrain.placement",
        "models": {"terrain": sea_tests.SEA_MODEL},
        "params": {
            "entity_id": int(motion["params"]["entity_id"]),
            "position_m": [0.0, 0.0],
            "heading_deg": 0.0,
            "mode": "upright",
            "footprint_m": [0.6, 0.6],
            "height_m": 0.6,
        },
    }
    return config


def placement_case(pol: str) -> surface_tests.Case:
    """The wall on soil terrain at HEIGHT_M, placed by curf.terrain.placement, at 45 deg."""
    case = surface_tests.wall_case(
        terrain("soil", HEIGHT_M), 45, pol, radar_offset=(0.0, 0.0, HEIGHT_M)
    )
    return replace(case, transform=placed_wall)


def write_config(config: dict, name: str) -> str:
    """Write the config under CONFIG_DIRECTORY/name and return its repository-relative path."""
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by test_terrain.py from pd-polarized.yaml; do not edit.\n"
    body = yaml.dump(
        config, Dumper=sea_tests.cs._ConfigDumper, sort_keys=False, default_flow_style=False
    )
    (ROOT / path).write_text(header + body)
    return str(path)


@pytest.fixture(scope="module")
def run_case(run_pipeline):
    """run(name, case) -> Run; each name once per module, a failure remembered and repeated."""
    cache: dict[str, object] = {}

    def run(name: str, case: surface_tests.Case):
        if name not in cache:
            try:
                config = write_config(surface_tests.build_config(case), f"terrain-{name}")
                cache[name] = run_pipeline(
                    config,
                    f"terrain-{name}",
                    extra_plugins=[surface_tests.surface_plugin()],
                )
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return run


# ---------------------------------------------------------------------------
# Classes, references and diagnostics
# ---------------------------------------------------------------------------


def front_faces() -> tuple:
    """The face sequence of the wall's front face followed by the ground."""
    return (("pec", (0.0, -1.0, 0.0)), ("sea", None))


def plate_class(case: surface_tests.Case) -> sea_tests.RetroClass:
    """The plate-ground class at the foot line (image theory); A = 2 w (z1 - z0) cos psi."""
    psi = math.radians(case.base.grazing_deg)
    z0, z1 = tref.PLATE["z_m"]
    width = tref.PLATE["x_m"][1] - tref.PLATE["x_m"][0]
    return sea_tests.RetroClass(
        "plate-ground",
        tref.foot_line_half_length(case.radar_m()),
        front_faces(),
        2.0 * width * (z1 - z0) * math.cos(psi),
    )


def class_reference(klass, case: surface_tests.Case, ground: str) -> complex:
    """S = sequence factor (Gamma_H, Gamma_V of the ground) x rho_MB(psi) sqrt(4 pi) A / lambda."""
    psi = math.radians(case.base.grazing_deg)
    return surface_tests.class_reference(klass, case, eps_of(ground)) * rho_of(ground, psi)


def assert_class_field(rows, klass, expected: complex, label: str, check_outside: bool) -> None:
    """Assert each row's class field matches the expected value.

    With check_outside, sum |S| outside the class stays within OUTSIDE_SHARE_MAX of the total.
    """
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
        assert members[klass.name], f"{label} row {row}: no class carrier"
        assert error <= FIELD_RTOL, (row, error)
        if check_outside:
            assert outside <= OUTSIDE_SHARE_MAX * total, (row, outside / total)


def reflectivity_calls(run) -> list[tuple[int, float]]:
    """The reflectivity() log lines of the run as parsed pairs."""
    calls = []
    for log in ("stderr.log", "stdout.log"):
        text = (run.directory / log).read_text()
        calls += [(int(m.group(1)), float(m.group(2))) for m in REFLECTIVITY_LINE.finditer(text)]
    return calls


def assert_terrain_diagnostics(run, elevation_m: float, label: str) -> dict:
    """Assert the terrain diagnostics of a static, single-material surface.

    One record, surface_static, one material; every patch horizon 0, slope_bound 0,
    z_m [h0, h0] and edges on the 0.5 m layer cell; candidates with the surface, free slots;
    exactly one reflectivity() log line.
    """
    record = surface_tests.one_record(run)
    assert record["surface_static"] is True, record
    assert record["surface_material_count"] == 1, record["surface_material_count"]
    patches = record["surface_patches"]
    assert patches, "no surface patch"
    for patch in patches:
        assert patch["horizon_m"] == 0.0, patch
        assert patch["slope_bound"] == 0.0, patch
        assert patch["z_m"] == [elevation_m, elevation_m], patch
        for edge in (*patch["x_m"], *patch["y_m"]):
            assert edge / LAYER_SPACING_M == round(edge / LAYER_SPACING_M), patch
    assert record["candidates_with_surface"] > 0, record
    assert record["slots_used"] < record["slots"], record
    calls = reflectivity_calls(run)
    print(
        f"{label} diagnostics: {len(patches)} patches {[(p['x_m'], p['y_m']) for p in patches]}, "
        f"candidates {record['candidates']} ({record['candidates_with_surface']} with the "
        f"surface), slots {record['slots_used']}/{record['slots']}, reflectivity calls {calls}"
    )
    assert len(calls) == 1, calls
    return record


# ===========================================================================
# setup: host only (runs nothing)
# ===========================================================================


def close(value: complex, printed: complex, half_unit: float) -> bool:
    """True when both parts of value lie within half_unit of the printed value."""
    return (
        abs(value.real - printed.real) <= half_unit and abs(value.imag - printed.imag) <= half_unit
    )


def two_digit(value: float, printed: float) -> bool:
    """value agrees with a two-significant-digit print (half a unit in the second digit)."""
    place = 10.0 ** (math.floor(math.log10(abs(printed))) - 1)
    return abs(value - printed) <= 0.5 * place * (1.0 + 1e-6)


def ratio_function(ground: str, pol: str):
    """psi -> r(psi) = Gamma_p(eps, psi) rho(psi) / Gamma_p(PEC, psi)."""
    eps = eps_of(ground)
    return lambda p: oref.material_ratio(pol, p, eps, oref.EPS_CONDUCTOR) * rho_of(ground, p)


def test_setup_materials():
    """Dobson and asphalt permittivities reproduce their printed tables.

    Dobson (loam, 20 C, Stogryn) reproduces the printed table at 9.65, 5.405 and 10 GHz
    to its ten printed digits; asphalt is 5.0 - 0.0534 / (2 pi f eps0) j.
    """
    for (moisture, ghz), printed in tref.DOBSON_TABLE.items():
        eps = tref.dobson(moisture, ghz * 1e9)
        assert tref.printed_digits_error(eps, printed), (moisture, ghz, eps, printed)
    for ghz, printed in tref.ASPHALT_TABLE.items():
        eps = tref.asphalt(ghz * 1e9)
        assert tref.printed_digits_error(eps, printed), (ghz, eps, printed)
    # The f32-widened m_v moves eps by about 1e-8 relative, below every tolerance.
    shift = abs(tref.dobson(tref.f32(0.20), CARRIER_HZ) / tref.dobson(0.20, CARRIER_HZ) - 1.0)
    print(f"setup: Dobson and asphalt reproduce the printed tables; f32 m_v shift {shift:.1e}")
    assert shift <= 1e-7


def test_setup_closed_forms():
    """The closed forms reproduce the printed tables.

    The tables: Fresnel, rho_MB, apertures, S and sigma per run, the terrain-to-PEC
    ratios and their spread terms at 1.1e-4 rad, and the plate's ground strip.
    """
    for grazing, grounds in tref.FRESNEL_TABLE.items():
        psi = math.radians(grazing)
        for ground, (gh, gv, rho_25, rho_132) in grounds.items():
            got_h, got_v = oref.fresnel(eps_of(ground), psi)
            assert close(got_h, gh, 5.1e-7) and close(got_v, gv, 5.1e-7), (grazing, ground)
            if ground == "soil":
                assert abs(rho_of("soil", psi) - rho_25) <= 5.1e-7, (grazing, rho_of("soil", psi))
                assert abs(rho_of("soil13", psi) - rho_132) <= 5.1e-7, grazing
            else:
                assert rho_of(ground, psi) == 1.0
        got_h, got_v = oref.fresnel(oref.EPS_CONDUCTOR, psi)
        assert abs(got_h.real - tref.PEC_GAMMA_TABLE[0]) <= 1.1e-6, (grazing, got_h)
        assert abs(got_v.real - tref.PEC_GAMMA_TABLE[1]) <= 3.1e-6, (grazing, got_v)
    for (body, grazing), area in tref.APERTURE_TABLE.items():
        psi = math.radians(grazing)
        mine = (
            oref.dihedral_aperture(sea_tests.WALL["width_m"], sea_tests.WALL["height_m"], psi)
            if body == "wall"
            else oref.trihedral_aperture(
                sea_tests.CORNER["arm_m"], sea_tests.CORNER["height_m"], psi
            )
        )
        assert abs(mine - area) <= 5.1e-7, (body, grazing, mine)
    for (body, ground, grazing), values in tref.FIELD_TABLE.items():
        for pol, (printed, sigma) in zip(("hh", "vv"), values, strict=True):
            case = body_case(body, ground, grazing, pol)
            klass = (
                surface_tests.wall_class(case)
                if body == "wall"
                else surface_tests.corner_class(case)
            )
            got = class_reference(klass, case, ground)
            if ground == "pec":  # printed real: the conductor's Im is about 1e-6 |S|
                assert abs(got.real - printed) <= 5.1e-6 and abs(got.imag) <= 2e-6 * abs(got), got
            else:
                assert close(got, complex(printed), 5.1e-6), (body, ground, grazing, pol, got)
            assert abs(tref.rcs_dbsm(got) - sigma) <= 5.1e-4, (body, ground, grazing, pol)
            # The plate's class has the wall's aperture and field.
            if body == "wall" and ground in ("asph", "pec"):
                plate = plate_class(body_case("raised_plate", ground, grazing, pol))
                assert abs(plate.aperture_m2 - klass.aperture_m2) <= 1e-12
                assert abs(plate.half_length_m - klass.half_length_m) <= 1e-9
    for (grazing, ground), (r_hh, r_vv, p_hh, p_vv, s_hh, s_vv) in tref.RATIO_TABLE.items():
        psi = math.radians(grazing)
        for pol, r0, power, spread in (("hh", r_hh, p_hh, s_hh), ("vv", r_vv, p_vv, s_vv)):
            function = ratio_function(ground, pol)
            mine = function(psi)
            assert close(mine, r0, 5.1e-7), (grazing, ground, pol, mine)
            assert abs(abs(mine) ** 2 - power) <= 5.1e-7, (grazing, ground, pol, abs(mine) ** 2)
            term = oref.spread_tolerance(function, psi, tref.PRINTED_SPREAD_RAD) / abs(mine)
            print(f"setup {grazing} {ground} {pol}: spread/|r0| {term:.3e} (printed {spread:.1e})")
            assert two_digit(term, spread), (grazing, ground, pol, term, spread)
    for grazing, strip, offset in ((30, (-1.559, -0.520), 0.300), (45, (-0.900, -0.300), 0.424)):
        psi = math.radians(grazing)
        mine = tref.plate_ground_strip(psi)
        assert abs(mine[0] - strip[0]) <= 5e-4 and abs(mine[1] - strip[1]) <= 5e-4, mine
        radar = body_case("raised_plate", "asph", grazing, "hh").radar_m()
        assert abs(tref.plate_offset_m(radar) - offset) <= 5e-4, tref.plate_offset_m(radar)
        assert tref.plate_offset_m(radar) >= 1000.0 * sea_tests.PATH_RANGE_TOL_M


def test_setup_layers():
    """The crafted layers hold the manifest's grid and the ground in every cell.

    The manifest's grid, eleven layers, an empty instance table and the ground's class,
    moisture and rms in every cell; lattice vertices on layer centers.
    """
    directory = ROOT / LAYER_DIRECTORY / "setup-soil13"
    tref.write_layers(directory, "soil13", HEIGHT_M)
    manifest = yaml.safe_load((directory / "layers.json").read_text())
    assert [entry["name"] for entry in manifest["layers"]] == [name for name, _, _ in tref.LAYERS]
    assert manifest["instances"]["count"] == 0 and (directory / "instances.bin").stat().st_size == 0
    shape = (manifest["ny"], manifest["nx"])
    assert shape == (256, 256)
    elevation = np.fromfile(directory / "elevation.bin", "<f4").reshape(shape)
    land = np.fromfile(directory / "land_cover.bin", "u1").reshape(shape)
    rms = np.fromfile(directory / "soil_rms_height.bin", "<f4").reshape(shape)
    assert np.all(elevation == np.float32(HEIGHT_M)) and np.all(land == tref.LAND_BARE_SOIL)
    assert np.all(rms == np.float32(0.0132))
    x0, spacing = manifest["origin_m"][0], manifest["spacing_m"]
    centers = x0 + (np.arange(manifest["nx"]) + 0.5) * spacing
    assert np.all(centers / LAYER_SPACING_M == np.round(centers / LAYER_SPACING_M))


# ===========================================================================
# Dihedral, trihedral
# ===========================================================================

TERRAIN_KEYS = [(m, g, p) for m in GROUND_KEYS for g in (30, 45) for p in ("hh", "vv")]
TERRAIN_IDS = [f"{m}-{g}-{p}" for m, g, p in TERRAIN_KEYS]


def wall_name(ground, grazing, pol) -> str:
    """The run name of the wall case."""
    return f"wall-{ground}-{grazing}-{pol}"


def wall_run(run_case, ground, grazing, pol):
    """The wall case on the ground and its run."""
    case = body_case("wall", ground, grazing, pol)
    return case, run_case(wall_name(ground, grazing, pol), case)


@pytest.mark.parametrize("ground,grazing,pol", TERRAIN_KEYS, ids=TERRAIN_IDS)
def test_dihedral_closed_form(run_case, ground, grazing, pol):
    """The dihedral on terrain matches its closed form at the fold line.

    One class at the fold line, S = Gamma_p(eps, psi) rho_MB sqrt(4 pi) 2 w h cos psi / lambda
    within 1e-2 |S|; outside the class sum |S| <= 1e-3 sum |S|; the diagnostics.
    """
    case, run = wall_run(run_case, ground, grazing, pol)
    label = f"dihedral {ground} {grazing} {pol}"
    klass = surface_tests.wall_class(case)
    expected = class_reference(klass, case, ground)
    assert_class_field(sea_tests.read_rows(run), klass, expected, label, True)
    assert_terrain_diagnostics(run, 0.0, label)


@pytest.mark.parametrize("ground,grazing,pol", TERRAIN_KEYS, ids=TERRAIN_IDS)
def test_trihedral_closed_form(run_case, ground, grazing, pol):
    """The corner on the terrain matches its closed form.

    A = cos psi (2 h W - W^2 tan psi / 2), f_HH = Gamma_H rho, f_VV = -Gamma_V rho, within
    1e-2 |S| (outside the class: reported); the diagnostics.
    """
    case = body_case("corner", ground, grazing, pol)
    run = run_case(f"corner-{ground}-{grazing}-{pol}", case)
    label = f"trihedral {ground} {grazing} {pol}"
    klass = surface_tests.corner_class(case)
    expected = class_reference(klass, case, ground)
    assert_class_field(sea_tests.read_rows(run), klass, expected, label, False)
    assert_terrain_diagnostics(run, 0.0, label)


# ===========================================================================
# Image: a raised PEC plate
# ===========================================================================

IMAGE_KEYS = [("asph", g, p) for g in (30, 45) for p in ("hh", "vv")] + [("pec", 45, "hh")]
IMAGE_IDS = [f"{m}-{g}-{p}" for m, g, p in IMAGE_KEYS]


@pytest.mark.parametrize("ground,grazing,pol", IMAGE_KEYS, ids=IMAGE_IDS)
def test_image_raised_plate(run_case, ground, grazing, pol):
    """A raised plate's image class holds the touching wall's closed form.

    The class at the foot line's L/2 (no material there) holds the touching wall's closed form
    within 1e-2 |S| (outside the class: reported); the diagnostics on the terrain runs.
    """
    case = body_case("raised_plate", ground, grazing, pol)
    run = run_case(f"plate-{ground}-{grazing}-{pol}", case)
    label = f"image {ground} {grazing} {pol}"
    klass = plate_class(case)
    rows = sea_tests.read_rows(run)
    plate_mid = klass.half_length_m - tref.plate_offset_m(case.radar_m())
    near_plate = sum(
        int(
            np.count_nonzero(
                np.abs(rows.ranges_m(r)[np.flatnonzero(rows.paths(r))] - plate_mid)
                <= sea_tests.PATH_RANGE_TOL_M
            )
        )
        for r in range(len(rows.time_s))
    )
    print(f"{label}: path carriers at the plate's mid-height range {near_plate}")
    assert_class_field(rows, klass, class_reference(klass, case, ground), label, False)
    if ground != "pec":
        assert_terrain_diagnostics(run, 0.0, label)


# ===========================================================================
# Fresnel: terrain against PEC, per carrier
# ===========================================================================

FRESNEL_KEYS = [
    (m, g, p) for m in ("asph", "soil", "soil13") for g in (30, 45) for p in ("hh", "vv")
]


def geometry_equal(a, b) -> bool:
    """Position, velocity, instance, order and the lit state of every carrier, bitwise."""
    return (
        a.columns == b.columns
        and np.array_equal(a.time_s, b.time_s)
        and np.array_equal(a.position_m, b.position_m)
        and np.array_equal(a.velocity_mps, b.velocity_mps)
        and np.array_equal(a.instance, b.instance)
        and np.array_equal(a.order, b.order)
        and np.array_equal(a.raw != 0, b.raw != 0)
    )


@pytest.mark.parametrize(
    "ground,grazing,pol", FRESNEL_KEYS, ids=[f"{m}-{g}-{p}" for m, g, p in FRESNEL_KEYS]
)
def test_fresnel_against_pec(run_case, ground, grazing, pol):
    """Terrain carriers equal PEC carriers scaled by the Fresnel ratio r0.

    Bitwise carrier geometry; every lit class carrier's a_terrain / a_PEC = r0 within the
    spread term (1.5 x the patch grazing spread) + 1.5 L |r0|; the class power ratio |r0|^2
    within (1 + kappa t)^2 - 1; the diagnostics.
    """
    case, terrain_run = wall_run(run_case, ground, grazing, pol)
    pec_case, pec_run = wall_run(run_case, "pec", grazing, pol)
    label = f"fresnel {ground} {grazing} {pol}"
    record = assert_terrain_diagnostics(terrain_run, 0.0, label)
    terrain_rows, pec_rows = sea_tests.read_rows(terrain_run), sea_tests.read_rows(pec_run)
    assert geometry_equal(terrain_rows, pec_rows), f"{label}: carrier geometry differs from PEC's"
    same_patches = [(p["x_m"], p["y_m"]) for p in record["surface_patches"]] == [
        (p["x_m"], p["y_m"]) for p in surface_tests.one_record(pec_run)["surface_patches"]
    ]
    print(f"{label}: carrier geometry bitwise equal; patch rectangles equal {same_patches}")

    psi0 = math.radians(grazing)
    function = ratio_function(ground, pol)
    r0 = function(psi0)
    spread_rad = surface_tests.material_spread(case, record)
    leak = oref.material_leak(
        case.radar_m(),
        sea_tests.class_exit_regions("wall", "wall-sea", case.base),
        pol,
        eps_of(ground),
        oref.EPS_CONDUCTOR,
    )
    spread = oref.spread_tolerance(function, psi0, spread_rad)
    tolerance = spread + oref.LEAK_MARGIN * leak * abs(r0)
    relative = tolerance / abs(r0)
    klass = surface_tests.wall_class(case)
    worst, checked = 0.0, 0
    for row in range(len(pec_rows.time_s)):
        members = sea_tests.class_members(pec_rows, row, [klass])[klass.name]
        lit = [c for c in members if pec_rows.amplitude[row, c] != 0]
        ratio = terrain_rows.amplitude[row, lit] / pec_rows.amplitude[row, lit]
        if lit:
            worst = max(worst, float(np.max(np.abs(ratio - r0))) / tolerance)
        checked += len(lit)
        field_pec = sea_tests.class_field(pec_rows, row, lit, klass.half_length_m)
        field_terrain = sea_tests.class_field(terrain_rows, row, lit, klass.half_length_m)
        kappa = float(np.sum(np.abs(pec_rows.amplitude[row, lit])) / abs(field_pec))
        power = abs(field_terrain) ** 2 / abs(field_pec) ** 2
        bound = oref.power_tolerance(relative, kappa)
        error = abs(power / abs(r0) ** 2 - 1.0)
        if row == 0:
            print(
                f"{label} ratio: delta psi {spread_rad:.2e} rad, leak {leak:.2e}, r0 {r0:.6f}, "
                f"tolerance {relative:.2e} (relative); power ratio {power:.6f} against "
                f"{abs(r0) ** 2:.6f} ({10 * math.log10(abs(r0) ** 2):.2f} dB), error "
                f"{error:.2e}, bound {bound:.2e}, kappa {kappa:.4f}"
            )
        assert error <= bound, (row, error, bound)
    print(f"{label} ratio: {checked} lit class carriers, worst ratio error {worst:.3f} x tolerance")
    assert checked > 0 and worst <= 1.0


# ===========================================================================
# Placement: terrain at 37.5 m, the wall on curf.terrain.placement
# ===========================================================================


@pytest.mark.parametrize("pol", ["hh", "vv"])
def test_placement_raised_terrain(run_case, pol):
    """A wall placed on raised terrain matches the dihedral closed form.

    No refusal; the dihedral soil 45 deg closed form within 1e-2 |S| at the fold (0, 0, 37.5);
    the diagnostics with z_m [37.5, 37.5].
    """
    case = placement_case(pol)
    run = run_case(f"placement-soil-45-{pol}", case)
    label = f"placement soil 45 {pol}"
    klass = surface_tests.wall_class(case, (0.0, 0.0, HEIGHT_M))
    expected = class_reference(klass, case, "soil")
    printed = tref.FIELD_TABLE[("wall", "soil", 45)][0 if pol == "hh" else 1][0]
    assert close(expected, complex(printed), 5.1e-6), expected
    assert_class_field(sea_tests.read_rows(run), klass, expected, label, False)
    assert_terrain_diagnostics(run, HEIGHT_M, label)
