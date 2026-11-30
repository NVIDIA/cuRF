# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-only guards of the resolved-wave sea checks: the ctest group ship_sea.sea.setup.

Reference values against the study script, the polarization sign rules, the solids, the
apertures against ray counting, every config, the derived tolerances and the Monte Carlo
design. Runs nothing. The cases are sea_cases.py's; the pipeline checks are test_sea.py.
"""

import math
import sys
from pathlib import Path

import complex_scene_variants as cs
import numpy as np
import pytest
import yaml

# This directory's modules (the reference and the cases), under any import mode.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import sea_reference as ref  # noqa: E402
from sea_cases import (  # noqa: E402
    ANCHOR_MAX_S,
    ANCHOR_SEA,
    ANCHOR_TIMES,
    ANCHOR_WALL,
    BODIES,
    CARRIER_HZ,
    HIGH_CUBE,
    K_MAX,
    LEAK_MARGIN,
    MC_CASES,
    MC_SLOPE_BIAS_MAX,
    MOTION_ANCHOR_S,
    MOTION_TIMES,
    MOTION_UPDATE_S,
    RANGE_M,
    REFUSALS,
    REGULAR,
    RUNS,
    SCENE_SBR,
    SEA_MODEL_B,
    SPACING_M,
    STEEP,
    STUDY,
    SUBMERGED_BOX,
    TRACED_CLASS,
    WALL,
    build_config,
    calm,
    calm_classes,
    class_exit_regions,
    class_offset_m,
    finite_range_leak,
    grazing_rad,
    grazing_spread_rad,
    look_direction,
    montecarlo_design,
    motion_bound,
    ratio_tolerance,
    rectangles_of,
    sigma_h_of,
    specular_rectangle,
    subgrid_rows,
    trace_apertures,
)

# ===========================================================================
# setup: host-only guards (run nothing)
# ===========================================================================


def test_setup_reference_values():
    """Meissner-Wentz against printed values and the study script; Fresnel; signs; sea -> PEC."""
    sys.path.insert(0, str(STUDY))
    try:
        import permittivity as study  # the study's FP64 reference (validated against MW04 Table 2)
    finally:
        sys.path.remove(str(STUDY))
    for f in (9.6e9, 9.65e9, 5.4e9, 5.405e9, CARRIER_HZ):
        for t, s in ((15.0, 35.0), (5.0, 30.0), (25.0, 38.0), (15.0, 0.0)):
            mine, theirs = (
                ref.sea_water_permittivity(f, t, s),
                complex(study.sea_water_permittivity(f, t, s)),
            )
            assert abs(mine - theirs) <= 1e-14 * abs(theirs), (f, t, s, mine, theirs)
    printed = {9.6e9: 54.015 - 38.848j, 5.4e9: 65.814 - 35.819j}  # printed to three decimals
    for f, value in printed.items():
        eps = ref.sea_water_permittivity(f)
        # -38.84749 is printed as -38.848: compare within one printed unit
        assert abs(eps.real - value.real) <= 1e-3 and abs(eps.imag - value.imag) <= 1e-3
    eps_x = ref.sea_water_permittivity(9.6e9)
    gamma_h, gamma_v = ref.fresnel(eps_x, math.radians(30.0))
    assert abs(abs(gamma_h) - 0.88942) <= 5e-6 and abs(abs(gamma_v) - 0.62441) <= 5e-6
    # sign rules (docs/explanation/simulation/physics/complex-scene-scattering.md)
    # Radar at 30 deg toward +y
    look = ref.unit([0.0, math.cos(math.radians(30)), -math.sin(math.radians(30))])
    assert ref.sequence_factor(look, [("pec", -look)]) == pytest.approx({"hh": 1, "vv": 1})
    fold_x = ref.sequence_factor(look, [("pec", (0, -1, 0)), ("pec", (0, 0, 1))])
    assert fold_x == pytest.approx({"hh": -1, "vv": 1})  # E along the fold (H) negative
    a, b = ref.unit([1, -1, 0]), ref.unit([-1, -1, 0])
    assert ref.sequence_factor(look, [("pec", a), ("pec", b), ("pec", (0, 0, 1))]) == pytest.approx(
        {"hh": -1, "vv": -1}
    )
    # the sea with (Gamma_H, Gamma_V) -> (-1, +1) is the PEC face
    for faces in ([("pec", (0, -1, 0)), ("sea", None)], [("sea", None), ("pec", a), ("pec", b)]):
        pec = ref.sequence_factor(look, [(k, n if k == "pec" else (0, 0, 1)) for k, n in faces])
        assert ref.sequence_factor(look, faces, -1.0, 1.0) == pytest.approx(pec)
    # the wall-sea factor is the same in both orders, and equals (Gamma_H, Gamma_V)
    first = ref.sequence_factor(look, [("pec", (0, -1, 0)), ("sea", None)], gamma_h, gamma_v)
    second = ref.sequence_factor(look, [("sea", None), ("pec", (0, -1, 0))], gamma_h, gamma_v)
    assert first == pytest.approx(second, abs=1e-15)
    assert first == pytest.approx({"hh": gamma_h, "vv": gamma_v}, abs=1e-15)
    for x in (0.0, 0.25, 0.5, 1.0, 3.0):
        assert 0 < ref.ament(x) <= ref.miller_brown(x) <= 1
    print(f"eps(10 GHz, 15 C, 35 psu) = {ref.sea_water_permittivity(CARRIER_HZ):.6f}")


def test_setup_solids():
    """Every hull is closed (0 open edges), outward, with the waterline a mesh edge."""
    for key in ("wall", "step", "corner", "mc_wall", "anchor_wall", "submerged"):
        triangles = BODIES[key]().triangles
        assert ref.open_edge_count(triangles) == 0, key
        assert ref.enclosed_volume(triangles) > 0, key
        z = triangles[..., 2]
        straddle = (z.min(axis=1) < 0) & (z.max(axis=1) > 0)
        assert not np.any(straddle), f"{key}: a triangle crosses the waterline"
    assert ref.open_edge_count(BODIES["open_plate"]().triangles) > 0
    volume = WALL["width_m"] * WALL["thickness_m"] * (WALL["draft_m"] + WALL["height_m"])
    assert ref.enclosed_volume(BODIES["wall"]().triangles) == pytest.approx(volume, rel=1e-12)
    front = BODIES["wall"]().triangles
    lit = (np.abs(front[..., 1]).max(axis=1) == 0) & (front[..., 2].min(axis=1) >= 0)
    assert np.count_nonzero(lit) == 2, "the wall's front face above water is one rectangle"


@pytest.mark.parametrize("shape", ["wall", "step", "corner"])
@pytest.mark.parametrize("grazing", [30, 10])
def test_setup_apertures_by_ray_counting(shape, grazing):
    """The closed-form apertures against counted retro rays (1 mm grid): within 1 % or 3e-3 m^2.

    The tracer reflects parallel rays off the faces that can take part (rectangles) and the
    sea plane, and keeps the rays that leave along -look; a grid count errs by at most half a
    cell along the region's outline (outline <= 6 m: < 3e-3 m^2).
    """
    case = calm([shape], grazing, "hh")
    classes = {k.name: k.aperture_m2 for k in calm_classes(shape, case)}
    extent = (-0.5, 0.5, -1.2, 1.2)
    counted = trace_apertures(rectangles_of(shape), look_direction(case), 1e-3, extent)
    named = {}
    for faces, area in counted.items():
        name = TRACED_CLASS.get((shape, faces))
        assert name is not None or area < 1e-3 * max(classes.values()), (faces, area)
        if name:
            named[name] = named.get(name, 0.0) + area
    print(f"{shape} {grazing} deg: closed form {classes}, counted {named}, other {counted}")
    for name, area in classes.items():
        assert named.get(name, 0.0) == pytest.approx(area, rel=1e-2, abs=3e-3), name


def all_cases() -> dict:
    """Every run case and every refused case, keyed by name."""
    return {**RUNS, **{f"refused-{k}": v[0] for k, v in REFUSALS.items()}}


def test_setup_configs():
    """Every config binds every model, round-trips through YAML, and binds the sea as briefed."""
    for name, case in all_cases().items():
        config = build_config(case)
        assert not cs.numeric_strings(config), (name, cs.numeric_strings(config))
        text = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False)
        assert yaml.load(text, Loader=cs._ConfigLoader) == config, name
        mechanism = config["models"][cs.MECHANISM_MODEL]
        assert mechanism["type"] == SCENE_SBR
        assert ("surface" in mechanism["models"]) == (case.sea is not None), name
        assert set(mechanism["params"].get("surface_patch", {})) <= {
            "spacing_m",
            "max_extent_m",
            "update_s",
            "sea_temperature_c",
            "salinity_psu",
            "roughness",
            "sample_every_pulse",
        }, name
        assert cs.bound_models(config) == set(config["models"]), name
        if case.second_sea is not None:
            assert SEA_MODEL_B in config["models"], name
        assert config["models"]["timing"]["params"]["pulse_times_s"] == list(case.times)


def test_setup_ratio_tolerances():
    """The per-carrier tolerances stay sharp (<= 1e-3 relative) and separate MW04 from MW04+MW12."""
    sys.path.insert(0, str(STUDY))
    try:
        import permittivity as study
    finally:
        sys.path.remove(str(STUDY))
    for shape in ("wall", "step", "corner"):
        for grazing in (30, 10):
            case = calm([shape], grazing, "hh")
            spread = grazing_spread_rad(shape, case)
            psi0 = grazing_rad(case)
            eps = ref.sea_water_permittivity(CARRIER_HZ)
            old = complex(study.sea_water_permittivity(CARRIER_HZ, update_2012=False))

            def ratio(psi, e=eps):
                gh, gv = ref.fresnel(e, psi)
                return gv / gh

            tolerance = ratio_tolerance(ratio, psi0, spread)
            separation = abs(ratio(psi0, old) - ratio(psi0))
            print(
                f"{shape} {grazing}: spread {spread:.2e} rad, VV/HH tolerance {tolerance:.2e}, "
                f"MW04-only off by {separation:.2e}"
            )
            assert tolerance <= 1e-3 * abs(ratio(psi0))
            assert separation >= 10 * tolerance


@pytest.mark.parametrize(
    "shape,grazing", [(s, g) for s in ("wall", "step", "corner") for g in (30, 10)]
)
def test_setup_finite_range_leak(shape, grazing):
    """The PO model's specular value stays within the grazing-spread term.

    The spread term is image theory with the local Fresnel angle. At the radar a PEC exit leaks
    exactly 2 d sin(theta) / R (to 1 % for d >= 5 cm, where the first order dominates); the
    tolerance bounds the model's whole deviation |r_radar - r_0| at every sampled exit point.
    """
    case = calm([shape], grazing, "hh")
    eps = ref.sea_water_permittivity(CARRIER_HZ)
    psi0, spread = grazing_rad(case), grazing_spread_rad(shape, case)
    radar = case.radar_m()
    for klass in calm_classes(shape, case):

        def ratio(psi, klass=klass):
            gh, gv = ref.fresnel(eps, psi)
            f = ref.sequence_factor(look_direction(case), klass.faces, gh, gv)
            return f["vv"] / f["hh"]

        r0 = ratio(psi0)
        spread_term = ratio_tolerance(ratio, psi0, spread)
        leak = finite_range_leak(shape, klass.name, case)
        tolerance = spread_term + LEAK_MARGIN * leak["leak"] * abs(r0)
        worst, specular_worst, pec_fit, points_used = 0.0, 0.0, 0.0, 0
        for faces, points in class_exit_regions(shape, klass.name, case):
            for point in points:
                try:
                    at_radar, specular = ref.po_ratios(radar, faces, point, eps)
                except ValueError:
                    continue
                points_used += 1
                worst = max(worst, abs(at_radar - r0) / tolerance)
                specular_worst = max(specular_worst, abs(specular - r0) / spread_term)
                d = class_offset_m(shape, klass.name, point)
                if all(f[0] == "pec" for f in faces) and abs(point[0]) < 1e-12 and d >= 0.05:
                    normal = ref.unit(faces[-1][1])
                    s = ref.unit(radar - point)
                    predicted = 2 * d * np.linalg.norm(np.cross(s, normal)) / RANGE_M
                    pec_fit = max(
                        pec_fit, abs(abs(at_radar / specular - 1) - predicted) / predicted
                    )
        print(
            f"{shape} {grazing} {klass.name}: {points_used} exit points, leak {leak['leak']:.2e} "
            f"(d_max {leak['d_max']:.2f} m, c {leak['c']:.2f}), "
            f"tolerance {tolerance / abs(r0):.2e} "
            f"relative; the model uses {worst:.2f} of it "
            f"(specular part {specular_worst:.2f} of the "
            f"spread term); PEC closed-form fit {pec_fit:.1e}"
        )
        assert points_used >= 40
        assert specular_worst <= 1.0
        assert worst <= 1.0
        assert pec_fit <= 1e-2


def test_setup_subgrid_sea():
    """roughness: every component lies in [k_max, 1000 k_max) and gives the intended x."""
    for x in (0.5, 1.0):
        rows = subgrid_rows(x)
        assert all(K_MAX <= r["angular_frequency_rad_s"] ** 2 / ref.G < 1000 * K_MAX for r in rows)
        sigma = sigma_h_of(rows)
        got = ref.wavenumber(CARRIER_HZ) * sigma * math.sin(math.radians(30))
        assert got == pytest.approx(x, rel=1e-14)
        print(
            f"x {x}: sigma_h {sigma:.6e} m, MB {float(ref.miller_brown(x)):.6f}, "
            f"Ament {float(ref.ament(x)):.6f}"
        )


def test_setup_motion_bound():
    """motion: the bound is a few percent and far below a sea held for one update (a w h)."""
    case = RUNS["motion-linear"]
    bound = motion_bound(case)
    held = (
        2
        * ref.wavenumber(CARRIER_HZ)
        * REGULAR["amplitude_m"]
        * REGULAR["angular_frequency_rad_s"]
        * MOTION_UPDATE_S
        * 0.5
    )
    print(f"motion bound {bound:.4f} of sum |S|; a sea held over one update: phase {held:.2f} rad")
    assert bound < 0.06 and held > 10 * bound
    anchors_needed = (MOTION_TIMES[-1] - MOTION_TIMES[0]) / MOTION_ANCHOR_S
    assert 3 <= anchors_needed < len(MOTION_TIMES) / 2, "most pulses fall between anchors"


@pytest.mark.parametrize("name", list(MC_CASES))
def test_setup_montecarlo_design(name):
    """montecarlo: the design keeps the slope bias small and separates MB at x = 1.

    The SE comes from the exact ensemble covariance; the slope bias stays inside the 0.01.
    """
    design = montecarlo_design(name)
    assert design["sea"].k.max() < K_MAX, "every Monte Carlo wave is resolved by the mesh"
    assert design["slope_bias"] <= MC_SLOPE_BIAS_MAX
    print(
        f"{name}: sigma {design['sigma_m']:.4e} m, SE {design['se']:.4f}, "
        f"tolerance {design['tolerance']:.4f}, "
        f"rho_A {design['rho_ament']:.4f}, rho_MB {design['rho_mb']:.4f}, "
        f"slope rms {design['slope_rms_rad']:.2e}, "
        f"slope bias {design['slope_bias']:.2e}"
    )
    if design["x"] >= 1.0:
        assert design["rho_mb"] - design["rho_ament"] > design["tolerance"]


def test_setup_steep_wave_and_submerged_box():
    """ownership: steep-wave chords reach 45 deg and the box stays under the troughs.

    The steep wave gives facing mesh chords near 45 deg (sea-only dihedrals exist), and the box
    stays under the troughs with the extent rule's d_max positive.
    """
    a, k = STEEP["amplitude_m"], STEEP["angular_frequency_rad_s"] ** 2 / ref.G
    xs = np.arange(0.0, 2 * math.pi / k, SPACING_M)
    chords = np.degrees(np.arctan(np.diff(a * np.cos(k * xs)) / SPACING_M))
    print(f"steep wave: a k {a * k:.3f}, chord slopes {np.round(chords, 1).tolist()} deg")
    assert chords.max() > 40 and chords.min() < -40
    assert SUBMERGED_BOX["top_m"] < -a - 0.5
    sigma_eta = a / math.sqrt(2)
    assert SUBMERGED_BOX["top_m"] + 4 * sigma_eta > 0, "d_max stays positive"


def test_setup_extent_values():
    """refusals and extent: the caps and the high cube bracket the specular rectangle.

    refusals: the refused cap is below the calm specular rectangle's longer side (specular points
    would be cut); the control cap exceeds 10x its sides. extent: the high cube's specular reach
    (> 100 m) covers the wall's by far, and the cube adds at most 0.5 % of the wall's retro field.
    """
    case = REFUSALS["extent-cap"][0]
    rule = specular_rectangle(["wall"], case)
    sides = (rule[2] - rule[0], rule[3] - rule[1])
    print(
        f"calm specular rectangle at 10 deg: {np.round(rule, 3).tolist()}, "
        f"sides {np.round(sides, 3).tolist()}"
    )
    assert case.surface_patch["max_extent_m"] < max(sides)
    assert RUNS["extent-cap-control"].surface_patch["max_extent_m"] > 10 * max(sides)
    reference = RUNS["extent-reference"]
    wall = specular_rectangle(["anchor_wall"], reference)
    wide = specular_rectangle(["anchor_wall", "high_cube"], reference)
    assert wall[1] - wide[1] > 100.0
    psi = grazing_rad(reference)
    cube = 2 * np.diff(HIGH_CUBE["x_m"])[0] * np.diff(HIGH_CUBE["z_m"])[0] * math.cos(psi)
    walls = ref.wall_aperture(ANCHOR_WALL["width_m"], ANCHOR_WALL["height_m"], psi)
    assert cube <= 5e-3 * walls


def test_setup_anchoring_sea():
    """anchoring: the sea is resolved and anchor_max_s leaves pulses between anchors.

    The anchoring sea has k < k_max, and anchor_max_s = T_min/40.
    """
    assert ANCHOR_SEA.k.max() < K_MAX
    assert (
        ANCHOR_TIMES[1] - ANCHOR_TIMES[0] < ANCHOR_MAX_S < 3 * (ANCHOR_TIMES[1] - ANCHOR_TIMES[0])
    )
    print(
        f"anchoring sea: sigma {math.sqrt(ANCHOR_SEA.variance_m2):.3f} m, "
        f"anchor_max_s {ANCHOR_MAX_S:.4f} s"
    )
