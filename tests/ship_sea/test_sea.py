# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The resolved-wave sea instance of curf.complex_scene.scene_sbr: the pipeline checks.

The cases, their configs and the readers are sea_cases.py's (every case is the PD pipeline of
pd-polarized.yaml with closed hulls behind scene_sbr and a component or FFT sea in the `surface`
slot); expected values come from sea_reference.py.

Checks (names are the ctest groups ship_sea.sea.<group>):
- setup: host only, in test_sea_setup.py.
- calm: a wall (plate), a stepped hull (deck-superstructure dihedral) and a vertical-fold
  corner (a trihedral with the sea) on the calm sea, H and V, at 30 and 10 deg: each retro class's
  coherent field against image theory, every path range, VV/HH per carrier.
- seawater: the permittivity the run reports (diagnostics) against Meissner-Wentz to 1e-12,
  a 5 C / 30 psu sea against the default per carrier, k_max, and diagnostics changing nothing.
- roughness: sub-grid components only (the mesh stays flat): rough/calm per carrier equals
  Miller-Brown (default) or Ament of the configured sigma_h; sigma_h reported to 1e-12.
- montecarlo: Ament on resolved Gaussian seas, wall-sea dihedral, 32 seeds x 32 times, at
  x = 0.5 (X, HH) and x = 1 (C, VV; Miller-Brown lies outside the tolerance).
- motion: linear vertex motion against sampling at every pulse, within the derived bound.
- anchoring: anchor_max_s anchoring (with the neighbor search) against every pulse.
- ownership: submerged faces give no carriers; a sea-only region gives none; sea faces
  add no PO columns.
- refusals: an open hull with a sea; specular points beyond max_extent_m; two seas.
- determinism: repeats byte-identical; block sizes bitwise when anchors agree.
- extent: every patch holds the calm specular reach; on a rough sea at 10 deg the field
  with the automatic patch against a patch widened past 100 m (residual energy <= 1e-2).
- fft: the FFT sea in the slot: sigma_h of its expected spectrum, a smoke run.
scene_sbr without a sea is checked by ship_sea.scene_sbr.*.

Runs and generated configs land under examples/maritime/ship-sea-sar/data/output/ (physics/ and
sea/). The Monte Carlo deletes each run's carrier files after reading them (disk).
"""

import json
import math
import re
import shutil
import sys
from pathlib import Path

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
from conftest import Run, _runner_and_plugins

# This directory's modules (the reference, the cases and the other tests' helpers), under any
# import mode.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import sea_reference as ref  # noqa: E402
import test_scene_sbr as sbr_tests  # noqa: E402
from sea_cases import (  # noqa: E402
    ANCHOR_MAX_S,
    ANCHOR_TIMES,
    BODIES,
    CALM_FIELD_RTOL,
    CARRIER_HZ,
    DROPOUT_MAX,
    FFT_SIGMA_H_RTOL,
    K_MAX,
    LEAK_MARGIN,
    MC_CASES,
    MC_SEEDS,
    MC_TIMES_S,
    OUTSIDE_SHARE_MAX,
    PERMITTIVITY_RTOL,
    REFUSAL_EXIT,
    REFUSALS,
    ROOT,
    RUNS,
    SIGMA_H_RTOL,
    SUMMARY_DIRECTORY,
    TILE_POSITION_TOL_M,
    Case,
    assert_patch_contains,
    assert_slot_ratios,
    build_config,
    calm_classes,
    class_field,
    class_members,
    class_reference,
    components_model,
    finite_range_leak,
    grazing_rad,
    grazing_spread_rad,
    look_direction,
    montecarlo_design,
    motion_bound,
    one_sea_record,
    patch_rectangles,
    ratio_tolerance,
    read_rows,
    row_field,
    sigma_h_of,
    specular_rectangle,
    subgrid_rows,
    write_config,
)

# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runs(run_pipeline):
    """name -> Run; each RUNS case once per module, a failure remembered and repeated."""
    cache: dict[str, object] = {}

    def get(name: str):
        if name not in cache:
            try:
                config = write_config(build_config(RUNS[name]), f"sea-{name}")
                cache[name] = run_pipeline(config, f"sea-{name}")
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


@pytest.fixture(scope="module")
def refused():
    """Run a REFUSALS case; return (exit code, stderr, Run)."""
    runner, plugins = _runner_and_plugins()

    def execute(name: str):
        case, _ = REFUSALS[name]
        config = ROOT / write_config(build_config(case), f"sea-refused-{name}")
        out = curf_pipeline.fresh_directory(config, "physics", f"sea-refused-{name}")
        code = curf_pipeline.run(runner, plugins, config, out)
        return code, (out / "stderr.log").read_text(), Run(out)

    return execute


# ===========================================================================
# calm: image theory with sea-water Fresnel
# ===========================================================================

CALM_KEYS = [(s, g, p) for s in ("wall", "step", "corner") for g in (30, 10) for p in ("hh", "vv")]


@pytest.mark.parametrize(
    "shape,grazing,pol", CALM_KEYS, ids=[f"{s}-{g}-{p}" for s, g, p in CALM_KEYS]
)
def test_calm_field_and_ranges(runs, shape, grazing, pol):
    """Each retro class's coherent field matches image theory, carriers sit at L/2.

    Each class's coherent field equals factor sqrt(4 pi) A / lambda within 1e-2; class carriers
    sit at L/2 (1e-4 m); for the wall and the stepped hull no lit path lies outside the classes
    beyond 1e-3 of sum |S| (the corner's non-retro paths are reported).
    """
    name = f"{shape}-{grazing}-{pol}"
    case = RUNS[name]
    rows = read_rows(runs(name))
    classes = calm_classes(shape, case)
    for row in range(len(rows.time_s)):
        members = class_members(rows, row, classes)
        lit = np.flatnonzero(rows.paths(row))
        total = float(np.sum(np.abs(rows.amplitude[row, lit])))
        outside = float(np.sum(np.abs(rows.amplitude[row, members[None]])))
        for klass in classes:
            field_ = class_field(rows, row, members[klass.name], klass.half_length_m)
            expected = class_reference(klass, case)
            error = abs(field_ - expected) / abs(expected)
            if row == 0:
                print(
                    f"{name} {klass.name}: {len(members[klass.name])} carriers, "
                    f"field {field_:.5f}, image theory {expected:.5f}, error {error:.2e}"
                )
            assert error <= CALM_FIELD_RTOL, (row, klass.name)
        if row == 0:
            print(
                f"{name}: lit paths {lit.size}, outside the classes {len(members[None])} "
                f"({outside / max(total, 1e-300):.2e} of sum |S|)"
            )
        if shape != "corner":
            assert outside <= OUTSIDE_SHARE_MAX * total, row


@pytest.mark.parametrize(
    "shape,grazing", [(s, g) for s in ("wall", "step", "corner") for g in (30, 10)]
)
def test_calm_polarization_ratio_per_carrier(runs, shape, grazing):
    """VV/HH of every class carrier matches its Fresnel sequence ratio.

    Expected: Gamma_V/Gamma_H (one sea bounce, wall and step), -1 (the PEC deck dihedral),
    -Gamma_V/Gamma_H (corner).

    Tolerance: grazing spread + 2e-6, plus 1.5 x the finite-range PO leak of
    the class, the largest |r_radar / r_specular - 1| over its exit region (finite_range_leak).
    """
    case = RUNS[f"{shape}-{grazing}-hh"]
    classes = calm_classes(shape, case)
    hh = read_rows(runs(f"{shape}-{grazing}-hh"))
    vv = read_rows(runs(f"{shape}-{grazing}-vv"))
    psi0, spread = grazing_rad(case), grazing_spread_rad(shape, case)
    eps = ref.sea_water_permittivity(CARRIER_HZ)
    expected, tolerance = {}, {}
    for klass in classes:

        def ratio(psi, klass=klass):
            gh, gv = ref.fresnel(eps, psi)
            f = ref.sequence_factor(look_direction(case), klass.faces, gh, gv)
            return f["vv"] / f["hh"]

        expected[klass.name] = ratio(psi0)
        leak = finite_range_leak(shape, klass.name, case)["leak"]
        tolerance[klass.name] = ratio_tolerance(ratio, psi0, spread) + LEAK_MARGIN * leak * abs(
            expected[klass.name]
        )
    assert_slot_ratios(hh, vv, classes, expected, tolerance, f"{shape}-{grazing} VV/HH")


@pytest.mark.parametrize("grazing", [30, 10])
def test_calm_wall_tiles_and_columns(runs, grazing):
    """The sea adds no PO tiles, leaves above-water tiles unchanged and darkens submerged tiles.

    With the sea: the same columns as without it (sea faces add no PO tiles); above-water tiles
    equal the no-sea run's; submerged tiles (centroid below 0) carry exactly 0 while lit without
    it.
    """
    sea, dry = read_rows(runs(f"wall-{grazing}-hh")), read_rows(runs(f"wall-{grazing}-nosea"))
    assert sea.columns == dry.columns
    submerged_lit = 0
    for row in range(len(sea.time_s)):
        tiles = sea.order[row] == 1
        np.testing.assert_array_equal(tiles, dry.order[row] == 1)
        assert (
            np.max(np.abs(sea.position_m[row, tiles] - dry.position_m[row, tiles]))
            <= TILE_POSITION_TOL_M
        )
        below = tiles & (dry.position_m[row, :, 2] < 0)
        submerged_lit += np.count_nonzero(dry.amplitude[row, below] != 0)
        assert np.all(sea.amplitude[row, below] == 0), "a submerged tile is lit"
        above = tiles & ~below
        reference = dry.amplitude[row, above]
        bound = sbr_tests.AMPLITUDE_RTOL * np.abs(reference) + sbr_tests.AMPLITUDE_FLOOR * np.max(
            np.abs(reference)
        )
        assert np.all(np.abs(sea.amplitude[row, above] - reference) <= bound)
        assert np.all(sea.instance[row, tiles] == BODIES["wall"]().mesh_id)
    print(
        f"wall {grazing}: {submerged_lit} submerged tile carriers lit without the sea, "
        "all 0 with it"
    )
    assert submerged_lit > 0


# ===========================================================================
# seawater: permittivity, temperature and salinity, diagnostics
# ===========================================================================


def test_seawater_permittivity_reported(runs):
    """The run's eps (diagnostics) matches Meissner-Wentz at 10 GHz; k_max is reported.

    Checked for the default sea and for 5 C / 30 psu.
    """
    for name, (t, s) in (
        ("wall-30-hh-diagnostics", (15.0, 35.0)),
        ("wall-30-hh-t5s30", (5.0, 30.0)),
    ):
        record = one_sea_record(runs(name))
        got = complex(*record["surface_permittivity"])
        want = ref.sea_water_permittivity(CARRIER_HZ, t, s)
        print(f"{name}: eps {got!r} against {want!r}")
        assert abs(got - want) <= PERMITTIVITY_RTOL * abs(want)
        assert float(record["surface_k_max_rad_m"]) == pytest.approx(K_MAX, rel=1e-15)


def test_seawater_temperature_salinity_per_carrier(runs):
    """A 5 C / 30 psu sea scales every carrier by Gamma_H(eps2)/Gamma_H(eps1) over the default."""
    case = RUNS["wall-30-hh"]
    classes = calm_classes("wall", case)
    base = read_rows(runs("wall-30-hh"))
    other = read_rows(runs("wall-30-hh-t5s30"))
    eps1 = ref.sea_water_permittivity(CARRIER_HZ)
    eps2 = ref.sea_water_permittivity(CARRIER_HZ, 5.0, 30.0)

    def ratio(psi):
        return ref.fresnel(eps2, psi)[0] / ref.fresnel(eps1, psi)[0]

    psi0 = grazing_rad(case)
    tolerance = ratio_tolerance(ratio, psi0, grazing_spread_rad("wall", case))
    assert_slot_ratios(
        base,
        other,
        classes,
        {"wall-sea": ratio(psi0)},
        {"wall-sea": tolerance},
        "5 C / 30 psu over default",
    )


def test_seawater_diagnostics_change_nothing(runs):
    """diagnostics: true leaves the carriers byte-identical; off writes no diagnostics."""
    quiet, verbose = runs("wall-30-hh"), runs("wall-30-hh-diagnostics")
    assert sbr_tests.diagnostics_traces(quiet) == []
    a, b = sorted(quiet.files("block-*-carrier-*le")), sorted(verbose.files("block-*-carrier-*le"))
    assert a and [p.name for p in a] == [p.name for p in b]
    for x, y in zip(a, b, strict=True):
        assert x.read_bytes() == y.read_bytes(), x.name


# ===========================================================================
# roughness: the coherent factor in closed form
# ===========================================================================

ROUGH_KEYS = {
    # run: (calm reference, x at 30 deg, model)
    "rough-x05-default": ("wall-30-hh", 0.5, "miller_brown"),
    "rough-x05-ament": ("wall-30-hh", 0.5, "ament"),
    "rough-x10-mb": ("wall-30-hh", 1.0, "miller_brown"),
    "rough-x10-ament": ("wall-30-hh", 1.0, "ament"),
    "rough10-x05-mb": ("wall-10-hh", 0.5, "miller_brown"),
}


@pytest.mark.parametrize("name", list(ROUGH_KEYS))
def test_roughness_factor_per_carrier(runs, name):
    """Sub-grid waves only: every carrier of the calm mesh scales by rho(x).

    x = k_r sigma_h sin(psi) at its own grazing (tolerance: grazing spread + 2e-6).
    """
    reference, x30, model = ROUGH_KEYS[name]
    case = RUNS[name]
    sigma = sigma_h_of(subgrid_rows(x30))
    k_r = ref.wavenumber(CARRIER_HZ)

    def rho(psi):
        return float(ref.roughness(model, k_r * sigma * math.sin(psi)))

    psi0 = grazing_rad(case)
    tolerance = ratio_tolerance(rho, psi0, grazing_spread_rad("wall", case))
    classes = calm_classes("wall", case)
    calm_rows = read_rows(runs(reference))
    rough_rows = read_rows(runs(name))
    other = {"miller_brown": "ament", "ament": "miller_brown"}[model]
    separation = abs(float(ref.roughness(other, k_r * sigma * math.sin(psi0))) - rho(psi0))
    print(
        f"{name}: rho {rho(psi0):.6f} ({model}), tolerance {tolerance:.2e}, "
        f"the other model off by {separation:.2e}"
    )
    assert separation > 10 * tolerance
    assert_slot_ratios(
        calm_rows, rough_rows, classes, {"wall-sea": rho(psi0)}, {"wall-sea": tolerance}, name
    )


def test_roughness_sigma_h_reported(runs):
    """sigma_h (diagnostics) is the components' moment above k_max to 1e-12."""
    record = one_sea_record(runs("rough-x05-default"))
    want = sigma_h_of(subgrid_rows(0.5))
    got = float(record["surface_sigma_h_m"])
    print(f"sigma_h {got!r} against {want!r}")
    assert abs(got - want) <= SIGMA_H_RTOL * want
    calm_record = one_sea_record(runs("wall-30-hh-diagnostics"))
    assert float(calm_record["surface_sigma_h_m"]) == 0.0


# ===========================================================================
# Monte Carlo: Ament on resolved Gaussian seas
# ===========================================================================


def montecarlo_case(name: str, rows: list | None) -> Case:
    """Build the Monte Carlo wall case for one design with the given sea component rows."""
    carrier_hz, _, pol = MC_CASES[name]
    return Case(
        ("mc_wall",),
        30,
        components_model(rows or []),
        pol,
        times=MC_TIMES_S,
        tx_per_block=8,
        carrier_hz=carrier_hz,
        max_paths=4096,
        max_tile_m=1.0,
        discovery={
            "grid": {"launch_nodes": 1 << 20, "refinement_levels": 2},
            "facet_seeds": {"rays": 1},
            "from_receiver": True,
        },
        surface_patch={"sample_every_pulse": True},
    )


def montecarlo_fields(run_pipeline, case: Case, label: str) -> np.ndarray:
    """E per row (path carriers), then the run's output files are deleted (disk); logs stay."""
    config = write_config(build_config(case), label)
    run = run_pipeline(config, label)
    rows = read_rows(run)
    fields = np.array([row_field(rows, r) for r in range(len(rows.time_s))])
    for path in run.directory.iterdir():
        if path.is_dir():
            shutil.rmtree(path)
        elif path.suffix == ".yaml":
            path.unlink()
    (ROOT / config).unlink()
    return fields


@pytest.mark.parametrize("name", list(MC_CASES))
def test_montecarlo_coherent_factor_is_ament(run_pipeline, name):
    """The Monte Carlo coherent factor over resolved Gaussian seas equals Ament's exp(-2 x^2).

    rho = Re(mean E conj(E_flat)) / |E_flat|^2 over 32 seeds x 32 times, within 4 SE + 0.01 (SE
    from the exact ensemble covariance of the components).
    """
    design = montecarlo_design(name)
    flat = montecarlo_fields(run_pipeline, montecarlo_case(name, []), f"sea-mc-{name}-flat")
    assert np.allclose(flat, flat[0], rtol=1e-5), "the flat rows differ"
    e_flat = complex(np.mean(flat))
    samples = []
    for seed in range(1, MC_SEEDS + 1):
        rows = design["sea"].realization(20261106 + 1000 + seed)
        samples.append(
            montecarlo_fields(
                run_pipeline, montecarlo_case(name, rows), f"sea-mc-{name}-seed{seed}"
            )
        )
    samples = np.array(samples)
    mean = complex(np.mean(samples))
    rho = (mean * e_flat.conjugate()).real / abs(e_flat) ** 2
    per_seed = (np.mean(samples, axis=1) * e_flat.conjugate()).real / abs(e_flat) ** 2
    summary = {
        "case": name,
        "rho": rho,
        "rho_ament": design["rho_ament"],
        "rho_miller_brown": design["rho_mb"],
        "se": design["se"],
        "tolerance": design["tolerance"],
        "empirical_se_over_seeds": float(np.std(per_seed, ddof=1) / math.sqrt(MC_SEEDS)),
        "e_flat": [e_flat.real, e_flat.imag],
        "samples": [[[z.real, z.imag] for z in seed] for seed in samples],
    }
    path = ROOT / SUMMARY_DIRECTORY / f"montecarlo-{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary) + "\n")
    print(
        f"{name}: rho {rho:.4f}, Ament {design['rho_ament']:.4f}, MB {design['rho_mb']:.4f}, "
        f"tolerance {design['tolerance']:.4f}, "
        f"empirical SE {summary['empirical_se_over_seeds']:.4f}"
    )
    assert abs(rho - design["rho_ament"]) <= design["tolerance"]


# ===========================================================================
# motion: linear vertex motion against sampling at every pulse
# ===========================================================================


def test_motion_linear_within_bound(runs):
    """Per row: |E_linear - E_every_pulse| <= bound * sum |S| of the every-pulse row."""
    case = RUNS["motion-linear"]
    linear, exact = read_rows(runs("motion-linear")), read_rows(runs("motion-every-pulse"))
    bound = motion_bound(case)
    worst = 0.0
    for row in range(len(exact.time_s)):
        scale = float(np.sum(np.abs(exact.amplitude[row, exact.paths(row)])))
        assert scale > 0, row
        error = abs(row_field(linear, row) - row_field(exact, row)) / scale
        worst = max(worst, error)
        print(f"t {exact.time_s[row]:.4f} s: |dE| / sum|S| = {error:.2e}")
    print(f"worst {worst:.2e} against the bound {bound:.2e}")
    assert worst <= bound


# ===========================================================================
# anchoring: anchor_max_s with the neighbor search against every pulse
# ===========================================================================


def test_anchoring_dropout(runs):
    """Anchored dropout is at most 1e-2 of the field energy; anchors lie <= anchor_max_s apart.

    Dropout: sum |E_anchored - E_every|^2 / sum |E_every|^2.
    """
    anchored, every = (
        read_rows(runs("anchoring-anchor-max")),
        read_rows(runs("anchoring-every-pulse")),
    )
    difference = sum(
        abs(row_field(anchored, r) - row_field(every, r)) ** 2 for r in range(len(every.time_s))
    )
    energy = sum(abs(row_field(every, r)) ** 2 for r in range(len(every.time_s)))
    dropout = difference / energy
    anchors = sbr_tests.anchors_of(runs("anchoring-anchor-max"))
    times = np.asarray(ANCHOR_TIMES)
    gaps = [
        times[b] - times[a] for a, b in zip(anchors[:-1], anchors[1:], strict=True) if b - a > 1
    ]
    print(f"dropout {dropout:.3e}; anchors {anchors}")
    assert anchors[0] == 0 and len(anchors) < len(ANCHOR_TIMES)
    assert all(g <= ANCHOR_MAX_S + 1e-12 for g in gaps), gaps
    assert dropout <= DROPOUT_MAX


# ===========================================================================
# ownership: submerged faces, sea-only paths, no sea PO tiles
# ===========================================================================


def test_ownership_sea_only_region_is_dark(runs):
    """A box under a steep wave carries exactly 0 in every carrier of every row.

    Its faces are under water; the sea alone forms dihedrals, which belong to sea clutter. The
    columns are the box's tiles plus the path slots, as without the sea; the sea patch exists.
    """
    sea, dry = runs("submerged-steep"), runs("submerged-nosea")
    rows, dry_rows = read_rows(sea), read_rows(dry)
    assert rows.columns == dry_rows.columns
    assert np.all(rows.amplitude == 0), f"{np.count_nonzero(rows.amplitude)} lit carriers"
    assert np.count_nonzero(dry_rows.amplitude) > 0, "the box is visible without the sea"
    record = one_sea_record(sea)
    assert patch_rectangles(record), "no sea patch was built"


# ===========================================================================
# refusals
# ===========================================================================


@pytest.mark.parametrize("name", list(REFUSALS))
def test_refusals(refused, name):
    """Exit 1 or 2, stderr names the reason, no signal written."""
    _, pattern = REFUSALS[name]
    code, stderr, run = refused(name)
    print(f"{name}: exit {code}: {stderr.strip()[-400:]}")
    assert code in REFUSAL_EXIT
    assert re.search(pattern, stderr, re.IGNORECASE), stderr[-2000:]
    assert not run.files("block-*-signal-*")


@pytest.mark.parametrize("name", ["extent-cap-control", "two-seas-control"])
def test_refusals_controls_run(runs, name):
    """The same configs with a cap above the patch, and with one sea for both, run."""
    rows = read_rows(runs(name))
    assert np.all(np.isfinite(rows.amplitude))


# ===========================================================================
# determinism
# ===========================================================================


def test_determinism_repeat_is_byte_identical(runs):
    """A repeated run writes byte-identical carrier and signal files."""
    first, second = runs("motion-linear"), runs("motion-linear-repeat")
    files = 0
    for pattern in ("block-*-carrier-*le", "block-*-signal-*"):
        a, b = sorted(first.files(pattern)), sorted(second.files(pattern))
        assert a and [p.name for p in a] == [p.name for p in b], pattern
        for x, y in zip(a, b, strict=True):
            assert x.read_bytes() == y.read_bytes(), x.name
            files += 1
    print(f"{files} files identical")


@pytest.mark.parametrize("tx", [2, 8])
def test_determinism_block_sizes(runs, tx):
    """2 and 8 rows per block match 4 rows per block.

    Amplitudes and velocities bitwise; positions bitwise when every block writes the same anchor,
    else within 1e-9 m; labels of every used column.
    """
    a, b = read_rows(runs("motion-linear")), read_rows(runs(f"motion-linear-tx{tx}"))
    reference, candidate = runs("motion-linear"), runs(f"motion-linear-tx{tx}")

    def anchors(run):
        return {
            tuple(cs.written_carrier_field(run, blk, "anchor")) for blk in cs.written_blocks(run)
        }

    same_anchor = anchors(reference) == anchors(candidate) and len(anchors(reference)) == 1
    assert a.raw.tobytes() == b.raw.tobytes()
    np.testing.assert_array_equal(a.velocity_mps, b.velocity_mps)
    if same_anchor:
        np.testing.assert_array_equal(a.position_m, b.position_m)
    else:
        assert np.max(np.abs(a.position_m - b.position_m)) <= 1e-9
    used = a.amplitude != 0
    np.testing.assert_array_equal(a.order[used], b.order[used])
    np.testing.assert_array_equal(a.instance[used], b.instance[used])


# ===========================================================================
# extent
# ===========================================================================


def test_extent_patch_contains_calm_specular_reach(runs):
    """Every anchor's patch contains the calm specular rectangle of its hulls.

    Cases: 30 deg calm wall; 10 deg rough wall; the wall with the high cube, whose reach exceeds
    100 m.
    """
    for name, keys in (
        ("wall-30-hh-diagnostics", ["wall"]),
        ("extent-wall", ["anchor_wall"]),
        ("extent-reference", ["anchor_wall", "high_cube"]),
    ):
        assert_patch_contains(
            one_sea_record(runs(name)), specular_rectangle(keys, RUNS[name]), name
        )


def test_extent_residual_against_a_larger_patch(runs):
    """The wall's field with its own patch matches a patch widened past 100 m within 1e-2.

    Rough sea (Hs 0.85 m resolved), 10 deg: the same scene whose patch a high cube widens past
    100 m toward the radar; sum |E_own - E_wide|^2 / sum |E_wide|^2 <= 1e-2 (the cube's own retro
    field is <= 0.5 %).
    """
    own, wide = read_rows(runs("extent-wall")), read_rows(runs("extent-reference"))
    rows = range(len(wide.time_s))
    residual = sum(abs(row_field(own, r) - row_field(wide, r)) ** 2 for r in rows)
    energy = sum(abs(row_field(wide, r)) ** 2 for r in rows)
    print(
        f"residual outside the wall's own patch: {residual / energy:.3e} "
        "of the wide-patch field energy"
    )
    assert residual <= DROPOUT_MAX * energy


# ===========================================================================
# the FFT sea in the slot
# ===========================================================================


def test_fft_sigma_h_and_smoke(runs):
    """The FFT sea reports sigma_h to 1e-9, writes finite carriers and lights wall-sea paths.

    sigma_h is its expected spectrum above k_max; the patch contains the rule rectangle with the
    choppy margin.
    """
    run = runs("fft-smoke")
    record = one_sea_record(run)
    want = ref.subgrid_sigma_m(0.85, 5.0, 3.3, K_MAX)
    got = float(record["surface_sigma_h_m"])
    print(f"fft sigma_h {got!r} against {want!r}")
    assert abs(got - want) <= FFT_SIGMA_H_RTOL * want
    rows = read_rows(run)
    assert np.all(np.isfinite(rows.amplitude))
    assert any(np.count_nonzero(rows.paths(r)) > 0 for r in range(len(rows.time_s)))
    assert_patch_contains(record, specular_rectangle(["wall"], RUNS["fft-smoke"]), "fft-smoke")
