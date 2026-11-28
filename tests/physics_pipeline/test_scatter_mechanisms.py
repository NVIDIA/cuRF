# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Several scattering mechanisms bound to one scatter stage.

The scatter stage's `mechanism` slot is repeated: a config binds a list of mechanisms,
`stages.<scatter>.models.mechanism: [a, b, ...]`, and the stage concatenates their sub-batches
in binding order, each in its own form. Every config here writes that slot as a list, a single
mechanism as a one-element list. Every case runs test_pd's PD pipeline (static radar at the
origin, Barker-13 with one sample per chip, TX loss 2, thermal noise off) with polarized
isotropic antennas of test_pd's gain, as in test_diagonal_carriers. The "sea-like" mechanism is
the test mechanism test.sea_clutter.fixed_carriers with a diagonal carrier.

Expected values:
- Sum of separate runs. Synthesis sums each receive sample's carrier contributions in FP64 with
  a compensated (Kahan) sum in carrier order and rounds once to float32 (synthesis_kernels.cu
  sum_kernel, write_sums; non-split below 1024 carriers per row). Outside a carrier's chip support
  its envelope is exactly 0 (device_math.cuh envelope), so its contribution is exactly +-0, and a
  compensated sum is unchanged by +-0 while its correction term is 0. Hence, where at most one
  mechanism contributes to a sample (disjoint echo windows) and every other mechanism's zeros
  come before that mechanism's terms or after a single term, the stage's raw IQ equals the sum
  of the single-mechanism runs exactly. Where two single-carrier mechanisms overlap, the stage
  gives f32(fl64(x + y)) and the runs f32(x), f32(y): |both - (A + B)| <= sqrt(2) 2^-24
  (|x + y| + |x| + |y|) <= 2^-22 (|A| + |B|) per sample, and the two binding orders agree
  exactly (a two-term sum is commutative). A .po ship ahead of a later zero contributor can have
  a nonzero final correction: within one float32 ulp of its sample, 2^-22 |ship|.
- Each mechanism keeps its form: a scalar mechanism and a diagonal mechanism in one block
  equal a single mechanism with the same two sub-batches (the same sink layout and carriers,
  exactly) and the closed form r^T S t times a two-point scalar H/H reference
  (2e-6 max(1, |S|) V).
- Sub-batches concatenate: a two-sub-batch mechanism and a one-sub-batch mechanism
  equal one mechanism of the three points exactly; with the maximum instead of the sum, or
  without offsets, the sink refuses the run. A mechanism that declares spare sub-batches leaves
  empty slots, which the gather skips: the same result.
- Each sink slot keeps its own mechanism's carriers and forms: a ship sub-batch (its tile bound
  of carriers) and a one-carrier sub-batch run in both binding orders.
- Workspace: the PD scatter stage does not plan, so the runtime gives a model no workspace
  there (src/simulator/runtime/executor/planning.cpp). A mechanism declaring workspace is refused,
  alone
  or after a mechanism that declares none, with "model workspace needs planned preparation".
- Physics anchors: each echo window's magnitude is the radar-equation voltage of its target
  (rtol 1e-5, test_scatter); the ship alone through polarized H/H antennas equals
  the pd-plate run of complex_scene/test_po_mesh.py through scalar antennas within 1e-6 of
  its peak.
- Refusals, each a clean exit 1 or 2 (not a crash): a diagonal mechanism with two scalar
  antennas (the message names polarized antennas); an empty list; a non-mechanism entry; the
  same mechanism listed twice; a mechanism declaring zero sub-batches, fewer sub-batches than
  it reserves, or sub-batches whose sum overflows int32; a mechanism failing mid-block or in
  prepare_collection (the run fails with that mechanism's message, and no later mechanism's
  failure replaces it).
- Truth with two mechanisms runs, in either order, and leaves the raw IQ unchanged: truth
  comes only from mechanisms that declare kMechanismProvidesTruth.
"""

import copy

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml
from conftest import _runner_and_plugins
from test_diagonal_carriers import (
    OVERRIDES,
    PROJECTION_FRACTION,
    RHC,
    S_HH,
    S_MAX,
    S_VV,
    SLANT_45,
    H,
    carriers_plugin,
    pair,
    projected,
)
from test_pd import PD, RANGE_SAMPLE, TX_LOSS, Radar, raw_iq, target_override

ROOT = curf_pipeline.ROOT

FIXED = "test.sea_clutter.fixed_carriers"
STAGE = "pd_scatter"
POINTS = "pd_points"  # pd.yaml's curf.simulation.scattering.points over its scene and rcs models
SEA = "sea_like"
SHIP = cs.MECHANISM_MODEL  # curf.complex_scene.po over the pd-plate mesh
SECOND_SAMPLE = 80
THIRD_SAMPLE = 60
POINT_RCS_M2 = 2.0
INT32_MAX = 2**31 - 1

RTOL = 1e-5  # radar-equation magnitude (test_scatter, test_pd)
ROUNDING = 2.0**-22  # float32 rounding of overlapping or corrected sums, derived above
UNPOLARIZED_FRACTION = 1e-6  # scalar antennas against polarized H/H, of the echo peak
REFUSED = (1, 2)  # curf-run: 1 runtime failure, 2 usage or configuration error

PD_PLATE = cs.MESH_CASE["pd-plate"]


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


def fixed_model(points, declared=None, **options) -> dict:
    """fixed_carriers: (range_m, form, coefficients) per point, each its own sub-batch.

    `options` are the test plug-in's keys (fail_at_point, fail_label, cancel_before_fail,
    fail_prepare_collection, sub_batches, workspace_bytes)."""
    forms = declared if declared is not None else sorted({form for _, form, _ in points})
    params = {
        "declared_forms": list(forms),
        "points": [
            {
                "position_m": [float(range_m), 0.0, 0.0],
                "form": form,
                "coefficients": [pair(complex(c)) for c in coefficients],
            }
            for range_m, form, coefficients in points
        ],
    }
    params.update(options)
    return {"type": FIXED, "params": params}


def polarize(document: dict, gain: float, tx, rx) -> None:
    """Polarized isotropic antennas of the PD gain; the nominal receive reference is rx."""
    models = document["models"]
    for key, polarization in (("pd_tx_pattern", tx), ("pd_rx_pattern", rx)):
        models[key] = {
            "type": "curf.simulation.antenna.polarized",
            "params": {
                "family": "isotropic",
                "power_gain": float(gain),
                "polarization": polarization.document,
            },
        }
    models["pd_timing"]["params"]["nominal_rx_jones"] = rx.nominal()


def scene_config(name, mechanisms, children, gain, antennas=(H, H), base=None, truth=False):
    """Write a PD config whose scatter stage binds the list `mechanisms`.

    `mechanisms` holds model names in binding order; one name is a one-element list.
    `children` adds models by name; `antennas` (tx, rx)
    polarizes the antennas, None keeps pd.yaml's scalar ones; `truth` enables truth. Models
    nothing binds are dropped (the composer rejects them). Written beneath the PD example's
    data/output."""
    document = copy.deepcopy(base) if base is not None else cs.load_config(PD)
    models = document["models"]
    models.update(copy.deepcopy(children))
    if isinstance(mechanisms, str):
        mechanisms = [mechanisms]
    document["stages"][STAGE]["models"]["mechanism"] = list(mechanisms)
    if antennas is not None:
        polarize(document, gain, *antennas)
    if truth:
        document["execution"]["truth_enabled"] = True
    bound = cs.bound_models(document)
    document["models"] = {key: model for key, model in models.items() if key in bound}
    directory = curf_pipeline.fresh_directory(ROOT / PD, "physics", f"mechanisms-{name}-config")
    path = directory / (ROOT / PD).name
    path.write_text(yaml.dump(document, Dumper=cs._ConfigDumper, sort_keys=False))
    return path


def ship_base() -> dict:
    """Build complex_scene_variants' pd-plate mesh variant.

    The variant is a 4 cm PEC plate at 25 deg, sample 40, PO with shadowing, hh, with work
    limits for two sub-batches of its tile bound.
    """
    mesh_object = PD_PLATE.mesh_object
    return cs.build_mesh_variant(
        cs.load_config(PD), mesh_object, carriers=2 * mesh_object.tile_bound
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def radar() -> Radar:
    """Return the PD example's radar parameters."""
    return Radar(PD)


def range_at(radar, sample: int) -> float:
    """Return the range of a target a quarter sample before `sample`."""
    return radar.quarter_sample_early_range(sample)


def echo(radar, sample: int):
    """The Barker echo window of a target a quarter sample before `sample`."""
    return np.s_[:, sample : sample + radar.chips]


def voltage_at(radar, sample: int, rcs_m2: float = 1.0) -> float:
    """Return the radar-equation echo voltage of an `rcs_m2` target at `sample`."""
    r = range_at(radar, sample)
    return radar.echo_voltage(r, r, rcs_m2, TX_LOSS)


@pytest.fixture(scope="module")
def run_iq(run_pipeline, radar):
    """Run a config built by `build()` once per name and return its raw IQ.

    The raw IQ is [pulse, sample] (complex128). `points` adds test_pd's static point
    (RCS 2 m^2) at `points` samples to pd.yaml's scene.
    """
    plugin = carriers_plugin()
    cache: dict[str, object] = {}

    def execute(name, build, points=None):
        if name not in cache:
            overrides = list(OVERRIDES)
            if points is not None:
                position = (range_at(radar, points), 0.0, 0.0)
                overrides.append(target_override(position, (0.0, 0.0, 0.0), POINT_RCS_M2))
            try:
                run = run_pipeline(build(), f"mechanisms-{name}", overrides, extra_plugins=[plugin])
                cache[name] = raw_iq(run, radar)[0].astype(np.complex128)
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return execute


def rejected(name, config) -> str:
    """Run a config that must be refused with the test plug-in loaded and return its stderr.

    A refusal is a clean exit 1 or 2, not success and not a crash.
    """
    runner, plugins = _runner_and_plugins()
    out = curf_pipeline.fresh_directory(config, "physics", f"mechanisms-{name}")
    code = curf_pipeline.run(runner, [*plugins, carriers_plugin()], config, out, OVERRIDES)
    stderr = (out / "stderr.log").read_text()
    assert code != 0, f"curf-run accepted {name}"
    assert code in REFUSED, f"{name}: exit {code} is not a clean refusal\n{stderr[-2000:]}"
    return stderr


def assert_zero_outside(iq, radar, samples, label):
    """Premise of the exact checks: a run is exactly 0 outside its echo windows."""
    mask = np.ones(iq.shape, dtype=bool)
    for sample in samples:
        mask[echo(radar, sample)] = False
    assert np.all(iq[mask] == 0), (
        f"{label}: nonzero outside its echo windows, max {np.max(np.abs(iq[mask]))}"
    )
    for sample in samples:
        assert np.all(np.abs(iq[echo(radar, sample)]) > 0), (
            f"{label}: empty echo at sample {sample}"
        )


def assert_equal(measured, expected, label):
    """Exact equality (IEEE ==: +0 and -0 are equal)."""
    differ = measured != expected
    assert not np.any(differ), (
        f"{label}: {np.count_nonzero(differ)} samples differ, max |diff| "
        f"{np.max(np.abs(measured - expected))}"
    )


# ---------------------------------------------------------------------------
# Points + a diagonal sea-like mechanism: the sum of separate runs
# ---------------------------------------------------------------------------


def sea_child(radar, sample, **options):
    """Return the diagonal sea-like mechanism model with one point at `sample`."""
    return {SEA: fixed_model([(range_at(radar, sample), "diagonal", (S_HH, S_VV))], **options)}


@pytest.fixture(scope="module")
def disjoint_runs(run_iq, radar):
    """Points at sample 40, the diagonal mechanism at sample 80: both orders and both alone."""
    gain = radar.tx_gain
    sea = sea_child(radar, SECOND_SAMPLE)
    return {
        "points+sea": run_iq(
            "points-sea", lambda: scene_config("points-sea", [POINTS, SEA], sea, gain), RANGE_SAMPLE
        ),
        "sea+points": run_iq(
            "sea-points", lambda: scene_config("sea-points", [SEA, POINTS], sea, gain), RANGE_SAMPLE
        ),
        "points": run_iq(
            "points", lambda: scene_config("points", [POINTS], {}, gain), RANGE_SAMPLE
        ),
        "sea": run_iq("sea-80", lambda: scene_config("sea-80", [SEA], sea, gain)),
    }


def test_disjoint_runs_are_zero_outside_their_echoes(disjoint_runs, radar):
    """Points alone and the sea-like mechanism alone are zero outside their echo windows."""
    assert_zero_outside(disjoint_runs["points"], radar, [RANGE_SAMPLE], "points alone")
    assert_zero_outside(disjoint_runs["sea"], radar, [SECOND_SAMPLE], "sea-like alone")


@pytest.mark.parametrize("order", ["points+sea", "sea+points"])
def test_mechanisms_equal_sum_of_separate_runs(disjoint_runs, order):
    """Disjoint echo windows: the stage's raw IQ is the sum of the two runs, exactly."""
    expected = disjoint_runs["points"] + disjoint_runs["sea"]
    assert_equal(disjoint_runs[order], expected, order)


def test_mechanism_echoes_match_radar_equation(disjoint_runs, radar):
    """Anchors: |echo| = V(2 m^2) at sample 40 and |S_hh| V(1 m^2) at sample 80 (H/H)."""
    measured = disjoint_runs["points+sea"]
    np.testing.assert_allclose(
        np.abs(measured[echo(radar, RANGE_SAMPLE)]),
        voltage_at(radar, RANGE_SAMPLE, POINT_RCS_M2),
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        np.abs(measured[echo(radar, SECOND_SAMPLE)]),
        abs(S_HH) * voltage_at(radar, SECOND_SAMPLE),
        rtol=RTOL,
    )


@pytest.fixture(scope="module")
def overlapping_runs(run_iq, radar):
    """Points and the diagonal mechanism at the same range (sample 40)."""
    gain = radar.tx_gain
    sea = sea_child(radar, RANGE_SAMPLE)
    return {
        "points+sea": run_iq(
            "overlap-points-sea",
            lambda: scene_config("overlap-points-sea", [POINTS, SEA], sea, gain),
            RANGE_SAMPLE,
        ),
        "sea+points": run_iq(
            "overlap-sea-points",
            lambda: scene_config("overlap-sea-points", [SEA, POINTS], sea, gain),
            RANGE_SAMPLE,
        ),
        "points": run_iq(
            "points", lambda: scene_config("points", [POINTS], {}, gain), RANGE_SAMPLE
        ),
        "sea": run_iq("sea-40", lambda: scene_config("sea-40", [SEA], sea, gain)),
    }


def test_overlapping_mechanisms_within_float32_rounding(overlapping_runs, radar):
    """One FP64 sum of two terms, rounded once: |C - (A + B)| <= 2^-22 (|A| + |B|) per sample."""
    a, b = overlapping_runs["points"], overlapping_runs["sea"]
    window = echo(radar, RANGE_SAMPLE)
    assert np.all(np.abs(a[window]) > 0) and np.all(np.abs(b[window]) > 0), (
        "the echoes must overlap"
    )
    measured = overlapping_runs["points+sea"]
    bound = ROUNDING * (np.abs(a) + np.abs(b))
    excess = np.abs(measured - (a + b)) - bound
    assert np.all(excess <= 0), f"max excess over 2^-22 (|A| + |B|): {np.max(excess)}"


def test_overlapping_binding_orders_agree_exactly(overlapping_runs):
    """A compensated sum of two terms is fl(x + y) in either order."""
    assert_equal(overlapping_runs["points+sea"], overlapping_runs["sea+points"], "binding order")


# ---------------------------------------------------------------------------
# Mixed forms, concatenated sub-batches and a refused workspace
# ---------------------------------------------------------------------------

MIXED_PAIRS = [("45-45", SLANT_45, SLANT_45), ("rhc-rhc", RHC, RHC), ("h-h", H, H)]


@pytest.fixture(scope="module")
def two_point_reference(run_iq, radar):
    """Two scalar a = 1 points (samples 40 and 80) through H/H, one mechanism."""
    points = [
        (range_at(radar, s), "scalar_identity", (1.0,)) for s in (RANGE_SAMPLE, SECOND_SAMPLE)
    ]
    children = {SEA: fixed_model(points)}
    return run_iq(
        "scalar-two-h-h", lambda: scene_config("scalar-two-h-h", [SEA], children, radar.tx_gain)
    )


@pytest.mark.parametrize("label, tx, rx", MIXED_PAIRS, ids=[p[0] for p in MIXED_PAIRS])
def test_mixed_forms_one_block(run_iq, two_point_reference, radar, label, tx, rx):
    """A scalar-only and a diagonal-only mechanism in one block each use their own form.

    The stage ORs the declared forms. The result equals one mechanism with the same two
    sub-batches, exactly, and r^T S t times the two-point reference.
    """
    scalar_point = (range_at(radar, RANGE_SAMPLE), "scalar_identity", (1.0,))
    diagonal_point = (range_at(radar, SECOND_SAMPLE), "diagonal", (S_HH, S_VV))
    children = {
        "scalar_child": fixed_model([scalar_point], declared=["scalar_identity"]),
        "diagonal_child": fixed_model([diagonal_point], declared=["diagonal"]),
    }
    single = {SEA: fixed_model([scalar_point, diagonal_point])}
    gain = radar.tx_gain
    measured = run_iq(
        f"mixed-{label}",
        lambda: scene_config(
            f"mixed-{label}", ["scalar_child", "diagonal_child"], children, gain, (tx, rx)
        ),
    )
    reference = run_iq(
        f"mixed-single-{label}",
        lambda: scene_config(f"mixed-single-{label}", [SEA], single, gain, (tx, rx)),
    )
    assert_equal(measured, reference, f"two mechanisms against one, {label}")

    factors = np.zeros(radar.samples, dtype=np.complex128)
    factors[RANGE_SAMPLE : RANGE_SAMPLE + radar.chips] = projected(
        "scalar_identity", (1.0,), tx, rx
    )
    factors[SECOND_SAMPLE : SECOND_SAMPLE + radar.chips] = projected(
        "diagonal", (S_HH, S_VV), tx, rx
    )
    np.testing.assert_allclose(
        measured,
        factors[np.newaxis, :] * two_point_reference,
        rtol=0,
        atol=PROJECTION_FRACTION * S_MAX * voltage_at(radar, RANGE_SAMPLE),
    )


def three_points(radar):
    """Two scalar points (samples 40, 60) and one diagonal point (sample 80)."""
    return (
        (range_at(radar, RANGE_SAMPLE), "scalar_identity", (1.0,)),
        (range_at(radar, THIRD_SAMPLE), "scalar_identity", (0.5 - 0.25j,)),
        (range_at(radar, SECOND_SAMPLE), "diagonal", (S_HH, S_VV)),
    )


@pytest.fixture(scope="module")
def three_point_reference(run_iq, radar):
    """One mechanism of the three points, sub-batches 0, 1, 2 (slant 45 / slant 45)."""
    single = {SEA: fixed_model(list(three_points(radar)))}
    return run_iq(
        "concatenated-single",
        lambda: scene_config(
            "concatenated-single", [SEA], single, radar.tx_gain, (SLANT_45, SLANT_45)
        ),
    )


def test_concatenated_sub_batches_equal_one_mechanism(run_iq, three_point_reference, radar):
    """Mechanisms of 2 and 1 sub-batches equal one mechanism of the three points exactly.

    They give sink slots 0, 1 and 2, the layout of one mechanism of the three points; the raw
    IQ is equal exactly (slant 45 / slant 45).
    """
    first, second, third = three_points(radar)
    children = {"two_child": fixed_model([first, second]), SEA: fixed_model([third])}
    measured = run_iq(
        "concatenated",
        lambda: scene_config(
            "concatenated", ["two_child", SEA], children, radar.tx_gain, (SLANT_45, SLANT_45)
        ),
    )
    assert_equal(measured, three_point_reference, "2 + 1 sub-batches against one mechanism")


def test_spare_sub_batches_leave_skipped_slots(run_iq, three_point_reference, radar):
    """Unused declared sub-batches leave empty slots that the gather skips.

    A mechanism that declares 4 sub-batches and submits 2 offsets the next mechanism by its
    capacity; the empty slots are skipped by the gather, so the raw IQ equals one mechanism of
    the three points exactly.
    """
    first, second, third = three_points(radar)
    children = {
        "two_child": fixed_model([first, second], sub_batches=4),
        SEA: fixed_model([third]),
    }
    measured = run_iq(
        "spare-sub-batches",
        lambda: scene_config(
            "spare-sub-batches", ["two_child", SEA], children, radar.tx_gain, (SLANT_45, SLANT_45)
        ),
    )
    assert_equal(
        measured, three_point_reference, "4 (2 used) + 1 sub-batches against one mechanism"
    )


WORKSPACE_LISTS = [("alone", ("planned",)), ("second", ("unplanned", "planned"))]
PLANNED_PREPARATION = (
    "model workspace needs planned preparation"  # src/simulator/runtime/executor/planning.cpp
)


@pytest.mark.parametrize("label, order", WORKSPACE_LISTS, ids=[o[0] for o in WORKSPACE_LISTS])
def test_mechanism_declaring_workspace_refused(radar, label, order):
    """A mechanism declaring workspace is refused, since the PD scatter stage does not plan.

    A mechanism declaring 4 KiB of workspace is refused with the runtime's status, alone and
    after a mechanism that declares none.
    """
    children = {
        "unplanned": fixed_model([(range_at(radar, RANGE_SAMPLE), "scalar_identity", (1.0,))]),
        "planned": fixed_model(
            [(range_at(radar, SECOND_SAMPLE), "scalar_identity", (1.0,))], workspace_bytes=4096
        ),
    }
    children = {name: children[name] for name in order}
    config = scene_config(f"workspace-{label}", list(order), children, radar.tx_gain)
    stderr = rejected(f"workspace-{label}", config)
    assert PLANNED_PREPARATION in stderr, stderr[-2000:]


# ---------------------------------------------------------------------------
# A complex_scene .po ship and a diagonal sea-like mechanism in one stage
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ship_runs(run_iq, radar):
    """Run the pd-plate ship and the sea-like mechanism in both orders, alone and scalar."""
    gain = radar.tx_gain
    base = ship_base()
    sea = sea_child(radar, SECOND_SAMPLE)
    return {
        "sea+ship": run_iq(
            "sea-ship", lambda: scene_config("sea-ship", [SEA, SHIP], sea, gain, base=base)
        ),
        "ship+sea": run_iq(
            "ship-sea", lambda: scene_config("ship-sea", [SHIP, SEA], sea, gain, base=base)
        ),
        "ship": run_iq("ship", lambda: scene_config("ship", [SHIP], {}, gain, base=base)),
        "sea": run_iq(
            "ship-base-sea", lambda: scene_config("ship-base-sea", [SEA], sea, gain, base=base)
        ),
        # test_po_mesh's pd-plate mesh run, through pd.yaml's scalar antennas.
        "ship-scalar": run_iq("ship-scalar", lambda: ROOT / cs.write_mesh_variant(PD_PLATE)),
    }


def test_ship_runs_are_zero_outside_their_echoes(ship_runs, radar):
    """The ship alone and the sea-like mechanism alone are zero outside their echo windows."""
    assert_zero_outside(ship_runs["ship"], radar, [RANGE_SAMPLE], "ship alone")
    assert_zero_outside(ship_runs["sea"], radar, [SECOND_SAMPLE], "sea-like alone")


def test_ship_alone_matches_the_mesh_run(ship_runs):
    """Polarized H/H against the pd-plate run's scalar antennas: 1e-6 of the echo peak."""
    scalar = ship_runs["ship-scalar"]
    np.testing.assert_allclose(
        ship_runs["ship"], scalar, rtol=0, atol=UNPOLARIZED_FRACTION * np.max(np.abs(scalar))
    )


def test_ship_and_sea_equal_sum_of_separate_runs(ship_runs):
    """With the sea-like mechanism first, the run is the exact sum of the separate runs.

    Its zeros precede the ship's tiles, so the sum is exact. The one-carrier sub-batch comes
    first, so the stage sized the slots for the larger ship.
    """
    assert_equal(ship_runs["sea+ship"], ship_runs["ship"] + ship_runs["sea"], "sea + ship")


def test_ship_first_within_one_float32_ulp(ship_runs):
    """With the ship first, the run is within one float32 ulp of the sum of separate runs.

    A trailing zero applies the ship sum's final correction, within one float32 ulp of each
    sample (2^-22 |ship|); the sea window stays exact.
    """
    ship, sea = ship_runs["ship"], ship_runs["sea"]
    excess = np.abs(ship_runs["ship+sea"] - (ship + sea)) - ROUNDING * np.abs(ship)
    assert np.all(excess <= 0), f"max excess over 2^-22 |ship|: {np.max(excess)}"


def test_ship_scene_sea_echo_matches_radar_equation(ship_runs, radar):
    """In the ship scene, the sea-like echo magnitude is |S_hh| V(1 m^2) at sample 80."""
    np.testing.assert_allclose(
        np.abs(ship_runs["sea+ship"][echo(radar, SECOND_SAMPLE)]),
        abs(S_HH) * voltage_at(radar, SECOND_SAMPLE),
        rtol=RTOL,
    )


# ---------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------


def test_truth_with_one_mechanism_runs(run_iq, disjoint_runs, radar):
    """Truth with exactly one mechanism runs and leaves the raw IQ unchanged.

    This is the control: the one mechanism is Points, which provides truth, and its raw IQ
    equals the run without truth exactly.
    """
    measured = run_iq(
        "truth-points",
        lambda: scene_config("truth-points", [POINTS], {}, radar.tx_gain, truth=True),
        RANGE_SAMPLE,
    )
    assert_equal(measured, disjoint_runs["points"], "truth enabled against truth disabled")


@pytest.mark.parametrize("order", [[POINTS, SEA], [SEA, POINTS]])
def test_truth_with_two_mechanisms_runs(run_iq, disjoint_runs, radar, order):
    """Truth with two mechanisms runs in either order and leaves the raw IQ unchanged.

    Truth comes only from mechanisms that declare kMechanismProvidesTruth: with Points and
    the diagonal mechanism, which declares none, truth enabled runs in either binding order and
    its raw IQ equals the run without truth exactly. test_scatter checks the truth rows.
    """
    label = "+".join("points" if name == POINTS else "sea" for name in order)
    measured = run_iq(
        f"truth-{label}",
        lambda: scene_config(
            f"truth-{label}", order, sea_child(radar, SECOND_SAMPLE), radar.tx_gain, truth=True
        ),
        RANGE_SAMPLE,
    )
    assert_equal(measured, disjoint_runs[label], f"truth enabled, {label}")


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_diagonal_mechanism_needs_polarized_antennas(radar):
    """A diagonal mechanism with two scalar antennas is refused, naming polarized antennas.

    The OR of the mechanisms' forms includes diagonal.
    """
    config = scene_config(
        "unpolarized", [POINTS, SEA], sea_child(radar, SECOND_SAMPLE), radar.tx_gain, None
    )
    stderr = rejected("unpolarized", config)
    assert "polarized" in stderr.lower(), stderr[-2000:]


def test_empty_mechanism_list_refused(radar):
    """The list needs at least one mechanism."""
    rejected("empty", scene_config("empty", [], {}, radar.tx_gain))


def test_non_mechanism_entry_refused(radar):
    """Every entry is an IScatteringMechanism (pd_propagation is an IPropagation)."""
    config = scene_config(
        "non-mechanism", [SEA, "pd_propagation"], sea_child(radar, SECOND_SAMPLE), radar.tx_gain
    )
    rejected("non-mechanism", config)


def test_mechanism_listed_twice_refused(radar):
    """The same model twice in the list is refused.

    Stateful mechanisms are not designed for two evaluations per block.
    """
    config = scene_config(
        "listed-twice", [SEA, SEA], sea_child(radar, SECOND_SAMPLE), radar.tx_gain
    )
    rejected("listed-twice", config)


def bad_capacity_children(radar, case):
    """Two mechanisms, `first` with a bad declared capacity, then a normal one."""
    point = (range_at(radar, RANGE_SAMPLE), "scalar_identity", (1.0,))
    two = [point, (range_at(radar, THIRD_SAMPLE), "scalar_identity", (1.0,))]
    first = {
        "zero-sub-batches": fixed_model([point], sub_batches=0),
        "too-few-sub-batches": fixed_model(two, sub_batches=1),
        "sum-overflows-int32": fixed_model([point], sub_batches=INT32_MAX),
    }[case]
    return {"first": first, **sea_child(radar, SECOND_SAMPLE)}


CAPACITY_CASES = ["zero-sub-batches", "too-few-sub-batches", "sum-overflows-int32"]


@pytest.mark.parametrize("case", CAPACITY_CASES)
def test_bad_mechanism_capacity_refused(radar, case):
    """A bad mechanism capacity is a clean refusal, not a crash or a silent run.

    A mechanism's own sub_batches >= 1, and their sum fits int32 (2^31 - 1 + 1 does not);
    a mechanism reserving past its own sub-batches (1 declared, 2 reserved) never succeeds.
    """
    config = scene_config(
        f"capacity-{case}", ["first", SEA], bad_capacity_children(radar, case), radar.tx_gain
    )
    rejected(f"capacity-{case}", config)


def failing_children(radar, **failing):
    """Return a scalar, a failing two-point diagonal and a third mechanism.

    The third mechanism fails with the alternate message if it is ever evaluated.
    """
    points = [
        (range_at(radar, SECOND_SAMPLE), "diagonal", (S_HH, S_VV)),
        (range_at(radar, THIRD_SAMPLE), "diagonal", (S_HH, S_VV)),
    ]
    later = [(range_at(radar, THIRD_SAMPLE + 4), "scalar_identity", (1.0,))]
    return {
        "scalar_child": fixed_model([(range_at(radar, RANGE_SAMPLE), "scalar_identity", (1.0,))]),
        "failing_child": fixed_model(points, **failing),
        SEA: fixed_model(later, fail_at_point=0, fail_label="alternate"),
    }


FAILURES = [
    ("mid-block", {"fail_at_point": 1}),
    ("mid-block-self-canceled", {"fail_at_point": 1, "cancel_before_fail": True}),
]


@pytest.mark.parametrize("label, failing", FAILURES, ids=[f[0] for f in FAILURES])
def test_mechanism_failing_mid_block_fails_the_run(radar, label, failing):
    """A mechanism failing mid-block fails the run with its own message.

    The second mechanism submits its point 0, reserves point 1 and fails (leaving the
    token open, or canceling it itself). The run fails with that mechanism's message: the stage
    cancels an open token exactly once (a second cancel is refused by the sink) and evaluates no
    later mechanism (the third would fail with the alternate message).
    """
    config = scene_config(
        f"failing-{label}",
        ["scalar_child", "failing_child", SEA],
        failing_children(radar, **failing),
        radar.tx_gain,
    )
    stderr = rejected(f"failing-{label}", config)
    assert "injected failure" in stderr, stderr[-2000:]
    assert "alternate failure" not in stderr, stderr[-2000:]


def test_prepare_collection_failure_fails_the_run(radar):
    """A prepare_collection failure fails the run with the first mechanism's message.

    prepare_collection is forwarded in binding order and the first failure stops the
    block: the first mechanism's message, not the second's.
    """
    children = {
        "first": fixed_model(
            [(range_at(radar, RANGE_SAMPLE), "scalar_identity", (1.0,))],
            fail_prepare_collection=True,
        ),
        **sea_child(radar, SECOND_SAMPLE, fail_prepare_collection=True, fail_label="alternate"),
    }
    config = scene_config("prepare-collection", ["first", SEA], children, radar.tx_gain)
    stderr = rejected("prepare-collection", config)
    assert "injected prepare_collection failure" in stderr, stderr[-2000:]
    assert "alternate prepare_collection failure" not in stderr, stderr[-2000:]
