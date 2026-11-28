# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scatterer and RCS plug points with the out-of-tree example plug-in.

example.scattering.static_points is a whole scene generator: it emits one
carrier per configured point (scene position, complex amplitude a in sqrt(m^2))
through the scatter stage's sink, in place of cuRF's point mechanism, its
scene and its RCS model. example.rcs.scaled returns factor * nominal RCS and
replaces the Swerling model bound to cuRF's point mechanism. Noise is off.

PD (static radar at the origin, as in test_pd): one static point on +x at a
quarter sample before sample 40, a = 1.2 - 0.5i, so sigma = |a|^2 = 1.69 m^2.
- The range-Doppler peak is at (zero Doppler, sample 40) and equals
  0.8739 * sum|chip|^2 * sum(Hamming) * V, with V the radar-equation voltage
  for sigma; every raw echo sample has |.| = V.
- The raw IQ equals that of cuRF's point mechanism with a Swerling-0
  target of RCS 1 m^2 and coefficient a at the same position (same carrier).
- example.rcs.scaled with factor 3 on cuRF's points: every echo sample and
  the range-Doppler peak have 3 times the power of the factor-1 run.

SAR TD (the spotlight geometry of test_sar): the same static point at
test_sar's target position. The image peak is at the target pixel and equals
the received amplitude for sigma times the finite TD sampling gain.

Tolerances: rtol 1e-5 on PD amplitudes and power
ratios (float32 storage and FFTs, as in test_pd); the PD static-versus-points
IQ within 1e-6 of the echo voltage (the carriers are built by the same
arithmetic); rtol 1e-6 on the SAR TD peak (as test_sar's TD_RTOL).

Several mechanisms in one scatter stage: SAR TD runs with the mechanism list
[points, extra], [extra_split, points] and [points, points_b] against the runs
of each mechanism alone. Carriers and truth must match
bitwise (concatenated in binding order, truth rows [window, carrier] over the
mechanisms that provide truth); the signal must equal the sum of the separate
signals within 1e-6 of the peak (synthesis sums carriers in one tree).
Composition refuses a capacity total over int32, a scalar or empty binding and
a mechanism listed twice. Truth storage is planned only for mechanisms that
declare kMechanismProvidesTruth: a static mechanism declaring 10,000 carriers
next to points adds no pinned truth bytes and at most 4 KiB of truth scratch
(curf-run --memory-plan).
"""

import json
import subprocess
from pathlib import Path

import conftest  # runner and plug-in discovery
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml
from test_pd import (
    BARKER13,
    COMPRESSION_SCALE,
    PD,
    RANGE_SAMPLE,
    TX_LOSS,
    Radar,
    range_doppler_map,
    raw_iq,
)
from test_sar import (
    GRID_SIZE,
    TARGET_INDEX,
    TARGET_M,
    TD,
    TD_RTOL,
    Image,
    expected_peak_sqrt_w,
    load_models,
    scene_overrides,
    td_sampling_gain,
)

ROOT = curf_pipeline.ROOT

RTOL = 1e-5
AMPLITUDE = (1.2, -0.5)
RCS_M2 = AMPLITUDE[0] ** 2 + AMPLITUDE[1] ** 2
FACTOR = 3.0


def static_points(position_m) -> dict:
    """Model definition of example.scattering.static_points with one point."""
    return {
        "type": "example.scattering.static_points",
        "params": {
            "points": [{"position_m": [float(v) for v in position_m], "amplitude": list(AMPLITUDE)}]
        },
    }


def static_config(base: str, mechanism: str, position_m, name: str):
    """`base` with its point mechanism, scene and RCS model replaced by static_points.

    The composer rejects unused models, so the derived config drops `scene`
    and `rcs`; it is written beneath the example's data/output.
    """
    document = curf_pipeline.load_yaml(ROOT / base)
    del document["models"]["scene"]
    del document["models"]["rcs"]
    document["models"][mechanism] = static_points(position_m)
    directory = curf_pipeline.fresh_directory(ROOT / base, "physics", f"{name}-config")
    path = directory / (ROOT / base).name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


# --------------------------------------------------------------------------
# PD
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def radar() -> Radar:
    """Return the PD example's radar parameters."""
    return Radar(PD)


@pytest.fixture(scope="module")
def range_m(radar) -> float:
    """Return the range a quarter sample before RANGE_SAMPLE."""
    return radar.quarter_sample_early_range(RANGE_SAMPLE)


@pytest.fixture(scope="module")
def pd_static(run_with_example, range_m):
    """Run the PD example with one static point target at `range_m` on +x."""
    config = static_config(PD, "pd_points", [range_m, 0, 0], "scatter-pd-static")
    return run_with_example(
        config, "scatter-pd-static", [f"models.pd_timing.params.tx_loss={TX_LOSS!r}"]
    )


def points_target(range_m: float, rcs_m2: float, coefficient) -> str:
    """One Swerling-0 target of cuRF's point scene on +x."""
    return (
        f"models.scene.params.targets=[{{id: 1, position_m: [{range_m!r}, 0.0, 0.0], "
        f"velocity_m_s: [0, 0, 0], rcs_sqm: {rcs_m2!r}, "
        f"coefficient: [{coefficient[0]!r}, {coefficient[1]!r}], fluctuation_model: swerling_0}}]"
    )


def test_pd_static_points_peak_and_radar_equation(pd_static, radar, range_m):
    """RDM peak at (zero Doppler, sample 40) with the radar-equation amplitude for |a|^2."""
    rdm = range_doppler_map(pd_static, radar)
    peak = np.unravel_index(np.argmax(np.abs(rdm)), rdm.shape)
    assert tuple(peak) == (radar.doppler_zero_bin, RANGE_SAMPLE)

    voltage = radar.echo_voltage(range_m, range_m, RCS_M2, TX_LOSS)
    expected = COMPRESSION_SCALE * np.sum(BARKER13**2) * np.sum(radar.hamming()) * voltage
    assert abs(rdm[peak]) == pytest.approx(expected, rel=RTOL)

    iq = raw_iq(pd_static, radar)[0]
    echo = iq[:, RANGE_SAMPLE : RANGE_SAMPLE + radar.chips]
    np.testing.assert_allclose(np.abs(echo), voltage, rtol=RTOL)
    outside = np.delete(iq, np.s_[RANGE_SAMPLE : RANGE_SAMPLE + radar.chips], axis=1)
    assert np.max(np.abs(outside)) <= 1e-6 * voltage


def test_pd_static_points_match_point_mechanism(run_pipeline, pd_static, radar, range_m):
    """Same raw IQ as cuRF's points with RCS 1 and coefficient a."""
    points = run_pipeline(
        PD,
        "scatter-pd-points-coefficient",
        [points_target(range_m, 1.0, AMPLITUDE), f"models.pd_timing.params.tx_loss={TX_LOSS!r}"],
    )
    voltage = radar.echo_voltage(range_m, range_m, RCS_M2, TX_LOSS)
    np.testing.assert_allclose(
        raw_iq(pd_static, radar), raw_iq(points, radar), rtol=0, atol=1e-6 * voltage
    )


def test_pd_scaled_rcs(run_with_example, radar, range_m):
    """example.rcs.scaled: echo and RDM peak power scale by `factor` against factor 1."""

    def run(factor):
        return run_with_example(
            PD,
            f"scatter-pd-rcs-scaled-{factor:g}",
            [
                points_target(range_m, 2.0, (1.0, 0.0)),
                f"models.rcs={{type: example.rcs.scaled, params: {{factor: {factor!r}}}}}",
            ],
        )

    scaled, unit = run(FACTOR), run(1.0)
    echo = np.s_[:, RANGE_SAMPLE : RANGE_SAMPLE + radar.chips]
    power_ratio = (
        np.abs(raw_iq(scaled, radar)[0][echo]) ** 2 / np.abs(raw_iq(unit, radar)[0][echo]) ** 2
    )
    np.testing.assert_allclose(power_ratio, FACTOR, rtol=RTOL)
    peak = (radar.doppler_zero_bin, RANGE_SAMPLE)
    rdm_scaled, rdm_unit = range_doppler_map(scaled, radar), range_doppler_map(unit, radar)
    assert np.unravel_index(np.argmax(np.abs(rdm_scaled)), rdm_scaled.shape) == peak
    assert abs(rdm_scaled[peak]) ** 2 / abs(rdm_unit[peak]) ** 2 == pytest.approx(FACTOR, rel=RTOL)


# --------------------------------------------------------------------------
# SAR TD
# --------------------------------------------------------------------------


def test_sar_td_static_points(run_with_example):
    """Image peak at the target pixel, equal to the TD peak for sigma = |a|^2."""
    config = static_config(TD, "points", TARGET_M, "scatter-sar-td-static")
    overrides = [o for o in scene_overrides(1.0) if not o.startswith("models.scene.")]
    picture = Image(run_with_example(config, "scatter-sar-td-static", overrides))
    assert picture.magnitude.shape == (GRID_SIZE, GRID_SIZE)
    assert picture.peak() == (TARGET_INDEX, TARGET_INDEX)

    models = load_models(TD)
    expected = expected_peak_sqrt_w(models, RCS_M2) * td_sampling_gain(models)
    measured = picture.magnitude[picture.peak()]
    print(f"TD static peak: measured {measured:.7e}, expected {expected:.7e}")
    assert measured == pytest.approx(expected, rel=TD_RTOL)


# --------------------------------------------------------------------------
# Several mechanisms in one scatter stage
# --------------------------------------------------------------------------

EXTRA_POINTS = [
    {"position_m": [5.0, 1010.0, 0.0], "amplitude": [1.2, -0.5]},
    {"position_m": [-4.0, 995.0, 0.0], "amplitude": [0.3, 0.7]},
]
CARRIER_FIELDS = ("anchor", "entry_pos", "velocity", "amplitude")
LABEL_FIELDS = ("instance_id", "class_id", "bounce_order")
TRUTH_FIELDS = (
    "instance_id",
    "window_index",
    "range_m",
    "doppler_hz",
    "azimuth_rad",
    "elevation_rad",
    "signal_power_w",
    "tx_range_m",
    "rx_range_m",
    "bistatic_angle_rad",
    "rcs_sqm",
)
SIGNAL_ATOL = 1e-6  # of the peak of |a| + |b|
CAPACITY = 2**30  # two of these exceed int32 carriers
WIDE_CAPACITY = 10_000  # declared carriers of a clutter-like mechanism without truth
TRUTH_SCRATCH_SLACK = 4096  # bytes: the 1-carrier dense copy and allocation rounding


def mechanism_models() -> dict:
    """The extra mechanisms and the second point scene the multi-mechanism configs may bind."""
    return {
        "extra": {"type": "example.scattering.static_points", "params": {"points": EXTRA_POINTS}},
        "extra_split": {
            "type": "example.scattering.static_points",
            "params": {"points": EXTRA_POINTS, "sub_batches": 2},
        },
        "scene_b": {
            "type": "curf.simulation.scene.points",
            "params": {
                "epoch_gps_ns": 1300000000000000000,
                "target_capacity": 1,
                "targets": [
                    {
                        "id": 2,
                        "position_m": [6, 1012, 0],
                        "velocity_m_s": [0, 0, 0],
                        "rcs_sqm": 2,
                        "coefficient": [1, 0],
                    }
                ],
            },
        },
        "points_b": {
            "type": "curf.simulation.scattering.points",
            "models": {"scene": "scene_b", "rcs": "rcs"},
        },
        "big_a": {
            "type": "example.scattering.static_points",
            "params": {"points": EXTRA_POINTS[:1], "carrier_capacity": CAPACITY},
        },
        "big_b": {
            "type": "example.scattering.static_points",
            "params": {"points": EXTRA_POINTS[1:], "carrier_capacity": CAPACITY},
        },
        "wide": {
            "type": "example.scattering.static_points",
            "params": {"points": EXTRA_POINTS[:1], "carrier_capacity": WIDE_CAPACITY},
        },
        "overrun": {
            "type": "example.scattering.static_points",
            "params": {"points": EXTRA_POINTS, "sub_batches": 2, "declared_sub_batches": 1},
        },
        "big_split": {
            "type": "example.scattering.static_points",
            "params": {"points": EXTRA_POINTS, "carrier_capacity": CAPACITY, "sub_batches": 2},
        },
    }


def bound_models(document: dict) -> set:
    """Every model a stage binds, directly or through other models."""
    pending = []
    for stage in document["stages"].values():
        for value in stage.get("models", {}).values():
            pending += value if isinstance(value, list) else [value]
    bound = set()
    while pending:
        name = pending.pop()
        if name not in bound:
            bound.add(name)
            for value in document["models"][name].get("models", {}).values():
                pending += value if isinstance(value, list) else [value]
    return bound


def mechanisms_config(name: str, mechanism, truth: bool) -> Path:
    """sar-td.yaml with the scatter stage bound to `mechanism` (a list, or as given).

    With truth, the scatter stage's truth feeds the block writer. The carrier
    work limit (2, sized for the config's one target over 2 TX rows) is raised
    to the 3 carriers x 2 rows the bindings need. Models no stage binds are
    dropped (the composer rejects them). Written beneath the example's
    data/output; returns its path.
    """
    document = curf_pipeline.load_yaml(ROOT / TD)
    document["models"].update(mechanism_models())
    document["stages"]["scatter"]["models"]["mechanism"] = mechanism
    document["execution"]["truth_enabled"] = truth
    document["execution"]["work_limits"]["max_carriers"] = 6
    if truth:
        document["flows"].append(["scatter.truth", "write.truth"])
    bound = bound_models(document)
    document["models"] = {k: v for k, v in document["models"].items() if k in bound}
    directory = curf_pipeline.fresh_directory(ROOT / TD, "physics", f"{name}-config")
    path = directory / (ROOT / TD).name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


class Blocks:
    """The per-block carriers, truth and signal a SAR TD run's block writer wrote."""

    def __init__(self, run):
        self.run = run
        self.count = len(run.files("block-*-carrier-metadata.json"))
        assert self.count == 4, f"expected 4 blocks, found {self.count}"

    def header(self, block: int) -> dict:
        """The carrier sidecar's header of one block."""
        (path,) = self.run.files(f"block-{block}-carrier-metadata.json")
        return json.loads(path.read_text())["header"]

    def raw(self, block: int, record: str, field: str) -> bytes:
        """The bytes of one written tensor."""
        (path,) = self.run.files(f"block-{block}-{record}-{field}.*")
        return path.read_bytes()

    def carriers(self, block: int, field: str) -> np.ndarray:
        """A per-TX carrier field as [T, C, bytes per carrier] raw bytes."""
        count = self.header(block)["n_carriers"]
        data = np.frombuffer(self.raw(block, "carrier", field), np.uint8)
        return data.reshape(2, count, -1) if count else data.reshape(2, 0, 0)

    def labels(self, block: int, field: str) -> np.ndarray:
        """A per-carrier label field as [C, bytes per carrier] raw bytes."""
        count = self.header(block)["n_carriers"]
        data = np.frombuffer(self.raw(block, "carrier", field), np.uint8)
        return data.reshape(count, -1)

    def truth(self, block: int, field: str) -> np.ndarray:
        """A point-target truth field as [window, carrier, 8] raw bytes (2 windows)."""
        data = np.frombuffer(self.raw(block, "truth", f"point_targets_{field}"), np.uint8)
        return data.reshape(2, -1, 8)

    def signal(self) -> np.ndarray:
        """The written signal of every block, in block order."""
        return np.concatenate(
            [b.astype(np.complex128) for b in self.run.blocks("signal-data.c64le")]
        )


@pytest.fixture(scope="module")
def mechanism_runs(run_with_example):
    """Run the SAR TD mechanism bindings once each; truth only when a mechanism provides it."""
    bindings = {
        "points": (["points"], True),
        "points-b": (["points_b"], True),
        "extra": (["extra"], False),
        "points-extra": (["points", "extra"], True),
        "extra-points": (["extra", "points"], True),
        "split-points": (["extra_split", "points"], True),
        "points-points-b": (["points", "points_b"], True),
    }
    runs = {}
    for key, (mechanism, truth) in bindings.items():
        name = f"scatter-mechanisms-{key}"
        config = mechanisms_config(name, mechanism, truth)
        runs[key] = Blocks(run_with_example(config, name, []))
    return runs


def assert_carriers_concatenate(combined: Blocks, parts: list) -> None:
    """Every block's carriers are the parts' carriers, concatenated bitwise."""
    for block in range(combined.count):
        assert combined.raw(block, "carrier", "anchor") == parts[0].raw(block, "carrier", "anchor")
        for field in CARRIER_FIELDS[1:]:
            expected = np.concatenate([p.carriers(block, field) for p in parts], axis=1)
            np.testing.assert_array_equal(combined.carriers(block, field), expected, field)
        for field in LABEL_FIELDS:
            expected = np.concatenate([p.labels(block, field) for p in parts], axis=0)
            np.testing.assert_array_equal(combined.labels(block, field), expected, field)
        header = combined.header(block)
        assert header["n_carriers"] == sum(p.header(block)["n_carriers"] for p in parts)
        assert header["mechanism_id"] == parts[0].header(block)["mechanism_id"]
        assert header["end_of_block"] == 1


def assert_truth_equal(combined: Blocks, parts: list) -> None:
    """Every block's truth rows are [window, the parts' carriers], bitwise."""
    for block in range(combined.count):
        for field in TRUTH_FIELDS:
            expected = np.concatenate([p.truth(block, field) for p in parts], axis=1)
            np.testing.assert_array_equal(combined.truth(block, field), expected, field)


def test_two_mechanisms_carriers_concatenate(mechanism_runs):
    """[points, extra] carriers are [points] then [extra], bitwise, with points' ID."""
    runs = mechanism_runs
    assert_carriers_concatenate(runs["points-extra"], [runs["points"], runs["extra"]])
    assert runs["points-extra"].header(0)["n_carriers"] == 3


def test_two_mechanisms_signal_is_the_sum(mechanism_runs):
    """[points, extra] signal equals the sum of the separate signals within 1e-6 of the peak."""
    a, b = mechanism_runs["points"].signal(), mechanism_runs["extra"].signal()
    combined = mechanism_runs["points-extra"].signal()
    peak = np.max(np.abs(a) + np.abs(b))
    assert peak > 0
    error = np.max(np.abs(combined - (a + b)))
    print(f"combined signal: max |combined - sum| = {error:.3e} of peak {peak:.3e}")
    np.testing.assert_allclose(combined, a + b, rtol=0, atol=SIGNAL_ATOL * peak)


def test_mixed_truth_comes_from_point_mechanism(mechanism_runs):
    """Only points provides truth: [points, extra] and [extra, points] truth equals [points]."""
    runs = mechanism_runs
    assert_truth_equal(runs["points-extra"], [runs["points"]])
    assert_truth_equal(runs["extra-points"], [runs["points"]])
    assert_carriers_concatenate(runs["extra-points"], [runs["extra"], runs["points"]])


def test_sub_batch_offsets(mechanism_runs):
    """[extra_split, points]: slots 0, 1 then 2 gather in binding then sub-batch order."""
    runs = mechanism_runs
    assert_carriers_concatenate(runs["split-points"], [runs["extra"], runs["points"]])
    assert_truth_equal(runs["split-points"], [runs["points"]])


def test_truth_rows_interleave_by_window(mechanism_runs):
    """[points, points_b] truth per window is points' row, then points_b's row."""
    runs = mechanism_runs
    assert_truth_equal(runs["points-points-b"], [runs["points"], runs["points-b"]])
    assert_carriers_concatenate(runs["points-points-b"], [runs["points"], runs["points-b"]])
    assert runs["points-points-b"].truth(0, "instance_id").shape == (2, 2, 8)


@pytest.mark.parametrize(
    ("name", "mechanism", "message"),
    [
        (
            "total",
            ["big_a", "big_b"],
            "scatter mechanisms' total carrier capacity is not representable",
        ),
        ("one", ["big_split"], "mechanism carrier capacity is not representable"),
    ],
)
def test_capacity_overflow_refused(rejected_with_example, name, mechanism, message):
    """A carrier capacity over int32, per mechanism or in total, is refused at composition."""
    config = mechanisms_config(f"scatter-mechanisms-overflow-{name}", mechanism, False)
    stderr = rejected_with_example(config, f"scatter-mechanisms-overflow-{name}")
    assert message in stderr, stderr[-2000:]


@pytest.mark.parametrize(
    ("name", "mechanism", "truth", "message"),
    [
        (
            "truth-without-provider",
            ["extra"],
            True,
            "truth is enabled but no bound mechanism provides truth; set truth_enabled: false",
        ),
        (
            "sub-batch-overrun",
            ["overrun", "points"],
            False,
            "mechanism sub-batch is outside its declared sub-batches",
        ),
    ],
)
def test_example_mechanism_refusals(rejected_with_example, name, mechanism, truth, message):
    """Truth with no providing mechanism and a sub-batch outside the declared range fail.

    The first is refused at configure. In the second the static mechanism
    declares one sub-batch but emits two; its local sub-batch 1 would be
    points' slot, and the scatter stage's sink refuses it at the first block.
    """
    config = mechanisms_config(f"scatter-mechanisms-{name}", mechanism, truth)
    stderr = rejected_with_example(config, f"scatter-mechanisms-{name}")
    assert message in stderr, stderr[-2000:]


@pytest.mark.parametrize(
    ("name", "mechanism", "message"),
    [
        ("scalar", "points", "repeated model slot takes a list of model names"),
        ("empty", [], "scatter needs at least one mechanism"),
        ("twice", ["points", "points"], "scatter binds a mechanism more than once"),
    ],
)
def test_mechanism_binding_refusals(rejected_pipeline, name, mechanism, message):
    """A scalar binding, an empty list and a mechanism listed twice are refused."""
    config = mechanisms_config(f"scatter-mechanisms-binding-{name}", mechanism, False)
    stderr = rejected_pipeline(config, f"scatter-mechanisms-binding-{name}")
    assert message in stderr, stderr[-2000:]


def scatter_plan(name: str, mechanism, truth: bool) -> dict:
    """The scatter stage's row of the --memory-plan report of one multi-mechanism SAR TD run.

    Runs curf-run with the example plug-in; the run must
    succeed. The scatter stage is node 1 (stages are numbered in config order).
    """
    config = mechanisms_config(name, mechanism, truth)
    stages = list(curf_pipeline.load_yaml(config)["stages"])
    runner, plugins = conftest._runner_and_plugins()
    out = curf_pipeline.fresh_directory(ROOT / TD, "physics", name)
    counter = iter(range(1000))
    text = curf_pipeline.OUTPUT.sub(
        lambda m: f'{m.group(1)}"{out}/out{next(counter)}"', config.read_text()
    )
    pipeline = out / config.name
    pipeline.write_text(text)
    command = [str(runner), str(pipeline)]
    for plugin in [*plugins, conftest.example_plugin()]:
        command += ["--plugin", str(plugin)]
    command.append("--memory-plan")
    result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    (out / "stderr.log").write_text(result.stderr)
    assert result.returncode == 0, result.stderr[-2000:]
    (line,) = [x for x in result.stderr.splitlines() if x.startswith('{"memory_plan"')]
    rows = json.loads(line)["memory_plan"]["contributions"]
    (row,) = [r for r in rows if r["node"] == stages.index("scatter")]
    return row


@pytest.fixture(scope="module")
def truth_plans():
    """Scatter plan rows of [points] and [points, wide], with truth on and off."""
    plans = {}
    for key, mechanism in {"points": ["points"], "wide": ["points", "wide"]}.items():
        for truth in (True, False):
            name = f"scatter-mechanisms-plan-{key}-{'truth' if truth else 'no-truth'}"
            plans[key, truth] = scatter_plan(name, mechanism, truth)
    return plans


def test_non_truth_mechanism_adds_no_truth_storage(truth_plans):
    """A mechanism without kMechanismProvidesTruth adds no pinned truth and no truth scratch.

    [points, wide] plans the same pinned output bytes as [points]; its device
    private bytes grow with truth by at most the 1-carrier dense copy of points'
    carriers (TRUTH_SCRATCH_SLACK) over [points]'s growth. Sizing truth for all
    carriers would add 11 x 8 B x 2 windows x 10,000 carriers (1.8 MB) to each.
    """
    plans = truth_plans
    for key in ("pinned", "host"):
        assert plans["wide", True][f"slot_{key}"] == plans["points", True][f"slot_{key}"], key
        assert (
            plans["wide", True][f"selected_private_{key}"]
            == plans["points", True][f"selected_private_{key}"]
        ), key
    sink = plans["wide", False]["selected_private_device"]
    assert sink > plans["points", False]["selected_private_device"]  # the wide sink slot

    def truth_bytes(key):
        return (
            plans[key, True]["selected_private_device"]
            - plans[key, False]["selected_private_device"]
        )

    print(f"truth scratch: points {truth_bytes('points')} B, points+wide {truth_bytes('wide')} B")
    assert 0 < truth_bytes("points") <= truth_bytes("wide")
    assert truth_bytes("wide") - truth_bytes("points") <= TRUTH_SCRATCH_SLACK
    pinned = plans["points", True]["slot_pinned"] - plans["points", False]["slot_pinned"]
    assert pinned > 0  # points' pinned truth outputs
