# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Complex-scene parity checks: the plug-in's point mechanism against the point path.

Each case runs a canonical example twice with the same target overrides:
the baseline with its curf.simulation.stage.scatter bound to
curf.simulation.scattering.points, and a variant in which that stage binds the
curf.complex_scene.points mechanism instead, fed the same targets. With equal carriers
the rest of the pipeline is identical, so the baseline run is the expected value. The
received signal must agree within 1e-6 relative (max |variant - baseline| /
max |baseline|), the processed product (SAR image or PD range-Doppler map)
must peak at the same index with the same magnitude within 1e-6, and the
carriers the SAR writer records must be identical.

Refusal checks run variants that must be rejected: curf-run exits
non-zero with a recognizable message and writes no signal.

Variant configs and runs land under the complex-scene-cpp example's
data/output; baselines land under their own example's data/output.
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
    CARRIER_FIELDS,
    COMPLEX_MECHANISM,
    MECHANISM_MODEL,
    MESH_MODEL,
    Case,
    _ConfigDumper,
    _ConfigLoader,
    assert_refused,
    bound_models,
    build_variant,
    flow_yaml,
    load_config,
    numeric_strings,
    peak,
    point_scatter_stage,
    point_scene_model,
    point_target,
    processed_magnitude,
    set_solver,
    without_sar_target,
    work_limit_overrides,
    write_config,
    written_carriers,
    written_columns,
)

# Identical float arithmetic is expected; 1e-6 relative leaves
# room only for a different accumulation order of float32 sums.
SIGNAL_RTOL = 1e-6
PEAK_RTOL = 1e-6

# Targets of the multi-target cases. With more than one target a transposed
# carrier index (tx_row + carrier * T against tx_row * N + carrier) moves rows.
MANY_TARGETS = 65


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def write_variant(case: "Case") -> str:
    """Write the complex-scene points variant of `case` and return its repository path."""
    variant = build_variant(load_config(case.config), list(case.targets))
    return write_config(variant, f"parity-{case.name}", case.config)


def polar(magnitude: float, phase_rad: float) -> list[float]:
    """A complex coefficient as [real, imaginary]."""
    return [magnitude * math.cos(phase_rad), magnitude * math.sin(phase_rad)]


def sar_scene_targets() -> list[dict]:
    """65 SAR targets with distinct positions, velocities, RCS and coefficients.

    A bright target (RCS 10, coefficient 0.6 - 0.8j) sits on test_sar's
    target pixel so the image peak is well defined. Four dimmer targets lie
    inside the 3 m image grid, about 1.6 m from it (beyond the ~1 m
    resolution). Sixty more form a 10 x 6 lattice over +-41 m cross-range and
    -50..+54 m range around the SRP, mostly outside the grid. Every delay
    stays inside the +-1 us TOA support (+-150 m of range).
    """
    x_m, y_m, _ = test_sar.TARGET_M
    targets = [point_target(test_sar.TARGET_M, [0, 0, 0], 10.0, [0.6, -0.8], 1)]
    for k, (dx_m, dy_m) in enumerate([(-1.1, -1.1), (1.6, -1.1), (-1.1, 1.6), (1.6, 1.6)]):
        targets.append(
            point_target(
                [x_m + dx_m, y_m + dy_m, 0.0],
                [0.5 * (k - 1.5), 0.0, 0.0],
                1.0 + 0.25 * k,
                polar(0.8, 2 * math.pi * (k + 1) / 5),
                2 + k,
            )
        )
    for j in range(6):
        for i in range(10):
            targets.append(
                point_target(
                    [-40.0 + 9.0 * i + 0.31 * j, 950.0 + 20.0 * j + 0.47 * i, 0.0],
                    [0.3 * (i % 5 - 2), 0.4 * (j % 4) - 0.6, 0.0],
                    0.1 + 0.03 * (i + 10 * j),
                    polar(0.4 + 0.1 * ((i + j) % 7), 2 * math.pi * (3 * i + 5 * j) / 23),
                    6 + i + 10 * j,
                )
            )
    assert len(targets) == MANY_TARGETS
    return targets


def pd_scene_targets(radar) -> list[dict]:
    """65 PD targets on distinct range samples, azimuths and Doppler bins.

    A bright target (RCS 10, coefficient 0.6 - 0.8j) is test_pd's target at
    range sample 40 - 1/4 on Doppler bin +3, so the map peak is well
    defined. The other 64 sit on samples 10..109 (all 13 chips inside the
    128-sample window), azimuths -60..+59 deg and Doppler bins -15..+15, each
    moving along its line of sight.
    """
    range_m = radar.quarter_sample_early_range(test_pd.RANGE_SAMPLE)
    targets = [
        point_target(
            [range_m, 0, 0], [radar.radial_velocity_for_bin(3), 0, 0], 10.0, [0.6, -0.8], 1
        )
    ]
    for k in range(MANY_TARGETS - 1):
        sample = 10 + (37 * k) % 100
        azimuth_rad = math.radians(-60 + (23 * k) % 120)
        direction = [math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0]
        target_range_m = radar.quarter_sample_early_range(sample)
        radial_mps = radar.radial_velocity_for_bin((7 * k) % 31 - 15)
        targets.append(
            point_target(
                [target_range_m * d for d in direction],
                [radial_mps * d for d in direction],
                0.2 + 0.03 * k,
                polar(0.5 + 0.05 * ((13 * k) % 10), 2 * math.pi * k / 17),
                2 + k,
            )
        )
    return targets


def build_cases() -> list[Case]:
    """Return the SAR and PD parity cases, stationary, moving and multi-target."""
    # SAR: test_sar's off-SRP target, 5 km/s platform and 61x61 grid. The
    # moving target closes at 1 m/s, which shifts its image about
    # v R / V = 0.2 m (4 pixels) in cross-range, well inside the grid; its
    # 2 m/s along-track speed changes the 5 km/s relative speed negligibly.
    sar_stationary = point_target(test_sar.TARGET_M, [0, 0, 0], 1.0)
    sar_moving = point_target(test_sar.TARGET_M, [2.0, -1.0, 0.0], 1.0)
    fd_overrides = without_sar_target(test_sar.fd_overrides(1.0))
    td_overrides = without_sar_target(test_sar.scene_overrides(1.0))
    fd_config = load_config(test_sar.FD)

    # PD: test_pd's range a quarter sample before sample 40, RCS 2 m^2 and
    # TX loss 2. The stationary target sits 25 deg off the +x axis; the
    # moving one is on +x with its Doppler on bin offset +3.
    radar = test_pd.Radar(test_pd.PD)
    range_m = radar.quarter_sample_early_range(test_pd.RANGE_SAMPLE)
    azimuth_rad = math.radians(25.0)
    pd_stationary = point_target(
        [range_m * math.cos(azimuth_rad), range_m * math.sin(azimuth_rad), 0.0],
        [0, 0, 0],
        test_pd.RCS_M2,
    )
    pd_moving = point_target(
        [range_m, 0, 0], [radar.radial_velocity_for_bin(3), 0, 0], test_pd.RCS_M2
    )
    pd_overrides = (f"models.pd_timing.params.tx_loss={test_pd.TX_LOSS!r}",)
    pd_config = load_config(test_pd.PD)

    def target_capacity(config: dict) -> tuple[str, ...]:
        return (f"models.{point_scene_model(config)}.params.target_capacity={MANY_TARGETS}",)

    return [
        Case(
            "sar-fd-stationary",
            "sar",
            test_sar.FD,
            (sar_stationary,),
            fd_overrides,
        ),
        Case("sar-fd-moving", "sar", test_sar.FD, (sar_moving,), fd_overrides),
        Case(
            "sar-td-stationary",
            "sar",
            test_sar.TD,
            (sar_stationary,),
            td_overrides,
        ),
        Case("sar-td-moving", "sar", test_sar.TD, (sar_moving,), td_overrides),
        Case("pd-stationary", "pd", test_pd.PD, (pd_stationary,), pd_overrides),
        Case("pd-moving", "pd", test_pd.PD, (pd_moving,), pd_overrides),
        Case(
            f"sar-fd-{MANY_TARGETS}-targets",
            "sar",
            test_sar.FD,
            tuple(sar_scene_targets()),
            fd_overrides + work_limit_overrides(fd_config, MANY_TARGETS),
            target_capacity(fd_config),
        ),
        Case(
            f"pd-{MANY_TARGETS}-targets",
            "pd",
            test_pd.PD,
            tuple(pd_scene_targets(radar)),
            pd_overrides + work_limit_overrides(pd_config, MANY_TARGETS),
            target_capacity(pd_config),
        ),
    ]


CASES = build_cases()
SAR_CASES = [case for case in CASES if case.product == "sar"]


def case_overrides(case: Case, scene_model: str) -> list[str]:
    """The case's shared overrides with its targets set on `scene_model`.

    Both runs receive the targets through the same --set text, so both
    scene models parse identical numbers.
    """
    return [*case.overrides, f"models.{scene_model}.params.targets={flow_yaml(case.targets)}"]


# ---------------------------------------------------------------------------
# Runs and readers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def parity_runs(run_pipeline):
    """(baseline, variant) runs of a case, each run once per module.

    A failed run is remembered, so the other checks of that case fail with
    the same runner output instead of starting new runs.
    """
    cache: dict[str, object] = {}

    def get(case: Case):
        if case.name not in cache:
            try:
                baseline = run_pipeline(
                    case.config,
                    f"parity-point-{case.name}",
                    case_overrides(case, point_scene_model(load_config(case.config)))
                    + list(case.baseline_overrides),
                )
                variant = run_pipeline(
                    write_variant(case),
                    f"parity-{case.name}",
                    case_overrides(case, MESH_MODEL),
                )
                cache[case.name] = (baseline, variant)
            except pytest.fail.Exception as error:
                cache[case.name] = error
        result = cache[case.name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


def received_signal(run, case: Case) -> np.ndarray:
    """The receive stage's output, every block in order, as flat complex128.

    SAR: the block writer's block-<n>-signal-data.c64le. PD: the signal
    writer's raw IQ block-0.c64 [channel, pulse, sample].
    """
    if case.product == "pd":
        return run.tensor("block-0.c64").astype(np.complex128)
    blocks = run.blocks("signal-data.c64le")
    assert blocks, f"no block-*-signal-data.c64le in {run.directory}"
    return np.concatenate(blocks).astype(np.complex128)


# ---------------------------------------------------------------------------
# Variant config (host only; runs nothing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_variant_replaces_only_the_scatter_stage(case):
    """The variant differs from the canonical config only at the scatter stage.

    Guards the parity check itself: the canonical config loads without
    YAML-1.1 misreads, every other stage and flow is unchanged, every model
    left is bound, and every override path exists in the variant.
    """
    canonical = load_config(case.config)
    assert not numeric_strings(canonical), numeric_strings(canonical)
    variant = build_variant(canonical, list(case.targets))
    stage_name = point_scatter_stage(canonical)

    expected_stage = copy.deepcopy(canonical["stages"][stage_name])
    expected_stage["models"]["mechanism"] = [MECHANISM_MODEL]
    assert variant["stages"][stage_name] == expected_stage
    assert variant["models"][MECHANISM_MODEL] == {
        "type": COMPLEX_MECHANISM + "points",
        "models": {"scene": MESH_MODEL},
    }
    for name, stage in canonical["stages"].items():
        if name != stage_name:
            assert variant["stages"][name] == stage, name
    truth = f"{stage_name}.truth"
    assert variant["flows"] == [flow for flow in canonical["flows"] if flow[0] != truth]

    point_scene = canonical["models"][point_scene_model(canonical)]["params"]
    mesh = variant["models"][MESH_MODEL]
    assert mesh["params"]["epoch_gps_ns"] == point_scene["epoch_gps_ns"]
    assert mesh["params"]["targets"] == list(case.targets)
    assert set(variant["models"]) == bound_models(variant)
    for name, model in variant["models"].items():
        if name not in (MESH_MODEL, MECHANISM_MODEL):
            assert model == canonical["models"][name], name

    ids = [target["id"] for target in case.targets]
    assert len(set(ids)) == len(ids), "target IDs repeat"
    for override in case_overrides(case, MESH_MODEL):
        section, name = override.split("=", 1)[0].split(".")[:2]
        assert name in variant[section], f"{override} names a missing {section} entry"
    for override in case.baseline_overrides:
        section, name = override.split("=", 1)[0].split(".")[:2]
        assert name in canonical[section], f"{override} names a missing {section} entry"

    text = yaml.dump(variant, Dumper=_ConfigDumper, sort_keys=False)
    assert yaml.load(text, Loader=_ConfigLoader) == variant


# ---------------------------------------------------------------------------
# Parity with the point path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_received_signal_matches_point_path(parity_runs, case):
    """max |variant - baseline| / max |baseline| <= 1e-6 over the whole received signal."""
    baseline_run, variant_run = parity_runs(case)
    baseline = received_signal(baseline_run, case)
    variant = received_signal(variant_run, case)
    assert variant.shape == baseline.shape, (variant.shape, baseline.shape)

    scale = float(np.max(np.abs(baseline)))
    assert scale > 0, f"baseline received signal is all zero in {baseline_run.directory}"
    relative = float(np.max(np.abs(variant - baseline))) / scale
    print(f"{case.name}: received signal max relative difference {relative:.3e}")
    assert relative <= SIGNAL_RTOL, (
        f"{case.name}: received signal max |variant - baseline| / max |baseline| = "
        f"{relative:.3e} > {SIGNAL_RTOL:g} (baseline {baseline_run.directory}, "
        f"variant {variant_run.directory})"
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_processed_peak_at_same_index(parity_runs, case):
    """The SAR image or range-Doppler map peaks at the same index in both runs."""
    baseline_run, variant_run = parity_runs(case)
    baseline = processed_magnitude(baseline_run, case)
    variant = processed_magnitude(variant_run, case)
    assert variant.shape == baseline.shape, (variant.shape, baseline.shape)
    assert baseline.max() > 0, f"baseline product is all zero in {baseline_run.directory}"
    assert peak(variant) == peak(baseline), (
        f"{case.name}: variant peak {peak(variant)} != baseline peak {peak(baseline)}"
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_processed_peak_magnitude_matches(parity_runs, case):
    """|variant peak - baseline peak| / baseline peak <= 1e-6, each at its own peak."""
    baseline_run, variant_run = parity_runs(case)
    baseline = processed_magnitude(baseline_run, case)
    variant = processed_magnitude(variant_run, case)
    baseline_peak = float(baseline[peak(baseline)])
    variant_peak = float(variant[peak(variant)])
    assert baseline_peak > 0, f"baseline product is all zero in {baseline_run.directory}"
    relative = abs(variant_peak - baseline_peak) / baseline_peak
    print(f"{case.name}: processed peak relative difference {relative:.3e}")
    assert relative <= PEAK_RTOL, (
        f"{case.name}: peak {variant_peak:.7e} vs baseline {baseline_peak:.7e}, "
        f"relative difference {relative:.3e} > {PEAK_RTOL:g}"
    )


@pytest.mark.parametrize("case", SAR_CASES, ids=lambda case: case.name)
def test_written_carriers_match_point_path(parity_runs, case):
    """Every carrier tensor the SAR writer records is identical in both runs.

    Rows (entry_pos, velocity, amplitude), labels (instance_id, class_id,
    bounce_order) and the anchor, compared exactly, block by block.
    """
    baseline_run, variant_run = parity_runs(case)
    for field in CARRIER_FIELDS:
        baseline = written_carriers(baseline_run, field)
        variant = written_carriers(variant_run, field)
        assert baseline, f"no carrier {field} written in {baseline_run.directory}"
        assert sorted(variant) == sorted(baseline), (field, sorted(variant), sorted(baseline))
        for name, expected in baseline.items():
            assert variant[name].shape == expected.shape, (
                name,
                variant[name].shape,
                expected.shape,
            )
            differing = int(np.count_nonzero(variant[name] != expected))
            assert differing == 0, (
                f"{case.name}: {name} differs in {differing} of {expected.size} values "
                f"(baseline {baseline_run.directory}, variant {variant_run.directory})"
            )


@pytest.mark.parametrize("case", SAR_CASES, ids=lambda case: case.name)
def test_complex_stage_derives_one_column_per_target(parity_runs, case):
    """No config authors the complex stage's capacity: it derives N = the target count.

    Every written block of the variant records exactly one carrier column per target.
    """
    _, variant_run = parity_runs(case)
    columns = written_columns(variant_run)
    print(f"{case.name}: carrier columns per block {columns}")
    assert columns == [len(case.targets)] * len(columns)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

# The canonical FD config (50 m/s platform, SRP at (0, 1000, 0), TOA support
# +-1 us) with one target at the SRP unless a refusal says otherwise.
REFUSAL_TARGET = point_target([0.0, 1000.0, 0.0], [0, 0, 0], 1.0)
# 200 m beyond the SRP: residual delay 2 * 200 m / c = 1.33 us > TOA2 = 1 us.
OUTSIDE_TOA_TARGET = point_target([0.0, 1200.0, 0.0], [0, 0, 0], 1.0)


def refusal_variant(name: str) -> dict:
    """The FD variant config the stage must refuse, by refusal name."""
    canonical = load_config(test_sar.FD)
    if name == "authored-capacity":
        # The complex stage derives its capacity; even the capacity it would derive is
        # refused when a config authors it.
        variant = build_variant(canonical, [REFUSAL_TARGET])
        variant["stages"][point_scatter_stage(canonical)]["capacity"] = copy.deepcopy(
            AUTHORED_CARRIER_CAPACITY
        )
        return variant
    if name == "negative-rcs":
        return build_variant(canonical, [{**REFUSAL_TARGET, "rcs_sqm": -1.0}])
    if name == "unknown-target-key":
        return build_variant(canonical, [{**REFUSAL_TARGET, "not_a_target_key": 1.0}])
    if name == "method-po":
        # The po mechanism over a target list (with the tile size and polarization po requires).
        variant = build_variant(canonical, [REFUSAL_TARGET])
        set_solver(variant, {"method": "po", "polarization": "hh", "max_tile_m": 0.05})
        return variant
    if name == "outside-toa-support":
        return build_variant(canonical, [OUTSIDE_TOA_TARGET])
    raise ValueError(name)


# Each refusal's message must match, case-insensitively. The runner prints
# "<config path>: <message>", so a field named in either part matches.
REFUSALS = {
    "authored-capacity": r"derives its own capacities",
    "negative-rcs": r"rcs",
    "unknown-target-key": r"unknown|not_a_target_key",
    "method-po": r"method|\bpo\b|unsupported|not supported",
    "outside-toa-support": r"support|toa",
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_complex_stage_refuses(run_refused, name):
    """The complex stage refuses each invalid variant instead of running it."""
    config = write_config(refusal_variant(name), f"parity-refuse-{name}", test_sar.FD)
    code, diagnostics, run = run_refused(config, f"parity-refuse-{name}")
    print(f"{name}: exit {code}: {diagnostics.strip()[-300:]}")
    assert_refused(code, diagnostics, run, REFUSALS[name])


def test_point_path_refuses_target_outside_toa_support(run_refused):
    """Reference for the TOA refusal: the point path rejects the same target as invalid."""
    point = load_config(test_sar.FD)
    point["models"][point_scene_model(point)]["params"]["targets"] = [OUTSIDE_TOA_TARGET]
    config = write_config(point, "parity-refuse-point-outside-toa-support", test_sar.FD)
    code, diagnostics, run = run_refused(config, "parity-refuse-point-outside-toa-support")
    assert_refused(code, diagnostics, run, r"FD point delay lies outside declared support")
