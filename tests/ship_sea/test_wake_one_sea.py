# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-sea rule with a wake layer, in scene_sbr and sea clutter.

The pipelines are the "two seas" pair of scene_sbr (test_sea.py: a wall riding
curf.simulation.platform.seakeeping on an curf.ocean_surface.components sea) and the pair of
curf.sea_clutter.ocean (test_clutter.py: box_a riding seakeeping over the FFT sea), with
curf.wake.vessels models inserted, every wake component off and max_age_s 600 s. The
seakeeping response table looks back only its spin-up (about 74 s here) before the first
pulse, so a wake that read the seakeeping pose over [first - 600 s, last] would be refused:
every accepted wake run also shows that the wake reads the base track (IBaseKinematics).

Variants (sea A: the consumer's sea; sea B: another sea):
- plain-control: consumer on A, hull on A: runs (the reference).
- wake-control: consumer on wake(A), hull on A: runs, carriers and IQ byte-identical to
  plain-control.
- nested-control: consumer on wake(wake(A)), hull on A: runs, byte-identical.
- plain-two-seas: consumer on A, hull on B: refused, as without a wake.
- wake-two-seas: consumer on wake(A), hull on B: refused.
- nested-two-seas: consumer on wake(wake(A)), hull on B: refused; the consumer's root
  provides every field the consumer needs, so only the one-sea rule can refuse it.
- seakeeping-on-wake (scene_sbr only): seakeeping's sea is wake(A): refused, "base sea".

Groups (ctest wake.one_sea.<group>): setup (host only: the premise and every config),
scene_sbr, sea_clutter. Configs and OBJ files land under the wake SAR example's data/output/
wake_one_sea/, runs under .../data/output/physics/.
"""

import re
import sys
from contextlib import contextmanager
from pathlib import Path

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import pytest
import yaml
from conftest import Run, _runner_and_plugins

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import sea_cases as sea_tests  # noqa: E402
import test_clutter as clutter_tests  # noqa: E402
import test_seakeeping as seakeeping_tests  # noqa: E402

ROOT = curf_pipeline.ROOT
OUTPUT = Path("examples/simulation/scenarios/maritime/wake-sar/data/output")
CONFIG_DIRECTORY = OUTPUT / "wake_one_sea" / "configs"
MESH_DIRECTORY = OUTPUT / "wake_one_sea" / "meshes"

WAKE = "curf.wake.vessels"
SEAKEEPING = "curf.simulation.platform.seakeeping"
WAKE_INNER, WAKE_OUTER = "vessel_wake", "vessel_wake_outer"
COMPONENTS_OFF = {"kelvin": False, "film": False, "bubbles": False, "foam": False}

# ---------------------------------------------------------------------------
# Frozen values
# ---------------------------------------------------------------------------

MAX_AGE_S = 600.0  # the wakes' history cap: far beyond the seakeeping table's look-back
FOAM_VOID_FRACTION = 0.5  # scene_sbr surface_patch.foam_void_fraction over a wake (any valid value)
SPINUP_MARGIN_S = 60.0  # the premise: look-back + margin < MAX_AGE_S
SEAKEEPING_STEP_S = 0.05  # seakeeping's default step_s
REFUSAL_EXIT = (1, 2)
ONE_SEA_PATTERN = sea_tests.build_refusals()["two-seas"][1]  # the "two seas" refusal
BASE_SEA_PATTERN = r"base sea"  # seakeeping's refusal of a wake as its sea
TENSOR_PATTERNS = clutter_tests.TENSOR_PATTERNS  # block-*-carrier-*le, block-*-signal-*le

ACCEPTED = ("wake-control", "nested-control")
REFUSED = {
    "plain-two-seas": ONE_SEA_PATTERN,
    "wake-two-seas": ONE_SEA_PATTERN,
    "nested-two-seas": ONE_SEA_PATTERN,
}
SCENE_ONLY_REFUSED = {"seakeeping-on-wake": BASE_SEA_PATTERN}


class Consumer:
    """One consumer's builders (sea_cases.py or test_clutter.py) and model names."""

    def __init__(self, name, module, model, sea_slot, hull_slot, control, two_seas):
        self.name = name
        self.module = module
        self.model = model
        self.sea_slot = sea_slot  # the consumer's slot for its sea
        self.hull_slot = hull_slot
        self.control = control  # the case with the hull on the consumer's sea
        self.two_seas = two_seas  # the case with the hull on sea B
        self.sea_a = module.SEA_MODEL


CONSUMERS = {
    "scene_sbr": Consumer(
        "scene_sbr",
        sea_tests,
        cs.MECHANISM_MODEL,
        "surface",
        "meshes",
        sea_tests.build_runs()["two-seas-control"],
        sea_tests.build_refusals()["two-seas"][0],
    ),
    "sea_clutter": Consumer(
        "sea_clutter",
        clutter_tests,
        clutter_tests.CLUTTER_MODEL,
        "sea",
        "hulls",
        clutter_tests.RUNS["seakeeping-control"],
        clutter_tests.REFUSALS["two-seas"][0],
    ),
}


@contextmanager
def wake_meshes():
    """Write the builders' OBJ files under this example's data/output while building."""
    saved = sea_tests.MESH_DIRECTORY, clutter_tests.MESH_DIRECTORY
    sea_tests.MESH_DIRECTORY = clutter_tests.MESH_DIRECTORY = MESH_DIRECTORY
    try:
        yield
    finally:
        sea_tests.MESH_DIRECTORY, clutter_tests.MESH_DIRECTORY = saved


def wake_model(sea: str, vessels=()) -> dict:
    """curf.wake.vessels over `sea`, every component off, max_age_s 600 s."""
    model = {
        "type": WAKE,
        "models": {"sea": sea, "timeline": "timing"},
        "params": {"components": dict(COMPONENTS_OFF), "max_age_s": MAX_AGE_S},
    }
    if vessels:
        model["models"]["vessels"] = list(vessels)
    return model


def seakeeping_names(config: dict) -> list:
    """The names of the config's seakeeping models."""
    return [n for n, m in config["models"].items() if m.get("type") == SEAKEEPING]


def build(consumer: Consumer, variant: str) -> dict:
    """The pipeline config of one variant."""
    two_seas = ("plain-two-seas", "wake-two-seas", "nested-two-seas")
    case = consumer.two_seas if variant in two_seas else consumer.control
    with wake_meshes():
        config = consumer.module.build_config(case)
    models = config["models"]
    slots = models[consumer.model]["models"]
    hulls = list(slots[consumer.hull_slot])
    if variant in ("wake-control", "wake-two-seas"):
        models[WAKE_INNER] = wake_model(consumer.sea_a, hulls)
        slots[consumer.sea_slot] = WAKE_INNER
    elif variant in ("nested-control", "nested-two-seas"):
        models[WAKE_INNER] = wake_model(consumer.sea_a, hulls)
        models[WAKE_OUTER] = wake_model(WAKE_INNER)
        slots[consumer.sea_slot] = WAKE_OUTER
    elif variant == "seakeeping-on-wake":
        models[WAKE_INNER] = wake_model(consumer.sea_a)
        for name in seakeeping_names(config):
            models[name]["models"]["sea"] = WAKE_INNER
    else:
        assert variant in ("plain-control", "plain-two-seas"), variant
    if consumer.name == "scene_sbr" and slots[consumer.sea_slot] in (WAKE_INNER, WAKE_OUTER):
        # A wake reports its film, bubble and foam bits statically, so scene_sbr over a wake
        # needs the foam's void fraction; with every component off the fields are 0 and the
        # value changes nothing.
        params = models[consumer.model].setdefault("params", {})
        params.setdefault("surface_patch", {})["foam_void_fraction"] = FOAM_VOID_FRACTION
    return config


def root_of(config: dict, name: str) -> str:
    """The configured root sea of a model name: follows wake `sea` slots."""
    while config["models"][name]["type"] == WAKE:
        name = config["models"][name]["models"]["sea"]
    return name


def write_config(config: dict, name: str) -> str:
    """Write a config under data/output/wake_one_sea/configs; return its repository path."""
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Generated by test_wake_one_sea.py from the scene_sbr and sea-clutter builders; "
        "do not edit.\n"
    )
    body = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False, default_flow_style=False)
    (ROOT / path).write_text(header + body)
    return str(path)


@pytest.fixture(scope="module")
def runs(run_pipeline):
    """(consumer, variant) -> Run; each once per module, a failure remembered and repeated."""
    cache: dict = {}

    def get(consumer: str, variant: str):
        key = (consumer, variant)
        if key not in cache:
            name = f"wake-one-sea-{consumer}-{variant}"
            try:
                config = write_config(build(CONSUMERS[consumer], variant), name)
                cache[key] = run_pipeline(config, name)
            except pytest.fail.Exception as error:
                cache[key] = error
        result = cache[key]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


@pytest.fixture(scope="module")
def refused():
    """Run a refused variant; return (exit code, stderr, Run)."""
    runner, plugins = _runner_and_plugins()

    def execute(consumer: str, variant: str):
        name = f"wake-one-sea-{consumer}-refused-{variant}"
        config = ROOT / write_config(build(CONSUMERS[consumer], variant), name)
        out = curf_pipeline.fresh_directory(config, "physics", name)
        code = curf_pipeline.run(runner, plugins, config, out)
        return code, (out / "stderr.log").read_text(), Run(out)

    return execute


# ===========================================================================
# setup (host only)
# ===========================================================================


def test_setup_seakeeping_lookback_premise():
    """The wakes' max_age_s reaches far beyond the seakeeping table's look-back.

    The table starts its spin-up (plus two steps) before the first pulse, so only the base
    track can cover the wake span.
    """
    hull = seakeeping_tests.hull("wigley_full")
    spinup = max(5.0, 1.1 / min(hull.damping)) * max(hull.periods_s) + 2 * SEAKEEPING_STEP_S
    print(f"seakeeping look-back {spinup:.3f} s, max_age_s {MAX_AGE_S} s")
    assert spinup + SPINUP_MARGIN_S < MAX_AGE_S


@pytest.mark.parametrize("consumer", sorted(CONSUMERS))
def test_setup_configs(consumer):
    """Every variant builds, and the roots of the two seas agree exactly when accepted.

    The roots are those of the consumer's sea and of the hull's seakeeping sea.
    """
    c = CONSUMERS[consumer]
    variants = ["plain-control", *ACCEPTED, *REFUSED]
    if consumer == "scene_sbr":
        variants += list(SCENE_ONLY_REFUSED)
    for variant in variants:
        config = build(c, variant)
        models = config["models"]
        keepers = seakeeping_names(config)
        assert len(keepers) == 1, (variant, keepers)
        consumer_root = root_of(config, models[c.model]["models"][c.sea_slot])
        hull_sea = models[keepers[0]]["models"]["sea"]
        for name, model in models.items():
            if model["type"] == WAKE:
                assert model["params"]["components"] == COMPONENTS_OFF, (variant, name)
                assert model["params"]["max_age_s"] == MAX_AGE_S, (variant, name)
                assert model["models"]["timeline"] == "timing", (variant, name)
        if variant == "seakeeping-on-wake":
            assert models[hull_sea]["type"] == WAKE and root_of(config, hull_sea) == consumer_root
            continue
        same_root = consumer_root == root_of(config, hull_sea)
        assert same_root == (variant in ("plain-control", *ACCEPTED)), variant
        if variant != "plain-control" and variant != "plain-two-seas":
            assert models[c.model]["models"][c.sea_slot] in (WAKE_INNER, WAKE_OUTER), variant
            vessels = models[WAKE_INNER]["models"].get("vessels", [])
            assert vessels == models[c.model]["models"][c.hull_slot], variant


# ===========================================================================
# scene_sbr and sea clutter
# ===========================================================================


def check_accepted(runs, consumer: str, variant: str):
    """The variant runs, and its carriers and IQ equal plain-control byte for byte."""
    reference = runs(consumer, "plain-control")
    run = runs(consumer, variant)
    clutter_tests.assert_byte_identical(reference, run, f"{consumer} {variant}", TENSOR_PATTERNS)


def check_refused(refused, consumer: str, variant: str, pattern: str):
    """The variant exits 1 or 2, stderr matches the pattern, and no signal is written."""
    code, stderr, run = refused(consumer, variant)
    print(f"{consumer} {variant}: exit {code}: {stderr.strip()[-400:]}")
    assert code in REFUSAL_EXIT, f"{consumer} {variant}: exit {code}\n{stderr[-1500:]}"
    assert re.search(pattern, stderr, re.IGNORECASE), stderr[-2000:]
    assert not run.files("block-*-signal-*")


@pytest.mark.parametrize("variant", ACCEPTED)
def test_scene_sbr_accepted_byte_identical(runs, variant):
    """Wake(A) and wake(wake(A)) with the hull on A run, byte-identical to A."""
    check_accepted(runs, "scene_sbr", variant)


@pytest.mark.parametrize("variant", sorted({**REFUSED, **SCENE_ONLY_REFUSED}))
def test_scene_sbr_refused(refused, variant):
    """A hull on another root sea, and seakeeping on a wake, are refused."""
    check_refused(refused, "scene_sbr", variant, {**REFUSED, **SCENE_ONLY_REFUSED}[variant])


@pytest.mark.parametrize("variant", ACCEPTED)
def test_sea_clutter_accepted_byte_identical(runs, variant):
    """Wake(A) and wake(wake(A)) with the hull on A in sea clutter, byte-identical to A."""
    check_accepted(runs, "sea_clutter", variant)


@pytest.mark.parametrize("variant", sorted(REFUSED))
def test_sea_clutter_refused(refused, variant):
    """A hull on another root sea is refused in sea clutter."""
    check_refused(refused, "sea_clutter", variant, REFUSED[variant])
