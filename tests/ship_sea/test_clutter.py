# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sea clutter consistent with hulls (masking and shadowing by curf.sea_clutter.ocean).

The checks are listed below. Every case is the PD pipeline of pd-polarized.yaml with polarized
isotropic V/V antennas (unit gain), a stationary radar 2 km from the scene origin at 30 deg
grazing (toward -y), X band 9.65 GHz, and the scatter stage bound to curf.sea_clutter.ocean
over an almost flat FFT sea (Hs 1 mm, choppiness 0, U10 10 m/s from the wind override), 1 m
patches. Hulls are closed solids written here as OBJ files (boundaries of filled grid cells,
closed by construction) bound through the clutter's `hulls` slot, each an
curf.complex_scene.mesh with its own curf.simulation.platform.linear kinematics. Every run
is planned: execution.memory_plan holds the case's TX rows per block, so the planner keeps the
authored block size.

The expected classification of every patch at every TX row (clutter_reference.py) is exact FP64
geometry: inside a hull's solid at its pose (masked), else the segment to the radar meets a hull
(shadowed), else clear; a patch whose class changes when every hull grows or shrinks by 5 cm is
ambiguous and accepts either outcome (none occurs in these cases; setup guards it). The no-hull
run of the same case is the reference for every clear patch, bit for bit.

Checks (names are the ctest groups ship_sea.clutter.<group>):
- setup: host only. Closure of every hull, the scene footprints, the masked set against the
  waterplane footprint, the shadow length against h / tan(psi), no ambiguous patch, the
  breaker premise, every config. Runs nothing.
- masking: three hulls (a box and an L-shaped hull straddling the waterline, a submerged
  box): every carrier of a masked patch is exactly 0; the masked set is the waterplane footprint.
- shadowing: the shadowed set behind the box and the L hull is exactly 0; every clear patch
  (the L hull's notch and the water over the submerged box included) is bitwise the no-hull run.
- moving: a box translating at 4 m/s: masks and shadows follow its pose at every row.
- breaking: breakers of masked or shadowed patches vanish, the others are kept bitwise.
- nohulls: a hull that touches no patch leaves every carrier and the IQ byte-identical.
- refusals: an open hull; a hull riding a different sea, with its control; a hull
  slot bound to a model that is not a mesh.
- determinism: repeats byte-identical; 4 and 8 rows per block equal 2.
- diagnostics: off writes nothing; on reports the analytic masked and shadowed counts and
  changes nothing.

Runs land under the ship–sea SAR example's data/output/physics/clutter-*, configs and OBJ files
under .../data/output/clutter/.
"""

import copy
import json
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import test_kinematics as km
import yaml
from conftest import _runner_and_plugins
from test_diagonal_carriers import V

# This directory's modules (the reference and the other tests' helpers), under any import mode.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import clutter_reference as ref  # noqa: E402
import sea_cases as sea_tests  # noqa: E402
import sea_reference as sea_ref  # noqa: E402

ROOT = curf_pipeline.ROOT
OUTPUT = Path("examples/simulation/scenarios/maritime/ship-sea-sar/data/output")
CONFIG_DIRECTORY = OUTPUT / "clutter" / "configs"
MESH_DIRECTORY = OUTPUT / "clutter" / "meshes"

CLUTTER = "curf.sea_clutter.ocean"
MESH = "curf.complex_scene.mesh"
FFT_SEA = "curf.ocean_surface.sea"
SEAKEEPING = "curf.simulation.platform.seakeeping"
EPOCH_NS = km.EPOCH_NS
C = 299792458.0
SEA_MODEL, SEA_MODEL_B, CLUTTER_MODEL = "clutter_sea", "clutter_sea_b", "clutter_mechanism"
DIAGNOSTICS_LINE = "sea_clutter ocean diagnostics "

# ---------------------------------------------------------------------------
# Frozen values and tolerances
# ---------------------------------------------------------------------------

CARRIER_HZ = 9.65e9  # X band; the clutter's frequency_hz and the timeline's carrier
SPACING_M = 1.0  # patch_spacing_m
WIND_MPS = 10.0  # the sea's wind override (q_T 4.63 %)
HS_M = 1e-3  # the sea's Hs override: sigma_eta 0.25 mm, so the patches lie at z = 0 +- 2 mm
BAND_M = ref.BAND_M  # masking, shadowing, moving: classification band (hull grown / shrunk by 5 cm)
POSITION_PREMISE_M = 0.01  # specular carrier of the no-hull run at its grid center, z = 0
RADAR_PREMISE_M = 1e-6  # written TxPos against the configured radar
BREAKER_DRIFT_M = ref.BREAKER_DRIFT_M  # breaking: a breaker lies within 2.5 m of its patch center
REFUSAL_EXIT = (1, 2)
CLOSED_PATTERN = r"open[ _-]?edge|not closed|closed"
TWO_SEAS_PATTERN = sea_tests.build_refusals()["two-seas"][1]

# ---------------------------------------------------------------------------
# Hulls (mesh frame: waterline z = 0; scene pose x -> p(t) + R (x - c))
# ---------------------------------------------------------------------------

HULLS = ref.HULLS
STATIC_REGION = ref.STATIC_REGION
BREAKING_REGION = ref.BREAKING_REGION
RADAR_M = ref.RADAR_M
STATIC_TIMES = ref.STATIC_TIMES
MOVING_TIMES = ref.MOVING_TIMES
BREAKING_TIMES = ref.BREAKING_TIMES


def write_obj(hull: ref.Hull) -> str:
    """The hull's mesh-frame triangles as an OBJ with welded vertices; absolute path."""
    path = ROOT / MESH_DIRECTORY / f"{hull.name}.obj"
    path.parent.mkdir(parents=True, exist_ok=True)
    index: dict[tuple, int] = {}
    faces = []
    for triangle in hull.triangles():
        faces.append([index.setdefault(tuple(map(float, v)), len(index)) + 1 for v in triangle])
    lines = [f"# Generated by test_clutter.py ({hull.name}); do not edit."]
    lines += ["v " + " ".join(repr(c) for c in vertex) for vertex in index]
    lines += [f"f {a} {b} {c}" for a, b, c in faces]
    text = "\n".join(lines) + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return str(path)


# ---------------------------------------------------------------------------
# Seas
# ---------------------------------------------------------------------------


def fft_sea() -> dict:
    """The clutter's sea: the FFT sea, almost flat (Hs 1 mm, choppiness 0), U10 10 m/s."""
    return {
        "type": FFT_SEA,
        "params": {
            "epoch_gps_ns": EPOCH_NS,
            "seed": 7,
            "sea_state": 3,
            "direction_deg": 90.0,
            "current_mps": [0.0, 0.0],
            "choppiness": 0.0,
            "mean_level_m": 0.0,
            "overrides": {"hs_m": HS_M, "wind_speed_mps": WIND_MPS},
            "region": {"center_m": [7.0, 5.0], "extent_m": [64.0, 64.0], "spacing_m": 0.25},
            "cascade": [],
            "second_order": {"enabled": False, "rank": 8},
        },
    }


def second_sea() -> dict:
    """A different sea (one regular wave) for a hull's seakeeping."""
    return sea_tests.components_model([sea_tests.REGULAR])


# ---------------------------------------------------------------------------
# Cases and configs
# ---------------------------------------------------------------------------


@dataclass
class Case:
    """One pipeline run of the clutter mechanism."""

    hulls: tuple  # HULLS keys bound through `hulls`; () binds no `hulls` slot
    region: ref.Region
    times: tuple
    tx_per_block: int = 2
    breaking: bool = False
    diagnostics: bool | None = None
    seakeeping_sea: str | None = (
        None  # the first hull rides curf.simulation.platform.seakeeping here
    )
    hull_slot: tuple | None = None  # refusals: raw model names for `hulls` (a non-mesh refusal)
    second_sea: bool = False
    extra: dict = field(default_factory=dict)

    def rows(self) -> int:
        """TX rows of the case."""
        return len(self.times)


def polarized_isotropic(polarization) -> dict:
    """A unit-gain isotropic antenna with the given polarization."""
    return {
        "type": "curf.simulation.antenna.polarized",
        "params": {
            "family": "isotropic",
            "power_gain": 1,
            "polarization": copy.deepcopy(polarization.document),
        },
    }


def hull_models(case: Case, models: dict) -> list[str]:
    """Add each hull's mesh and kinematics models; return the mesh model names."""
    names = []
    for index, key in enumerate(case.hulls):
        hull = HULLS[key]
        mesh, motion = f"hull_{hull.name}", f"hull_{hull.name}_motion"
        params = {
            "epoch_gps_ns": EPOCH_NS,
            "mesh": {"obj": write_obj(hull), "id": hull.mesh_id},
            "body": {"rotation_center_m": [float(v) for v in hull.rotation_center_m]},
        }
        if case.seakeeping_sea is not None and index == 0:
            ship = sea_tests.seakeeping_ship()
            params["body"] = {"rotation_center_m": [float(v) for v in ship.hull.cg_m]}
            models[motion] = {
                "type": SEAKEEPING,
                "models": {
                    "base": f"{motion}_base",
                    "sea": case.seakeeping_sea,
                    "timeline": "timing",
                },
                "params": ship.params(501, None),
            }
            models[f"{motion}_base"] = ship.base_model(1501)
        else:
            models[motion] = {
                "type": "curf.simulation.platform.linear",
                "params": {
                    "entity_id": 401 + index,
                    "reference_epoch_gps_ns": EPOCH_NS,
                    "position_m": [float(v) for v in hull.position_m],
                    "velocity_m_s": [float(v) for v in hull.velocity_m_s],
                    "attitude": [float(v) for v in hull.attitude()],
                },
            }
        models[mesh] = {"type": MESH, "models": {"kinematics": [motion]}, "params": params}
        names.append(mesh)
    return names


def build_config(case: Case) -> dict:
    """pd-polarized with V/V isotropic antennas, a static radar and the clutter over the case."""
    config = cs.load_config(km.POLARIZED)
    models = config["models"]
    for key in ("scene", "rcs", "points"):
        del models[key]
    timing = models["timing"]["params"]
    timing["pulse_times_s"] = [float(t) for t in case.times]
    timing["transmission_ids"] = [7_000_000_001 + 11 * k for k in range(case.rows())]
    timing["carrier_hz"] = CARRIER_HZ
    timing["sample_count"] = 256
    timing["axis0"] = 2.0 * (ref.SLANT_RANGE_M - 200.0) / C
    timing["nominal_rx_jones"] = V.nominal()
    models["platform"] = {
        "type": "curf.simulation.platform.linear",
        "params": {
            "entity_id": 7,
            "reference_epoch_gps_ns": EPOCH_NS,
            "position_m": [float(v) for v in RADAR_M],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "attitude": [1.0, 0.0, 0.0, 0.0],
        },
    }
    models["tx_pattern"] = polarized_isotropic(V)
    models["rx_pattern"] = polarized_isotropic(V)
    models[SEA_MODEL] = fft_sea()
    if case.second_sea:
        models[SEA_MODEL_B] = second_sea()
    slots = {"sea": SEA_MODEL}
    names = hull_models(case, models)
    if case.hull_slot is not None:
        names = list(case.hull_slot)
    if names:
        slots["hulls"] = names
    params = {
        "seed": 3,
        "region": {
            "origin_m": [float(v) for v in case.region.origin_m],
            "extent_m": [float(v) for v in case.region.extent_m],
        },
        "patch_spacing_m": SPACING_M,
        "frequency_hz": CARRIER_HZ,
        "components": {
            "bragg": True,
            "specular": True,
            "breaking": bool(case.breaking),
            "modulation": True,
            "speckle": True,
        },
        "max_block_rows": 8,
        "sea_time_step_s": 0.0,
    }
    if case.diagnostics is not None:
        params["diagnostics"] = bool(case.diagnostics)
    params.update(copy.deepcopy(case.extra))
    models[CLUTTER_MODEL] = {"type": CLUTTER, "models": slots, "params": params}
    config["stages"]["scatter"]["models"]["mechanism"] = [CLUTTER_MODEL]
    execution = config["execution"]
    template = execution["blocks"][0]
    assert case.rows() % case.tx_per_block == 0
    execution["blocks"] = [
        {
            **template,
            "block_index": b,
            "window_begin": b * case.tx_per_block,
            "window_count": case.tx_per_block,
            "epoch_gps_ns": EPOCH_NS,
        }
        for b in range(case.rows() // case.tx_per_block)
    ]
    # A memory plan of the authored block size: the block-size cases keep their blocks.
    execution["memory_plan"] = {
        "pulses_per_block": case.tx_per_block,
        "maximum_windows": case.tx_per_block,
    }
    limits = execution["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], 1 << 20)
    limits["max_paths"] = max(limits["max_paths"], 1 << 20)
    limits["max_bytes"] = max(limits["max_bytes"], 1 << 30)
    execution["device_budget_bytes"] = max(execution["device_budget_bytes"], 4 << 30)
    for budget in ("pinned_budget_bytes", "host_budget_bytes"):
        execution[budget] = max(execution[budget], 256 << 20)
    bound = cs.bound_models(config)
    config["models"] = {name: model for name, model in config["models"].items() if name in bound}
    return config


def write_config(config: dict, name: str) -> str:
    """Write a config under the example's data/output/clutter/configs; repository-relative path."""
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by test_clutter.py from pd-polarized.yaml; do not edit.\n"
    body = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False, default_flow_style=False)
    (ROOT / path).write_text(header + body)
    return str(path)


def build_runs() -> dict:
    """name -> Case of every pipeline run."""
    static = Case((), STATIC_REGION, STATIC_TIMES)
    moving = Case((), STATIC_REGION, MOVING_TIMES)
    breaking = Case((), BREAKING_REGION, BREAKING_TIMES, tx_per_block=4, breaking=True)
    hulls = ("box_a", "l_b", "submerged_c")
    return {
        "static-nohull": static,
        "static-hulls": replace(static, hulls=hulls),
        "static-hulls-repeat": replace(static, hulls=hulls),
        "static-hulls-diagnostics": replace(static, hulls=hulls, diagnostics=True),
        "static-far": replace(static, hulls=("far_f",)),
        "moving-nohull": moving,
        "moving-hulls": replace(moving, hulls=("moving_a",)),
        "moving-hulls-repeat": replace(moving, hulls=("moving_a",)),
        "moving-hulls-tx4": replace(moving, hulls=("moving_a",), tx_per_block=4),
        "moving-hulls-tx8": replace(moving, hulls=("moving_a",), tx_per_block=8),
        "moving-hulls-diagnostics": replace(moving, hulls=("moving_a",), diagnostics=True),
        "breaking-nohull": breaking,
        "breaking-hulls": replace(breaking, hulls=("big_d",)),
        "seakeeping-control": replace(static, hulls=("box_a",), seakeeping_sea=SEA_MODEL),
    }


def build_refusals() -> dict:
    """name -> (Case, stderr pattern or None)."""
    static = Case((), STATIC_REGION, STATIC_TIMES)
    return {
        "open-hull": (replace(static, hulls=("open_a",)), CLOSED_PATTERN),
        "two-seas": (
            replace(static, hulls=("box_a",), seakeeping_sea=SEA_MODEL_B, second_sea=True),
            TWO_SEAS_PATTERN,
        ),
        "not-a-mesh": (replace(static, hull_slot=("platform",)), None),
    }


RUNS = build_runs()
REFUSALS = build_refusals()


def expected_states(case: Case) -> np.ndarray:
    """[T, N] patch classes (ref.CLEAR, MASKED, SHADOWED, AMBIGUOUS) of a case's rows."""
    return ref.classify_case([HULLS[k] for k in case.hulls], case.region, case.times)


@pytest.fixture(scope="module")
def runs(run_pipeline):
    """name -> Run; each RUNS case once per module, a failure remembered and repeated."""
    cache: dict[str, object] = {}

    def get(name: str):
        if name not in cache:
            try:
                config = write_config(build_config(RUNS[name]), f"clutter-{name}")
                cache[name] = run_pipeline(config, f"clutter-{name}")
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


@pytest.fixture(scope="module")
def refused():
    """Run a REFUSALS case; return (exit code, stderr)."""
    runner, plugins = _runner_and_plugins()

    def execute(name: str):
        case, _ = REFUSALS[name]
        config = ROOT / write_config(build_config(case), f"clutter-refused-{name}")
        out = curf_pipeline.fresh_directory(config, "physics", f"clutter-refused-{name}")
        code = curf_pipeline.run(runner, plugins, config, out)
        return code, (out / "stderr.log").read_text()

    return execute


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


@dataclass
class Rows:
    """Every written TX row of a run: the radar and the carriers [T, C] (scene frame)."""

    tx_m: np.ndarray  # [T, 3]
    raw: np.ndarray  # [T, C] the written complex64 amplitude
    position_m: np.ndarray  # [T, C, 3] anchor + entry_pos, FP64
    velocity_mps: np.ndarray  # [T, C, 3] as written

    @property
    def columns(self) -> int:
        """Carrier columns C."""
        return self.raw.shape[1]

    def bits(self) -> np.ndarray:
        """[T, C] the amplitude's 64 bits (bitwise comparisons; -0 differs from +0)."""
        return np.ascontiguousarray(self.raw).view(np.uint64)


def read_rows(run) -> Rows:
    """Every written TX row of a run, blocks concatenated."""
    parts = {k: [] for k in ("tx", "raw", "pos", "vel")}
    for block in cs.written_blocks(run):

        def field_(name, record="carrier", block=block):
            return cs.written_carrier_field(run, block, name, record)

        raw = field_("amplitude")[..., 0].astype(np.complex64)
        rows, columns = raw.shape
        parts["tx"].append(np.asarray(field_("tx_TxPos", "pulse"), dtype=np.float64))
        parts["raw"].append(raw)
        position = np.asarray(field_("entry_pos"), dtype=np.float64) + np.asarray(
            field_("anchor"), dtype=np.float64
        )
        parts["pos"].append(position.reshape(rows, columns, 3))
        parts["vel"].append(np.asarray(field_("velocity")).reshape(rows, columns, 3))
    return Rows(*(np.concatenate(parts[k]) for k in ("tx", "raw", "pos", "vel")))


def patch_view(rows: Rows, region: ref.Region):
    """(raw [T, N, 3], bits [T, N, 3], position [T, N, 3, 3], velocity) of the patch carriers.

    Carrier 3p + j (j = 0 Bragg toward, 1 away, 2 specular) of patch p; the breaker pool
    follows at 3N.
    """
    n = region.patches
    assert rows.columns >= 3 * n, f"{rows.columns} columns, fewer than 3 x {n} patches"
    t = rows.raw.shape[0]
    raw = rows.raw[:, : 3 * n].reshape(t, n, 3)
    bits = rows.bits()[:, : 3 * n].reshape(t, n, 3)
    position = rows.position_m[:, : 3 * n].reshape(t, n, 3, 3)
    velocity = rows.velocity_mps[:, : 3 * n].reshape(t, n, 3, 3)
    return raw, bits, position, velocity


def raw_iq(run) -> np.ndarray:
    """The received signal of every block, concatenated."""
    blocks = run.blocks("signal-data.c64le")
    assert blocks, f"no signal in {run.directory}"
    return np.concatenate(blocks)


TENSOR_PATTERNS = ("block-*-carrier-*le", "block-*-signal-*le")


def tensor_files(run, patterns=TENSOR_PATTERNS) -> dict:
    """File name -> path of the written carrier and signal tensors."""
    found = {}
    for pattern in patterns:
        for path in run.files(pattern):
            found[path.name] = path
    return found


def assert_byte_identical(a, b, label: str, patterns=TENSOR_PATTERNS):
    """Runs a and b wrote the same carrier and signal tensor files with the same bytes."""
    files_a, files_b = tensor_files(a, patterns), tensor_files(b, patterns)
    assert files_a and sorted(files_a) == sorted(files_b), (
        f"{label}: written files differ: {sorted(set(files_a) ^ set(files_b))}"
    )
    differ = [n for n in sorted(files_a) if files_a[n].read_bytes() != files_b[n].read_bytes()]
    assert not differ, f"{label}: {len(differ)} files differ: {differ[:6]}"


# ---------------------------------------------------------------------------
# The per-patch comparison (masking, shadowing, moving, breaking)
# ---------------------------------------------------------------------------


@dataclass
class Comparison:
    """A hull run against its no-hull run, per (row, patch), by the expected class."""

    states: np.ndarray  # [T, N]
    zero: np.ndarray  # [T, N] every carrier of the patch is exactly 0 in the hull run
    identical: np.ndarray  # [T, N] amplitude bits, position and velocity equal the no-hull run
    reference_lit: np.ndarray  # [T, N] some carrier of the patch is nonzero in the no-hull run
    finite: np.ndarray  # [T, N] the hull run's positions and velocities are finite

    def where(self, state: int) -> np.ndarray:
        """[T, N] patch-rows of the expected class."""
        return self.states == state

    def summary(self, label: str) -> str:
        """Counts of each expected class."""
        counts = {name: int(np.count_nonzero(self.states == s)) for s, name in ref.NAMES.items()}
        return f"{label}: patch-rows {counts}"


def compare(case: Case, reference: Rows, hulls: Rows) -> Comparison:
    """Compare a hull run with its no-hull run patch by patch."""
    assert reference.columns == hulls.columns, (
        f"the hulls changed the column count: {reference.columns} -> {hulls.columns}"
    )
    assert reference.raw.shape[0] == hulls.raw.shape[0] == case.rows()
    for rows in (reference, hulls):
        error = float(np.max(np.abs(rows.tx_m - RADAR_M[None, :])))
        assert error <= RADAR_PREMISE_M, f"written TxPos {error:.2e} m from the configured radar"
    states = expected_states(case)
    raw_r, bits_r, pos_r, vel_r = patch_view(reference, case.region)
    raw_h, bits_h, pos_h, vel_h = patch_view(hulls, case.region)
    zero = np.all(raw_h == 0, axis=2)
    identical = (
        np.all(bits_h == bits_r, axis=2)
        & np.all(pos_h == pos_r, axis=(2, 3))
        & np.all(
            np.ascontiguousarray(vel_h).view(np.uint32)
            == np.ascontiguousarray(vel_r).view(np.uint32),
            axis=(2, 3),
        )
    )
    reference_lit = np.any(raw_r != 0, axis=2)
    finite = np.all(np.isfinite(pos_h), axis=(2, 3)) & np.all(np.isfinite(vel_h), axis=(2, 3))
    return Comparison(states, zero, identical, reference_lit, finite)


def assert_surface_premise(case: Case, reference: Rows) -> None:
    """Premise: the no-hull run's specular carriers sit at their grid centers, z = 0 (+-1 cm).

    So the patch test points are the analytic ones the classification uses.
    """
    _, _, position, _ = patch_view(reference, case.region)
    specular = position[:, :, 2, :]
    centers = case.region.centers()
    horizontal = float(np.max(np.abs(specular[..., :2] - centers[None, :, :])))
    vertical = float(np.max(np.abs(specular[..., 2])))
    print(
        f"premise: specular carriers {horizontal:.2e} m from their centers, |z| <= {vertical:.2e}"
    )
    assert horizontal <= POSITION_PREMISE_M and vertical <= POSITION_PREMISE_M


def assert_zeroed(comparison: Comparison, state: int, label: str) -> None:
    """Every carrier of every patch-row of the class is exactly 0 (and lit without hulls)."""
    where = comparison.where(state)
    assert np.any(where), f"{label}: no {ref.NAMES[state]} patch-row expected"
    vacuous = where & ~comparison.reference_lit
    assert not np.any(vacuous), (
        f"{label}: {np.count_nonzero(vacuous)} {ref.NAMES[state]} patch-rows are dark without hulls"
    )
    wrong = where & ~comparison.zero
    assert not np.any(wrong), (
        f"{label}: {np.count_nonzero(wrong)} of {np.count_nonzero(where)} {ref.NAMES[state]} "
        f"patch-rows carry energy; first (row, patch) {np.argwhere(wrong)[:5].tolist()}"
    )
    infinite = where & ~comparison.finite
    assert not np.any(infinite), f"{label}: nonfinite positions of zeroed carriers"
    print(f"{label}: {np.count_nonzero(where)} {ref.NAMES[state]} patch-rows, all exactly 0")


def assert_clear_identical(comparison: Comparison, label: str) -> None:
    """Clear patch-rows equal the no-hull run; ambiguous ones are zero or equal."""
    clear = comparison.where(ref.CLEAR)
    assert np.any(clear)
    wrong = clear & ~comparison.identical
    assert not np.any(wrong), (
        f"{label}: {np.count_nonzero(wrong)} of {np.count_nonzero(clear)} clear patch-rows differ "
        f"from the no-hull run; first (row, patch) {np.argwhere(wrong)[:5].tolist()}"
    )
    ambiguous = comparison.where(ref.AMBIGUOUS)
    bad = ambiguous & ~(comparison.zero | comparison.identical)
    assert not np.any(bad), f"{label}: {np.count_nonzero(bad)} ambiguous patch-rows are neither"
    print(f"{label}: {np.count_nonzero(clear)} clear patch-rows bitwise equal to the no-hull run")


def assert_pool_identical(case: Case, reference: Rows, hulls: Rows, label: str) -> None:
    """Breaking off: the pool columns (if any) equal the no-hull run bitwise."""
    start = 3 * case.region.patches
    assert np.array_equal(reference.bits()[:, start:], hulls.bits()[:, start:]), label


# ===========================================================================
# setup (host only)
# ===========================================================================


def test_setup_hulls_closed():
    """Every bound hull is closed with the analytic volume; the open hull has 4 open edges."""
    for key, hull in HULLS.items():
        triangles = hull.triangles()
        edges = sea_ref.open_edge_count(triangles)
        if hull.open_top:
            assert edges == 4, (key, edges)
            continue
        assert edges == 0, (key, edges)
        volume = sea_ref.enclosed_volume(triangles)
        assert math.isclose(volume, hull.volume_m3(), rel_tol=1e-12), (key, volume)


def test_setup_scene_footprints():
    """The posed cells of each hull are the intended scene boxes.

    The L hull through yaw 90 deg and its rotation center; the moving box at every row.
    """
    for key, boxes in ref.INTENDED_SCENE_BOXES.items():
        got = sorted((tuple(lo), tuple(hi)) for lo, hi in HULLS[key].scene_boxes(0.0))
        want = sorted((tuple(map(float, lo)), tuple(map(float, hi))) for lo, hi in boxes)
        assert got == want, (key, got, want)
    for t in MOVING_TIMES:
        ((lo, hi),) = HULLS["moving_a"].scene_boxes(t)
        assert lo.tolist() == [-8.0 + 4.0 * t, -3.0, -2.0] and hi.tolist() == [4.0 * t, 3.0, 2.9]


def test_setup_masked_set_is_waterplane_footprint():
    """Masking reference: the masked set equals the patch centers inside the waterplane polygons.

    At every static row; z = 0 cuts the box and the L hull, the submerged box has no waterplane.
    """
    case = RUNS["static-hulls"]
    states = expected_states(case)
    centers = case.region.centers()
    inside = np.zeros(len(centers), dtype=bool)
    for lo, hi in ref.WATERPLANE_RECTANGLES:
        inside |= np.all((centers > np.array(lo)) & (centers < np.array(hi)), axis=1)
    for row in range(case.rows()):
        assert np.array_equal(states[row] == ref.MASKED, inside), row
    assert int(np.count_nonzero(inside)) == ref.STATIC_MASKED_PER_ROW


def test_setup_shadow_length():
    """Shadowing reference: the shadow covers the centers within h / tan(psi) behind each hull.

    Far field, column by column, from each back face; the exact finite-range set is the same.
    """
    case = RUNS["static-hulls"]
    states = expected_states(case)[0]
    centers = case.region.centers()
    tan_psi = math.tan(math.radians(ref.GRAZING_DEG))
    analytic = np.zeros(len(centers), dtype=bool)
    for (x0, x1), back_y, height in ref.SHADOW_CASTERS:
        length = height / tan_psi
        analytic |= (
            (centers[:, 0] > x0)
            & (centers[:, 0] < x1)
            & (centers[:, 1] > back_y)
            & (centers[:, 1] < back_y + length)
        )
        print(f"caster x in [{x0}, {x1}]: h {height} m, shadow length {length:.3f} m")
    analytic &= states != ref.MASKED
    assert np.array_equal(states == ref.SHADOWED, analytic)
    assert int(np.count_nonzero(analytic)) == ref.STATIC_SHADOWED_PER_ROW


def test_setup_no_ambiguous_patches():
    """No patch-row of any hull case lies in the 5 cm band.

    The far hull touches no patch; the submerged box and the L hull's notch are clear.
    """
    for name, case in RUNS.items():
        if not case.hulls or case.seakeeping_sea is not None:
            continue
        states = expected_states(case)
        assert not np.any(states == ref.AMBIGUOUS), name
        margin = ref.classification_margin([HULLS[k] for k in case.hulls], case.region, case.times)
        print(f"{name}: smallest clearance to a class change {margin:.3f} m")
        assert margin > 2 * BAND_M, name
    assert np.all(expected_states(RUNS["static-far"]) == ref.CLEAR)
    states = expected_states(RUNS["static-hulls"])[0]
    centers = RUNS["static-hulls"].region.centers()
    for lo, hi in (ref.NOTCH_RECTANGLE, ref.SUBMERGED_RECTANGLE):
        inside = np.all((centers > np.array(lo)) & (centers < np.array(hi)), axis=1)
        assert np.count_nonzero(inside) > 0 and np.all(states[inside] == ref.CLEAR), (lo, hi)


def test_setup_moving_rows_differ():
    """The moving box's masked and shadowed sets change from row to row (7 distinct poses)."""
    states = expected_states(RUNS["moving-hulls"])
    sets = {(states[r] == ref.MASKED).tobytes() for r in range(len(MOVING_TIMES))}
    shadows = {(states[r] == ref.SHADOWED).tobytes() for r in range(len(MOVING_TIMES))}
    assert len(sets) == len(MOVING_TIMES) and len(shadows) == len(MOVING_TIMES)
    first, last = states[0], states[-1]
    both = (first == ref.MASKED) & (last == ref.CLEAR)
    assert np.count_nonzero(both) >= 24  # masked at the first row, clear at the last


def test_setup_breaker_premise():
    """Breaking premise: the no-hull run has breakers in the core with near certainty.

    The core (every patch within the drift band affected) at q_T = 4.63 %.
    """
    case = RUNS["breaking-hulls"]
    states = expected_states(case)[0]
    centers = case.region.centers()
    core = ref.core_points(centers, states != ref.CLEAR, centers, BREAKER_DRIFT_M)
    expected = int(np.count_nonzero(core)) * len(BREAKING_TIMES) * 0.0463
    print(f"core patches {np.count_nonzero(core)}; expected core breaker-rows ~{expected:.0f}")
    assert np.count_nonzero(core) >= 60 and math.exp(-0.25 * expected) < 1e-6


def test_setup_configs():
    """Every case builds.

    The clutter binds the sea and its hulls, the mechanism list holds only the clutter, the
    memory plan holds the case's rows per block, every config lands under the example's
    data/output, and no value is a numeric string.
    """
    for name, case in {**RUNS, **{k: v[0] for k, v in REFUSALS.items()}}.items():
        config = build_config(case)
        clutter = config["models"][CLUTTER_MODEL]
        assert clutter["models"]["sea"] == SEA_MODEL, name
        if case.hulls:
            for mesh in clutter["models"]["hulls"]:
                assert config["models"][mesh]["type"] == MESH, (name, mesh)
        elif case.hull_slot is None:
            assert "hulls" not in clutter["models"], name
        assert config["stages"]["scatter"]["models"]["mechanism"] == [CLUTTER_MODEL]
        plan = config["execution"]["memory_plan"]
        rows = case.tx_per_block
        assert plan == {"pulses_per_block": rows, "maximum_windows": rows}, name
        assert cs.numeric_strings(config) == [], name
        path = ROOT / write_config(config, f"clutter-setup-{name}")
        assert path.resolve().is_relative_to((ROOT / OUTPUT).resolve()), path
        reloaded = curf_pipeline.load_yaml(path)
        assert reloaded["models"][CLUTTER_MODEL] == clutter, name


# ===========================================================================
# Masking
# ===========================================================================


def test_masking_patches_inside_hulls_are_zero(runs):
    """Every carrier of every patch inside the box or the L hull is exactly 0 at every row."""
    case = RUNS["static-hulls"]
    reference, hulls = read_rows(runs("static-nohull")), read_rows(runs("static-hulls"))
    assert_surface_premise(case, reference)
    comparison = compare(case, reference, hulls)
    print(comparison.summary("static"))
    assert_zeroed(comparison, ref.MASKED, "static masked")
    masked = comparison.where(ref.MASKED)
    assert np.count_nonzero(masked) == ref.STATIC_MASKED_PER_ROW * case.rows()


# ===========================================================================
# Shadowing
# ===========================================================================


def test_shadowing_patches_behind_hulls_are_zero(runs):
    """The shadowed patches (h / tan psi behind the box and the L hull) are exactly 0."""
    case = RUNS["static-hulls"]
    reference, hulls = read_rows(runs("static-nohull")), read_rows(runs("static-hulls"))
    comparison = compare(case, reference, hulls)
    assert_zeroed(comparison, ref.SHADOWED, "static shadowed")


def test_shadowing_clear_patches_bitwise(runs):
    """Every clear patch equals the no-hull run bit for bit.

    The notch and the water over the submerged box included; the pool too; the IQ is finite.
    """
    case = RUNS["static-hulls"]
    reference, hulls = read_rows(runs("static-nohull")), read_rows(runs("static-hulls"))
    comparison = compare(case, reference, hulls)
    assert_clear_identical(comparison, "static")
    assert_pool_identical(case, reference, hulls, "static pool")
    centers = case.region.centers()
    for label, (lo, hi) in (
        ("notch", ref.NOTCH_RECTANGLE),
        ("submerged", ref.SUBMERGED_RECTANGLE),
    ):
        inside = np.all((centers > np.array(lo)) & (centers < np.array(hi)), axis=1)
        assert np.all(comparison.identical[:, inside]), label
        assert np.all(comparison.reference_lit[:, inside]), label
    iq = raw_iq(runs("static-hulls"))
    assert np.all(np.isfinite(iq.real)) and np.all(np.isfinite(iq.imag))


# ===========================================================================
# Moving hull
# ===========================================================================


def test_moving_masks_and_shadows_follow_the_pose(runs):
    """Masks and shadows follow the moving box's pose at every row.

    The box at x + 4 t: its masked and shadowed sets at each row are exactly 0, the rest bitwise
    the no-hull run, including patches the box left (state unchanged by masking).
    """
    case = RUNS["moving-hulls"]
    reference, hulls = read_rows(runs("moving-nohull")), read_rows(runs("moving-hulls"))
    assert_surface_premise(case, reference)
    comparison = compare(case, reference, hulls)
    print(comparison.summary("moving"))
    assert_zeroed(comparison, ref.MASKED, "moving masked")
    assert_zeroed(comparison, ref.SHADOWED, "moving shadowed")
    assert_clear_identical(comparison, "moving")
    assert_pool_identical(case, reference, hulls, "moving pool")
    left = (comparison.states[0] != ref.CLEAR) & (comparison.states[-1] == ref.CLEAR)
    assert np.all(comparison.identical[-1, left]), "patches the box left differ at the last row"


# ===========================================================================
# Breakers
# ===========================================================================


def pool(rows: Rows, region: ref.Region):
    """(raw, bits, position) of the breaker pool columns."""
    start = 3 * region.patches
    return rows.raw[:, start:], rows.bits()[:, start:], rows.position_m[:, start:]


def test_breaking_breakers_of_hidden_patches_vanish(runs):
    """Breakers of masked or shadowed patches vanish; the others are kept bitwise.

    The hull run's breakers are a subset of the no-hull run's (bitwise); every no-hull breaker
    whose drift disc holds only clear patches is kept; none whose disc holds only masked or
    shadowed patches is; the Bragg and specular carriers follow the masking and shadowing checks.
    """
    case = RUNS["breaking-hulls"]
    reference, hulls = read_rows(runs("breaking-nohull")), read_rows(runs("breaking-hulls"))
    comparison = compare(case, reference, hulls)
    print(comparison.summary("breaking"))
    assert_zeroed(comparison, ref.MASKED, "breaking masked")
    assert_zeroed(comparison, ref.SHADOWED, "breaking shadowed")
    assert_clear_identical(comparison, "breaking")
    centers = case.region.centers()
    raw_r, bits_r, pos_r = pool(reference, case.region)
    raw_h, bits_h, pos_h = pool(hulls, case.region)
    kept = removed = core_total = 0
    for row in range(case.rows()):
        affected = comparison.states[row] != ref.CLEAR
        lit_r, lit_h = raw_r[row] != 0, raw_h[row] != 0
        keys_r = {
            (int(b), *map(float, p))
            for b, p in zip(bits_r[row][lit_r], pos_r[row][lit_r], strict=True)
        }
        keys_h = {
            (int(b), *map(float, p))
            for b, p in zip(bits_h[row][lit_h], pos_h[row][lit_h], strict=True)
        }
        assert keys_h <= keys_r, (
            f"row {row}: {len(keys_h - keys_r)} breakers not in the no-hull run"
        )
        xy = pos_r[row][lit_r][:, :2]
        core = ref.core_points(xy, affected, centers, BREAKER_DRIFT_M)
        clear = ref.core_points(xy, ~affected, centers, BREAKER_DRIFT_M)
        for key, is_core, is_clear in zip(
            (
                (int(b), *map(float, p))
                for b, p in zip(bits_r[row][lit_r], pos_r[row][lit_r], strict=True)
            ),
            core,
            clear,
            strict=True,
        ):
            if is_core:
                core_total += 1
                assert key not in keys_h, f"row {row}: a breaker of a hidden patch survives"
                removed += 1
            if is_clear:
                assert key in keys_h, f"row {row}: a breaker of a clear patch is missing"
                kept += 1
    print(f"breakers: {core_total} core (all removed), {kept} clear (all kept)")
    assert core_total >= 1, "premise: no breaker of a hidden patch in the no-hull run"
    assert removed == core_total and kept >= 1


# ===========================================================================
# Without hulls
# ===========================================================================


def test_nohulls_far_hull_changes_nothing(runs):
    """A hull that masks and shadows no patch leaves carriers and IQ byte-identical."""
    assert_byte_identical(runs("static-nohull"), runs("static-far"), "far hull")


# ===========================================================================
# Refusals
# ===========================================================================


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_refusals_(refused, name):
    """An open hull, a hull on a different sea, a non-mesh hull are refused."""
    code, stderr = refused(name)
    pattern = REFUSALS[name][1]
    assert code in REFUSAL_EXIT, f"{name}: exit {code}\n{stderr[-1500:]}"
    if pattern is not None:
        assert re.search(pattern, stderr, re.IGNORECASE), f"{name}: stderr\n{stderr[-1500:]}"


def test_refusals_control_same_sea_runs(runs):
    """Control: the same seakeeping hull on the clutter's own sea runs."""
    rows = read_rows(runs("seakeeping-control"))
    assert np.all(np.isfinite(rows.position_m)) and np.any(rows.raw != 0)


# ===========================================================================
# Determinism
# ===========================================================================


def test_determinism_repeats_byte_identical(runs):
    """Repeated runs write identical carriers and IQ."""
    assert_byte_identical(runs("static-hulls"), runs("static-hulls-repeat"), "static repeat")
    assert_byte_identical(runs("moving-hulls"), runs("moving-hulls-repeat"), "moving repeat")


@pytest.mark.parametrize("name", ["moving-hulls-tx4", "moving-hulls-tx8"])
def test_determinism_block_sizes(runs, name):
    """4 and 8 rows per block give the 2-row run's carriers bit for bit."""
    a, b = read_rows(runs("moving-hulls")), read_rows(runs(name))
    assert a.raw.shape == b.raw.shape
    assert np.array_equal(a.bits(), b.bits()), f"{name}: amplitudes differ"
    assert np.array_equal(a.position_m, b.position_m), f"{name}: positions differ"
    assert np.array_equal(
        np.ascontiguousarray(a.velocity_mps).view(np.uint32),
        np.ascontiguousarray(b.velocity_mps).view(np.uint32),
    ), f"{name}: velocities differ"


# ===========================================================================
# Diagnostics
# ===========================================================================


def diagnostics_records(run) -> list[dict]:
    """Clutter diagnostics records: DIAGNOSTICS_LINE log lines, or *diagnostic*.json(l) files."""
    records = []
    for log in ("stderr.log", "stdout.log"):
        for line in (run.directory / log).read_text().splitlines():
            if DIAGNOSTICS_LINE in line:
                records.append(json.loads(line.split(DIAGNOSTICS_LINE, 1)[1]))
    for path in sorted(run.directory.rglob("*diagnostic*")):
        if path.suffix == ".json":
            data = json.loads(path.read_text())
            records += data if isinstance(data, list) else [data]
        elif path.suffix == ".jsonl":
            records += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [record for record in records if "hull_masked" in record]


def diagnostics_traces(run) -> list[str]:
    """Every trace of clutter diagnostics: log lines naming both, and *diagnostic* files."""
    found = [str(p) for p in run.directory.rglob("*diagnostic*")]
    for log in ("stderr.log", "stdout.log"):
        found += [
            line
            for line in (run.directory / log).read_text().splitlines()
            if "sea_clutter" in line and "diagnostic" in line.lower()
        ]
    return found


def test_diagnostics_off_writes_none(runs):
    """Diagnostics unset (false): no clutter diagnostics line and no diagnostics file."""
    for name in ("static-hulls", "moving-hulls"):
        assert diagnostics_traces(runs(name)) == [], name


@pytest.mark.parametrize(
    "name, quiet",
    [("static-hulls-diagnostics", "static-hulls"), ("moving-hulls-diagnostics", "moving-hulls")],
)
def test_diagnostics_counts_match_analytic(runs, name, quiet):
    """The reported masked and shadowed counts equal the analytic ones.

    Summed over the records: rows = the run's TX rows, hull_masked and hull_shadowed = the
    analytic patch-row counts (masked first); carriers and IQ byte-identical to diagnostics off.
    """
    case = RUNS[name]
    records = diagnostics_records(runs(name))
    assert records, f"{name}: no diagnostics record with hull_masked"
    rows = sum(int(r["rows"]) for r in records)
    masked = sum(int(r["hull_masked"]) for r in records)
    shadowed = sum(int(r["hull_shadowed"]) for r in records)
    states = expected_states(case)
    want_masked = int(np.count_nonzero(states == ref.MASKED))
    want_shadowed = int(np.count_nonzero(states == ref.SHADOWED))
    print(f"{name}: rows {rows}, masked {masked} ({want_masked}), ", end="")
    print(f"shadowed {shadowed} ({want_shadowed})")
    assert rows == case.rows()
    assert masked == want_masked and shadowed == want_shadowed
    assert_byte_identical(runs(quiet), runs(name), f"{name} against diagnostics off")
