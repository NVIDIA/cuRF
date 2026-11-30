# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Diagonal HH/VV carriers through the scatter stage.

test.sea_clutter.fixed_carriers (tests/sea_clutter/carrier_plugin) emits one fixed carrier
per source transmission in the PD pipeline of test_pd: a static radar at the origin and a point
on +x a quarter sample before sample 40, with test_pd's TX loss. Each point is its own
sub-batch with its own form and coefficients, [a] (scalar_identity) or [S_hh, S_vv]
(diagonal); `declared_forms` is the set reported in MechanismCapacity::amp_forms. The antennas
are curf.simulation.antenna.polarized, family isotropic, with test_pd's power gain on both legs,
so only their Jones vectors change between cases.

Expected values, closed form:
- The received voltage of a source form S through TX and RX Jones vectors t and r on the
  pattern's H/V basis is r^T S t (src/simulation/contracts/conventions.hpp `project`, no conjugate):
  diagonal S gives S_hh r_h t_h + S_vv r_v t_v, a scalar a gives a (r_h t_h + r_v t_v).
- For the monostatic legs the BSA H axis is the pattern's H axis times one sign shared by
  both legs (pattern H = z x d, BSA H = V x look with look = -d), so diag(-1, 1) acts on both
  t and r and leaves both expressions unchanged.
- The H/H scalar run with a = 1 is the reference: every raw echo sample equals the radar-
  equation voltage V for sigma = 1 m^2 (test_scatter's check), and every raw sample of a case
  equals c * (the reference sample) with c the expression above.
- Circular senses are IEEE Std 145: RHC = (H - jV)/sqrt2 on the pattern basis H = z x d,
  V = d x H (d outgoing), so the transmitted field turns right-handed about d;
  test_circular_senses_are_ieee checks the vectors used here, and the circular-TX, slant-RX
  cases tie the antenna plug-in to them.
- Mixed forms in one block (a scalar and a diagonal sub-batch of one mechanism) are checked
  by test_scatter_mechanisms.py::test_mixed_forms_one_block.

Tolerances: rtol 1e-5 on the reference echo against V and 1e-6 V
outside the echo (test_scatter); |case - c * reference| <= 2e-6 * max(1, |S_hh|, |S_vv|) * V:
the c64 projection rounds at most two products of three factors (4 * 2^-24 = 2.4e-7 of
max|S|), and the float32 carrier, synthesis and IQ storage add at most test_scatter's 1e-6 of
V for identical arithmetic, 1.3e-6 in all.

Error cases: diagonal in the declared set with two scalar antennas, a
declared form other than scalar_identity or diagonal, and a diagonal sub-batch under a
scalar_identity-only declaration are each refused (nonzero exit); the first names polarized
antennas.
"""

import os
from pathlib import Path

import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import yaml
from conftest import _runner_and_plugins
from test_pd import PD, RANGE_SAMPLE, TX_LOSS, Radar, raw_iq

ROOT = curf_pipeline.ROOT

RTOL = 1e-5
OUTSIDE_FRACTION = 1e-6
PROJECTION_FRACTION = 2e-6

# Distinct complex HH and VV coefficients (sqrt(m^2)), rounded to float32 as the carriers hold them.
S_HH = complex(np.complex64(0.8 - 0.3j))
S_VV = complex(np.complex64(-0.4 + 1.1j))
S_MAX = max(1.0, abs(S_HH), abs(S_VV))

SQRT_HALF = np.sqrt(0.5)


class Polarization:
    """An antenna polarization: its YAML and its unit Jones vector (H, V) on the pattern basis."""

    def __init__(self, label, document, h, v):
        self.label = label
        self.document = document
        self.jones = (complex(h), complex(v))

    def nominal(self):
        """The timeline's nominal_rx_jones for this receive antenna."""
        return [[float(c.real), float(c.imag)] for c in self.jones]


H = Polarization("H", {"kind": "H"}, 1, 0)
V = Polarization("V", {"kind": "V"}, 0, 1)
SLANT_45 = Polarization(
    "slant 45",
    {"kind": "slant", "angle_rad": float(np.pi / 4)},
    np.cos(np.pi / 4),
    np.sin(np.pi / 4),
)
SLANT_135 = Polarization(
    "slant 135",
    {"kind": "slant", "angle_rad": float(3 * np.pi / 4)},
    np.cos(3 * np.pi / 4),
    np.sin(3 * np.pi / 4),
)
# IEEE Std 145 senses on the pattern basis (H, V, outgoing d right-handed): RHC = (H - jV)/sqrt2.
RHC = Polarization("RHC", {"kind": "RHC"}, SQRT_HALF, -1j * SQRT_HALF)
LHC = Polarization("LHC", {"kind": "LHC"}, SQRT_HALF, 1j * SQRT_HALF)


def projected(form, coefficients, tx, rx):
    """r^T S t for a source form on the pattern H/V basis."""
    (th, tv), (rh, rv) = tx.jones, rx.jones
    if form == "scalar_identity":
        (a,) = coefficients
        return a * (rh * th + rv * tv)
    hh, vv = coefficients
    return hh * rh * th + vv * rv * tv


# (name, form, coefficients, TX, RX); the expected factor c is computed from them.
CASES = [
    ("diag-hh", "diagonal", (S_HH, S_VV), H, H),  # c = S_hh
    ("diag-vv", "diagonal", (S_HH, S_VV), V, V),  # c = S_vv
    ("diag-45-45", "diagonal", (S_HH, S_VV), SLANT_45, SLANT_45),  # (S_hh + S_vv) / 2
    ("diag-45-135", "diagonal", (S_HH, S_VV), SLANT_45, SLANT_135),  # (S_vv - S_hh) / 2
    ("diag-rhc-rhc", "diagonal", (S_HH, S_VV), RHC, RHC),  # (S_hh - S_vv) / 2
    ("diag-h-v", "diagonal", (S_HH, S_VV), H, V),  # 0: no cross-polarized term
    # Circular TX, linear RX: (S_hh -/+ j S_vv) / 2. The sense sets the phase of S_vv, so with
    # a complex S_vv / S_hh the power differs between RHC and LHC.
    ("diag-rhc-45", "diagonal", (S_HH, S_VV), RHC, SLANT_45),
    ("diag-lhc-45", "diagonal", (S_HH, S_VV), LHC, SLANT_45),
    ("scalar-45-45", "scalar_identity", (1.0,), SLANT_45, SLANT_45),  # 1
    ("scalar-rhc-rhc", "scalar_identity", (1.0,), RHC, RHC),  # 0: same-sense circular
    ("scalar-rhc-lhc", "scalar_identity", (1.0,), RHC, LHC),  # 1
]


def carriers_plugin() -> Path:
    """The installed test plug-in; ctest builds it out of tree first."""
    directory = os.environ.get("CURF_SEA_CLUTTER_TEST_PLUGINS")
    if not directory:
        pytest.skip("set CURF_SEA_CLUTTER_TEST_PLUGINS to the test plugin directory")
    plugin = Path(directory) / "libcurf_sea_clutter_test_carriers.so"
    assert plugin.exists(), f"test plugin is not installed: {plugin}"
    return plugin


def pair(value: complex):
    """Return a complex value as [real, imaginary] floats."""
    return [float(value.real), float(value.imag)]


def carrier_config(name, points, gain, tx=None, rx=None, declared=None):
    """PD with its point mechanism, scene and RCS model replaced by fixed_carriers.

    points: (range_m, form, coefficients) per point, each its own sub-batch, at [range_m, 0, 0]
    or, when range_m is a sequence, at that scene position; declared: the
    declared forms (default: the points' forms). With tx and rx the antennas become polarized
    isotropic patterns of the same gain and the timeline's nominal receive reference is the RX
    Jones vector; without them pd.yaml's scalar isotropic antennas stay. Written beneath the PD
    example's data/output.
    """
    document = yaml.safe_load((ROOT / PD).read_text())
    models = document["models"]
    del models["scene"]
    del models["rcs"]
    forms = declared if declared is not None else sorted({form for _, form, _ in points})
    params = {
        "declared_forms": list(forms),
        "points": [
            {
                "position_m": (
                    [float(x) for x in range_m]
                    if isinstance(range_m, (list, tuple))
                    else [float(range_m), 0.0, 0.0]
                ),
                "form": form,
                "coefficients": [pair(complex(c)) for c in coefficients],
            }
            for range_m, form, coefficients in points
        ],
    }
    models["pd_points"] = {"type": "test.sea_clutter.fixed_carriers", "params": params}
    if tx is not None:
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
    directory = curf_pipeline.fresh_directory(ROOT / PD, "physics", f"{name}-config")
    path = directory / (ROOT / PD).name
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


OVERRIDES = [f"models.pd_timing.params.tx_loss={TX_LOSS!r}"]


@pytest.fixture(scope="module")
def radar() -> Radar:
    """Return the PD example's radar parameters."""
    return Radar(PD)


@pytest.fixture(scope="module")
def range_m(radar) -> float:
    """Return the range a quarter sample before RANGE_SAMPLE."""
    return radar.quarter_sample_early_range(RANGE_SAMPLE)


@pytest.fixture(scope="module")
def voltage(radar, range_m) -> float:
    """Return the radar-equation echo voltage of a 1 m^2 target at `range_m`."""
    return radar.echo_voltage(range_m, range_m, 1.0, TX_LOSS)


@pytest.fixture(scope="module")
def run_carriers(run_pipeline, radar):
    """Run one fixed-carrier configuration; returns its raw IQ [pulse, sample] as complex128."""
    plugin = carriers_plugin()
    assert radar.tx_gain == radar.rx_gain

    def execute(name, points, tx=None, rx=None):
        config = carrier_config(name, points, radar.tx_gain, tx, rx)
        run = run_pipeline(config, f"diagonal-{name}", OVERRIDES, extra_plugins=[plugin])
        return raw_iq(run, radar)[0].astype(np.complex128)

    return execute


@pytest.fixture(scope="module")
def reference(run_carriers, range_m):
    """Scalar a = 1 through H/H polarized antennas."""
    return run_carriers("scalar-h-h", [(range_m, "scalar_identity", (1.0,))], H, H)


def test_reference_radar_equation(reference, radar, voltage):
    """Every echo sample of the reference is the radar-equation voltage for sigma = 1 m^2."""
    echo = reference[:, RANGE_SAMPLE : RANGE_SAMPLE + radar.chips]
    np.testing.assert_allclose(np.abs(echo), voltage, rtol=RTOL)
    outside = np.delete(reference, np.s_[RANGE_SAMPLE : RANGE_SAMPLE + radar.chips], axis=1)
    assert np.max(np.abs(outside)) <= OUTSIDE_FRACTION * voltage


@pytest.mark.parametrize("name, form, coefficients, tx, rx", CASES, ids=[c[0] for c in CASES])
def test_projection(run_carriers, reference, voltage, range_m, name, form, coefficients, tx, rx):
    """Raw IQ equals r^T S t times the reference, sample by sample."""
    factor = projected(form, coefficients, tx, rx)
    measured = run_carriers(name, [(range_m, form, coefficients)], tx, rx)
    print(f"{name}: c = {factor:.7f} ({tx.label} TX, {rx.label} RX)")
    np.testing.assert_allclose(
        measured, factor * reference, rtol=0, atol=PROJECTION_FRACTION * S_MAX * voltage
    )


def pattern_basis(direction):
    """polarization_basis in include/curf/simulation/radio/scalar_antenna_math.cuh."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    transverse = np.hypot(d[0], d[1])
    h = np.array([0.0, 1.0, 0.0]) if transverse == 0 else np.array([-d[1], d[0], 0.0]) / transverse
    return d, h, np.cross(d, h)


@pytest.mark.parametrize("direction", [(1, 0, 0), (0.3, -0.8, -0.52), (0, 0, -1), (-0.2, 0.1, 0.9)])
def test_circular_senses_are_ieee(direction):
    """IEEE Std 145, exp(+j omega t): RHC turns right-handed about the propagation direction."""
    d, h, v = pattern_basis(direction)
    for polarization, sign in ((RHC, 1.0), (LHC, -1.0)):
        th, tv = polarization.jones
        field = th * h + tv * v
        e = np.real(field)  # E(t = 0)
        de_dt = np.real(1j * field)  # dE/dt at t = 0, omega = 1
        assert sign * np.dot(np.cross(e, de_dt), d) > 0.49, polarization.label


def test_scalar_unpolarized(run_carriers, reference, voltage, range_m):
    """Scalar carriers through pd.yaml's scalar isotropic antennas equal the H/H reference."""
    measured = run_carriers("scalar-unpolarized", [(range_m, "scalar_identity", (1.0,))])
    np.testing.assert_allclose(measured, reference, rtol=0, atol=OUTSIDE_FRACTION * voltage)


# A point straight below the radar: the scatterer-to-TX look is vertical, where the BSA basis
# takes H = +y, the antenna basis's pole convention. Both legs then see pattern H = BSA H and
# pattern V = -BSA V, so diag(1, -1) acts on t and r and r^T S t is unchanged: the factor is
# projected() as on +x. A point displaced 1 mm in x at the same range is just off the pole,
# where the basis follows z x look as before.
POLE_CASES = [
    ("pole-diag-hh", (S_HH, S_VV), H, H),  # c = S_hh: H stays +y at the pole
    ("pole-diag-45-135", (S_HH, S_VV), SLANT_45, SLANT_135),  # (S_vv - S_hh) / 2
    ("pole-diag-rhc-rhc", (S_HH, S_VV), RHC, RHC),  # (S_hh - S_vv) / 2
]
OFF_POLE_M = 1.0e-3


@pytest.mark.parametrize("name, coefficients, tx, rx", POLE_CASES, ids=[c[0] for c in POLE_CASES])
@pytest.mark.parametrize("offset_m", [0.0, OFF_POLE_M], ids=["at-pole", "off-pole"])
def test_vertical_look(
    run_carriers, reference, voltage, range_m, name, coefficients, tx, rx, offset_m
):
    """A diagonal carrier at or just off the radar's nadir is finite and correctly projected.

    It equals r^T S t times the reference on +x at the same range.
    """
    factor = projected("diagonal", coefficients, tx, rx)
    position = [offset_m, 0.0, -float(np.sqrt(range_m**2 - offset_m**2))]
    label = f"{name}-{'at' if offset_m == 0 else 'off'}"
    measured = run_carriers(label, [(position, "diagonal", coefficients)], tx, rx)
    assert np.all(np.isfinite(measured)), f"{label}: nonfinite raw IQ"
    print(f"{label}: c = {factor:.7f} ({tx.label} TX, {rx.label} RX)")
    np.testing.assert_allclose(
        measured, factor * reference, rtol=0, atol=PROJECTION_FRACTION * S_MAX * voltage
    )


def rejected(name, config) -> str:
    """Run a config that must fail with the test plug-in loaded; returns its stderr."""
    runner, plugins = _runner_and_plugins()
    out = curf_pipeline.fresh_directory(config, "physics", f"diagonal-{name}")
    code = curf_pipeline.run(runner, [*plugins, carriers_plugin()], config, out, OVERRIDES)
    assert code != 0, f"curf-run accepted {name}"
    return (out / "stderr.log").read_text()


def test_diagonal_needs_polarized_antennas(radar, range_m):
    """Diagonal in the declared set with two scalar antennas fails, naming polarized antennas.

    The point itself is scalar, so the declaration alone triggers it.
    """
    config = carrier_config(
        "diag-declared-unpolarized",
        [(range_m, "scalar_identity", (1.0,))],
        radar.tx_gain,
        declared=["scalar_identity", "diagonal"],
    )
    stderr = rejected("diag-declared-unpolarized", config)
    assert "polarized" in stderr.lower(), stderr[-2000:]


def test_other_declared_forms_refused(radar, range_m):
    """MechanismCapacity::amp_forms accepts scalar_identity and diagonal bits only."""
    config = carrier_config(
        "symmetric-declared",
        [(range_m, "symmetric", (S_HH, 0.25 + 0j, S_VV))],
        radar.tx_gain,
        H,
        H,
    )
    rejected("symmetric-declared", config)


def test_undeclared_sub_batch_form_refused(radar, range_m):
    """A diagonal sub-batch under a scalar_identity-only declaration is refused by the sink."""
    config = carrier_config(
        "diag-under-scalar-declared",
        [(range_m, "diagonal", (S_HH, S_VV))],
        radar.tx_gain,
        H,
        H,
        declared=["scalar_identity"],
    )
    rejected("diag-under-scalar-declared", config)
