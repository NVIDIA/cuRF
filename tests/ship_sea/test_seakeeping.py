# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""curf.simulation.platform.seakeeping on curf.ocean_surface.components, through curf-run.

The checks are listed below. Every pipeline case is the polarized PD example
(pd-polarized.yaml) with a static radar, its explicit pulse times replaced, one
curf.ocean_surface.components sea, and one or more ships: an
curf.simulation.platform.seakeeping model on an curf.simulation.platform.track base. Each
ship carries four point targets at body (0, 0, 0), (10, 0, 0), (0, 10, 0) and (0, 0, 10) m (the
body origin is the center of gravity); the written carriers give the pose: the origin target's
position and velocity, the attitude from the three arms, and the angular velocity from the arms'
velocity differences (the observable of test_ship_motion).

Checks (names are the ctest groups ship_sea.seakeeping.<group>):
- setup: host only. The reference files and their provenance; the closed forms written here
  against the stored wave-follower reference outputs (to 1e-9); every config; the premises of the
  budgets (each tolerance well below the motion it checks).
- parity: the wave-follower against the stored reference on its 64 x 16 explicit components,
  Wigley full scale and the feeder, sea states 3 and 5, head and beam seas, and the moored
  feeder in swell; rotations directly, translations at the center of gravity.
- regular: one regular wave, closed-form steady response with the encounter frequency,
  five relative headings with forward speed, and the feeder moored and under way.
- interpolation: the same at step_s 0.2 s, within the interpolation bound.
- rao: RAO tables at their nodes give the closed-form sum, six DOFs, the speed axis, both
  time conventions, and one regular wave.
- wigley: Wigley model, Fn 0.3, head seas: closed form (hard); measured RAOs against the
  Gerritsma experiment (report only).
- flat: an empty component list gives the base pose exactly.
- determinism: repeats byte-identical; 3 and 5 pulses per block equal 4.
- diagnostics: diagnostics true changes no pose and leaves a trace; false leaves none.
- refusals: bad parameters; rotation_center: a mesh whose body.rotation_center_m
  differs from the hull's center of gravity is refused, the matching mesh runs.

Runs and generated configs land under the ship–sea SAR example's data/output/.
"""

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import complex_scene_variants as cs
import curf_pipeline  # on sys.path via conftest
import numpy as np
import pytest
import test_kinematics as km
import test_sar
import test_ship_motion as sm
import yaml

ROOT = curf_pipeline.ROOT
OUTPUT = Path("examples/simulation/scenarios/maritime/ship-sea-sar/data/output")
CONFIG_DIRECTORY = OUTPUT / "seakeeping" / "configs"
RAO_DIRECTORY = OUTPUT / "seakeeping" / "rao"
REFERENCE = ROOT / "examples/simulation/scenarios/maritime/ship-sea-sar/study/reference/seakeeping"
EXPERIMENT = (
    ROOT
    / "examples/simulation/scenarios/maritime/ship-sea-sar/study/reference"
    / "wigley_I_fn03_head_seas_experiment.csv"
)

SEAKEEPING = "curf.simulation.platform.seakeeping"
COMPONENTS = "curf.ocean_surface.components"
TRACK = "curf.simulation.platform.track"
EPOCH_NS = km.EPOCH_NS  # every block of pd-polarized shares this epoch; models use it too
G = 9.80665
ALPHA = 0.5  # heave added-mass fraction (fixed)

# ---------------------------------------------------------------------------
# Frozen tolerances and constants
# ---------------------------------------------------------------------------

ARM_M = 10.0  # body targets at ARM_M along each body axis
DEFAULT_STEP_S = 0.05  # step_s default
COARSE_STEP_S = 0.2  # interpolation
WATERPLANE_POINTS = [64, 16]  # waterplane.points: Gauss-Legendre nodes along the length, the beam
SPINUP_PERIODS_MIN = 5.0  # spin-up max(5, 1.1/zeta_min) * T_max
SPINUP_DECAY = 1.1
SEA_SAMPLE_RELATIVE = 1e-6  # the sea's sample accuracy, per unit absolute modal sum
F32_HALF = 2.0**-24
F32 = 2.0**-23  # one float32 rounding of a written velocity component, with margin
POSITION_FLOOR_M = 1e-9  # written positions are f64
ATTITUDE_FLOOR_RAD = 1e-10  # attitude from 10 m arms of f64 positions
RAO_NUMERIC_RELATIVE = 1e-6  # rao: the RAO path's sum, per unit absolute modal sum
CLOSED_FORM_RELATIVE = 1e-9  # setup: closed forms here against the reference
FLAT_ATTITUDE_RAD = 1e-12  # flat
BUDGET_PREMISE = 0.05  # setup: every budget past spin-up stays below 5 % of the motion bound
REFUSAL_EXIT = (1, 2)

PULSE_T0_S = 0.0137
PARITY_PULSES, PARITY_SPACING_S, PARITY_TX = 300, 1.0, 20
REGULAR_PULSES, REGULAR_SPACING_S, REGULAR_TX = 512, 0.0731, 32
WIGLEY_PULSES, WIGLEY_SPACING_S, WIGLEY_TX = 3300, 0.0123, 50
SMALL_PULSES, SMALL_SPACING_S = 60, 0.5
FLAT_PULSES = 40

# ---------------------------------------------------------------------------
# Reference data (study/reference/seakeeping)
# ---------------------------------------------------------------------------


def provenance() -> dict:
    """Read the reference provenance.json."""
    return json.loads((REFERENCE / "provenance.json").read_text())


def read_csv(path: Path) -> dict:
    """Read a comma-separated reference table into column name -> values, skipping # comments."""
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    names = lines[0].split(",")
    values = np.array([[float(v) for v in line.split(",")] for line in lines[1:]])
    return {name: values[:, i] for i, name in enumerate(names)}


@dataclass(frozen=True)
class Hull:
    """Seakeeping hull parameters of one reference ship."""

    name: str
    length_m: float
    beam_m: float
    draft_m: float
    cg_m: tuple
    periods_s: tuple  # heave, roll, pitch
    damping: tuple

    def yaml(self) -> dict:
        """Return the hull block of the seakeeping model parameters."""
        return {
            "length_m": self.length_m,
            "beam_m": self.beam_m,
            "draft_m": self.draft_m,
            "center_of_gravity_m": [float(v) for v in self.cg_m],
            "natural_periods_s": dict(
                zip(("heave", "roll", "pitch"), map(float, self.periods_s), strict=True)
            ),
            "damping_ratio": dict(
                zip(("heave", "roll", "pitch"), map(float, self.damping), strict=True)
            ),
            "waterplane": {"shape": "rectangle", "points": list(WATERPLANE_POINTS)},
        }


def hull(name: str) -> Hull:
    """Return the named reference hull from provenance.json."""
    h = provenance()["hulls"][name]
    return Hull(
        name,
        h["length_m"],
        h["beam_m"],
        h["draft_m"],
        tuple(h["center_of_gravity_m"]),
        tuple(h["natural_periods_s"]),
        tuple(h["damping_ratio"]),
    )


@dataclass
class Waves:
    """Linear deep-water components: eta = mean + sum a cos(k.x - w t + phase)."""

    amplitude: np.ndarray
    direction_deg: np.ndarray
    omega: np.ndarray
    phase: np.ndarray
    mean_level_m: float = 0.0

    @property
    def k(self):
        """Deep-water wavenumber of each component."""
        return self.omega**2 / G

    @property
    def kx(self):
        """East component of each wavenumber vector."""
        return self.k * np.cos(np.deg2rad(self.direction_deg))

    @property
    def ky(self):
        """North component of each wavenumber vector."""
        return self.k * np.sin(np.deg2rad(self.direction_deg))

    @property
    def c(self):
        """Complex amplitude a exp(i phase) of each component."""
        return self.amplitude * np.exp(1j * self.phase)

    def yaml(self) -> dict:
        """Return the parameters of the components sea model."""
        return {
            "epoch_gps_ns": EPOCH_NS,
            "mean_level_m": float(self.mean_level_m),
            "components": [
                {
                    "amplitude_m": float(a),
                    "direction_deg": float(d),
                    "angular_frequency_rad_s": float(w),
                    "phase_rad": float(p),
                }
                for a, d, w, p in zip(
                    self.amplitude, self.direction_deg, self.omega, self.phase, strict=True
                )
            ],
        }


def waves_from(rows: list[tuple]) -> Waves:
    """Build Waves from (amplitude, direction, angular frequency, phase) rows."""
    a, d, w, p = (np.array(v, dtype=float) for v in zip(*rows, strict=True)) if rows else ([],) * 4
    return Waves(
        np.asarray(a, float), np.asarray(d, float), np.asarray(w, float), np.asarray(p, float)
    )


def reference_sea(name: str) -> Waves:
    """Read the named reference sea's explicit components."""
    table = read_csv(REFERENCE / f"components_{name}.csv")
    return Waves(
        table["amplitude_m"],
        table["direction_deg"],
        table["angular_frequency_rad_s"],
        table["phase_rad"],
    )


FEEDER_SPEED_MPS = 7.0  # the ship-sea example's speed under way (its study/ships.py)
PARITY_CASES = {
    # case: (hull, sea, speed m/s); heading 30 deg, CG at (0, 1000) at t = 0 (provenance.json)
    "wigley_ss3_head": ("wigley_full", "ss3_head", 4.851),
    "wigley_ss3_beam": ("wigley_full", "ss3_beam", 4.851),
    "wigley_ss5_head": ("wigley_full", "ss5_head", 4.851),
    "wigley_ss5_beam": ("wigley_full", "ss5_beam", 4.851),
    "feeder_ss3_head": ("feeder", "ss3_head", FEEDER_SPEED_MPS),
    "feeder_ss3_beam": ("feeder", "ss3_beam", FEEDER_SPEED_MPS),
    "feeder_ss5_head": ("feeder", "ss5_head", FEEDER_SPEED_MPS),
    "feeder_ss5_beam": ("feeder", "ss5_beam", FEEDER_SPEED_MPS),
    "feeder_swell_moored": ("feeder", "swell_beam", 0.0),
}
PARITY_SEAS = ("ss3_head", "ss3_beam", "ss5_head", "ss5_beam", "swell_beam")

# ---------------------------------------------------------------------------
# Ships
# ---------------------------------------------------------------------------


@dataclass
class Ship:
    """One seakeeping ship: hull, base track, method and parameter edits."""

    name: str
    hull: Hull
    heading_deg: float
    speed_mps: float
    position_xy_m: tuple = (0.0, 1000.0)
    method: str = "wave_follower"
    step_s: float | None = None
    rao: dict | None = None  # the table (rao_table), method "rao"
    rao_convention: str = "exp(-i omega t)"
    diagnostics: bool | None = None
    extra: dict = field(default_factory=dict)  # refusals: parameter edits

    @property
    def heading_rad(self) -> float:
        """Base track heading in radians."""
        return float(np.deg2rad(self.heading_deg))

    @property
    def step(self) -> float:
        """Integration step in seconds, the model default when unset."""
        return DEFAULT_STEP_S if self.step_s is None else self.step_s

    def base_position(self) -> list:
        """Base track position at t = 0: the horizontal position and the CG height."""
        return [
            float(self.position_xy_m[0]),
            float(self.position_xy_m[1]),
            float(self.hull.cg_m[2]),
        ]

    def base_model(self, entity_id: int) -> dict:
        """Return the track base model: constant velocity when under way, else stationary."""
        params = {
            "entity_id": entity_id,
            "reference_epoch_gps_ns": EPOCH_NS,
            "kind": "constant_velocity" if self.speed_mps > 0 else "stationary",
            "position_m": self.base_position(),
            "heading_rad": self.heading_rad,
        }
        if self.speed_mps > 0:
            params["speed_m_s"] = float(self.speed_mps)
        return {"type": TRACK, "params": params}

    def params(self, entity_id: int, rao_path: str | None) -> dict:
        """Return the seakeeping model parameters with the ship's edits applied."""
        params = {"entity_id": entity_id, "method": self.method, "hull": self.hull.yaml()}
        if rao_path is not None:
            params["rao_path"] = rao_path
        if self.step_s is not None:
            params["step_s"] = float(self.step_s)
        if self.diagnostics is not None:
            params["diagnostics"] = bool(self.diagnostics)
        for path, value in self.extra.items():
            edit(params, path, value)
        return params


def edit(params: dict, path: str, value) -> None:
    """Set (or with value None, delete) a dotted key of a parameter tree."""
    keys = path.split(".")
    node = params
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    if value is None:
        node.pop(keys[-1], None)
    else:
        node[keys[-1]] = value


# ---------------------------------------------------------------------------
# The closed form
# ---------------------------------------------------------------------------


def sinc(u):
    """Unnormalized sinc, sin u / u."""
    return np.sinc(np.asarray(u, float) / np.pi)


def dsinc(u):
    """d/du (sin u / u), with the series below |u| = 1e-3 (as in the reference)."""
    u = np.asarray(u, float)
    small = np.abs(u) < 1e-3
    safe = np.where(small, 1.0, u)
    return np.where(
        small, -u / 3 + u**3 / 30 - u**5 / 840, (safe * np.cos(safe) - np.sin(safe)) / safe**2
    )


def body_wavenumbers(waves: Waves, heading_rad: float):
    """Longitudinal and transverse wavenumbers of each component in the ship's frame."""
    c, s = math.cos(heading_rad), math.sin(heading_rad)
    return c * waves.kx + s * waves.ky, -s * waves.kx + c * waves.ky


def weights(waves: Waves, ship: Ship) -> np.ndarray:
    """[n, 3] heave, roll, pitch weights of the least-squares wave plane with Smith factors."""
    h = ship.hull
    kl, kt = body_wavenumbers(waves, ship.heading_rad)
    a, b = kl * h.length_m / 2, kt * h.beam_m / 2
    smith = np.exp(-waves.k * h.draft_m)
    return np.stack(
        (
            sinc(a) * sinc(b) * smith,
            -6j / h.beam_m * sinc(a) * dsinc(b) * np.sqrt(smith),
            6j / h.length_m * dsinc(a) * sinc(b) * np.sqrt(smith),
        ),
        axis=-1,
    )


def natural(hull_: Hull):
    """Natural angular frequencies and damping ratios of heave, roll and pitch."""
    omega = 2 * np.pi / np.asarray(hull_.periods_s, float)
    zeta = np.asarray(hull_.damping, float)
    return omega, zeta


def transfer(encounter: np.ndarray, hull_: Hull) -> np.ndarray:
    """[n, 3] H_h = (w3^2 - a we^2 - 2i z3 w3 we)/(...), H_q = w^2/(w^2 - we^2 - 2i z w we)."""
    omega, zeta = natural(hull_)
    we = encounter[:, None]
    denominator = omega**2 - we**2 - 2j * zeta * omega * we
    numerator = np.broadcast_to(omega**2, denominator.shape).astype(complex).copy()
    numerator[:, 0] -= ALPHA * encounter**2 + 2j * zeta[0] * omega[0] * encounter
    return numerator / denominator


def encounter(waves: Waves, ship: Ship) -> np.ndarray:
    """Encounter angular frequency of each component for the ship's forward speed."""
    return waves.omega - ship.speed_mps * (
        math.cos(ship.heading_rad) * waves.kx + math.sin(ship.heading_rad) * waves.ky
    )


def relative_heading_deg(waves: Waves, ship: Ship) -> np.ndarray:
    """Wave direction relative to the ship heading, in [0, 360) deg."""
    return np.mod(waves.direction_deg - ship.heading_deg, 360.0)


DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")


def amplitudes(waves: Waves, ship: Ship) -> np.ndarray:
    """[n, 6] complex response per component: q_m(t) = Re sum A exp(i(k.p0 - we t))."""
    out = np.zeros((waves.omega.size, 6), dtype=complex)
    if waves.omega.size == 0:
        return out
    if ship.method == "rao":
        out[:] = rao_lookup(ship, waves) * waves.c[:, None]
    else:
        response = transfer(encounter(waves, ship), ship.hull) * weights(waves, ship)
        out[:, 2:5] = response * waves.c[:, None]
    return out


def response(waves: Waves, ship: Ship, times: np.ndarray):
    """(q, qd), each [N, 6]: the steady response at the CG's track position."""
    amplitude = amplitudes(waves, ship)
    if waves.omega.size == 0:
        zero = np.zeros((times.size, 6))
        return zero, zero.copy()
    we = encounter(waves, ship)
    phase0 = waves.kx * ship.position_xy_m[0] + waves.ky * ship.position_xy_m[1]
    q, qd = np.zeros((times.size, 6)), np.zeros((times.size, 6))
    for lo in range(0, times.size, 256):
        e = np.exp(1j * (phase0[None, :] - np.outer(times[lo : lo + 256], we)))
        q[lo : lo + 256] = (e @ amplitude).real
        qd[lo : lo + 256] = (e @ (-1j * we[:, None] * amplitude)).real
    return q, qd


def axis_rotation(axis: int, angle):
    """Rotation matrix about one coordinate axis."""
    return km.axis_rotation(axis, float(angle))


def compose(ship: Ship, times: np.ndarray, q: np.ndarray, qd: np.ndarray) -> dict:
    """The pose of the body origin (the CG) for response q, qd [N, 6] on the base track."""
    n = times.size
    h = ship.heading_rad
    rz = axis_rotation(2, h)
    direction = np.array([math.cos(h), math.sin(h), 0.0])
    p0 = np.array(ship.base_position())
    base = p0[None, :] + ship.speed_mps * times[:, None] * direction[None, :]
    cg = base + q[:, 0:3] @ rz.T
    velocity = ship.speed_mps * direction[None, :] + qd[:, 0:3] @ rz.T
    rotation = np.empty((n, 3, 3))
    omega = np.empty((n, 3))
    for i in range(n):
        roll, pitch, yaw = q[i, 3], q[i, 4], q[i, 5]
        r_yaw = rz @ axis_rotation(2, yaw)
        r_pitch = r_yaw @ axis_rotation(1, pitch)
        rotation[i] = r_pitch @ axis_rotation(0, roll)
        omega[i] = (
            rz @ np.array([0.0, 0.0, qd[i, 5]])
            + r_yaw @ np.array([0.0, qd[i, 4], 0.0])
            + r_pitch @ np.array([qd[i, 3], 0.0, 0.0])
        )
    return {"cg": cg, "rotation": rotation, "velocity": velocity, "omega": omega}


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------


def spinup_s(hull_: Hull) -> float:
    """Spin-up time: max(5, 1.1 / zeta_min) times the longest natural period."""
    zeta_min = min(hull_.damping)
    return max(SPINUP_PERIODS_MIN, SPINUP_DECAY / zeta_min) * max(hull_.periods_s)


def gauss_legendre_log_constant(n: int) -> float:
    """ln of c_n in |int f - GL_n f| <= c_n max|f^(2n)| on [-1, 1] (Abramowitz-Stegun 25.4.30)."""
    return (
        (2 * n + 1) * math.log(2)
        + 4 * math.lgamma(n + 1)
        - math.log(2 * n + 1)
        - 3 * math.lgamma(2 * n + 1)
    )


def gauss_legendre_mean_error(a: np.ndarray, n: int) -> np.ndarray:
    """Bound on |mean exp(i a u) - its n-point Gauss-Legendre mean| over u in [-1, 1].

    max|f^(2n)| = a^(2n) for each of the real and imaginary parts (factor sqrt 2), the mean
    halves the integral; both means have modulus <= 1, so the error never exceeds 2.
    """
    a = np.maximum(np.abs(np.asarray(a, float)), 1e-300)
    log_bound = gauss_legendre_log_constant(n) + 2 * n * np.log(a) + 0.5 * math.log(2) - math.log(2)
    return np.exp(np.minimum(log_bound, math.log(2.0)))


def gauss_legendre_slope_error(a: np.ndarray, n: int, span: float, exact: np.ndarray) -> np.ndarray:
    """Bound on the least-squares slope weight (3/span) int u exp(i a u) du from n GL nodes.

    sum w u^2 = 2/3 is exact for n >= 2, so only the numerator errs: max|(u e^{iau})^(2n)|
    <= a^(2n) + 2n a^(2n-1). Capped by |exact| + 4/span (the rule's slope of a unit wave).
    """
    a = np.maximum(np.abs(np.asarray(a, float)), 1e-300)
    log_derivative = 2 * n * np.log(a) + np.log1p(2 * n / a)
    log_bound = (
        gauss_legendre_log_constant(n) + log_derivative + 0.5 * math.log(2) + math.log(3 / span)
    )
    cap = np.abs(exact) + 4.0 / span
    return np.exp(np.minimum(log_bound, np.log(cap)))


def quadrature_error(waves: Waves, ship: Ship) -> np.ndarray:
    """[n, 3] bound on |W_exact - W_GL| of the n_x x n_y Gauss-Legendre product rule."""
    h = ship.hull
    n_x, n_y = WATERPLANE_POINTS
    kl, kt = body_wavenumbers(waves, ship.heading_rad)
    a, b = kl * h.length_m / 2, kt * h.beam_m / 2
    smith = np.exp(-waves.k * h.draft_m)
    e_x = gauss_legendre_mean_error(a, n_x)
    e_y = gauss_legendre_mean_error(b, n_y)
    roll_exact = -6j / h.beam_m * dsinc(b)
    pitch_exact = 6j / h.length_m * dsinc(a)
    s_roll = gauss_legendre_slope_error(b, n_y, h.beam_m, roll_exact)
    s_pitch = gauss_legendre_slope_error(a, n_x, h.length_m, pitch_exact)
    # |S m - S' m'| <= |S| |m - m'| + |S - S'| |m'|, |m'| <= 1 + e.
    return np.stack(
        (
            (e_x + e_y + e_x * e_y) * smith,
            (s_roll * (1 + e_x) + np.abs(roll_exact) * e_x) * np.sqrt(smith),
            (s_pitch * (1 + e_y) + np.abs(pitch_exact) * e_y) * np.sqrt(smith),
        ),
        axis=-1,
    )


def impulse_gain(hull_: Hull) -> np.ndarray:
    """L1 norms of the three modes' responses to a bounded forcing error."""
    _, zeta = natural(hull_)
    root = np.sqrt(1 - zeta**2)
    gain = 1 / (zeta * root)
    gain[0] = ALPHA + (1 - ALPHA) / (zeta[0] * root[0]) + 2 * (1 - ALPHA) * (1 + zeta[0] / root[0])
    return gain


def budget(waves: Waves, ship: Ship, times: np.ndarray, first_time: float) -> dict:
    """Per-time tolerances of the CG position, attitude, CG velocity and angular velocity."""
    a = amplitudes(waves, ship)
    we = np.abs(encounter(waves, ship)) if waves.omega.size else np.zeros(0)
    m = [np.abs(a).T @ we**n for n in range(4)]  # M_n[dof], 6 each
    h = ship.step
    interp_q, interp_qd = h**2 / 8 * m[2], h**2 / 8 * m[3]
    rot = slice(3, 6)
    w1, w2, w3 = m[1][rot].sum(), m[2][rot].sum(), m[3][rot].sum()
    n = times.size
    dyn_q, dyn_qd = np.zeros((n, 6)), np.zeros((n, 6))
    if ship.method == "rao":
        dyn_q[:] = RAO_NUMERIC_RELATIVE * m[0]
        dyn_qd[:] = RAO_NUMERIC_RELATIVE * m[1]
    elif waves.omega.size:
        hull_ = ship.hull
        omega, zeta = natural(hull_)
        damped = omega * np.sqrt(1 - zeta**2)
        forcing = np.abs(weights(waves, ship) * waves.c[:, None])  # [n, 3]
        f0, f1 = forcing.T @ np.ones_like(we), forcing.T @ we
        alpha = np.array([ALPHA, 0.0, 0.0])
        beta = np.array([(1 - ALPHA) * 2 * zeta[0] * omega[0], 0.0, 0.0])
        d0 = m[0][2:5] + alpha * f0
        e0 = m[1][2:5] + alpha * f1 + beta * f0
        elapsed = times - first_time + spinup_s(hull_)
        decay = np.exp(-np.outer(elapsed, zeta * omega))
        spin_q = decay * np.sqrt(d0**2 + ((e0 + zeta * omega * d0) / damped) ** 2)
        spin_qd = decay * np.sqrt(e0**2 + ((omega**2 * d0 + zeta * omega * e0) / damped) ** 2)
        gain = np.abs(transfer(encounter(waves, ship), hull_))
        quad_q = (gain * quadrature_error(waves, ship) * waves.amplitude[:, None]).sum(axis=0)
        quad_qd = (gain * quadrature_error(waves, ship) * (waves.amplitude * we)[:, None]).sum(
            axis=0
        )
        sample = (F32_HALF + SEA_SAMPLE_RELATIVE) * waves.amplitude.sum()
        kappa = np.array([1.0, 4.0 / hull_.beam_m, 4.0 / hull_.length_m])
        num_q = impulse_gain(hull_) * kappa * sample
        num_qd = (omega + we.max()) * num_q
        dyn_q[:, 2:5] = spin_q + quad_q + num_q
        dyn_qd[:, 2:5] = spin_qd + quad_qd + num_qd
    trans = slice(0, 3)
    position = (dyn_q[:, trans] + interp_q[trans]).sum(axis=1) + POSITION_FLOOR_M
    attitude = dyn_q[:, rot].sum(axis=1) + h**2 / 8 * (w2 + 2 * w1**2) + ATTITUDE_FLOOR_RAD
    velocity = (dyn_qd[:, trans] + interp_qd[trans]).sum(axis=1)
    omega_tol = (
        dyn_qd[:, rot].sum(axis=1)
        + w1 * dyn_q[:, rot].sum(axis=1)
        + h**2 / 8 * (w3 + 3 * w1 * w2 + w1**3)
    )
    return {
        "position": position,
        "attitude": attitude,
        "velocity": velocity,
        "omega": omega_tol,
        "motion": {"translation": m[0][trans].sum(), "rotation": m[0][rot].sum()},
    }


# ---------------------------------------------------------------------------
# RAO tables
# ---------------------------------------------------------------------------

RAO_UNITS = {
    "surge": "m/m",
    "sway": "m/m",
    "heave": "m/m",
    "roll": "rad/m",
    "pitch": "rad/m",
    "yaw": "rad/m",
}
RAO_RANGES = {
    "surge": (0.05, 0.5),
    "sway": (0.05, 0.5),
    "heave": (0.2, 1.2),
    "roll": (0.005, 0.05),
    "pitch": (0.005, 0.05),
    "yaw": (0.002, 0.02),
}


def rao_table(frequencies, headings, speeds, dofs, seed) -> dict:
    """Amplitudes and phases [speed][heading][frequency] (no speed axis: [heading][frequency])."""
    rng = np.random.Generator(np.random.PCG64(seed))
    shape = (len(speeds) if speeds else 1, len(headings), len(frequencies))
    table = {
        "frequency_rad_s": list(map(float, frequencies)),
        "heading_deg": list(map(float, headings)),
    }
    if speeds:
        table["speed_m_s"] = list(map(float, speeds))
    table["dofs"] = {}
    for dof in dofs:
        low, high = RAO_RANGES[dof]
        amplitude = low + (high - low) * rng.random(shape)
        phase = -180.0 + 360.0 * rng.random(shape)
        if not speeds:
            amplitude, phase = amplitude[0], phase[0]
        table["dofs"][dof] = {
            "units": RAO_UNITS[dof],
            "amplitude": amplitude.tolist(),
            "phase_deg": phase.tolist(),
        }
    return table


def rao_document(table: dict, convention: str) -> dict:
    """The JSON file: exp(+i omega t) tables carry the conjugate phase of the same motion."""
    document = {
        "format": "curf.rao",
        "version": 1,
        "time_convention": convention,
        "reference": "rotation_center",
        **copy.deepcopy({k: v for k, v in table.items() if k != "dofs"}),
        "dofs": copy.deepcopy(table["dofs"]),
    }
    if convention == "exp(+i omega t)":
        for entry in document["dofs"].values():
            entry["phase_deg"] = (-np.asarray(entry["phase_deg"])).tolist()
    return document


def rao_lookup(ship: Ship, waves: Waves) -> np.ndarray:
    """[n, 6] complex RAO at each component's (frequency, relative heading, speed) node."""
    table = ship.rao
    out = np.zeros((waves.omega.size, 6), dtype=complex)
    mu = relative_heading_deg(waves, ship)
    for j in range(waves.omega.size):
        f = int(np.argmin(np.abs(np.asarray(table["frequency_rad_s"]) - waves.omega[j])))
        hd = int(np.argmin(np.abs(np.asarray(table["heading_deg"]) - mu[j])))
        assert table["frequency_rad_s"][f] == waves.omega[j], "components sit on frequency nodes"
        assert abs(table["heading_deg"][hd] - mu[j]) < 1e-9, "components sit on heading nodes"
        index = (hd, f)
        if "speed_m_s" in table:
            s = table["speed_m_s"].index(float(ship.speed_mps))
            index = (s, hd, f)
        for d, dof in enumerate(DOFS):
            if dof in table["dofs"]:
                entry = table["dofs"][dof]
                amplitude = np.asarray(entry["amplitude"])[index]
                phase = np.deg2rad(np.asarray(entry["phase_deg"])[index])
                out[j, d] = amplitude * np.exp(1j * phase)
    return out


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def pulse_times(count: int, spacing: float) -> np.ndarray:
    """Evenly spaced pulse times starting at PULSE_T0_S."""
    return PULSE_T0_S + spacing * np.arange(count, dtype=np.float64)


REGULAR_WAVELENGTH_M = 100.0  # no sinc zero for either hull (kL/2 = 1.88, 0.77)
REGULAR_OMEGA = math.sqrt(G * 2 * math.pi / REGULAR_WAVELENGTH_M)
REGULAR_WAVE = waves_from([(0.5, 210.0, REGULAR_OMEGA, 0.7)])


def regular_ships() -> list[Ship]:
    """Ships of the regular-wave run: headings, speeds, coarse steps and an RAO ship."""
    wigley, feeder = hull("wigley_full"), hull("feeder")
    ships = [Ship(f"wigley_mu{mu}", wigley, 210.0 - mu, 4.851) for mu in (180, 135, 90, 45, 0)]
    ships += [
        Ship("feeder_moored_mu60", feeder, 150.0, 0.0),
        Ship("feeder_mu120", feeder, 90.0, FEEDER_SPEED_MPS),
        Ship("coarse_wigley_mu135", wigley, 75.0, 4.851, step_s=COARSE_STEP_S),
        Ship("coarse_feeder_mu120", feeder, 90.0, FEEDER_SPEED_MPS, step_s=COARSE_STEP_S),
        Ship(
            "rao_regular_mu180",
            wigley,
            30.0,
            5.0,
            method="rao",
            rao=rao_table(
                [0.5, REGULAR_OMEGA, 1.5],
                [0.0, 90.0, 180.0, 270.0],
                None,
                ("heave", "roll", "pitch"),
                20261108,
            ),
        ),
    ]
    return ships


RAO_FREQUENCIES = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
RAO_HEADINGS = [30.0 * i for i in range(12)]
RAO_SPEEDS = [0.0, 5.0, 10.0]


def rao_sea() -> Waves:
    """24 components on (frequency, heading) nodes, relative to a ship heading 30 deg."""
    rng = np.random.Generator(np.random.PCG64(20261109))
    nodes = rng.choice(len(RAO_FREQUENCIES) * len(RAO_HEADINGS), size=24, replace=False)
    rows = []
    for node in sorted(int(v) for v in nodes):
        f, hd = divmod(node, len(RAO_HEADINGS))
        rows.append(
            (
                0.05 + 0.25 * rng.random(),
                30.0 + RAO_HEADINGS[hd],
                RAO_FREQUENCIES[f],
                2 * math.pi * rng.random(),
            )
        )
    return waves_from(rows)


def rao_ships() -> list[Ship]:
    """Ships of the RAO run: six DOFs in both time conventions and three DOFs moored."""
    wigley = hull("wigley_full")
    six = rao_table(RAO_FREQUENCIES, RAO_HEADINGS, RAO_SPEEDS, DOFS, 20261110)
    three = rao_table(RAO_FREQUENCIES, RAO_HEADINGS, None, ("heave", "roll", "pitch"), 20261111)
    return [
        Ship("rao_six_dof", wigley, 30.0, 5.0, method="rao", rao=six),
        Ship(
            "rao_six_dof_plus",
            wigley,
            30.0,
            5.0,
            method="rao",
            rao=six,
            rao_convention="exp(+i omega t)",
        ),
        Ship("rao_three_dof_moored", wigley, 30.0, 0.0, method="rao", rao=three),
    ]


WIGLEY_RATIOS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 5.0)
WIGLEY_AMPLITUDE_M = 0.005
WIGLEY_FROUDE = 0.3
WIGLEY_MODEL_STEP_S = 0.005


def wigley_model_sea() -> Waves:
    """Head-sea regular components at the Gerritsma wavelength-to-length ratios."""
    rows = []
    for i, ratio in enumerate(WIGLEY_RATIOS):
        omega = math.sqrt(G * 2 * math.pi / (ratio * 3.0))
        rows.append((WIGLEY_AMPLITUDE_M, 210.0, omega, 0.3 * i))
    return waves_from(rows)


def wigley_model_ship() -> Ship:
    """The Wigley model at Froude number 0.3 with a fine step."""
    return Ship(
        "wigley_model_fn03",
        hull("wigley_model"),
        30.0,
        WIGLEY_FROUDE * math.sqrt(G * 3.0),
        step_s=WIGLEY_MODEL_STEP_S,
    )


def parity_ships(sea: str) -> list[Ship]:
    """Ships of the parity cases on the given reference sea."""
    return [
        Ship(case, hull(h), 30.0, speed) for case, (h, s, speed) in PARITY_CASES.items() if s == sea
    ]


def small_ships(diagnostics: bool | None = None) -> list[Ship]:
    """A Wigley ship under way and a moored feeder."""
    return [
        Ship("wigley", hull("wigley_full"), 30.0, 4.851, diagnostics=diagnostics),
        Ship("feeder", hull("feeder"), 150.0, 0.0, diagnostics=diagnostics),
    ]


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


@dataclass
class Case:
    """One pipeline run: sea, ships, pulse times and pulses per block."""

    waves: Waves
    ships: list
    times: np.ndarray
    tx_per_block: int


def rao_file(ship: Ship, run: str) -> str:
    """Write the ship's RAO table as a JSON file and return its path."""
    path = ROOT / RAO_DIRECTORY / run / f"{ship.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rao_document(ship.rao, ship.rao_convention), indent=1) + "\n")
    return str(path)


def build_document(case: Case, run: str) -> dict:
    """pd-polarized with a static radar, the case's pulses, its sea and its ships."""
    document = yaml.safe_load((ROOT / km.POLARIZED).read_text())
    models = document["models"]
    timing = models["timing"]["params"]
    times = case.times
    timing["pulse_times_s"] = [float(t) for t in times]
    timing["transmission_ids"] = [7_000_000_001 + 11 * k for k in range(times.size)]
    models["platform"] = {
        "type": "curf.simulation.platform.linear",
        "params": {"entity_id": 7, "position_m": [0.0, 0.0, 0.0]},
    }
    models["seakeeping_sea"] = {"type": COMPONENTS, "params": case.waves.yaml()}
    names, targets = [], []
    for s, ship in enumerate(case.ships):
        name, entity = f"seakeeping_ship{s}", 101 + s
        rao_path = rao_file(ship, run) if ship.rao is not None else None
        models[name] = {
            "type": SEAKEEPING,
            "models": {"base": f"{name}_base", "sea": "seakeeping_sea", "timeline": "timing"},
            "params": ship.params(entity, rao_path),
        }
        models[f"{name}_base"] = ship.base_model(1101 + s)
        names.append(name)
        arms = ([0.0, 0.0, 0.0], [ARM_M, 0.0, 0.0], [0.0, ARM_M, 0.0], [0.0, 0.0, ARM_M])
        for i, body in enumerate(arms):
            targets.append(
                {
                    "id": 1 + 4 * s + i,
                    "position_m": body,
                    "velocity_m_s": [0.0, 0.0, 0.0],
                    "rcs_sqm": 1.0,
                    "coefficient": [1, 0],
                    "kinematics_entity": entity,
                }
            )
    scene = models["scene"]
    scene["models"] = {"kinematics": names}
    scene["params"]["epoch_gps_ns"] = EPOCH_NS
    scene["params"]["target_capacity"] = len(targets)
    scene["params"]["targets"] = targets
    execution = document["execution"]
    template = execution["blocks"][0]
    assert times.size % case.tx_per_block == 0
    execution["blocks"] = [
        {
            **template,
            "block_index": b,
            "window_begin": b * case.tx_per_block,
            "window_count": case.tx_per_block,
            "epoch_gps_ns": EPOCH_NS,
        }
        for b in range(times.size // case.tx_per_block)
    ]
    execution["memory_plan"] = {
        "pulses_per_block": case.tx_per_block,
        "maximum_windows": case.tx_per_block,
    }
    rows = case.tx_per_block * len(targets)
    limits = execution["work_limits"]
    limits["max_carriers"] = max(limits["max_carriers"], rows)
    limits["max_paths"] = max(limits["max_paths"], rows)
    execution["device_budget_bytes"] = 2 << 30
    return document


def write_document(document: dict, name: str) -> str:
    """Write a generated config under CONFIG_DIRECTORY and return its relative path."""
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by test_seakeeping.py from pd-polarized.yaml; do not edit.\n"
    (ROOT / path).write_text(header + yaml.safe_dump(document, sort_keys=False, width=200))
    return str(path)


def cases() -> dict:
    """Every pipeline run: name -> Case (built lazily: the reference files are read here)."""
    out = {}
    for sea in PARITY_SEAS:
        out[f"parity-{sea}"] = lambda sea=sea: Case(
            reference_sea(sea),
            parity_ships(sea),
            pulse_times(PARITY_PULSES, PARITY_SPACING_S),
            PARITY_TX,
        )
    out["regular"] = lambda: Case(
        REGULAR_WAVE, regular_ships(), pulse_times(REGULAR_PULSES, REGULAR_SPACING_S), REGULAR_TX
    )
    out["rao"] = lambda: Case(rao_sea(), rao_ships(), pulse_times(240, 0.25), 20)
    out["wigley-model"] = lambda: Case(
        wigley_model_sea(),
        [wigley_model_ship()],
        pulse_times(WIGLEY_PULSES, WIGLEY_SPACING_S),
        WIGLEY_TX,
    )
    out["flat"] = lambda: Case(
        waves_from([]), small_ships(), pulse_times(FLAT_PULSES, SMALL_SPACING_S), 4
    )
    small = lambda tx, diagnostics=None: Case(  # noqa: E731
        reference_sea("ss5_beam"),
        small_ships(diagnostics),
        pulse_times(SMALL_PULSES, SMALL_SPACING_S),
        tx,
    )
    out["determinism"] = lambda: small(4)
    out["determinism-repeat"] = lambda: small(4)
    out["determinism-tx3"] = lambda: small(3)
    out["determinism-tx5"] = lambda: small(5)
    out["diagnostics-off"] = lambda: small(4, False)
    out["diagnostics-on"] = lambda: small(4, True)
    return out


CASES = cases()


@pytest.fixture(scope="module")
def runs(run_pipeline):
    """name -> (Case, Run); each run once per module, a failure remembered and repeated."""
    cache: dict[str, object] = {}

    def get(name: str):
        if name not in cache:
            case = CASES[name]()
            try:
                config = write_document(
                    build_document(case, f"seakeeping-{name}"), f"seakeeping-{name}"
                )
                cache[name] = (case, run_pipeline(config, f"seakeeping-{name}"))
            except pytest.fail.Exception as error:
                cache[name] = error
        result = cache[name]
        if isinstance(result, BaseException):
            pytest.fail(str(result), pytrace=False)
        return result

    return get


# ---------------------------------------------------------------------------
# Readers: the pose of each ship from its four body targets
# ---------------------------------------------------------------------------


def measured_poses(run, ships: int) -> dict:
    """Per ship: times [N], CG [N, 3], R [N, 3, 3], velocity [N, 3], omega [N, 3]."""
    rows = sm.written_carriers(run)
    times = np.array([t for t, _, _ in rows])
    positions = np.stack([p for _, p, _ in rows])  # [N, targets, 3]
    velocities = np.stack([v for _, _, v in rows]).astype(np.float64)
    out = {}
    for s in range(ships):
        p = positions[:, 4 * s : 4 * s + 4]
        v = velocities[:, 4 * s : 4 * s + 4]
        rotation = np.stack([(p[:, i] - p[:, 0]) / ARM_M for i in (1, 2, 3)], axis=-1)
        omega = np.empty((times.size, 3))
        for n in range(times.size):
            rows_ = []
            rhs = []
            for i in (1, 2, 3):
                lever = ARM_M * rotation[n, :, i - 1]
                rows_.append(-skew(lever))  # w x lever = -lever x w
                rhs.append(v[n, i] - v[n, 0])
            omega[n] = np.linalg.lstsq(np.vstack(rows_), np.concatenate(rhs), rcond=None)[0]
        out[s] = {
            "times": times,
            "cg": p[:, 0],
            "rotation": rotation,
            "velocity": v[:, 0],
            "omega": omega,
            "arm_velocity": v,
        }
    return out


def skew(x) -> np.ndarray:
    """Cross-product matrix of a 3-vector."""
    return np.array([[0.0, -x[2], x[1]], [x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])


def rotation_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle of a b^T for stacks of 3 x 3 matrices."""
    d = a @ np.swapaxes(b, -1, -2)
    vee = np.stack((d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0], d[:, 1, 0] - d[:, 0, 1]), -1)
    return np.arctan2(np.linalg.norm(vee, axis=-1) / 2, (np.trace(d, axis1=1, axis2=2) - 1) / 2)


def compare(label: str, measured: dict, expected: dict, tolerance: dict) -> None:
    """Every pulse within its budget: CG position, attitude, CG velocity, angular velocity."""
    errors = {
        "position": np.linalg.norm(measured["cg"] - expected["cg"], axis=1),
        "attitude": rotation_angle(measured["rotation"], expected["rotation"]),
        "velocity": np.linalg.norm(measured["velocity"] - expected["velocity"], axis=1),
        "omega": np.linalg.norm(measured["omega"] - expected["omega"], axis=1),
    }
    speed = np.maximum(np.abs(measured["arm_velocity"]).max(axis=(1, 2)), 1.0)
    limits = {
        "position": tolerance["position"],
        "attitude": tolerance["attitude"],
        "velocity": tolerance["velocity"] + math.sqrt(3) * F32 * speed,
        "omega": tolerance["omega"] + 4 * F32 * speed / ARM_M,
    }
    failures = []
    for key in errors:
        ratio = errors[key] / limits[key]
        worst = int(np.argmax(ratio))
        print(
            f"{label} {key}: max error {errors[key].max():.3e}, "
            f"worst error/budget {ratio[worst]:.3f} "
            f"at t {measured['times'][worst]:.4f} s (budget {limits[key][worst]:.3e})"
        )
        if not np.all(ratio <= 1.0):
            failures.append(f"{key} {ratio.max():.3f}")
    assert not failures, f"{label}: over budget: {failures}"


def check_ship(run, case: Case, index: int, q=None, qd=None) -> None:
    """Compare one ship's written pose with the closed form (or q, qd) within its budget."""
    ship = case.ships[index]
    measured = measured_poses(run, len(case.ships))[index]
    np.testing.assert_array_equal(measured["times"], case.times)
    if q is None:
        q, qd = response(case.waves, ship, case.times)
    expected = compose(ship, case.times, q, qd)
    compare(ship.name, measured, expected, budget(case.waves, ship, case.times, case.times[0]))


# ===========================================================================
# Setup (host only)
# ===========================================================================


def test_setup_reference_files():
    """Every reference file is the one provenance.json describes (sha256), with its sizes."""
    record = provenance()
    for name, entry in record["files"].items():
        digest = hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest()
        assert digest == entry["sha256"], name
    for sea in PARITY_SEAS:
        waves = reference_sea(sea)
        assert waves.omega.size == 1024
        hs = 4 * math.sqrt(np.sum(waves.amplitude**2) / 2)
        nominal = record["seas"][sea]["hs_m"]
        print(f"{sea}: Hs of the components {hs:.3f} m (nominal {nominal} m)")
        assert abs(hs - nominal) <= 0.1 * nominal  # the band [0.5, 5] w_p and +-90 deg
        table = read_csv(REFERENCE / f"components_{sea}.csv")
        np.testing.assert_array_equal(table["kx_rad_m"], waves.kx)
        np.testing.assert_array_equal(table["ky_rad_m"], waves.ky)
    for case in PARITY_CASES:
        entry = record["cases"][case]
        series = read_csv(REFERENCE / entry["file"])
        np.testing.assert_array_equal(
            series["time_s"], pulse_times(PARITY_PULSES, PARITY_SPACING_S)
        )


@pytest.mark.parametrize("case", list(PARITY_CASES))
def test_setup_closed_form_matches_reference_irregular(case):
    """The closed form here reproduces the reference linear response and rates to 1e-9."""
    hull_name, sea, speed = PARITY_CASES[case]
    ship = Ship(case, hull(hull_name), 30.0, speed)
    waves = reference_sea(sea)
    series = read_csv(REFERENCE / f"irregular_{case}.csv")
    times = series["time_s"]
    q, qd = response(waves, ship, times)
    m0 = np.abs(amplitudes(waves, ship)).sum(axis=0)[2:5]
    m1 = (np.abs(amplitudes(waves, ship)) * np.abs(encounter(waves, ship))[:, None]).sum(axis=0)[
        2:5
    ]
    names = ("heave_m", "roll_rad", "pitch_rad")
    rates = ("heave_rate_mps", "roll_rate_rad_s", "pitch_rate_rad_s")
    for m in range(3):
        error = np.max(np.abs(q[:, 2 + m] - series[names[m]]))
        rate_error = np.max(np.abs(qd[:, 2 + m] - series[rates[m]]))
        print(f"{case} {names[m]}: max |closed form - reference| {error:.2e} (sum {m0[m]:.3e})")
        assert error <= CLOSED_FORM_RELATIVE * m0[m] + 1e-15
        assert rate_error <= CLOSED_FORM_RELATIVE * m1[m] + 1e-15


@pytest.mark.parametrize("file", ["regular_wigley_model.csv", "regular_feeder.csv"])
def test_setup_closed_form_matches_reference_regular(file):
    """Heave/zeta_a, roll and pitch/(k zeta_a): the closed-form RAO equals the reference fit."""
    table = read_csv(REFERENCE / file)
    hull_ = hull("wigley_model" if "wigley" in file else "feeder")
    worst = 0.0
    for row in range(table["omega_rad_s"].size):
        omega, mu, speed = (
            table["omega_rad_s"][row],
            table["mu_deg"][row],
            table["speed_mps"][row],
        )
        waves = waves_from([(1.0, mu, omega, 0.0)])
        ship = Ship("regular", hull_, 0.0, speed, position_xy_m=(0.0, 0.0))
        rao = amplitudes(waves, ship)[0, 2:5]
        k = waves.k[0]
        expected = [
            table[f"{dof}_amp"][row]
            * norm
            * np.exp(1j * np.deg2rad(table[f"{dof}_phase_deg"][row]))
            for dof, norm in (("heave", 1.0), ("roll", k), ("pitch", k))
        ]
        for m in range(3):
            scale = 1.0 if m == 0 else k
            worst = max(worst, abs(rao[m] - expected[m]) / scale)
    print(f"{file}: max |closed-form RAO - reference| (normalized) {worst:.2e}")
    assert worst <= CLOSED_FORM_RELATIVE


def test_setup_configs():
    """Every config builds: pulses, blocks, ships, four targets each, the sea round-trips."""
    for name, build in CASES.items():
        case = build()
        document = build_document(case, f"seakeeping-{name}")
        text = yaml.safe_dump(document, sort_keys=False, width=200)
        reread = yaml.safe_load(text)
        components = reread["models"]["seakeeping_sea"]["params"]["components"]
        assert len(components) == case.waves.omega.size
        for row, a, d, w, p in zip(
            components,
            case.waves.amplitude,
            case.waves.direction_deg,
            case.waves.omega,
            case.waves.phase,
            strict=True,
        ):
            written = (
                row["amplitude_m"],
                row["direction_deg"],
                row["angular_frequency_rad_s"],
                row["phase_rad"],
            )
            assert written == (a, d, w, p)
        assert reread["models"]["timing"]["params"]["pulse_times_s"] == [
            float(t) for t in case.times
        ]
        assert len(reread["models"]["scene"]["params"]["targets"]) == 4 * len(case.ships)
        blocks = reread["execution"]["blocks"]
        assert sum(b["window_count"] for b in blocks) == case.times.size
        for s, ship in enumerate(case.ships):
            model = reread["models"][f"seakeeping_ship{s}"]
            assert model["type"] == SEAKEEPING and model["models"]["sea"] == "seakeeping_sea"
            assert model["params"]["hull"]["center_of_gravity_m"] == list(ship.hull.cg_m)
            assert (
                reread["models"][f"seakeeping_ship{s}_base"]["params"]["position_m"][2]
                == ship.hull.cg_m[2]
            )
            if ship.method == "rao":
                rao_lookup(ship, case.waves)  # every component sits on a node


@pytest.mark.parametrize("name", ["parity", "regular", "rao", "wigley-model"])
def test_setup_budget_premises(name):
    """Each budget past the spin-up stays below 5 % of the motion it checks (no vacuous check).

    The bound compared against is the absolute modal sum (M0, an upper bound on the motion);
    the budgets come from the Budgets section above only.
    """
    selected = [n for n in CASES if n.startswith(name)] if name == "parity" else [name]
    for run_name in selected:
        case = CASES[run_name]()
        for ship in case.ships:
            tol = budget(case.waves, ship, case.times, case.times[0])
            amplitude = np.abs(amplitudes(case.waves, ship))
            heave = amplitude[:, 2].sum()
            rotation = amplitude[:, 3:6].sum(axis=1).sum()
            late = case.times >= case.times[0] + min(60.0, (case.times[-1] - case.times[0]) / 2)
            position = tol["position"][late].max()
            attitude = tol["attitude"][late].max()
            print(
                f"{run_name} {ship.name}: position budget {position:.3e} m vs M0 {heave:.3e} m; "
                f"attitude budget {attitude:.3e} rad vs M0 {rotation:.3e} rad; first-pulse "
                f"{tol['position'][0]:.3e} m, {tol['attitude'][0]:.3e} rad"
            )
            translation = amplitude[:, 0:3].sum()
            assert position <= BUDGET_PREMISE * translation
            if rotation > 1e-6:
                assert attitude <= BUDGET_PREMISE * rotation


def test_setup_wigley_fit_conditioning():
    """Wigley report: the 8 encounter frequencies are separable over the run (cond < 10)."""
    case = CASES["wigley-model"]()
    ship = case.ships[0]
    we = encounter(case.waves, ship)
    design = np.hstack((np.cos(np.outer(case.times, we)), np.sin(np.outer(case.times, we))))
    condition = np.linalg.cond(design)
    print(f"encounter frequencies {np.round(we, 3)} rad/s; condition {condition:.2f}")
    assert condition < 10


# ===========================================================================
# Parity with the stored reference
# ===========================================================================


@pytest.mark.parametrize("case", list(PARITY_CASES))
def test_parity_with_reference(runs, case):
    """The stored reference response (heave at the CG, roll, pitch) composed on the track."""
    _, sea, _ = PARITY_CASES[case]
    run_case, run = runs(f"parity-{sea}")
    index = [s.name for s in run_case.ships].index(case)
    series = read_csv(REFERENCE / f"irregular_{case}.csv")
    q = np.zeros((series["time_s"].size, 6))
    qd = np.zeros_like(q)
    for m, (name, rate) in enumerate(
        (
            ("heave_m", "heave_rate_mps"),
            ("roll_rad", "roll_rate_rad_s"),
            ("pitch_rad", "pitch_rate_rad_s"),
        )
    ):
        q[:, 2 + m], qd[:, 2 + m] = series[name], series[rate]
    check_ship(run, run_case, index, q, qd)


# ===========================================================================
# Regular wave, interpolation
# ===========================================================================

REGULAR_NAMES = [s.name for s in regular_ships()]


@pytest.mark.parametrize("name", [n for n in REGULAR_NAMES if not n.startswith(("coarse", "rao"))])
def test_regular_wave_closed_form(runs, name):
    """Each regular-wave ship's pose follows the closed-form steady response."""
    case, run = runs("regular")
    check_ship(run, case, REGULAR_NAMES.index(name))


@pytest.mark.parametrize("name", [n for n in REGULAR_NAMES if n.startswith("coarse")])
def test_interpolation_coarse_step(runs, name):
    """step_s 0.2 s: the same closed form within the interpolation bound h^2/8."""
    case, run = runs("regular")
    check_ship(run, case, REGULAR_NAMES.index(name))


# ===========================================================================
# RAO
# ===========================================================================


def test_rao_regular_wave(runs):
    """An RAO ship in one regular wave follows the closed-form RAO response."""
    case, run = runs("regular")
    check_ship(run, case, REGULAR_NAMES.index("rao_regular_mu180"))


@pytest.mark.parametrize("index", [0, 1, 2], ids=["six_dof", "six_dof_plus", "three_dof_moored"])
def test_rao_table_sum(runs, index):
    """RAO tables at their nodes give the closed-form sum over the components."""
    case, run = runs("rao")
    check_ship(run, case, index)


@pytest.mark.parametrize("motion", ["straight", "turning", "accelerating"])
def test_rao_directional_rates(run_pipeline, motion):
    """Compare measured heave rates with the derivative of a directional RAO pose."""
    waves = waves_from([(0.5, 1.0, 1.0, 0.3)])
    table = rao_table([1.0], [20.0, 160.0, 300.0], [0.0, 8.0], ("heave",), 0)
    entry = table["dofs"]["heave"]
    entry["amplitude"] = [[[1.8], [1.3], [1.0]], [[3.4], [2.9], [2.6]]]
    entry["phase_deg"] = [[[0.0], [0.0], [0.0]]] * 2
    ship = Ship("directional", hull("wigley_full"), 0.0, 3.7, method="rao", rao=table)
    case = Case(waves, [ship], np.arange(64) * ship.step, 16)
    name = f"rao-directional-{motion}"
    document = build_document(case, name)
    base = document["models"]["seakeeping_ship0_base"]
    turn = np.deg2rad(2.0) if motion == "turning" else 0.0
    accel = 0.066 if motion == "accelerating" else 0.0
    x0, y0, z0 = ship.base_position()
    if turn:
        base["params"].update(kind="constant_turn_rate", turn_rate_rad_s=float(turn))
    if accel:
        knots = [-1.0, 5.0]
        base["type"] = "curf.simulation.platform.sampled"
        base["params"] = {
            "entity_id": 1101,
            "epoch_gps_ns": EPOCH_NS,
            "times_s": knots,
            "positions_m": [[x0 + ship.speed_mps * t + 0.5 * accel * t**2, y0, z0] for t in knots],
            "velocities_m_s": [[ship.speed_mps + accel * t, 0.0, 0.0] for t in knots],
            "attitudes": [[1, 0, 0, 0]] * 2,
        }
    run = run_pipeline(write_document(document, name), name)
    measured = measured_poses(run, 1)[0]

    def heave(t):
        if turn:
            x = x0 + ship.speed_mps * np.sin(turn * t) / turn
            y = y0 + ship.speed_mps * (1 - np.cos(turn * t)) / turn
        else:
            x = x0 + ship.speed_mps * t + 0.5 * accel * t**2
            y = y0
        # This track stays in the periodic cell between 300 and 380 degrees.
        relative_heading = 361 - np.rad2deg(turn * t)
        rao = 1 + 0.01 * (relative_heading - 300) + 0.2 * (ship.speed_mps + accel * t)
        phase = waves.kx[0] * x + waves.ky[0] * y - waves.omega[0] * t + waves.phase[0]
        return waves.amplitude[0] * rao * np.cos(phase)

    times = measured["times"]
    h = 1e-5
    np.testing.assert_allclose(measured["cg"][:, 2] - z0, heave(times), rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        measured["velocity"][:, 2],
        (heave(times + h) - heave(times - h)) / (2 * h),
        rtol=0,
        atol=2e-6,
    )


# ===========================================================================
# Wigley
# ===========================================================================


def test_wigley_closed_form(runs):
    """The Wigley model at Fn 0.3 in head seas follows the closed-form response."""
    case, run = runs("wigley-model")
    check_ship(run, case, 0)


def test_wigley_report_against_experiment(runs):
    """Compare fitted RAOs with the secondary plot of Gerritsma's experiment."""
    case, run = runs("wigley-model")
    ship = case.ships[0]
    measured = measured_poses(run, 1)[0]
    times = measured["times"]
    heave = measured["cg"][:, 2] - ship.hull.cg_m[2]
    rotation = measured["rotation"]
    pitch = np.arcsin(
        np.clip(-np.einsum("ni,i->n", rotation[:, 2, :], np.array([1.0, 0.0, 0.0])), -1, 1)
    )
    we = encounter(case.waves, ship)
    design = np.hstack((np.cos(np.outer(times, we)), np.sin(np.outer(times, we))))
    elevation = case.waves.c * np.exp(
        1j * (case.waves.kx * ship.position_xy_m[0] + case.waves.ky * ship.position_xy_m[1])
    )
    length = ship.hull.length_m
    # Shi et al., Eq. (38): pitch times hull length / (2 pi wave amplitude).
    scale = {"heave": 1.0, "pitch": length / (2 * np.pi)}
    out = {}
    for name, series in (("heave", heave), ("pitch", pitch)):
        coefficients = np.linalg.lstsq(design, series, rcond=None)[0]
        complex_amplitude = coefficients[: we.size] + 1j * coefficients[we.size :]
        out[name] = np.abs(complex_amplitude / elevation) * scale[name]
    model = {}
    rows = [
        line.split(",")
        for line in EXPERIMENT.read_text().splitlines()
        if line and not line.startswith(("#", "dof"))
    ]
    for dof in ("heave", "pitch"):
        points = [(float(r[1]), float(r[2])) for r in rows if r[0] == dof]
        ratios = np.array([p[0] for p in points])
        values = np.array([p[1] for p in points])
        omega = np.sqrt(G * 2 * np.pi / (ratios * length))
        waves = waves_from([(1.0, 210.0, w, 0.0) for w in omega])
        mode = 2 if dof == "heave" else 4
        rao = np.abs(amplitudes(waves, ship)[:, mode]) * scale[dof]
        nmae = float(np.mean(np.abs(rao - values)) / np.max(values))
        model[dof] = {
            "nmae": nmae,
            "peak_ratio_model": float(ratios[np.argmax(rao)]),
            "peak_ratio_experiment": float(ratios[np.argmax(values)]),
        }
        dense = np.linspace(0.5, 5.0, 451)
        dense_waves = waves_from(
            [(1.0, 210.0, math.sqrt(G * 2 * math.pi / (r * length)), 0.0) for r in dense]
        )
        dense_rao = np.abs(amplitudes(dense_waves, ship)[:, mode]) * scale[dof]
        model[dof]["model_peak"] = (float(dense[np.argmax(dense_rao)]), float(dense_rao.max()))
        model[dof]["model_at_2"] = float(dense_rao[np.argmin(np.abs(dense - 2.0))])
    print("measured RAO at lambda/L", WIGLEY_RATIOS)
    print("  heave/zeta_a", np.round(out["heave"], 4))
    print("  pitch L/(2 pi zeta_a)", np.round(out["pitch"], 4))
    print("model against the experiment:", json.dumps(model, indent=1))
    assert np.all(np.isfinite(out["heave"])) and np.all(np.isfinite(out["pitch"]))


# ===========================================================================
# Flat sea
# ===========================================================================


def test_flat_pose_is_the_base_pose(runs):
    """No components: CG on the track, attitude the track's yaw, velocity the track's, w = 0."""
    case, run = runs("flat")
    poses = measured_poses(run, len(case.ships))
    for s, ship in enumerate(case.ships):
        measured = poses[s]
        expected = compose(
            ship, case.times, np.zeros((case.times.size, 6)), np.zeros((case.times.size, 6))
        )
        np.testing.assert_allclose(measured["cg"], expected["cg"], rtol=0, atol=POSITION_FLOOR_M)
        assert rotation_angle(measured["rotation"], expected["rotation"]).max() <= FLAT_ATTITUDE_RAD
        bound = F32 * max(np.abs(expected["velocity"]).max(), 1.0)
        assert np.abs(measured["velocity"] - expected["velocity"]).max() <= bound
        arms = measured["arm_velocity"]
        np.testing.assert_array_equal(arms, np.repeat(arms[:, :1], 4, axis=1))  # w = 0 exactly


# ===========================================================================
# Determinism, diagnostics
# ===========================================================================

POSE_FILES = ("block-*-carrier-*le", "block-*-pulse-*le")


def files_equal(first, second, patterns=POSE_FILES) -> int:
    """Assert two runs wrote byte-identical files for each pattern; return the file count."""
    count = 0
    for pattern in patterns:
        a, b = sorted(first.files(pattern)), sorted(second.files(pattern))
        assert a and [p.name for p in a] == [p.name for p in b], pattern
        for x, y in zip(a, b, strict=True):
            assert x.read_bytes() == y.read_bytes(), x.name
            count += 1
    return count


def test_determinism_repeat_is_byte_identical(runs):
    """A repeated run writes byte-identical carrier and pulse files."""
    (_, first), (_, second) = runs("determinism"), runs("determinism-repeat")
    print(f"{files_equal(first, second)} files identical")


@pytest.mark.parametrize("tx", [3, 5])
def test_determinism_block_sizes(runs, tx):
    """Every pulse's written positions and velocities bit for bit, whatever the block size."""
    (case, reference), (_, candidate) = runs("determinism"), runs(f"determinism-tx{tx}")
    a, b = sm.written_carriers(reference), sm.written_carriers(candidate)
    assert len(a) == len(b) == case.times.size
    for (ta, pa, va), (tb, pb, vb) in zip(a, b, strict=True):
        assert ta == tb
        np.testing.assert_array_equal(pa, pb)
        np.testing.assert_array_equal(va, vb)


DIAGNOSTIC_NAME = re.compile(r"seakeeping", re.IGNORECASE)


def diagnostics_traces(run) -> list[str]:
    """Files whose name holds 'diagnostic' or 'seakeeping', and log lines naming both."""
    found = [
        str(p)
        for p in run.directory.rglob("*")
        if p.is_file() and re.search(r"diagnostic|seakeeping", p.name, re.I)
    ]
    for log in ("stderr.log", "stdout.log"):
        found += [
            line
            for line in (run.directory / log).read_text().splitlines()
            if DIAGNOSTIC_NAME.search(line) and "diagnostic" in line.lower()
        ]
    return found


@pytest.mark.parametrize("name", ["diagnostics-off", "determinism"], ids=["false", "default"])
def test_diagnostics_off_writes_none(runs, name):
    """diagnostics false, and the default: no diagnostics file and no diagnostics line."""
    _, run = runs(name)
    assert diagnostics_traces(run) == []


def test_diagnostics_on_changes_no_pose(runs):
    """diagnostics true leaves a trace and byte-identical pose files."""
    (_, quiet), (_, verbose) = runs("diagnostics-off"), runs("diagnostics-on")
    traces = diagnostics_traces(verbose)
    print(f"{len(traces)} diagnostics traces, e.g. {traces[:2]}")
    assert traces
    files_equal(quiet, verbose)


# ===========================================================================
# Refusals and the rotation center
# ===========================================================================


def refusal_case(**changes) -> Case:
    """A one-ship regular-wave case with the given Ship field changes."""
    ship = Ship("refused", hull("wigley_full"), 30.0, 4.851, **changes)
    return Case(REGULAR_WAVE, [ship], pulse_times(8, 0.5), 4)


REFUSALS = {
    # name: (case builder, stderr pattern)
    "unknown-method": (lambda: refusal_case(extra={"method": "strip_theory"}), r"method"),
    "periods-and-gm": (
        lambda: refusal_case(extra={"hull.gm_t_m": 0.836, "hull.gm_l_m": 62.1}),
        r"natural_periods|gm_[tl]",
    ),
    "neither-periods-nor-gm": (
        lambda: refusal_case(extra={"hull.natural_periods_s": None}),
        r"natural_periods|gm_[tl]",
    ),
    "zero-damping": (lambda: refusal_case(extra={"hull.damping_ratio.roll": 0.0}), r"damping"),
    "critical-damping": (
        lambda: refusal_case(extra={"hull.damping_ratio.heave": 1.0}),
        r"damping",
    ),
    "zero-step": (lambda: refusal_case(step_s=0.0), r"step"),
    "rao-without-path": (lambda: refusal_case(method="rao"), r"rao"),
    "rao-missing-file": (
        lambda: refusal_case(method="rao", extra={"rao_path": "/nonexistent/rao.json"}),
        r"rao|nonexistent",
    ),
    "rao-unknown-convention": (
        lambda: refusal_case(
            method="rao",
            rao=rao_table(
                [0.5, REGULAR_OMEGA, 1.5], [0.0, 90.0, 180.0, 270.0], None, ("heave",), 1
            ),
            rao_convention="exp(j omega t) maybe",
        ),
        r"convention",
    ),
    "unknown-waterplane": (
        lambda: refusal_case(extra={"hull.waterplane.shape": "triangle"}),
        r"shape|waterplane",
    ),
    "nonpositive-length": (lambda: refusal_case(extra={"hull.length_m": 0.0}), r"length"),
    "negative-period": (
        lambda: refusal_case(extra={"hull.natural_periods_s.pitch": -5.4}),
        r"natural_periods|period",
    ),
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_refusals_bad_parameters(rejected_pipeline, name):
    """curf-run refuses the config and stderr names the offending parameter."""
    build, pattern = REFUSALS[name]
    document = build_document(build(), f"seakeeping-refused-{name}")
    config = write_document(document, f"seakeeping-refused-{name}")
    stderr = rejected_pipeline(config, f"seakeeping-refused-{name}")
    print(stderr[-600:])
    assert re.search(pattern, stderr, re.IGNORECASE), stderr[-2000:]


def test_refusals_missing_sea_slot(rejected_pipeline):
    """A seakeeping model without a sea slot is refused, and stderr names the sea."""
    document = build_document(refusal_case(), "seakeeping-refused-no-sea")
    del document["models"]["seakeeping_ship0"]["models"]["sea"]
    config = write_document(document, "seakeeping-refused-no-sea")
    stderr = rejected_pipeline(config, "seakeeping-refused-no-sea")
    assert re.search(r"\bsea\b", stderr), stderr[-2000:]


ROTATION_CENTER = re.compile(r"rotation[_ ]center|center[_ ]of[_ ]gravity", re.IGNORECASE)


def rotation_center_config(name: str, mesh_center_m) -> str:
    """The PO dihedral of the spotlight FD config on a seakeeping model (Wigley hull)."""
    config = cs.build_dihedral_variant(cs.load_config(test_sar.FD), "po")
    models = config["models"]
    mesh = models[cs.MESH_MODEL]
    mesh["params"]["body"] = {"rotation_center_m": [float(v) for v in mesh_center_m]}
    entity = models[cs.MESH_MOTION_MODEL]["params"].get("entity_id", 101)
    epoch = mesh["params"]["epoch_gps_ns"]
    schedules = [
        stage["models"]
        for stage in config["stages"].values()
        if stage["type"] == "curf.simulation.stage.schedule"
    ]
    ship = Ship(
        "rotation_center",
        hull("wigley_full"),
        0.0,
        0.0,
        position_xy_m=tuple(float(v) for v in test_sar.TARGET_M[:2]),
    )
    params = ship.params(entity, None)
    base = ship.base_model(entity + 1000)
    base["params"]["reference_epoch_gps_ns"] = epoch
    base["params"]["position_m"][2] = float(test_sar.TARGET_M[2]) + ship.hull.cg_m[2]
    sea = copy.deepcopy(REGULAR_WAVE.yaml())
    sea["epoch_gps_ns"] = epoch
    sea["components"][0]["amplitude_m"] = 0.05
    models[cs.MESH_MOTION_MODEL] = {
        "type": SEAKEEPING,
        "models": {
            "base": "rotation_center_base",
            "sea": "rotation_center_sea",
            "timeline": schedules[0]["timeline"],
        },
        "params": params,
    }
    models["rotation_center_base"] = base
    models["rotation_center_sea"] = {"type": COMPONENTS, "params": sea}
    path = CONFIG_DIRECTORY / name / "config.yaml"
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    body = yaml.dump(config, Dumper=cs._ConfigDumper, sort_keys=False, default_flow_style=False)
    (ROOT / path).write_text(
        "# Generated by test_seakeeping.py from the spotlight FD config.\n" + body
    )
    return str(path)


def test_rotation_center_matching_mesh_runs(run_pipeline):
    """body.rotation_center_m equal to the hull's center of gravity: the run succeeds."""
    config = rotation_center_config("seakeeping-rotation-center-match", hull("wigley_full").cg_m)
    run_pipeline(config, "seakeeping-rotation-center-match")


@pytest.mark.parametrize(
    "offset", [(0.0, 0.0, 0.25), (0.25, 0.0, 0.0)], ids=["vertical", "longitudinal"]
)
def test_rotation_center_mismatch_refused(rejected_pipeline, offset):
    """A rotation center 0.25 m from the center of gravity is refused, naming both."""
    center = np.asarray(hull("wigley_full").cg_m) + np.asarray(offset)
    name = f"seakeeping-rotation-center-off-{'z' if offset[2] else 'x'}"
    stderr = rejected_pipeline(rotation_center_config(name, center), name)
    print(stderr[-600:])
    assert ROTATION_CENTER.search(stderr), stderr[-2000:]
