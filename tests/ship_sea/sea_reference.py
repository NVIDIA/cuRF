# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP64 host references for the hull-sea checks of test_sea.py.

Everything here is closed-form theory or independent numerics written for the tests; nothing is
taken from implementation code or C++ output:

- sea-water permittivity: Meissner-Wentz 2004 with the 2012 update of eps_s and nu_1, read from
  the COEFFICIENTS file (meissner_wentz_coefficients.json);
- Fresnel reflection in the scalar convention Gamma_H -> -1 and Gamma_V -> +1 as |eps| -> oo;
- the coherent roughness factors (Ament, Miller-Brown);
- the polarization of a reflection sequence, anchored to the complex_scene sign convention
  (docs/explanation/simulation/physics/complex-scene-scattering.md: PEC plate +, PEC dihedral -
  for E along the fold and + across it, PEC trihedral -);
- the retro-reflecting apertures of the calm-sea shapes (image theory, exact for flat faces);
- closed solids on a rectilinear grid (boundary faces of filled cells: closed by construction);
- the explicit-component Gaussian seas of the Monte Carlo and the anchoring check, and the exact
  ensemble covariance that sets the Monte Carlo standard error.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, special

ROOT = Path(__file__).resolve().parents[2]
COEFFICIENTS = (
    ROOT
    / "examples/simulation/scenarios/maritime/ship-sea-sar/study/reference"
    / "meissner_wentz_coefficients.json"
)
C0 = 299792458.0
G = 9.80665
CONDUCTIVITY_FACTOR = 17.97510  # 1/(2 pi eps_0) in GHz m/S, MW04 eq. (6)
UP = np.array([0.0, 0.0, 1.0])


def unit(vector) -> np.ndarray:
    """The unit vector along `vector`."""
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def wavenumber(frequency_hz: float) -> float:
    """The free-space wavenumber 2 pi f / c in rad/m."""
    return 2.0 * math.pi * frequency_hz / C0


# ---------------------------------------------------------------------------
# Sea water
# ---------------------------------------------------------------------------


def _coefficients() -> dict:
    return json.loads(COEFFICIENTS.read_text())


def sea_water_permittivity(
    frequency_hz: float, temperature_c: float = 15.0, salinity_psu: float = 35.0
) -> complex:
    """eps' - j eps'' (eps'' >= 0) of sea water.

    MW04 eqs. (6)-(8), (11)-(17) with MW12 (29)-(30).
    """
    coefficients = _coefficients()
    a = coefficients["pure_water"]["a"]
    b = coefficients["sea_water_MW2004"]["b"]
    b_prime = coefficients["sea_water_MW2012_update"]["b0_b1_b2"]
    d = coefficients["sea_water_MW2012_update"]["d"]
    t, s = float(temperature_c), float(salinity_psu)
    eps_s0 = (3.70886e4 - 8.2168e1 * t) / (4.21854e2 + t)
    eps_10 = a[0] + a[1] * t + a[2] * t**2
    nu_10 = (45.0 + t) / (a[3] + a[4] * t + a[5] * t**2)
    eps_inf0 = a[6] + a[7] * t
    nu_20 = (45.0 + t) / (a[8] + a[9] * t + a[10] * t**2)
    eps_s = eps_s0 * math.exp(b_prime[0] * s + b_prime[1] * s**2 + b_prime[2] * t * s)
    nu_1 = nu_10 * (1.0 + s * (d[0] + d[1] * t + d[2] * t**2 + d[3] * t**3 + d[4] * t**4))
    eps_1 = eps_10 * math.exp(b[6] * s + b[7] * s**2 + b[8] * t * s)
    nu_2 = nu_20 * (1.0 + s * (b[9] + b[10] * t))
    eps_inf = eps_inf0 * (1.0 + s * (b[11] + b[12] * t))
    sigma_35 = 2.903602 + 8.607e-2 * t + 4.738817e-4 * t**2 - 2.991e-6 * t**3 + 4.3047e-9 * t**4
    r15 = s * (37.5109 + 5.45216 * s + 1.4409e-2 * s**2) / (1004.75 + 182.283 * s + s**2)
    alpha0 = (6.9431 + 3.2841 * s - 9.9486e-2 * s**2) / (84.850 + 69.024 * s + s**2)
    alpha1 = 49.843 - 0.2276 * s + 0.198e-2 * s**2
    sigma = sigma_35 * r15 * (1.0 + alpha0 * (t - 15.0) / (alpha1 + t))
    nu = frequency_hz / 1e9
    return complex(
        (eps_s - eps_1) / (1.0 + 1j * nu / nu_1)
        + (eps_1 - eps_inf) / (1.0 + 1j * nu / nu_2)
        + eps_inf
        - 1j * sigma * CONDUCTIVITY_FACTOR / nu
    )


def fresnel(eps: complex, grazing_rad):
    """(Gamma_H, Gamma_V) in the grazing form, principal root."""
    sin_psi = np.sin(grazing_rad)
    root = np.sqrt(eps - np.cos(grazing_rad) ** 2 + 0j)
    return (sin_psi - root) / (sin_psi + root), (eps * sin_psi - root) / (eps * sin_psi + root)


def ament(x):
    """rho_A(x) = exp(-2 x^2), the Ament factor."""
    return np.exp(-2.0 * np.asarray(x, dtype=float) ** 2)


def miller_brown(x):
    """rho_MB(x) = exp(-2 x^2) I0(2 x^2), the Miller-Brown factor."""
    return special.i0e(2.0 * np.asarray(x, dtype=float) ** 2)


def roughness(model: str, x):
    """The roughness factor of the named model at x."""
    return {"ament": ament, "miller_brown": miller_brown}[model](x)


# ---------------------------------------------------------------------------
# Polarization of a reflection sequence (complex_scene sign convention)
# ---------------------------------------------------------------------------


def radar_basis(look) -> tuple[np.ndarray, np.ndarray]:
    """(H, V) for a look direction (radar toward the scene): H horizontal, V = H x look."""
    look = unit(look)
    h = unit(np.cross(UP, look))
    return h, unit(np.cross(h, look))


def sequence_factor(look, faces, gamma_h: complex = -1.0, gamma_v: complex = 1.0) -> dict:
    """Co-polarized factor {hh, vv} of a retro-reflecting sequence of plane reflections.

    faces: ("pec", outward normal) or ("sea", None); the sea is horizontal with normal +z.
    A PEC face maps E to 2 (n.E) n - E. The sea maps the TE part (along n x d) by Gamma_H and
    the TM part by Gamma_V times its PEC image, so the sea equals the PEC face when
    (Gamma_H, Gamma_V) = (-1, +1). The factor is -p.E_out (the overall sign that makes a PEC
    plate +1); S = factor * sqrt(4 pi) A / lambda.
    """
    out = {}
    for pol, vector in zip(("hh", "vv"), radar_basis(look), strict=True):
        direction, field = unit(look), vector.astype(complex)
        for kind, normal in faces:
            n = UP if kind == "sea" else unit(normal)
            assert direction @ n < 0, f"face {kind} {normal} is not lit along {direction}"
            pec = lambda e, n=n: 2.0 * (n @ e) * n - e  # noqa: E731
            if kind == "sea":
                te = unit(np.cross(n, direction))
                along = te @ field
                tm = field - along * te
                field = gamma_h * along * te + gamma_v * pec(tm)
            else:
                field = pec(field)
            direction = direction - 2.0 * (direction @ n) * n
        assert np.allclose(direction, -unit(look), atol=1e-12), "the sequence is not retro"
        out[pol] = complex(-(vector @ field))
    return out


# ---------------------------------------------------------------------------
# Closed solids on a rectilinear grid
# ---------------------------------------------------------------------------


def grid_solid(breaks, filled) -> np.ndarray:
    """Boundary triangles [N, 3, 3] of the union of filled grid cells, outward and counterclockwise.

    breaks = (xs, ys, zs) ascending; filled = set of (i, j, k) cells. Every boundary face is one
    grid rectangle (two triangles), so the surface is conforming and closed by construction.
    """
    breaks = [np.asarray(b, dtype=float) for b in breaks]
    triangles = []
    for cell in sorted(filled):
        for axis in range(3):
            u, w = (axis + 1) % 3, (axis + 2) % 3
            for side in (0, 1):
                neighbor = list(cell)
                neighbor[axis] += 1 if side else -1
                if tuple(neighbor) in filled:
                    continue
                corner = [breaks[a][cell[a]] for a in range(3)]
                corner[axis] = breaks[axis][cell[axis] + side]
                quad = []
                for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = list(corner)
                    p[u] = breaks[u][cell[u] + du]
                    p[w] = breaks[w][cell[w] + dw]
                    quad.append(p)
                if not side:  # e_u x e_w = +e_axis: reverse for the low side
                    quad = quad[::-1]
                triangles += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    return np.array(triangles, dtype=float)


def open_edge_count(triangles: np.ndarray) -> int:
    """Edges used by exactly one triangle after welding bitwise-equal vertices."""
    index: dict[tuple, int] = {}
    edges: dict[tuple, int] = {}
    for triangle in triangles:
        ids = [index.setdefault(tuple(map(float, v)), len(index)) for v in triangle]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = (min(ids[a], ids[b]), max(ids[a], ids[b]))
            edges[key] = edges.get(key, 0) + 1
    return sum(1 for count in edges.values() if count == 1)


def normals(triangles: np.ndarray) -> np.ndarray:
    """The unit normals of the triangles (right-handed vertex order)."""
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def enclosed_volume(triangles: np.ndarray) -> float:
    """Signed volume by the divergence theorem (positive for an outward closed surface)."""
    return float(
        np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    )


# ---------------------------------------------------------------------------
# Calm-sea apertures (projected on the plane normal to the look; retro paths only)
# ---------------------------------------------------------------------------


def wall_aperture(width_m: float, height_m: float, grazing_rad: float) -> float:
    """Wall-sea dihedral, both orders: 2 w h cos psi (every point of the face above water)."""
    return 2.0 * width_m * height_m * math.cos(grazing_rad)


def step_apertures(width_m, deck_m, top_m, setback_m, grazing_rad) -> dict:
    """The stepped hull: lower front F1 to the deck, superstructure front F2 set back by setback_m.

    In the plane of incidence every face is vertical (normal toward the radar) or horizontal, so
    every exit is retro or leaves upward away from the radar. Lit heights on the faces:
    F1-sea: the whole of F1 above water; F2-deck: the first setback tan(psi) of F2 above the deck
    (the deck catches the rays); F2-sea: the rest of F2, whose rays clear the deck edge.
    """
    tan_psi, cos_psi = math.tan(grazing_rad), math.cos(grazing_rad)
    f2 = top_m - deck_m
    deck_band = min(setback_m * tan_psi, f2)
    return {
        "f1_sea": 2.0 * width_m * deck_m * cos_psi,
        "f2_deck": 2.0 * width_m * deck_band * cos_psi,
        "f2_sea": 2.0 * width_m * max(0.0, f2 - deck_band) * cos_psi,
    }


def corner_aperture(arm_m: float, height_m: float, grazing_rad: float) -> float:
    """Vertical-fold right dihedral seen along its bisector, standing in the sea: triple bounces.

    The walls (both vertical) reverse the horizontal direction for every ray entering the opening
    (opening W = sqrt(2) arm; a ray at lateral offset q runs 2|q| between the walls); the sea
    reverses the vertical. Unfolded in height, the ray zeta(u) = zeta0 - u tan(psi) must meet both
    walls within [-h, h] (|zeta| is the height): the band of zeta0 has length 2h - 2|q| tan(psi).
    A = cos(psi) integral over |q| <= W/2 = cos(psi) (2 h W - W^2 tan(psi) / 2).
    """
    width = math.sqrt(2.0) * arm_m
    assert width * math.tan(grazing_rad) < 2.0 * height_m
    return math.cos(grazing_rad) * (2.0 * height_m * width - width**2 * math.tan(grazing_rad) / 2.0)


def line_distance(point, origin, direction) -> float:
    """Distance from a point to the line through origin along direction."""
    offset = np.asarray(point, float) - np.asarray(origin, float)
    d = unit(direction)
    return float(np.linalg.norm(offset - (offset @ d) * d))


# ---------------------------------------------------------------------------
# Explicit-component Gaussian seas (Monte Carlo, anchoring)
# ---------------------------------------------------------------------------


def jonswap_shape(omega, omega_p, gamma):
    """S(omega) up to a constant: omega^-5 exp(-1.25 (omega_p/omega)^4) gamma^r."""
    omega = np.asarray(omega, dtype=float)
    width = np.where(omega <= omega_p, 0.07, 0.09)
    r = np.exp(-((omega - omega_p) ** 2) / (2.0 * width**2 * omega_p**2))
    return omega**-5 * np.exp(-1.25 * (omega_p / omega) ** 4) * gamma**r


def jonswap_normalization(gamma: float) -> float:
    """A_gamma: the JONSWAP normalization.

    int S d omega = Hs^2/16 for S = A (5/16) Hs^2 wp^4 w^-5 exp(-1.25 (wp/w)^4) gamma^r.
    """

    def integrand(u):
        return 5.0 * float(jonswap_shape(u, 1.0, gamma))  # (5/16) Hs^2 over Hs^2/16, wp = 1

    low, _ = integrate.quad(integrand, 0.05, 1.0, epsabs=0, epsrel=1e-13, limit=400)
    high, _ = integrate.quad(integrand, 1.0, np.inf, epsabs=0, epsrel=1e-13, limit=400)
    return 1.0 / (low + high)


def subgrid_sigma_m(hs_m: float, tp_s: float, gamma: float, k_max: float) -> float:
    """sigma_h of the band [k_max, 1000 k_max) of a JONSWAP sea (closed form)."""
    k_p = (2.0 * math.pi / tp_s) ** 2 / G
    assert math.sqrt(k_max / k_p) >= 3.4, "gamma^r = 1 above k_max"
    a_gamma = jonswap_normalization(gamma)
    band = math.exp(-1.25 * (k_p / (1000.0 * k_max)) ** 2) - math.exp(-1.25 * (k_p / k_max) ** 2)
    return math.sqrt(a_gamma * hs_m**2 / 16.0 * band)


class ComponentSea:
    """A fixed grid of wave components (frequency x direction) with mean powers P_j.

    Each realization draws c_j = sqrt(2 P_j) xi_j, xi_j complex standard normal, so every
    component is Gaussian and the sea is exactly Gaussian with variance sum(P_j). The ensemble
    covariance of the elevation at a point is sum_j P_j cos(omega_j tau) (no dependence on the
    point), which sets the Monte Carlo standard error exactly.
    """

    def __init__(self, omega, direction_deg, power):
        self.omega = np.asarray(omega, dtype=float)
        self.direction_deg = np.asarray(direction_deg, dtype=float)
        self.power = np.asarray(power, dtype=float)

    @classmethod
    def jonswap(cls, tp_s, gamma, s_max, toward_deg, omega_band, n_freq, n_dir, grid_seed):
        """64 x 16-style grid: jittered bins, cos^2s(theta/2) spreading, unit variance."""
        rng = np.random.Generator(np.random.PCG64(grid_seed))
        omega_p = 2.0 * math.pi / tp_s
        edges = np.linspace(omega_band[0], omega_band[1], n_freq + 1)
        omega = edges[:-1] + rng.uniform(size=n_freq) * np.diff(edges)
        theta_edges = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_dir + 1)
        theta = theta_edges[:-1] + rng.uniform(size=n_dir) * np.diff(theta_edges)
        spread = np.abs(np.cos(theta / 2.0)) ** (2.0 * s_max)
        spread /= spread.sum()
        power = np.outer(jonswap_shape(omega, omega_p, gamma) * np.diff(edges), spread)
        power /= power.sum()
        w, t = np.meshgrid(omega, theta, indexing="ij")
        return cls(w.ravel(), toward_deg + np.degrees(t.ravel()), power.ravel())

    def scaled(self, variance_m2: float) -> ComponentSea:
        """The same sea with its power scaled to the given elevation variance."""
        return ComponentSea(
            self.omega, self.direction_deg, self.power * variance_m2 / self.power.sum()
        )

    @property
    def variance_m2(self) -> float:
        """The elevation variance, the sum of the component powers."""
        return float(self.power.sum())

    @property
    def k(self) -> np.ndarray:
        """The deep-water wavenumbers omega^2 / g of the components."""
        return self.omega**2 / G

    def correlation(self, lag_s) -> np.ndarray:
        """c(tau) = sum P cos(omega tau) / sum P, the ensemble correlation of the elevation."""
        lag = np.asarray(lag_s, dtype=float)
        return np.cos(np.multiply.outer(lag, self.omega)) @ self.power / self.variance_m2

    def realization(self, seed: int) -> list[dict]:
        """One draw as curf.ocean_surface.components rows.

        eta = sum a cos(k.x - w t + phase).
        """
        rng = np.random.Generator(np.random.PCG64(seed))
        xi = (
            rng.standard_normal(self.omega.size) + 1j * rng.standard_normal(self.omega.size)
        ) / math.sqrt(2.0)
        amplitude = np.sqrt(2.0 * self.power) * np.abs(xi)
        phase = np.angle(xi)
        return [
            {
                "amplitude_m": float(a),
                "direction_deg": float(d),
                "angular_frequency_rad_s": float(w),
                "phase_rad": float(p),
            }
            for a, d, w, p in zip(amplitude, self.direction_deg, self.omega, phase, strict=True)
        ]


def projected_cosine_variance(x: float, correlation) -> np.ndarray:
    """Cov(cos phi_1, cos phi_2) for phi = a h, h Gaussian, a^2 sigma^2 = 4 x^2, correlation c."""
    q = 4.0 * x * x
    return math.exp(-q) * (np.cosh(q * np.asarray(correlation, dtype=float)) - 1.0)


def monte_carlo_standard_error(x: float, seeds: int, times_s, sea: ComponentSea) -> float:
    """SE of the mean of cos(phi) over `seeds` independent realizations x the given sample times.

    The sea is the same realization at every time of a seed; the samples of a seed are jointly
    Gaussian with the ensemble correlation c(t_p - t_q), so
    Var = (1 / (S T^2)) sum_{p,q} Cov(c_pq) with Cov from projected_cosine_variance. Averaging
    the field over the specular strip only lowers it, so this is an upper bound.
    """
    times = np.asarray(times_s, dtype=float)
    lags = times[:, None] - times[None, :]
    cov = projected_cosine_variance(x, sea.correlation(lags.ravel())).reshape(lags.shape)
    return math.sqrt(float(cov.sum()) / (seeds * times.size**2))


# ---------------------------------------------------------------------------
# Finite-range physical optics of a double bounce
# ---------------------------------------------------------------------------


def _reflect_field(kind: str, normal, direction, field, eps):
    """Reflected (direction, field) at a PEC face or the sea (Fresnel at the local angle)."""
    n = UP if kind == "sea" else unit(normal)
    out = direction - 2.0 * (direction @ n) * n
    if kind != "sea":
        return out, 2.0 * (n @ field) * n - field
    gamma_h, gamma_v = fresnel(eps, math.asin(-(direction @ n)))
    te = unit(np.cross(n, direction))
    along = te @ field
    tm = field - along * te
    return out, gamma_h * along * te + gamma_v * (2.0 * (n @ tm) * n - tm)


def po_sequence(radar, faces, point, polarization: str, eps, observe: str = "radar") -> complex:
    """Co-polarized PO field of one exit point of a reflection sequence, radar at finite range.

    faces: [(kind, outward normal, a point of the plane), ...] in path order, the last the exit
    face; kind "pec" or "sea" (normal +z). The path through `point` is the image-source path: the
    hit on face j lies on the line from the radar's image in faces 0..j to the next hit. The
    transmitted wave leaves the radar with the radar's H or V for its own direction and reflects
    specularly (PEC, or Fresnel at the local angle) at every face before the exit. The exit face
    carries the PO currents of the total field, J = n x (H_i + H_r) and M = -n x (E_i + E_r)
    (PEC: J = 2 n x H_i, M = 0), and radiates E ~ (I - s s) J - s x M toward s.
    observe "radar": s toward the radar, what a monostatic receiver sees; "specular": s along
    the exit's specular direction, which is image theory. Returns -p.E with p the radar's same
    polarization for the received direction (the overall sign of sequence_factor). A common
    factor 2 cos(theta) per unit area remains, so use ratios.
    """
    radar, point = np.asarray(radar, float), np.asarray(point, float)
    planes = [
        ("sea", UP, np.asarray(o, float)) if k == "sea" else (k, unit(n), np.asarray(o, float))
        for k, n, o in faces
    ]
    images = [radar]
    for _, n, o in planes[:-1]:
        images.append(images[-1] - 2.0 * ((images[-1] - o) @ n) * n)
    hits = [point]
    for j in range(len(planes) - 2, -1, -1):
        _, n, o = planes[j]
        start, end = images[j + 1], hits[0]
        t = ((o - start) @ n) / ((end - start) @ n)
        if not 0.0 < t < 1.0:
            raise ValueError("no image-source path of this order through the point")
        hits.insert(0, start + t * (end - start))
    direction = unit(hits[0] - radar)
    h, v = radar_basis(direction)
    field = (h if polarization == "hh" else v).astype(complex)
    for j, (kind, n, _) in enumerate(planes[:-1]):
        _, field = _reflect_field(kind, n, direction, field, eps)
        direction = unit(hits[j + 1] - hits[j])
    kind, n, _ = planes[-1]
    out, reflected = _reflect_field(kind, n, direction, field, eps)
    if kind == "sea":
        current = np.cross(n, np.cross(direction, field) + np.cross(out, reflected))
        magnetic = -np.cross(n, field + reflected)
    else:
        current = np.cross(n, 2.0 * np.cross(direction, field))
        magnetic = np.zeros(3, dtype=complex)
    s = unit(radar - point) if observe == "radar" else out
    radiated = current - (s @ current) * s - np.cross(s, magnetic)
    h_rx, v_rx = radar_basis(-unit(radar - point))
    return complex(-((h_rx if polarization == "hh" else v_rx) @ radiated))


def po_ratios(radar, faces, point, eps) -> tuple[complex, complex]:
    """(VV/HH seen at the radar, VV/HH along the specular exit) of one exit point."""
    at = {
        o: [po_sequence(radar, faces, point, p, eps, o) for p in ("hh", "vv")]
        for o in ("radar", "specular")
    }
    return at["radar"][1] / at["radar"][0], at["specular"][1] / at["specular"][0]
