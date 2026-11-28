# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference values for the ship-sea SAR review: FP64 numpy only, no GPU, no cuRF output.

Every value comes from closed-form or linear theory evaluated here:

- `particulars`: the feeder (the closed feeder mesh: waterline section, keel, top) and its fixed
  seakeeping parameters (study/ships.py FEEDER, where they are derived).
- `seawater`: Meissner-Wentz Fresnel at the review's grazing angles, the sub-grid sigma_h at the
  0.5 m spacing, Miller-Brown rho, the four-path factors and the sub-grid bias bound.
- `motion`: linear wave-follower statistics (the wave-follower transfer functions) of heave, roll,
  pitch and their rates on the plugin's directional spectrum (the numpy port), and their
  acceptance intervals for a T-second pose record of the FFT sea (Rayleigh bins on the
  coarsest lattice the cascade rule allows; Monte Carlo quantiles).
- `doppler`: the line-of-sight velocity spread over each hull (5 sigma) and the azimuth
  displacement R v / V it implies, for sizing the images.
- `clutter_kernel`: the azimuth smear of sea-clutter patches (velocity bunching and the
  speckle coherence time) and the range blur of the shadow edge.
- `dark_profiles`: the masked and shadowed sea behind the feeder at rest on its track,
  averaged over the hull's azimuth window and blurred, with the kernel bracket x0.5..x2.
- `hull_sea_go`: an incoherent geometric-optics estimate of the feeder's hull-sea double
  bounce on the resolved sea (report only).

- `patch_counts`: masked + shadowed clutter patches per TX row for the feeder at rest
  (`lattice_count`) and the SD of that count when every patch is tested at its displaced surface
  point (`count_sd_monte_carlo`, a Monte Carlo of the clutter's sea band).

The functions `dark_mask`, `dark_profile`, `lattice_count`, `count_sd_monte_carlo`, `occluded`
and `los_velocity_envelope` are also the review script's: it calls them with the poses of the
pose runs (motion and alongside cases).

    python ss5_reference.py --output ss5_reference.json

Run inside the development container from the checkout (it imports the ship-sea study and, through
it, the sea-clutter study ports; reads the mesh in place, read-only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.special import erfc

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1]
sys.path.insert(0, str(EXAMPLE / "study"))
sys.path.insert(0, str(EXAMPLE.parent / "sea-clutter-sar" / "study"))  # kudryavtsev

import ss0_common as common  # noqa: E402  (first: it puts the sea-clutter study on sys.path)
import kudryavtsev  # noqa: E402  (sea-clutter study)
import permittivity  # noqa: E402
import roughness  # noqa: E402
import ships  # noqa: E402
from ss0_common import GRAVITY_MPS2, SPEED_OF_LIGHT_MPS, sea_spectrum  # noqa: E402

# --- fixed review settings ------------------------------------------------------------------

FREQUENCY_HZ = 9.65e9
K_RADAR = 2.0 * math.pi * FREQUENCY_HZ / SPEED_OF_LIGHT_MPS
WAVELENGTH_M = SPEED_OF_LIGHT_MPS / FREQUENCY_HZ
ALTITUDE_M = 4000.0
PLATFORM_SPEED_MPS = 150.0
GRAZING_DEG = (30.0, 10.0)
SEA_SPACING_M = 0.5            # scene_sbr surface_patch.spacing_m default
PATCH_SPACING_M = 1.0          # sea clutter patches (sea-clutter-sar)
SHIP_SPEED_MPS = common.SHIP_SPEED_MPS   # 4 m/s (study/ships.py)
RECORD_S = 1800.0              # pose-run record
DAMPING = np.array([0.25, 0.08, 0.25])
ADDED_MASS = 0.5
TAIL = 1.0e-4                  # two-sided acceptance quantiles of the motion statistics
MC_DRAWS = 200_000
MODEL_ALLOWANCE = 0.03         # the C++ table and quadrature against linear theory
HAMMING_BROADENING = 1.30
GROUND_RESOLUTION_M = 1.0
INTEGRATION_ANGLE = HAMMING_BROADENING * WAVELENGTH_M / (2.0 * GROUND_RESOLUTION_M)

# Body frame: x bow, y port, z up, z = 0 the design waterline. The radar is on the port beam.
# mu: the waves' travel direction from the bow, counterclockwise (the study's conventions).
HEADINGS_DEG = {"upwind": 90.0, "crosswind": 180.0}


def sea_of(name: str, mu_deg: float):
    if name == "ss3":
        return sea_spectrum.sea_parameters(3, mu_deg)
    if name == "ss5":
        return sea_spectrum.sea_parameters(5, mu_deg)
    if name == "swell":  # the sea-clutter study's swell, light local wind
        return sea_spectrum.sea_parameters(3, mu_deg, tp_s=14.0, gamma=7.0, spreading_s_max=75.0,
                                           wind_speed_mps=3.0)
    raise ValueError(name)


MOTION_CASES = {
    "feeder-ss3-upwind": ("feeder", "ss3", 90.0, SHIP_SPEED_MPS),     # also both feeders of the alongside case
    "feeder-ss3-crosswind": ("feeder", "ss3", 180.0, SHIP_SPEED_MPS),
    "feeder-ss5-upwind": ("feeder", "ss5", 90.0, SHIP_SPEED_MPS),
    "feeder-ss5-crosswind": ("feeder", "ss5", 180.0, SHIP_SPEED_MPS),
    "moored-swell": ("feeder", "swell", 90.0, 0.0),
}


def slant_range_m(grazing_deg: float) -> float:
    return ALTITUDE_M / math.sin(math.radians(grazing_deg))


def aperture_s(grazing_deg: float) -> float:
    return slant_range_m(grazing_deg) * INTEGRATION_ANGLE / PLATFORM_SPEED_MPS


def to_radar(grazing_deg: float) -> np.ndarray:
    """Unit vector from the ship toward the radar, body frame (radar on the port beam)."""
    psi = math.radians(grazing_deg)
    return np.array([0.0, math.cos(psi), math.sin(psi)])


# --- hulls ------------------------------------------------------------------------------------

class Hull:
    def __init__(self, name: str = "feeder"):
        self.name = name
        p = ships.particulars(name)
        mesh = ships.load_obj(p.obj)
        self.length_m, self.beam_m, self.draft_m = p.length_m, p.beam_m, p.draft_m
        self.periods_s = np.array(p.periods_s)
        self.cg_m = np.array(ships.FEEDER["center_of_gravity_m"])
        self.hull_points = p.hull           # convex hull vertices (mesh frame)
        self.bounds = p.bounds
        self.triangles = mesh.vertices[mesh.triangles]
        self.hydrostatics = ships.hydrostatics(mesh)

    def summary(self) -> dict:
        return {"length_m": self.length_m, "beam_m": self.beam_m, "draft_m": self.draft_m,
                "center_of_gravity_m": self.cg_m.tolist(),
                "natural_periods_s": {"heave": self.periods_s[0], "roll": self.periods_s[1],
                                      "pitch": self.periods_s[2]},
                "damping_ratio": {"heave": DAMPING[0], "roll": DAMPING[1], "pitch": DAMPING[2]},
                "waterplane": {"shape": "rectangle", "points": [64, 16]},
                "bounds_m": self.bounds.tolist(), "top_m": float(self.bounds[1][2]),
                "block_coefficient": ships.FEEDER["block_coefficient"],
                "gm_over_beam": ships.FEEDER["gm_ratio"], "hydrostatics": self.hydrostatics}


# --- linear wave-follower statistics -----------------------------------------------------------

def transfer(hull: Hull, k, theta, speed_mps: float):
    """G_m = H_m(omega_e) W_m(k) for heave, roll, pitch, body frame,
    ship along +x at speed_mps; theta the absolute travel direction of the wave."""
    kx, ky = k * np.cos(theta), k * np.sin(theta)
    a, b = 0.5 * kx * hull.length_m, 0.5 * ky * hull.beam_m
    t = hull.draft_m
    w_heave = ships._sinc(a) * ships._sinc(b) * np.exp(-k * t)
    w_roll = (-6j / hull.beam_m) * ships._sinc(a) * ships._sinc_derivative(b) * np.exp(-k * t / 2)
    w_pitch = (6j / hull.length_m) * ships._sinc_derivative(a) * ships._sinc(b) * np.exp(-k * t / 2)
    omega = np.sqrt(GRAVITY_MPS2 * k)
    omega_e = omega - speed_mps * kx
    w = 2.0 * math.pi / hull.periods_s
    z = DAMPING
    h_heave = ((w[0] ** 2 - ADDED_MASS * omega_e ** 2 - 2j * z[0] * w[0] * omega_e)
               / (w[0] ** 2 - omega_e ** 2 - 2j * z[0] * w[0] * omega_e))
    h_roll = w[1] ** 2 / (w[1] ** 2 - omega_e ** 2 - 2j * z[1] * w[1] * omega_e)
    h_pitch = w[2] ** 2 / (w[2] ** 2 - omega_e ** 2 - 2j * z[2] * w[2] * omega_e)
    return np.stack([h_heave * w_heave, h_roll * w_roll, h_pitch * w_pitch]), omega_e


def motion_moments(hull: Hull, sea, speed_mps: float) -> dict:
    """Covariances of (heave, roll, pitch) and of their rates; spectral mean periods."""
    k_min, k_max = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    grid = sea_spectrum.polar_grid(k_min, k_max, panels=800)
    theta = grid.angle + sea.direction_rad
    phi = sea_spectrum.polar_density(sea, grid.k, theta)
    measure = grid.weight * grid.k ** 2 * phi
    g, omega_e = transfer(hull, grid.k, theta, speed_mps)
    cov = np.array([[float(np.sum(measure * np.real(g[i] * np.conj(g[j])))) for j in range(3)]
                    for i in range(3)])
    rate = np.array([[float(np.sum(measure * omega_e ** 2 * np.real(g[i] * np.conj(g[j]))))
                      for j in range(3)] for i in range(3)])
    m1 = [float(np.sum(measure * np.abs(omega_e) * np.abs(g[i]) ** 2)) for i in range(3)]
    eta = float(np.sum(measure))
    return {"cov": cov, "rate_cov": rate, "m1": m1, "eta_variance_m2": eta,
            "mean_period_s": [2.0 * math.pi * cov[i, i] / m1[i] for i in range(3)]}


def lattice_lines(hull: Hull, sea, speed_mps: float, size_m: float, record_s: float, k_top: float):
    """Bins of a periodic FFT tile of side size_m (k = 2 pi (i, j) / size_m) within
    [k_min, k_top), each a complex-Gaussian wave with variance Phi dk^2 (h0 as in
    ocean_surface, c = 2 h0), grouped into lines of |omega_e| one record resolution
    2 pi / record_s wide. Returns the line frequencies and, per line, the summed variances of the 3 DOFs and of their rates."""
    k_min, _ = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    dk = 2.0 * math.pi / size_m
    n = int(math.ceil(k_top / dk))
    i = np.arange(-n, n + 1)
    kx, ky = np.meshgrid(i * dk, i * dk)
    k = np.hypot(kx, ky)
    keep = (k >= k_min) & (k < k_top)
    kx, ky, k = kx[keep], ky[keep], k[keep]
    theta = np.arctan2(ky, kx)
    variance = sea_spectrum.wavenumber_density(sea, kx, ky) * dk * dk
    g, omega_e = transfer(hull, k, theta, speed_mps)
    weights = np.abs(g) ** 2 * variance[None, :]
    rate_weights = weights * omega_e[None, :] ** 2
    resolution = 2.0 * math.pi / record_s
    line = np.floor(np.abs(omega_e) / resolution).astype(np.int64)
    unique, index = np.unique(line, return_inverse=True)
    sums = np.zeros((6, unique.size))
    for row in range(3):
        np.add.at(sums[row], index, weights[row])
        np.add.at(sums[3 + row], index, rate_weights[row])
    freq = np.zeros(unique.size)
    np.add.at(freq, index, weights[0] * np.abs(omega_e))
    freq = np.where(sums[0] > 0, freq / np.where(sums[0] > 0, sums[0], 1.0), (unique + 0.5) * resolution)
    return freq, sums, int(k.size)


def k_top_for(hull: Hull, sea, speed_mps: float) -> float:
    """The wavenumber below which every DOF and rate holds all but 1e-7 of its variance."""
    k_min, k_max = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    grid = sea_spectrum.polar_grid(k_min, k_max, panels=800)
    theta = grid.angle + sea.direction_rad
    phi = sea_spectrum.polar_density(sea, grid.k, theta)
    g, omega_e = transfer(hull, grid.k, theta, speed_mps)
    top = k_min
    for weight in list(np.abs(g) ** 2) + list(np.abs(g) ** 2 * omega_e ** 2):
        per_k = np.sum(grid.weight * grid.k ** 2 * phi * weight, axis=1)
        cumulative = np.cumsum(per_k) / per_k.sum()
        top = max(top, float(grid.k[np.searchsorted(cumulative, 1.0 - 1.0e-7), 0]))
    return min(1.2 * top, k_max)


def acceptance(hull: Hull, sea, speed_mps: float, moments: dict, seed: int) -> dict:
    """Two-sided TAIL quantiles of sigma_hat / sigma_theory for the 3 DOFs and rates, and of the
    heave and roll mean period, on the coarsest tile the cascade rule allows
    (L0 >= 4 * 2 pi / k_min, the ocean_surface cascade rule): fewest bins, widest spread."""
    k_min, _ = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    size = 4.0 * 2.0 * math.pi / k_min
    k_top = k_top_for(hull, sea, speed_mps)
    freq, sums, bins = lattice_lines(hull, sea, speed_mps, size, RECORD_S, k_top)
    theory = np.concatenate([np.diag(moments["cov"]), np.diag(moments["rate_cov"])])
    quadrature = []
    for factor in (1.0, 2.0, 3.0):
        _, s, _ = lattice_lines(hull, sea, speed_mps, factor * size, RECORD_S, k_top)
        quadrature.append(np.abs(np.sqrt(s.sum(axis=1) / theory) - 1.0))
    quadrature = np.max(np.array(quadrature), axis=0)
    rng = np.random.default_rng(seed)
    ratios, periods = [], []
    chunk = 10_000
    for _ in range(MC_DRAWS // chunk):
        e = rng.exponential(size=(chunk, freq.size))
        p = e @ sums.T                                     # (chunk, 6)
        ratios.append(np.sqrt(p / sums.sum(axis=1)[None, :]))
        m1 = e @ (sums[:3] * freq[None, :]).T
        periods.append(2.0 * math.pi * p[:, :3] / m1)
    ratios, periods = np.concatenate(ratios), np.concatenate(periods)
    names = ["heave", "roll", "pitch", "heave_rate", "roll_rate", "pitch_rate"]
    out = {"tile_m": size, "k_top_rad_m": k_top, "bins": bins, "lines": int(freq.size),
           "record_s": RECORD_S, "draws": MC_DRAWS, "tail": TAIL, "dofs": {}}
    for column, name in enumerate(names):
        low, high = np.quantile(ratios[:, column], [TAIL, 1.0 - TAIL])
        allowance = float(quadrature[column]) + MODEL_ALLOWANCE
        accept = [float(low) * (1.0 - allowance), float(high) * (1.0 + allowance)]
        out["dofs"][name] = {"sigma_theory": float(math.sqrt(theory[column])),
                             "quantiles": [float(low), float(high)],
                             "quadrature_allowance": float(quadrature[column]),
                             "accept_ratio": accept,
                             "hard": bool(accept[0] >= 0.5 and accept[1] <= 2.0)}
    for column, name in enumerate(["heave", "roll"]):
        low, high = np.quantile(periods[:, column], [TAIL, 1.0 - TAIL])
        out["dofs"][name]["mean_period_theory_s"] = moments["mean_period_s"][column]
        out["dofs"][name]["mean_period_accept_s"] = [float(low) * (1 - MODEL_ALLOWANCE),
                                                    float(high) * (1 + MODEL_ALLOWANCE)]
    return out


# --- line-of-sight velocity over the hull -------------------------------------------------------

def los_coefficients(points_rel_cg: np.ndarray, grazing_deg: float) -> np.ndarray:
    """a(r) with v_toward_radar = a . (heave_rate, roll_rate, pitch_rate) for small angles,
    body frame, radar on the port beam: u . (z_dot e_z + omega x r), omega = (roll_rate,
    pitch_rate, 0); u . (omega x r) = omega . (r x u)."""
    psi = math.radians(grazing_deg)
    s, c = math.sin(psi), math.cos(psi)
    r = points_rel_cg
    return np.stack([np.full(len(r), s), r[:, 1] * s - r[:, 2] * c, -r[:, 0] * s], axis=1)


def los_sigma(hull: Hull, rate_cov: np.ndarray, grazing_deg: float) -> dict:
    a = los_coefficients(hull.hull_points - hull.cg_m, grazing_deg)
    sigma = np.sqrt(np.einsum("ni,ij,nj->n", a, rate_cov, a))
    r_over_v = slant_range_m(grazing_deg) / PLATFORM_SPEED_MPS
    return {"sigma_max_mps": float(sigma.max()), "sigma_cg_mps": float(math.sqrt(a[0, 0] ** 2 * rate_cov[0, 0])),
            "r_over_v_s": r_over_v, "displacement_5sigma_m": float(5.0 * r_over_v * sigma.max())}


def los_velocity_envelope(points_world: np.ndarray, velocities_world: np.ndarray,
                          to_radar_unit: np.ndarray) -> tuple[float, float]:
    """Review helper: the range [min, max] of the line-of-sight velocity (positive away from
    the radar) over posed hull points and times, given their world
    velocities (v + omega x r from the pose run). Image displacement = -R v / V."""
    v = -(velocities_world @ to_radar_unit)
    return float(v.min()), float(v.max())


# --- sea clutter smear and the masked and shadowed sea -----------------------------------------

def clutter_kernel(sea_name: str, mu_deg: float, grazing_deg: float) -> dict:
    """Azimuth smear of clutter patches: velocity bunching (R/V) sigma_vr of the patch band
    [k_min, pi / patch spacing) and the speckle coherence time of the unresolved bands
    (sea-clutter-sar make_review.coherence_time, recomputed); range blur of a shadow edge from the
    resolved elevation (sigma_eta / tan psi), the choppy displacement (sigma_eta) and 1 m."""
    sea = sea_of(sea_name, mu_deg)
    psi = math.radians(grazing_deg)
    incidence = 0.5 * math.pi - psi
    look_from_wave = math.radians(-90.0 - mu_deg)   # radar -> scene is -y (body); from travel dir
    k_min, _ = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    patch_band = sea_spectrum.band_moments(sea, [k_min, math.pi / PATCH_SPACING_M], look_from_wave,
                                           incidence, panels=300)[0]
    sigma_vr = math.sqrt(patch_band["velocity_los"])
    # unresolved: sea [pi/patch, 2 pi) plus the short-wave spectrum [2 pi, k_r / 4)
    sea_band = sea_spectrum.band_moments(sea, [math.pi / PATCH_SPACING_M, 2 * math.pi], look_from_wave,
                                         incidence, panels=200)[0]
    along, across, vertical = sea_band["velocity_up"], sea_band["velocity_cross"], sea_band["velocity_vertical"]
    spectrum = kudryavtsev.ShortWaveSpectrum(kudryavtsev.wind_from_speed(sea.wind_speed_mps))
    edges = np.linspace(math.log(2 * math.pi), math.log(K_RADAR / 4), 801)
    k = np.exp(0.5 * (edges[1:] + edges[:-1]))[:, None]
    phi = (np.arange(360) + 0.5) * (2 * math.pi / 360) - math.pi
    weight = (edges[1] - edges[0]) * (2 * math.pi / 360)
    scale = kudryavtsev.angular_frequency(k) ** 2 / k ** 2
    sat = spectrum.saturation(k, phi[None, :])
    along += float(np.sum(weight * scale * sat * np.cos(phi) ** 2))
    across += float(np.sum(weight * scale * sat * np.sin(phi) ** 2))
    vertical += float(np.sum(weight * scale * sat))
    los = (math.sin(incidence) ** 2 * (along * math.cos(look_from_wave) ** 2
                                       + across * math.sin(look_from_wave) ** 2)
           + math.cos(incidence) ** 2 * vertical)
    tau_c = WAVELENGTH_M / (2 * math.sqrt(2) * math.pi * math.sqrt(los))
    r_over_v = slant_range_m(grazing_deg) / PLATFORM_SPEED_MPS
    smear_coherence = WAVELENGTH_M * slant_range_m(grazing_deg) / (2 * PLATFORM_SPEED_MPS * tau_c)
    sigma_eta = math.sqrt(roughness.band_variance(sea, k_min, 2 * math.pi))
    sigma_x = math.hypot(r_over_v * sigma_vr, smear_coherence / 2.355)
    sigma_y = math.sqrt((sigma_eta / math.tan(psi)) ** 2 + sigma_eta ** 2 + (GROUND_RESOLUTION_M / 2.355) ** 2)
    return {"sigma_vr_mps": sigma_vr, "bunching_sigma_m": r_over_v * sigma_vr, "tau_c_s": tau_c,
            "coherence_smear_m": smear_coherence, "sigma_eta_m": sigma_eta,
            "kernel_sigma_azimuth_m": sigma_x, "kernel_sigma_range_m": sigma_y}


def clip_above_water(triangles: np.ndarray) -> np.ndarray:
    """The parts of triangles (n, 3, 3) with z >= 0, as triangles (m, 3, 3)."""
    z = triangles[:, :, 2]
    above = z >= 0.0
    count = above.sum(axis=1)
    out = [triangles[count == 3]]
    for wanted in (1, 2):
        sel = triangles[count == wanted]
        if sel.size == 0:
            continue
        a = (sel[:, :, 2] >= 0.0)
        # rotate each triangle so that vertex 0 is the odd one (above for 1, below for 2)
        odd = np.argmax(a if wanted == 1 else ~a, axis=1)
        order = (odd[:, None] + np.arange(3)[None, :]) % 3
        t = np.take_along_axis(sel, order[:, :, None], axis=1)
        p0, p1, p2 = t[:, 0], t[:, 1], t[:, 2]

        def cut(p, q):
            s = (p[:, 2] / (p[:, 2] - q[:, 2]))[:, None]
            return p + s * (q - p)

        c1, c2 = cut(p0, p1), cut(p0, p2)
        if wanted == 1:
            out.append(np.stack([p0, c1, c2], axis=1))
        else:
            out.append(np.stack([c1, p1, p2], axis=1))
            out.append(np.stack([c1, p2, c2], axis=1))
    return np.concatenate(out)


def dark_mask(triangles_world: np.ndarray, to_radar_unit: np.ndarray, origin_xy, pixel_m: float,
              shape) -> np.ndarray:
    """Ground points (pixel centers on z = 0) whose ray toward the radar meets the hull above
    water: the masked waterline footprint and the shadow (the clutter's classes on a flat sea). Each
    above-water triangle is projected along the ray onto z = 0 and rasterized."""
    tri = clip_above_water(triangles_world)
    u = np.asarray(to_radar_unit, dtype=float)
    proj = tri[:, :, :2] - (tri[:, :, 2:3] / u[2]) * u[None, None, :2]
    ny, nx = shape
    mask = np.zeros(shape, dtype=bool)
    x0, y0 = origin_xy
    lo = np.floor((proj.min(axis=1) - [x0, y0]) / pixel_m - 0.5).astype(np.int64)
    hi = np.ceil((proj.max(axis=1) - [x0, y0]) / pixel_m - 0.5).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [nx - 1, ny - 1])
    valid = np.all(hi >= lo, axis=1)
    proj, lo, hi = proj[valid], lo[valid], hi[valid]
    sizes = (hi[:, 0] - lo[:, 0] + 1) * (hi[:, 1] - lo[:, 1] + 1)
    start = 0
    while start < len(proj):
        stop = start + max(1, int(np.searchsorted(np.cumsum(sizes[start:]), 20_000_000)))
        p, l, h, s = proj[start:stop], lo[start:stop], hi[start:stop], sizes[start:stop]
        owner = np.repeat(np.arange(len(p)), s)
        offset = np.arange(s.sum()) - np.repeat(np.cumsum(s) - s, s)
        width = (h[:, 0] - l[:, 0] + 1)[owner]
        ix = l[owner, 0] + offset % width
        iy = l[owner, 1] + offset // width
        px = x0 + (ix + 0.5) * pixel_m
        py = y0 + (iy + 0.5) * pixel_m
        a, b, c = p[owner, 0], p[owner, 1], p[owner, 2]

        def edge(u0, u1):
            return (u1[:, 0] - u0[:, 0]) * (py - u0[:, 1]) - (u1[:, 1] - u0[:, 1]) * (px - u0[:, 0])

        e0, e1, e2 = edge(a, b), edge(b, c), edge(c, a)
        inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | ((e0 <= 0) & (e1 <= 0) & (e2 <= 0))
        mask[iy[inside], ix[inside]] = True
        start = stop
    return mask


def dark_profile(mask_mean: np.ndarray, origin_xy, pixel_m: float, window_x, bin_edges_y,
                 sigma_x_m: float, sigma_y_m: float) -> np.ndarray:
    """Predicted p(y) = 1 - (window mean of the blurred mean mask) per range bin: the ratio of
    with-hull to no-hull clutter intensity on a homogeneous sea (check G6)."""
    blurred = ndimage.gaussian_filter(mask_mean.astype(float), (sigma_y_m / pixel_m, sigma_x_m / pixel_m),
                                      mode="constant")
    ny, nx = mask_mean.shape
    x = origin_xy[0] + (np.arange(nx) + 0.5) * pixel_m
    y = origin_xy[1] + (np.arange(ny) + 0.5) * pixel_m
    cols = (x >= window_x[0]) & (x <= window_x[1])
    out = []
    for low, high in zip(bin_edges_y[:-1], bin_edges_y[1:]):
        rows = (y >= low) & (y < high)
        out.append(1.0 - float(blurred[np.ix_(rows, cols)].mean()))
    return np.array(out)


def ground_frame(points_body: np.ndarray, cg_body: np.ndarray, shift_x: float = 0.0) -> np.ndarray:
    """Body -> ship-centered ground frame used for the profiles: X along the track (azimuth),
    Y positive away from the radar, z up; the ship sails along -X with port toward -Y
    (heading 180 deg: a proper rotation), its center of gravity over the origin."""
    r = points_body - cg_body * np.array([1.0, 1.0, 0.0])
    out = np.empty_like(r)
    out[..., 0] = -r[..., 0] + shift_x
    out[..., 1] = -r[..., 1]
    out[..., 2] = r[..., 2]
    return out


def lattice_count(triangles_world: np.ndarray, to_radar_unit: np.ndarray, half_extent_m: float = 256.0):
    """Masked-or-shadowed clutter patches of a 1 m patch lattice centered on the origin
    (centers at half-integers, the clutter's classes on a flat sea) and the boundary length (m)."""
    n = int(2 * half_extent_m)
    mask = dark_mask(triangles_world, to_radar_unit, (-half_extent_m, -half_extent_m), 1.0, (n, n))
    boundary = (np.count_nonzero(mask[1:, :] != mask[:-1, :]) + np.count_nonzero(mask[:, 1:] != mask[:, :-1]))
    return int(mask.sum()), float(boundary)


def count_tolerance(count: float, boundary_m: float, sea_name: str, grazing_deg: float) -> dict:
    """Relative tolerance of a run's masked + shadowed patch-row total against lattice_count.
    The clutter tests each patch at its displaced surface point, so the boundary moves by
    sigma_b = sqrt((sigma_eta / tan psi)^2 + sigma_eta^2) in segments one correlation length
    l_c = lambda_p / 4 long: SD of the count = sigma_b sqrt(P l_c) (one TX row; rows are not
    averaged, conservative). Tolerance = 4 SD / count + 0.02 (lattice and rounding)."""
    sea = sea_of(sea_name, 90.0)
    k_min, _ = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    sigma_eta = math.sqrt(roughness.band_variance(sea, k_min, 2 * math.pi))
    sigma_b = math.hypot(sigma_eta / math.tan(math.radians(grazing_deg)), sigma_eta)
    peak_wavelength = 2 * math.pi * GRAVITY_MPS2 / sea.peak_rad_s ** 2
    sd = sigma_b * math.sqrt(boundary_m * peak_wavelength / 4.0)
    return {"sigma_boundary_m": sigma_b, "correlation_m": peak_wavelength / 4.0, "count_sd": sd,
            "relative_tolerance": 4.0 * sd / count + 0.02}


def displacement_fields(sea, size_m: float, rng):
    """One realization of the linear sea sampled as the clutter samples it (band [k_min, pi /
    patch spacing)): elevation and choppy horizontal displacement on a periodic size_m grid at
    the patch spacing, from complex-Gaussian bins with variance Phi dk^2 (as in ocean_surface)."""
    n = int(round(size_m / PATCH_SPACING_M))
    dk = 2.0 * math.pi / size_m
    k1 = np.fft.fftfreq(n, d=1.0 / n) * dk
    kx, ky = np.meshgrid(k1, k1)
    k = np.hypot(kx, ky)
    k_min, _ = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    band = (k >= k_min) & (k < math.pi / PATCH_SPACING_M)
    variance = np.where(band, sea_spectrum.wavenumber_density(sea, kx, ky) * dk * dk, 0.0)
    c = np.sqrt(variance) * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape))
    safe = np.where(k > 0, k, 1.0)
    eta = np.real(np.fft.ifft2(c) * n * n)
    dx = np.real(np.fft.ifft2(-1j * kx / safe * c) * n * n)
    dy = np.real(np.fft.ifft2(-1j * ky / safe * c) * n * n)
    return eta, dx, dy


def count_sd_monte_carlo(fine_mask: np.ndarray, origin_xy, pixel_m: float, sea, grazing_deg: float,
                         realizations: int, seed: int, half_extent_m: float = 256.0) -> dict:
    """SD of the masked + shadowed patch count of one TX row when each patch is tested at its
    displaced surface point (x + D, eta) instead of (x, 0): the flat-sea mask looked up at
    (x + D_x, y + D_y + eta cot psi) (ground frame, Y away from the radar). The mean count equals
    the flat count (a random shift preserves area); the SD is the tolerance's scale."""
    rng = np.random.default_rng(seed)
    cot = 1.0 / math.tan(math.radians(grazing_deg))
    centers = np.arange(-half_extent_m + 0.5, half_extent_m, PATCH_SPACING_M)
    px, py = np.meshgrid(centers, centers)
    ny, nx = fine_mask.shape
    counts = []
    for _ in range(realizations):
        eta, dx, dy = displacement_fields(sea, 4.0 * half_extent_m, rng)
        m = len(centers)
        sl = slice(0, m)
        x = px + dx[sl, sl]
        y = py + dy[sl, sl] + eta[sl, sl] * cot
        ix = np.floor((x - origin_xy[0]) / pixel_m).astype(np.int64)
        iy = np.floor((y - origin_xy[1]) / pixel_m).astype(np.int64)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        counts.append(int(fine_mask[iy[inside], ix[inside]].sum()))
    counts = np.array(counts, dtype=float)
    return {"mean": float(counts.mean()), "sd": float(counts.std(ddof=1)), "realizations": realizations}


def static_counts(hull: Hull) -> dict:
    """Per-row masked + shadowed patch counts for the feeder on its track at rest (17 times
    across the aperture; the moored ship's is the middle one), with the tolerance per sea."""
    out = {}
    for grazing in GRAZING_DEG:
        u = np.array([0.0, -math.cos(math.radians(grazing)), math.sin(math.radians(grazing))])
        counts, boundaries = [], []
        for t in np.linspace(-0.5, 0.5, 17) * aperture_s(grazing):
            c, b = lattice_count(ground_frame(hull.triangles, hull.cg_m, shift_x=-SHIP_SPEED_MPS * t), u)
            counts.append(c)
            boundaries.append(b)
        entry = {"per_row_mean": float(np.mean(counts)), "per_row_moored": counts[8],
                 "per_row_min": int(min(counts)), "per_row_max": int(max(counts)),
                 "boundary_m": float(np.mean(boundaries))}
        pixel = 0.25
        origin = (-260.0, -260.0)
        fine = dark_mask(ground_frame(hull.triangles, hull.cg_m), u, origin, pixel, (2080, 2080))
        flat = float(fine.sum()) * pixel * pixel
        entry["flat_area_m2"] = flat
        directions = {"upwind": -90.0, "crosswind": 0.0}   # ground frame: Y away from the radar
        for index, (sea_name, heading) in enumerate([("ss3", "upwind"), ("ss3", "crosswind"),
                                                     ("ss5", "upwind"), ("ss5", "crosswind"),
                                                     ("swell", "upwind")]):
            sea = sea_of(sea_name, directions[heading])
            mc = count_sd_monte_carlo(fine, origin, pixel, sea, grazing, 100, 7000 + index + int(grazing))
            bound = count_tolerance(entry["per_row_mean"], entry["boundary_m"], sea_name, grazing)
            mc["relative_tolerance"] = 4.0 * mc["sd"] / entry["per_row_mean"] + 0.02
            mc["boundary_bound"] = bound
            entry[f"{sea_name}-{heading}"] = mc
        out[f"{int(grazing)}deg"] = entry
    return out


def static_dark_profiles(hull: Hull, kernels: dict) -> dict:
    """Profiles for the feeder on its track without wave motion (the no-motion clutter runs):
    the mask averaged over 17 times across the aperture (the hull moves SHIP_SPEED * t along
    the track), then dark_profile with the kernel at x0.5, x1 and x2."""
    pixel = 0.5
    origin = (-520.0, -80.0)
    shape = (int(400 / pixel), int(1040 / pixel))
    bins = np.arange(-40.0, 260.0 + 1e-9, 8.0)
    half_length = 0.5 * hull.length_m
    out = {}
    for grazing in GRAZING_DEG:
        u = np.array([0.0, -math.cos(math.radians(grazing)), math.sin(math.radians(grazing))])
        times = np.linspace(-0.5, 0.5, 17) * aperture_s(grazing)
        masks = []
        for t in times:
            tri = ground_frame(hull.triangles, hull.cg_m, shift_x=-SHIP_SPEED_MPS * t)
            masks.append(dark_mask(tri, u, origin, pixel, shape))
        mean = np.mean(np.array(masks, dtype=float), axis=0)
        at_rest = masks[len(masks) // 2]
        y = origin[1] + (np.arange(shape[0]) + 0.5) * pixel
        x = origin[0] + (np.arange(shape[1]) + 0.5) * pixel
        cols = np.abs(x) <= half_length
        column_fraction = at_rest[:, cols].mean(axis=1)
        dark_rows = np.nonzero(at_rest[:, cols].any(axis=1))[0]
        for key, kernel in kernels.items():
            if not key.endswith(f"-{int(grazing)}deg"):
                continue
            source = at_rest.astype(float) if key.startswith("swell") else mean  # moored: no track
            profiles = {}
            for factor in (0.5, 1.0, 2.0):
                profiles[factor] = dark_profile(source, origin, pixel, (-half_length, half_length), bins,
                                                factor * kernel["kernel_sigma_azimuth_m"],
                                                factor * kernel["kernel_sigma_range_m"])
            p_min = np.minimum.reduce(list(profiles.values()))
            p_max = np.maximum.reduce(list(profiles.values()))
            near_side = -0.5 * hull.beam_m
            far_end = float(y[dark_rows].max())
            regions = {"near": [near_side - 40.0, near_side - 8.0], "dark": [near_side - 8.0, far_end + 8.0],
                       "far": [far_end + 16.0, far_end + 48.0]}
            fractions = {}
            for name, (low, high) in regions.items():
                values = [1.0 - float(dark_profile(source, origin, pixel, (-half_length, half_length),
                                                   np.array([low, high]),
                                                   factor * kernel["kernel_sigma_azimuth_m"],
                                                   factor * kernel["kernel_sigma_range_m"])[0])
                          for factor in (0.5, 1.0, 2.0)]
                fractions[name] = {"y_m": [low, high], "F_nominal": values[1], "F_min": min(values),
                                   "F_max": max(values)}
            out[key] = {"regions": fractions,
                        "bin_edges_y_m": bins.tolist(), "p_nominal": profiles[1.0].tolist(),
                        "p_min": p_min.tolist(), "p_max": p_max.tolist(),
                        "core_bins": int(np.sum(p_max <= 0.25)),
                        "clear_bins": int(np.sum(p_min >= 0.9))}
        out[f"geometry-{int(grazing)}deg"] = {
            "dark_far_end_m": float(y[dark_rows].max()) if dark_rows.size else None,
            "half_window_far_end_m": float(y[np.nonzero(column_fraction >= 0.5)[0]].max()),
            "top_over_tan_psi_m": float((hull.bounds[1][2]) / math.tan(math.radians(grazing))),
            "waterline_far_side_m": float(0.5 * hull.beam_m)}
    return out


# --- incoherent hull-sea double bounce (report only) ------------------------------------------

def occluded(origins: np.ndarray, directions: np.ndarray, t_max: np.ndarray, triangles: np.ndarray,
             chunk: int = 64) -> np.ndarray:
    """Moller-Trumbore: does each segment origin + t d, 0 < t < t_max, meet a triangle?"""
    v0, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    out = np.zeros(len(origins), dtype=bool)
    for start in range(0, len(origins), chunk):
        o = origins[start:start + chunk, None, :]
        d = directions[start:start + chunk, None, :]
        p = np.cross(d, e2[None])
        det = np.einsum("rnk,nk->rn", p, e1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - v0[None]
        u = np.einsum("rnk,rnk->rn", s, p) * inv
        q = np.cross(s, e1[None])
        v = np.einsum("rnk,rnk->rn", d, q) * inv
        t = np.einsum("nk,rnk->rn", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < t_max[start:start + chunk, None])
        out[start:start + chunk] = hit.any(axis=1)
    return out


def mesh_slope_variances(sea) -> tuple[float, float]:
    """Slope variances (along x, along y of the body frame) of a 0.5 m lattice sampling the
    resolved band [k_min, pi / 0.5): finite differences, (2 sin(k_i D / 2) / D)^2."""
    k_min, k_max = sea_spectrum.band_limits(sea, SEA_SPACING_M)
    grid = sea_spectrum.polar_grid(k_min, k_max, panels=600)
    theta = grid.angle + sea.direction_rad
    phi = sea_spectrum.polar_density(sea, grid.k, theta)
    measure = grid.weight * grid.k ** 2 * phi
    d = SEA_SPACING_M
    fx = (2.0 * np.sin(grid.k * np.cos(theta) * d / 2) / d) ** 2
    fy = (2.0 * np.sin(grid.k * np.sin(theta) * d / 2) / d) ** 2
    return float(np.sum(measure * fx)), float(np.sum(measure * fy))


def smith_shadowing(grazing_rad, slope_sigma):
    mu = np.tan(grazing_rad) / (math.sqrt(2.0) * slope_sigma)
    lam = 0.5 * (np.exp(-mu ** 2) / (mu * math.sqrt(math.pi)) - erfc(mu))
    return 1.0 / (1.0 + lam)


def hull_sea_go(hull: Hull, eps: complex) -> dict:
    """<sigma> of the hull-sea double bounce (both orders, coherent pair: x4) on the resolved
    sea, geometric optics: per above-water facet facing the radar, the sea footprint it sees in
    its mirror direction d times the GO bistatic coefficient pi |Gamma rho_sub|^2 p(zeta) / m_z^4
    at the specular slope zeta that sends the radar's ray along d. Facet centroids are tested
    for occlusion toward the radar and toward the footprint."""
    tri = clip_above_water(hull.triangles)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    keep = area > 1e-8
    tri, cross, area = tri[keep], cross[keep], area[keep]
    n = cross / (2.0 * area[:, None])
    centroid = tri.mean(axis=1)
    out = {}
    np.seterr(divide="ignore", invalid="ignore")
    for grazing in GRAZING_DEG:
        u = to_radar(grazing)
        un = n @ u
        d = u[None, :] - 2.0 * un[:, None] * n
        valid = (un > 1e-3) & (d[:, 2] > 1e-3) & (centroid[:, 2] > 1e-3)
        m = d + u[None, :]
        m /= np.linalg.norm(m, axis=1)[:, None]
        mz = np.where(np.abs(m[:, 2]) > 1e-9, m[:, 2], 1e-9)
        zeta_x, zeta_y = -m[:, 0] / mz, -m[:, 1] / mz
        footprint = area * np.abs(np.einsum("nk,nk->n", n, d)) / np.abs(d[:, 2])
        sin_local = m @ u
        # occlusion, only for facets whose slope is within 6 sigma of the widest sea
        candidate = valid & (np.hypot(zeta_x, zeta_y) < 1.2)
        idx = np.nonzero(candidate)[0]
        offset = centroid[idx] + 1e-3 * n[idx]
        blocked_radar = occluded(offset, np.repeat(u[None, :], len(idx), axis=0),
                                 np.full(len(idx), 1.0e4), hull.triangles)
        to_sea = -d[idx]
        t_sea = centroid[idx, 2] / d[idx, 2] - 1e-3
        blocked_sea = occluded(offset, to_sea, t_sea, hull.triangles)
        clear = np.zeros(len(n), dtype=bool)
        clear[idx] = ~(blocked_radar | blocked_sea)
        for sea_name in ("ss3", "ss5"):
            for heading, mu in HEADINGS_DEG.items():
                sea = sea_of(sea_name, mu)
                sxx, syy = mesh_slope_variances(sea)
                short = kudryavtsev.ShortWaveSpectrum(kudryavtsev.wind_from_speed(sea.wind_speed_mps))
                band = short.slope_variances(2 * math.pi, K_RADAR / 4)
                c2, s2 = math.cos(math.radians(mu)) ** 2, math.sin(math.radians(mu)) ** 2
                full_xx = sxx + band["up"] * c2 + band["cross"] * s2
                full_yy = syy + band["up"] * s2 + band["cross"] * c2
                pdf_full = (np.exp(-0.5 * (zeta_x ** 2 / full_xx + zeta_y ** 2 / full_yy))
                            / (2 * math.pi * math.sqrt(full_xx * full_yy)))
                sigma_h = roughness.subgrid_sigma_m(sea, SEA_SPACING_M)
                rho = roughness.miller_brown(K_RADAR * sigma_h * sin_local)
                pdf = np.exp(-0.5 * (zeta_x ** 2 / sxx + zeta_y ** 2 / syy)) / (2 * math.pi * math.sqrt(sxx * syy))
                gh, gv = permittivity.fresnel(eps, np.arcsin(np.clip(sin_local, 0, 1)))
                shadow = smith_shadowing(math.radians(grazing), math.sqrt(syy)) ** 2
                for pol, gamma in (("hh", gh), ("vv", gv)):
                    sigma0 = math.pi * np.abs(gamma) ** 2 * rho ** 2 * pdf / m[:, 2] ** 4
                    total = float(np.sum(np.where(clear, 4.0 * sigma0 * footprint, 0.0)))
                    no_sub = float(np.sum(np.where(clear, 4.0 * math.pi * np.abs(gamma) ** 2 * pdf
                                                   / m[:, 2] ** 4 * footprint, 0.0)))
                    full = float(np.sum(np.where(clear, 4.0 * math.pi * np.abs(gamma) ** 2 * pdf_full
                                                 / m[:, 2] ** 4 * footprint, 0.0)))
                    out[f"{sea_name}-{heading}-{int(grazing)}deg-{pol}"] = {
                        "sigma_dbsm": 10 * math.log10(total) if total > 0 else None,
                        "sigma_with_smith_dbsm": 10 * math.log10(total * shadow) if total > 0 else None,
                        "sigma_subgrid_kept_dbsm": 10 * math.log10(no_sub) if no_sub > 0 else None,
                        "sigma_full_slope_dbsm": 10 * math.log10(full) if full > 0 else None,
                        "model_minus_full_slope_db": 10 * math.log10(total / full) if full > 0 and total > 0 else None,
                        "full_slope_sigma_x": math.sqrt(full_xx), "full_slope_sigma_y": math.sqrt(full_yy),
                        "slope_sigma_x": math.sqrt(sxx), "slope_sigma_y": math.sqrt(syy),
                        "facets": int(clear.sum())}
    return out


# --- sea water, roughness and the four-path factors ---------------------------------------------

def seawater_table(eps: complex) -> dict:
    out = {"permittivity": [eps.real, eps.imag], "frequency_hz": FREQUENCY_HZ}
    for grazing in GRAZING_DEG:
        psi = math.radians(grazing)
        gh, gv = permittivity.fresnel(eps, psi)
        for sea_name in ("ss3", "ss5", "swell"):
            sea = sea_of(sea_name, 90.0)
            sigma_h = roughness.subgrid_sigma_m(sea, SEA_SPACING_M)
            k_min, _ = sea_spectrum.band_limits(sea, SEA_SPACING_M)
            sigma_eta = math.sqrt(roughness.band_variance(sea, k_min, 2 * math.pi))
            rho = float(roughness.miller_brown(K_RADAR * sigma_h * math.sin(psi)))
            rho_total = float(roughness.miller_brown(K_RADAR * math.hypot(sigma_h, sigma_eta) * math.sin(psi)))
            entry = {"gamma_h_abs": float(abs(gh)), "gamma_v_abs": float(abs(gv)),
                     "sigma_h_subgrid_m": sigma_h, "sigma_eta_resolved_m": sigma_eta,
                     "rho_mb": rho, "rho_mb_sq_db": 20 * math.log10(rho),
                     "coherent_total_rho_sq_db": 20 * math.log10(rho_total),
                     "subgrid_bias_bound_db_per_bounce": -20 * math.log10(rho),
                     "below_minus_10_db": bool(20 * math.log10(rho) < -10.0)}
            for pol, g in (("hh", abs(gh)), ("vv", abs(gv))):
                a_model, a_full = g * rho, g
                entry[f"four_path_{pol}_model_db"] = 10 * math.log10(1 + 4 * a_model ** 2 + a_model ** 4)
                entry[f"four_path_{pol}_subgrid_kept_db"] = 10 * math.log10(1 + 4 * a_full ** 2 + a_full ** 4)
            entry["hh_over_vv_per_bounce_db"] = 20 * math.log10(abs(gh) / abs(gv))
            out[f"{sea_name}-{int(grazing)}deg"] = entry
    return out


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    eps = complex(permittivity.sea_water_permittivity(FREQUENCY_HZ))
    hulls = {"feeder": Hull("feeder")}
    result = {"settings": {"frequency_hz": FREQUENCY_HZ, "altitude_m": ALTITUDE_M,
                           "platform_speed_mps": PLATFORM_SPEED_MPS, "grazing_deg": GRAZING_DEG,
                           "aperture_s": {int(g): aperture_s(g) for g in GRAZING_DEG},
                           "slant_range_m": {int(g): slant_range_m(g) for g in GRAZING_DEG},
                           "sea_spacing_m": SEA_SPACING_M, "ship_speed_mps": SHIP_SPEED_MPS,
                           "record_s": RECORD_S, "tail": TAIL, "model_allowance": MODEL_ALLOWANCE},
              "particulars": {name: hull.summary() for name, hull in hulls.items()},
              "seawater": seawater_table(eps)}
    motion, doppler = {}, {}
    for index, (case, (ship, sea_name, mu, speed)) in enumerate(MOTION_CASES.items()):
        hull, sea = hulls[ship], sea_of(sea_name, mu)
        moments = motion_moments(hull, sea, speed)
        motion[case] = {"ship": ship, "sea": sea_name, "mu_deg": mu, "speed_mps": speed,
                        "eta_sigma_m": math.sqrt(moments["eta_variance_m2"]),
                        "sigma": {"heave_m": math.sqrt(moments["cov"][0, 0]),
                                  "roll_deg": math.degrees(math.sqrt(moments["cov"][1, 1])),
                                  "pitch_deg": math.degrees(math.sqrt(moments["cov"][2, 2]))},
                        "rate_cov": moments["rate_cov"], "mean_period_s": moments["mean_period_s"],
                        "acceptance": acceptance(hull, sea, speed, moments, seed=20261106 + index)}
        doppler[case] = {f"{int(g)}deg": los_sigma(hull, moments["rate_cov"], g) for g in GRAZING_DEG}
    result["motion"], result["doppler"] = motion, doppler
    kernels = {}
    for sea_name in ("ss3", "ss5"):
        for heading, mu in HEADINGS_DEG.items():
            for grazing in GRAZING_DEG:
                kernels[f"{sea_name}-{heading}-{int(grazing)}deg"] = clutter_kernel(sea_name, mu, grazing)
    kernels["swell-upwind-30deg"] = clutter_kernel("swell", 90.0, 30.0)
    result["clutter_kernel"] = kernels
    result["dark_profiles"] = static_dark_profiles(hulls["feeder"], kernels)
    result["patch_counts"] = static_counts(hulls["feeder"])
    result["hull_sea_go"] = hull_sea_go(hulls["feeder"], eps)
    result["seconds"] = time.time() - started
    args.output.write_text(json.dumps(jsonable(result), indent=1) + "\n")
    print(f"wrote {args.output} in {result['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
