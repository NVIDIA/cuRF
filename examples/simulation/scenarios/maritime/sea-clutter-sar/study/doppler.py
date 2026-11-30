# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 1: one or two Bragg carriers per patch, from a semi-analytic Doppler spectrum.

Per case (band, polarization, U10, look, incidence) and variant (spreading at k_B: V1, V2,
reported-only Y19; tilt input: sea Phi or B_K; breaking fraction: q_T or q_S), 8 deciding
variants per case:
  - shares P_br, P_sp, P_wb of sigma0 = (sigma_br + sigma_sp)(1 - q) + sigma_wb0 q (KHCC);
  - Bragg as (a) one line at f_B (w+ - w-) or (b) two lines +-f_B with weights w+-, specular
    at 0, breakers at 1/4 of the crest phase speed of each (k, phi) (Y19 eq. 5 and section
    4.2), weighted by beta+ B_K;
  - footprint spectrum: every component convolved with N(V_n, sigma_v^2), sigma_v^2 the
    line-of-sight orbital variance of the sea over k < k_t = k_r/4 and V_n the
    tilt-correlation shift M_n cos(theta) int omega k cos(phi_k - phi_h) Phi d^2k;
  - cell spectrum (per spacing Delta): N(0, sigma_cell^2) over pi/Delta <= k < k_t, no
    shifts;
  - measures: centroid, RMS width, L1 shape distance (footprint) and coherence time (cell);
  - r_m = |m(a) - m(b)| / T_m, R = max r_m and the fixed decision rule.
Velocities are toward the radar; f = 2 v / lambda.

    python doppler.py --output-dir DIR [--config CONFIG.json]   # the full study
    python doppler.py --smoke                                    # checks E1-E5 on a small set

CONFIG.json may replace any field of StudyDefinitions (for example the case grid).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import kudryavtsev as kd
import numpy as np
import sea_spectrum as ss
from study_common import (
    GRAVITY_MPS2,
    Checks,
    fmt,
    markdown_table,
    radar_wavelength_m,
    radar_wavenumber_rad_m,
    write_outputs,
)

LOOK_AZIMUTH_RAD = {"upwind": math.pi, "crosswind": 0.5 * math.pi, "downwind": 0.0}
MEASURES = ("centroid", "width", "l1", "coherence")


@dataclass(frozen=True)
class StudyDefinitions:
    """The fixed case grid, variants, tolerances and decision thresholds."""

    bands: tuple = ("X", "C")
    polarizations: tuple = ("VV", "HH")
    wind_speeds_mps: tuple = (5.0, 10.0, 15.0)
    looks: tuple = ("upwind", "crosswind", "downwind")
    incidences_deg: tuple = (20.0, 35.0, 50.0)
    spacings_m: tuple = (0.5, 1.0, 2.0, 4.0)
    spreading_variants: tuple = ("V1", "V2")      # enter R
    reported_variants: tuple = ("Y19",)           # reported only
    tilt_variants: tuple = ("sea", "kudryavtsev")
    breaking_variants: tuple = ("q_T", "q_S")     # q as transcribed, and kappa_q q_T
    tilt_dividing: float = 0.25                   # tilting waves: k < d k_r
    breaker_doppler_factor: float = 0.25          # breaker velocity = 1/4 c(k) (Y19)
    derivative_step_rad: float = 1e-3             # g_p and M_n central differences
    centroid_tolerance_mps: float = 0.0444        # T_fc in line of sight (CDOP, Mouche 2012)
    width_tolerance_fraction: float = 0.10        # T_W = 0.10 W_b
    l1_tolerance: float = 0.092                   # T_L1
    coherence_tolerance_fraction: float = 0.10    # T_tau = 0.10 tau_c,b
    coherence_level: float = math.exp(-1.0)
    one_carrier_below: float = 0.267
    two_carriers_above: float = 0.4

    @classmethod
    def from_json(cls, path: Path) -> "StudyDefinitions":
        values = json.loads(path.read_text())
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown definitions: {sorted(unknown)}")
        return replace(cls(), **{name: tuple(value) if isinstance(value, list) else value
                                 for name, value in values.items()})


# --- geometry and the sea's moments ------------------------------------------------------

@dataclass
class Geometry:
    """Everything of a case that does not depend on polarization or variant."""

    band: str
    wind_speed_mps: float
    look: str
    incidence_rad: float
    look_rad: float
    k_radar: float
    wavelength_m: float
    k_bragg: float
    bragg_speed_mps: float     # c_B
    bragg_hz: float            # f_B = 2 c_B sin(theta) / lambda
    k_tilt: float
    sea: ss.SeaParameters
    wind: kd.Wind
    spectrum: kd.ShortWaveSpectrum
    sea_tilt: dict             # sea Phi over k_min <= k < k_t
    kudryavtsev_tilt: dict     # B_K over k < k_t
    velocity_variance: float   # sigma_v^2 (line of sight), k < k_t
    tilt_velocity: float       # int omega k cos(phi_k - phi_h) Phi d^2k, k < k_t
    cell_velocity_variance: dict  # spacing -> sigma_cell^2
    breaking_fractions: dict   # variant -> q (q_T, q_S) at the radar's k_wb
    breaker_hz: np.ndarray     # intrinsic breaker frequencies (no shift)
    breaker_weight: np.ndarray  # normalized beta+ B_K weights
    transition_at_bragg: float  # f(k_B) of KHCC eq. (25)
    n_at_bragg: float           # n(k_B) of KHCC eq. (22)


def make_geometry(definitions: StudyDefinitions, band: str, wind_speed_mps: float, look: str,
                  incidence_deg: float) -> Geometry:
    theta = math.radians(incidence_deg)
    phi_h = LOOK_AZIMUTH_RAD[look]
    k_radar = radar_wavenumber_rad_m(band)
    wavelength = radar_wavelength_m(band)
    k_bragg = 2.0 * k_radar * math.sin(theta)
    bragg_speed = math.sqrt(GRAVITY_MPS2 / k_bragg + kd.SURFACE_TENSION_M3_S2 * k_bragg)
    k_tilt = definitions.tilt_dividing * k_radar
    sea = ss.sea_for_wind(wind_speed_mps)
    wind = kd.wind_from_speed(wind_speed_mps)
    spectrum = kd.ShortWaveSpectrum(wind)
    k_min, _ = ss.band_limits(sea, 1.0)
    cuts = sorted(math.pi / spacing for spacing in definitions.spacings_m)
    if not cuts[-1] < k_tilt:
        raise ValueError(f"k_cut {cuts[-1]:.3g} is not below k_t {k_tilt:.3g}")
    edges = [k_min] + cuts + [k_tilt]
    bands = ss.band_moments(sea, edges, phi_h, theta)
    total = {name: sum(band_values[name] for band_values in bands) for name in bands[0]}
    cell = {}
    for spacing in definitions.spacings_m:
        first = 1 + cuts.index(math.pi / spacing)  # band index starting at pi / spacing
        cell[spacing] = sum(band_values["velocity_los"] for band_values in bands[first:])
    k_wb = kd.breaking_wavenumber_limit(k_radar)
    nodes = kd.breaker_nodes(wind, k_wb)
    weights = nodes.density / np.sum(nodes.density)
    # Each (k, phi) element moves at 1/4 of its crest phase speed (g/k)^(1/2), toward the radar.
    velocity = (definitions.breaker_doppler_factor * np.sqrt(GRAVITY_MPS2 / nodes.k) * math.sin(theta)
                * np.cos(nodes.angle - phi_h - math.pi))
    return Geometry(
        band=band, wind_speed_mps=wind_speed_mps, look=look, incidence_rad=theta, look_rad=phi_h,
        k_radar=k_radar, wavelength_m=wavelength, k_bragg=k_bragg, bragg_speed_mps=bragg_speed,
        bragg_hz=2.0 * bragg_speed * math.sin(theta) / wavelength, k_tilt=k_tilt, sea=sea, wind=wind,
        spectrum=spectrum,
        sea_tilt={"up": total["slope_up"], "cross": total["slope_cross"]},
        kudryavtsev_tilt=spectrum.slope_variances(kd.K_LOWER_RAD_M, k_tilt),
        velocity_variance=total["velocity_los"], tilt_velocity=total["tilt_velocity"],
        cell_velocity_variance=cell,
        breaking_fractions={variant: kd.breaking_fraction_variant(wind, k_wb, variant)
                            for variant in definitions.breaking_variants},
        breaker_hz=(2.0 / wavelength * velocity).ravel(), breaker_weight=weights.ravel(),
        transition_at_bragg=float(kd.transition_function(k_bragg)),
        n_at_bragg=1.0 / float(kd.inverse_n(k_bragg)))


# --- components -------------------------------------------------------------------------

@dataclass(frozen=True)
class Components:
    """Shares, Bragg weight and tilt shifts (Hz) of one case and variant."""

    bragg_share: float
    specular_share: float
    breaking_share: float
    weight_toward: float      # w+
    bragg_shift_hz: float     # V_n as Doppler, per component
    specular_shift_hz: float
    breaking_shift_hz: float
    slope_in_plane: float
    slope_cross: float


def _log_derivative(function, theta: float, step: float) -> float:
    upper, lower = function(theta + step), function(theta - step)
    if upper <= 0.0 or lower <= 0.0:
        return 0.0
    return (math.log(upper) - math.log(lower)) / (2.0 * step)


def make_components(definitions: StudyDefinitions, geometry: Geometry, polarization: str,
                    tilt_variant: str, spreading_variant: str, breaking_variant: str = "q_T") -> Components:
    tilt = geometry.sea_tilt if tilt_variant == "sea" else geometry.kudryavtsev_tilt
    in_plane, cross = kd.project_slope_variances(tilt["up"], tilt["cross"], geometry.look_rad)
    theta, step = geometry.incidence_rad, definitions.derivative_step_rad

    # M_n = d ln sigma_n / d theta varies the local incidence only: the tilt slope variances
    # belong to the long waves and stay fixed (k_B(theta) inside sigma_br0 does vary).
    def bragg(angle):
        return kd.sigma0_bragg(geometry.spectrum, geometry.k_radar, angle, geometry.look_rad,
                               polarization, in_plane)

    def specular(angle):
        return kd.sigma0_specular(angle, in_plane, cross)

    def breaker(angle):
        return float(kd.sigma0_breaker(angle))

    components = kd.Sigma0Components(bragg=bragg(theta), specular=specular(theta),
                                     breaking_zone=breaker(theta),
                                     breaking_fraction=geometry.breaking_fractions[breaking_variant])
    shares = components.shares()
    to_hz = 2.0 / geometry.wavelength_m * math.cos(theta) * geometry.tilt_velocity
    return Components(
        bragg_share=shares["bragg"], specular_share=shares["specular"], breaking_share=shares["breaking"],
        weight_toward=kd.bragg_weight_toward(geometry.spectrum, geometry.k_bragg, geometry.look_rad,
                                             spreading_variant),
        bragg_shift_hz=_log_derivative(bragg, theta, step) * to_hz,
        specular_shift_hz=_log_derivative(specular, theta, step) * to_hz,
        breaking_shift_hz=_log_derivative(breaker, theta, step) * to_hz,
        slope_in_plane=in_plane, slope_cross=cross)


# --- spectra as mixtures ----------------------------------------------------------------

@dataclass(frozen=True)
class Mixture:
    """S(f) = sum_i w_i N(f; mu_i, sigma^2) + P_wb sum_j omega_j N(f; f_j + shift, sigma^2)."""

    weights: np.ndarray
    means_hz: np.ndarray
    sigma_hz: float
    breaker_share: float
    breaker_shift_hz: float


def make_mixture(geometry: Geometry, components: Components, model: str, sigma_hz: float,
                 with_shifts: bool) -> Mixture:
    """model 'a': one Bragg line at f_B (w+ - w-); 'b': two lines at +-f_B."""
    shift = 1.0 if with_shifts else 0.0
    w_plus = components.weight_toward
    w_minus = 1.0 - w_plus
    f_bragg = geometry.bragg_hz
    bragg_shift = shift * components.bragg_shift_hz
    if model == "a":
        weights = [components.bragg_share]
        means = [f_bragg * (w_plus - w_minus) + bragg_shift]
    else:
        weights = [components.bragg_share * w_plus, components.bragg_share * w_minus]
        means = [f_bragg + bragg_shift, -f_bragg + bragg_shift]
    weights.append(components.specular_share)
    means.append(shift * components.specular_shift_hz)
    return Mixture(np.array(weights), np.array(means), sigma_hz, components.breaking_share,
                   shift * components.breaking_shift_hz)


def centroid_and_width(mixture: Mixture, geometry: Geometry) -> tuple[float, float]:
    """Closed-form first moment and RMS width."""
    breaker_mean = float(np.sum(geometry.breaker_weight * geometry.breaker_hz)) + mixture.breaker_shift_hz
    breaker_square = float(np.sum(geometry.breaker_weight
                                  * (geometry.breaker_hz + mixture.breaker_shift_hz) ** 2))
    mean = float(np.sum(mixture.weights * mixture.means_hz)) + mixture.breaker_share * breaker_mean
    second = (float(np.sum(mixture.weights * mixture.means_hz ** 2)) + mixture.breaker_share * breaker_square)
    total = float(np.sum(mixture.weights)) + mixture.breaker_share
    variance = mixture.sigma_hz ** 2 + second / total - (mean / total) ** 2
    return mean / total, math.sqrt(max(variance, 0.0))


def breaker_characteristic(geometry: Geometry, tau_s: np.ndarray, chunk: int = 8) -> np.ndarray:
    """sum_j omega_j exp(i 2 pi f_j tau) over the breaker quadrature, exactly."""
    tau = np.atleast_1d(np.asarray(tau_s, dtype=float))
    out = np.empty(tau.size, dtype=complex)
    for start in range(0, tau.size, chunk):
        phase = 2.0 * math.pi * tau[start:start + chunk, None] * geometry.breaker_hz[None, :]
        out[start:start + chunk] = np.exp(1j * phase) @ geometry.breaker_weight
    return out


def characteristic(mixture: Mixture, tau_s: np.ndarray, breaker_values: np.ndarray) -> np.ndarray:
    """R(tau) = integral S(f) exp(i 2 pi f tau) df for unit-area S."""
    tau = np.atleast_1d(np.asarray(tau_s, dtype=float))
    lines = np.exp(2j * math.pi * tau[:, None] * mixture.means_hz[None, :]) @ mixture.weights
    breakers = mixture.breaker_share * np.exp(2j * math.pi * tau * mixture.breaker_shift_hz) * breaker_values
    total = float(np.sum(mixture.weights)) + mixture.breaker_share
    return np.exp(-2.0 * math.pi ** 2 * mixture.sigma_hz ** 2 * tau ** 2) * (lines + breakers) / total


class CoherenceScanner:
    """First tau > 0 with |R(tau)| <= level, for the cell spectra of one geometry. The breaker
    characteristic function is tabulated once on a scan grid that resolves every line and
    breaker frequency; the crossing is then refined by bisection with exact evaluations."""

    def __init__(self, geometry: Geometry, sigma_min_hz: float, level: float):
        self.geometry = geometry
        self.level = level
        # The grid resolves the lines and the bulk of the breakers (99.9% of their weight);
        # the fastest, nearly weightless long breakers cannot move |R| across the level.
        order = np.argsort(np.abs(geometry.breaker_hz))
        cumulative = np.cumsum(geometry.breaker_weight[order])
        quantile = min(int(np.searchsorted(cumulative, 0.999)), cumulative.size - 1)
        breaker_scale = float(np.abs(geometry.breaker_hz[order][quantile]))
        f_max = geometry.bragg_hz + breaker_scale + sigma_min_hz
        self.tau_max = 1.0 / (math.sqrt(2.0) * math.pi * sigma_min_hz)  # envelope reaches 1/e
        count = int(math.ceil(self.tau_max * 200.0 * f_max)) + 2
        self.tau = np.linspace(0.0, self.tau_max * (1.0 + 1e-9), count)
        self.breaker_values = breaker_characteristic(geometry, self.tau)

    def coherence_time(self, mixture: Mixture) -> float:
        magnitude = np.abs(characteristic(mixture, self.tau, self.breaker_values))
        below = np.nonzero(magnitude <= self.level)[0]
        if below.size == 0:
            raise RuntimeError("no 1/e crossing inside the envelope; the scan grid is wrong")
        index = int(below[0])
        low, high = float(self.tau[index - 1]), float(self.tau[index])
        while high - low > 1e-7 * high:
            middle = 0.5 * (low + high)
            value = abs(characteristic(mixture, middle, breaker_characteristic(self.geometry, middle))[0])
            if value <= self.level:
                high = middle
            else:
                low = middle
        return 0.5 * (low + high)


def l1_distance(mixture_a: Mixture, mixture_b: Mixture, geometry: Geometry, width_hz: float,
                centroid_hz: float) -> float:
    """integral |S_a - S_b| df. Specular and breaking parts are identical in a and b, so only the
    Bragg lines differ; the grid has df <= min(sigma_f, f_B)/200 and spans
    f_c +- (10 W + f_B + max breaker f)."""
    sigma = mixture_a.sigma_hz
    step = min(sigma, geometry.bragg_hz) / 200.0
    span = 10.0 * width_hz + geometry.bragg_hz + float(np.max(np.abs(geometry.breaker_hz)))
    frequency = centroid_hz + np.arange(-span, span + step, step)

    def bragg_density(mixture):
        weights, means = mixture.weights[:-1], mixture.means_hz[:-1]  # the last entry is specular
        z = (frequency[:, None] - means[None, :]) / sigma
        return (np.exp(-0.5 * z ** 2) / (sigma * math.sqrt(2.0 * math.pi))) @ weights

    difference = np.abs(bragg_density(mixture_a) - bragg_density(mixture_b))
    return float(np.sum(0.5 * (difference[1:] + difference[:-1])) * step)


# --- the study --------------------------------------------------------------------------

def evaluate_case(definitions: StudyDefinitions, geometry: Geometry, polarization: str,
                  scanner: CoherenceScanner, variants: tuple) -> list[dict]:
    """Measures of models a and b and their ratios r_m for every variant of one case."""
    sigma_hz = 2.0 * math.sqrt(geometry.velocity_variance) / geometry.wavelength_m
    records = []
    combinations = [(tilt, spreading, breaking) for tilt in definitions.tilt_variants
                    for spreading in variants for breaking in definitions.breaking_variants]
    for tilt_variant, spreading_variant, breaking_variant in combinations:
        components = make_components(definitions, geometry, polarization, tilt_variant,
                                     spreading_variant, breaking_variant)
        footprint = {model: make_mixture(geometry, components, model, sigma_hz, True)
                     for model in ("a", "b")}
        moments = {model: centroid_and_width(footprint[model], geometry) for model in ("a", "b")}
        l1 = l1_distance(footprint["a"], footprint["b"], geometry, max(moments["a"][1], moments["b"][1]),
                         moments["a"][0])
        coherence = {}
        for spacing in definitions.spacings_m:
            cell_sigma = 2.0 * math.sqrt(geometry.cell_velocity_variance[spacing]) / geometry.wavelength_m
            coherence[spacing] = {
                model: scanner.coherence_time(make_mixture(geometry, components, model, cell_sigma, False))
                for model in ("a", "b")}
        centroid_tolerance = 2.0 * definitions.centroid_tolerance_mps / geometry.wavelength_m
        ratios = {
            "centroid": abs(moments["a"][0] - moments["b"][0]) / centroid_tolerance,
            "width": abs(moments["a"][1] - moments["b"][1])
            / (definitions.width_tolerance_fraction * moments["b"][1]),
            "l1": l1 / definitions.l1_tolerance}
        coherence_ratios = {spacing: abs(times["a"] - times["b"])
                            / (definitions.coherence_tolerance_fraction * times["b"])
                            for spacing, times in coherence.items()}
        worst_spacing = max(coherence_ratios, key=coherence_ratios.get)
        ratios["coherence"] = coherence_ratios[worst_spacing]
        records.append({
            "band": geometry.band, "polarization": polarization, "wind_speed_mps": geometry.wind_speed_mps,
            "look": geometry.look, "incidence_deg": round(math.degrees(geometry.incidence_rad), 6),
            "tilt_variant": tilt_variant, "spreading_variant": spreading_variant,
            "breaking_variant": breaking_variant,
            "bragg_hz": geometry.bragg_hz, "sigma_v_mps": math.sqrt(geometry.velocity_variance),
            "k_tilt_rad_m": geometry.k_tilt, "transition_at_bragg": geometry.transition_at_bragg,
            "n_at_bragg": geometry.n_at_bragg,
            "breaking_fraction": geometry.breaking_fractions[breaking_variant], "shares": {
                "bragg": components.bragg_share, "specular": components.specular_share,
                "breaking": components.breaking_share},
            "weight_toward": components.weight_toward,
            "shifts_hz": {"bragg": components.bragg_shift_hz, "specular": components.specular_shift_hz,
                          "breaking": components.breaking_shift_hz},
            "slope_in_plane": components.slope_in_plane, "slope_cross": components.slope_cross,
            "centroid_hz": {m: moments[m][0] for m in ("a", "b")},
            "width_hz": {m: moments[m][1] for m in ("a", "b")}, "l1": l1,
            "cell_sigma_mps": {str(s): math.sqrt(v) for s, v in geometry.cell_velocity_variance.items()},
            "coherence_s": {str(s): t for s, t in coherence.items()},
            "coherence_ratio_by_spacing": {str(s): r for s, r in coherence_ratios.items()},
            "worst_spacing_m": worst_spacing, "ratios": ratios})
    return records


def decide(records: list[dict], definitions: StudyDefinitions) -> dict:
    """R, its arg-max and the r_m table (each measure maximized over the rest)."""
    best = max(((record["ratios"][m], m, record) for record in records for m in MEASURES),
               key=lambda item: item[0])
    by_measure = {}
    for measure in MEASURES:
        value, record = max(((r["ratios"][measure], r) for r in records), key=lambda item: item[0])
        by_measure[measure] = {"r": value, "case": _case_label(record), "variant": _variant_label(record)}
    largest = best[0]
    if largest < definitions.one_carrier_below:
        decision = "one Bragg carrier per patch"
    elif largest > definitions.two_carriers_above:
        decision = "two Bragg carriers per patch"
    else:
        decision = "a GPU prototype decides (R within 20% of the 1/3 threshold)"
    return {"R": largest, "measure": best[1], "case": _case_label(best[2]), "variant": _variant_label(best[2]),
            "worst_spacing_m": best[2]["worst_spacing_m"], "by_measure": by_measure, "decision": decision}


def _case_label(record: dict) -> str:
    return (f"{record['band']} {record['polarization']} U10={record['wind_speed_mps']:g} "
            f"{record['look']} {record['incidence_deg']:g} deg")


def _variant_label(record: dict) -> str:
    return (f"tilt={record['tilt_variant']} spreading={record['spreading_variant']} "
            f"q={record['breaking_variant']}")


def run_study(definitions: StudyDefinitions, progress=None) -> dict:
    records = []
    variants = tuple(definitions.spreading_variants) + tuple(definitions.reported_variants)
    for band in definitions.bands:
        for speed in definitions.wind_speeds_mps:
            for look in definitions.looks:
                for incidence in definitions.incidences_deg:
                    geometry = make_geometry(definitions, band, speed, look, incidence)
                    sigma_min = min(2.0 * math.sqrt(v) / geometry.wavelength_m
                                    for v in geometry.cell_velocity_variance.values())
                    scanner = CoherenceScanner(geometry, sigma_min, definitions.coherence_level)
                    for polarization in definitions.polarizations:
                        records += evaluate_case(definitions, geometry, polarization, scanner, variants)
                    if progress:
                        progress(f"{band} U10={speed:g} {look} {incidence:g} deg done")
    deciding = [r for r in records if r["spreading_variant"] in definitions.spreading_variants]
    reported = [r for r in records if r["spreading_variant"] in definitions.reported_variants]
    return {"definitions": asdict(definitions), "breaking_fraction_scale": kd.breaking_fraction_scale(),
            "records": records, "decision": decide(deciding, definitions),
            "reported_only": decide(reported, definitions) if reported else None}


def render(result: dict) -> str:
    decision = result["decision"]
    lines = ["# Study 1: one or two Bragg carriers per patch", "",
             f"**R = {decision['R']:.4g}** ({decision['measure']}; {decision['case']}; {decision['variant']}; "
             f"worst spacing {decision['worst_spacing_m']:g} m). Rule: one below "
             f"{result['definitions']['one_carrier_below']}, two above {result['definitions']['two_carriers_above']}, "
             f"else a GPU prototype. **Decision: {decision['decision']}.**", "",
             f"kappa_q = {result['breaking_fraction_scale']:.6g}. Tilt band k < k_r/4; breakers at 1/4 of "
             "the crest phase speed.", "",
             "## r_m per measure (maximized over cases, the 8 variants and spacings)", "",
             markdown_table(["Measure", "max r_m", "Case", "Variant"],
                            [[m, fmt(v["r"], 4), v["case"], v["variant"]]
                             for m, v in decision["by_measure"].items()])]
    if result["reported_only"]:
        reported = result["reported_only"]
        lines += ["", f"Reported only (Y19 spreading): R = {reported['R']:.4g} ({reported['measure']}; "
                  f"{reported['case']}; {reported['variant']})."]
    rows = []
    for record in result["records"]:
        if record["spreading_variant"] not in result["definitions"]["spreading_variants"]:
            continue
        r = record["ratios"]
        rows.append([record["band"], record["polarization"], fmt(record["wind_speed_mps"]), record["look"],
                     fmt(record["incidence_deg"]), record["tilt_variant"], record["spreading_variant"],
                     record["breaking_variant"], fmt(record["transition_at_bragg"]), fmt(record["n_at_bragg"]),
                     fmt(record["weight_toward"]), fmt(record["shares"]["bragg"]),
                     fmt(record["bragg_hz"]), fmt(record["width_hz"]["b"]), fmt(r["width"]), fmt(r["l1"]),
                     fmt(r["coherence"]), fmt(record["worst_spacing_m"])])
    lines += ["", "## All cases", "",
              "f, n: KHCC f(k_B) and n(k_B); w+: Bragg weight toward the radar; P_br: Bragg share; W_b: "
              "footprint width of model b.", "",
              markdown_table(["Band", "Pol", "U10", "Look", "Inc.", "Tilt", "Spread", "q", "f(k_B)", "n(k_B)", "w+",
                              "P_br", "f_B (Hz)", "W_b (Hz)", "r_W", "r_L1", "r_tau", "Delta (m)"], rows)]
    return "\n".join(lines)


# --- smoke ------------------------------------------------------------------------------

def smoke() -> int:
    checks = Checks("doppler")
    definitions = StudyDefinitions(bands=("X",), polarizations=("VV",), wind_speeds_mps=(10.0,),
                                   looks=("upwind", "crosswind"), incidences_deg=(35.0,),
                                   spacings_m=(1.0,))
    geometry = make_geometry(definitions, "X", 10.0, "upwind", 35.0)
    checks.relative("f_B = k_B c_B / 2 pi", geometry.bragg_hz,
                    geometry.k_bragg * geometry.bragg_speed_mps / (2.0 * math.pi), 1e-12)
    checks.relative("breaker weights normalized", float(np.sum(geometry.breaker_weight)), 1.0, 1e-12)
    checks.relative("tilt band edge k_t = k_r/4", geometry.k_tilt, 0.25 * geometry.k_radar, 1e-15)
    crest = make_geometry(replace(definitions, breaker_doppler_factor=1.0), "X", 10.0, "upwind", 35.0)
    checks.relative("breaker velocities are 1/4 of the crest phase speed, element by element",
                    float(np.max(np.abs(geometry.breaker_hz - 0.25 * crest.breaker_hz))) + 1.0, 1.0, 1e-15)
    checks.relative("q_S = kappa_q q_T at the radar's k_wb", geometry.breaking_fractions["q_S"],
                    kd.breaking_fraction_scale() * geometry.breaking_fractions["q_T"], 1e-15)
    for look in ("upwind", "crosswind"):
        g = make_geometry(definitions, "X", 10.0, look, 35.0)
        k_min, _ = ss.band_limits(g.sea, 1.0)
        independent = ss.band_moments_1d(g.sea, k_min, g.k_tilt, g.look_rad, g.incidence_rad)
        checks.relative(f"E5 {look}: sigma_v^2, 2-D polar vs 1-D with closed-form spreading moments",
                        g.velocity_variance, independent["velocity_los"], 1e-6)
        cell = ss.band_moments_1d(g.sea, math.pi, g.k_tilt, g.look_rad, g.incidence_rad)
        checks.relative(f"E5 {look}: sigma_cell^2 (Delta = 1 m), 2-D vs 1-D",
                        g.cell_velocity_variance[1.0], cell["velocity_los"], 1e-6)
        if look == "upwind":
            checks.relative("E5 upwind: tilt-velocity integral, 2-D vs 1-D", g.tilt_velocity,
                            independent["tilt_velocity"], 1e-6)
    sigma_hz = 2.0 * math.sqrt(geometry.velocity_variance) / geometry.wavelength_m
    centroid_tolerance = 2.0 * definitions.centroid_tolerance_mps / geometry.wavelength_m
    deciding = [(tilt, spreading, breaking) for tilt in definitions.tilt_variants
                for spreading in definitions.spreading_variants for breaking in definitions.breaking_variants]
    checks.check("8 deciding variants per case", len(deciding) == 8)
    for tilt, spreading, breaking in deciding:
        variant = f"{spreading}, {breaking}"
        components = make_components(definitions, geometry, "VV", tilt, spreading, breaking)
        checks.relative(f"shares sum to 1 ({tilt}, {variant})", components.bragg_share
                        + components.specular_share + components.breaking_share, 1.0, 1e-14)
        footprint = {m: make_mixture(geometry, components, m, sigma_hz, True) for m in ("a", "b")}
        (fa, wa), (fb, wb) = (centroid_and_width(footprint[m], geometry) for m in ("a", "b"))
        checks.check(f"E1 upwind ({tilt}, {variant}): f_c(a) = f_c(b)",
                     abs(fa - fb) <= 1e-9 * centroid_tolerance, f"{abs(fa - fb):.1e} Hz")
        w_plus = components.weight_toward
        expected = components.bragg_share * 4.0 * w_plus * (1.0 - w_plus) * geometry.bragg_hz ** 2
        checks.relative(f"E2 upwind ({tilt}, {variant}): W_b^2 - W_a^2 = P_br 4 w+ w- f_B^2",
                        wb ** 2 - wa ** 2, expected, 1e-6)
        frequency = fa + np.linspace(-12 * wb, 12 * wb, 200001)
        step = frequency[1] - frequency[0]
        density = sum(w * np.exp(-0.5 * ((frequency - m) / sigma_hz) ** 2) / (sigma_hz * math.sqrt(2 * math.pi))
                      for w, m in zip(footprint["b"].weights, footprint["b"].means_hz))
        checks.relative(f"line densities integrate to their weights ({tilt}, {variant})",
                        float(np.sum(density) * step), float(np.sum(footprint["b"].weights)), 1e-9)
        same = l1_distance(footprint["b"], footprint["b"], geometry, wb, fb)
        checks.check(f"L1(b, b) = 0 ({tilt}, {variant})", same == 0.0)
    crosswind = make_geometry(definitions, "X", 10.0, "crosswind", 35.0)
    sigma_cross = 2.0 * math.sqrt(crosswind.velocity_variance) / crosswind.wavelength_m
    for tilt in definitions.tilt_variants:
        for variant in ("V1", "V2", "Y19"):
            components = make_components(definitions, crosswind, "VV", tilt, variant)
            centroid = centroid_and_width(make_mixture(crosswind, components, "b", sigma_cross, True), crosswind)[0]
            checks.check(f"E3 crosswind ({tilt}, {variant}): w+ = 1/2 and f_c = 0",
                         abs(components.weight_toward - 0.5) < 1e-12 and abs(centroid) <= 1e-9,
                         f"|f_c| = {abs(centroid):.1e} Hz")
    # E4: a Bragg-only cell spectrum against the closed form.
    components = make_components(definitions, geometry, "VV", "sea", "V1")
    bragg_only = replace(components, bragg_share=1.0, specular_share=0.0, breaking_share=0.0)
    cell_sigma = 2.0 * math.sqrt(geometry.cell_velocity_variance[1.0]) / geometry.wavelength_m
    tau = np.linspace(0.0, 0.3, 3001)
    zeros = np.zeros(tau.size, dtype=complex)
    envelope = np.exp(-2.0 * math.pi ** 2 * cell_sigma ** 2 * tau ** 2)
    w_plus = bragg_only.weight_toward
    expected_b = envelope * np.sqrt(1.0 - 4.0 * w_plus * (1.0 - w_plus)
                                    * np.sin(2.0 * math.pi * geometry.bragg_hz * tau) ** 2)
    actual_b = np.abs(characteristic(make_mixture(geometry, bragg_only, "b", cell_sigma, False), tau, zeros))
    actual_a = np.abs(characteristic(make_mixture(geometry, bragg_only, "a", cell_sigma, False), tau, zeros))
    checks.check("E4: |R_b| = envelope (1 - 4 w+ w- sin^2(2 pi f_B tau))^(1/2)",
                 float(np.max(np.abs(actual_b - expected_b))) <= 1e-9)
    checks.check("E4: |R_a| = envelope", float(np.max(np.abs(actual_a - envelope))) <= 1e-9)
    scanner = CoherenceScanner(geometry, cell_sigma, definitions.coherence_level)
    full_cell = make_mixture(geometry, components, "b", cell_sigma, False)
    checks.relative("|R(0)| = 1 with breakers", float(np.abs(characteristic(full_cell, 0.0, np.ones(1))[0])), 1.0,
                    1e-14)
    tau_c = scanner.coherence_time(full_cell)
    at_crossing = abs(characteristic(full_cell, tau_c, breaker_characteristic(geometry, tau_c))[0])
    checks.relative("coherence time: |R(tau_c)| = 1/e", at_crossing, math.exp(-1.0), 1e-5)
    earlier = np.linspace(0.0, tau_c * (1 - 1e-6), 4001)
    checks.check("coherence time is the first crossing",
                 bool(np.all(np.abs(characteristic(full_cell, earlier, breaker_characteristic(geometry, earlier)))
                             > math.exp(-1.0))))
    finer_nodes = kd.breaker_nodes(geometry.wind, kd.breaking_wavenumber_limit(geometry.k_radar), panels=100)
    finer_weights = (finer_nodes.density / np.sum(finer_nodes.density)).ravel()
    finer_hz = (2.0 / geometry.wavelength_m * definitions.breaker_doppler_factor
                * np.sqrt(GRAVITY_MPS2 / finer_nodes.k)
                * math.sin(geometry.incidence_rad)
                * np.cos(finer_nodes.angle - geometry.look_rad - math.pi)).ravel()
    finer = replace(geometry, breaker_hz=finer_hz, breaker_weight=finer_weights)
    checks.relative("breaker quadrature converged: R(tau_c), 400 vs 800 k nodes",
                    float(abs(breaker_characteristic(finer, tau_c)[0])),
                    float(abs(breaker_characteristic(geometry, tau_c)[0])), 1e-6)
    result = run_study(definitions)
    checks.check("study pipeline runs on the smoke grid and renders",
                 len(result["records"]) == 2 * 2 * 3 * 2 and bool(render(result)))
    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, help="write doppler.md and .json here")
    parser.add_argument("--config", type=Path, help="JSON overriding StudyDefinitions fields")
    parser.add_argument("--smoke", action="store_true", help="internal-consistency checks only")
    arguments = parser.parse_args()
    if arguments.smoke:
        return smoke()
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    definitions = StudyDefinitions.from_json(arguments.config) if arguments.config else StudyDefinitions()
    result = run_study(definitions, progress=lambda text: print(text, flush=True))
    write_outputs(arguments.output_dir, "doppler", render(result), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
