# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Statistics plots of ocean_dump output: spectra, distributions, time series, case comparison.

    python plots.py case DUMP_DIR OUTPUT_DIR
    python plots.py compare OUTPUT_PNG DUMP_DIR [DUMP_DIR ...]

The theory: JONSWAP S(omega) normalized by quadrature to
Hs^2/16, cos-2s spreading with s(omega) from Mitsuyasu/Goda, deep-water dispersion.
"""

import argparse
import functools
import math
from pathlib import Path

import numpy as np
import png
import raster_plot as rp
from dump_reader import Dump

GRAVITY_MPS2 = 9.80665
_BLUE, _ORANGE, _GREEN, _PINK = rp.SERIES_COLORS[:4]
_GRAY = (140, 140, 140)
_LIGHT = (190, 190, 190)


# ----------------------------------------------------------------------------- theory


def _jonswap_shape(omega: np.ndarray, peak_omega: float, gamma: float) -> np.ndarray:
    """S(omega) / (A_gamma Hs^2): (5/16) wp^4 w^-5 exp(-1.25 (wp/w)^4) gamma^r."""
    omega = np.asarray(omega, float)
    safe = np.where(omega > 0, omega, 1.0)
    sigma = np.where(safe <= peak_omega, 0.07, 0.09)
    r = np.exp(-((safe - peak_omega) ** 2) / (2.0 * sigma**2 * peak_omega**2))
    shape = (5.0 / 16.0) * peak_omega**4 * safe**-5 * np.exp(-1.25 * (peak_omega / safe) ** 4)
    return np.where(omega > 0, shape * gamma**r, 0.0)


@functools.cache
def jonswap_normalization(gamma: float) -> float:
    """A_gamma so that the spectrum integrates to Hs^2/16 (trapezoid on a log grid)."""
    ratio = np.logspace(math.log10(0.05), math.log10(200.0), 200001)
    integral = np.trapezoid(_jonswap_shape(ratio, 1.0, gamma) * ratio, np.log(ratio))
    return (1.0 / 16.0) / integral


def frequency_spectrum(parameters: dict, omega) -> np.ndarray:
    """S(omega) in m^2 s."""
    hs = parameters["hs_m"]
    normalization = jonswap_normalization(parameters["gamma"])
    return (
        normalization
        * hs**2
        * _jonswap_shape(omega, parameters["peak_angular_frequency_rad_s"], parameters["gamma"])
    )


def spreading(parameters: dict, omega, theta) -> np.ndarray:
    """D(theta; omega) in 1/rad: cos-2s about the travel direction, s from s_max."""
    peak_omega = parameters["peak_angular_frequency_rad_s"]
    ratio = np.asarray(omega, float) / peak_omega
    s = parameters["spreading_s_max"] * np.where(ratio <= 1.0, ratio**5, ratio**-2.5)
    lgamma = np.vectorize(math.lgamma)
    log_g = (2 * s - 1) * math.log(2.0) + 2 * lgamma(s + 1) - lgamma(2 * s + 1) - math.log(math.pi)
    half_angle = 0.5 * (np.asarray(theta, float) - parameters["direction_rad"])
    with np.errstate(divide="ignore"):
        log_cos = np.log(np.abs(np.cos(half_angle)))
    return np.exp(log_g + 2 * s * log_cos)


def omnidirectional_wavenumber_spectrum(parameters: dict, k) -> np.ndarray:
    """F(k) = S(omega) d omega/dk in m^3, with omega = sqrt(g k); integrates to m0."""
    omega = np.sqrt(GRAVITY_MPS2 * np.asarray(k, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            omega > 0,
            frequency_spectrum(parameters, omega)
            * GRAVITY_MPS2
            / (2.0 * np.where(omega > 0, omega, 1.0)),
            0.0,
        )


def wavenumber_density(parameters: dict, kx, ky) -> np.ndarray:
    """Phi(kx, ky) = S(omega) D(theta; omega) (d omega / dk) / k in m^4; 0 at k = 0."""
    k = np.hypot(np.asarray(kx, float), np.asarray(ky, float))
    safe_k = np.where(k > 0, k, 1.0)
    omega = np.sqrt(GRAVITY_MPS2 * safe_k)
    theta = np.arctan2(ky, kx)
    density = (
        frequency_spectrum(parameters, omega)
        * spreading(parameters, omega, theta)
        * GRAVITY_MPS2
        / (2.0 * omega * safe_k)
    )
    return np.where(k > 0, density, 0.0)


def peak_wavenumber(parameters: dict) -> float:
    """k_p = omega_p^2 / g in rad/m."""
    return parameters["peak_angular_frequency_rad_s"] ** 2 / GRAVITY_MPS2


# ----------------------------------------------------------------------------- measurement


def _spectrum_frames(dump: Dump, count: int = 8) -> list[int]:
    return sorted(
        set(
            np.linspace(0, dump.frame_count - 1, min(count, dump.frame_count))
            .round()
            .astype(int)
            .tolist()
        )
    )


def realized_wavenumber_density(dump: Dump, max_edge: int = 4096):
    """Hann-windowed periodogram Phi(kx, ky) in m^4, averaged over frames.

    Returns (kx, ky, density, dk_x, dk_y, cropped); sum(density) dk_x dk_y estimates the
    variance of the (center-cropped) raster.
    """
    rows = min(dump.ny, max_edge)
    columns = min(dump.nx, max_edge)
    top, left = (dump.ny - rows) // 2, (dump.nx - columns) // 2
    window = np.outer(np.hanning(rows), np.hanning(columns))
    dx, dy = dump.spacing_m
    density = np.zeros((rows, columns))
    frames = _spectrum_frames(dump)
    for frame in frames:
        elevation = np.asarray(
            dump.read("elevation", frame, True)[top : top + rows, left : left + columns], np.float64
        )
        transform = np.fft.fft2((elevation - elevation.mean()) * window)
        density += np.abs(transform) ** 2
    density *= dx * dy / ((2 * math.pi) ** 2 * (window**2).sum() * len(frames))
    kx = 2 * math.pi * np.fft.fftfreq(columns, dx)
    ky = 2 * math.pi * np.fft.fftfreq(rows, dy)
    dk_x, dk_y = 2 * math.pi / (columns * dx), 2 * math.pi / (rows * dy)
    return kx, ky, density, dk_x, dk_y, (rows, columns) != (dump.ny, dump.nx)


def radial_spectrum(kx, ky, density, dk_x, dk_y, k_high: float, bins_per_decade: int = 20):
    """Omnidirectional F(k) from Phi on log-spaced |k| bins up to k_high.

    k_high is at most the raster Nyquist, so every annulus lies inside the FFT grid.
    """
    magnitude = np.hypot(*np.meshgrid(kx, ky))
    k_low = min(dk_x, dk_y)
    decades = math.log10(k_high / k_low)
    edges = k_low * 10 ** np.linspace(0, decades, max(2, int(decades * bins_per_decade) + 1))
    index = np.digitize(magnitude.ravel(), edges) - 1
    valid = (index >= 0) & (index < len(edges) - 1)
    energy = np.bincount(index[valid], density.ravel()[valid] * dk_x * dk_y, len(edges) - 1)
    counts = np.bincount(index[valid], minlength=len(edges) - 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    spectrum = np.where(counts > 0, energy / np.diff(edges), np.nan)
    return centers, spectrum


def pooled_values(dump: Dump, field: str, limit: int = 20_000_000) -> np.ndarray:
    """Every frame's values of field (strided when there are more than limit)."""
    total = dump.nx * dump.ny * dump.frame_count
    stride = max(1, math.ceil(total / limit))
    parts = [
        np.asarray(dump.read(field, frame, True)).ravel()[::stride]
        for frame in range(dump.frame_count)
    ]
    values = np.concatenate(parts).astype(np.float64)
    return values[np.isfinite(values)]


def moments(values: np.ndarray) -> dict:
    """Mean, standard deviation, skewness and excess kurtosis."""
    mean = values.mean()
    centered = values - mean
    variance = np.mean(centered**2)
    sigma = math.sqrt(variance)
    return {
        "mean": mean,
        "std": sigma,
        "skewness": np.mean(centered**3) / sigma**3,
        "excess_kurtosis": np.mean(centered**4) / variance**2 - 3.0,
    }


def window_statistics(dump: Dump, sigma: float) -> dict:
    """Rough sampling errors of the window's elevation statistics.

    The effective sample count is the number of peak-wavelength cells in the window times
    the number of peak periods the frames span (at least one). Skewness and kurtosis are
    withheld when the window spans fewer than 4 peak wavelengths along either axis.
    """
    parameters = dump.parameters
    wavelength_m = 2 * math.pi / peak_wavenumber(parameters)
    waves_x = dump.nx * dump.spacing_m[0] / wavelength_m
    waves_y = dump.ny * dump.spacing_m[1] / wavelength_m
    span_s = dump.times_s[-1] - dump.times_s[0]
    periods = max(1.0, span_s / parameters["tp_s"])
    effective = max(1.0, waves_x * waves_y * periods)
    return {
        "peak_wavelengths": min(waves_x, waves_y),
        "effective_count": effective,
        "hs_standard_error": 4 * sigma / math.sqrt(2 * effective),
        "skewness_standard_error": math.sqrt(6 / effective),
        "shape_valid": min(waves_x, waves_y) >= 4,
    }


def gaussian(x, mean: float, sigma: float) -> np.ndarray:
    """Normal probability density."""
    return np.exp(-0.5 * ((np.asarray(x) - mean) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


# ----------------------------------------------------------------------------- plots

_WIDTH, _HEIGHT = 1000, 640
DIRECTION_SECTORS = 36
DIRECTION_MIN_CELLS = 20
_AXES = {"left": 120, "top": 56, "width": 840, "height": 480}


def _figure(width: int = _WIDTH, height: int = _HEIGHT) -> rp.Canvas:
    return rp.Canvas(width, height)


def plot_spectrum(dump: Dump, path) -> None:
    """Realized vs theoretical omnidirectional spectrum, log-log."""
    parameters = dump.parameters
    kx, ky, density, dk_x, dk_y, cropped = realized_wavenumber_density(dump)
    k_nyquist = math.pi / max(dump.spacing_m)
    k_max = dump.meta["band_limits"]["k_max_rad_m"]
    k, realized = radial_spectrum(kx, ky, density, dk_x, dk_y, k_nyquist)
    k_theory = np.logspace(math.log10(k[0]), math.log10(1.15 * max(k_max, k_nyquist)), 600)
    theory = omnidirectional_wavenumber_spectrum(parameters, k_theory)
    tiles = dump.plan["tiles"]

    positive = np.concatenate(
        [realized[np.isfinite(realized) & (realized > 0)], theory[theory > 0]]
    )
    peak = positive.max()
    canvas = _figure()
    axes = rp.Axes(
        canvas,
        **_AXES,
        x_range=(k_theory[0], k_theory[-1]),
        y_range=(peak * 1e-9, peak * 5),
        x_log=True,
        y_log=True,
        title=f"{dump.name}: omnidirectional wavenumber spectrum",
        x_label="k (rad/m)",
        y_label="F(k) (m^3)",
    )
    for tile in tiles[1:]:
        axes.labeled_line(tile["k_lo_rad_m"], "tile edge", _GRAY)
    axes.vertical_line(dump.meta["band_limits"]["k_min_rad_m"], _LIGHT)
    if math.isclose(k_max, k_nyquist, rel_tol=1e-6):
        axes.labeled_line(k_max, "k_max = raster Nyquist", _PINK, 2)
    else:
        axes.labeled_line(k_max, "k_max", _PINK, 2)
        axes.labeled_line(k_nyquist, "raster Nyquist", _GRAY, 2)
    axes.labeled_line(peak_wavenumber(parameters), "k_p", _GREEN, 2)
    axes.plot(k_theory, theory, _ORANGE, 3, "JONSWAP theory")
    axes.plot(k, realized, _BLUE, 2, "realized (Hann, frame mean)")
    axes.legend("rt")
    measured_m0 = float(np.sum(density) * dk_x * dk_y)
    lines = [
        f"m0 realized {measured_m0:.4g} m^2",
        f"m0 captured {dump.plan['captured_m0_m2']:.4g} m^2",
        f"m0 expected {parameters['hs_m'] ** 2 / 16:.4g} m^2",
    ]
    if cropped:
        lines.append("center crop 4096^2")
    axes.note(lines, "lb")
    png.write_png(path, canvas.pixels)


def plot_direction(dump: Dump, path) -> bool:
    """Energy per direction sector in 0.5..3 k_p: snapshot periodogram vs cos-2s theory.

    A snapshot cannot tell k from -k, so both sides fold Phi as (Phi(k) + Phi(-k)) / 2. The
    theory is evaluated on the same FFT cells and binned into the same sectors, so the
    lattice's cell count per sector cancels. Skipped (returns False) when the band holds
    fewer than DIRECTION_MIN_CELLS cells per sector.
    """
    parameters = dump.parameters
    kx, ky, density, _, _, _ = realized_wavenumber_density(dump)
    k_peak = peak_wavenumber(parameters)
    grid_kx, grid_ky = np.meshgrid(kx, ky)
    magnitude = np.hypot(grid_kx, grid_ky)
    in_band = (magnitude >= 0.5 * k_peak) & (magnitude < 3.0 * k_peak)
    cells_per_sector = in_band.sum() / DIRECTION_SECTORS
    if cells_per_sector < DIRECTION_MIN_CELLS:
        print(
            f"plots: {dump.name}: direction plot skipped, {cells_per_sector:.1f} FFT cells per "
            f"sector < {DIRECTION_MIN_CELLS} (window too small for 0.5-3 k_p)"
        )
        return False

    band_kx, band_ky = grid_kx[in_band], grid_ky[in_band]
    angle = np.mod(np.arctan2(band_ky, band_kx) + math.pi, 2 * math.pi) - math.pi
    sector_width = 2 * math.pi / DIRECTION_SECTORS
    sector = np.minimum(((angle + math.pi) / sector_width).astype(int), DIRECTION_SECTORS - 1)
    theory_cells = 0.5 * (
        wavenumber_density(parameters, band_kx, band_ky)
        + wavenumber_density(parameters, -band_kx, -band_ky)
    )
    realized = np.bincount(sector, density[in_band], DIRECTION_SECTORS)
    theory = np.bincount(sector, theory_cells, DIRECTION_SECTORS)
    realized = realized / (realized.sum() * sector_width)
    theory = theory / (theory.sum() * sector_width)
    edges = np.degrees(np.linspace(-math.pi, math.pi, DIRECTION_SECTORS + 1))

    canvas = _figure(_WIDTH, _HEIGHT + 90)
    axes = rp.Axes(
        canvas,
        **_AXES,
        x_range=(-180, 180),
        y_range=(0, max(theory.max(), realized.max()) * 1.1),
        title=f"{dump.name}: direction distribution, 0.5-3 k_p, {DIRECTION_SECTORS} sectors",
        x_label="direction of k (deg, counterclockwise from +x)",
        y_label="share per rad",
    )
    axes.vertical_line(
        math.degrees(parameters["direction_rad"]), _GREEN, 2, label="travel direction"
    )
    axes.step(edges, theory, _ORANGE, 3, "cos-2s theory on the same cells (k, -k folded)")
    axes.step(edges, realized, _BLUE, 2, f"realized snapshot ({cells_per_sector:.0f} cells/sector)")
    axes.legend("below")
    png.write_png(path, canvas.pixels)
    return True


def _histogram_axes(canvas, left, title, x_range, y_range, y_log, x_label):
    return rp.Axes(
        canvas,
        left=left,
        top=76,
        width=380,
        height=400,
        x_range=x_range,
        y_range=y_range,
        y_log=y_log,
        title=title,
        x_label=x_label,
        y_label="probability density",
    )


def plot_elevation_histogram(dump: Dump, path) -> None:
    """Elevation histogram against Gaussians, linear and log density."""
    parameters = dump.parameters
    values = pooled_values(dump, "elevation") - parameters["mean_level_m"]
    measured = moments(values)
    sigma = measured["std"]
    edges = np.linspace(-5 * sigma, 5 * sigma, 81)
    counts, _ = np.histogram(values, edges)
    density = counts / (values.size * np.diff(edges))
    x = np.linspace(edges[0], edges[-1], 400)
    expected_sigma = math.sqrt(dump.plan["captured_m0_m2"])
    window = window_statistics(dump, sigma)
    if window["shape_valid"]:
        shape_lines = [
            f"skewness {measured['skewness']:+.3f} +- {window['skewness_standard_error']:.3f}",
            f"excess kurt. {measured['excess_kurtosis']:+.3f}",
        ]
    else:
        shape_lines = [f"skewness n/a: {window['peak_wavelengths']:.1f} < 4 peak waves"]

    canvas = _figure(1100, 700)
    for panel, y_log in enumerate((False, True)):
        y_range = (
            (density[density > 0].min() * 0.5, density.max() * 3)
            if y_log
            else (0, max(density.max(), gaussian(0, 0, sigma)) * 1.12)
        )
        axes = _histogram_axes(
            canvas,
            120 + panel * 520,
            "linear" if not y_log else "log",
            (edges[0], edges[-1]),
            y_range,
            y_log,
            "z - mean level (m)",
        )
        axes.step(
            edges, np.where(density > 0, density, np.nan if y_log else 0), _BLUE, 2, "realized"
        )
        axes.plot(x, gaussian(x, measured["mean"], sigma), _ORANGE, 2, "Gauss, measured sigma")
        axes.plot(x, gaussian(x, 0.0, expected_sigma), _GRAY, 1, "Gauss, captured m0")
        if panel == 0:
            axes.legend("below")
        else:
            axes.note(
                [
                    f"window stats, ~{window['effective_count']:.0f} peak cells",
                    f"mean {measured['mean']:+.4f} m",
                    f"Hs 4 sigma {4 * sigma:.3f} +- {window['hs_standard_error']:.3f} m",
                    f"Hs preset {parameters['hs_m']:.3f} m",
                    *shape_lines,
                ],
                "below",
            )
    canvas.text(
        550,
        16,
        f"{dump.name}: elevation distribution, {dump.frame_count} frames",
        rp.BLACK,
        2,
        "ct",
    )
    png.write_png(path, canvas.pixels)


def plot_slope_histogram(dump: Dump, path) -> None:
    """Slope component histograms against Gaussian fits, with the slope variance."""
    canvas = _figure(1100, 700)
    slope_x = pooled_values(dump, "slope_x")
    slope_y = pooled_values(dump, "slope_y")
    stats_x, stats_y = moments(slope_x), moments(slope_y)
    limit = 5 * max(stats_x["std"], stats_y["std"])
    edges = np.linspace(-limit, limit, 101)
    x = np.linspace(-limit, limit, 400)
    densities = []
    for values in (slope_x, slope_y):
        counts, _ = np.histogram(values, edges)
        densities.append(counts / (values.size * np.diff(edges)))
    peak = max(d.max() for d in densities)
    floor = min(d[d > 0].min() for d in densities) * 0.5
    axes = rp.Axes(
        canvas,
        left=120,
        top=76,
        width=520,
        height=440,
        x_range=(-limit, limit),
        y_range=(floor, peak * 3),
        y_log=True,
        title="components (log)",
        x_label="slope",
        y_label="probability density",
    )
    for density, stats, color, name in (
        (densities[0], stats_x, _BLUE, "dz/dx"),
        (densities[1], stats_y, _GREEN, "dz/dy"),
    ):
        axes.step(edges, np.where(density > 0, density, np.nan), color, 2, name)
        axes.plot(x, gaussian(x, stats["mean"], stats["std"]), color, 1)
    axes.plot([], [], _GRAY, 1, "Gauss fits (thin lines)")
    axes.legend("below")

    folded = [frame["statistics"]["folded_fraction"] for frame in dump.meta["frames"]]
    measured_variance = stats_x["std"] ** 2 + stats_y["std"] ** 2
    lines = [
        f"var dz/dx {stats_x['std'] ** 2:.4g}",
        f"var dz/dy {stats_y['std'] ** 2:.4g}",
        f"slope variance {measured_variance:.4g}",
        f"captured (plan) {dump.plan['captured_slope_variance']:.4g}",
        f"skew x {stats_x['skewness']:+.3f}",
        f"skew y {stats_y['skewness']:+.3f}",
        f"folded fraction {np.mean(folded):.3g}",
        f"choppiness {dump.parameters['choppiness']:g}",
    ]
    for index, line in enumerate(lines):
        canvas.text(680, 90 + index * 26, line, rp.BLACK, 2, "lt")
    canvas.text(
        550, 16, f"{dump.name}: slope distribution, {dump.frame_count} frames", rp.BLACK, 2, "ct"
    )
    png.write_png(path, canvas.pixels)


def plot_time_series(dump: Dump, path) -> None:
    """Elevation against time at three raster points."""
    fractions = [(0.5, 0.5), (0.25, 0.25), (0.75, 0.6)]
    times = np.array(dump.times_s)
    series = []
    for fraction_x, fraction_y in fractions:
        column = min(dump.nx - 1, int(fraction_x * dump.nx))
        row = min(dump.ny - 1, int(fraction_y * dump.ny))
        values = [
            float(dump.read("elevation", frame, True)[row, column])
            for frame in range(dump.frame_count)
        ]
        x = dump.origin_m[0] + column * dump.spacing_m[0]
        y = dump.origin_m[1] + row * dump.spacing_m[1]
        series.append((f"({x:.0f}, {y:.0f}) m", np.array(values)))
    every = np.concatenate([values for _, values in series])
    canvas = _figure()
    axes = rp.Axes(
        canvas,
        **_AXES,
        x_range=rp.padded_range(times, margin=0.02),
        y_range=rp.padded_range(every, margin=0.1),
        title=f"{dump.name}: elevation time series",
        x_label="t (s)",
        y_label="z (m)",
    )
    axes.horizontal_line(dump.parameters["mean_level_m"], _LIGHT)
    for (label, values), color in zip(series, rp.SERIES_COLORS, strict=False):
        axes.plot(times, values, color, 2, label)
        if len(times) <= 60:
            axes.markers(times, values, color, 6)
    axes.legend("rt")
    png.write_png(path, canvas.pixels)


def plot_case(dump_dir, output_dir) -> list[Path]:
    """Every per-case plot that the dump's fields allow; returns the written paths."""
    dump = Dump(dump_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    if dump.has("elevation"):
        jobs += [
            ("spectrum.png", plot_spectrum),
            ("direction.png", plot_direction),
            ("elevation_histogram.png", plot_elevation_histogram),
        ]
        if dump.frame_count > 1:
            jobs.append(("time_series.png", plot_time_series))
    if dump.has("slope_x") and dump.has("slope_y"):
        jobs.append(("slope_histogram.png", plot_slope_histogram))
    written = []
    for name, function in jobs:
        if function(dump, output / name) is not False:
            written.append(output / name)
    return written


def case_metrics(dump: Dump) -> dict:
    """Frame-averaged measurements from meta.json, and the matching expectations."""
    parameters = dump.parameters
    sigma = dump.mean_moment("elevation", "std")
    window = window_statistics(dump, sigma)
    skewness = dump.mean_moment("elevation", "skewness") if window["shape_valid"] else math.nan
    return {
        "hs_measured": 4 * sigma,
        "hs_standard_error": window["hs_standard_error"],
        "skewness_standard_error": window["skewness_standard_error"],
        "peak_wavelengths": window["peak_wavelengths"],
        "hs_preset": parameters["hs_m"],
        "hs_captured": dump.plan["captured_hs_m"],
        "skewness": skewness,
        "mean_measured": dump.mean_moment("elevation", "mean"),
        "mean_configured": parameters["mean_level_m"],
        "slope_variance_measured": dump.mean_moment("slope_x", "variance")
        + dump.mean_moment("slope_y", "variance"),
        "slope_variance_captured": dump.plan["captured_slope_variance"],
        "folded_fraction": float(
            np.mean([frame["statistics"]["folded_fraction"] for frame in dump.meta["frames"]])
        ),
    }


def compare_cases(dump_dirs, path) -> None:
    """A 2x2 panel of Hs, skewness, mean level and slope variance across cases."""
    dumps = [Dump(directory) for directory in dump_dirs]
    metrics = [case_metrics(dump) for dump in dumps]
    index = np.arange(1, len(dumps) + 1)

    def column(key):
        return np.array([metric[key] for metric in metrics], float)

    legend_height = 26 * len(dumps) + 30
    canvas = _figure(1400, 1250 + legend_height)
    panels = [
        (
            "Hs (m)",
            True,
            [
                ("4 sigma measured", "hs_measured", _BLUE),
                ("preset", "hs_preset", _ORANGE),
                ("captured", "hs_captured", _GREEN),
            ],
        ),
        (
            "elevation skewness (window, >= 4 peak wavelengths)",
            False,
            [("measured", "skewness", _BLUE)],
        ),
        (
            "mean level (m)",
            False,
            [("measured", "mean_measured", _BLUE), ("configured", "mean_configured", _ORANGE)],
        ),
        (
            "slope variance",
            True,
            [
                ("measured", "slope_variance_measured", _BLUE),
                ("captured (plan)", "slope_variance_captured", _GREEN),
            ],
        ),
    ]
    for panel, (title, y_log, series) in enumerate(panels):
        errors = {
            "hs_measured": column("hs_standard_error"),
            "skewness": column("skewness_standard_error"),
        }
        values = np.concatenate([column(key) for _, key, _ in series])
        for _, key, _ in series:
            if key in errors:
                values = np.concatenate(
                    [values, column(key) - errors[key], column(key) + errors[key]]
                )
        if not y_log:
            values = np.append(values, 0.0)
        axes = rp.Axes(
            canvas,
            left=130 + (panel % 2) * 680,
            top=60 + (panel // 2) * 600,
            width=540,
            height=420,
            x_range=(0.5, len(dumps) + 0.5),
            y_range=rp.padded_range(values, y_log, 0.15),
            y_log=y_log,
            title=title,
            x_label="case",
        )
        if not y_log:
            axes.horizontal_line(0.0, _LIGHT)
        for offset, (label, key, color) in zip((-0.12, 0.0, 0.12), series, strict=False):
            shift = offset if len(series) > 1 else 0.0
            axes.markers(index + shift, column(key), color, 11, label)
            if key in errors:
                low, high = column(key) - errors[key], column(key) + errors[key]
                axes.error_bars(index + shift, low, high, color)
        axes.legend("below")
    top = 1250
    canvas.text(40, top, "cases:", rp.BLACK, 2, "lt")
    for number, dump in enumerate(dumps, start=1):
        line = f"{number}: {dump.name} - {dump.describe()}"
        canvas.text(40, top + 26 * number, line, rp.TEXT_GRAY, 2, "lt")
    png.write_png(path, canvas.pixels)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    case = commands.add_parser("case", help="per-case plots of one dump")
    case.add_argument("dump_dir")
    case.add_argument("output_dir")
    compare = commands.add_parser("compare", help="one comparison panel across dumps")
    compare.add_argument("output_png")
    compare.add_argument("dump_dirs", nargs="+")
    arguments = parser.parse_args()
    if arguments.command == "case":
        for path in plot_case(arguments.dump_dir, arguments.output_dir):
            print(path)
    else:
        Path(arguments.output_png).parent.mkdir(parents=True, exist_ok=True)
        compare_cases(arguments.dump_dirs, arguments.output_png)
        print(arguments.output_png)


if __name__ == "__main__":
    main()
