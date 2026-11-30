# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the visual review page from a run_review.sh run directory.

    python scripts/make_review.py RUN_DIR [--case OTHER_RUN/CASE ...]

Reads every case directory (case.json plus the block writer's final image) and the point-target
calibrations, and writes RUN_DIR/review/: one set of PNGs per case, summary.md, summary.json
and index.html, which shows everything side by side. Each --case names a case directory of
another run that replaces (or adds) the case of the same name, for example a case rerun on its
own; the page names its run. RUN_DIR keeps the calibration of every geometry.

Per case:
- sigma0 image (dB, fixed dynamic range), single look and a 4 m multilook;
- sigma0 histogram (single look and multilook) against the empirical mean;
- amplitude distribution of the trend-normalized image against the fitted K distribution and
  Rayleigh speckle, with the shape nu;
- azimuth and range intensity spectra and the 2-D intensity spectrum, with the azimuth cutoff
  fitted to the azimuth autocorrelation;
- sigma0 against incidence across the swath, against the empirical mean.

Intensity becomes sigma0 through the calibration run of the same geometry. The image of a point
of RCS s at x integrates to E(x) = s K(x) / R(x)^4 over the ground-plane image, and a
distributed scene has mean intensity sigma0 K(x) / R(x)^4, so sigma0 = |I|^2 R^4 / K(x). K(x)
is the peak response times the ground-plane response area, which scales as R / sin(theta)
(azimuth cell lambda R / 2L, ground-range cell c / (2 B sin theta)): K(x) = K_c (R / R_c)
(sin theta_c / sin theta), with K_c fitted to the five calibration points.

numpy, scipy and the ocean-surface example's raster layer only (no matplotlib in the container).
"""

import argparse
import html
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(EXAMPLE.parents[2] / "tools" / "ocean-surface" / "scripts"))
sys.path.insert(0, str(EXAMPLE / "study"))
import kudryavtsev  # noqa: E402
import png  # noqa: E402
import raster_plot as rp  # noqa: E402
import references as ref  # noqa: E402
import sea_spectrum  # noqa: E402

C0 = 299792458.0
SINGLE_LOOK_DB = (-35.0, 5.0)  # fixed display range of every single-look image
MULTILOOK_DB = (-30.0, 0.0)  # fixed display range of every 4 m multilook
MULTILOOK = 8  # pixels per side of the multilook (0.5 m pixels: 4 m)
# Half sizes (azimuth, range) of the box left out around the ship: the 90 m feeder at heading
# 30 deg spans +-43 m in azimuth and, with its 26 m of height laid over by up to 38 m at 35 deg
# incidence, -66 m to +29 m in range.
SHIP_MASK_M = (50.0, 70.0)
LOOK_AZIMUTH = {"upwind": math.pi, "crosswind": math.pi / 2, "downwind": 0.0}


# --- loading ----------------------------------------------------------------------------------


def load_image(directory):
    """The final complete image (c64 [ny, nx]) and its scene-frame pixel x, y (m)."""
    raw = directory / "image" / "raw"
    images = sorted(raw.glob("block-*-product-data.c64le"))
    if not images:
        return None
    path = images[-1]
    block = path.name.split("-")[1]
    meta = json.loads((raw / f"block-{block}-product-metadata.json").read_text())
    if not (meta.get("complete") and meta.get("contributing_windows") == meta.get("collection_windows")):
        raise RuntimeError(f"{path}: image is not complete")
    axis_x = np.fromfile(raw / f"block-{block}-product-axis_x.f64le", np.float64)
    axis_y = np.fromfile(raw / f"block-{block}-product-axis_y.f64le", np.float64)
    values = np.fromfile(path, np.complex64).reshape(len(axis_y), len(axis_x)).astype(np.complex128)
    origin = np.array(meta["grid_origin_scene_m"])
    xdir, ydir = np.array(meta["grid_x_direction"]), np.array(meta["grid_y_direction"])
    if not (np.allclose(xdir, [1, 0, 0]) and np.allclose(ydir, [0, 1, 0])):
        raise RuntimeError(f"{path}: expected the image axes along +x and +y")
    x = origin[0] + axis_x
    y = origin[1] + axis_y
    return values, x, y


def run_status(run):
    """Each case's (exit code, seconds) from a run's status.txt."""
    status = {}
    status_file = run / "status.txt"
    if status_file.exists():
        for line in status_file.read_text().splitlines():
            name, code, seconds = line.split()
            status[name] = (int(code), int(seconds))
    return status


def load_case(directory, status):
    case = json.loads((directory / "case.json").read_text())
    case["directory"] = directory
    case["status"] = status.get(directory.name, (None, None))
    case["source_run"] = None
    return case


def load_cases(run, overrides=()):
    """The run's cases, with each override case directory (from another run) replacing or adding
    the case of its name."""
    status = run_status(run)
    cases = {record.parent.name: load_case(record.parent, status) for record in sorted(run.glob("*/case.json"))}
    for directory in overrides:
        directory = directory.resolve()
        if not (directory / "case.json").exists():
            raise SystemExit(f"{directory}: no case.json")
        case = load_case(directory, run_status(directory.parent))
        if case["calibration"]:
            raise SystemExit(f"{directory}: a calibration cannot replace the run's own")
        case["source_run"] = directory.parent.name
        cases[directory.name] = case
    return dict(sorted(cases.items()))


# --- calibration ------------------------------------------------------------------------------


def response_scale(x, y, altitude, srp):
    """K(x) / K_c = (R / R_c) (sin theta_c / sin theta) on the flat sea, theta from nadir."""
    ground = np.hypot(x, y)
    slant = np.sqrt(ground**2 + altitude**2)
    ground_c = math.hypot(srp[0], srp[1])
    slant_c = math.hypot(ground_c, altitude)
    return (slant / slant_c) * (ground_c / slant_c) / (ground / slant)


def calibrate(case):
    """K_c from the point targets, the spread of E R^4 / (s K(x) / K_c) across them (dB) with
    and without the response-area scaling, and each peak against the radar equation (dB,
    isotropic unit gains, Pt 1 W, TX loss 1)."""
    loaded = load_image(case["directory"])
    if loaded is None:
        return None
    values, x, y = loaded
    geometry = case["geometry"]
    pixel = geometry["pixel_m"]
    altitude = geometry["altitude_m"]
    wavelength = geometry["wavelength_m"]
    power = np.abs(values) ** 2
    half = int(round(20.0 / pixel))
    constants, scales, peaks, widths = [], [], [], []
    for target in case["calibration_targets"]:
        tx, ty = target["position_m"][:2]
        ix, iy = int(np.argmin(np.abs(x - tx))), int(np.argmin(np.abs(y - ty)))
        window = power[max(iy - half, 0) : iy + half + 1, max(ix - half, 0) : ix + half + 1]
        energy = float(window.sum()) * pixel * pixel
        slant = math.sqrt(tx * tx + ty * ty + altitude * altitude)
        constants.append(energy * slant**4 / target["rcs_sqm"])
        scales.append(float(response_scale(tx, ty, altitude, geometry["srp_m"])))
        peak = float(window.max())
        expected = target["rcs_sqm"] * wavelength**2 / ((4 * math.pi) ** 3 * slant**4)
        peaks.append(10 * math.log10(peak / expected))
        widths.append(energy / peak)  # integrated response area, m^2
    constants = np.array(constants)
    centered = constants / np.array(scales)
    return {
        "K": float(centered.mean()),
        "spread_db": float(10 * np.log10(centered.max() / centered.min())),
        "unscaled_spread_db": float(10 * np.log10(constants.max() / constants.min())),
        "peak_vs_radar_equation_db": peaks,
        "response_area_m2": float(np.mean(widths)),
    }


# --- per-case analysis ------------------------------------------------------------------------


def case_reference(case, x, y):
    """Empirical sigma0 per pixel, and the case's pixel incidence (deg)."""
    settings, geometry = case["settings"], case["geometry"]
    altitude = geometry["altitude_m"]
    xx, yy = np.meshgrid(x, y)
    incidence = np.degrees(np.arctan2(np.hypot(xx, yy), altitude))
    look = np.arctan2(yy, xx)
    azimuth = look - math.radians(case["wind_direction_deg"])
    wind = sea_wind(settings)
    horizontal = settings["polarization"] == "hh"
    return ref.empirical_sigma0(settings["band"], horizontal, wind, incidence, azimuth), incidence


def sea_wind(settings):
    overrides = settings.get("sea_overrides") or {}
    return float(overrides.get("wind_speed_mps", sea_spectrum.SEA_STATE_PRESETS[settings["sea_state"]][0]))


def sea_of(settings, direction_deg):
    overrides = settings.get("sea_overrides") or {}
    return sea_spectrum.sea_parameters(
        settings["sea_state"],
        direction_deg,
        hs_m=overrides.get("hs_m"),
        tp_s=overrides.get("tp_s"),
        gamma=overrides.get("gamma"),
        spreading_s_max=overrides.get("spreading_s_max"),
        wind_speed_mps=overrides.get("wind_speed_mps"),
    )


def multilook(values, factor):
    ny, nx = (values.shape[0] // factor) * factor, (values.shape[1] // factor) * factor
    return values[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


def smooth_rows(profile, width):
    kernel = np.ones(width) / width
    padded = np.pad(profile, width // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: profile.size]


def autocorrelation(values, axis):
    """Mean autocorrelation of zero-mean values along axis (biased), normalized at lag 0."""
    n = values.shape[axis]
    spectrum = np.abs(np.fft.fft(values, 2 * n, axis=axis)) ** 2
    acf = np.fft.ifft(spectrum, axis=axis).real
    acf = acf.mean(axis=1 - axis)[:n]
    return acf / acf[0]


def correlation_length(acf, pixel):
    """First lag where the autocorrelation drops below 1/e, interpolated (m)."""
    below = np.nonzero(acf < math.exp(-1.0))[0]
    if below.size == 0:
        return math.inf
    k = below[0]
    if k == 0:
        return 0.0
    fraction = (acf[k - 1] - math.exp(-1.0)) / (acf[k - 1] - acf[k])
    return (k - 1 + fraction) * pixel


def azimuth_cutoff(acf, pixel):
    """lambda_c of a fit a exp(-(pi x / lambda_c)^2) to the azimuth autocorrelation of the
    normalized intensity over 3-150 m (Kerbaol et al. 1998), leaving out the speckle peak."""
    lags = np.arange(acf.size) * pixel
    use = (lags >= 3.0) & (lags <= 150.0)
    if acf[use][0] <= 0:
        return math.nan
    try:
        (amplitude, cutoff), _ = optimize.curve_fit(
            lambda lag, a, lc: a * np.exp(-((math.pi * lag / lc) ** 2)),
            lags[use],
            acf[use],
            p0=(acf[use][0], 50.0),
            bounds=([0.0, 1.0], [10.0, 5000.0]),
        )
    except RuntimeError:
        return math.nan
    return float(cutoff)


def coherence_time(settings, geometry, sea, azimuth_rad):
    """The speckle coherence time the mechanism uses (patch_kernels.cu):
    tau_c = lambda / (2 sqrt 2 pi sigma_v), sigma_v the LOS orbital-velocity spread of the
    unresolved bands, the sea over [pi / spacing, 2 pi) plus B_K over [2 pi, k_r / 4), here from
    the design study's numpy ports. azimuth_rad is the look from the wind's "toward" direction."""
    theta = math.radians(geometry["incidence_deg"])
    k_radar = 2 * math.pi / geometry["wavelength_m"]
    k_cut = math.pi / geometry["patch_spacing_m"]
    join = 2 * math.pi
    sea_band = sea_spectrum.band_moments(sea, [k_cut, join], 0.0, theta, panels=200)[0]
    along, across, vertical = sea_band["velocity_up"], sea_band["velocity_cross"], sea_band["velocity_vertical"]
    spectrum = kudryavtsev.ShortWaveSpectrum(kudryavtsev.wind_from_speed(sea_wind(settings)))
    edges = np.linspace(math.log(join), math.log(k_radar / 4), 801)
    log_k = 0.5 * (edges[1:] + edges[:-1])
    k = np.exp(log_k)[:, None]
    phi = (np.arange(360) + 0.5) * (2 * math.pi / 360) - math.pi
    weight = (edges[1] - edges[0]) * (2 * math.pi / 360)
    scale = kudryavtsev.angular_frequency(k) ** 2 / k**2
    saturation = spectrum.saturation(k, phi[None, :])
    along += float(np.sum(weight * scale * saturation * np.cos(phi) ** 2))
    across += float(np.sum(weight * scale * saturation * np.sin(phi) ** 2))
    vertical += float(np.sum(weight * scale * saturation))
    los = math.sin(theta) ** 2 * (along * math.cos(azimuth_rad) ** 2 + across * math.sin(azimuth_rad) ** 2) + (
        math.cos(theta) ** 2 * vertical)
    return geometry["wavelength_m"] / (2 * math.sqrt(2) * math.pi * math.sqrt(los))


def analyze(case, calibration):
    loaded = load_image(case["directory"])
    if loaded is None:
        return None
    values, x, y = loaded
    settings, geometry = case["settings"], case["geometry"]
    altitude = geometry["altitude_m"]
    pixel = geometry["pixel_m"]
    xx, yy = np.meshgrid(x, y)
    slant = np.sqrt(xx**2 + yy**2 + altitude**2)
    scale = response_scale(xx, yy, altitude, geometry["srp_m"])
    sigma0 = np.abs(values) ** 2 * slant**4 / (calibration["K"] * scale)
    empirical, incidence = case_reference(case, x, y)

    mask = np.ones(sigma0.shape, bool)
    ship_box = None
    if settings.get("ship"):
        srp = geometry["srp_m"]
        ship_box = (np.abs(xx - srp[0]) < SHIP_MASK_M[0]) & (np.abs(yy - srp[1]) < SHIP_MASK_M[1])
        mask &= ~ship_box
    mean = float(sigma0[mask].mean())
    reference = float(empirical[mask].mean())

    # Trend: the azimuth mean of each range row, smoothed over 16 m of range; it removes the
    # R^4-calibrated incidence trend and keeps the wave texture.
    rows = np.array([sigma0[i][mask[i]].mean() if mask[i].any() else np.nan for i in range(sigma0.shape[0])])
    rows = np.where(np.isfinite(rows), rows, np.nanmean(rows))
    trend = smooth_rows(rows, int(round(16.0 / pixel)))[:, None]
    normalized = sigma0 / trend
    samples = normalized[::2, ::2][mask[::2, ::2]]  # about one sample per resolution cell
    shape = ref.k_shape_estimates(samples)

    looks = multilook(sigma0, MULTILOOK)
    look_mask = multilook(mask.astype(float), MULTILOOK) == 1.0
    centered = np.where(mask, normalized - 1.0, 0.0)
    acf_azimuth = autocorrelation(centered, axis=1)
    acf_range = autocorrelation(centered, axis=0)

    # Intensity spectra of the multilook (4 m), trend-normalized and mean-removed.
    look_normalized = looks / multilook(np.broadcast_to(trend, sigma0.shape), MULTILOOK)
    field = np.where(look_mask, look_normalized - 1.0, 0.0)
    field = field * np.outer(np.hanning(field.shape[0]), np.hanning(field.shape[1]))
    spectrum2d = np.fft.fftshift(np.abs(np.fft.fft2(field)) ** 2)
    step = MULTILOOK * pixel
    kx = np.fft.fftshift(np.fft.fftfreq(field.shape[1], step)) * 2 * math.pi
    ky = np.fft.fftshift(np.fft.fftfreq(field.shape[0], step)) * 2 * math.pi
    azimuth_spectrum = spectrum2d.sum(axis=0)
    range_spectrum = spectrum2d.sum(axis=1)

    # Expected azimuth cutoff 2 pi (R/V) sigma_vr, from the resolved sea's LOS orbital velocity.
    sea = sea_of(settings, case["wind_direction_deg"])
    theta = math.radians(geometry["incidence_deg"])
    look_from_wave = math.pi / 2 - math.radians(case["wind_direction_deg"])
    k_cut = math.pi / geometry["patch_spacing_m"]
    moments = sea_spectrum.band_moments(sea, [1e-4, k_cut], look_from_wave, theta, panels=200)[0]
    sigma_vr = math.sqrt(moments["velocity_los"])
    expected_cutoff = 2 * math.pi * geometry["r_over_v_s"] * sigma_vr
    tau_c = coherence_time(settings, geometry, sea, look_from_wave)
    # Azimuth spread of a patch whose return decorrelates in tau_c: lambda R / (2 V tau_c).
    coherence_spread = geometry["wavelength_m"] * geometry["slant_range_m"] / (2 * geometry["speed_mps"] * tau_c)

    incidence_bins = np.arange(math.floor(incidence.min() * 4) / 4, incidence.max() + 0.25, 0.25)
    which = np.digitize(incidence, incidence_bins)
    profile = []
    for b in range(1, incidence_bins.size):
        selected = (which == b) & mask
        if selected.sum() > 1000:
            centre = 0.5 * (incidence_bins[b - 1] + incidence_bins[b])
            profile.append((centre, float(sigma0[selected].mean()), float(empirical[selected].mean())))

    box_ok = ref.inside_validity(settings["band"], settings["polarization"] == "hh", sea_wind(settings),
                                 *geometry["incidence_span_deg"])
    return {
        "sigma0": sigma0,
        "mask": mask,
        "looks": looks,
        "look_mask": look_mask,
        "samples": samples,
        "mean_sigma0": mean,
        "reference_sigma0": reference,
        "delta_db": 10 * math.log10(mean / reference),
        "inside_validity": box_ok,
        "shape": shape,
        "acf_azimuth": acf_azimuth,
        "acf_range": acf_range,
        "correlation_azimuth_m": correlation_length(acf_azimuth, pixel),
        "correlation_range_m": correlation_length(acf_range, pixel),
        "cutoff_m": azimuth_cutoff(acf_azimuth, pixel),
        "expected_cutoff_m": expected_cutoff,
        "sigma_vr_mps": sigma_vr,
        "tau_c_s": tau_c,
        "coherence_spread_m": coherence_spread,
        "peak_wavelength_m": 2 * math.pi * sea.peak_rad_s**-2 * sea_spectrum.GRAVITY_MPS2,
        "spectrum2d": spectrum2d,
        "kx": kx,
        "ky": ky,
        "azimuth_spectrum": azimuth_spectrum,
        "range_spectrum": range_spectrum,
        "profile": profile,
        "wind_mps": sea_wind(settings),
        "pixel_m": pixel,
        # The ship box's integrated sigma0 (ship and sea, m^2), and what the sea alone would give
        # there at the mean of the rest of the image.
        "ship_box_rcs_m2": float(sigma0[ship_box].sum()) * pixel**2 if ship_box is not None else None,
        "ship_box_sea_m2": mean * float(ship_box.sum()) * pixel**2 if ship_box is not None else None,
    }


# --- rendering --------------------------------------------------------------------------------


def gray(values_db, low, high):
    scaled = np.clip((values_db - low) / (high - low), 0.0, 1.0)
    level = (scaled * 255.0 + 0.5).astype(np.uint8)
    return np.repeat(level[:, :, None], 3, axis=2)


def heat(values, low, high):
    """A dark-to-light sequential map (blue to yellow) for the 2-D spectrum."""
    t = np.clip((values - low) / (high - low), 0.0, 1.0)[..., None]
    stops = np.array([[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]], float)
    position = t * (len(stops) - 1)
    index = np.minimum(position.astype(int), len(stops) - 2)
    fraction = position - index
    rgb = stops[index[..., 0]] * (1 - fraction) + stops[index[..., 0] + 1] * fraction
    return rgb.astype(np.uint8)


def image_panel(path, pixels_rgb, title, lines, extent_m, value_range, unit="dB"):
    """An image with far range at the top, a title, notes and a gray scale bar."""
    height, width = pixels_rgb.shape[:2]
    canvas = rp.Canvas(width + 190, height + 110)
    canvas.text(10, 10, title, rp.BLACK, 2)
    for index, line in enumerate(lines):
        canvas.text(10, 32 + 18 * index, line, rp.TEXT_GRAY, 2)
    top = 32 + 18 * len(lines) + 10
    canvas.blit(pixels_rgb[::-1], 10, top)
    canvas.stroke_rect(9, top - 1, 11 + width, top + height + 1, rp.BLACK)
    canvas.text(10, top + height + 8, f"azimuth x ->   {extent_m:.0f} m x {extent_m:.0f} m, far range up", rp.TEXT_GRAY, 2)
    bar = np.linspace(1, 0, height)[:, None] * np.ones((1, 24))
    level = (bar * 255).astype(np.uint8)
    canvas.blit(np.repeat(level[:, :, None], 3, axis=2), width + 30, top)
    low, high = value_range
    for value in np.arange(low, high + 1e-9, 5.0):
        row = top + int(round((high - value) / (high - low) * (height - 1)))
        canvas.fill_rect(width + 54, row, width + 58, row + 1, rp.BLACK)
        canvas.text(width + 72, row, f"{value:.0f} {unit}", rp.BLACK, 2, "lm")
    canvas.pixels = canvas.pixels[: top + height + 30]
    png.write_png(path, canvas.pixels)


def histogram_plot(path, case, result):
    canvas = rp.Canvas(760, 470)
    single = 10 * np.log10(np.maximum(result["sigma0"][result["mask"]], 1e-12))
    looks = 10 * np.log10(np.maximum(result["looks"][result["look_mask"]], 1e-12))
    edges = np.arange(-50.0, 15.01, 0.5)
    h1, _ = np.histogram(single, edges, density=True)
    h2, _ = np.histogram(looks, edges, density=True)
    mean_db = 10 * math.log10(result["mean_sigma0"])
    ref_db = 10 * math.log10(result["reference_sigma0"])
    # Pure speckle (exponential intensity) at a constant sigma0 equal to the measured mean.
    centers = 0.5 * (edges[1:] + edges[:-1])
    ratio = 10 ** ((centers - mean_db) / 10)
    speckle = np.log(10) / 10 * ratio * np.exp(-ratio)
    top = max(h1.max(), h2.max()) * 1.8  # room for the legend above the curves
    axes = rp.Axes(canvas, 110, 50, 620, 320, (mean_db - 30, mean_db + 15), (0, top),
                   title="sigma0 histogram", x_label="sigma0 (dB)", y_label="density (1/dB)")
    axes.step(edges, h1, rp.SERIES_COLORS[0], 2, "single look")
    axes.step(edges, h2, rp.SERIES_COLORS[1], 2, "4 m multilook")
    axes.plot(centers, speckle, rp.SERIES_COLORS[2], 2, "speckle only, mean sigma0")
    axes.vertical_line(ref_db, rp.SERIES_COLORS[6], 2, f"empirical mean {ref_db:.1f} dB")
    axes.vertical_line(mean_db, rp.SERIES_COLORS[3], 2, f"measured mean {mean_db:.1f} dB")
    axes.legend("rt")
    png.write_png(path, canvas.pixels)


def amplitude_plot(path, result):
    canvas = rp.Canvas(760, 470)
    amplitude = np.sqrt(result["samples"] / result["samples"].mean())
    edges = np.linspace(0, 6, 121)
    hist, _ = np.histogram(amplitude, edges, density=True)
    centers = 0.5 * (edges[1:] + edges[:-1])
    nu = result["shape"]["ml"]
    axes = rp.Axes(canvas, 110, 50, 620, 320, (0, 6), (1e-6, 2.0), y_log=True,
                   title="normalized amplitude", x_label="amplitude / rms", y_label="density")
    axes.markers(centers[hist > 0], hist[hist > 0], rp.SERIES_COLORS[0], 5, "image")
    axes.plot(centers, ref.k_amplitude_pdf(centers, nu), rp.SERIES_COLORS[1], 2, f"K, nu = {nu:.3g} (ML)")
    axes.plot(centers, ref.rayleigh_pdf(centers), rp.SERIES_COLORS[2], 2, "Rayleigh")
    axes.legend("rt")
    png.write_png(path, canvas.pixels)


def spectra_plot(path, result):
    canvas = rp.Canvas(760, 470)
    kx, ky = result["kx"], result["ky"]
    az = result["azimuth_spectrum"]
    rg = result["range_spectrum"]
    scale = max(az.max(), rg.max())
    kmax = 0.6
    axes = rp.Axes(canvas, 110, 50, 620, 320, (0.0, kmax), (1e-4, 1.5), y_log=True,
                   title="intensity spectra (4 m multilook)", x_label="wavenumber (rad/m)",
                   y_label="power / max")
    positive_x, positive_y = kx > 0, ky > 0
    axes.plot(kx[positive_x], (az[positive_x] + az[::-1][positive_x]) / (2 * scale), rp.SERIES_COLORS[0], 2, "azimuth")
    axes.plot(ky[positive_y], (rg[positive_y] + rg[::-1][positive_y]) / (2 * scale), rp.SERIES_COLORS[1], 2, "range")
    kp = 2 * math.pi / result["peak_wavelength_m"]
    axes.labeled_line(kp, "wave peak", rp.SERIES_COLORS[6])
    if math.isfinite(result["cutoff_m"]):
        axes.labeled_line(2 * math.pi / result["cutoff_m"], "fit cutoff", rp.SERIES_COLORS[3])
    axes.labeled_line(2 * math.pi / result["expected_cutoff_m"], "2pi(R/V)s_vr", rp.SERIES_COLORS[2])
    axes.legend("rt")
    png.write_png(path, canvas.pixels)


def spectrum2d_panel(path, result):
    kx, ky, power = result["kx"], result["ky"], result["spectrum2d"]
    keep_x, keep_y = np.abs(kx) <= 0.4, np.abs(ky) <= 0.4
    power = power[np.ix_(keep_y, keep_x)]
    log = 10 * np.log10(np.maximum(power / power.max(), 1e-12))
    rgb = heat(log, -30.0, 0.0)
    zoom = max(1, 360 // rgb.shape[0])
    rgb = np.repeat(np.repeat(rgb, zoom, axis=0), zoom, axis=1)
    image_panel(path, rgb, "2-D intensity spectrum", ["kx, ky in [-0.4, 0.4] rad/m, range up", "30 dB, peak-normalized"],
                0.8, (-30.0, 0.0))


def profile_plot(path, result):
    canvas = rp.Canvas(760, 470)
    profile = np.array(result["profile"])
    if profile.size == 0:
        png.write_png(path, canvas.pixels)
        return
    measured = 10 * np.log10(profile[:, 1])
    expected = 10 * np.log10(profile[:, 2])
    low = min(measured.min(), expected.min()) - 2
    high = max(measured.max(), expected.max()) + 2
    axes = rp.Axes(canvas, 110, 50, 620, 320, (profile[0, 0] - 0.2, profile[-1, 0] + 0.2), (low, high),
                   title="sigma0 across the swath", x_label="incidence (deg)", y_label="sigma0 (dB)")
    axes.plot(profile[:, 0], expected, rp.SERIES_COLORS[6], 2, "empirical mean")
    axes.markers(profile[:, 0], measured, rp.SERIES_COLORS[0], 7, "image, 0.25 deg bins")
    axes.legend("rt")
    png.write_png(path, canvas.pixels)


def render(case_name, case, result, out):
    settings, geometry = case["settings"], case["geometry"]
    db = 10 * np.log10(np.maximum(result["sigma0"], 1e-12))
    lines = [describe(settings), f"mean {10 * math.log10(result['mean_sigma0']):.2f} dB, empirical "
             f"{10 * math.log10(result['reference_sigma0']):.2f} dB, nu {result['shape']['ml']:.3g}"]
    image_panel(out / f"{case_name}-image.png", gray(db, *SINGLE_LOOK_DB), f"{case_name}: sigma0, single look",
                lines, geometry["image_m"], SINGLE_LOOK_DB)
    looks_db = 10 * np.log10(np.maximum(result["looks"], 1e-12))
    zoom = 4
    rgb = gray(looks_db, *MULTILOOK_DB)
    rgb = np.repeat(np.repeat(rgb, zoom, axis=0), zoom, axis=1)
    image_panel(out / f"{case_name}-multilook.png", rgb, f"{case_name}: sigma0, 4 m multilook", lines,
                geometry["image_m"], MULTILOOK_DB)
    histogram_plot(out / f"{case_name}-histogram.png", case, result)
    amplitude_plot(out / f"{case_name}-amplitude.png", result)
    spectra_plot(out / f"{case_name}-spectra.png", result)
    spectrum2d_panel(out / f"{case_name}-spectrum2d.png", result)
    profile_plot(out / f"{case_name}-profile.png", result)


# --- summary ----------------------------------------------------------------------------------


def describe(settings):
    parts = [f"{settings['band'].upper()} {settings['polarization'].upper()} {settings['incidence_deg']:g} deg",
             f"SS{settings['sea_state']} {settings.get('look', 'upwind')}"]
    if settings.get("sea_overrides"):
        parts.append("swell " + " ".join(f"{k.split('_')[0]} {v:g}" for k, v in settings["sea_overrides"].items()))
    off = [name for name, on in (settings.get("components") or {}).items() if not on]
    if off:
        parts.append("off: " + ",".join(off))
    if settings.get("ship"):
        parts.append("ship")
    return ", ".join(parts)


def ship_method(case):
    """The ship's complex_scene mechanism (runs before the ship record in case.json used po)."""
    return (case.get("ship") or {}).get("method", "po")


def plain(settings):
    """The settings that make a case a plain sea case (no switches, overrides or ship)."""
    return not settings.get("components") and not settings.get("sea_overrides") and not settings.get("ship")


def key_without(settings, *names):
    keep = {k: v for k, v in settings.items() if k not in names}
    return json.dumps(keep, sort_keys=True)


def db(value):
    return 10 * math.log10(value)


def fmt(value, digits=2):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def summarize(cases, results, calibrations):
    sections = {}
    rows = []
    for name, case in cases.items():
        if case["calibration"] or name not in results:
            continue
        r, s = results[name], case["settings"]
        rows.append([name, describe(s), f"{r['wind_mps']:.1f}", fmt(db(r["mean_sigma0"])), fmt(db(r["reference_sigma0"])),
                     fmt(r["delta_db"]), "yes" if r["inside_validity"] else "no (blend / edge carry)",
                     case["status"][1] if case["status"][1] is not None else "-"])
    sections["sigma0"] = table(
        ["case", "settings", "U10 (m/s)", "mean sigma0 (dB)", "empirical (dB)", "delta (dB)", "inside GMF validity",
         "run (s)"], rows)

    plain_cases = {n: c for n, c in cases.items() if not c["calibration"] and n in results and plain(c["settings"])}
    rows = []
    for name, case in plain_cases.items():
        s = case["settings"]
        if s["polarization"] != "vv":
            continue
        for other_name, other in plain_cases.items():
            o = other["settings"]
            if o["polarization"] == "hh" and key_without(o, "polarization") == key_without(s, "polarization"):
                measured = db(results[name]["mean_sigma0"] / results[other_name]["mean_sigma0"])
                expected = db(results[name]["reference_sigma0"] / results[other_name]["reference_sigma0"])
                rows.append([f"{name} / {other_name}", fmt(measured), fmt(expected), fmt(measured - expected),
                             "right sign" if measured > 0 else "WRONG SIGN"])
    sections["pol"] = table(["pair", "VV/HH measured (dB)", "empirical (dB)", "delta (dB)", "sign"], rows)

    rows = []
    for name, case in plain_cases.items():
        s = case["settings"]
        if s.get("look", "upwind") != "upwind":
            continue
        for other_name, other in plain_cases.items():
            o = other["settings"]
            if o.get("look") == "crosswind" and key_without(o, "look") == key_without(s, "look"):
                measured = db(results[name]["mean_sigma0"] / results[other_name]["mean_sigma0"])
                expected = db(results[name]["reference_sigma0"] / results[other_name]["reference_sigma0"])
                rows.append([f"{name} / {other_name}", fmt(measured), fmt(expected), fmt(measured - expected)])
    sections["updown"] = table(["pair", "up/cross measured (dB)", "empirical (dB)", "delta (dB)"], rows)

    rows = []
    for name, case in cases.items():
        s = case["settings"]
        if case["calibration"] or name not in results or not s.get("components"):
            continue
        base_settings = {k: v for k, v in s.items() if k != "components"}
        base = next((n for n, c in plain_cases.items() if json.dumps(c["settings"], sort_keys=True)
                     == json.dumps(base_settings, sort_keys=True)), None)
        if base is None:
            continue
        delta = db(results[name]["mean_sigma0"] / results[base]["mean_sigma0"])
        off = ",".join(k for k, v in s["components"].items() if not v)
        rows.append([name, off, base, fmt(delta), fmt(results[name]["shape"]["ml"], 3),
                     fmt(results[base]["shape"]["ml"], 3)])
    sections["components"] = table(["case", "off", "base", "sigma0 off - on (dB)", "nu off", "nu base"], rows)

    rows = []
    for name, case in cases.items():
        if case["calibration"] or name not in results:
            continue
        r, s, g = results[name], case["settings"], case["geometry"]
        grazing = 90.0 - g["incidence_deg"]
        cell = calibrations[(s["band"], round(g["incidence_deg"]))]["response_area_m2"]
        rows.append([name, fmt(r["shape"]["ml"], 3), fmt(r["shape"]["zlogz"], 3), fmt(r["shape"]["moments"], 3),
                     fmt(ref.wtw_shape(grazing, cell, s["polarization"]), 3), fmt(r["correlation_azimuth_m"], 1),
                     fmt(r["correlation_range_m"], 1), fmt(1e3 * r["tau_c_s"], 0), fmt(r["coherence_spread_m"], 1), fmt(r["cutoff_m"], 0), fmt(r["expected_cutoff_m"], 0),
                     fmt(r["peak_wavelength_m"], 0)])
    sections["k"] = table(
        ["case", "nu ML", "nu zlogz", "nu moments", "nu WTW (extrapolated)", "ACF 1/e azimuth (m)", "ACF 1/e range (m)",
         "tau_c (ms)", "lambda R / (2 V tau_c) (m)", "azimuth cutoff fit (m)", "2pi(R/V)sigma_vr (m)", "wave peak lambda (m)"], rows)

    rows = []
    for (band, incidence), c in sorted(calibrations.items()):
        rows.append([f"{band.upper()} {incidence} deg", f"{c['K']:.4e}", fmt(c["spread_db"], 3), fmt(c["unscaled_spread_db"], 3),
                     " ".join(fmt(v, 2) for v in c["peak_vs_radar_equation_db"]), fmt(c["response_area_m2"], 3)])
    sections["calibration"] = table(
        ["geometry", "K_c (W m^6 / m^2)", "K spread over 5 points (dB)", "spread without the R / sin scaling (dB)", "peaks vs radar equation (dB)",
         "integrated response area (m^2)"], rows)

    rows = []
    seen = set()
    for name, case in cases.items():
        g = case["geometry"]
        key = (g["band"], round(g["incidence_deg"]))
        if key in seen:
            continue
        seen.add(key)
        rows.append([f"{g['band'].upper()} {g['incidence_deg']:g} deg", f"{g['carrier_hz'] / 1e9:.3f}",
                     f"{g['bandwidth_hz'] / 1e6:.0f}", f"{g['samples']}", f"{g['frequency_step_hz'] / 1e3:.0f}",
                     f"{g['aperture_m']:.0f}", f"{g['pulses']}", f"{g['prf_hz']:.0f}", f"{g['duration_s']:.2f}",
                     f"{g['slant_range_m']:.0f}", f"{g['r_over_v_s']:.1f}",
                     f"{g['incidence_span_deg'][0]:.1f}-{g['incidence_span_deg'][1]:.1f}"])
    sections["geometry"] = table(
        ["geometry", "f (GHz)", "B (MHz)", "frequencies", "step (kHz)", "aperture (m)", "pulses", "PRF (Hz)", "T (s)",
         "R (m)", "R/V (s)", "incidence span (deg)"], rows)
    return sections


def markdown_page(run, cases, sections):
    order = [("Collections", "geometry"), ("Calibration", "calibration"), ("Mean sigma0 against CMOD5.N / XMOD2", "sigma0"),
             ("HH/VV", "pol"), ("Upwind/crosswind", "updown"), ("Component switches", "components"),
             ("K shape, correlation and azimuth cutoff", "k")]
    text = [f"# Sea-clutter SAR review summary: {run.name}", ""]
    text += [f"Case {name} is from run {case['source_run']}." for name, case in cases.items() if case["source_run"]]
    text += [""] if text[-1] else []
    for title, key in order:
        text += [f"## {title}", "", sections[key], ""]
    return "\n".join(text)


def html_table(markdown):
    lines = [line for line in markdown.splitlines() if line.strip()]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    body = [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr></thead><tbody>"]
    for row in body:
        out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def group_of(case):
    s = case["settings"]
    if s.get("ship"):
        return "6. Ship on sea state 3"
    if s.get("components"):
        return "5. Component and speckle controls"
    if s.get("sea_overrides"):
        return "4. Swell"
    if float(s["incidence_deg"]) != 35.0:
        return "3. Incidence"
    return "1. X band, 35 deg" if s["band"] == "x" else "2. C band, 35 deg"


def html_page(run, cases, results, sections):
    css = """
:root { --bg: #ffffff; --fg: #1d1d1f; --muted: #5f6368; --rule: #d9d9de; --panel: #f5f5f7; }
@media (prefers-color-scheme: dark) { :root { --bg: #16171a; --fg: #e8e8ea; --muted: #a0a3a8; --rule: #33353a; --panel: #202226; } }
body { background: var(--bg); color: var(--fg); font: 14px/1.45 system-ui, sans-serif; margin: 0 16px 48px; }
h1 { font-size: 22px; margin: 20px 0 4px; } h2 { font-size: 18px; margin: 28px 0 8px; border-bottom: 1px solid var(--rule); }
h3 { font-size: 15px; margin: 18px 0 6px; }
p.note { color: var(--muted); max-width: 70em; }
table { border-collapse: collapse; margin: 6px 0 14px; font-size: 13px; }
th, td { border: 1px solid var(--rule); padding: 3px 7px; text-align: left; white-space: nowrap; }
th { background: var(--panel); }
.wrap { overflow-x: auto; }
.row { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 6px; }
.row img { height: 360px; width: auto; background: #fff; border: 1px solid var(--rule); }
.slot { border: 2px dashed var(--rule); padding: 24px; color: var(--muted); max-width: 60em; }
"""
    order = [("Collections", "geometry"), ("Calibration", "calibration"),
             ("Mean sigma0 against CMOD5.N / XMOD2", "sigma0"), ("HH/VV", "pol"), ("Upwind/crosswind", "updown"),
             ("Component switches", "components"), ("K shape, correlation and azimuth cutoff", "k")]
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
             f"<title>Sea-clutter SAR review</title><style>{css}</style></head><body>",
             f"<h1>Sea-clutter SAR review: {html.escape(run.name)}</h1>",
             "<p class='note'>Every image is calibrated to sigma0 with the point-target run of its geometry and shown "
             f"with far range at the top and azimuth to the right; single-look images span {SINGLE_LOOK_DB[0]:.0f} to "
             f"{SINGLE_LOOK_DB[1]:.0f} dB and 4 m multilooks {MULTILOOK_DB[0]:.0f} to {MULTILOOK_DB[1]:.0f} dB for every "
             "case. See the example README for the geometry and the reading of each plot.</p>",
             "<h2>Summary</h2>"]
    for title, key in order:
        parts += [f"<h3>{html.escape(title)}</h3>", "<div class='wrap'>", html_table(sections[key]), "</div>"]
    parts += ["<h2>Real X-band ocean scene</h2>",
              "<div class='slot'>Slot for a qualitative side-by-side with a real X-band SAR ocean scene "
              "(for example a TerraSAR-X or COSMO-SkyMed spotlight scene over open sea at 30-40 deg incidence). "
              "No real X-band ocean image exists in the repository, and none was downloaded for this review; "
              "place one beside the X-band cases here.</div>"]
    groups = {}
    for name, case in cases.items():
        if case["calibration"]:
            continue
        groups.setdefault(group_of(case), []).append(name)
    for group in sorted(groups):
        parts.append(f"<h2>{html.escape(group[3:])}</h2>")
        if group.startswith("6."):
            parts.append("<p class='note'>The ship and the sea share one scatter stage; the ship's "
                         f"{2 * SHIP_MASK_M[0]:.0f} m x {2 * SHIP_MASK_M[1]:.0f} m box is left out of the statistics. "
                         "Single-bounce PO alone gives the ship only about 6 dBsm in this geometry (README, \"Ship\"), "
                         "so the case uses SBR.</p>")
        for name in sorted(groups[group]):
            case = cases[name]
            parts.append(f"<h3>{html.escape(name)}: {html.escape(describe(case['settings']))}</h3>")
            if case["source_run"]:
                parts.append(f"<p class='note'>From run {html.escape(case['source_run'])} (rerun on its own, with "
                             "this run's calibration of its geometry).</p>")
            if case["settings"].get("ship") and name in results and results[name]["ship_box_rcs_m2"]:
                r = results[name]
                parts.append(f"<p class='note'>Ship ({html.escape(ship_method(case))}): the box integrates to "
                             f"{db(r['ship_box_rcs_m2']):.1f} dBsm (ship and sea), against {db(r['ship_box_sea_m2']):.1f} dBsm "
                             "for the sea alone at the mean sigma0 of the rest of the image.</p>")
            if name not in results:
                code = case["status"][0]
                parts.append(f"<p class='note'>No image (exit code {code}); see {html.escape(name)}/stderr.log.</p>")
                continue
            parts.append("<div class='row'>")
            for suffix in ("image", "multilook", "histogram", "amplitude", "spectra", "spectrum2d", "profile"):
                parts.append(f"<a href='{name}-{suffix}.png'><img src='{name}-{suffix}.png' alt='{name} {suffix}'></a>")
            parts.append("</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def self_check():
    """The numpy XMOD2 against the digitized Fig. 6.3 points (published_references.hpp)."""
    figure = [(20, 0, -0.62), (30, 0, -7.52), (40, 0, -10.97), (20, 1, -2.07), (30, 1, -11.03), (40, 1, -14.69),
              (20, 2, -0.17), (30, 2, -8.21), (40, 2, -12.31)]
    azimuth = {0: math.pi, 1: math.pi / 2, 2: 0.0}
    worst = max(abs(db(float(ref.empirical_sigma0("x", False, 10.0, inc, azimuth[look]))) - value)
                for inc, look, value in figure)
    print(f"self-check: numpy XMOD2 against Li and Lehner Fig. 6.3 (10 m/s): worst {worst:.3f} dB (reading 0.15 dB)")
    amplitude = np.linspace(0.0, 30.0, 300001)
    for nu in (0.3, 1.0, 3.0, 30.0, 300.0):
        density = ref.k_amplitude_pdf(amplitude, nu)
        area = float(np.sum(density) * (amplitude[1] - amplitude[0]))
        power = float(np.sum(density * amplitude**2) * (amplitude[1] - amplitude[0]))
        print(f"self-check: K amplitude density nu {nu:g}: integral {area:.5f}, mean intensity {power:.5f}")
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--case", type=Path, action="append", default=[], metavar="OTHER_RUN/CASE",
                        help="a case directory of another run that replaces the case of its name")
    args = parser.parse_args()
    run = args.run.resolve()
    out = run / "review"
    out.mkdir(exist_ok=True)
    self_check()

    cases = load_cases(run, args.case)
    calibrations = {}
    for name, case in cases.items():
        if case["calibration"]:
            result = calibrate(case)
            if result is not None:
                key = (case["settings"]["band"], round(case["geometry"]["incidence_deg"]))
                calibrations[key] = result
                print(f"{name}: K {result['K']:.4e}, spread {result['spread_db']:.3f} dB, "
                      f"peaks vs radar equation {result['peak_vs_radar_equation_db']}")
    results, record = {}, {}
    for name, case in cases.items():
        if case["calibration"]:
            continue
        key = (case["settings"]["band"], round(case["geometry"]["incidence_deg"]))
        if key not in calibrations:
            print(f"{name}: no calibration for {key}")
            continue
        result = analyze(case, calibrations[key])
        if result is None:
            print(f"{name}: no image (status {case['status']})")
            continue
        results[name] = result
        render(name, case, result, out)
        record[name] = {k: v for k, v in result.items() if isinstance(v, (int, float, str, bool, dict))}
        record[name]["profile"] = result["profile"]
        print(f"{name}: mean {db(result['mean_sigma0']):.2f} dB, empirical {db(result['reference_sigma0']):.2f} dB, "
              f"delta {result['delta_db']:+.2f} dB, nu {result['shape']}, cutoff {result['cutoff_m']:.1f} m "
              f"(expected {result['expected_cutoff_m']:.1f} m), ACF 1/e az {result['correlation_azimuth_m']:.1f} m "
              f"rg {result['correlation_range_m']:.1f} m")
    sections = summarize(cases, results, calibrations)
    (out / "summary.md").write_text(markdown_page(run, cases, sections))
    (out / "summary.json").write_text(json.dumps(
        {"cases": record, "calibrations": {f"{b}-{i}": c for (b, i), c in calibrations.items()}}, indent=2, default=str))
    (out / "index.html").write_text(html_page(run, cases, results, sections))
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    main()
