# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PNG panels and plots of the terrain review page.

numpy only, with the ocean-surface example's raster layer (png.py, raster_plot.py): the
container has no matplotlib. SAR images are written as grayscale PNGs with their dB bar drawn
in; maps use fixed palettes with a legend or a color bar.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "maritime" / "ocean-surface-cpp" / "scripts"))
import png  # noqa: E402
import raster_plot as rp  # noqa: E402
import references as ref  # noqa: E402

# Land-cover palette after the ESA WorldCover legend: tree cover 10, shrubland 20,
# grassland 30, cropland 40, built-up 50 (roads), bare / sparse 60, permanent water 80.
CLASS_COLORS = np.array([
    [180, 180, 180],  # 0 bare soil      -> WorldCover 60 bare / sparse vegetation
    [255, 255, 76],   # 1 grass          -> 30 grassland
    [240, 150, 255],  # 2 crop           -> 40 cropland
    [255, 187, 34],   # 3 shrub          -> 20 shrubland
    [0, 100, 0],      # 4 broadleaf      -> 10 tree cover
    [0, 160, 90],     # 5 conifer        -> 10 tree cover
    [0, 100, 200],    # 6 water          -> 80 permanent water bodies
    [250, 0, 0],      # 7 road           -> 50 built-up
], np.uint8)
WORLDCOVER = ["60 bare/sparse", "30 grassland", "40 cropland", "20 shrubland", "10 tree cover", "10 tree cover",
              "80 permanent water", "50 built-up"]
TEMPLATE_COLORS = [(0, 70, 0), (0, 120, 160), (200, 120, 0), (140, 60, 140)]
SEQUENTIAL = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)
DIVERGING = np.array([[33, 102, 172], [146, 197, 222], [247, 247, 247], [244, 165, 130], [178, 24, 43]], float)


def colormap(values, low, high, stops=SEQUENTIAL):
    t = np.clip((np.asarray(values, float) - low) / (high - low), 0.0, 1.0)
    t = np.where(np.isfinite(t), t, 0.0)[..., None]
    position = t * (len(stops) - 1)
    index = np.minimum(position.astype(int), len(stops) - 2)
    fraction = position - index
    rgb = stops[index[..., 0]] * (1 - fraction) + stops[index[..., 0] + 1] * fraction
    return rgb.astype(np.uint8)


def gray(values_db, low, high):
    scaled = np.clip((np.asarray(values_db, float) - low) / (high - low), 0.0, 1.0)
    return (np.nan_to_num(scaled) * 255.0 + 0.5).astype(np.uint8)


def downsample_mean(values, factor):
    if factor <= 1:
        return values
    ny, nx = (values.shape[0] // factor) * factor, (values.shape[1] // factor) * factor
    return values[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


def upsample(rgb, factor):
    return np.repeat(np.repeat(rgb, factor, axis=0), factor, axis=1) if factor > 1 else rgb


def panel(path, image, title, lines, bar=None, legend=None, footer=None, flip=True):
    """An image (gray [h, w] or RGB) with far range at the top (flip), a title, notes, and a
    color bar (low, high, unit, stops or None for gray) or a legend [(color, label)]."""
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    height, width = image.shape[:2]
    side = 0
    if bar is not None:
        side = 150
    if legend is not None:
        side = max(side, 40 + max(rp.text_size(label, 2)[0] for _, label in legend))
    top = 32 + 18 * len(lines) + 10
    canvas = rp.Canvas(width + side + 30, top + height + 40)
    canvas.text(10, 10, title, rp.BLACK, 2)
    for index, line in enumerate(lines):
        canvas.text(10, 32 + 18 * index, line, rp.TEXT_GRAY, 2)
    canvas.blit(image[::-1] if flip else image, 10, top)
    canvas.stroke_rect(9, top - 1, 11 + width, top + height + 1, rp.BLACK)
    if footer:
        canvas.text(10, top + height + 10, footer, rp.TEXT_GRAY, 2)
    if bar is not None:
        low, high, unit, stops = bar
        ramp = np.linspace(high, low, height)[:, None] * np.ones((1, 24))
        canvas.blit(colormap(ramp, low, high, stops) if stops is not None else np.repeat(gray(ramp, low, high)[:, :, None], 3, 2),
                    width + 30, top)
        step = rp.nice_step(high - low, 6)
        value = math.ceil(low / step) * step
        while value <= high + 1e-9:
            row = top + int(round((high - value) / (high - low) * (height - 1)))
            canvas.fill_rect(width + 54, row, width + 58, row + 1, rp.BLACK)
            canvas.text(width + 62, row, f"{rp.format_number(value, step)} {unit}", rp.BLACK, 2, "lm")
            value += step
    if legend is not None:
        for index, (color, label) in enumerate(legend):
            row = top + 10 + 22 * index
            canvas.fill_rect(width + 30, row, width + 46, row + 16, tuple(int(c) for c in color))
            canvas.stroke_rect(width + 30, row, width + 46, row + 16, rp.BLACK)
            canvas.text(width + 52, row + 8, label, rp.BLACK, 2, "lm")
    pixels = canvas.pixels
    if bar is not None and bar[3] is None and legend is None:
        pixels = pixels[:, :, 0]  # every element is gray: a one-channel PNG
    png.write_png(path, pixels)


def class_rgb(classes):
    rgb = CLASS_COLORS[np.minimum(classes, 7)]
    return np.where((classes > 7)[..., None], 255, rgb).astype(np.uint8)


def class_legend():
    return [(CLASS_COLORS[k], f"{ref.CLASS_LABELS[k]} (WorldCover {WORLDCOVER[k]})") for k in range(8)]


def outline(mask):
    """The edge pixels of a mask."""
    edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    return edge


def hillshade(elevation, spacing, azimuth_deg=315.0, altitude_deg=45.0):
    gy, gx = np.gradient(elevation.astype(np.float64), spacing)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = math.radians(azimuth_deg), math.radians(altitude_deg)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(shade, 0.0, 1.0)


def rect_outline(rgb, x_range, y_range, extent, color, width=2):
    """Draw a rectangle given in scene meters onto an image covering extent (x0, x1, y0, y1),
    row 0 at y0 (before the far-range flip)."""
    h, w = rgb.shape[:2]
    x0, x1, y0, y1 = extent
    c0 = int((x_range[0] - x0) / (x1 - x0) * w)
    c1 = int((x_range[1] - x0) / (x1 - x0) * w)
    r0 = int((y_range[0] - y0) / (y1 - y0) * h)
    r1 = int((y_range[1] - y0) / (y1 - y0) * h)
    for r in range(max(r0, 0), min(r1, h)):
        rgb[r, max(c0, 0): max(c0, 0) + width] = color
        rgb[r, max(min(c1, w) - width, 0): min(c1, w)] = color
    for c in range(max(c0, 0), min(c1, w)):
        rgb[max(r0, 0): max(r0, 0) + width, c] = color
        rgb[max(min(r1, h) - width, 0): min(r1, h), c] = color


def ellipses(rgb, centers, semi_a, semi_b, rotation, colors, extent, points=36):
    """Crown outlines (ellipses in scene meters) on an image covering extent."""
    h, w = rgb.shape[:2]
    x0, x1, y0, y1 = extent
    phi = np.linspace(0, 2 * np.pi, points, endpoint=False)
    for (cx, cy), a, b, rot, color in zip(centers, semi_a, semi_b, rotation, colors):
        ex = cx + a * np.cos(phi) * math.cos(rot) - b * np.sin(phi) * math.sin(rot)
        ey = cy + a * np.cos(phi) * math.sin(rot) + b * np.sin(phi) * math.cos(rot)
        col = np.clip(((ex - x0) / (x1 - x0) * w).astype(int), 0, w - 1)
        row = np.clip(((ey - y0) / (y1 - y0) * h).astype(int), 0, h - 1)
        rgb[row, col] = color


# --- plots --------------------------------------------------------------------------------------


def incidence_plot(path, entries, band, pol, wind):
    """sigma0 against local incidence per class: 2 deg bins of the masks, the model m_k(theta) curve
    and the R1 points."""
    canvas = rp.Canvas(900, 560)
    values = [v for e in entries for v in e["measured_db"]]
    low = min(values + [-30.0]) - 2 if values else -30.0
    high = max(values + [-5.0]) + 2 if values else 0.0
    axes = rp.Axes(canvas, 110, 50, 620, 400, (15, 65), (max(low, -45.0), min(high, 10.0)),
                   title=f"sigma0 against local incidence ({band.upper()} {pol.upper()})", x_label="local incidence (deg)",
                   y_label="sigma0 (dB)")
    theta = np.linspace(15, 65, 101)
    for e in entries:
        k = e["class"]
        color = tuple(int(c) for c in CLASS_COLORS[k]) if k not in (1, 7) else ((150, 150, 0) if k == 1 else (200, 0, 0))
        if e["centers"]:
            axes.markers(e["centers"], e["measured_db"], color, 7, ref.CLASS_LABELS[k])
        model = ref.class_mean_db(k, band, pol, np.radians(theta), wind)
        axes.plot(theta, model, color, 2)
        if band == "x" and k in ref.HANDBOOK:
            table = ref.r1().get((ref.HANDBOOK[k], pol.upper()))
            if table is not None:
                axes.markers(table["theta"], table["sigma0_db"], rp.BLACK, 4)
    axes.legend("rt")
    canvas.text(110, 520, "markers: image (2 deg bins); lines: model m_k(theta); black: R1 (handbook, X)", rp.TEXT_GRAY, 2)
    png.write_png(path, canvas.pixels)


def statistics_plots(path_x, path_amplitude, samples):
    """Histograms of X = sigma0_img / mu (log density) against Exp(1), and amplitude against Rayleigh."""
    canvas = rp.Canvas(760, 470)
    axes = rp.Axes(canvas, 110, 50, 620, 320, (0, 10), (1e-5, 2.0), y_log=True, title="X = sigma0_img / mu",
                   x_label="X", y_label="density")
    edges = np.linspace(0, 10, 81)
    centers = 0.5 * (edges[1:] + edges[:-1])
    for index, (k, x) in enumerate(samples):
        hist, _ = np.histogram(x, edges, density=True)
        good = hist > 0
        axes.markers(centers[good], hist[good], rp.SERIES_COLORS[index % 8], 5, ref.CLASS_LABELS[k])
    axes.plot(centers, np.exp(-centers), rp.BLACK, 2, "Exp(1)")
    axes.legend("rt")
    png.write_png(path_x, canvas.pixels)
    canvas = rp.Canvas(760, 470)
    axes = rp.Axes(canvas, 110, 50, 620, 320, (0, 4), (1e-5, 2.0), y_log=True, title="amplitude sqrt(X)",
                   x_label="amplitude", y_label="density")
    edges = np.linspace(0, 4, 81)
    centers = 0.5 * (edges[1:] + edges[:-1])
    for index, (k, x) in enumerate(samples):
        hist, _ = np.histogram(np.sqrt(x), edges, density=True)
        good = hist > 0
        axes.markers(centers[good], hist[good], rp.SERIES_COLORS[index % 8], 5, ref.CLASS_LABELS[k])
    axes.plot(centers, 2 * centers * np.exp(-centers**2), rp.BLACK, 2, "Rayleigh")
    axes.legend("rt")
    png.write_png(path_amplitude, canvas.pixels)


def profile_plot(path, title, x, series, x_label, y_label, lines=()):
    """series: [(values, label)]; lines: [(x, label)]."""
    canvas = rp.Canvas(760, 470)
    finite = np.concatenate([np.asarray(v, float)[np.isfinite(v)] for v, _ in series] + [np.zeros(1)])
    axes = rp.Axes(canvas, 110, 50, 620, 320, (float(np.min(x)), float(np.max(x))),
                   rp.padded_range(finite), title=title, x_label=x_label, y_label=y_label)
    for index, (values, label) in enumerate(series):
        axes.plot(x, values, rp.SERIES_COLORS[index % 8], 2, label)
    for index, (position, label) in enumerate(lines):
        if math.isfinite(position):
            axes.labeled_line(position, label, rp.SERIES_COLORS[(index + 3) % 8])
    axes.legend("rb")
    png.write_png(path, canvas.pixels)
