# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small numpy-only SVG figures for example scripts: line charts and heat maps.

The development container has no plotting library, so the example scripts write
their figures with this helper. A line chart draws up to four series on one
y axis with a legend; a heat map embeds the image as a PNG (zlib, stdlib only)
on a one-hue sequential ramp with a color bar. Optional point markers overlay
a heat map (for example CFAR detections). Colors follow a validated default
categorical order (blue, orange, aqua, violet) and a light-to-dark blue ramp.
"""

import base64
import html
import math
import struct
import zlib
from pathlib import Path

import numpy as np

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#6250d6")
DASHES = ("", "6 3", "2 3", "8 3 2 3")
RAMP = ("#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#104281", "#0a2547")
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
WIDTH, HEIGHT = 720, 440
LEFT, RIGHT, TOP, BOTTOM = 76, 24, 48, 58


def _ticks(low, high, count=6):
    """About `count` round tick values covering [low, high]."""
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return [low]
    raw = (high - low) / count
    step = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        if raw <= factor * step:
            step *= factor
            break
    first = math.ceil(low / step) * step
    return [first + k * step for k in range(int((high - first) / step + 1e-9) + 1)]


def _label(value):
    """Compact tick text."""
    return f"{value:.6g}"


class _Canvas:
    """SVG text of one figure with a plot area and linear axes."""

    def __init__(self, title, xlabel, ylabel, xlim, ylim, right=RIGHT):
        self.xlim, self.ylim = xlim, ylim
        self.x0, self.x1 = LEFT, WIDTH - right
        self.y0, self.y1 = HEIGHT - BOTTOM, TOP
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif" font-size="12">',
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>',
            f'<text x="{LEFT}" y="24" font-size="15" fill="{TEXT}">{html.escape(title)}</text>',
            f'<text x="{(self.x0 + self.x1) / 2}" y="{HEIGHT - 14}" text-anchor="middle" '
            f'fill="{MUTED}">{html.escape(xlabel)}</text>',
            f'<text transform="translate(18 {(self.y0 + self.y1) / 2}) rotate(-90)" '
            f'text-anchor="middle" fill="{MUTED}">{html.escape(ylabel)}</text>',
        ]

    def x(self, value):
        """Screen x of a data value."""
        low, high = self.xlim
        return self.x0 + (value - low) / (high - low) * (self.x1 - self.x0)

    def y(self, value):
        """Screen y of a data value."""
        low, high = self.ylim
        return self.y0 + (value - low) / (high - low) * (self.y1 - self.y0)

    def axes(self, grid=True):
        """Recessive grid, ticks and labels."""
        for tick in _ticks(*self.xlim):
            px = self.x(tick)
            if grid:
                self.parts.append(
                    f'<line x1="{px:.1f}" y1="{self.y0}" x2="{px:.1f}" y2="{self.y1}" '
                    f'stroke="{GRID}"/>'
                )
            self.parts.append(
                f'<text x="{px:.1f}" y="{self.y0 + 16}" text-anchor="middle" '
                f'fill="{MUTED}">{_label(tick)}</text>'
            )
        for tick in _ticks(*self.ylim):
            py = self.y(tick)
            if grid:
                self.parts.append(
                    f'<line x1="{self.x0}" y1="{py:.1f}" x2="{self.x1}" y2="{py:.1f}" '
                    f'stroke="{GRID}"/>'
                )
            self.parts.append(
                f'<text x="{self.x0 - 6}" y="{py + 4:.1f}" text-anchor="end" '
                f'fill="{MUTED}">{_label(tick)}</text>'
            )
        self.parts.append(
            f'<rect x="{self.x0}" y="{self.y1}" width="{self.x1 - self.x0}" '
            f'height="{self.y0 - self.y1}" fill="none" stroke="{MUTED}" stroke-width="0.8"/>'
        )

    def write(self, path):
        """Close the SVG and write it."""
        Path(path).write_text("\n".join([*self.parts, "</svg>\n"]))


def line_chart(path, title, xlabel, ylabel, series, xlim=None, ylim=None, notes=()):
    """Write a line chart of `series`, a list of (label, x, y) with at most four entries.

    Non-finite points break a line. `notes` are short text lines drawn top right.
    """
    if len(series) > len(SERIES):
        raise ValueError("at most four series per chart")
    xs = np.concatenate([np.asarray(x, float) for _, x, _ in series])
    ys = np.concatenate([np.asarray(y, float) for _, _, y in series])
    finite = np.isfinite(xs) & np.isfinite(ys)
    xlim = xlim or (float(xs[finite].min()), float(xs[finite].max()))
    if ylim is None:
        low, high = float(ys[finite].min()), float(ys[finite].max())
        pad = 0.05 * (high - low or 1.0)
        ylim = (low - pad, high + pad)
    canvas = _Canvas(title, xlabel, ylabel, xlim, ylim)
    canvas.axes()
    for index, (label, x, y) in enumerate(series):
        x, y = np.asarray(x, float), np.asarray(y, float)
        # Points outside the axes break the line (no clip path: not every renderer has one).
        ok = np.isfinite(x) & np.isfinite(y)
        ok &= (x >= min(xlim)) & (x <= max(xlim)) & (y >= min(ylim)) & (y <= max(ylim))
        runs, current = [], []
        for keep, px, py in zip(ok, x, y, strict=True):
            if keep:
                current.append(f"{canvas.x(px):.1f},{canvas.y(py):.1f}")
            elif current:
                runs.append(current)
                current = []
        if current:
            runs.append(current)
        dash = f' stroke-dasharray="{DASHES[index]}"' if DASHES[index] else ""
        for run in runs:
            canvas.parts.append(
                f'<polyline fill="none" stroke="{SERIES[index]}" '
                f'stroke-width="2"{dash} points="{" ".join(run)}"/>'
            )
        ly = canvas.y1 + 16 + 18 * index
        canvas.parts.append(
            f'<line x1="{canvas.x0 + 12}" y1="{ly - 4}" x2="{canvas.x0 + 36}" y2="{ly - 4}" '
            f'stroke="{SERIES[index]}" stroke-width="2"{dash}/>'
            f'<text x="{canvas.x0 + 42}" y="{ly}" fill="{TEXT}">{html.escape(label)}</text>'
        )
    for index, note in enumerate(notes):
        canvas.parts.append(
            f'<text x="{canvas.x1 - 8}" y="{canvas.y1 + 16 + 16 * index}" text-anchor="end" '
            f'fill="{MUTED}">{html.escape(note)}</text>'
        )
    canvas.write(path)


def _png(rgb):
    """PNG bytes of an [rows, cols, 3] uint8 image (stdlib zlib only)."""
    rows, cols, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(rows))

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", cols, rows, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _ramp(values):
    """Map values in [0, 1] onto the sequential ramp; returns uint8 RGB."""
    stops = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in RAMP], float)
    position = np.clip(values, 0, 1) * (len(RAMP) - 1)
    low = np.minimum(np.floor(position).astype(int), len(RAMP) - 2)
    weight = (position - low)[..., None]
    return np.round(stops[low] * (1 - weight) + stops[low + 1] * weight).astype(np.uint8)


def heat_map(path, title, xlabel, ylabel, values, extent, vlim, unit, markers=None, lines=()):
    """Write a heat map of `values` [rows (y), cols (x)].

    `extent` is (x_min, x_max, y_min, y_max) of the cell edges; row 0 is drawn at
    y_min. `vlim` (low, high) clips the color scale, labeled `unit` on the color
    bar. `markers` is an optional (x, y) pair of arrays drawn as open circles,
    and `lines` a list of (label, x, y) drawn as dashed overlays.
    """
    values = np.asarray(values, float)
    low, high = vlim
    scaled = (np.where(np.isfinite(values), values, low) - low) / (high - low)
    image = _ramp(scaled[::-1])
    canvas = _Canvas(title, xlabel, ylabel, extent[:2], extent[2:], right=RIGHT + 70)
    data = base64.b64encode(_png(image)).decode()
    canvas.parts.append(
        f'<image x="{canvas.x0}" y="{canvas.y1}" width="{canvas.x1 - canvas.x0}" '
        f'height="{canvas.y0 - canvas.y1}" preserveAspectRatio="none" '
        f'style="image-rendering:pixelated" href="data:image/png;base64,{data}"/>'
    )
    canvas.axes(grid=False)
    for index, (label, x, y) in enumerate(lines):
        points = " ".join(
            f"{canvas.x(px):.1f},{canvas.y(py):.1f}"
            for px, py in zip(x, y, strict=True)
            if np.isfinite(px) and np.isfinite(py)
        )
        color = SERIES[1 + index % 3]
        canvas.parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="6 3" '
            f'points="{points}"/>'
            f'<text x="{canvas.x0 + 8}" y="{canvas.y1 + 16 + 16 * index}" fill="{color}">'
            f"{html.escape(label)}</text>"
        )
    if markers is not None:
        for px, py in zip(*markers, strict=True):
            canvas.parts.append(
                f'<circle cx="{canvas.x(px):.1f}" cy="{canvas.y(py):.1f}" r="5" fill="none" '
                f'stroke="{SERIES[1]}" stroke-width="2"/>'
            )
    bar_x, bar_w = canvas.x1 + 16, 14
    bar = _ramp(np.linspace(1, 0, 128)[:, None].repeat(2, axis=1))
    canvas.parts.append(
        f'<image x="{bar_x}" y="{canvas.y1}" width="{bar_w}" height="{canvas.y0 - canvas.y1}" '
        f'preserveAspectRatio="none" href="data:image/png;base64,'
        f'{base64.b64encode(_png(bar)).decode()}"/>'
    )
    for tick in _ticks(low, high, 5):
        py = canvas.y0 + (tick - low) / (high - low) * (canvas.y1 - canvas.y0)
        canvas.parts.append(
            f'<text x="{bar_x + bar_w + 4}" y="{py + 4:.1f}" fill="{MUTED}">{_label(tick)}</text>'
        )
    canvas.parts.append(
        f'<text x="{bar_x}" y="{canvas.y1 - 8}" fill="{MUTED}">{html.escape(unit)}</text>'
    )
    canvas.write(path)
