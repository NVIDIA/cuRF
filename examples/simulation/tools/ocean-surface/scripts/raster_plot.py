# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tiny plotting layer that draws into numpy RGB arrays.

Canvas holds the pixels and draws text (a built-in 5x7 bitmap font), lines and boxes.
Axes maps data to pixels on linear or log scales and draws ticks, labels, polylines,
markers, steps and legends. Everything is numpy; the result goes to png.write_png.
"""

import math

import numpy as np

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRID_GRAY = (226, 226, 226)
TEXT_GRAY = (60, 60, 60)
# A colorblind-safe categorical set (Okabe-Ito).
SERIES_COLORS = [
    (0, 114, 178),
    (213, 94, 0),
    (0, 158, 115),
    (204, 121, 167),
    (230, 159, 0),
    (86, 180, 233),
    (0, 0, 0),
    (240, 228, 66),
]

# Classic 5x7 font, ASCII 32..126: five column bytes per glyph, bit 0 is the top row.
_FONT_COLUMNS = bytes.fromhex(
    "0000000000"
    "00005f0000"
    "0007000700"
    "147f147f14"
    "242a7f2a12"
    "2313086462"
    "3649552250"
    "0005030000"
    "001c224100"
    "0041221c00"
    "2a1c7f1c2a"
    "08083e0808"
    "0050300000"
    "0808080808"
    "0060600000"
    "2010080402"
    "3e5149453e"
    "00427f4000"
    "4261514946"
    "2141454b31"
    "1814127f10"
    "2745454539"
    "3c4a494930"
    "0171090503"
    "3649494936"
    "064949291e"
    "0036360000"
    "0056360000"
    "0814224100"
    "1414141414"
    "0041221408"
    "0201510906"
    "324979413e"
    "7e1111117e"
    "7f49494936"
    "3e41414122"
    "7f4141221c"
    "7f49494941"
    "7f09090901"
    "3e4149497a"
    "7f0808087f"
    "00417f4100"
    "2040413f01"
    "7f08142241"
    "7f40404040"
    "7f020c027f"
    "7f0408107f"
    "3e4141413e"
    "7f09090906"
    "3e4151215e"
    "7f09192946"
    "4649494931"
    "01017f0101"
    "3f4040403f"
    "1f2040201f"
    "3f4038403f"
    "6314081463"
    "0708700807"
    "6151494543"
    "007f414100"
    "0204081020"
    "0041417f00"
    "0402010204"
    "4040404040"
    "0001020400"
    "2054545478"
    "7f48444438"
    "3844444420"
    "384444487f"
    "3854545418"
    "087e090102"
    "0c5252523e"
    "7f08040478"
    "00447d4000"
    "2040443d00"
    "7f10284400"
    "00417f4000"
    "7c04180478"
    "7c08040478"
    "3844444438"
    "7c14141408"
    "081414187c"
    "7c08040408"
    "4854545420"
    "043f444020"
    "3c4040207c"
    "1c2040201c"
    "3c4030403c"
    "4428102844"
    "0c5050503c"
    "4464544c44"
    "0008364100"
    "00007f0000"
    "0041360800"
    "0201020402"
)
GLYPH_WIDTH = 5
GLYPH_HEIGHT = 7


def _build_glyphs() -> dict[str, np.ndarray]:
    glyphs = {}
    for offset in range(95):
        columns = _FONT_COLUMNS[offset * 5 : offset * 5 + 5]
        bitmap = np.array([[(column >> row) & 1 for column in columns] for row in range(7)])
        glyphs[chr(32 + offset)] = bitmap.astype(bool)
    return glyphs


_GLYPHS = _build_glyphs()


def text_size(text: str, scale: int = 1) -> tuple[int, int]:
    """Width and height in pixels of one line of text."""
    return (max(len(text) * (GLYPH_WIDTH + 1) - 1, 0) * scale, GLYPH_HEIGHT * scale)


def text_mask(text: str, scale: int = 1) -> np.ndarray:
    """Boolean pixel mask [h, w] of one line of text."""
    width, height = text_size(text, scale)
    mask = np.zeros((GLYPH_HEIGHT, max(width // scale, 1)), bool)
    for position, character in enumerate(text):
        glyph = _GLYPHS.get(character, _GLYPHS["?"])
        left = position * (GLYPH_WIDTH + 1)
        mask[:, left : left + GLYPH_WIDTH] |= glyph
    return np.kron(mask, np.ones((scale, scale), bool)) if scale > 1 else mask


def nice_step(span: float, target_count: int) -> float:
    """A 1-2-5 step that splits span into about target_count intervals."""
    raw = span / max(target_count, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    for factor in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= factor * magnitude:
            return factor * magnitude
    return 10.0 * magnitude


def format_number(value: float, step: float | None = None) -> str:
    """Compact label: fixed decimals from the step, or scientific for extreme values."""
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e5 or magnitude < 1e-3:
        mantissa, exponent = f"{value:.0e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    if step is not None and step > 0:
        decimals = max(0, -int(math.floor(math.log10(step) + 1e-9)))
        if abs(step * 10**decimals - round(step * 10**decimals)) > 1e-6:
            decimals += 1
        return f"{value:.{decimals}f}"
    return f"{value:.4g}"


class Canvas:
    """An RGB image with drawing primitives; (x, y) is (column, row), row 0 on top."""

    def __init__(self, width: int, height: int, background=WHITE):
        self.pixels = np.empty((height, width, 3), np.uint8)
        self.pixels[:] = background

    @property
    def width(self) -> int:
        """Width in pixels."""
        return self.pixels.shape[1]

    @property
    def height(self) -> int:
        """Height in pixels."""
        return self.pixels.shape[0]

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color) -> None:
        """Fill columns x0..x1-1 and rows y0..y1-1, clipped."""
        x0, x1 = max(int(x0), 0), min(int(x1), self.width)
        y0, y1 = max(int(y0), 0), min(int(y1), self.height)
        if x0 < x1 and y0 < y1:
            self.pixels[y0:y1, x0:x1] = color

    def stroke_rect(self, x0: int, y0: int, x1: int, y1: int, color, width: int = 1) -> None:
        """Outline a rectangle with a border of width pixels."""
        self.fill_rect(x0, y0, x1, y0 + width, color)
        self.fill_rect(x0, y1 - width, x1, y1, color)
        self.fill_rect(x0, y0, x0 + width, y1, color)
        self.fill_rect(x1 - width, y0, x1, y1, color)

    def blit(self, image: np.ndarray, x0: int, y0: int) -> None:
        """Copy an RGB image with its top-left corner at (x0, y0), clipped."""
        height, width = image.shape[:2]
        left, top = max(x0, 0), max(y0, 0)
        right, bottom = min(x0 + width, self.width), min(y0 + height, self.height)
        if left < right and top < bottom:
            self.pixels[top:bottom, left:right] = image[
                top - y0 : bottom - y0, left - x0 : right - x0
            ]

    def plot_points(self, xs: np.ndarray, ys: np.ndarray, color, width: int = 1, clip=None):
        """Set width x width squares at rounded (x, y); every pixel stays inside clip."""
        x0, y0, x1, y1 = clip if clip is not None else (0, 0, self.width - 1, self.height - 1)
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), self.width - 1), min(int(y1), self.height - 1)
        xs = np.rint(np.asarray(xs, float)).astype(np.int64)
        ys = np.rint(np.asarray(ys, float)).astype(np.int64)
        for dy in range(-(width // 2), width - width // 2):
            for dx in range(-(width // 2), width - width // 2):
                column, row = xs + dx, ys + dy
                inside = (column >= x0) & (column <= x1) & (row >= y0) & (row <= y1)
                self.pixels[row[inside], column[inside]] = color

    def polyline(self, xs, ys, color, width: int = 1, clip=None) -> None:
        """Connect consecutive finite points; clip is (x0, y0, x1, y1) in pixels."""
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        finite = np.isfinite(xs) & np.isfinite(ys)
        segment_ok = finite[:-1] & finite[1:]
        if not segment_ok.any():
            if finite.any():
                self._clipped_points(xs[finite], ys[finite], color, width, clip)
            return
        x0, x1 = xs[:-1][segment_ok], xs[1:][segment_ok]
        y0, y1 = ys[:-1][segment_ok], ys[1:][segment_ok]
        steps = np.ceil(np.maximum(np.abs(x1 - x0), np.abs(y1 - y0))).astype(np.int64) + 1
        steps = np.minimum(steps, 4 * (self.width + self.height))
        segment = np.repeat(np.arange(len(steps)), steps)
        start = np.repeat(np.cumsum(steps) - steps, steps)
        fraction = (np.arange(steps.sum()) - start) / np.maximum(steps[segment] - 1, 1)
        px = x0[segment] + (x1[segment] - x0[segment]) * fraction
        py = y0[segment] + (y1[segment] - y0[segment]) * fraction
        self._clipped_points(px, py, color, width, clip)

    def _clipped_points(self, xs, ys, color, width, clip) -> None:
        if clip is not None:
            inside = (xs >= clip[0]) & (xs <= clip[2]) & (ys >= clip[1]) & (ys <= clip[3])
            xs, ys = xs[inside], ys[inside]
        self.plot_points(xs, ys, color, width, clip)

    def text(
        self,
        x: float,
        y: float,
        text: str,
        color=BLACK,
        scale: int = 2,
        anchor="lt",
        vertical: bool = False,
    ) -> None:
        """Draw text; anchor is horizontal (l, c, r) then vertical (t, m, b)."""
        mask = text_mask(text, scale)
        if vertical:
            mask = np.rot90(mask)
        height, width = mask.shape
        left = x - {"l": 0, "c": width / 2, "r": width}[anchor[0]]
        top = y - {"t": 0, "m": height / 2, "b": height}[anchor[1]]
        left, top = int(round(left)), int(round(top))
        rows, columns = np.nonzero(mask)
        rows, columns = rows + top, columns + left
        inside = (columns >= 0) & (columns < self.width) & (rows >= 0) & (rows < self.height)
        self.pixels[rows[inside], columns[inside]] = color


class Axes:
    """A plot area inside a canvas with linear or log axes, ticks, labels and a legend."""

    def __init__(
        self,
        canvas: Canvas,
        left: int,
        top: int,
        width: int,
        height: int,
        x_range,
        y_range,
        x_log=False,
        y_log=False,
        title="",
        x_label="",
        y_label="",
    ):
        self.canvas = canvas
        self.left, self.top, self.width, self.height = left, top, width, height
        self.x_log, self.y_log = x_log, y_log
        self.x_range = self._checked_range(x_range, x_log)
        self.y_range = self._checked_range(y_range, y_log)
        self.title, self.x_label, self.y_label = title, x_label, y_label
        self.legend_entries: list[tuple[str, tuple, str]] = []
        self._draw_frame()

    @staticmethod
    def _checked_range(value_range, log: bool) -> tuple[float, float]:
        low, high = float(value_range[0]), float(value_range[1])
        if log:
            if not (low > 0 and high > 0):
                raise ValueError(f"log axis range must be positive, got {value_range}")
            low, high = math.log10(low), math.log10(high)
        if not high > low:
            high = low + (abs(low) * 0.1 or 1.0)
        return low, high

    def _scaled(self, values, log: bool) -> np.ndarray:
        values = np.asarray(values, float)
        if not log:
            return values
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(values > 0, np.log10(np.where(values > 0, values, 1.0)), np.nan)

    def to_pixels(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        """Pixel positions of data points (NaN where a log axis gets a nonpositive value)."""
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        px = self.left + (self._scaled(xs, self.x_log) - x0) / (x1 - x0) * (self.width - 1)
        py = self.top + (y1 - self._scaled(ys, self.y_log)) / (y1 - y0) * (self.height - 1)
        return px, py

    @property
    def clip(self) -> tuple[int, int, int, int]:
        """The plot area as (x0, y0, x1, y1) pixels."""
        return (self.left, self.top, self.left + self.width - 1, self.top + self.height - 1)

    def _ticks(self, scaled_range, log: bool) -> list[tuple[float, str]]:
        low, high = scaled_range
        if log:
            first, last = math.ceil(low - 1e-9), math.floor(high + 1e-9)
            if last - first >= 2:
                stride = max(1, math.ceil((last - first + 1) / 8))
                return [
                    (10.0**p, f"1e{p}" if p not in (0, 1, 2) else str(10**p))
                    for p in range(first, last + 1, stride)
                ]
            # Less than three decades: label 1-2-5 (or every integer) multiples.
            for multipliers in ((1, 2, 5), tuple(range(1, 10))):
                values = [
                    m * 10.0**p
                    for p in range(math.floor(low), math.ceil(high) + 1)
                    for m in multipliers
                    if low - 1e-9 <= math.log10(m * 10.0**p) <= high + 1e-9
                ]
                if len(values) >= 3:
                    break
            return [(value, format_number(value)) for value in values]
        step = nice_step(high - low, 6)
        first = math.ceil(low / step - 1e-9)
        last = math.floor(high / step + 1e-9)
        return [(i * step, format_number(i * step, step)) for i in range(first, last + 1)]

    def _draw_frame(self) -> None:
        canvas = self.canvas
        right, bottom = self.left + self.width, self.top + self.height
        for value, label in self._ticks(self.x_range, self.x_log):
            px, _ = self.to_pixels([value], [1.0 if self.y_log else 0.0])
            column = int(round(px[0]))
            canvas.fill_rect(column, self.top, column + 1, bottom, GRID_GRAY)
            canvas.fill_rect(column, bottom, column + 1, bottom + 5, BLACK)
            canvas.text(column, bottom + 8, label, TEXT_GRAY, 2, "ct")
        for value, label in self._ticks(self.y_range, self.y_log):
            _, py = self.to_pixels([1.0 if self.x_log else 0.0], [value])
            row = int(round(py[0]))
            canvas.fill_rect(self.left, row, right, row + 1, GRID_GRAY)
            canvas.fill_rect(self.left - 5, row, self.left, row + 1, BLACK)
            canvas.text(self.left - 8, row, label, TEXT_GRAY, 2, "rm")
        canvas.stroke_rect(self.left - 1, self.top - 1, right + 1, bottom + 1, BLACK)
        if self.title:
            canvas.text(self.left + self.width / 2, self.top - 10, self.title, BLACK, 2, "cb")
        if self.x_label:
            canvas.text(self.left + self.width / 2, bottom + 32, self.x_label, BLACK, 2, "ct")
        if self.y_label:
            canvas.text(
                self.left - 78,
                self.top + self.height / 2,
                self.y_label,
                BLACK,
                2,
                "cm",
                vertical=True,
            )

    def plot(self, xs, ys, color, width: int = 2, label: str | None = None) -> None:
        """A polyline through the data points."""
        px, py = self.to_pixels(xs, ys)
        self.canvas.polyline(px, py, color, width, self.clip)
        if label:
            self.legend_entries.append((label, color, "line"))

    def markers(self, xs, ys, color, size: int = 7, label: str | None = None) -> None:
        """Square markers at the data points."""
        px, py = self.to_pixels(xs, ys)
        finite = np.isfinite(px) & np.isfinite(py)
        self.canvas._clipped_points(px[finite], py[finite], color, size, self.clip)
        if label:
            self.legend_entries.append((label, color, "marker"))

    def step(self, edges, values, color, width: int = 2, label: str | None = None) -> None:
        """A histogram outline: values[i] over [edges[i], edges[i + 1])."""
        edges = np.asarray(edges, float)
        values = np.asarray(values, float)
        xs = np.repeat(edges, 2)[1:-1]
        ys = np.repeat(values, 2)
        self.plot(xs, ys, color, width, label)

    def vertical_line(self, x: float, color, width: int = 1, label: str | None = None) -> None:
        """A vertical line across the plot area."""
        low, high = self.y_range
        ys = [10**low, 10**high] if self.y_log else [low, high]
        self.plot([x, x], ys, color, width, label)

    def horizontal_line(self, y: float, color, width: int = 1, label: str | None = None) -> None:
        """A horizontal line across the plot area."""
        low, high = self.x_range
        xs = [10**low, 10**high] if self.x_log else [low, high]
        self.plot(xs, [y, y], color, width, label)

    def labeled_line(self, x: float, text: str, color, width: int = 1) -> None:
        """A vertical line with its label written upward at its lower left, inside the axes."""
        self.vertical_line(x, color, width)
        px, _ = self.to_pixels([x], [10 ** self.y_range[1] if self.y_log else self.y_range[1]])
        if np.isfinite(px[0]) and self.left + 20 <= px[0] < self.left + self.width:
            bottom = self.top + self.height - 8
            self.canvas.text(px[0] - 4, bottom, text, color, 2, "rb", vertical=True)

    def error_bars(self, xs, lows, highs, color, width: int = 2) -> None:
        """Vertical bars from lows to highs at xs (NaN entries are skipped)."""
        for x, low, high in zip(xs, lows, highs, strict=True):
            if np.isfinite(low) and np.isfinite(high):
                self.plot([x, x], [low, high], color, width)

    def _box_origin(self, corner: str, width: int, height: int) -> tuple[int, int]:
        """Top-left of a box in a corner of the plot area (lt, rt, lb, rb) or below it."""
        if corner == "below":
            return self.left, self.top + self.height + 58
        x0 = self.left + 8 if corner[0] == "l" else self.left + self.width - 8 - width
        y0 = self.top + 8 if corner[1] == "t" else self.top + self.height - 8 - height
        return x0, y0

    def note(self, lines: list[str], corner: str = "lt", color=BLACK) -> None:
        """Text lines in a corner of the plot area, or below it (corner "below")."""
        line_height = GLYPH_HEIGHT * 2 + 6
        width = max(text_size(line, 2)[0] for line in lines) + 12
        height = line_height * len(lines) + 6
        x0, y0 = self._box_origin(corner, width, height)
        self.canvas.fill_rect(x0, y0, x0 + width, y0 + height, WHITE)
        self.canvas.stroke_rect(x0, y0, x0 + width, y0 + height, GRID_GRAY)
        for index, line in enumerate(lines):
            self.canvas.text(x0 + 6, y0 + 6 + index * line_height, line, color, 2, "lt")

    def legend(self, corner: str = "rt") -> None:
        """A box of the labeled series in a corner of the plot area, or below it."""
        if not self.legend_entries:
            return
        line_height = GLYPH_HEIGHT * 2 + 8
        width = max(text_size(label, 2)[0] for label, _, _ in self.legend_entries) + 50
        height = line_height * len(self.legend_entries) + 8
        x0, y0 = self._box_origin(corner, width, height)
        canvas = self.canvas
        canvas.fill_rect(x0, y0, x0 + width, y0 + height, WHITE)
        canvas.stroke_rect(x0, y0, x0 + width, y0 + height, GRID_GRAY)
        for index, (label, color, kind) in enumerate(self.legend_entries):
            row = y0 + 4 + index * line_height + line_height // 2
            if kind == "line":
                canvas.fill_rect(x0 + 8, row - 1, x0 + 36, row + 2, color)
            else:
                canvas.fill_rect(x0 + 18, row - 3, x0 + 25, row + 4, color)
            canvas.text(x0 + 44, row, label, BLACK, 2, "lm")


def padded_range(values, log: bool = False, margin: float = 0.05) -> tuple[float, float]:
    """The finite range of values with a margin (multiplicative on log axes)."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values) & ((values > 0) if log else True)]
    if values.size == 0:
        return (1.0, 10.0) if log else (0.0, 1.0)
    low, high = float(values.min()), float(values.max())
    if log:
        span = math.log10(high) - math.log10(low) if high > low else 1.0
        factor = 10 ** (margin * span)
        return low / factor, high * factor
    span = high - low if high > low else (abs(high) or 1.0)
    return low - margin * span, high + margin * span
