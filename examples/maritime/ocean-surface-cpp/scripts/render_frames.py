# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render an ocean_dump directory: height, slope and shaded stills, and GIF animations.

Every image is a map view with +x to the right and +y up. Color scales are fixed per case
(from the frame statistics in meta.json), so frames of one case compare directly.

    python render_frames.py DUMP_DIR OUTPUT_DIR [--frame 0] [--no-animation]
"""

import argparse
import math
from pathlib import Path

import gif
import numpy as np
import png
import raster_plot as rp
from dump_reader import Dump

# Reversed ColorBrewer YlGnBu: deep navy troughs to pale crests, perceptually ordered.
_OCEAN_ANCHORS = [
    "081d58",
    "253494",
    "225ea8",
    "1d91c0",
    "41b6c4",
    "7fcdbb",
    "c7e9b4",
    "edf8b1",
    "ffffd9",
]
# Slope magnitude: black (flat) through slate blue to white (steep).
_SLOPE_ANCHORS = ["000000", "1b2a41", "324a6d", "5a7aa6", "93b3d6", "d4e4f4", "ffffff"]


def colormap(anchors: list[str], size: int = 256) -> np.ndarray:
    """A [size, 3] uint8 colormap interpolated linearly between hex anchors."""
    colors = np.array(
        [[int(anchor[i : i + 2], 16) for i in (0, 2, 4)] for anchor in anchors], float
    )
    positions = np.linspace(0.0, 1.0, len(anchors))
    samples = np.linspace(0.0, 1.0, size)
    table = np.stack([np.interp(samples, positions, colors[:, c]) for c in range(3)], axis=1)
    return np.rint(table).astype(np.uint8)


OCEAN = colormap(_OCEAN_ANCHORS)
SLOPE = colormap(_SLOPE_ANCHORS)


def apply_colormap(values: np.ndarray, low: float, high: float, table: np.ndarray) -> np.ndarray:
    """RGB colors of values on [low, high], clipped; NaN maps to low."""
    scaled = (np.asarray(values, float) - low) / (high - low)
    index = np.clip(np.nan_to_num(scaled, nan=0.0) * (len(table) - 1) + 0.5, 0, len(table) - 1)
    return table[index.astype(np.int64)]


def block_mean(values: np.ndarray, factor: int) -> np.ndarray:
    """Mean over factor x factor blocks (edge rows and columns that do not fill one drop)."""
    if factor <= 1:
        return np.asarray(values, np.float32)
    rows = values.shape[0] // factor
    columns = values.shape[1] // factor
    out = np.empty((rows, columns), np.float32)
    chunk = max(1, 4096 // factor)
    for start in range(0, rows, chunk):
        stop = min(rows, start + chunk)
        block = np.asarray(values[start * factor : stop * factor, : columns * factor], np.float32)
        out[start:stop] = block.reshape(stop - start, factor, columns, factor).mean(axis=(1, 3))
    return out


def display_factor(dump: Dump, max_edge: int) -> int:
    """The block-averaging factor that brings the raster within max_edge pixels."""
    return max(1, math.ceil(max(dump.nx, dump.ny) / max_edge))


def center_crop(dump: Dump, edge: int) -> tuple[slice, slice]:
    """Row and column slices of a native-resolution crop at the raster center."""
    rows = min(edge, dump.ny)
    columns = min(edge, dump.nx)
    top = (dump.ny - rows) // 2
    left = (dump.nx - columns) // 2
    return slice(top, top + rows), slice(left, left + columns)


def to_display(raster: np.ndarray) -> np.ndarray:
    """Flip rows so +y is up on screen."""
    return raster[::-1]


# Shading: the sea seen from a camera 20 degrees above the horizon (orthographic map
# projection), lit by a sun 35 degrees high; water color from Lambert sun shading,
# sky reflection weighted by Schlick's Fresnel term for water (F0 = 0.02).
SUN_ELEVATION_DEG = 35.0
VIEW_ELEVATION_DEG = 20.0
_WATER_RGB = np.array([0.004, 0.035, 0.060])
_SKY_HORIZON_RGB = np.array([0.80, 0.86, 0.92])
_SKY_ZENITH_RGB = np.array([0.22, 0.40, 0.72])
_SUN_RGB = np.array([1.0, 0.95, 0.85])


def _unit(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    return np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )


def surface_normals(dump: Dump, frame: int, rows: slice, columns: slice, factor: int):
    """Unit upward normals (nx, ny, nz) on the display grid, from normals or slopes."""
    if all(dump.has(name) for name in ("normal_x", "normal_y", "normal_z")):
        parts = [
            block_mean(dump.read(name, frame, True)[rows, columns], factor)
            for name in ("normal_x", "normal_y", "normal_z")
        ]
    elif dump.has("slope_x") and dump.has("slope_y"):
        slope_x = block_mean(dump.read("slope_x", frame, True)[rows, columns], factor)
        slope_y = block_mean(dump.read("slope_y", frame, True)[rows, columns], factor)
        parts = [-slope_x, -slope_y, np.ones_like(slope_x)]
    else:
        raise KeyError("shading needs normal_x/y/z or slope_x/y in the dump")
    normal = np.stack(parts, axis=-1).astype(np.float64)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.nan_to_num(normal, nan=0.0)


def shade(normal: np.ndarray, sun_azimuth_deg: float, view_azimuth_deg: float) -> np.ndarray:
    """Linear RGB radiance of the sea surface for unit normals [..., 3]."""
    sun = _unit(sun_azimuth_deg, SUN_ELEVATION_DEG)
    view = _unit(view_azimuth_deg, VIEW_ELEVATION_DEG)
    normal_dot_view = np.clip(normal @ view, 0.0, 1.0)
    fresnel = 0.02 + 0.98 * (1.0 - normal_dot_view) ** 5
    reflected = 2.0 * normal_dot_view[..., None] * normal - view
    sky_height = np.sqrt(np.clip(reflected[..., 2], 0.0, 1.0))[..., None]
    sky = _SKY_HORIZON_RGB + (_SKY_ZENITH_RGB - _SKY_HORIZON_RGB) * sky_height
    lambert = np.clip(normal @ sun, 0.0, 1.0)[..., None]
    water = _WATER_RGB * (0.35 + 0.65 * lambert / max(sun[2], 1e-6))
    half_vector = (sun + view) / np.linalg.norm(sun + view)
    glint = np.clip(normal @ half_vector, 0.0, 1.0) ** 600 * 4.0
    return (
        (1.0 - fresnel)[..., None] * water
        + fresnel[..., None] * sky
        + (fresnel * glint)[..., None] * _SUN_RGB
    )


def to_srgb(radiance: np.ndarray, exposure: float) -> np.ndarray:
    """8-bit sRGB (gamma 2.2) of linear radiance after exposure."""
    scaled = np.clip(radiance * exposure, 0.0, 1.0)
    return np.rint(255.0 * scaled ** (1.0 / 2.2)).astype(np.uint8)


def auto_exposure(radiance: np.ndarray) -> float:
    """Exposure that maps the 99.5th percentile luminance to about 0.9."""
    luminance = radiance @ np.array([0.2126, 0.7152, 0.0722])
    return 0.9 / max(float(np.percentile(luminance, 99.5)), 1e-6)


class CaseScales:
    """Fixed color limits for one case, from the frame moments in meta.json."""

    def __init__(self, dump: Dump):
        mean_level = dump.parameters["mean_level_m"]
        sigma = dump.mean_moment("elevation", "std")
        if not math.isfinite(sigma) or sigma <= 0:
            sigma = dump.parameters["hs_m"] / 4.0
        self.height = (mean_level - 3.0 * sigma, mean_level + 3.0 * sigma)
        slope_variance = dump.mean_moment("slope_x", "variance") + dump.mean_moment(
            "slope_y", "variance"
        )
        if not math.isfinite(slope_variance) or slope_variance <= 0:
            slope_variance = dump.plan["captured_slope_variance"]
        self.slope = (0.0, 3.0 * math.sqrt(slope_variance / 2.0))


def scale_bar_length(width_m: float) -> float:
    """A 1-2-5 length near a fifth of the image width."""
    return rp.nice_step(width_m, 5)


def compose(
    image: np.ndarray, title: str, meters_per_pixel: float, colorbar: tuple | None = None
) -> np.ndarray:
    """The image with a title, a scale bar and an optional colorbar (table, low, high, label)."""
    height, width = image.shape[:2]
    right_margin = 150 if colorbar else 16
    canvas = rp.Canvas(width + 16 + right_margin, height + (76 if colorbar else 56))
    canvas.blit(image, 16, 40)
    canvas.text(16, 12, title, rp.BLACK, 2, "lt")

    bar_m = scale_bar_length(width * meters_per_pixel)
    bar_pixels = int(round(bar_m / meters_per_pixel))
    if 4 <= bar_pixels < width - 20:
        x0, y0 = 28, 40 + height - 26
        label = f"{rp.format_number(bar_m)} m"
        label_width = rp.text_size(label, 2)[0]
        canvas.fill_rect(
            x0 - 6, y0 - 22, x0 + max(bar_pixels, label_width) + 6, y0 + 12, (20, 20, 20)
        )
        canvas.fill_rect(x0, y0, x0 + bar_pixels, y0 + 6, rp.WHITE)
        canvas.text(x0, y0 - 18, label, rp.WHITE, 2, "lt")

    if colorbar:
        table, low, high, label = colorbar
        bar_left = 16 + width + 14
        ramp = table[np.linspace(len(table) - 1, 0, height).astype(int)]
        canvas.blit(np.repeat(ramp[:, None, :], 20, axis=1), bar_left, 40)
        canvas.stroke_rect(bar_left - 1, 39, bar_left + 21, 40 + height + 1, rp.BLACK)
        step = rp.nice_step(high - low, 5)
        for index in range(math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9) + 1):
            value = index * step
            row = 40 + (height - 1) * (high - value) / (high - low)
            canvas.fill_rect(bar_left + 21, row, bar_left + 26, row + 1, rp.BLACK)
            canvas.text(bar_left + 30, row, rp.format_number(value, step), rp.TEXT_GRAY, 2, "lm")
        canvas.text(bar_left, 40 + height + 6, label, rp.BLACK, 2, "lt")
    return canvas.pixels


def slope_magnitude(dump: Dump, frame: int, rows: slice, columns: slice, factor: int):
    """|grad z| on the display grid, from the slope fields."""
    slope_x = np.asarray(dump.read("slope_x", frame, True)[rows, columns], np.float32)
    slope_y = np.asarray(dump.read("slope_y", frame, True)[rows, columns], np.float32)
    return block_mean(np.hypot(slope_x, slope_y), factor)


class Renderer:
    """Renders the views of one dump at a fixed display size and color scale."""

    def __init__(self, dump: Dump, max_edge: int, sun_azimuth_deg: float, view_azimuth_deg: float):
        self.dump = dump
        self.scales = CaseScales(dump)
        self.sun_azimuth_deg = sun_azimuth_deg
        self.view_azimuth_deg = view_azimuth_deg
        self.factor = display_factor(dump, max_edge)
        self.full = (slice(0, dump.ny), slice(0, dump.nx))
        self.exposure = None

    def _title(self, view: str, frame: int, crop: bool) -> str:
        suffix = " (native crop)" if crop else ""
        return f"{self.dump.name}: {view}, t = {self.dump.times_s[frame]:.2f} s{suffix}"

    def height(self, frame: int, region=None, factor=None, title=True) -> np.ndarray:
        """The height view of frame with its colorbar."""
        rows, columns = region or self.full
        factor = factor or self.factor
        values = block_mean(self.dump.read("elevation", frame, True)[rows, columns], factor)
        low, high = self.scales.height
        image = apply_colormap(to_display(values), low, high, OCEAN)
        return compose(
            image,
            self._title("height", frame, region is not None) if title else "",
            self.dump.spacing_m[0] * factor,
            (OCEAN, low, high, "z (m)"),
        )

    def slope(self, frame: int, region=None, factor=None) -> np.ndarray:
        """The slope-magnitude view of frame with its colorbar."""
        rows, columns = region or self.full
        factor = factor or self.factor
        values = slope_magnitude(self.dump, frame, rows, columns, factor)
        low, high = self.scales.slope
        image = apply_colormap(to_display(values), low, high, SLOPE)
        return compose(
            image,
            self._title("slope magnitude", frame, region is not None),
            self.dump.spacing_m[0] * factor,
            (SLOPE, low, high, "|grad z|"),
        )

    def shaded(self, frame: int, region=None, factor=None, title=True) -> np.ndarray:
        """The shaded view of frame; the first call fixes the exposure for the case."""
        rows, columns = region or self.full
        factor = factor or self.factor
        normal = surface_normals(self.dump, frame, rows, columns, factor)
        radiance = shade(normal, self.sun_azimuth_deg, self.view_azimuth_deg)
        if self.exposure is None:
            self.exposure = auto_exposure(radiance)
        image = to_srgb(to_display(radiance), self.exposure)
        return compose(
            image,
            self._title("shaded", frame, region is not None) if title else "",
            self.dump.spacing_m[0] * factor,
        )


def _gif_palette_for_height() -> np.ndarray:
    """240 colormap entries plus 16 grays for the text, frame and background."""
    grays = np.repeat(np.linspace(0, 255, 16).round().astype(np.uint8)[:, None], 3, axis=1)
    return np.concatenate([OCEAN[np.linspace(0, 255, 240).astype(int)], grays])


def render_case(
    dump_dir,
    output_dir,
    frame: int = 0,
    animation: bool = True,
    max_edge: int = 1024,
    animation_edge: int = 512,
    crop_edge: int = 768,
    sun_azimuth_deg: float = 210.0,
    view_azimuth_deg: float = 250.0,
    frames_per_second: float = 10.0,
) -> list[Path]:
    """Write the stills (and GIFs when the dump has several frames); returns the paths."""
    dump = Dump(dump_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not 0 <= frame < dump.frame_count:
        raise ValueError(f"frame {frame} outside 0..{dump.frame_count - 1}")
    renderer = Renderer(dump, max_edge, sun_azimuth_deg, view_azimuth_deg)
    crop = center_crop(dump, crop_edge)
    has_slopes = dump.has("slope_x") and dump.has("slope_y")
    written = []

    def save(name: str, image: np.ndarray) -> None:
        path = output / name
        png.write_png(path, image)
        written.append(path)

    # Native-resolution crops only when the full view is downsampled.
    with_crops = renderer.factor > 1
    if dump.has("elevation"):
        save("height.png", renderer.height(frame))
        if with_crops:
            save("height_crop.png", renderer.height(frame, crop, 1))
    if has_slopes:
        save("slope.png", renderer.slope(frame))
        if with_crops:
            save("slope_crop.png", renderer.slope(frame, crop, 1))
    if has_slopes or dump.has("normal_z"):
        save("shaded.png", renderer.shaded(frame))
        if with_crops:
            save("shaded_crop.png", renderer.shaded(frame, crop, 1))

    if animation and dump.frame_count > 1:
        factor = display_factor(dump, animation_edge)
        if dump.has("elevation"):
            frames = [renderer.height(index, None, factor) for index in range(dump.frame_count)]
            path = output / "height.gif"
            gif.write_gif(path, frames, frames_per_second, _gif_palette_for_height())
            written.append(path)
        if has_slopes or dump.has("normal_z"):
            frames = [renderer.shaded(index, None, factor) for index in range(dump.frame_count)]
            path = output / "shaded.gif"
            gif.write_gif(path, frames, frames_per_second)
            written.append(path)
    return written


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dump_dir", help="an ocean_dump output directory")
    parser.add_argument("output_dir", help="where the PNG and GIF files go")
    parser.add_argument("--frame", type=int, default=0, help="frame for the stills")
    parser.add_argument("--no-animation", action="store_true", help="skip the GIFs")
    parser.add_argument("--max-edge", type=int, default=1024, help="still size in pixels")
    parser.add_argument("--animation-edge", type=int, default=512, help="GIF size in pixels")
    parser.add_argument("--crop-edge", type=int, default=768, help="native crop in pixels")
    parser.add_argument("--sun-azimuth-deg", type=float, default=210.0)
    parser.add_argument("--view-azimuth-deg", type=float, default=250.0)
    parser.add_argument("--fps", type=float, default=10.0, help="GIF frame rate")
    arguments = parser.parse_args()
    for path in render_case(
        arguments.dump_dir,
        arguments.output_dir,
        arguments.frame,
        not arguments.no_animation,
        arguments.max_edge,
        arguments.animation_edge,
        arguments.crop_edge,
        arguments.sun_azimuth_deg,
        arguments.view_azimuth_deg,
        arguments.fps,
    ):
        print(path)


if __name__ == "__main__":
    main()
