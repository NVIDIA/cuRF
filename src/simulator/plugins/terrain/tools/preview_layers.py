# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preview images of an exported terrain layer directory.

Reads a directory in the curf.terrain.layers format (layers.json, one raw
little-endian file per layer, instances.bin) and writes four PNG images, north up:

- class_map.png: the land-cover classes with a legend of colors and area shares;
- hillshade.png: the elevation lit from the northwest, with its range;
- canopy_height.png: canopy_top in m above the ground, with a color bar;
- instances.png: the crown outline of every vegetation instance over the class map.

Large grids are subsampled to at most --max-size pixels per side (every k-th cell).
Only numpy and the Python standard library are used; the PNG writer is zlib based.

Usage: preview_layers.py --layers DIR --out DIR [--max-size N] [--exaggeration X]
"""

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

FORMAT = "curf.terrain.layers"
DTYPES = {"u8": "u1", "f32": "<f4", "f64": "<f8", "u64": "<u8"}

# Land-cover classes in id order and their preview colors.
CLASSES = [
    ("bare_soil", (178, 140, 98)),
    ("grass", (152, 201, 92)),
    ("crop", (226, 206, 84)),
    ("shrub", (128, 150, 72)),
    ("forest_broadleaf", (42, 122, 44)),
    ("forest_conifer", (22, 82, 62)),
    ("water", (62, 112, 202)),
    ("road", (92, 92, 92)),
]
UNKNOWN_CLASS = (255, 0, 255)

# Vegetation templates in id order and their outline colors.
TEMPLATES = [
    ("broadleaf", (255, 255, 64)),
    ("conifer", (255, 140, 0)),
    ("shrub", (255, 255, 255)),
    ("hedgerow", (220, 30, 30)),
]
HEDGEROW = 3
NO_TEMPLATE = 255

BACKGROUND = (255, 255, 255)
TEXT = (0, 0, 0)

# 5 x 7 bitmap glyphs, one row per entry, bit 4 the leftmost pixel.
GLYPHS = {
    "a": (0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F),
    "b": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E),
    "c": (0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E),
    "d": (0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F),
    "e": (0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E),
    "f": (0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08),
    "g": (0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "h": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11),
    "i": (0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E),
    "j": (0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C),
    "k": (0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12),
    "l": (0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "m": (0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11),
    "n": (0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11),
    "o": (0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E),
    "p": (0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10),
    "q": (0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01),
    "r": (0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10),
    "s": (0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E),
    "t": (0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06),
    "u": (0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D),
    "v": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "w": (0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A),
    "x": (0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11),
    "y": (0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "z": (0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    "%": (0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    " ": (0x00,) * 7,
}
GLYPH_WIDTH = 5
GLYPH_HEIGHT = 7


def fail(message):
    """Exit with the message, prefixed by the tool name."""
    raise SystemExit(f"preview_layers: {message}")


# ---- Reading the layer directory ----


def read_manifest(directory):
    """The parsed layers.json of directory, checked for format and version."""
    path = directory / "layers.json"
    if not path.is_file():
        fail(f"{path} does not exist")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("version") != 1:
        fail(f"{path} is not a version 1 {FORMAT} manifest")
    return manifest


def read_layers(directory, manifest):
    """The listed layers as [ny, nx] arrays, row j = 0 at the southern edge."""
    nx, ny = int(manifest["nx"]), int(manifest["ny"])
    layers = {}
    for entry in manifest.get("layers", []):
        dtype = np.dtype(DTYPES[entry["dtype"]])
        path = directory / entry["file"]
        values = np.fromfile(path, dtype=dtype)
        if values.size != nx * ny:
            fail(f"{path} holds {values.size} values, not nx * ny = {nx * ny}")
        layers[entry["name"]] = values.reshape(ny, nx)
    return layers


def read_instances(directory, manifest):
    """The instance table as a numpy structured array (packed rows, manifest column order)."""
    table = manifest.get("instances")
    if not table or int(table.get("count", 0)) == 0:
        return None
    row = np.dtype([(column["name"], DTYPES[column["dtype"]]) for column in table["columns"]])
    count = int(table["count"])
    path = directory / table["file"]
    rows = np.fromfile(path, dtype=row)
    if rows.size != count:
        fail(f"{path} holds {rows.size} rows, not the manifest's {count}")
    return rows


# ---- Images ----


def write_png(path, rgb):
    """An 8-bit RGB PNG of rgb [height, width, 3], uint8, row 0 at the top."""
    height, width, _ = rgb.shape
    scanlines = np.zeros((height, 1 + 3 * width), dtype=np.uint8)  # filter byte 0 per row
    scanlines[:, 1:] = rgb.reshape(height, 3 * width)

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as png:
        png.write(b"\x89PNG\r\n\x1a\n")
        png.write(chunk(b"IHDR", header))
        png.write(chunk(b"IDAT", zlib.compress(scanlines.tobytes(), 6)))
        png.write(chunk(b"IEND", b""))


def north_up(array):
    """Image rows top to bottom are the grid rows north to south."""
    return array[::-1]


def text_width(text, scale):
    """Width in pixels of text drawn at scale."""
    return len(text) * (GLYPH_WIDTH + 1) * scale


def draw_text(image, text, left, top, scale, color=TEXT):
    """Draw text in place with its top left corner at (left, top), lowercase glyphs."""
    for index, character in enumerate(text.lower()):
        glyph = GLYPHS.get(character, GLYPHS[" "])
        x0 = left + index * (GLYPH_WIDTH + 1) * scale
        for row, bits in enumerate(glyph):
            for column in range(GLYPH_WIDTH):
                if bits & (1 << (GLYPH_WIDTH - 1 - column)):
                    y = top + row * scale
                    x = x0 + column * scale
                    image[y : y + scale, x : x + scale] = color


def with_legend(picture, entries, scale, title):
    """picture with a legend panel on its right: a title, then one (color, text) row each."""
    line = (GLYPH_HEIGHT + 3) * scale
    swatch = GLYPH_HEIGHT * scale
    margin = 4 * scale
    width = margin + max(
        [text_width(title, scale)]
        + [swatch + margin + text_width(text, scale) for _, text in entries]
    )
    width += margin
    height = max(picture.shape[0], margin + line * (len(entries) + 1) + margin)
    canvas = np.empty((height, picture.shape[1] + width, 3), dtype=np.uint8)
    canvas[:] = BACKGROUND
    canvas[: picture.shape[0], : picture.shape[1]] = picture
    left = picture.shape[1] + margin
    draw_text(canvas, title, left, margin, scale)
    for row, (color, text) in enumerate(entries):
        top = margin + line * (row + 1)
        if color is not None:
            canvas[top : top + swatch, left : left + swatch] = (0, 0, 0)
            canvas[top + scale : top + swatch - scale, left + scale : left + swatch - scale] = color
        draw_text(canvas, text, left + swatch + margin, top, scale)
    return canvas


def class_colors(land_cover):
    """RGB colors of the land-cover classes; unlisted class codes get the unknown color."""
    palette = np.array([UNKNOWN_CLASS] * 256, dtype=np.uint8)
    for index, (_, color) in enumerate(CLASSES):
        palette[index] = color
    return palette[land_cover]


def class_entries(land_cover):
    """Legend rows (color, text) with each class's share of the grid in percent."""
    counts = np.bincount(land_cover.ravel(), minlength=256)
    total = land_cover.size
    entries = []
    for index, (name, color) in enumerate(CLASSES):
        entries.append((color, f"{name} {100.0 * counts[index] / total:.1f}%"))
    unknown = total - counts[: len(CLASSES)].sum()
    if unknown:
        entries.append((UNKNOWN_CLASS, f"other {100.0 * unknown / total:.1f}%"))
    return entries


def hillshade(elevation, spacing_m, exaggeration, azimuth_deg=315.0, altitude_deg=45.0):
    """Lambertian shading, the light from azimuth_deg (clockwise from north) and altitude_deg."""
    height = np.nan_to_num(elevation.astype(np.float64)) * exaggeration
    slope_y, slope_x = np.gradient(height, spacing_m)  # rows are y (north), columns x (east)
    azimuth = math.radians(azimuth_deg)
    altitude = math.radians(altitude_deg)
    light = (
        math.cos(altitude) * math.sin(azimuth),
        math.cos(altitude) * math.cos(azimuth),
        math.sin(altitude),
    )
    shade = (-slope_x * light[0] - slope_y * light[1] + light[2]) / np.sqrt(
        1.0 + slope_x * slope_x + slope_y * slope_y
    )
    gray = np.clip(shade, 0.0, 1.0) * 255.0
    return np.repeat(gray.astype(np.uint8)[..., None], 3, axis=2)


def height_ramp(fraction):
    """Light to dark green over [0, 1]."""
    low = np.array((214, 236, 170), dtype=np.float64)
    high = np.array((8, 64, 24), dtype=np.float64)
    return (low + (high - low) * fraction[..., None]).astype(np.uint8)


def canopy_image(canopy_top, templates):
    """Canopy-top image on a green ramp up to the highest covered cell, and that height."""
    covered = canopy_top > 0.0
    if templates is not None:
        covered &= templates != NO_TEMPLATE
    top_m = float(canopy_top[covered].max()) if covered.any() else 0.0
    image = np.empty(canopy_top.shape + (3,), dtype=np.uint8)
    image[:] = (238, 238, 232)
    if top_m > 0.0:
        image[covered] = height_ramp(np.clip(canopy_top[covered] / top_m, 0.0, 1.0))
    return image, top_m


def with_color_bar(picture, top_m, scale):
    """picture with a vertical color bar from 0 m (bottom) to top_m (top) on its right."""
    margin = 4 * scale
    bar_width = 6 * scale
    labels = [f"{top_m:.1f} m", "0 m"]
    width = margin + bar_width + margin + max(text_width(text, scale) for text in labels) + margin
    title = "canopy top above ground"
    width = max(width, margin + text_width(title, scale) + margin)
    bar_top = margin + (GLYPH_HEIGHT + 3) * scale
    bar_height = max(picture.shape[0] - bar_top - margin, 32 * scale)
    height = max(picture.shape[0], bar_top + bar_height + margin)
    canvas = np.empty((height, picture.shape[1] + width, 3), dtype=np.uint8)
    canvas[:] = BACKGROUND
    canvas[: picture.shape[0], : picture.shape[1]] = picture
    left = picture.shape[1] + margin
    draw_text(canvas, title, left, margin, scale)
    ramp = height_ramp(np.linspace(1.0, 0.0, bar_height))
    canvas[bar_top : bar_top + bar_height, left : left + bar_width] = ramp[:, None, :]
    label_left = left + bar_width + margin
    draw_text(canvas, labels[0], label_left, bar_top, scale)
    draw_text(canvas, labels[1], label_left, bar_top + bar_height - GLYPH_HEIGHT * scale, scale)
    return canvas


def crown_outlines(instances, origin_m, pixel_m, shape):
    """(rows, columns, template ids) of the crown outline points, image coordinates north up."""
    height, width = shape
    rows_out, columns_out, ids_out = [], [], []
    semi_major = instances["crown_semi_major_m"].astype(np.float64)
    # Enough points per outline for a closed curve at this pixel size, in power-of-two groups.
    needed = np.clip(np.ceil(4.0 * math.pi * semi_major / pixel_m), 8, 1024)
    points = (2 ** np.ceil(np.log2(needed))).astype(np.int64)
    for count in np.unique(points):
        group = instances[points == count]
        angle = np.linspace(0.0, 2.0 * math.pi, int(count), endpoint=False)
        along = np.cos(angle)[None, :]
        across = np.sin(angle)[None, :]
        hedgerow = (group["template_id"] == HEDGEROW)[:, None]
        # A hedgerow segment is the rectangle 2a x 2b; the other crowns are ellipses.
        square = np.maximum(np.abs(along), np.abs(across))
        along = np.where(hedgerow, along / square, along)
        across = np.where(hedgerow, across / square, across)
        a = group["crown_semi_major_m"].astype(np.float64)[:, None]
        b = group["crown_semi_minor_m"].astype(np.float64)[:, None]
        rotation = group["crown_rotation_rad"].astype(np.float64)[:, None]
        x_m = group["x_m"][:, None] + a * along * np.cos(rotation) - b * across * np.sin(rotation)
        y_m = group["y_m"][:, None] + a * along * np.sin(rotation) + b * across * np.cos(rotation)
        column = np.floor((x_m - origin_m[0]) / pixel_m).astype(np.int64)
        row = height - 1 - np.floor((y_m - origin_m[1]) / pixel_m).astype(np.int64)
        inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        ids = np.broadcast_to(group["template_id"][:, None], column.shape)
        rows_out.append(row[inside])
        columns_out.append(column[inside])
        ids_out.append(ids[inside])
    return np.concatenate(rows_out), np.concatenate(columns_out), np.concatenate(ids_out)


# ---- Main ----


def main(argv=None):
    """Write PNG previews of an exported layer directory and print their paths."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", required=True, type=Path, help="exported layer directory")
    parser.add_argument("--out", required=True, type=Path, help="directory for the PNG images")
    parser.add_argument(
        "--max-size",
        type=int,
        default=2048,
        help="largest image side in pixels; larger grids are subsampled",
    )
    parser.add_argument(
        "--exaggeration", type=float, default=1.0, help="vertical exaggeration of the hillshade"
    )
    args = parser.parse_args(argv)
    if args.max_size < 16:
        fail("--max-size must be at least 16")

    manifest = read_manifest(args.layers)
    layers = read_layers(args.layers, manifest)
    instances = read_instances(args.layers, manifest)
    nx, ny = int(manifest["nx"]), int(manifest["ny"])
    spacing_m = float(manifest["spacing_m"])
    origin_m = [float(value) for value in manifest["origin_m"]]
    step = max(1, math.ceil(max(nx, ny) / args.max_size))
    pixel_m = spacing_m * step
    scale = max(1, min(nx, ny) // step // 300)
    args.out.mkdir(parents=True, exist_ok=True)

    def sampled(name):
        return layers[name][::step, ::step] if name in layers else None

    written = []
    land_cover = sampled("land_cover")
    if land_cover is not None:
        classes = north_up(class_colors(land_cover))
        path = args.out / "class_map.png"
        write_png(path, with_legend(classes, class_entries(land_cover), scale, "land cover"))
        written.append(path)

        if instances is not None:
            image = classes.copy()
            rows, columns, ids = crown_outlines(instances, origin_m, pixel_m, image.shape[:2])
            palette = np.array(
                [color for _, color in TEMPLATES] + [UNKNOWN_CLASS] * 252, dtype=np.uint8
            )
            image[rows, columns] = palette[ids]
            counts = np.bincount(instances["template_id"], minlength=256)
            entries = [
                (color, f"{name} {counts[index]}") for index, (name, color) in enumerate(TEMPLATES)
            ]
            path = args.out / "instances.png"
            write_png(path, with_legend(image, entries, scale, "crowns"))
            written.append(path)

    elevation = sampled("elevation")
    if elevation is not None:
        shaded = north_up(hillshade(elevation, pixel_m, args.exaggeration))
        low, high = float(np.nanmin(layers["elevation"])), float(np.nanmax(layers["elevation"]))
        entries = [(None, f"min {low:.1f} m"), (None, f"max {high:.1f} m")]
        if args.exaggeration != 1.0:
            entries.append((None, f"exaggeration {args.exaggeration:g}"))
        path = args.out / "hillshade.png"
        write_png(path, with_legend(shaded, entries, scale, "elevation"))
        written.append(path)

    canopy_top = sampled("canopy_top")
    if canopy_top is not None:
        image, top_m = canopy_image(canopy_top, sampled("canopy_template"))
        path = args.out / "canopy_height.png"
        write_png(path, with_color_bar(north_up(image), top_m, scale))
        written.append(path)

    if not written:
        fail(f"{args.layers} lists none of land_cover, elevation and canopy_top")
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
