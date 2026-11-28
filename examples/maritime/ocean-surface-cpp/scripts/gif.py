# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Animated GIF writer: one global 256-color palette, LZW-coded frames, endless loop.

Frames are RGB uint8 arrays. The palette is either given (for colormapped images) or built
by median cut over a sample of every frame; pixels map to it through a 15-bit lookup table.
"""

import struct
from pathlib import Path

import numpy as np

PALETTE_SIZE = 256
_LZW_MIN_CODE_SIZE = 8
_LZW_MAX_CODES = 4096


def median_cut_palette(pixels: np.ndarray, color_count: int = PALETTE_SIZE) -> np.ndarray:
    """A palette of up to color_count colors for pixels [n, 3] uint8 by median cut."""
    boxes = [pixels.astype(np.int32)]
    while len(boxes) < color_count:
        ranges = [np.ptp(box, axis=0).max() if len(box) > 1 else -1 for box in boxes]
        widest = int(np.argmax(ranges))
        if ranges[widest] <= 0:
            break
        box = boxes.pop(widest)
        channel = int(np.argmax(np.ptp(box, axis=0)))
        box = box[np.argsort(box[:, channel], kind="stable")]
        middle = len(box) // 2
        boxes += [box[:middle], box[middle:]]
    palette = np.array([box.mean(axis=0) for box in boxes])
    return np.clip(np.rint(palette), 0, 255).astype(np.uint8)


def _lookup_table(palette: np.ndarray) -> np.ndarray:
    """Nearest palette index for every 5-bit-per-channel color (32768 cells)."""
    levels = (np.arange(32) * 8 + 4).astype(np.float64)
    cells = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1).reshape(-1, 3)
    colors = palette.astype(np.float64)
    table = np.empty(len(cells), np.uint8)
    for start in range(0, len(cells), 4096):
        block = cells[start : start + 4096]
        distances = ((block[:, None, :] - colors[None, :, :]) ** 2).sum(axis=2)
        table[start : start + 4096] = np.argmin(distances, axis=1)
    return table


def quantize(frames, palette: np.ndarray | None = None):
    """Map RGB frames to palette indices; returns (index frames, palette [256, 3])."""
    if palette is None:
        total_pixels = sum(frame.size // 3 for frame in frames)
        stride = max(1, total_pixels // 250000)
        sample = np.concatenate([frame.reshape(-1, 3)[::stride] for frame in frames])
        palette = median_cut_palette(sample)
    table = _lookup_table(palette)
    indexed = []
    for frame in frames:
        cell = frame.astype(np.int32) >> 3
        indexed.append(table[(cell[..., 0] << 10) | (cell[..., 1] << 5) | cell[..., 2]])
    full_palette = np.zeros((PALETTE_SIZE, 3), np.uint8)
    full_palette[: len(palette)] = palette
    return indexed, full_palette


def lzw_encode(indices: np.ndarray) -> bytes:
    """GIF LZW code stream (variable width, LSB first) for 8-bit indices."""
    clear_code = 1 << _LZW_MIN_CODE_SIZE
    end_code = clear_code + 1
    output = bytearray()
    bit_buffer = 0
    bit_count = 0

    def emit(code: int, width: int) -> None:
        nonlocal bit_buffer, bit_count
        bit_buffer |= code << bit_count
        bit_count += width
        while bit_count >= 8:
            output.append(bit_buffer & 0xFF)
            bit_buffer >>= 8
            bit_count -= 8

    symbols = indices.reshape(-1).tolist()
    code_width = _LZW_MIN_CODE_SIZE + 1
    table: dict[int, int] = {}
    next_code = end_code + 1
    emit(clear_code, code_width)
    prefix = symbols[0]
    for symbol in symbols[1:]:
        key = (prefix << 8) | symbol
        code = table.get(key)
        if code is not None:
            prefix = code
            continue
        emit(prefix, code_width)
        if next_code < _LZW_MAX_CODES:
            # The decoder widens its codes when its table reaches the current width.
            if next_code == 1 << code_width:
                code_width += 1
            table[key] = next_code
            next_code += 1
        else:
            emit(clear_code, code_width)
            table.clear()
            next_code = end_code + 1
            code_width = _LZW_MIN_CODE_SIZE + 1
        prefix = symbol
    emit(prefix, code_width)
    emit(end_code, code_width)
    if bit_count > 0:
        output.append(bit_buffer & 0xFF)
    return bytes(output)


def _sub_blocks(data: bytes) -> bytes:
    """Data split into GIF sub-blocks of at most 255 bytes, with the zero terminator."""
    pieces = [bytes([len(data[i : i + 255])]) + data[i : i + 255] for i in range(0, len(data), 255)]
    return b"".join(pieces) + b"\x00"


def write_gif(path, frames, frames_per_second: float = 10.0, palette: np.ndarray | None = None):
    """Write RGB uint8 frames [h, w, 3] as an endlessly looping animated GIF."""
    if not frames:
        raise ValueError("no frames")
    height, width = frames[0].shape[:2]
    if any(frame.shape != (height, width, 3) for frame in frames):
        raise ValueError("every frame must be RGB with the same size")
    indexed, full_palette = quantize(frames, palette)
    delay_centiseconds = max(1, int(round(100.0 / frames_per_second)))

    parts = [
        b"GIF89a",
        struct.pack("<HHBBB", width, height, 0xF7, 0, 0),  # global table of 256 colors
        full_palette.tobytes(),
        b"\x21\xff\x0bNETSCAPE2.0\x03\x01" + struct.pack("<H", 0) + b"\x00",  # loop forever
    ]
    for frame in indexed:
        parts.append(b"\x21\xf9\x04\x04" + struct.pack("<H", delay_centiseconds) + b"\x00\x00")
        parts.append(b"\x2c" + struct.pack("<HHHHB", 0, 0, width, height, 0))
        parts.append(bytes([_LZW_MIN_CODE_SIZE]) + _sub_blocks(lzw_encode(frame)))
    parts.append(b"\x3b")
    Path(path).write_bytes(b"".join(parts))
