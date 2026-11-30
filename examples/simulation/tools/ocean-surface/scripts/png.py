# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Minimal PNG writer for 8-bit RGB or grayscale numpy images (zlib only)."""

import struct
import zlib
from pathlib import Path

import numpy as np


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    """One PNG chunk: length, type, data and the CRC over type and data."""
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png(image: np.ndarray, compression_level: int = 6) -> bytes:
    """Encode a uint8 array of shape [height, width] or [height, width, 3] as PNG bytes."""
    pixels = np.ascontiguousarray(image)
    if pixels.dtype != np.uint8:
        raise ValueError(f"PNG pixels must be uint8, got {pixels.dtype}")
    if pixels.ndim == 2:
        color_type, channels = 0, 1
    elif pixels.ndim == 3 and pixels.shape[2] == 3:
        color_type, channels = 2, 3
    else:
        raise ValueError(f"PNG image must be [h, w] or [h, w, 3], got {pixels.shape}")
    height, width = pixels.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("PNG image is empty")

    # Filter type 0 (none) on every scanline.
    rows = pixels.reshape(height, width * channels)
    raw = np.concatenate([np.zeros((height, 1), np.uint8), rows], axis=1).tobytes()
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, compression_level))
        + _chunk(b"IEND", b"")
    )


def write_png(path, image: np.ndarray) -> None:
    """Write a uint8 RGB or grayscale image to path."""
    Path(path).write_bytes(encode_png(image))
