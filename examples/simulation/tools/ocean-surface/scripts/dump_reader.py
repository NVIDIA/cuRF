# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read an ocean_dump directory: meta.json plus <field>_<frame:04d>.f32 rasters [ny][nx]."""

import json
import math
from pathlib import Path

import numpy as np


class Dump:
    """One ocean_dump output directory."""

    def __init__(self, directory):
        self.directory = Path(directory)
        meta_path = self.directory / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"{meta_path} not found: not an ocean_dump directory")
        self.meta = json.loads(meta_path.read_text())
        raster = self.meta["raster"]
        self.nx = int(raster["nx"])
        self.ny = int(raster["ny"])
        self.origin_m = tuple(raster["origin_m"])
        self.spacing_m = tuple(raster["spacing_m"])
        self.fields = list(self.meta["fields"])
        self.times_s = list(self.meta["times"]["t_s"])
        self.frame_count = len(self.meta["frames"])
        self.parameters = self.meta["parameters"]
        self.plan = self.meta["plan"]

    @property
    def name(self) -> str:
        """The case name: the dump directory's name."""
        return self.directory.name

    def has(self, field: str) -> bool:
        """Whether the dump holds field."""
        return field in self.fields

    def path(self, field: str, frame: int) -> Path:
        """The raw file of field at frame."""
        return self.directory / f"{field}_{frame:04d}.f32"

    def read(self, field: str, frame: int, mapped: bool = False) -> np.ndarray:
        """The raster [ny, nx] float32; mapped=True returns a read-only memmap."""
        if field not in self.fields:
            raise KeyError(f"{self.name} has no field {field!r} (it has {self.fields})")
        path = self.path(field, frame)
        if mapped:
            return np.memmap(path, np.float32, "r", shape=(self.ny, self.nx))
        return np.fromfile(path, np.float32).reshape(self.ny, self.nx)

    def moments(self, field: str, frame: int) -> dict:
        """The moments ocean_dump measured for field at frame."""
        return self.meta["frames"][frame]["moments"][field]

    def mean_moment(self, field: str, key: str) -> float:
        """A moment of field averaged over frames (NaN when the field was not dumped)."""
        if field not in self.fields:
            return math.nan
        values = [self.moments(field, frame)[key] for frame in range(self.frame_count)]
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else math.nan

    def describe(self) -> str:
        """One-line case summary for titles."""
        parameters = self.parameters
        current = parameters["current_mps"]
        return (
            f"sea state {parameters['sea_state']}, Hs {parameters['hs_m']:.2f} m, "
            f"Tp {parameters['tp_s']:.1f} s, c {parameters['choppiness']:g}, "
            f"U ({current[0]:g}, {current[1]:g}) m/s"
        )
