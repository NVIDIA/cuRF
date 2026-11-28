# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The study's prototype scene: closed hulls joined with a frozen sea
sheet, run through the existing complex_scene SBR solver by the study probe.

- The sea: one linear Gaussian realization per seed, synthesized in numpy from the plugin
  spectrum (the numpy port) on a periodic FFT grid at 0.25 m, band-limited to |k| < 4 pi (the
  grid's top) and, per spacing, to |k| < pi / spacing before sampling. Vertices sit on the
  spacing lattice, a subsample of the 0.25 m grid. No horizontal displacement (choppiness 0).
- The sheet covers the extent rule's rectangle, cells split along one diagonal, not cut at the hull.
- The inputs and outputs of the probe (probe/ss0_probe.cpp)
  live in a scratch directory under the run directory and are deleted after reading.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from permittivity import sea_water_permittivity
from roughness import band_variance, miller_brown
from ss0_common import GRAVITY_MPS2, OPERATING_BANDS_HZ, sea_spectrum, wavenumber_rad_m

SYNTHESIS_SPACING_M = 0.25
SYNTHESIS_TOP_RAD_M = math.pi / SYNTHESIS_SPACING_M  # 4 pi
TYPE_NAMES = ("ship_only", "ship_ship", "ship_sea", "ship_sea_ship", "sea_only")
FROZEN_DISCOVERY = {"max_bounces": 2, "launch_nodes": 4194304, "refinement_levels": 2,
                    "facet_seed_rays": 1, "from_receiver": 1}


class SeaRealization:
    """eta(x, t) = Re sum c_k exp(j(k.x - omega t)) on a periodic grid of period N 0.25 m."""

    def __init__(self, sea, seed: int, period_m: float):
        # The period also holds two peak wavelengths, so the spectral peak is resolved (the
        # swell's lambda_p is 306 m).
        period_m = max(period_m, 2.0 * peak_wavelength_m(sea))
        size = int(2 ** math.ceil(math.log2(period_m / SYNTHESIS_SPACING_M)))
        self.size, self.period_m = size, size * SYNTHESIS_SPACING_M
        frequencies = 2.0 * math.pi * np.fft.fftfreq(size, d=SYNTHESIS_SPACING_M)
        self.kx, self.ky = np.meshgrid(frequencies, frequencies, indexing="xy")  # [y, x]
        self.k = np.hypot(self.kx, self.ky)
        self.omega = np.sqrt(GRAVITY_MPS2 * self.k)
        dk = 2.0 * math.pi / self.period_m
        density = sea_spectrum.wavenumber_density(sea, self.kx, self.ky)
        density = np.where((self.k > 0.0) & (self.k < SYNTHESIS_TOP_RAD_M), density, 0.0)
        rng = np.random.Generator(np.random.PCG64(seed))
        noise = rng.standard_normal((2, size, size))
        self.c = np.sqrt(density * dk * dk) * (noise[0] + 1j * noise[1])
        self.variance_expected = float(np.sum(density) * dk * dk)

    def field(self, spacing_m: float, time_s: float = 0.0) -> np.ndarray:
        """eta on the 0.25 m grid [y, x], band-limited to |k| < pi / spacing."""
        keep = self.k < math.pi / spacing_m
        spectrum = np.where(keep, self.c * np.exp(-1j * self.omega * time_s), 0.0)
        return np.real(np.fft.ifft2(spectrum)) * self.size * self.size

    def sample(self, eta: np.ndarray, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """Exact subsample at lattice points (multiples of 0.25 m), periodic."""
        i = np.rint(np.asarray(x_m) / SYNTHESIS_SPACING_M).astype(np.int64) % self.size
        j = np.rint(np.asarray(y_m) / SYNTHESIS_SPACING_M).astype(np.int64) % self.size
        return eta[j[:, None], i[None, :]]


def peak_wavelength_m(sea) -> float:
    return 2.0 * math.pi * GRAVITY_MPS2 / sea.peak_rad_s ** 2


def subgrid_factor(sea, spacing_m: float, grazing_rad: float, frequency_hz: float) -> float:
    """Miller-Brown at the radar grazing angle, sigma_h of [pi/spacing, 4 pi): the band of the
    synthesized sea above the sheet."""
    if sea is None or spacing_m <= SYNTHESIS_SPACING_M:
        return 1.0
    sigma = math.sqrt(band_variance(sea, math.pi / spacing_m, SYNTHESIS_TOP_RAD_M))
    return float(miller_brown(wavenumber_rad_m(frequency_hz) * sigma * math.sin(grazing_rad)))


@dataclass
class Hull:
    obj: Path
    ship: int
    offset_m: tuple = (0.0, 0.0, 0.0)
    roll_rad: float = 0.0           # Ry(pitch) Rx(roll) about pivot_m, before the offset
    pitch_rad: float = 0.0
    pivot_m: tuple = (0.0, 0.0, 0.0)

    def directive(self) -> str:
        d, p = self.offset_m, self.pivot_m
        text = f"hull {self.obj} {self.ship} {d[0]!r} {d[1]!r} {d[2]!r}"
        if self.roll_rad or self.pitch_rad:
            text += f" {self.roll_rad!r} {self.pitch_rad!r} {p[0]!r} {p[1]!r} {p[2]!r}"
        return text


@dataclass
class ProbeScene:
    hulls: list
    rectangle: tuple                 # x0, x1, y0, y1 on the spacing lattice
    spacing_m: float
    z: np.ndarray | None             # [ny + 1, nx + 1] or None for a calm sheet
    frequency_hz: float = OPERATING_BANDS_HZ["X"]
    sea_eps: complex | None = None   # default: Meissner-Wentz at the frequency, 15 C, 35 psu
    discovery: dict = field(default_factory=lambda: dict(FROZEN_DISCOVERY))

    def counts(self):
        x0, x1, y0, y1 = self.rectangle
        return round((x1 - x0) / self.spacing_m), round((y1 - y0) / self.spacing_m)


def lattice(rectangle, spacing_m):
    x0, x1, y0, y1 = rectangle
    nx, ny = round((x1 - x0) / spacing_m), round((y1 - y0) / spacing_m)
    return x0 + spacing_m * np.arange(nx + 1), y0 + spacing_m * np.arange(ny + 1)


def write_grid(path: Path, scene: ProbeScene):
    nx, ny = scene.counts()
    z = np.zeros((ny + 1, nx + 1)) if scene.z is None else np.asarray(scene.z, dtype=np.float64)
    assert z.shape == (ny + 1, nx + 1)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<qqddd", nx, ny, scene.rectangle[0], scene.rectangle[2], scene.spacing_m))
        handle.write(np.ascontiguousarray(z).tobytes())


def write_materials(path: Path, eps: complex):
    path.write_text(json.dumps({
        "pec": {"permittivity_model": "pec"},
        "sea_water": {"permittivity_model": "constant_complex", "eps_real": eps.real, "eps_imag": eps.imag}}))


class Probe:
    """Runs probe jobs in a scratch directory and reads their outputs."""

    def __init__(self, executable: Path, work_dir: Path):
        self.executable = Path(executable).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def run(self, scene: ProbeScene, steps: list, anchors=None, rows=None, polarizations=("hh", "vv"),
            files: dict | None = None, keep: bool = False, rectangles=()) -> dict:
        """steps: probe directives after 'build' (discover P, evaluate P, use F, union F, ...);
        '{work}' in a step names the job directory, where `files` are written.
        Returns {'log': [json lines], 'outputs': {prefix: arrays}}."""
        work = self.work_dir / f"job-{os.getpid()}-{len(list(self.work_dir.iterdir()))}"
        work.mkdir()
        eps = scene.sea_eps if scene.sea_eps is not None else sea_water_permittivity(scene.frequency_hz)
        write_materials(work / "materials.json", eps)
        write_grid(work / "sea.grid", scene)
        lines = [f"materials {work / 'materials.json'}", f"frequency_hz {scene.frequency_hz!r}"]
        lines += [f"{key} {value}" for key, value in scene.discovery.items()]
        for hull in scene.hulls:
            lines.append(hull.directive())
        lines.append(f"sea {work / 'sea.grid'}")
        if anchors is not None:
            np.ascontiguousarray(anchors, dtype=np.float64).tofile(work / "anchors.f64")
            lines.append(f"anchors {work / 'anchors.f64'}")
        if rows is not None:
            np.ascontiguousarray(rows, dtype=np.float64).tofile(work / "rows.f64")
            lines.append(f"rows {work / 'rows.f64'}")
        lines.append("polarizations " + " ".join(polarizations))
        for rectangle in rectangles:
            lines.append("rectangle " + " ".join(repr(float(v)) for v in rectangle))
        for name, array in (files or {}).items():
            np.ascontiguousarray(array).tofile(work / name)
        lines.append("build")
        lines += [step.replace("{work}", str(work)) for step in steps]
        (work / "job.txt").write_text("\n".join(lines) + "\n")
        result = subprocess.run([str(self.executable), "job.txt"], cwd=work,
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"probe failed in {work}: {result.stderr[-2000:]}")
        log = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        outputs = {}
        for step in steps:
            parts = step.split()
            if parts[0] == "discover":
                outputs[parts[1]] = {"candidates": read_sequences(work / f"{parts[1]}.candidates.i32")}
            elif parts[0] == "evaluate":
                prefix = parts[1]
                entry = {"candidates": read_sequences(work / f"{prefix}.candidates.i32"),
                         "types": np.fromfile(work / f"{prefix}.types.u8", dtype=np.uint8)}
                for polarization in polarizations:
                    stem = work / f"{prefix}.{polarization}"
                    entry[polarization] = {
                        "energy": np.fromfile(f"{stem}.energy.f64", dtype=np.float64),
                        "found": np.fromfile(f"{stem}.found.i32", dtype=np.int32),
                        "rowsum": np.fromfile(f"{stem}.rowsum.c128", dtype=np.complex128).reshape(
                            -1, len(TYPE_NAMES) + len(rectangles)),
                        "outside": [np.fromfile(f"{stem}.outside{i}.f64", dtype=np.float64)
                                    for i in range(len(rectangles))],
                        "seahit": np.fromfile(f"{stem}.seahit.f64", dtype=np.float64).reshape(-1, 2)}
                outputs[prefix] = entry
        if not keep:
            shutil.rmtree(work)
        return {"log": log, "outputs": outputs, "eps": eps}


def read_sequences(path: Path) -> np.ndarray:
    """FaceSequence records: int32 [n, kMaxBounces = 8], -1 padded."""
    return np.fromfile(path, dtype=np.int32).reshape(-1, 8)


def sequence_keys(sequences: np.ndarray) -> np.ndarray:
    """One hashable row per face sequence (a void view), for set operations."""
    sequences = np.ascontiguousarray(sequences)
    return sequences.view(np.dtype((np.void, sequences.dtype.itemsize * sequences.shape[1]))).ravel()


def union_sequences(*arrays) -> np.ndarray:
    stacked = np.concatenate([a for a in arrays if len(a)])
    return np.unique(stacked, axis=0)


def rule_rectangle(footprint, d_max, azimuths, spacing_m, margin_m, lateral_m=0.0):
    """The extent rule's rectangle for one interval: F expanded toward the radar azimuths by d_max,
    the margin on every side (plus lateral_m on the two sides across the look), snapped
    outward to the spacing lattice."""
    u = np.asarray(azimuths)
    reach = [d_max * max(0.0, float(np.max(-u[:, 0]))) + lateral_m, d_max * max(0.0, float(np.max(u[:, 0]))) + lateral_m,
             d_max * max(0.0, float(np.max(-u[:, 1]))), d_max * max(0.0, float(np.max(u[:, 1])))]
    x0 = math.floor((footprint[0] - reach[0] - margin_m) / spacing_m) * spacing_m
    x1 = math.ceil((footprint[1] + reach[1] + margin_m) / spacing_m) * spacing_m
    y0 = math.floor((footprint[2] - reach[2] - margin_m) / spacing_m) * spacing_m
    y1 = math.ceil((footprint[3] + reach[3] + margin_m) / spacing_m) * spacing_m
    return (x0, x1, y0, y1)


@dataclass
class SlopeExtension:
    """The slope-aware extent: a sea facet tilted by alpha toward the
    hull lowers the grazing angle of the hull-sea leg to psi - 2 alpha, so d_max uses
    psi_eff = max(psi_min - 2 k s_along, floor_fraction psi_min), with s_along the rms slope
    of the resolved sea along the look. A cross-look slope beta turns the reflected leg
    sideways by about 2 beta tan psi, so the two sides across the look gain
    d_max 2 k s_cross tan(psi_eff)."""

    k: float
    floor_fraction: float


def look_slopes(sea, spacing_m: float, look_azimuth_rad: float):
    """rms slopes of the resolved band [k_min, pi/spacing) along and across the horizontal
    direction look_azimuth_rad (cos-2s spreading is symmetric, so there is no cross term)."""
    if sea is None:
        return 0.0, 0.0
    k_min, k_max = sea_spectrum.band_limits(sea, spacing_m)
    slopes = sea_spectrum.slope_variances(sea, k_min, min(k_max, SYNTHESIS_TOP_RAD_M))
    delta = look_azimuth_rad - sea.direction_rad
    along = slopes["up"] * math.cos(delta) ** 2 + slopes["cross"] * math.sin(delta) ** 2
    across = slopes["up"] * math.sin(delta) ** 2 + slopes["cross"] * math.cos(delta) ** 2
    return math.sqrt(along), math.sqrt(across)


def static_rectangle(hull_points_list, radar_rows, spacing_m, sigma_eta_m, choppiness=0.0,
                     slope: SlopeExtension | None = None, sea=None, details: list | None = None):
    """The rule's rectangle for a static scene (the prototype): psi_min and the azimuths over
    the rows from each hull's footprint center, z_top the highest vertex; boxes merged. With
    slope (and the sea), d_max follows the slope-aware extension."""
    boxes = []
    for points in hull_points_list:
        footprint = [points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max()]
        center = np.array([0.5 * (footprint[0] + footprint[1]), 0.5 * (footprint[2] + footprint[3])])
        to_radar = radar_rows[:, :2] - center
        horizontal = np.linalg.norm(to_radar, axis=1)
        psi_min = float(np.min(np.arctan2(radar_rows[:, 2], horizontal)))
        psi_eff, lateral_factor = psi_min, 0.0
        if slope is not None:
            mean_look = np.mean(to_radar, axis=0)
            along, across = look_slopes(sea, spacing_m, math.atan2(mean_look[1], mean_look[0]))
            psi_eff = max(psi_min - 2.0 * slope.k * along, slope.floor_fraction * psi_min)
            lateral_factor = 2.0 * slope.k * across * math.tan(psi_eff)
        z_top = float(points[:, 2].max())
        d_max = (z_top + 4.0 * sigma_eta_m) / math.tan(psi_eff)
        margin = 2.0 * spacing_m + 4.0 * choppiness * sigma_eta_m
        boxes.append(rule_rectangle(footprint, d_max, to_radar / horizontal[:, None], spacing_m, margin,
                                    d_max * lateral_factor))
        if details is not None:
            details.append({"psi_min_deg": math.degrees(psi_min), "psi_eff_deg": math.degrees(psi_eff),
                            "d_max_m": d_max, "lateral_m": d_max * lateral_factor, "z_top_m": z_top})
    from extent import merge_boxes
    merged = merge_boxes(boxes)
    if len(merged) != 1:
        merged = [[min(b[0] for b in merged), max(b[1] for b in merged),
                   min(b[2] for b in merged), max(b[3] for b in merged)]]
    return tuple(float(v) for v in merged[0])


def resolved_sigma_m(sea, spacing_m: float) -> float:
    if sea is None:
        return 0.0
    k_min, k_max = sea_spectrum.band_limits(sea, spacing_m)
    return math.sqrt(band_variance(sea, k_min, min(k_max, SYNTHESIS_TOP_RAD_M)))
