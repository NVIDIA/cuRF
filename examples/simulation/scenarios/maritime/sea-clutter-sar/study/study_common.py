# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the sea-clutter study scripts: radar bands, quadrature on (ln k, angle) grids,
smoke-check reporting and the markdown/JSON writers.

Everything is numpy FP64 on the host; the study never touches the GPU.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0  # m/s, exact (SI)

GRAVITY_MPS2 = 9.80665  # src/simulation/ocean_surface/spectrum/constants.hpp:11

# Radar center frequencies of the study.
RADAR_BANDS_HZ = {"X": 9.65e9, "C": 5.405e9}


def radar_wavenumber_rad_m(band: str) -> float:
    """k_r = 2 pi f / c."""
    return 2.0 * math.pi * RADAR_BANDS_HZ[band] / SPEED_OF_LIGHT


def radar_wavelength_m(band: str) -> float:
    return SPEED_OF_LIGHT / RADAR_BANDS_HZ[band]


def bragg_wavenumber_rad_m(band: str, incidence_rad: float) -> float:
    """k_B = 2 k_r sin(theta) (KHCC 2003 eq. 1 text)."""
    return 2.0 * radar_wavenumber_rad_m(band) * math.sin(incidence_rad)


# --- quadrature -------------------------------------------------------------------------

@dataclass(frozen=True)
class PolarGrid:
    """Nodes and weights for integrals over (ln k, angle): sum(w * f(k, angle)) approximates
    the integral of f d(ln k) d(angle) over [k_low, k_high] x [-pi, pi)."""

    k: np.ndarray        # (n_k, 1)
    angle: np.ndarray    # (1, n_angle)
    weight: np.ndarray   # (n_k, n_angle)

    def integrate(self, values: np.ndarray) -> float:
        return float(np.sum(self.weight * values))


def log_k_nodes(k_low: float, k_high: float, panels: int = 400, order: int = 8):
    """Composite Gauss-Legendre nodes and weights in ln k over [k_low, k_high]."""
    if not (k_high > k_low > 0.0):
        return np.zeros(0), np.zeros(0)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(math.log(k_low), math.log(k_high), panels + 1)
    half = 0.5 * np.diff(edges)
    center = 0.5 * (edges[:-1] + edges[1:])
    log_k = (center[:, None] + half[:, None] * nodes[None, :]).ravel()
    w = (half[:, None] * weights[None, :]).ravel()
    return np.exp(log_k), w


def angle_nodes(uniform_panels: int = 12, graded_panels: int = 40, order: int = 8):
    """Nodes and weights over [-pi, pi], symmetric about 0, for angles measured from the
    wind (= sea) axis. The panels are graded geometrically toward +-pi, where both spectra
    are not smooth: the cos-2s spreading behaves like (pi - |phi|)^(2s) with 2s << 1 at
    high k, and the wrapped exp(-phi^2) of KHCC has a kink. A periodic trapezoid rule
    with a node at pi converges only like the grid spacing there."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    split = math.pi / 2.0
    edges = list(np.linspace(0.0, split, uniform_panels + 1))
    gap = math.pi - split
    for level in range(1, graded_panels + 1):
        edges.append(math.pi - gap * 0.5 ** level)
    edges.append(math.pi)
    edges = np.array(edges)
    half = 0.5 * np.diff(edges)
    center = 0.5 * (edges[:-1] + edges[1:])
    positive = (center[:, None] + half[:, None] * nodes[None, :]).ravel()
    w = (half[:, None] * weights[None, :]).ravel()
    return np.concatenate([-positive[::-1], positive]), np.concatenate([w[::-1], w])


def polar_grid(k_low: float, k_high: float, panels: int = 400, order: int = 8,
               graded_panels: int = 40) -> PolarGrid:
    """Gauss-Legendre in ln k; graded Gauss-Legendre in the angle from the wind axis
    (angle_nodes)."""
    k, w_k = log_k_nodes(k_low, k_high, panels, order)
    angle, w_angle = angle_nodes(graded_panels=graded_panels)
    return PolarGrid(k[:, None], angle[None, :], w_k[:, None] * w_angle[None, :])


def split_polar_grid(k_low: float, k_high: float, breakpoints=(), panels: int = 400,
                     order: int = 8, graded_panels: int = 40) -> PolarGrid:
    """polar_grid with panel edges at the breakpoints inside (k_low, k_high), where the
    integrand has a kink; panels are shared in proportion to the log length (at least 8)."""
    if not k_high > k_low:
        return polar_grid(1.0, 1.0)
    inner = sorted(b for b in breakpoints if k_low < b < k_high)
    edges = [k_low] + inner + [k_high]
    span = math.log(k_high / k_low)
    k_parts, w_parts = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        count = max(8, int(round(panels * math.log(b / a) / span)))
        k, w = log_k_nodes(a, b, count, order)
        k_parts.append(k)
        w_parts.append(w)
    k, w_k = np.concatenate(k_parts), np.concatenate(w_parts)
    angle, w_angle = angle_nodes(graded_panels=graded_panels)
    return PolarGrid(k[:, None], angle[None, :], w_k[:, None] * w_angle[None, :])


def wrap_angle(angle_rad):
    """Wrap to [-pi, pi], as std::remainder(angle, 2 pi) does."""
    return angle_rad - 2.0 * math.pi * np.round(angle_rad / (2.0 * math.pi))


# --- smoke checks -----------------------------------------------------------------------

class Checks:
    """PASS/FAIL lines of a --smoke run; the exit code is the number of failures."""

    def __init__(self, title: str):
        self.failures = 0
        print(f"# {title}: internal-consistency checks")

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        ok = bool(ok)
        self.failures += 0 if ok else 1
        suffix = f"  ({detail})" if detail else ""
        print(f"{'PASS' if ok else 'FAIL'}  {name}{suffix}")

    def report(self, name: str, detail: str) -> None:
        """A reported comparison that is not a gate (prints INFO, never fails)."""
        print(f"INFO  {name}  ({detail})")

    def relative(self, name: str, value: float, reference: float, tolerance: float) -> None:
        error = abs(value - reference) / max(abs(reference), 1e-300)
        self.check(name, math.isfinite(value) and error <= tolerance,
                   f"relative error {error:.1e}, tolerance {tolerance:.0e}")

    def finish(self) -> int:
        print(f"# {'all checks passed' if self.failures == 0 else f'{self.failures} FAILED'}")
        return 1 if self.failures else 0


# --- output -----------------------------------------------------------------------------

def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)}")


def to_json(data) -> str:
    return json.dumps(data, indent=2, default=_json_default, allow_nan=True)


def write_outputs(output_dir: Path, stem: str, markdown: str, data) -> None:
    """Write STEM.md and STEM.json; never overwrite an existing file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, text in ((output_dir / f"{stem}.md", markdown), (output_dir / f"{stem}.json", to_json(data))):
        if path.exists():
            raise FileExistsError(f"{path} exists; use a new run directory")
        path.write_text(text + "\n")


def fmt(value: float, digits: int = 3) -> str:
    """Compact significant-digit formatting for tables."""
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}g}"
