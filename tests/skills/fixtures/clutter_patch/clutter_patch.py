# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ground clutter patch generator."""

import numpy as np


def clutter_patch(
    center_range_km,
    center_azimuth_deg,
    patch_depth_m,
    patch_width_deg,
    n_range,
    n_azimuth,
    sigma0_db,
    seed=0,
):
    """Clutter cells of an annular ground patch around the radar.

    The patch spans patch_depth_m in range and patch_width_deg in azimuth,
    centered on (center_range_km, center_azimuth_deg), and is cut into
    n_range x n_azimuth cells. Each cell returns one scatterer at its center.

    Returns (range_km, azimuth_deg, rcs_dbsm, phase_rad), each a flat array of
    n_range * n_azimuth values, range-major. The mean RCS of a cell is sigma0
    times its ground area; each cell's RCS is drawn from an exponential
    distribution about that mean (speckle), with a uniform phase.
    """
    rng = np.random.default_rng(seed)
    depth_km = patch_depth_m / 1000.0
    range_edges = center_range_km + depth_km * (np.arange(n_range + 1) / n_range - 0.5)
    azimuth_edges = center_azimuth_deg + patch_width_deg * (
        np.arange(n_azimuth + 1) / n_azimuth - 0.5
    )
    range_km = 0.5 * (range_edges[:-1] + range_edges[1:])
    azimuth_deg = 0.5 * (azimuth_edges[:-1] + azimuth_edges[1:])
    grid_range, grid_azimuth = np.meshgrid(range_km, azimuth_deg, indexing="ij")

    cell_depth_m = patch_depth_m / n_range
    cell_width_m = grid_range * 1000.0 * np.deg2rad(patch_width_deg / n_azimuth)
    mean_rcs_sqm = 10.0 ** (sigma0_db / 10.0) * cell_depth_m * cell_width_m
    rcs_sqm = rng.exponential(mean_rcs_sqm)
    phase_rad = rng.uniform(0.0, 2.0 * np.pi, size=rcs_sqm.shape)
    return (
        grid_range.ravel(),
        grid_azimuth.ravel(),
        10.0 * np.log10(rcs_sqm).ravel(),
        phase_rad.ravel(),
    )
