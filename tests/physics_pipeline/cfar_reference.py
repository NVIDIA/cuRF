# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent NumPy CFAR reference for the simulator frame contract."""

import numpy as np


def ca_cfar(power, *, doppler_train, doppler_guard, range_train, range_guard, pfa):
    """CA-CFAR over a [Doppler, range] f32 power map in the stage's precision order.

    Returns the f32 noise estimate, the f32 ratio before thresholding and the f64 ratio.
    """
    rows, columns = power.shape
    half_d = doppler_train + doppler_guard
    half_r = range_train + range_guard
    mask = np.ones((2 * half_d + 1, 2 * half_r + 1))
    guard_d = slice(doppler_train, doppler_train + 2 * doppler_guard + 1)
    guard_r = slice(range_train, range_train + 2 * range_guard + 1)
    mask[guard_d, guard_r] = 0
    # Zero padding: training cells beyond the map's edges count nothing, in both axes.
    padded = np.zeros((rows + 2 * half_d, columns + 2 * half_r))
    padded[half_d : half_d + rows, half_r : half_r + columns] = power.astype(np.float64)
    inside = np.zeros_like(padded)
    inside[half_d : half_d + rows, half_r : half_r + columns] = 1.0
    total = np.zeros((rows, columns))
    count = np.zeros((rows, columns))
    # The kernel walks the reversed mask row by row and skips its zeros; adding the shifted
    # planes in the same order gives the same f64 sum, bit for bit.
    for u in range(mask.shape[0]):
        for v in range(mask.shape[1]):
            if mask[mask.shape[0] - 1 - u, mask.shape[1] - 1 - v] == 0:
                continue
            total += padded[u : u + rows, v : v + columns]
            count += inside[u : u + rows, v : v + columns]
    alpha = np.power(pfa, -1.0 / count) - 1.0
    noise = total.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = power.astype(np.float64) / (noise.astype(np.float64) * alpha)
    return noise, ratio.astype(np.float32), ratio


def ulps(a, b):
    """Distance in f32 units in the last place between two finite f32 arrays of one sign."""
    return np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))
