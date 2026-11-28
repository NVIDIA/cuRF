# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The original model this template's placeholder port (src/model.cpp) was written from.

A line of point scatterers along +x with a seeded random phase each. In your
project this file is replaced by your own code, which stays as it is.
"""

import math

MASK = (1 << 64) - 1


def splitmix64(value):
    """One SplitMix64 output for the 64-bit state `value`."""
    value = (value + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def line_of_scatterers(
    count,
    first_range_m,
    spacing_m,
    speed_m_s,
    rcs_sqm,
    seed,
    elapsed_s,
    platform_position_m=None,
    platform_velocity_m_s=None,
):
    """Scatterers `elapsed_s` after the reference time.

    Returns one (position_m, velocity_m_s, amplitude) tuple per scatterer; the
    amplitude is complex, in sqrt(m^2). With a platform position and velocity
    the line rides on the platform.
    """
    scatterers = []
    for i in range(count):
        position = [first_range_m + i * spacing_m + speed_m_s * elapsed_s, 0.0, 0.0]
        velocity = [speed_m_s, 0.0, 0.0]
        if platform_position_m is not None:
            position = [p + q for p, q in zip(position, platform_position_m, strict=True)]
            velocity = [p + q for p, q in zip(velocity, platform_velocity_m_s, strict=True)]
        phase = 2.0 * math.pi * ((splitmix64((seed + i) & MASK) >> 11) * 2.0**-53)
        amplitude = math.sqrt(rcs_sqm) * complex(math.cos(phase), math.sin(phase))
        scatterers.append((position, velocity, amplitude))
    return scatterers
