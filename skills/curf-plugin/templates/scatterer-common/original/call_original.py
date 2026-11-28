# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""YOUR FILE: the call into the original code. Write this file whole.

harness.py calls scatterers_of() once per transmission. Put every unit and
frame conversion here, where the user can review it.
"""

import model  # the original code


def scatterers_of(case, transmission):
    """The original code's scatterers for one transmission.

    `case` holds the text values of check/case.yaml; convert each to the type
    and unit the original code expects. Return one (position_m, velocity_m_s,
    amplitude) tuple per scatterer: scene-frame meters and meters per second,
    and a complex amplitude in sqrt(m^2) (the square root of the RCS, with the
    scatterer's phase).
    """
    reference_ns = int(case["reference_epoch_gps_ns"])
    elapsed_s = (transmission["epoch_gps_ns"] - reference_ns) * 1.0e-9 + transmission["time_s"]
    follow = int(case["follow_platform"]) == 1
    return model.line_of_scatterers(
        count=int(case["count"]),
        first_range_m=float(case["first_range_m"]),
        spacing_m=float(case["spacing_m"]),
        speed_m_s=float(case["speed_m_s"]),
        rcs_sqm=float(case["rcs_sqm"]),
        seed=int(case["seed"]),
        elapsed_s=elapsed_s,
        platform_position_m=transmission["position_m"] if follow else None,
        platform_velocity_m_s=transmission["velocity_m_s"] if follow else None,
    )
