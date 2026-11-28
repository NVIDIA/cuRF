# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""YOUR FILE: the call into the original code. Write this file whole.

harness.py calls apply_original() once per sample file. Put every unit
conversion here, where the user can review it.
"""

import effect  # the original code


def apply_original(case, samples, layout):
    """The original code's output for `samples`.

    `case` holds the text values of check/case.yaml; convert each to the type
    and unit the original code expects. `samples` is a complex64 array
    [channel, pulse, sample] in sqrt(W). `layout` holds first_pulse (index of
    pulse 0), axis0_s (time of sample 0 after the window's reference time) and
    sample_rate_hz as numbers. Return an array of the same shape, in sqrt(W).
    """
    return effect.rail_gain_and_clip(
        samples,
        gain_i=float(case["gain_i"]),
        gain_q=float(case["gain_q"]),
        clip=float(case["clip_sqrt_w"]),
    )
