# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The original effect this template's placeholder port was written from.

A separate gain on the I and Q rails, then a hard clip of each rail. In your
project this file is replaced by your own code, which stays as it is.
"""

import numpy as np


def rail_gain_and_clip(iq, gain_i, gain_q, clip):
    """Apply the gains and the clip to complex samples; returns a complex array."""
    i = np.clip(gain_i * iq.real, -clip, clip)
    q = np.clip(gain_q * iq.imag, -clip, clip)
    return i + 1j * q
