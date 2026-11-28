# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed-form radar physics shared by the PD, FMCW and SAR checks."""

import numpy as np

SPEED_OF_LIGHT_MPS = 299792458.0
BOLTZMANN_J_PER_K = 1.380649e-23


def received_amplitude_sqrt_w(
    power_w, tx_gain, rx_gain, rcs_m2, wavelength_m, tx_range_m, rx_range_m, tx_loss=1.0
):
    """Return the two-leg radar equation as receiver-input voltage in sqrt(W).

    sqrt(Pt Gt Gr sigma lambda^2 / ((4 pi)^3 Rt^2 Rr^2 L_tx)). Ranges may be arrays.
    """
    return np.sqrt(
        power_w
        * tx_gain
        * rx_gain
        * rcs_m2
        * np.square(wavelength_m)
        / ((4 * np.pi) ** 3 * np.square(tx_range_m) * np.square(rx_range_m) * tx_loss)
    )
