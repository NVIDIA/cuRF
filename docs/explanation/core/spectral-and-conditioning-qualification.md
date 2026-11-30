<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spectral and conditioning qualification

## Spectral and conditioning coverage

Independent DFT and scalar oracles check FFT order and normalization, range compression, window application, gains, power, and clutter suppression. Capture checks use fixed signatures and documented layouts, with supported preparation paths warmed before capture. Numerical invalidity is reported separately from submission status.

## FMCW reference generation and axes

Closed-form chirp and physical-axis references check signed frequency, range, radial velocity, and sampled ramp timing. Platform timing observations are specific to the measured GB10 shapes and execution paths.
