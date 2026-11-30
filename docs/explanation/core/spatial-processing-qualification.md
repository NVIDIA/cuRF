<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spatial statistics and angle estimation qualification

## Capture and installed consumers

Installed C11 and C++20 clients exercise the documented tensor contracts. Fixed-signature replay covers applicable projection, covariance, and selection routes. Prepared storage must outlive dependent graph execution. Solver paths with host decisions stay eager.

## Beamforming and angle estimation

Scalar and synthetic array checks verify projection, Bartlett power, and prepared MVDR. Dense and strided routes, counts, and inactive rows are covered. The GB10 performance comparisons apply to the tested shapes and precision.

## Covariance and spatial conditioning

The checks cover weighted and masked snapshots, smoothing, loading, and supported covariance layouts. Measurements on GB10 (aarch64, SM 121) compare eligible compact eager and general CUDA paths.

## EFT statistical coverage

Independent training and holdout samples qualify the calibrated unloaded white-noise regime described in the [EFT reference](../../reference/core/eigensystem.md#standalone-eft). Alternate source or noise models and loaded spectra are outside that calibration.
