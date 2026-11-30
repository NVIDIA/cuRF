<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Core SDK reference

Use the checked C11/DLPack entry points or the C++20 wrappers. Start with
`cuRF::core` and add optional components for the formats and tensor adapters
you use. The [callable API map](../api/callable-domains.md) lists the components,
headers, and public capability boundaries.

The [processing qualification summaries](../../explanation/core/index.md)
describe the qualified coverage and limits for covered operations.

## Foundation and geometry

[Foundation](foundation.md), [tensor ownership and MatX](tensors.md), and [Cartesian geometry](coordinates.md).

## Pulsed, spectral, and FMCW

[Pulse compression and Doppler](pulse-doppler.md), [spectral stages](spectral.md), [windows and conditioning](windows-and-conditioning.md), [chirps and physical axes](fmcw-generation.md), and [velocity notch](velocity-notch.md).

## MIMO and array processing

[Scheduled TDM and snapshots](tdm-and-snapshots.md), [DDM](ddm.md), [steering](steering.md), [covariance](covariance.md), [eigensystems](eigensystem.md), [beamforming and MVDR](beamforming.md), and [subspace methods](subspace.md).

## Detection and clustering

[CFAR, sparse selection, clustering, and packed I/Q](detection.md).

## SAR imaging

[SAR](sar.md), [backprojection strategies](backprojection.md), [setup and autofocus](sar-setup-and-autofocus.md), and the [qualified SAR profile](../../explanation/core/source-release.md).

## File formats and I/O

[CPHD](cphd.md) and [native I/O and SICD read/write](io.md).
