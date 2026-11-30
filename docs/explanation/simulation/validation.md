<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Simulation validation

## Signal and scene models

Closed-form and independent model checks cover delay, signed Doppler, power, and coherent summation for pulse-Doppler, FMCW, SAR, and bistatic cases. Receiver, terrain, sea clutter, ship motion, wake, and mesh checks exercise individually documented regimes. See the model-specific [physics explanations](../index.md#physics) for assumptions and bounds.

## Runtime, contracts and scenarios

Fresh and re-armed dwells are compared across tested updates and refusals. Installed SDK examples check returned sample shape, power, and scene-specific observables. Rebuild and output lifetime are defined by the [embedded dwell contracts](../../reference/simulation/embedded-dwells.md).

## Not covered by any test

Independent measured dark-wake depth and several rare re-arm refusal paths remain outside the recorded coverage. The [Simulation limits](../../reference/simulation/limitations.md) describe supported configurations and behavior.

## ARM64 SAR compatibility

The ARM64 qualification covers the documented DGX Spark, binary64 floating-point controls, and supported SAR workloads. The native coherent synthesis and imaging constraints apply on both ARM64 and x86-64.
