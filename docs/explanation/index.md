<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Explanation

These pages explain how cuRF works, the physics behind each model, and the evidence for how
accurate it is.

## Shared

- [Architecture and choosing an interface](components.md) explains both components and the build boundaries.

## Simulation

- [Architecture](simulation/architecture.md): how a scenario becomes detections or an image,
  what stages, models and contracts are, and which parts can be replaced.
- [Validation](simulation/validation.md): qualified models, runtime behavior, and known coverage limits.

### Physics

- [Signal synthesis](simulation/physics/signal-synthesis.md): how scattering carriers become
  receiver-input samples.
- [Waveforms and processing](simulation/physics/waveforms-and-processing.md): the waveforms, and
  how pulse-Doppler and FMCW signals are compressed, Doppler-processed and detected.
- [SAR imaging](simulation/physics/sar-imaging.md): how stepped-frequency and fast-time SAR
  collections are focused, and how accurate the image is.
- [Bistatic](simulation/physics/bistatic.md): separate transmitter and receiver platforms,
  the direct path and forward scatter.
- [Antennas, propagation, target RCS and receiver noise](simulation/physics/antenna-and-propagation.md):
  what is applied between transmitter and receiver input.
- [Receiver hardware](simulation/physics/receiver-hardware.md): the receive chain and its
  order.
- [Ocean surface](simulation/physics/ocean-surface.md): how the open-ocean surface is generated
  and evolved.
- [Sea clutter](simulation/physics/sea-clutter.md): how sea clutter is computed and calibrated.
- [Ship wakes](simulation/physics/wake.md): Kelvin waves, surfactant film, bubbles and foam.
- [Ship motion and ships on the sea](simulation/physics/ship-motion-and-ship-sea.md): tracks,
  waves, hull–sea paths and masking.
- [Terrain](simulation/physics/terrain.md): rural terrain for SAR and its clutter.
- [Land clutter](simulation/physics/land-clutter.md): statistical ground clutter for
  pulse-Doppler and FMCW.
- [Complex-scene scattering](simulation/physics/complex-scene-scattering.md): physical optics,
  shooting and bouncing rays and diffuse scattering on meshes.

## Core SDK

- [Understand the Core SDK](core/index.md) through ownership and stream
  contracts, numerical profiles, and qualification evidence.
