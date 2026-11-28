<!--
 SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 SPDX-License-Identifier: Apache-2.0

 -->

# Pulse Doppler Radar Simulation Data Generation

This directory contains `curf-run` configurations that generate synthetic pulse-Doppler radar data.

## Overview

The examples run on the shared plugins:

| Config | Content |
| --- | --- |
| [`pd.yaml`](config/pd.yaml) | Barker-13 pulse-Doppler on the shared scene: compression, range-Doppler, CFAR and detections. |
| [`pd-array.yaml`](config/pd-array.yaml) | Eight-element receive array with one steered beam. |
| [`pd-polarized.yaml`](config/pd-polarized.yaml) | Circularly polarized TX/RX antennas projected onto the targets. |
| [`pd-fmcw-shared-scene.yaml`](config/pd-fmcw-shared-scene.yaml) | PD array and FMCW on one scene; [`-receiver`](config/pd-fmcw-shared-scene-receiver.yaml) adds receiver effects. |

## Native plugin composition

The plugin path uses the installed `curf-run` application and
[`config/pd.yaml`](config/pd.yaml). It composes the common
scene models with a pulsed waveform, matched filtering, Doppler and CFAR. See
the [PD plugin guide](../../../src/simulator/plugins/dsp_pc_rd/README.md) for build
options, waveform choices, output paths, physical coordinates and current
single-channel limits. This configuration adds no separate example application.

For the checked C++ API workflow, see the [installed pulse-Doppler processing example](../../embedded-simulator/pulse-doppler/README.md). It passes raw simulator samples to the standalone processing stages.
