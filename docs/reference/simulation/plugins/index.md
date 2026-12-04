<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Shipped plug-ins

`curf-run` loads nothing on its own: a scenario names the plug-ins it needs, and each one is
a shared library under `<install-prefix>/lib/curf/plugins`. Each page below gives what the
plug-in registers, its ports and parameters, how to enable it, its cost, limits and tests.

## Simulation chain

| Plug-in | What it provides |
|---|---|
| [simulation](simulation.md) | The simulation chain: schedule, scatter, synthesize, receive, SAR imaging and the writer, and their parameters. |
| [receiver_hw](receiver_hw.md) | STC, filter and ADC receiver effects. Built when `CURF_BUILD_RECEIVER_HW=ON` (the default). |
| [signal_io](signal_io.md) | The signal and detection writers and the files they produce. |

## Scene models

| Plug-in | What it provides |
|---|---|
| [land_clutter](land_clutter.md) | Land-clutter regions for pulse-Doppler and FMCW scenes. |
| [terrain](terrain.md) | The terrain surface, its clutter and object placements. |
| [ocean_surface](ocean_surface.md) | The open-ocean sea, the explicit-wave sea and the probe stage. |
| [sea_clutter](sea_clutter.md) | The sea-clutter mechanism and how its sea and hulls are bound. |
| [wake](wake.md) | Ship wakes over a base sea. |
| [complex_scene](complex_scene.md) | Meshes and the `points`, `po`, `sbr`, `table` and `scene_sbr` mechanisms. Always built; every mechanism but `table` needs the OptiX headers. |

## Signal processing stages

| Plug-in | What it provides |
|---|---|
| [dsp_pc_rd](dsp_pc_rd.md) | Pulse compression and range-Doppler processing. |
| [dsp_fmcw_fft](dsp_fmcw_fft.md) | FMCW range FFT, Doppler FFT and receive-channel combining. |
| [dsp_beamforming](dsp_beamforming.md) | Phase-steering beamforming of array channels into one beam. |
| [dsp_mti](dsp_mti.md) | The three-pulse MTI canceller. |
| [dsp_cfar](dsp_cfar.md) | The cell-averaging CFAR detector. |
| [dsp_cluster](dsp_cluster.md) | DBSCAN clustering of detections. |

See [model slots](model-slots.md) and the [callable radio library](../radio-library.md).
