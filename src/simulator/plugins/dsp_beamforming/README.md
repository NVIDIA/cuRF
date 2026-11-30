<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_beamforming

This directory contains the beamforming stage `curf.dsp_beamforming.beamforming`. It combines the receive
channels of a pulse-by-range array into one beam with checked `curf_beamform`. It builds the plug-in `curf_dsp_beamforming_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_dsp_beamforming_plugin.so`, plug-in name
`curf.dsp_beamforming`).

## Layout

- `src/`: the stage (`stage_beamforming.cu`) and its private registration header.
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/dsp_beamforming.md)
- [Waveforms and processing](../../../../docs/explanation/simulation/physics/waveforms-and-processing.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
